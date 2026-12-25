"""Dixon / Multivariate Bezoutian resultant matrix package using SymPy.

Port of ``lib/Dixon.mpl`` (Arthur D. Chtcherba, Sep 2003, Version 1.5).
Implements:
  - Dixon / Multivariate Bezoutian method (Kapur, Saxena, Yang 1994)
  - Dixon Dialytic multiplier construction (Chtcherba & Kapur)
  - Rank Sub-Minor Construction (RSC / RSCCriteria)
  - Lambda matrix construction
"""

from __future__ import annotations

import itertools
import random
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import sympy as sp
from sympy.polys.matrices import DomainMatrix

from .dialytic import construct_dialytic_matrix, sort_monomials


def _normalize_vars(variables: Sequence[Union[str, sp.Symbol]]) -> List[sp.Symbol]:
    return [sp.Symbol(v) if isinstance(v, str) else v for v in variables]


def _prepare_new_vars(
    variables: Sequence[sp.Symbol],
    new_vars: Optional[Sequence[Union[str, sp.Symbol]]] = None,
) -> List[sp.Symbol]:
    if new_vars is None:
        return [sp.Symbol(f"{v.name}_") for v in variables]
    nv = _normalize_vars(new_vars)
    if len(nv) != len(variables):
        raise ValueError(
            f"Length of new_vars ({len(nv)}) must match length of variables ({len(variables)})"
        )
    return nv


def _validate_system(pols: Sequence[sp.Expr], variables: Sequence[sp.Symbol]) -> None:
    if len(pols) != len(variables) + 1:
        raise ValueError(
            f"Number of equations should be number of variables plus one, "
            f"but number of equations is {len(pols)} and number of variables is {len(variables)}"
        )


def _exact_divided_difference(
    prev_entry: sp.Expr,
    curr_entry: sp.Expr,
    var: sp.Symbol,
    new_var: sp.Symbol,
) -> sp.Expr:
    """Compute exact polynomial quotient ``(curr_entry - prev_entry) / (var - new_var)``.

    When ``curr_entry = prev_entry.subs(var, new_var)`` and ``new_var`` does not
    appear in ``prev_entry``, uses the direct algebraic identity:
        (p(x') - p(x)) / (x - x') = -sum_{k>=1} c_k * sum_{r=0}^{k-1} x^r * (x')^{k-1-r}
    which avoids expensive symbolic simplification.
    """
    if curr_entry == prev_entry:
        return sp.S.Zero

    if new_var not in prev_entry.free_symbols:
        poly = sp.Poly(prev_entry, var)
        terms = []
        for (deg,), coeff in poly.as_dict().items():
            if deg == 0 or coeff == 0:
                continue
            geom = sum((var ** r) * (new_var ** (deg - 1 - r)) for r in range(deg))
            terms.append(-coeff * geom)
        return sp.Add(*terms) if terms else sp.S.Zero

    diff_poly = sp.Poly(curr_entry - prev_entry, var, new_var)
    div_poly = sp.Poly(var - new_var, var, new_var)
    quot = diff_poly.exquo(div_poly)
    return quot.as_expr()


def _det_gentleman_johnson(dm: DomainMatrix) -> object:
    """Division-free Gentleman-Johnson minor-expansion determinant over a DomainMatrix.

    Ideal for multivariate polynomial rings of small-to-moderate dimension (n <= 12),
    avoiding costly exact multivariate polynomial divisions in Bareiss elimination.
    Rows are processed from sparsest/smallest to densest to keep intermediate minors small.
    """
    n = dm.shape[0]
    zero = dm.domain.zero
    one = dm.domain.one

    if n == 0:
        return one
    if n == 1:
        return dm[0, 0].element

    def _row_weight(r: int) -> Tuple[int, int]:
        nnz = 0
        terms = 0
        for c in range(n):
            elem = dm[r, c].element
            if elem != zero:
                nnz += 1
                terms += len(elem) if hasattr(elem, "__len__") else 1
        return (nnz, terms)

    row_order = sorted(range(n), key=_row_weight)
    # Count inversions in row_order to preserve determinant sign
    inversions = 0
    for i in range(n):
        for j in range(i + 1, n):
            if row_order[i] > row_order[j]:
                inversions += 1

    minors: Dict[Tuple[int, ...], object] = {(): one}
    for r in row_order:
        row = [dm[r, c].element for c in range(n)]
        new_minors: Dict[Tuple[int, ...], object] = {}
        for cols, val in minors.items():
            for c in range(n):
                e = row[c]
                if e == zero or c in cols:
                    continue
                pos = sum(1 for x in cols if x > c)
                new_cols = tuple(sorted(cols + (c,)))
                term = e * val
                if pos % 2:
                    term = -term
                if new_cols in new_minors:
                    new_minors[new_cols] = new_minors[new_cols] + term
                else:
                    new_minors[new_cols] = term
        minors = {k: v for k, v in new_minors.items() if v != zero}

    det_val = minors.get(tuple(range(n)), zero)
    if inversions % 2 and det_val != zero:
        det_val = -det_val
    return det_val


def _domain_determinant(mat: sp.Matrix) -> Tuple[object, Optional[object]]:
    """Compute determinant in a SymPy DomainMatrix, returning ``(det_elem, domain)``."""
    n = mat.rows
    if n == 0:
        return sp.S.One, None
    if n == 1:
        return sp.expand(mat[0, 0]), None

    try:
        dm = DomainMatrix.from_Matrix(mat)
        if dm.domain.is_Poly and n <= 12:
            det_elem = _det_gentleman_johnson(dm)
        else:
            det_elem = dm.det()
        return det_elem, dm.domain
    except Exception:
        return sp.expand(mat.det(method="bareiss")), None


def _fast_poly_determinant(mat: sp.Matrix) -> sp.Expr:
    """Compute exact determinant of a polynomial matrix using SymPy's DomainMatrix.

    Uses polynomial-ring arithmetic (Gentleman-Johnson minor expansion for n <= 12,
    Bareiss/DomainMatrix otherwise), which is dramatically faster than symbolic
    ``Matrix.det()`` on multivariate polynomials.
    """
    det_elem, domain = _domain_determinant(mat)
    if domain is None:
        return sp.expand(det_elem)
    return sp.expand(domain.to_sympy(det_elem))


def _poly_element_to_matrix(
    det_elem: object,
    domain: object,
    row_vars: Sequence[sp.Symbol],
    col_vars: Sequence[sp.Symbol],
    row_order: str = "tdeg",
    col_order: str = "tdeg",
) -> Tuple[sp.Matrix, List[sp.Expr], List[sp.Expr]]:
    """Decompose a polynomial-ring ``PolyElement`` directly into a matrix.

    Avoids constructing an expanded SymPy ``Add`` tree for large Dixon polynomials.
    """
    if det_elem == domain.zero:
        return sp.Matrix(0, 0, []), [], []

    ring = domain.ring
    base_dom = ring.domain
    ring_syms = list(ring.symbols)
    sym_to_idx = {sym: idx for idx, sym in enumerate(ring_syms)}

    row_indices = [sym_to_idx.get(v) for v in row_vars]
    col_indices = [sym_to_idx.get(v) for v in col_vars]
    used_indices = {idx for idx in row_indices + col_indices if idx is not None}
    param_indices = [idx for idx in range(len(ring_syms)) if idx not in used_indices]
    param_syms = [ring_syms[idx] for idx in param_indices]

    param_ring = sp.polys.rings.ring(param_syms, base_dom)[0] if param_syms else None

    def _exps_to_mon(exps: Tuple[int, ...], syms: Sequence[sp.Symbol]) -> sp.Expr:
        mon = sp.S.One
        for sym, exp in zip(syms, exps):
            if exp:
                mon = mon * (sym ** exp)
        return mon

    row_mon_map: Dict[Tuple[int, ...], sp.Expr] = {}
    col_mon_map: Dict[Tuple[int, ...], sp.Expr] = {}
    cell_dicts: Dict[Tuple[sp.Expr, sp.Expr], Dict[Tuple[int, ...], object]] = {}
    cell_scalars: Dict[Tuple[sp.Expr, sp.Expr], object] = {}

    for full_exps, coeff in det_elem.items():
        if coeff == base_dom.zero:
            continue
        r_exps = tuple(full_exps[i] if i is not None else 0 for i in row_indices)
        c_exps = tuple(full_exps[i] if i is not None else 0 for i in col_indices)

        r_mon = row_mon_map.get(r_exps)
        if r_mon is None:
            r_mon = _exps_to_mon(r_exps, row_vars)
            row_mon_map[r_exps] = r_mon
        c_mon = col_mon_map.get(c_exps)
        if c_mon is None:
            c_mon = _exps_to_mon(c_exps, col_vars)
            col_mon_map[c_exps] = c_mon

        cell_key = (r_mon, c_mon)
        if param_ring is not None:
            p_exps = tuple(full_exps[i] for i in param_indices)
            cd = cell_dicts.get(cell_key)
            if cd is None:
                cell_dicts[cell_key] = {p_exps: coeff}
            else:
                cd[p_exps] = cd.get(p_exps, base_dom.zero) + coeff
        else:
            cell_scalars[cell_key] = cell_scalars.get(cell_key, base_dom.zero) + coeff

    row_headers = sort_monomials(row_mon_map.values(), row_vars, order=row_order)
    col_headers = sort_monomials(col_mon_map.values(), col_vars, order=col_order)

    n_rows = len(row_headers)
    n_cols = len(col_headers)
    entries = [[sp.S.Zero] * n_cols for _ in range(n_rows)]
    for r_i, r_mon in enumerate(row_headers):
        for c_i, c_mon in enumerate(col_headers):
            cell_key = (r_mon, c_mon)
            if param_ring is not None:
                cd = cell_dicts.get(cell_key)
                if cd:
                    entries[r_i][c_i] = param_ring.from_dict(cd).as_expr()
            else:
                val = cell_scalars.get(cell_key)
                if val is not None and val != base_dom.zero:
                    entries[r_i][c_i] = base_dom.to_sympy(val)

    return sp.Matrix(n_rows, n_cols, lambda r, c: entries[r][c]), row_headers, col_headers


def cancelation_matrix(
    pols: Sequence[sp.Expr],
    variables: Sequence[Union[str, sp.Symbol]],
    new_vars: Optional[Sequence[Union[str, sp.Symbol]]] = None,
) -> Tuple[sp.Matrix, List[sp.Symbol]]:
    """Construct the (n+1) x (n+1) Dixon cancellation matrix (before dividing).

    Returns ``(CM, new_vars)``.
    """
    vars_list = _normalize_vars(variables)
    pols_list = [sp.sympify(p) for p in pols]
    _validate_system(pols_list, vars_list)
    nv = _prepare_new_vars(vars_list, new_vars)

    n_pols = len(pols_list)
    rows: List[List[sp.Expr]] = [list(pols_list)]
    for i in range(1, n_pols):
        prev_row = rows[i - 1]
        v_old = vars_list[i - 1]
        v_new = nv[i - 1]
        rows.append([entry.subs(v_old, v_new) for entry in prev_row])

    return sp.Matrix(rows), nv


def cancelation_div_matrix(
    pols: Sequence[sp.Expr],
    variables: Sequence[Union[str, sp.Symbol]],
    new_vars: Optional[Sequence[Union[str, sp.Symbol]]] = None,
) -> Tuple[sp.Matrix, List[sp.Symbol]]:
    """Construct the divided cancellation matrix whose determinant is the Dixon polynomial.

    Row ``i`` (for ``i = n, ..., 1``) is replaced by
    ``(CM[i, j] - CM[i-1, j]) / (vars[i-1] - new_vars[i-1])``.

    Returns ``(CM, new_vars)``.
    """
    vars_list = _normalize_vars(variables)
    pols_list = [sp.sympify(p) for p in pols]
    _validate_system(pols_list, vars_list)
    nv = _prepare_new_vars(vars_list, new_vars)

    n_pols = len(pols_list)
    rows: List[List[sp.Expr]] = [list(pols_list)]
    for i in range(1, n_pols):
        prev_row = rows[i - 1]
        v_old = vars_list[i - 1]
        v_new = nv[i - 1]
        rows.append([entry.subs(v_old, v_new) for entry in prev_row])

    for i in range(n_pols - 1, 0, -1):
        v_old = vars_list[i - 1]
        v_new = nv[i - 1]
        rows[i] = [
            _exact_divided_difference(rows[i - 1][j], rows[i][j], v_old, v_new)
            for j in range(n_pols)
        ]

    return sp.Matrix(rows), nv


def dixon_polynomial(
    pols: Sequence[sp.Expr],
    variables: Sequence[Union[str, sp.Symbol]],
    new_vars: Optional[Sequence[Union[str, sp.Symbol]]] = None,
) -> Tuple[sp.Expr, List[sp.Symbol]]:
    """Compute the expanded Dixon polynomial of ``pols`` with respect to ``variables``.

    Returns ``(dix_pol, new_vars)``.
    """
    cm, nv = cancelation_div_matrix(pols, variables, new_vars=new_vars)
    dix_pol = _fast_poly_determinant(cm)
    return dix_pol, nv


def polynomial_to_matrix(
    pol: sp.Expr,
    row_vars: Sequence[Union[str, sp.Symbol]],
    col_vars: Sequence[Union[str, sp.Symbol]],
    row_order: str = "tdeg",
    col_order: str = "tdeg",
) -> Tuple[sp.Matrix, List[sp.Expr], List[sp.Expr]]:
    """Decompose a polynomial into a matrix indexed by monomials in ``row_vars`` and ``col_vars``.

    Entries are polynomials in any remaining symbols (parameters).

    Returns ``(matrix, row_headers, col_headers)``.
    """
    r_vars = _normalize_vars(row_vars)
    c_vars = _normalize_vars(col_vars)
    pol_expr = sp.sympify(pol)

    if pol_expr == 0:
        return sp.Matrix(0, 0, []), [], []

    n_r = len(r_vars)
    all_vars = r_vars + c_vars
    poly = sp.Poly(pol_expr, *all_vars)

    def _exps_to_mon(exps: Tuple[int, ...], syms: Sequence[sp.Symbol]) -> sp.Expr:
        mon = sp.S.One
        for sym, exp in zip(syms, exps):
            if exp:
                mon = mon * (sym ** exp)
        return mon

    row_mon_map: Dict[Tuple[int, ...], sp.Expr] = {}
    col_mon_map: Dict[Tuple[int, ...], sp.Expr] = {}
    cell_map: Dict[Tuple[sp.Expr, sp.Expr], sp.Expr] = {}

    for exps, coeff in poly.as_dict().items():
        if coeff == 0:
            continue
        r_exps = exps[:n_r]
        c_exps = exps[n_r:]
        r_mon = row_mon_map.get(r_exps)
        if r_mon is None:
            r_mon = _exps_to_mon(r_exps, r_vars)
            row_mon_map[r_exps] = r_mon
        c_mon = col_mon_map.get(c_exps)
        if c_mon is None:
            c_mon = _exps_to_mon(c_exps, c_vars)
            col_mon_map[c_exps] = c_mon
        cell_map[(r_mon, c_mon)] = coeff

    row_headers = sort_monomials(row_mon_map.values(), r_vars, order=row_order)
    col_headers = sort_monomials(col_mon_map.values(), c_vars, order=col_order)

    n_rows = len(row_headers)
    n_cols = len(col_headers)
    entries = [
        [cell_map.get((r_mon, c_mon), sp.S.Zero) for c_mon in col_headers]
        for r_mon in row_headers
    ]
    return sp.Matrix(n_rows, n_cols, lambda r, c: entries[r][c]), row_headers, col_headers


def dixon_matrix(
    pols: Sequence[sp.Expr],
    variables: Sequence[Union[str, sp.Symbol]],
    row_order: str = "tdeg",
    col_order: str = "tdeg",
) -> Tuple[sp.Matrix, List[sp.Expr], List[sp.Expr]]:
    """Compute the Dixon matrix for ``pols`` eliminating ``variables``.

    Returns ``(matrix, row_headers, col_headers)``.
    """
    vars_list = _normalize_vars(variables)
    cm, new_vars = cancelation_div_matrix(pols, vars_list)
    det_elem, domain = _domain_determinant(cm)
    if domain is not None and domain.is_Poly:
        return _poly_element_to_matrix(
            det_elem,
            domain,
            new_vars,
            vars_list,
            row_order=row_order,
            col_order=col_order,
        )
    dix_pol = sp.expand(domain.to_sympy(det_elem) if domain is not None else det_elem)
    return polynomial_to_matrix(
        dix_pol,
        new_vars,
        vars_list,
        row_order=row_order,
        col_order=col_order,
    )


def dixon_mults(
    g: sp.Expr,
    pols: Sequence[sp.Expr],
    variables: Sequence[Union[str, sp.Symbol]],
    order: str = "plex",
    groupby: str = "polynomial",
) -> Tuple[List[List[sp.Expr]], sp.Matrix, List[sp.Expr], List[sp.Expr]]:
    """Compute Dixon dialytic multipliers and transformation matrix ``T`` for ``g * Theta = T * M``.

    Port of ``Dixon:-DixonMults``.

    Returns ``(mults, T, row_headers, col_headers)``.
    """
    if groupby not in ("polynomial", "multiplier"):
        raise ValueError(f"groupby must be 'polynomial' or 'multiplier', got {groupby!r}")

    vars_list = _normalize_vars(variables)
    new_vars = _prepare_new_vars(vars_list)
    pols_list = [sp.sympify(p) for p in pols]
    g_expr = sp.sympify(g)
    n_pols = len(pols_list)

    mults: List[List[sp.Expr]] = []
    row_names_set = set()
    tm_table: Dict[Tuple[int, sp.Expr, int], sp.Expr] = {}
    n_cols = 0

    for i in range(n_pols):
        new_pols = list(pols_list)
        new_pols[i] = g_expr
        tm, row_hi, col_hi = dixon_matrix(new_pols, vars_list)
        for j, r_mon in enumerate(row_hi):
            for k in range(len(col_hi)):
                val = tm[j, k]
                if val != 0:
                    tm_table[(i, r_mon, k)] = val
        mults.append(col_hi)
        n_cols += len(col_hi)
        row_names_set.update(row_hi)

    row_names = sort_monomials(row_names_set, new_vars, order=order)
    n_rows = len(row_names)
    f_syms = [sp.Symbol(f"f{i}") for i in range(n_pols)]

    entries = [[sp.S.Zero] * n_cols for _ in range(n_rows)]
    col_headers: List[sp.Expr] = []

    if groupby == "multiplier":
        col_names_set = set()
        for m_list in mults:
            col_names_set.update(m_list)
        col_names = sort_monomials(col_names_set, vars_list, order=order)
        col_pos_maps = [{m: idx for idx, m in enumerate(m_list)} for m_list in mults]

        rc = 0
        for m in col_names:
            for i in range(n_pols):
                pos = col_pos_maps[i].get(m)
                if pos is not None:
                    col_headers.append(m * f_syms[i])
                    for k, r_mon in enumerate(row_names):
                        val = tm_table.get((i, r_mon, pos))
                        if val is not None:
                            entries[k][rc] = val
                    rc += 1
    else:
        rc = 0
        for i in range(n_pols):
            for j, m in enumerate(mults[i]):
                col_headers.append(m * f_syms[i])
                for k, r_mon in enumerate(row_names):
                    val = tm_table.get((i, r_mon, j))
                    if val is not None:
                        entries[k][rc] = val
                rc += 1

    T = sp.Matrix(n_rows, n_cols, lambda r, c: entries[r][c])
    return mults, T, row_names, col_headers


def _prime_specialize_matrix(
    M: sp.Matrix,
    var_lst: Sequence[Union[str, sp.Symbol]],
    start_prime: int = 137,
) -> sp.Matrix:
    """Substitute consecutive primes after ``start_prime`` for ``var_lst``."""
    vars_list = _normalize_vars(var_lst)
    subst: Dict[sp.Symbol, int] = {}
    p = start_prime
    for v in vars_list:
        p = int(sp.nextprime(p))
        subst[v] = p
    return M.subs(subst)


def rsc_criteria(
    M: sp.Matrix,
    var_lst: Sequence[Union[str, sp.Symbol]],
    verbose: bool = False,
) -> List[int]:
    """Identify independent columns whose removal strictly drops the matrix rank.

    Port of ``Dixon:-RSCCriteria``. Returns 0-based column indices.
    """
    rows, cols = M.shape
    ms = _prime_specialize_matrix(M, var_lst)
    dm = DomainMatrix.from_Matrix(ms).to_field()
    r_m = dm.rank()

    if verbose:
        print(f"The matrix has rank {r_m}")

    indep_cols: List[int] = []
    all_rows = list(range(rows))
    for i in range(cols):
        sub_cols = [c for c in range(cols) if c != i]
        r_n = dm.extract(all_rows, sub_cols).rank() if sub_cols else 0
        if verbose:
            print(f"M\\C_{i + 1} rank is {r_n}")
        if r_n < r_m:
            indep_cols.append(i)

    if verbose:
        if not indep_cols:
            print("Failed")
        else:
            print(f"# of indep cols {len(indep_cols)} out of {cols}")

    return indep_cols


def rsc(
    M: sp.Matrix,
    var_lst: Sequence[Union[str, sp.Symbol]],
) -> List[List[int]]:
    """Rank Sub-Minor Construction (RSC).

    Port of ``Dixon:-RSC``. Substitutes sequential primes after 137 for ``var_lst``,
    computes the upper-triangular LU factor ``U``, and groups 0-based column indices
    by the lowest nonzero row in ``U``.
    """
    rows, cols = M.shape
    ms = _prime_specialize_matrix(M, var_lst)
    _, U, _ = ms.LUdecomposition()

    groups: List[List[int]] = [[] for _ in range(rows)]
    for col_idx in range(cols):
        max_row = min(col_idx, rows - 1)
        for row_idx in range(max_row, -1, -1):
            if U[row_idx, col_idx] != 0:
                groups[row_idx].append(col_idx)
                break

    return [grp for grp in groups if grp]


def random_specialize(
    obj: Union[sp.Expr, sp.Matrix],
    variables: Sequence[Union[str, sp.Symbol]],
    rng: Tuple[int, int],
    seed: Optional[int] = None,
) -> Union[sp.Expr, sp.Matrix]:
    """Substitute random integers from inclusive range ``(low, high)`` for ``variables``.

    Port of ``Dixon:-RandomSpecialize``.
    """
    vars_list = _normalize_vars(variables)
    low, high = rng
    gen = random.Random(seed)
    subst = {v: gen.randint(low, high) for v in vars_list}
    return obj.subs(subst)


def lambda_matrix(
    pols: Sequence[sp.Expr],
    variables: Sequence[Union[str, sp.Symbol]],
) -> Tuple[sp.Matrix, List[sp.Expr], List[sp.Expr], List[Tuple[int, ...]], List[sp.Expr]]:
    """Construct the symbolic Lambda Dixon matrix expressing entries via maximal minors.

    Port of ``Dixon:-LambdaMatrix``.

    Returns ``(DM, row_headers, col_headers, minors, minor_vals)`` where:
    - ``minors`` is the list of 0-based column-index tuples chosen from coefficient matrix ``F``
    - ``minor_vals`` is the corresponding list of factored minor determinants (0 if monomial det is 0)
    """
    vars_list = _normalize_vars(variables)
    pols_list = [sp.sympify(p) for p in pols]
    _validate_system(pols_list, vars_list)

    n_pols = len(pols_list)
    n_vars = len(vars_list)
    new_vars = _prepare_new_vars(vars_list)

    # Convert polynomial system to coefficient matrix F
    F, frow_h, fcol_h = construct_dialytic_matrix(
        [[sp.S.One] for _ in range(n_pols)],
        pols_list,
        vars_list,
    )
    chs = list(itertools.combinations(range(len(fcol_h)), n_pols))

    dts: List[sp.Expr] = []
    tb: Dict[Tuple[sp.Expr, sp.Expr], sp.Expr] = {}
    drow_h_set = set()
    dcol_h_set = set()

    for idx, choice in enumerate(chs, start=1):
        sub_m = F[:, list(choice)]
        dt = sp.factor(_fast_poly_determinant(sub_m))
        mons = [fcol_h[c] for c in choice]

        chvars = set()
        for m in mons:
            chvars.update(m.free_symbols)

        if len(chvars) == len(frow_h) - 1:
            mon_dt, _ = dixon_polynomial(mons, vars_list, new_vars=new_vars)
            if mon_dt != 0:
                dts.append(dt)
                lam_sym = sp.Symbol(f"_lambda{idx}")
                poly = sp.Poly(mon_dt, *(new_vars + vars_list))
                for exps, coeff in poly.as_dict().items():
                    if coeff == 0:
                        continue
                    t_ = sp.S.One
                    for v, e in zip(new_vars, exps[:n_vars]):
                        if e:
                            t_ = t_ * (v ** e)
                    t = sp.S.One
                    for v, e in zip(vars_list, exps[n_vars:]):
                        if e:
                            t = t * (v ** e)
                    key = (t_, t)
                    tb[key] = tb.get(key, sp.S.Zero) + coeff * lam_sym
                    drow_h_set.add(t_)
                    dcol_h_set.add(t)
            else:
                dts.append(sp.S.Zero)
        else:
            dts.append(sp.S.Zero)

    drow_h = sort_monomials(drow_h_set, new_vars, order="plex")
    dcol_h = sort_monomials(dcol_h_set, vars_list, order="plex")

    n_rows = len(drow_h)
    n_cols = len(dcol_h)
    entries = [
        [tb.get((r_mon, c_mon), sp.S.Zero) for c_mon in dcol_h]
        for r_mon in drow_h
    ]
    dm = sp.Matrix(n_rows, n_cols, lambda r, c: entries[r][c])
    return dm, drow_h, dcol_h, chs, dts
