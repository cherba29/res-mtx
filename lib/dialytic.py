"""Dialytic (Sylvester-type) matrix construction using SymPy.

Port of ``lib/dialytic.mpl`` (Arthur D. Chtcherba, Dec 2003), extended with:
  - Fast exponent-shift dialytic construction (avoids repeated ``expand``/``Poly`` calls).
  - Automatic multiplier generators:
      * ``dixon_multipliers``: Dixon-Dialytic multipliers (Chtcherba & Kapur, g * Theta = T * M)
        using fast prime-specialized Dixon supports.
      * ``macaulay_multipliers``: Classical Macaulay total-degree Sylvester multipliers.
  - ``dialytic_matrix_sparse``: Fast direct sparse pipeline with ``expanded`` and ``coeff`` modes.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import sympy as sp
from sympy.polys.orderings import monomial_key

ProgressCallback = Callable[[str], None]

_ORDER_MAP: Dict[str, str] = {
    "plex": "lex",
    "lex": "lex",
    "tdeg": "grevlex",
    "grevlex": "grevlex",
    "grlex": "grlex",
    "ilex": "ilex",
    "igrlex": "igrlex",
    "igrevlex": "igrevlex",
}


def resolve_monomial_order(order: str) -> str:
    """Map Maple or SymPy monomial order names to SymPy's ``monomial_key`` name."""
    key = order.lower()
    if key not in _ORDER_MAP:
        supported = ", ".join(sorted(_ORDER_MAP))
        raise ValueError(f"Unsupported monomial order {order!r}. Supported: {supported}")
    return _ORDER_MAP[key]


def sort_monomials(
    monomials: Iterable[sp.Expr],
    variables: Sequence[sp.Symbol],
    order: str = "plex",
) -> List[sp.Expr]:
    """Sort monomials in descending order matching Maple's ``sort(..., vars, order)``."""
    unique_mons = list(dict.fromkeys(monomials))
    if len(unique_mons) <= 1:
        return unique_mons
    sympy_order = resolve_monomial_order(order)
    key_fn = monomial_key(sympy_order, list(variables))
    return sorted(unique_mons, key=key_fn, reverse=True)


def poly_terms_dict(
    expr: sp.Expr,
    variables: Sequence[sp.Symbol],
) -> Dict[sp.Expr, sp.Expr]:
    """Return ``{monomial: coeff}`` for ``expr`` viewed as a polynomial in ``variables``."""
    expr = sp.sympify(expr)
    if expr == 0:
        return {}
    vars_list = list(variables)
    poly = sp.Poly(expr, *vars_list)
    terms: Dict[sp.Expr, sp.Expr] = {}
    for exps, coeff in poly.as_dict().items():
        if coeff == 0:
            continue
        mon = sp.S.One
        for var, exp in zip(vars_list, exps):
            if exp:
                mon = mon * (var ** exp)
        terms[mon] = coeff
    return terms


def _exps_to_mon(exps: Tuple[int, ...], vars_list: Sequence[sp.Symbol]) -> sp.Expr:
    mon = sp.S.One
    for var, exp in zip(vars_list, exps):
        if exp:
            mon = mon * (var ** exp)
    return mon


def _mon_to_exps(mon: sp.Expr, vars_list: Sequence[sp.Symbol]) -> Tuple[int, ...]:
    mon = sp.sympify(mon)
    if mon == 1:
        return (0,) * len(vars_list)
    poly = sp.Poly(mon, *vars_list)
    d = poly.as_dict()
    if len(d) != 1:
        raise ValueError(f"Expected a single monomial in {vars_list}, got {mon!r}")
    exps, coeff = next(iter(d.items()))
    if coeff != 1:
        raise ValueError(f"Expected a monic monomial in {vars_list}, got {mon!r}")
    return exps


def _collect_dialytic_rows(
    multipliers: Sequence[Sequence[sp.Expr]],
    pols: Sequence[sp.Expr],
    variables: Sequence[sp.Symbol],
    order: str = "plex",
    groupby: str = "polynomial",
    collect_entries: bool = True,
) -> Tuple[List[sp.Expr], List[sp.Expr], List[Dict[Tuple[int, ...], sp.Expr]], List[Tuple[int, ...]]]:
    """Fast exponent-shift dialytic collector (decomposes each polynomial once)."""
    if len(multipliers) != len(pols):
        raise ValueError("Number of multiplier sets does not match number of polynomials")
    if groupby not in ("polynomial", "multiplier"):
        raise ValueError(f"groupby must be 'polynomial' or 'multiplier', got {groupby!r}")

    vars_list = [sp.Symbol(v) if isinstance(v, str) else v for v in variables]
    pols_list = [sp.sympify(p) for p in pols]
    mult_sets = [[sp.sympify(m) for m in b] for b in multipliers]
    f_syms = [sp.Symbol(f"f{i}") for i in range(len(pols_list))]

    # Decompose each polynomial ONCE into [(exps_tuple, coeff_expr), ...]
    pol_decomps: List[List[Tuple[Tuple[int, ...], sp.Expr]]] = []
    for p in pols_list:
        if p == 0:
            pol_decomps.append([])
        else:
            pd = sp.Poly(sp.expand(p), *vars_list).as_dict()
            pol_decomps.append([(exps, coeff) for exps, coeff in pd.items() if coeff != 0])

    # Pre-extract exponent tuples for each unique multiplier monomial
    mon_exps_cache: Dict[sp.Expr, Tuple[int, ...]] = {}
    for b in mult_sets:
        for m in b:
            if m not in mon_exps_cache:
                mon_exps_cache[m] = _mon_to_exps(m, vars_list)

    n_vars = len(vars_list)
    row_headers: List[sp.Expr] = []
    col_exps_set = set()
    rows_data: List[Dict[Tuple[int, ...], sp.Expr]] = []

    def _add_shifted_row(poly_idx: int, mon: sp.Expr) -> None:
        row_headers.append(mon * f_syms[poly_idx])
        m_exps = mon_exps_cache[mon]
        p_terms = pol_decomps[poly_idx]
        if collect_entries:
            row_dict: Dict[Tuple[int, ...], sp.Expr] = {}
            for t_exps, coeff in p_terms:
                shifted = tuple(m_exps[k] + t_exps[k] for k in range(n_vars))
                col_exps_set.add(shifted)
                row_dict[shifted] = coeff
            rows_data.append(row_dict)
        else:
            for t_exps, _ in p_terms:
                shifted = tuple(m_exps[k] + t_exps[k] for k in range(n_vars))
                col_exps_set.add(shifted)

    if groupby == "multiplier":
        all_mults = set()
        for b in mult_sets:
            all_mults.update(b)
        sorted_mults = sort_monomials(all_mults, vars_list, order="plex")
        mult_lookup = [set(b) for b in mult_sets]

        for mon in sorted_mults:
            for j in range(len(pols_list)):
                if mon in mult_lookup[j]:
                    _add_shifted_row(j, mon)
    else:
        for i in range(len(pols_list)):
            for mon in mult_sets[i]:
                _add_shifted_row(i, mon)

    col_mon_to_exps = {_exps_to_mon(e, vars_list): e for e in col_exps_set}
    col_headers = sort_monomials(col_mon_to_exps.keys(), vars_list, order=order)
    col_exps_ordered = [col_mon_to_exps[m] for m in col_headers]
    return row_headers, col_headers, rows_data, col_exps_ordered


def construct_dialytic_matrix(
    multipliers: Sequence[Sequence[sp.Expr]],
    pols: Sequence[sp.Expr],
    variables: Sequence[sp.Symbol],
    order: str = "plex",
    groupby: str = "polynomial",
) -> Tuple[sp.Matrix, List[sp.Expr], List[sp.Expr]]:
    """Construct a dialytic (Sylvester-type) matrix for ``pols`` translated by ``multipliers``.

    Parameters
    ----------
    multipliers:
        List of lists of monomial multipliers, one list per polynomial.
    pols:
        Sequence of polynomials.
    variables:
        Variables to eliminate (monomials in columns).
    order:
        Monomial ordering for columns (e.g. ``'plex'``, ``'tdeg'``, ``'lex'``, ``'grevlex'``).
    groupby:
        Row grouping: ``'polynomial'`` (default) or ``'multiplier'``.

    Returns
    -------
    (matrix, row_headers, col_headers)
    """
    row_headers, col_headers, rows_data, col_exps_ordered = _collect_dialytic_rows(
        multipliers, pols, variables, order=order, groupby=groupby, collect_entries=True
    )
    n_rows = len(row_headers)
    n_cols = len(col_headers)
    col_index = {exps: idx for idx, exps in enumerate(col_exps_ordered)}

    entries = [[sp.S.Zero] * n_cols for _ in range(n_rows)]
    for r_idx, row_terms in enumerate(rows_data):
        for exps, coeff in row_terms.items():
            entries[r_idx][col_index[exps]] = coeff

    return sp.Matrix(n_rows, n_cols, lambda r, c: entries[r][c]), row_headers, col_headers


def size_dialytic_matrix(
    multipliers: Sequence[Sequence[sp.Expr]],
    pols: Sequence[sp.Expr],
    variables: Sequence[sp.Symbol],
    order: str = "plex",
    groupby: str = "polynomial",
) -> Tuple[Tuple[int, int], List[sp.Expr], List[sp.Expr]]:
    """Compute the dimensions ``(n_rows, n_cols)`` and headers of a dialytic matrix."""
    row_headers, col_headers, _, _ = _collect_dialytic_rows(
        multipliers, pols, variables, order=order, groupby=groupby, collect_entries=False
    )
    return (len(row_headers), len(col_headers)), row_headers, col_headers


def _monomials_up_to_degree(
    variables: Sequence[sp.Symbol],
    max_deg: int,
    order: str = "tdeg",
) -> List[sp.Expr]:
    """Generate all monomials in ``variables`` of total degree ``<= max_deg``."""
    if max_deg < 0:
        return []
    n = len(variables)
    mons: List[sp.Expr] = []

    def _rec(idx: int, rem: int, cur: List[int]) -> None:
        if idx == n:
            mons.append(_exps_to_mon(tuple(cur), variables))
            return
        for e in range(rem + 1):
            cur.append(e)
            _rec(idx + 1, rem - e, cur)
            cur.pop()

    _rec(0, max_deg, [])
    return sort_monomials(mons, variables, order=order)


def macaulay_multipliers(
    pols: Sequence[sp.Expr],
    variables: Sequence[Union[str, sp.Symbol]],
    target_degree: Optional[int] = None,
    order: str = "tdeg",
) -> Tuple[List[List[sp.Expr]], int]:
    """Compute classical Macaulay total-degree multiplier sets for ``pols`` in ``variables``.

    Uses critical degree ``D = 1 + sum(max(1, deg(f_i)) - 1)`` (or ``target_degree`` if
    provided). Multiplier set ``B_i`` contains all monomials of total degree ``<= D - deg(f_i)``.

    Returns ``(multipliers, critical_degree)``.
    """
    vars_list = [sp.Symbol(v) if isinstance(v, str) else v for v in variables]
    pols_list = [sp.sympify(p) for p in pols]

    degs: List[int] = []
    for p in pols_list:
        exp_p = sp.expand(p)
        degs.append(0 if exp_p == 0 else int(sp.Poly(exp_p, *vars_list).total_degree()))

    if target_degree is None:
        crit_deg = 1 + sum(max(1, d) - 1 for d in degs)
    else:
        crit_deg = int(target_degree)
        max_d = max(degs) if degs else 0
        if crit_deg < max_d:
            raise ValueError(
                f"target_degree ({crit_deg}) must be >= max polynomial degree ({max_d})"
            )

    mults = [
        _monomials_up_to_degree(vars_list, crit_deg - d, order=order)
        for d in degs
    ]
    return mults, crit_deg


def dixon_multipliers(
    pols: Sequence[sp.Expr],
    variables: Sequence[Union[str, sp.Symbol]],
    parameters: Optional[Sequence[Union[str, sp.Symbol]]] = None,
    g: sp.Expr = sp.S.One,
    use_numeric_specialization: bool = True,
    order: str = "tdeg",
    progress_cb: Optional[ProgressCallback] = None,
) -> List[List[sp.Expr]]:
    """Compute Dixon-Dialytic multiplier sets ``B_0, ..., B_n`` (Chtcherba & Kapur).

    Based on ``g * Theta = T * M``: for each ``i``, substitutes ``pols[i] := g``, computes
    the Dixon matrix, and uses its column headers as the multiplier set ``B_i``.

    When ``use_numeric_specialization=True`` (default), substitutes distinct primes for
    parameters before computing the column headers—giving identical generic multiplier
    supports while running orders of magnitude faster on many-parameter systems such as
    ``StewartPlatform7x7``.
    """
    from .dixon import dixon_matrix_sparse

    vars_list = [sp.Symbol(v) if isinstance(v, str) else v for v in variables]
    pols_list = [sp.sympify(p) for p in pols]
    g_expr = sp.sympify(g)
    n_pols = len(pols_list)

    if n_pols != len(vars_list) + 1:
        raise ValueError(
            f"Dixon multipliers require n+1 equations in n variables, "
            f"got {n_pols} equations in {len(vars_list)} variables"
        )

    if use_numeric_specialization:
        all_params = set()
        if parameters is not None:
            all_params.update(
                sp.Symbol(p) if isinstance(p, str) else p for p in parameters
            )
        for p in pols_list:
            all_params.update(p.free_symbols - set(vars_list))
        all_params.update(g_expr.free_symbols - set(vars_list))

        subst: Dict[sp.Symbol, int] = {}
        prime = 137
        for sym in sorted(all_params, key=lambda s: s.name):
            prime = int(sp.nextprime(prime))
            subst[sym] = prime

        work_pols = [p.subs(subst) for p in pols_list]
        work_g = g_expr.subs(subst)
    else:
        work_pols = list(pols_list)
        work_g = g_expr

    sym_table = {v.name: v for v in vars_list}
    mults: List[List[sp.Expr]] = []
    for i in range(n_pols):
        t_i = time.perf_counter()
        mod_pols = list(work_pols)
        mod_pols[i] = work_g
        _, _, col_h_strs, _ = dixon_matrix_sparse(
            mod_pols,
            vars_list,
            col_order=order,
            factor_mode="none",
        )
        m_list = [
            sp.sympify(s.replace("^", "**"), locals=sym_table) for s in col_h_strs
        ]
        mults.append(m_list)
        if progress_cb is not None:
            progress_cb(
                f"      f{i}: {len(m_list)} multiplier(s) found in {time.perf_counter() - t_i:.2f}s"
            )

    return mults


def dialytic_matrix_sparse(
    pols: Sequence[sp.Expr],
    variables: Sequence[Union[str, sp.Symbol]],
    parameters: Optional[Sequence[Union[str, sp.Symbol]]] = None,
    method: str = "dixon",
    multipliers: Optional[Sequence[Sequence[sp.Expr]]] = None,
    g: sp.Expr = sp.S.One,
    target_degree: Optional[int] = None,
    mode: str = "expanded",
    col_order: str = "plex",
    groupby: str = "polynomial",
    factor_mode: str = "auto",
    power_op: str = "**",
    progress_cb: Optional[ProgressCallback] = None,
) -> Tuple[
    Tuple[int, int],
    List[str],
    List[str],
    List[Dict[str, Any]],
    List[Dict[str, str]],
    Dict[str, Any],
]:
    """Fast direct pipeline constructing a sparse Dialytic / Sylvester-type matrix.

    Parameters
    ----------
    method:
        ``'dixon'`` (Dixon-Dialytic multipliers, default), ``'macaulay'`` (total-degree
        Macaulay multipliers), or ``'custom'`` (explicit ``multipliers`` required).
    mode:
        ``'expanded'`` (entries expressed directly in original parameters) or ``'coeff'``
        (compound monomial coefficients abstracted into ``c0, c1, ...`` definitions).

    Returns
    -------
    ``(shape, row_headers, col_headers, entries, definitions, dialytic_meta)``
    """
    from .dixon import (
        _format_content_factored,
        _format_ring_factor_list,
        _poly_dict_to_str,
        abstract_coefficients,
    )

    if method not in ("dixon", "macaulay", "custom"):
        raise ValueError(f"method must be 'dixon', 'macaulay', or 'custom', got {method!r}")
    if mode not in ("expanded", "coeff"):
        raise ValueError(f"mode must be 'expanded' or 'coeff', got {mode!r}")

    vars_list = [sp.Symbol(v) if isinstance(v, str) else v for v in variables]
    pols_list = [sp.sympify(p) for p in pols]

    # Step 2: Compute or validate multiplier sets
    t_mult = time.perf_counter()
    crit_deg: Optional[int] = None
    if method == "dixon":
        if progress_cb:
            progress_cb(
                f"[2/5] Computing Dixon-Dialytic multipliers (g={str(g).replace('**', power_op)})..."
            )
        mult_sets = dixon_multipliers(
            pols_list,
            vars_list,
            parameters=parameters,
            g=g,
            use_numeric_specialization=True,
            order="tdeg",
            progress_cb=progress_cb,
        )
    elif method == "macaulay":
        if progress_cb:
            progress_cb("[2/5] Computing Macaulay total-degree multipliers...")
        mult_sets, crit_deg = macaulay_multipliers(
            pols_list, vars_list, target_degree=target_degree, order="tdeg"
        )
    else:
        if multipliers is None:
            raise ValueError("method='custom' requires explicit multipliers")
        if progress_cb:
            progress_cb("[2/5] Using custom multiplier sets...")
        mult_sets = [[sp.sympify(m) for m in b] for b in multipliers]

    if progress_cb:
        counts = [len(b) for b in mult_sets]
        extra = f", critical degree D={crit_deg}" if crit_deg is not None else ""
        progress_cb(
            f"      Multiplier counts: {counts} (total {sum(counts)} rows{extra}) "
            f"in {time.perf_counter() - t_mult:.2f}s"
        )

    # Step 3: Optionally abstract compound coefficients (1B) and build shifted rows
    t_build = time.perf_counter()
    definitions: List[Dict[str, str]] = []
    if mode == "coeff":
        if progress_cb:
            progress_cb("[3/5] Abstracting compound coefficients and building dialytic matrix...")
        work_pols, definitions, _ = abstract_coefficients(
            pols_list, vars_list, parameters=parameters, prefix="c", power_op=power_op
        )
    else:
        if progress_cb:
            progress_cb("[3/5] Building dialytic matrix by monomial shifts...")
        work_pols = pols_list

    row_headers, col_headers, rows_data, col_exps_ordered = _collect_dialytic_rows(
        mult_sets, work_pols, vars_list, order=col_order, groupby=groupby, collect_entries=True
    )
    n_rows = len(row_headers)
    n_cols = len(col_headers)
    col_index = {exps: idx for idx, exps in enumerate(col_exps_ordered)}
    n_nonzeros = sum(len(rd) for rd in rows_data)
    density = (n_nonzeros * 100.0 / (n_rows * n_cols)) if (n_rows * n_cols) else 0.0

    if progress_cb:
        def_note = f", {len(definitions)} coeff defs" if definitions else ""
        progress_cb(
            f"      Built {n_rows}x{n_cols} dialytic matrix "
            f"({n_nonzeros:,} nonzeros, {density:.2f}% dense{def_note}) "
            f"in {time.perf_counter() - t_build:.2f}s"
        )

    # Step 4: Format (and optionally factor) unique coefficient expressions ONCE (cached!)
    t_fmt = time.perf_counter()
    if progress_cb:
        progress_cb(f"[4/5] Formatting {n_nonzeros:,} sparse entries (factor: {factor_mode})...")

    # Because dialytic entries come directly from the original polynomials, there are only
    # O(terms in f_0..f_n) unique coefficient expressions across the entire matrix!
    unique_exprs: Dict[sp.Expr, str] = {}
    effective_factor = factor_mode
    if factor_mode == "auto":
        effective_factor = "full" if mode == "expanded" else "none"

    def _format_coeff(expr: sp.Expr) -> str:
        cached = unique_exprs.get(expr)
        if cached is not None:
            return cached

        if effective_factor == "none" or mode == "coeff" or expr.is_Integer or expr.is_Rational or isinstance(expr, sp.Symbol):
            s = str(expr)
            if power_op != "**":
                s = s.replace("**", power_op)
        elif effective_factor == "content":
            syms = sorted(expr.free_symbols, key=lambda x: x.name)
            if syms:
                p_ring = sp.polys.rings.ring(syms, sp.ZZ)[0]
                try:
                    pd = sp.Poly(sp.expand(expr), *syms).as_dict()
                    if all(c.is_Integer for c in pd.values()):
                        cd = {k: int(v) for k, v in pd.items()}
                        s = _format_content_factored(cd, [x.name for x in syms], power_op=power_op)
                    else:
                        s = str(expr).replace("**", power_op) if power_op != "**" else str(expr)
                except Exception:
                    s = str(expr).replace("**", power_op) if power_op != "**" else str(expr)
            else:
                s = str(expr).replace("**", power_op) if power_op != "**" else str(expr)
        else:
            # full factoring (fast here because only unique polynomial coefficients are factored!)
            syms = sorted(expr.free_symbols, key=lambda x: x.name)
            try:
                if syms:
                    pd = sp.Poly(sp.expand(expr), *syms).as_dict()
                    if all(c.is_Integer for c in pd.values()):
                        p_ring = sp.polys.rings.ring(syms, sp.ZZ)[0]
                        pe = p_ring.from_dict({k: int(v) for k, v in pd.items()})
                        c_val, facs = pe.factor_list()
                        s = _format_ring_factor_list(
                            c_val, facs, [x.name for x in syms], power_op=power_op
                        )
                    else:
                        s = str(sp.factor(expr))
                        if power_op != "**":
                            s = s.replace("**", power_op)
                else:
                    s = str(expr)
                    if power_op != "**":
                        s = s.replace("**", power_op)
            except Exception:
                s = str(sp.factor(expr))
                if power_op != "**":
                    s = s.replace("**", power_op)

        unique_exprs[expr] = s
        return s

    formatted_entries: List[Dict[str, Any]] = []
    for r_idx, row_terms in enumerate(rows_data):
        # Order columns ascending within each row
        col_pairs = sorted(
            ((col_index[exps], coeff) for exps, coeff in row_terms.items()),
            key=lambda pair: pair[0],
        )
        for c_idx, coeff in col_pairs:
            formatted_entries.append(
                {"row": r_idx, "col": c_idx, "value": _format_coeff(coeff)}
            )

    if progress_cb:
        progress_cb(
            f"      Formatted {n_nonzeros:,} entries ({len(unique_exprs):,} unique coefficients) "
            f"in {time.perf_counter() - t_fmt:.2f}s"
        )

    def _fmt_mon(m: sp.Expr) -> str:
        s = str(m)
        return s.replace("**", power_op) if power_op != "**" else s

    r_strs = [_fmt_mon(h) for h in row_headers]
    c_strs = [_fmt_mon(h) for h in col_headers]

    dialytic_meta: Dict[str, Any] = {
        "method": method,
        "groupby": groupby,
        "col_order": col_order,
        "multiplier_counts": [len(b) for b in mult_sets],
        "multipliers": [[_fmt_mon(m) for m in b] for b in mult_sets],
    }
    if method == "dixon":
        dialytic_meta["g"] = _fmt_mon(sp.sympify(g))
    if crit_deg is not None:
        dialytic_meta["critical_degree"] = crit_deg

    return (n_rows, n_cols), r_strs, c_strs, formatted_entries, definitions, dialytic_meta
