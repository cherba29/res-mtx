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
import math
import random
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import sympy as sp
from sympy.polys.matrices import DomainMatrix

from .dialytic import construct_dialytic_matrix, poly_terms_dict, sort_monomials

ProgressCallback = Callable[[str], None]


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


def _emit_progress(progress_cb: Optional[ProgressCallback], msg: str) -> None:
    if progress_cb is not None:
        progress_cb(msg)


def _format_scalar(coeff: Any) -> Tuple[bool, str]:
    """Return ``(is_negative, abs_str)`` for an integer or rational domain element."""
    if hasattr(coeff, "denominator") and int(coeff.denominator) != 1:
        num = int(coeff.numerator)
        den = int(coeff.denominator)
        neg = num < 0
        return neg, f"({abs(num)}/{den})"
    val = int(coeff)
    return (val < 0), str(abs(val))


def _poly_dict_to_str(
    cd: Dict[Tuple[int, ...], Any],
    param_names: Sequence[str],
    power_op: str = "**",
) -> str:
    """Format a polynomial dict ``{exps_tuple: coeff}`` directly to string without SymPy Expr."""
    if not cd:
        return "0"
    parts: List[str] = []
    # Sort by total degree descending, then lexicographically descending
    for exps, coeff in sorted(
        cd.items(), key=lambda kv: (sum(kv[0]), kv[0]), reverse=True
    ):
        if coeff == 0:
            continue
        neg, abs_str = _format_scalar(coeff)
        mons: List[str] = []
        for name, exp in zip(param_names, exps):
            if exp == 1:
                mons.append(name)
            elif exp > 1:
                mons.append(f"{name}{power_op}{exp}")
        if not mons:
            body = abs_str
        elif abs_str == "1":
            body = "*".join(mons)
        else:
            body = f"{abs_str}*" + "*".join(mons)

        if not parts:
            parts.append(f"-{body}" if neg else body)
        else:
            parts.append((" - " if neg else " + ") + body)
    return "".join(parts) if parts else "0"


def _format_ring_factor_list(
    coeff: Any,
    factors: Sequence[Tuple[Any, int]],
    param_names: Sequence[str],
    power_op: str = "**",
) -> str:
    """Format ``PolyElement.factor_list()`` output directly to a compact factored string."""
    if not factors:
        neg, abs_str = _format_scalar(coeff)
        # Strip outer parens for standalone rational like (-1/2) -> -1/2
        if abs_str.startswith("(") and abs_str.endswith(")"):
            abs_str = abs_str[1:-1]
        return f"-{abs_str}" if neg else abs_str

    neg, abs_str = _format_scalar(coeff)

    mono_parts: List[Tuple[str, str]] = []
    poly_parts: List[Tuple[int, str, str]] = []
    for fac_elem, mult in factors:
        fac_dict = dict(fac_elem.items())
        n_terms = len(fac_dict)
        raw = _poly_dict_to_str(fac_dict, param_names, power_op=power_op)
        if n_terms == 1:
            if mult == 1:
                formatted = raw
            elif "*" in raw or power_op in raw or raw.startswith("-"):
                formatted = f"({raw}){power_op}{mult}"
            else:
                formatted = f"{raw}{power_op}{mult}"
            mono_parts.append((raw, formatted))
        else:
            if mult == 1:
                formatted = f"({raw})"
            else:
                formatted = f"({raw}){power_op}{mult}"
            poly_parts.append((n_terms, raw, formatted))

    mono_parts.sort(key=lambda x: x[0])
    poly_parts.sort(key=lambda x: (x[0], x[1]))

    all_parts = [p[1] for p in mono_parts] + [p[2] for p in poly_parts]

    # Drop unnecessary outer parens for a single un-exponentiated polynomial with coeff == 1
    if (
        not neg
        and abs_str == "1"
        and len(all_parts) == 1
        and len(poly_parts) == 1
        and all_parts[0].startswith("(")
        and all_parts[0].endswith(")")
        and f"){power_op}" not in all_parts[0]
    ):
        return all_parts[0][1:-1]

    joined = "*".join(all_parts)
    if abs_str == "1":
        return f"-{joined}" if neg else joined
    prefix = f"-{abs_str}" if neg else abs_str
    return f"{prefix}*{joined}"


def _format_content_factored(
    cd: Dict[Tuple[int, ...], Any],
    param_names: Sequence[str],
    power_op: str = "**",
) -> str:
    """Fast O(terms) content + monomial-GCD factoring for an integer polynomial dict.

    Pulls out the integer GCD, common monomial powers (e.g. ``a^4*b^2``), and
    leading sign without performing expensive multivariate algebraic factorization.
    """
    if not cd:
        return "0"
    if len(cd) == 1:
        return _poly_dict_to_str(cd, param_names, power_op=power_op)

    n_params = len(param_names)
    items = list(cd.items())
    g = 0
    for _, c in items:
        g = math.gcd(g, abs(int(c)))
        if g == 1:
            break
    if g == 0:
        return "0"

    min_exps = [min(exps[i] for exps, _ in items) for i in range(n_params)]
    has_mon = any(e > 0 for e in min_exps)

    lead_exps = max(cd.keys(), key=lambda e: (sum(e), e))
    lead_neg = int(cd[lead_exps]) < 0
    sign = -1 if lead_neg else 1

    if g == 1 and not has_mon and not lead_neg:
        return _poly_dict_to_str(cd, param_names, power_op=power_op)

    reduced = {
        tuple(exps[i] - min_exps[i] for i in range(n_params)): (int(c) // g) * sign
        for exps, c in items
    }
    inner = _poly_dict_to_str(reduced, param_names, power_op=power_op)

    mon_parts: List[str] = []
    for name, exp in zip(param_names, min_exps):
        if exp == 1:
            mon_parts.append(name)
        elif exp > 1:
            mon_parts.append(f"{name}{power_op}{exp}")

    prefix_parts: List[str] = []
    if g != 1:
        prefix_parts.append(str(g))
    prefix_parts.extend(mon_parts)

    if not prefix_parts:
        return f"-({inner})" if lead_neg else inner
    prefix = "*".join(prefix_parts)
    if lead_neg:
        prefix = f"-{prefix}"
    return f"{prefix}*({inner})"


def _canonical_cell_key(
    cd: Dict[Tuple[int, ...], Any],
) -> Tuple[int, Tuple[Tuple[Tuple[int, ...], int], ...]]:
    """Sign-normalized hashable key for caching polynomial factorizations across identical cells."""
    items = sorted(cd.items())
    first_coeff = int(items[0][1])
    sign = -1 if first_coeff < 0 else 1
    if sign == -1:
        norm = tuple((exps, -int(c)) for exps, c in items)
    else:
        norm = tuple((exps, int(c)) for exps, c in items)
    return sign, norm


def _packed_pmul_add(
    acc: Dict[int, int],
    a: Dict[int, int],
    b: Dict[int, int],
    sign: int,
) -> None:
    """In-place ``acc += sign * (a * b)`` on packed-exponent integer polynomial dicts."""
    if not a or not b:
        return
    if len(a) > len(b):
        a, b = b, a
    b_items = list(b.items())
    if sign == 1:
        for ka, va in a.items():
            for kb, vb in b_items:
                k = ka + kb
                if k in acc:
                    acc[k] += va * vb
                else:
                    acc[k] = va * vb
    else:
        for ka, va in a.items():
            for kb, vb in b_items:
                k = ka + kb
                if k in acc:
                    acc[k] -= va * vb
                else:
                    acc[k] = -(va * vb)


def _det_packed_int_poly(
    dm: DomainMatrix,
    progress_cb: Optional[ProgressCallback] = None,
) -> Tuple[Dict[int, int], List[int], Any]:
    """Fast packed-exponent integer-dict Gentleman-Johnson determinant over ``ZZ[...]``.

    Packing all exponent tuples into a single Python ``int`` eliminates millions of tuple
    allocations and gives a ~5x speedup on large multivariate polynomial systems such as PDE.

    Returns ``(det_dict, radices, ring)``.
    """
    n = dm.shape[0]
    ring = dm.domain.ring
    k_vars = len(ring.symbols)

    if n == 0:
        return {0: 1}, [1] * k_vars, ring

    row_max = [[0] * k_vars for _ in range(n)]
    row_weights: List[Tuple[int, int, int]] = []
    for r in range(n):
        nnz = 0
        terms = 0
        for c in range(n):
            el = dm[r, c].element
            if el:
                nnz += 1
                terms += len(el)
                for exps in el.keys():
                    for i, e in enumerate(exps):
                        if e > row_max[r][i]:
                            row_max[r][i] = e
        row_weights.append((nnz, terms, r))

    radices = [sum(row_max[r][i] for r in range(n)) + 1 for i in range(k_vars)]
    strides: List[int] = []
    stride = 1
    for rad in radices:
        strides.append(stride)
        stride *= rad

    enc: List[List[Dict[int, int]]] = [[{} for _ in range(n)] for _ in range(n)]
    for r in range(n):
        for c in range(n):
            el = dm[r, c].element
            if el:
                d: Dict[int, int] = {}
                for exps, coeff in el.items():
                    key = 0
                    for e, st in zip(exps, strides):
                        if e:
                            key += e * st
                    d[key] = int(coeff)
                enc[r][c] = d

    row_weights.sort(key=lambda t: (t[0], t[1]))
    row_order = [t[2] for t in row_weights]
    inversions = sum(
        1 for i in range(n) for j in range(i + 1, n) if row_order[i] > row_order[j]
    )

    if progress_cb is not None:
        row_desc = ", ".join(
            f"row {r} ({sum(len(enc[r][c]) for c in range(n))} terms)"
            for r in row_order
        )
        _emit_progress(progress_cb, f"Determinant row order (sparsest first): {row_desc}")

    minors: Dict[Tuple[int, ...], Dict[int, int]] = {(): {0: 1}}
    t_det_start = time.perf_counter()

    for step_idx, r in enumerate(row_order, start=1):
        t_step = time.perf_counter()
        row = enc[r]

        # Estimate total term-products for this row step
        step_ops = 0
        tasks: List[Tuple[Tuple[int, ...], int, int, Dict[int, int], Dict[int, int]]] = []
        for cols, m_dict in minors.items():
            for c in range(n):
                e_dict = row[c]
                if not e_dict or c in cols:
                    continue
                pos = sum(1 for x in cols if x > c)
                new_cols = tuple(sorted(cols + (c,)))
                sign = -1 if (pos % 2) else 1
                step_ops += len(m_dict) * len(e_dict)
                tasks.append((new_cols, c, sign, m_dict, e_dict))

        # Rough empirical rate for packed-int pmul in Python 3.11 (~2.5M term-products/sec)
        if progress_cb is not None and step_ops >= 1_000_000:
            est_sec = step_ops / 2_500_000.0
            _emit_progress(
                progress_cb,
                f"  Row {step_idx}/{n}: ~{step_ops / 1e6:.1f}M term-products across "
                f"{len(tasks)} minor multiplications (est. ~{est_sec:.1f}s)...",
            )

        new_minors: Dict[Tuple[int, ...], Dict[int, int]] = {}
        done_ops = 0
        last_log = t_step
        for t_i, (new_cols, _c, sign, m_dict, e_dict) in enumerate(tasks, start=1):
            acc = new_minors.get(new_cols)
            if acc is None:
                acc = {}
                new_minors[new_cols] = acc
            _packed_pmul_add(acc, m_dict, e_dict, sign)
            done_ops += len(m_dict) * len(e_dict)

            now = time.perf_counter()
            if (
                progress_cb is not None
                and step_ops >= 2_000_000
                and t_i < len(tasks)
                and (now - last_log) >= 2.0
            ):
                elapsed = now - t_step
                eta = (elapsed * (step_ops - done_ops) / done_ops) if done_ops > 0 else 0.0
                pct = 100.0 * done_ops / step_ops
                _emit_progress(
                    progress_cb,
                    f"    Row {step_idx}/{n} progress: {t_i}/{len(tasks)} products "
                    f"({pct:.0f}%), elapsed {elapsed:.1f}s, ETA ~{eta:.1f}s",
                )
                last_log = now

        minors = {
            k: {mk: mv for mk, mv in v.items() if mv}
            for k, v in new_minors.items()
        }
        minors = {k: v for k, v in minors.items() if v}

        if progress_cb is not None:
            max_terms = max((len(v) for v in minors.values()), default=0)
            _emit_progress(
                progress_cb,
                f"  Row {step_idx}/{n} done in {time.perf_counter() - t_step:.2f}s "
                f"({len(minors)} active minors, max {max_terms:,} terms)",
            )

    det_dict = minors.get(tuple(range(n)), {})
    if inversions % 2 and det_dict:
        det_dict = {k: -v for k, v in det_dict.items()}

    if progress_cb is not None:
        _emit_progress(
            progress_cb,
            f"Determinant complete: {len(det_dict):,} terms in "
            f"{time.perf_counter() - t_det_start:.2f}s",
        )
    return det_dict, radices, ring


def _unpack_packed_poly(det_dict: Dict[int, int], radices: Sequence[int], ring: Any) -> Any:
    """Convert a packed-integer polynomial dict back into a SymPy ``PolyElement``."""
    if not det_dict:
        return ring.zero
    unpacked: Dict[Tuple[int, ...], Any] = {}
    for key, coeff in det_dict.items():
        if coeff == 0:
            continue
        rem = key
        exps: List[int] = []
        for rad in radices:
            rem, e = divmod(rem, rad)
            exps.append(e)
        unpacked[tuple(exps)] = coeff
    return ring.from_dict(unpacked)


def _det_gentleman_johnson(
    dm: DomainMatrix,
    progress_cb: Optional[ProgressCallback] = None,
) -> object:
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
    inversions = 0
    for i in range(n):
        for j in range(i + 1, n):
            if row_order[i] > row_order[j]:
                inversions += 1

    minors: Dict[Tuple[int, ...], object] = {(): one}
    for step_idx, r in enumerate(row_order, start=1):
        t_step = time.perf_counter()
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
        if progress_cb is not None:
            _emit_progress(
                progress_cb,
                f"  Row {step_idx}/{n} done in {time.perf_counter() - t_step:.2f}s "
                f"({len(minors)} active minors)",
            )

    det_val = minors.get(tuple(range(n)), zero)
    if inversions % 2 and det_val != zero:
        det_val = -det_val
    return det_val


def _domain_determinant(
    mat: sp.Matrix,
    progress_cb: Optional[ProgressCallback] = None,
) -> Tuple[object, Optional[object]]:
    """Compute determinant in a SymPy DomainMatrix, returning ``(det_elem, domain)``."""
    n = mat.rows
    if n == 0:
        return sp.S.One, None
    if n == 1:
        return sp.expand(mat[0, 0]), None

    try:
        dm = DomainMatrix.from_Matrix(mat)
        if dm.domain.is_Poly and n <= 12:
            if dm.domain.ring.domain == sp.ZZ:
                det_dict, radices, ring = _det_packed_int_poly(dm, progress_cb=progress_cb)
                det_elem = _unpack_packed_poly(det_dict, radices, ring)
            else:
                det_elem = _det_gentleman_johnson(dm, progress_cb=progress_cb)
        else:
            det_elem = dm.det()
        return det_elem, dm.domain
    except Exception:
        return sp.expand(mat.det(method="bareiss")), None


def _fast_poly_determinant(mat: sp.Matrix) -> sp.Expr:
    """Compute exact determinant of a polynomial matrix using SymPy's DomainMatrix.

    Uses polynomial-ring arithmetic (packed-exponent Gentleman-Johnson minor expansion
    for n <= 12, Bareiss/DomainMatrix otherwise), which is dramatically faster than
    symbolic ``Matrix.det()`` on multivariate polynomials.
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
    progress_cb: Optional[ProgressCallback] = None,
) -> Tuple[sp.Matrix, List[sp.Expr], List[sp.Expr]]:
    """Compute the Dixon matrix for ``pols`` eliminating ``variables``.

    Returns ``(matrix, row_headers, col_headers)``.
    """
    vars_list = _normalize_vars(variables)
    cm, new_vars = cancelation_div_matrix(pols, vars_list)
    det_elem, domain = _domain_determinant(cm, progress_cb=progress_cb)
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


def dixon_matrix_sparse(
    pols: Sequence[sp.Expr],
    variables: Sequence[Union[str, sp.Symbol]],
    row_order: str = "tdeg",
    col_order: str = "tdeg",
    factor_entries: bool = True,
    factor_mode: Optional[str] = None,
    power_op: str = "**",
    progress_cb: Optional[ProgressCallback] = None,
    auto_factor_threshold: int = 1000,
) -> Tuple[Tuple[int, int], List[str], List[str], List[Dict[str, Any]]]:
    """Fast direct pipeline computing the sparse Dixon matrix with formatted string entries.

    Bypasses SymPy ``Expr`` tree construction and ``sp.factor`` overhead by operating
    directly in the polynomial ring (packed-exponent determinant + direct ring
    formatting + sign-normalized deduplicated ``PolyElement.factor_list()``).

    ``factor_mode`` controls entry factoring:
      - ``'auto'``: full algebraic factoring when ``nonzeros <= auto_factor_threshold``,
        fast ``'content'`` (integer + monomial GCD) factoring otherwise.
      - ``'full'``: full multivariate polynomial factorization for every entry.
      - ``'content'``: fast integer GCD and monomial factor extraction only.
      - ``'none'``: expanded polynomial strings without factoring.

    Returns ``((n_rows, n_cols), row_header_strs, col_header_strs, entries)`` where each
    entry is ``{"row": r, "col": c, "value": str}`` (0-based).
    """
    if factor_mode is None:
        resolved_mode = "auto" if factor_entries else "none"
    else:
        resolved_mode = factor_mode.lower()
        if resolved_mode not in ("auto", "full", "content", "none"):
            raise ValueError(
                f"factor_mode must be 'auto', 'full', 'content', or 'none', got {factor_mode!r}"
            )

    vars_list = _normalize_vars(variables)
    n_pols = len(pols)

    t0 = time.perf_counter()
    _emit_progress(
        progress_cb,
        f"[2/5] Building {n_pols}x{n_pols} divided cancellation matrix...",
    )
    cm, new_vars = cancelation_div_matrix(pols, vars_list)
    _emit_progress(
        progress_cb,
        f"      Divided cancellation matrix built in {time.perf_counter() - t0:.2f}s",
    )

    t_dm = time.perf_counter()
    _emit_progress(progress_cb, "[3/5] Computing Dixon polynomial determinant...")
    try:
        dm = DomainMatrix.from_Matrix(cm)
    except Exception:
        dm = None

    if dm is None or not dm.domain.is_Poly:
        # Fallback to symbolic Matrix path for unusual non-polynomial domains
        det_elem, domain = _domain_determinant(cm, progress_cb=progress_cb)
        dix_pol = sp.expand(domain.to_sympy(det_elem) if domain is not None else det_elem)
        mat, row_h, col_h = polynomial_to_matrix(
            dix_pol, new_vars, vars_list, row_order=row_order, col_order=col_order
        )
        entries: List[Dict[str, Any]] = []
        for r in range(mat.rows):
            for c in range(mat.cols):
                v = mat[r, c]
                if v != 0:
                    s = str(sp.factor(v) if factor_entries else v)
                    if power_op != "**":
                        s = s.replace("**", power_op)
                    entries.append({"row": r, "col": c, "value": s})
        r_strs = [str(h).replace("**", power_op) if power_op != "**" else str(h) for h in row_h]
        c_strs = [str(h).replace("**", power_op) if power_op != "**" else str(h) for h in col_h]
        return mat.shape, r_strs, c_strs, entries

    _emit_progress(
        progress_cb,
        f"      Converted to polynomial ring {dm.domain} in {time.perf_counter() - t_dm:.2f}s",
    )

    ring = dm.domain.ring
    base_dom = ring.domain
    ring_syms = list(ring.symbols)
    sym_to_idx = {sym: idx for idx, sym in enumerate(ring_syms)}

    row_indices = [sym_to_idx.get(v) for v in new_vars]
    col_indices = [sym_to_idx.get(v) for v in vars_list]
    used_indices = {idx for idx in row_indices + col_indices if idx is not None}
    param_indices = [idx for idx in range(len(ring_syms)) if idx not in used_indices]
    param_syms = [ring_syms[idx] for idx in param_indices]
    param_names = [s.name for s in param_syms]
    param_ring = sp.polys.rings.ring(param_syms, base_dom)[0] if param_syms else None

    use_packed = (base_dom == sp.ZZ) and (dm.shape[0] <= 12)
    cell_dicts: Dict[Tuple[Tuple[int, ...], Tuple[int, ...]], Dict[Tuple[int, ...], Any]] = {}
    cell_scalars: Dict[Tuple[Tuple[int, ...], Tuple[int, ...]], Any] = {}
    row_exps_set = set()
    col_exps_set = set()

    if use_packed:
        det_dict, radices, _ = _det_packed_int_poly(dm, progress_cb=progress_cb)
        if not det_dict:
            return (0, 0), [], [], []

        t_unpack = time.perf_counter()
        _emit_progress(
            progress_cb,
            f"[4/5] Unpacking {len(det_dict):,} terms into sparse Dixon matrix...",
        )
        for key, coeff in det_dict.items():
            if coeff == 0:
                continue
            rem = key
            full_exps: List[int] = []
            for rad in radices:
                rem, e = divmod(rem, rad)
                full_exps.append(e)
            r_exps = tuple(full_exps[i] if i is not None else 0 for i in row_indices)
            c_exps = tuple(full_exps[i] if i is not None else 0 for i in col_indices)
            row_exps_set.add(r_exps)
            col_exps_set.add(c_exps)
            ckey = (r_exps, c_exps)
            if param_ring is not None:
                p_exps = tuple(full_exps[i] for i in param_indices)
                cd = cell_dicts.get(ckey)
                if cd is None:
                    cell_dicts[ckey] = {p_exps: coeff}
                else:
                    cd[p_exps] = cd.get(p_exps, 0) + coeff
            else:
                cell_scalars[ckey] = cell_scalars.get(ckey, 0) + coeff
    else:
        if dm.shape[0] <= 12:
            det_elem = _det_gentleman_johnson(dm, progress_cb=progress_cb)
        else:
            det_elem = dm.det()
        if det_elem == dm.domain.zero:
            return (0, 0), [], [], []

        t_unpack = time.perf_counter()
        _emit_progress(
            progress_cb,
            f"[4/5] Unpacking {len(det_elem):,} terms into sparse Dixon matrix...",
        )
        for full_exps, coeff in det_elem.items():
            if coeff == base_dom.zero:
                continue
            r_exps = tuple(full_exps[i] if i is not None else 0 for i in row_indices)
            c_exps = tuple(full_exps[i] if i is not None else 0 for i in col_indices)
            row_exps_set.add(r_exps)
            col_exps_set.add(c_exps)
            ckey = (r_exps, c_exps)
            if param_ring is not None:
                p_exps = tuple(full_exps[i] for i in param_indices)
                cd = cell_dicts.get(ckey)
                if cd is None:
                    cell_dicts[ckey] = {p_exps: coeff}
                else:
                    cd[p_exps] = cd.get(p_exps, base_dom.zero) + coeff
            else:
                cell_scalars[ckey] = cell_scalars.get(ckey, base_dom.zero) + coeff

    def _exps_to_mon(exps: Tuple[int, ...], syms: Sequence[sp.Symbol]) -> sp.Expr:
        mon = sp.S.One
        for sym, exp in zip(syms, exps):
            if exp:
                mon = mon * (sym ** exp)
        return mon

    row_mon_to_exps = {_exps_to_mon(e, new_vars): e for e in row_exps_set}
    col_mon_to_exps = {_exps_to_mon(e, vars_list): e for e in col_exps_set}

    row_headers = sort_monomials(row_mon_to_exps.keys(), new_vars, order=row_order)
    col_headers = sort_monomials(col_mon_to_exps.keys(), vars_list, order=col_order)
    row_exps_ordered = [row_mon_to_exps[m] for m in row_headers]
    col_exps_ordered = [col_mon_to_exps[m] for m in col_headers]

    n_rows = len(row_headers)
    n_cols = len(col_headers)
    n_nonzeros = len(cell_dicts) if param_ring is not None else len(cell_scalars)
    density = (n_nonzeros * 100.0 / (n_rows * n_cols)) if (n_rows * n_cols) else 0.0
    _emit_progress(
        progress_cb,
        f"      Unpacked {n_rows}x{n_cols} matrix ({n_nonzeros:,} nonzeros, {density:.2f}% dense) "
        f"in {time.perf_counter() - t_unpack:.2f}s",
    )

    # Resolve effective factoring mode based on matrix size
    effective_factor_mode = resolved_mode
    if resolved_mode == "auto":
        if n_nonzeros <= auto_factor_threshold:
            effective_factor_mode = "full"
        else:
            effective_factor_mode = "content"
            _emit_progress(
                progress_cb,
                f"      Auto factor mode: {n_nonzeros:,} nonzeros > {auto_factor_threshold:,}; "
                f"using fast 'content' factoring (integer & monomial GCD). "
                f"Pass --factor full for complete algebraic factoring.",
            )

    # Format (and optionally factor) nonzero entries directly in the parameter ring
    t_fmt = time.perf_counter()
    formatted_entries: List[Dict[str, Any]] = []
    factor_cache: Dict[
        Tuple[Tuple[Tuple[int, ...], int], ...], Tuple[Any, List[Tuple[Any, int]]]
    ] = {}
    cache_hits = 0
    processed = 0
    last_log = t_fmt

    if effective_factor_mode == "full" and param_ring is not None and n_nonzeros >= 200:
        _emit_progress(
            progress_cb,
            f"      Full factoring {n_nonzeros:,} polynomial entries in {param_ring.domain}{param_names} "
            f"(use --factor content or --no-factor for faster output)...",
        )

    for r_i, r_e in enumerate(row_exps_ordered):
        for c_i, c_e in enumerate(col_exps_ordered):
            ckey = (r_e, c_e)
            if param_ring is not None:
                cd = cell_dicts.get(ckey)
                if not cd:
                    continue
                if effective_factor_mode == "full":
                    if base_dom == sp.ZZ:
                        sign, norm_key = _canonical_cell_key(cd)
                        cached = factor_cache.get(norm_key)
                        if cached is not None:
                            cache_hits += 1
                            base_c, facs = cached
                            val_str = _format_ring_factor_list(
                                sign * base_c, facs, param_names, power_op=power_op
                            )
                        else:
                            norm_dict = dict(norm_key)
                            base_c, facs = param_ring.from_dict(norm_dict).factor_list()
                            factor_cache[norm_key] = (base_c, facs)
                            val_str = _format_ring_factor_list(
                                sign * base_c, facs, param_names, power_op=power_op
                            )
                    else:
                        base_c, facs = param_ring.from_dict(cd).factor_list()
                        val_str = _format_ring_factor_list(
                            base_c, facs, param_names, power_op=power_op
                        )
                elif effective_factor_mode == "content" and base_dom == sp.ZZ:
                    val_str = _format_content_factored(cd, param_names, power_op=power_op)
                else:
                    val_str = _poly_dict_to_str(cd, param_names, power_op=power_op)
                formatted_entries.append({"row": r_i, "col": c_i, "value": val_str})
            else:
                val = cell_scalars.get(ckey)
                if val is None or val == 0:
                    continue
                neg, abs_str = _format_scalar(val)
                if abs_str.startswith("(") and abs_str.endswith(")"):
                    abs_str = abs_str[1:-1]
                val_str = f"-{abs_str}" if neg else abs_str
                formatted_entries.append({"row": r_i, "col": c_i, "value": val_str})

            processed += 1
            if (
                progress_cb is not None
                and effective_factor_mode == "full"
                and n_nonzeros >= 200
            ):
                now = time.perf_counter()
                if (now - last_log) >= 2.0 and processed < n_nonzeros:
                    elapsed = now - t_fmt
                    rate = processed / elapsed if elapsed > 0 else 0.0
                    eta = (n_nonzeros - processed) / rate if rate > 0 else 0.0
                    pct = 100.0 * processed / n_nonzeros
                    _emit_progress(
                        progress_cb,
                        f"      Factoring progress: {processed:,}/{n_nonzeros:,} ({pct:.1f}%, "
                        f"{cache_hits:,} cache hits) - elapsed {elapsed:.1f}s, ETA ~{eta:.1f}s",
                    )
                    last_log = now

    if progress_cb is not None:
        if effective_factor_mode == "full" and param_ring is not None:
            _emit_progress(
                progress_cb,
                f"      Formatted & fully factored {n_nonzeros:,} entries "
                f"({len(factor_cache):,} unique, {cache_hits:,} cache hits) "
                f"in {time.perf_counter() - t_fmt:.2f}s",
            )
        elif effective_factor_mode == "content" and param_ring is not None:
            _emit_progress(
                progress_cb,
                f"      Content-factored & formatted {n_nonzeros:,} entries "
                f"in {time.perf_counter() - t_fmt:.2f}s",
            )
        else:
            _emit_progress(
                progress_cb,
                f"      Formatted {n_nonzeros:,} entries in {time.perf_counter() - t_fmt:.2f}s",
            )

    r_strs = [str(h).replace("**", power_op) if power_op != "**" else str(h) for h in row_headers]
    c_strs = [str(h).replace("**", power_op) if power_op != "**" else str(h) for h in col_headers]
    return (n_rows, n_cols), r_strs, c_strs, formatted_entries


def _is_simple_coeff(coeff: sp.Expr) -> bool:
    """Return True if ``coeff`` is a constant, single symbol, or negated single symbol."""
    if coeff.is_Integer or coeff.is_Rational or isinstance(coeff, sp.Symbol):
        return True
    if coeff.is_Mul and len(coeff.args) == 2:
        a0, a1 = coeff.args
        if (a0 == -1 and isinstance(a1, sp.Symbol)) or (
            a1 == -1 and isinstance(a0, sp.Symbol)
        ):
            return True
    return False


def _next_safe_symbol(prefix: str, forbidden: set, counter: List[int]) -> sp.Symbol:
    reserved = {"table", "array", "det"}
    while True:
        name = f"{prefix}{counter[0]}"
        counter[0] += 1
        if name not in forbidden and name not in reserved:
            forbidden.add(name)
            return sp.Symbol(name)


def abstract_coefficients(
    pols: Sequence[sp.Expr],
    variables: Sequence[Union[str, sp.Symbol]],
    parameters: Optional[Sequence[Union[str, sp.Symbol]]] = None,
    prefix: str = "c",
    power_op: str = "**",
) -> Tuple[List[sp.Expr], List[Dict[str, str]], List[sp.Symbol]]:
    """Replace compound parameter coefficients of monomials in ``pols`` with temporary symbols.

    Sign-canonical deduplication ensures ``expr`` and ``-expr`` share a single symbol.
    Simple coefficients (integers, rationals, single symbols, or ``-symbol``) are kept as-is.

    Returns ``(abstracted_pols, definitions, coeff_symbols)`` where each entry of
    ``definitions`` is ``{"symbol": name, "expression": expr_str}``.
    """
    vars_list = _normalize_vars(variables)
    pols_list = [sp.sympify(p) for p in pols]
    new_vars = _prepare_new_vars(vars_list)

    forbidden = {v.name for v in vars_list} | {v.name for v in new_vars}
    if parameters is not None:
        forbidden.update(_normalize_vars(parameters)[i].name for i in range(len(parameters)))
    for p in pols_list:
        forbidden.update(s.name for s in p.free_symbols)

    counter = [0]
    expr_to_sym: Dict[sp.Expr, sp.Symbol] = {}
    definitions: List[Dict[str, str]] = []
    coeff_syms: List[sp.Symbol] = []
    new_pols: List[sp.Expr] = []

    for pol in pols_list:
        terms = poly_terms_dict(sp.expand(pol), vars_list)
        acc = sp.S.Zero
        for mon, coeff in terms.items():
            coeff_exp = sp.expand(coeff)
            if _is_simple_coeff(coeff_exp):
                acc = acc + coeff_exp * mon
                continue

            if coeff_exp in expr_to_sym:
                sym = expr_to_sym[coeff_exp]
                acc = acc + sym * mon
                continue

            neg_exp = sp.expand(-coeff_exp)
            if neg_exp in expr_to_sym:
                sym = expr_to_sym[neg_exp]
                acc = acc - sym * mon
                continue

            sym = _next_safe_symbol(prefix, forbidden, counter)
            expr_to_sym[coeff_exp] = sym
            coeff_syms.append(sym)
            expr_s = str(coeff_exp)
            if power_op != "**":
                expr_s = expr_s.replace("**", power_op)
            definitions.append({"symbol": sym.name, "expression": expr_s})
            acc = acc + sym * mon
        new_pols.append(acc)

    return new_pols, definitions, coeff_syms


def dixon_matrix_coeff_sparse(
    pols: Sequence[sp.Expr],
    variables: Sequence[Union[str, sp.Symbol]],
    parameters: Optional[Sequence[Union[str, sp.Symbol]]] = None,
    row_order: str = "tdeg",
    col_order: str = "tdeg",
    factor_mode: str = "auto",
    power_op: str = "**",
    progress_cb: Optional[ProgressCallback] = None,
) -> Tuple[Tuple[int, int], List[str], List[str], List[Dict[str, Any]], List[Dict[str, str]]]:
    """Compute the Dixon matrix after abstracting compound monomial coefficients into ``c0, c1, ...``.

    Dramatically reduces symbolic blowup when polynomials have multi-term parameter coefficients
    (such as ``StewartPlatform7x7``).

    Returns ``(shape, row_headers, col_headers, entries, definitions)``.
    """
    t0 = time.perf_counter()
    abs_pols, definitions, _ = abstract_coefficients(
        pols, variables, parameters=parameters, prefix="c", power_op=power_op
    )
    _emit_progress(
        progress_cb,
        f"      Coefficient abstraction: {len(definitions)} compound coefficient symbol(s) "
        f"created in {time.perf_counter() - t0:.2f}s",
    )
    shape, r_strs, c_strs, entries = dixon_matrix_sparse(
        abs_pols,
        variables,
        row_order=row_order,
        col_order=col_order,
        factor_mode=factor_mode,
        power_op=power_op,
        progress_cb=progress_cb,
    )
    return shape, r_strs, c_strs, entries, definitions


def _eval_expr_mod_prime(expr: sp.Expr, subst: Dict[sp.Symbol, int], mod: int) -> int:
    """Evaluate a polynomial/rational SymPy expression modulo prime ``mod``."""
    val = expr.subs(subst)
    if val.is_Integer:
        return int(val) % mod
    if val.is_Rational:
        return (int(val.p) * pow(int(val.q), mod - 2, mod)) % mod
    return int(sp.Integer(val)) % mod


def _format_linear_lambda_cell(
    terms: Sequence[Tuple[int, int]],
    lam_names: Sequence[str],
) -> str:
    """Format a linear combination ``[(lam_idx, int_coeff), ...]`` as a clean expression string."""
    parts: List[str] = []
    for lam_idx, coeff in sorted(terms, key=lambda t: t[0]):
        if coeff == 0:
            continue
        neg = coeff < 0
        ac = -coeff if neg else coeff
        name = lam_names[lam_idx]
        body = name if ac == 1 else f"{ac}*{name}"
        if not parts:
            parts.append(f"-{body}" if neg else body)
        else:
            parts.append((" - " if neg else " + ") + body)
    return "".join(parts) if parts else "0"


def dixon_matrix_lambda_sparse(
    pols: Sequence[sp.Expr],
    variables: Sequence[Union[str, sp.Symbol]],
    parameters: Optional[Sequence[Union[str, sp.Symbol]]] = None,
    row_order: str = "tdeg",
    col_order: str = "tdeg",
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
    """Compute the Cauchy-Binet Lambda Dixon matrix using incremental column-DFS pruning.

    Decomposes the ``(n+1) x (n+1)`` divided cancellation matrix as ``M_div * F^T`` where
    ``F`` is the ``(n+1) x M`` coefficient matrix and ``M_div`` is pure-monomial (parameter-free).
    By Cauchy-Binet:
        ``Delta(x, x') = sum_{|I|=n+1} det(F[:, I]) * det(M_div[:, I])``

    Each active maximal minor ``det(F[:, I])`` is kept unexpanded as a bracket symbol
    ``lam0, lam1, ...``, avoiding both parameter-product and permutation blowups (e.g.
    solving generic 37-parameter ``StewartPlatform7x7`` in ~6 seconds).

    Returns ``(shape, row_headers, col_headers, entries, definitions, lambda_minors_info)``.
    """
    mod = (1 << 61) - 1
    vars_list = _normalize_vars(variables)
    pols_list = [sp.sympify(p) for p in pols]
    _validate_system(pols_list, vars_list)

    n_pols = len(pols_list)
    new_vars = _prepare_new_vars(vars_list)

    t0 = time.perf_counter()
    _emit_progress(
        progress_cb,
        f"[2/5] Building {n_pols}-equation coefficient matrix F and monomial cancellation matrix...",
    )
    abs_pols, definitions, coeff_syms = abstract_coefficients(
        pols_list, vars_list, parameters=parameters, prefix="c", power_op=power_op
    )
    F, _, fcol_h = construct_dialytic_matrix(
        [[sp.S.One] for _ in range(n_pols)], abs_pols, vars_list, order="tdeg"
    )
    n_mons = len(fcol_h)

    # Build pure-monomial divided cancellation matrix M_div (n_pols x n_mons)
    m_rows: List[List[sp.Expr]] = [list(fcol_h)]
    for i in range(1, n_pols):
        v, v_ = vars_list[i - 1], new_vars[i - 1]
        m_rows.append([m.subs(v, v_) for m in m_rows[-1]])
    for i in range(n_pols - 1, 0, -1):
        v, v_ = vars_list[i - 1], new_vars[i - 1]
        m_rows[i] = [
            _exact_divided_difference(m_rows[i - 1][c], m_rows[i][c], v, v_)
            for c in range(n_mons)
        ]

    _emit_progress(
        progress_cb,
        f"      Built {n_pols}x{n_mons} coefficient matrix F ({len(definitions)} coeff defs) "
        f"and monomial M_div in {time.perf_counter() - t0:.2f}s",
    )

    # Prime specialization mod (2^61 - 1) for incremental linear-independence pruning
    t_dfs = time.perf_counter()
    _emit_progress(
        progress_cb,
        f"[3/5] Running Cauchy-Binet DFS over {math.comb(n_mons, n_pols):,} "
        f"{n_pols}-subsets of {n_mons} monomials...",
    )

    all_param_syms = sorted(
        (set().union(*(p.free_symbols for p in pols_list)) - set(vars_list))
        | (set(_normalize_vars(parameters)) if parameters else set()),
        key=lambda s: s.name,
    )
    sub_p: Dict[sp.Symbol, int] = {}
    prime = 137
    for sym in all_param_syms:
        prime = int(sp.nextprime(prime))
        sub_p[sym] = prime

    # Evaluate abstracted coefficient symbols in order using exact mod arithmetic
    sym_table_p = {s.name: s for s in all_param_syms}
    for defn in definitions:
        c_sym = sp.Symbol(defn["symbol"])
        orig_expr = sp.sympify(defn["expression"].replace("^", "**"), locals=sym_table_p)
        sub_p[c_sym] = _eval_expr_mod_prime(orig_expr, sub_p, mod)
        sym_table_p[c_sym.name] = c_sym

    F_cols_num: List[List[int]] = [
        [_eval_expr_mod_prime(F[r, c], sub_p, mod) for r in range(n_pols)]
        for c in range(n_mons)
    ]

    sub_v: Dict[sp.Symbol, int] = {}
    for sym in vars_list + new_vars:
        prime = int(sp.nextprime(prime))
        sub_v[sym] = prime
    M_cols_num: List[List[int]] = [
        [_eval_expr_mod_prime(m_rows[r][c], sub_v, mod) for r in range(n_pols)]
        for c in range(n_mons)
    ]

    # Encode M_div entries as packed-exponent integer polynomial dicts in (new_vars + vars)
    all_v = list(new_vars) + list(vars_list)
    col_degs = [0] * len(all_v)
    raw_m_polys: List[List[Optional[Dict[Tuple[int, ...], int]]]] = [
        [None] * n_mons for _ in range(n_pols)
    ]
    for r in range(n_pols):
        for c in range(n_mons):
            e = m_rows[r][c]
            if e == 0:
                continue
            poly_d = sp.Poly(e, *all_v).as_dict()
            int_d = {exps: int(val) for exps, val in poly_d.items() if val != 0}
            raw_m_polys[r][c] = int_d
            for exps in int_d.keys():
                for k, ex in enumerate(exps):
                    if ex > col_degs[k]:
                        col_degs[k] = ex

    radices = [d * n_pols + 1 for d in col_degs]
    strides: List[int] = []
    stride = 1
    for rad_i in radices:
        strides.append(stride)
        stride *= rad_i

    M_cols_poly: List[List[Dict[int, int]]] = [
        [{} for _ in range(n_pols)] for _ in range(n_mons)
    ]
    for r in range(n_pols):
        for c in range(n_mons):
            int_d = raw_m_polys[r][c]
            if not int_d:
                continue
            packed: Dict[int, int] = {}
            for exps, val in int_d.items():
                key = 0
                for ex, s_i in zip(exps, strides):
                    if ex:
                        key += ex * s_i
                packed[key] = val
            M_cols_poly[c][r] = packed

    def _add_basis_vec(
        basis: List[Tuple[int, List[int]]], vec: List[int]
    ) -> Optional[List[Tuple[int, List[int]]]]:
        v = vec[:]
        for piv_idx, bvec in basis:
            coeff = v[piv_idx]
            if coeff:
                for j in range(piv_idx, n_pols):
                    v[j] = (v[j] - coeff * bvec[j]) % mod
        for j in range(n_pols):
            if v[j]:
                inv = pow(v[j], mod - 2, mod)
                for k in range(j, n_pols):
                    v[k] = (v[k] * inv) % mod
                return basis + [(j, v)]
        return None

    # Precompute row-support bitmasks for both F and M_div to prune impossible branches
    f_row_masks = [
        sum(1 << c for c in range(n_mons) if F_cols_num[c][r] != 0)
        for r in range(n_pols)
    ]
    m_row_masks = [
        sum(1 << c for c in range(n_mons) if M_cols_num[c][r] != 0)
        for r in range(n_pols)
    ]
    all_row_masks = f_row_masks + m_row_masks
    suffix_masks = [0] * (n_mons + 1)
    for c in range(n_mons - 1, -1, -1):
        suffix_masks[c] = suffix_masks[c + 1] | (1 << c)

    active_cols_list: List[Tuple[int, ...]] = []
    cell_terms: Dict[int, List[Tuple[int, int]]] = {}
    full_rows_key = tuple(range(n_pols))
    last_log = [t_dfs]

    def _dfs(
        start: int,
        depth: int,
        chosen: Tuple[int, ...],
        mask: int,
        f_basis: List[Tuple[int, List[int]]],
        m_basis: List[Tuple[int, List[int]]],
        poly_minors: Dict[Tuple[int, ...], Dict[int, int]],
    ) -> None:
        rem = n_pols - depth
        if rem == 0:
            det_d = poly_minors.get(full_rows_key)
            if det_d:
                lam_idx = len(active_cols_list)
                active_cols_list.append(chosen)
                for k, v in det_d.items():
                    lst = cell_terms.get(k)
                    if lst is None:
                        cell_terms[k] = [(lam_idx, v)]
                    else:
                        lst.append((lam_idx, v))
                if progress_cb is not None and (lam_idx & 1023) == 0:
                    now = time.perf_counter()
                    if (now - last_log[0]) >= 2.0:
                        _emit_progress(
                            progress_cb,
                            f"      Cauchy-Binet DFS: {lam_idx:,} active minors found, "
                            f"{len(cell_terms):,} cells populated ({now - t_dfs:.1f}s)...",
                        )
                        last_log[0] = now
            return

        avail = mask | suffix_masks[start]
        for rm in all_row_masks:
            if (rm & avail) == 0:
                return

        for c in range(start, n_mons - rem + 1):
            nf = _add_basis_vec(f_basis, F_cols_num[c])
            if nf is None:
                continue
            nm = _add_basis_vec(m_basis, M_cols_num[c])
            if nm is None:
                continue

            col_p = M_cols_poly[c]
            new_pm: Dict[Tuple[int, ...], Dict[int, int]] = {}
            for rows_t, md in poly_minors.items():
                for r in range(n_pols):
                    ed = col_p[r]
                    if not ed or r in rows_t:
                        continue
                    pos = 0
                    for x in rows_t:
                        if x > r:
                            pos += 1
                    nr = tuple(sorted(rows_t + (r,)))
                    acc = new_pm.get(nr)
                    if acc is None:
                        acc = {}
                        new_pm[nr] = acc
                    if pos % 2:
                        for ka, va in md.items():
                            for kb, vb in ed.items():
                                k = ka + kb
                                acc[k] = acc.get(k, 0) - va * vb
                    else:
                        for ka, va in md.items():
                            for kb, vb in ed.items():
                                k = ka + kb
                                acc[k] = acc.get(k, 0) + va * vb

            new_pm = {
                rk: {k: v for k, v in d.items() if v} for rk, d in new_pm.items()
            }
            new_pm = {rk: d for rk, d in new_pm.items() if d}
            if not new_pm:
                continue

            _dfs(c + 1, depth + 1, chosen + (c,), mask | (1 << c), nf, nm, new_pm)

    _dfs(0, 0, (), 0, [], [], {(): {0: 1}})
    _emit_progress(
        progress_cb,
        f"      Cauchy-Binet DFS complete in {time.perf_counter() - t_dfs:.2f}s: "
        f"{len(active_cols_list):,} active minors, {len(cell_terms):,} nonzero cells",
    )

    if not cell_terms:
        empty_info = {
            "monomials": [
                str(m).replace("**", power_op) if power_op != "**" else str(m)
                for m in fcol_h
            ],
            "coeff_matrix_shape": [n_pols, n_mons],
            "coeff_matrix_entries": [],
            "minors": [],
        }
        return (0, 0), [], [], [], definitions, empty_info

    # Assign safe non-colliding names lam0, lam1, ...
    t_pack = time.perf_counter()
    _emit_progress(progress_cb, "[4/5] Assembling sparse Lambda Dixon matrix...")

    forbidden = (
        {v.name for v in vars_list}
        | {v.name for v in new_vars}
        | {s.name for s in all_param_syms}
        | {s.name for s in coeff_syms}
    )
    lam_counter = [0]
    lam_names = [
        _next_safe_symbol("lam", forbidden, lam_counter).name
        for _ in range(len(active_cols_list))
    ]

    # Unpack packed keys into (row_exps, col_exps) -> terms
    n_r = len(new_vars)
    cell_by_rc: Dict[Tuple[Tuple[int, ...], Tuple[int, ...]], List[Tuple[int, int]]] = {}
    row_exps_set = set()
    col_exps_set = set()

    for key, terms_list in cell_terms.items():
        rem = key
        full_exps: List[int] = []
        for rad_i in radices:
            rem, e = divmod(rem, rad_i)
            full_exps.append(e)
        r_exps = tuple(full_exps[:n_r])
        c_exps = tuple(full_exps[n_r:])
        row_exps_set.add(r_exps)
        col_exps_set.add(c_exps)
        cell_by_rc[(r_exps, c_exps)] = terms_list

    def _exps_to_mon(exps: Tuple[int, ...], syms: Sequence[sp.Symbol]) -> sp.Expr:
        mon = sp.S.One
        for sym, exp in zip(syms, exps):
            if exp:
                mon = mon * (sym ** exp)
        return mon

    row_mon_to_exps = {_exps_to_mon(e, new_vars): e for e in row_exps_set}
    col_mon_to_exps = {_exps_to_mon(e, vars_list): e for e in col_exps_set}
    row_headers = sort_monomials(row_mon_to_exps.keys(), new_vars, order=row_order)
    col_headers = sort_monomials(col_mon_to_exps.keys(), vars_list, order=col_order)
    row_exps_ordered = [row_mon_to_exps[m] for m in row_headers]
    col_exps_ordered = [col_mon_to_exps[m] for m in col_headers]

    n_rows = len(row_headers)
    n_cols = len(col_headers)
    formatted_entries: List[Dict[str, Any]] = []
    for r_i, r_e in enumerate(row_exps_ordered):
        for c_i, c_e in enumerate(col_exps_ordered):
            t_list = cell_by_rc.get((r_e, c_e))
            if not t_list:
                continue
            formatted_entries.append(
                {
                    "row": r_i,
                    "col": c_i,
                    "value": _format_linear_lambda_cell(t_list, lam_names),
                }
            )

    # Serialize sparse coefficient matrix F and active minors
    coeff_matrix_entries: List[Dict[str, Any]] = []
    for r in range(n_pols):
        for c in range(n_mons):
            val = F[r, c]
            if val != 0:
                val_s = str(val)
                if power_op != "**":
                    val_s = val_s.replace("**", power_op)
                coeff_matrix_entries.append({"row": r, "col": c, "value": val_s})

    minors_list = [
        {"symbol": lam_names[idx], "cols": list(cols_t)}
        for idx, cols_t in enumerate(active_cols_list)
    ]

    lambda_minors_info: Dict[str, Any] = {
        "monomials": [
            str(m).replace("**", power_op) if power_op != "**" else str(m)
            for m in fcol_h
        ],
        "coeff_matrix_shape": [n_pols, n_mons],
        "coeff_matrix_entries": coeff_matrix_entries,
        "minors": minors_list,
    }

    density = (len(formatted_entries) * 100.0 / (n_rows * n_cols)) if (n_rows * n_cols) else 0.0
    _emit_progress(
        progress_cb,
        f"      Assembled {n_rows}x{n_cols} Lambda Dixon matrix "
        f"({len(formatted_entries):,} nonzeros, {density:.2f}% dense, "
        f"{len(minors_list):,} active minors) in {time.perf_counter() - t_pack:.2f}s",
    )

    r_strs = [str(h).replace("**", power_op) if power_op != "**" else str(h) for h in row_headers]
    c_strs = [str(h).replace("**", power_op) if power_op != "**" else str(h) for h in col_headers]
    return (
        (n_rows, n_cols),
        r_strs,
        c_strs,
        formatted_entries,
        definitions,
        lambda_minors_info,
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
