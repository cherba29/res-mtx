"""Dialytic (Sylvester-type) matrix construction using SymPy.

Port of ``lib/dialytic.mpl`` (Arthur D. Chtcherba, Dec 2003).
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Sequence, Tuple

import sympy as sp
from sympy.polys.orderings import monomial_key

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


def _collect_dialytic_rows(
    multipliers: Sequence[Sequence[sp.Expr]],
    pols: Sequence[sp.Expr],
    variables: Sequence[sp.Symbol],
    order: str = "plex",
    groupby: str = "polynomial",
    collect_entries: bool = True,
) -> Tuple[List[sp.Expr], List[sp.Expr], List[Dict[sp.Expr, sp.Expr]]]:
    if len(multipliers) != len(pols):
        raise ValueError("Number of multiplier sets does not match number of polynomials")
    if groupby not in ("polynomial", "multiplier"):
        raise ValueError(f"groupby must be 'polynomial' or 'multiplier', got {groupby!r}")

    vars_list = [sp.Symbol(v) if isinstance(v, str) else v for v in variables]
    pols_list = [sp.sympify(p) for p in pols]
    mult_sets = [[sp.sympify(m) for m in b] for b in multipliers]
    f_syms = [sp.Symbol(f"f{i}") for i in range(len(pols_list))]

    row_headers: List[sp.Expr] = []
    col_set = set()
    rows_data: List[Dict[sp.Expr, sp.Expr]] = []

    if groupby == "multiplier":
        all_mults = set()
        for b in mult_sets:
            all_mults.update(b)
        sorted_mults = sort_monomials(all_mults, vars_list, order="plex")
        mult_lookup = [set(b) for b in mult_sets]

        for mon in sorted_mults:
            for j, poly_j in enumerate(pols_list):
                if mon in mult_lookup[j]:
                    row_headers.append(mon * f_syms[j])
                    terms = poly_terms_dict(sp.expand(mon * poly_j), vars_list)
                    col_set.update(terms.keys())
                    if collect_entries:
                        rows_data.append(terms)
    else:
        for i, poly_i in enumerate(pols_list):
            for mon in mult_sets[i]:
                row_headers.append(mon * f_syms[i])
                terms = poly_terms_dict(sp.expand(mon * poly_i), vars_list)
                col_set.update(terms.keys())
                if collect_entries:
                    rows_data.append(terms)

    col_headers = sort_monomials(col_set, vars_list, order=order)
    return row_headers, col_headers, rows_data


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
    row_headers, col_headers, rows_data = _collect_dialytic_rows(
        multipliers, pols, variables, order=order, groupby=groupby, collect_entries=True
    )
    n_rows = len(row_headers)
    n_cols = len(col_headers)
    col_index = {mon: idx for idx, mon in enumerate(col_headers)}

    entries = [[sp.S.Zero] * n_cols for _ in range(n_rows)]
    for r_idx, row_terms in enumerate(rows_data):
        for mon, coeff in row_terms.items():
            entries[r_idx][col_index[mon]] = coeff

    return sp.Matrix(n_rows, n_cols, lambda r, c: entries[r][c]), row_headers, col_headers


def size_dialytic_matrix(
    multipliers: Sequence[Sequence[sp.Expr]],
    pols: Sequence[sp.Expr],
    variables: Sequence[sp.Symbol],
    order: str = "plex",
    groupby: str = "polynomial",
) -> Tuple[Tuple[int, int], List[sp.Expr], List[sp.Expr]]:
    """Compute the dimensions ``(n_rows, n_cols)`` and headers of a dialytic matrix."""
    row_headers, col_headers, _ = _collect_dialytic_rows(
        multipliers, pols, variables, order=order, groupby=groupby, collect_entries=False
    )
    return (len(row_headers), len(col_headers)), row_headers, col_headers
