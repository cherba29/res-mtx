"""Convert a resultant matrix YAML file (from ``problem2dixon_matrix.py``) to ``slp-poly`` SLP format.

Generates a Straight-Line Program (``.slp``) compatible with
https://github.com/cherba29/slp-poly (Maple-like sparse array + ``det(...)`` syntax).

Supports all three matrix representation modes produced by ``problem2dixon_matrix.py``:
  - ``expanded``: standard polynomial matrix entries in the original parameters.
  - ``coeff``: compound monomial coefficients abstracted into ``definitions`` (``c0, c1, ...``).
  - ``lambda``: Cauchy-Binet bracket decomposition (``lambda_minors``) with Laplace
    1-nonzero row/column peeling and automatic submatrix deduplication.

Fast path avoids parsing large matrices into SymPy ``Expr`` trees:
  - Uses ``yaml.CSafeLoader`` for fast YAML ingestion.
  - Uses modular ``GF(2^61 - 1)`` Gaussian elimination for ``--max-minor`` pivot selection.
  - Supports fast polynomial monomial + duplicate-entry CSE (``--cse-mode poly``) alongside
    full ``sympy.cse`` (``--cse-mode sympy``), with ``auto`` choosing automatically.

Usage::

    python mtx2slp.py
    python mtx2slp.py -i output.yaml -o output.slp
    python mtx2slp.py -i PDE-output.yaml -o PDE-dixon-matrix.slp --max-minor
    python mtx2slp.py -i StewartPlatform7x7-lambda.yaml -o stewart.slp --max-minor
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter
from fractions import Fraction
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

import sympy as sp
from sympy.polys.matrices import DomainMatrix

from problem2matrix import load_output_sparse, parse_polynomial

ProgressCallback = Callable[[str], None]

_RESERVED_KEYWORDS: Set[str] = {"table", "array", "det"}
_VALID_ID_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
# Scanner.ll rule: _[[:alnum:]_]+_ enters comment_state and skips until ';'
_COMMENT_TRAP_RE = re.compile(r"^_[A-Za-z0-9_]+_$")
_SAFE_EXPR_RE = re.compile(r"^[0-9A-Za-z_+\-*/^()\s]+$")
# 61-bit Mersenne prime (2^61 - 1) for fast modular rank / pivot selection
_MOD_PRIME = (1 << 61) - 1

_ALLOWED_AST_NODES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Constant,
    ast.Name,
    ast.Load,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Pow,
    ast.UAdd,
    ast.USub,
)


def _make_logger(quiet: bool, t_origin: float) -> Optional[ProgressCallback]:
    if quiet:
        return None

    def _log(msg: str) -> None:
        elapsed = time.perf_counter() - t_origin
        print(f"[{elapsed:6.2f}s] {msg}", file=sys.stderr, flush=True)

    return _log


def _emit(log: Optional[ProgressCallback], msg: str) -> None:
    if log is not None:
        log(msg)


def validate_slp_identifier(name: str, kind: str = "identifier") -> None:
    """Validate that ``name`` is a safe, valid identifier in ``slp-poly``'s lexer/parser."""
    if not _VALID_ID_RE.match(name):
        raise ValueError(
            f"Invalid SLP {kind} {name!r}: must match [A-Za-z_][A-Za-z0-9_]*"
        )
    if name in _RESERVED_KEYWORDS:
        raise ValueError(
            f"SLP {kind} {name!r} collides with reserved keyword ({sorted(_RESERVED_KEYWORDS)})"
        )
    if _COMMENT_TRAP_RE.match(name):
        raise ValueError(
            f"SLP {kind} {name!r} starts and ends with '_', which slp-poly's lexer "
            f"treats as a metadata comment block skipping until ';'"
        )


def _choose_safe_name(base: str, forbidden: Set[str]) -> str:
    """Return ``base`` if valid and not in ``forbidden``, otherwise append a numeric suffix."""
    candidate = base
    idx = 0
    while (
        candidate in forbidden
        or candidate in _RESERVED_KEYWORDS
        or not _VALID_ID_RE.match(candidate)
        or _COMMENT_TRAP_RE.match(candidate)
    ):
        candidate = f"{base}_{idx}"
        idx += 1
    return candidate


def _fresh_temp_names(prefix: str, forbidden: Set[str]) -> Iterable[str]:
    """Yield safe SLP temporary variable names ``<prefix>0, <prefix>1, ...``."""
    idx = 0
    while True:
        name = f"{prefix}{idx}"
        idx += 1
        if (
            name not in forbidden
            and name not in _RESERVED_KEYWORDS
            and not _COMMENT_TRAP_RE.match(name)
        ):
            yield name


def _fresh_cse_symbols(forbidden: Set[str]) -> Iterable[sp.Symbol]:
    for name in _fresh_temp_names("t", forbidden):
        yield sp.Symbol(name)


def expr_to_slp(expr: Union[sp.Expr, str]) -> str:
    """Format a SymPy expression or string into ``slp-poly`` syntax (``^`` for powers)."""
    return str(expr).replace("**", "^")


def _safe_eval_expr_mod(
    expr_str: str,
    int_vals: Dict[str, int],
    frac_vals: Dict[str, Fraction],
    mod: int,
) -> int:
    """Safely evaluate an arithmetic polynomial/rational string modulo ``mod``."""
    if not _SAFE_EXPR_RE.match(expr_str) or "__" in expr_str:
        raise ValueError(f"Unsafe or invalid polynomial expression: {expr_str[:80]!r}")

    py_expr = expr_str.replace("^", "**")
    if "/" not in py_expr:
        val = eval(py_expr, {"__builtins__": {}}, int_vals)
        return int(val) % mod

    tree = ast.parse(py_expr, mode="eval")
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_AST_NODES):
            raise ValueError(f"Unsupported AST node {type(node).__name__} in expression")

    def _eval_frac(node: ast.AST) -> Fraction:
        if isinstance(node, ast.Expression):
            return _eval_frac(node.body)
        if isinstance(node, ast.Constant):
            return Fraction(node.value)
        if isinstance(node, ast.Name):
            return frac_vals[node.id]
        if isinstance(node, ast.UnaryOp):
            v = _eval_frac(node.operand)
            return -v if isinstance(node.op, ast.USub) else v
        if isinstance(node, ast.BinOp):
            left = _eval_frac(node.left)
            right = _eval_frac(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right
            if isinstance(node.op, ast.Pow):
                return left ** int(right)
        raise ValueError(f"Unsupported expression node: {type(node).__name__}")

    q = _eval_frac(tree)
    return (q.numerator * pow(q.denominator, mod - 2, mod)) % mod


def _det_mod(mat: List[List[int]], mod: int) -> int:
    """Compute determinant of a square matrix modulo prime ``mod``."""
    n = len(mat)
    if n == 0:
        return 1
    if n == 1:
        return mat[0][0] % mod
    if n == 2:
        return (mat[0][0] * mat[1][1] - mat[0][1] * mat[1][0]) % mod

    A = [row[:] for row in mat]
    det = 1
    for i in range(n):
        piv = -1
        for r in range(i, n):
            if A[r][i]:
                piv = r
                break
        if piv == -1:
            return 0
        if piv != i:
            A[i], A[piv] = A[piv], A[i]
            det = (-det) % mod
        d = A[i][i]
        det = (det * d) % mod
        inv = pow(d, mod - 2, mod)
        row_i = A[i]
        for r in range(i + 1, n):
            f = A[r][i]
            if f:
                fac = (f * inv) % mod
                row_r = A[r]
                for c in range(i + 1, n):
                    row_r[c] = (row_r[c] - fac * row_i[c]) % mod
    return det


def _rref_pivots_mod(
    mat: List[List[int]],
    n_rows: int,
    n_cols: int,
    mod: int,
) -> List[int]:
    """Return 0-based pivot column indices via Gaussian elimination over ``GF(mod)``."""
    grid = [row[:] for row in mat]
    pivots: List[int] = []
    r = 0
    for c in range(n_cols):
        if r >= n_rows:
            break
        piv = -1
        for i in range(r, n_rows):
            if grid[i][c]:
                piv = i
                break
        if piv == -1:
            continue
        if piv != r:
            grid[r], grid[piv] = grid[piv], grid[r]
        inv = pow(grid[r][c], mod - 2, mod)
        row_r = grid[r]
        for j in range(c, n_cols):
            row_r[j] = (row_r[j] * inv) % mod
        for i in range(r + 1, n_rows):
            factor = grid[i][c]
            if factor:
                row_i = grid[i]
                for j in range(c, n_cols):
                    row_i[j] = (row_i[j] - factor * row_r[j]) % mod
        pivots.append(c)
        r += 1
    return pivots


def _evaluate_preamble_mod(
    var_names: Sequence[str],
    definitions: Sequence[Dict[str, Any]],
    lambda_minors: Optional[Dict[str, Any]],
    start_prime: int = 137,
    mod: int = _MOD_PRIME,
) -> Tuple[Dict[str, int], Dict[str, Fraction]]:
    """Evaluate parameters, ``definitions``, and ``lambda_minors`` modulo ``mod``."""
    int_vals: Dict[str, int] = {}
    frac_vals: Dict[str, Fraction] = {}
    p = start_prime
    for name in var_names:
        p = int(sp.nextprime(p))
        int_vals[name] = p
        frac_vals[name] = Fraction(p)

    for defn in definitions:
        sym = str(defn["symbol"])
        val = _safe_eval_expr_mod(str(defn["expression"]), int_vals, frac_vals, mod)
        int_vals[sym] = val
        frac_vals[sym] = Fraction(val)

    if lambda_minors is not None:
        f_rows, f_cols = (
            int(lambda_minors["coeff_matrix_shape"][0]),
            int(lambda_minors["coeff_matrix_shape"][1]),
        )
        f_num = [[0] * f_cols for _ in range(f_rows)]
        for item in lambda_minors.get("coeff_matrix_entries", []):
            r = int(item["row"])
            c = int(item["col"])
            f_num[r][c] = _safe_eval_expr_mod(str(item["value"]), int_vals, frac_vals, mod)

        for minor in lambda_minors.get("minors", []):
            sym = str(minor["symbol"])
            cols = [int(c) for c in minor["cols"]]
            sub_f = [[f_num[r][c] for c in cols] for r in range(f_rows)]
            val = _det_mod(sub_f, mod)
            int_vals[sym] = val
            frac_vals[sym] = Fraction(val)

    return int_vals, frac_vals


def select_max_rank_minor_sparse(
    shape: Tuple[int, int],
    entries: Sequence[Tuple[int, int, str]],
    var_names: Sequence[str],
    definitions: Sequence[Dict[str, Any]] = (),
    lambda_minors: Optional[Dict[str, Any]] = None,
    start_prime: int = 137,
    mod: int = _MOD_PRIME,
    progress_cb: Optional[ProgressCallback] = None,
) -> Tuple[List[int], List[int]]:
    """Fast maximal-rank square minor selection via ``GF(2^61 - 1)`` elimination.

    Evaluates parameters, ``definitions``, ``lambda_minors``, and matrix entries directly
    modulo ``mod`` without SymPy parsing or rational swell.
    """
    n_rows, n_cols = shape
    if n_rows == 0 or n_cols == 0:
        raise ValueError("Cannot select a minor from an empty matrix")

    t_preamble = time.perf_counter()
    int_vals, frac_vals = _evaluate_preamble_mod(
        var_names=var_names,
        definitions=definitions,
        lambda_minors=lambda_minors,
        start_prime=start_prime,
        mod=mod,
    )
    if progress_cb is not None and (definitions or lambda_minors):
        n_lams = len(lambda_minors.get("minors", [])) if isinstance(lambda_minors, dict) else 0
        _emit(
            progress_cb,
            f"      Evaluated {len(definitions):,} defs + {n_lams:,} lambda minors mod 2^61-1 "
            f"in {time.perf_counter() - t_preamble:.2f}s",
        )

    t_eval = time.perf_counter()
    rows_mod = [[0] * n_cols for _ in range(n_rows)]
    last_log = t_eval
    n_entries = len(entries)
    for idx, (r, c, val_str) in enumerate(entries, start=1):
        rows_mod[r][c] = _safe_eval_expr_mod(val_str, int_vals, frac_vals, mod)
        if progress_cb is not None and n_entries >= 1000:
            now = time.perf_counter()
            if (now - last_log) >= 2.0 and idx < n_entries:
                elapsed = now - t_eval
                eta = elapsed * (n_entries - idx) / idx
                _emit(
                    progress_cb,
                    f"      Evaluating entries mod 2^61-1: {idx:,}/{n_entries:,} "
                    f"({100.0 * idx / n_entries:.1f}%), ETA ~{eta:.1f}s",
                )
                last_log = now

    _emit(
        progress_cb,
        f"      Evaluated {n_entries:,} entries mod 2^61-1 in {time.perf_counter() - t_eval:.2f}s",
    )

    t_rref = time.perf_counter()
    pivot_cols = _rref_pivots_mod(rows_mod, n_rows, n_cols, mod)
    if not pivot_cols:
        raise ValueError("Matrix appears to have rank 0; no non-zero square minor exists")

    sub_t = [[rows_mod[r][c] for r in range(n_rows)] for c in pivot_cols]
    pivot_rows = _rref_pivots_mod(sub_t, len(pivot_cols), n_rows, mod)

    if len(pivot_rows) != len(pivot_cols):
        raise RuntimeError(
            f"Internal error: pivot row count ({len(pivot_rows)}) != pivot col count ({len(pivot_cols)})"
        )

    _emit(
        progress_cb,
        f"      GF(2^61-1) elimination finished in {time.perf_counter() - t_rref:.2f}s "
        f"-> maximal minor {len(pivot_rows)}x{len(pivot_cols)} (from {n_rows}x{n_cols})",
    )
    return pivot_rows, pivot_cols


def select_max_rank_minor(
    mat: sp.Matrix,
    var_names: Sequence[str],
    start_prime: int = 137,
    exact: bool = False,
) -> Tuple[List[int], List[int]]:
    """Select 0-based ``(row_indices, col_indices)`` of a maximal-rank square submatrix.

    Uses fast modular ``GF(2^61 - 1)`` elimination by default (or exact ``QQ`` RREF
    when ``exact=True``).
    """
    if mat.rows == 0 or mat.cols == 0:
        raise ValueError("Cannot select a minor from an empty matrix")

    if not exact:
        sparse_entries = [
            (r, c, str(mat[r, c]))
            for r in range(mat.rows)
            for c in range(mat.cols)
            if mat[r, c] != 0
        ]
        return select_max_rank_minor_sparse(
            mat.shape, sparse_entries, var_names, start_prime=start_prime
        )

    subst: Dict[sp.Symbol, int] = {}
    p = start_prime
    for name in var_names:
        p = int(sp.nextprime(p))
        subst[sp.Symbol(name)] = p

    ms = mat.subs(subst)
    dm = DomainMatrix.from_Matrix(ms).to_field()

    _, pivot_cols_t = dm.rref()
    pivot_cols = list(pivot_cols_t)
    if not pivot_cols:
        raise ValueError("Matrix appears to have rank 0; no non-zero square minor exists")

    sub_dm_t = dm.extract(list(range(mat.rows)), pivot_cols).transpose()
    _, pivot_rows_t = sub_dm_t.rref()
    pivot_rows = list(pivot_rows_t)

    if len(pivot_rows) != len(pivot_cols):
        raise RuntimeError(
            f"Internal error: pivot row count ({len(pivot_rows)}) != pivot col count ({len(pivot_cols)})"
        )
    return pivot_rows, pivot_cols


def _needs_parens_in_mul(s: str) -> bool:
    """Return True if ``s`` needs parentheses when appearing as a factor in a product."""
    s = s.strip()
    if _VALID_ID_RE.match(s) or s.isdigit():
        return False
    # Check if top-level (depth 0) contains + or - (beyond a leading unary minus)
    depth = 0
    for idx, ch in enumerate(s):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif depth == 0 and ch in "+-" and idx > 0:
            return True
    return False


def _format_signed_product(sign: int, raw_factors: Sequence[str]) -> str:
    """Format ``sign * prod(raw_factors)`` cleanly for ``slp-poly``."""
    cur_sign = sign
    factors: List[str] = []
    for f in raw_factors:
        fs = f.strip()
        if fs == "0":
            return "0"
        if fs == "1":
            continue
        if fs == "-1":
            cur_sign = -cur_sign
            continue
        if fs.startswith("-") and not _needs_parens_in_mul(fs[1:]):
            cur_sign = -cur_sign
            fs = fs[1:].strip()
            if fs == "1":
                continue
        if _needs_parens_in_mul(fs):
            fs = f"({fs})"
        factors.append(fs)

    if not factors:
        return "-1" if cur_sign < 0 else "1"
    body = "*".join(factors)
    return f"-{body}" if cur_sign < 0 else body


def _peel_submatrix(
    sub_grid: List[List[str]],
) -> Tuple[int, List[str], List[List[str]]]:
    """Iteratively peel 1-nonzero rows and columns via Laplace expansion.

    Returns ``(sign, scalar_factors, core_grid)`` such that
    ``det(sub_grid) == sign * prod(scalar_factors) * det(core_grid)``.
    If a zero row/column is found, returns ``(0, [], [])``.
    """
    m = len(sub_grid)
    active_rows = list(range(m))
    active_cols = list(range(m))
    sign = 1
    factors: List[str] = []

    while active_rows:
        peeled = False
        # Check rows for 0 or 1 nonzero entries
        for r_pos, r_orig in enumerate(active_rows):
            nz_cols = [
                c_pos
                for c_pos, c_orig in enumerate(active_cols)
                if sub_grid[r_orig][c_orig] != "0"
            ]
            if not nz_cols:
                return 0, [], []
            if len(nz_cols) == 1:
                c_pos = nz_cols[0]
                c_orig = active_cols[c_pos]
                if (r_pos + c_pos) % 2:
                    sign = -sign
                factors.append(sub_grid[r_orig][c_orig])
                active_rows.pop(r_pos)
                active_cols.pop(c_pos)
                peeled = True
                break
        if peeled:
            continue

        # Check columns for 0 or 1 nonzero entries
        for c_pos, c_orig in enumerate(active_cols):
            nz_rows = [
                r_pos
                for r_pos, r_orig in enumerate(active_rows)
                if sub_grid[r_orig][c_orig] != "0"
            ]
            if not nz_rows:
                return 0, [], []
            if len(nz_rows) == 1:
                r_pos = nz_rows[0]
                r_orig = active_rows[r_pos]
                if (r_pos + c_pos) % 2:
                    sign = -sign
                factors.append(sub_grid[r_orig][c_orig])
                active_rows.pop(r_pos)
                active_cols.pop(c_pos)
                peeled = True
                break
        if not peeled:
            break

    core = [
        [sub_grid[r_orig][c_orig] for c_orig in active_cols]
        for r_orig in active_rows
    ]
    return sign, factors, core


def _emit_lambda_minor_slp_lines(
    lambda_minors: Dict[str, Any],
    needed_lams: Set[str],
    forbidden: Set[str],
    progress_cb: Optional[ProgressCallback] = None,
) -> Tuple[List[str], Set[str]]:
    """Generate SLP lines computing all ``needed_lams`` with Laplace peeling & deduplication.

    Returns ``(slp_lines, referenced_coeff_symbols)``.
    """
    t0 = time.perf_counter()
    f_rows, f_cols = (
        int(lambda_minors["coeff_matrix_shape"][0]),
        int(lambda_minors["coeff_matrix_shape"][1]),
    )
    f_grid = [["0"] * f_cols for _ in range(f_rows)]
    for item in lambda_minors.get("coeff_matrix_entries", []):
        r = int(item["row"])
        c = int(item["col"])
        f_grid[r][c] = expr_to_slp(str(item["value"]).strip())

    lines: List[str] = []
    referenced_syms: Set[str] = set()
    # Deduplicate peeled k x k cores (k >= 3): core_key -> det_symbol_name
    core_det_cache: Dict[Tuple[int, Tuple[Tuple[int, int, str], ...]], str] = {}
    mtx_name_gen = iter(_fresh_temp_names("F", forbidden))
    det_name_gen = iter(_fresh_temp_names("d", forbidden))

    n_emitted = 0
    n_arrays = 0
    n_reused = 0

    for minor in lambda_minors.get("minors", []):
        lam_sym = str(minor["symbol"])
        if lam_sym not in needed_lams:
            continue
        n_emitted += 1
        cols = [int(c) for c in minor["cols"]]
        sub_grid = [[f_grid[r][c] for c in cols] for r in range(f_rows)]

        sign, factors, core = _peel_submatrix(sub_grid)
        if sign == 0:
            lines.append(f"{lam_sym} := 0;")
            continue

        for fac in factors:
            referenced_syms.update(_IDENT_RE.findall(fac))

        k = len(core)
        if k == 0:
            rhs = _format_signed_product(sign, factors)
            lines.append(f"{lam_sym} := {rhs};")
        elif k == 1:
            referenced_syms.update(_IDENT_RE.findall(core[0][0]))
            rhs = _format_signed_product(sign, factors + [core[0][0]])
            lines.append(f"{lam_sym} := {rhs};")
        elif k == 2:
            a, b = core[0][0], core[0][1]
            c, d = core[1][0], core[1][1]
            for e in (a, b, c, d):
                if e != "0":
                    referenced_syms.update(_IDENT_RE.findall(e))
            t1 = _format_signed_product(1, [a, d]) if (a != "0" and d != "0") else "0"
            t2 = _format_signed_product(1, [b, c]) if (b != "0" and c != "0") else "0"
            if t1 == "0" and t2 == "0":
                lines.append(f"{lam_sym} := 0;")
            elif t2 == "0":
                rhs = _format_signed_product(sign, factors + [t1])
                lines.append(f"{lam_sym} := {rhs};")
            elif t1 == "0":
                rhs = _format_signed_product(-sign, factors + [t2])
                lines.append(f"{lam_sym} := {rhs};")
            else:
                if t2.startswith("-"):
                    det2 = f"{t1} + {t2[1:]}"
                else:
                    det2 = f"{t1} - {t2}"
                rhs = _format_signed_product(sign, factors + [det2])
                lines.append(f"{lam_sym} := {rhs};")
        else:
            nz_core = tuple(
                (r, c, core[r][c])
                for r in range(k)
                for c in range(k)
                if core[r][c] != "0"
            )
            for _, _, val_s in nz_core:
                referenced_syms.update(_IDENT_RE.findall(val_s))

            core_key = (k, nz_core)
            cached_det = core_det_cache.get(core_key)
            if cached_det is not None:
                n_reused += 1
                rhs = _format_signed_product(sign, factors + [cached_det])
                lines.append(f"{lam_sym} := {rhs};")
            else:
                f_name = next(mtx_name_gen)
                forbidden.add(f_name)
                n_arrays += 1
                entry_strs = ", ".join(
                    f"({r + 1},{c + 1})={v}" for r, c, v in nz_core
                )
                lines.append(
                    f"{f_name} := array(`sparse`, 1..{k}, 1..{k}, [{entry_strs}]);"
                )
                # Check if sign==1 and factors is empty (or all '1'): bind directly to lam_sym!
                effective_prod = _format_signed_product(sign, factors)
                if effective_prod == "1":
                    lines.append(f"{lam_sym} := det({f_name});")
                    core_det_cache[core_key] = lam_sym
                else:
                    d_name = next(det_name_gen)
                    forbidden.add(d_name)
                    lines.append(f"{d_name} := det({f_name});")
                    core_det_cache[core_key] = d_name
                    rhs = _format_signed_product(sign, factors + [d_name])
                    lines.append(f"{lam_sym} := {rhs};")

    _emit(
        progress_cb,
        f"      Emitted {n_emitted:,} active lambda minor(s) "
        f"({n_arrays:,} unique submatrix dets, {n_reused:,} reused via Laplace peeling) "
        f"in {time.perf_counter() - t0:.2f}s",
    )
    return lines, referenced_syms


def _poly_monomial_cse(
    expr_strs: List[str],
    var_names: Sequence[str],
    forbidden: Set[str],
    progress_cb: Optional[ProgressCallback] = None,
) -> Tuple[List[Tuple[str, str]], List[str]]:
    """Fast polynomial CSE hoisting repeated variable powers, monomials, and duplicate entries.

    Operates directly on expression strings (O(total_chars)) with zero SymPy AST overhead,
    turning huge polynomial matrices (like PDE 107x107) into compact SLPs in ~1 second.
    """
    t0 = time.perf_counter()
    orig_chars = sum(len(s) for s in expr_strs)
    assignments: List[Tuple[str, str]] = []
    used_names = set(forbidden)

    # Phase 1: Hoist repeated variable powers and multi-variable monomials (degree >= 2)
    reduced = list(expr_strs)
    if var_names:
        var_alt = "|".join(re.escape(v) for v in sorted(var_names, key=len, reverse=True))
        atom = rf"(?:{var_alt})(?:\^\d+)?"
        # Negative lookbehind also excludes '/' so 1/a*b is never mis-grouped as 1/(a*b)
        mon_re = re.compile(
            rf"(?<![A-Za-z0-9_^/])({atom}(?:\*{atom})*)(?![A-Za-z0-9_^])"
        )

        def _parse_mon(tok: str) -> Tuple[Tuple[str, int], ...]:
            exps: Dict[str, int] = {}
            for part in tok.split("*"):
                if "^" in part:
                    v, e_str = part.split("^", 1)
                    exps[v] = exps.get(v, 0) + int(e_str)
                else:
                    exps[part] = exps.get(part, 0) + 1
            return tuple(sorted(exps.items()))

        counts: Counter[Tuple[Tuple[str, int], ...]] = Counter()
        for s in reduced:
            for m in mon_re.finditer(s):
                tok = m.group(1)
                if "^" in tok or "*" in tok:
                    counts[_parse_mon(tok)] += 1

        hoisted = [k for k, cnt in counts.items() if cnt >= 2]
        hoisted.sort(key=lambda k: (len(k), sum(e for _, e in k), k))

        sym_for: Dict[Tuple[Tuple[str, int], ...], str] = {((v, 1),): v for v in var_names}
        name_gen = iter(_fresh_temp_names("m", used_names))

        for mon in hoisted:
            tname = next(name_gen)
            used_names.add(tname)
            if len(mon) == 1:
                v, e = mon[0]
                if e % 2 == 0 and ((v, e // 2),) in sym_for:
                    rhs = f"{sym_for[((v, e // 2),)]}^2"
                else:
                    best = None
                    for k in range(e - 1, 0, -1):
                        if ((v, k),) in sym_for and ((v, e - k),) in sym_for:
                            best = f"{sym_for[((v, k),)]}*{sym_for[((v, e - k),)]}"
                            break
                    rhs = best if best is not None else f"{v}^{e}"
            else:
                rhs = None
                for i in range(len(mon)):
                    v, e = mon[i]
                    rest = mon[:i] + mon[i + 1 :]
                    if rest in sym_for and ((v, e),) in sym_for:
                        rhs = f"{sym_for[rest]}*{sym_for[((v, e),)]}"
                        break
                if rhs is None:
                    parts = [
                        sym_for.get(((v, e),), f"{v}^{e}" if e > 1 else v)
                        for v, e in mon
                    ]
                    rhs = "*".join(parts)

            sym_for[mon] = tname
            assignments.append((tname, rhs))

        if hoisted:
            def _repl(m: re.Match[str]) -> str:
                tok = m.group(1)
                if "^" not in tok and "*" not in tok:
                    return tok
                return sym_for.get(_parse_mon(tok), tok)

            reduced = [mon_re.sub(_repl, s) for s in reduced]

    n_mon_hoisted = len(assignments)

    # Phase 2: Hoist exact duplicate non-trivial matrix entries
    entry_counts = Counter(s for s in reduced if len(s) >= 12)
    dup_map: Dict[str, str] = {}
    e_gen = iter(_fresh_temp_names("e", used_names))
    for expr_s in reduced:
        if entry_counts.get(expr_s, 0) >= 2 and expr_s not in dup_map:
            ename = next(e_gen)
            used_names.add(ename)
            dup_map[expr_s] = ename
            assignments.append((ename, expr_s))

    if dup_map:
        reduced = [dup_map.get(s, s) for s in reduced]

    new_chars = sum(len(s) for s in reduced) + sum(len(k) + len(v) + 5 for k, v in assignments)
    pct = (100.0 * new_chars / orig_chars) if orig_chars > 0 else 100.0
    _emit(
        progress_cb,
        f"      Polynomial CSE complete in {time.perf_counter() - t0:.2f}s: "
        f"hoisted {n_mon_hoisted} monomials + {len(dup_map)} duplicate entries "
        f"({orig_chars:,} -> {new_chars:,} chars, {pct:.1f}%)",
    )
    return assignments, reduced


def _sympy_expr_cse(
    expr_strs: List[str],
    var_names: Sequence[str],
    forbidden: Set[str],
    progress_cb: Optional[ProgressCallback] = None,
) -> Tuple[List[Tuple[str, str]], List[str]]:
    """Full symbolic CSE using ``sympy.cse`` (best for small/medium matrices)."""
    t0 = time.perf_counter()
    sym_table = {v: sp.Symbol(v) for v in var_names}
    exprs = [parse_polynomial(s, sym_table) for s in expr_strs]
    cse_pairs, reduced_exprs = sp.cse(exprs, symbols=_fresh_cse_symbols(forbidden))
    assignments = [(sym.name, expr_to_slp(sub_e)) for sym, sub_e in cse_pairs]
    reduced = [expr_to_slp(e) for e in reduced_exprs]
    _emit(
        progress_cb,
        f"      SymPy CSE complete in {time.perf_counter() - t0:.2f}s: "
        f"hoisted {len(assignments)} subexpressions",
    )
    return assignments, reduced


def _parse_index_list(spec: Optional[str], limit: int, axis: str) -> Optional[List[int]]:
    if spec is None:
        return None
    indices: List[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        idx = int(part)
        if idx < 0 or idx >= limit:
            raise ValueError(f"{axis} index {idx} out of range [0, {limit - 1}]")
        if idx in indices:
            raise ValueError(f"Duplicate {axis} index {idx}")
        indices.append(idx)
    if not indices:
        raise ValueError(f"Empty --{axis}s index list")
    return indices


def sparse_matrix_to_slp(
    shape: Tuple[int, int],
    entries: Sequence[Tuple[int, int, str]],
    doc: Dict[str, Any],
    matrix_name: Optional[str] = None,
    result_name: Optional[str] = None,
    row_indices: Optional[Sequence[int]] = None,
    col_indices: Optional[Sequence[int]] = None,
    max_minor: bool = False,
    use_cse: bool = False,
    cse_mode: str = "auto",
    include_comments: bool = True,
    progress_cb: Optional[ProgressCallback] = None,
) -> str:
    """Convert sparse string matrix entries and metadata directly into an ``slp-poly`` SLP string."""
    if cse_mode not in ("auto", "poly", "sympy"):
        raise ValueError(f"cse_mode must be 'auto', 'poly', or 'sympy', got {cse_mode!r}")

    orig_rows, orig_cols = shape
    param_names: List[str] = [str(v) for v in doc.get("variables", [])]
    definitions: List[Dict[str, Any]] = list(doc.get("definitions", []))
    lambda_minors: Optional[Dict[str, Any]] = doc.get("lambda_minors")

    if not param_names:
        found_ids: Set[str] = set()
        for _, _, v_str in entries:
            found_ids.update(_IDENT_RE.findall(v_str))
        all_param_names = sorted(found_ids)
    else:
        all_param_names = list(dict.fromkeys(param_names))

    for p_name in all_param_names:
        validate_slp_identifier(p_name, kind="variable/parameter")

    def_names = [str(d["symbol"]) for d in definitions]
    for d_name in def_names:
        validate_slp_identifier(d_name, kind="definition symbol")

    lam_names = (
        [str(m["symbol"]) for m in lambda_minors.get("minors", [])]
        if isinstance(lambda_minors, dict)
        else []
    )
    for l_name in lam_names:
        validate_slp_identifier(l_name, kind="lambda minor symbol")

    # Select submatrix if requested
    if max_minor and (row_indices is not None or col_indices is not None):
        raise ValueError("Cannot combine --max-minor with explicit --rows / --cols")

    if max_minor:
        _emit(
            progress_cb,
            f"[2/4] Selecting maximal-rank square minor from {orig_rows}x{orig_cols} matrix...",
        )
        sel_rows, sel_cols = select_max_rank_minor_sparse(
            shape=shape,
            entries=entries,
            var_names=all_param_names,
            definitions=definitions,
            lambda_minors=lambda_minors,
            progress_cb=progress_cb,
        )
    else:
        sel_rows = list(row_indices) if row_indices is not None else list(range(orig_rows))
        sel_cols = list(col_indices) if col_indices is not None else list(range(orig_cols))
        if (len(sel_rows), len(sel_cols)) != shape:
            _emit(
                progress_cb,
                f"[2/4] Extracting {len(sel_rows)}x{len(sel_cols)} submatrix...",
            )
        else:
            _emit(progress_cb, f"[2/4] Using full {orig_rows}x{orig_cols} matrix...")

    n_rows, n_cols = len(sel_rows), len(sel_cols)
    if n_rows == 0 or n_cols == 0:
        raise ValueError("Resulting matrix is empty; cannot compute determinant")
    if n_rows != n_cols:
        raise ValueError(
            f"Matrix is {n_rows}x{n_cols}, but slp-poly det(...) requires a square matrix. "
            f"Pass --max-minor to automatically extract a maximal-rank square submatrix, "
            f"or specify square --rows and --cols."
        )

    # Choose non-colliding matrix and result names
    forbidden: Set[str] = set(all_param_names) | set(def_names) | set(lam_names)
    if matrix_name is not None:
        validate_slp_identifier(matrix_name, kind="matrix name")
        if matrix_name in forbidden:
            raise ValueError(
                f"Matrix name {matrix_name!r} collides with a parameter/definition/lambda symbol"
            )
        mtx_id = matrix_name
    else:
        mtx_id = _choose_safe_name("mtx", forbidden)
    forbidden.add(mtx_id)

    if result_name is not None:
        validate_slp_identifier(result_name, kind="result name")
        if result_name in forbidden:
            raise ValueError(
                f"Result name {result_name!r} collides with a parameter, definition, or matrix name"
            )
        res_id = result_name
    else:
        res_id = _choose_safe_name("result", forbidden)
    forbidden.add(res_id)

    # Filter & remap entries to 1-based submatrix coordinates
    row_remap = {orig_r: new_r + 1 for new_r, orig_r in enumerate(sel_rows)}
    col_remap = {orig_c: new_c + 1 for new_c, orig_c in enumerate(sel_cols)}

    remapped: List[Tuple[int, int, str]] = []
    for r0, c0, val_str in entries:
        nr = row_remap.get(r0)
        nc = col_remap.get(c0)
        if nr is not None and nc is not None:
            slp_val = expr_to_slp(val_str.strip())
            if slp_val != "0":
                remapped.append((nr, nc, slp_val))
    remapped.sort(key=lambda item: (item[0], item[1]))

    nonzero_coords = [(r1, c1) for r1, c1, _ in remapped]
    nonzero_strs = [val_s for _, _, val_s in remapped]

    # Collect identifiers referenced in the selected matrix entries
    referenced_in_matrix: Set[str] = set()
    for val_s in nonzero_strs:
        referenced_in_matrix.update(_IDENT_RE.findall(val_s))

    # Build lambda minor SLP lines (only for active lambdas actually referenced by the submatrix!)
    lambda_lines: List[str] = []
    referenced_in_lambdas: Set[str] = set()
    if isinstance(lambda_minors, dict):
        needed_lams = referenced_in_matrix & set(lam_names)
        lambda_lines, referenced_in_lambdas = _emit_lambda_minor_slp_lines(
            lambda_minors=lambda_minors,
            needed_lams=needed_lams,
            forbidden=forbidden,
            progress_cb=progress_cb,
        )

    # Prune definitions to only those transitively referenced by matrix entries or active lambdas
    needed_syms = referenced_in_matrix | referenced_in_lambdas
    if definitions:
        # Walk backwards so chained definitions are kept
        kept_defs_rev: List[Dict[str, str]] = []
        for defn in reversed(definitions):
            sym = str(defn["symbol"])
            if sym in needed_syms:
                expr_s = expr_to_slp(str(defn["expression"]).strip())
                kept_defs_rev.append({"symbol": sym, "expression": expr_s})
                needed_syms.update(_IDENT_RE.findall(expr_s))
        kept_defs = list(reversed(kept_defs_rev))
    else:
        kept_defs = []

    # Optional Common Subexpression Elimination on matrix entries
    cse_var_names = list(
        dict.fromkeys(all_param_names + [d["symbol"] for d in kept_defs] + lam_names)
    )
    cse_assignments: List[Tuple[str, str]] = []
    if use_cse and nonzero_strs:
        total_chars = sum(len(s) for s in nonzero_strs)
        effective_cse = cse_mode
        if cse_mode == "auto":
            if len(nonzero_strs) <= 200 and total_chars <= 20_000:
                effective_cse = "sympy"
            else:
                effective_cse = "poly"
        _emit(
            progress_cb,
            f"[3/4] Running '{effective_cse}' CSE on {len(nonzero_strs):,} entries "
            f"({total_chars:,} chars)...",
        )
        if effective_cse == "sympy":
            cse_assignments, nonzero_strs = _sympy_expr_cse(
                nonzero_strs, cse_var_names, forbidden, progress_cb=progress_cb
            )
        else:
            cse_assignments, nonzero_strs = _poly_monomial_cse(
                nonzero_strs, cse_var_names, forbidden, progress_cb=progress_cb
            )
    else:
        _emit(
            progress_cb,
            f"[3/4] Skipping CSE ({len(nonzero_strs):,} nonzero entries ready; pass --cse to enable)",
        )

    # Build SLP text
    lines: List[str] = []
    if include_comments:
        prb_info = doc.get("problem", {})
        mtx_info = doc.get("matrix", {})
        prb_name = prb_info.get("name", "Polynomial System")
        mtx_type = mtx_info.get("type", "Resultant")
        rep = mtx_info.get("representation", "expanded")
        lines.append(f"# SLP for {mtx_type} matrix determinant ({rep}): {prb_name}")
        if all_param_names:
            lines.append(f"# Variables: {', '.join(all_param_names)}")
        if (n_rows, n_cols) != shape:
            lines.append(
                f"# Submatrix: {n_rows}x{n_cols} extracted from {orig_rows}x{orig_cols} "
                f"(0-based rows={sel_rows}, cols={sel_cols})"
            )
            lines.append(f"# Nonzeros in submatrix: {len(nonzero_coords)}")
        else:
            lines.append(f"# Matrix size: {n_rows}x{n_cols}, nonzeros: {len(nonzero_coords)}")
        lines.append("")

    if kept_defs:
        if include_comments:
            lines.append(f"# Abstracted polynomial coefficients ({len(kept_defs)})")
        for defn in kept_defs:
            lines.append(f"{defn['symbol']} := {defn['expression']};")
        lines.append("")

    if lambda_lines:
        if include_comments:
            lines.append("# Cauchy-Binet maximal minor brackets")
        lines.extend(lambda_lines)
        lines.append("")

    for sym_name, sub_expr_str in cse_assignments:
        lines.append(f"{sym_name} := {sub_expr_str};")
    if cse_assignments:
        lines.append("")

    lines.append(f"{mtx_id} := array(`sparse`, 1..{n_rows}, 1..{n_cols}, [")
    if nonzero_coords:
        n_nz = len(nonzero_coords)
        for idx, ((r1, c1), val_s) in enumerate(zip(nonzero_coords, nonzero_strs)):
            comma = "," if idx + 1 < n_nz else ""
            lines.append(f"  ({r1},{c1}) = {val_s}{comma}")
    else:
        # Parser.yy requires at least one entry inside matrix_entries
        lines.append("  (1,1) = 0")
    lines.append("]);")
    lines.append(f"{res_id} := det({mtx_id});")
    lines.append("")

    return "\n".join(lines)


def matrix_to_slp(
    mat: sp.Matrix,
    doc: Dict[str, Any],
    matrix_name: Optional[str] = None,
    result_name: Optional[str] = None,
    row_indices: Optional[Sequence[int]] = None,
    col_indices: Optional[Sequence[int]] = None,
    max_minor: bool = False,
    use_cse: bool = False,
    cse_mode: str = "auto",
    include_comments: bool = True,
    progress_cb: Optional[ProgressCallback] = None,
) -> str:
    """Convert a SymPy matrix and its metadata document into an ``slp-poly`` SLP string."""
    entries = [
        (r, c, expr_to_slp(mat[r, c]))
        for r in range(mat.rows)
        for c in range(mat.cols)
        if mat[r, c] != 0
    ]
    return sparse_matrix_to_slp(
        shape=mat.shape,
        entries=entries,
        doc=doc,
        matrix_name=matrix_name,
        result_name=result_name,
        row_indices=row_indices,
        col_indices=col_indices,
        max_minor=max_minor,
        use_cse=use_cse,
        cse_mode=cse_mode,
        include_comments=include_comments,
        progress_cb=progress_cb,
    )


def convert_yaml_to_slp(
    input_path: Union[str, Path] = "output.yaml",
    output_path: Optional[Union[str, Path]] = None,
    matrix_name: Optional[str] = None,
    result_name: Optional[str] = None,
    row_indices: Optional[Sequence[int]] = None,
    col_indices: Optional[Sequence[int]] = None,
    max_minor: bool = False,
    use_cse: bool = False,
    cse_mode: str = "auto",
    include_comments: bool = True,
    quiet: bool = False,
) -> str:
    """Load matrix YAML from ``input_path``, convert to SLP, and optionally write ``output_path``."""
    t_origin = time.perf_counter()
    log = _make_logger(quiet=quiet, t_origin=t_origin)
    in_path = Path(input_path)

    _emit(log, f"[1/4] Loading matrix YAML from {in_path}...")
    t_load = time.perf_counter()
    shape, entries, doc = load_output_sparse(in_path)
    _emit(
        log,
        f"      Loaded {shape[0]}x{shape[1]} matrix ({len(entries):,} nonzeros, "
        f"mode={doc.get('matrix', {}).get('representation', 'expanded')}, "
        f"vars={len(doc.get('variables', []))}) in {time.perf_counter() - t_load:.2f}s",
    )

    slp_text = sparse_matrix_to_slp(
        shape=shape,
        entries=entries,
        doc=doc,
        matrix_name=matrix_name,
        result_name=result_name,
        row_indices=row_indices,
        col_indices=col_indices,
        max_minor=max_minor,
        use_cse=use_cse,
        cse_mode=cse_mode,
        include_comments=include_comments,
        progress_cb=log,
    )

    if output_path is not None:
        out_str = str(output_path)
        t_write = time.perf_counter()
        if out_str == "-":
            _emit(log, f"[4/4] Writing SLP ({len(slp_text):,} bytes) to stdout...")
            sys.stdout.write(slp_text)
        else:
            out_file = Path(output_path)
            _emit(log, f"[4/4] Writing SLP ({len(slp_text):,} bytes) -> {out_file}...")
            out_file.parent.mkdir(parents=True, exist_ok=True)
            out_file.write_text(slp_text, encoding="utf-8")
            _emit(
                log,
                f"      Wrote {out_file} in {time.perf_counter() - t_write:.2f}s "
                f"(total {time.perf_counter() - t_origin:.2f}s)",
            )

    return slp_text


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Convert a matrix YAML file produced by problem2dixon_matrix.py "
            "into an SLP file for slp-poly."
        )
    )
    parser.add_argument(
        "-i",
        "--input",
        default="output.yaml",
        help="Input YAML file produced by problem2dixon_matrix.py (default: output.yaml)",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="Output .slp file path (default: input path with .slp extension; '-' for stdout)",
    )
    parser.add_argument(
        "--matrix-name",
        default=None,
        help="Identifier name for the sparse matrix in SLP (default: mtx)",
    )
    parser.add_argument(
        "--result-name",
        default=None,
        help="Identifier name for the determinant assignment (default: result)",
    )
    parser.add_argument(
        "--rows",
        default=None,
        help="Comma-separated 0-based row indices for extracting a square submatrix",
    )
    parser.add_argument(
        "--cols",
        default=None,
        help="Comma-separated 0-based column indices for extracting a square submatrix",
    )
    parser.add_argument(
        "--max-minor",
        action="store_true",
        help="Automatically extract a maximal-rank square submatrix (for rectangular or rank-deficient matrices)",
    )
    parser.add_argument(
        "--cse",
        action="store_true",
        help="Apply common subexpression elimination across matrix entries",
    )
    parser.add_argument(
        "--cse-mode",
        choices=["auto", "poly", "sympy"],
        default="auto",
        help=(
            "CSE algorithm when --cse is enabled: 'auto' (default: sympy for small matrices, "
            "fast polynomial monomial+duplicate CSE for large matrices), 'poly', or 'sympy'"
        ),
    )
    parser.add_argument(
        "--no-comments",
        action="store_true",
        help="Omit descriptive '#' comments from the generated SLP file",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Suppress step-by-step progress log messages on stderr",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    in_path = Path(args.input)
    out_path: Union[str, Path] = (
        args.output if args.output is not None else in_path.with_suffix(".slp")
    )

    try:
        t_origin = time.perf_counter()
        log = _make_logger(quiet=args.quiet, t_origin=t_origin)

        _emit(log, f"[1/4] Loading matrix YAML from {in_path}...")
        t_load = time.perf_counter()
        shape, entries, doc = load_output_sparse(in_path)
        _emit(
            log,
            f"      Loaded {shape[0]}x{shape[1]} matrix ({len(entries):,} nonzeros, "
            f"mode={doc.get('matrix', {}).get('representation', 'expanded')}, "
            f"vars={len(doc.get('variables', []))}) in {time.perf_counter() - t_load:.2f}s",
        )

        row_indices = _parse_index_list(args.rows, shape[0], "row")
        col_indices = _parse_index_list(args.cols, shape[1], "col")

        slp_text = sparse_matrix_to_slp(
            shape=shape,
            entries=entries,
            doc=doc,
            matrix_name=args.matrix_name,
            result_name=args.result_name,
            row_indices=row_indices,
            col_indices=col_indices,
            max_minor=args.max_minor,
            use_cse=args.cse,
            cse_mode=args.cse_mode,
            include_comments=not args.no_comments,
            progress_cb=log,
        )

        t_write = time.perf_counter()
        if str(out_path) == "-":
            _emit(log, f"[4/4] Writing SLP ({len(slp_text):,} bytes) to stdout...")
            sys.stdout.write(slp_text)
        else:
            dest = Path(out_path)
            _emit(log, f"[4/4] Writing SLP ({len(slp_text):,} bytes) -> {dest}...")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(slp_text, encoding="utf-8")
            _emit(
                log,
                f"      Wrote {dest} in {time.perf_counter() - t_write:.2f}s "
                f"(total {time.perf_counter() - t_origin:.2f}s)",
            )
            print(f"SUCCESS: Wrote SLP -> {dest}")
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
