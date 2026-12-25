"""Convert a resultant matrix YAML file (from ``problem2dixon_matrix.py``) to ``slp-poly`` SLP format.

Generates a Straight-Line Program (``.slp``) compatible with
https://github.com/cherba29/slp-poly (Maple-like sparse array + ``det(...)`` syntax).

Usage::

    python mtx2slp.py
    python mtx2slp.py -i output.yaml -o output.slp
    python mtx2slp.py -i ksy94-output.yaml -o ksy94.slp --max-minor
    python mtx2slp.py -i output.yaml -o output.slp --cse
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

import sympy as sp
from sympy.polys.matrices import DomainMatrix

from problem2matrix import load_output_matrix

_RESERVED_KEYWORDS: Set[str] = {"table", "array", "det"}
_VALID_ID_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
# Scanner.ll rule: _[[:alnum:]_]+_ enters comment_state and skips until ';'
_COMMENT_TRAP_RE = re.compile(r"^_[A-Za-z0-9_]+_$")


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


def _fresh_cse_symbols(forbidden: Set[str]) -> Iterable[sp.Symbol]:
    """Yield SymPy Symbols ``t0, t1, ...`` guaranteed not to clash with SLP names."""
    idx = 0
    while True:
        name = f"t{idx}"
        idx += 1
        if (
            name not in forbidden
            and name not in _RESERVED_KEYWORDS
            and not _COMMENT_TRAP_RE.match(name)
        ):
            yield sp.Symbol(name)


def expr_to_slp(expr: sp.Expr) -> str:
    """Format a SymPy expression into ``slp-poly`` arithmetic syntax (using ``^`` for powers)."""
    text = str(expr).replace("**", "^")
    return text


def select_max_rank_minor(
    mat: sp.Matrix,
    var_names: Sequence[str],
    start_prime: int = 137,
) -> Tuple[List[int], List[int]]:
    """Select 0-based ``(row_indices, col_indices)`` of a maximal-rank square submatrix.

    Uses exact rational RREF on a prime-specialized numeric matrix (matching the prime
    specialization scheme in ``lib/dixon.py``).
    """
    if mat.rows == 0 or mat.cols == 0:
        raise ValueError("Cannot select a minor from an empty matrix")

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


def matrix_to_slp(
    mat: sp.Matrix,
    doc: Dict[str, Any],
    matrix_name: Optional[str] = None,
    result_name: Optional[str] = None,
    row_indices: Optional[Sequence[int]] = None,
    col_indices: Optional[Sequence[int]] = None,
    max_minor: bool = False,
    use_cse: bool = False,
    include_comments: bool = True,
) -> str:
    """Convert a SymPy matrix and its metadata document into an ``slp-poly`` SLP string."""
    param_names: List[str] = [str(v) for v in doc.get("variables", [])]
    free_names = {s.name for s in mat.free_symbols}
    all_param_names = list(dict.fromkeys(param_names + sorted(free_names)))

    for p_name in all_param_names:
        validate_slp_identifier(p_name, kind="variable/parameter")

    # Select submatrix if requested
    if max_minor and (row_indices is not None or col_indices is not None):
        raise ValueError("Cannot combine --max-minor with explicit --rows / --cols")

    if max_minor:
        sel_rows, sel_cols = select_max_rank_minor(mat, all_param_names)
    else:
        sel_rows = list(row_indices) if row_indices is not None else list(range(mat.rows))
        sel_cols = list(col_indices) if col_indices is not None else list(range(mat.cols))

    sub_mat = mat.extract(sel_rows, sel_cols)
    n_rows, n_cols = sub_mat.shape

    if n_rows == 0 or n_cols == 0:
        raise ValueError("Resulting matrix is empty; cannot compute determinant")
    if n_rows != n_cols:
        raise ValueError(
            f"Matrix is {n_rows}x{n_cols}, but slp-poly det(...) requires a square matrix. "
            f"Pass --max-minor to automatically extract a maximal-rank square submatrix, "
            f"or specify square --rows and --cols."
        )

    # Choose non-colliding matrix and result names
    forbidden: Set[str] = set(all_param_names)
    if matrix_name is not None:
        validate_slp_identifier(matrix_name, kind="matrix name")
        if matrix_name in forbidden:
            raise ValueError(
                f"Matrix name {matrix_name!r} collides with a polynomial parameter"
            )
        mtx_id = matrix_name
    else:
        mtx_id = _choose_safe_name("mtx", forbidden)
    forbidden.add(mtx_id)

    if result_name is not None:
        validate_slp_identifier(result_name, kind="result name")
        if result_name in forbidden:
            raise ValueError(
                f"Result name {result_name!r} collides with a parameter or matrix name"
            )
        res_id = result_name
    else:
        res_id = _choose_safe_name("result", forbidden)
    forbidden.add(res_id)

    # Collect nonzero entries (1-based coordinates for slp-poly)
    nonzero_coords: List[Tuple[int, int]] = []
    nonzero_exprs: List[sp.Expr] = []
    for r in range(n_rows):
        for c in range(n_cols):
            val = sub_mat[r, c]
            if val != 0:
                nonzero_coords.append((r + 1, c + 1))
                nonzero_exprs.append(val)

    # Optional Common Subexpression Elimination
    cse_assignments: List[Tuple[sp.Symbol, sp.Expr]] = []
    if use_cse and nonzero_exprs:
        cse_assignments, reduced_exprs = sp.cse(
            nonzero_exprs,
            symbols=_fresh_cse_symbols(forbidden),
        )
        nonzero_exprs = list(reduced_exprs)

    # Build SLP text
    lines: List[str] = []
    if include_comments:
        prb_info = doc.get("problem", {})
        mtx_info = doc.get("matrix", {})
        prb_name = prb_info.get("name", "Polynomial System")
        mtx_type = mtx_info.get("type", "Resultant")
        lines.append(f"# SLP for {mtx_type} matrix determinant: {prb_name}")
        if all_param_names:
            lines.append(f"# Variables: {', '.join(all_param_names)}")
        if (n_rows, n_cols) != mat.shape:
            lines.append(
                f"# Submatrix: {n_rows}x{n_cols} extracted from {mat.rows}x{mat.cols} "
                f"(0-based rows={sel_rows}, cols={sel_cols})"
            )
        else:
            lines.append(f"# Matrix size: {n_rows}x{n_cols}, nonzeros: {len(nonzero_coords)}")
        lines.append("")

    for sym, sub_expr in cse_assignments:
        lines.append(f"{sym.name} := {expr_to_slp(sub_expr)};")
    if cse_assignments:
        lines.append("")

    lines.append(f"{mtx_id} := array(`sparse`, 1..{n_rows}, 1..{n_cols}, [")
    if nonzero_coords:
        for idx, ((r1, c1), expr) in enumerate(zip(nonzero_coords, nonzero_exprs)):
            comma = "," if idx + 1 < len(nonzero_coords) else ""
            lines.append(f"  ({r1},{c1}) = {expr_to_slp(expr)}{comma}")
    else:
        # Parser.yy requires at least one entry inside matrix_entries
        lines.append("  (1,1) = 0")
    lines.append("]);")
    lines.append(f"{res_id} := det({mtx_id});")
    lines.append("")

    return "\n".join(lines)


def convert_yaml_to_slp(
    input_path: Union[str, Path] = "output.yaml",
    output_path: Optional[Union[str, Path]] = None,
    matrix_name: Optional[str] = None,
    result_name: Optional[str] = None,
    row_indices: Optional[Sequence[int]] = None,
    col_indices: Optional[Sequence[int]] = None,
    max_minor: bool = False,
    use_cse: bool = False,
    include_comments: bool = True,
) -> str:
    """Load matrix YAML from ``input_path``, convert to SLP, and optionally write ``output_path``."""
    in_path = Path(input_path)
    mat, doc = load_output_matrix(in_path)

    slp_text = matrix_to_slp(
        mat=mat,
        doc=doc,
        matrix_name=matrix_name,
        result_name=result_name,
        row_indices=row_indices,
        col_indices=col_indices,
        max_minor=max_minor,
        use_cse=use_cse,
        include_comments=include_comments,
    )

    if output_path is not None:
        out_str = str(output_path)
        if out_str == "-":
            sys.stdout.write(slp_text)
        else:
            out_file = Path(output_path)
            out_file.parent.mkdir(parents=True, exist_ok=True)
            out_file.write_text(slp_text, encoding="utf-8")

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
        help="Apply SymPy common subexpression elimination across matrix entries",
    )
    parser.add_argument(
        "--no-comments",
        action="store_true",
        help="Omit descriptive '#' comments from the generated SLP file",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    in_path = Path(args.input)
    out_path: Union[str, Path]
    if args.output is not None:
        out_path = args.output
    else:
        out_path = in_path.with_suffix(".slp")

    try:
        mat, doc = load_output_matrix(in_path)
        row_indices = _parse_index_list(args.rows, mat.rows, "row")
        col_indices = _parse_index_list(args.cols, mat.cols, "col")

        slp_text = matrix_to_slp(
            mat=mat,
            doc=doc,
            matrix_name=args.matrix_name,
            result_name=args.result_name,
            row_indices=row_indices,
            col_indices=col_indices,
            max_minor=args.max_minor,
            use_cse=args.cse,
            include_comments=not args.no_comments,
        )

        if str(out_path) == "-":
            sys.stdout.write(slp_text)
        else:
            dest = Path(out_path)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(slp_text, encoding="utf-8")
            print(f"SUCCESS: Wrote SLP -> {dest}")
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
