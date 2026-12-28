"""Problem loading, metadata computation, and YAML I/O utilities for resultant matrices.

Port of ``Problem2Matrix.mpl``, adapted to clean YAML input and output schemas.
"""

from __future__ import annotations

import math
import platform
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import sympy as sp
import yaml
from sympy.parsing.sympy_parser import (
    convert_xor,
    parse_expr,
    standard_transformations,
)

from lib.dialytic import construct_dialytic_matrix, poly_terms_dict

_TRANSFORMATIONS = standard_transformations + (convert_xor,)


@dataclass
class Problem:
    """A polynomial system definition loaded from YAML."""

    name: str
    nickname: str
    description: str
    variables: List[sp.Symbol]
    parameters: List[sp.Symbol]
    polynomials: List[sp.Expr]
    raw_polynomials: List[str] = field(default_factory=list)
    time_limit: Optional[float] = None
    multipliers: Optional[List[List[sp.Expr]]] = None


def parse_polynomial(
    text: str,
    symbol_table: Dict[str, sp.Symbol],
) -> sp.Expr:
    """Parse a polynomial string (supporting both ``^`` and ``**``) using explicit symbols."""
    return parse_expr(
        str(text),
        local_dict=symbol_table,
        transformations=_TRANSFORMATIONS,
        evaluate=True,
    )


def load_problem(path: Union[str, Path]) -> Problem:
    """Load a polynomial system definition from a YAML file.

    Expected YAML schema::

        name: Equilibrium of a Lorentz system
        nickname: EquLorentz
        description: Equilibrium of a Lorentz system
        time_limit: 120.0          # optional (seconds)
        variables: [x, y, z]       # n variables to eliminate
        parameters: [a, t]         # k remaining parameters
        polynomials:               # n+1 polynomial expressions (^ or ** supported)
          - y*(z - t) - x - a
          - z*(t - x) - y + a
          - t*(x - y) - z + a
          - x*(y - z) - t + a
    """
    path = Path(path)
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)

    if not isinstance(data, dict):
        raise ValueError(f"Input YAML {path} must contain a mapping at the top level")

    var_names = [str(v) for v in data.get("variables", [])]
    param_names = [str(p) for p in data.get("parameters", [])]
    raw_pols = [str(p) for p in data.get("polynomials", [])]

    if not var_names:
        raise ValueError("Input YAML must specify a non-empty 'variables' list")
    if not raw_pols:
        raise ValueError("Input YAML must specify a non-empty 'polynomials' list")

    variables = [sp.Symbol(v) for v in var_names]
    parameters = [sp.Symbol(p) for p in param_names]
    symbol_table: Dict[str, sp.Symbol] = {s.name: s for s in variables + parameters}

    polynomials = [parse_polynomial(p, symbol_table) for p in raw_pols]

    name = str(data.get("name", path.stem))
    nickname = str(data.get("nickname", name))
    description = str(data.get("description", name))
    raw_tl = data.get("time_limit")
    time_limit = float(raw_tl) if raw_tl is not None else None

    raw_mults = data.get("multipliers")
    parsed_mults: Optional[List[List[sp.Expr]]] = None
    if raw_mults is not None:
        var_table = {s.name: s for s in variables}
        parsed_mults = [
            [parse_polynomial(str(m), var_table) for m in group]
            for group in raw_mults
        ]

    return Problem(
        name=name,
        nickname=nickname,
        description=description,
        variables=variables,
        parameters=parameters,
        polynomials=polynomials,
        raw_polynomials=raw_pols,
        time_limit=time_limit,
        multipliers=parsed_mults,
    )


def total_degree(pol: sp.Expr, variables: Sequence[sp.Symbol]) -> int:
    """Compute the exact total degree of ``pol`` in ``variables``."""
    expanded = sp.expand(pol)
    if expanded == 0:
        return 0
    poly = sp.Poly(expanded, *variables)
    return int(poly.total_degree())


def compute_problem_info(problem: Problem) -> Dict[str, Any]:
    """Compute problem metadata including polynomial total degrees and projective bounds.

    Port of ``PrintProblemInfo`` in ``Problem2Matrix.mpl``.
    """
    degs = [total_degree(p, problem.variables) for p in problem.polynomials]
    n_pols = len(degs)
    bounds = [
        int(math.prod(degs[j] for j in range(n_pols) if j != i))
        for i in range(n_pols)
    ]

    poly_entries = []
    for idx, pol in enumerate(problem.polynomials):
        expr_str = (
            problem.raw_polynomials[idx]
            if idx < len(problem.raw_polynomials)
            else str(pol)
        )
        poly_entries.append(
            {
                "expression": expr_str,
                "total_degree": degs[idx],
            }
        )

    return {
        "name": problem.name,
        "nickname": problem.nickname,
        "description": problem.description,
        "variables": [v.name for v in problem.variables],
        "parameters": [p.name for p in problem.parameters],
        "num_polynomials": n_pols,
        "num_variables": len(problem.variables),
        "polynomials": poly_entries,
        "projective_bounds": {
            "per_polynomial": bounds,
            "total": int(sum(bounds)),
        },
    }


def matrix_density(mat: sp.Matrix) -> float:
    """Return percentage of nonzero entries in ``mat`` (0.0 to 100.0).

    Port of ``MatrixDensity`` in ``Problem2Matrix.mpl``.
    """
    total = mat.rows * mat.cols
    if total == 0:
        return 0.0
    nonzeros = sum(
        1
        for r in range(mat.rows)
        for c in range(mat.cols)
        if mat[r, c] != 0
    )
    return nonzeros * 100.0 / total


def format_expr(
    expr: sp.Expr,
    factor_entry: bool = True,
    power_op: str = "**",
) -> str:
    """Format a SymPy expression as a string, optionally factored."""
    val = sp.factor(expr) if factor_entry else expr
    s = str(val)
    if power_op != "**":
        s = s.replace("**", power_op)
    return s


def format_sparse_entries_data(
    shape: Tuple[int, int],
    name: str,
    matrix_type: str,
    row_headers: Sequence[str],
    col_headers: Sequence[str],
    entries: List[Dict[str, Any]],
    total_time: float,
    representation: str = "expanded",
) -> Dict[str, Any]:
    """Assemble the YAML ``matrix`` dict from pre-formatted sparse entries."""
    n_rows, n_cols = shape
    total_cells = n_rows * n_cols
    density = (len(entries) * 100.0 / total_cells) if total_cells > 0 else 0.0

    return {
        "name": name,
        "type": matrix_type,
        "representation": representation,
        "shape": [n_rows, n_cols],
        "row_headers": list(row_headers),
        "col_headers": list(col_headers),
        "total_time": round(float(total_time), 6),
        "density": round(density, 3),
        "nonzeros": len(entries),
        "storage": "sparse",
        "indexing": "0-based",
        "entries": entries,
    }


def format_matrix_data(
    mat: sp.Matrix,
    name: str,
    matrix_type: str,
    row_headers: Sequence[sp.Expr],
    col_headers: Sequence[sp.Expr],
    total_time: float,
    factor_entries: bool = True,
    power_op: str = "**",
) -> Dict[str, Any]:
    """Serialize a SymPy polynomial matrix into a sparse dictionary for YAML output.

    Port of ``PrintMatrix``, ``PrintMatrixType``, ``PrintRowHeader``, and ``PrintColHeader``.
    """
    entries: List[Dict[str, Any]] = []
    for r in range(mat.rows):
        for c in range(mat.cols):
            val = mat[r, c]
            if val != 0:
                entries.append(
                    {
                        "row": r,
                        "col": c,
                        "value": format_expr(
                            val, factor_entry=factor_entries, power_op=power_op
                        ),
                    }
                )

    return format_sparse_entries_data(
        shape=(mat.rows, mat.cols),
        name=name,
        matrix_type=matrix_type,
        row_headers=[
            format_expr(h, factor_entry=False, power_op=power_op) for h in row_headers
        ],
        col_headers=[
            format_expr(h, factor_entry=False, power_op=power_op) for h in col_headers
        ],
        entries=entries,
        total_time=total_time,
    )


def build_dialytic_matrix_data(
    multipliers: Sequence[Sequence[sp.Expr]],
    pols: Sequence[sp.Expr],
    variables: Sequence[sp.Symbol],
    mtx_name: str = "Elimination",
    order: str = "plex",
    groupby: str = "polynomial",
    factor_entries: bool = True,
    power_op: str = "**",
) -> Dict[str, Any]:
    """Replace polynomial coefficients by ``_c{i}_{j}`` symbols and build a dialytic matrix.

    Port of ``PrintDialyticMatrix`` in ``Problem2Matrix.mpl``.
    """
    import time

    coefficients: List[Dict[str, Any]] = []
    new_pols: List[sp.Expr] = []

    for i, pol in enumerate(pols, start=1):
        terms = poly_terms_dict(sp.expand(pol), variables)
        new_pol = sp.S.Zero
        for j, (mon, coeff) in enumerate(terms.items(), start=1):
            c_sym = sp.Symbol(f"_c{i}_{j}")
            coefficients.append(
                {
                    "symbol": c_sym.name,
                    "expression": format_expr(
                        coeff, factor_entry=factor_entries, power_op=power_op
                    ),
                    "monomial": format_expr(mon, factor_entry=False, power_op=power_op),
                    "polynomial_index": i - 1,
                }
            )
            new_pol = new_pol + c_sym * mon
        new_pols.append(new_pol)

    t0 = time.perf_counter()
    mtx, row_h, col_h = construct_dialytic_matrix(
        multipliers, new_pols, variables, order=order, groupby=groupby
    )
    elapsed = time.perf_counter() - t0

    return {
        "coefficients": coefficients,
        "matrix": format_matrix_data(
            mtx,
            name=mtx_name,
            matrix_type="Dialytic",
            row_headers=row_h,
            col_headers=col_h,
            total_time=elapsed,
            factor_entries=False,
            power_op=power_op,
        ),
    }


def build_program_metadata(
    name: str = "Problem2DixonMatrix",
    description: str = "Creates Dixon Matrix given a polynomial system",
    version: str = "0.100",
    time_limit: Optional[float] = None,
) -> Dict[str, Any]:
    """Create the ``program`` metadata block matching ``Problem2DixonMatrix.mpl``."""
    return {
        "name": name,
        "description": description,
        "version": version,
        "run_by": f"Python {platform.python_version()} / SymPy {sp.__version__}",
        "run_on": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "run_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "time_limit": time_limit,
    }


_YAML_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
_YAML_DUMPER = getattr(yaml, "CSafeDumper", yaml.SafeDumper)


def load_output_sparse(
    path: Union[str, Path],
) -> Tuple[Tuple[int, int], List[Tuple[int, int, str]], Dict[str, Any]]:
    """Fast loader returning ``((n_rows, n_cols), [(r0, c0, value_str), ...], doc)``.

    Avoids SymPy ``parse_expr`` overhead for large matrices (e.g. PDE 122x122).
    Coordinates ``(r0, c0)`` are normalized to 0-based indices.
    """
    path = Path(path)
    with path.open("r", encoding="utf-8") as fh:
        doc = yaml.load(fh, Loader=_YAML_LOADER)

    if doc.get("status") != "SUCCESS":
        raise RuntimeError(
            f"Output file {path} does not have SUCCESS status: {doc.get('error_message')}"
        )

    mtx_info = doc["matrix"]
    n_rows, n_cols = int(mtx_info["shape"][0]), int(mtx_info["shape"][1])
    offset = 1 if mtx_info.get("indexing") == "1-based" else 0
    entries = [
        (int(item["row"]) - offset, int(item["col"]) - offset, str(item["value"]))
        for item in mtx_info.get("entries", [])
    ]
    return (n_rows, n_cols), entries, doc


def load_output_matrix(
    path: Union[str, Path],
    expand_definitions: bool = False,
) -> Tuple[sp.Matrix, Dict[str, Any]]:
    """Load an output YAML file back into a SymPy Matrix and full document dict.

    When ``expand_definitions=True`` and the YAML uses ``coeff`` or ``lambda`` mode,
    substitutes ``lambda_minors`` determinants and ``definitions`` back into the matrix
    to recover expressions in the original parameters.
    """
    (n_rows, n_cols), entries, doc = load_output_sparse(path)
    var_names = [str(v) for v in doc.get("variables", [])]
    sym_table: Dict[str, sp.Symbol] = {v: sp.Symbol(v) for v in var_names}

    for defn in doc.get("definitions", []):
        name = str(defn["symbol"])
        sym_table[name] = sp.Symbol(name)

    lam_info = doc.get("lambda_minors")
    if isinstance(lam_info, dict):
        for minor in lam_info.get("minors", []):
            name = str(minor["symbol"])
            sym_table[name] = sp.Symbol(name)

    grid = [[sp.S.Zero] * n_cols for _ in range(n_rows)]
    for r, c, val_str in entries:
        grid[r][c] = parse_polynomial(val_str, sym_table)

    mat = sp.Matrix(n_rows, n_cols, lambda r, c: grid[r][c])

    if expand_definitions:
        if isinstance(lam_info, dict):
            f_rows, f_cols = lam_info["coeff_matrix_shape"]
            f_grid = [[sp.S.Zero] * f_cols for _ in range(f_rows)]
            for item in lam_info.get("coeff_matrix_entries", []):
                f_grid[int(item["row"])][int(item["col"])] = parse_polynomial(
                    str(item["value"]), sym_table
                )
            f_mat = sp.Matrix(f_rows, f_cols, lambda r, c: f_grid[r][c])
            lam_subs = {
                sym_table[str(m["symbol"])]: f_mat[:, [int(c) for c in m["cols"]]].det()
                for m in lam_info.get("minors", [])
            }
            mat = mat.subs(lam_subs)

        defs = doc.get("definitions", [])
        if defs:
            def_subs = {
                sym_table[str(d["symbol"])]: parse_polynomial(str(d["expression"]), sym_table)
                for d in defs
            }
            mat = mat.subs(def_subs)

    return mat, doc


def write_output_yaml(document: Dict[str, Any], path: Union[str, Path]) -> None:
    """Write a result dictionary cleanly to a YAML file (using C-accelerated dumper if available)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        yaml.dump(
            document,
            fh,
            Dumper=_YAML_DUMPER,
            sort_keys=False,
            default_flow_style=False,
            allow_unicode=True,
            width=120,
        )
