"""CLI script to compute Dialytic (Sylvester-type) resultant matrices from YAML polynomial systems.

Supports three multiplier strategies:
  - ``dixon`` (default): Dixon-Dialytic multipliers (Chtcherba & Kapur, ``g * Theta = T * M``)
    extracted via fast prime-specialized Dixon supports.
  - ``macaulay``: Classical Macaulay total-degree Sylvester multipliers up to critical degree ``D``.
  - ``custom``: Explicit multiplier sets supplied via ``multipliers:`` in the input YAML or
    ``--multipliers <file.yaml>``.

Accepts either a single input YAML file or a directory of YAML files, and outputs
matrix YAML files directly consumable by ``mtx2slp.py`` for ``slp-poly``.

Usage::

    python problem2dialytic_matrix.py
    python problem2dialytic_matrix.py -i pol-systems/KSY94-exp.yaml -o ksy94-dialytic.yaml
    python problem2dialytic_matrix.py -i pol-systems/StewartPlatform7x7.yaml -o stewart-dialytic.yaml --mode coeff
    python problem2dialytic_matrix.py -i pol-systems/EquLorentz.yaml -o lorentz-mac.yaml --method macaulay
    python problem2dialytic_matrix.py -i pol-systems -o dialytic-matrices
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import sympy as sp
import yaml

from lib.dialytic import dialytic_matrix_sparse
from lib.runner import (
    add_common_cli_args,
    format_summary_table,
    run_directory_to_matrices,
    run_problem_to_matrix,
)
from problem2matrix import format_sparse_entries_data, load_problem, parse_polynomial


def _load_multipliers_file(
    path: Union[str, Path],
    variables: Sequence[sp.Symbol],
) -> List[List[sp.Expr]]:
    """Load explicit multiplier sets from a YAML file (either top-level list or ``multipliers:`` key)."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        raw = raw.get("multipliers")
    if not isinstance(raw, list):
        raise ValueError(
            f"Multipliers file {path} must contain a list of multiplier lists "
            f"(or a mapping with a 'multipliers' key)"
        )
    var_table = {v.name: v for v in variables}
    return [[parse_polynomial(str(m), var_table) for m in group] for group in raw]


def _dialytic_worker(
    input_path_str: str,
    method: str,
    mode: str,
    g_str: str,
    target_degree: Optional[int],
    multipliers_path: Optional[str],
    col_order: str,
    groupby: str,
    factor_mode: str,
    power_op: str,
    log: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Compute Dialytic matrix payload (top-level picklable worker for subprocess timeouts)."""
    problem = load_problem(input_path_str)
    sym_table = {s.name: s for s in problem.variables + problem.parameters}
    g_expr = parse_polynomial(g_str, sym_table)

    custom_mults: Optional[List[List[sp.Expr]]] = None
    if multipliers_path is not None:
        custom_mults = _load_multipliers_file(multipliers_path, problem.variables)
    elif problem.multipliers is not None:
        custom_mults = problem.multipliers

    t0 = time.perf_counter()
    shape, row_h, col_h, entries, definitions, dialytic_meta = dialytic_matrix_sparse(
        pols=problem.polynomials,
        variables=problem.variables,
        parameters=problem.parameters,
        method=method,
        multipliers=custom_mults,
        g=g_expr,
        target_degree=target_degree,
        mode=mode,
        col_order=col_order,
        groupby=groupby,
        factor_mode=factor_mode,
        power_op=power_op,
        progress_cb=log,
    )
    elapsed = time.perf_counter() - t0

    matrix_data = format_sparse_entries_data(
        shape=shape,
        name="Elimination",
        matrix_type="Dialytic",
        row_headers=row_h,
        col_headers=col_h,
        entries=entries,
        total_time=elapsed,
        representation=mode,
    )
    return {
        "matrix": matrix_data,
        "definitions": definitions,
        "dialytic": dialytic_meta,
    }


def run_problem_to_dialytic_matrix(
    input_path: Union[str, Path] = "input.yaml",
    output_path: Union[str, Path] = "output-dialytic.yaml",
    time_limit: Optional[float] = None,
    method: str = "dixon",
    mode: str = "expanded",
    g: str = "1",
    target_degree: Optional[int] = None,
    multipliers_path: Optional[Union[str, Path]] = None,
    col_order: str = "plex",
    groupby: str = "polynomial",
    factor_entries: bool = True,
    factor_mode: Optional[str] = None,
    power_op: str = "**",
    enforce_timeout: bool = True,
    quiet: bool = False,
) -> Dict[str, Any]:
    """Load polynomial system from ``input_path``, compute Dialytic matrix, write ``output_path``."""
    resolved_factor_mode = (
        factor_mode
        if factor_mode is not None
        else ("auto" if factor_entries else "none")
    )
    effective_method = "custom" if (multipliers_path is not None and method == "dixon") else method

    return run_problem_to_matrix(
        input_path=input_path,
        output_path=output_path,
        program_name="Problem2DialyticMatrix",
        program_description="Creates Dialytic (Sylvester-type) Matrix given a polynomial system",
        worker_fn=_dialytic_worker,
        worker_kwargs={
            "input_path_str": str(input_path),
            "method": effective_method,
            "mode": mode,
            "g_str": str(g),
            "target_degree": target_degree,
            "multipliers_path": str(multipliers_path) if multipliers_path is not None else None,
            "col_order": col_order,
            "groupby": groupby,
            "factor_mode": resolved_factor_mode,
            "power_op": power_op,
        },
        time_limit=time_limit,
        enforce_timeout=enforce_timeout,
        quiet=quiet,
        log_details=(
            f"method: {effective_method}, mode: {mode}, groupby: {groupby}, "
            f"factor: {resolved_factor_mode}"
        ),
        timeout_label="Dialytic matrix computation",
    )


def run_directory_to_dialytic_matrices(
    input_dir: Union[str, Path],
    output_dir: Union[str, Path] = "dialytic-matrices",
    suffix: str = "-dialytic-matrix",
    time_limit: Optional[float] = None,
    method: str = "dixon",
    mode: str = "expanded",
    g: str = "1",
    target_degree: Optional[int] = None,
    col_order: str = "plex",
    groupby: str = "polynomial",
    factor_mode: str = "auto",
    power_op: str = "**",
    enforce_timeout: bool = True,
    quiet: bool = False,
) -> Tuple[List[Dict[str, Any]], float]:
    """Process all ``*.yaml`` / ``*.yml`` polynomial systems in ``input_dir``."""
    return run_directory_to_matrices(
        input_dir=input_dir,
        output_dir=output_dir,
        suffix=suffix,
        run_single_fn=lambda in_f, out_f: run_problem_to_dialytic_matrix(
            input_path=in_f,
            output_path=out_f,
            time_limit=time_limit,
            method=method,
            mode=mode,
            g=g,
            target_degree=target_degree,
            col_order=col_order,
            groupby=groupby,
            factor_mode=factor_mode,
            power_op=power_op,
            enforce_timeout=enforce_timeout,
            quiet=quiet,
        ),
        quiet=quiet,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compute Dialytic (Sylvester-type) resultant matrices for a YAML "
            "polynomial system or a directory of YAML polynomial systems."
        )
    )
    add_common_cli_args(
        parser,
        default_suffix="-dialytic-matrix",
        default_output_dir="dialytic-matrices",
    )
    parser.add_argument(
        "--method",
        choices=["dixon", "macaulay", "custom"],
        default="dixon",
        help=(
            "Multiplier selection method: 'dixon' (default: Dixon-Dialytic multipliers from "
            "g * Theta = T * M), 'macaulay' (classical total-degree Macaulay multipliers), "
            "or 'custom' (explicit multipliers from input YAML or --multipliers)"
        ),
    )
    parser.add_argument(
        "--g",
        default="1",
        help="Multiplier polynomial g for --method dixon (default: '1')",
    )
    parser.add_argument(
        "--degree",
        type=int,
        default=None,
        help="Override Macaulay critical degree D when using --method macaulay",
    )
    parser.add_argument(
        "--multipliers",
        default=None,
        help="Path to YAML file specifying explicit multiplier sets (sets --method custom)",
    )
    parser.add_argument(
        "--mode",
        choices=["expanded", "coeff"],
        default="expanded",
        help=(
            "Matrix entry representation: 'expanded' (default: original parameter expressions) "
            "or 'coeff' (abstract compound coefficients into c0, c1, ... definitions)"
        ),
    )
    parser.add_argument(
        "--col-order",
        default="plex",
        help="Monomial order for matrix columns: plex, tdeg, grlex, grevlex, lex (default: plex)",
    )
    parser.add_argument(
        "--groupby",
        choices=["polynomial", "multiplier"],
        default="polynomial",
        help="Row grouping: 'polynomial' (default) or 'multiplier'",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    factor_mode = "none" if args.no_factor else args.factor
    in_path = Path(args.input)

    if in_path.is_dir():
        out_dir = Path(args.output) if args.output is not None else Path("dialytic-matrices")
        results, total_wall = run_directory_to_dialytic_matrices(
            input_dir=in_path,
            output_dir=out_dir,
            suffix=args.suffix,
            time_limit=args.time_limit,
            method=args.method,
            mode=args.mode,
            g=args.g,
            target_degree=args.degree,
            col_order=args.col_order,
            groupby=args.groupby,
            factor_mode=factor_mode,
            power_op=args.power_op,
            enforce_timeout=not args.in_process,
            quiet=args.quiet,
        )
        print(format_summary_table(results, total_wall))
        return 0 if all(r["status"] == "SUCCESS" for r in results) else 1

    out_path = Path(args.output) if args.output is not None else Path("output-dialytic.yaml")
    doc = run_problem_to_dialytic_matrix(
        input_path=in_path,
        output_path=out_path,
        time_limit=args.time_limit,
        method=args.method,
        mode=args.mode,
        g=args.g,
        target_degree=args.degree,
        multipliers_path=args.multipliers,
        col_order=args.col_order,
        groupby=args.groupby,
        factor_mode=factor_mode,
        power_op=args.power_op,
        enforce_timeout=not args.in_process,
        quiet=args.quiet,
    )
    if doc["status"] == "SUCCESS":
        m = doc["matrix"]
        print(
            f"SUCCESS: Computed {m['shape'][0]}x{m['shape'][1]} {m['type']} matrix "
            f"(density {m['density']:.3f}%, {m['total_time']:.3f}s) -> {out_path}"
        )
        return 0
    print(f"ERROR: {doc.get('error_message', 'Unknown error')} -> {out_path}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
