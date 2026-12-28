"""CLI script to compute Dixon resultant matrices from YAML polynomial systems.

Port of ``Problem2DixonMatrix.mpl`` using SymPy and YAML I/O.
Accepts either a single input YAML file or a directory of YAML files.

Usage::

    python problem2dixon_matrix.py
    python problem2dixon_matrix.py -i pol-systems/KSY94-exp.yaml -o output.yaml
    python problem2dixon_matrix.py -i pol-systems/PDE.yaml -o PDE-output.yaml --col-order plex --power-op "^"
    python problem2dixon_matrix.py -i pol-systems/StewartPlatform7x7.yaml -o stewart.yaml --mode lambda
    python problem2dixon_matrix.py -i pol-systems -o dixon-matrices
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from lib.dixon import (
    dixon_matrix_coeff_sparse,
    dixon_matrix_lambda_sparse,
    dixon_matrix_sparse,
)
from lib.runner import (
    add_common_cli_args,
    format_summary_table,
    run_directory_to_matrices,
    run_problem_to_matrix,
)
from problem2matrix import format_sparse_entries_data, load_problem


def _dixon_worker(
    input_path_str: str,
    mode: str,
    row_order: str,
    col_order: str,
    factor_mode: str,
    power_op: str,
    log: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Compute Dixon matrix payload (top-level picklable worker for subprocess timeouts)."""
    problem = load_problem(input_path_str)
    t0 = time.perf_counter()
    definitions: List[Dict[str, str]] = []
    lambda_minors: Optional[Dict[str, Any]] = None

    if mode == "expanded":
        shape, row_h, col_h, entries = dixon_matrix_sparse(
            problem.polynomials,
            problem.variables,
            row_order=row_order,
            col_order=col_order,
            factor_mode=factor_mode,
            power_op=power_op,
            progress_cb=log,
        )
    elif mode == "coeff":
        shape, row_h, col_h, entries, definitions = dixon_matrix_coeff_sparse(
            problem.polynomials,
            problem.variables,
            parameters=problem.parameters,
            row_order=row_order,
            col_order=col_order,
            factor_mode=factor_mode,
            power_op=power_op,
            progress_cb=log,
        )
    elif mode == "lambda":
        shape, row_h, col_h, entries, definitions, lambda_minors = (
            dixon_matrix_lambda_sparse(
                problem.polynomials,
                problem.variables,
                parameters=problem.parameters,
                row_order=row_order,
                col_order=col_order,
                power_op=power_op,
                progress_cb=log,
            )
        )
    else:
        raise ValueError(
            f"Unsupported mode {mode!r}; choose 'expanded', 'coeff', or 'lambda'"
        )

    elapsed = time.perf_counter() - t0
    matrix_data = format_sparse_entries_data(
        shape=shape,
        name="Elimination",
        matrix_type="Dixon",
        row_headers=row_h,
        col_headers=col_h,
        entries=entries,
        total_time=elapsed,
        representation=mode,
    )
    return {
        "matrix": matrix_data,
        "definitions": definitions,
        "lambda_minors": lambda_minors,
    }


def run_problem_to_dixon_matrix(
    input_path: Union[str, Path] = "input.yaml",
    output_path: Union[str, Path] = "output.yaml",
    time_limit: Optional[float] = None,
    mode: str = "expanded",
    row_order: str = "tdeg",
    col_order: str = "tdeg",
    factor_entries: bool = True,
    factor_mode: Optional[str] = None,
    power_op: str = "**",
    enforce_timeout: bool = True,
    quiet: bool = False,
) -> Dict[str, Any]:
    """Load polynomial system from ``input_path``, compute Dixon matrix, write ``output_path``."""
    resolved_factor_mode = (
        factor_mode
        if factor_mode is not None
        else ("auto" if factor_entries else "none")
    )
    return run_problem_to_matrix(
        input_path=input_path,
        output_path=output_path,
        program_name="Problem2DixonMatrix",
        program_description="Creates Dixon Matrix given a polynomial system",
        worker_fn=_dixon_worker,
        worker_kwargs={
            "input_path_str": str(input_path),
            "mode": mode,
            "row_order": row_order,
            "col_order": col_order,
            "factor_mode": resolved_factor_mode,
            "power_op": power_op,
        },
        time_limit=time_limit,
        enforce_timeout=enforce_timeout,
        quiet=quiet,
        log_details=f"mode: {mode}, factor: {resolved_factor_mode}",
        timeout_label="Dixon matrix computation",
    )


def run_directory_to_dixon_matrices(
    input_dir: Union[str, Path],
    output_dir: Union[str, Path] = "dixon-matrices",
    suffix: str = "-dixon-matrix",
    time_limit: Optional[float] = None,
    mode: str = "expanded",
    row_order: str = "tdeg",
    col_order: str = "tdeg",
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
        run_single_fn=lambda in_f, out_f: run_problem_to_dixon_matrix(
            input_path=in_f,
            output_path=out_f,
            time_limit=time_limit,
            mode=mode,
            row_order=row_order,
            col_order=col_order,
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
            "Compute Dixon resultant matrices for a YAML polynomial system "
            "or a directory of YAML polynomial systems."
        )
    )
    add_common_cli_args(
        parser,
        default_suffix="-dixon-matrix",
        default_output_dir="dixon-matrices",
    )
    parser.add_argument(
        "--mode",
        choices=["expanded", "coeff", "lambda"],
        default="expanded",
        help=(
            "Matrix representation mode: 'expanded' (default: fully expanded parameter polynomials), "
            "'coeff' (abstract compound monomial coefficients into c0, c1, ... definitions), or "
            "'lambda' (Cauchy-Binet bracket decomposition with unexpanded minor determinants)"
        ),
    )
    parser.add_argument(
        "--row-order",
        default="tdeg",
        help="Monomial order for rows: tdeg, plex, grlex, grevlex, lex (default: tdeg)",
    )
    parser.add_argument(
        "--col-order",
        default="tdeg",
        help="Monomial order for columns: tdeg, plex, grlex, grevlex, lex (default: tdeg)",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    factor_mode = "none" if args.no_factor else args.factor
    in_path = Path(args.input)

    if in_path.is_dir():
        out_dir = Path(args.output) if args.output is not None else Path("dixon-matrices")
        results, total_wall = run_directory_to_dixon_matrices(
            input_dir=in_path,
            output_dir=out_dir,
            suffix=args.suffix,
            time_limit=args.time_limit,
            mode=args.mode,
            row_order=args.row_order,
            col_order=args.col_order,
            factor_mode=factor_mode,
            power_op=args.power_op,
            enforce_timeout=not args.in_process,
            quiet=args.quiet,
        )
        print(format_summary_table(results, total_wall))
        return 0 if all(r["status"] == "SUCCESS" for r in results) else 1

    out_path = Path(args.output) if args.output is not None else Path("output.yaml")
    doc = run_problem_to_dixon_matrix(
        input_path=in_path,
        output_path=out_path,
        time_limit=args.time_limit,
        mode=args.mode,
        row_order=args.row_order,
        col_order=args.col_order,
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
