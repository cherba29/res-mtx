"""CLI script to compute a Dixon resultant matrix from a YAML polynomial system.

Port of ``Problem2DixonMatrix.mpl`` using SymPy and YAML I/O.

Usage::

    python problem2dixon_matrix.py
    python problem2dixon_matrix.py -i pol-systems/KSY94-exp.yaml -o output.yaml
    python problem2dixon_matrix.py -i input.yaml -o output.yaml --time-limit 60
"""

from __future__ import annotations

import argparse
import multiprocessing
import time
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

from lib.dixon import dixon_matrix
from problem2matrix import (
    Problem,
    build_program_metadata,
    compute_problem_info,
    format_matrix_data,
    load_problem,
    write_output_yaml,
)


def _dixon_worker(
    input_path_str: str,
    row_order: str,
    col_order: str,
    factor_entries: bool,
    power_op: str,
    queue: "multiprocessing.Queue[Tuple[str, Any]]",
) -> None:
    """Subprocess worker enabling cross-platform (including Windows) time limits."""
    try:
        problem = load_problem(input_path_str)
        t0 = time.perf_counter()
        mtx, row_h, col_h = dixon_matrix(
            problem.polynomials,
            problem.variables,
            row_order=row_order,
            col_order=col_order,
        )
        elapsed = time.perf_counter() - t0
        matrix_data = format_matrix_data(
            mtx,
            name="Elimination",
            matrix_type="Dixon",
            row_headers=row_h,
            col_headers=col_h,
            total_time=elapsed,
            factor_entries=factor_entries,
            power_op=power_op,
        )
        queue.put(("ok", matrix_data))
    except Exception as exc:  # pragma: no cover - surfaced to parent
        queue.put(("error", f"{type(exc).__name__}: {exc}"))


def _compute_matrix_with_timeout(
    input_path: Path,
    problem: Problem,
    time_limit: Optional[float],
    row_order: str,
    col_order: str,
    factor_entries: bool,
    power_op: str,
) -> Dict[str, Any]:
    if time_limit is None or time_limit <= 0:
        t0 = time.perf_counter()
        mtx, row_h, col_h = dixon_matrix(
            problem.polynomials,
            problem.variables,
            row_order=row_order,
            col_order=col_order,
        )
        elapsed = time.perf_counter() - t0
        return format_matrix_data(
            mtx,
            name="Elimination",
            matrix_type="Dixon",
            row_headers=row_h,
            col_headers=col_h,
            total_time=elapsed,
            factor_entries=factor_entries,
            power_op=power_op,
        )

    ctx = multiprocessing.get_context("spawn")
    queue: "multiprocessing.Queue[Tuple[str, Any]]" = ctx.Queue()
    proc = ctx.Process(
        target=_dixon_worker,
        args=(str(input_path), row_order, col_order, factor_entries, power_op, queue),
    )
    proc.start()
    proc.join(timeout=time_limit)

    if proc.is_alive():
        proc.terminate()
        proc.join()
        raise TimeoutError(f"Dixon matrix computation exceeded time limit of {time_limit:.3f}s")

    if queue.empty():
        raise RuntimeError(f"Worker process exited unexpectedly with code {proc.exitcode}")

    status, payload = queue.get()
    if status == "error":
        raise RuntimeError(payload)
    return payload


def run_problem_to_dixon_matrix(
    input_path: Union[str, Path] = "input.yaml",
    output_path: Union[str, Path] = "output.yaml",
    time_limit: Optional[float] = None,
    row_order: str = "tdeg",
    col_order: str = "tdeg",
    factor_entries: bool = True,
    power_op: str = "**",
    enforce_timeout: bool = True,
) -> Dict[str, Any]:
    """Load polynomial system from ``input_path``, compute Dixon matrix, write ``output_path``."""
    in_path = Path(input_path)
    out_path = Path(output_path)

    problem = load_problem(in_path)
    effective_time_limit = time_limit if time_limit is not None else problem.time_limit

    document: Dict[str, Any] = {
        "program": build_program_metadata(
            name="Problem2DixonMatrix",
            description="Creates Dixon Matrix given a polynomial system",
            version="0.100",
            time_limit=effective_time_limit,
        ),
        "problem": compute_problem_info(problem),
        "variables": [p.name for p in problem.parameters],
    }

    try:
        matrix_data = _compute_matrix_with_timeout(
            input_path=in_path,
            problem=problem,
            time_limit=effective_time_limit if enforce_timeout else None,
            row_order=row_order,
            col_order=col_order,
            factor_entries=factor_entries,
            power_op=power_op,
        )
        document["matrix"] = matrix_data
        document["interpolate"] = "Det(Elimination)"
        document["status"] = "SUCCESS"
    except TimeoutError as exc:
        document["error_message"] = f"out of time: {exc}"
        document["status"] = "ERROR"
    except Exception as exc:
        document["error_message"] = f"Something went wrong: {exc}"
        document["status"] = "ERROR"

    write_output_yaml(document, out_path)
    return document


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compute the Dixon resultant matrix for a YAML polynomial system."
    )
    parser.add_argument(
        "-i",
        "--input",
        default="input.yaml",
        help="Path to input YAML file defining the polynomial system (default: input.yaml)",
    )
    parser.add_argument(
        "-o",
        "--output",
        default="output.yaml",
        help="Path to output YAML file (default: output.yaml)",
    )
    parser.add_argument(
        "-t",
        "--time-limit",
        type=float,
        default=None,
        help="Time limit in seconds (overrides time_limit in input YAML; 0 disables timeout)",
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
    parser.add_argument(
        "--no-factor",
        action="store_true",
        help="Do not factor individual matrix entries",
    )
    parser.add_argument(
        "--power-op",
        choices=["**", "^"],
        default="**",
        help="Exponentiation operator for output expressions (default: **)",
    )
    parser.add_argument(
        "--in-process",
        action="store_true",
        help="Run computation in the current process without spawning a timeout worker",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    doc = run_problem_to_dixon_matrix(
        input_path=args.input,
        output_path=args.output,
        time_limit=args.time_limit,
        row_order=args.row_order,
        col_order=args.col_order,
        factor_entries=not args.no_factor,
        power_op=args.power_op,
        enforce_timeout=not args.in_process,
    )
    if doc["status"] == "SUCCESS":
        m = doc["matrix"]
        print(
            f"SUCCESS: Computed {m['shape'][0]}x{m['shape'][1]} {m['type']} matrix "
            f"(density {m['density']:.3f}%, {m['total_time']:.3f}s) -> {args.output}"
        )
        return 0
    print(f"ERROR: {doc.get('error_message', 'Unknown error')} -> {args.output}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
