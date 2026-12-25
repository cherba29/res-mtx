"""CLI script to compute a Dixon resultant matrix from a YAML polynomial system.

Port of ``Problem2DixonMatrix.mpl`` using SymPy and YAML I/O.

Usage::

    python problem2dixon_matrix.py
    python problem2dixon_matrix.py -i pol-systems/KSY94-exp.yaml -o output.yaml
    python problem2dixon_matrix.py -i pol-systems/PDE.yaml -o PDE-output.yaml --col-order plex --power-op "^"
    python problem2dixon_matrix.py -i input.yaml -o output.yaml --time-limit 60
"""

from __future__ import annotations

import argparse
import multiprocessing
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence, Tuple, Union

from lib.dixon import dixon_matrix_sparse
from problem2matrix import (
    Problem,
    build_program_metadata,
    compute_problem_info,
    format_sparse_entries_data,
    load_problem,
    write_output_yaml,
)


def _make_logger(quiet: bool, t_origin: float) -> Optional[Callable[[str], None]]:
    if quiet:
        return None

    def _log(msg: str) -> None:
        elapsed = time.perf_counter() - t_origin
        print(f"[{elapsed:6.2f}s] {msg}", file=sys.stderr, flush=True)

    return _log


def _dixon_worker(
    input_path_str: str,
    row_order: str,
    col_order: str,
    factor_mode: str,
    power_op: str,
    quiet: bool,
    t_origin: float,
    queue: "multiprocessing.Queue[Tuple[str, Any]]",
) -> None:
    """Subprocess worker enabling cross-platform (including Windows) time limits."""
    log = _make_logger(quiet=quiet, t_origin=t_origin)
    try:
        problem = load_problem(input_path_str)
        t0 = time.perf_counter()
        shape, row_h, col_h, entries = dixon_matrix_sparse(
            problem.polynomials,
            problem.variables,
            row_order=row_order,
            col_order=col_order,
            factor_mode=factor_mode,
            power_op=power_op,
            progress_cb=log,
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
    factor_mode: str,
    power_op: str,
    quiet: bool,
    t_origin: float,
) -> Dict[str, Any]:
    if time_limit is None or time_limit <= 0:
        log = _make_logger(quiet=quiet, t_origin=t_origin)
        t0 = time.perf_counter()
        shape, row_h, col_h, entries = dixon_matrix_sparse(
            problem.polynomials,
            problem.variables,
            row_order=row_order,
            col_order=col_order,
            factor_mode=factor_mode,
            power_op=power_op,
            progress_cb=log,
        )
        elapsed = time.perf_counter() - t0
        return format_sparse_entries_data(
            shape=shape,
            name="Elimination",
            matrix_type="Dixon",
            row_headers=row_h,
            col_headers=col_h,
            entries=entries,
            total_time=elapsed,
        )

    ctx = multiprocessing.get_context("spawn")
    queue: "multiprocessing.Queue[Tuple[str, Any]]" = ctx.Queue()
    proc = ctx.Process(
        target=_dixon_worker,
        args=(
            str(input_path),
            row_order,
            col_order,
            factor_mode,
            power_op,
            quiet,
            t_origin,
            queue,
        ),
    )
    proc.start()

    # Wait on the queue (drains pipe even for large payloads before join!)
    deadline = time.perf_counter() + time_limit
    payload_tuple: Optional[Tuple[str, Any]] = None
    while True:
        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            break
        try:
            payload_tuple = queue.get(timeout=min(0.25, remaining))
            break
        except Exception:
            if not proc.is_alive():
                try:
                    payload_tuple = queue.get_nowait()
                except Exception:
                    payload_tuple = None
                break

    if payload_tuple is None:
        if proc.is_alive():
            proc.terminate()
            proc.join()
            raise TimeoutError(
                f"Dixon matrix computation exceeded time limit of {time_limit:.3f}s"
            )
        proc.join()
        raise RuntimeError(f"Worker process exited unexpectedly with code {proc.exitcode}")

    proc.join(timeout=5.0)
    status, payload = payload_tuple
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
    factor_mode: Optional[str] = None,
    power_op: str = "**",
    enforce_timeout: bool = True,
    quiet: bool = False,
) -> Dict[str, Any]:
    """Load polynomial system from ``input_path``, compute Dixon matrix, write ``output_path``."""
    t_origin = time.perf_counter()
    log = _make_logger(quiet=quiet, t_origin=t_origin)
    resolved_factor_mode = (
        factor_mode if factor_mode is not None else ("auto" if factor_entries else "none")
    )

    in_path = Path(input_path)
    out_path = Path(output_path)

    if log:
        log(f"[1/5] Loading problem from {in_path}...")
    problem = load_problem(in_path)
    effective_time_limit = time_limit if time_limit is not None else problem.time_limit

    problem_info = compute_problem_info(problem)
    if log:
        degs = [p["total_degree"] for p in problem_info["polynomials"]]
        tl_str = (
            f"{effective_time_limit:.1f}s"
            if (effective_time_limit and enforce_timeout)
            else "none"
        )
        log(
            f"      Loaded '{problem.name}': {len(problem.polynomials)} polynomials "
            f"(degrees {degs}) in {len(problem.variables)} vars "
            f"{[v.name for v in problem.variables]}, "
            f"{len(problem.parameters)} params {[p.name for p in problem.parameters]} "
            f"(time limit: {tl_str}, factor: {resolved_factor_mode})"
        )

    document: Dict[str, Any] = {
        "program": build_program_metadata(
            name="Problem2DixonMatrix",
            description="Creates Dixon Matrix given a polynomial system",
            version="0.100",
            time_limit=effective_time_limit,
        ),
        "problem": problem_info,
        "variables": [p.name for p in problem.parameters],
    }

    try:
        matrix_data = _compute_matrix_with_timeout(
            input_path=in_path,
            problem=problem,
            time_limit=effective_time_limit if enforce_timeout else None,
            row_order=row_order,
            col_order=col_order,
            factor_mode=resolved_factor_mode,
            power_op=power_op,
            quiet=quiet,
            t_origin=t_origin,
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

    t_write = time.perf_counter()
    if log:
        log(f"[5/5] Writing YAML output -> {out_path}...")
    write_output_yaml(document, out_path)
    if log:
        log(f"      Wrote {out_path} in {time.perf_counter() - t_write:.2f}s")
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
        "--factor",
        choices=["auto", "full", "content", "none"],
        default="auto",
        help=(
            "Matrix entry factoring mode: 'auto' (default: full factoring when <=1000 nonzeros, "
            "fast content/monomial GCD factoring for larger matrices), 'full', 'content', or 'none'"
        ),
    )
    parser.add_argument(
        "--no-factor",
        action="store_true",
        help="Alias for --factor none (skip factoring individual matrix entries)",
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
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Suppress step-by-step progress log messages",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    factor_mode = "none" if args.no_factor else args.factor
    doc = run_problem_to_dixon_matrix(
        input_path=args.input,
        output_path=args.output,
        time_limit=args.time_limit,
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
            f"(density {m['density']:.3f}%, {m['total_time']:.3f}s) -> {args.output}"
        )
        return 0
    print(f"ERROR: {doc.get('error_message', 'Unknown error')} -> {args.output}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
