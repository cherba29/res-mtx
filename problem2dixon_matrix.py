"""CLI script to compute Dixon resultant matrices from YAML polynomial systems.

Port of ``Problem2DixonMatrix.mpl`` using SymPy and YAML I/O.
Accepts either a single input YAML file or a directory of YAML files.

Usage::

    python problem2dixon_matrix.py
    python problem2dixon_matrix.py -i pol-systems/KSY94-exp.yaml -o output.yaml
    python problem2dixon_matrix.py -i pol-systems/PDE.yaml -o PDE-output.yaml --col-order plex --power-op "^"
    python problem2dixon_matrix.py -i pol-systems -o dixon-matrices
    python problem2dixon_matrix.py -i pol-systems -o dixon-matrices --time-limit 30
"""

from __future__ import annotations

import argparse
import multiprocessing
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from lib.dixon import (
    dixon_matrix_coeff_sparse,
    dixon_matrix_lambda_sparse,
    dixon_matrix_sparse,
)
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


def _run_dixon_mode(
    problem: Problem,
    mode: str,
    row_order: str,
    col_order: str,
    factor_mode: str,
    power_op: str,
    log: Optional[Callable[[str], None]],
) -> Dict[str, Any]:
    """Execute the requested Dixon representation mode and return a structured payload."""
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
        raise ValueError(f"Unsupported mode {mode!r}; choose 'expanded', 'coeff', or 'lambda'")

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


def _dixon_worker(
    input_path_str: str,
    mode: str,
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
        result = _run_dixon_mode(
            problem=problem,
            mode=mode,
            row_order=row_order,
            col_order=col_order,
            factor_mode=factor_mode,
            power_op=power_op,
            log=log,
        )
        queue.put(("ok", result))
    except Exception as exc:  # pragma: no cover - surfaced to parent
        queue.put(("error", f"{type(exc).__name__}: {exc}"))


def _compute_matrix_with_timeout(
    input_path: Path,
    problem: Problem,
    time_limit: Optional[float],
    mode: str,
    row_order: str,
    col_order: str,
    factor_mode: str,
    power_op: str,
    quiet: bool,
    t_origin: float,
) -> Dict[str, Any]:
    if time_limit is None or time_limit <= 0:
        log = _make_logger(quiet=quiet, t_origin=t_origin)
        return _run_dixon_mode(
            problem=problem,
            mode=mode,
            row_order=row_order,
            col_order=col_order,
            factor_mode=factor_mode,
            power_op=power_op,
            log=log,
        )

    ctx = multiprocessing.get_context("spawn")
    queue: "multiprocessing.Queue[Tuple[str, Any]]" = ctx.Queue()
    proc = ctx.Process(
        target=_dixon_worker,
        args=(
            str(input_path),
            mode,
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
            f"(mode: {mode}, time limit: {tl_str}, factor: {resolved_factor_mode})"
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
        result = _compute_matrix_with_timeout(
            input_path=in_path,
            problem=problem,
            time_limit=effective_time_limit if enforce_timeout else None,
            mode=mode,
            row_order=row_order,
            col_order=col_order,
            factor_mode=resolved_factor_mode,
            power_op=power_op,
            quiet=quiet,
            t_origin=t_origin,
        )
        if result["definitions"]:
            document["definitions"] = result["definitions"]
        if result["lambda_minors"] is not None:
            document["lambda_minors"] = result["lambda_minors"]
        document["matrix"] = result["matrix"]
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


def _format_degree_summary(degs: Sequence[int]) -> str:
    if not degs:
        return "-"
    lo, hi = min(degs), max(degs)
    return str(lo) if lo == hi else f"{lo}-{hi}"


def format_summary_table(
    results: Sequence[Dict[str, Any]],
    total_wall_time: float,
) -> str:
    """Format a human-readable summary table for batch directory runs."""
    headers = [
        "#",
        "System",
        "Eqs",
        "Vars",
        "Params",
        "Degs",
        "ProjBnd",
        "Matrix",
        "Nonzeros",
        "Density",
        "Time(s)",
        "Status",
    ]
    right_align = {0, 2, 3, 4, 6, 8, 9, 10}

    table_rows: List[List[str]] = []
    n_ok = 0
    n_timeout = 0
    n_err = 0
    total_compute = 0.0

    for idx, row in enumerate(results, start=1):
        status = row["status"]
        if status == "SUCCESS":
            n_ok += 1
        elif status == "TIMEOUT":
            n_timeout += 1
        else:
            n_err += 1

        t_val = row.get("compute_time")
        if t_val is not None:
            total_compute += float(t_val)
            time_str = f"{float(t_val):.3f}"
        else:
            time_str = "-"

        shape = row.get("shape")
        shape_str = f"{shape[0]}x{shape[1]}" if shape is not None else "-"
        nz = row.get("nonzeros")
        nz_str = f"{int(nz):,}" if nz is not None else "-"
        dens = row.get("density")
        dens_str = f"{float(dens):.2f}%" if dens is not None else "-"
        pb = row.get("proj_bound")
        pb_str = f"{int(pb):,}" if pb is not None else "-"

        table_rows.append(
            [
                str(idx),
                str(row["system"]),
                str(row.get("n_eqs", "-")),
                str(row.get("n_vars", "-")),
                str(row.get("n_params", "-")),
                _format_degree_summary(row.get("degrees", [])),
                pb_str,
                shape_str,
                nz_str,
                dens_str,
                time_str,
                status,
            ]
        )

    widths = [len(h) for h in headers]
    for r in table_rows:
        for i, cell in enumerate(r):
            if len(cell) > widths[i]:
                widths[i] = len(cell)

    def _fmt_row(cells: Sequence[str]) -> str:
        parts = []
        for i, cell in enumerate(cells):
            if i in right_align:
                parts.append(cell.rjust(widths[i]))
            else:
                parts.append(cell.ljust(widths[i]))
        return "| " + " | ".join(parts) + " |"

    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    lines = [
        "",
        "Batch Summary",
        sep,
        _fmt_row(headers),
        sep,
    ]
    for r in table_rows:
        lines.append(_fmt_row(r))
    lines.append(sep)
    lines.append(
        f"Processed {len(results)} system(s): "
        f"{n_ok} SUCCESS, {n_timeout} TIMEOUT, {n_err} ERROR | "
        f"Compute time: {total_compute:.2f}s | Wall time: {total_wall_time:.2f}s"
    )
    return "\n".join(lines)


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
    """Process all ``*.yaml`` / ``*.yml`` polynomial systems in ``input_dir``.

    Saves each ``<stem>.yaml`` to ``<output_dir>/<stem><suffix>.yaml`` and returns
    ``(summary_rows, total_wall_time)``.
    """
    in_root = Path(input_dir)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    yaml_files = sorted(
        [
            p
            for p in in_root.iterdir()
            if p.is_file() and p.suffix.lower() in (".yaml", ".yml")
        ],
        key=lambda p: p.name.lower(),
    )

    if not yaml_files:
        raise FileNotFoundError(f"No .yaml/.yml files found in directory: {in_root}")

    t_batch_start = time.perf_counter()
    results: List[Dict[str, Any]] = []
    total_files = len(yaml_files)

    for idx, in_file in enumerate(yaml_files, start=1):
        out_file = out_root / f"{in_file.stem}{suffix}.yaml"
        if not quiet:
            print(
                f"\n=== [{idx}/{total_files}] {in_file.name} -> {out_file} ===",
                file=sys.stderr,
                flush=True,
            )

        t_item = time.perf_counter()
        try:
            doc = run_problem_to_dixon_matrix(
                input_path=in_file,
                output_path=out_file,
                time_limit=time_limit,
                mode=mode,
                row_order=row_order,
                col_order=col_order,
                factor_mode=factor_mode,
                power_op=power_op,
                enforce_timeout=enforce_timeout,
                quiet=quiet,
            )
            item_wall = time.perf_counter() - t_item
            prb_info = doc.get("problem", {})
            degs = [p["total_degree"] for p in prb_info.get("polynomials", [])]
            proj_bound = prb_info.get("projective_bounds", {}).get("total")

            if doc.get("status") == "SUCCESS":
                m = doc["matrix"]
                results.append(
                    {
                        "system": in_file.stem,
                        "output_file": str(out_file),
                        "n_eqs": prb_info.get("num_polynomials"),
                        "n_vars": prb_info.get("num_variables"),
                        "n_params": len(prb_info.get("parameters", [])),
                        "degrees": degs,
                        "proj_bound": proj_bound,
                        "shape": tuple(m["shape"]),
                        "nonzeros": m["nonzeros"],
                        "density": m["density"],
                        "compute_time": m["total_time"],
                        "wall_time": item_wall,
                        "status": "SUCCESS",
                    }
                )
            else:
                err_msg = str(doc.get("error_message", ""))
                is_timeout = err_msg.startswith("out of time")
                results.append(
                    {
                        "system": in_file.stem,
                        "output_file": str(out_file),
                        "n_eqs": prb_info.get("num_polynomials"),
                        "n_vars": prb_info.get("num_variables"),
                        "n_params": len(prb_info.get("parameters", [])),
                        "degrees": degs,
                        "proj_bound": proj_bound,
                        "shape": None,
                        "nonzeros": None,
                        "density": None,
                        "compute_time": item_wall,
                        "wall_time": item_wall,
                        "status": "TIMEOUT" if is_timeout else "ERROR",
                        "error_message": err_msg,
                    }
                )
        except Exception as exc:
            item_wall = time.perf_counter() - t_item
            results.append(
                {
                    "system": in_file.stem,
                    "output_file": str(out_file),
                    "n_eqs": "-",
                    "n_vars": "-",
                    "n_params": "-",
                    "degrees": [],
                    "proj_bound": None,
                    "shape": None,
                    "nonzeros": None,
                    "density": None,
                    "compute_time": item_wall,
                    "wall_time": item_wall,
                    "status": "ERROR",
                    "error_message": str(exc),
                }
            )

    total_wall = time.perf_counter() - t_batch_start
    return results, total_wall


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compute Dixon resultant matrices for a YAML polynomial system "
            "or a directory of YAML polynomial systems."
        )
    )
    parser.add_argument(
        "-i",
        "--input",
        default="input.yaml",
        help=(
            "Path to input YAML file OR directory of YAML files "
            "(default: input.yaml)"
        ),
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help=(
            "Path to output YAML file (single-file mode, default: output.yaml) "
            "OR output directory (folder mode, default: dixon-matrices)"
        ),
    )
    parser.add_argument(
        "--suffix",
        default="-dixon-matrix",
        help=(
            "Filename suffix appended before .yaml in folder mode "
            "(default: -dixon-matrix)"
        ),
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
        "-t",
        "--time-limit",
        type=float,
        default=None,
        help="Time limit in seconds per system (overrides time_limit in input YAML; 0 disables timeout)",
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
