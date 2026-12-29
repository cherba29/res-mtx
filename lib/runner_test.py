"""Tests for ``lib.runner`` (shared CLI runner, timeouts, logging, batch summaries)."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import pytest
import yaml

from lib.runner import (
    add_common_cli_args,
    format_summary_table,
    make_logger,
    run_directory_to_matrices,
    run_problem_to_matrix,
    run_with_timeout,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _ok_worker(
    value: int,
    log: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    if log is not None:
        log("working")
    return {
        "matrix": {
            "name": "Elimination",
            "type": "Test",
            "representation": "expanded",
            "shape": [1, 1],
            "row_headers": ["1"],
            "col_headers": ["1"],
            "total_time": 0.001,
            "density": 100.0,
            "nonzeros": 1,
            "storage": "sparse",
            "indexing": "0-based",
            "entries": [{"row": 0, "col": 0, "value": str(value)}],
        }
    }


def _failing_worker(
    log: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    raise ValueError("boom")


def _slow_worker(
    delay: float,
    log: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    time.sleep(delay)
    return {"ok": True}


def test_make_logger(capsys: pytest.CaptureFixture[str]) -> None:
    assert make_logger(quiet=True, t_origin=time.perf_counter()) is None

    log = make_logger(quiet=False, t_origin=time.perf_counter())
    assert log is not None
    log("hello runner")
    captured = capsys.readouterr()
    assert "hello runner" in captured.err


def test_run_with_timeout_in_process_subprocess_and_errors() -> None:
    t0 = time.perf_counter()

    # In-process (no timeout)
    res_inproc = run_with_timeout(
        worker_fn=_ok_worker,
        worker_kwargs={"value": 7},
        time_limit=None,
        quiet=True,
        t_origin=t0,
    )
    assert res_inproc["matrix"]["entries"][0]["value"] == "7"

    # Subprocess success
    res_sub = run_with_timeout(
        worker_fn=_ok_worker,
        worker_kwargs={"value": 42},
        time_limit=10.0,
        quiet=True,
        t_origin=t0,
    )
    assert res_sub["matrix"]["entries"][0]["value"] == "42"

    # Subprocess error propagation
    with pytest.raises(RuntimeError, match="ValueError: boom"):
        run_with_timeout(
            worker_fn=_failing_worker,
            worker_kwargs={},
            time_limit=10.0,
            quiet=True,
            t_origin=t0,
        )

    # Subprocess timeout
    with pytest.raises(TimeoutError, match="Test job exceeded time limit"):
        run_with_timeout(
            worker_fn=_slow_worker,
            worker_kwargs={"delay": 2.0},
            time_limit=0.1,
            quiet=True,
            t_origin=t0,
            timeout_label="Test job",
        )


def test_run_problem_to_matrix_success_and_error(tmp_path: Path) -> None:
    out_ok = tmp_path / "ok.yaml"
    doc = run_problem_to_matrix(
        input_path=REPO_ROOT / "input.yaml",
        output_path=out_ok,
        program_name="TestProg",
        program_description="Test description",
        worker_fn=_ok_worker,
        worker_kwargs={"value": 99},
        enforce_timeout=False,
        quiet=True,
    )
    assert doc["status"] == "SUCCESS"
    assert doc["program"]["name"] == "TestProg"
    assert out_ok.exists()
    loaded = yaml.safe_load(out_ok.read_text(encoding="utf-8"))
    assert loaded["matrix"]["entries"][0]["value"] == "99"

    out_err = tmp_path / "err.yaml"
    doc_err = run_problem_to_matrix(
        input_path=REPO_ROOT / "input.yaml",
        output_path=out_err,
        program_name="TestProg",
        program_description="Test description",
        worker_fn=_failing_worker,
        worker_kwargs={},
        enforce_timeout=False,
        quiet=True,
    )
    assert doc_err["status"] == "ERROR"
    assert "boom" in doc_err["error_message"]


def test_format_summary_table() -> None:
    rows = [
        {
            "system": "SysOK",
            "n_eqs": 3,
            "n_vars": 2,
            "n_params": 3,
            "degrees": [2, 2, 1],
            "proj_bound": 8,
            "shape": (2, 3),
            "nonzeros": 6,
            "density": 100.0,
            "compute_time": 0.012,
            "status": "SUCCESS",
        },
        {
            "system": "SysTimeout",
            "n_eqs": 3,
            "n_vars": 2,
            "n_params": 2,
            "degrees": [8, 8, 8],
            "proj_bound": 192,
            "shape": None,
            "nonzeros": None,
            "density": None,
            "compute_time": 1.0,
            "status": "TIMEOUT",
        },
        {
            "system": "SysErr",
            "n_eqs": 2,
            "n_vars": 2,
            "n_params": 1,
            "degrees": [],
            "proj_bound": None,
            "shape": None,
            "nonzeros": None,
            "density": None,
            "compute_time": None,
            "status": "ERROR",
        },
    ]
    table = format_summary_table(rows, total_wall_time=1.25)
    assert "Batch Summary" in table
    assert "SysOK" in table
    assert "SysTimeout" in table
    assert "SysErr" in table
    assert "1 SUCCESS, 1 TIMEOUT, 1 ERROR" in table


def test_run_directory_to_matrices_and_empty_dir(tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError, match="No .yaml/.yml files found"):
        run_directory_to_matrices(
            input_dir=empty_dir,
            output_dir=tmp_path / "out_empty",
            suffix="-test",
            run_single_fn=lambda i, o: {},
            quiet=True,
        )

    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    (in_dir / "a.yaml").write_text("name: A\n", encoding="utf-8")
    (in_dir / "b.yml").write_text("name: B\n", encoding="utf-8")

    def _fake_single(in_f: Path, out_f: Path) -> Dict[str, Any]:
        if in_f.stem == "a":
            return {
                "status": "SUCCESS",
                "problem": {
                    "num_polynomials": 3,
                    "num_variables": 2,
                    "parameters": ["p"],
                    "polynomials": [{"total_degree": 2}],
                    "projective_bounds": {"total": 4},
                },
                "matrix": {
                    "shape": [2, 2],
                    "nonzeros": 4,
                    "density": 100.0,
                    "total_time": 0.01,
                },
            }
        return {"status": "ERROR", "error_message": "out of time: limit reached"}

    results, wall = run_directory_to_matrices(
        input_dir=in_dir,
        output_dir=out_dir,
        suffix="-mtx",
        run_single_fn=_fake_single,
        quiet=True,
    )
    assert wall >= 0.0
    assert [r["system"] for r in results] == ["a", "b"]
    assert [r["status"] for r in results] == ["SUCCESS", "TIMEOUT"]
    assert results[0]["output_file"].endswith("a-mtx.yaml")


def test_add_common_cli_args() -> None:
    parser = argparse.ArgumentParser()
    add_common_cli_args(parser, default_suffix="-dixon-matrix", default_output_dir="out-dir")
    args = parser.parse_args(
        ["-i", "foo.yaml", "-o", "bar.yaml", "-t", "5.5", "--no-factor", "--power-op", "^", "--in-process", "-q"]
    )
    assert args.input == "foo.yaml"
    assert args.output == "bar.yaml"
    assert args.suffix == "-dixon-matrix"
    assert args.time_limit == 5.5
    assert args.no_factor is True
    assert args.power_op == "^"
    assert args.in_process is True
    assert args.quiet is True
