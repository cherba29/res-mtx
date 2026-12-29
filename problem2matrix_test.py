"""Tests for ``problem2matrix`` (YAML loading/writing, metadata, sparse matrix I/O)."""

from __future__ import annotations

from pathlib import Path

import pytest
import sympy as sp

from problem2matrix import (
    build_dialytic_matrix_data,
    compute_problem_info,
    format_matrix_data,
    load_output_matrix,
    load_output_sparse,
    load_problem,
    matrix_density,
    parse_polynomial,
    write_output_yaml,
)

REPO_ROOT = Path(__file__).resolve().parent


def test_load_all_sample_yaml_problems() -> None:
    yaml_files = sorted((REPO_ROOT / "pol-systems").glob("*.yaml"))
    assert len(yaml_files) >= 5
    for yf in yaml_files:
        prb = load_problem(yf)
        assert len(prb.polynomials) == len(prb.variables) + 1
        info = compute_problem_info(prb)
        assert info["num_polynomials"] == len(prb.polynomials)
        assert info["num_variables"] == len(prb.variables)
        assert info["projective_bounds"]["total"] == sum(
            info["projective_bounds"]["per_polynomial"]
        )


def test_build_dialytic_matrix_data() -> None:
    prb = load_problem(REPO_ROOT / "pol-systems" / "KSY94-exp.yaml")
    mults = [[sp.S.One], [sp.S.One], [sp.S.One]]
    data = build_dialytic_matrix_data(mults, prb.polynomials, prb.variables)
    assert data["matrix"]["type"] == "Dialytic"
    assert len(data["coefficients"]) > 0
    assert data["matrix"]["shape"][0] == 3


def test_parse_polynomial_density_and_yaml_io(tmp_path: Path) -> None:
    a, b = sp.symbols("a b")
    expr = parse_polynomial("a^2 + 2*a*b - b**2", {"a": a, "b": b})
    assert sp.expand(expr - (a ** 2 + 2 * a * b - b ** 2)) == 0

    mat = sp.Matrix([[a, 0], [b, a + b]])
    assert pytest.approx(matrix_density(mat), abs=1e-6) == 75.0
    assert matrix_density(sp.Matrix(0, 0, [])) == 0.0

    doc = {
        "variables": ["a", "b"],
        "matrix": format_matrix_data(
            mat,
            name="Elimination",
            matrix_type="Dixon",
            row_headers=[sp.Symbol("x_"), sp.S.One],
            col_headers=[sp.Symbol("x"), sp.S.One],
            total_time=0.01,
        ),
        "status": "SUCCESS",
    }
    out_file = tmp_path / "roundtrip.yaml"
    write_output_yaml(doc, out_file)

    shape, entries, sparse_doc = load_output_sparse(out_file)
    assert shape == (2, 2)
    assert len(entries) == 3
    assert sparse_doc["status"] == "SUCCESS"

    loaded_mat, _ = load_output_matrix(out_file)
    assert sp.simplify(loaded_mat - mat) == sp.zeros(2, 2)
