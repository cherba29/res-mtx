"""Tests for ``mtx2slp`` (YAML matrix -> slp-poly Straight-Line Program conversion)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import sympy as sp

from mtx2slp import (
    convert_yaml_to_slp,
    main as mtx2slp_cli_main,
    matrix_to_slp,
    select_max_rank_minor,
    validate_slp_identifier,
)
from problem2dixon_matrix import run_problem_to_dixon_matrix
from problem2matrix import load_output_matrix

REPO_ROOT = Path(__file__).resolve().parent


def eval_slp_file(slp_text: str, var_values: dict[str, int]) -> int:
    """Strictly parse and evaluate an slp-poly SLP program (matching Scanner.ll/Parser.yy)."""
    # Strip '#' comments
    stripped = re.sub(r"#[^\n]*", "", slp_text)
    # Must not contain Python '**' or single quotes (disallowed in Scanner.ll)
    assert "**" not in stripped, "SLP must use '^', not '**'"
    assert "'" not in stripped, "Single quotes are invalid in slp-poly Scanner.ll"

    # Split statements on ';'
    stmts = [s.strip() for s in stripped.split(";") if s.strip()]
    assert stmts, "SLP must contain at least one statement"

    env: dict[str, object] = dict(var_values)
    matrices: dict[str, sp.Matrix] = {}
    last_val = None

    arr_re = re.compile(
        r"^([A-Za-z_][A-Za-z0-9_]*)\s*:=\s*array\(\s*`sparse`\s*,\s*(\d+)\.\.(\d+)\s*,\s*(\d+)\.\.(\d+)\s*,\s*\[(.*)\]\s*\)$",
        re.S,
    )
    det_re = re.compile(
        r"^([A-Za-z_][A-Za-z0-9_]*)\s*:=\s*(?:(-?[^;]+?)\*)?det\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)$"
    )
    assign_re = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*:=\s*(.+)$", re.S)
    entry_re = re.compile(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*=\s*")

    def _eval_expr(expr_str: str) -> object:
        # Check no identifier matches _word_ comment trap
        for ident in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", expr_str):
            assert not re.fullmatch(r"_[A-Za-z0-9_]+_", ident), f"Comment trap ID: {ident}"
        py_expr = expr_str.replace("^", "**")
        return eval(py_expr, {"__builtins__": {}}, env)

    for stmt in stmts:
        m_arr = arr_re.match(stmt)
        if m_arr:
            name, r1, r2, c1, c2, body = m_arr.groups()
            r1_i, r2_i, c1_i, c2_i = int(r1), int(r2), int(c1), int(c2)
            nrows = r2_i - r1_i + 1
            ncols = c2_i - c1_i + 1
            grid = [[sp.S.Zero] * ncols for _ in range(nrows)]

            matches = list(entry_re.finditer(body))
            assert matches, "Sparse array must contain at least one entry"
            seen = set()
            for idx, m_e in enumerate(matches):
                ri = int(m_e.group(1))
                ci = int(m_e.group(2))
                assert r1_i <= ri <= r2_i and c1_i <= ci <= c2_i
                assert (ri, ci) not in seen, f"Duplicate entry ({ri},{ci})"
                seen.add((ri, ci))
                start = m_e.end()
                end = matches[idx + 1].start() if idx + 1 < len(matches) else len(body)
                val_str = body[start:end].strip().rstrip(",").strip()
                grid[ri - r1_i][ci - c1_i] = sp.sympify(_eval_expr(val_str))

            matrices[name] = sp.Matrix(grid)
            continue

        m_det = det_re.match(stmt)
        if m_det:
            lhs, prefix, mtx_name = m_det.groups()
            assert mtx_name in matrices, f"Unknown matrix {mtx_name}"
            mat = matrices[mtx_name]
            assert mat.rows == mat.cols, "det() requires square matrix"
            val = int(mat.det())
            if prefix is not None:
                val = int(_eval_expr(prefix)) * val
            env[lhs] = val
            last_val = val
            continue

        m_assign = assign_re.match(stmt)
        assert m_assign, f"Unrecognized SLP statement: {stmt}"
        lhs, rhs = m_assign.groups()
        assert lhs not in var_values, f"Rebinding unbound variable {lhs}"
        val = _eval_expr(rhs)
        env[lhs] = val
        last_val = val

    assert last_val is not None
    return int(last_val)


def test_mtx2slp_square_matrix_and_cse(tmp_path: Path) -> None:
    """Generated SLP (plain and CSE) must match exact SymPy determinant numerically."""
    mat, doc = load_output_matrix(REPO_ROOT / "output.yaml")
    a, t = sp.symbols("a t")
    expected_det = sp.expand(mat.det())

    for use_cse in (False, True):
        out_slp = tmp_path / (f"lorentz_{'cse' if use_cse else 'plain'}.slp")
        slp_text = convert_yaml_to_slp(
            input_path=REPO_ROOT / "output.yaml",
            output_path=out_slp,
            use_cse=use_cse,
        )
        assert out_slp.exists()
        assert "array(`sparse`, 1..5, 1..5, [" in slp_text
        assert "result := det(mtx);" in slp_text

        for a_val, t_val in [(2, 3), (-5, 7), (11, -13)]:
            got = eval_slp_file(slp_text, {"a": a_val, "t": t_val})
            want = int(expected_det.subs({a: a_val, t: t_val}))
            assert got == want


def test_mtx2slp_rectangular_matrix_and_max_minor(tmp_path: Path) -> None:
    """Rectangular matrices require --max-minor or explicit --rows/--cols."""
    ksy_yaml = tmp_path / "ksy.yaml"
    run_problem_to_dixon_matrix(
        input_path=REPO_ROOT / "pol-systems" / "KSY94-exp.yaml",
        output_path=ksy_yaml,
        enforce_timeout=False,
    )
    mat, doc = load_output_matrix(ksy_yaml)
    assert mat.shape == (2, 3)

    # Without --max-minor or --cols, must fail cleanly
    with pytest.raises(ValueError, match="requires a square matrix"):
        matrix_to_slp(mat, doc)

    # With --max-minor, selects a full-rank 2x2 submatrix
    rows, cols = select_max_rank_minor(mat, doc["variables"])
    assert len(rows) == 2 and len(cols) == 2
    sub_mat = mat.extract(rows, cols)
    assert sub_mat.det() != 0

    out_slp = tmp_path / "ksy.slp"
    rc = mtx2slp_cli_main(["-i", str(ksy_yaml), "-o", str(out_slp), "--max-minor", "--cse"])
    assert rc == 0
    slp_text = out_slp.read_text(encoding="utf-8")
    assert "array(`sparse`, 1..2, 1..2, [" in slp_text

    a, b, c = sp.symbols("a b c")
    expected_det = sp.expand(sub_mat.det())
    got = eval_slp_file(slp_text, {"a": 3, "b": 5, "c": 7})
    assert got == int(expected_det.subs({a: 3, b: 5, c: 7}))

    # Explicit --rows / --cols
    out_slp2 = tmp_path / "ksy_explicit.slp"
    rc2 = mtx2slp_cli_main(
        ["-i", str(ksy_yaml), "-o", str(out_slp2), "--rows", "0,1", "--cols", "0,2"]
    )
    assert rc2 == 0
    got2 = eval_slp_file(out_slp2.read_text(encoding="utf-8"), {"a": 3, "b": 5, "c": 7})
    assert got2 == int(mat.extract([0, 1], [0, 2]).det().subs({a: 3, b: 5, c: 7}))


def test_mtx2slp_identifier_validation_and_disambiguation() -> None:
    with pytest.raises(ValueError, match="reserved keyword"):
        validate_slp_identifier("det")
    with pytest.raises(ValueError, match="reserved keyword"):
        validate_slp_identifier("array")
    with pytest.raises(ValueError, match="comment block"):
        validate_slp_identifier("_Program_")

    # Auto-disambiguation when a parameter is literally named 'mtx' or 'result'
    mtx_sym, res_sym = sp.symbols("mtx result")
    mat = sp.Matrix([[mtx_sym, 1], [0, res_sym]])
    doc = {
        "variables": ["mtx", "result"],
        "problem": {"name": "CollisionTest"},
        "matrix": {"type": "Dixon"},
    }
    slp_text = matrix_to_slp(mat, doc)
    assert "mtx_0 := array(`sparse`, 1..2, 1..2, [" in slp_text
    assert "result_0 := det(mtx_0);" in slp_text
    assert eval_slp_file(slp_text, {"mtx": 7, "result": 11}) == 77


def test_mtx2slp_poly_cse_mode_and_progress(tmp_path: Path) -> None:
    """Verify fast 'poly' CSE mode matches exact determinant, handles duplicates, and emits logs."""
    mat, doc = load_output_matrix(REPO_ROOT / "output.yaml")
    a, t = sp.symbols("a t")
    expected_det = sp.expand(mat.det())

    logs: list[str] = []
    slp_poly = matrix_to_slp(
        mat,
        doc,
        use_cse=True,
        cse_mode="poly",
        progress_cb=logs.append,
    )
    assert any("[2/4]" in line for line in logs)
    assert any("[3/4]" in line and "'poly'" in line for line in logs)
    assert "m0 :=" in slp_poly

    for a_val, t_val in [(2, 3), (-5, 7), (11, -13)]:
        got = eval_slp_file(slp_poly, {"a": a_val, "t": t_val})
        want = int(expected_det.subs({a: a_val, t: t_val}))
        assert got == want

    # Verify CLI --cse-mode poly --quiet and modular vs exact max-minor parity
    ksy_yaml = tmp_path / "ksy.yaml"
    run_problem_to_dixon_matrix(
        input_path=REPO_ROOT / "pol-systems" / "KSY94-exp.yaml",
        output_path=ksy_yaml,
        enforce_timeout=False,
        quiet=True,
    )
    ksy_mat, ksy_doc = load_output_matrix(ksy_yaml)
    mod_rows, mod_cols = select_max_rank_minor(ksy_mat, ksy_doc["variables"], exact=False)
    ex_rows, ex_cols = select_max_rank_minor(ksy_mat, ksy_doc["variables"], exact=True)
    assert (mod_rows, mod_cols) == (ex_rows, ex_cols)

    out_slp = tmp_path / "ksy_poly_cse.slp"
    rc = mtx2slp_cli_main(
        ["-i", str(ksy_yaml), "-o", str(out_slp), "--max-minor", "--cse", "--cse-mode", "poly", "-q"]
    )
    assert rc == 0
    assert out_slp.exists()
