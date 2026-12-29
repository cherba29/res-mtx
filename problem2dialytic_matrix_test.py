"""Tests for ``problem2dialytic_matrix`` (Dialytic / Sylvester-type matrix CLI)."""

from __future__ import annotations

from pathlib import Path

import sympy as sp
import yaml

from lib.dialytic import macaulay_multipliers
from lib.runner import format_summary_table
from mtx2slp import main as mtx2slp_cli_main
from mtx2slp_test import eval_slp_file
from problem2dialytic_matrix import (
    main as dialytic_cli_main,
    run_directory_to_dialytic_matrices,
    run_problem_to_dialytic_matrix,
)
from problem2matrix import load_output_matrix, load_problem, parse_polynomial

REPO_ROOT = Path(__file__).resolve().parent


def test_dialytic_dixon_method_expanded_coeff_and_slp(tmp_path: Path) -> None:
    """Dixon-Dialytic matrices satisfy M * col_vec == [m * f_i] and convert cleanly to SLP."""
    prb_path = REPO_ROOT / "pol-systems" / "EquLorentz.yaml"
    prb = load_problem(prb_path)
    f_map = {sp.Symbol(f"f{i}"): prb.polynomials[i] for i in range(len(prb.polynomials))}
    var_syms = {v.name: v for v in prb.variables}
    row_sym_table = {**var_syms, **{s.name: s for s in f_map}}

    for mode in ("expanded", "coeff"):
        out_yaml = tmp_path / f"lorentz_dialytic_{mode}.yaml"
        doc = run_problem_to_dialytic_matrix(
            input_path=prb_path,
            output_path=out_yaml,
            method="dixon",
            mode=mode,
            enforce_timeout=False,
            quiet=True,
        )
        assert doc["status"] == "SUCCESS"
        assert doc["matrix"]["type"] == "Dialytic"
        assert doc["matrix"]["representation"] == mode
        assert doc["matrix"]["shape"] == [16, 16]
        assert doc["dialytic"]["method"] == "dixon"

        # Expand definitions and verify exact dialytic identity M * col_vec == [m * f_i]
        M_exp, loaded = load_output_matrix(out_yaml, expand_definitions=True)
        col_vec = sp.Matrix(
            [parse_polynomial(h, var_syms) for h in loaded["matrix"]["col_headers"]]
        )
        row_exprs = [parse_polynomial(h, row_sym_table) for h in loaded["matrix"]["row_headers"]]
        rhs = sp.Matrix([sp.expand(r.subs(f_map)) for r in row_exprs])
        assert sp.simplify(M_exp * col_vec - rhs) == sp.zeros(16, 1)

        # Convert to SLP and check numerical determinant matches SymPy det
        out_slp = tmp_path / f"lorentz_dialytic_{mode}.slp"
        assert mtx2slp_cli_main(["-i", str(out_yaml), "-o", str(out_slp), "-q"]) == 0
        got = eval_slp_file(out_slp.read_text(encoding="utf-8"), {"a": 3, "t": 5})
        want = int(M_exp.subs({sp.Symbol("a"): 3, sp.Symbol("t"): 5}).det())
        assert got == want and got != 0


def test_dialytic_macaulay_and_groupby_options(tmp_path: Path) -> None:
    """Macaulay critical-degree multipliers and multiplier-grouped rows work accurately."""
    prb_path = REPO_ROOT / "pol-systems" / "KSY94-exp.yaml"
    prb = load_problem(prb_path)

    # KSY94-exp degrees in [x, y] are [2, 2, 1] -> critical degree D = 1 + (1 + 1 + 0) = 3
    mults, crit_deg = macaulay_multipliers(prb.polynomials, prb.variables)
    assert crit_deg == 3
    # Multiplier degrees <= [1, 1, 2] in 2 vars -> counts [3, 3, 6] => 12 rows
    assert [len(b) for b in mults] == [3, 3, 6]

    out_yaml = tmp_path / "ksy_macaulay.yaml"
    rc = dialytic_cli_main(
        [
            "-i",
            str(prb_path),
            "-o",
            str(out_yaml),
            "--method",
            "macaulay",
            "--groupby",
            "multiplier",
            "--col-order",
            "tdeg",
            "--in-process",
            "-q",
        ]
    )
    assert rc == 0
    M, doc = load_output_matrix(out_yaml)
    assert doc["status"] == "SUCCESS"
    assert doc["dialytic"]["method"] == "macaulay"
    assert doc["dialytic"]["critical_degree"] == 3
    assert doc["dialytic"]["groupby"] == "multiplier"
    assert M.rows == 12
    assert M.cols == 10  # monomials of degree <= 3 in 2 vars: C(3+2, 2) = 10

    # Custom higher degree D=4 via --degree
    out_d4 = tmp_path / "ksy_macaulay_d4.yaml"
    doc_d4 = run_problem_to_dialytic_matrix(
        input_path=prb_path,
        output_path=out_d4,
        method="macaulay",
        target_degree=4,
        enforce_timeout=False,
        quiet=True,
    )
    assert doc_d4["status"] == "SUCCESS"
    assert doc_d4["dialytic"]["critical_degree"] == 4
    assert doc_d4["matrix"]["shape"][1] == 15  # C(4+2, 2) = 15

    # Invalid degree < max_deg produces ERROR status
    out_bad = tmp_path / "ksy_macaulay_bad.yaml"
    doc_bad = run_problem_to_dialytic_matrix(
        input_path=prb_path,
        output_path=out_bad,
        method="macaulay",
        target_degree=1,
        enforce_timeout=False,
        quiet=True,
    )
    assert doc_bad["status"] == "ERROR"


def test_dialytic_custom_multipliers_inline_and_file(tmp_path: Path) -> None:
    """Custom multipliers can be provided inline in input YAML or via --multipliers file."""
    in_yaml = tmp_path / "custom_prb.yaml"
    in_yaml.write_text(
        yaml.dump(
            {
                "name": "CustomMultSystem",
                "variables": ["x", "y"],
                "parameters": ["a", "b"],
                "polynomials": ["a*x + y + 1", "x + b*y", "x*y - 1"],
                "multipliers": [["1", "x"], ["1", "y"], ["1"]],
            }
        ),
        encoding="utf-8",
    )

    out_inline = tmp_path / "custom_inline.yaml"
    rc = dialytic_cli_main(
        ["-i", str(in_yaml), "-o", str(out_inline), "--method", "custom", "--in-process", "-q"]
    )
    assert rc == 0
    M_inline, doc_inline = load_output_matrix(out_inline)
    assert doc_inline["dialytic"]["method"] == "custom"
    assert M_inline.rows == 5

    # External --multipliers YAML file overrides multipliers
    mult_file = tmp_path / "mults.yaml"
    mult_file.write_text(
        yaml.dump({"multipliers": [["1", "y"], ["1", "x"], ["1", "x"]]}),
        encoding="utf-8",
    )
    out_ext = tmp_path / "custom_ext.yaml"
    rc2 = dialytic_cli_main(
        [
            "-i",
            str(in_yaml),
            "-o",
            str(out_ext),
            "--multipliers",
            str(mult_file),
            "--in-process",
            "-q",
        ]
    )
    assert rc2 == 0
    M_ext, doc_ext = load_output_matrix(out_ext)
    assert doc_ext["dialytic"]["method"] == "custom"
    assert M_ext.rows == 6


def test_dialytic_directory_batch_mode(tmp_path: Path) -> None:
    """Folder batch mode generates <stem>-dialytic-matrix.yaml files and prints summary."""
    in_dir = tmp_path / "inputs"
    out_dir = tmp_path / "dialytic-matrices"
    in_dir.mkdir()

    for name in ("EquLorentz.yaml", "KSY94-exp.yaml", "HeronsFormula.yaml"):
        src = REPO_ROOT / "pol-systems" / name
        (in_dir / name).write_text(src.read_text(encoding="utf-8"), encoding="utf-8")

    rc = dialytic_cli_main(["-i", str(in_dir), "-o", str(out_dir), "--in-process", "-q"])
    assert rc == 0

    for stem in ("EquLorentz", "KSY94-exp", "HeronsFormula"):
        expected_out = out_dir / f"{stem}-dialytic-matrix.yaml"
        assert expected_out.exists(), f"Missing dialytic batch output {expected_out}"
        mat, doc = load_output_matrix(expected_out)
        assert doc["status"] == "SUCCESS"
        assert doc["matrix"]["type"] == "Dialytic"
        assert mat.rows > 0 and mat.cols > 0

    results, wall = run_directory_to_dialytic_matrices(
        input_dir=in_dir,
        output_dir=out_dir,
        enforce_timeout=False,
        quiet=True,
    )
    assert len(results) == 3
    table = format_summary_table(results, wall)
    assert "3 SUCCESS, 0 TIMEOUT, 0 ERROR" in table


def test_dialytic_stewart7x7_coeff_mode(tmp_path: Path) -> None:
    """37-parameter StewartPlatform7x7 builds a sparse 1041x827 Dialytic matrix in seconds."""
    out_yaml = tmp_path / "stewart7x7_dialytic.yaml"
    doc = run_problem_to_dialytic_matrix(
        input_path=REPO_ROOT / "pol-systems" / "StewartPlatform7x7.yaml",
        output_path=out_yaml,
        method="dixon",
        mode="coeff",
        enforce_timeout=False,
        quiet=True,
    )
    assert doc["status"] == "SUCCESS"
    assert doc["matrix"]["type"] == "Dialytic"
    assert doc["matrix"]["shape"] == [1041, 827]
    assert doc["matrix"]["nonzeros"] == 16758
    assert len(doc["definitions"]) == 81
