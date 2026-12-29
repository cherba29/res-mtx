"""Tests for ``problem2dixon_matrix`` (Dixon matrix CLI, modes, batching, timeouts)."""

from __future__ import annotations

import re
from pathlib import Path

import sympy as sp
import yaml

from lib.dixon import dixon_matrix, dixon_polynomial
from mtx2slp import main as mtx2slp_cli_main
from mtx2slp_test import eval_slp_file
from problem2dixon_matrix import (
    format_summary_table,
    main as cli_main,
    run_directory_to_dixon_matrices,
    run_problem_to_dixon_matrix,
)
from problem2matrix import load_output_matrix, load_problem, parse_polynomial

REPO_ROOT = Path(__file__).resolve().parent


def test_end_to_end_yaml_roundtrip(tmp_path: Path) -> None:
    out_file = tmp_path / "out.yaml"
    doc = run_problem_to_dixon_matrix(
        input_path=REPO_ROOT / "input.yaml",
        output_path=out_file,
        enforce_timeout=False,
    )
    assert doc["status"] == "SUCCESS"
    assert out_file.exists()

    reloaded_mtx, reloaded_doc = load_output_matrix(out_file)
    assert reloaded_doc["status"] == "SUCCESS"
    assert reloaded_mtx.shape == (5, 5)

    prb = load_problem(REPO_ROOT / "input.yaml")
    expected_mtx, _, _ = dixon_matrix(prb.polynomials, prb.variables)
    assert sp.simplify(reloaded_mtx - expected_mtx) == sp.zeros(5, 5)


def test_cli_main_and_error_reporting(tmp_path: Path) -> None:
    out_ok = tmp_path / "ksy_out.yaml"
    rc = cli_main(
        [
            "-i",
            str(REPO_ROOT / "pol-systems" / "KSY94-exp.yaml"),
            "-o",
            str(out_ok),
            "--in-process",
        ]
    )
    assert rc == 0
    with out_ok.open("r", encoding="utf-8") as fh:
        doc = yaml.safe_load(fh)
    assert doc["status"] == "SUCCESS"
    assert doc["matrix"]["shape"] == [2, 3]

    # Invalid system (2 equations in 2 variables) -> status ERROR
    bad_in = tmp_path / "bad.yaml"
    bad_out = tmp_path / "bad_out.yaml"
    bad_in.write_text(
        yaml.dump(
            {
                "name": "BadSystem",
                "variables": ["x", "y"],
                "parameters": ["a"],
                "polynomials": ["x + y - a", "x - y"],
            }
        ),
        encoding="utf-8",
    )
    rc_bad = cli_main(["-i", str(bad_in), "-o", str(bad_out), "--in-process"])
    assert rc_bad == 1
    with bad_out.open("r", encoding="utf-8") as fh:
        bad_doc = yaml.safe_load(fh)
    assert bad_doc["status"] == "ERROR"
    assert "Number of equations" in bad_doc["error_message"]


def test_timeout_handling(tmp_path: Path) -> None:
    """Verify subprocess timeout triggers status=ERROR with 'out of time'."""
    out_file = tmp_path / "timeout_out.yaml"
    doc = run_problem_to_dixon_matrix(
        input_path=REPO_ROOT / "pol-systems" / "PDE.yaml",
        output_path=out_file,
        time_limit=0.05,
        enforce_timeout=True,
    )
    assert doc["status"] == "ERROR"
    assert "out of time" in doc["error_message"]


def test_directory_batch_mode_and_summary_table(tmp_path: Path) -> None:
    """Processing a folder creates <stem>-dixon-matrix.yaml files and formats a summary table."""
    in_dir = tmp_path / "inputs"
    out_dir = tmp_path / "dixon-matrices"
    in_dir.mkdir()

    for name in ("EquLorentz.yaml", "KSY94-exp.yaml", "HeronsFormula.yaml"):
        src = REPO_ROOT / "pol-systems" / name
        (in_dir / name).write_text(src.read_text(encoding="utf-8"), encoding="utf-8")

    rc = cli_main(["-i", str(in_dir), "-o", str(out_dir), "--in-process", "-q"])
    assert rc == 0

    for stem in ("EquLorentz", "KSY94-exp", "HeronsFormula"):
        expected_out = out_dir / f"{stem}-dixon-matrix.yaml"
        assert expected_out.exists(), f"Missing batch output {expected_out}"
        mat, doc = load_output_matrix(expected_out)
        assert doc["status"] == "SUCCESS"
        assert mat.rows > 0 and mat.cols > 0

    results, wall = run_directory_to_dixon_matrices(
        input_dir=in_dir,
        output_dir=out_dir,
        enforce_timeout=False,
        quiet=True,
    )
    assert len(results) == 3
    table = format_summary_table(results, wall)
    assert "Batch Summary" in table
    assert "EquLorentz" in table
    assert "KSY94-exp" in table
    assert "HeronsFormula" in table
    assert "3 SUCCESS, 0 TIMEOUT, 0 ERROR" in table


def test_mode_coeff_and_mode_lambda_exact_parity(tmp_path: Path) -> None:
    """Both --mode coeff (1B) and --mode lambda (1A) must match expanded Dixon matrix & SLP."""
    # Test on KSY94-exp (has compound coefficients AND rectangular 2x3 matrix)
    # and EquLorentz (square 5x5 matrix)
    for sys_file, test_pt, use_max_minor in [
        ("EquLorentz.yaml", {"a": 3, "t": 5}, False),
        ("KSY94-exp.yaml", {"a": 3, "b": 5, "c": 7}, True),
    ]:
        prb_path = REPO_ROOT / "pol-systems" / sys_file
        prb = load_problem(prb_path)

        for mode in ("coeff", "lambda"):
            yaml_out = tmp_path / f"{prb_path.stem}_{mode}.yaml"
            doc = run_problem_to_dixon_matrix(
                input_path=prb_path,
                output_path=yaml_out,
                mode=mode,
                enforce_timeout=False,
                quiet=True,
            )
            assert doc["status"] == "SUCCESS"
            assert doc["matrix"]["representation"] == mode
            if mode == "lambda":
                assert "lambda_minors" in doc
                assert len(doc["lambda_minors"]["minors"]) > 0

            # Expanding definitions & lambda minors recovers the exact Dixon polynomial
            # (Note: in coeff mode, algebraic relations among abstracted coefficients can
            # produce an extra row/col that simplifies to 0 upon substitution, as in KSY94-exp.)
            expanded_mtx, loaded_doc = load_output_matrix(yaml_out, expand_definitions=True)
            rh_syms = {
                s.name: s
                for s in prb.variables + [sp.Symbol(f"{v.name}_") for v in prb.variables]
            }
            row_vec_m = sp.Matrix(
                [[parse_polynomial(h, rh_syms) for h in loaded_doc["matrix"]["row_headers"]]]
            )
            col_vec_m = sp.Matrix(
                [parse_polynomial(h, rh_syms) for h in loaded_doc["matrix"]["col_headers"]]
            )
            dix_pol_mode = sp.expand((row_vec_m * expanded_mtx * col_vec_m)[0, 0])
            ref_dix_pol, _ = dixon_polynomial(prb.polynomials, prb.variables)
            assert sp.expand(dix_pol_mode - ref_dix_pol) == 0

            # Convert to SLP and verify numerical determinant matches exact SymPy determinant
            slp_out = tmp_path / f"{prb_path.stem}_{mode}.slp"
            cli_args = ["-i", str(yaml_out), "-o", str(slp_out), "-q"]
            if use_max_minor:
                cli_args.append("--max-minor")
            assert mtx2slp_cli_main(cli_args) == 0
            slp_text = slp_out.read_text(encoding="utf-8")

            got = eval_slp_file(slp_text, test_pt)
            if use_max_minor:
                m_sub = re.search(r"rows=(\[[^\]]+\]), cols=(\[[^\]]+\])", slp_text)
                assert m_sub is not None
                sel_r = eval(m_sub.group(1))
                sel_c = eval(m_sub.group(2))
                want_det = expanded_mtx.extract(sel_r, sel_c).det()
            else:
                want_det = expanded_mtx.det()
            want = int(want_det.subs({sp.Symbol(k): v for k, v in test_pt.items()}))
            assert got == want and got != 0


def test_mode_lambda_on_generic_21_param_system(tmp_path: Path) -> None:
    """Verify --mode lambda + Laplace peeling + det() SLP on generic.yaml (21 parameters)."""
    prb_path = REPO_ROOT / "pol-systems" / "generic.yaml"
    yaml_out = tmp_path / "generic_lambda.yaml"
    slp_out = tmp_path / "generic_lambda.slp"

    doc = run_problem_to_dixon_matrix(
        input_path=prb_path,
        output_path=yaml_out,
        mode="lambda",
        enforce_timeout=False,
        quiet=True,
    )
    assert doc["status"] == "SUCCESS"
    assert doc["matrix"]["shape"] == [6, 6]
    assert len(doc["lambda_minors"]["minors"]) == 33

    rc = mtx2slp_cli_main(["-i", str(yaml_out), "-o", str(slp_out), "-q"])
    assert rc == 0
    slp_text = slp_out.read_text(encoding="utf-8")
    assert "det(F0)" in slp_text or "lam0 :=" in slp_text
    assert "result := det(mtx);" in slp_text

    # Compare numerical determinant at prime parameter point against direct Dixon matrix
    prb = load_problem(prb_path)
    vals = {}
    p = 137
    for s in prb.parameters:
        p = int(sp.nextprime(p))
        vals[s.name] = p

    got = eval_slp_file(slp_text, vals)
    num_pols = [pol.subs({sp.Symbol(k): v for k, v in vals.items()}) for pol in prb.polynomials]
    direct_mtx, _, _ = dixon_matrix(num_pols, prb.variables)
    want = int(direct_mtx.det())
    assert got == want and got != 0
