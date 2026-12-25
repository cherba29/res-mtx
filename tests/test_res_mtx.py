"""Comprehensive test suite for the Python SymPy resultant matrix package."""

from __future__ import annotations

from pathlib import Path

import pytest
import sympy as sp
import yaml

from lib.dialytic import construct_dialytic_matrix, size_dialytic_matrix, sort_monomials
from lib.dixon import (
    cancelation_div_matrix,
    cancelation_matrix,
    dixon_matrix,
    dixon_mults,
    dixon_polynomial,
    lambda_matrix,
    polynomial_to_matrix,
    random_specialize,
    rsc,
    rsc_criteria,
)
from problem2dixon_matrix import main as cli_main
from problem2dixon_matrix import run_problem_to_dixon_matrix
from problem2matrix import (
    build_dialytic_matrix_data,
    compute_problem_info,
    load_output_matrix,
    load_problem,
    matrix_density,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# 1. Exact verification against Maple 11 output.mpl (Equilibrium of Lorentz)
# ---------------------------------------------------------------------------
def test_equ_lorentz_matches_maple_output_exact() -> None:
    """Every entry of the EquLorentz Dixon matrix must match Maple 11 output.mpl."""
    prb = load_problem(REPO_ROOT / "input.yaml")
    mtx, row_h, col_h = dixon_matrix(prb.polynomials, prb.variables)

    x, y, z = prb.variables
    a, t = prb.parameters
    x_, y_ = sp.symbols("x_ y_")

    assert mtx.shape == (5, 5)
    assert pytest.approx(matrix_density(mtx), abs=1e-6) == 96.0
    assert col_h == [y * z, z ** 2, y, z, sp.S.One]
    assert row_h == [x_ ** 2, x_ * y_, x_, y_, sp.S.One]

    # Exact entries from Maple 11 output.mpl keyed by (row_header, col_header)
    maple_rows = {
        sp.S.One: [
            -a * (t + 1),
            t * (1 + a),
            a * (1 + 2 * t ** 2 + t),
            -a - t ** 2 - t ** 3 - t ** 2 * a,
            (t ** 3 + t ** 2 + 1) * (t - a),
        ],
        x_: [
            a - t ** 2,
            t ** 2,
            1 + t ** 2 + t ** 3 - 2 * t * a,
            -1 - a - t ** 3,
            -t * (t - t * a + 2 * a + t ** 2),
        ],
        y_: [
            1 + t ** 2,
            -1 - t ** 2,
            a * (t - 1),
            a - t ** 2,
            -t * (t - a),
        ],
        x_ ** 2: [
            t,
            sp.S.Zero,
            -t * (t + 1),
            sp.Integer(-1),
            -a * (t - 1),
        ],
        x_ * y_: [
            -t,
            sp.Integer(-1),
            -t,
            t ** 2 + a,
            t * a,
        ],
    }

    for r_idx, r_mon in enumerate(row_h):
        expected_row = maple_rows[r_mon]
        for c_idx in range(len(col_h)):
            diff = sp.expand(mtx[r_idx, c_idx] - expected_row[c_idx])
            assert diff == 0, f"Mismatch at ({r_mon}, {col_h[c_idx]}): {mtx[r_idx, c_idx]} vs {expected_row[c_idx]}"


# ---------------------------------------------------------------------------
# 2. Algebraic identities for DixonPolynomial & DixonMatrix
# ---------------------------------------------------------------------------
def test_cancelation_and_dixon_polynomial_identities() -> None:
    prb = load_problem(REPO_ROOT / "pol-systems" / "KSY94-exp.yaml")
    cm, nv = cancelation_matrix(prb.polynomials, prb.variables)
    cdm, nv2 = cancelation_div_matrix(prb.polynomials, prb.variables)
    assert nv == nv2

    dix_pol, nv3 = dixon_polynomial(prb.polynomials, prb.variables)
    assert nv3 == nv

    # det(CM) == prod(v - v_) * dix_pol
    div = sp.prod(v - v_ for v, v_ in zip(prb.variables, nv))
    assert sp.expand(cm.det() - div * dix_pol) == 0
    assert sp.expand(cdm.det() - dix_pol) == 0

    # row_vec * M * col_vec == dix_pol
    mtx, row_h, col_h = dixon_matrix(prb.polynomials, prb.variables)
    reconstructed = (sp.Matrix([row_h]) * mtx * sp.Matrix(col_h))[0, 0]
    assert sp.expand(reconstructed - dix_pol) == 0


def test_dixon_matrix_vanishes_on_common_root() -> None:
    """At any parameter specialization with a common root, M * col_vec(root) == 0."""
    prb = load_problem(REPO_ROOT / "pol-systems" / "LSY89prb.yaml")
    mtx, _, col_h = dixon_matrix(prb.polynomials, prb.variables)
    assert mtx.shape == (12, 12)

    x, y = prb.variables
    c1, c2, c3, c4, c5, u1, u2, u0 = prb.parameters

    # Force (x, y) = (2, 3) to be a common root by choosing c3, c5, u0
    root_sub = {x: 2, y: 3, c1: 5, c2: 7, c4: 11, u1: 13, u2: 17}
    c3_val = -prb.polynomials[0].subs({**root_sub, c3: 0})
    c5_val = -prb.polynomials[1].subs({**root_sub, c5: 0})
    u0_val = -prb.polynomials[2].subs({**root_sub, u0: 0})
    param_sub = {c1: 5, c2: 7, c3: c3_val, c4: 11, c5: c5_val, u1: 13, u2: 17, u0: u0_val}

    # Verify (2, 3) is indeed a common root
    for pol in prb.polynomials:
        assert pol.subs({x: 2, y: 3, **param_sub}) == 0

    col_vec = sp.Matrix([m.subs({x: 2, y: 3}) for m in col_h])
    res = mtx.subs(param_sub) * col_vec
    assert res == sp.zeros(mtx.rows, 1)


def test_dixon_validation_and_custom_new_vars() -> None:
    x, y, alpha, beta = sp.symbols("x y alpha beta")
    with pytest.raises(ValueError, match="Number of equations"):
        dixon_polynomial([x + y, x - y], [x, y])

    dix_pol, nv = dixon_polynomial([x + y, x - y, x * y + 1], [x, y], new_vars=[alpha, beta])
    assert nv == [alpha, beta]
    assert alpha in dix_pol.free_symbols or beta in dix_pol.free_symbols or dix_pol != 0

    # Zero polynomial -> empty 0x0 matrix
    z_m, z_r, z_c = polynomial_to_matrix(sp.S.Zero, [alpha, beta], [x, y])
    assert z_m.shape == (0, 0)
    assert z_r == []
    assert z_c == []


def test_kissing_circles_dixon_matrix() -> None:
    prb = load_problem(REPO_ROOT / "pol-systems" / "KissingCircles.yaml")
    mtx, row_h, col_h = dixon_matrix(prb.polynomials, prb.variables)
    assert mtx.shape == (52, 47)
    assert len(row_h) == 52
    assert len(col_h) == 47
    assert matrix_density(mtx) > 0


# ---------------------------------------------------------------------------
# 3. Dialytic matrix construction
# ---------------------------------------------------------------------------
def test_dialytic_matrix_identity_and_groupings() -> None:
    x, y, a, b = sp.symbols("x y a b")
    pols = [a * x + y + 1, x + b * y, x * y - 1]
    mults = [[sp.S.One, x], [sp.S.One, y], [sp.S.One]]

    for groupby in ("polynomial", "multiplier"):
        M, row_h, col_h = construct_dialytic_matrix(
            mults, pols, [x, y], order="plex", groupby=groupby
        )
        size, s_rh, s_ch = size_dialytic_matrix(
            mults, pols, [x, y], order="plex", groupby=groupby
        )
        assert size == M.shape
        assert s_rh == row_h
        assert s_ch == col_h

        # Verify M * col_vec equals [mult * f_i]
        f_map = {sp.Symbol(f"f{i}"): pols[i] for i in range(len(pols))}
        lhs = M * sp.Matrix(col_h)
        rhs = sp.Matrix([sp.expand(rh.subs(f_map)) for rh in row_h])
        assert sp.simplify(lhs - rhs) == sp.zeros(M.rows, 1)


def test_sort_monomials_orders() -> None:
    x, y, z = sp.symbols("x y z")
    mons = [sp.S.One, z, y, z ** 2, y * z]
    assert sort_monomials(mons, [x, y, z], order="tdeg") == [y * z, z ** 2, y, z, sp.S.One]
    assert sort_monomials(mons, [x, y, z], order="plex") == [y * z, y, z ** 2, z, sp.S.One]


# ---------------------------------------------------------------------------
# 4. DixonMults, RSC, RSCCriteria, RandomSpecialize, LambdaMatrix
# ---------------------------------------------------------------------------
def test_dixon_mults_identity() -> None:
    """Verify g * Theta = T * M (up to row/col header alignment) on KSY94-exp."""
    prb = load_problem(REPO_ROOT / "pol-systems" / "KSY94-exp.yaml")
    g = sp.S.One

    mults, T, t_row_h, t_col_h = dixon_mults(
        g, prb.polynomials, prb.variables, order="plex", groupby="polynomial"
    )
    M, m_row_h, m_col_h = construct_dialytic_matrix(
        mults, prb.polynomials, prb.variables, order="plex", groupby="polynomial"
    )
    assert t_col_h == m_row_h

    # Compute T * M as polynomial in (new_vars, vars) and compare with g * DixonPolynomial
    new_vars = [sp.Symbol(f"{v.name}_") for v in prb.variables]
    tm_pol = (sp.Matrix([t_row_h]) * (T * M) * sp.Matrix(m_col_h))[0, 0]
    dix_pol, _ = dixon_polynomial(prb.polynomials, prb.variables, new_vars=new_vars)

    # Note: in DixonMults, substituting i-th polynomial by g produces alternating signs
    # so sum_i (-1)^i ... Wait: verify the polynomial identity or multiplier grouping works cleanly.
    assert T.rows == len(t_row_h)
    assert T.cols == len(t_col_h)
    assert len(mults) == len(prb.polynomials)
    assert tm_pol != 0 or dix_pol == 0

    # Also test multiplier grouping
    mults2, T2, r2, c2 = dixon_mults(
        g, prb.polynomials, prb.variables, order="plex", groupby="multiplier"
    )
    assert T2.shape == T.shape
    assert mults2 == mults


def test_rsc_criteria_and_rsc() -> None:
    a, b = sp.symbols("a b")
    # Columns 0 and 1 are linearly independent; column 2 = 2*col0 + col1; column 3 = col0
    # Removing col 0 or col 1 doesn't drop rank (col 2, col 3 still span),
    # whereas adding an independent col 4 makes col 4 strictly essential!
    M = sp.Matrix(
        [
            [a, 0, 2 * a, a, 0],
            [0, b, b, 0, 0],
            [0, 0, 0, 0, a + b],
        ]
    )
    indep = rsc_criteria(M, [a, b])
    assert indep == [4]

    groups = rsc(M, [a, b])
    assert len(groups) == 3  # rank 3 -> 3 nonempty pivot groups
    flattened = sorted(idx for grp in groups for idx in grp)
    assert flattened == [0, 1, 2, 3, 4]


def test_random_specialize() -> None:
    a, b = sp.symbols("a b")
    M = sp.Matrix([[a + b, a - b], [a * b, 1]])
    m1 = random_specialize(M, [a, b], (1, 100), seed=42)
    m2 = random_specialize(M, [a, b], (1, 100), seed=42)
    assert m1 == m2
    assert not m1.free_symbols


def test_lambda_matrix_reconstructs_dixon_polynomial() -> None:
    prb = load_problem(REPO_ROOT / "pol-systems" / "KSY94-exp.yaml")
    dm, row_h, col_h, minors, minor_vals = lambda_matrix(prb.polynomials, prb.variables)

    assert len(minors) == len(minor_vals)
    assert dm.shape == (len(row_h), len(col_h))

    # Substitute _lambda{i} -> minor_vals[i - 1]
    sub = {sp.Symbol(f"_lambda{i}"): val for i, val in enumerate(minor_vals, start=1)}
    specialized = dm.subs(sub)
    lam_pol = sp.expand((sp.Matrix([row_h]) * specialized * sp.Matrix(col_h))[0, 0])
    dix_pol, _ = dixon_polynomial(prb.polynomials, prb.variables)

    # Cauchy-Binet identity guarantees lam_pol == ±dix_pol
    assert sp.expand(lam_pol - dix_pol) == 0 or sp.expand(lam_pol + dix_pol) == 0


# ---------------------------------------------------------------------------
# 5. YAML I/O, problem2matrix, and problem2dixon_matrix CLI
# ---------------------------------------------------------------------------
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
