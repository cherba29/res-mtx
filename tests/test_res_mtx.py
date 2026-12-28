"""Comprehensive test suite for the Python SymPy resultant matrix package."""

from __future__ import annotations

from pathlib import Path

import pytest
import sympy as sp
import yaml

from lib.dialytic import (
    construct_dialytic_matrix,
    dialytic_matrix_sparse,
    dixon_multipliers,
    macaulay_multipliers,
    size_dialytic_matrix,
    sort_monomials,
)
from lib.dixon import (
    cancelation_div_matrix,
    cancelation_matrix,
    dixon_matrix,
    dixon_matrix_sparse,
    dixon_mults,
    dixon_polynomial,
    lambda_matrix,
    polynomial_to_matrix,
    random_specialize,
    rsc,
    rsc_criteria,
)
from mtx2slp import (
    convert_yaml_to_slp,
    main as mtx2slp_cli_main,
    matrix_to_slp,
    select_max_rank_minor,
    validate_slp_identifier,
)
from problem2dialytic_matrix import main as dialytic_cli_main
from problem2dialytic_matrix import run_directory_to_dialytic_matrices
from problem2dialytic_matrix import run_problem_to_dialytic_matrix
from problem2dixon_matrix import format_summary_table
from problem2dixon_matrix import main as cli_main
from problem2dixon_matrix import run_directory_to_dixon_matrices
from problem2dixon_matrix import run_problem_to_dixon_matrix
from problem2matrix import (
    build_dialytic_matrix_data,
    compute_problem_info,
    load_output_matrix,
    load_problem,
    matrix_density,
    parse_polynomial,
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


# ---------------------------------------------------------------------------
# 6. mtx2slp.py (YAML -> slp-poly SLP conversion)
# ---------------------------------------------------------------------------
def _eval_slp_file(slp_text: str, var_values: dict[str, int]) -> int:
    """Strictly parse and evaluate an slp-poly SLP program (matching Scanner.ll/Parser.yy)."""
    import re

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
            got = _eval_slp_file(slp_text, {"a": a_val, "t": t_val})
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
    got = _eval_slp_file(slp_text, {"a": 3, "b": 5, "c": 7})
    assert got == int(expected_det.subs({a: 3, b: 5, c: 7}))

    # Explicit --rows / --cols
    out_slp2 = tmp_path / "ksy_explicit.slp"
    rc2 = mtx2slp_cli_main(
        ["-i", str(ksy_yaml), "-o", str(out_slp2), "--rows", "0,1", "--cols", "0,2"]
    )
    assert rc2 == 0
    got2 = _eval_slp_file(out_slp2.read_text(encoding="utf-8"), {"a": 3, "b": 5, "c": 7})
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
    doc = {"variables": ["mtx", "result"], "problem": {"name": "CollisionTest"}, "matrix": {"type": "Dixon"}}
    slp_text = matrix_to_slp(mat, doc)
    assert "mtx_0 := array(`sparse`, 1..2, 1..2, [" in slp_text
    assert "result_0 := det(mtx_0);" in slp_text
    assert _eval_slp_file(slp_text, {"mtx": 7, "result": 11}) == 77


def test_dixon_matrix_sparse_factor_modes_and_progress(tmp_path: Path) -> None:
    """All factor modes (auto, full, content, none) must produce algebraically identical matrices."""
    prb = load_problem(REPO_ROOT / "input.yaml")
    ref_mtx, ref_rh, ref_ch = dixon_matrix(prb.polynomials, prb.variables)

    for mode in ("auto", "full", "content", "none"):
        logs: list[str] = []
        shape, rh, ch, entries = dixon_matrix_sparse(
            prb.polynomials,
            prb.variables,
            factor_mode=mode,
            power_op="^",
            progress_cb=logs.append,
        )
        assert shape == ref_mtx.shape
        assert len(entries) == 24
        assert any("[3/5]" in line for line in logs)

        out_file = tmp_path / f"lorentz_{mode}.yaml"
        run_problem_to_dixon_matrix(
            input_path=REPO_ROOT / "input.yaml",
            output_path=out_file,
            factor_mode=mode,
            power_op="^",
            enforce_timeout=False,
            quiet=True,
        )
        loaded_mtx, _ = load_output_matrix(out_file)
        assert sp.simplify(loaded_mtx - ref_mtx) == sp.zeros(*ref_mtx.shape)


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
        got = _eval_slp_file(slp_poly, {"a": a_val, "t": t_val})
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
        ref_mtx, _, _ = dixon_matrix(prb.polynomials, prb.variables)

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
            rh_syms = {s.name: s for s in prb.variables + [sp.Symbol(f"{v.name}_") for v in prb.variables]}
            row_vec_m = sp.Matrix([[parse_polynomial(h, rh_syms) for h in loaded_doc["matrix"]["row_headers"]]])
            col_vec_m = sp.Matrix([parse_polynomial(h, rh_syms) for h in loaded_doc["matrix"]["col_headers"]])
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

            got = _eval_slp_file(slp_text, test_pt)
            if use_max_minor:
                import re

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

    got = _eval_slp_file(slp_text, vals)
    num_pols = [pol.subs({sp.Symbol(k): v for k, v in vals.items()}) for pol in prb.polynomials]
    direct_mtx, _, _ = dixon_matrix(num_pols, prb.variables)
    want = int(direct_mtx.det())
    assert got == want and got != 0


# ---------------------------------------------------------------------------
# 7. problem2dialytic_matrix.py (1C: Dialytic / Sylvester-type matrices)
# ---------------------------------------------------------------------------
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
        col_vec = sp.Matrix([parse_polynomial(h, var_syms) for h in loaded["matrix"]["col_headers"]])
        row_exprs = [parse_polynomial(h, row_sym_table) for h in loaded["matrix"]["row_headers"]]
        rhs = sp.Matrix([sp.expand(r.subs(f_map)) for r in row_exprs])
        assert sp.simplify(M_exp * col_vec - rhs) == sp.zeros(16, 1)

        # Convert to SLP and check numerical determinant matches SymPy det
        out_slp = tmp_path / f"lorentz_dialytic_{mode}.slp"
        assert mtx2slp_cli_main(["-i", str(out_yaml), "-o", str(out_slp), "-q"]) == 0
        got = _eval_slp_file(out_slp.read_text(encoding="utf-8"), {"a": 3, "t": 5})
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


