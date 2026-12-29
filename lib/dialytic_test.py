"""Tests for ``lib.dialytic`` (Dialytic / Sylvester-type matrix construction)."""

from __future__ import annotations

from pathlib import Path

import pytest
import sympy as sp

from lib.dialytic import (
    construct_dialytic_matrix,
    dialytic_matrix_sparse,
    dixon_multipliers,
    macaulay_multipliers,
    size_dialytic_matrix,
    sort_monomials,
)
from problem2matrix import load_problem

REPO_ROOT = Path(__file__).resolve().parent.parent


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


def test_macaulay_and_dixon_multipliers_and_sparse() -> None:
    prb = load_problem(REPO_ROOT / "pol-systems" / "KSY94-exp.yaml")

    # KSY94-exp degrees in [x, y] are [2, 2, 1] -> critical degree D = 1 + (1 + 1 + 0) = 3
    mac_mults, crit_deg = macaulay_multipliers(prb.polynomials, prb.variables)
    assert crit_deg == 3
    assert [len(b) for b in mac_mults] == [3, 3, 6]

    with pytest.raises(ValueError, match="target_degree"):
        macaulay_multipliers(prb.polynomials, prb.variables, target_degree=1)

    dix_mults = dixon_multipliers(
        prb.polynomials, prb.variables, parameters=prb.parameters
    )
    assert len(dix_mults) == len(prb.polynomials)
    assert all(len(b) > 0 for b in dix_mults)

    logs: list[str] = []
    shape, row_h, col_h, entries, definitions, meta = dialytic_matrix_sparse(
        prb.polynomials,
        prb.variables,
        parameters=prb.parameters,
        method="dixon",
        mode="coeff",
        progress_cb=logs.append,
    )
    assert shape == (len(row_h), len(col_h))
    assert len(entries) > 0
    assert meta["method"] == "dixon"
    assert any("[2/5]" in line for line in logs)
