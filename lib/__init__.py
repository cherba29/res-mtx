"""Resultant matrix computation library (Dixon and Dialytic methods)."""

from .dialytic import (
    construct_dialytic_matrix,
    size_dialytic_matrix,
    sort_monomials,
)
from .dixon import (
    abstract_coefficients,
    cancelation_div_matrix,
    cancelation_matrix,
    dixon_matrix,
    dixon_matrix_coeff_sparse,
    dixon_matrix_lambda_sparse,
    dixon_matrix_sparse,
    dixon_mults,
    dixon_polynomial,
    lambda_matrix,
    polynomial_to_matrix,
    random_specialize,
    rsc,
    rsc_criteria,
)

__all__ = [
    "abstract_coefficients",
    "cancelation_div_matrix",
    "cancelation_matrix",
    "construct_dialytic_matrix",
    "dixon_matrix",
    "dixon_matrix_coeff_sparse",
    "dixon_matrix_lambda_sparse",
    "dixon_matrix_sparse",
    "dixon_mults",
    "dixon_polynomial",
    "lambda_matrix",
    "polynomial_to_matrix",
    "random_specialize",
    "rsc",
    "rsc_criteria",
    "size_dialytic_matrix",
    "sort_monomials",
]
