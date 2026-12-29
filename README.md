# ResMtx

Resultant matrix computation project.

See https://en.wikipedia.org/wiki/Resultant

Given a polynomial system of $n + 1$ equations in $n$ variables and $k$ parameters, this project computes resultant matrices (Dixon / Multivariate Bezoutian and Dialytic / Sylvester-type) whose entries are polynomials in the remaining parameters. Their determinants can then be interpolated using tools such as https://github.com/cherba29/slp-poly.

This repository contains a **Python (SymPy)** implementation using YAML for input and output, alongside the original Maple scripts (`*.mpl`).

---

## Setup (Fresh Checkout)

### Prerequisites

- **Python 3.9+** (Python 3.11+ recommended)
- `git` and `pip`

### Linux / macOS

```bash
git clone https://github.com/cherba29/res-mtx.git
cd res-mtx

python3 -m venv .venv
source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

> On Debian/Ubuntu, if `python3 -m venv` is unavailable, install it first with `sudo apt install python3-venv`.

### Windows (PowerShell)

```powershell
git clone https://github.com/cherba29/res-mtx.git
cd res-mtx

python -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt
```

> **Windows tips:**
> - In Command Prompt (`cmd.exe`), activate with `.venv\Scripts\activate.bat`.
> - If PowerShell blocks script execution, either run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` or invoke `.venv\Scripts\python.exe` directly without activating.

### Verify Installation

Run the test suite to confirm everything is set up properly:

```bash
# Linux / macOS (with .venv activated)
pytest -v

# Or without activating the virtual environment:
# Linux / macOS:  .venv/bin/python -m pytest -v
# Windows:        .venv\Scripts\python.exe -m pytest -v
```

---

## CLI Usage

Two matrix-builder CLI scripts accept either a single YAML file or a directory of YAML files:

- `problem2dixon_matrix.py` — computes **Dixon / Multivariate Bezoutian** resultant matrices (`expanded`, `coeff`, or `lambda` modes).
- `problem2dialytic_matrix.py` — computes **Dialytic / Sylvester-type** resultant matrices (`dixon`, `macaulay`, or `custom` multiplier methods).

### Dixon Matrix CLI (`problem2dixon_matrix.py`)

```bash
python problem2dixon_matrix.py [OPTIONS]
```

| Option | Default | Description |
| --- | --- | --- |
| `-i`, `--input PATH` | `input.yaml` | Input YAML file **or** directory of YAML files |
| `-o`, `--output PATH` | `output.yaml` / `dixon-matrices` | Output YAML file (single-file mode) **or** output directory (folder mode) |
| `--suffix STR` | `-dixon-matrix` | Suffix attached before `.yaml` in folder mode (e.g. `example-dixon-matrix.yaml`) |
| `--mode {expanded,coeff,lambda}` | `expanded` | Representation mode: `expanded` (explicit parameter polynomials), `coeff` (abstract compound monomial coefficients into `c0, c1, ...`), or `lambda` (Cauchy-Binet bracket decomposition with unexpanded minors — ideal for many-parameter systems like `StewartPlatform7x7`) |
| `-t`, `--time-limit SECONDS` | From YAML (`time_limit`) | Override timeout in seconds per system (`0` disables timeout) |
| `--row-order ORDER` | `tdeg` | Monomial order for matrix rows: `tdeg`, `plex`, `grlex`, `grevlex`, `lex` |
| `--col-order ORDER` | `tdeg` | Monomial order for matrix columns: `tdeg`, `plex`, `grlex`, `grevlex`, `lex` |
| `--factor {auto,full,content,none}` | `auto` | Entry factoring: `auto` (full when ≤1,000 nonzeros, fast content/monomial GCD for larger matrices), `full`, `content`, or `none` |
| `--no-factor` | `False` | Alias for `--factor none` |
| `--power-op {**,^}` | `**` | Exponentiation operator used in output expressions |
| `--in-process` | `False` | Run in the current process without spawning a timeout worker |
| `-q`, `--quiet` | `False` | Suppress step-by-step progress log messages on stderr |

### Dialytic (Sylvester-Type) Matrix CLI (`problem2dialytic_matrix.py`)

A **dialytic (Sylvester-type) matrix** shifts each input polynomial $f_i(x)$ by a set of monomial multipliers $B_i$, placing the coefficients of each shifted polynomial $m \cdot f_i$ ($m \in B_i$) as a row indexed by all resulting monomials in $x$. Because its entries are **linear in the original polynomial coefficients** (requiring no symbolic determinant expansion of the cancellation matrix), dialytic matrices are very sparse and stay compact even for systems with dozens of symbolic parameters such as `StewartPlatform7x7`.

```bash
python problem2dialytic_matrix.py [OPTIONS]
```

| Option | Default | Description |
| --- | --- | --- |
| `-i`, `--input PATH` | `input.yaml` | Input YAML file **or** directory of YAML files |
| `-o`, `--output PATH` | `output-dialytic.yaml` / `dialytic-matrices` | Output YAML file (single-file mode) **or** output directory (folder mode) |
| `--suffix STR` | `-dialytic-matrix` | Suffix attached before `.yaml` in folder mode (e.g. `example-dialytic-matrix.yaml`) |
| `--method {dixon,macaulay,custom}` | `dixon` | Multiplier selection strategy: `dixon` (Dixon-Dialytic multipliers from $g \cdot \Theta = T \cdot M$), `macaulay` (classical total-degree Macaulay multipliers up to critical degree $D$), or `custom` (explicit multipliers from input YAML or `--multipliers`) |
| `--g EXPR` | `1` | Multiplier polynomial $g$ used by `--method dixon` |
| `--degree INT` | Auto ($1 + \sum_i (d_i - 1)$) | Override Macaulay critical degree $D$ when using `--method macaulay` |
| `--multipliers PATH` | `None` | YAML file containing explicit multiplier sets (sets `--method custom`) |
| `--mode {expanded,coeff}` | `expanded` | Entry representation: `expanded` (original parameter expressions) or `coeff` (abstract compound coefficients into `c0, c1, ...` definitions) |
| `--col-order ORDER` | `plex` | Monomial order for matrix columns: `plex`, `tdeg`, `grlex`, `grevlex`, `lex` |
| `--groupby {polynomial,multiplier}` | `polynomial` | Group matrix rows by polynomial (`f0, f1, ...`) or by multiplier monomial |
| `-t`, `--time-limit SECONDS` | From YAML (`time_limit`) | Override timeout in seconds per system (`0` disables timeout) |
| `--factor {auto,full,content,none}` | `auto` | Matrix entry factoring mode (`--no-factor` aliases `--factor none`) |
| `--power-op {**,^}` | `**` | Exponentiation operator used in output expressions |
| `--in-process` | `False` | Run in the current process without spawning a timeout worker |
| `-q`, `--quiet` | `False` | Suppress step-by-step progress log messages on stderr |

---

## Examples

### Example 1: Default System (Equilibrium of a Lorentz System)

`input.yaml` defines 4 equations in 3 variables (`x`, `y`, `z`) and 2 parameters (`a`, `t`):

```yaml
name: Equilibrium of a Lorentz system
nickname: EquLorentz
description: Equilibrium of a Lorentz system
time_limit: 120.0

variables: [x, y, z]
parameters: [a, t]

polynomials:
  - y*(z - t) - x - a
  - z*(t - x) - y + a
  - t*(x - y) - z + a
  - x*(y - z) - t + a
```

Run with defaults (same command on Linux, macOS, and Windows once `.venv` is activated):

```bash
python problem2dixon_matrix.py
```

Console output:

```text
SUCCESS: Computed 5x5 Dixon matrix (density 96.000%, 0.022s) -> output.yaml
```

Excerpt of the generated `output.yaml`:

```yaml
program:
  name: Problem2DixonMatrix
  description: Creates Dixon Matrix given a polynomial system
  version: '0.100'
  run_by: Python 3.11.5 / SymPy 1.14.0
  ...
problem:
  name: Equilibrium of a Lorentz system
  variables: [x, y, z]
  parameters: [a, t]
  polynomials:
    - expression: y*(z - t) - x - a
      total_degree: 2
    ...
  projective_bounds:
    per_polynomial: [4, 4, 8, 4]
    total: 20
variables: [a, t]
matrix:
  name: Elimination
  type: Dixon
  shape: [5, 5]
  row_headers: [x_**2, x_*y_, x_, y_, '1']
  col_headers: [y*z, z**2, y, z, '1']
  total_time: 0.022
  density: 96.0
  nonzeros: 24
  storage: sparse
  indexing: 0-based
  entries:
    - row: 0
      col: 0
      value: t
    - row: 0
      col: 2
      value: -t*(t + 1)
    ...
interpolate: Det(Elimination)
status: SUCCESS
```

### Example 2: Running a Sample System with Custom Options

Compute the Dixon matrix for `pol-systems/KSY94-exp.yaml` using `plex` column ordering and `^` exponentiation in the output:

```bash
python problem2dixon_matrix.py \
  -i pol-systems/KSY94-exp.yaml \
  -o ksy94-output.yaml \
  --col-order plex \
  --power-op "^"
```

*(On Windows PowerShell, replace `\` with `` ` `` or run on a single line.)*

Console output:

```text
SUCCESS: Computed 2x3 Dixon matrix (density 100.000%, 0.026s) -> ksy94-output.yaml
```

### Example 3: Batch Processing a Folder of Polynomial Systems

Pass a directory to `-i` to process all `.yaml` systems inside it, saving each `<name>.yaml` to `<output_dir>/<name>-dixon-matrix.yaml` and printing a summary table with sizes, projective bounds, matrix dimensions, densities, timings, and statuses:

```bash
python problem2dixon_matrix.py -i pol-systems -o dixon-matrices --time-limit 30
```

You can also run individual larger benchmark systems in `pol-systems/`:

```bash
# LSY89 (3 equations in 2 variables, 8 parameters -> 12x12 Dixon matrix, ~0.03s)
python problem2dixon_matrix.py -i pol-systems/LSY89prb.yaml -o lsy89-output.yaml

# Kissing Circles (6 equations in 5 variables, 4 parameters -> 52x47 Dixon matrix, ~0.10s)
python problem2dixon_matrix.py -i pol-systems/KissingCircles.yaml -o kissing-output.yaml

# PDE stability problem (3 degree-8 equations in 2 variables -> 122x122 Dixon matrix, ~16s)
python problem2dixon_matrix.py -i pol-systems/PDE.yaml -o pde-output.yaml --col-order plex --power-op "^"

# Generic 37-parameter StewartPlatform7x7 via Cauchy-Binet Lambda mode (~11s -> 219x165, 40,404 minors)
python problem2dixon_matrix.py -i pol-systems/StewartPlatform7x7.yaml -o stewart-lambda.yaml --mode lambda
python mtx2slp.py -i stewart-lambda.yaml -o stewart.slp --max-minor

# Abstract compound monomial coefficients into c0, c1, ... definitions (--mode coeff)
python problem2dixon_matrix.py -i pol-systems/ConfAnalCyclicMoleculeGU.yaml -o molecule-coeff.yaml --mode coeff
python mtx2slp.py -i molecule-coeff.yaml -o molecule.slp
```

If a run exceeds `--time-limit`, the worker is cleanly terminated and the output YAML records:

```yaml
error_message: 'out of time: Dixon matrix computation exceeded time limit of ...'
status: ERROR
```

### Example 4: Constructing Dialytic (Sylvester-Type) Matrices (`problem2dialytic_matrix.py`)

```bash
# 1. Dixon-Dialytic matrix (default --method dixon) for Equilibrium of a Lorentz system (16x16)
python problem2dialytic_matrix.py -i input.yaml -o lorentz-dialytic.yaml

# 2. Generic 37-parameter StewartPlatform7x7 in ~3.7s (1041x827, 1.95% dense, 81 coeff defs)
python problem2dialytic_matrix.py \
  -i pol-systems/StewartPlatform7x7.yaml \
  -o stewart-dialytic.yaml \
  --mode coeff

# 3. Classical Macaulay total-degree matrix (optional custom critical degree --degree)
python problem2dialytic_matrix.py \
  -i pol-systems/KSY94-exp.yaml \
  -o ksy94-macaulay.yaml \
  --method macaulay \
  --groupby multiplier

# 4. Custom multipliers from a YAML file (or an inline `multipliers:` list in the input YAML)
#    multipliers.yaml:
#      multipliers:
#        - ["1", "x", "y"]
#        - ["1", "x"]
#        - ["1", "y"]
python problem2dialytic_matrix.py -i my-system.yaml -o my-dialytic.yaml --multipliers multipliers.yaml

# 5. Batch-process an entire folder of polynomial systems -> dialytic-matrices/<name>-dialytic-matrix.yaml
python problem2dialytic_matrix.py -i pol-systems -o dialytic-matrices --time-limit 30

# 6. Convert any Dialytic matrix YAML to slp-poly format (use --max-minor for rectangular matrices)
python mtx2slp.py -i lorentz-dialytic.yaml -o lorentz-dialytic.slp
```

### Example 5: Converting Matrix YAML to `slp-poly` Format (`mtx2slp.py`)

`mtx2slp.py` converts an output YAML file from `problem2dixon_matrix.py` into a Straight-Line Program (`.slp`) ready to interpolate with [`slp-poly`](https://github.com/cherba29/slp-poly):

```bash
# 1. Compute Dixon matrix YAML
python problem2dixon_matrix.py -i input.yaml -o output.yaml

# 2. Convert matrix YAML -> SLP (defaults: output.yaml -> output.slp)
python mtx2slp.py -i output.yaml -o output.slp

# Optional: hoist shared subexpressions with SymPy CSE for faster SLP evaluation
python mtx2slp.py -i output.yaml -o output-cse.slp --cse

# For rectangular matrices (e.g. KSY94-exp 2x3 or KissingCircles 52x47),
# automatically extract a maximal-rank square minor for det(...):
python problem2dixon_matrix.py -i pol-systems/KSY94-exp.yaml -o ksy94-output.yaml
python mtx2slp.py -i ksy94-output.yaml -o ksy94.slp --max-minor

# 3. Interpolate the determinant with slp-poly
/path/to/slp-poly --interpolate output.slp --field GOLDILOCKS64 --output-file interpolated.yaml -w
```

| `mtx2slp.py` Option | Default | Description |
| --- | --- | --- |
| `-i`, `--input PATH` | `output.yaml` | Matrix YAML produced by `problem2dixon_matrix.py` |
| `-o`, `--output PATH` | `<input>.slp` | Output `.slp` file path (`-` writes to stdout) |
| `--matrix-name NAME` | `mtx` | Sparse matrix identifier in SLP (auto-disambiguated if colliding) |
| `--result-name NAME` | `result` | Determinant assignment identifier |
| `--rows INDICES` | All rows | Comma-separated 0-based row indices for a submatrix |
| `--cols INDICES` | All cols | Comma-separated 0-based column indices for a submatrix |
| `--max-minor` | `False` | Extract a maximal-rank square submatrix (for rectangular/rank-deficient matrices) |
| `--cse` | `False` | Apply common subexpression elimination across matrix entries |
| `--cse-mode {auto,poly,sympy}` | `auto` | CSE mode when `--cse` is set: `auto` (`sympy` for small matrices, fast polynomial monomial+duplicate CSE for large matrices), `poly`, or `sympy` |
| `--no-comments` | `False` | Omit `#` header comments |
| `-q`, `--quiet` | `False` | Suppress step-by-step progress log messages on stderr |

### Example 6: Using the Python API Directly

You can import the library directly in Python scripts or interactive notebooks:

```python
import sympy as sp
from problem2matrix import load_problem, load_output_matrix
from lib.dixon import (
    dixon_matrix,
    dixon_polynomial,
    dixon_mults,
    lambda_matrix,
    rsc_criteria,
)
from lib.dialytic import construct_dialytic_matrix

# 1. Load a YAML problem and compute its Dixon matrix
prb = load_problem("pol-systems/EquLorentz.yaml")
M, row_headers, col_headers = dixon_matrix(prb.polynomials, prb.variables)
print("Shape:", M.shape)
print("Row headers:", row_headers)
print("Col headers:", col_headers)

# 2. Reload a previously generated output.yaml back into a SymPy Matrix
M_loaded, doc = load_output_matrix("output.yaml")
assert sp.simplify(M_loaded - M) == sp.zeros(*M.shape)

# 3. Compute Dixon dialytic multipliers and matching Sylvester/dialytic matrix
prb_ksy = load_problem("pol-systems/KSY94-exp.yaml")
mults, T, t_rows, t_cols = dixon_mults(sp.S.One, prb_ksy.polynomials, prb_ksy.variables)
D, d_rows, d_cols = construct_dialytic_matrix(mults, prb_ksy.polynomials, prb_ksy.variables)
print("Transformation T:", T.shape, "Dialytic M:", D.shape)

# 4. Identify independent columns (RSC criteria) and build the symbolic Lambda matrix
indep_cols = rsc_criteria(M, prb.parameters)
print("Independent column indices (0-based):", indep_cols)

L, l_rows, l_cols, minors, minor_vals = lambda_matrix(prb_ksy.polynomials, prb_ksy.variables)
print("Lambda matrix shape:", L.shape, "minors count:", len(minors))
```

---

## YAML Schemas

### Input YAML Schema

```yaml
name: Problem display name           # optional (defaults to filename stem)
nickname: ShortName                  # optional (defaults to name)
description: Longer description      # optional (defaults to name)
time_limit: 120.0                    # optional timeout in seconds

variables: [x, y, z]                 # required: n variables to eliminate
parameters: [a, t]                   # optional: k remaining parameters

# required: n+1 polynomials (both ^ and ** are accepted for exponentiation)
polynomials:
  - y*(z - t) - x - a
  - z*(t - x) - y + a
  - t*(x - y) - z + a
  - x*(y - z) - t + a
```

### Output YAML Schema

`problem2dixon_matrix.py` writes:

- `program`: execution metadata (`name`, `description`, `version`, `run_by`, `run_on`, `run_date`, `time_limit`)
- `problem`: problem metadata, per-polynomial total degrees, and projective bounds
- `variables`: parameter symbols appearing in matrix entries
- `matrix`: metadata (`name`, `type`, `shape`, `row_headers`, `col_headers`, `total_time`, `density`, `nonzeros`, `storage: sparse`, `indexing: 0-based`) and sparse `entries` (`row`, `col`, `value`)
- `interpolate`: target expression (`Det(Elimination)`)
- `status`: `SUCCESS` or `ERROR` (with `error_message` on failure or timeout)

---

## Project Structure

| Python File | Maple Equivalent | Description |
| --- | --- | --- |
| `lib/dixon.py` | `lib/Dixon.mpl` | `dixon_matrix`, `dixon_polynomial`, `cancelation_matrix`, `cancelation_div_matrix`, `polynomial_to_matrix`, `dixon_mults`, `rsc_criteria`, `rsc`, `random_specialize`, `lambda_matrix` |
| `lib/dialytic.py` | `lib/dialytic.mpl` | `construct_dialytic_matrix`, `size_dialytic_matrix`, `dixon_multipliers`, `macaulay_multipliers`, `dialytic_matrix_sparse`, `sort_monomials` |
| `lib/runner.py` | — | Shared CLI runner, subprocess timeout worker, timestamped progress logger, directory batch processor, and summary table formatter |
| `problem2matrix.py` | `Problem2Matrix.mpl` | YAML loading/writing, problem info & projective bounds, sparse matrix formatting, `build_dialytic_matrix_data`, `load_output_matrix` |
| `problem2dixon_matrix.py` | `Problem2DixonMatrix.mpl` | CLI entry point for Dixon matrices (`expanded`, `coeff`, `lambda` modes) with single-file and folder batch support |
| `problem2dialytic_matrix.py` | — | CLI entry point for Dialytic / Sylvester-type matrices (`dixon`, `macaulay`, `custom` multiplier methods) with single-file and folder batch support |
| `mtx2slp.py` | — | Converts output matrix YAML into `.slp` format for `slp-poly` (with optional `--cse` and `--max-minor`) |
| `input.yaml` | `input.mpl` | Default polynomial system (Equilibrium of a Lorentz system) |
| `output.yaml` | `output.mpl` | Default output Dixon matrix |
| `output.slp` | — | Default SLP output for `slp-poly` |
| `pol-systems/*.yaml` | `pol-systems/*.mpl` | Sample systems (`EquLorentz`, `KSY94-exp`, `LSY89prb`, `KissingCircles`, `PDE`) |
| `*_test.py`, `lib/*_test.py` | — | Co-located pytest suites (one per Python module) verifying algebra, Maple parity, YAML I/O, CLI, and timeouts |

---

## Legacy Maple Usage

The original Maple scripts remain in the repository for reference. On Windows with Maple 11 installed:

```powershell
"C:\Program Files (x86)\Maple 11\bin.win\cmaple.exe" Problem2DixonMatrix.mpl
```
