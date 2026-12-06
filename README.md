# Code for "A proof of Haiman's conjecture for hook shapes"

Keith McNulty. Code accompanying the paper *A proof of Haiman's conjecture for hook shapes* (preprint, 2026;
arXiv identifier to be added). Every computational claim in the paper is reproduced by one of the two scripts below.

## Requirements

Python 3.10 or later with `numpy`, `scipy`, `sympy`, `python-flint` and `numba` (`pip install -r requirements.txt`).
Tested with Python 3.13, numpy 2.5, scipy 1.18, sympy 1.14, python-flint 0.9, numba 0.68.

## The two scripts

Run both from this directory.

| Script | What it reproduces |
|---|---|
| `python hooks_graded_examples.py` | Every number printed in the paper except the factors beta_c, varsigma_c(w) of Examples 7.A and 7.B (whose sums it checks), and every statement of Sections 3-5 checked exactly for n <= 5, plus the combinatorial lemmas of Section 7 (R <= 5, m <= 10) and the statements of Section 8 for n <= 5 (Lemmas 8.4 and 8.5, Theorem 8.1, Corollaries 8.2 and 8.8, the formulas of Remark 8.10 for every interior vertex, with the coefficients stored in `interior_vertex_coefficients.json` and their uniqueness, Proposition 8.11 and Example 8.A for one row, Lemma 8.12, Theorem 8.13, Corollary 8.14 and Example 8.B for the reduction of the rank, and Propositions 8.15 and 8.16 with the second formula of (22)); the docstring lists the checks. |
| `python hooks_graded_examples.py --nmax 6` | The same with n <= 6 where the paper says so (Remark 6.2 gives the exact ranges; Theorem 8.13 is checked at every w for n <= 6, the other statements of Section 8 for n <= 5). |
| `python hook_formula_check.py` | Remark 7.22: the decomposition of Theorem 7.13 computed by the recursion of Proposition 7.7; the factors beta_c and varsigma_c(w) of Examples 7.A and 7.B; the hook formula (16) and Proposition 7.19 for every w with 3 <= n <= 7 and b <= 2, and n <= 6 and b = 3; the 27,433 non-zero terms (n = 7 with b <= 2, n = 6 with b <= 3), each in N[q], symmetric about q^{l(w)/2} and unimodal. `--nmax 6` stops at n = 6. |

Each script ends with `all checks passed` and exits with status 0; any failed check stops it with an assertion
error naming the statement.

## Layout

- `hooks_graded_examples.py`: checks of Sections 3-8 (see its docstring for the full list). For Section 8 it runs
  `hook_chain/pieces_char_k.py` to compute the multiplicities of Theorem 7.13 that the checks compare against.
- `interior_vertex_coefficients.json`: the coefficients of Remark 8.10, keyed by vertex v, then a, then the stratum
  `m:c`, each a polynomial `{exponent of q: coefficient}`. The script asserts the identities of the remark exactly with
  these coefficients; `python hooks_graded_examples.py --find-interior` recomputes the file.
- `hook_formula_check.py`: driver for the Section 7 computation; runs the scripts in `hook_chain/` in order and asserts
  their output.
- `hook_chain/`: stalk traces on the strata (`dl_recursion*.py`), the multiplicities of Theorem 7.13
  (`pieces_char*.py`), the transition characters (`step_char.py`), the hook values from class polynomials
  (`hooks_table.py`) and the terms of (16) (`hook_chain_steps.py`). Each file's docstring states which statements of
  the paper it implements.
- `run_kl_graded.py`, `monimm/`: Kazhdan-Lusztig polynomials and graded Hecke traces (class polynomials of Geck and
  Pfeiffer), used for the independent values that the checks compare against.

## Licence

Code: MIT (see `LICENSE`). The paper itself is not included in this repository.
