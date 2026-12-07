# Code for "A proof of Haiman's conjecture for hook shapes"

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24938996.svg)](https://doi.org/10.5281/zenodo.24938996)

Keith McNulty. Code accompanying the paper *A proof of Haiman's conjecture for hook shapes* (preprint, 2026;
arXiv identifier to be added). Archived on Zenodo: version v1.0.0 = [doi:10.5281/zenodo.24938997](https://doi.org/10.5281/zenodo.24938997)
(all versions: [doi:10.5281/zenodo.24938996](https://doi.org/10.5281/zenodo.24938996)). Every number printed in the paper is asserted by one of the three scripts below, and
each script labels its checks with the numbers of the statements they concern.

## Requirements

Python 3.10 or later with `numpy`, `scipy`, `sympy`, `python-flint` and `numba` (`pip install -r requirements.txt`).
Tested in a fresh virtual environment with Python 3.12.3, numpy 2.5.5, scipy 1.18.1, sympy 1.14.0, python-flint 0.9.0
and numba 0.68.1.

## The three scripts

Run them from this directory. Remark 6.2 of the paper gives the exact range of every check; each script's docstring
lists its checks.

| Command | What it checks |
|---|---|
| `python hooks_graded_examples.py` | Every number printed in the paper except the factors beta_c, varsigma_c(w) of Examples 8.A and 8.B (whose sums it checks). For n <= 5: Part I (Theorems 3.1 and 3.2, Corollary 3.3, Lemmas 4.3, 4.5 and 4.6, Theorem 4.8 for every good rotation, Proposition 5.3, Theorem 5.4, Corollaries 6.3-6.5); the combinatorial lemmas of Section 8 (R <= 5, m <= 10); and Part III, Sections 9-11 (Theorem 9.1, Corollaries 9.2 and 9.8, Lemmas 9.4 and 9.5, Remark 9.10 for every interior vertex with the coefficients stored in `interior_vertex_coefficients.json` and their uniqueness, Proposition 10.1, Lemma 10.2, Theorem 10.3, Corollary 10.4, Propositions 11.1 and 11.2). |
| `python hooks_graded_examples.py --nmax 6` | The same, with n <= 6 where Remark 6.2 says so (Theorems 3.1 and 3.2, Lemmas 4.3 and 4.5, Theorem 4.8, Proposition 5.3, Theorem 5.4, Theorem 10.3, Example 10.A). |
| `python hook_formula_check.py` | Remark 8.13: the decomposition of Theorem 8.4 computed by the recursion in the proof of Proposition 7.7; the factors beta_c and varsigma_c(w) of Examples 8.A and 8.B; the hook formula (17) and Proposition 8.10 for every w with 3 <= n <= 7 and b <= 2, and n <= 6 and b = 3; the 27,433 non-zero terms (n = 7 with b <= 2, n = 6 with b <= 3), each in N[q], symmetric about q^{l(w)/2} and unimodal. `--nmax 6` stops at n = 6. |
| `python hooks_graded_smooth.py` | Propositions 5.5 and 12.1(1) on every T_x for n <= 4; Lemma 3.5 and Corollary 12.3(1), (2) at every smooth w for n <= 5, with Remark 12.4(2); Theorem 12.2 at every smooth w and Remark 12.4(3) at every singular w for n <= 6; the unimodality stated in Example 12.A, from the formula of Theorem 12.2(2), for n <= 10 (`--nmax` and `--scan` change the last two ranges). |

Each script ends with `all checks passed` and exits with status 0; any failed check stops it with an assertion
error naming the statement.

## Running times

Measured on 7 December 2026 on an AWS EC2 c4.4xlarge (Intel Xeon E5-2666 v3 at 2.90 GHz, 16 vCPUs, 29 GB RAM,
Ubuntu 24.04), in a fresh virtual environment built from `requirements.txt`, one script at a time. Times are wall
clock, including the compilation of the Numba kernels; memory is the peak resident set size.

| Command | Time | Peak memory | Average CPU use |
|---|---|---|---|
| `python hooks_graded_examples.py` | 1 min 33 s | 0.5 GB | 1.6 cores |
| `python hooks_graded_examples.py --nmax 6` | 31 min 10 s | 0.4 GB | 1.0 core |
| `python hook_formula_check.py` | 10 min 17 s | 0.8 GB | 4.3 cores |
| `python hooks_graded_smooth.py` | 1 min 3 s | 0.3 GB | 1.2 cores |

None of the runs needs more than 1 GB of memory.

## Layout

- `hooks_graded_examples.py`: checks of Sections 3-11. For Sections 9 and 11 it runs `hook_chain/pieces_char_k.py` to
  compute the multiplicities of Theorem 8.4 that some checks compare against; as Remark 6.2 explains, those
  comparisons are consistency checks, while the checks on the T_x do not use them.
- `interior_vertex_coefficients.json`: the coefficients of Remark 9.10, keyed by vertex v, then a, then the stratum
  `m:c`, each a polynomial `{exponent of q: coefficient}`. The script asserts the identities of the remark exactly with
  these coefficients; `python hooks_graded_examples.py --find-interior` recomputes the file.
- `hook_formula_check.py`: driver for the computation of Remark 8.13; runs the scripts in `hook_chain/` in order and
  asserts their output.
- `hook_chain/`: stalk traces on the strata (`dl_recursion*.py`), the multiplicities of Theorem 8.4
  (`pieces_char*.py`), the transition characters (`step_char.py`), the hook values from class polynomials
  (`hooks_table.py`) and the terms of (17) (`hook_chain_steps.py`). Each file's docstring states which statements of
  the paper it implements.
- `hooks_graded_smooth.py`: checks of Lemma 3.5, Proposition 5.5 and Section 12 (acyclic orientations at smooth w).
- `run_kl_graded.py`, `monimm/`: Kazhdan-Lusztig polynomials and graded Hecke traces (class polynomials of Geck and
  Pfeiffer), used for the independent values that the checks compare against.

## Licence

Code: MIT (see `LICENSE`). The paper itself is not included in this repository.
