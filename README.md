# Shadow price search (SPS): code and data

Code and data for the paper

> Hoang Nam Nguyen, *Wasserstein gradient flows under a chance constraint with decision-dependent uncertainty: reformulation, uniqueness and a solution method*.

The paper studies chance-constrained stochastic optimization problems with decision-dependent uncertainty, in which the decision is randomized and its probability density is the decision variable. The shadow price search (SPS) solves the discretized problem of each time step by a search over one scalar, the multiplier (shadow price) of the chance constraint.

## Installation

You need Python 3. The results of the paper were computed with Python 3.13 and the package versions in `scripts/versions.txt`.

```
git clone https://github.com/hoangnam-hub/ESAIM-COCV-.git
cd ESAIM-COCV-
pip install -r requirements.txt
cd scripts
```

Run every file from the folder `scripts`, because the programs read and write their data there.

## Quick start

| Command | What it does | Time |
|---|---|---|
| `python print_tables.py` | prints the numbers of all tables from the stored data, without a new computation | seconds |
| `python figure_overview.py` | draws Figure 1 from the stored data | seconds |
| `python figures_paper.py` | draws Figure 2 and Figure S1 from the stored data | seconds |
| `python test_contact_rule.py` | tests the rule for the activation of the constraint, equation (3.9) | about 1 minute |

## Repeating the experiments

These programs compute the results again and overwrite the stored data files. Numbers with the letter S refer to the supplement of the paper. The times were measured on one Linux machine with two processor cores.

| File | Results in the paper | Time |
|---|---|---|
| `experiments_1d.py` | two-cell example; Table 2 (T1, T2); Table 3; Tables S1 and S3; data of Figure S1 | about 15 minutes |
| `experiments_2d_refinement.py` | Table 2 (problem D) | about 3 minutes |
| `experiments_domain.py` | sensitivity to the size of the domain, Sections 4.2 and 4.4 | about 13 minutes |
| `experiments_equilibrium.py` | equilibrium, Section 4.4; data of Figure 1 | about 1 minute |
| `experiments_timing.py` | Table S2 (needs `cvxpy` and `clarabel`) | about 10 minutes |
| `experiments_siting.py` | location problem: Table S4 and data of Figure 2 | about 13 minutes |
| `experiments_proximal.py` | Table S5 (needs `cvxpy` and `clarabel`) | about 15 seconds |

The solution times in Table S2 depend on the computer.

The method is in `sps.py`. The file `references.py` contains the reference solutions, which do not use SPS.

## Data files

| File | Content |
|---|---|
| `joint_refinement.csv`, `joint_refinement_2d.csv` | Table 2, with the bound on the optimality gap and the balance residual |
| `onset_sps.csv`, `onset_sps.npz` | Table 3 and Figure S1 (left) |
| `graded_steps.csv` | Table S1 |
| `efficiency.csv` | Table S2, with the residuals and the difference to the conic solver |
| `alternatives.csv` | Table S3 |
| `siting.csv`, `siting.npz` | Table S4 and Figure 2 |
| `proximal.csv` | Table S5, with the status of the conic solver |
| `closing_sps.csv` | Figure S1 (right) |
| `overview.npz`, `equilibrium.csv` | Figure 1 and the equilibrium results in Section 4.4 |
| `domain_size.csv` | sensitivity to the size of the domain |
| `membrane_sps.npz` | densities of problem T1 at three times (not shown in the paper) |
| `test_contact_rule.txt` | output of `test_contact_rule.py` |

All data are computed by the programs in this repository. No external data are used.

## Names in the code

Some names in the code are different from the words in the paper:

| In the code | In the paper |
|---|---|
| `contact`, `onset` | activation of the constraint |
| `trial` | subproblem |
| `siting`, `units` | location problem, vehicles |
| `closing` | probability level close to one |
| `membrane` | jump of the density |
