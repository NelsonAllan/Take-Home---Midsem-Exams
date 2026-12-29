# Advanced Computation and Programming Using Python — Take-Home Assignment

**Student:** Nelson Allandiguim Mbayadoum (ID 2627500171)
**Programme:** MSc Computer Science, Ghana Communication Technology University (GCTU)
**Course:** CSSD 601 — Advanced Computation and Programming Using Python

This repository contains the complete solutions to the ten take-home questions, implemented in
Python 3.12 in a single Jupyter notebook with executed outputs, plus the supporting modules, data
and a PDF report.

| Question | Topic |
|---|---|
| 1 | Computational complexity and algorithm optimisation (matrix multiplication) |
| 2 | Numerical linear algebra and computational stability (Gaussian elimination) |
| 3 | Numerical methods for nonlinear equations (bisection, Newton–Raphson, secant) |
| 4 | Computational optimisation and resource allocation (LP and MILP) |
| 5 | Monte Carlo simulation and stochastic computing (M/M/c queue) |
| 6 | Graph algorithms and route optimisation (Dijkstra, Bellman–Ford) |
| 7 | Parallel programming and high-performance computing (prime search) |
| 8 | Large-scale data processing and memory optimisation (1M transactions) |
| 9 | Machine learning for network intrusion detection (UNSW-NB15) |
| 10 | Computational modelling with differential equations (Euler, RK4) |

## Contents

| File | Description |
|---|---|
| `TakeHomeSolutions.ipynb` | The complete notebook (all 10 questions, executed outputs) |
| `TakeHomeSolutions.pdf` | PDF report (the rendered notebook) |
| `requirements.txt` | Exact package versions used |
| `q7_primes.py`, `q8_processing.py` | Modules imported by Questions 7 and 8 |
| `data/transactions_1M.csv.gz` | Synthetic transaction dataset for Question 8 (fixed seed) |
| `data/unsw_nb15/` | UNSW-NB15 training and testing sets for Question 9 |
| `2627500171_TakeHome_Mbayadoum_Allandiguim_Nelson.zip` | The submitted package (all of the above) |

## Reproducing the results (Windows)

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 TakeHomeSolutions.ipynb
```

A full run takes about 15–30 minutes on a 4-core laptop. Timings depend on the machine; all other
results are deterministic (fixed random seeds).

## Data and acknowledgements

- **UNSW-NB15:** Moustafa, N. and Slay, J. (2015) "UNSW-NB15: a comprehensive data set for network
  intrusion detection systems (UNSW-NB15 network data set)", *MilCIS 2015*, IEEE. Official page:
  <https://research.unsw.edu.au/projects/unsw-nb15-dataset>. Provenance and verification are
  documented in Question 9 of the notebook.
- **Question 8 data** is synthetic; no real customer data is used.
- **AI assistance** is declared at the start of the notebook and in its References and
  Acknowledgements section.
