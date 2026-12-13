# Home blood-pressure alert rules during VEGF-targeted TKI therapy

Code, results and figures for the simulation study *When should a home blood-pressure monitor raise an alert during VEGF-targeted tyrosine kinase inhibitor therapy? A simulation study of alert rules, false alerts and missing data* (Upadhyay & Tamez).

The study compares seven home-BP alert rules in 20,000 virtual patients per scenario (7-day pre-treatment week + 84 days of therapy), across a base case with five replicates and 27 sensitivity scenarios.

## Key results (base case, mean of 5 replicates)

| Rule | Detected ≤7 d | False alerts / 100 patient-months | PPV of first alert |
|---|---|---|---|
| R1 any reading ≥140 | 97.7% | 121 | 31% |
| R3 3-day mean ≥135 (≥4 readings) | 94.4% | 71 | 45% |
| R4 7-day mean ≥135 (≥12 readings) | 81.4% | 35 | 61% |
| R7 personal baseline + 160 safety net | 86.7% | 61 | 47% |

Full results: `results/S1_Table.csv`.

## Reproduce

```bash
pip install -r requirements.txt   # Python 3.13
./run_all.sh                      # about 1 minute on a laptop
```

## Layout

- `src/sim.py` – data-generating mechanism, alert rules R1–R7, performance measures
- `src/run.py` – all scenarios → `results/results.json`
- `src/figures.py` – Tables 2–3 (`tables/`) and Figs 1–4 (`figures/`, TIFF + PNG)
- `src/s1_table.py` – `results/S1_Table.csv`
- `manuscript/` – LaTeX source

## License

MIT © Arya Upadhyay and Ana Laura Tamez
