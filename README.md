# Home blood-pressure alert rules during VEGF-targeted TKI therapy

Code, results and figures for the simulation study *When should a home blood-pressure monitor raise an alert during VEGF-targeted tyrosine kinase inhibitor therapy? A simulation study of alert rules, false alerts and missing data* (Upadhyay & Tamez).

The study compares seven home-BP alert rules in 20,000 virtual patients per scenario (7-day pre-treatment week + 84 days of therapy), across a base case with five replicates and 29 sensitivity scenarios.

## Key results (base case, mean of 5 replicates)

| Rule | Detected ≤7 d | False alerts / 100 patient-months | PPV of first alert |
|---|---|---|---|
| R1 any reading ≥140 | 97.7% | 123 | 24% |
| R3 3-day mean ≥135 (≥4 readings) | 94.7% | 71 | 43% |
| R4 7-day mean ≥135 (≥12 readings) | 81.7% | 34 | 60% |
| R7 personal baseline + 160 safety net | 86.9% | 60 | 47% |

- At matched false-alert rates (20–100 per 100 patient-months), the 3-day mean detects the most events, including against a CUSUM rule tuned over 84 settings (`tables/table4.tex`, Fig 5).
- Across 400 joint parameter draws, R3 has fewer false alerts than R1 and faster detection than R4 in every draw (Fig 6).

Full results: `results/S1_Table.csv`, `results/extra.json`.

## Reproduce

```bash
pip install -r requirements.txt   # Python 3.13
./run_all.sh                      # about 3 minutes on a laptop
```

## Layout

- `src/sim.py` – data-generating mechanism, alert rules R1–R7, performance measures
- `src/run.py` – all scenarios → `results/results.json`
- `src/extra.py` – operating curves, CUSUM tuning, adherence sweep, probabilistic sensitivity analysis → `results/extra.json`
- `src/figures.py` – Tables 2–4 (`tables/`) and Figs 1–6 (`figures/`, TIFF + PNG)
- `src/s1_table.py` – `results/S1_Table.csv`
- `manuscript/` – LaTeX source

## License

MIT © Arya Upadhyay and Ana Laura Tamez
