"""Threshold-independent comparison, CUSUM tuning, adherence threshold and probabilistic
sensitivity analysis. Writes results/extra.json. Usage: python3 -I src/extra.py <out_dir>"""
import dataclasses as dc, json, sys, os, time
import numpy as np
sys.path.insert(0, os.path.dirname(__file__)); import sim

OUT = sys.argv[1]; B = sim.Params(); t0 = time.time()
K = ("detected_within_7d_pct", "false_alerts_per_100_patient_months", "sensitivity_pct", "ppv_first_alert_pct")
pick = lambda m: {k: m[k] for k in K}
res = {}

# 1. Operating curves: sweep each rule's own threshold on one cohort (n=20,000, seed 1)
g = sim.generate(B); oc = {}
sweeps = {"R1_single": ("r1_threshold", np.arange(138, 172, 2.0)),
          "R2_daily": ("mean_threshold", np.arange(131, 161, 2.0)),
          "R3_3day": ("mean_threshold", np.arange(127, 157, 2.0)),
          "R4_7day": ("mean_threshold", np.arange(123, 151, 2.0)),
          "R5_personal": ("rise_threshold", np.arange(0, 18, 2.0))}
for r, (par, vals) in sweeps.items():
    oc[r] = []
    for v in vals:
        p = dc.replace(B, **{par: float(v)})
        m = sim.evaluate(g, p, [r])[r]; oc[r].append({"param": par, "value": float(v), **pick(m)})
# CUSUM grid
oc["R6_cusum"] = []
for k in (2.5, 5.0, 7.5, 10.0):
    for h in (5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 60.0):
        for fl in (125.0, 130.0, 135.0):
            p = dc.replace(B, cusum_k=k, cusum_h=h, cusum_floor=fl)
            m = sim.evaluate(g, p, ["R6_cusum"])["R6_cusum"]
            oc["R6_cusum"].append({"param": "k,h,floor", "value": [k, h, fl], **pick(m)})
res["operating_curves"] = oc
print("curves", round(time.time() - t0), flush=True)

# 2. Adherence needed for R3 to detect >=90% of events within 7 days
res["adherence_sweep"] = []
for a in np.round(np.arange(0.30, 0.96, 0.05), 2):
    r = sim.simulate(dc.replace(B, adherence=float(a)), ["R1_single", "R3_3day", "R4_7day", "R7_combined"])
    res["adherence_sweep"].append({"adherence": float(a), "readings_per_day": r["truth"]["mean_readings_per_day"],
                                   **{rr: pick(m) for rr, m in r["rules"].items()}})
print("adherence", round(time.time() - t0), flush=True)

# 3. Probabilistic sensitivity analysis: all uncertain inputs varied jointly
rng = np.random.default_rng(2026); draws = []
R4 = ["R1_single", "R3_3day", "R4_7day", "R7_combined"]
for i in range(400):
    x = {"rise_mean": rng.uniform(6, 20), "onset_median_days": float(np.exp(rng.uniform(np.log(0.5), np.log(21)))),
         "base_mean": rng.uniform(112, 124), "day_sd": rng.uniform(4, 8), "device_bias_sd": rng.uniform(0, 5),
         "adherence": rng.uniform(0.45, 0.95), "adherence_halflife_weeks": float(np.exp(rng.uniform(np.log(6), np.log(52)))),
         "outage_start_prob": rng.uniform(0, 0.05), "hold_prob": rng.uniform(0, 0.5), "treat_prob": rng.uniform(0, 1)}
    r = sim.simulate(dc.replace(B, n=5000, seed=10000 + i, **x), R4)
    draws.append({"inputs": x, "event_pct": r["truth"]["event_pct"], **{rr: pick(m) for rr, m in r["rules"].items()}})
res["psa"] = draws
print("psa", round(time.time() - t0), flush=True)
json.dump(res, open(f"{OUT}/extra.json", "w"), indent=1)
