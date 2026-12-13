"""Run every scenario; write results/results.json. Usage: python3 -I src/run.py <out_dir>"""
import dataclasses as dc, json, math, sys, time, platform
import numpy as np
sys.path.insert(0, __import__("os").path.dirname(__file__))
import sim

OUT = sys.argv[1]
B = sim.Params()
SCEN = [("base", {})]
add = lambda name, **kw: SCEN.append((name, kw))
for v in (6.0, 15.0, 20.0): add(f"rise_mean={v}", rise_mean=v)
for v in (7.0, 21.0): add(f"onset_median_days={v}", onset_median_days=v)
for v in (0.95, 0.65, 0.45): add(f"adherence={v}", adherence=v)
for v in (math.inf, 6.0): add(f"adherence_halflife_weeks={v}", adherence_halflife_weeks=v)
for v in (0.0, 0.05): add(f"outage_start_prob={v}", outage_start_prob=v)
add("protocol=morning_only", sessions_per_day=1)
add("protocol=single_reading", sessions_per_day=1, reads_per_session=1)
for v in (4.0, 8.0): add(f"day_sd={v}", day_sd=v)
for v in (0.0, 5.0): add(f"device_bias_sd={v}", device_bias_sd=v)
for v in (112.0, 124.0): add(f"base_mean={v}", base_mean=v)
add("no_pretreatment_baseline", pretreatment_baseline=False)
for v in (150.0, 160.0): add(f"r1_threshold={v}", r1_threshold=v)
add("schedule=4on2off_rise15", schedule="4on2off", rise_mean=15.0)
add("hold_prob=0.3", hold_prob=0.3)
for v in (0.5, 1.0): add(f"treat_prob={v}", treat_prob=v)
add("no_abstention", min_reads_3d=1, min_reads_7d=1)
add("strict_abstention", min_reads_3d=6, min_reads_7d=20)
# combined stressors
add("realistic_poor", adherence=0.65, adherence_halflife_weeks=6.0, outage_start_prob=0.05, sessions_per_day=1)
add("slow_onset_poor_adherence", onset_median_days=21.0, adherence=0.65, adherence_halflife_weeks=6.0)
# replicate seeds of the base case (Monte Carlo stability)
for sd in (2, 3, 4, 5): add(f"base_seed={sd}", seed=sd)

res = {"params_base": dc.asdict(B), "rule_labels": sim.RULE_LABEL, "scenarios": {}}
t0 = time.time()
for name, kw in SCEN:
    p = dc.replace(B, **kw)
    r = sim.simulate(p)
    r["overrides"] = {k: (str(v) if isinstance(v, float) and not math.isfinite(v) else v) for k, v in kw.items()}
    res["scenarios"][name] = r
    print(f"{name:32s} events {r['truth']['event_pct']:.1f}%  {time.time()-t0:.0f}s", flush=True)
res["env"] = {"python": platform.python_version(), "numpy": np.__version__}
json.dump(res, open(f"{OUT}/results.json", "w"), indent=1, default=lambda o: None if isinstance(o, float) and not math.isfinite(o) else str(o))
