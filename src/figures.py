"""Tables and figures from results/results.json. Usage: python3 -I src/figures.py <root>"""
import json, sys, os, dataclasses as dc
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__)); import sim
ROOT = sys.argv[1]; R = json.load(open(f"{ROOT}/results/results.json")); S = R["scenarios"]
os.makedirs(f"{ROOT}/figures", exist_ok=True); os.makedirs(f"{ROOT}/tables", exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
RULES = sim.RULES; LAB = sim.RULE_LABEL
SHORT = {"R1_single": "R1 single", "R2_daily": "R2 daily", "R3_3day": "R3 3-day", "R4_7day": "R4 7-day",
         "R5_personal": "R5 personal", "R6_cusum": "R6 CUSUM", "R7_combined": "R7 combined"}
COL = dict(zip(RULES, ["#888888", "#bbbbbb", "#1f77b4", "#2ca02c", "#d62728", "#9467bd", "#ff7f0e"]))
seeds = ["base"] + [f"base_seed={s}" for s in (2, 3, 4, 5)]
M = ["sensitivity_pct", "delay_median", "detected_within_7d_pct", "severe_sensitivity_pct",
     "false_alerts_per_100_patient_months", "patients_with_any_false_alert_pct", "ppv_first_alert_pct",
     "insufficient_patient_days_pct", "onset_during_insufficient_pct"]
def agg(r, m):
    v = np.array([S[s]["rules"][r][m] for s in seeds], float)
    return v.mean(), v.std(ddof=1) / np.sqrt(len(v))
def save(fig, name):
    fig.savefig(f"{ROOT}/figures/{name}.png", dpi=300)
    fig.savefig(f"{ROOT}/figures/{name}.tiff", dpi=300, pil_kwargs={"compression": "tiff_lzw"})
    from PIL import Image
    Image.open(f"{ROOT}/figures/{name}.tiff").convert("RGB").save(f"{ROOT}/figures/{name}.tiff", compression="tiff_lzw", dpi=(300, 300)); plt.close(fig)

# ---- Table 2: base case, mean over 5 replicates (MCSE) -------------------------
summ = {r: {m: agg(r, m) for m in M} for r in RULES}
tr = {k: np.mean([S[s]["truth"][k] for s in seeds]) for k in ("event_pct", "severe_pct", "mean_readings_per_day", "baseline_ok_pct", "onset_within_7d_pct")}
fmt = lambda x, d=1: f"{x[0]:.{d}f} ({x[1]:.{d}f})"
rows = []
for r in RULES:
    s = summ[r]
    rows.append(f"{SHORT[r]} & {fmt(s['detected_within_7d_pct'])} & {s['delay_median'][0]:.0f} & {fmt(s['severe_sensitivity_pct'])} & "
                f"{fmt(s['false_alerts_per_100_patient_months'])} & {fmt(s['patients_with_any_false_alert_pct'])} & "
                f"{fmt(s['ppv_first_alert_pct'])} & {fmt(s['insufficient_patient_days_pct'])} \\\\")
open(f"{ROOT}/tables/table2.tex", "w").write("\n".join(rows) + "\n")
json.dump({"truth": tr, "rules": summ}, open(f"{ROOT}/results/base_summary.json", "w"), indent=1)

# ---- Table 3: scenario grid (detected within 7 d / false alerts) ---------------
SC = [("base", "Base case"), ("rise_mean=6.0", "Mean rise 6 mmHg"), ("rise_mean=20.0", "Mean rise 20 mmHg"),
      ("onset_median_days=21.0", "Slow onset (median 21 d)"), ("adherence=0.45", "Adherence 45\\%"),
      ("adherence_halflife_weeks=6.0", "Adherence half-life 6 wk"), ("outage_start_prob=0.05", "Sync outages 5\\%/day"),
      ("protocol=morning_only", "Morning duplicate only"), ("protocol=single_reading", "One reading per day"),
      ("day_sd=8.0", "Day-to-day SD 8 mmHg"), ("device_bias_sd=5.0", "Device bias SD 5 mmHg"),
      ("no_pretreatment_baseline", "No pre-treatment week"), ("no_abstention", "No minimum-data rule"),
      ("schedule=4on2off_rise15", "Sunitinib 4/2 schedule, rise 15"), ("hold_prob=0.3", "Dose interruption 30\\%"),
      ("treat_prob=1.0", "Treatment after every alert"),
      ("realistic_poor", "Combined poor engagement")]
rows = []
for k, lab in SC:
    cells = []
    for r in RULES:
        m = S[k]["rules"][r]
        cells.append(f"{m['detected_within_7d_pct']:.0f} / {m['false_alerts_per_100_patient_months']:.0f}")
    rows.append(lab + " & " + " & ".join(cells) + " \\\\")
open(f"{ROOT}/tables/table3.tex", "w").write("\n".join(rows) + "\n")

# ---- Fig 1: example virtual patients -------------------------------------------
p = dc.replace(sim.Params(), n=1, seed=0)
fig, axs = plt.subplots(1, 3, figsize=(7.5, 2.4), sharey=True)
rng_seeds = [11, 23, 7]
titles = ["A  Early TKI-associated rise", "B  Slow rise", "C  No event; noisy readings"]
over = [dict(rise_mean=20, onset_median_days=1.0, onset_log_sd=0.01, base_mean=124, base_sd=0.01),
        dict(rise_mean=16, onset_median_days=20.0, onset_log_sd=0.01, base_mean=122, base_sd=0.01),
        dict(rise_mean=3, rise_sd=0.01, base_mean=128, base_sd=0.01, day_sd=7)]
for ax, sd, ttl, ov in zip(axs, rng_seeds, titles, over):
    q = dc.replace(p, seed=sd, **ov); tr_ = sim.trace(q)
    t = tr_["t"]
    ax.axvspan(t[0] - .5, -.5, color="#eeeeee", lw=0)
    for d in range(len(t)):
        v = tr_["reads"][d]
        ax.plot([t[d]] * len(v), v, ".", ms=1.6, color="#9ecae1")
    ax.plot(t, tr_["true"], color="k", lw=1.2, label="True home SBP")
    ax.plot(t, tr_["m3"], color=COL["R3_3day"], lw=.9, label="3-day mean")
    ax.axhline(135, color="#d62728", lw=.6, ls="--"); ax.axhline(140, color="#888", lw=.6, ls=":")
    for r, y in (("R1_single", 178), ("R3_3day", 172), ("R5_personal", 166)):
        a = np.where(tr_["alerts"][r])[0]
        if len(a): ax.plot(t[a[0]], y, "v", color=COL[r], ms=4)
    if tr_["onset"] >= 0: ax.axvline(tr_["onset"], color="k", lw=.5, ls="-.")
    ax.set_title(ttl, loc="left", fontsize=8); ax.set_xlabel("Day of therapy"); ax.set_ylim(100, 182)
axs[0].set_ylabel("Home SBP (mmHg)")
from matplotlib.lines import Line2D
h = [Line2D([], [], color="k", lw=1.2), Line2D([], [], color=COL["R3_3day"], lw=.9), Line2D([], [], ls="", marker=".", color="#9ecae1"),
     Line2D([], [], ls="", marker="v", color=COL["R1_single"]), Line2D([], [], ls="", marker="v", color=COL["R3_3day"]), Line2D([], [], ls="", marker="v", color=COL["R5_personal"])]
fig.legend(h, ["True SBP", "3-day mean", "Readings", "First R1 alert", "First R3 alert", "First R5 alert"], ncol=6, loc="lower center", frameon=False, fontsize=7)
fig.tight_layout(rect=(0, .1, 1, 1)); save(fig, "Fig1")

# ---- Fig 2: base-case trade-off -------------------------------------------------
fig, ax = plt.subplots(figsize=(4.5, 3.4))
for r in RULES:
    x, xe = summ[r]["false_alerts_per_100_patient_months"]; y, ye = summ[r]["detected_within_7d_pct"]
    ax.errorbar(x, y, xerr=1.96 * xe, yerr=1.96 * ye, fmt="o", color=COL[r], ms=5, mec="k", mew=.4)
    off = {"R1_single": (-8, -11), "R2_daily": (6, 2), "R5_personal": (6, -9), "R7_combined": (6, 3)}.get(r, (6, 3))
    ax.annotate(SHORT[r], (x, y), xytext=off, textcoords="offset points", fontsize=7, ha="right" if off[0] < 0 else "left")
ax.set_xlabel("False alerts per 100 patient-months"); ax.set_ylabel("Events detected within 7 days of onset (%)")
ax.set_xlim(0, 145); fig.tight_layout(); save(fig, "Fig2")

# ---- Fig 3: adherence ---------------------------------------------------------
E = json.load(open(f"{ROOT}/results/extra.json"))
fig, axs = plt.subplots(1, 2, figsize=(7.5, 2.9))
sw = E["adherence_sweep"]; xa = [x["adherence"] for x in sw]
for r in ["R1_single", "R3_3day", "R4_7day", "R7_combined"]:
    axs[0].plot(xa, [x[r]["detected_within_7d_pct"] for x in sw], "-o", ms=2.5, color=COL[r], label=SHORT[r])
axs[0].axhline(90, color="#888", lw=.6, ls=":")
adh = [("adherence=0.45", .45), ("adherence=0.65", .65), ("base", .85), ("adherence=0.95", .95)]
for r in ["R1_single", "R3_3day", "R4_7day", "R7_combined"]:   # R5 coincides with R7 here
    axs[1].plot([a for _, a in adh], [S[k]["rules"][r]["onset_during_insufficient_pct"] for k, _ in adh], "-o", ms=3, color=COL[r], label=SHORT[r])
axs[0].set_ylabel("Events detected within 7 days (%)"); axs[1].set_ylabel("Onset on a data-insufficient day (%)")
for ax, t_ in zip(axs, "AB"):
    ax.set_xlabel("Mean session adherence at start of therapy"); ax.set_title(t_, loc="left", fontweight="bold")
axs[0].legend(frameon=False, fontsize=7); axs[1].legend(frameon=False, fontsize=7); fig.tight_layout(); save(fig, "Fig3")

# ---- Fig 4: sensitivity-analysis heatmap (7-day detection) --------------------
labs = [l.replace("\\%", "%") for _, l in SC]
Z = np.array([[S[k]["rules"][r]["detected_within_7d_pct"] for r in RULES] for k, _ in SC])
F = np.array([[S[k]["rules"][r]["false_alerts_per_100_patient_months"] for r in RULES] for k, _ in SC])
fig, axs = plt.subplots(1, 2, figsize=(7.5, 4.2), sharey=True)
for ax, A, cm, ttl in ((axs[0], Z, "Blues", "A  Detected within 7 days (%)"), (axs[1], F, "Reds", "B  False alerts per 100 patient-months")):
    im = ax.imshow(A, cmap=cm, aspect="auto")
    for i in range(A.shape[0]):
        for j in range(A.shape[1]):
            ax.text(j, i, f"{A[i, j]:.0f}", ha="center", va="center", fontsize=6.3,
                    color="w" if A[i, j] > (0.6 * np.nanmax(A)) else "k")
    ax.set_xticks(range(len(RULES))); ax.set_xticklabels([SHORT[r].split()[0] for r in RULES])
    ax.set_title(ttl, loc="left", fontsize=8)
axs[0].set_yticks(range(len(labs))); axs[0].set_yticklabels(labs, fontsize=7)
fig.tight_layout(); save(fig, "Fig4")
# ---- Fig 5 and Table 4: operating curves (threshold-independent comparison) -----
oc = E["operating_curves"]
def frontier(L):
    L = sorted(L, key=lambda x: x["false_alerts_per_100_patient_months"]); out = []; best = -1
    for x in L:
        if x["detected_within_7d_pct"] > best: best = x["detected_within_7d_pct"]; out.append(x)
    return out
fig, ax = plt.subplots(figsize=(5.2, 3.7))
for r in ["R1_single", "R2_daily", "R3_3day", "R4_7day", "R5_personal", "R6_cusum"]:
    L = frontier(oc[r]) if r == "R6_cusum" else sorted(oc[r], key=lambda x: x["false_alerts_per_100_patient_months"])
    ax.plot([x["false_alerts_per_100_patient_months"] for x in L], [x["detected_within_7d_pct"] for x in L], "-", lw=1.3 if r == "R3_3day" else .9,
            color=COL[r], label=SHORT[r] + (" (best of 84 settings)" if r == "R6_cusum" else ""))
    b = summ[r] if r in summ else None
    if b: ax.plot(b["false_alerts_per_100_patient_months"][0], b["detected_within_7d_pct"][0], "o", color=COL[r], mec="k", mew=.4, ms=4)
ax.set_xlim(0, 150); ax.set_ylim(40, 100)
ax.set_xlabel("False alerts per 100 patient-months"); ax.set_ylabel("Events detected within 7 days of onset (%)")
ax.legend(frameon=False, fontsize=7, loc="lower right"); fig.tight_layout(); save(fig, "Fig5")
def at(L, fa):
    L = frontier(L); x = [a["false_alerts_per_100_patient_months"] for a in L]; y = [a["detected_within_7d_pct"] for a in L]
    return float(np.interp(fa, x, y)) if x[0] <= fa <= x[-1] else None
rows = []
for fa in (20, 35, 50, 70, 100):
    cells = [at(oc[r], fa) for r in ["R1_single", "R2_daily", "R3_3day", "R4_7day", "R5_personal", "R6_cusum"]]
    rows.append(f"{fa} & " + " & ".join("--" if c is None else f"{c:.1f}" for c in cells) + " \\\\")
open(f"{ROOT}/tables/table4.tex", "w").write("\n".join(rows) + "\n")

# ---- Fig 6: probabilistic sensitivity analysis -----------------------------------
P = E["psa"]
g_ = lambda r, m: np.array([d[r][m] for d in P])
d7, fa = "detected_within_7d_pct", "false_alerts_per_100_patient_months"
fig, axs = plt.subplots(1, 2, figsize=(7.5, 3.0))
axs[0].scatter(g_("R3_3day", fa) / g_("R1_single", fa), g_("R3_3day", d7) - g_("R1_single", d7), s=5, color=COL["R1_single"], label="R3 vs R1")
axs[0].scatter(g_("R3_3day", fa) / g_("R4_7day", fa), g_("R3_3day", d7) - g_("R4_7day", d7), s=5, color=COL["R4_7day"], label="R3 vs R4")
axs[0].axhline(0, color="k", lw=.5); axs[0].axvline(1, color="k", lw=.5)
axs[0].set_xscale("log"); axs[0].set_xlabel("Ratio of false-alert rates (R3 / comparator)")
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
axs[0].xaxis.set_major_locator(FixedLocator([0.5, 1, 2, 3, 4])); axs[0].xaxis.set_major_formatter(FixedFormatter(["0.5", "1", "2", "3", "4"]))
axs[0].xaxis.set_minor_locator(NullLocator())
axs[0].set_ylabel("Difference in 7-day detection\n(R3 minus comparator, points)"); axs[0].legend(frameon=False, fontsize=7)
keys = list(P[0]["inputs"]); X = np.array([[d["inputs"][k] for k in keys] for d in P])
rk = lambda v: np.argsort(np.argsort(v))
names = {"rise_mean": "Mean BP rise", "onset_median_days": "Onset time constant", "base_mean": "Baseline BP",
         "day_sd": "Day-to-day variability", "device_bias_sd": "Device bias", "adherence": "Adherence",
         "adherence_halflife_weeks": "Adherence half-life", "outage_start_prob": "Transmission outages",
         "hold_prob": "Dose interruptions", "treat_prob": "Treatment after alerts"}
c7 = [np.corrcoef(rk(X[:, i]), rk(g_("R3_3day", d7)))[0, 1] for i in range(len(keys))]
cf = [np.corrcoef(rk(X[:, i]), rk(g_("R3_3day", fa)))[0, 1] for i in range(len(keys))]
o = np.argsort(np.abs(c7))
y = np.arange(len(keys))
axs[1].barh(y + .2, np.array(c7)[o], .4, color=COL["R3_3day"], label="7-day detection")
axs[1].barh(y - .2, np.array(cf)[o], .4, color="#d62728", label="False-alert rate")
axs[1].set_yticks(y); axs[1].set_yticklabels([names[keys[i]] for i in o], fontsize=7); axs[1].axvline(0, color="k", lw=.5)
axs[1].set_xlabel("Rank correlation with R3 outcome"); axs[1].legend(frameon=False, fontsize=7, loc="lower right")
for ax, t_ in zip(axs, "AB"): ax.set_title(t_, loc="left", fontweight="bold")
fig.tight_layout(); save(fig, "Fig6")
psa = {"r3_7d_pct": np.percentile(g_("R3_3day", d7), [5, 50, 95]).tolist(),
       "r3_minus_r1_7d": np.percentile(g_("R3_3day", d7) - g_("R1_single", d7), [5, 50, 95]).tolist(),
       "r3_over_r1_fa": np.percentile(g_("R3_3day", fa) / g_("R1_single", fa), [5, 50, 95]).tolist(),
       "r3_minus_r4_7d": np.percentile(g_("R3_3day", d7) - g_("R4_7day", d7), [5, 50, 95]).tolist(),
       "r3_over_r4_fa": np.percentile(g_("R3_3day", fa) / g_("R4_7day", fa), [5, 50, 95]).tolist(),
       "frac_r3_fa_below_r1": float((g_("R3_3day", fa) < g_("R1_single", fa)).mean()),
       "frac_r3_7d_above_r4": float((g_("R3_3day", d7) > g_("R4_7day", d7)).mean()),
       "frac_r3_7d_ge90": float((g_("R3_3day", d7) >= 90).mean()),
       "event_pct": np.percentile([d["event_pct"] for d in P], [5, 50, 95]).tolist(),
       "rankcorr_7d": dict(zip(keys, map(float, c7))), "rankcorr_fa": dict(zip(keys, map(float, cf)))}
json.dump(psa, open(f"{ROOT}/results/psa_summary.json", "w"), indent=1)
print("done")
