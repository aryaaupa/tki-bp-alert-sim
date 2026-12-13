"""Simulation of home blood-pressure (BP) alert rules during VEGF-targeted TKI therapy.

Design follows ADEMP (Morris, White & Crowther, Stat Med 2019).
All randomness is seeded; every run is reproducible.
"""
from __future__ import annotations
import dataclasses as dc
import numpy as np

BASE_DAYS = 7          # pre-treatment home-BP week (ESH protocol: 7 days, morning and evening duplicates)
TREAT_DAYS = 84        # 12 weeks of therapy
SESSIONS = 2           # morning, evening
READS = 2              # duplicate readings per session


@dc.dataclass(frozen=True)
class Params:
    n: int = 20000
    # patient baseline and TKI response (literature-anchored where noted in the manuscript)
    base_mean: float = 118.0      # true home SBP before therapy, before truncation at 135 (calibrated; swept)
    base_sd: float = 10.0
    rise_mean: float = 10.8       # mean SBP rise on sorafenib, Maitland 2009 (ambulatory, days 6-10)
    rise_sd: float = 8.2          # derived from Maitland 2009: 95% CI 8.6-13.0, n=54
    onset_median_days: float = 0.7  # time constant: +8.2 of +10.8 mmHg reached within 24 h (Maitland 2009)
    onset_log_sd: float = 1.0
    # measurement
    day_sd: float = 6.0           # day-to-day biological variation
    read_sd: float = 5.0          # within-session reading noise; total single-reading SD ~7.8 (Ohasama ~8)
    device_bias_sd: float = 2.5   # validated devices: mean error within +/-5 mmHg (AAMI/ESH/ISO)
    # protocol and adherence
    sessions_per_day: int = 2     # 2 = morning+evening; 1 = morning only
    reads_per_session: int = 2
    adherence: float = 0.85       # mean probability a scheduled session is completed (swept)
    adherence_conc: float = 10.0  # Beta concentration of patient-level adherence
    adherence_halflife_weeks: float = 16.0  # decay of adherence over therapy (inf = none)
    outage_start_prob: float = 0.02  # per-day probability a 5-day sync outage starts
    outage_days: int = 5
    pretreatment_baseline: bool = True
    # rule thresholds
    single_threshold: float = 140.0
    mean_threshold: float = 135.0     # home equivalent of office 140 (ESH 2021; ACC/AHA 2017)
    rise_threshold: float = 10.0
    min_reads_3d: int = 4
    min_reads_7d: int = 12
    safety_net: float = 160.0     # single reading that always alerts in the combined rule (office grade 3)
    seed: int = 1


RULES = ["R1_single", "R2_daily", "R3_3day", "R4_7day", "R5_personal", "R6_cusum", "R7_combined"]
RULE_LABEL = {
    "R1_single": "Any single reading >=140",
    "R2_daily": "Daily mean >=135",
    "R3_3day": "3-day mean >=135 (>=4 readings)",
    "R4_7day": "7-day mean >=135 (>=12 readings)",
    "R5_personal": "3-day mean >=135 and >=10 above own baseline",
    "R6_cusum": "CUSUM above own baseline",
    "R7_combined": "R5 or any single reading >=160",
}


def simulate(p: Params, _trace: bool = False) -> dict:
    rng = np.random.default_rng(p.seed)
    n, D = p.n, BASE_DAYS + TREAT_DAYS
    t = np.arange(D) - BASE_DAYS                      # day index; therapy starts at t=0

    # ---- truth -----------------------------------------------------------------
    # cohort: BP controlled before therapy (true home SBP < 135), as recommended before VEGF inhibitor
    # initiation (Maitland 2010; ESC 2022); drawn by rejection from N(base_mean, base_sd)
    base = rng.normal(p.base_mean, p.base_sd, n)
    bad = base >= p.mean_threshold
    while bad.any():
        base[bad] = rng.normal(p.base_mean, p.base_sd, bad.sum()); bad = base >= p.mean_threshold
    rise = rng.normal(p.rise_mean, p.rise_sd, n)
    tau = p.onset_median_days * np.exp(rng.normal(0, p.onset_log_sd, n))
    frac = np.where(t[None, :] >= 0, 1 - np.exp(-(np.maximum(t, 0)[None, :] + 1) / tau[:, None]), 0.0)  # end of day t
    true_sbp = base[:, None] + rise[:, None] * frac                                    # n x D (underlying)

    def onset_of(level):
        hit = (true_sbp >= level) & (t[None, :] >= 0)
        has = hit.any(1)
        first = np.where(has, hit.argmax(1) - BASE_DAYS, -1)
        return has, first
    ev1, on1 = onset_of(p.mean_threshold)     # actionable TKI-associated hypertension
    ev2, on2 = onset_of(145.0)                # severe (home ~145 corresponds to office 160; ACC/AHA 2017)

    # ---- measurement -----------------------------------------------------------
    S, R = p.sessions_per_day, p.reads_per_session
    dev = rng.normal(0, p.device_bias_sd, n)
    day_noise = rng.normal(0, p.day_sd, (n, D))
    reads = (true_sbp[:, :, None, None] + dev[:, None, None, None] + day_noise[:, :, None, None]
             + rng.normal(0, p.read_sd, (n, D, S, R)))
    # adherence: patient-level Beta, decaying over therapy
    a_i = rng.beta(p.adherence * p.adherence_conc, (1 - p.adherence) * p.adherence_conc, n)
    decay = np.where(t >= 0, 0.5 ** (np.maximum(t, 0) / (7 * p.adherence_halflife_weeks)), 1.0) \
        if np.isfinite(p.adherence_halflife_weeks) else np.ones(D)
    done = rng.random((n, D, S)) < (a_i[:, None] * decay[None, :])[:, :, None]
    # sync outages: whole days lost
    out = np.zeros((n, D), bool)
    starts = rng.random((n, D)) < p.outage_start_prob
    for k in range(p.outage_days):
        out[:, k:] |= starts[:, : D - k]
    done &= ~out[:, :, None]
    valid = np.repeat(done[:, :, :, None], R, axis=3)
    if not p.pretreatment_baseline:
        valid[:, :BASE_DAYS] = False
    cnt = valid.sum((2, 3)).astype(float)                    # readings per day
    sm = np.where(valid, reads, 0).sum((2, 3))               # sum per day
    mx = np.where(valid, reads, -np.inf).max((2, 3))         # max reading per day

    # baseline estimate: pre-treatment week (>=6 readings), else first 3 treatment days (contaminated)
    if p.pretreatment_baseline:
        bc, bs = cnt[:, :BASE_DAYS].sum(1), sm[:, :BASE_DAYS].sum(1)
        b_ok = bc >= 6
    else:
        bc, bs = cnt[:, BASE_DAYS:BASE_DAYS + 3].sum(1), sm[:, BASE_DAYS:BASE_DAYS + 3].sum(1)
        b_ok = bc >= 4
    b_hat = np.where(bc > 0, bs / np.maximum(bc, 1), np.nan)

    def window(k):
        c = np.cumsum(cnt, 1); s = np.cumsum(sm, 1)
        cz = np.concatenate([np.zeros((n, k)), c[:, :-k]], 1); sz = np.concatenate([np.zeros((n, k)), s[:, :-k]], 1)
        return c - cz, s - sz

    c3, s3 = window(3); c7, s7 = window(7)
    m1 = np.where(cnt > 0, sm / np.maximum(cnt, 1), np.nan)
    m3 = np.where(c3 > 0, s3 / np.maximum(c3, 1), np.nan)
    m7 = np.where(c7 > 0, s7 / np.maximum(c7, 1), np.nan)

    alerts, insuff = {}, {}
    alerts["R1_single"] = mx >= p.single_threshold
    insuff["R1_single"] = cnt == 0
    alerts["R2_daily"] = m1 >= p.mean_threshold
    insuff["R2_daily"] = cnt == 0
    k3, k7 = p.min_reads_3d, p.min_reads_7d
    alerts["R3_3day"] = (c3 >= k3) & (m3 >= p.mean_threshold)
    insuff["R3_3day"] = c3 < k3
    alerts["R4_7day"] = (c7 >= k7) & (m7 >= p.mean_threshold)
    insuff["R4_7day"] = c7 < k7
    alerts["R5_personal"] = (c3 >= k3) & b_ok[:, None] & (m3 >= p.mean_threshold) & (m3 - b_hat[:, None] >= p.rise_threshold)
    insuff["R5_personal"] = (c3 < k3) | ~b_ok[:, None]
    # CUSUM on daily means relative to own baseline: k = 5 mmHg (half a 10-mmHg shift), h = 20 mmHg,
    # with a 130-mmHg floor on the 3-day mean so that rises within the normal range do not alert.
    cus = np.zeros((n, D)); S_ = np.zeros(n)
    for d in range(D):
        inc = np.where(np.isfinite(m1[:, d]) & b_ok, m1[:, d] - b_hat - 5.0, 0.0)
        S_ = np.where(t[d] >= 0, np.maximum(0.0, S_ + np.nan_to_num(inc)), 0.0)
        cus[:, d] = S_
    alerts["R6_cusum"] = b_ok[:, None] & (cus >= 20.0) & (m3 >= 130.0) & (c3 >= 1)
    insuff["R6_cusum"] = ~b_ok[:, None] | (cnt == 0)
    alerts["R7_combined"] = alerts["R5_personal"] | (mx >= p.safety_net)
    insuff["R7_combined"] = insuff["R5_personal"]

    if _trace:
        T0 = BASE_DAYS
        rd = [reads[0, d][valid[0, d]].ravel() for d in range(D)]
        return {"t": t, "true": true_sbp[0], "reads": rd, "m3": m3[0], "onset": int(on1[0]),
                "alerts": {r: np.concatenate([np.zeros(T0, bool), alerts[r][0, T0:]]) for r in RULES}}
    # ---- score each rule (therapy days only) ------------------------------------------------
    T0 = BASE_DAYS
    out_rules = {}
    for r in RULES:
        A = alerts[r][:, T0:]; I = insuff[r][:, T0:]
        out_rules[r] = score(A, I, ev1, on1, ev2, on2)
    truth = {"n": n, "event_pct": 100 * ev1.mean(), "severe_pct": 100 * ev2.mean(),
             "onset_median_day": float(np.median(on1[ev1])) if ev1.any() else None,
             "onset_within_7d_pct": 100 * float((on1[ev1] <= 6).mean()) if ev1.any() else None,
             "mean_readings_per_day": float(cnt[:, T0:].mean()),
             "baseline_ok_pct": 100 * float(b_ok.mean())}
    return {"truth": truth, "rules": out_rules}


def score(A, I, ev, on, ev2, on2, refractory=7):
    n, T = A.shape
    days = np.arange(T)[None, :]
    # first true-positive alert: on or after onset
    tp = A & ev[:, None] & (days >= on[:, None])
    det = tp.any(1); first_tp = np.where(det, tp.argmax(1), -1)
    delay = (first_tp - on)[det]
    tp2 = A & ev2[:, None] & (days >= on2[:, None])
    det2 = tp2.any(1); delay2 = (np.where(det2, tp2.argmax(1), -1) - on2)[det2]
    # false alerts: before onset (event patients) or any day (non-event), 7-day refractory between counted alerts
    at_risk = np.where(ev[:, None], days < on[:, None], True)
    fa = A & at_risk
    counted = np.zeros(n, int); last = np.full(n, -10 ** 6)
    for d in range(T):
        hit = fa[:, d] & (d - last >= refractory)
        counted += hit; last = np.where(hit, d, last)
    risk_days = at_risk.sum()
    # data-gap notifications: 3 consecutive insufficient days, 7-day refractory; only while monitoring
    monitoring = np.where(det[:, None], days <= first_tp[:, None], True)
    Iu = I & monitoring
    run = np.zeros(n, int); notes = np.zeros(n, int); lastn = np.full(n, -10 ** 6)
    for d in range(T):
        run = np.where(Iu[:, d], run + 1, 0)
        hit = (run >= 3) & (d - lastn >= refractory)
        notes += hit; lastn = np.where(hit, d, lastn)
    onset_insuff = I[np.arange(n)[ev], on[ev]] if ev.any() else np.array([])
    q = lambda x, k: float(np.percentile(x, k)) if len(x) else None
    return {
        "events": int(ev.sum()),
        "sensitivity_pct": 100 * float(det[ev].mean()) if ev.any() else None,
        "delay_median": q(delay, 50), "delay_q1": q(delay, 25), "delay_q3": q(delay, 75),
        "detected_within_3d_pct": 100 * float(((first_tp - on) <= 2)[ev & det].sum() / max(ev.sum(), 1)),
        "detected_within_7d_pct": 100 * float(((first_tp - on) <= 6)[ev & det].sum() / max(ev.sum(), 1)),
        "severe_sensitivity_pct": 100 * float(det2[ev2].mean()) if ev2.any() else None,
        "severe_delay_median": q(delay2, 50),
        "false_alerts_per_100_patient_months": 100 * 30 * float(counted.sum() / max(risk_days, 1)),
        "patients_with_any_false_alert_pct": 100 * float((counted > 0).mean()),
        "ppv_first_alert_pct": ppv_first(A, ev, on),
        "insufficient_patient_days_pct": 100 * float(Iu.sum() / monitoring.sum()),
        "data_gap_notifications_per_100_patient_months": 100 * 30 * float(notes.sum() / monitoring.sum()),
        "onset_during_insufficient_pct": 100 * float(onset_insuff.mean()) if len(onset_insuff) else None,
    }


def ppv_first(A, ev, on):
    any_a = A.any(1)
    first = np.where(any_a, A.argmax(1), -1)
    correct = any_a & ev & (first >= on)
    return 100 * float(correct.sum() / max(any_a.sum(), 1))


def trace(p: Params) -> dict:
    """Single-patient trace for illustration (same model as simulate, n=1)."""
    r = simulate(dc.replace(p, n=1), _trace=True)
    return r
