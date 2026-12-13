"""Simulation of home blood-pressure (BP) alert rules during VEGF-targeted TKI therapy.

Design follows ADEMP (Morris, White & Crowther, Stat Med 2019).
generate() draws virtual patients and their readings; evaluate() applies the alert
rules and computes performance. All randomness is seeded and reproducible.
"""
from __future__ import annotations
import dataclasses as dc
import numpy as np

BASE_DAYS = 7          # pre-treatment home-BP week (ESH protocol: 7 days, morning and evening duplicates)
TREAT_DAYS = 84        # 12 weeks of therapy


@dc.dataclass(frozen=True)
class Params:
    n: int = 20000
    # cohort and TKI response
    base_mean: float = 118.0      # true home SBP before therapy, before truncation at 135 (calibrated; swept)
    base_sd: float = 10.0
    rise_mean: float = 10.8       # mean ambulatory SBP rise on sorafenib, days 6-10 (Maitland 2009)
    rise_sd: float = 8.2          # from the 95% CI 8.6-13.0 mmHg, n=54 (Maitland 2009)
    onset_median_days: float = 0.7  # ~3/4 of the rise within 24 h (+8.2 of +10.8 mmHg; Maitland 2009)
    onset_log_sd: float = 1.0
    # drug exposure
    schedule: str = "continuous"  # or "4on2off" (sunitinib schedule, Motzer 2007)
    hold_prob: float = 0.0        # probability of one unplanned dose interruption during therapy
    hold_days: int = 7
    # response to alerts: antihypertensive started after the first alert
    treat_prob: float = 0.0       # probability that the first alert leads to treatment
    treat_delay: int = 3          # days from alert to effect
    treat_effect: float = 9.1     # mean SBP reduction, one drug at standard dose (Law 2003)
    treat_effect_sd: float = 3.0
    # measurement
    day_sd: float = 6.0           # day-to-day biological variation
    read_sd: float = 5.0          # reading-level error; total single-reading SD ~8 (Ohasama)
    device_bias_sd: float = 2.5   # validated devices: mean error within +/-5 mmHg (AAMI/ESH/ISO)
    # protocol and adherence
    sessions_per_day: int = 2     # 2 = morning + evening; 1 = morning only
    reads_per_session: int = 2
    adherence: float = 0.85       # mean probability a scheduled session is completed (swept)
    adherence_conc: float = 10.0  # Beta concentration of patient-level adherence
    adherence_halflife_weeks: float = 16.0
    outage_start_prob: float = 0.02  # per-day probability that a 5-day transmission outage starts
    outage_days: int = 5
    pretreatment_baseline: bool = True
    # rule settings
    r1_threshold: float = 140.0
    event_threshold: float = 135.0    # estimand: true home SBP >=135 (= office 140; ACC/AHA 2017; ESH 2021)
    mean_threshold: float = 135.0     # alert threshold for averaged rules R2-R5
    rise_threshold: float = 10.0      # R5: rise above own pre-treatment mean
    min_reads_3d: int = 4
    min_reads_7d: int = 12
    cusum_k: float = 5.0
    cusum_h: float = 20.0
    cusum_floor: float = 130.0
    safety_net: float = 160.0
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


def _exposure(p, rng, n, D, t):
    """Daily drug exposure (n x D): 1 on drug, 0 off."""
    on = np.broadcast_to((t >= 0)[None, :], (n, D)).copy()
    if p.schedule == "4on2off":
        on &= (np.where(t >= 0, t % 42, 0) < 28)[None, :]
    if p.hold_prob > 0:
        has = rng.random(n) < p.hold_prob
        start = rng.integers(14, TREAT_DAYS - p.hold_days, n)
        d = t[None, :] - start[:, None]
        on &= ~(has[:, None] & (d >= 0) & (d < p.hold_days))
    return on.astype(float)


def generate(p: Params) -> dict:
    rng = np.random.default_rng(p.seed)
    n, D = p.n, BASE_DAYS + TREAT_DAYS
    t = np.arange(D) - BASE_DAYS
    S, R = p.sessions_per_day, p.reads_per_session

    # cohort: BP controlled before therapy (true home SBP < 135), as recommended before VEGF inhibitor
    # initiation (Maitland 2010; ESC 2022); drawn by rejection from N(base_mean, base_sd)
    base = rng.normal(p.base_mean, p.base_sd, n)
    bad = base >= p.event_threshold
    while bad.any():
        base[bad] = rng.normal(p.base_mean, p.base_sd, bad.sum()); bad = base >= p.event_threshold
    rise = rng.normal(p.rise_mean, p.rise_sd, n)
    tau = p.onset_median_days * np.exp(rng.normal(0, p.onset_log_sd, n))

    # first-order kinetics toward current drug exposure; level at the start and end of each day
    u = _exposure(p, rng, n, D, t)
    a = 1 - np.exp(-1 / tau)
    f_end = np.zeros((n, D)); f = np.zeros(n)
    for d in range(D):
        f = f + (u[:, d] - f) * a
        f_end[:, d] = f
    f_start = np.concatenate([np.zeros((n, 1)), f_end[:, :-1]], 1)
    lvl_start = base[:, None] + rise[:, None] * f_start      # morning level
    lvl_end = base[:, None] + rise[:, None] * f_end          # evening level
    true_day = (lvl_start + lvl_end) / 2                     # daily true home SBP (the estimand)
    sess_lvl = np.stack([lvl_start, lvl_end], 2) if S == 2 else lvl_start[:, :, None]

    dev = rng.normal(0, p.device_bias_sd, n)
    day_noise = rng.normal(0, p.day_sd, (n, D))
    reads = (sess_lvl[:, :, :, None] + dev[:, None, None, None] + day_noise[:, :, None, None]
             + rng.normal(0, p.read_sd, (n, D, S, R)))

    a_i = rng.beta(p.adherence * p.adherence_conc, (1 - p.adherence) * p.adherence_conc, n)
    decay = (np.where(t >= 0, 0.5 ** (np.maximum(t, 0) / (7 * p.adherence_halflife_weeks)), 1.0)
             if np.isfinite(p.adherence_halflife_weeks) else np.ones(D))
    done = rng.random((n, D, S)) < (a_i[:, None] * decay[None, :])[:, :, None]
    out = np.zeros((n, D), bool)
    starts = rng.random((n, D)) < p.outage_start_prob
    for k in range(p.outage_days):
        out[:, k:] |= starts[:, : D - k]
    done &= ~out[:, :, None]
    valid = np.repeat(done[:, :, :, None], R, axis=3)
    if not p.pretreatment_baseline:
        valid[:, :BASE_DAYS] = False

    cnt = valid.sum((2, 3)).astype(float)
    sm = np.where(valid, reads, 0).sum((2, 3))
    mx = np.where(valid, reads, -np.inf).max((2, 3))
    if p.pretreatment_baseline:
        bc, bs = cnt[:, :BASE_DAYS].sum(1), sm[:, :BASE_DAYS].sum(1); b_ok = bc >= 6
    else:   # baseline from the first 3 treatment days (already affected by the drug)
        bc, bs = cnt[:, BASE_DAYS:BASE_DAYS + 3].sum(1), sm[:, BASE_DAYS:BASE_DAYS + 3].sum(1); b_ok = bc >= 4
    b_hat = np.where(bc > 0, bs / np.maximum(bc, 1), np.nan)
    return dict(p=p, n=n, D=D, t=t, true_day=true_day, cnt=cnt, sm=sm, mx=mx, b_hat=b_hat, b_ok=b_ok,
                treat_draw=rng.random(n), treat_eff=rng.normal(p.treat_effect, p.treat_effect_sd, n),
                reads=reads, valid=valid)


def _window(x, k):
    c = np.cumsum(x, 1)
    return c - np.concatenate([np.zeros((x.shape[0], k)), c[:, :-k]], 1)


def rule_alerts(g: dict, rule: str, p: Params, off=None):
    """Daily alert and insufficient-data matrices (n x D) for one rule. `off` shifts every reading."""
    cnt, sm, mx = g["cnt"], g["sm"], g["mx"]
    if off is not None:
        sm = sm + off * cnt; mx = mx + off
    n, D, t, b_hat, b_ok = g["n"], g["D"], g["t"], g["b_hat"], g["b_ok"]
    c3, s3 = _window(cnt, 3), _window(sm, 3)
    m3 = np.where(c3 > 0, s3 / np.maximum(c3, 1), np.nan)
    k3, k7, thr = p.min_reads_3d, p.min_reads_7d, p.mean_threshold
    if rule == "R1_single":
        return mx >= p.r1_threshold, cnt == 0
    if rule == "R2_daily":
        m1 = np.where(cnt > 0, sm / np.maximum(cnt, 1), np.nan)
        return m1 >= thr, cnt == 0
    if rule == "R3_3day":
        return (c3 >= k3) & (m3 >= thr), c3 < k3
    if rule == "R4_7day":
        c7, s7 = _window(cnt, 7), _window(sm, 7)
        m7 = np.where(c7 > 0, s7 / np.maximum(c7, 1), np.nan)
        return (c7 >= k7) & (m7 >= thr), c7 < k7
    if rule in ("R5_personal", "R7_combined"):
        A = (c3 >= k3) & b_ok[:, None] & (m3 >= thr) & (m3 - b_hat[:, None] >= p.rise_threshold)
        I = (c3 < k3) | ~b_ok[:, None]
        if rule == "R7_combined":
            A = A | (mx >= p.safety_net)
        return A, I
    if rule == "R6_cusum":
        m1 = np.where(cnt > 0, sm / np.maximum(cnt, 1), np.nan)
        cus = np.zeros((n, D)); S_ = np.zeros(n)
        for d in range(D):
            inc = np.where(np.isfinite(m1[:, d]) & b_ok, m1[:, d] - b_hat - p.cusum_k, 0.0)
            S_ = np.where(t[d] >= 0, np.maximum(0.0, S_ + np.nan_to_num(inc)), 0.0)
            cus[:, d] = S_
        return (b_ok[:, None] & (cus >= p.cusum_h) & (m3 >= p.cusum_floor) & (c3 >= 1),
                ~b_ok[:, None] | (cnt == 0))
    raise ValueError(rule)


def _onset(true_day, level, T0):
    hit = true_day[:, T0:] >= level
    has = hit.any(1)
    return has, np.where(has, hit.argmax(1), -1)


def evaluate(g: dict, p: Params | None = None, rules=RULES) -> dict:
    p = p or g["p"]; T0 = BASE_DAYS
    out = {}
    for r in rules:
        A, I = rule_alerts(g, r, p)
        true_day = g["true_day"]; treated = 0.0
        if p.treat_prob > 0:
            # antihypertensive started after the first on-treatment alert, true or false
            At = A[:, T0:]; anyA = At.any(1); first = np.where(anyA, At.argmax(1), 10 ** 6)
            tr = anyA & (g["treat_draw"] < p.treat_prob)
            days = np.arange(g["D"]) - T0
            off = np.where(tr[:, None] & (days[None, :] >= first[:, None] + p.treat_delay),
                           -g["treat_eff"][:, None], 0.0)
            A, I = rule_alerts(g, r, p, off)
            true_day = true_day + off; treated = 100 * float(tr.mean())
        ev, on = _onset(true_day, p.event_threshold, T0)
        ev2, on2 = _onset(true_day, 145.0, T0)
        out[r] = score(A[:, T0:], I[:, T0:], ev, on, ev2, on2)
        out[r]["event_pct"] = 100 * float(ev.mean()); out[r]["treated_pct"] = treated
        if p.treat_prob > 0:
            ev0, _ = _onset(g["true_day"], p.event_threshold, T0)   # untreated trajectory
            out[r]["treated_without_event_pct"] = 100 * float((tr & ~ev0).mean())
            out[r]["events_prevented_pct_of_untreated_events"] = 100 * float((ev0 & ~ev).sum() / max(ev0.sum(), 1))
    return out


def simulate(p: Params, rules=RULES) -> dict:
    g = generate(p)
    ev, on = _onset(g["true_day"], p.event_threshold, BASE_DAYS)
    ev2, _ = _onset(g["true_day"], 145.0, BASE_DAYS)
    truth = {"n": p.n, "event_pct": 100 * float(ev.mean()), "severe_pct": 100 * float(ev2.mean()),
             "onset_median_day": float(np.median(on[ev])) if ev.any() else None,
             "onset_within_7d_pct": 100 * float((on[ev] <= 6).mean()) if ev.any() else None,
             "mean_readings_per_day": float(g["cnt"][:, BASE_DAYS:].mean()),
             "baseline_ok_pct": 100 * float(g["b_ok"].mean())}
    return {"truth": truth, "rules": evaluate(g, p, rules)}


def score(A, I, ev, on, ev2, on2, refractory=7):
    n, T = A.shape
    days = np.arange(T)[None, :]
    tp = A & ev[:, None] & (days >= on[:, None])
    det = tp.any(1); first_tp = np.where(det, tp.argmax(1), -1)
    delay = (first_tp - on)[det]
    tp2 = A & ev2[:, None] & (days >= on2[:, None])
    det2 = tp2.any(1); delay2 = (np.where(det2, tp2.argmax(1), -1) - on2)[det2]
    at_risk = np.where(ev[:, None], days < on[:, None], True)
    fa = A & at_risk
    counted = np.zeros(n, int); last = np.full(n, -10 ** 6)
    for d in range(T):
        hit = fa[:, d] & (d - last >= refractory)
        counted += hit; last = np.where(hit, d, last)
    risk_days = at_risk.sum()
    monitoring = np.where(det[:, None], days <= first_tp[:, None], True)
    Iu = I & monitoring
    run = np.zeros(n, int); notes = np.zeros(n, int); lastn = np.full(n, -10 ** 6)
    for d in range(T):
        run = np.where(Iu[:, d], run + 1, 0)
        hit = (run >= 3) & (d - lastn >= refractory)
        notes += hit; lastn = np.where(hit, d, lastn)
    onset_insuff = I[np.arange(n)[ev], on[ev]] if ev.any() else np.array([])
    q = lambda x, k: float(np.percentile(x, k)) if len(x) else None
    nev = max(int(ev.sum()), 1)
    return {
        "events": int(ev.sum()),
        "sensitivity_pct": 100 * float(det[ev].mean()) if ev.any() else None,
        "delay_median": q(delay, 50), "delay_q1": q(delay, 25), "delay_q3": q(delay, 75),
        "detected_within_3d_pct": 100 * float(((first_tp - on) <= 2)[ev & det].sum() / nev),
        "detected_within_7d_pct": 100 * float(((first_tp - on) <= 6)[ev & det].sum() / nev),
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
    """Single-patient trace for illustration."""
    p = dc.replace(p, n=1); g = generate(p)
    _, on = _onset(g["true_day"], p.event_threshold, BASE_DAYS)
    c3, s3 = _window(g["cnt"], 3), _window(g["sm"], 3)
    m3 = np.where(c3 > 0, s3 / np.maximum(c3, 1), np.nan)[0]
    rd = [g["reads"][0, d][g["valid"][0, d]].ravel() for d in range(g["D"])]
    al = {r: np.where(g["t"] >= 0, rule_alerts(g, r, p)[0][0], False) for r in RULES}
    return {"t": g["t"], "true": g["true_day"][0], "reads": rd, "m3": m3, "onset": int(on[0]), "alerts": al}
