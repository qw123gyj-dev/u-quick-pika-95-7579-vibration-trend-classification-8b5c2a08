#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one JSON line {"timestamps": [...], "values": [...]} from the .in file
in MAKEFUN_INPUT_DIR (default /input) and writes one JSON line
{"label": ..., "onset_time": ...} to the matching .out file in
MAKEFUN_OUTPUT_DIR (default /output).  Pure Python 3.13 standard library,
fully deterministic (no randomness, no wall-clock, no dict-order dependence).

Method (all level work in log space; values are positive amplitudes):
  1. Floor detection.  Inactive periods log a tight, very low floor level.
     The floor/active boundary is a log-gap of >= 1.4x between consecutive
     sorted values in the lower part of the distribution, tried largest
     first and confirmed by the lower cluster being roughly flat over time
     and its median being <= 0.45x the upper median.  A step-safety check
     keeps a genuine large step (no floor readings at all) from being
     mistaken for a floor.
  2. Glitch removal.  Readings far from their local median are dropped
     from level estimation; their timestamps still count as active, per
     the brief (glitches during active periods count).
  3. Rules A/B.  Fewer than 15 active readings, or an active span under
     14 days, mean insufficient_data.
  4. Spike scan.  A multi-reading, multi-day elevation that later
     recovers toward the baseline is spike_recovery.
  5. Change-point search.  Exhaustive split search with prefix sums,
     fitting a step model (two constants), a rise model (constant then
     log-linear) and a bent-line model (drifting baseline, then a
     steeper rise) in log space; the best split locates the transition.
     The bent line also gives the rise onset: unlike a flat-then-line
     fit it cannot mistake a slow baseline drift for the rise start.
  6. Shape.  The post-onset level profile separates a persistent
     plateau (step_stable) from a level that keeps rising
     (sustained_rise).  A sharpness test keeps slow drift from looking
     like a step.
  7. Rule C.  An upward departure confined to the last 2-5 readings,
     less than 7 days from the departure midpoint to the end, is
     insufficient_data.
  8. Onset.  The midpoint between the last pre-change and first
     post-change reading at the level where the change crosses the
     middle of the transition (geometric mean of the two levels for a
     step, a 20% departure for a rise, a 30% departure for a spike).
"""

import json
import math
import os
import sys
from bisect import bisect_left, bisect_right

LABELS = ("sustained_rise", "step_stable", "spike_recovery",
          "no_change", "insufficient_data")

LN = math.log
SQRT = math.sqrt


def median(xs):
    """Median of a non-empty sequence (deterministic)."""
    s = sorted(xs)
    n = len(s)
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def _seg_stats(p, q, a, b):
    """Mean and SSE of y[a:b] from prefix sums p (sum) and q (sum of squares)."""
    n = b - a
    if n <= 0:
        return 0.0, 0.0
    s = p[b] - p[a]
    mean = s / n
    sse = (q[b] - q[a]) - n * mean * mean
    return mean, sse if sse > 0.0 else 0.0


def _line_sse(t, y, pt, pty, pt2, py, pq, a, b):
    """SSE of the least-squares line y ~ alpha + beta*t over [a, b)."""
    n = b - a
    if n < 2:
        return 0.0
    st = pt[b] - pt[a]
    sty = pty[b] - pty[a]
    stt = pt2[b] - pt2[a]
    sy = py[b] - py[a]
    syy = pq[b] - pq[a]
    den = n * stt - st * st
    if abs(den) < 1e-12:
        mean = sy / n
        sse = syy - n * mean * mean
        return sse if sse > 0.0 else 0.0
    beta = (n * sty - st * sy) / den
    alpha = (sy - beta * st) / n
    sse = syy - alpha * sy - beta * sty
    return sse if sse > 0.0 else 0.0


def detect_floor(t, v):
    """Return the floor threshold, or None when there is no floor level.

    t, v are the full (time, value) lists.  A floor is a tight, flat, very
    low cluster separated from the active readings by a log-gap.
    """
    n = len(v)
    if n < 4:
        return None
    order = sorted(range(n), key=lambda i: v[i])
    sv = [v[i] for i in order]
    st = [t[i] for i in order]
    # Candidate boundaries: log-gaps >= 1.4x in the lower 80% of sorted
    # values, tried largest first.  The largest gap is usually the floor
    # boundary; a smaller one wins when the largest is a step inside the
    # active readings (a floor plus a big step) instead.
    cands = []
    for k in range(3, n):
        if k > int(0.8 * n):
            break
        if sv[k - 1] <= 0.0 or sv[k] <= 0.0:
            continue
        gap = sv[k] / sv[k - 1]
        if gap >= 1.4:
            cands.append((gap, k))
    cands.sort(reverse=True)
    for _gap, split in cands:
        lower_v = sv[:split]
        upper_v = sv[split:]
        lower_med = median(lower_v)
        upper_med = median(upper_v)
        if lower_med > 0.45 * upper_med:
            continue
        # The lower cluster must be tight (a couple of ultra-low glitch
        # readings are not a floor level).
        srt = sorted(lower_v)
        lo10 = srt[int(0.1 * (len(srt) - 1))]
        hi90 = srt[int(0.9 * (len(srt) - 1))]
        if hi90 / lo10 > 3.5:
            continue
        # The lower cluster must be roughly flat over time (not the low
        # end of a rise).  Compare its early-time median with its
        # late-time median; a floor may drift slowly, a rise segment
        # climbs steeply.
        pairs = sorted(zip(st[:split], [math.log(x) for x in lower_v]))
        half = len(pairs) // 2
        if half >= 2:
            first = median([y for _, y in pairs[:half]])
            second = median([y for _, y in pairs[half:]])
            if abs(second - first) >= LN(2.0):
                continue
        # Step-safety: a genuine large step with no floor readings at
        # all looks like a floor split (low early cluster, high late
        # cluster).  Only suspect a step when the clusters are
        # time-separated, the upper one is flat and long, the lower one
        # is big and long, and the level ratio is modest (a floor sits
        # far below the active level).  Time ranges use the 10th-90th
        # percentiles so one stray glitch reading cannot fake an overlap.
        if len(lower_v) >= 10 and len(upper_v) >= 10:
            def _pct(vals, q):
                s = sorted(vals)
                return s[int(q * (len(s) - 1))]
            lt0, lt1 = _pct(st[:split], 0.1), _pct(st[:split], 0.9)
            ut0, ut1 = _pct(st[split:], 0.1), _pct(st[split:], 0.9)
            total = max(t) - min(t)
            overlap = max(0.0, min(lt1, ut1) - max(lt0, ut0))
            upairs = sorted(zip(st[split:],
                                [math.log(x) for x in upper_v]))
            uh = len(upairs) // 2
            if uh >= 2:
                u_first = median([y for _, y in upairs[:uh]])
                u_second = median([y for _, y in upairs[uh:]])
                upper_flat = abs(u_second - u_first) < LN(1.15)
            else:
                upper_flat = True
            if (lt1 - lt0 >= 10.0 and ut1 - ut0 >= 14.0 and upper_flat
                    and overlap < 0.10 * total
                    and upper_med / lower_med <= 8.0):
                continue
        return SQRT(sv[split - 1] * sv[split])
    return None


def clean_series(t, v, floor_thresh):
    """Split readings into active timestamps and cleaned (time, log-value).

    Returns (active_times, ct, cy, st, sy) where active_times are the
    timestamps that count toward rules A/B (floor readings excluded,
    glitch timestamps kept), ct/cy are the cleaned series used for
    level estimation (floor and glitch values removed), and st/sy are
    the floor-cleaned series with glitch values kept: a spike peak
    looks like a glitch to the glitch remover, so the spike scan must
    run on st/sy, not on ct/cy.
    """
    n = len(t)
    is_low = [False] * n
    if floor_thresh is not None:
        for i in range(n):
            if v[i] < floor_thresh:
                is_low[i] = True
    n_low = sum(is_low)
    # A floor cluster of 1-2 readings is really isolated glitch(es):
    # their timestamps still count as active.
    floor_counts = n_low >= 3
    active_times = []
    for i in range(n):
        if is_low[i] and floor_counts:
            continue
        active_times.append(t[i])
    # Glitch values: far from the median of their active neighbours.
    idx = [i for i in range(n) if not (is_low[i] and floor_counts)]
    m = len(idx)
    y = [LN(v[i]) for i in idx]
    keep = [True] * m
    for j in range(m):
        lo = max(0, j - 3)
        hi = min(m, j + 4)
        neigh = [y[k] for k in range(lo, hi) if k != j]
        if not neigh:
            continue
        if abs(y[j] - median(neigh)) > LN(3.0):
            keep[j] = False
    ct = [t[idx[j]] for j in range(m) if keep[j]]
    cy = [y[j] for j in range(m) if keep[j]]
    st = [t[i] for i in idx]
    sy = y
    return active_times, ct, cy, st, sy


def rolling_median(y, w=5):
    """Centred rolling median with window w (odd)."""
    n = len(y)
    half = w // 2
    out = []
    for i in range(n):
        lo = i - half
        if lo < 0:
            lo = 0
        hi = i + half + 1
        if hi > n:
            hi = n
        out.append(median(y[lo:hi]))
    return out


def find_spike(t, y):
    """Return (onset, peak, base, end_level) for a genuine spike, else None.

    A spike is a one-off elevation: a 3-reading rolling median above
    1.2x the baseline for at least 2 days with at least 3 readings,
    peaking (raw value) at >= 1.6x the baseline, and the series ends
    back near the baseline.  The peak is the raw maximum inside the
    run, because a 3-reading median dilutes a brief spike sampled
    sparsely.  A recurring elevation (weekly cycle, repeated operating
    levels) has other runs reaching a similar height or 1.3x the
    baseline and is not a spike.
    """
    n = len(y)
    if n < 12:
        return None
    rm5 = rolling_median(y, 5)
    rm3 = rolling_median(y, 3)
    base = median(rm5)
    end_level = median(y[-max(5, n // 10):])
    elev = [r > base + LN(1.2) for r in rm3]
    runs = []
    i = 0
    while i < n:
        if not elev[i]:
            i += 1
            continue
        a = i
        while i < n and (elev[i] or (i + 1 < n and elev[i + 1])):
            i += 1
        runs.append((a, i - 1))
    # Peak per run: the raw maximum, but only when the elevation is
    # genuinely multi-reading (>= 2 readings above 1.35x) and the raw
    # peak is not far above the 3-reading median peak (a lone extreme
    # reading is a glitch, not a spike); otherwise the median peak.
    peaks = []
    for a, b in runs:
        raw_max = max(y[a:b + 1])
        n_high = sum(1 for k in range(a, b + 1) if y[k] > base + LN(1.35))
        rm3_max = max(rm3[a:b + 1])
        if n_high >= 2 and raw_max <= rm3_max + LN(2.5):
            pk = raw_max
        else:
            pk = rm3_max
        peaks.append((pk, a, b))
    order = sorted(range(len(peaks)), key=lambda i: -peaks[i][0])
    for oi in order:
        peak, a, b = peaks[oi]
        if peak < base + LN(1.6):
            continue
        # Recovery: the level after the run must come back near the
        # level before it.  A step overshoot never comes back: the
        # series stays at the new higher level after the run.
        if a >= 5 and b + 1 < n - 2:
            base_run = median(rm5[:a])
            post_level = median(y[b + 1:])
            if post_level > base_run + LN(1.3):
                continue
        # Uniqueness: a similar-height rival run, or three or more
        # other substantial runs (a recurring cycle / operating
        # level), means this is not a one-off spike.  Runs of two
        # readings count as rivals here: a weekly cycle sampled
        # sparsely leaves only two-reading peaks at its other
        # crests, and ignoring them lets the best-sampled crest
        # pass as a spike (its peak matches the other crests').
        # Single readings do not count as runs.
        others = [(peaks[j][0], peaks[j][1], peaks[j][2])
                  for j in range(len(peaks)) if j != oi
                  and peaks[j][2] - peaks[j][1] + 1 >= 2]
        if any(op >= peak + LN(0.8) for op, _, _ in others):
            continue
        if sum(1 for op, _, _ in others if op >= base + LN(1.3)) >= 3:
            continue
        dur = t[b] - t[a]
        cnt = b - a + 1
        if (dur >= 2.0 and cnt >= 3
                and end_level <= base + LN(1.35)
                and peak >= end_level + LN(1.4)
                and t[-1] - t[a] >= 14.0 and n - a >= 7):
            j = a
            lo = a - 2 if a - 2 > 0 else 0
            for k in range(lo, min(n, b + 1)):
                if y[k] > base + LN(1.3):
                    j = k
                    break
            onset = (t[j - 1] + t[j]) / 2.0 if j > 0 else t[j]
            return onset, peak, base, end_level
    return None


def change_point_search(t, y):
    """Best step, rise and bent-line splits.  Returns
    ((k_step, sse_step), (k_rise, sse_rise), sse_null,
     (k_bent, sse_bent, slope_bent, level_bent)).

    Candidate splits need >= 6 readings before and >= 7 at/after onset,
    a pre-span >= 10 days and a post-span >= 14 days (the brief's
    confirmed-change requirements).  Prefix sums make this O(n).
    The bent line is a continuous piecewise log-linear fit: a slowly
    drifting baseline, then a steeper rise from the split.  Because its
    pre segment may drift, it cannot mistake a slow baseline drift for
    the start of a rise the way a flat-then-line fit does; its split is
    the rise onset, and its SSE separates a genuine rise from a step
    (whose post segment is a flat plateau, so the bent line gains
    nothing over two constants)."""
    n = len(y)
    p = [0.0] * (n + 1)
    q = [0.0] * (n + 1)
    pt = [0.0] * (n + 1)
    pty = [0.0] * (n + 1)
    pt2 = [0.0] * (n + 1)
    for i in range(n):
        p[i + 1] = p[i] + y[i]
        q[i + 1] = q[i] + y[i] * y[i]
        pt[i + 1] = pt[i] + t[i]
        pty[i + 1] = pty[i] + t[i] * y[i]
        pt2[i + 1] = pt2[i] + t[i] * t[i]
    _, sse_null = _seg_stats(p, q, 0, n)
    best_step = (None, float("inf"))
    best_rise = (None, float("inf"))
    best_bent = (None, float("inf"), 0.0, None)
    t0 = t[0]
    t1 = t[-1]
    for k in range(6, n - 6):
        if t[k - 1] - t0 < 10.0:
            continue
        if t1 - t[k] < 14.0:
            continue
        a, sse_pre = _seg_stats(p, q, 0, k)
        _, sse_post = _seg_stats(p, q, k, n)
        sse_s = sse_pre + sse_post
        if sse_s < best_step[1]:
            best_step = (k, sse_s)
        sse_line = _line_sse(t, y, pt, pty, pt2, p, q, k, n)
        sse_r = sse_pre + sse_line
        if sse_r < best_rise[1]:
            best_rise = (k, sse_r)
        # Bent line: pre segment fitted by a line, post segment by a
        # line through the pre line's value at t[k].
        m = n - k
        tk = t[k]
        s1 = p[n] - p[k]
        s2 = q[n] - q[k]
        st = pt[n] - pt[k]
        sty = pty[n] - pty[k]
        stt = pt2[n] - pt2[k]
        pk = p[k]
        pkt = pt[k]
        pkty = pty[k]
        pkt2 = pt2[k]
        den = k * pkt2 - pkt * pkt
        if abs(den) < 1e-12:
            beta = 0.0
            alpha = pk / k if k else 0.0
            sse_pl = _seg_stats(p, q, 0, k)[1]
        else:
            beta = (k * pkty - pkt * pk) / den
            alpha = (pk - beta * pkt) / k
            sse_pl = q[k] - alpha * pk - beta * pkty
            if sse_pl < 0.0:
                sse_pl = 0.0
        level = alpha + beta * tk
        su = st - m * tk
        suu = stt - 2.0 * tk * st + m * tk * tk
        syu = (sty - tk * s1) - level * su
        slope = syu / suu if suu > 1e-12 else 0.0
        sse_bp = (s2 - 2.0 * level * s1 + m * level * level) - slope * syu
        if sse_bp < 0.0:
            sse_bp = 0.0
        sse_b = sse_pl + sse_bp
        if sse_b < best_bent[1]:
            best_bent = (k, sse_b, slope, level)
    return best_step, best_rise, sse_null, best_bent



def step_onset(t, y, k_step):
    """Refine a step onset by walking back from the split while the
    smoothed level is already above the pre level.  The SSE-optimal
    split can sit days late on a small step in noise.  The walk-back
    stops halfway up the step (pre + sep/2), which is the transition
    centre for an abrupt step and for a finite ramp alike, and which
    noise on a flat pre level cannot reach."""
    pre_med = median(y[:k_step])
    post_med = median(y[k_step:])
    sep = post_med - pre_med
    thresh = pre_med + max(LN(1.08), 0.5 * sep)
    rm = rolling_median(y, 5)
    j = k_step
    while j > 0 and rm[j - 1] > thresh:
        j -= 1
    if 0 < j <= k_step:
        return (t[j - 1] + t[j]) / 2.0
    return (t[k_step - 1] + t[k_step]) / 2.0


def line_slope(t, y, a=0, b=None):
    """Least-squares slope of y on t over indices [a, b)."""
    if b is None:
        b = len(t)
    xs = t[a:b]
    ys = y[a:b]
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) * (x - mx) for x in xs)
    if den < 1e-12:
        return 0.0
    return sum((x - mx) * (yy - my) for x, yy in zip(xs, ys)) / den


def local_slope(t, y, t0, t1):
    """Slope of a least-squares line fitted to the 5-reading rolling
    median over [t0, t1]; None if fewer than 3 readings fall in it."""
    rm = rolling_median(y, 5)
    xs = []
    ys = []
    for tt, rr in zip(t, rm):
        if t0 <= tt <= t1:
            xs.append(tt)
            ys.append(rr)
    if len(xs) < 3:
        return None
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) * (x - mx) for x in xs)
    if den < 1e-12:
        return None
    return sum((x - mx) * (yy - my) for x, yy in zip(xs, ys)) / den


def rise_onset(t, y, fallback):
    """Onset of a gradual rise.  Anchor on the first reading whose
    5-reading rolling median is clearly above the early baseline (1.5x),
    then walk back to the last reading whose rolling median is still
    inside the baseline band (1.2x); the onset is the midpoint between
    that reading and the next one.  The anchor is far above the noise
    band, so an early noise hump cannot pull the onset forward; the
    walk-back finds where the level actually left the baseline.
    Falls back to `fallback` when the rise never reaches 1.5x."""
    n = len(y)
    if n < 10:
        return fallback
    pre = median(y[:max(5, n // 5)])
    hi = pre + LN(1.5)
    lo = pre + LN(1.2)
    rm = rolling_median(y, 5)
    j0 = None
    for j in range(n):
        if rm[j] > hi:
            j0 = j
            break
    if j0 is None:
        return fallback
    last_in = None
    for j in range(j0 - 1, -1, -1):
        if rm[j] <= lo:
            last_in = j
            break
    if last_in is None or last_in + 1 >= n:
        return fallback
    return (t[last_in] + t[last_in + 1]) / 2.0


def power_rise_onset(t, y, anchor, kink_time=None):
    """Onset from a value-space power-law rise fit.

    Fits value = a + c * max(time - tau, 0) ** p (a the baseline level,
    c >= 0) to the 5-reading rolling median, over tau in
    [anchor - 25, anchor] and p in (0.5, 1.0, 1.5, 2.0, 3.0), scored
    by mean squared log-residual.  A power law in value space is the
    generative shape of a rise that is concave/saturating (p < 1),
    linear in value (p = 1) or accelerating (p > 1); the anchor
    method's single-slope lag correction systematically mis-times
    all three (late for accelerating rises, early for value-linear
    ones), so this fit is a shape-aware second opinion on the onset.
    When a bent-line kink is known and sits at or before the anchor,
    tau is clamped to no earlier than 5 days before the kink: the
    power model is nearly flat just after tau, so its tau is only
    weakly identified on the early side, and a fit that claims an
    onset far earlier than the bent kink is fitting a later shape
    change (for example a two-stage rise) with a single power law.
    Returns (tau, best_p, margin): the best tau, the winning
    exponent, and how decisively it won (the best score of any other
    exponent divided by the winning score); or None when no fit is
    usable.  A decisive p = 0.5 win matters to the caller: on a
    strongly concave (saturating) rise the anchor lag correction
    is systematically wrong — the true initial slope is huge while
    the correction uses a small average slope — so the power fit
    alone is the onset there.
    """
    n = len(t)
    if n < 20:
        return None
    rm = rolling_median(y, 5)
    vals = [math.exp(v) for v in rm]
    best = None
    per_p = {}
    tau = anchor - 25.0
    while tau <= anchor:
        for p in (0.5, 1.0, 1.5, 2.0, 3.0):
            # Timestamps are strictly increasing, so the fit window
            # is a slice found by bisection, not a scan of the
            # whole series (which would cost O(fits * n) on a
            # 30,000-reading input and blow the per-case time cap).
            # The window is subsampled by index stride BEFORE any
            # list is built, so a dense window never materialises
            # its full point list either.
            lo_i = bisect_left(t, tau - 30.0)
            hi_i = bisect_right(t, tau + 70.0)
            n_win = hi_i - lo_i
            step = (n_win + 399) // 400 if n_win > 400 else 1
            pts = [(t[i], vals[i]) for i in range(lo_i, hi_i, step)]
            if len(pts) < 12:
                continue
            us = [max(tt - tau, 0.0) ** p for tt, _ in pts]
            ys = [vv for _, vv in pts]
            m = len(pts)
            mx = sum(us) / m
            my = sum(ys) / m
            den = sum((u - mx) * (u - mx) for u in us)
            if den < 1e-12:
                continue
            c = sum((u - mx) * (vv - my)
                    for u, vv in zip(us, ys)) / den
            a = my - c * mx
            if a <= 0.0 or c < 0.0:
                continue
            sse = 0.0
            for u, vv in zip(us, ys):
                pred = a + c * u
                if pred <= 0.0:
                    sse = float("inf")
                    break
                r = math.log(vv) - math.log(pred)
                sse += r * r
            if sse == float("inf"):
                continue
            score = sse / m
            if p not in per_p or score < per_p[p][0]:
                per_p[p] = (score, tau)
            if best is None or score < best[0]:
                best = (score, tau, p)
        tau += 1.0
    if best is None:
        return None
    tau = best[1]
    if kink_time is not None and kink_time <= anchor + 5.0:
        tau = max(tau, kink_time - 5.0)
    tau = min(max(tau, t[0]), anchor)
    others = [sc for pp, (sc, _) in per_p.items() if pp != best[2]]
    margin = (min(others) / best[0]) if others and best[0] > 0.0 else None
    return tau, best[2], margin


def tail_rule_c(t, y, active_times):
    """Rule C: a clear upward departure confined to the last 2-5
    readings, less than 7 days from the departure midpoint to the last
    active reading, is insufficient_data.  Returns True when C fires."""
    n = len(y)
    if n < 17:
        return False
    pre_level = median(y[:max(6, int(0.7 * n))])
    thresh = pre_level + LN(1.25)
    m = 0
    for i in range(n - 1, -1, -1):
        if y[i] > thresh:
            m += 1
        else:
            break
    if m < 2 or m > 5:
        return False
    first = n - m
    if first == 0:
        return False
    mid_dep = (t[first - 1] + t[first]) / 2.0
    t_last = active_times[-1] if active_times else t[-1]
    if t_last - mid_dep >= 7.0:
        return False
    # A return to an earlier high regime is not C.
    tail_med = median(y[first:])
    rm = rolling_median(y, 5)
    earlier_peak = max(rm[:first]) if first > 0 else tail_med
    if tail_med <= earlier_peak + LN(1.2):
        return False
    return True


def classify(t, v):
    """Return (label, onset_time or None)."""
    n = len(t)
    floor_thresh = detect_floor(t, v)
    active_times, ct, cy, st, sy = clean_series(t, v, floor_thresh)
    # Rules A and B take precedence regardless of shape.
    if len(active_times) < 15:
        return "insufficient_data", None
    if active_times[-1] - active_times[0] < 14.0:
        return "insufficient_data", None
    nc = len(ct)
    if nc < 15:
        return "insufficient_data", None

    # Spike first: elevation plus recovery (on the floor-cleaned
    # series, so a spike peak is not mistaken for a glitch).
    spike = find_spike(st, sy)
    if spike is not None:
        onset = spike[0]
        if st[0] <= onset <= st[-1]:
            return "spike_recovery", round(onset, 4)

    # Change-point search (step, rise and bent-line models).
    (k_step, sse_step), (k_rise, sse_rise), sse_null, \
        (k_bent, sse_bent, slope_bent, _level_bent) = change_point_search(ct, cy)
    if k_step is None:
        # No split can satisfy the confirmed-change requirements.
        if tail_rule_c(ct, cy, active_times):
            return "insufficient_data", None
        return "no_change", None

    pre_med = median(cy[:k_step])
    post_med = median(cy[k_step:])
    sep = post_med - pre_med
    # Post-onset profile: middle third vs last third of the post span.
    post_t = ct[k_step:]
    post_y = cy[k_step:]
    span = post_t[-1] - post_t[0]
    mid_vals = [yy for tt, yy in zip(post_t, post_y)
                if post_t[0] + span / 3.0 <= tt < post_t[0] + 2.0 * span / 3.0]
    late_vals = [yy for tt, yy in zip(post_t, post_y)
                 if tt >= post_t[0] + 2.0 * span / 3.0]
    trend = 0.0
    if mid_vals and late_vals:
        trend = median(late_vals) - median(mid_vals)
    # Sharpness: the level shortly after the split (3-10 days on,
    # skipping a short ramp) must already be clearly above the level
    # just before it.  Time-based, so dense and sparse sampling
    # behave the same (a reading-count window sees only ~1 day on a
    # 30,000-reading series and misses a gradual rise entirely).
    t_split = ct[k_step]
    pre_vals = [yy for tt, yy in zip(ct, cy)
                if t_split - 10.0 <= tt < t_split]
    imm_pre = median(pre_vals) if pre_vals else median(cy[max(0, k_step - 5):k_step])
    post_vals = [yy for tt, yy in zip(ct, cy)
                 if t_split + 3.0 <= tt <= t_split + 10.0]
    imm_post = median(post_vals) if post_vals else median(cy[k_step:min(nc, k_step + 5)])
    sharp = imm_post - imm_pre
    # The bent line separates a rise (its post slope keeps climbing
    # and it fits far better than two constants) from a step (its post
    # slope is flat through the plateau, so the bent line gains little
    # over the step model however it chases a slight plateau drift).
    bent_rise = False
    if k_bent is not None and sse_step > 0.0:
        post_span = ct[-1] - ct[k_bent]
        bent_rise = (sse_bent < sse_step * 0.75
                     and slope_bent * post_span >= LN(1.5))

    # Sparse data: a small apparent step can be correlated noise, so
    # demand a bigger separation before believing a change at all.
    sep_needed = LN(1.35) if nc < 30 else LN(1.12)
    rise = False
    early_level = median(cy[:max(5, nc // 5)])
    end_level = median(cy[-max(5, nc // 5):])
    if sep >= sep_needed and sharp >= LN(1.08) \
            and sse_null > 0.0 and sse_step < 0.88 * sse_null:
        # The middle-vs-late-third trend separates a rise that is
        # still climbing from a plateau; 1.10x (not 1.15x) is enough,
        # because a decelerating rise (steep first, then flattening)
        # has most of its climb behind it by the middle third, so
        # its middle-to-late gain is small but real, while a true
        # plateau's gain is noise-level (<= ~0.04 in log).
        if trend >= LN(1.10) or bent_rise:
            rise = True
    elif (end_level - early_level >= LN(1.30)
            and sse_null > 0.0 and sse_rise < 0.85 * sse_null
            and bent_rise):
        # A slow rise has no sharp jump across any split, so the
        # sharpness gate above cannot see it; the rise model fitting
        # far better than a flat line, with the bent line confirming
        # a sustained climb, is the evidence instead.  No separate
        # small-separation requirement: a slow 1.6x rise already
        # separates the step split's halves by more than 1.12x.
        rise = True
    if rise:
        # Onset.  The anchor is the last reading inside the baseline
        # band before the smoothed series crosses 1.2x.  It sits at
        # the onset when the rise starts fast, but late when the rise
        # is slow: the lag is (level at the anchor - baseline) /
        # local slope, so correct the anchor back by that amount.
        # When the readings just before the anchor are clearly above
        # the early baseline (drift > 1.18) and the rise itself is
        # slow (small bent slope), the anchor is unreliable: either
        # the baseline genuinely drifted before the rise, or the
        # rise is so slow that the anchor sits deep inside it.
        # Either way the bent line — which fits a drifting baseline
        # explicitly — is the honest onset, so the bent kink
        # replaces the anchor and the power-law average is skipped
        # (a slow exponential rise also defeats the power fit's
        # shape family).  The small-slope requirement matters: a
        # fast rise can trip the same drift reading through a steep
        # early climb, and its bent kink sits days early.
        fallback = (ct[k_rise - 1] + ct[k_rise]) / 2.0 if k_rise else ct[0]
        anchor = rise_onset(ct, cy, fallback)
        post_cnt = sum(1 for tt in active_times if tt >= anchor)
        if post_cnt <= 5 and tail_rule_c(ct, cy, active_times):
            return "insufficient_data", None
        early = median(cy[:max(5, nc // 5)])
        pre = [yy for tt, yy in zip(ct, cy) if anchor - 15.0 <= tt < anchor]
        drift = math.exp(median(pre) - early) if pre else 1.0
        onset = anchor
        if drift > 1.18 and k_bent is not None and slope_bent < 0.01:
            # The readings just before the anchor sit clearly above
            # the early baseline while the rise itself is slow
            # (small bent slope): either the baseline genuinely
            # drifted, or the rise is so slow the anchor sits deep
            # inside it.  Either way the anchor is unreliable and
            # the bent line — which fits a drifting baseline
            # explicitly — is the honest onset.  A fast rise
            # (large bent slope) can trip the same drift reading
            # through a steep early climb, so the rule needs the
            # small slope as well; without it a fast public example
            # (dev-1) is misread.
            onset = (ct[k_bent - 1] + ct[k_bent]) / 2.0
            return "sustained_rise", round(min(max(onset, t[0]), t[-1]), 4)
        if k_bent is not None and drift > 1.10 \
                and (ct[k_bent - 1] + ct[k_bent]) / 2.0 > anchor + 5.0:
            # The bent kink sits well after the anchor while the
            # pre-anchor level is already elevated: the anchor fired
            # on the pre-rise drift, not on the rise, so it is days
            # early and the lag correction only makes it earlier.
            # The bent kink, which separates drift from rise, is
            # the onset.  The elevated-drift requirement keeps this
            # from firing on a decelerating rise whose bent kink
            # lands late for a different reason (a flattening tail).
            onset = (ct[k_bent - 1] + ct[k_bent]) / 2.0
            return "sustained_rise", round(min(max(onset, t[0]), t[-1]), 4)
        if drift <= 1.18:
            # Baseline from readings well before the anchor; level at
            # the anchor from the smoothed series just before it (so
            # the window cannot straddle the onset).
            pre10 = [yy for tt, yy in zip(ct, cy) if tt < anchor - 10.0]
            base_level = median(pre10) if len(pre10) >= 5 else early
            rm = rolling_median(cy, 5)
            lvl = [rr for tt, rr in zip(ct, rm)
                   if anchor - 2.0 <= tt <= anchor]
            level_anchor = median(lvl) if lvl else rm[0]
            if k_bent is not None and ct[k_bent] <= anchor + 5.0:
                slope = slope_bent
            elif k_rise is not None:
                slope = line_slope(ct, cy, k_rise, nc)
            else:
                slope = 0.0
            if slope > 0.002:
                lag = (level_anchor - base_level) / slope
                if lag > 0.0:
                    # The cap is a guard against a noise-collapsed
                    # slope, not a claim about how slow a rise can
                    # be; 25 days covers the anchor lag of every
                    # rise fast enough to reach 1.5x within the
                    # post-onset span, and a slower rise is caught
                    # by the power-law fit below instead.
                    onset = anchor - min(lag, 25.0)
        # Shape-aware second opinion: the single-slope lag above
        # assumes the rise is log-linear, so it lands late on an
        # accelerating (value-space power) rise and early on a
        # value-linear one.  Averaging it with the power-law fit's
        # onset cancels the two biases against each other; each
        # estimator alone is within tolerance on the shapes it fits,
        # and their mean stays within tolerance on both families
        # (and on log-linear rises, where they nearly agree).  One
        # exception: a decisive p = 0.5 power win means a strongly
        # concave (saturating) rise, on which the lag correction is
        # systematically wrong (huge initial slope, small average
        # slope), so the power fit alone is the onset there.
        pow_fit = power_rise_onset(
            ct, cy, anchor,
            (ct[k_bent - 1] + ct[k_bent]) / 2.0 if k_bent else None)
        if pow_fit is not None:
            pow_tau, pow_p, pow_margin = pow_fit
            if pow_p == 0.5 and pow_margin is not None \
                    and pow_margin >= 2.5:
                onset = pow_tau
            else:
                onset = 0.5 * (onset + pow_tau)
        return "sustained_rise", round(min(max(onset, t[0]), t[-1]), 4)
    if sep >= sep_needed and sharp >= LN(1.08) \
            and sse_null > 0.0 and sse_step < 0.88 * sse_null:
        # The split midpoint is the transition centre: exact on both
        # public step examples (abrupt step and finite ramp alike),
        # refined by walking back through already-elevated readings.
        onset = step_onset(ct, cy, k_step)
        return "step_stable", round(min(max(onset, t[0]), t[-1]), 4)

    # No confirmed change: rule C, else no change.
    if tail_rule_c(ct, cy, active_times):
        return "insufficient_data", None
    return "no_change", None


def main(argv):
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    in_path = None
    out_path = None
    if len(argv) > 1:
        in_path = argv[1]
        if len(argv) > 2:
            out_path = argv[2]
    if in_path is None:
        try:
            names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
        except OSError:
            names = []
        if not names:
            # Fall back to a single JSON line on stdin.
            data = json.loads(sys.stdin.read())
            label, onset = classify(data["timestamps"], data["values"])
            sys.stdout.write(json.dumps({"label": label, "onset_time": onset},
                                        separators=(",", ":")) + "\n")
            return 0
        in_path = os.path.join(in_dir, names[0])
    with open(in_path, "r", encoding="utf-8") as fh:
        data = json.loads(fh.read())
    label, onset = classify(data["timestamps"], data["values"])
    out = json.dumps({"label": label, "onset_time": onset},
                     separators=(",", ":")) + "\n"
    if out_path is None:
        stem = os.path.splitext(os.path.basename(in_path))[0]
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, stem + ".out")
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
