"""Vibration trend classification and onset estimation.

Reads a JSON line {"timestamps": [...], "values": [...]} from each .in file in
MAKEFUN_INPUT_DIR and writes {"label": ..., "onset_time": ...} to the matching
.out file in MAKEFUN_OUTPUT_DIR.

Method (pure standard library, deterministic):
  1. Split off low "floor" readings logged during inactive periods (a tight,
     well separated low cluster in the value distribution). The remaining
     readings are the active series.
  2. Apply the insufficient-data rules on the active series (count and span),
     counting glitches as active readings, as the brief requires.
  3. Remove isolated sensor glitches (points that disagree with both
     neighbours while the neighbours agree with each other, plus deviating
     pairs).
  4. Segment the cleaned series with a dynamic-programming piecewise-linear
     fit over count-balanced bins, and interpret the segments: an elevated
     excursion that returns to baseline is a spike, a final level that keeps
     rising through the end is a sustained rise (checked with a flat-then-
     linear hockey-stick fit), a final flat higher level is a step.
  5. Confirm a candidate change against the brief's confirmation rules
     (pre-onset and post-onset counts and spans) and the end-of-series
     insufficient-data rule for short unconfirmed tails.
"""

import json
import math
import os
import sys

CHANGE_LABELS = ("sustained_rise", "step_stable", "spike_recovery")


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


def quantile(sorted_xs, q):
    n = len(sorted_xs)
    if n == 1:
        return sorted_xs[0]
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, n - 1)
    return sorted_xs[lo] + (sorted_xs[hi] - sorted_xs[lo]) * (pos - lo)


def robust_sigma(vals):
    """Robust per-point noise scale from successive differences."""
    if len(vals) < 3:
        return 0.0
    diffs = [vals[i + 1] - vals[i] for i in range(len(vals) - 1)]
    med = median(diffs)
    mad = median([abs(d - med) for d in diffs])
    return 1.4826 * mad / math.sqrt(2.0)


def split_floor(ts, vs):
    """Return (active_ts, active_vs) with low inactive floor readings removed."""
    n = len(vs)
    if n < 8:
        return ts, vs
    s = sorted(vs)
    for ref_q, frac in ((0.75, 0.35), (0.90, 0.50)):
        ref = quantile(s, ref_q)
        if ref <= 0:
            continue
        best = None
        for i in range(n - 1):
            cnt = i + 1
            if cnt > 0.92 * n:
                break
            if s[i] > frac * ref:
                continue
            if s[i] > 0:
                ratio = s[i + 1] / s[i]
            else:
                ratio = float("inf") if s[i + 1] > 0 else 1.0
            if ratio < 1.9:
                continue
            if (s[i] - s[0]) > (s[i + 1] - s[i]):
                continue
            if best is None or ratio > best[0]:
                best = (ratio, s[i])
        if best is not None:
            cut = best[1]
            ats = [t for t, v in zip(ts, vs) if v > cut]
            avs = [v for v in vs if v > cut]
            if len(avs) >= 4:
                return ats, avs
    # Peel fallback: a floor cluster whose top edge is bridged by slightly
    # higher floor readings defeats the gap test. Anchor on the 10th
    # percentile and accept the split only with a clear boundary ratio.
    p10 = quantile(s, 0.10)
    if p10 > 0:
        cut = p10 * 1.6
        below = [v for v in vs if v <= cut]
        above = [v for v in vs if v > cut]
        if 2 <= len(below) <= 0.6 * n and len(above) >= 4:
            # A sprinkled floor reaches into the last quarter of the series;
            # a genuine low early baseline (a rise's starting level) does not.
            late = ts[0] + 0.75 * (ts[-1] - ts[0])
            n_late_below = sum(1 for t, v in zip(ts, vs) if v <= cut and t >= late)
            if max(below) > 0 and min(above) / max(below) >= 1.05 \
                    and median(above) >= 2.2 * max(below) \
                    and n_late_below >= 2:
                ats = [t for t, v in zip(ts, vs) if v > cut]
                avs = [v for v in vs if v > cut]
                return ats, avs
    return ts, vs


def deglitch(ts, vs, sigma):
    """Mask isolated glitches: single points and pairs that disagree with
    agreeing neighbours. Returns the cleaned (ts, vs)."""
    n = len(vs)
    if n < 5:
        return ts, vs
    scale = max(vs) if vs else 0.0
    keep = [True] * n

    def dev_limit(ref):
        return max(6.0 * sigma, 0.30 * abs(ref))

    for i in range(1, n - 1):
        a, b = vs[i - 1], vs[i + 1]
        avg = 0.5 * (a + b)
        if abs(a - b) <= max(3.0 * sigma, 0.12 * max(abs(avg), 1e-12)):
            if abs(vs[i] - avg) > dev_limit(avg):
                keep[i] = False
    # endpoints against the median of the next/previous three
    head = median(vs[1:4])
    if abs(vs[0] - head) > max(6.0 * sigma, 0.35 * abs(head)):
        keep[0] = False
    tail = median(vs[n - 4:n - 1])
    if abs(vs[n - 1] - tail) > max(6.0 * sigma, 0.35 * abs(tail)):
        keep[n - 1] = False
    # deviating consecutive pairs
    idx = [i for i in range(n) if keep[i]]
    if len(idx) >= 8:
        rem = [vs[i] for i in idx]
        drop = set()
        for j in range(1, len(idx) - 1):
            lo = median(rem[max(0, j - 3):j])
            hi = median(rem[j + 1:j + 4])
            ref = 0.5 * (lo + hi)
            if abs(rem[j] - ref) > dev_limit(ref) and abs(lo - hi) <= max(
                    3.0 * sigma, 0.12 * max(abs(ref), 1e-12)):
                drop.add(idx[j])
        for i in drop:
            keep[i] = False
    cts = [t for t, k in zip(ts, keep) if k]
    cvs = [v for v, k in zip(vs, keep) if k]
    if len(cvs) < max(6, n // 3):
        return ts, vs
    return cts, cvs


class Bins:
    """Count-balanced bins over the cleaned series, values scaled by the
    series median so the fits are well conditioned."""

    def __init__(self, ts, vs, target=160):
        self.scale = median(vs) if vs else 1.0
        if self.scale <= 0:
            self.scale = max(vs) if vs and max(vs) > 0 else 1.0
        m = len(ts)
        nb = min(m, target)
        size = max(1, (m + nb - 1) // nb)
        self.t = []
        self.y = []
        self.t0 = []
        self.t1 = []
        for a in range(0, m, size):
            b = min(m, a + size)
            self.t.append(median(ts[a:b]))
            self.y.append(median(vs[a:b]) / self.scale)
            self.t0.append(ts[a])
            self.t1.append(ts[b - 1])
        self.n = len(self.t)
        # prefix sums for O(1) linear-fit SSE on any bin interval
        n = self.n
        self.p1 = [0.0] * (n + 1)
        self.pt = [0.0] * (n + 1)
        self.ptt = [0.0] * (n + 1)
        self.py = [0.0] * (n + 1)
        self.pty = [0.0] * (n + 1)
        self.pyy = [0.0] * (n + 1)
        for i in range(n):
            tt = self.t[i]
            yy = self.y[i]
            self.p1[i + 1] = self.p1[i] + 1.0
            self.pt[i + 1] = self.pt[i] + tt
            self.ptt[i + 1] = self.ptt[i] + tt * tt
            self.py[i + 1] = self.py[i] + yy
            self.pty[i + 1] = self.pty[i] + tt * yy
            self.pyy[i + 1] = self.pyy[i] + yy * yy

    def fit(self, a, b):
        """Least-squares line on bins [a, b): (sse, intercept, slope) with the
        line expressed as y = intercept + slope * t."""
        cnt = self.p1[b] - self.p1[a]
        st = self.pt[b] - self.pt[a]
        stt = self.ptt[b] - self.ptt[a]
        sy = self.py[b] - self.py[a]
        sty = self.pty[b] - self.pty[a]
        syy = self.pyy[b] - self.pyy[a]
        denom = cnt * stt - st * st
        if denom <= 1e-12:
            slope = 0.0
            intercept = sy / cnt if cnt else 0.0
        else:
            slope = (cnt * sty - st * sy) / denom
            intercept = (sy - slope * st) / cnt
        sse = syy - 2.0 * intercept * sy - 2.0 * slope * sty \
            + cnt * intercept * intercept + 2.0 * intercept * slope * st \
            + slope * slope * stt
        return max(sse, 0.0), intercept, slope

    def const_fit(self, a, b):
        cnt = self.p1[b] - self.p1[a]
        sy = self.py[b] - self.py[a]
        syy = self.pyy[b] - self.pyy[a]
        mean = sy / cnt if cnt else 0.0
        return max(syy - cnt * mean * mean, 0.0), mean


def segment(bins, max_seg=6):
    """Dynamic-programming piecewise-linear segmentation.
    Returns a list of (a, b, intercept, slope) bin intervals."""
    n = bins.n
    if n == 0:
        return []
    min_len = 3 if n >= 18 else 1
    # noise scale of bin values from successive differences
    diffs = [bins.y[i + 1] - bins.y[i] for i in range(n - 1)]
    if diffs:
        med = median(diffs)
        bsig = 1.4826 * median([abs(d - med) for d in diffs]) / math.sqrt(2.0)
    else:
        bsig = 0.0
    bsig = max(bsig, 1e-4)
    penalty = 6.0 * bsig * bsig * math.log(max(n, 3))
    cost = [[0.0] * (n + 1) for _ in range(n + 1)]
    for a in range(n):
        for b in range(a + 1, n + 1):
            cost[a][b] = bins.fit(a, b)[0]
    inf = float("inf")
    # dp[k][b] = best penalised cost covering bins [0, b) with k segments
    kmax = min(max_seg, max(1, n // max(min_len, 1)))
    dp = [[inf] * (n + 1) for _ in range(kmax + 1)]
    par = [[-1] * (n + 1) for _ in range(kmax + 1)]
    dp[0][0] = 0.0
    for k in range(1, kmax + 1):
        for b in range(1, n + 1):
            best = inf
            besta = -1
            for a in range(0, b):
                if dp[k - 1][a] == inf:
                    continue
                if b - a < min_len and not (k == 1 and b == n):
                    continue
                if a > 0 and a < min_len:
                    continue
                c = dp[k - 1][a] + cost[a][b] + penalty
                if c < best:
                    best = c
                    besta = a
            dp[k][b] = best
            par[k][b] = besta
    bestk = 1
    bestv = inf
    for k in range(1, kmax + 1):
        if dp[k][n] < bestv:
            bestv = dp[k][n]
            bestk = k
    segs = []
    b = n
    k = bestk
    while k >= 1 and b > 0:
        a = par[k][b]
        if a < 0:
            a = 0
        _, ic, sl = bins.fit(a, b)
        segs.append((a, b, ic, sl))
        b = a
        k -= 1
    segs.reverse()
    return segs


def seg_level(bins, seg, when):
    a, b, ic, sl = seg
    if when == "start":
        t = bins.t[a]
    elif when == "end":
        t = bins.t[b - 1]
    else:
        t = 0.5 * (bins.t[a] + bins.t[b - 1])
    return ic + sl * t


def refine_crossing(ts, vs, level, start_idx, need=3):
    """First index >= start_idx whose value crosses level and is followed by
    readings that mostly stay across it. Returns index or None."""
    n = len(vs)
    for i in range(start_idx, n):
        if vs[i] >= level:
            nxt = vs[i:i + need]
            if sum(1 for x in nxt if x >= level) >= min(2, len(nxt)):
                return i
    return None


def classify(ts, vs):
    n = len(vs)
    if n < 4:
        return "insufficient_data", None
    ats, avs = split_floor(ts, vs)
    # Rule A: fewer than 15 active readings.
    if len(avs) < 15:
        return "insufficient_data", None
    # Rule B: active span under 14 days.
    if ats[-1] - ats[0] < 14.0:
        return "insufficient_data", None
    sigma = robust_sigma(avs)
    cts, cvs = deglitch(ats, avs, sigma)
    if len(cvs) < 10:
        cts, cvs = ats, avs
    base_ref = median(cvs)
    if base_ref <= 0:
        base_ref = max(cvs) if cvs else 1.0
    # Change threshold: relative to the early baseline level.
    early = [v for t, v in zip(cts, cvs) if t <= cts[0] + max(10.0, 0.2 * (cts[-1] - cts[0]))]
    base = median(early) if early else base_ref
    if base <= 0:
        base = base_ref
    # Noise from residuals around a rolling median, so a genuine trend does
    # not inflate the scale the way raw successive differences would.
    if len(cvs) >= 5:
        res = []
        for i in range(len(cvs)):
            lo = max(0, i - 2)
            hi = min(len(cvs), i + 3)
            res.append(cvs[i] - median(cvs[lo:hi]))
        med_res = median(res)
        csigma = 1.4826 * median([abs(r - med_res) for r in res])
    else:
        csigma = robust_sigma(cvs)
    rel_noise = csigma / base if base > 0 else 0.0
    delta = min(0.5, max(0.14, 3.5 * rel_noise))

    bins = Bins(cts, cvs)
    segs = segment(bins)
    if not segs:
        return "no_change", None
    scale = bins.scale
    base_s = base / scale

    def lvl(seg, when="mid"):
        return seg_level(bins, seg, when)

    first = segs[0]
    last = segs[-1]
    end_level = lvl(last, "end")
    # Candidates: (kind, seg_index_where_change_starts, strength)
    candidates = []
    spike_onsets = []
    # Spike: an elevated run of segments that is followed by recovery.
    elev = [lvl(s) >= base_s * (1.0 + delta) for s in segs]
    i = 0
    while i < len(segs):
        if elev[i] and i > 0:
            j = i
            while j + 1 < len(segs) and elev[j + 1]:
                j += 1
            if j < len(segs) - 1:
                after = lvl(segs[-1], "end")
                peak_s = max(lvl(segs[k]) for k in range(i, j + 1))
                if after <= base_s * (1.0 + 0.6 * delta) or \
                        after <= base_s + 0.35 * (peak_s - base_s):
                    # Novelty: an earlier bin level close to this peak
                    # marks a recurring operating level, not a spike.
                    peak = peak_s * scale
                    start_bin = segs[i][0]
                    earlier_max = max((bins.y[b] * scale for b in range(start_bin)),
                                      default=0.0)
                    novel = earlier_max < base + 0.7 * (peak - base)
                    # A decaying segment right after a long gap is a
                    # restart transient, not a spike.
                    gap_before = bins.t0[start_bin] - bins.t1[start_bin - 1] \
                        if start_bin > 0 else 0.0
                    _, _, _, seg_slope = segs[i]
                    decays = seg_slope < 0 and \
                        lvl(segs[i], "start") - lvl(segs[i], "end") >= \
                        0.3 * (lvl(segs[i], "start") - base_s)
                    if novel and not (gap_before >= 5.0 and decays):
                        candidates.append(("spike_recovery", i, lvl(segs[i]) - base_s))
            i = j + 1
        else:
            i += 1
    # Spike scan on bin levels, independent of the segmentation: an
    # elevated run of bins followed by a sustained return near baseline.
    bin_levels = [y * scale for y in bins.y]
    # 3-bin rolling median for run detection, so one interleaved baseline
    # reading inside an excursion does not split the run.
    bin_smooth = []
    for bi2 in range(bins.n):
        lo = max(0, bi2 - 1)
        hi = min(bins.n, bi2 + 2)
        bin_smooth.append(median(bin_levels[lo:hi]))
    thr_hi = base * (1.0 + delta)
    thr_lo = base * (1.0 + 0.6 * delta)
    bi = 0
    while bi < bins.n:
        if bin_smooth[bi] >= thr_hi and bi > 0:
            bj = bi
            while bj + 1 < bins.n and bin_smooth[bj + 1] >= base * (1.0 + 0.3 * delta):
                bj += 1
            run_span = bins.t1[bj] - bins.t0[bi]
            run_peak = max(bin_levels[bi:bj + 1]) if bj >= bi else 0.0
            # Recovery counts when the final level is back near baseline
            # or has given back at least two thirds of the elevation.
            recovered = bj < bins.n - 1 and (
                bin_levels[-1] <= thr_lo
                or bin_levels[-1] <= base + 0.35 * (run_peak - base))
            if recovered and run_span >= 1.5:
                # A decaying burst right after a long gap is a restart
                # transient, not a spike.
                gap_before = bins.t0[bi] - bins.t1[bi - 1] if bi > 0 else 0.0
                run_vals = bin_levels[bi:bj + 1]
                run_smooth = bin_smooth[bi:bj + 1]
                third = max(1, len(run_smooth) // 3)
                decays = median(run_smooth[-third:]) < 0.7 * median(run_smooth[:third])
                # Novelty: an earlier level close to this peak marks a
                # recurring operating level, not a spike.
                peak0 = max(run_vals)
                earlier_max = max(bin_levels[:bi], default=0.0)
                novel = earlier_max < base + 0.7 * (peak0 - base)
                if novel and not (gap_before >= 5.0 and decays):
                    peak = max(run_vals)
                    mid = base + 0.25 * (peak - base)
                    lo_idx = 0
                    while lo_idx < len(cts) and cts[lo_idx] < bins.t0[bi] - 5.0:
                        lo_idx += 1
                    idx = refine_crossing(cts, cvs, mid, lo_idx)
                    if idx is None:
                        onset_s = bins.t0[bi]
                    elif idx == 0:
                        onset_s = cts[0]
                    else:
                        onset_s = 0.5 * (cts[idx - 1] + cts[idx])
                    candidates.append(("spike_recovery", -1, peak / scale - base_s))
                    spike_onsets.append(onset_s)
            bi = bj + 1
        else:
            bi += 1
    # End-elevated: step or rise. A step crosses most of its elevation in a
    # short window and then stays near the new level; a sustained rise takes
    # a long window to cross, or keeps climbing well past the crossing.
    if end_level >= base_s * (1.0 + delta):
        # Find where the final elevated run begins.
        j = len(segs) - 1
        while j > 0 and lvl(segs[j - 1]) >= base_s * (1.0 + 0.5 * delta):
            j -= 1
        e_abs = end_level * scale - base
        lo_thr = base + 0.3 * e_abs
        hi_thr = base + 0.7 * e_abs
        bin_levels = [y * scale for y in bins.y]
        a_idx = -1
        for bi, lv in enumerate(bin_levels):
            if lv <= lo_thr:
                a_idx = bi
        b_idx = -1
        if a_idx >= 0:
            for bi in range(a_idx + 1, len(bin_levels)):
                if bin_levels[bi] >= hi_thr:
                    b_idx = bi
                    break
        kind = "sustained_rise"
        if a_idx >= 0 and b_idx > a_idx:
            window = bins.t[b_idx] - bins.t[a_idx]
            # A long reading gap inside the window means the transition
            # happened while the sensor was inactive: a step across the
            # gap, however wide the gap is.
            max_gap = 0.0
            for ti in range(len(cts) - 1):
                if bins.t[a_idx] <= cts[ti] and cts[ti + 1] <= bins.t[b_idx]:
                    max_gap = max(max_gap, cts[ti + 1] - cts[ti])
            post_rise = end_level * scale - bin_levels[b_idx]
            if (window <= 8.0 or max_gap >= 5.0) and post_rise <= 0.5 * e_abs:
                kind = "step_stable"
        candidates.append((kind, j, end_level - base_s))

    def onset_for(kind, segi):
        seg = segs[segi]
        tstart = bins.t0[seg[0]]
        if kind == "spike_recovery":
            peak = max(lvl(segs[k]) for k in range(segi, len(segs)))
            mid = base + 0.25 * (peak * scale - base)
            idx = refine_crossing(cts, cvs, mid, 0)
            # restrict to crossings near/after the segment start
            lo_idx = 0
            while lo_idx < len(cts) and cts[lo_idx] < tstart - 5.0:
                lo_idx += 1
            idx = refine_crossing(cts, cvs, mid, lo_idx)
            if idx is None:
                return tstart
            if idx == 0:
                return cts[0]
            return 0.5 * (cts[idx - 1] + cts[idx])
        if kind == "step_stable":
            plateau = lvl(last, "mid") * scale
            mid = base + 0.2 * (plateau - base)
            lo_idx = 0
            while lo_idx < len(cts) and cts[lo_idx] < tstart - 5.0:
                lo_idx += 1
            idx = refine_crossing(cts, cvs, mid, lo_idx)
            if idx is None:
                return tstart
            if idx == 0:
                return cts[0]
            return 0.5 * (cts[idx - 1] + cts[idx])
        # Sustained rise: the boundary where the final elevated run's
        # segments begin, blended with a continuous hinge fit over the
        # bins around the boundary; if the run starts at the first
        # segment, fall back to the first sustained crossing of half the
        # detection margin above baseline by a rolling median.
        if segi > 0:
            a_bin = segs[segi][0]
            boundary = 0.5 * (bins.t1[a_bin - 1] + bins.t0[a_bin])
            # Local two-line refinement: the best split of the bins in a
            # window around the boundary, each side fit by its own line.
            lo_b = a_bin
            while lo_b > 0 and bins.t[lo_b] > boundary - 20.0:
                lo_b -= 1
            hi_b = a_bin
            while hi_b < bins.n and bins.t[hi_b] < boundary + 25.0:
                hi_b += 1
            best = None
            for sb in range(lo_b + 2, hi_b - 1):
                tot = bins.fit(lo_b, sb)[0] + bins.fit(sb, hi_b)[0]
                if best is None or tot < best[0]:
                    best = (tot, sb)
            if best is not None:
                sb = best[1]
                refined = 0.5 * (bins.t1[sb - 1] + bins.t0[sb])
                # Trust the refinement only when it roughly agrees with
                # the segment boundary; a convex rise makes a two-line
                # fit wander far from the kink.
                if abs(refined - boundary) <= 6.0:
                    return 0.5 * (boundary + refined)
            return boundary
        m = len(cvs)
        smooth = []
        for i in range(m):
            lo = max(0, i - 2)
            hi = min(m, i + 3)
            smooth.append(median(cvs[lo:hi]))
        suf_min = [0.0] * (m + 1)
        suf_min[m] = float("inf")
        for i in range(m - 1, -1, -1):
            suf_min[i] = min(smooth[i], suf_min[i + 1])
        for frac, keep_frac in ((1.0, 0.3), (0.5, 0.05)):
            thr = base * (1.0 + frac * delta)
            floor_ok = base * (1.0 + keep_frac * delta)
            for i in range(m):
                if smooth[i] >= thr and suf_min[i] >= floor_ok:
                    if i == 0:
                        return cts[0]
                    return 0.5 * (cts[i - 1] + cts[i])
        return tstart

    def confirm(kind, onset):
        """Apply the brief's confirmation rules. Returns one of
        'ok', 'tail_c', 'reject'."""
        pre = [t for t in ats if t < onset]
        post = [t for t in ats if t >= onset]
        if len(pre) < 6 or (len(pre) >= 2 and pre[-1] - pre[0] < 10.0) or len(pre) < 2:
            return "reject"
        if len(post) >= 7 and post[-1] - post[0] >= 10.0:
            return "ok"
        if len(post) <= 5 and pre:
            mid = 0.5 * (pre[-1] + post[0]) if post else pre[-1]
            if ats[-1] - mid < 7.0:
                return "tail_c"
            return "reject"
        if len(post) <= 6:
            mid = 0.5 * (pre[-1] + post[0]) if post else pre[-1]
            if ats[-1] - mid < 7.0:
                return "tail_c"
            return "reject"
        # 7+ post-onset readings spanning under 10 days: not confirmable.
        return "reject"

    def spike_veto(onset):
        """True when the elevated bin run at this onset is a restart
        transient (decaying burst right after a long gap) or a recurring
        operating level rather than a genuine spike."""
        levels = [y * scale for y in bins.y]
        smooth = []
        for bi2 in range(bins.n):
            lo = max(0, bi2 - 1)
            hi = min(bins.n, bi2 + 2)
            smooth.append(median(levels[lo:hi]))
        thi = base * (1.0 + delta)
        bi = 0
        while bi < bins.n:
            if smooth[bi] >= thi and bi > 0:
                bj = bi
                while bj + 1 < bins.n and smooth[bj + 1] >= base * (1.0 + 0.3 * delta):
                    bj += 1
                if bins.t0[bi] >= onset - 5.0:
                    # The first elevated run at or after the onset is the
                    # candidate's own excursion (a post-gap onset estimate
                    # sits at the gap's midpoint, before the run itself).
                    gap_before = bins.t0[bi] - bins.t1[bi - 1] if bi > 0 else 0.0
                    run_vals = levels[bi:bj + 1]
                    run_smooth = smooth[bi:bj + 1]
                    third = max(1, len(run_smooth) // 3)
                    decays = median(run_smooth[-third:]) < 0.7 * median(run_smooth[:third])
                    if gap_before >= 5.0 and decays:
                        return True
                    peak = max(run_vals)
                    earlier_max = max(levels[:bi], default=0.0)
                    if earlier_max >= base + 0.7 * (peak - base):
                        return True
                    return False
                bi = bj + 1
            else:
                bi += 1
        return False

    tail_c_found = False
    # Evaluate candidates in time order; the earliest confirmed change wins.
    cand_eval = []
    for kind, segi, strength in candidates:
        if segi == -1:
            onset = spike_onsets.pop(0)
        else:
            onset = onset_for(kind, segi)
        onset = min(max(onset, ts[0]), ts[-1])
        cand_eval.append((onset, kind, strength))
    # Strongest candidate first: competing readings of one excursion (a
    # spike that mostly recovers also leaves a small residual step) are
    # decided by the dominant feature, not by a noisy early crossing.
    cand_eval.sort(key=lambda c: (-c[2], c[0]))
    for onset, kind, strength in cand_eval:
        if kind == "spike_recovery" and spike_veto(onset):
            continue
        verdict = confirm(kind, onset)
        if verdict == "ok":
            return kind, onset
        if verdict == "tail_c":
            tail_c_found = True
    if tail_c_found:
        return "insufficient_data", None

    # Rule C scan: a clear short elevated tail the segmentation may have
    # smoothed over, with no earlier confirmed change.
    tail = tail_departure(cts, cvs, base, delta)
    if tail is not None:
        first_elev_t, last_pre_t = tail
        mid = 0.5 * (last_pre_t + first_elev_t)
        if ats[-1] - mid < 7.0:
            return "insufficient_data", None
    return "no_change", None


def tail_departure(cts, cvs, base, delta):
    """Detect a suffix of 2..5 cleaned readings clearly above baseline,
    preceded by readings near baseline, with no earlier similar high regime
    and no strong decay (which would mark a restart transient).
    Returns (first_elevated_t, last_pre_t) or None."""
    n = len(cvs)
    if n < 8:
        return None
    thr = base * (1.0 + delta)
    k = 0
    for i in range(n - 1, -1, -1):
        if cvs[i] >= thr:
            k += 1
        else:
            break
    if k < 2 or k > 5:
        return None
    pre = cvs[:n - k]
    if not pre:
        return None
    if median(pre) > base * (1.0 + 0.5 * delta):
        return None
    if max(pre) >= 0.9 * median(cvs[n - k:]):
        return None
    suf = cvs[n - k:]
    if len(suf) >= 3 and suf[-1] < 0.6 * suf[0]:
        return None
    return cts[n - k], cts[n - k - 1]


def solve(data):
    ts = [float(x) for x in data["timestamps"]]
    vs = [float(x) for x in data["values"]]
    label, onset = classify(ts, vs)
    if label in CHANGE_LABELS:
        onset = min(max(float(onset), ts[0]), ts[-1])
        return {"label": label, "onset_time": round(onset, 4)}
    return {"label": label, "onset_time": None}


def main(argv):
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    files = []
    if len(argv) > 1 and os.path.isfile(argv[1]):
        files = [argv[1]]
        in_dir = os.path.dirname(os.path.abspath(argv[1]))
    elif os.path.isdir(in_dir):
        files = [os.path.join(in_dir, f) for f in sorted(os.listdir(in_dir))
                 if f.endswith(".in")]
    os.makedirs(out_dir, exist_ok=True)
    for path in files:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.loads(fh.readline())
        ans = solve(data)
        stem = os.path.splitext(os.path.basename(path))[0]
        out_path = os.path.join(out_dir, stem + ".out")
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(ans) + "\n")
        try:
            os.chmod(out_path, 0o644)
        except OSError:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
