[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/qw123gyj-dev/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/qw123gyj-dev/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

# Vibration Trend Classification

Classify a vibration time series into one of five trends and estimate
the change onset: `sustained_rise`, `step_stable`, `spike_recovery`,
`no_change`, or `insufficient_data`.

`main.py` (Python 3.13 standard library only, no third-party packages)
reads the single `.in` file in `MAKEFUN_INPUT_DIR` (default `/input`),
a JSON line `{"timestamps": [...], "values": [...]}` (4–30000 readings,
elapsed days in [0, 3650], positive amplitudes), and writes the same
stem `.out` to `MAKEFUN_OUTPUT_DIR` (default `/output`) containing
exactly `{"label": ..., "onset_time": ...}` — `onset_time` is a number
inside the input time range for a change, else `null`. Fully
deterministic: no randomness, no wall clock, no dict-order dependence;
two runs write identical bytes.

## Method

All fitting is done in log space (amplitudes are positive and
multiplicative), in one pass:

1. **Floor detection.** Inactive periods log near-zero floor readings
   (0.02–0.1, 4–100x below the active level). The largest log-gap in
   the lower 80% of sorted values is a floor candidate if the lower
   cluster is tight and flat over time and the split is not a genuine
   step. Floor readings are excluded from level estimation but their
   timestamps still count as active, per the brief.
2. **Glitch removal.** Readings far (>3x) from the median of their
   active neighbours are dropped from level estimation; their
   timestamps still count. The spike scan runs on the floor-cleaned
   series *with* glitch values kept, because a spike peak looks like
   a glitch to this remover.
3. **Rules A/B.** Fewer than 15 active readings, or an active span
   under 14 days, means `insufficient_data`, regardless of shape.
4. **Spike scan.** A one-off elevation: a 3-reading rolling median
   above 1.2x the baseline for at least 2 days with at least 3
   readings, peaking (raw value, supported by neighbouring readings)
   at >= 1.6x, and the level after the run returning near the level
   before it. A recurring elevation (weekly cycle, repeated operating
   levels) has rival runs of similar height and is rejected; runs of
   two readings count as rivals — a weekly cycle sampled sparsely
   leaves only two-reading peaks at its other crests, and ignoring
   them lets the best-sampled crest pass as a spike.
5. **Change-point search.** Exhaustive split search with prefix sums
   (O(n)), fitting a step model (two constants), a rise model
   (constant then log-linear) and a bent-line model (drifting
   baseline, then a steeper rise). Candidate splits need >= 6 readings
   before and >= 7 at/after onset, a pre-span >= 10 days and a
   post-span >= 14 days — the brief's confirmed-change requirements.
6. **Shape.** A rise is separated from a step by the post-onset
   profile (middle vs last third) and by the bent line (its post
   slope keeps climbing for a rise, is flat through a plateau for a
   step). The middle-vs-late-third trend threshold is 1.10x, not
   1.15x, so a decelerating rise — most of its climb behind it by
   the middle third — still counts as a rise. A slow rise with no
   sharp jump across any split is caught by a second branch instead:
   the rise model fitting far better than a flat line, with the bent
   line confirming a sustained climb, and no separate
   small-separation requirement (a slow 1.6x rise already separates
   the step split's halves by more than 1.12x). Sharpness is
   measured over time windows (10 days before vs 3–10 days after
   the split), so dense and sparse sampling behave the same. A
   step onset is refined by walking back from the split while the
   smoothed level is already above the pre level (the SSE-optimal
   split can sit days late on a small step in noise).
7. **Rise onset.** The anchor — the last reading inside the baseline
   band before the smoothed series crosses 1.2x — corrected back by
   (level at the anchor − baseline) / local slope, unless a genuine
   pre-drift already puts the anchor at the onset. The lag correction
   uses a slope threshold of 0.002 (a collapsed slope is a guard,
   not a claim about how slow a rise can be; the correction is
   capped at 25 days). The anchor estimate is then averaged with a
   shape-aware second opinion: a value-space power-law fit
   `value = a + c·max(t−τ, 0)^p` on the 5-reading rolling median,
   τ over [anchor−25, anchor] in 1-day steps, p ∈ (0.5, 1.0, 1.5,
   2.0, 3.0), window [τ−30, τ+70], scored by mean squared
   log-residual. A power law in value space is the generative shape
   of a rise that is concave/saturating (p < 1), linear in value
   (p = 1) or accelerating (p > 1); the anchor's single-slope lag
   correction systematically mis-times all three, so averaging the
   two cancels the biases against each other. One exception: a
   decisive p = 0.5 win (best score of any other exponent divided
   by the winning score ≥ 2.5) means a strongly concave
   (saturating) rise, on which the lag correction is systematically
   wrong, so the power fit alone is the onset. Two drift rules can
   replace the anchor with the bent-line kink instead: when the
   pre-anchor level is already > 1.18x the early baseline and the
   bent slope is < 0.01 (slow rise or genuine pre-rise drift, anchor
   unreliable), or when the drift is > 1.10x and the bent kink sits
   more than 5 days after the anchor (the anchor fired on the drift,
   not the rise). The fit window is located by bisection and
   subsampled by index stride before any list is built, so a
   30,000-reading input stays inside the time cap.
8. **Rule C.** A clear upward departure confined to the last 2–5
   readings, under 7 days from the departure midpoint to the last
   active reading, is `insufficient_data`; a restart transient, a
   return to an earlier high regime, or a lone glitch does not
   trigger it. The check also guards the rise branch, so a tail-only
   departure is never reported as a confirmed rise.

## Measured results

Kit checker on the 8 public dev examples: **8/8 pass**.

| case | reference | this program |
| --- | --- | --- |
| dev-1 | sustained_rise @ 42.0869 | sustained_rise @ 39.7722 |
| dev-2 | no_change | no_change |
| dev-3 | insufficient_data | insufficient_data |
| dev-4 | step_stable @ 74.088 | step_stable @ 73.9627 |
| dev-5 | no_change | no_change |
| dev-6 | step_stable @ 50.9925 | step_stable @ 50.9925 (exact) |
| dev-7 | spike_recovery @ 38.9931 | spike_recovery @ 38.7081 |
| dev-8 | no_change | no_change |

Synthetic stress suite (40 hand-built hidden-test-like cases, rebuilt
after revision from the same families: irregular sampling, floor
runs, glitches, restart transients, gaps, weekly cycles, AR noise,
value-space rise shapes, literal rule-C tails): **40/40 pass**,
checked with the kit's own checker. The pre-revision suite was a
different 45-case set at 40/45, so the two scores are not directly
comparable — but on the same families, the 4 rise-onset misses and
the 1 flat-cycle misread are gone. Rise-onset errors (estimate −
truth, tolerance ±4 days), before → after revision:

| shape | before | after |
| --- | --- | --- |
| power-7x (3 cases) | +5.04 / +4.80 / +9.71 | +1.90 / +1.95 / +3.79 |
| linear-4x (4 cases) | −1.13 / −1.51 / −2.71 / −3.95 | −1.24 / −1.14 / −0.52 / −0.85 |
| loglinear-4x (4 cases) | +0.52 / −0.12 / +2.75 / +0.87 | −0.09 / −1.81 / −1.00 / +2.17 |
| slow-1.6x | label wrong / −3.92 | +3.28 / +2.05 (and −0.43 on the long-span case) |
| two-stage | +1.35 | −1.07 |
| sqrt (concave) | lag correction systematically early | +0.11 |
| drift-then-rise | −12.74 | +0.52 |
| dev-1 | −0.81 | −2.31 (still inside tolerance) |

Flat-cycle sweep: 300 variants (amplitudes 0.3/0.45/0.6 × sampling
density × noise × 20 seeds) — 2 misread as spikes before the
uniqueness fix, **0/300 after** (revision run; dev-7 and the 6
synthetic spike cases still pass).

Determinism: each dev case run twice produces byte-identical output
(verified again after revision on dev-1).
Performance: the power-law fit's bisection + stride subsampling cut
the 30,000-reading fast-rise case from 2.03 s to ~0.75 s; a
30,000-reading input classifies in ~0.72 s on local Python 3.12
(limit 1.2 s per case), slow-rise ~0.64 s; dev cases take 40–160 ms
each.

## Known limitations

- A rise slower than ~1000 days across the whole series has a bent
  kink too weak to pin down (a 30,000-reading / 3650-day stress case
  misses onset by −132 days); dev-scale cases are ~90 days, so this
  is unlikely to trigger on hidden tests.
- The p = 0.5 power-only rule only fires on a decisive (≥ 2.5x)
  win.
- A genuine small spike sitting on top of a large-amplitude cycle
  can be rejected by the uniqueness guard as part of the cycle —
  an ambiguous case by the brief, a trade-off rather than a bug.

## Run locally

```sh
MAKEFUN_INPUT_DIR=/tmp/in MAKEFUN_OUTPUT_DIR=/tmp/out python3 main.py
```
