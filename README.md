# Vibration Trend Classification and Onset Estimation

A small Python program that reads an irregularly sampled vibration series,
classifies its underlying trend, and estimates when a change began.

Labels: `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`,
`insufficient_data`. For a change, the program also reports `onset_time`,
the estimated start of the change in the same time units as the input
(elapsed days). For no change or insufficient data, `onset_time` is null.

Pure Python 3 standard library. No dependencies, no network, deterministic.

## Quickstart

One command, from the repository root:

```sh
mkdir -p /tmp/vib-in /tmp/vib-out && printf '%s\n' '{"timestamps": [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0, 24.0, 26.0, 28.0, 30.0, 32.0, 34.0, 36.0, 38.0, 40.0, 42.0, 44.0, 46.0, 48.0, 50.0, 52.0, 54.0, 56.0, 58.0, 60.0, 62.0, 64.0, 66.0, 68.0, 70.0, 72.0, 74.0, 76.0, 78.0], "values": [1.001, 1.014, 0.986, 1.011, 1.028, 1.012, 1.047, 0.973, 1.002, 0.979, 0.976, 0.994, 1.007, 1.013, 1.015, 1.067, 1.026, 0.952, 1.006, 0.981, 1.585, 1.639, 1.593, 1.541, 1.609, 1.591, 1.565, 1.572, 1.581, 1.599, 1.587, 1.602, 1.655, 1.576, 1.576, 1.593, 1.633, 1.579, 1.643, 1.561]}' > /tmp/vib-in/demo.in && MAKEFUN_INPUT_DIR=/tmp/vib-in MAKEFUN_OUTPUT_DIR=/tmp/vib-out python3 main.py && cat /tmp/vib-out/demo.out
```

Expected output (a step up at day 40):

```json
{"label": "step_stable", "onset_time": 39.0}
```

## Input and output

`main.py` processes every `.in` file in the directory named by
`MAKEFUN_INPUT_DIR` (default `/input`) and writes a matching `.out` file
into `MAKEFUN_OUTPUT_DIR` (default `/output`). A single input file can
also be passed as a command line argument.

Each `.in` file holds one JSON object on one line:

```json
{"timestamps": [0.0, 1.5, 3.1], "values": [1.02, 0.98, 1.05]}
```

`timestamps` are strictly increasing elapsed days; `values` are the
matching positive amplitudes. Each `.out` file holds one JSON object:

```json
{"label": "step_stable", "onset_time": 39.0}
```

## How it works

1. Low floor readings logged during inactive periods are split off as a
   tight, well separated low cluster in the value distribution. What
   remains is the active series.
2. The insufficient-data rules are applied to the active series: fewer
   than 15 active readings, or an active span under 14 days, settles the
   label before any shape analysis.
3. Isolated sensor glitches (points that disagree with both neighbours
   while the neighbours agree with each other, plus deviating pairs) are
   removed. Glitch timestamps still count as active readings for the
   count and span rules.
4. The cleaned series is segmented by a dynamic-programming
   piecewise-linear fit over count-balanced bins. The segments are then
   interpreted: an elevated excursion that returns near the baseline is
   a spike, a final level reached through a short transition window is
   a step, and a level that keeps rising through the end is a sustained
   rise (its onset is refined by a local two-line split around the
   segment boundary).
5. A candidate change is confirmed against minimum pre-onset and
   post-onset reading counts and spans. A short elevated tail at the
   very end that cannot be confirmed yet is reported as
   `insufficient_data`. Restart transients (a decaying burst right after
   a long gap) and recurring operating levels are screened out of the
   spike path.
