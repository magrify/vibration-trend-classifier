# Vibration Trend Classifier

Reads an irregularly sampled vibration series, classifies its underlying trend, and estimates the start of any lasting or temporary change.

Pure Python standard library, deterministic, and fast: a 30,000 point series runs end to end in about 0.3 seconds. The pipeline removes inactive floor readings with a multiplicative gap test, deglitches isolated points, then runs a dynamic programming piecewise linear segmentation that it interprets as a spike, a step or a sustained rise, with the onset refined by a guarded local two line split and confirmation gates on both sides of the change.

## Run it

```sh
python3 main.py
```
