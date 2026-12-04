# Masking the input

The idea comes from diffusion-style language models: make the model predict the next token while part of its input is hidden, and maybe each step teaches it more.
I replaced each input token with a mask token with probability p (document boundaries are never masked).
p starts at 15% and fades linearly to zero by the last step.
The targets are untouched, so the model still has to predict every next token.

## Setup

- Record #89 code on one H100, 1,285 steps.
- Three seeds, each run unchanged and masked.
- Two of the unchanged runs were repeated with the same seed to measure noise (see [noise.md](noise.md)).

## Result

| Seed | Unchanged | Masked | Change |
|---|---|---|---|
| 1 | 3.2792 | 3.2934 | 14.2 millinats worse |
| 2 | 3.2775 | 3.2929 | 15.4 millinats worse |
| 3 | 3.2789 | 3.2936 | 14.7 millinats worse |

The mean is 14.8 millinats worse, about 112 training steps at upstream's own rate of 0.131 millinats per step.
That is ~7 times the noise between two runs.

![Masked minus unchanged validation loss at every checkpoint](../plots/masking_gap.svg)

## What I take from it

The gap was ~71 millinats a fifth of the way in and shrank only as the mask went away.
It was still 14.8 with the mask fully off, so the model never made back what it lost early.
I think the speedrun is the wrong place for this trick: a run sees each token about once, so there is no overfitting for the mask to fight, and hiding input just removes signal.
But this is one schedule at one ratio, so I wouldn't stretch the conclusion past that.

The code is on the [`meap-masking`](https://github.com/cyrusghane/modded-nanogpt-meap/tree/meap-masking) branch, off by default (`MASK_P_START`, `MASK_P_END`).
