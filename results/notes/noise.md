# How much of a difference is noise

Two runs of the same code with the same seed start identical (validation loss 10.8306 at step 0) and still end up different, because the GPU kernels are not deterministic.

| Step | Seed 1 | Seed 2 |
|---|---|---|
| 0 | 0.0 | 0.0 |
| 250 | 3.2 | 10.0 |
| 500 | 3.3 | 11.2 |
| 750 | 2.7 | 0.7 |
| 1,000 | 3.9 | 1.2 |
| 1,250 | 3.1 | 0.2 |
| 1,285 (end) | 3.0 | 0.2 |

That is the absolute difference in validation loss between the two runs, in millinats.

![Difference between two runs of the same code and seed](../plots/rerun_drift.svg)

## What that means for an experiment

From the two end-of-run differences, one run has an sd of ~1.5 millinats, so the difference between two runs has an sd of ~2.1.
That is from two pairs, so it is rough.
Fixing the seed buys little: upstream's own unseeded baseline runs have an sd of 2.0 to 2.5 millinats.

| Effect to detect | Same-seed pairs needed |
|---|---|
| 1 millinat | 36 |
| 2 millinats | 9 |
| 3 millinats | 4 |
| 5 millinats | 2 |

(Two-sided 5%, 80% power, by the normal approximation, so the small counts are a little optimistic.)

The masking effect (14.8 millinats) is far outside this.
The copy gain (3.1) would be borderline if it were measured across runs.
It isn't: both of its scores come from one set of weights, so this noise cancels, and nine runs land within 0.1 of each other.
