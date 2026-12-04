# Copying within a document

Text repeats itself, and a model with a limited attention window forgets the first copy.
The copy rule gives that memory back at scoring time, without touching the model.

## The rule

```
P'(x) = (1 - w_b) * P_model(x) + w_b * [x == c]
```

- `c` is the candidate: the token that followed the most recent earlier occurrence, in the same document, of the longest matching suffix of the context (lengths tried: 1, 2, 3, 4, 6, 8, 12, 16, 24, 32).
- `b` is the bucket that match falls in: its length (10 options) by how far back it sits (within 768 tokens, 768 to 2,560, past 2,560), plus one bucket for no match.
- `w_b` is one weight per bucket, fitted by maximum likelihood.

The candidate and the bucket depend only on tokens before the current position, so the result is still a proper probability model (causal, sums to one).

## Where the weights come from

They are fitted on training tokens, on the clock, at the final validation.
That fit takes ~1.4 s on one H100 (about 2 steps' worth), and that cost is already netted out of the "~21 steps saved" figure.

## Result

| | |
|---|---|
| Gain, 9 runs | 3.07 to 3.17 millinats (mean 3.12, sd 0.04) |
| On eight H100s | 3.14 millinats |
| 15 steps shorter, with copying | 3.2772 (clears 3.28, p = 0.00002) |
| 15 steps shorter, model alone | 3.2803 (does not) |

![Six runs at 1,275 steps, scored without and with the copy rule](../plots/copy_vs_target.svg)

## Why it works

The model already copies well when the earlier passage is inside its attention window (2,560 tokens at scoring time).
Past that it gets no help.
That 1.6% of tokens carries ~80% of the gain (!), see [`copy_by_distance.csv`](../tables/copy_by_distance.csv) and [`copy_by_repeat_length.csv`](../tables/copy_by_repeat_length.csv).

## Status

The code is on the [`copy-mixture`](https://github.com/cyrusghane/modded-nanogpt-meap/tree/copy-mixture) branch and in upstream PR [#376](https://github.com/KellerJordan/modded-nanogpt/pull/376).
I measured it on record #89 and #91 code.
I have not measured it on record #92.
