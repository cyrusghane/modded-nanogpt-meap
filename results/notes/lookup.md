# Looking up training text

The same trick as [copying](copy.md), pointed at a bigger memory: the training text the run has already read, not just the current document.

## How I estimated it

This is offline arithmetic, not a timed run.
I saved the per-token losses of one finished run (record #91 code, seed 1) and rescored them on a CPU.

- A match needs at least 8 tokens, and the 4 most recent occurrences are tried.
- The lookup is stacked on top of the document copy rule, so the gain below is extra.
- The mixing weights are fitted on training text that is not in the searched shards.

## Result

| Shards searched | Positions matched | Gain on top of copying |
|---|---|---|
| 1 | 1.5% | 8.9 millinats |
| 2 | 2.0% | 13.2 |
| 3 | 2.4% | 17.0 |
| 4 | 2.7% | 20.3 |
| 6 | 3.3% | 29.2 |
| 8 | 3.7% | 35.4 |

A shard is 100M tokens, and a run reads ~3 of them, so 17 millinats is the honest number for "text the run has already read".
The gain grows roughly as 8.45 x shards^0.67 (a power law fits better than a straight line in log2(shards)).

![Lookup gain against shards searched](../plots/lookup_scaling.svg)

## Caveats

- Nothing here has run on the clock, and building the index costs time that would come out of the gain.
- Matching the validation stream's own past across documents adds only 0.24 millinats, so I dropped that idea.
- It is measured on a record #91 model.
  Newer records may already capture part of it.

The reports this comes from are in [`../offline/`](../offline).
