# results

Everything behind the two figures in the top-level README.

| Path | What it is |
|---|---|
| `runs/masking/` | 8 runs on record #89 code: 3 same-seed pairs (with and without the mask) and 2 reruns of the baseline |
| `runs/copy/` | 9 runs with the copy rule switched on, on record #89 and #91 code (8 on one H100, 1 on eight) |
| `offline/` | reports computed after the fact from one run's saved per-token losses |
| `summarize.py` | reads all of the above and recomputes every number |
| `summary.json` | what `summarize.py` last wrote |
| `figure.html`, `figure-1.png`, `figure-2.png` | the interactive figures and static renders of them |
| `tables.py`, `tables/` | the same numbers as CSV files, one table each |
| `plots.py`, `plots/` | the supporting plots, drawn as SVG |
| `notes/` | a short write-up of each experiment, and one on noise |
| `tests/` | tests that pin the numbers to the logs |
| `Makefile` | `make all` rebuilds everything, `make check` verifies it is current, `make test` runs the tests |

## A run folder

Each run folder is named by its launcher tag and holds two files.
`config.txt` records the code commit, the seed, the step count and the GPU.
`train.log` is the console output of the run.

The script reads three kinds of line from `train.log`:

```
step:1250/1285 val_loss:3.2951 train_time:530877ms step_avg:424.70ms
step:1275/1275 val_loss_no_copy:3.280668 val_loss_copy:3.277526 copy_gain:0.003143 copy_fit_ms:1384
copy_mix_table step:1290 len:8 dist:>2560 share:0.00028 hit:0.688 lam:0.424 loss:2.7301 mix:1.7475 gain:0.000272 ...
```

The first is a validation checkpoint.
The second is the final validation scored twice on the same weights (the model alone, then with the copy rule).
The third is one bucket of the copy rule's own breakdown, by repeat length and by how far back the earlier copy sits.

The two earliest copy runs print the same final scores in an older format (`copy_mix base:... mix:... gain:...`), which the script also reads.

## Tags

`baseline_p0.0-0.0_seed3` means no masking, seed 3.
`masked_p0.15-0.0_seed3` means the mask ratio starts at 0.15 and fades linearly to 0.
`_rep2` is a second run of the same code and seed.
`_copymix` switches the copy rule on, `_ext25` shortens the run by 15 steps (1,275 instead of 1,290), and `_8gpu` ran on eight H100s.
