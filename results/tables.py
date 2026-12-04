#!/usr/bin/env python3
"""Write the numbers behind the figures as CSV files, one table per file.

    python3 results/tables.py           # rewrite results/tables/*.csv
    python3 results/tables.py --check   # exit 1 if any file is out of date

GitHub renders a CSV as a table, so these are the quickest way to read the numbers without running anything.
Losses are in nats per token. Gains are in millinats and positive when the loss went down.
"""
import csv
import io
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import summarize as S  # noqa: E402

OUT = os.path.join(HERE, "tables")
TABLES = {}


def table(name):
    """Register a function that turns the summary into (header, rows) for results/tables/<name>.csv."""
    def register(fn):
        TABLES[name] = fn
        return fn
    return register


def fx(x, digits):
    return "%.*f" % (digits, x)


@table("runs")
def runs(s):
    """Every run in results/runs/, one row each."""
    copy = {r["tag"]: r for r in s["copy"]["runs"]}
    rows = []
    for group in ("masking", "copy"):
        root = os.path.join(S.RUNS, group)
        for tag in sorted(os.listdir(root)):
            d = os.path.join(root, tag)
            if not os.path.isdir(d):
                continue
            cfg = S.config(d)
            checkpoints = S.curve(S.lines(os.path.join(d, "train.log")))
            c = copy.get(tag)
            rows.append([group, tag, cfg["seed"].split()[0], cfg.get("gpus", "1"), checkpoints[-1][0], cfg["commit"][:7],
                         fx(c["model_alone"], 6) if c else fx(checkpoints[-1][1], 4), fx(c["with_copy"], 6) if c else ""])
    return ["group", "run", "seed", "gpus", "steps", "code_commit", "val_loss", "val_loss_with_copy"], rows


@table("masking_pairs")
def masking_pairs(s):
    """Each masked run against the unchanged run with the same seed."""
    rows = [[p["seed"], fx(p["baseline"], 4), fx(p["masked"], 4), fx(p["gain_millinats"], 1)] for p in s["masking"]["pairs"]]
    return ["seed", "val_loss_baseline", "val_loss_masked", "gain_millinats"], rows


@table("masking_gap")
def masking_gap(s):
    """Masked minus baseline validation loss at every checkpoint, beside the mask ratio at that step."""
    m = s["masking"]
    ratio = dict(m["mask_ratio_by_step"])
    per_seed = [dict(p["gap_by_step"]) for p in m["pairs"]]
    rows = [[step, fx(100 * ratio[step], 1)] + [fx(g[step], 1) for g in per_seed] + [fx(avg, 1)] for step, avg in m["mean_gap_by_step"]]
    return ["step", "mask_ratio_pct"] + ["gap_millinats_seed_%d" % p["seed"] for p in m["pairs"]] + ["gap_millinats_mean"], rows


@table("reruns")
def reruns(s):
    """How far two runs of the same code and seed sit apart at every checkpoint."""
    reps = s["masking"]["replicates"]
    steps = [st for st, _ in reps[0]["diff_by_step"]]
    drift = [dict(r["diff_by_step"]) for r in reps]
    return ["step"] + ["difference_millinats_seed_%d" % r["seed"] for r in reps], [[st] + [fx(d[st], 1) for d in drift] for st in steps]


def render(header, rows):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    return buf.getvalue()


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    check = "--check" in argv
    s = S.build()
    os.makedirs(OUT, exist_ok=True)
    stale = []
    for name, fn in TABLES.items():
        text = render(*fn(s))
        path = os.path.join(OUT, name + ".csv")
        if check:
            current = open(path).read() if os.path.exists(path) else None
            if current != text:
                stale.append(name)
        else:
            with open(path, "w") as f:
                f.write(text)
            print("wrote results/tables/%s.csv (%d rows)" % (name, text.count("\n") - 1))
    extra = sorted(set(f[:-4] for f in os.listdir(OUT) if f.endswith(".csv")) - set(TABLES))
    if check and (stale or extra):
        print("out of date: %s (run python3 results/tables.py)" % ", ".join(stale + extra))
        return 1
    if check:
        print("results/tables/ matches the logs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
