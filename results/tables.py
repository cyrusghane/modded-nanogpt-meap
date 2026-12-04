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


@table("copy_runs")
def copy_runs(s):
    """The copy rule in every run: the same weights scored without it and with it."""
    rows = [[r["tag"], r["seed"], r["gpus"], r["steps"], fx(r["model_alone"], 6), fx(r["with_copy"], 6),
             fx(r["gain_millinats"], 3), r["fit_ms"]] for r in s["copy"]["runs"]]
    return ["run", "seed", "gpus", "steps", "val_loss_model_alone", "val_loss_with_copy", "gain_millinats", "fit_ms"], rows


@table("copy_by_distance")
def copy_by_distance(s):
    """Where the copy gain comes from, by how far back the earlier copy sits."""
    rows = [[d["where"], fx(d["token_share_pct"], 2), fx(d["gain_millinats"], 3), fx(d["gain_share_pct"], 1)] for d in s["copy_table"]["by_distance"]]
    return ["earlier_copy_is", "token_share_pct", "gain_millinats", "gain_share_pct"], rows


@table("copy_by_repeat_length")
def copy_by_repeat_length(s):
    """Loss on the token after a repeat, by repeat length: in view, out of view, and out of view with copying."""
    rows = [[r["len"], fx(r["in_view_model"], 3), fx(r["out_of_view_model"], 3), fx(r["out_of_view_copy"], 3),
             r["n_in_view"], r["n_out_of_view"]] for r in s["copy_table"]["by_repeat_length"]]
    return ["repeat_length_tokens", "loss_in_view_model", "loss_out_of_view_model", "loss_out_of_view_copy", "tokens_in_view", "tokens_out_of_view"], rows


@table("lookup")
def lookup(s):
    """The offline lookup estimate by shards searched, beside the fitted power law."""
    fit = s["lookup_fit"]
    rows = [[r["shards"], fx(r["positions_matched_pct"], 1), fx(r["gain_millinats"], 3),
             fx(fit["scale_millinats"] * r["shards"] ** fit["exponent"], 3), fx(r["val_loss"], 6)] for r in s["lookup"]]
    return ["shards_searched", "positions_matched_pct", "gain_millinats", "power_law_fit_millinats", "val_loss"], rows


@table("step_value")
def step_value(s):
    """Upstream's own baseline runs at two step counts: where the millinats-per-step rate comes from."""
    rate = s["exchange_rate"]
    rows = [[steps, fx(v, 4)] for steps, key in ((1375, "runs_1375"), (1390, "runs_1390")) for v in rate[key]]
    return ["steps", "val_loss"], rows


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
