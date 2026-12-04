#!/usr/bin/env python3
"""Recompute every number in the README and the figures from the run logs.

    python3 results/summarize.py

Standard library only. Reads results/runs/ and results/offline/, plus one upstream record folder for the
steps-per-millinat exchange rate, prints the tables, and rewrites results/summary.json.

A millinat is 0.001 nats of validation loss per token. Gains are signed so that positive means the loss
went down.
"""
import json
import math
import os
import re
import sys
from statistics import NormalDist

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "runs")
OFFLINE = os.path.join(HERE, "offline")
UPSTREAM = os.path.join(HERE, "..", "records", "track_1_short", "2026-07-13_PrefixTokenPrediction")
TARGET = 3.28  # the speedrun's validation loss target
MASK_START = 0.15  # the masked runs hide 15% of input tokens at step 0 and fade linearly to 0

VAL = re.compile(r"^step:(\d+)/(\d+) val_loss:([\d.]+) train_time:(\d+)ms")
COPY_FINAL = re.compile(r"^step:(\d+)/(\d+) val_loss_no_copy:([\d.]+) val_loss_copy:([\d.]+) copy_gain:([\d.]+) copy_fit_ms:(\d+)")
COPY_DIAG = re.compile(r"^step:(\d+)/(\d+) copy_mix base:([\d.]+) mix:([\d.]+) gain:([\d.]+) match_ms:(\d+) fit_ms:(\d+)")
TABLE = re.compile(r"^copy_mix_table step:(\d+) len:(\d+) dist:(\S+) (.*)$")
CEILING = re.compile(r"^\+ corpus of (\d+) train shards?\s+([\d.]+)%\s+([\d.]+)%\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)")


def lines(path):
    with open(path, errors="replace") as f:
        return f.read().splitlines()


def mean(xs):
    return sum(xs) / len(xs)


def sd(xs):
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def t_upper(t, df, n=200000):
    """P(T > t) for Student's t, by Simpson's rule on the density."""
    c = math.gamma((df + 1) / 2) / (math.sqrt(df * math.pi) * math.gamma(df / 2))
    hi = 400.0
    h = (hi - t) / n
    s = 0.0
    for i in range(n + 1):
        x = t + i * h
        w = 1 if i in (0, n) else (4 if i % 2 else 2)
        s += w * c * (1 + x * x / df) ** (-(df + 1) / 2)
    return s * h / 3


def pairs_needed(effect, sd_diff, alpha=0.05, power=0.8):
    """Same-seed pairs needed to detect a difference of `effect` (two-sided), by the normal approximation.
    It undercounts a little when the answer is only a handful of pairs."""
    z = NormalDist().inv_cdf
    return math.ceil(((z(1 - alpha / 2) + z(power)) * sd_diff / effect) ** 2)


def curve(log):
    """[(step, val_loss, train_ms)] for every validation checkpoint in a console log."""
    out = []
    for ln in log:
        m = VAL.match(ln)
        if m:
            out.append((int(m.group(1)), float(m.group(3)), int(m.group(4))))
    return out


def config(run_dir):
    cfg = {}
    for ln in lines(os.path.join(run_dir, "config.txt")):
        if ":" in ln:
            k, v = ln.split(":", 1)
            cfg[k.strip()] = v.strip()
    return cfg


def mn(x):
    """nats -> millinats"""
    return 1000.0 * x


# ---------------------------------------------------------------------------------------------------------
# 0. What a training step is worth, from upstream's own record logs (same stack, 1,375 vs 1,390 steps).
def last_val(path):
    c = curve(lines(path))
    return c[-1][1] if c else None


def exchange_rate():
    groups = {}
    for name in ("baseline-1375", "baseline-1390"):
        d = os.path.join(UPSTREAM, name)
        vals = [last_val(os.path.join(d, f)) for f in sorted(os.listdir(d))]
        groups[name] = [v for v in vals if v is not None]
    a, b = groups["baseline-1375"], groups["baseline-1390"]
    per_step = mn(mean(a) - mean(b)) / 15
    return {"mean_1375": mean(a), "n_1375": len(a), "mean_1390": mean(b), "n_1390": len(b),
            "sd_1375_millinats": mn(sd(a)), "sd_1390_millinats": mn(sd(b)), "runs_1375": a, "runs_1390": b,
            "millinats_per_step": per_step, "steps_per_millinat": 1 / per_step}


# ---------------------------------------------------------------------------------------------------------
# 1. Masking: each masked run against the unchanged run with the same seed (record #89 code).
def masking():
    root = os.path.join(RUNS, "masking")
    get = lambda tag: curve(lines(os.path.join(root, tag, "train.log")))
    pairs, replicates = [], []
    for seed in (1, 2, 3):
        base, mask = get("baseline_p0.0-0.0_seed%d" % seed), get("masked_p0.15-0.0_seed%d" % seed)
        pairs.append({
            "seed": seed, "baseline": base[-1][1], "masked": mask[-1][1],
            "gain_millinats": mn(base[-1][1] - mask[-1][1]),
            "gap_by_step": [(b[0], mn(m[1] - b[1])) for b, m in zip(base, mask) if b[0] > 0],
        })
        rep = os.path.join(root, "baseline_p0.0-0.0_seed%d_rep2" % seed)
        if os.path.isdir(rep):
            r = get("baseline_p0.0-0.0_seed%d_rep2" % seed)
            replicates.append({"seed": seed, "first": base[-1][1], "second": r[-1][1],
                               "diff_millinats": abs(mn(base[-1][1] - r[-1][1])),
                               "diff_by_step": [(b[0], abs(mn(b[1] - x[1]))) for b, x in zip(base, r)]})
    gains = [p["gain_millinats"] for p in pairs]
    # Same-seed reruns: each pair of identical runs gives one estimate of the single-run variance, d^2 / 2.
    run_sd = math.sqrt(mean([r["diff_millinats"] ** 2 / 2 for r in replicates]))
    steps = sorted({s for p in pairs for s, _ in p["gap_by_step"]})
    gap = [(s, mean([g for p in pairs for st, g in p["gap_by_step"] if st == s])) for s in steps]
    return {"pairs": pairs, "mean_gain_millinats": mean(gains), "sd_gain_millinats": sd(gains),
            "replicates": replicates, "single_run_sd_millinats": run_sd,
            "paired_difference_sd_millinats": run_sd * math.sqrt(2), "mean_gap_by_step": gap,
            "mask_ratio_by_step": [(s, MASK_START * (1 - min(1.0, s / max(steps)))) for s in steps],
            "pairs_needed": [{"effect_millinats": e, "pairs": pairs_needed(e, run_sd * math.sqrt(2))} for e in (1, 2, 3, 5)]}


# ---------------------------------------------------------------------------------------------------------
# 2. Copy mixture: two scores of the same trained weights, so the gain is measured inside each run.
def copy_runs():
    root = os.path.join(RUNS, "copy")
    out = []
    for tag in sorted(os.listdir(root)):
        d = os.path.join(root, tag)
        if not os.path.isdir(d):
            continue
        log, cfg = lines(os.path.join(d, "train.log")), config(d)
        rec = None
        for ln in log:
            m = COPY_FINAL.match(ln)
            if m:
                rec = (int(m.group(2)), float(m.group(3)), float(m.group(4)), float(m.group(5)), int(m.group(6)))
            m = COPY_DIAG.match(ln)
            if m and m.group(1) == m.group(2):
                rec = (int(m.group(2)), float(m.group(3)), float(m.group(4)), float(m.group(5)), int(m.group(7)))
        steps, base, mix, gain, fit_ms = rec
        c = curve(log)
        # Cost of fitting the mixture weights on the clock, in units of this run's own final steps.
        tail = [p for p in c if p[0] >= 1250]
        step_ms = (tail[-1][2] - tail[0][2]) / (tail[-1][0] - tail[0][0])
        out.append({"tag": tag, "seed": int(cfg["seed"].split()[0]), "gpus": int(cfg.get("gpus", 1)), "steps": steps,
                    "model_alone": base, "with_copy": mix, "gain_millinats": mn(gain), "fit_ms": fit_ms,
                    "fit_cost_steps": fit_ms / step_ms})
    return out


def shorter_run_test(runs):
    """At 1,275 steps (15 fewer than the record), does the run still clear the target? One-sided t-test."""
    grp = [r for r in runs if r["steps"] == 1275 and r["gpus"] == 1]
    res = {"n": len(grp)}
    for key in ("with_copy", "model_alone"):
        xs = [r[key] for r in grp]
        t = (TARGET - mean(xs)) / (sd(xs) / math.sqrt(len(xs)))
        res[key] = {"mean": mean(xs), "sd": sd(xs), "t": t, "p_one_sided": t_upper(t, len(xs) - 1)}
    return res


# ---------------------------------------------------------------------------------------------------------
# 3. Where the copy gain comes from: the per-bucket table one run prints at its final validation.
def copy_table(tag="baseline_p0.0-0.0_seed1_copymix"):
    log = lines(os.path.join(RUNS, "copy", tag, "train.log"))
    final = max(int(m.group(1)) for m in map(TABLE.match, log) if m)
    rows = []
    for ln in log:
        m = TABLE.match(ln)
        if not m or int(m.group(1)) != final:
            continue
        kv = dict(p.split(":", 1) for p in m.group(4).split())
        n = sum(int(v) for v in kv["p_miss"].split(",")) + sum(int(v) for v in kv["p_hit"].split(","))
        rows.append({"len": int(m.group(2)), "dist": m.group(3), "n": n, "loss": float(kv["loss"]),
                     "mix": float(kv["mix"]), "gain": float(kv["gain"])})
    total_n, total_gain = sum(r["n"] for r in rows), sum(r["gain"] for r in rows)
    names = {"-": "no repeat", "<=768": "within 768 tokens", "<=2560": "768 to 2,560 back", ">2560": "past 2,560 back"}
    by_dist = []
    for d in ("-", "<=768", "<=2560", ">2560"):
        rs = [r for r in rows if r["dist"] == d]
        by_dist.append({"where": names[d], "token_share_pct": 100.0 * sum(r["n"] for r in rs) / total_n,
                        "gain_millinats": mn(sum(r["gain"] for r in rs)),
                        "gain_share_pct": 100.0 * sum(r["gain"] for r in rs) / total_gain})
    by_len = []
    for L in sorted({r["len"] for r in rows if r["len"] > 0}):
        near = [r for r in rows if r["len"] == L and r["dist"] in ("<=768", "<=2560")]
        far = next(r for r in rows if r["len"] == L and r["dist"] == ">2560")
        n_in = sum(r["n"] for r in near)
        by_len.append({"len": L, "in_view_model": sum(r["loss"] * r["n"] for r in near) / n_in,
                       "out_of_view_model": far["loss"], "out_of_view_copy": far["mix"],
                       "n_in_view": n_in, "n_out_of_view": far["n"]})
    return {"run": tag, "step": final, "tokens": total_n, "by_distance": by_dist, "by_repeat_length": by_len}


# ---------------------------------------------------------------------------------------------------------
# 4. Lookup into training text: an offline estimate on one run's saved per-token losses.
def lookup():
    rows = []
    for ln in lines(os.path.join(OFFLINE, "corpus_ceiling_baseline_p0.0-0.0_seed1_copymix.txt")):
        m = CEILING.match(ln)
        if m:
            rows.append({"shards": int(m.group(1)), "positions_matched_pct": float(m.group(2)),
                         "gain_millinats": mn(float(m.group(4))), "val_loss": float(m.group(6))})
    return rows


def lookup_fit(rows):
    """How the gain grows with shards searched: a power law (a straight line in log-log) against a
    straight line in log2(shards). Both r2 values are computed on the gains themselves."""
    xs = [math.log(r["shards"]) for r in rows]
    gs = [r["gain_millinats"] for r in rows]

    def line(x, y):
        mx, my = mean(x), mean(y)
        slope = sum((a - mx) * (c - my) for a, c in zip(x, y)) / sum((a - mx) ** 2 for a in x)
        return my - slope * mx, slope

    def r2(pred):
        return 1 - sum((g - q) ** 2 for g, q in zip(gs, pred)) / sum((g - mean(gs)) ** 2 for g in gs)

    log_scale, exponent = line(xs, [math.log(g) for g in gs])
    intercept, slope = line(xs, gs)
    return {"scale_millinats": math.exp(log_scale), "exponent": exponent,
            "r2_power_law": r2([math.exp(log_scale + exponent * x) for x in xs]),
            "per_doubling_millinats": slope * math.log(2), "r2_log_line": r2([intercept + slope * x for x in xs])}


def build():
    """Every number, as one nested dict."""
    runs = copy_runs()
    gains = [r["gain_millinats"] for r in runs]
    look = lookup()
    return {"exchange_rate": exchange_rate(), "masking": masking(),
            "copy": {"runs": runs, "mean_gain_millinats": mean(gains), "sd_gain_millinats": sd(gains),
                     "shorter_run_test": shorter_run_test(runs)},
            "copy_table": copy_table(), "lookup": look, "lookup_fit": lookup_fit(look)}


def tidy(obj, digits=9):
    """Round every float, so the JSON is byte-identical on any machine (math libraries differ in the last bits)."""
    if isinstance(obj, float):
        return round(obj, digits)
    if isinstance(obj, dict):
        return {k: tidy(v, digits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [tidy(v, digits) for v in obj]
    return obj


def dumps(summary):
    return json.dumps(tidy(summary), indent=1) + "\n"


def report(s):
    rate, m, look, t = s["exchange_rate"], s["masking"], s["lookup"], s["copy_table"]
    runs, cut = s["copy"]["runs"], s["copy"]["shorter_run_test"]
    per_step = rate["millinats_per_step"]
    print("What a step is worth (upstream record logs, same stack)")
    print("  1,375 steps: %.5f (n=%d)   1,390 steps: %.5f (n=%d)" % (rate["mean_1375"], rate["n_1375"], rate["mean_1390"], rate["n_1390"]))
    print("  %.3f millinats per step, so 1 millinat is worth %.1f steps" % (per_step, rate["steps_per_millinat"]))
    print("  those runs are unseeded: their sd is %.1f and %.1f millinats" % (rate["sd_1375_millinats"], rate["sd_1390_millinats"]))

    print("\nMasking the input, 15% fading to 0% (same-seed pairs, 1xH100, 1,285 steps)")
    for p in m["pairs"]:
        print("  seed %d: %.4f -> %.4f   %+.1f millinats" % (p["seed"], p["baseline"], p["masked"], p["gain_millinats"]))
    print("  mean %+.2f (sd %.2f), about %.1f training steps lost" % (m["mean_gain_millinats"], m["sd_gain_millinats"], -m["mean_gain_millinats"] / per_step))
    print("  gap over training (masked minus baseline, mean of 3 seeds), beside the mask ratio at that step:")
    ratio = dict(m["mask_ratio_by_step"])
    for st, g in m["mean_gap_by_step"]:
        print("    step %4d   mask %4.1f%%   gap %5.1f millinats" % (st, 100 * ratio[st], g))

    print("\nRun-to-run noise (the same code and seed, run twice)")
    for r in m["replicates"]:
        print("  seed %d: %.4f vs %.4f   differ by %.1f millinats" % (r["seed"], r["first"], r["second"], r["diff_millinats"]))
        print("    at each checkpoint: " + "   ".join("%d: %.1f" % (st, d) for st, d in r["diff_by_step"]))
    print("  single-run sd %.2f, so a difference between two runs has sd %.2f" % (m["single_run_sd_millinats"], m["paired_difference_sd_millinats"]))
    print("  same-seed pairs needed to detect a training-side effect (two-sided 5%, 80% power, normal approximation):")
    print("    " + "   ".join("%d millinat%s: %d" % (n["effect_millinats"], "" if n["effect_millinats"] == 1 else "s", n["pairs"]) for n in m["pairs_needed"]))

    print("\nCopying within a document (scored on the same weights as its baseline)")
    for r in runs:
        print("  seed %d, %d GPU%s, %d steps: %.6f -> %.6f   %+.2f millinats   fit %d ms (%.1f steps)" % (
            r["seed"], r["gpus"], "s" if r["gpus"] > 1 else "", r["steps"], r["model_alone"], r["with_copy"], r["gain_millinats"], r["fit_ms"], r["fit_cost_steps"]))
    gains = [r["gain_millinats"] for r in runs]
    one = next(r for r in runs if r["tag"] == "baseline_p0.0-0.0_seed4_copymix")
    print("  mean %+.3f (sd %.3f, n=%d), range %.2f to %.2f" % (s["copy"]["mean_gain_millinats"], s["copy"]["sd_gain_millinats"], len(gains), min(gains), max(gains)))
    print("  worth %.1f steps, minus %.1f to fit the weights on the clock: about %.0f steps net" % (
        one["gain_millinats"] / per_step, one["fit_cost_steps"], one["gain_millinats"] / per_step - one["fit_cost_steps"]))

    print("\nStopping 15 steps early (1,275 steps, n=%d, one-sided t-test against %.2f)" % (cut["n"], TARGET))
    for key, label in (("with_copy", "with copying"), ("model_alone", "model alone ")):
        c = cut[key]
        print("  %s: %.5f (sd %.5f)   p = %.2g   %s" % (label, c["mean"], c["sd"], c["p_one_sided"], "clears it" if c["p_one_sided"] < 0.01 else "does not"))

    print("\nWhere the copy gain comes from (one run, %s tokens)" % format(t["tokens"], ","))
    for d in t["by_distance"]:
        print("  %-18s %5.1f%% of tokens   %5.1f%% of the gain" % (d["where"], d["token_share_pct"], d["gain_share_pct"]))
    print("\nLoss on the token after a repeat, by repeat length (nats)")
    print("  length   in view, model   out of view, model   out of view, copying   tokens out of view")
    for r in t["by_repeat_length"]:
        print("  %6d   %14.3f   %18.3f   %20.3f   %18s" % (r["len"], r["in_view_model"], r["out_of_view_model"], r["out_of_view_copy"], format(r["n_out_of_view"], ",")))

    print("\nLooking up training text (offline estimate, on top of the copy gain)")
    for r in look:
        print("  %d shard%s: %+.3f millinats   %.1f%% of positions matched" % (r["shards"], "" if r["shards"] == 1 else "s", r["gain_millinats"], r["positions_matched_pct"]))
    fit = s["lookup_fit"]
    print("  power law: gain = %.2f x shards^%.2f (r2 %.4f)" % (fit["scale_millinats"], fit["exponent"], fit["r2_power_law"]))
    print("  straight line in log2(shards): %.2f millinats per doubling (r2 %.4f)" % (fit["per_doubling_millinats"], fit["r2_log_line"]))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    summary = build()
    text = dumps(summary)
    path = os.path.join(HERE, "summary.json")
    if "--check" in argv:
        current = open(path).read() if os.path.exists(path) else ""
        if current != text:
            print("results/summary.json is out of date: run python3 results/summarize.py")
            return 1
        print("results/summary.json matches the logs")
        return 0
    report(summary)
    with open(path, "w") as f:
        f.write(text)
    print("\nwrote results/summary.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
