#!/usr/bin/env python3
"""Draw the supporting plots as SVG, with nothing but the standard library.

    python3 results/plots.py           # rewrite results/plots/*.svg
    python3 results/plots.py --check   # exit 1 if any file is out of date

Every plot reads the same summary that summarize.py builds from the logs.
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import summarize as S  # noqa: E402

OUT = os.path.join(HERE, "plots")
PLOTS = {}

W, H = 760, 400
INK, INK2, GRID = "#262320", "#6b6865", "#cdc9c3"
RED, RED_INK, BLUE, BLUE_INK = "#ec4647", "#c93334", "#257de0", "#1b64be"
FONT = "'EB Garamond', Georgia, 'Times New Roman', serif"


def plot(name):
    """Register a function that turns the summary into the SVG text of results/plots/<name>.svg."""
    def register(fn):
        PLOTS[name] = fn
        return fn
    return register


def num(v):
    return ("%.1f" % v).rstrip("0").rstrip(".") if isinstance(v, float) else str(v)


def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


class Svg:
    def __init__(self, w=W, h=H):
        self.w, self.h, self.parts = w, h, []

    def add(self, tag, text=None, **attrs):
        a = "".join(' %s="%s"' % (k.replace("_", "-"), num(v)) for k, v in attrs.items())
        self.parts.append("<%s%s>%s</%s>" % (tag, a, esc(text), tag) if text is not None else "<%s%s/>" % (tag, a))

    def line(self, x1, y1, x2, y2, stroke=INK, width=1, **attrs):
        self.add("line", x1=x1, y1=y1, x2=x2, y2=y2, stroke=stroke, stroke_width=width, **attrs)

    def text(self, x, y, s, size=14, fill=INK, anchor="start", weight=400, style="normal"):
        self.add("text", s, x=x, y=y, font_size=size, fill=fill, text_anchor=anchor, font_weight=weight, font_style=style)

    def dot(self, x, y, r=4, fill=INK, stroke="#ffffff", width=1.5):
        self.add("circle", cx=x, cy=y, r=r, fill=fill, stroke=stroke, stroke_width=width)

    def path(self, pts, stroke=INK, width=2, **attrs):
        self.add("polyline", points=" ".join("%s,%s" % (num(float(x)), num(float(y))) for x, y in pts), fill="none",
                 stroke=stroke, stroke_width=width, stroke_linejoin="round", stroke_linecap="round", **attrs)

    def render(self):
        head = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d" width="%d" height="%d" font-family="%s">' % (self.w, self.h, self.w, self.h, FONT)
        return "\n".join([head, '<rect width="%d" height="%d" fill="#ffffff"/>' % (self.w, self.h)] + self.parts + ["</svg>"]) + "\n"


def scale(d0, d1, r0, r1):
    return lambda v: r0 + (v - d0) / (d1 - d0) * (r1 - r0)


def frame(svg, title, subtitle, ylabel, xlabel, sx, sy, xr, yr, xticks, yticks, xfmt=str, yfmt=str):
    """Title, subtitle, a dotted horizontal grid, a solid x axis with ticks, and both axis labels."""
    svg.text(20, 30, title, size=20, weight=600)
    svg.text(20, 52, subtitle, size=14.5, fill=INK2, style="italic")
    svg.text(20, 84, ylabel, size=14)
    for v in yticks:
        svg.line(sx(xr[0]), sy(v), sx(xr[1]), sy(v), stroke=GRID, width=1.5, stroke_dasharray="0.01 6", stroke_linecap="round")
        svg.text(sx(xr[0]) - 10, sy(v) + 4.5, yfmt(v), size=13.5, fill=INK2, anchor="end")
    svg.line(sx(xr[0]), sy(yr[0]), sx(xr[1]), sy(yr[0]))
    for v in xticks:
        svg.line(sx(v), sy(yr[0]), sx(v), sy(yr[0]) + 5)
        svg.text(sx(v), sy(yr[0]) + 22, xfmt(v), size=13.5, fill=INK2, anchor="middle")
    svg.text((sx(xr[0]) + sx(xr[1])) / 2, sy(yr[0]) + 46, xlabel, size=14, anchor="middle")


# ---- plot: masking_gap
@plot("masking_gap")
def masking_gap(s):
    m = s["masking"]
    svg = Svg(W, 440)
    sx, sy = scale(0, 1285, 64, 640), scale(0, 110, 300, 104)
    frame(svg, "The gap shrinks as the mask fades, and never closes",
          "Validation loss of each masked run minus its same-seed unchanged run, at every checkpoint",
          "Masked minus unchanged (millinats)", "Training step", sx, sy, (0, 1285), (0, 110),
          [0, 250, 500, 750, 1000, 1285], [0, 25, 50, 75, 100])
    for p in m["pairs"]:
        svg.path([(sx(st), sy(g)) for st, g in p["gap_by_step"]], stroke=RED, width=1.25, stroke_opacity=0.45)
    mean_pts = [(sx(st), sy(g)) for st, g in m["mean_gap_by_step"]]
    svg.path(mean_pts, stroke=RED, width=2.5)
    for x, y in mean_pts:
        svg.dot(x, y, fill=RED)
    first, last = m["mean_gap_by_step"][0], m["mean_gap_by_step"][-1]
    svg.text(sx(first[0]) + 10, sy(first[1]) + 4, "%.1f" % first[1], size=15, fill=RED_INK, weight=600)
    svg.text(sx(last[0]) + 10, sy(last[1]) + 5, "%.1f" % last[1], size=15, fill=RED_INK, weight=600)
    svg.text(sx(520), sy(92), "thin lines: the three seeds", size=13.5, fill=INK2, style="italic")
    svg.text(sx(520), sy(92) + 18, "thick line: their mean", size=13.5, fill=INK2, style="italic")
    # The mask ratio on the same x axis: a wedge from 15% at step 0 to nothing at the last step.
    top, base = 364, 398
    ratio = m["mask_ratio_by_step"]
    start = S.MASK_START
    svg.add("polygon", points="%s,%s %s,%s %s,%s" % (num(float(sx(0))), base, num(float(sx(0))), top, num(float(sx(1285))), base), fill=RED, fill_opacity=0.18)
    svg.line(sx(0), base, sx(1285), base, stroke=GRID)
    svg.text(sx(0) - 10, top + 9, "%d%%" % round(100 * start), size=13.5, fill=INK2, anchor="end")
    svg.text(sx(1285) + 10, base + 1, "%d%%" % round(100 * ratio[-1][1]), size=13.5, fill=INK2)
    svg.text((sx(0) + sx(1285)) / 2, base + 22, "share of input tokens hidden, over the same steps", size=13.5, fill=INK2, style="italic", anchor="middle")
    return svg.render()


# ---- plot: copy_vs_target
@plot("copy_vs_target")
def copy_vs_target(s):
    runs = sorted((r for r in s["copy"]["runs"] if r["steps"] == 1275 and r["gpus"] == 1), key=lambda r: r["seed"])
    cut = s["copy"]["shorter_run_test"]
    svg = Svg()
    sx, sy = scale(0.5, len(runs) + 0.5, 84, 560), scale(3.2755, 3.2820, 320, 104)
    frame(svg, "Stopping 15 steps early, every run clears 3.28 with copying",
          "Six runs at 1,275 steps, each scored on the same weights without the copy rule and with it",
          "Final validation loss", "Seed", sx, sy, (0.5, len(runs) + 0.5), (3.2755, 3.2820),
          list(range(1, len(runs) + 1)), [3.276, 3.278, 3.280, 3.282],
          xfmt=lambda i: str(runs[i - 1]["seed"]), yfmt=lambda v: "%.3f" % v)
    svg.line(sx(0.5), sy(S.TARGET), sx(len(runs) + 0.5), sy(S.TARGET), width=1.25)
    svg.text(sx(len(runs) + 0.5) + 10, sy(S.TARGET) + 17, "target: %.2f" % S.TARGET, size=14.5, weight=600)
    for i, r in enumerate(runs, 1):
        svg.line(sx(i), sy(r["model_alone"]), sx(i), sy(r["with_copy"]), stroke=BLUE, width=2, stroke_opacity=0.45)
        svg.dot(sx(i), sy(r["model_alone"]), r=4.5, fill="#ffffff", stroke=INK, width=1.75)
        svg.dot(sx(i), sy(r["with_copy"]), r=5, fill=BLUE)
    lx = sx(len(runs) + 0.5) + 10
    svg.text(lx, sy(cut["model_alone"]["mean"]) - 22, "model alone", size=14.5)
    svg.text(lx, sy(cut["model_alone"]["mean"]) - 4, "mean %.4f" % cut["model_alone"]["mean"], size=13.5, fill=INK2, style="italic")
    svg.text(lx, sy(cut["with_copy"]["mean"]) - 2, "with copying", size=14.5, fill=BLUE_INK, weight=600)
    svg.text(lx, sy(cut["with_copy"]["mean"]) + 16, "mean %.4f, p = %.5f" % (cut["with_copy"]["mean"], cut["with_copy"]["p_one_sided"]), size=13.5, fill=INK2, style="italic")
    return svg.render()


# ---- plot: lookup_scaling
@plot("lookup_scaling")
def lookup_scaling(s):
    rows, fit = s["lookup"], s["lookup_fit"]
    svg = Svg()
    lx = scale(math.log(1), math.log(8), 84, 560)
    sx, sy = (lambda v: lx(math.log(v))), scale(0, 40, 320, 104)
    frame(svg, "The lookup gain keeps growing with the text it can search",
          "Offline estimate on one run. The curve is the fitted power law: %.2f x shards^%.2f" % (fit["scale_millinats"], fit["exponent"]),
          "Gain on top of copying (millinats)", "Training shards searched (100M tokens each)", sx, sy, (1, 8), (0, 40),
          [r["shards"] for r in rows], [0, 10, 20, 30, 40])
    curve = [1 + i * 7 / 60 for i in range(61)]
    svg.path([(sx(v), sy(fit["scale_millinats"] * v ** fit["exponent"])) for v in curve], stroke=BLUE, width=1.75, stroke_opacity=0.5)
    for r in rows:
        svg.dot(sx(r["shards"]), sy(r["gain_millinats"]), r=5, fill="#ffffff", stroke=BLUE, width=2)
    three = next(r for r in rows if r["shards"] == 3)
    svg.text(sx(3) - 12, sy(three["gain_millinats"]) - 12, "%.1f" % (round(three["gain_millinats"] * 10 + 1e-9) / 10), size=15, fill=BLUE_INK, weight=600, anchor="end")
    svg.text(sx(3) - 12, sy(three["gain_millinats"]) - 30, "about what one run reads", size=13.5, fill=INK2, style="italic", anchor="end")
    last = rows[-1]
    svg.text(sx(last["shards"]) + 12, sy(last["gain_millinats"]) + 5, "%.1f" % last["gain_millinats"], size=15, fill=BLUE_INK, weight=600)
    return svg.render()


# ---- plot: rerun_drift
@plot("rerun_drift")
def rerun_drift(s):
    reps = s["masking"]["replicates"]
    svg = Svg()
    sx, sy = scale(0, 1285, 64, 600), scale(0, 12, 320, 104)
    frame(svg, "Two identical runs drift apart, then mostly back together",
          "Absolute difference in validation loss between two runs of the same code and seed",
          "Difference (millinats)", "Training step", sx, sy, (0, 1285), (0, 12),
          [0, 250, 500, 750, 1000, 1285], [0, 3, 6, 9, 12])
    for r, color in zip(reps, (INK, INK2)):
        pts = [(sx(st), sy(d)) for st, d in r["diff_by_step"]]
        svg.path(pts, stroke=color, width=2)
        for x, y in pts:
            svg.dot(x, y, r=3.5, fill=color)
        end = r["diff_by_step"][-1]
        svg.text(sx(end[0]) + 12, sy(end[1]) + 5, "seed %d: %.1f at the end" % (r["seed"], end[1]), size=14.5, fill=color)
    return svg.render()


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    check = "--check" in argv
    s = S.build()
    os.makedirs(OUT, exist_ok=True)
    stale = []
    for name, fn in PLOTS.items():
        text = fn(s)
        path = os.path.join(OUT, name + ".svg")
        if check:
            current = open(path).read() if os.path.exists(path) else None
            if current != text:
                stale.append(name)
        else:
            with open(path, "w") as f:
                f.write(text)
            print("wrote results/plots/%s.svg" % name)
    extra = sorted(set(f[:-4] for f in os.listdir(OUT) if f.endswith(".svg")) - set(PLOTS))
    if check and (stale or extra):
        print("out of date: %s (run python3 results/plots.py)" % ", ".join(stale + extra))
        return 1
    if check:
        print("results/plots/ matches the logs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
