"""One full-width results figure (2 x 2), and the same panels split into the report's Figures 2 and 3, built from the same data as make_figures.py.

(a) Brier by label budget on the three held-out proxies, legend inside the panel; (b) paired difference from the
Beta-binomial baseline with a 95% benchmark-bootstrap band for the hierarchical model; (c) budget-0 skill of thirteen
forecasters on benchmarks Opus recognizes or not; (d) benchmark-shared forecast errors on the calibration set, colored by
the groups the forecaster cited when naming candidate error factors.

Usage: python -I make_overview.py <out_dir>
"""
import json
import os
import random
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_figures as mf  # noqa: E402
from make_figures import (AQUA, BLUE, GRID, INK, INK2, MUTED, ORANGE, METHODS, ROOT, curves, grid, load, load_exam,  # noqa: E402
                          mg, pa, save, JUDGE_LABEL, GROUPS)
from common import BUDGETS  # noqa: E402

SHORT = {"Empirical Mean (organizers)": "Empirical Mean", "Beta-binomial baseline": "Beta-binomial baseline",
         "Opus forecast, no update": "Opus forecast alone", "Hierarchical model (ours)": "Ours: Opus forecast + update"}
STYLE = {"Empirical Mean (organizers)": dict(color=MUTED, ls=(0, (1, 1.5))), "Beta-binomial baseline": dict(color=INK2, ls="-"),
         "Opus forecast, no update": dict(color=ORANGE, ls="-"),
         "Hierarchical model (ours)": dict(color=BLUE, ls="-")}


def panel_curves(ax, bx=None, methods=METHODS, top=0.30):
    allc, benches = {m: [] for m in METHODS}, []
    for k in (1, 2, 3):
        c, b = curves(f"{ROOT}/exams/proxy-1028-{k}", f"{ROOT}/runs/p1028-{k}-sub-opus-low",
                      f"{ROOT}/runs/p1028-{k}-sub-exemplar-opus-low")
        for m in METHODS:
            allc[m].append(c[m])
        benches += b
    allc = {m: np.vstack(v) for m, v in allc.items()}
    keys = sorted(set(benches)); idx = {kk: [i for i, c in enumerate(benches) if c == kk] for kk in keys}
    rng = np.random.default_rng(0)
    draws = [np.concatenate([idx[keys[j]] for j in rng.integers(0, len(keys), len(keys))]) for _ in range(2000)]
    x = np.arange(len(BUDGETS))
    W = np.array([.1, .2, .2, .2, .2, .1])
    for m in methods:
        y = allc[m].mean(0)
        ax.plot(x, np.minimum(y, top), lw=2.0 if m.endswith("(ours)") else 1.2, marker="o", ms=2.6, mec="white",
                mew=0.5, clip_on=False, label=SHORT[m], **STYLE[m])
        if (y > top).any():
            i = int(np.argmax(y))
            ax.annotate(f"{y[i]:.2f}", (x[i], top), xytext=(-16, 1), textcoords="offset points", fontsize=6, color=MUTED)
    ax.set_ylim(0.15, top); grid(ax)
    ax.set_xticks(x, [str(b) for b in BUDGETS]); ax.set_xlim(-0.2, 5.2)
    ax.set_ylabel("Brier score (\u2193 better)", fontfamily=["Helvetica", "DejaVu Sans"])
    ax.set_xlabel("Label budget (revealed outcomes per pair)")
    ax.set_title("(a) Brier score by budget", fontsize=7.2, loc="left", color=INK)
    ax.legend(loc="upper right", frameon=False, fontsize=5.6, handlelength=1.6, borderaxespad=0.2, labelspacing=0.3)
    if bx is None:
        return
    ref = allc["Beta-binomial baseline"]
    bx.axhline(0, color=INK2, lw=0.7); grid(bx)
    for m in ("Opus forecast, no update", "Hierarchical model (ours)"):
        d = allc[m] - ref
        if m.endswith("(ours)"):
            lo, hi = np.quantile(np.array([d[s].mean(0) for s in draws]), [.025, .975], axis=0)
            bx.fill_between(x, lo, hi, color=BLUE, alpha=0.14, linewidth=0)
        bx.plot(x, d.mean(0), lw=2.0 if m.endswith("(ours)") else 1.2, marker="o", ms=2.6, mec="white", mew=0.5,
                label=SHORT[m], **STYLE[m])
    bx.set_xticks(x, [str(b) for b in BUDGETS]); bx.set_xlim(-0.2, 5.2)
    bx.set_ylabel("Brier minus Beta-binomial baseline")
    bx.set_xlabel("Label budget (revealed outcomes per pair)")
    bx.set_title("(b) Paired difference from the Beta-binomial baseline (95% band)", fontsize=7.2, loc="left", color=INK)


def level_errors(exam_dir, t_run, e_run):
    """Per pair and budget: mean prediction over the pair's scored responses minus its success rate, for the
    Beta-binomial baseline and our method."""
    exam = load_exam(exam_dir); pt, pe = load(t_run), load(e_run); cnt = mf.counts(exam)
    zt = {(pi, t["key"]): float(mf.logit(pt.get((pi, t["key"]), mf.M))) for pi, p in enumerate(exam["pairs"]) for t in p["targets"]}
    ze = {(pi, a["key"]): float(mf.logit(pe.get((pi, a["key"]), mf.M))) for pi, p in enumerate(exam["pairs"]) for a in p["acquisitions"]}
    hier = mf.predict_all(exam, zt, ze, 1.09, 0.46)
    out = {"base": [], "ours": [], "fore": []}
    for pi, p in enumerate(exam["pairs"]):
        ys = np.concatenate([t["labels"] for t in p["targets"]]); rate = ys.mean()
        rf = np.concatenate([[pt.get((pi, t["key"]), mf.M)] * len(t["labels"]) for t in p["targets"]]).mean() - rate
        rb, ro = [], []
        for b in BUDGETS:
            x, k, s, n = cnt[(b, pi)]
            rb.append((x + mf.ALPHA * (s + mf.A0 * mf.M) / (n + mf.A0)) / (k + mf.ALPHA) - rate)
            ro.append(np.concatenate([[hier[(b, pi, t["key"])]] * len(t["labels"]) for t in p["targets"]]).mean() - rate)
        out["base"].append(rb); out["ours"].append(ro); out["fore"].append([rf] * len(BUDGETS))
    return {k: np.array(v) for k, v in out.items()}


def panel_level(bx):
    errs = {"base": [], "ours": []}
    for k in (1, 2, 3):
        e = level_errors(f"{ROOT}/exams/proxy-1028-{k}", f"{ROOT}/runs/p1028-{k}-sub-opus-low",
                         f"{ROOT}/runs/p1028-{k}-sub-exemplar-opus-low")
        for m in errs:
            errs[m].append(e[m])
    errs = {m: np.vstack(v) for m, v in errs.items()}
    rng = np.random.default_rng(0)
    x = np.arange(len(BUDGETS))
    for m, dx, col, lab in (("base", -0.17, "#9a9893", "Beta-binomial baseline"), ("ours", 0.17, BLUE, "Ours")):
        for i in range(len(BUDGETS)):
            v = errs[m][:, i]
            q1, q3 = np.percentile(v, [25, 75])
            bx.plot([i + dx] * 2, [q1, q3], color=col, lw=2.4, alpha=0.30, solid_capstyle="round", zorder=2)
            bx.scatter(i + dx + rng.uniform(-0.06, 0.06, len(v)), v, s=4.5, color=col, alpha=0.8, edgecolor="none",
                       label=lab if i == 0 else None, zorder=3)
        print(f"level error {m}: mean |error| by budget " + " ".join(f"{np.mean(np.abs(errs[m][:, i])):.3f}" for i in range(len(BUDGETS))))
    bx.axhline(0, color=INK2, lw=0.6); grid(bx)
    bx.set_xticks(x, [str(b) for b in BUDGETS]); bx.set_xlim(-0.5, 5.5)
    bx.set_ylabel("Mean prediction minus success rate")
    bx.set_xlabel("Label budget (revealed outcomes per pair)")
    bx.legend(loc="upper right", frameon=False, fontsize=5.6, markerscale=1.6, handletextpad=0.2, borderaxespad=0.2)
    bx.set_title("(b) Level error of each held-out pair", fontsize=7.2, loc="left", color=INK)


def panel_level_mean(bx):
    """Mean over the held-out pairs of |mean prediction - success rate|, by budget, for the lines of panel (a)."""
    errs = {"base": [], "ours": [], "fore": []}
    for k in (1, 2, 3):
        e = level_errors(f"{ROOT}/exams/proxy-1028-{k}", f"{ROOT}/runs/p1028-{k}-sub-opus-low",
                         f"{ROOT}/runs/p1028-{k}-sub-exemplar-opus-low")
        for m in errs:
            errs[m].append(e[m])
    errs = {m: np.abs(np.vstack(v)) for m, v in errs.items()}
    x = np.arange(len(BUDGETS))
    for key, m in (("base", "Beta-binomial baseline"), ("fore", "Opus forecast, no update"), ("ours", "Hierarchical model (ours)")):
        y = errs[key].mean(0)
        bx.plot(x, y, lw=2.0 if key == "ours" else 1.2, marker="o", ms=2.6, mec="white", mew=0.5, clip_on=False,
                label=SHORT[m], **STYLE[m])
        print(f"mean |level error| {key}: " + " ".join(f"{v:.3f}" for v in y))
    bx.set_ylim(0, 0.25); grid(bx)
    bx.set_xticks(x, [str(b) for b in BUDGETS]); bx.set_xlim(-0.2, 5.2)
    bx.set_ylabel("Absolute gap (\u2193 better)", fontfamily=["Helvetica", "DejaVu Sans"])
    bx.set_xlabel("Label budget (revealed outcomes per pair)")
    bx.set_title("(b) Gap to each pair's success rate", fontsize=7.2, loc="left", color=INK)


def held_out_curves():
    """Brier per held-out pair and budget for the baseline, the forecast without update and ours (mean over pairs, and
    per pair with each pair's benchmark for bootstrap intervals), and the rate-only floor (every item of a pair given
    the pair's true success rate, the best any predictor that treats a pair's items alike can do)."""
    allc, benches = {m: [] for m in METHODS}, []
    floor = []
    for k in (1, 2, 3):
        c, b = curves(f"{ROOT}/exams/proxy-1028-{k}", f"{ROOT}/runs/p1028-{k}-sub-opus-low",
                      f"{ROOT}/runs/p1028-{k}-sub-exemplar-opus-low")
        for m in METHODS:
            allc[m].append(c[m])
        benches += b
        for p in load_exam(f"{ROOT}/exams/proxy-1028-{k}")["pairs"]:
            ys = np.concatenate([t["labels"] for t in p["targets"]])
            floor.append(float(((ys.mean() - ys) ** 2).mean()))
    per = {m: np.vstack(v) for m, v in allc.items()}
    return {m: v.mean(0) for m, v in per.items()}, float(np.mean(floor)), per, benches


def alc_gap(per, benches, hi_m, lo_m, draws=4000):
    """ALC of hi_m minus ALC of lo_m over pairs, with a 95% bootstrap interval over benchmarks (seed 0)."""
    w = np.array([.1, .2, .2, .2, .2, .1])
    d = per[hi_m] @ w - per[lo_m] @ w
    keys = sorted(set(benches)); idx = {k: [i for i, c in enumerate(benches) if c == k] for k in keys}
    rng = np.random.default_rng(0)
    bs = [d[np.concatenate([idx[keys[j]] for j in rng.integers(0, len(keys), len(keys))])].mean() for _ in range(draws)]
    lo, hi = np.quantile(bs, [.025, .975])
    return d.mean(), lo, hi


LINES = (("Beta-binomial baseline", "base", "baseline (counts outcomes)"), ("Opus forecast, no update", "fore", "forecast alone"),
         ("Hierarchical model (ours)", "ours", "ours (forecast + update)"))


def panel_brier(ax):
    br, floor, per, benches = held_out_curves()
    x = np.arange(len(BUDGETS))
    base, fore, ours = br["Beta-binomial baseline"], br["Opus forecast, no update"], br["Hierarchical model (ours)"]
    # With budgets equally spaced on the axis, ALC's weights .1 .2 .2 .2 .2 .1 are the trapezoid rule, so each shaded
    # area is an ALC difference: baseline to forecast (the forecast's gain), forecast to ours (the update's gain).
    xf = np.linspace(0, len(BUDGETS) - 1, 400)
    bf, ff, of = (np.interp(xf, x, v) for v in (base, fore, ours))
    ax.fill_between(xf, ff, bf, color=ORANGE, alpha=0.13, lw=0, zorder=1)
    ax.fill_between(xf, of, ff, where=of < ff, interpolate=True, color=BLUE, alpha=0.28, lw=0, zorder=1)
    ax.fill_between(xf, ff, of, where=of > ff, interpolate=True, color=INK2, alpha=0.18, lw=0, zorder=1)
    for m, _, _ in LINES:
        ax.plot(x, br[m], lw=2.0 if m.endswith("(ours)") else 1.2, marker="o", ms=2.6, mec="white", mew=0.5, clip_on=False,
                zorder=3, **STYLE[m])
    ax.axhline(floor, color=MUTED, lw=0.7, ls=(0, (3, 2)), zorder=2)
    ax.text(0.0, floor - 0.003, "best without\nranking items", fontsize=5.4, color=MUTED, va="top", linespacing=0.95)
    ax.text(1.25, 0.2065, "Beta-binomial baseline", fontsize=5.8, color=INK2, va="top")  # inside the shaded area, under its line
    ax.text(5.0, fore[-1] + 0.0035, "forecast without update", fontsize=5.8, color=ORANGE, va="bottom", ha="right")
    ax.text(5.0, ours[-1] - 0.004, "ours", fontsize=5.8, color=BLUE, va="top", ha="right")
    gf = alc_gap(per, benches, "Beta-binomial baseline", "Opus forecast, no update")
    gu = alc_gap(per, benches, "Opus forecast, no update", "Hierarchical model (ours)")
    hd = [plt.Rectangle((0, 0), 1, 1, color=ORANGE, alpha=0.25, lw=0), plt.Rectangle((0, 0), 1, 1, color=BLUE, alpha=0.4, lw=0)]
    lab = [f"from the forecast {gf[0]:.3f} [{gf[1]:.3f}, {gf[2]:.3f}]", f"from the update {gu[0]:.3f} [{gu[1]:.3f}, {gu[2]:.3f}]"]
    ax.legend(hd, lab, loc="upper right", frameon=False, fontsize=5.6, title="ALC gain over the baseline",
              title_fontsize=5.8, handlelength=1.2, handleheight=0.9, handletextpad=0.4, labelspacing=0.3,
              borderaxespad=0.1, alignment="left")
    ax.set_ylim(0.15, 0.272); ax.set_yticks([0.16, 0.18, 0.20, 0.22, 0.24, 0.26]); grid(ax)
    ax.set_xticks(x, [str(b) for b in BUDGETS]); ax.set_xlim(-0.2, 5.2)
    ax.set_ylabel("Brier score (\u2193 better)", fontfamily=["Helvetica", "DejaVu Sans"])
    ax.set_xlabel("Budget: outcomes revealed per (subject, benchmark)")
    ax.set_title("(a) Brier score by budget, held-out proxies", fontsize=7.2, loc="left", color=INK)
    print("Brier: " + "; ".join(f"{m} " + " ".join(f"{v:.3f}" for v in br[m]) for m, _, _ in LINES) + f"; floor {floor:.4f}")
    print(f"ALC gain from the forecast {gf[0]:.4f} [{gf[1]:.4f}, {gf[2]:.4f}], from the update {gu[0]:.4f} [{gu[1]:.4f}, {gu[2]:.4f}]")


# The nine forecasters of the report's appendix table. Index: Artificial Analysis Intelligence Index v5.0.1 at each
# model's best effort (accessed 2026-11-04, external data, entered by hand). Held-out ALC difference from the
# Beta-binomial baseline with its 95% interval over benchmarks: forecaster_constants.py (FC_EXTRA=1), each forecaster
# with its own constants; Opus with a = 0, b = 1 as submitted (report_tables.py).
FORECASTERS = [("Opus 5.5", 59, -0.045, -0.061, -0.030, "Anthropic"), ("Sonnet 5.5", 55, -0.036, -0.050, -0.022, "Anthropic"),
               ("Haiku 5.5", 36, -0.024, -0.036, -0.010, "Anthropic"), ("GPT-6.1 Sol", 55, -0.036, -0.051, -0.022, "OpenAI"),
               ("GPT-6.1 Terra", 51, -0.033, -0.048, -0.018, "OpenAI"), ("GPT-6 Luna", 28, -0.023, -0.036, -0.011, "OpenAI"),
               ("GLM-5.3", 32, -0.028, -0.038, -0.018, "open-weight"), ("GLM-5.3 Flash", 28, -0.023, -0.035, -0.012, "open-weight"),
               ("DeepSeek V4.1 Flash", 33, -0.030, -0.044, -0.016, "open-weight")]


def panel_forecasters(bx):
    look = {"Anthropic": (BLUE, "o"), "OpenAI": (INK, "^"), "open-weight": (AQUA, "s")}
    jit = {"Sonnet 5.5": -0.7, "GPT-6.1 Sol": 0.7, "GPT-6 Luna": -0.7, "GLM-5.3 Flash": 0.7}
    pos = {"Opus 5.5": "R", "Sonnet 5.5": "T", "GPT-6.1 Sol": "B", "GPT-6.1 Terra": "L", "Haiku 5.5": "R", "GPT-6 Luna": "L",
           "GLM-5.3": "B", "GLM-5.3 Flash": "B", "DeepSeek V4.1 Flash": "T"}
    for name, xi, d, lo, hi, fam in FORECASTERS:
        c, mk = look[fam]
        xi = xi + jit.get(name, 0)
        bx.plot([xi, xi], [-hi, -lo], color=c, lw=0.8, alpha=0.55, solid_capstyle="butt", zorder=2)
        bx.plot([xi], [-d], ls="", marker=mk, ms=4.6, color=c, mec="white", mew=0.6, zorder=3)
        p = pos[name]
        if p in "LR":
            bx.annotate(name, (xi, -d), xytext=(4.5 if p == "R" else -4.5, 0), textcoords="offset points", fontsize=5.4,
                        color=INK2, va="center", ha="left" if p == "R" else "right")
        else:
            bx.annotate(name, (xi, -lo if p == "T" else -hi), xytext=(0, 2 if p == "T" else -2), textcoords="offset points",
                        fontsize=5.4, color=INK2, va="bottom" if p == "T" else "top", ha="center")
    bx.axhline(0, color=INK2, lw=0.6)
    hd = [plt.Line2D([], [], ls="", marker=mk, ms=4.6, color=c, mec="white", mew=0.6) for c, mk in look.values()]
    bx.legend(hd, list(look), loc="upper left", frameon=False, fontsize=5.8, handletextpad=0.2, labelspacing=0.35,
              borderaxespad=0.2)
    bx.set_xlim(15, 67); bx.set_ylim(-0.004, 0.07); grid(bx)
    bx.set_xlabel("Capability index of the forecaster (best effort)")
    bx.set_ylabel("ALC gain over the baseline (\u2191 better)", fontfamily=["Helvetica", "DejaVu Sans"])
    bx.set_title("(b) Held-out ALC gain of ours, by forecaster", fontsize=7.2, loc="left", color=INK)


def panel_rate_error(bx):
    errs = {"base": [], "ours": [], "fore": []}
    for k in (1, 2, 3):
        e = level_errors(f"{ROOT}/exams/proxy-1028-{k}", f"{ROOT}/runs/p1028-{k}-sub-opus-low",
                         f"{ROOT}/runs/p1028-{k}-sub-exemplar-opus-low")
        for m in errs:
            errs[m].append(e[m])
    lv = {m: np.abs(np.vstack(v)).mean(0) for m, v in errs.items()}
    x = np.arange(len(BUDGETS))
    for m, key, _ in LINES:
        bx.plot(x, lv[key], lw=2.0 if key == "ours" else 1.2, marker="o", ms=2.6, mec="white", mew=0.5, clip_on=False,
                **STYLE[m])
    bx.text(1.3, lv["base"][1] + 0.01, "baseline (counts outcomes)", fontsize=5.8, color=INK2, va="bottom")
    bx.text(0.0, lv["fore"][0] - 0.012, "forecast alone", fontsize=5.8, color=ORANGE, va="top")
    bx.text(1.0, lv["ours"][1] + 0.01, "ours", fontsize=5.8, color=BLUE, va="bottom", ha="center")
    bx.set_ylim(0, 0.26); grid(bx)
    bx.set_xticks(x, [str(b) for b in BUDGETS]); bx.set_xlim(-0.2, 5.2)
    bx.set_ylabel("Error in success rate (\u2193 better)", fontfamily=["Helvetica", "DejaVu Sans"])
    bx.set_xlabel("Outcomes revealed per (subject, benchmark)")
    bx.set_title("(b) The forecast knows each success rate early", fontsize=7.2, loc="left", color=INK)
    print("rate error: " + "; ".join(f"{k} " + " ".join(f"{v:.3f}" for v in lv[k]) for _, k, _ in LINES))


def panel_memory(ax, fig4=False):
    import pandas as pd
    exam = load_exam(mg.SUBSET)
    cat = pd.read_parquet(mg.CATALOG)
    names = {f: [n, bid] for f, n, bid in zip(cat.folder, cat.name, cat.benchmark_id)}
    grades = {(r["run"], r["benchmark"]): r["match"] for r in map(json.loads, open(mg.GRADES)) if r.get("match")}
    opus, _ = mg.recognition("know-opus-low", names, grades)
    rows = []
    for jn, (run, kind, _) in mg.JUDGES.items():
        st = mg.pair_stats(exam, mg.judgments(run, kind, exam), lambda pi, t: True)
        d = mg.split_diff(st, opus)
        rows.append((JUDGE_LABEL[jn], mg.summarize(st)["skill"], d[0]["skill"], d[1]["skill"]))
    if fig4:  # Figure 4 keeps one Opus row; the other two setups are in the appendix table
        rows = [r for r in rows if not any(w in r[0] for w in ("analyse", "thinking"))]
    rows.sort(key=lambda r: r[1])
    y = np.arange(len(rows)); grid(ax, "x")
    for yi, (_, _, yes, no) in zip(y, rows):
        ax.plot([yes, no], [yi, yi], color=GRID, lw=2.0, solid_capstyle="round", zorder=1)
        ax.scatter([no], [yi], s=16, color="#a3a29d", zorder=3, edgecolor="white", linewidth=0.6)
        ax.scatter([yes], [yi], s=16, color=INK, zorder=3, edgecolor="white", linewidth=0.6)
        if fig4:  # the bar's length, the skill lost on the benchmarks Opus recognizes
            ax.text(max(yes, no) + 0.02, yi, f"{no - yes:.2f}", fontsize=5.4, color=INK2, va="center", ha="left")
    ax.axvline(0, color=MUTED, lw=0.6)
    ax.set_yticks(y, [r[0] for r in rows], fontsize=6)
    ax.set_xlabel("Brier skill score at budget 0")
    ax.legend(handles=[plt.Line2D([], [], marker="o", ls="", ms=3.5, color="#a3a29d", label="Opus does not recognize (46)"),
                       plt.Line2D([], [], marker="o", ls="", ms=3.5, color=INK, label="Opus recognizes (75)")],
              loc="upper left", frameon=False, fontsize=5.6, handletextpad=0.3)
    ax.set_title("(c) Skill on benchmarks Opus recognizes or not", fontsize=7.2, loc="left", color=INK)


def panel_errors(ax):
    exam = load_exam(f"{ROOT}/exams/mdb-judge-1027"); low = load(f"{ROOT}/runs/mdb-judge-opus-low")
    proxy = set()
    for d in pa.PROXIES:
        proxy |= {p["benchmark_name"] for p in load_exam(f"{ROOT}/exams/{d}")["pairs"]}
    by = {}
    for pi, p in enumerate(exam["pairs"]):
        ts = [t for t in p["targets"] if (pi, t["key"]) in low]
        if ts:
            by.setdefault(p["benchmark_name"], []).append(np.mean([low[(pi, t["key"])] for t in ts]) - p["pair_success_rate"])
    shown = sorted(b for b in by if b not in proxy)
    random.Random(1).shuffle(shown)
    anon = {f"B{i + 1:03d}": b for i, b in enumerate(shown)}
    group_of = {anon[a]: g for g, ids in GROUPS.items() for a in ids if a in anon}
    xs, ys, gs = [], [], []
    for b, errs in by.items():
        if len(errs) >= 2:
            for i, e in enumerate(errs):
                xs.append(np.mean(errs[:i] + errs[i + 1:])); ys.append(e); gs.append(group_of.get(b))
    xs, ys = np.array(xs), np.array(ys); r = np.corrcoef(xs, ys)[0, 1]
    grid(ax, "both"); lim = 0.85
    ax.axhline(0, color=MUTED, lw=0.5); ax.axvline(0, color=MUTED, lw=0.5)
    ax.plot([-lim, lim], [-lim, lim], color=MUTED, lw=0.5, ls=(0, (3, 2)))
    other = np.array([g is None for g in gs])
    ax.scatter(xs[other], ys[other], s=6, color="#c9c8c3", edgecolor="white", linewidth=0.3, zorder=2)
    short = ["strict answer checking", "lenient grading of long outputs", "knowledge the subject lacks"]
    for g, c, lab in zip(GROUPS, (BLUE, ORANGE, AQUA), short):
        m = np.array([gg == g for gg in gs])
        ax.scatter(xs[m], ys[m], s=14, color=c, edgecolor="white", linewidth=0.6, zorder=3, label=lab)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_xlabel("Error on the benchmark's other subjects")
    ax.set_ylabel("Error on this subject")
    ax.text(0.03, 0.97, f"r = {r:.2f}, {len(xs)} pairs, {sum(len(e) >= 2 for e in by.values())} benchmarks",
            transform=ax.transAxes, fontsize=5.8, color=INK2, va="top")
    ax.legend(loc="lower right", bbox_to_anchor=(1.03, -0.01), frameon=False, fontsize=5.2, title="cited by the forecaster for",
              title_fontsize=5.4, handletextpad=0.1, borderpad=0.2, labelspacing=0.25, alignment="left")
    ax.set_title("(d) Forecast errors are shared within a benchmark", fontsize=7.2, loc="left", color=INK)


def main():
    out_dir = sys.argv[1]
    plt.rcParams.update({"font.size": 6.5})
    fig, axs = plt.subplots(2, 2, figsize=(5.5, 4.7))
    panel_curves(axs[0, 0], axs[0, 1])
    panel_memory(axs[1, 0])
    panel_errors(axs[1, 1])
    fig.subplots_adjust(wspace=0.42, hspace=0.48)
    save(fig, out_dir, "fig_overview")
    # Figure 3: Brier by budget with the shaded ALC gains, and the held-out gain by forecaster
    fig, axs = plt.subplots(1, 2, figsize=(5.5, 1.95))
    panel_brier(axs[0])
    panel_forecasters(axs[1])
    fig.subplots_adjust(wspace=0.32, bottom=0.22, top=0.89, left=0.09, right=0.98)
    save(fig, out_dir, "fig_main")
    # Figure 4: the recognition panel alone (the shared-error scatter is now Figure 2(a), fig_update.py), drawn half
    # width so that the caption sits beside it; legend above the rows, Opus's rows in bold
    fig, ax = plt.subplots(figsize=(3.3, 2.15))
    panel_memory(ax, fig4=True)
    leg = ax.get_legend(); hs = leg.legend_handles; ls = [t.get_text() for t in leg.get_texts()]; leg.remove()
    left = -0.66  # in axes widths: the legend and title start at the figure's left edge, above the row labels
    ax.legend(hs, ls, loc="lower left", bbox_to_anchor=(left, 1.0), ncol=2, frameon=False, fontsize=5.6, handletextpad=0.2,
              columnspacing=0.9, borderaxespad=0.2)
    for t in ax.get_yticklabels():
        if t.get_text().startswith("Opus 5.5"):
            t.set_fontweight("bold"); t.set_color(INK)
    ax.set_xlabel("Brier skill score at budget 0 (\u2192 better)", fontfamily=["Helvetica", "DejaVu Sans"])
    ax.set_title("Skill lost where Opus recognizes the benchmark", fontsize=7.2, loc="left", color=INK, pad=13, x=left)
    ax.set_xlim(right=0.42)
    fig.subplots_adjust(left=0.405, right=0.975, bottom=0.17, top=0.82)
    for ext in ("pdf", "png"):  # exact size (no tight box), so the paper can place it at 0.6 of the text width unscaled
        fig.savefig(os.path.join(out_dir, f"fig_analysis.{ext}"), dpi=200)
    plt.close(fig)
    # Appendix I figure: the shared-error scatter of Figure 2(a), coloured by the causes the forecaster named
    fig, ax = plt.subplots(figsize=(3.3, 2.9))
    panel_errors(ax)
    ax.set_title("Forecast errors by the cause the forecaster named", fontsize=7.2, loc="left", color=INK)
    fig.subplots_adjust(left=0.15, right=0.97, bottom=0.13, top=0.92)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"fig_errors.{ext}"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
