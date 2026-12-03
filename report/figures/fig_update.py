"""Figure 2: why one benchmark-level shift is shared by the subjects of a benchmark, and what the update does.

(a) Calibration set: each (subject, benchmark)'s budget-0 forecast error (mean forecast minus success rate) against the
    mean error on the benchmark's other subjects (benchmarks with at least two subjects); tau2-bench's points marked.
(b) tau2-bench (held-out proxy 1) after 31 revealed outcomes per subject, on logit axes so that the model's correction
    is a straight line: the forecast without update, the forecast plus the shared shift u_B, and each subject's line with its own
    shift v_sB and the slope 1 + beta_B (posterior modes). Circles are the revealed outcomes grouped by forecast; the star
    is the item of Figure 1(a), on its subject's line. An inset magnifies the lines at forecast 0.5 (logit 0), with the same
    zoom on both axes, so the gaps there are the subjects' v_sB.
(c) The same benchmark's u_B (posterior mode and 95% interval) after 0, 1, 3, 7, 15 and 31 revealed outcomes per subject,
    against its prior from the calibration set (grey, 95%); the interval's width is what Eq. 3 uses to pull predictions
    toward 0.5.
No model calls.

Usage: python -I fig_update.py <out_dir>
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

FIG = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, FIG)
from make_figures import BLUE, GRID, INK, INK2, MUTED, ORANGE, ROOT, load, load_exam, logit  # noqa: E402
sys.path.insert(0, f"{ROOT}/practice")
from hier_llm import TAU  # noqa: E402
from hier_slope import posterior_slope  # noqa: E402

M = 0.575
SB, SP = 1.09, 0.46
EXAM, T_RUN, E_RUN, BENCH = "proxy-1028-1", "p1028-1-sub-opus-low", "p1028-1-sub-exemplar-opus-low", "tau2_bench"
BUDGET = 31
ITEM = "7f7641e6469f084e"  # the airline item shown in Figure 1(a), one of GPT-4.1 mini's scored items
LIGHT = "#8dbbee"  # second subject: same hue as ours, lighter


def style(ax):
    ax.grid(color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(MUTED)
    ax.tick_params(colors=INK2, labelsize=5.8, pad=1.5)


def panel_shared(ax):
    exam = load_exam(f"{ROOT}/exams/mdb-judge-1027")
    low = load(f"{ROOT}/runs/mdb-judge-opus-low")
    by = {}
    for pi, p in enumerate(exam["pairs"]):
        ts = [t for t in p["targets"] if (pi, t["key"]) in low]
        if ts:
            by.setdefault(p["benchmark_name"], []).append(
                (np.mean([low[(pi, t["key"])] for t in ts]) - p["pair_success_rate"], p["subject"]["normalized_name"]))
    xs, ys, mark, who = [], [], [], []
    for b, rows in by.items():
        errs = [e for e, _ in rows]
        if len(errs) >= 2:
            for i, (e, name) in enumerate(rows):
                xs.append(np.mean(errs[:i] + errs[i + 1:])); ys.append(e); mark.append(b == BENCH); who.append(name)
    xs, ys, mark = np.array(xs), np.array(ys), np.array(mark)
    r = np.corrcoef(xs, ys)[0, 1]
    lim = 0.85
    ax.axhline(0, color=MUTED, lw=0.5); ax.axvline(0, color=MUTED, lw=0.5)
    ax.plot([-lim, lim], [-lim, lim], color=MUTED, lw=0.6, ls=(0, (3, 2)))
    ax.scatter(xs[~mark], ys[~mark], s=5, color="#a3a29d", edgecolor="none", zorder=2)
    # the marked benchmark's subjects, one marker shape each, named in a key in the empty lower right
    shapes = ["o", "^", "s"]
    idx = sorted(np.flatnonzero(mark), key=lambda i: who[i])
    for n, i in enumerate(idx):
        ax.scatter([xs[i]], [ys[i]], s=19, marker=shapes[n % 3], facecolor="white", edgecolor=INK, linewidth=0.9, zorder=3 + n,
                   label=who[i].replace("OpenAI ", "").replace("Google ", ""))
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.9), frameon=False, fontsize=5.4, title="tau2-bench", title_fontsize=5.8, handletextpad=0.2,
              labelspacing=0.3, borderaxespad=0.2, alignment="left")
    ax.text(-0.80, 0.74, f"r = {r:.2f}", fontsize=6.2, color=INK)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_xticks([-0.5, 0, 0.5]); ax.set_yticks([-0.5, 0, 0.5])
    ax.set_xlabel("Error on the benchmark's other subjects", fontsize=6.2, labelpad=1)
    ax.set_ylabel("Error on this subject", fontsize=6.2, labelpad=1)
    ax.set_title("(a) Forecast error of each\n(subject, benchmark)", fontsize=7, loc="left", color=INK)
    style(ax)
    print(f"(a) r = {r:.3f} over {len(xs)} (subject, benchmark) pairs, {sum(len(e) >= 2 for e in by.values())} benchmarks;"
          f" tau2-bench errors {np.round(ys[mark], 2)}")


def panel_shift(ax):
    exam = load_exam(f"{ROOT}/exams/{EXAM}")
    pe = load(f"{ROOT}/runs/{E_RUN}")
    pairs = exam["pairs"]
    members = [pi for pi, p in enumerate(pairs) if p["benchmark_name"] == BENCH]
    names = [pairs[pi]["subject"]["normalized_name"].replace("OpenAI ", "") for pi in members]
    k = len(members)
    obs = [(j, logit(pe.get((pi, a["key"]), M)), a["label"]) for j, pi in enumerate(members)
           for a in pairs[pi]["acquisitions"][:BUDGET]]
    th, C = posterior_slope(obs, k, SB, SP, TAU)
    u, beta = th[0], th[1]
    order = sorted(range(k), key=lambda j: -th[2 + j])  # the subject with the larger own shift is drawn darker
    col = {order[0]: BLUE, order[1]: LIGHT}
    lo, hi = -3.3, 2.0
    xs = np.linspace(lo, hi, 100)
    ax.plot(xs, xs, color=ORANGE, lw=1.1, ls=(0, (1.2, 1.2)), zorder=2)
    ax.plot(xs, (1 + beta) * xs + u, color=INK, lw=1.0, ls=(0, (3, 1.6)), zorder=3.5)  # the benchmark's shared line, on top
    for j, pi in enumerate(members):
        acq = pairs[pi]["acquisitions"][:BUDGET]
        z = np.array([logit(pe.get((pi, a["key"]), M)) for a in acq]); y = np.array([a["label"] for a in acq])
        bins = np.array_split(np.argsort(z), 3)
        bx = [z[b].mean() for b in bins]
        by = logit(np.clip(np.array([y[b].mean() for b in bins]), 0.04, 0.96))
        ax.scatter(bx, by, s=15, facecolor="white", edgecolor=col[j], lw=1.0, zorder=4)
        ax.plot(xs, (1 + beta) * xs + u + th[2 + j], color=col[j], lw=1.5, zorder=3)
    # labels: the forecast line; u_B and v_sB stacked on one vertical line at forecast 0.5 (logit 0), where the slope term
    # is zero, so the lower arrow is exactly u_B (forecast line to the shared line) and the upper one exactly v_sB (shared
    # line to the subject's line); the slope along the lines; a small key for the subjects in the empty lower right
    ax.text(0.3, 0.12, "forecast without update", color=ORANGE, fontsize=5.4, ha="left", va="top", rotation=45, rotation_mode="anchor", transform_rotates_text=True)
    j0, j1 = order
    v0 = th[2 + j0]
    ax.annotate("", xy=(0, u - 0.04), xytext=(0, 0.04),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.8, mutation_scale=6, shrinkA=0, shrinkB=0), zorder=5)
    ax.annotate("", xy=(0, u + v0 - 0.01), xytext=(0, u + 0.03),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.6, mutation_scale=4.5, shrinkA=0, shrinkB=0), zorder=5)
    ax.text(0.1, u / 2 + 0.15, f"$u_B$\n+{u:.1f}", fontsize=6.0, color=INK, ha="left", va="center", linespacing=1.0)
    # the slope, an update parameter like u_B and v_sB: in black, along and just above the darker subject line, left of
    # the arrows where no circle sits
    xs_ = -3.0
    ax.text(xs_, (1 + beta) * xs_ + u - 0.42, f"$1+\\beta_B$ = {1 + beta:.2f}", fontsize=6.0, color=INK,
            ha="left", va="top", rotation=np.degrees(np.arctan(1 + beta)), rotation_mode="anchor", transform_rotates_text=True)
    # the item of Figure 1(a): its forecast and our prediction for it after 31 outcomes per subject (Eq. 3)
    pt = load(f"{ROOT}/runs/{T_RUN}")
    pm = members[j0]
    z = logit(pt[(pm, ITEM)])
    xv = np.zeros(2 + k); xv[0] = 1; xv[1] = z; xv[2 + j0] = 1
    pred = 1 / (1 + np.exp(-(z + xv @ th) / np.sqrt(1 + np.pi * float(xv @ C @ xv) / 8)))  # Eq. 3, for the log
    on_line = (1 + beta) * z + u + v0  # the item's point on its subject's line, the posterior modes the lines show
    ax.plot([z], [on_line], ls="", marker="*", ms=7.5, color=INK, mec="white", mew=0.5, zorder=6)
    hd = [plt.Line2D([], [], color=INK, lw=1.0, ls=(0, (3, 1.6))), plt.Line2D([], [], color=BLUE, lw=1.5),
          plt.Line2D([], [], color=LIGHT, lw=1.5), plt.Line2D([], [], ls="", marker="o", ms=3.6, mfc="white", mec=INK2, mew=0.9), plt.Line2D([], [], ls="", marker="*", ms=5.5, color=INK)]
    ax.legend(hd, ["$u_B$: all subjects", f"+ $v_{{sB}}$: {names[j0]}", f"+ $v_{{sB}}$: {names[j1]}", "revealed rate, 3 bins", "item of Fig. 1a"], loc="lower right", frameon=False, fontsize=5.6,
              handlelength=1.4, handletextpad=0.4, labelspacing=0.3, borderaxespad=0.1)
    # magnified view at forecast 0.5 (logit 0), where the slope term is zero, so each line's gap above the dashed one is
    # that subject's v_sB; drawn after the layout is fixed (finish_inset), with the same zoom on both axes
    ins = ax.inset_axes([0.05, 0.705, 0.42, 0.285])
    ax._zoom = (ins, u, beta, [th[2 + j] for j in range(k)], [col[j] for j in range(k)], j0)
    ticks = np.array([0.05, 0.2, 0.5, 0.8, 0.95])
    ax.set_xticks(logit(ticks[:4]), [f"{t:g}" for t in ticks[:4]])
    ax.set_yticks(logit(ticks), [f"{t:g}" for t in ticks])
    ax.set_xlim(lo, hi); ax.set_ylim(lo, 3.6)
    ax.set_xlabel("Opus forecast", fontsize=6.2, labelpad=1)
    ax.set_ylabel("Success probability", fontsize=6.2, labelpad=1)
    ax.set_title("(b) tau2-bench after 31\nrevealed outcomes per subject", fontsize=7, loc="left", color=INK)
    style(ax)
    print(f"(b) budget {BUDGET}: u_B {u:+.3f}, beta_B {beta:+.3f}, v_sB " + ", ".join(f"{names[j]} {th[2 + j]:+.3f}" for j in range(k))
          + f"; Figure 1(a)'s item: forecast {pt[(pm, ITEM)]:.2f}, on its line {1 / (1 + np.exp(-on_line)):.3f}, prediction (Eq. 3) {pred:.3f}")


def finish_inset(fig, ax, lo=-3.3, hi=2.0, ylo=-3.3, yhi=3.6):
    ins, u, beta, vs, cols, j0 = ax._zoom
    pos = ax.get_position(); W, H = pos.width * fig.get_figwidth(), pos.height * fig.get_figheight()
    ry = 0.52
    ih, iw = 0.285 * H, 0.42 * W
    r = (W / (hi - lo)) / (H / (yhi - ylo))  # x inches per unit over y inches per unit in the main panel
    rx = iw / (r * ih / ry)
    zx = np.linspace(-rx, rx, 20)
    ins.plot(zx, (1 + beta) * zx + u, color=INK, lw=1.0, ls=(0, (3, 1.6)), zorder=3.5)
    for v, c in zip(vs, cols):
        ins.plot(zx, (1 + beta) * zx + u + v, color=c, lw=1.5, zorder=3)
        ins.annotate("", xy=(0, u + v), xytext=(0, u), arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.6,
                     mutation_scale=3.5, shrinkA=0, shrinkB=0), zorder=5)
    for jj, v in enumerate(vs):
        if jj == j0:
            ins.text(-0.03 * rx, u + v + 0.03, f"$v_{{sB}}$ {v:+.2f}", fontsize=5.0, color=INK, ha="right", va="bottom")
        else:
            ins.text(0.03 * rx, u - 0.02, f"$v_{{sB}}$ {v:+.2f}", fontsize=5.0, color=INK, ha="left", va="top")
    ins.set_xlim(-rx / 2, rx / 2); ins.set_ylim(u - 0.1, u + 0.42)
    ins.set_xticks([]); ins.set_yticks([])
    for sp in ins.spines.values():
        sp.set_visible(True); sp.set_color(MUTED); sp.set_linewidth(0.5)
    ax.indicate_inset_zoom(ins, edgecolor=MUTED, lw=0.5)


def panel_budget(ax):
    exam = load_exam(f"{ROOT}/exams/{EXAM}")
    pe = load(f"{ROOT}/runs/{E_RUN}")
    pairs = exam["pairs"]
    members = [pi for pi, p in enumerate(pairs) if p["benchmark_name"] == BENCH]
    k = len(members)
    bud = [0, 1, 3, 7, 15, 31]
    mu, sd = [], []
    for b in bud:
        obs = [(j, logit(pe.get((pi, a["key"]), M)), a["label"]) for j, pi in enumerate(members)
               for a in pairs[pi]["acquisitions"][:b]]
        th, C = posterior_slope(obs, k, SB, SP, TAU)
        mu.append(th[0]); sd.append(np.sqrt(C[0, 0]))
    x = np.arange(len(bud)); mu = np.array(mu); sd = np.array(sd)
    ax.axhspan(-1.96 * SB, 1.96 * SB, color="#e4e3df", lw=0, zorder=0)
    # measure one bar, the widest (budget 0), and name what its length means
    ax.annotate("", xy=(0.28, mu[0] - 1.96 * sd[0]), xytext=(0.28, mu[0] + 1.96 * sd[0]),
                arrowprops=dict(arrowstyle="<|-|>", color=INK2, lw=0.6, mutation_scale=4, shrinkA=0, shrinkB=0), zorder=4)
    ax.text(0.4, -1.15, "uncertainty of $u_B$", fontsize=5.3, color=INK2, rotation=90, ha="left", va="center")
    ax.text(len(bud) - 0.75, -1.96 * SB + 0.12, "prior from the\ncalibration set", fontsize=5.3, color=INK2, ha="right", va="bottom", linespacing=0.95)
    ax.axhline(0, color=ORANGE, lw=1.0, ls=(0, (1.2, 1.2)), zorder=1)
    ax.errorbar(x, mu, yerr=1.96 * sd, fmt="o", ms=3.2, color=BLUE, mfc=BLUE, lw=0.8, capsize=0, zorder=3)
    ax.plot(x, mu, color=BLUE, lw=0.8, zorder=2)
    ax.set_xticks(x, [str(b) for b in bud])
    ax.set_xlim(-0.4, len(bud) - 0.6); ax.set_ylim(-2.6, 3.6)
    ax.set_xlabel("Outcomes per subject", fontsize=6.2, labelpad=1)
    ax.set_ylabel("$u_B$ (95% interval)", fontsize=6.2, labelpad=1)
    ax.set_title("(c) $u_B$ as revealed\noutcomes accumulate", fontsize=7, loc="left", color=INK)
    style(ax)
    print("(c) u_B by budget", np.round(mu, 2), "sd", np.round(sd, 2))


def main():
    out_dir = sys.argv[1]
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                         "font.size": 6.5, "axes.linewidth": 0.6, "axes.labelcolor": INK2, "pdf.fonttype": 42})
    fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(5.5, 2.55), gridspec_kw={"width_ratios": [0.85, 1.1, 0.75]})
    panel_shared(ax)
    panel_shift(bx)
    panel_budget(cx)
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.17, top=0.84, wspace=0.42)
    finish_inset(fig, bx)
    fig.savefig(os.path.join(out_dir, "fig_update.pdf"))
    fig.savefig(os.path.join(out_dir, "fig_update.png"), dpi=250)


if __name__ == "__main__":
    main()
