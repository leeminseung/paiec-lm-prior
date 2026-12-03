"""Worked example of the predictor on one held-out benchmark with two subjects: tau2-bench (held-out proxy 1), with
OpenAI o4-mini and GPT-4.1 mini. Chosen to show each part of the model: the forecast ranks items well but sets their
level far too low, the benchmark intercept corrects the level, outcomes of one subject move the other's predictions, and
the subject intercepts and the slope take smaller parts.

Writes fig_worked_table.tex (the report's appendix table of this example: five GPT-4.1 mini items evenly spaced in
forecast rank, shown by domain and the first words of the customer's request, with the forecast, our predictions at
budgets 1, 7 and 31 and the outcome, the Beta-binomial baseline, then the revealed successes of both subjects). Prints
the numbers behind the worked-example paragraphs, including the posterior modes and each subject's mean prediction by
budget with and without the other subject's outcomes. The figure of this example is drawn by fig_update.py. No model calls.

Usage: python -I worked_example.py <out_dir>
"""
import json
import os
import sys

import numpy as np

FIG = "./report/figures"
sys.path.insert(0, FIG)
from make_figures import ROOT, logit  # noqa: E402
sys.path.insert(0, f"{ROOT}/practice")
from common import BUDGETS, load_exam  # noqa: E402
from eval_prior_combo import A0, ALPHA, M, counts  # noqa: E402
from exemplar_shift import load  # noqa: E402
from hier_llm import TAU  # noqa: E402
from hier_slope import posterior_slope  # noqa: E402

EXAM, T_RUN, E_RUN = "proxy-1028-1", "p1028-1-sub-opus-low", "p1028-1-sub-exemplar-opus-low"
BENCH, MAIN = "tau2_bench", "OpenAI GPT-4.1 mini"
SB, SP = 1.09, 0.46
SHOW = (1, 7, 31)
sig = lambda e: 1 / (1 + np.exp(-e))


def request(content):
    d = json.loads(content)
    task = d.get("task", {})
    ins = task.get("user_scenario", {}).get("instructions", {})
    text = (ins.get("reason_for_call") if isinstance(ins, dict) else None) or task.get("ticket") or ""
    return d["environment_info"]["domain_name"], " ".join(text.split())


def first_words(text, limit):
    out = ""
    for w in text.split(" "):
        if len(out) + len(w) + 1 > limit:
            return out + "\\ldots"
        out = f"{out} {w}".strip()
    return out


def esc(s):
    return s.replace("&", "\\&").replace("%", "\\%").replace("$", "\\$").replace("#", "\\#").replace("_", "\\_")


def predict(th, C, z, j, k):
    x = np.zeros(2 + k); x[0] = 1; x[1] = z; x[2 + j] = 1
    return float(sig((z + x @ th) / np.sqrt(1 + np.pi * (x @ C @ x) / 8)))


def main():
    out_dir = sys.argv[1]
    exam = load_exam(f"{ROOT}/exams/{EXAM}")
    pt, pe = load(f"{ROOT}/runs/{T_RUN}"), load(f"{ROOT}/runs/{E_RUN}")
    pairs = exam["pairs"]
    members = [pi for pi, p in enumerate(pairs) if p["benchmark_name"] == BENCH]
    names = [pairs[pi]["subject"]["normalized_name"].replace("OpenAI ", "") for pi in members]
    jm = [pairs[pi]["subject"]["normalized_name"] for pi in members].index(MAIN)
    k = len(members)
    zt = lambda pi, t: logit(pt.get((pi, t["key"]), M))
    ze = lambda pi, a: logit(pe.get((pi, a["key"]), M))
    cnt = counts(exam)

    post, mean, own, base = {}, {}, {}, {}
    for b in BUDGETS:
        obs = [(j, ze(pi, a), a["label"]) for j, pi in enumerate(members) for a in pairs[pi]["acquisitions"][:b]]
        th, C = posterior_slope(obs, k, SB, SP, TAU)
        post[b] = (th, C)
        for j, pi in enumerate(members):
            tg = pairs[pi]["targets"]
            mean[(b, j)] = np.mean([predict(th, C, zt(pi, t), j, k) for t in tg])
            th1, C1 = posterior_slope([(0, o[1], o[2]) for o in obs if o[0] == j], 1, SB, SP, TAU)
            own[(b, j)] = np.mean([predict(th1, C1, zt(pi, t), 0, 1) for t in tg])
            x, kk, s, n = cnt[(b, pi)]
            base[(b, j)] = (x + ALPHA * (s + A0 * M) / (n + A0)) / (kk + ALPHA)
    rate = [np.mean([np.mean(t["labels"]) for t in pairs[pi]["targets"]]) for pi in members]
    fmean = [np.mean([pt.get((pi, t["key"]), M) for t in pairs[pi]["targets"]]) for pi in members]

    # (a) table
    pm = members[jm]
    items = sorted(pairs[pm]["targets"], key=lambda t: -pt.get((pm, t["key"]), M))
    picks = [items[int(round(r))] for r in np.linspace(0, len(items) - 1, 5)]
    sh = lambda v: f"\\shs{{neutral}}{{{v:.2f}}}{{0}}{{1}} {v:.2f}"  # grey: depth is the probability, not better or worse
    rows = ["\\begin{tabular}{@{}lccccc@{}}", "    \\toprule",
            "    & & \\multicolumn{3}{c}{Prediction at budget} & \\\\", "    \\cmidrule(lr){3-5}",
            "    Item: domain, request & Forecast & 1 & 7 & 31 & Outcome \\\\", "    \\midrule",
            f"    \\multicolumn{{6}}{{@{{}}l}}{{\\emph{{{names[jm]}, five of its {len(items)} scored items}}}} \\\\"]
    for t in picks:
        dom, req = request(t["item"]["item_content"])
        dom = dom.replace("-workflow", "")
        rows.append(f"    {esc(dom)}: ``{esc(first_words(req, 31 - len(dom)))}'' & {sh(pt.get((pm, t['key']), M))} & "
                    + " & ".join(sh(predict(*post[b], zt(pm, t), jm, k)) for b in SHOW)
                    + f" & {sum(t['labels'])} of {len(t['labels'])} \\\\")
    rows.append("    Beta-binomial baseline, every item & & " + " & ".join(sh(base[(b, jm)]) for b in SHOW) + " & \\\\")
    rows.append("    \\midrule")
    rows.append("    \\multicolumn{6}{@{}l}{\\emph{Revealed outcomes, used for both subjects}} \\\\")
    for j, pi in enumerate(members):
        acq = pairs[pi]["acquisitions"]
        rows.append(f"    Successes revealed, {names[j]} & & " + " & ".join(f"{sum(a['label'] for a in acq[:b])} of {b}" for b in SHOW) + " & \\\\")
    rows += ["    \\bottomrule", "\\end{tabular}"]
    with open(os.path.join(out_dir, "fig_worked_table.tex"), "w") as f:
        f.write("\n".join(rows) + "\n")


    for j, pi in enumerate(members):
        print(f"{names[j]}: {len(pairs[pi]['targets'])} scored items, success rate {rate[j]:.3f}, mean forecast {fmean[j]:.3f}")
        print("   mean prediction " + " ".join(f"b{b}={mean[(b, j)]:.2f}" for b in BUDGETS))
        print("   own-only        " + " ".join(f"b{b}={own[(b, j)]:.2f}" for b in BUDGETS))
    for b in BUDGETS:
        th = post[b][0]
        print(f"b={b:2} u={th[0]:+.2f} beta={th[1]:+.2f} " + " ".join(f"v[{names[j]}]={th[2 + j]:+.2f}" for j in range(k)))
    for j, pi in enumerate(members):  # within-pair AUC over responses, ties count half
        sc = [(pt.get((pi, t["key"]), M), y) for t in pairs[pi]["targets"] for y in t["labels"]]
        pos, neg = [q for q, y in sc if y == 1], [q for q, y in sc if y == 0]
        print(f"{names[j]}: within-pair AUC {np.mean([(a > b) + 0.5 * (a == b) for a in pos for b in neg]):.3f}")

    # where this benchmark sits among the 27 held-out pairs: ALC gain over the baseline and forecast level error
    import report_tables as rt
    gains, level = [], []
    for spec in rt.SPECS[2:]:
        out, cl = rt.pair_alc(*spec)
        ex = load_exam(f"{ROOT}/exams/{spec[1]}"); tq = load(f"{ROOT}/runs/{spec[2]}")
        for pi, p in enumerate(ex["pairs"]):
            g = out[rt.REF][pi] - out["Hierarchical logit model with Opus offsets"][pi]
            err = abs(np.mean([tq.get((pi, t["key"]), M) for t in p["targets"]]) - np.mean([np.mean(t["labels"]) for t in p["targets"]]))
            gains.append((g, spec[1], p["benchmark_name"], p["subject"]["normalized_name"]))
            level.append((err, spec[1], p["benchmark_name"], p["subject"]["normalized_name"]))
    print(f"held-out pairs {len(gains)}: median ALC gain over the baseline {np.median([g[0] for g in gains]):.4f}")
    for g in gains:
        if g[1] == EXAM and g[2] == BENCH:
            print(f"  {g[3]}: ALC gain {g[0]:.4f}")
    print("largest forecast level errors (|mean forecast - success rate|):", [(round(e[0], 3), e[2], e[3]) for e in sorted(level, reverse=True)[:3]])


if __name__ == "__main__":
    main()
