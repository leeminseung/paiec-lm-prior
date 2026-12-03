"""Checks asked for by the PAIEC reviewers, from stored forecasts only (no model calls).

1. Slope prior: held-out and validation ALC of our method with tau = 0.30 (the report's value) and tau = 0.45 (50% wider,
   for benchmarks whose forecast reliability varies more than on the calibration set).
2. Forecasts not answered by Opus 5.5: Sonnet 5.5 replacements of refusals (first validation proxy) and CLI answers
   in which an earlier Opus model wrote more output tokens than Opus 5.5 (the criterion behind Appendix A's shares). Where they fall (proxy, benchmark, pair success rate), and the ALC when they
   are left out (targets dropped from scoring for every predictor, revealed items dropped from our update).

Bootstrap intervals over benchmarks use 4,000 draws and seed 0, as in report_tables.py.

Usage: python -I review_checks.py
"""
import collections
import json
import os
import sys

import numpy as np

FIG = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, FIG)
from make_figures import ROOT, logit, sig  # noqa: E402
sys.path.insert(0, f"{ROOT}/practice")
from common import BUDGETS, load_exam  # noqa: E402
from eval_prior_combo import A0, ALPHA, M, counts  # noqa: E402
from exemplar_shift import load  # noqa: E402
from hier_slope import posterior_slope  # noqa: E402

W = np.array([.1, .2, .2, .2, .2, .1])
SB, SP = 1.09, 0.46
SPECS = [("Validation 1", "rehearsal-02", "r02-opus-low-fb", "r02-exemplar-opus-low-fb"),
         ("Validation 2", "proxy-confirm-1026", "pc-sub-opus-low", "pc-sub-exemplar-opus-low")] + \
        [(f"Held-out {k}", f"proxy-1028-{k}", f"p1028-{k}-sub-opus-low", f"p1028-{k}-sub-exemplar-opus-low")
         for k in (1, 2, 3)]
HELD_OUT = {"Held-out 1", "Held-out 2", "Held-out 3"}


def rows(path):
    with open(path) as fh:
        return [json.loads(line) for line in fh]


def earlier(d):
    """True when a CLI answer came mostly from a model other than Opus 5.5 (more output tokens than Opus 5.5)."""
    mu = d.get("model_usage") or {}
    other = sum((v or {}).get("outputTokens", 0) or 0 for k, v in mu.items() if k != "claude-opus-5-5")
    return bool(mu) and other > ((mu.get("claude-opus-5-5") or {}).get("outputTokens", 0) or 0)


def not_opus(label):
    """(pair, key) of target and revealed-item forecasts that Opus 5.5 did not answer."""
    if label == "Validation 1":  # targets: refusals in the API run, replaced by Sonnet 5.5 in the merged file
        api = {(d["pair"], d["key"]) for d in rows(f"{ROOT}/runs/r02-api-claude-opus-5-5-low-adaptive/predictions.jsonl")
               if d.get("budget", 0) == 0 and d.get("probability") is None}
        exem = rows(f"{ROOT}/runs/r02-sub-exemplar-opus-low/predictions.jsonl")
    else:
        t_run = dict((s[0], s[2]) for s in SPECS)[label]
        api = {(d["pair"], d["key"]) for d in rows(f"{ROOT}/runs/{t_run}/predictions.jsonl")
               if earlier(d)}
        exem = rows(f"{ROOT}/runs/{dict((s[0], s[3]) for s in SPECS)[label]}/predictions.jsonl")
    ex = {(d["pair"], d["key"]) for d in exem
          if d.get("probability") is None or earlier(d)}
    return api, ex


def predict(exam, zt, ze, tau, skip):
    """Our method (hier_slope.predict_all_slope) with the revealed items in skip left out of the update."""
    pairs, bench, out = exam["pairs"], {}, {}
    for pi, p in enumerate(pairs):
        bench.setdefault(p["anon_benchmark_id"], []).append(pi)
    for b in BUDGETS:
        for members in bench.values():
            obs = [(j, ze[(pi, a["key"])], a["label"]) for j, pi in enumerate(members)
                   for a in pairs[pi]["acquisitions"][:b] if (pi, a["key"]) not in skip]
            th, C = posterior_slope(obs, len(members), SB, SP, tau)
            for j, pi in enumerate(members):
                for t in pairs[pi]["targets"]:
                    z = zt[(pi, t["key"])]
                    x = np.zeros(2 + len(members)); x[0] = 1; x[1] = z; x[2 + j] = 1
                    out[(b, pi, t["key"])] = float(sig((z + x @ th) / np.sqrt(1 + np.pi * float(x @ C @ x) / 8)))
    return out


def pair_alcs(label, ex_name, t_run, e_run):
    exam = load_exam(f"{ROOT}/exams/{ex_name}")
    pt, pe = load(f"{ROOT}/runs/{t_run}"), load(f"{ROOT}/runs/{e_run}")
    cnt = counts(exam)
    zt = {(pi, t["key"]): logit(pt.get((pi, t["key"]), M)) for pi, p in enumerate(exam["pairs"]) for t in p["targets"]}
    ze = {(pi, a["key"]): logit(pe.get((pi, a["key"]), M)) for pi, p in enumerate(exam["pairs"]) for a in p["acquisitions"]}
    bad_t, bad_e = not_opus(label)
    preds = {"ours": predict(exam, zt, ze, 0.30, set()), "ours, tau 0.45": predict(exam, zt, ze, 0.45, set()),
             "ours, Opus forecasts only": predict(exam, zt, ze, 0.30, bad_e)}
    out = collections.defaultdict(list)
    for pi, p in enumerate(exam["pairs"]):
        curves = collections.defaultdict(list)
        for b in BUDGETS:
            x, k, s, n = cnt[(b, pi)]
            base = (x + ALPHA * (s + A0 * M) / (n + A0)) / (k + ALPHA)
            se, nn = collections.defaultdict(float), collections.defaultdict(int)
            for t in p["targets"]:
                keep = (pi, t["key"]) not in bad_t
                v = {"baseline": base, "ours": preds["ours"][(b, pi, t["key"])],
                     "ours, tau 0.45": preds["ours, tau 0.45"][(b, pi, t["key"])],
                     "baseline, Opus forecasts only": base if keep else None,
                     "ours, Opus forecasts only": preds["ours, Opus forecasts only"][(b, pi, t["key"])] if keep else None}
                for r, q in v.items():
                    if q is not None:
                        se[r] += sum((q - y) ** 2 for y in t["labels"]); nn[r] += len(t["labels"])
            for r in se:
                curves[r].append(se[r] / nn[r])
        for r, c in curves.items():
            out[r].append(float(np.array(c) @ W))
    info = [(label, p["benchmark_name"], np.mean([np.mean(t["labels"]) for t in p["targets"]])) for p in exam["pairs"]]
    flagged = collections.Counter()
    for pi, key in bad_t | bad_e:
        flagged[exam["pairs"][pi]["benchmark_name"]] += 1
    n_fore = sum(len(p["targets"]) + min(31, len(p["acquisitions"])) for p in exam["pairs"])
    return out, info, flagged, len(bad_t), len(bad_e), n_fore


def compare(sel, allp, info, a, b, title):
    idx = [i for i, c in enumerate(info) if c[0] in sel]
    keys = sorted({info[i][:2] for i in idx}); members = {kk: [j for j, i in enumerate(idx) if info[i][:2] == kk] for kk in keys}
    rng = np.random.default_rng(0)
    draws = [np.concatenate([members[keys[j]] for j in rng.integers(0, len(keys), len(keys))]) for _ in range(4000)]
    va, vb = np.array([allp[a][i] for i in idx]), np.array([allp[b][i] for i in idx])
    d = va - vb
    lo, hi = np.quantile([d[s].mean() for s in draws], [.025, .975])
    print(f"  {title}: {a} {va.mean():.5f} vs {b} {vb.mean():.5f}, difference {d.mean():+.5f} [{lo:+.4f}, {hi:+.4f}]")


def main():
    allp, info = collections.defaultdict(list), []
    print("Forecasts not answered by Opus 5.5 (targets, revealed items among the first 31), by benchmark:")
    tot_bad = tot = 0
    for spec in SPECS:
        out, inf, flagged, nt, ne, n_fore = pair_alcs(*spec)
        for r, v in out.items():
            allp[r] += v
        info += inf
        tot_bad += nt + ne; tot += n_fore
        print(f"  {spec[0]}: {nt} targets, {ne} revealed items, of {n_fore} forecasts; {dict(flagged)}")
    print(f"  total {tot_bad} of {tot} ({100 * tot_bad / tot:.1f}%)")
    for title, sel in (("held-out", HELD_OUT), ("validation", {"Validation 1", "Validation 2"})):
        print(f"\n{title}:")
        compare(sel, allp, info, "ours", "baseline", "report's method")
        compare(sel, allp, info, "ours, tau 0.45", "ours", "slope prior 50% wider")
        compare(sel, allp, info, "ours, tau 0.45", "baseline", "wider slope prior against the baseline")
        compare(sel, allp, info, "ours, Opus forecasts only", "baseline, Opus forecasts only", "Opus forecasts only")


if __name__ == "__main__":
    main()
