"""Tables and plots for the report, written to results/.

    python3 analyze.py --offline      # threshold sweep and fold savings; no model, no API key
    python3 analyze.py                # the above plus the tables and plots of results/main.jsonl
"""

import argparse
import collections
import glob
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from assignment2.content import ContentReuse  # noqa: E402
from assignment2.policy import TaskReuse  # noqa: E402
from run import CONFIGS, DATA, DATASETS, ROOT, verified  # noqa: E402

OUT = os.path.join(ROOT, "results")
COLORS = {"baseline": "#8a8f98", "task": "#2f6fb0", "content": "#d98324", "both": "#3b8f5a"}
METRICS = ["requests", "tool_calls", "input_tokens", "seconds"]


def grade_reuse(dataset, policy, tasks):
    """(reused, wrong) when ``policy`` answers from history alone, graded by verify.py."""
    reused = wrong = 0
    path = os.path.join(OUT, "_answer.json")
    for task in tasks:
        answer = policy.lookup(task)
        if answer is not None:
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(answer, handle)
            reused += 1
            wrong += not verified(dataset, task["tid"], path)
            os.remove(path)
    return reused, wrong


def sweep():
    """Reuse decisions by threshold: MinHash similarity alone versus the full policy."""
    cuts = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    table = {}
    for dataset in DATASETS:
        env = os.path.join(DATA, dataset, "env")
        tasks = [json.load(open(p, encoding="utf-8"))
                 for p in sorted(glob.glob(os.path.join(env, "incoming", "*.json")))]
        plain = [grade_reuse(dataset, TaskReuse(env, cut, guarded=False), tasks) for cut in cuts]
        table[dataset] = {"tasks": len(tasks), "similarity_only": dict(zip(map(str, cuts), plain)),
                          "policy": grade_reuse(dataset, TaskReuse(env), tasks)}
        print(dataset, table[dataset], flush=True)
    with open(os.path.join(OUT, "sweep.json"), "w", encoding="utf-8") as handle:
        json.dump(table, handle, indent=1)
    fig, axes = plt.subplots(2, 4, figsize=(14, 6), sharex=True, constrained_layout=True)
    for axis, dataset in zip(axes.flat, DATASETS):
        pairs = list(table[dataset]["similarity_only"].values())
        axis.plot(cuts, [r - w for r, w in pairs], marker="o", color=COLORS["task"],
                  label="correct (similarity only)")
        axis.plot(cuts, [w for _, w in pairs], marker="x", color="#c0392b",
                  label="incorrect (similarity only)")
        reused, wrong = table[dataset]["policy"]
        axis.axhline(reused - wrong, ls="--", color=COLORS["both"],
                     label="correct (full policy; 0 incorrect)" if not wrong else "correct (policy)")
        axis.set_title("%s (%d tasks)" % (dataset, table[dataset]["tasks"]))
    axes[0, 0].legend(fontsize=7)
    fig.supxlabel("similarity threshold")
    fig.supylabel("reused answers")
    fig.savefig(os.path.join(OUT, "threshold.png"), dpi=160)


def fold_savings():
    """Characters removed when every file of a scenario is read once, in name order."""
    rows = {}
    for dataset in ["hosts", "configs", "code", "threads", "revisions", "logs"]:
        total = collections.Counter()
        for scenario in glob.glob(os.path.join(DATA, dataset, "env", "scenarios", "*")):
            layer = ContentReuse()
            for path in sorted(glob.glob(os.path.join(scenario, "**", "*"), recursive=True)):
                if os.path.isfile(path):
                    with open(path, encoding="utf-8") as handle:
                        lines = handle.read().splitlines()
                    layer.fold("read_file(%s)" % os.path.relpath(path, scenario), "\n".join(
                        "%d\t%s" % pair for pair in enumerate(lines, 1)))
                    total["files"] += 1
            total.update(folds=layer.folds, chars_in=layer.chars_in, chars_out=layer.chars_out,
                         microseconds=int(layer.seconds * 1e6))
        rows[dataset] = {"files": total["files"], "folds": total["folds"],
                         "saved": 1 - total["chars_out"] / total["chars_in"],
                         "ms_per_file": total["microseconds"] / 1e3 / total["files"]}
        print(dataset, rows[dataset])
    with open(os.path.join(OUT, "folds.json"), "w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=1)


def paired(rows):
    """Input tokens saved against baseline, with a 95% bootstrap interval over tasks."""
    by_task = collections.defaultdict(dict)
    for row in rows:
        by_task[row["dataset"], row["tid"]][row["config"]] = row
    tasks = [by_task[key] for key in sorted(by_task)]
    picks = np.random.default_rng(580).integers(0, len(tasks), (10000, len(tasks)))
    base = np.array([t["baseline"]["input_tokens"] for t in tasks])
    lines = ["\n| vs baseline | input tokens saved | 95% interval | newly passed | newly failed "
             "(reused) | chars of tool output removed | baseline tokens of the reused tasks |",
             "|---|---|---|---|---|---|---|"]
    for config in list(CONFIGS)[1:]:
        new = np.array([t[config]["input_tokens"] for t in tasks])
        low, high = np.percentile(1 - new[picks].sum(1) / base[picks].sum(1), [2.5, 97.5])
        won = sum(t[config]["passed"] and not t["baseline"]["passed"] for t in tasks)
        lost = [t for t in tasks if t["baseline"]["passed"] and not t[config]["passed"]]
        seen = sum(t[config]["chars_in"] for t in tasks)
        cut = seen - sum(t[config]["chars_out"] for t in tasks)
        hit = base[[t[config]["reused"] for t in tasks]].sum() / base.sum()
        lines.append("| %s | %.1f%% | %.1f to %.1f%% | %d | %d (%d) | %.1f%% | %.1f%% |" % (
            config, 100 * (1 - new.sum() / base.sum()), 100 * low, 100 * high, won, len(lost),
            sum(t[config]["reused"] for t in lost), 100 * cut / max(seen, 1), 100 * hit))
    return lines


def experiments(path):
    """Per-dataset and overall tables plus the efficiency plots."""
    latest = {}
    with open(path, encoding="utf-8") as handle:
        for row in map(json.loads, handle):
            latest[row["dataset"], row["config"], row["tid"]] = row
    # Compare like with like: only tasks finished under all four configurations.
    finished = collections.Counter(key[::2] for key, row in latest.items() if "error" not in row)
    rows = [row for key, row in latest.items() if finished[key[::2]] == len(CONFIGS)]
    names = [d for d in DATASETS if any(r["dataset"] == d for r in rows)]
    stats = {}
    for dataset in names + ["ALL"]:
        for config in CONFIGS:
            part = [r for r in rows if r["config"] == config and dataset in (r["dataset"], "ALL")]
            if not part:
                continue
            entry = {m: sum(r[m] for r in part) for m in METRICS}
            entry.update(n=len(part), accuracy=sum(r["passed"] for r in part) / len(part),
                         reused=sum(r["reused"] for r in part), errors=sum("error" in r for r in part),
                         wrong_reuse=sum(r["reused"] and not r["passed"] for r in part),
                         folds=sum(r["folds"] for r in part),
                         overhead_s=sum(r["lookup_s"] + r["content_s"] + r["index_build_s"]
                                        for r in part))
            stats[dataset, config] = entry
    lines = ["| dataset | config | tasks | accuracy | reused (wrong) | folds | requests | tool calls "
             "| input tokens | time (s) | overhead (s) |", "|---" * 11 + "|"]
    for (dataset, config), s in stats.items():
        lines.append("| %s | %s | %d | %.1f%% | %d (%d) | %d | %d | %d | %d | %.0f | %.2f |" % (
            dataset, config, s["n"], 100 * s["accuracy"], s["reused"], s["wrong_reuse"], s["folds"],
            s["requests"], s["tool_calls"], s["input_tokens"], s["seconds"], s["overhead_s"]))
    lines += paired(rows)
    errors = sum(s["errors"] for key, s in stats.items() if key[0] == "ALL")
    lines.append("\nTasks ending in an API error (re-run run.py to retry): %d" % errors)
    with open(os.path.join(OUT, "table.md"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
    print("\n".join(lines))

    fig, axes = plt.subplots(1, 4, figsize=(17, 4), constrained_layout=True)
    for axis, metric in zip(axes, ["accuracy", "input_tokens", "tool_calls", "seconds"]):
        for k, config in enumerate(CONFIGS):
            have = [(x, stats[d, config]) for x, d in enumerate(names) if (d, config) in stats]
            axis.bar([x + (k - 1.5) * 0.2 for x, _ in have],
                     [s[metric] if metric == "accuracy" else s[metric] / s["n"] for _, s in have],
                     0.2, color=COLORS[config], label=config)
        axis.set_xticks(range(len(names)), names, rotation=45, ha="right")
        axis.set_title(metric if metric == "accuracy" else metric + " per task")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=4)
    fig.savefig(os.path.join(OUT, "datasets.png"), dpi=160)

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for dataset in names:
        for config in list(CONFIGS)[1:]:
            base, new = stats.get((dataset, "baseline")), stats.get((dataset, config))
            if base and new and base["input_tokens"]:
                saved = 100 * (1 - new["input_tokens"] / base["input_tokens"])
                left.scatter(saved, 100 * (new["accuracy"] - base["accuracy"]), color=COLORS[config])
                left.annotate(dataset, (saved, 100 * (new["accuracy"] - base["accuracy"])), fontsize=6)
    for config in list(CONFIGS)[1:]:
        left.scatter([], [], color=COLORS[config], label=config)
    left.axhline(0, color="#999", lw=0.8)
    left.set(xlabel="input tokens saved vs baseline (%)", ylabel="accuracy change (points)",
             title="Efficiency vs correctness")
    left.legend(fontsize=8)
    have = [c for c in list(CONFIGS)[1:] if ("ALL", c) in stats and ("ALL", "baseline") in stats]
    saved = [stats["ALL", "baseline"]["seconds"] - stats["ALL", c]["seconds"] for c in have]
    cost = [stats["ALL", c]["overhead_s"] for c in have]
    right.bar([x - 0.2 for x in range(len(have))], saved, 0.4, label="time saved", color="#3b8f5a")
    right.bar([x + 0.2 for x in range(len(have))], cost, 0.4, label="MinHash overhead", color="#c0392b")
    for x, (s, c) in enumerate(zip(saved, cost)):
        right.annotate("%.0f s / %.2f s" % (s, c), (x, max(s, c, 0)), ha="center", fontsize=8)
    right.set_xticks(range(len(have)), have)
    right.set(ylabel="seconds, all tasks", title="Overhead vs savings")
    right.legend(fontsize=8)
    fig.savefig(os.path.join(OUT, "tradeoff.png"), dpi=160)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--results", default=os.path.join(OUT, "main.jsonl"))
    options = parser.parse_args()
    os.makedirs(OUT, exist_ok=True)
    sweep()
    fold_savings()
    if not options.offline:
        experiments(options.results)
