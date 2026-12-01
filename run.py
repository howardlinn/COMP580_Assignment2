"""Run the four configurations and append one JSON line per task to results/<out>.jsonl.

    python3 run.py --spartacus ../Spartacus                  # all 8 datasets, all tasks
    python3 run.py --datasets hosts --limit 3 --out smoke    # a cheap smoke test

Re-running the same command resumes. An API error stops its stream, so that a task is never
skipped and later reuse stays comparable. ``--rpm`` spaces out requests for rate-limited keys;
that waiting is excluded from the reported times.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from assignment2.content import ContentReuse
from assignment2.policy import TaskReuse

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "assignment2", "datasets")
MODEL = "gemini-3.5-flash-lite"
PROMPT = ("Read INSTRUCTIONS.md and task.json in the working directory, solve the task, "
          "and write the result to answer.json.")
DATASETS = ["tickets", "docs", "citations", "hosts", "configs", "code", "revisions", "threads"]
CONFIGS = {"baseline": (False, False), "task": (True, False),
           "content": (False, True), "both": (True, True)}
_write_lock = threading.Lock()
_pace_lock = threading.Lock()
_paced = threading.local()  # seconds this thread has spent waiting for a request slot
_next_slot = [0.0]


def pace_requests(provider, rpm):
    """Give every model request its own slot, ``60 / rpm`` seconds apart across all streams."""
    complete = provider.complete

    def paced(*args, **kwargs):
        with _pace_lock:
            slot = max(_next_slot[0], time.perf_counter())
            _next_slot[0] = slot + 60.0 / rpm
        wait = max(0.0, slot - time.perf_counter())
        time.sleep(wait)
        _paced.seconds = getattr(_paced, "seconds", 0.0) + wait
        return complete(*args, **kwargs)

    provider.complete = paced


def make_workdir(env, task):
    """A fresh directory outside the repository holding only what the agent may see."""
    workdir = tempfile.mkdtemp(prefix="a2-")
    for name in os.listdir(env):
        if os.path.isfile(os.path.join(env, name)):
            shutil.copy(os.path.join(env, name), workdir)
    if "scenario" in task:
        wanted = task["scenario"].upper().replace("-", "")
        for sid in os.listdir(os.path.join(env, "scenarios")):
            if sid.replace("-", "") == wanted:
                shutil.copytree(os.path.join(env, "scenarios", sid), workdir, dirs_exist_ok=True)
    with open(os.path.join(workdir, "task.json"), "w", encoding="utf-8") as handle:
        json.dump(task, handle, indent=2)
    return workdir


def run_agent(workdir, layer, max_turns):
    """Run Spartacus once; return its counters. ``layer`` is a ContentReuse or None."""
    from spartacus import Harness
    from spartacus.tools import core_tools
    count = {"requests": 0, "tool_calls": 0, "input_tokens": 0, "output_tokens": 0, "tools": {},
             "outputs": []}

    def on_event(kind, payload):
        if kind == "assistant":
            count["requests"] += 1
            count["input_tokens"] += payload["usage"]["input"]
            count["output_tokens"] += payload["usage"]["output"]
        elif kind == "tool_start":
            count["tool_calls"] += 1
            count["tools"][payload["name"]] = count["tools"].get(payload["name"], 0) + 1
        elif kind == "tool_end":
            call = payload["call"]
            count["outputs"].append([call["name"], str(call["args"])[:300], len(str(payload["result"]))])

    wrapped = [layer.wrap(tool) for tool in core_tools(workdir)] if layer else None
    # Sub-agents are off in every configuration, so that all tool output passes the layer.
    agent = Harness(workdir, model=MODEL, extra_tools=wrapped, on_event=on_event,
                    max_turns=max_turns, persist=False, enable_subagents=False)
    try:
        agent.run(PROMPT)
    except Exception as error:  # an API failure is recorded and retried on the next run
        count["error"] = "%s: %s" % (type(error).__name__, error)
    return count


def verified(dataset, tid, answer_path):
    """Run the dataset's own verifier as a separate process."""
    return subprocess.run([sys.executable, os.path.join(DATA, dataset, "verify.py"), "--tid", tid,
                           "--answer", answer_path], capture_output=True).returncode == 0


def run_task(dataset, config, task, policy, max_turns):
    """Solve one task under one configuration and return its result row."""
    row = {"dataset": dataset, "config": config, "tid": task["tid"], "seq": task["seq"],
           "reused": False, "requests": 0, "tool_calls": 0, "input_tokens": 0, "output_tokens": 0}
    workdir = make_workdir(os.path.join(DATA, dataset, "env"), task)
    answer_path = os.path.join(workdir, "answer.json")
    layer = ContentReuse() if CONFIGS[config][1] else None
    _paced.seconds = 0.0
    started = time.perf_counter()
    answer = policy.lookup(task) if policy else None
    row["lookup_s"] = time.perf_counter() - started if policy else 0.0
    if answer is not None:
        row["reused"] = True
        with open(answer_path, "w", encoding="utf-8") as handle:
            json.dump(answer, handle)
    else:
        row.update(run_agent(workdir, layer, max_turns))
    row["seconds"] = time.perf_counter() - started - _paced.seconds
    row.update(content_s=layer.seconds if layer else 0.0, folds=layer.folds if layer else 0,
               chars_in=layer.chars_in if layer else 0, chars_out=layer.chars_out if layer else 0)
    row["passed"] = verified(dataset, task["tid"], answer_path)
    if row["passed"]:
        with open(answer_path, encoding="utf-8") as handle:
            row["answer"] = json.load(handle)
    shutil.rmtree(workdir)
    return row


def run_stream(dataset, config, args, done, out):
    """Process one dataset's tasks in arrival order under one configuration."""
    env = os.path.join(DATA, dataset, "env")
    started = time.perf_counter()
    policy = TaskReuse(env) if CONFIGS[config][0] else None
    build_s = time.perf_counter() - started
    tasks = []
    for name in os.listdir(os.path.join(env, "incoming")):
        with open(os.path.join(env, "incoming", name), encoding="utf-8") as handle:
            tasks.append(json.load(handle))
    for task in sorted(tasks, key=lambda t: t["seq"])[:args.limit]:
        row = done.get((dataset, config, task["tid"]))
        if row is None:
            row = run_task(dataset, config, task, policy, args.max_turns)
            row["index_build_s"] = build_s
            build_s = 0.0  # charged once, to the first task of the stream
            with _write_lock, open(out, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(row) + "\n")
            print("%-9s %-8s %s %s %6.1fs %7d tok%s" % (
                dataset, config, task["tid"], "PASS" if row["passed"] else "FAIL", row["seconds"],
                row["input_tokens"], "  reused" if row["reused"] else ""), flush=True)
            if row.get("error"):
                print("%s/%s stopped: %s" % (dataset, config, row["error"][:200]), flush=True)
                return
        if policy and row["passed"] and not row["reused"]:
            policy.add(task, row["answer"])  # indexed only after verification


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spartacus", default=os.path.join(ROOT, "..", "Spartacus"))
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    parser.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    parser.add_argument("--limit", type=int, help="first N tasks of each stream (default: all)")
    parser.add_argument("--max-turns", type=int, default=40)
    parser.add_argument("--jobs", type=int, default=4, help="streams run in parallel")
    parser.add_argument("--rpm", type=float, help="cap on model requests per minute")
    parser.add_argument("--out", default="main")
    args = parser.parse_args()
    sys.path.insert(0, os.path.abspath(args.spartacus))
    from spartacus import provider
    provider.api_key("gemini")  # fail now, with a clear message, if no key is configured

    if args.rpm:
        pace_requests(provider, args.rpm)

    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    out = os.path.join(ROOT, "results", args.out + ".jsonl")
    done = {}
    if os.path.exists(out):
        with open(out, encoding="utf-8") as handle:
            for row in map(json.loads, handle):
                if not row.get("error"):
                    done[row["dataset"], row["config"], row["tid"]] = row
    with ThreadPoolExecutor(args.jobs) as pool:
        streams = [pool.submit(run_stream, dataset, config, args, done, out)
                   for dataset in args.datasets for config in args.configs]
        for stream in streams:
            stream.result()


if __name__ == "__main__":
    main()
