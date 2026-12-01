"""Offline checks quoted in the report: MinHash error, fold safety, held-out reuse. No model, no key.

    python3 checks.py
"""

import glob
import importlib
import json
import os
import random
import subprocess
import sys
import tempfile

import numpy as np

from assignment2.content import ContentReuse, _header_label, _quote, decode, encode, split_files
from assignment2.minhash import signature, similarity
from assignment2.policy import TaskReuse
from run import DATA, ROOT

ALL_DATASETS = ["tickets", "bugs", "docs", "citations", "hosts", "configs", "code", "threads",
                "revisions", "logs"]
SEEDS = range(901, 906)
LINES = ["", "a = 1", "+x", "-y", "@ lines 1-2 read here:", "@ after line 3, added:", "> q", "> > z",
         "[reuse] hi", "\t", "5\tz", "quoted with '> '"] + ["k%d = %d" % (i, i) for i in range(30)]


def minhash_error(rng):
    """Estimated minus exact Jaccard similarity on 300 random pairs of sets."""
    errors = []
    for _ in range(300):
        a = rng.sample(range(2000), 300)
        shared = rng.randint(0, 300)
        b = a[:shared] + rng.sample(range(3000, 9000), 300 - shared)
        exact = len(set(a) & set(b)) / len(set(a) | set(b))
        errors.append(similarity(signature(set(map(str, a))), signature(set(map(str, b)))) - exact)
    print("MinHash: bias %.4f, RMSE %.4f (theory: at most %.4f)" % (
        np.mean(errors), np.sqrt(np.mean(np.square(errors))), 0.5 / 128 ** 0.5))


def fuzz_codec(rng, rounds=20000):
    """decode(encode(x)) == x for random edits of lines that look like the encoding itself."""
    failures = 0
    for _ in range(rounds):
        ref = [rng.choice(LINES) for _ in range(rng.randint(0, 25))]
        new = list(ref)
        for _ in range(rng.randint(0, 8)):
            kind = rng.random()
            if kind < 0.3:
                new.insert(rng.randint(0, len(new)), rng.choice(LINES))
            elif new:
                at = rng.randrange(len(new))
                if kind < 0.6:
                    new.pop(at)
                else:
                    new[at] = _quote(new[at]) if kind < 0.8 else rng.choice(LINES)
        failures += decode(encode("ref", ref, "new", new), ref) != new
    print("codec fuzz: %d failures in %d" % (failures, rounds))


def rebuild(shown):
    """The original multi-file output, reconstructed only from what the model is shown."""
    references, out = {}, []
    for header, body in split_files(shown):
        lines = body.split("\n")
        if body.startswith("[reuse]"):
            reference = body.split(" repeats " if " repeats " in lines[0] else " is identical to ")[1]
            lines = decode(body, references[reference.split(" above")[0]])
        else:
            references[_header_label(header, "")] = lines
        out += [header] + lines
    return "\n".join(out)


def multi_file_dumps():
    """Print every file of a scenario in one output: fold it, then rebuild it."""
    for dataset in ["hosts", "configs", "code", "revisions", "threads", "logs"]:
        size = shown_size = failures = 0
        for scenario in sorted(glob.glob(os.path.join(DATA, dataset, "env", "scenarios", "*"))):
            sections = []
            for path in sorted(glob.glob(os.path.join(scenario, "**", "*"), recursive=True)):
                if os.path.isfile(path) and os.path.getsize(path):
                    with open(path, encoding="utf-8") as handle:
                        sections.append("=== %s ===\n%s" % (os.path.relpath(path, scenario),
                                                           handle.read().rstrip("\n")))
            dump = "\n".join(sections)
            shown = ContentReuse().fold("bash(loop)", dump)
            size, shown_size = size + len(dump), shown_size + len(shown)
            failures += rebuild(shown) != dump
        print("multi-file dump, %-9s: %2.0f%% of characters saved, %d rebuild failures" % (
            dataset, 100 * (1 - shown_size / size), failures))


def held_out():
    """Reuse decisions on freshly generated streams. Labels are used only to grade them."""
    total = wrong = 0
    with tempfile.TemporaryDirectory() as folder:
        for dataset in ALL_DATASETS:
            verify = importlib.import_module("assignment2.datasets.%s.verify" % dataset)
            hits = bad = 0
            for seed in SEEDS:
                base = os.path.join(folder, "%s-%d" % (dataset, seed))
                subprocess.run([sys.executable, os.path.join(DATA, dataset, "generate.py"), "--seed",
                                str(seed), "--out", base], check=True, capture_output=True, cwd=ROOT)
                verify.HIDDEN = os.path.join(base, "hidden")
                policy = TaskReuse(os.path.join(base, "env"))
                for path in glob.glob(os.path.join(base, "env", "incoming", "*.json")):
                    with open(path, encoding="utf-8") as handle:
                        task = json.load(handle)
                    answer = policy.lookup(task)
                    if answer is not None:
                        hits += 1
                        bad += not all(check[0] for check in verify.grade(task["tid"], answer).values())
            print("held-out %-9s: %3d reused, %d wrong" % (dataset, hits, bad), flush=True)
            total, wrong = total + hits, wrong + bad
    print("held-out total: %d reused, %d wrong" % (total, wrong))


if __name__ == "__main__":
    minhash_error(random.Random(1))
    fuzz_codec(random.Random(2))
    multi_file_dumps()
    held_out()
