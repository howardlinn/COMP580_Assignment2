# Assignment 2: MinHash for Efficient Agent Trajectories

**Datasets (8):** tickets, docs, citations, hosts, configs, code, revisions, threads (400 tasks).
**Model:** gemini-3.5-flash-lite. **Code:** `assignment2/{minhash,policy,content}.py` (415 lines).
**Repository:** <https://github.com/howardlinn/COMP580_Assignment2>

**Summary.** Task reuse answered 156 of 400 tasks (the manifests list 160 duplicates) with no wrong
answer and cut input tokens 51% (about 41 points of it from the reuse itself), tool calls 40% and time
39%, at similar accuracy (95.2% vs 94.2%). Content reuse is lossless but its 6.5%
live token saving is not distinguishable from zero. Using both was not better than task reuse alone.

## 1. Methodology

**MinHash and LSH.** Three-word shingles; 128 functions h(x) = (ax + b) mod (2^31 - 1) over a
blake2b digest, fixed seed 580. Measured on 300 random set pairs: RMSE 0.035 (theory: at most 0.044).

**Task-level policy.** MinHash *proposes* a record; reuse needs all four rules:

1. LSH (64 bands x 2 rows) retrieves it, with estimated similarity >= 0.10.
2. Its validation key (the fields INSTRUCTIONS.md says must match) is equal after normalisation:
   product/code/platform; exception/frame/version series; identifier/status class; the five
   citation fields; or scenario/kind/target.
3. Where the key is necessary but not sufficient (tickets, bugs), the story must match. If both
   bodies contain guide cue phrases for their symptom, the cue sets must be equal. Otherwise
   similarity must reach max(0.50, 0.10 + the highest similarity of any same-key, different-answer
   history pair). On tickets this calibrates to 0.66.
4. All records that pass agree on the answer.

Anything else runs the agent. Agent answers are indexed only after verify.py passes. Design and
calibration used env/ (plus the READMEs); `hidden/` is read only by verify.py, for grading.

**Content-level policy.** For outputs of read_file, bash and grep of at least 300 characters,
MinHash (per file section, when one output prints several files) with numbers masked finds an earlier full output (32 bands x 4 rows, similarity >= 0.5).
The model is then shown an exact line diff with *no* masking. A fold is used only if it decodes back
to the original lines and saves at least 25%. Otherwise the original output is returned. Folds
refer only to outputs shown in full, never to other folds.

**Setup.** Same prompt, model, turn limit (40) and tools in all four configurations, sub-agents off.
Each task runs in a fresh directory outside the repository. Spartacus fixes temperature at 0.4 and
exposes no seed, so model runs are not bit-reproducible; everything else is seeded. Each stream
(dataset x configuration) runs its tasks in arrival order; 8 streams run in parallel, at most 200
requests per minute, and that waiting is excluded from times. Times include MinHash overhead.

**Deviations.** (a) The first choice included `bugs`; after 66 finished runs at about 260k input tokens
per task it was replaced by `threads` to stay within budget (rows kept in `results/bugs_partial.jsonl`).
(b) The run was interrupted and resumed several times. Three runs that ended in a connection error
were retried, and two that stalled for over 10 minutes (both had passed; kept in
`results/stalled.jsonl`) were set aside and rerun. (c) The method was designed from the datasets'
`env/` folders and READMEs; the shared `common.py` was read in part, and `generate.py` was run, not
read, to make the held-out streams below.

## 2. Results

### 2.1 Reuse decisions (offline, history index only)

| dataset | tasks | duplicates | reused | wrong | similarity only at 0.7: reused / wrong |
|---|---|---|---|---|---|
| tickets | 70 | 28 | 19 | 0 | 13 / 2 |
| docs | 60 | 24 | 19 | 0 | 20 / 9 |
| citations | 70 | 28 | 24 | 0 | 30 / 12 |
| hosts | 40 | 16 | 13 | 0 | 15 / 5 |
| configs | 40 | 16 | 13 | 0 | 11 / 4 |
| code | 40 | 16 | 13 | 0 | 11 / 3 |
| revisions | 40 | 16 | 11 | 0 | 12 / 4 |
| threads | 40 | 16 | 12 | 0 | 8 / 2 |

"duplicates" counts come from each MANIFEST.json and include duplicates of earlier *tasks*, which can
only be reused once the agent has solved those tasks. Held-out check: 50 streams generated with
seeds 901-905 for all ten datasets gave 777 reuses and 0 wrong (`checks.py`).

![Threshold](results/threshold.png)

### 2.2 Folding when every scenario file is read once (offline)

| dataset | folds / files | characters saved | ms per file |
|---|---|---|---|
| hosts | 151 / 175 | 54% | 0.5 |
| configs | 164 / 212 | 56% | 0.4 |
| code | 139 / 283 | 65% | 0.4 |
| revisions | 173 / 198 | 48% | 0.4 |
| threads | 158 / 710 | 14% | 0.4 |
| logs (not in the 8, control) | 0 / 181 | 0% | 1.5 |

Codec fuzz test: 20,000 random edit scripts, 0 decoding failures. Printing all files of a scenario in
one command instead saves 50 / 54 / 64 / 47 / 13 / 0% in the same order; every original was rebuilt
exactly from what the model is shown (`checks.py`).

### 2.3 Live runs, four configurations (all 1,600 runs)

| config | accuracy | reused (wrong) | folds | requests | tool calls | input tokens | output tokens | time (s) | overhead (s) |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 94.2% | 0 (0) | 0 | 5138 | 4837 | 45.98M | 271k | 3779 | 0.0 |
| task | 95.2% | 156 (0) | 0 | 3106 | 2919 | 22.66M | 163k | 2290 | 0.7 |
| content | 96.0% | 0 (0) | 367 | 5082 | 4767 | 42.97M | 270k | 3699 | 13.6 |
| both | 94.2% | 156 (0) | 222 | 3265 | 3095 | 26.56M | 190k | 2437 | 8.2 |

| vs baseline | input tokens saved (95% bootstrap interval) | tool calls saved | time saved | tasks newly passed / newly failed | failed on a reused task |
|---|---|---|---|---|---|
| task | 50.7% (41.1 to 59.2) | 40% | 39% | 17 / 13 | 0 |
| content | 6.5% (-6.7 to 18.0) | 1% | 2% | 18 / 11 | 0 |
| both | 42.2% (29.3 to 52.9) | 36% | 36% | 18 / 18 | 0 |

| dataset | tasks | duplicates | reused (task / both) | accuracy: baseline / task / content / both | input tokens saved: task / content / both |
|---|---|---|---|---|---|
| tickets | 70 | 28 | 27 / 26 | 91.4 / 97.1 / 98.6 / 90.0% | 48 / -8 / 38% |
| docs | 60 | 24 | 24 / 24 | 93.3 / 96.7 / 95.0 / 91.7% | 53 / 16 / 40% |
| citations | 70 | 28 | 28 / 28 | 90.0 / 87.1 / 87.1 / 91.4% | 62 / 15 / 46% |
| hosts | 40 | 16 | 15 / 15 | 100.0 / 100.0 / 100.0 / 100.0% | 53 / -5 / 48% |
| configs | 40 | 16 | 16 / 16 | 97.5 / 97.5 / 97.5 / 97.5% | 48 / 0 / 37% |
| code | 40 | 16 | 16 / 16 | 97.5 / 100.0 / 97.5 / 100.0% | 43 / -3 / 53% |
| revisions | 40 | 16 | 14 / 15 | 90.0 / 87.5 / 97.5 / 90.0% | 8 / -12 / 26% |
| threads | 40 | 16 | 16 / 16 | 100.0 / 100.0 / 100.0 / 100.0% | 48 / 7 / 45% |

Full per-dataset numbers: `results/table.md`. Overhead is all hashing, index building, lookup, diffing
and decoding; the verifier is not included.

![Datasets](results/datasets.png)
![Tradeoff](results/tradeoff.png)

**How much is really reuse?** The 156 reused tasks cost baseline 40.6% of its tokens, and a hit removes
all of them. The rest of the 50.7% comes from tasks that were *not* reused, on which the agent
used 17% fewer tokens than baseline. Task reuse does not touch those runs, so that part is run-to-run
variation. I read the savings from task reuse as about 41% of tokens. For `both`, the
non-reused tasks used 3% fewer tokens than baseline, so it gives the same 41%. Accuracy changed in
both directions on tasks the agent solved again, which I read as noise. No reused answer was wrong; 3 of
the 17 (`task`) and 3 of the 18 (`both`) newly passed tasks were reused ones that baseline failed.
One run per configuration was affordable, so the intervals cover task sampling, not repeated seeds.
Six of the 1,600 runs, all in docs, hit the 40-turn limit and count as failures.

## 3. Questions

**1. When is task reuse beneficial?** When requests recur and identity is checkable from structured
fields. A hit replaces the whole run with a lookup of 0.4 ms on average (1.4 ms at most), with zero requests,
tool calls and tokens. Live, 156 tasks were reused; indexing agent answers once verified
matters, since the history alone gives only 124 (section 2.1). Per-dataset token savings (8% to 62%)
mix reuse with run-to-run variation: on citations the reused tasks were 41% of baseline tokens and the
other tasks happened to use 35% fewer; on revisions they were 33% but the others used 38% more. Reuse does not help new requests, but a
miss costs only the lookup, and total task-reuse overhead was 0.7 s against 1,488 s saved.

**2. Is high similarity sufficient?** No. In docs, H-09657a (change-request) and H-c4e1e0
(change-approved) describe the same change CHG-7137 at estimated similarity 0.91 but differ in status
class; rule 2 rejects them. In tickets, H-3d382d (R-15, unsupported OS) and H-769322 (R-12, wrong
clock) share product, code *and* platform at 0.56; only the story differs. The first contains no
guide cue, so rule 3 falls back to the calibrated threshold 0.66 and rejects the match.

**3. Threshold?** With similarity alone, lower thresholds find more duplicates but admit many more
wrong answers (tickets at 0.3: 32 reused, 12 wrong). At 0.8 tickets has 0 wrong but only 8 reuses,
while docs still has 9 wrong of 18, and 5 wrong at 0.9. No single threshold fits all datasets;
tickets paraphrases (about 0.2-0.35) lie *below* its hard negatives (about 0.5-0.8), so for
tickets no threshold at all separates them.

**4. When is content reuse effective?** On configs a fold saves 56% of file text because sibling
files share exact lines. Logs are near-identical with numbers masked, yet every exact line differs,
so every fold is declined.
Live, it removed 5.3% of tool-output characters and folded in 124 of 400 runs. The clearest case is
revisions: 26 of 40 runs folded and 12% of all tool text was removed (192k characters, about 48k
tokens at 4 characters per token, each time it would have been sent). In code 9 runs folded, and in those
it removed 32% of the text. Versions of one policy and sibling adapters share most lines. Citations is the
opposite: 0.5%, probably because lookups in one large reference database return different records each time. These
removals are exact, but they are small next to the variation in total tokens, so they do not show up there. Reading every file would allow 48-65% on those scenario datasets, but the agent
often uses grep or a targeted script and stops early, so there is less repetition to remove; the saved
characters also matter less when a run is short. The token effect, 6.5% (interval -6.7 to 18.0), is
smaller than run-to-run variation, and the same configuration used *more* tokens than baseline on
tickets, hosts, code and revisions. I would expect it to pay off for agents that read many sibling files.

**5. Which is more valuable?** Task reuse, clearly: about 41-51% fewer tokens, 40% fewer tool calls, 39% less time, 0.7 s of
overhead, and no wrong reuse. Content reuse showed no reliable live saving and costs 13.6 s of
overhead against 79 s saved, which is itself within noise. `both` did not beat task reuse (42% versus 51%): a
reused task has no tool output left to fold, so content reuse only acts on the other
244 tasks, and the gap is within the run-to-run variation described above.

I would prefer task reuse when requests recur, earlier answers are verified, and the fields that decide the
answer can be compared exactly. I would prefer content reuse when requests are new, so task reuse
cannot fire, but a single trajectory reads many sibling files (versions, environments, adapters). With
greps and short scripts, as here, it adds little.

**6. Limitations.** Lexical similarity ignores meaning: paraphrases score low and one flipped word
scores high. Keys and cue parsing rely on the INSTRUCTIONS.md format. Inside one output, only files
under `=== file ===`-style headers are folded; a bare `cat *` is not. A fold assumes the referenced output is still in context, which Spartacus
compaction (600k tokens) could break, although no task here should approach that. For short outputs the overhead
cannot pay back, hence the 300-character minimum. Improvement: embedding retrieval to propose
paraphrases, keeping the same exact validation rules.

## 4. Reproduction

```bash
git clone https://github.com/sahiljoshi515/Spartacus
git clone https://github.com/howardlinn/COMP580_Assignment2
cd COMP580_Assignment2
pip install -r requirements.txt

# Live experiment: needs GEMINI_API_KEY or ~/.config/spartacus/env
python3 run.py --spartacus ../Spartacus --jobs 8 --rpm 200 --out rerun
python3 analyze.py --results results/rerun.jsonl

# No API key needed
python3 analyze.py             # this report's tables and plots, from results/main.jsonl
python3 analyze.py --offline   # sections 2.1 and 2.2 only
python3 checks.py              # MinHash error, fuzz test, held-out streams (30 s)
```

The first block repeats the live experiment from scratch; the last three commands use the committed results
or need no model. `run.py` resumes if interrupted and skips finished tasks. The full run
used 1,600 runs and about 44 USD at list price (14.47 baseline, 7.21 task, 13.56 content, 8.44 both).
Environment: Python 3.14, numpy 2.4, matplotlib 3.11, Spartacus commit `711db62`.
