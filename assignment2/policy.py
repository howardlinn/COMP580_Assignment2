"""Task-level reuse: MinHash proposes a verified record, the policy decides if it is safe.

A verified answer is reused only when all of these hold (otherwise: run the agent):
  1. LSH retrieves the record, with estimated similarity of at least ``FLOOR``.
  2. Its validation key equals the task's: the fields INSTRUCTIONS.md says must match.
  3. Where the key alone is not sufficient (tickets, bugs), the story matches too: the same
     cue phrases of the triage guide, or a similarity above a threshold calibrated on history.
  4. Every record that passes 1-3 carries the same answer.
Only env/ files are read: INSTRUCTIONS.md, history.jsonl and (citations) db.json.
"""

import itertools
import json
import os
import re

from .minhash import LSHIndex, shingles, signature, similarity

BANDS = 64       # 64 bands x 2 rows: a paraphrase at Jaccard 0.2 is still found 93% of the time
FLOOR = 0.10     # below this a match is not a rewording of the same request
MARGIN = 0.10    # about 2 standard errors of a 128-hash estimate near Jaccard 0.5
MIN_STORY = 0.50  # never trust a calibrated story threshold lower than this

NOT_TEXT = {"tid", "hid", "seq", "opened", "reported", "filed", "received", "answer", "verdict",
            "category", "resolution_id", "component", "root_cause"}


def _plain(value):
    """``E-1042`` = ``e1042``: lower-case letters and digits only."""
    return re.sub(r"[^a-z0-9]", "", str(value or "").lower())


def record_text(record):
    """The request as text: everything except ids, dates and verified answers."""
    return " ".join(v if isinstance(v, str) else json.dumps(v)
                    for k, v in record.items() if k not in NOT_TEXT and v is not None)


def record_answer(record):
    """The answer.json a history record stands for."""
    if "resolution_id" in record:
        return {"resolution_id": record["resolution_id"]}
    if "root_cause" in record:
        return {"component": record["component"], "root_cause": record["root_cause"]}
    if "category" in record:
        return {"category": record["category"], "duplicate_of": record["hid"]}
    return record["verdict"] if "verdict" in record else record["answer"]


class TaskReuse:
    """An index of verified tasks plus the rule for when one may answer another."""

    def __init__(self, env_dir, threshold=None, guarded=True):
        """``threshold`` fixes the similarity cut-off and ``guarded=False`` drops rules 2-4;
        both exist for the threshold ablation, the defaults are the method."""
        with open(os.path.join(env_dir, "INSTRUCTIONS.md"), encoding="utf-8") as handle:
            self.guide = handle.read()
        self.venues = _venues(os.path.join(env_dir, "db.json"))
        self.guarded = guarded
        self.index = LSHIndex(BANDS)
        with open(os.path.join(env_dir, "history.jsonl"), encoding="utf-8") as handle:
            for record in map(json.loads, handle):
                self.add(record, record_answer(record))
        self.threshold = self._calibrate() if threshold is None else threshold

    def add(self, record, answer):
        """Index a task whose answer has been verified."""
        self.index.add(signature(shingles(record_text(record))),
                       {"record": record, "key": self.key(record), "answer": answer})

    def lookup(self, task):
        """Return the answer to reuse, or None to run the agent."""
        sig = signature(shingles(record_text(task)))
        if not self.guarded:
            hits = self.index.query(sig, self.threshold)
            return hits[0][1]["answer"] if hits else None
        key = self.key(task)
        safe = [item["answer"] for score, item in self.index.query(sig, FLOOR)
                if key is not None and item["key"] == key
                and self._same_story(task, item["record"], score)]
        return safe[0] if safe and all(answer == safe[0] for answer in safe) else None

    # -- rule 2: the validation key -------------------------------------------------------

    def key(self, record):
        """The normalised fields that must be equal, or None when they cannot be read."""
        if "error_code" in record:
            return tuple(_plain(record[f]) for f in ("product", "error_code", "platform"))
        if "exception" in record:
            frame = record["top_frame"].lower().replace(".py::", ".").replace("/", ".")
            series = re.findall(r"\d+", record["version"])[:2]
            return (_plain(record["exception"].split(".")[-1]), frame, *series)
        if "citation" in record:
            return self._citation_key(record["citation"])
        if "scenario" in record:
            return tuple(_plain(record[f]) for f in ("scenario", "kind", "target"))
        return self._memo_key(record)

    def _citation_key(self, cited):
        doi = re.sub(r"^(https?://(dx\.)?doi\.org/|doi:\s*)", "", (cited.get("doi") or "").lower())
        title = tuple(re.findall(r"[a-z0-9]+", cited["title"].lower()))
        venue = " ".join(cited["venue"].lower().split())
        return (doi.strip(), title, tuple(map(_author, cited["authors"])),
                self.venues.get(venue, venue), str(cited["year"]))

    def _memo_key(self, memo):
        """(identifier, status class); release notes have no status word."""
        found = re.search(r"\b(?:(?:CHG|INC|POL)-\d{3,4}|REL-\d+\.\d+)\b", memo["title"], re.I)
        if not found:
            return None
        identifier = found.group().upper()
        body = " ".join(memo["body"].lower().split())
        classes = {name for name, listed in
                   re.findall(r"- `([\w-]+)`:.*?Status words: (.+?)\.\n", self.guide)
                   for word in listed.split(", ") if _mentions(body, word)}
        if identifier.startswith("REL") and not classes:
            return identifier, "release-notes"
        return (identifier, classes.pop()) if len(classes) == 1 else None

    # -- rule 3: the story behind a ticket or bug -----------------------------------------

    def _same_story(self, task, record, score):
        if not self._cue_blocks():
            return True  # the validation key is sufficient on this dataset
        mine, theirs = self._cues(task), self._cues(record)
        if mine and theirs:
            return mine == theirs
        return score >= self.threshold

    def _cue_blocks(self):
        """[(normalised heading, [cue, ...])] from the guide's ``story mentions`` lists."""
        blocks = re.findall(r"^\*\*(.+?)\n\n((?:- story mentions .+\n)+)", self.guide, re.M)
        return [([_plain(w) for w in re.split(r"[ ,()*]+", heading)],
                 re.findall(r"mentions \*(.+?)\*", lines)) for heading, lines in blocks]

    def _cues(self, record):
        """The cue phrases in the body, among those listed for this record's code/exception."""
        symptom = _plain(record.get("error_code") or record.get("exception", "").split(".")[-1])
        body = " ".join(record["body"].lower().split())
        return {cue for heading, cues in self._cue_blocks() if symptom in heading
                for cue in cues if _mentions(body, cue)}

    def _calibrate(self):
        """The story threshold: clear of every same-key history pair whose answers differ."""
        worst = max((similarity(a[0], b[0]) for a, b in itertools.combinations(self.index.items, 2)
                     if a[1]["key"] == b[1]["key"] and a[1]["answer"] != b[1]["answer"]), default=0)
        return max(MIN_STORY, worst + MARGIN)


def _mentions(body, phrase):
    return re.search(r"\b%s" % re.escape(phrase.lower()), body) is not None


def _author(name):
    """(surname, first initial); 'et al.' stays a marker of its own."""
    parts = [p for p in re.split(r"[\s.]+", name.lower()) if p]
    if "," in name:
        surname, given = (p.strip() for p in name.lower().split(",", 1))
    else:
        surname, given = parts[-1], parts[0]
    return surname, given[:1]


def _venues(path):
    """{full name or abbreviation: canonical abbreviation} from the citation database."""
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as handle:
        listed = json.load(handle)["venues"]
    return {name.lower(): v["abbrev"][0].lower() for v in listed for name in [v["name"], *v["abbrev"]]}
