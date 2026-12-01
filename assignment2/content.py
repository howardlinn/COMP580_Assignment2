"""Content-level reuse: replace a near-duplicate tool output by its exact difference.

MinHash (with numbers masked) only chooses which earlier output to compare against. What the
model sees is an exact line diff, so a changed number, identifier or setting is always shown.
A fold is used only when it decodes back to the original output and saves enough characters.
"""

import difflib
import re
import time

from .minhash import LSHIndex, shingles, signature

BANDS = 32           # 32 bands x 4 rows: the retrieval curve is steepest near Jaccard 0.42
SIMILAR = 0.50       # estimated similarity needed before a diff is attempted
MIN_CHARS = 300      # shorter outputs cannot repay the reference line
MIN_SAVING = 0.25    # share of characters a fold must remove
FOLDED_TOOLS = ("read_file", "bash", "grep")  # tools whose output is file content

_NUMBERED = re.compile(r"\d+\t")
# "=== a/b.txt ===", "--- a/b.txt", "==> a/b.txt <==": how a shell loop labels each file it prints
_FILE_HEADER = re.compile(r"(?:[=\-#*]{2,}>?|[Ff]ile:)\s*(\S*[./]\w\S*)")


class ContentReuse:
    """The outputs shown in full so far in one trajectory, and how to refer back to them."""

    def __init__(self):
        self.index = LSHIndex(BANDS)
        self.seconds = 0.0
        self.folds = 0
        self.chars_in = 0
        self.chars_out = 0

    def wrap(self, tool):
        """Make ``tool`` (a Spartacus Tool) return folded output, with its schema unchanged."""
        run = tool.run

        def folded(**args):
            output = run(**args)
            label = "%s(%s)" % (tool.name, ", ".join(str(v) for v in args.values()))
            return self.fold(label, output)

        if tool.name in FOLDED_TOOLS:
            tool.run = folded
        return tool

    def fold(self, label, output):
        """Return ``output``, or a shorter exact reference to an earlier output."""
        started = time.perf_counter()
        shown = self._fold(label, output) if isinstance(output, str) else output
        self.seconds += time.perf_counter() - started
        if isinstance(output, str):
            self.folds += shown != output
            self.chars_in += len(output)
            self.chars_out += len(shown)
        return shown

    def _fold(self, label, output):
        whole = self._fold_one(label, output)
        if whole is not None:
            return whole
        parts = split_files(output)
        if len(parts) > 1:  # several files in one output: fold each against the ones before it
            return "\n".join(line for header, body in parts for line in (
                [header] if header else []) + [self._show(_header_label(header, label), body)])
        return self._show(label, output)

    def _show(self, label, text):
        """The fold of ``text``, or ``text`` itself, which then becomes a reference."""
        shown = self._fold_one(label, text)
        if shown is None:
            if len(text) >= MIN_CHARS:
                lines = strip_numbers(text)
                self.index.add(_signature(lines), (label, lines))
            return text
        return shown

    def _fold_one(self, label, text):
        """The shortest safe fold of ``text``, or None."""
        if len(text) < MIN_CHARS:
            return None
        lines = strip_numbers(text)
        best = None
        for _, (ref_label, ref) in self.index.query(_signature(lines), SIMILAR)[:3]:
            shown = encode(ref_label, ref, label, lines)
            small = len(shown) <= (1 - MIN_SAVING) * len(text)
            if small and decode(shown, ref) == lines and (best is None or len(shown) < len(best)):
                best = shown
        return best


def _signature(lines):
    return signature(shingles("\n".join(map(_unquote, lines)), mask_numbers=True))


def split_files(output):
    """``[(header line or None, body)]``; joining them with newlines restores ``output``."""
    parts = [(None, [])]
    for line in output.split("\n"):
        if len(line) < 200 and _FILE_HEADER.match(line):
            parts.append((line, []))
        else:
            parts[-1][1].append(line)
    if not parts[0][1]:
        parts.pop(0)
    return [(header, "\n".join(body)) for header, body in parts] if all(
        body for _, body in parts) else [(None, output)]


def _header_label(header, label):
    return _FILE_HEADER.match(header).group(1) if header else label


def strip_numbers(output):
    """Lines without read_file's ``N<TAB>`` prefix, which an insertion would shift."""
    lines = output.split("\n")
    if all(_NUMBERED.match(line) for line in lines):
        return [line.split("\t", 1)[1] for line in lines]
    return lines


def _unquote(line):
    return re.sub(r"^(> ?)+", "", line)


def _quote(line):
    return "> " + line if line else ">"


def encode(ref_label, ref, label, new):
    """Describe ``new`` as ``ref`` plus exact changes. Line numbers are those of ``ref``."""
    if new == ref:
        return "[reuse] %s is identical to %s above." % (label, ref_label)
    out = ["[reuse] %s repeats %s above (%d lines). Every line not listed is unchanged. Changes:"
           % (label, ref_label, len(ref))]
    matcher = difflib.SequenceMatcher(None, [_unquote(x) for x in ref],
                                      [_unquote(x) for x in new], autojunk=False)
    for op, i1, i2, j1, j2 in matcher.get_opcodes():
        old_part, new_part = ref[i1:i2], new[j1:j2]
        span = "%d-%d" % (i1 + 1, i2)
        if old_part == new_part:
            continue
        if op == "delete":
            out += ["@ lines %s are absent here:" % span] + ["-" + x for x in old_part]
        elif op == "insert":
            out += ["@ after line %d, added:" % i1] + ["+" + x for x in new_part]
        elif new_part == [_quote(x) for x in old_part]:
            out += ["@ lines %s appear here quoted with '> '" % span]
        else:
            out += ["@ lines %s read here:" % span] + ["+" + x for x in new_part]
    return "\n".join(out)


def decode(shown, ref):
    """Invert ``encode``; ``fold`` uses it to prove that a fold lost nothing."""
    rows = shown.split("\n")[1:]
    out, cursor = [], 0
    for row in rows:
        if row.startswith("@ after line "):
            stop = int(row.split()[3].rstrip(","))
            out += ref[cursor:stop]
            cursor = stop
        elif row.startswith("@ lines "):
            first, last = map(int, row.split()[2].split("-"))
            out += ref[cursor:first - 1]
            if row.endswith("quoted with '> '"):
                out += [_quote(x) for x in ref[first - 1:last]]
            cursor = last
        elif row.startswith("+"):
            out.append(row[1:])
    return out + ref[cursor:]
