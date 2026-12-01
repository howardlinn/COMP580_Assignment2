"""MinHash signatures and an LSH index, implemented from scratch on numpy."""

import hashlib
import re

import numpy as np

NUM_HASHES = 128
SHINGLE_WORDS = 3
SEED = 580
_PRIME = (1 << 31) - 1  # a * x + b stays below 2**62, so uint64 never overflows

_rng = np.random.default_rng(SEED)
_A = _rng.integers(1, _PRIME, size=(NUM_HASHES, 1), dtype=np.uint64)
_B = _rng.integers(0, _PRIME, size=(NUM_HASHES, 1), dtype=np.uint64)


def words(text):
    """Lower-cased alphanumeric words; punctuation, wrapping and case carry no meaning."""
    return re.findall(r"[a-z0-9]+", text.lower())


def shingles(text, mask_numbers=False):
    """The set of three-word shingles of ``text`` (one short shingle if it has fewer words).

    ``mask_numbers`` collapses every digit run to 0, for asking "same text up to numbers?".
    """
    tokens = words(re.sub(r"\d+", "0", text) if mask_numbers else text)
    last = max(len(tokens) - SHINGLE_WORDS + 1, 1)
    return {" ".join(tokens[i:i + SHINGLE_WORDS]) for i in range(last)} if tokens else set()


def signature(items):
    """The 128-component MinHash signature: the minimum of h_i(x) = (a_i x + b_i) mod p."""
    if not items:
        return np.full(NUM_HASHES, _PRIME, dtype=np.uint64)
    # A keyed digest, not hash(): Python's string hash changes from run to run.
    xs = np.array([int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "big")
                   % _PRIME for s in sorted(items)], dtype=np.uint64)
    return ((_A * xs + _B) % _PRIME).min(axis=1)


def similarity(sig_a, sig_b):
    """Estimated Jaccard similarity: the fraction of matching components."""
    return float(np.mean(sig_a == sig_b))


class LSHIndex:
    """Banded LSH: items sharing every row of at least one band become candidates.

    A pair with similarity s is retrieved with probability 1 - (1 - s**rows)**bands.
    """

    def __init__(self, bands):
        if NUM_HASHES % bands:
            raise ValueError("bands must divide %d" % NUM_HASHES)
        self.bands = bands
        self.items = []       # (signature, payload)
        self._buckets = {}    # (band number, band bytes) -> item positions

    def _keys(self, sig):
        return [(n, band.tobytes()) for n, band in enumerate(np.split(sig, self.bands))]

    def add(self, sig, payload):
        for key in self._keys(sig):
            self._buckets.setdefault(key, []).append(len(self.items))
        self.items.append((sig, payload))

    def query(self, sig, threshold=0.0):
        """``[(estimated similarity, payload)]`` for candidates, best first (ties: oldest first)."""
        found = sorted({i for key in self._keys(sig) for i in self._buckets.get(key, ())})
        scored = [(similarity(sig, self.items[i][0]), self.items[i][1]) for i in found]
        return sorted((hit for hit in scored if hit[0] >= threshold), key=lambda hit: -hit[0])
