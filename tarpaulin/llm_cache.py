"""Bounded in-memory LRU cache for validated model responses.

- cache_key: SHA-256 of step, model, prompt version, full system prompt,
  [owner] and exact input -> a new model or an edited prompt never
  reuses an old answer.
- Store only output that passed validation or grounding -> a bad answer
  is never repeated; the next request gets a fresh try.
- Shared exactly as widely as the input: public input (question, goals,
  catalog) -> shared; someone's data (rows, a plan) -> owner in the key.
- Values deep-copied in and out -> editing a returned value cannot change
  what the next caller gets.
- LRUCache: OrderedDict plus a lock, 256 entries by default, hit and
  miss counts.
- One process only: each server instance has its own; a restart clears
  it.
"""

from __future__ import annotations

import copy
import hashlib
import json
import threading
from collections import OrderedDict


def cache_key(*parts) -> str:
    """Hash the parts of a cache key into one fixed-length string.

    Args:
        *parts: JSON-able values; order matters.

    Returns:
        a 64-character hex SHA-256 digest.
    """
    blob = json.dumps(
        parts, sort_keys=True, separators=(",", ":"), default=str
    )
    return hashlib.sha256(blob.encode()).hexdigest()


def model_name(llm) -> str:
    """Return the model's name for a cache key.

    Test fakes have no `model` attribute, so their class name is used.
    """
    return getattr(llm, "model", None) or type(llm).__name__


class LRUCache:
    """A bounded, thread-safe cache that drops the least recently used entry.

    Attributes:
        size: the most entries kept.
        hits: lookups that found an entry.
        misses: lookups that did not.
    """

    def __init__(self, size: int = 256):
        """Make an empty cache that keeps up to `size` entries."""
        self.size = size
        self.hits = 0
        self.misses = 0
        self._entries = OrderedDict()
        self._lock = threading.Lock()

    def __len__(self) -> int:
        """Return how many entries are stored."""
        return len(self._entries)

    def get(self, key: str):
        """Return a copy of the cached value for a key, or None."""
        with self._lock:
            if key not in self._entries:
                self.misses += 1
                return None
            self._entries.move_to_end(key)
            self.hits += 1
            return copy.deepcopy(self._entries[key])

    def put(self, key: str, value) -> None:
        """Store a copy of a value, evicting the oldest entry when full."""
        with self._lock:
            self._entries[key] = copy.deepcopy(value)
            self._entries.move_to_end(key)
            while len(self._entries) > self.size:
                self._entries.popitem(last=False)

    def stats(self) -> dict:
        """Return the hit and miss counts, the hit rate and the size."""
        lookups = self.hits + self.misses
        return {
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hits / lookups, 3) if lookups else None,
            "entries": len(self._entries),
        }
