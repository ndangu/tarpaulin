"""In-memory Datastore test double for API regression tests.

- Client key, get, put, delete; ids assigned from 1000 on first put.
- Queries: equality filters (a list property matches if any element
  equals the value, as in Datastore), one sort key, limit and offset.
"""

import itertools


class Key:
    def __init__(self, kind, id=None):
        self.kind = kind
        self.id = id

    def __eq__(self, other):
        return isinstance(other, Key) and (self.kind, self.id) == (
            other.kind,
            other.id,
        )

    def __hash__(self):
        return hash((self.kind, self.id))


class Entity(dict):
    def __init__(self, key=None):
        super().__init__()
        self.key = key


class _Filter:
    def __init__(self, prop, op, value):
        self.prop, self.op, self.value = prop, op, value


def PropertyFilter(prop, op, value):  # noqa: N802 (mirrors google.cloud)
    return _Filter(prop, op, value)


def _matches(stored, value):
    # Datastore semantics: equality on a list property matches if ANY element
    # equals it
    return value in stored if isinstance(stored, list) else stored == value


class _Query:
    def __init__(self, store, kind):
        self.store, self.kind, self.filters, self.order = store, kind, [], None

    def add_filter(self, filter=None):
        self.filters.append(filter)

    def __setattr__(self, k, v):  # supports `q.order = ["subject"]`
        super().__setattr__(k, v)

    def fetch(self, limit=None, offset=0):
        rows = [
            e
            for e in self.store.data.get(self.kind, {}).values()
            if all(_matches(e.get(f.prop), f.value) for f in self.filters)
        ]
        if self.order:
            rows.sort(key=lambda e: e.get(self.order[0]))
        rows = rows[offset:]
        return rows[:limit] if limit is not None else rows


class FakeClient:
    def __init__(self):
        self.data = {}
        self._ids = itertools.count(1000)

    def key(self, kind, id=None):
        return Key(kind, id)

    def get(self, key):
        return self.data.get(key.kind, {}).get(key.id)

    def put(self, entity):
        if entity.key.id is None:
            entity.key = Key(entity.key.kind, next(self._ids))
        self.data.setdefault(entity.key.kind, {})[entity.key.id] = entity

    def delete(self, key):
        self.data.get(key.kind, {}).pop(key.id, None)

    def query(self, kind):
        return _Query(self, kind)
