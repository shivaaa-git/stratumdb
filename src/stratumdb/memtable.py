"""Probabilistic SkipList MemTable with MVCC point lookups and bounded scans."""

from __future__ import annotations

import math
import random
from collections.abc import Iterator

from stratumdb.types import (
    MAX_SEQ,
    InternalKey,
    MemTableEntry,
    OpType,
    validate_bytes,
    validate_seq,
)


class _SkipNode:
    """Single node in the probabilistic SkipList."""

    __slots__ = ("entry", "forward")

    def __init__(self, entry: MemTableEntry | None, level: int) -> None:
        self.entry = entry
        self.forward: list[_SkipNode | None] = [None] * level


def _validate_optional_bytes(value: object, field_name: str) -> bytes | None:
    if value is None:
        return None
    return validate_bytes(value, field_name)


def _resolve_read_seq(read_seq: int | None) -> int:
    if read_seq is None:
        return MAX_SEQ
    return validate_seq(read_seq, "read_seq")


def _normalize_scan_bounds(
    start_key: object,
    end_key: object,
    inclusive_end: bool,
) -> tuple[bytes | None, bytes | None, bool]:
    start = _validate_optional_bytes(start_key, "start_key")
    end = _validate_optional_bytes(end_key, "end_key")
    empty_range = (
        start is not None
        and end is not None
        and (start > end or (not inclusive_end and start == end))
    )
    return start, end, empty_range


def _past_end_key(user_key: bytes, end_key: bytes | None, inclusive_end: bool) -> bool:
    if end_key is None:
        return False
    return user_key > end_key if inclusive_end else user_key >= end_key


class SkipListMemTable:
    """In-memory ordered MVCC write buffer backed by a probabilistic SkipList.

    Entries are ordered by ``InternalKey`` ``(user_key, -seq, op_type)``, enabling
    O(log N) MVCC point lookups at any ``read_seq`` and ordered range scans.
    """

    def __init__(
        self,
        *,
        max_level: int = 16,
        p: float = 0.25,
        seed: int | None = None,
    ) -> None:
        if isinstance(max_level, bool) or not isinstance(max_level, int):
            raise TypeError(f"max_level must be an int, got {type(max_level).__name__}")
        if max_level < 1:
            raise ValueError(f"max_level must be >= 1, got {max_level}")
        if isinstance(p, bool) or not isinstance(p, (int, float)):
            raise TypeError(f"p must be a float, got {type(p).__name__}")
        p_float = float(p)
        if not math.isfinite(p_float) or p_float <= 0.0 or p_float >= 1.0:
            raise ValueError(f"p must be strictly between 0 and 1, got {p}")

        self._max_level = max_level
        self._p = p_float
        self._rng = random.Random(seed)
        self._head = _SkipNode(entry=None, level=max_level)
        self._level = 1
        self._count = 0
        self._approx_size_bytes = 0
        self._min_seq: int | None = None
        self._max_seq: int | None = None
        self._next_auto_seq = 1

    @property
    def max_level(self) -> int:
        """Maximum tower height configured for the SkipList."""
        return self._max_level

    @property
    def height(self) -> int:
        """Current highest active level in the SkipList."""
        return self._level

    @property
    def is_empty(self) -> bool:
        """Return ``True`` when no entries are stored."""
        return self._count == 0

    @property
    def approx_size_bytes(self) -> int:
        """Approximate memory footprint in bytes for flush-threshold accounting."""
        return self._approx_size_bytes

    @property
    def min_seq(self) -> int | None:
        """Smallest sequence number stored in this MemTable, if any."""
        return self._min_seq

    @property
    def max_seq(self) -> int | None:
        """Largest sequence number stored in this MemTable, if any."""
        return self._max_seq

    def __len__(self) -> int:
        return self._count

    def _random_level(self) -> int:
        level = 1
        while level < self._max_level and self._rng.random() < self._p:
            level += 1
        return level

    def _resolve_write_seq(self, seq: int | None) -> int:
        if seq is not None:
            return validate_seq(seq, "seq")
        if self._next_auto_seq > MAX_SEQ:
            raise ValueError("Auto-incremented sequence number exceeded MAX_SEQ")
        return self._next_auto_seq

    def _traverse(
        self, target: InternalKey, update: list[_SkipNode] | None = None
    ) -> _SkipNode | None:
        curr = self._head
        for lvl in range(self._level - 1, -1, -1):
            while (nxt := curr.forward[lvl]) is not None:
                assert nxt.entry is not None
                if nxt.entry.key < target:
                    curr = nxt
                else:
                    break
            if update is not None:
                update[lvl] = curr
        return curr.forward[0]

    def insert(self, entry: MemTableEntry) -> None:
        """Insert a validated ``MemTableEntry`` into the SkipList.

        Raises ``ValueError`` if an entry with the exact same ``InternalKey``
        already exists.
        """
        if not isinstance(entry, MemTableEntry):
            raise TypeError(
                f"entry must be a MemTableEntry instance, got {type(entry).__name__}"
            )

        update: list[_SkipNode] = [self._head] * self._max_level
        candidate = self._traverse(entry.key, update=update)
        if candidate is not None:
            assert candidate.entry is not None
            if candidate.entry.key == entry.key:
                raise ValueError(f"Duplicate internal key in memtable: {entry.key!r}")

        node_level = self._random_level()
        if node_level > self._level:
            for lvl in range(self._level, node_level):
                update[lvl] = self._head
            self._level = node_level

        new_node = _SkipNode(entry=entry, level=node_level)
        for lvl in range(node_level):
            new_node.forward[lvl] = update[lvl].forward[lvl]
            update[lvl].forward[lvl] = new_node

        self._count += 1
        self._approx_size_bytes += entry.encoded_size + node_level * 8
        self._min_seq = entry.seq if self._min_seq is None else min(self._min_seq, entry.seq)
        self._max_seq = entry.seq if self._max_seq is None else max(self._max_seq, entry.seq)
        self._next_auto_seq = max(self._next_auto_seq, entry.seq + 1)

    def put(self, user_key: bytes, value: bytes, seq: int | None = None) -> int:
        """Insert a ``PUT`` entry for ``user_key`` and return the sequence number used."""
        key_bytes = validate_bytes(user_key, "user_key")
        val_bytes = validate_bytes(value, "value")
        write_seq = self._resolve_write_seq(seq)
        entry = MemTableEntry(
            key=InternalKey(user_key=key_bytes, seq=write_seq, op_type=OpType.PUT),
            value=val_bytes,
        )
        self.insert(entry)
        return write_seq

    def delete(self, user_key: bytes, seq: int | None = None) -> int:
        """Insert a ``DELETE`` tombstone for ``user_key`` and return the sequence number used."""
        key_bytes = validate_bytes(user_key, "user_key")
        write_seq = self._resolve_write_seq(seq)
        entry = MemTableEntry(
            key=InternalKey(user_key=key_bytes, seq=write_seq, op_type=OpType.DELETE),
            value=b"",
        )
        self.insert(entry)
        return write_seq

    def get_entry(
        self, user_key: bytes, read_seq: int | None = None
    ) -> MemTableEntry | None:
        """Return the newest ``MemTableEntry`` (including tombstones) at ``seq <= read_seq``."""
        key_bytes = validate_bytes(user_key, "user_key")
        effective_seq = _resolve_read_seq(read_seq)
        node = self._traverse(InternalKey.lookup_bound(key_bytes, effective_seq))
        if node is None:
            return None
        assert node.entry is not None
        if node.entry.user_key != key_bytes:
            return None
        return node.entry

    def get(self, user_key: bytes, read_seq: int | None = None) -> bytes | None:
        """Return the value visible at ``read_seq``, or ``None`` if missing or deleted."""
        entry = self.get_entry(user_key, read_seq=read_seq)
        if entry is None or entry.is_tombstone:
            return None
        return entry.value

    def __contains__(self, user_key: object) -> bool:
        if not isinstance(user_key, bytes):
            return False
        return self.get(user_key) is not None

    def iter_entries(
        self,
        start_key: bytes | None = None,
        end_key: bytes | None = None,
        *,
        inclusive_end: bool = False,
    ) -> Iterator[MemTableEntry]:
        """Yield raw internal entries in ``InternalKey`` order within ``[start_key, end_key)``."""
        start, end, empty_range = _normalize_scan_bounds(start_key, end_key, inclusive_end)

        def _iterate() -> Iterator[MemTableEntry]:
            if empty_range:
                return
            node = (
                self._traverse(InternalKey.lookup_bound(start, MAX_SEQ))
                if start is not None
                else self._head.forward[0]
            )
            while node is not None:
                entry = node.entry
                assert entry is not None
                if _past_end_key(entry.user_key, end, inclusive_end):
                    break
                yield entry
                node = node.forward[0]

        return _iterate()

    def __iter__(self) -> Iterator[MemTableEntry]:
        return self.iter_entries()

    def scan(
        self,
        start_key: bytes | None = None,
        end_key: bytes | None = None,
        read_seq: int | None = None,
        *,
        inclusive_end: bool = False,
    ) -> Iterator[tuple[bytes, bytes]]:
        """Yield deduplicated live ``(user_key, value)`` pairs visible at ``read_seq``.

        Bounds default to half-open ``[start_key, end_key)``. Tombstones suppress
        older versions of the same key so deleted keys are not yielded.
        """
        start, end, empty_range = _normalize_scan_bounds(start_key, end_key, inclusive_end)
        effective_seq = _resolve_read_seq(read_seq)

        def _iterate() -> Iterator[tuple[bytes, bytes]]:
            if empty_range:
                return
            node = (
                self._traverse(InternalKey.lookup_bound(start, effective_seq))
                if start is not None
                else self._head.forward[0]
            )
            last_resolved_key: bytes | None = None
            while node is not None:
                entry = node.entry
                assert entry is not None
                if _past_end_key(entry.user_key, end, inclusive_end):
                    break
                if entry.user_key != last_resolved_key and entry.seq <= effective_seq:
                    last_resolved_key = entry.user_key
                    if not entry.is_tombstone:
                        yield (entry.user_key, entry.value)
                node = node.forward[0]

        return _iterate()
