"""Comprehensive unit and property tests for MVCC types and SkipListMemTable."""

from __future__ import annotations

import random

import pytest

from stratumdb.memtable import SkipListMemTable
from stratumdb.types import MAX_SEQ, InternalKey, MemTableEntry, OpType


def test_internal_key_ordering_and_tombstones() -> None:
    k_a_new_put = InternalKey(b"a", 10, OpType.PUT)
    k_a_new_del = InternalKey(b"a", 10, OpType.DELETE)
    k_a_old_put = InternalKey(b"a", 5, OpType.PUT)
    k_b_high_put = InternalKey(b"b", 100, OpType.PUT)

    assert not k_a_new_put.is_tombstone
    assert k_a_new_del.is_tombstone

    # Ordering: (user_key asc, -seq asc [newer first], op_type asc [DELETE=0 < PUT=1])
    ordered = sorted([k_b_high_put, k_a_old_put, k_a_new_put, k_a_new_del])
    assert ordered == [k_a_new_del, k_a_new_put, k_a_old_put, k_b_high_put]

    assert k_a_new_del < k_a_new_put <= k_a_new_put
    assert k_b_high_put > k_a_old_put >= k_a_old_put
    assert InternalKey.lookup_bound(b"a", 10) <= k_a_new_del
    assert InternalKey.lookup_bound(b"a", 10) < k_a_new_put

    with pytest.raises(TypeError):
        _ = k_a_new_put < "not-an-internal-key"  # type: ignore[operator]


def test_types_validation_and_edge_cases() -> None:
    # Boundary sequence numbers and binary keys
    k_zero = InternalKey(b"\x00\xff", 0, OpType.PUT)
    k_max = InternalKey(b"", MAX_SEQ, OpType.DELETE)
    assert k_zero.seq == 0
    assert k_max.seq == MAX_SEQ
    assert len({k_zero, InternalKey(b"\x00\xff", 0, OpType.PUT)}) == 1

    with pytest.raises(TypeError):
        InternalKey("str-key", 1)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        InternalKey(b"k", True)
    with pytest.raises(ValueError):
        InternalKey(b"k", -1)
    with pytest.raises(ValueError):
        InternalKey(b"k", MAX_SEQ + 1)
    with pytest.raises(TypeError):
        InternalKey(b"k", 1, op_type=1)  # type: ignore[arg-type]

    with pytest.raises(TypeError):
        MemTableEntry("bad-key", b"val")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        MemTableEntry(k_zero, "str-val")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        MemTableEntry(InternalKey(b"k", 1, OpType.DELETE), b"non-empty")


def test_memtable_constructor_validation() -> None:
    with pytest.raises(TypeError):
        SkipListMemTable(max_level=True)
    with pytest.raises(ValueError):
        SkipListMemTable(max_level=0)
    with pytest.raises(TypeError):
        SkipListMemTable(p=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        SkipListMemTable(p=0.0)
    with pytest.raises(ValueError):
        SkipListMemTable(p=1.0)
    with pytest.raises(ValueError):
        SkipListMemTable(p=float("nan"))


def test_empty_memtable_behavior() -> None:
    mem = SkipListMemTable(seed=1)
    assert len(mem) == 0
    assert mem.is_empty
    assert mem.height == 1
    assert mem.approx_size_bytes == 0
    assert mem.min_seq is None
    assert mem.max_seq is None
    assert mem.get(b"missing") is None
    assert mem.get(b"missing", read_seq=0) is None
    assert mem.get_entry(b"missing") is None
    assert b"missing" not in mem
    assert "missing" not in mem
    assert list(mem.scan()) == []
    assert list(mem.iter_entries()) == []


def test_put_delete_empty_key_and_empty_value() -> None:
    mem = SkipListMemTable(seed=7)
    s1 = mem.put(b"", b"root")
    s2 = mem.put(b"empty-val", b"")
    assert (s1, s2) == (1, 2)
    assert mem.get(b"") == b"root"
    assert mem.get(b"empty-val") == b""
    assert b"empty-val" in mem

    s3 = mem.delete(b"empty-val")
    assert s3 == 3
    assert mem.get(b"empty-val", read_seq=2) == b""
    assert mem.get(b"empty-val", read_seq=3) is None
    assert b"empty-val" not in mem

    tombstone = mem.get_entry(b"empty-val", read_seq=3)
    assert tombstone is not None
    assert tombstone.is_tombstone
    assert tombstone.seq == 3
    assert tombstone.value == b""


def test_mvcc_point_get_versions_and_resurrection() -> None:
    mem = SkipListMemTable(seed=42)
    mem.put(b"alpha", b"v2", seq=2)
    mem.put(b"alpha", b"v5", seq=5)
    mem.delete(b"alpha", seq=8)
    mem.put(b"alpha", b"v12", seq=12)
    mem.delete(b"ghost", seq=4)

    assert mem.get(b"alpha", read_seq=0) is None
    assert mem.get(b"alpha", read_seq=1) is None
    assert mem.get(b"alpha", read_seq=2) == b"v2"
    assert mem.get(b"alpha", read_seq=4) == b"v2"
    assert mem.get(b"alpha", read_seq=5) == b"v5"
    assert mem.get(b"alpha", read_seq=7) == b"v5"
    assert mem.get(b"alpha", read_seq=8) is None
    assert mem.get(b"alpha", read_seq=11) is None
    assert mem.get(b"alpha", read_seq=12) == b"v12"
    assert mem.get(b"alpha") == b"v12"

    # Deleting a non-existent key records a tombstone without exposing a value.
    assert mem.get(b"ghost", read_seq=10) is None
    ghost_entry = mem.get_entry(b"ghost", read_seq=10)
    assert ghost_entry is not None
    assert ghost_entry.is_tombstone
    assert mem.min_seq == 2
    assert mem.max_seq == 12


def test_duplicate_internal_key_rejected_without_state_corruption() -> None:
    mem = SkipListMemTable(seed=3)
    mem.put(b"k", b"v1", seq=5)
    prev_size = mem.approx_size_bytes

    with pytest.raises(ValueError, match="Duplicate internal key"):
        mem.put(b"k", b"v2", seq=5)

    assert len(mem) == 1
    assert mem.approx_size_bytes == prev_size
    assert mem.get(b"k") == b"v1"

    # Same user_key and seq with DELETE is a distinct InternalKey (DELETE < PUT).
    mem.delete(b"k", seq=5)
    assert len(mem) == 2
    assert mem.get(b"k", read_seq=5) is None

    with pytest.raises(TypeError):
        mem.insert("not-an-entry")  # type: ignore[arg-type]


def test_bounded_scan_mvcc_and_tombstone_suppression() -> None:
    mem = SkipListMemTable(seed=99)
    mem.put(b"a", b"a1", seq=1)
    mem.put(b"a", b"a10", seq=10)
    mem.put(b"b", b"b2", seq=2)
    mem.delete(b"b", seq=6)
    mem.put(b"c", b"c9", seq=9)  # invisible at read_seq=6
    mem.put(b"d", b"d4", seq=4)
    mem.put(b"e", b"e5", seq=5)

    # Latest view: b is deleted; [b"a", b"e") excludes b"e"
    assert list(mem.scan(b"a", b"e")) == [
        (b"a", b"a10"),
        (b"c", b"c9"),
        (b"d", b"d4"),
    ]
    assert list(mem.scan(b"a", b"e", inclusive_end=True)) == [
        (b"a", b"a10"),
        (b"c", b"c9"),
        (b"d", b"d4"),
        (b"e", b"e5"),
    ]

    # Snapshot at seq=6: a->a10(10>6)->a1, b deleted at 6 (no b2 resurrection!),
    # c only has seq=9>6 (skipped without blocking d), d->d4.
    assert list(mem.scan(b"a", b"e", read_seq=6)) == [
        (b"a", b"a1"),
        (b"d", b"d4"),
    ]

    # Snapshot at seq=3: b is still alive!
    assert list(mem.scan(b"a", b"e", read_seq=3)) == [
        (b"a", b"a1"),
        (b"b", b"b2"),
    ]

    # Unbounded bounds and empty/inverted ranges
    assert list(mem.scan(start_key=b"d", read_seq=5)) == [(b"d", b"d4"), (b"e", b"e5")]
    assert list(mem.scan(end_key=b"b", read_seq=5)) == [(b"a", b"a1")]
    assert list(mem.scan(b"d", b"d")) == []
    assert list(mem.scan(b"e", b"a")) == []
    assert list(mem.scan(b"d", b"d", inclusive_end=True)) == [(b"d", b"d4")]

    # Raw internal entries preserve full MVCC history in sorted InternalKey order
    raw_keys = [e.key for e in mem.iter_entries(b"a", b"c")]
    assert raw_keys == [
        InternalKey(b"a", 10, OpType.PUT),
        InternalKey(b"a", 1, OpType.PUT),
        InternalKey(b"b", 6, OpType.DELETE),
        InternalKey(b"b", 2, OpType.PUT),
    ]


def test_scan_validates_arguments_eagerly() -> None:
    mem = SkipListMemTable()
    with pytest.raises(TypeError):
        mem.scan(start_key="a")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        mem.scan(end_key=123)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        mem.scan(read_seq=-1)
    with pytest.raises(TypeError):
        mem.iter_entries(start_key="bad")  # type: ignore[arg-type]


def test_binary_keys_and_skiplist_multi_level_structure() -> None:
    mem = SkipListMemTable(max_level=12, p=0.5, seed=2026)
    keys = [bytes([i // 256, i % 256, 0, 255]) for i in range(400)]
    rng = random.Random(123)
    rng.shuffle(keys)

    for seq, key in enumerate(keys, start=1):
        mem.put(key, f"val-{seq}".encode(), seq=seq)

    assert len(mem) == 400
    assert mem.height > 1
    assert mem.height <= mem.max_level

    entries = list(mem)
    assert [e.user_key for e in entries] == sorted(keys)


def test_randomized_mvcc_equivalence_against_reference_oracle() -> None:
    rng = random.Random(314159)
    mem = SkipListMemTable(max_level=10, p=0.25, seed=271828)
    key_space = [f"k{i:02d}".encode() for i in range(25)]
    history: dict[bytes, list[tuple[int, OpType, bytes]]] = {k: [] for k in key_space}

    def oracle_get(key: bytes, read_seq: int) -> bytes | None:
        for seq, op, val in reversed(history[key]):
            if seq <= read_seq:
                return None if op is OpType.DELETE else val
        return None

    def oracle_scan(
        start: bytes | None,
        end: bytes | None,
        read_seq: int,
        inclusive_end: bool,
    ) -> list[tuple[bytes, bytes]]:
        out: list[tuple[bytes, bytes]] = []
        for k in sorted(key_space):
            if start is not None and k < start:
                continue
            if end is not None and (k > end if inclusive_end else k >= end):
                continue
            val = oracle_get(k, read_seq)
            if val is not None:
                out.append((k, val))
        return out

    max_seq = 0
    for seq in range(1, 350):
        max_seq = seq
        key = rng.choice(key_space)
        if rng.random() < 0.72:
            val = f"v-{seq}-{rng.randint(0, 99)}".encode()
            mem.put(key, val, seq=seq)
            history[key].append((seq, OpType.PUT, val))
        else:
            mem.delete(key, seq=seq)
            history[key].append((seq, OpType.DELETE, b""))

        if seq % 15 == 0:
            read_seq = rng.randint(0, max_seq + 2)
            for probe in key_space:
                assert mem.get(probe, read_seq=read_seq) == oracle_get(probe, read_seq)

            b1, b2 = rng.choice(key_space), rng.choice(key_space)
            start = None if rng.random() < 0.2 else b1
            end = None if rng.random() < 0.2 else b2
            inclusive = rng.random() < 0.5
            assert list(
                mem.scan(start, end, read_seq=read_seq, inclusive_end=inclusive)
            ) == oracle_scan(start, end, read_seq, inclusive)
