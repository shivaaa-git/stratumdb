"""Comprehensive end-to-end and edge-case tests for DBEngine and DBIterator."""

from __future__ import annotations

import random
from pathlib import Path

import pytest

from stratumdb import (
    MAX_SEQ,
    DBEngine,
    DBIterator,
    FsyncMode,
    InternalKey,
    MemTableEntry,
    OpType,
    SSTableWriter,
    WriteBatch,
)


def _entry(key: bytes, val: bytes, seq: int, op: OpType = OpType.PUT) -> MemTableEntry:
    return MemTableEntry(key=InternalKey(user_key=key, seq=seq, op_type=op), value=val)


def test_engine_constructor_validation_and_empty_db(tmp_path: Path) -> None:
    with pytest.raises(TypeError):
        DBEngine(tmp_path / "bad1", memtable_size_bytes=True)
    with pytest.raises(ValueError):
        DBEngine(tmp_path / "bad2", memtable_size_bytes=0)
    with pytest.raises(TypeError):
        DBEngine(tmp_path / "bad3", bits_per_key=True)
    with pytest.raises(ValueError):
        DBEngine(tmp_path / "bad4", bits_per_key=-1)
    with pytest.raises(TypeError):
        DBEngine(tmp_path / "bad5", auto_flush="yes")  # type: ignore[arg-type]

    missing_dir = tmp_path / "does-not-exist"
    with pytest.raises(FileNotFoundError):
        DBEngine(missing_dir, create_if_missing=False)

    not_a_dir = tmp_path / "regular-file"
    not_a_dir.write_bytes(b"hello")
    with pytest.raises(NotADirectoryError):
        DBEngine(not_a_dir)

    db_dir = tmp_path / "empty-db"
    db = DBEngine.open(db_dir, fsync_mode=FsyncMode.NONE)
    assert db.db_dir == db_dir
    assert db.wal_dir == db_dir / "wal"
    assert db.sst_dir == db_dir / "sst"
    assert not db.is_closed
    assert db.last_seq == 0
    assert db.next_seq == 1
    assert db.active_memtable_count == 0
    assert db.active_memtable_bytes == 0
    assert db.immutable_memtable_count == 0
    assert db.sstable_count() == 0
    assert db.sstable_count(0) == 0
    assert db.sstable_count(1) == 0
    assert db.sstables() == ()
    assert db.get(b"missing") is None
    assert db.get_entry(b"missing") is None
    assert b"missing" not in db
    assert "missing" not in db
    assert list(db.scan()) == []
    assert list(db.iter_entries()) == []
    assert db.flush() is None

    db.close()
    assert db.is_closed
    db.close()  # Idempotent close

    with pytest.raises(ValueError, match="closed"):
        db.put(b"k", b"v")
    with pytest.raises(ValueError, match="closed"):
        db.delete(b"k")
    with pytest.raises(ValueError, match="closed"):
        db.get(b"k")
    with pytest.raises(ValueError, match="closed"):
        db.scan()
    with pytest.raises(ValueError, match="closed"):
        db.flush()


def test_basic_put_delete_overwrite_and_binary_keys(tmp_path: Path) -> None:
    with DBEngine(tmp_path / "db", fsync_mode=FsyncMode.NONE) as db:
        s1 = db.put(b"", b"empty-key-val")
        s2 = db.put(b"\x00\xff", b"")
        s3 = db.put(b"alpha", b"v1")
        s4 = db.put(b"alpha", b"v2")
        s5 = db.delete(b"alpha")
        s6 = db.put(b"alpha", b"v3")

        assert (s1, s2, s3, s4, s5, s6) == (1, 2, 3, 4, 5, 6)
        assert db.last_seq == 6
        assert db.next_seq == 7

        assert db.get(b"") == b"empty-key-val"
        assert db.get(b"\x00\xff") == b""
        assert b"\x00\xff" in db
        assert db.get(b"alpha") == b"v3"

        assert db.get(b"alpha", read_seq=0) is None
        assert db.get(b"alpha", read_seq=3) == b"v1"
        assert db.get(b"alpha", read_seq=4) == b"v2"
        assert db.get(b"alpha", read_seq=5) is None
        tombstone = db.get_entry(b"alpha", read_seq=5)
        assert tombstone is not None and tombstone.is_tombstone
        assert db.get(b"alpha", read_seq=6) == b"v3"
        assert db.get(b"alpha", read_seq=MAX_SEQ) == b"v3"

        with pytest.raises(TypeError):
            db.put("str-key", b"v")  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            db.put(b"k", "str-val")  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            db.delete("str-key")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            db.get(b"alpha", read_seq=-1)


def test_write_batch_atomicity_and_validation(tmp_path: Path) -> None:
    with DBEngine(tmp_path / "db", fsync_mode=FsyncMode.BATCH) as db:
        assert db.write_batch([]) == 0
        assert db.last_seq == 0

        batch = WriteBatch().put(b"k1", b"v1").put(b"k1", b"v2").put(b"k2", b"v2").delete(b"k1")
        assert len(batch) == 4
        seq_after = db.write_batch(batch)
        assert seq_after == 4
        assert db.get(b"k1") is None
        assert db.get(b"k1", read_seq=2) == b"v2"
        assert db.get(b"k2") == b"v2"

        seq_next = db.write_batch([(b"k1", b"resurrected"), (b"k2", None), (b"k3", b"v3")])
        assert seq_next == 7
        assert list(db.scan()) == [(b"k1", b"resurrected"), (b"k3", b"v3")]

        with pytest.raises(TypeError):
            db.write_batch([(b"k4", b"bad-tx"), ("not-bytes", b"oops")])  # type: ignore[list-item]
        assert db.last_seq == 7
        assert db.get(b"k4") is None


def test_auto_flush_and_wal_segment_cleanup_across_multiple_flushes(tmp_path: Path) -> None:
    db = DBEngine(
        tmp_path / "db",
        memtable_size_bytes=220,
        fsync_mode=FsyncMode.NONE,
    )
    for i in range(40):
        db.put(f"key:{i:03d}".encode(), f"val:{i:03d}-payload".encode())

    # Overwrite and delete across flush boundaries
    for i in range(0, 20, 2):
        db.put(f"key:{i:03d}".encode(), f"updated:{i:03d}".encode())
    for i in range(1, 20, 2):
        db.delete(f"key:{i:03d}".encode())

    assert db.sstable_count(0) >= 4
    # Sealed WAL segments for flushed memtables should have been pruned
    wal_segments = sorted((db.wal_dir).glob("*.wal"))
    assert len(wal_segments) == 1

    for i in range(40):
        key = f"key:{i:03d}".encode()
        if i < 20 and i % 2 == 1:
            assert db.get(key) is None
        elif i < 20 and i % 2 == 0:
            assert db.get(key) == f"updated:{i:03d}".encode()
        else:
            assert db.get(key) == f"val:{i:03d}-payload".encode()

    scanned = list(db.scan())
    assert len(scanned) == 30
    assert scanned == sorted(scanned, key=lambda kv: kv[0])
    db.close()


def test_immutable_memtable_and_multi_level_read_precedence(tmp_path: Path) -> None:
    db = DBEngine(
        tmp_path / "db",
        memtable_size_bytes=1024,
        fsync_mode=FsyncMode.NONE,
        auto_flush=False,
    )

    # Layer 1 (oldest L0): k_l0, k_shadowed_by_imm, k_shadowed_by_active, k_deleted_by_imm
    db.put(b"k_l0", b"l0-old")
    db.put(b"k_shadowed_by_imm", b"l0-val")
    db.put(b"k_shadowed_by_active", b"l0-val")
    db.put(b"k_deleted_by_imm", b"l0-val")
    db.put(b"k_deleted_by_active", b"l0-val")
    db.flush()
    assert db.sstable_count(0) == 1

    # Newer L0 SSTable
    db.put(b"k_l0", b"l0-new")
    db.flush()
    assert db.sstable_count(0) == 2

    # Immutable MemTable (frozen without flushing to SSTable)
    db.put(b"k_shadowed_by_imm", b"imm-val")
    db.delete(b"k_deleted_by_imm")
    db.put(b"k_imm_only", b"imm-only")
    assert db.freeze_memtable()
    assert db.immutable_memtable_count == 1
    assert db.sstable_count(0) == 2

    # Active MemTable
    s_active = db.put(b"k_shadowed_by_active", b"active-val")
    db.delete(b"k_deleted_by_active")
    db.put(b"k_active_only", b"active-only")

    assert db.get(b"k_l0") == b"l0-new"
    assert db.get(b"k_shadowed_by_imm") == b"imm-val"
    assert db.get(b"k_shadowed_by_active") == b"active-val"
    assert db.get(b"k_deleted_by_imm") is None
    assert db.get(b"k_deleted_by_active") is None
    assert db.get(b"k_imm_only") == b"imm-only"
    assert db.get(b"k_active_only") == b"active-only"

    # Historical snapshot before active writes sees L0 value for k_shadowed_by_active
    assert db.get(b"k_shadowed_by_active", read_seq=s_active - 1) == b"l0-val"
    assert db.get(b"k_deleted_by_active", read_seq=s_active - 1) == b"l0-val"
    assert db.get(b"k_active_only", read_seq=s_active - 1) is None

    # Register synthetic disjoint L1 and L2 SSTables (older seq=0) to verify L0 > L1 > L2
    l1_a = db.sst_dir / "900001.sst"
    l1_b = db.sst_dir / "900002.sst"
    l2_a = db.sst_dir / "900003.sst"
    SSTableWriter.build(
        l1_a,
        [
            _entry(b"a_l1_only", b"l1-a", seq=0),
            _entry(b"k_deleted_by_imm", b"l1-stale", seq=0),
            _entry(b"k_l1_tombstone", b"", seq=1, op=OpType.DELETE),
        ],
    )
    SSTableWriter.build(
        l1_b,
        [
            _entry(b"z_l1_only", b"l1-z", seq=0),
        ],
    )
    SSTableWriter.build(
        l2_a,
        [
            _entry(b"a_l1_only", b"l2-old", seq=0),
            _entry(b"k_l1_tombstone", b"l2-buried", seq=0),
            _entry(b"m_l2_gap", b"l2-gap-val", seq=0),
        ],
    )

    db._register_sstable(l1_a, level=1)
    db._register_sstable(l1_b, level=1)
    db._register_sstable(l2_a, level=2)

    assert db.sstable_count(1) == 2
    assert db.sstable_count(2) == 1
    assert db.get(b"a_l1_only") == b"l1-a"
    assert db.get(b"a_l1_only", use_bloom=False) == b"l1-a"
    assert db.get(b"m_l2_gap") == b"l2-gap-val"
    assert db.get(b"k_l1_tombstone") is None
    assert db.get(b"k_l1_tombstone", read_seq=0) == b"l2-buried"
    assert db.get(b"z_l1_only") == b"l1-z"
    assert db.get(b"missing_in_gap") is None

    # Overlapping key range inside L1+ must be rejected
    l1_overlap = db.sst_dir / "900004.sst"
    SSTableWriter.build(l1_overlap, [_entry(b"k_l1_tombstone", b"overlap", seq=0)])
    with pytest.raises(ValueError, match="Overlapping"):
        db._register_sstable(l1_overlap, level=1)

    expected_scan = [
        (b"a_l1_only", b"l1-a"),
        (b"k_active_only", b"active-only"),
        (b"k_imm_only", b"imm-only"),
        (b"k_l0", b"l0-new"),
        (b"k_shadowed_by_active", b"active-val"),
        (b"k_shadowed_by_imm", b"imm-val"),
        (b"m_l2_gap", b"l2-gap-val"),
        (b"z_l1_only", b"l1-z"),
    ]
    assert list(db.scan()) == expected_scan
    db.close()


def test_db_iterator_kway_merge_dedup_tombstones_and_bounds(tmp_path: Path) -> None:
    # Standalone DBIterator tests
    src_new = [
        _entry(b"a", b"a-future", seq=15),
        _entry(b"b", b"", seq=10, op=OpType.DELETE),
        _entry(b"d", b"d-v2", seq=9),
    ]
    src_old = [
        _entry(b"a", b"a-v1", seq=5),
        _entry(b"b", b"b-v1", seq=4),
        _entry(b"c", b"c-v1", seq=3),
        _entry(b"d", b"d-v1", seq=2),
        _entry(b"e", b"e-v1", seq=1),
    ]

    with DBIterator(
        [src_new, src_old],
        read_seq=10,
        start_key=b"a",
        end_key=b"d",
        inclusive_end=True,
    ) as it:
        assert it.read_seq == 10
        assert not it.is_closed
        assert list(it) == [(b"a", b"a-v1"), (b"c", b"c-v1"), (b"d", b"d-v2")]
    assert it.is_closed
    assert list(it) == []

    # Empty bounds and early close
    with DBIterator([src_new, src_old], start_key=b"d", end_key=b"d", inclusive_end=False) as emp:
        assert list(emp) == []
    with DBIterator([src_new, src_old], start_key=b"z", end_key=b"a") as rev:
        assert list(rev) == []

    # DBEngine scan snapshot stability across later writes and flushes
    with DBEngine(tmp_path / "db", memtable_size_bytes=128, fsync_mode=FsyncMode.NONE) as db:
        db.put(b"k1", b"v1")
        db.put(b"k2", b"v2")
        db.put(b"k3", b"v3")
        db.flush()
        db.put(b"k2", b"v2-new")
        db.delete(b"k3")
        snap_it = db.scan(start_key=b"k1", end_key=b"k4", inclusive_end=False)

        # Mutate DB after scan() was created, including triggering a flush
        db.put(b"k1", b"v1-after-scan")
        db.put(b"k3", b"v3-resurrected")
        db.put(b"k4", b"v4-after-scan")
        db.flush()

        assert list(snap_it) == [(b"k1", b"v1"), (b"k2", b"v2-new")]
        assert list(db.scan(start_key=b"k1", end_key=b"k4", inclusive_end=True)) == [
            (b"k1", b"v1-after-scan"),
            (b"k2", b"v2-new"),
            (b"k3", b"v3-resurrected"),
            (b"k4", b"v4-after-scan"),
        ]
        # Raw entries expose all historical versions
        raw_k1 = [e for e in db.iter_entries(b"k1", b"k2") if e.user_key == b"k1"]
        assert [e.value for e in raw_k1] == [b"v1-after-scan", b"v1"]

    # Iterating a scan opened before close raises ValueError if db closes mid-scan
    db2 = DBEngine(tmp_path / "db", fsync_mode=FsyncMode.NONE)
    it2 = db2.scan()
    db2.close()
    with pytest.raises(ValueError, match="closed"):
        next(it2)


def test_cold_reopen_recovery_across_multiple_flushes(tmp_path: Path) -> None:
    db_dir = tmp_path / "reopen-db"
    db = DBEngine(db_dir, memtable_size_bytes=320, fsync_mode=FsyncMode.BATCH)

    # Flush several L0 SSTables
    for i in range(60):
        db.put(f"item:{i:03d}".encode(), f"v1:{i:03d}-abcdef".encode())
    assert db.sstable_count(0) >= 4
    # Flush the leftover active MemTable tail so the writes below stay buffered in WAL.
    db.flush()

    # Write unflushed overwrites, deletes, and batches into active MemTable/WAL
    db.write_batch(
        WriteBatch()
        .put(b"item:000", b"v2:000")
        .delete(b"item:005")
        .put(b"item:060", b"v1:060")
    )
    db.delete(b"item:010")
    db.put(b"item:015", b"v2:015")
    assert db.active_memtable_count == 5
    expected_last_seq = db.last_seq
    expected_sst_count = db.sstable_count(0)
    expected_scan = list(db.scan())
    db.close()

    # Leave a stale .tmp file in sst/ and corrupt tail bytes on the active WAL segment
    stale_tmp = db_dir / "sst" / ".000999.sst.ab12.tmp"
    stale_tmp.write_bytes(b"partial-flush-junk")
    wal_files = sorted((db_dir / "wal").glob("*.wal"))
    assert wal_files
    with wal_files[-1].open("ab") as fh:
        fh.write(b"SWAL\xde\xad\xbe\xef\x00\x00")

    reopened = DBEngine(
        db_dir,
        memtable_size_bytes=1024,
        fsync_mode=FsyncMode.BATCH,
        auto_flush=False,
    )
    assert not stale_tmp.exists()
    assert reopened.sstable_count(0) == expected_sst_count
    assert reopened.last_seq == expected_last_seq
    assert reopened.next_seq == expected_last_seq + 1
    assert reopened.last_recovery is not None
    assert reopened.last_recovery.truncated_bytes == 10

    assert list(reopened.scan()) == expected_scan
    assert reopened.get(b"item:000") == b"v2:000"
    assert reopened.get(b"item:005") is None
    assert reopened.get(b"item:010") is None
    assert reopened.get(b"item:015") == b"v2:015"
    assert reopened.get(b"item:060") == b"v1:060"

    # Writes after reopen continue monotonically and flush to new SSTable IDs
    s_new = reopened.put(b"item:061", b"after-reopen")
    assert s_new == expected_last_seq + 1
    meta = reopened.flush()
    assert meta is not None
    assert reopened.sstable_count(0) == expected_sst_count + 1
    assert reopened.get(b"item:061") == b"after-reopen"
    reopened.close()


def test_flush_failure_preserves_data_in_immutable_memtable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = DBEngine(tmp_path / "fail-flush", memtable_size_bytes=1024, fsync_mode=FsyncMode.NONE)
    db.put(b"k1", b"v1")
    db.put(b"k2", b"v2")

    orig_build = SSTableWriter.build
    call_count = 0

    def fail_once(*args: object, **kwargs: object) -> object:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise OSError("Simulated disk full")
        return orig_build(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(SSTableWriter, "build", fail_once)

    with pytest.raises(OSError, match="Simulated disk full"):
        db.flush()

    assert db.immutable_memtable_count == 1
    assert db.sstable_count(0) == 0
    assert db.get(b"k1") == b"v1"
    assert db.get(b"k2") == b"v2"

    # Retry flush succeeds cleanly and drains immutable MemTable
    meta = db.flush()
    assert meta is not None
    assert db.immutable_memtable_count == 0
    assert db.sstable_count(0) == 1
    assert list(db.scan()) == [(b"k1", b"v1"), (b"k2", b"v2")]
    db.close()


def test_randomized_differential_model_with_flushes_and_reopens(tmp_path: Path) -> None:
    rng = random.Random(20261220)
    db_dir = tmp_path / "fuzz-db"
    key_space = [f"k{idx:02d}".encode() for idx in range(25)]

    history: dict[int, dict[bytes, bytes | None]] = {0: {}}
    current: dict[bytes, bytes | None] = {}

    db = DBEngine(db_dir, memtable_size_bytes=160, fsync_mode=FsyncMode.NONE)
    for step in range(250):
        op = rng.random()
        if op < 0.55:
            key = rng.choice(key_space)
            val = f"val-{step}-{rng.randint(0, 999)}".encode()
            seq = db.put(key, val)
            current[key] = val
            history[seq] = dict(current)
        elif op < 0.80:
            key = rng.choice(key_space)
            seq = db.delete(key)
            current[key] = None
            history[seq] = dict(current)
        else:
            batch = WriteBatch()
            for _ in range(rng.randint(1, 4)):
                key = rng.choice(key_space)
                if rng.random() < 0.7:
                    val = f"bval-{step}-{rng.randint(0, 999)}".encode()
                    batch.put(key, val)
                    current[key] = val
                else:
                    batch.delete(key)
                    current[key] = None
            seq = db.write_batch(batch)
            history[seq] = dict(current)

        if step % 37 == 0:
            db.flush()
        if step % 53 == 0:
            db.close()
            db = DBEngine(db_dir, memtable_size_bytes=160, fsync_mode=FsyncMode.NONE)

        # Verify current state and a random historical snapshot
        assert list(db.scan()) == sorted(
            (k, v) for k, v in current.items() if v is not None
        )
        snap_seq = rng.choice(list(history))
        snap_state = history[snap_seq]
        start = rng.choice([None, b"k03", b"k10"])
        end = rng.choice([None, b"k15", b"k22"])
        if start is not None and end is not None and start > end:
            start, end = end, start
        expected_slice = sorted(
            (k, v)
            for k, v in snap_state.items()
            if v is not None
            and (start is None or k >= start)
            and (end is None or k < end)
        )
        assert list(db.scan(start, end, read_seq=snap_seq)) == expected_slice

        probe = rng.choice(key_space)
        assert db.get(probe, read_seq=snap_seq) == snap_state.get(probe)

    db.close()
