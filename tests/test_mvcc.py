"""Tests for MVCC Snapshot Isolation, optimistic conflict detection, and GC watermarks."""

from __future__ import annotations

import gc
import threading
from pathlib import Path

import pytest

from stratumdb import DBEngine, FsyncMode
from stratumdb.tx import (
    TransactionConflictError,
    TransactionError,
    TransactionManager,
    TransactionState,
    TransactionStateError,
)


def test_snapshot_isolation_repeatability_across_flushes_and_mutations(tmp_path: Path) -> None:
    db = DBEngine(
        tmp_path / "snap-repeat",
        memtable_size_bytes=200,
        fsync_mode=FsyncMode.NONE,
    )
    db.put(b"k1", b"v1")
    db.put(b"k2", b"v2")
    db.flush()
    db.put(b"k3", b"v3")

    snap1 = db.snapshot()
    assert snap1.is_active
    assert not snap1.is_closed
    assert snap1.read_seq == db.last_seq
    assert b"k1" in snap1
    assert b"missing" not in snap1
    assert "k1" not in snap1

    # Mutate database across active MemTable, immutable MemTable, and flushed L0 SSTables
    db.put(b"k1", b"v1-new")
    db.delete(b"k2")
    db.put(b"k4", b"v4")
    db.flush()

    snap2 = db.snapshot()
    assert snap2.read_seq > snap1.read_seq

    db.put(b"k3", b"v3-new")
    db.delete(b"k1")
    db.put(b"k5", b"v5")

    # Both snapshots retain completely repeatable point and range views
    assert snap1.get(b"k1") == b"v1"
    assert snap1.get(b"k2") == b"v2"
    assert snap1.get(b"k3") == b"v3"
    assert snap1.get(b"k4") is None
    assert list(snap1.scan()) == [(b"k1", b"v1"), (b"k2", b"v2"), (b"k3", b"v3")]

    assert snap2.get(b"k1") == b"v1-new"
    assert snap2.get(b"k2") is None
    assert snap2.get(b"k3") == b"v3"
    assert snap2.get(b"k4") == b"v4"
    assert snap2.get(b"k5") is None
    assert list(snap2.scan(b"k1", b"k4", inclusive_end=True)) == [
        (b"k1", b"v1-new"),
        (b"k3", b"v3"),
        (b"k4", b"v4"),
    ]

    snap1.release()
    snap1.release()  # Idempotent
    assert not snap1.is_active
    assert snap1.is_closed
    with pytest.raises(ValueError, match="closed"):
        snap1.get(b"k1")
    with pytest.raises(ValueError, match="closed"):
        snap1.scan()

    with snap2:
        assert snap2.get(b"k4") == b"v4"
    assert snap2.is_closed
    db.close()


def test_transaction_read_your_own_writes_and_scan_merge(tmp_path: Path) -> None:
    db = DBEngine(tmp_path / "ryow", fsync_mode=FsyncMode.NONE)
    db.put(b"a", b"1")
    db.put(b"b", b"2")
    db.put(b"c", b"3")
    db.put(b"d", b"4")
    base_seq = db.last_seq

    tx = db.begin_tx()
    assert tx.state is TransactionState.ACTIVE
    assert tx.is_active
    assert not tx.is_committed
    assert not tx.is_aborted
    assert tx.commit_seq is None
    assert tx.read_seq == base_seq

    assert tx.get(b"a") == b"1"
    tx.put(b"b", b"20")
    tx.delete(b"c")
    tx.put(b"e", b"50")
    tx.put(b"b", b"21")  # Overwrite local write
    tx.put(b"temp", b"x")
    tx.delete(b"temp")  # Delete own uncommitted key

    assert tx.get(b"b") == b"21"
    assert tx.get(b"c") is None
    assert tx.get(b"e") == b"50"
    assert tx.get(b"temp") is None
    assert tx.write_keys == frozenset({b"b", b"c", b"e", b"temp"})

    assert list(tx.scan()) == [
        (b"a", b"1"),
        (b"b", b"21"),
        (b"d", b"4"),
        (b"e", b"50"),
    ]
    assert list(tx.scan(b"b", b"e", inclusive_end=False)) == [
        (b"b", b"21"),
        (b"d", b"4"),
    ]
    assert list(tx.scan(b"b", b"e", inclusive_end=True)) == [
        (b"b", b"21"),
        (b"d", b"4"),
        (b"e", b"50"),
    ]
    assert list(tx.scan(b"d", b"d", inclusive_end=False)) == []
    assert list(tx.scan(b"z", b"a")) == []

    # Uncommitted writes must NOT be visible outside tx
    assert db.get(b"b") == b"2"
    assert db.get(b"c") == b"3"
    assert db.get(b"e") is None

    other = db.begin_tx()
    assert other.get(b"b") == b"2"
    assert other.get(b"c") == b"3"
    assert other.get(b"e") is None

    commit_seq = tx.commit()
    assert tx.is_committed
    assert not tx.is_active
    assert tx.commit_seq == commit_seq
    assert commit_seq > base_seq
    assert db.last_seq == commit_seq

    # Post-commit DB reflects all mutations; earlier active snapshot still isolated
    assert db.get(b"b") == b"21"
    assert db.get(b"c") is None
    assert db.get(b"e") == b"50"
    assert db.get(b"temp") is None
    assert list(db.scan()) == [
        (b"a", b"1"),
        (b"b", b"21"),
        (b"d", b"4"),
        (b"e", b"50"),
    ]
    assert other.get(b"b") == b"2"
    assert other.get(b"c") == b"3"
    assert other.get(b"e") is None

    other.rollback()
    db.close()


def test_transaction_lifecycle_rollback_readonly_and_errors(tmp_path: Path) -> None:
    db = DBEngine(tmp_path / "lifecycle", fsync_mode=FsyncMode.NONE)
    db.put(b"k", b"v0")

    # Explicit rollback discards buffered writes and releases watermark
    tx = db.begin_tx()
    assert db.active_snapshot_count == 1
    tx.put(b"k", b"v1")
    tx.put(b"new", b"nv")
    tx.rollback()
    tx.rollback()  # Idempotent on aborted tx
    assert tx.is_aborted
    assert db.active_snapshot_count == 0
    assert db.get(b"k") == b"v0"
    assert db.get(b"new") is None

    with pytest.raises(TransactionStateError):
        tx.get(b"k")
    with pytest.raises(TransactionStateError):
        tx.put(b"k", b"v2")
    with pytest.raises(TransactionStateError):
        tx.delete(b"k")
    with pytest.raises(TransactionStateError):
        tx.scan()
    with pytest.raises(TransactionStateError):
        tx.commit()

    # Context manager auto-rolls back when exited without commit
    with db.begin_tx() as uncommitted_tx:
        uncommitted_tx.put(b"k", b"should-not-stick")
        assert db.active_snapshot_count == 1
    assert uncommitted_tx.is_aborted
    assert db.active_snapshot_count == 0
    assert db.get(b"k") == b"v0"

    # Context manager rolls back cleanly on user exception
    with pytest.raises(RuntimeError, match="boom"), db.begin_tx() as failing_tx:
        failing_tx.put(b"k", b"boom-val")
        raise RuntimeError("boom")
    assert failing_tx.is_aborted
    assert db.active_snapshot_count == 0
    assert db.get(b"k") == b"v0"

    # Read-only transactions prohibit writes and commit cleanly
    ro = db.begin_tx(read_only=True)
    assert ro.read_only
    assert db.active_tx_count == 1
    assert ro.get(b"k") == b"v0"
    with pytest.raises(TransactionStateError):
        ro.put(b"k", b"x")
    with pytest.raises(TransactionStateError):
        ro.delete(b"k")
    ro_seq = ro.commit()
    assert ro_seq == ro.read_seq
    assert ro.is_committed
    assert db.active_tx_count == 0
    assert db.active_snapshot_count == 0
    with pytest.raises(TransactionStateError):
        ro.rollback()

    # Input validation for begin_tx and transaction/snapshot methods
    with pytest.raises(TypeError):
        db.begin_tx(read_only=1)  # type: ignore[arg-type]
    with db.begin_tx() as vtx:
        with pytest.raises(TypeError):
            vtx.put("k", b"v")  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            vtx.put(b"k", "v")  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            vtx.delete("k")  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            vtx.get("k")  # type: ignore[arg-type]
        # Binary & empty keys/values and early scan close
        vtx.put(b"", b"empty-key")
        vtx.put(b"\x00\xff", b"")
        with vtx.scan() as scan_it:
            assert next(scan_it) == (b"", b"empty-key")
        assert scan_it.is_closed
        vtx.commit()
    assert db.get(b"") == b"empty-key"
    assert db.get(b"\x00\xff") == b""

    # Empty read-write transaction succeeds even if another tx updated an unrelated key
    empty_tx = db.begin_tx()
    db.put(b"unrelated", b"1")
    seq_before = db.last_seq
    assert empty_tx.commit() == empty_tx.read_seq
    assert db.last_seq == seq_before

    # Operations fail cleanly after DBEngine closes
    open_tx = db.begin_tx()
    open_snap = db.snapshot()
    db.close()
    with pytest.raises(ValueError, match="closed"):
        open_tx.get(b"k")
    with pytest.raises(ValueError, match="closed"):
        open_tx.put(b"k", b"v")
    with pytest.raises(ValueError, match="closed"):
        open_tx.commit()
    with pytest.raises(ValueError, match="closed"):
        open_snap.get(b"k")
    open_tx.rollback()
    open_snap.release()


def test_write_write_conflict_detection_and_atomicity(tmp_path: Path) -> None:
    db = DBEngine(tmp_path / "conflicts", fsync_mode=FsyncMode.NONE)
    db.put(b"k1", b"init-1")
    db.put(b"k2", b"init-2")
    db.put(b"k3", b"init-3")

    # Case 1: Partial overlap aborts whole tx atomically
    tx1 = db.begin_tx()
    tx2 = db.begin_tx()
    tx1.put(b"k1", b"tx1-1")
    tx1.put(b"k2", b"tx1-2")
    tx2.put(b"k_safe", b"should-not-commit")
    tx2.put(b"k2", b"tx2-2")

    tx1.commit()
    with pytest.raises(TransactionConflictError) as exc_info:
        tx2.commit()
    assert isinstance(exc_info.value, TransactionError)
    assert exc_info.value.conflicting_keys == (b"k2",)
    assert tx2.is_aborted
    assert db.active_snapshot_count == 0
    assert db.get(b"k1") == b"tx1-1"
    assert db.get(b"k2") == b"tx1-2"
    assert db.get(b"k_safe") is None

    # Case 2: Delete vs Put and Delete vs Delete conflicts
    t_del = db.begin_tx()
    t_put = db.begin_tx()
    t_del.delete(b"k1")
    t_put.put(b"k1", b"resurrect")
    t_del.commit()
    with pytest.raises(TransactionConflictError):
        t_put.commit()
    assert db.get(b"k1") is None

    t_d1 = db.begin_tx()
    t_d2 = db.begin_tx()
    t_d1.delete(b"k3")
    t_d2.delete(b"k3")
    t_d1.commit()
    with pytest.raises(TransactionConflictError):
        t_d2.commit()

    # Case 3: Disjoint writes succeed under Snapshot Isolation (write skew allowed)
    s_a = db.begin_tx()
    s_b = db.begin_tx()
    assert s_a.get(b"k2") == b"tx1-2"
    assert s_b.get(b"k2") == b"tx1-2"
    s_a.put(b"skew_a", b"from_a")
    s_b.put(b"skew_b", b"from_b")
    s_a.commit()
    s_b.commit()
    assert db.get(b"skew_a") == b"from_a"
    assert db.get(b"skew_b") == b"from_b"

    # Case 4: Conflict with direct DBEngine.put/delete/write_batch
    tx_vs_direct = db.begin_tx()
    db.put(b"skew_a", b"direct-overwrite")
    tx_vs_direct.put(b"skew_a", b"tx-overwrite")
    with pytest.raises(TransactionConflictError):
        tx_vs_direct.commit()
    assert db.get(b"skew_a") == b"direct-overwrite"

    # Case 5: Sequential non-overlapping transactions do not conflict
    seq_tx = db.begin_tx()
    seq_tx.put(b"skew_a", b"after-direct")
    seq_tx.commit()
    assert db.get(b"skew_a") == b"after-direct"

    # Case 6: Conflict persists even if conflicting key is written, deleted, and compacted
    tx_long = db.begin_tx()
    tx_w = db.begin_tx()
    tx_w.put(b"ephemeral", b"v1")
    tx_w.commit()
    tx_d = db.begin_tx()
    tx_d.delete(b"ephemeral")
    tx_d.commit()
    db.flush()
    db.compact()
    tx_long.put(b"ephemeral", b"mine")
    with pytest.raises(TransactionConflictError):
        tx_long.commit()

    db.close()


def test_active_snapshot_watermark_prevents_premature_tombstone_gc(tmp_path: Path) -> None:
    db = DBEngine(
        tmp_path / "watermark-gc",
        memtable_size_bytes=4096,
        fsync_mode=FsyncMode.NONE,
        manifest_fsync=False,
    )

    s1 = db.put(b"k", b"v1")
    db.flush()
    snap1 = db.snapshot()
    assert snap1.read_seq == s1
    assert db.oldest_snapshot_seq == s1
    assert db.active_snapshot_count == 1

    # Delete k and flush; compaction must preserve v1 and tombstone while snap1 is active
    db.delete(b"k")
    db.flush()
    stats1 = db.compact()
    assert stats1
    assert sum(s.tombstones_dropped for s in stats1) == 0
    assert snap1.get(b"k") == b"v1"
    assert list(snap1.scan()) == [(b"k", b"v1")]
    assert db.get(b"k") is None

    # Write v2 and hold a second watermark via an active Transaction
    s3 = db.put(b"k", b"v2")
    db.flush()
    tx2 = db.begin_tx()
    assert tx2.read_seq == s3
    assert db.oldest_snapshot_seq == s1  # Oldest watermark wins
    assert db.active_snapshot_count == 2

    # Delete k again and compact; both v1 (for snap1) and v2 (for tx2) must stay readable
    db.delete(b"k")
    db.flush()
    db.compact()
    assert snap1.get(b"k") == b"v1"
    assert tx2.get(b"k") == b"v2"
    assert db.get(b"k") is None

    # Release snap1 -> watermark advances to tx2.read_seq (s3); v1 can drop, v2 survives
    snap1.release()
    assert db.oldest_snapshot_seq == s3
    assert db.active_snapshot_count == 1
    stats2 = db.compact()
    assert sum(s.versions_dropped for s in stats2) >= 1
    assert tx2.get(b"k") == b"v2"
    assert db.get(b"k") is None

    # Rollback tx2 -> watermark clears -> compaction drops remaining tombstones & versions
    tx2.rollback()
    assert db.oldest_snapshot_seq is None
    assert db.active_snapshot_count == 0
    stats3 = db.compact()
    assert sum(s.tombstones_dropped for s in stats3) >= 1
    assert db.sstable_count() == 0
    assert db.level_bytes() == 0
    assert db.get(b"k") is None

    # Auto-compaction during flushes also respects active snapshot watermarks
    auto_db = DBEngine(
        tmp_path / "auto-watermark",
        memtable_size_bytes=128,
        fsync_mode=FsyncMode.NONE,
        auto_compact=True,
        l0_compaction_trigger=2,
        l1_max_bytes=256,
        level_size_multiplier=2,
        target_file_size_bytes=256,
        manifest_fsync=False,
    )
    auto_db.put(b"target", b"pinned-val")
    auto_db.flush()
    pinned_snap = auto_db.snapshot()
    auto_db.delete(b"target")
    for idx in range(20):
        auto_db.put(f"pad:{idx:02d}".encode(), b"x" * 60)
    auto_db.flush()
    assert pinned_snap.get(b"target") == b"pinned-val"
    assert auto_db.get(b"target") is None
    pinned_snap.release()
    assert auto_db.oldest_snapshot_seq is None

    # Dropped Snapshot and Transaction objects clear watermarks on GC
    ephemeral = auto_db.snapshot()
    assert auto_db.oldest_snapshot_seq == ephemeral.read_seq
    del ephemeral
    gc.collect()
    assert auto_db.oldest_snapshot_seq is None

    abandoned_tx = auto_db.begin_tx()
    assert auto_db.active_tx_count == 1
    assert auto_db.oldest_snapshot_seq == abandoned_tx.read_seq
    del abandoned_tx
    gc.collect()
    assert auto_db.active_tx_count == 0
    assert auto_db.oldest_snapshot_seq is None

    # Manual maybe_compact() also preserves active snapshot watermarks
    manual_db = DBEngine(
        tmp_path / "manual-maybe-compact",
        memtable_size_bytes=4096,
        fsync_mode=FsyncMode.NONE,
        l0_compaction_trigger=2,
        manifest_fsync=False,
    )
    manual_db.put(b"key", b"v1")
    manual_db.flush()
    manual_snap = manual_db.snapshot()
    manual_db.delete(b"key")
    manual_db.flush()
    mc_stats = manual_db.maybe_compact()
    assert mc_stats
    assert sum(s.tombstones_dropped for s in mc_stats) == 0
    assert manual_snap.get(b"key") == b"v1"
    assert manual_db.get(b"key") is None
    manual_snap.release()
    manual_db.compact()
    assert manual_db.sstable_count() == 0
    manual_db.close()

    db.close()
    auto_db.close()


def test_concurrent_threads_occ_counter_and_snapshot_repeatability(tmp_path: Path) -> None:
    # Part A: Simultaneous conflicting transactions on the same key -> exactly 1 commits
    race_db = DBEngine(tmp_path / "race-db", fsync_mode=FsyncMode.NONE, manifest_fsync=False)
    race_db.put(b"contested", b"0")
    workers = 8
    start_barrier = threading.Barrier(workers)
    commit_barrier = threading.Barrier(workers)
    results: list[str] = []
    res_lock = threading.Lock()

    def race_worker(idx: int) -> None:
        start_barrier.wait()
        tx = race_db.begin_tx()
        _ = tx.get(b"contested")
        tx.put(b"contested", f"winner-{idx}".encode())
        commit_barrier.wait()
        try:
            tx.commit()
            outcome = "committed"
        except TransactionConflictError:
            outcome = "conflict"
        with res_lock:
            results.append(outcome)

    threads = [threading.Thread(target=race_worker, args=(i,)) for i in range(workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert results.count("committed") == 1
    assert results.count("conflict") == workers - 1
    assert race_db.oldest_snapshot_seq is None
    race_db.close()

    # Part B: Concurrent OCC retry loop preserves every increment with zero lost updates
    occ_db = DBEngine(tmp_path / "occ-counter", fsync_mode=FsyncMode.NONE, manifest_fsync=False)
    occ_db.put(b"counter", b"0")
    num_threads = 6
    increments_per_thread = 15

    def increment_worker() -> None:
        for _ in range(increments_per_thread):
            while True:
                with occ_db.begin_tx() as tx:
                    cur = int((tx.get(b"counter") or b"0").decode())
                    tx.put(b"counter", str(cur + 1).encode())
                    try:
                        tx.commit()
                        break
                    except TransactionConflictError:
                        continue

    inc_threads = [threading.Thread(target=increment_worker) for _ in range(num_threads)]
    for t in inc_threads:
        t.start()
    for t in inc_threads:
        t.join()

    assert occ_db.get(b"counter") == str(num_threads * increments_per_thread).encode()
    assert occ_db.oldest_snapshot_seq is None
    occ_db.close()

    # Part C: Concurrent multi-key invariant + snapshots + flushes + compactions
    inv_db = DBEngine(
        tmp_path / "invariant-db",
        memtable_size_bytes=256,
        fsync_mode=FsyncMode.NONE,
        manifest_fsync=False,
    )
    inv_db.put(b"acct:a", b"500")
    inv_db.put(b"acct:b", b"500")
    stop_event = threading.Event()
    errors: list[BaseException] = []

    def transfer_worker(delta: int, loops: int) -> None:
        try:
            for _ in range(loops):
                while True:
                    with inv_db.begin_tx() as tx:
                        a = int((tx.get(b"acct:a") or b"0").decode())
                        b = int((tx.get(b"acct:b") or b"0").decode())
                        tx.put(b"acct:a", str(a - delta).encode())
                        tx.put(b"acct:b", str(b + delta).encode())
                        try:
                            tx.commit()
                            break
                        except TransactionConflictError:
                            continue
        except BaseException as exc:  # pragma: no cover - diagnostic safety
            errors.append(exc)

    def snapshot_reader() -> None:
        try:
            while not stop_event.is_set():
                with inv_db.snapshot() as snap:
                    a1 = int((snap.get(b"acct:a") or b"0").decode())
                    b1 = int((snap.get(b"acct:b") or b"0").decode())
                    scanned = dict(snap.scan(b"acct:", b"acct:\xff"))
                    a2 = int(scanned[b"acct:a"].decode())
                    b2 = int(scanned[b"acct:b"].decode())
                    assert a1 == a2 and b1 == b2
                    assert a1 + b1 == 1000
        except BaseException as exc:  # pragma: no cover - diagnostic safety
            errors.append(exc)

    def compactor_worker() -> None:
        try:
            while not stop_event.is_set():
                inv_db.flush()
                inv_db.compact()
        except BaseException as exc:  # pragma: no cover - diagnostic safety
            errors.append(exc)

    w1 = threading.Thread(target=transfer_worker, args=(7, 30))
    w2 = threading.Thread(target=transfer_worker, args=(-5, 30))
    r1 = threading.Thread(target=snapshot_reader)
    c1 = threading.Thread(target=compactor_worker)

    r1.start()
    c1.start()
    w1.start()
    w2.start()
    w1.join()
    w2.join()
    stop_event.set()
    r1.join()
    c1.join()

    assert not errors
    final_a = int((inv_db.get(b"acct:a") or b"0").decode())
    final_b = int((inv_db.get(b"acct:b") or b"0").decode())
    assert final_a + final_b == 1000
    assert inv_db.oldest_snapshot_seq is None
    inv_db.close()


def test_standalone_transaction_manager_and_durability_after_reopen(tmp_path: Path) -> None:
    db_dir = tmp_path / "durable-tx"
    db = DBEngine(db_dir, fsync_mode=FsyncMode.BATCH, manifest_fsync=True)
    mgr = TransactionManager(db)

    with mgr.begin_tx() as tx1:
        tx1.put(b"k1", b"committed-v1")
        tx1.put(b"k2", b"committed-v2")
        cseq = tx1.commit()
    assert cseq >= 2

    with mgr.begin_tx() as tx_abort:
        tx_abort.put(b"k1", b"aborted-v1")
        tx_abort.put(b"k3", b"aborted-v3")
        tx_abort.rollback()

    # External TransactionManager snapshot also protects DBEngine.compact()
    snap = mgr.snapshot()
    db.delete(b"k2")
    db.flush()
    db.compact()
    assert snap.get(b"k2") == b"committed-v2"
    assert db.get(b"k2") is None
    snap.release()
    db.compact()

    # Conflicted tx does not persist across reopen
    t_a = mgr.begin_tx()
    t_b = mgr.begin_tx()
    t_a.put(b"k1", b"updated-v1")
    t_b.put(b"k1", b"conflicting-v1")
    t_b.put(b"k4", b"orphan-v4")
    t_a.commit()
    with pytest.raises(TransactionConflictError):
        t_b.commit()
    db.close()

    reopened = DBEngine(db_dir, fsync_mode=FsyncMode.BATCH, manifest_fsync=True)
    assert reopened.get(b"k1") == b"updated-v1"
    assert reopened.get(b"k2") is None
    assert reopened.get(b"k3") is None
    assert reopened.get(b"k4") is None
    reopened.close()
