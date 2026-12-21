"""Comprehensive tests for MANIFEST VersionLog, leveled compaction, and crash GC."""

from __future__ import annotations

import random
from pathlib import Path

import pytest

from stratumdb import (
    MAX_SEQ,
    CompactionConfig,
    Compactor,
    DBEngine,
    FileMetaData,
    FsyncMode,
    InternalKey,
    Manifest,
    ManifestCorruptionError,
    MemTableEntry,
    OpType,
    SSTableReader,
    SSTableWriter,
    VersionEdit,
    VersionSet,
    WriteBatch,
    gc_orphaned_sstables,
)
from stratumdb.compactor import sst_filename


def _entry(key: bytes, val: bytes, seq: int, op: OpType = OpType.PUT) -> MemTableEntry:
    return MemTableEntry(key=InternalKey(user_key=key, seq=seq, op_type=op), value=val)


def _write_sst(
    sst_dir: Path,
    file_id: int,
    level: int,
    entries: list[MemTableEntry],
    *,
    bits_per_key: int | None = 10,
) -> FileMetaData:
    path = sst_dir / sst_filename(file_id)
    meta = SSTableWriter.build(path, entries, bits_per_key=bits_per_key)
    return FileMetaData(
        level=level,
        file_id=file_id,
        file_size=path.stat().st_size,
        entry_count=meta.entry_count,
        min_key=meta.min_key,
        max_key=meta.max_key,
        min_seq=meta.min_seq,
        max_seq=meta.max_seq,
    )


def test_manifest_version_edit_roundtrip_and_validation() -> None:
    empty_edit = VersionEdit()
    assert empty_edit.is_empty
    assert VersionEdit.decode(empty_edit.encode()) == empty_edit

    f1 = FileMetaData(
        level=0,
        file_id=1,
        file_size=1024,
        entry_count=12,
        min_key=b"",
        max_key=b"\x00\xff",
        min_seq=1,
        max_seq=MAX_SEQ,
    )
    f2 = FileMetaData(
        level=2,
        file_id=7,
        file_size=4096,
        entry_count=50,
        min_key=b"alpha",
        max_key=b"omega",
        min_seq=0,
        max_seq=100,
    )
    edit = VersionEdit(
        added_files=(f1, f2),
        deleted_files=((1, 3), (1, 4)),
        next_file_id=8,
        last_seq=MAX_SEQ,
        wal_min_segment_id=0,
        compact_pointers=((1, b"mid\x00key"),),
        comparator_name="stratumdb.mvcc.v1",
    )
    assert not edit.is_empty
    decoded = VersionEdit.decode(edit.encode())
    assert decoded == edit

    with pytest.raises(ValueError, match="level"):
        FileMetaData(level=-1, file_id=1, file_size=10, entry_count=1)
    with pytest.raises(ValueError, match="file_id"):
        FileMetaData(level=0, file_id=0, file_size=10, entry_count=1)
    with pytest.raises(ValueError, match="min_key"):
        FileMetaData(
            level=0,
            file_id=1,
            file_size=10,
            entry_count=1,
            min_key=b"z",
            max_key=b"a",
        )
    with pytest.raises(ValueError, match="min_seq"):
        FileMetaData(
            level=0,
            file_id=1,
            file_size=10,
            entry_count=1,
            min_seq=10,
            max_seq=5,
        )

    vs = VersionSet()
    vs.apply(VersionEdit(added_files=(f2,), next_file_id=8, last_seq=100))
    assert vs.live_file_ids() == {7}
    assert vs.level_bytes(2) == 4096
    assert vs.total_bytes() == 4096

    # Reject deleting a non-existent file without mutating VersionSet
    with pytest.raises(ValueError, match="non-existent"):
        vs.apply(VersionEdit(deleted_files=((2, 999),)))
    assert vs.live_file_ids() == {7}

    # Reject overlapping files in L1+
    f2_overlap = FileMetaData(
        level=2,
        file_id=8,
        file_size=512,
        entry_count=5,
        min_key=b"beta",
        max_key=b"zeta",
    )
    with pytest.raises(ValueError, match="Overlapping"):
        vs.apply(VersionEdit(added_files=(f2_overlap,)))
    assert vs.live_file_ids() == {7}


def test_manifest_crash_recovery_truncation_and_checkpoint(tmp_path: Path) -> None:
    manifest_path = tmp_path / "MANIFEST"
    m = Manifest(manifest_path, fsync=False)
    f1 = FileMetaData(
        level=0, file_id=1, file_size=500, entry_count=10, min_key=b"a", max_key=b"d"
    )
    f2 = FileMetaData(
        level=0, file_id=2, file_size=600, entry_count=10, min_key=b"e", max_key=b"h"
    )
    f3 = FileMetaData(
        level=1, file_id=3, file_size=900, entry_count=18, min_key=b"a", max_key=b"h"
    )

    m.append_edit(VersionEdit(added_files=(f1,), next_file_id=2, last_seq=10))
    m.append_edit(VersionEdit(added_files=(f2,), next_file_id=3, last_seq=20))
    m.append_edit(
        VersionEdit(
            added_files=(f3,),
            deleted_files=((0, 1), (0, 2)),
            next_file_id=4,
            compact_pointers=((1, b"h"),),
        )
    )
    assert m.edit_count == 3
    m.close()

    # Corrupt tail with a partial/torn edit frame and a stale checkpoint temp file
    stale_tmp = tmp_path / ".MANIFEST.dead.tmp"
    stale_tmp.write_bytes(b"stale-checkpoint")
    good_size = manifest_path.stat().st_size
    with manifest_path.open("ab") as fh:
        fh.write(b"SMAN\x00\x00\x00\x00\x01\x00\x10\x00\x00\x00partial")

    with pytest.raises(ManifestCorruptionError):
        Manifest.open(manifest_path, strict=True)

    recovered_manifest = Manifest.open(manifest_path, strict=False, fsync=False)
    assert not stale_tmp.exists()
    assert recovered_manifest.last_recovery is not None
    assert recovered_manifest.last_recovery.was_truncated
    assert recovered_manifest.last_recovery.edits_recovered == 3
    assert recovered_manifest.last_recovery.truncated_bytes > 0
    assert manifest_path.stat().st_size == good_size

    vs = recovered_manifest.version_set
    assert vs.live_file_ids() == {3}
    assert vs.last_seq == 20
    assert vs.next_file_id == 4
    assert vs.compact_pointers == {1: b"h"}

    # Appending more edits and running checkpoint compacts log into a single snapshot edit
    for fid in range(4, 14):
        recovered_manifest.append_edit(
            VersionEdit(
                added_files=(
                    FileMetaData(
                        level=0,
                        file_id=fid,
                        file_size=100,
                        entry_count=2,
                        min_key=f"k{fid:02d}".encode(),
                        max_key=f"k{fid:02d}".encode(),
                    ),
                ),
                next_file_id=fid + 1,
                last_seq=20 + fid,
            )
        )
    size_before_ckpt = manifest_path.stat().st_size
    assert recovered_manifest.edit_count == 13
    recovered_manifest.checkpoint()
    assert recovered_manifest.edit_count == 1
    assert manifest_path.stat().st_size < size_before_ckpt
    recovered_manifest.close()

    reopened = Manifest.open(manifest_path, strict=True, fsync=False)
    assert reopened.edit_count == 1
    assert reopened.version_set.live_file_ids() == {3, *range(4, 14)}
    assert reopened.version_set.last_seq == 33
    reopened.close()


def test_l0_to_l1_overlap_selection_and_disjoint_preservation(tmp_path: Path) -> None:
    sst_dir = tmp_path / "sst"
    sst_dir.mkdir()
    manifest = Manifest(tmp_path / "MANIFEST", fsync=False)

    # L0 chained overlap: f1 [a, c], f3 [b, e], f2 [d, f]; plus disjoint f4 [x, z]
    f1 = _write_sst(sst_dir, 1, 0, [_entry(b"a", b"a1", 1), _entry(b"c", b"c1", 2)])
    f2 = _write_sst(sst_dir, 2, 0, [_entry(b"d", b"d1", 3), _entry(b"f", b"f1", 4)])
    f3 = _write_sst(
        sst_dir,
        3,
        0,
        [_entry(b"b", b"b2", 5), _entry(b"c", b"c2", 6), _entry(b"e", b"e2", 7)],
    )
    f4 = _write_sst(sst_dir, 4, 0, [_entry(b"x", b"x1", 8), _entry(b"z", b"z1", 9)])

    # L1: g1 [a, d] overlaps [a, f]; g2 [w, y] is outside [a, f]
    g1 = _write_sst(sst_dir, 5, 1, [_entry(b"a", b"a0", 0), _entry(b"d", b"d0", 0)])
    g2 = _write_sst(sst_dir, 6, 1, [_entry(b"w", b"w0", 0), _entry(b"y", b"y0", 0)])

    manifest.append_edit(
        VersionEdit(added_files=(f1, f2, f3, f4, g1, g2), next_file_id=7, last_seq=9)
    )

    compactor = Compactor(
        sst_dir,
        manifest,
        config=CompactionConfig(l0_compaction_trigger=4),
    )
    plan = compactor.pick_compaction()
    assert plan is not None
    assert plan.source_level == 0
    assert plan.target_level == 1
    assert {f.file_id for f in plan.source_files} == {1, 2, 3}
    assert {f.file_id for f in plan.target_files} == {5}

    result = compactor.execute_plan(plan)
    assert result.stats.entries_read == 9
    assert result.stats.entries_written == 6
    assert result.stats.versions_dropped == 3

    vs = manifest.version_set
    # Disjoint L0 f4 (id=4) and non-overlapping L1 g2 (id=6) remain intact
    assert {f.file_id for f in vs.files_at(0)} == {4}
    l1_ids = {f.file_id for f in vs.files_at(1)}
    assert 6 in l1_ids
    assert 5 not in l1_ids

    # Verify new L1 file content
    new_l1 = [f for f in vs.files_at(1) if f.file_id != 6]
    assert len(new_l1) == 1
    with SSTableReader.open(sst_dir / sst_filename(new_l1[0].file_id)) as reader:
        assert list(reader.scan()) == [
            (b"a", b"a1"),
            (b"b", b"b2"),
            (b"c", b"c2"),
            (b"d", b"d1"),
            (b"e", b"e2"),
            (b"f", b"f1"),
        ]
    manifest.close()


def test_output_file_splitting_respects_user_key_boundaries(tmp_path: Path) -> None:
    sst_dir = tmp_path / "sst"
    sst_dir.mkdir()
    manifest = Manifest(tmp_path / "MANIFEST", fsync=False)

    # Create multiple versions of the same user_key across L0 files so output splitting
    # would exceed target_file_size_bytes mid-key if it didn't wait for key boundaries.
    f1 = _write_sst(
        sst_dir,
        1,
        0,
        [
            _entry(b"k1", b"v1-" + b"a" * 120, 1),
            _entry(b"k2", b"v1-" + b"b" * 120, 2),
        ],
    )
    f2 = _write_sst(
        sst_dir,
        2,
        0,
        [
            _entry(b"k1", b"v2-" + b"a" * 120, 3),
            _entry(b"k2", b"v2-" + b"b" * 120, 4),
            _entry(b"k3", b"v2-" + b"c" * 120, 5),
        ],
    )
    f3 = _write_sst(
        sst_dir,
        3,
        0,
        [
            _entry(b"k1", b"v3-" + b"a" * 120, 6),
            _entry(b"k4", b"v3-" + b"d" * 120, 7),
        ],
    )
    manifest.append_edit(VersionEdit(added_files=(f1, f2, f3), next_file_id=4, last_seq=7))

    compactor = Compactor(
        sst_dir,
        manifest,
        config=CompactionConfig(
            l0_compaction_trigger=3,
            target_file_size_bytes=200,
            block_size=128,
            restart_interval=4,
        ),
    )
    # Pin snapshot at seq=1 so all versions k1@6, k1@3, k1@1 must stay together
    result = compactor.compact_once(oldest_snapshot_seq=1)
    assert result is not None
    assert len(result.added_files) >= 2

    l1_files = manifest.version_set.files_at(1)
    for prev, nxt in zip(l1_files, l1_files[1:], strict=False):
        assert prev.max_key is not None and nxt.min_key is not None
        assert prev.max_key < nxt.min_key

    # All versions of k1 must reside in the same SSTable
    with SSTableReader.open(sst_dir / sst_filename(l1_files[0].file_id)) as first_reader:
        k1_seqs = [e.seq for e in first_reader.iter_entries() if e.user_key == b"k1"]
        assert k1_seqs == [6, 3, 1]
    manifest.close()


def test_multi_level_auto_compaction_and_trivial_move(tmp_path: Path) -> None:
    db_dir = tmp_path / "leveled-db"
    db = DBEngine(
        db_dir,
        memtable_size_bytes=240,
        fsync_mode=FsyncMode.NONE,
        auto_compact=True,
        l0_compaction_trigger=3,
        l1_max_bytes=1200,
        level_size_multiplier=2,
        target_file_size_bytes=500,
        block_size=256,
        manifest_fsync=False,
    )

    oracle: dict[bytes, bytes] = {}
    for i in range(120):
        k = f"key:{i:04d}".encode()
        v = f"val:{i:04d}:".encode() + b"x" * 40
        db.put(k, v)
        oracle[k] = v

    for i in range(0, 80, 2):
        k = f"key:{i:04d}".encode()
        v = f"upd:{i:04d}:".encode() + b"y" * 35
        db.put(k, v)
        oracle[k] = v

    for i in range(1, 40, 2):
        k = f"key:{i:04d}".encode()
        db.delete(k)
        oracle.pop(k, None)

    db.flush()
    assert db.sstable_count(0) < 3
    assert db.version_set.max_level() is not None
    assert db.version_set.max_level() >= 2

    # L1+ invariant: strictly non-overlapping sorted files at each level
    for lvl in db.version_set.populated_levels():
        if lvl == 0:
            continue
        files = db.version_set.files_at(lvl)
        for prev, nxt in zip(files, files[1:], strict=False):
            assert prev.max_key is not None and nxt.min_key is not None
            assert prev.max_key < nxt.min_key

    assert list(db.scan()) == sorted(oracle.items())
    db.close()

    reopened = DBEngine(db_dir, fsync_mode=FsyncMode.NONE, manifest_fsync=False)
    assert list(reopened.scan()) == sorted(oracle.items())
    reopened.close()

    # Dedicated trivial move check: L1 -> L2 with 0 L2 overlap and existing deeper L3 overlap
    t_sst_dir = tmp_path / "trivial" / "sst"
    t_sst_dir.mkdir(parents=True)
    t_manifest = Manifest(tmp_path / "trivial" / "MANIFEST", fsync=False)
    l1_a = _write_sst(t_sst_dir, 1, 1, [_entry(b"a", b"v1", 10), _entry(b"b", b"v2", 11)])
    l1_b = _write_sst(t_sst_dir, 2, 1, [_entry(b"m", b"v3", 12), _entry(b"n", b"v4", 13)])
    l3_c = _write_sst(t_sst_dir, 3, 3, [_entry(b"a", b"old", 1), _entry(b"z", b"old", 2)])
    t_manifest.append_edit(VersionEdit(added_files=(l1_a, l1_b, l3_c), next_file_id=4))

    t_compactor = Compactor(
        t_sst_dir,
        t_manifest,
        config=CompactionConfig(l1_max_bytes=100, level_size_multiplier=10),
    )
    res = t_compactor.compact_once()
    assert res is not None
    assert res.stats.is_trivial_move
    assert res.added_files[0].file_id == 1
    assert res.added_files[0].level == 2
    assert (t_sst_dir / sst_filename(1)).exists()
    t_manifest.close()


def test_safe_tombstone_dropping_and_snapshot_watermark(tmp_path: Path) -> None:
    # Part A: Tombstones MUST survive L0->L1 when deeper L2 holds the key,
    # and can drop at L0->L1 when Bloom/range proves L2 does not hold the key.
    db_dir = tmp_path / "tomb-db"
    db = DBEngine(
        db_dir,
        memtable_size_bytes=4096,
        fsync_mode=FsyncMode.NONE,
        l0_compaction_trigger=2,
        l1_max_bytes=10 * 1024 * 1024,
        manifest_fsync=False,
    )
    l2_path = db.sst_dir / sst_filename(900)
    SSTableWriter.build(
        l2_path,
        [
            _entry(b"a_in_l2", b"old-a", 1),
            _entry(b"z_in_l2", b"old-z", 2),
        ],
    )
    db._register_sstable(l2_path, level=2)

    # Flush L0 delete for both a_in_l2 (present in L2) and m_not_in_l2 (absent per L2 Bloom)
    db.delete(b"a_in_l2")
    db.delete(b"m_not_in_l2")
    db.put(b"k_live", b"live-val")
    db.flush()
    db.put(b"k_other", b"other-val")
    db.flush()

    stats_l0 = db.maybe_compact()
    assert len(stats_l0) == 1
    assert db.sstable_count(0) == 0
    assert db.sstable_count(1) == 1
    # a_in_l2's old value in L2 must NOT resurrect!
    assert db.get(b"a_in_l2") is None
    assert db.get(b"m_not_in_l2") is None
    assert db.get(b"k_live") == b"live-val"
    # L1 must still carry tombstone for a_in_l2, while m_not_in_l2 was safely dropped via Bloom
    l1_entries = list(db.sstables(1)[0].iter_entries())
    l1_keys = [e.user_key for e in l1_entries]
    assert b"a_in_l2" in l1_keys
    assert b"m_not_in_l2" not in l1_keys

    # Full compact pushes L1 into L2 (bottommost) -> a_in_l2 tombstone & old PUT both dropped
    stats_full = db.compact()
    assert len(stats_full) >= 1
    assert db.get(b"a_in_l2") is None
    l2_keys = [e.user_key for t in db.sstables(2) for e in t.iter_entries()]
    assert b"a_in_l2" not in l2_keys
    assert l2_keys == [b"k_live", b"k_other", b"z_in_l2"]
    db.close()

    # Part B: Active snapshot watermark prevents premature tombstone/version GC
    snap_dir = tmp_path / "snap-db"
    db2 = DBEngine(snap_dir, fsync_mode=FsyncMode.NONE, manifest_fsync=False)
    s1 = db2.put(b"k", b"v1")
    db2.flush()
    s2 = db2.put(b"k", b"v2")
    db2.flush()
    s3 = db2.delete(b"k")
    db2.flush()
    s4 = db2.put(b"k", b"v3")
    db2.flush()
    s5 = db2.delete(b"k")
    db2.flush()

    # Compact with active snapshot watermark at s2
    snap_stats = db2.compact(oldest_snapshot_seq=s2)
    assert snap_stats[0].versions_dropped == 1  # v1 (seq=s1 < s2) dropped
    assert db2.get(b"k", read_seq=s1) is None
    assert db2.get(b"k", read_seq=s2) == b"v2"
    assert db2.get(b"k", read_seq=s3) is None
    assert db2.get(b"k", read_seq=s4) == b"v3"
    assert db2.get(b"k", read_seq=s5) is None
    assert db2.get(b"k") is None

    # Release snapshot and compact again -> everything reclaimed (0 SSTables)
    release_stats = db2.compact(oldest_snapshot_seq=None)
    assert release_stats
    assert db2.sstable_count() == 0
    assert db2.level_bytes() == 0
    assert db2.get(b"k") is None
    db2.close()


def test_space_reclamation_and_no_wal_resurrection_after_full_delete(tmp_path: Path) -> None:
    db_dir = tmp_path / "reclaim-db"
    db = DBEngine(
        db_dir,
        memtable_size_bytes=512,
        fsync_mode=FsyncMode.BATCH,
        manifest_fsync=True,
    )

    live: dict[bytes, bytes] = {}
    for i in range(150):
        k = f"rec:{i:04d}".encode()
        v = f"initial:{i:04d}:".encode() + b"Z" * 160
        db.put(k, v)
        live[k] = v
    db.flush()

    # Overwrite 100 keys with small values and delete 50 keys across multiple flushes
    for i in range(100):
        k = f"rec:{i:04d}".encode()
        v = f"small:{i}".encode()
        db.put(k, v)
        live[k] = v
        if i % 25 == 0:
            db.flush()
    for i in range(100, 150):
        k = f"rec:{i:04d}".encode()
        db.delete(k)
        live.pop(k, None)
        if i % 25 == 0:
            db.flush()
    db.flush()

    peak_bytes = db.level_bytes()
    compact_stats = db.compact()
    assert compact_stats
    reclaimed_bytes = db.level_bytes()
    assert reclaimed_bytes < peak_bytes * 0.4
    assert db.sstable_count(0) == 0
    assert list(db.scan()) == sorted(live.items())

    # Delete all remaining keys, flush, and compact down to 0 bytes
    for k in list(live):
        db.delete(k)
    db.flush()
    final_stats = db.compact()
    assert sum(s.tombstones_dropped for s in final_stats) >= len(live)
    assert db.sstable_count() == 0
    assert db.level_bytes() == 0
    expected_last_seq = db.last_seq
    db.close()

    # Reopen and verify WAL doesn't resurrect compacted/deleted keys even with 0 SSTables
    reopened = DBEngine(db_dir, fsync_mode=FsyncMode.BATCH, manifest_fsync=True)
    assert reopened.sstable_count() == 0
    assert reopened.last_seq == expected_last_seq
    assert list(reopened.scan()) == []
    assert reopened.get(b"rec:0001") is None
    reopened.close()


def test_crash_recovery_during_compaction_and_startup_gc(tmp_path: Path) -> None:
    # Scenario 1: Crash BEFORE MANIFEST commits (orphan output .sst + .tmp + torn MANIFEST tail)
    db_dir = tmp_path / "crash-before-manifest"
    db = DBEngine(db_dir, memtable_size_bytes=256, fsync_mode=FsyncMode.BATCH)
    for i in range(30):
        db.put(f"k:{i:02d}".encode(), f"v1:{i:02d}".encode())
    db.flush()
    expected = list(db.scan())
    live_ids = db.version_set.live_file_ids()
    next_id = db.version_set.next_file_id
    manifest_path = db.manifest_path
    db.close()

    # Leave unreferenced output SSTable + .tmp file + torn MANIFEST edit tail
    orphan_out = db_dir / "sst" / sst_filename(next_id + 5)
    SSTableWriter.build(orphan_out, [_entry(b"k:00", b"corrupt-orphan", 9999)])
    orphan_tmp = db_dir / "sst" / f".{sst_filename(next_id + 6)}.abcd.tmp"
    orphan_tmp.write_bytes(b"incomplete-sst")
    with manifest_path.open("ab") as fh:
        fh.write(b"SMAN\xde\xad\xbe\xef\x01\x00\x05\x00\x00\x00abcde")

    recovered = DBEngine(db_dir, fsync_mode=FsyncMode.BATCH)
    assert recovered.last_manifest_recovery is not None
    assert recovered.last_manifest_recovery.was_truncated
    assert orphan_out in recovered.last_gc_files
    assert orphan_tmp in recovered.last_gc_files
    assert not orphan_out.exists()
    assert not orphan_tmp.exists()
    assert recovered.version_set.live_file_ids() == live_ids
    assert list(recovered.scan()) == expected
    recovered.close()

    # Scenario 2: Crash AFTER MANIFEST commits, BEFORE old input .sst files are unlinked
    db2_dir = tmp_path / "crash-after-manifest"
    db2 = DBEngine(db2_dir, memtable_size_bytes=200, fsync_mode=FsyncMode.NONE)
    for i in range(40):
        db2.put(f"x:{i:02d}".encode(), f"val:{i:02d}".encode())
    db2.flush()
    old_ids = db2.version_set.live_file_ids()
    assert len(old_ids) >= 2
    expected2 = list(db2.scan())
    db2.close()

    # Run Compactor directly with unlink_deleted=False to simulate crash right after MANIFEST fsync
    m2 = Manifest.open(db2_dir / "MANIFEST")
    c2 = Compactor(db2_dir / "sst", m2)
    c2_res = c2.compact_range(unlink_deleted=False)
    assert c2_res
    new_ids = m2.version_set.live_file_ids()
    assert new_ids.isdisjoint(old_ids)
    for old_id in old_ids:
        assert (db2_dir / "sst" / sst_filename(old_id)).exists()
    m2.close()

    reopened2 = DBEngine(db2_dir, fsync_mode=FsyncMode.NONE)
    gc_ids = {int(p.stem) for p in reopened2.last_gc_files if p.suffix == ".sst"}
    assert gc_ids == old_ids
    for old_id in old_ids:
        assert not (db2_dir / "sst" / sst_filename(old_id)).exists()
    assert reopened2.version_set.live_file_ids() == new_ids
    assert list(reopened2.scan()) == expected2
    reopened2.close()

    # Standalone gc_orphaned_sstables on missing dir is a no-op
    assert gc_orphaned_sstables(tmp_path / "nonexistent-sst-dir", set()) == ()


def test_active_scan_iterator_survives_compaction_and_randomized_oracle(tmp_path: Path) -> None:
    db_dir = tmp_path / "scan-compact-db"
    db = DBEngine(db_dir, memtable_size_bytes=180, fsync_mode=FsyncMode.NONE)
    oracle: dict[bytes, bytes] = {}
    for i in range(40):
        k = f"s:{i:03d}".encode()
        v = f"v:{i:03d}".encode()
        db.put(k, v)
        oracle[k] = v
    db.flush()
    assert db.sstable_count(0) >= 3

    scan_it = db.scan()
    first = next(scan_it)
    assert first == (b"s:000", b"v:000")

    # Compact everything while scan_it is mid-iteration; old L0 files get unlinked
    stats = db.compact()
    assert stats
    assert db.sstable_count(0) == 0

    rest = list(scan_it)
    assert [first, *rest] == sorted(oracle.items())
    scan_it.close()

    # Randomized fuzz model with auto-compaction + manual compactions + reopens
    rng = random.Random(20261221)
    fuzz_dir = tmp_path / "fuzz-compact"
    keys = [f"k{idx:02d}".encode() for idx in range(30)]
    model: dict[bytes, bytes | None] = {}

    fdb = DBEngine(
        fuzz_dir,
        memtable_size_bytes=150,
        fsync_mode=FsyncMode.NONE,
        auto_compact=True,
        l0_compaction_trigger=3,
        l1_max_bytes=800,
        level_size_multiplier=2,
        target_file_size_bytes=400,
        manifest_fsync=False,
    )
    for step in range(250):
        r = rng.random()
        if r < 0.55:
            k = rng.choice(keys)
            v = f"val-{step}-{rng.randint(0, 999)}".encode()
            fdb.put(k, v)
            model[k] = v
        elif r < 0.80:
            k = rng.choice(keys)
            fdb.delete(k)
            model[k] = None
        else:
            batch = WriteBatch()
            for _ in range(rng.randint(1, 4)):
                k = rng.choice(keys)
                if rng.random() < 0.7:
                    v = f"bv-{step}-{rng.randint(0, 999)}".encode()
                    batch.put(k, v)
                    model[k] = v
                else:
                    batch.delete(k)
                    model[k] = None
            fdb.write_batch(batch)

        if step % 31 == 0:
            fdb.flush()
        if step % 67 == 0:
            fdb.compact()
        if step % 59 == 0:
            fdb.close()
            fdb = DBEngine(
                fuzz_dir,
                memtable_size_bytes=150,
                fsync_mode=FsyncMode.NONE,
                auto_compact=True,
                l0_compaction_trigger=3,
                l1_max_bytes=800,
                level_size_multiplier=2,
                target_file_size_bytes=400,
                manifest_fsync=False,
            )

        assert list(fdb.scan()) == sorted(
            (k, v) for k, v in model.items() if v is not None
        )
        probe = rng.choice(keys)
        assert fdb.get(probe) == model.get(probe)

    fdb.close()
    db.close()
