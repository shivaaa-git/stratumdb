"""Crash fault-injection suite for WAL, MANIFEST, SSTables, compaction, and MVCC."""

from __future__ import annotations

import random
from pathlib import Path

import pytest

from stratumdb import (
    DBEngine,
    FileMetaData,
    FsyncMode,
    InternalKey,
    Manifest,
    ManifestCorruptionError,
    MemTableEntry,
    OpType,
    SSTableChecksumError,
    SSTableWriter,
    VersionEdit,
    WALCorruptionError,
    WriteBatch,
)
from stratumdb.compactor import sst_filename
from stratumdb.manifest import MANIFEST_HEADER_SIZE
from stratumdb.wal import WAL_HEADER_SIZE, WriteAheadLog


def _entry(key: bytes, val: bytes, seq: int, op: OpType = OpType.PUT) -> MemTableEntry:
    return MemTableEntry(key=InternalKey(user_key=key, seq=seq, op_type=op), value=val)


def _measure_wal_single_frame(key: bytes, val: bytes, seq: int) -> bytes:
    """Serialize one valid WAL frame using a temporary WAL instance."""
    import tempfile

    with tempfile.TemporaryDirectory() as td, WriteAheadLog(td, fsync_mode=FsyncMode.NONE) as w:
        w.put(key, val, seq=seq)
        return w.current_segment_path.read_bytes()


def _measure_wal_batch_frames(entries: list[MemTableEntry]) -> bytes:
    """Serialize a bracketed WAL batch using a temporary WAL instance."""
    import tempfile

    with tempfile.TemporaryDirectory() as td, WriteAheadLog(td, fsync_mode=FsyncMode.NONE) as w:
        w.write_batch(entries)
        return w.current_segment_path.read_bytes()


def test_crash_truncated_wal_single_and_batch_tail_across_flushes(
    tmp_path: Path,
) -> None:
    base_dir = tmp_path / "base"
    db = DBEngine(base_dir, memtable_size_bytes=220, fsync_mode=FsyncMode.BATCH)
    for i in range(25):
        db.put(f"k:{i:02d}".encode(), f"v1:{i:02d}-payload".encode())
    db.flush()
    db.write_batch(WriteBatch().put(b"k:00", b"v2:00").delete(b"k:01").put(b"live", b"yes"))
    expected_scan = list(db.scan())
    expected_seq = db.last_seq
    db.close()

    # Probe exact byte lengths for an uncommitted single record and an uncommitted batch
    single_frame = _measure_wal_single_frame(b"torn-single", b"lost-value", expected_seq + 1)
    batch_frames = _measure_wal_batch_frames(
        [
            _entry(b"k:00", b"corrupt-overwrite", expected_seq + 1),
            _entry(b"batch-a", b"drop-a", expected_seq + 2),
            _entry(b"batch-b", b"drop-b", expected_seq + 3),
        ]
    )

    wal_segs = sorted((base_dir / "wal").glob("*.wal"))
    assert wal_segs
    active_seg_name = wal_segs[-1].name
    base_wal_bytes = wal_segs[-1].read_bytes()

    # Representative byte-boundary truncations of a single trailing WAL record
    single_cuts = sorted(
        {
            1,
            3,
            WAL_HEADER_SIZE - 1,
            WAL_HEADER_SIZE,
            WAL_HEADER_SIZE + 4,
            len(single_frame) - 1,
        }
    )
    for cut in single_cuts:
        case_dir = tmp_path / f"single_cut_{cut}"
        case_dir.mkdir()
        for sub in ("wal", "sst"):
            (case_dir / sub).mkdir()
        for p in (base_dir / "sst").iterdir():
            (case_dir / "sst" / p.name).write_bytes(p.read_bytes())
        (case_dir / "MANIFEST").write_bytes((base_dir / "MANIFEST").read_bytes())
        for p in wal_segs[:-1]:
            (case_dir / "wal" / p.name).write_bytes(p.read_bytes())
        (case_dir / "wal" / active_seg_name).write_bytes(
            base_wal_bytes + single_frame[:cut]
        )

        with pytest.raises(WALCorruptionError):
            DBEngine(case_dir, strict_wal_recovery=True)

        with DBEngine(case_dir, strict_wal_recovery=False) as recovered:
            assert recovered.last_recovery is not None
            assert recovered.last_recovery.truncated_bytes == cut
            assert recovered.last_seq == expected_seq
            assert list(recovered.scan()) == expected_scan
            assert recovered.get(b"torn-single") is None
            s_next = recovered.put(b"post-crash", b"ok")
            assert s_next == expected_seq + 1

        with DBEngine(case_dir, strict_wal_recovery=True) as reopened:
            assert reopened.get(b"post-crash") == b"ok"

    # Torn WriteBatch cuts (including all items written but missing BATCH_COMMIT)
    batch_cuts = sorted(
        {
            1,
            WAL_HEADER_SIZE,
            WAL_HEADER_SIZE + 4,
            len(batch_frames) // 2,
            len(batch_frames) - WAL_HEADER_SIZE,  # missing entire BATCH_COMMIT
            len(batch_frames) - 1,  # partial BATCH_COMMIT
        }
    )
    for cut in batch_cuts:
        case_dir = tmp_path / f"batch_cut_{cut}"
        case_dir.mkdir()
        for sub in ("wal", "sst"):
            (case_dir / sub).mkdir()
        for p in (base_dir / "sst").iterdir():
            (case_dir / "sst" / p.name).write_bytes(p.read_bytes())
        (case_dir / "MANIFEST").write_bytes((base_dir / "MANIFEST").read_bytes())
        for p in wal_segs[:-1]:
            (case_dir / "wal" / p.name).write_bytes(p.read_bytes())
        (case_dir / "wal" / active_seg_name).write_bytes(
            base_wal_bytes + batch_frames[:cut]
        )

        with DBEngine(case_dir, strict_wal_recovery=False) as recovered:
            assert recovered.last_recovery is not None
            assert recovered.last_recovery.truncated_bytes == cut
            assert recovered.last_seq == expected_seq
            assert list(recovered.scan()) == expected_scan
            assert recovered.get(b"k:00") == b"v2:00"
            assert recovered.get(b"batch-a") is None
            assert recovered.get(b"batch-b") is None


def test_crash_wal_bitflips_inflated_lengths_and_zero_padded_extents(
    tmp_path: Path,
) -> None:
    db_dir = tmp_path / "wal-anomalies"
    with DBEngine(db_dir, wal_max_segment_bytes=120, fsync_mode=FsyncMode.BATCH) as db:
        for i in range(10):
            db.put(f"key-{i:02d}".encode(), f"value-{i:02d}".encode())
        expected = list(db.scan())
        expected_seq = db.last_seq

    wal_segs = sorted((db_dir / "wal").glob("*.wal"))
    assert len(wal_segs) >= 2
    last_seg = wal_segs[-1]
    clean_last = last_seg.read_bytes()

    # 1. Zero-padded preallocated extent at tail
    last_seg.write_bytes(clean_last + b"\x00" * 2048)
    with pytest.raises(WALCorruptionError):
        DBEngine(db_dir, strict_wal_recovery=True)
    with DBEngine(db_dir, strict_wal_recovery=False) as db_zero:
        assert db_zero.last_recovery is not None
        assert db_zero.last_recovery.truncated_bytes == 2048
        assert list(db_zero.scan()) == expected
        assert db_zero.last_seq == expected_seq

    # 2. Trailing frame with huge bitflipped key_len (must NOT attempt 2 GiB read / OOM)
    tail_frame = bytearray(_measure_wal_single_frame(b"ghost", b"data", expected_seq + 1))
    tail_frame[17:21] = b"\xff\xff\xff\x7f"  # ~2 GiB key_len
    last_seg.write_bytes(clean_last + bytes(tail_frame))
    with pytest.raises(WALCorruptionError):
        DBEngine(db_dir, strict_wal_recovery=True)
    with DBEngine(db_dir, strict_wal_recovery=False) as db_oom_safe:
        assert db_oom_safe.last_recovery is not None
        assert db_oom_safe.last_recovery.truncated_bytes == len(tail_frame)
        assert list(db_oom_safe.scan()) == expected
        assert db_oom_safe.get(b"ghost") is None


def test_crash_truncated_and_corrupted_manifest_anomalies(tmp_path: Path) -> None:
    db_dir = tmp_path / "manifest-faults"
    with DBEngine(
        db_dir,
        memtable_size_bytes=200,
        fsync_mode=FsyncMode.BATCH,
        l0_compaction_trigger=3,
    ) as db:
        for i in range(45):
            db.put(f"m:{i:03d}".encode(), f"v:{i:03d}-abcdef".encode())
        db.flush()
        db.compact()
        expected_scan = list(db.scan())
        expected_live_ids = db.version_set.live_file_ids()
        expected_next_id = db.version_set.next_file_id
        expected_last_seq = db.last_seq
        sample_file = db.version_set.all_files()[0]

    manifest_path = db_dir / "MANIFEST"
    clean_manifest = manifest_path.read_bytes()

    # Craft a realistic valid VersionEdit frame against a copy of the live MANIFEST
    probe_path = tmp_path / "probe_manifest"
    probe_path.write_bytes(clean_manifest)
    probe_manifest = Manifest.open(probe_path, fsync=False)
    probe_manifest.append_edit(
        VersionEdit(
            added_files=(
                FileMetaData(
                    level=sample_file.level,
                    file_id=expected_next_id + 10,
                    file_size=4096,
                    entry_count=20,
                    min_key=b"m:000",
                    max_key=b"m:044",
                    min_seq=1,
                    max_seq=expected_last_seq + 5,
                ),
            ),
            deleted_files=((sample_file.level, sample_file.file_id),),
            next_file_id=expected_next_id + 11,
            last_seq=expected_last_seq + 5,
            compact_pointers=((1, b"m:044"),),
        )
    )
    extra_edit_frame = probe_path.read_bytes()[len(clean_manifest) :]
    probe_manifest.close()

    cuts = sorted(
        {
            1,
            8,
            MANIFEST_HEADER_SIZE - 1,
            MANIFEST_HEADER_SIZE,
            MANIFEST_HEADER_SIZE + 12,
            len(extra_edit_frame) // 2,
            len(extra_edit_frame) - 1,
        }
    )
    for cut in cuts:
        manifest_path.write_bytes(clean_manifest + extra_edit_frame[:cut])
        stale_tmp = db_dir / ".MANIFEST.crash.tmp"
        stale_tmp.write_bytes(b"half-checkpoint")

        with pytest.raises(ManifestCorruptionError):
            DBEngine(db_dir, strict_manifest_recovery=True)
        assert manifest_path.stat().st_size == len(clean_manifest) + cut

        with DBEngine(db_dir, strict_manifest_recovery=False) as recovered:
            assert not stale_tmp.exists()
            assert recovered.last_manifest_recovery is not None
            assert recovered.last_manifest_recovery.was_truncated
            assert recovered.last_manifest_recovery.truncated_bytes == cut
            assert recovered.version_set.live_file_ids() == expected_live_ids
            assert recovered.version_set.next_file_id == expected_next_id
            assert list(recovered.scan()) == expected_scan

    # Corrupt MANIFEST CRC / inflated payload_len / zero-padded tail
    bad_crc_frame = bytearray(extra_edit_frame)
    bad_crc_frame[4] ^= 0xFF
    bad_len_frame = bytearray(extra_edit_frame)
    bad_len_frame[10:14] = b"\xff\xff\xff\x7f"

    for idx, suffix_bytes in enumerate(
        (bytes(bad_crc_frame), bytes(bad_len_frame), b"\x00" * 512)
    ):
        manifest_path.write_bytes(clean_manifest + suffix_bytes)
        with pytest.raises(ManifestCorruptionError):
            DBEngine(db_dir, strict_manifest_recovery=True)
        with DBEngine(db_dir, strict_manifest_recovery=False) as recovered:
            assert recovered.last_manifest_recovery is not None
            assert recovered.last_manifest_recovery.was_truncated
            assert recovered.last_manifest_recovery.truncated_bytes == len(suffix_bytes)
            assert manifest_path.stat().st_size == len(clean_manifest)
            assert list(recovered.scan()) == expected_scan
            new_key = f"m:repair-{idx}".encode()
            recovered.put(new_key, b"after-manifest-repair")
            recovered.flush()
            expected_scan.append((new_key, b"after-manifest-repair"))
            expected_scan.sort()
            clean_manifest = manifest_path.read_bytes()

    with DBEngine(db_dir, strict_manifest_recovery=True) as final_check:
        assert final_check.get(b"m:repair-0") == b"after-manifest-repair"
        assert final_check.get(b"m:repair-2") == b"after-manifest-repair"


def test_crash_partial_initial_manifest_recovers_from_wal_and_cleans_orphans(
    tmp_path: Path,
) -> None:
    db_dir = tmp_path / "partial-initial-manifest"
    with DBEngine(db_dir, fsync_mode=FsyncMode.BATCH, auto_flush=False) as db:
        db.put(b"a", b"1")
        db.put(b"b", b"2")
        db.write_batch(WriteBatch().put(b"c", b"3").delete(b"a"))
        expected = list(db.scan())
        expected_seq = db.last_seq

    # Simulate crash while writing first MANIFEST edit + orphan uncommitted SSTable
    manifest_path = db_dir / "MANIFEST"
    manifest_path.write_bytes(b"SMAN\x00\x00\x00\x00\x01\x00")
    orphan_sst = db_dir / "sst" / sst_filename(1)
    SSTableWriter.build(orphan_sst, [_entry(b"orphan", b"bad", 999)])

    with pytest.raises(ManifestCorruptionError):
        DBEngine(db_dir, strict_manifest_recovery=True)

    with DBEngine(db_dir, strict_manifest_recovery=False) as recovered:
        assert recovered.last_manifest_recovery is not None
        assert recovered.last_manifest_recovery.was_truncated
        assert orphan_sst in recovered.last_gc_files
        assert not orphan_sst.exists()
        assert recovered.last_seq == expected_seq
        assert list(recovered.scan()) == expected
        assert recovered.get(b"orphan") is None


def test_fault_injection_mid_flush_stages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Stage A: Crash after SSTable written, while MANIFEST edit fails with partial torn bytes
    db_dir = tmp_path / "flush-manifest-crash"
    db = DBEngine(db_dir, memtable_size_bytes=4096, fsync_mode=FsyncMode.BATCH)
    db.put(b"k1", b"v1")
    db.put(b"k2", b"v2")

    assert db._manifest is not None
    orig_append_edit = db._manifest.append_edit

    def crash_on_flush_manifest(edit: VersionEdit) -> object:
        with db.manifest_path.open("ab") as fh:
            fh.write(b"SMAN\x12\x34\x56\x78\x01")
        raise OSError("Simulated power loss during MANIFEST append")

    monkeypatch.setattr(db._manifest, "append_edit", crash_on_flush_manifest)
    with pytest.raises(OSError, match="Simulated power loss"):
        db.flush()

    monkeypatch.setattr(db._manifest, "append_edit", orig_append_edit)
    # In-memory immutable memtable still serves reads while open
    assert db.get(b"k1") == b"v1"
    assert db.get(b"k2") == b"v2"
    db.close()

    with DBEngine(db_dir, fsync_mode=FsyncMode.BATCH) as reopened:
        assert reopened.last_manifest_recovery is not None
        assert reopened.last_manifest_recovery.was_truncated
        assert reopened.sstable_count() == 0
        assert reopened.get(b"k1") == b"v1"
        assert reopened.get(b"k2") == b"v2"
        reopened.flush()
        assert reopened.sstable_count() == 1

    # Stage B: Crash after MANIFEST commits flush, BEFORE WAL segment pruning
    db2_dir = tmp_path / "flush-wal-prune-crash"
    db2 = DBEngine(db2_dir, memtable_size_bytes=4096, fsync_mode=FsyncMode.BATCH)
    db2.put(b"x1", b"val1")
    db2.delete(b"x1")
    db2.put(b"x2", b"val2")
    assert db2._wal is not None

    def fail_wal_delete(segment_id: int) -> list[Path]:
        raise OSError("Simulated crash before WAL delete")

    monkeypatch.setattr(db2._wal, "delete_segments_before", fail_wal_delete)
    with pytest.raises(OSError, match="Simulated crash before WAL delete"):
        db2.flush()
    db2.close()

    # Reopen must NOT resurrect deleted x1 or fail on duplicate InternalKeys
    with DBEngine(db2_dir, fsync_mode=FsyncMode.BATCH) as reopened2:
        assert reopened2.get(b"x1") is None
        assert reopened2.get(b"x2") == b"val2"
        assert list(reopened2.scan()) == [(b"x2", b"val2")]


def test_fault_injection_mid_compaction_stages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_dir = tmp_path / "compact-crash"
    db = DBEngine(db_dir, memtable_size_bytes=180, fsync_mode=FsyncMode.BATCH)
    expected: dict[bytes, bytes] = {}
    for i in range(40):
        k = f"ck:{i:03d}".encode()
        v = f"v1:{i:03d}".encode()
        db.put(k, v)
        expected[k] = v
    for i in range(0, 20, 2):
        k = f"ck:{i:03d}".encode()
        v = f"v2:{i:03d}".encode()
        db.put(k, v)
        expected[k] = v
    for i in range(1, 20, 2):
        k = f"ck:{i:03d}".encode()
        db.delete(k)
        expected.pop(k, None)
    db.flush()
    pre_live_ids = db.version_set.live_file_ids()
    assert len(pre_live_ids) >= 3

    assert db._manifest is not None

    def crash_on_compact_manifest(edit: VersionEdit) -> object:
        # Leave partial torn frame in MANIFEST after compaction output SSTables exist
        with db.manifest_path.open("ab") as fh:
            fh.write(b"SMAN\xde\xad\xbe\xef\x01\x00\x20\x00\x00\x00partial")
        raise OSError("Simulated crash writing compaction MANIFEST edit")

    monkeypatch.setattr(db._manifest, "append_edit", crash_on_compact_manifest)
    with pytest.raises(OSError, match="Simulated crash"):
        db.compact(flush=False)
    db.close()

    with DBEngine(db_dir, fsync_mode=FsyncMode.BATCH) as recovered:
        assert recovered.last_manifest_recovery is not None
        assert recovered.last_manifest_recovery.was_truncated
        assert recovered.version_set.live_file_ids() == pre_live_ids
        assert list(recovered.scan()) == sorted(expected.items())

        # Retry compaction now succeeds cleanly
        recovered.compact()
        assert recovered.sstable_count(0) == 0
        assert list(recovered.scan()) == sorted(expected.items())


def test_fault_injection_mvcc_tx_commit_and_sstable_corruption_detection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_dir = tmp_path / "tx-and-sst-faults"
    db = DBEngine(db_dir, fsync_mode=FsyncMode.BATCH)
    db.put(b"acct:1", b"100")
    db.put(b"acct:2", b"200")
    db.flush()

    # Fault inside WAL.write_batch while committing an MVCC transaction (leaving torn WAL batch)
    tx = db.begin_tx()
    tx.put(b"acct:1", b"50")
    tx.put(b"acct:2", b"250")
    tx.put(b"acct:3", b"new-orphan")

    assert db._wal is not None
    torn_batch = _measure_wal_batch_frames(
        [
            _entry(b"acct:1", b"50", 99),
            _entry(b"acct:2", b"250", 100),
            _entry(b"acct:3", b"new-orphan", 101),
        ]
    )

    def crash_wal_batch(entries: object) -> int:
        assert db._wal is not None
        with db._wal.current_segment_path.open("ab") as fh:
            fh.write(torn_batch[:-4])  # torn BATCH_COMMIT
        raise OSError("Simulated power loss during tx WAL batch write")

    monkeypatch.setattr(db._wal, "write_batch", crash_wal_batch)
    with pytest.raises(OSError, match="Simulated power loss"):
        tx.commit()

    assert tx.is_aborted
    assert db.get(b"acct:1") == b"100"
    assert db.get(b"acct:2") == b"200"
    assert db.get(b"acct:3") is None
    db.close()

    with DBEngine(db_dir, fsync_mode=FsyncMode.BATCH) as reopened:
        assert reopened.last_recovery is not None
        assert reopened.last_recovery.truncated_bytes == len(torn_batch) - 4
        assert reopened.get(b"acct:1") == b"100"
        assert reopened.get(b"acct:2") == b"200"
        assert reopened.get(b"acct:3") is None

    # Corrupt live SSTable data block byte -> fails loudly on open(verify) and on read
    sst_files = sorted((db_dir / "sst").glob("*.sst"))
    assert len(sst_files) == 1
    sst_path = sst_files[0]
    raw_sst = bytearray(sst_path.read_bytes())
    raw_sst[2] ^= 0xFF
    sst_path.write_bytes(bytes(raw_sst))

    with pytest.raises(SSTableChecksumError):
        DBEngine(db_dir, verify_sstables_on_open=True)

    with (
        DBEngine(db_dir, verify_sstables_on_open=False) as db_corrupt,
        pytest.raises(SSTableChecksumError),
    ):
        db_corrupt.get(b"acct:1")

    # Missing SSTable referenced by MANIFEST fails loudly
    sst_path.unlink()
    with pytest.raises(FileNotFoundError):
        DBEngine(db_dir)


def test_randomized_multi_cycle_power_loss_fault_matrix(tmp_path: Path) -> None:
    rng = random.Random(20261223)
    db_dir = tmp_path / "chaos-db"
    keys = [f"key:{i:03d}".encode() for i in range(40)]
    model: dict[bytes, bytes | None] = {}

    db = DBEngine(
        db_dir,
        memtable_size_bytes=200,
        fsync_mode=FsyncMode.BATCH,
        auto_compact=True,
        l0_compaction_trigger=3,
        l1_max_bytes=700,
        level_size_multiplier=2,
        target_file_size_bytes=350,
    )

    for cycle in range(12):
        # Execute mixed single puts, deletes, batches, and MVCC transactions
        for step in range(20):
            r = rng.random()
            if r < 0.45:
                k = rng.choice(keys)
                v = f"c{cycle}-s{step}-{rng.randint(0, 999)}".encode()
                db.put(k, v)
                model[k] = v
            elif r < 0.65:
                k = rng.choice(keys)
                db.delete(k)
                model[k] = None
            elif r < 0.85:
                batch = WriteBatch()
                for _ in range(rng.randint(1, 3)):
                    k = rng.choice(keys)
                    if rng.random() < 0.7:
                        v = f"bc{cycle}-s{step}".encode()
                        batch.put(k, v)
                        model[k] = v
                    else:
                        batch.delete(k)
                        model[k] = None
                db.write_batch(batch)
            else:
                tx = db.begin_tx()
                k = rng.choice(keys)
                v = f"tx{cycle}-s{step}".encode()
                tx.put(k, v)
                if rng.random() < 0.7:
                    tx.commit()
                    model[k] = v
                else:
                    tx.rollback()

        if cycle % 3 == 0:
            db.flush()
        if cycle % 4 == 0:
            db.compact()

        next_fid = db.version_set.next_file_id
        cur_seq = db.last_seq
        db.close()

        # Inject a random combination of WAL / MANIFEST / SSTable crash anomalies
        if rng.random() < 0.85:
            wal_segs = sorted((db_dir / "wal").glob("*.wal"))
            if wal_segs:
                torn_tail = _measure_wal_batch_frames(
                    [
                        _entry(b"key:000", b"NEVER-COMMITTED", cur_seq + 1),
                        _entry(b"never-key", b"NEVER-SEEN", cur_seq + 2),
                    ]
                )
                cut = rng.randint(1, len(torn_tail) - 1)
                with wal_segs[-1].open("ab") as fh:
                    fh.write(torn_tail[:cut])

        if rng.random() < 0.85:
            manifest_path = db_dir / "MANIFEST"
            torn_manifest = b"SMAN\xba\xad\xf0\x0d\x01\x00\x18\x00\x00\x00half"
            with manifest_path.open("ab") as fh:
                fh.write(torn_manifest[: rng.randint(1, len(torn_manifest))])

        if rng.random() < 0.75:
            orphan = db_dir / "sst" / sst_filename(next_fid + 20)
            SSTableWriter.build(orphan, [_entry(b"key:001", b"orphan-data", cur_seq + 50)])
            stale_tmp = db_dir / "sst" / f".{sst_filename(next_fid + 21)}.tmp"
            stale_tmp.write_bytes(b"stale-tmp-bytes")

        db = DBEngine(
            db_dir,
            memtable_size_bytes=200,
            fsync_mode=FsyncMode.BATCH,
            auto_compact=True,
            l0_compaction_trigger=3,
            l1_max_bytes=700,
            level_size_multiplier=2,
            target_file_size_bytes=350,
            strict_wal_recovery=False,
            strict_manifest_recovery=False,
        )

        expected = sorted((k, v) for k, v in model.items() if v is not None)
        assert list(db.scan()) == expected
        assert db.get(b"never-key") is None
        for probe in rng.sample(keys, k=10):
            assert db.get(probe) == model.get(probe)

    db.close()


def test_crash_rotated_wal_midsegment_and_post_checkpoint_manifest(
    tmp_path: Path,
) -> None:
    # Part A: Corruption inside an earlier rotated WAL segment truncates tail segments cleanly
    wal_db = tmp_path / "rotated-wal-db"
    with DBEngine(
        wal_db,
        wal_max_segment_bytes=75,
        fsync_mode=FsyncMode.BATCH,
        auto_flush=False,
    ) as db:
        for i in range(1, 10):
            db.put(f"rk:{i:02d}".encode(), f"rv:{i:02d}".encode())

    segs = sorted((wal_db / "wal").glob("*.wal"))
    assert len(segs) >= 3
    seg0_bytes = bytearray(segs[0].read_bytes())
    seg0_bytes[WAL_HEADER_SIZE] ^= 0xFF
    segs[0].write_bytes(bytes(seg0_bytes))

    with pytest.raises(WALCorruptionError):
        DBEngine(wal_db, strict_wal_recovery=True)

    with DBEngine(wal_db, strict_wal_recovery=False) as repaired:
        assert repaired.last_recovery is not None
        assert repaired.last_recovery.truncated_bytes > 0
        assert repaired.last_seq == 0
        assert list(repaired.scan()) == []
        remaining_segs = sorted((wal_db / "wal").glob("*.wal"))
        assert len(remaining_segs) == 1
        repaired.put(b"fresh-after-repair", b"v1")

    with DBEngine(wal_db, strict_wal_recovery=True) as verified:
        assert list(verified.scan()) == [(b"fresh-after-repair", b"v1")]

    # Part B: MANIFEST checkpoint followed by truncated tail recovers intact checkpoint
    ckpt_db = tmp_path / "ckpt-manifest-db"
    with DBEngine(
        ckpt_db,
        memtable_size_bytes=180,
        fsync_mode=FsyncMode.BATCH,
    ) as db:
        for i in range(24):
            db.put(f"ck:{i:02d}".encode(), f"cv:{i:02d}-payload".encode())
        db.flush()
        db.compact()
        expected = list(db.scan())
        db.manifest.checkpoint()
        assert db.manifest.edit_count == 1

    manifest_path = ckpt_db / "MANIFEST"
    ckpt_len = manifest_path.stat().st_size
    with manifest_path.open("ab") as fh:
        fh.write(b"SMAN\x11\x22\x33\x44\x01\x00\x08")

    with pytest.raises(ManifestCorruptionError):
        DBEngine(ckpt_db, strict_manifest_recovery=True)

    with DBEngine(ckpt_db, strict_manifest_recovery=False) as reopened:
        assert reopened.last_manifest_recovery is not None
        assert reopened.last_manifest_recovery.was_truncated
        assert manifest_path.stat().st_size == ckpt_len
        assert list(reopened.scan()) == expected
