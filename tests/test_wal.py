"""Comprehensive unit, corruption, and crash-recovery tests for WriteAheadLog."""

from __future__ import annotations

import os
import random
import struct
from pathlib import Path

import pytest

from stratumdb.memtable import SkipListMemTable
from stratumdb.types import MAX_SEQ, InternalKey, MemTableEntry, OpType
from stratumdb.wal import (
    WAL_HEADER_SIZE,
    WAL_HEADER_STRUCT,
    WAL_MAGIC,
    FsyncMode,
    WALCorruptionError,
    WriteAheadLog,
)


def _entry(key: bytes, val: bytes, seq: int, op: OpType = OpType.PUT) -> MemTableEntry:
    return MemTableEntry(key=InternalKey(user_key=key, seq=seq, op_type=op), value=val)


def test_wal_constructor_and_argument_validation(tmp_path: Path) -> None:
    with pytest.raises(TypeError):
        WriteAheadLog(tmp_path, fsync_mode=123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="fsync_mode"):
        WriteAheadLog(tmp_path, fsync_mode="invalid")
    with pytest.raises(TypeError):
        WriteAheadLog(tmp_path, max_segment_bytes=True)
    with pytest.raises(ValueError):
        WriteAheadLog(tmp_path, max_segment_bytes=0)
    with pytest.raises(TypeError):
        WriteAheadLog(tmp_path, sync_batch_size=True)
    with pytest.raises(ValueError):
        WriteAheadLog(tmp_path, sync_batch_size=0)
    with pytest.raises(ValueError):
        WriteAheadLog(tmp_path, initial_next_seq=-1)

    wal = WriteAheadLog(tmp_path)
    assert wal.wal_dir == tmp_path
    assert wal.fsync_mode is FsyncMode.BATCH
    assert wal.max_segment_bytes is not None
    assert wal.current_segment_id == 1
    assert wal.current_segment_path == tmp_path / "000001.wal"
    assert wal.current_segment_size == 0
    assert wal.next_seq == 1
    assert not wal.is_closed

    with pytest.raises(TypeError):
        wal.append("not-an-entry")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        wal.delete_segments_before(True)
    with pytest.raises(ValueError):
        wal.delete_segments_before(-1)
    with pytest.raises(ValueError):
        wal.delete_segments_before(2)

    wal.close()
    wal.close()  # idempotent
    assert wal.is_closed
    with pytest.raises(ValueError, match="closed"):
        wal.put(b"k", b"v")
    with pytest.raises(ValueError, match="closed"):
        wal.recover()


def test_binary_framing_and_boundary_entries(tmp_path: Path) -> None:
    with WriteAheadLog(tmp_path, fsync_mode="always") as wal:
        s1 = wal.put(b"", b"", seq=0)
        s2 = wal.put(b"\x00\xffkey", b"value-bytes", seq=42)
        s3 = wal.delete(b"gone", seq=MAX_SEQ)
        assert (s1, s2, s3) == (0, 42, MAX_SEQ)

        # Explicitly verify first frame binary layout: magic|crc32|seq|op|klen|vlen|key|val
        raw = wal.current_segment_path.read_bytes()
        magic, crc, seq, op, klen, vlen = WAL_HEADER_STRUCT.unpack_from(raw, 0)
        assert magic == WAL_MAGIC
        assert crc != 0
        assert seq == 0
        assert op == int(OpType.PUT)
        assert klen == 0
        assert vlen == 0
        assert len(raw) >= WAL_HEADER_SIZE

        with pytest.raises(ValueError, match="MAX_SEQ"):
            wal.put(b"overflow", b"x")

    with WriteAheadLog(tmp_path) as wal2:
        recovered = wal2.recover()
        assert recovered == [
            _entry(b"", b"", 0, OpType.PUT),
            _entry(b"\x00\xffkey", b"value-bytes", 42, OpType.PUT),
            _entry(b"gone", b"", MAX_SEQ, OpType.DELETE),
        ]
        assert wal2.last_recovery is not None
        assert wal2.last_recovery.records_recovered == 3
        assert wal2.last_recovery.truncated_bytes == 0
        assert wal2.last_recovery.max_seq == MAX_SEQ


def test_fsync_policies_always_batch_and_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sync_calls: list[int] = []
    monkeypatch.setattr(os, "fsync", lambda fd: sync_calls.append(fd))

    # ALWAYS: every append/put/delete and every write_batch triggers fsync
    always_dir = tmp_path / "always"
    with WriteAheadLog(always_dir, fsync_mode=FsyncMode.ALWAYS) as wal:
        assert len(sync_calls) == 0
        wal.put(b"k1", b"v1")
        assert len(sync_calls) == 1
        wal.delete(b"k1")
        assert len(sync_calls) == 2
        wal.write_batch([_entry(b"k2", b"v2", 3), _entry(b"k3", b"v3", 4)])
        assert len(sync_calls) == 3
        assert wal.write_batch([]) == 0
        assert len(sync_calls) == 3
    assert len(sync_calls) == 3  # nothing dirty left at close

    # BATCH: individual puts defer fsync; write_batch, rotate, close, and sync_batch_size sync
    sync_calls.clear()
    batch_dir = tmp_path / "batch"
    with WriteAheadLog(batch_dir, fsync_mode="batch", sync_batch_size=3) as wal:
        wal.put(b"a", b"1")
        wal.put(b"b", b"2")
        assert len(sync_calls) == 0
        wal.put(b"c", b"3")  # hits sync_batch_size=3
        assert len(sync_calls) == 1

        wal.write_batch([_entry(b"d", b"4", 4), _entry(b"e", b"5", 5)])
        assert len(sync_calls) == 2

        wal.put(b"f", b"6")
        assert len(sync_calls) == 2
        wal.rotate()  # flushes & fsyncs dirty old segment
        assert len(sync_calls) == 3

        wal.put(b"g", b"7")
        assert len(sync_calls) == 3
    assert len(sync_calls) == 4  # close() fsyncs dirty segment

    # NONE: no automatic fsync on append, batch, rotate, or close; explicit sync() works
    sync_calls.clear()
    none_dir = tmp_path / "none"
    with WriteAheadLog(none_dir, fsync_mode="none") as wal:
        wal.put(b"x", b"1")
        wal.write_batch([_entry(b"y", b"2", 2), _entry(b"z", b"3", 3)])
        wal.rotate()
        wal.put(b"w", b"4")
        assert len(sync_calls) == 0
        wal.sync()
        assert len(sync_calls) == 1
        wal.put(b"q", b"5")
    assert len(sync_calls) == 1


def test_batch_validation_failure_writes_nothing(tmp_path: Path) -> None:
    with WriteAheadLog(tmp_path) as wal:
        wal.put(b"ok", b"1", seq=1)
        size_before = wal.current_segment_size
        with pytest.raises(TypeError, match="MemTableEntry"):
            wal.write_batch([_entry(b"k2", b"v2", 2), "bad-item"])  # type: ignore[list-item]
        assert wal.current_segment_size == size_before

    with WriteAheadLog(tmp_path) as wal2:
        assert wal2.recover() == [_entry(b"ok", b"1", 1)]


def test_segment_rotation_oversized_batches_and_cleanup(tmp_path: Path) -> None:
    with WriteAheadLog(tmp_path, fsync_mode="batch", max_segment_bytes=70) as wal:
        # Each small record is ~29 bytes -> 2 fit in 70 bytes, 3rd rotates
        wal.put(b"k1", b"v1")
        wal.put(b"k2", b"v2")
        assert wal.current_segment_id == 1

        wal.put(b"k3", b"v3")
        assert wal.current_segment_id == 2

        # Oversized atomic batch (> max_segment_bytes) goes cleanly into segment 3
        wal.write_batch(
            [
                _entry(b"big1", b"x" * 40, 4),
                _entry(b"big2", b"y" * 40, 5),
            ]
        )
        assert wal.current_segment_id == 3

        # Next write rotates into segment 4
        wal.put(b"k6", b"v6")
        assert wal.current_segment_id == 4
        assert [p.name for p in wal.segments()] == [
            "000001.wal",
            "000002.wal",
            "000003.wal",
            "000004.wal",
        ]

        deleted = wal.delete_segments_before(3)
        assert [p.name for p in deleted] == ["000001.wal", "000002.wal"]
        assert [p.name for p in wal.segments()] == ["000003.wal", "000004.wal"]

    with WriteAheadLog(tmp_path, max_segment_bytes=70) as wal2:
        recovered = wal2.recover()
        assert [(e.user_key, e.seq) for e in recovered] == [
            (b"big1", 4),
            (b"big2", 5),
            (b"k6", 6),
        ]
        assert wal2.next_seq == 7


def test_exhaustive_torn_tail_byte_truncation_single_record(tmp_path: Path) -> None:
    base_entries = [
        _entry(b"alpha", b"v1", 1),
        _entry(b"beta", b"v2", 2),
    ]
    tail_entry = _entry(b"gamma", b"payload-data", 3)

    # Measure exact byte boundaries
    probe_dir = tmp_path / "probe"
    with WriteAheadLog(probe_dir) as probe:
        probe.write_batch(base_entries)
        committed_len = probe.current_segment_size
        tail_bytes = probe.append(tail_entry)
        full_raw = probe.current_segment_path.read_bytes()

    assert len(full_raw) == committed_len + tail_bytes

    # Chop every possible prefix of tail_entry (1 .. tail_bytes - 1 missing bytes)
    for cut in range(1, tail_bytes):
        case_dir = tmp_path / f"cut_{cut}"
        case_dir.mkdir()
        seg_path = case_dir / "000001.wal"
        seg_path.write_bytes(full_raw[:-cut])

        with WriteAheadLog(case_dir) as wal:
            recovered = wal.recover()
            assert recovered == base_entries
            assert wal.last_recovery is not None
            assert wal.last_recovery.truncated_bytes == (tail_bytes - cut)
            assert wal.last_recovery.truncated_segments == (seg_path,)
            assert seg_path.stat().st_size == committed_len
            assert wal.next_seq == 3

            # Append new entry after recovery and confirm persistence
            wal.put(b"delta", b"v3-new")

        with WriteAheadLog(case_dir) as wal_check:
            assert wal_check.recover() == base_entries + [_entry(b"delta", b"v3-new", 3)]


def test_torn_or_uncommitted_batch_is_discarded_atomically(tmp_path: Path) -> None:
    committed_batch = [
        _entry(b"k1", b"v1", 1),
        _entry(b"k2", b"v2", 2),
    ]
    tail_batch = [
        _entry(b"b1", b"1111", 3),
        _entry(b"b2", b"2222", 4),
        _entry(b"b3", b"3333", 5),
    ]

    probe_dir = tmp_path / "probe"
    with WriteAheadLog(probe_dir) as probe:
        probe.write_batch(committed_batch)
        committed_end = probe.current_segment_size
        batch_bytes = probe.write_batch(tail_batch)
        full_raw = probe.current_segment_path.read_bytes()

    # Sample cuts across BATCH_BEGIN, between records, inside records, and inside BATCH_COMMIT
    test_cuts = sorted(
        {
            1,
            WAL_HEADER_SIZE - 1,  # torn BATCH_COMMIT header
            WAL_HEADER_SIZE,  # missing entire BATCH_COMMIT cleanly after all 3 items!
            WAL_HEADER_SIZE + 5,  # mid b3
            batch_bytes // 2,  # mid b2
            batch_bytes - WAL_HEADER_SIZE - 4,  # right after BATCH_BEGIN
            batch_bytes - 1,  # 1 byte of BATCH_BEGIN
        }
    )

    for cut in test_cuts:
        case_dir = tmp_path / f"batch_cut_{cut}"
        case_dir.mkdir()
        seg_path = case_dir / "000001.wal"
        seg_path.write_bytes(full_raw[:-cut])

        with WriteAheadLog(case_dir) as wal:
            recovered = wal.recover()
            assert recovered == committed_batch
            assert seg_path.stat().st_size == committed_end
            assert wal.last_recovery is not None
            assert wal.last_recovery.truncated_bytes == (batch_bytes - cut)


def test_bitflip_corruption_and_zero_padded_tail(tmp_path: Path) -> None:
    committed = [_entry(b"k1", b"val1", 1), _entry(b"k2", b"val2", 2)]
    tail = _entry(b"tail", b"secret-payload", 3)

    base_dir = tmp_path / "base"
    with WriteAheadLog(base_dir) as wal:
        wal.write_batch(committed)
        committed_end = wal.current_segment_size
        tail_size = wal.append(tail)
        clean_bytes = wal.current_segment_path.read_bytes()

    # Flip a bit at representative positions across magic, crc32, seq, op, lengths, key, val
    offsets_to_flip = [
        committed_end + 0,  # magic
        committed_end + 4,  # crc32
        committed_end + 8,  # seq
        committed_end + 16,  # op
        committed_end + 17,  # key_len (inflating length must not OOM!)
        committed_end + 21,  # val_len
        committed_end + WAL_HEADER_SIZE,  # key byte
        len(clean_bytes) - 1,  # last value byte
    ]
    for pos in offsets_to_flip:
        corrupted = bytearray(clean_bytes)
        corrupted[pos] ^= 0x80
        case_dir = tmp_path / f"flip_{pos}"
        case_dir.mkdir()
        seg_path = case_dir / "000001.wal"
        seg_path.write_bytes(bytes(corrupted))

        # strict=True raises without modifying file
        with WriteAheadLog(case_dir) as wal_strict:
            with pytest.raises(WALCorruptionError) as exc_info:
                wal_strict.recover(strict=True)
            assert exc_info.value.segment_path == seg_path
            assert exc_info.value.offset == committed_end
            assert seg_path.stat().st_size == len(clean_bytes)

        # Default strict=False truncates corrupt frame cleanly
        with WriteAheadLog(case_dir) as wal_repair:
            assert wal_repair.recover() == committed
            assert seg_path.stat().st_size == committed_end
            assert wal_repair.last_recovery is not None
            assert wal_repair.last_recovery.truncated_bytes == tail_size

    # Zero-filled preallocated filesystem tail
    zero_dir = tmp_path / "zero_tail"
    zero_dir.mkdir()
    zero_seg = zero_dir / "000001.wal"
    zero_seg.write_bytes(clean_bytes + b"\x00" * 128)
    with WriteAheadLog(zero_dir) as wal_zero:
        assert wal_zero.recover() == committed + [tail]
        assert zero_seg.stat().st_size == len(clean_bytes)
        assert wal_zero.last_recovery is not None
        assert wal_zero.last_recovery.truncated_bytes == 128


def test_rotated_segments_recovery_and_midlog_corruption(tmp_path: Path) -> None:
    seg_dir = tmp_path / "rotated"
    with WriteAheadLog(seg_dir, max_segment_bytes=75) as wal:
        for i in range(1, 10):
            wal.put(f"k{i}".encode(), f"val-{i:03d}".encode(), seq=i)
        segs = wal.segments()
        assert len(segs) >= 3

    # Corrupt tail of the last segment with a bitflip
    last_seg = segs[-1]
    raw_last = bytearray(last_seg.read_bytes())
    raw_last[-2] ^= 0x01
    last_seg.write_bytes(bytes(raw_last))

    with WriteAheadLog(seg_dir, max_segment_bytes=75) as wal2:
        recovered = wal2.recover()
        assert [e.seq for e in recovered] == list(range(1, len(recovered) + 1))
        assert len(recovered) >= 6  # earlier segments fully intact
        assert wal2.last_recovery is not None
        assert wal2.last_recovery.segments_read == len(segs)
        assert wal2.last_recovery.truncated_segments == (last_seg,)

        next_seq = wal2.put(b"after-recover", b"ok")
        assert next_seq == len(recovered) + 1

    # Corrupt an EARLIER sealed segment (segment 1)
    first_seg = segs[0]
    raw_first = bytearray(first_seg.read_bytes())
    raw_first[WAL_HEADER_SIZE] ^= 0xFF  # corrupt key in record 1 of segment 1
    first_seg.write_bytes(bytes(raw_first))

    with WriteAheadLog(seg_dir) as wal_strict:
        with pytest.raises(WALCorruptionError) as exc_info:
            wal_strict.recover(strict=True)
        assert exc_info.value.segment_path == first_seg

    with WriteAheadLog(seg_dir) as wal_prefix:
        prefix = wal_prefix.recover()
        assert prefix == []
        # Trailing segments after the truncation point were cleaned so recovery is idempotent
        assert wal_prefix.segments() == [first_seg]
        assert first_seg.stat().st_size == 0
        wal_prefix.put(b"fresh", b"v1", seq=1)

    with WriteAheadLog(seg_dir) as wal_after:
        assert wal_after.recover() == [_entry(b"fresh", b"v1", 1)]


def test_writing_without_recover_does_not_clobber_unverified_segment(tmp_path: Path) -> None:
    with WriteAheadLog(tmp_path) as wal:
        wal.put(b"k1", b"v1", seq=1)
        seg1 = wal.current_segment_path

    # Append garbage to seg1 simulating unrecovered torn write
    seg1.write_bytes(seg1.read_bytes() + b"\xab\xcd\xef")

    with WriteAheadLog(tmp_path) as wal2:
        wal2.put(b"k2", b"v2", seq=2)
        assert wal2.current_segment_path != seg1
        assert wal2.current_segment_id == 2

    with WriteAheadLog(tmp_path) as wal3:
        # Strict recovery spots seg1 corruption; default repairs seg1
        with pytest.raises(WALCorruptionError):
            wal3.recover(strict=True)
        recovered = wal3.recover()
        assert recovered == [_entry(b"k1", b"v1", 1)]


def test_malformed_control_frames_rejected(tmp_path: Path) -> None:
    # Craft valid CRC32 frame with DELETE op + non-empty value (invalid MemTableEntry)
    body = struct.pack("<QBII", 1, int(OpType.DELETE), 1, 3)
    key = b"k"
    val = b"bad"
    import zlib

    crc = zlib.crc32(val, zlib.crc32(key, zlib.crc32(body))) & 0xFFFFFFFF
    bad_delete = struct.pack("<4sI", WAL_MAGIC, crc) + body + key + val

    seg = tmp_path / "000001.wal"
    seg.write_bytes(bad_delete)

    with WriteAheadLog(tmp_path) as wal:
        with pytest.raises(WALCorruptionError):
            wal.recover(strict=True)
        assert wal.recover() == []
        assert seg.stat().st_size == 0

    # Stray BATCH_COMMIT without BATCH_BEGIN
    body_commit = struct.pack("<QBII", 1, 3, 0, 0)
    crc_commit = zlib.crc32(body_commit) & 0xFFFFFFFF
    seg.write_bytes(struct.pack("<4sI", WAL_MAGIC, crc_commit) + body_commit)
    with WriteAheadLog(tmp_path) as wal2:
        with pytest.raises(WALCorruptionError):
            wal2.recover(strict=True)
        assert wal2.recover() == []
        assert seg.stat().st_size == 0


def test_randomized_wal_crash_recovery_replayed_into_memtable(tmp_path: Path) -> None:
    rng = random.Random(20260401)
    key_space = [f"k{i:02d}".encode() for i in range(15)]
    committed: list[MemTableEntry] = []
    seq = 0

    wal = WriteAheadLog(tmp_path, fsync_mode="batch", max_segment_bytes=220)
    for step in range(80):
        # Record committed byte lengths so we can inject torn tails safely
        if rng.random() < 0.45:
            batch_size = rng.randint(1, 4)
            batch: list[MemTableEntry] = []
            for _ in range(batch_size):
                seq += 1
                k = rng.choice(key_space)
                if rng.random() < 0.75:
                    batch.append(_entry(k, f"v-{seq}".encode(), seq, OpType.PUT))
                else:
                    batch.append(_entry(k, b"", seq, OpType.DELETE))
            wal.write_batch(batch)
            committed.extend(batch)
        else:
            seq += 1
            k = rng.choice(key_space)
            if rng.random() < 0.75:
                e = _entry(k, f"v-{seq}".encode(), seq, OpType.PUT)
            else:
                e = _entry(k, b"", seq, OpType.DELETE)
            wal.append(e)
            committed.append(e)

        # Periodically simulate a crash with an uncommitted torn batch at tail
        if step % 17 == 16:
            wal.close()
            if rng.random() < 0.5:
                # Write an extra batch and tear off its tail
                crash_wal = WriteAheadLog(tmp_path, fsync_mode="none", max_segment_bytes=220)
                assert crash_wal.recover() == committed
                uncommitted = [
                    _entry(b"torn1", b"drop-me", seq + 1, OpType.PUT),
                    _entry(b"torn2", b"drop-me-2", seq + 2, OpType.PUT),
                ]
                written = crash_wal.write_batch(uncommitted)
                seg_path = crash_wal.current_segment_path
                crash_wal.close()
                raw = seg_path.read_bytes()
                cut = rng.randint(1, written - 1)
                seg_path.write_bytes(raw[:-cut])

            wal = WriteAheadLog(tmp_path, fsync_mode="batch", max_segment_bytes=220)
            recovered = wal.recover()
            assert recovered == committed

    wal.close()

    # Final recovery + replay into SkipListMemTable matching oracle state
    with WriteAheadLog(tmp_path) as final_wal:
        final_entries = final_wal.recover()
        assert final_entries == committed

    mem = SkipListMemTable(seed=7)
    for entry in final_entries:
        mem.insert(entry)

    oracle: dict[bytes, bytes | None] = {}
    for entry in committed:
        oracle[entry.user_key] = None if entry.is_tombstone else entry.value

    for k in key_space:
        assert mem.get(k) == oracle.get(k)
