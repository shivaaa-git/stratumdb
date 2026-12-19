"""Comprehensive unit, statistical, MVCC, and corruption tests for BloomFilter and SSTable."""

from __future__ import annotations

import math
import random
from pathlib import Path

import pytest

from stratumdb.bloom import BLOOM_MAGIC, BloomFilter
from stratumdb.memtable import SkipListMemTable
from stratumdb.sstable import (
    BLOCK_TRAILER_SIZE,
    DEFAULT_BLOCK_SIZE,
    FOOTER_SIZE,
    SSTABLE_MAGIC,
    SSTableChecksumError,
    SSTableCorruptionError,
    SSTableReader,
    SSTableWriter,
)
from stratumdb.types import MAX_SEQ, InternalKey, MemTableEntry, OpType


def _entry(key: bytes, val: bytes, seq: int, op: OpType = OpType.PUT) -> MemTableEntry:
    return MemTableEntry(key=InternalKey(user_key=key, seq=seq, op_type=op), value=val)


def test_bloom_filter_validation_and_empty_behavior() -> None:
    with pytest.raises(TypeError):
        BloomFilter(True)
    with pytest.raises(ValueError):
        BloomFilter(-1)
    with pytest.raises(TypeError):
        BloomFilter(10, bits_per_key=True)
    with pytest.raises(ValueError):
        BloomFilter(10, bits_per_key=0)
    with pytest.raises(TypeError):
        BloomFilter.from_fpr(100, false_positive_rate=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        BloomFilter.from_fpr(100, false_positive_rate=0.0)
    with pytest.raises(ValueError):
        BloomFilter.from_fpr(100, false_positive_rate=1.0)
    with pytest.raises(ValueError):
        BloomFilter.from_fpr(100, false_positive_rate=float("nan"))

    empty = BloomFilter(0, bits_per_key=10)
    assert empty.is_empty
    assert empty.num_bits == 0
    assert empty.num_hashes == 0
    assert empty.num_bytes == 0
    assert empty.popcount() == 0
    assert empty.theoretical_fpr() == 0.0
    assert not empty.might_contain(b"anything")
    assert b"anything" not in empty
    assert "anything" not in empty

    with pytest.raises(ValueError, match="zero-capacity"):
        empty.add(b"k")

    restored_empty = BloomFilter.from_bytes(empty.to_bytes())
    assert restored_empty.is_empty
    assert not restored_empty.might_contain(b"anything")


def test_bloom_filter_serialization_and_malformed_bytes() -> None:
    bf = BloomFilter.from_keys([b"", b"\x00\xff", b"alpha", b"alpha", b"beta"], bits_per_key=12)
    assert bf.items_added == 4
    assert bf.bits_per_key == 12
    assert bf.num_hashes == round(12 * math.log(2.0))
    assert b"" in bf
    assert b"\x00\xff" in bf
    assert b"alpha" in bf
    assert b"beta" in bf

    raw = bf.to_bytes()
    assert raw.startswith(BLOOM_MAGIC)
    restored = BloomFilter.from_bytes(raw)
    assert restored.num_bits == bf.num_bits
    assert restored.num_hashes == bf.num_hashes
    assert restored.bits_per_key == bf.bits_per_key
    assert restored.items_added == bf.items_added
    assert restored.popcount() == bf.popcount()
    for key in (b"", b"\x00\xff", b"alpha", b"beta"):
        assert restored.might_contain(key)

    with pytest.raises(ValueError, match="Truncated"):
        BloomFilter.from_bytes(raw[:5])
    with pytest.raises(ValueError, match="magic"):
        BloomFilter.from_bytes(b"NOPE" + raw[4:])
    with pytest.raises(ValueError, match="size mismatch"):
        BloomFilter.from_bytes(raw + b"\x00")


@pytest.mark.parametrize("bits_per_key", [6, 10, 14])
def test_bloom_empirical_fpr_within_statistical_bounds(bits_per_key: int) -> None:
    num_keys = 8_000
    num_probes = 20_000
    inserted = [f"present:{i:06d}".encode() for i in range(num_keys)]
    absent = [f"absent:{i:06d}".encode() for i in range(num_probes)]

    bf = BloomFilter.from_keys(inserted, bits_per_key=bits_per_key)
    for key in inserted:
        assert bf.might_contain(key)

    false_positives = sum(1 for key in absent if bf.might_contain(key))
    empirical_fpr = false_positives / num_probes
    expected_fpr = bf.theoretical_fpr(num_keys)
    std_err = math.sqrt(expected_fpr * (1.0 - expected_fpr) / num_probes)
    tolerance = max(0.0025, 6.0 * std_err)

    assert abs(empirical_fpr - expected_fpr) <= tolerance
    if bits_per_key >= 10:
        assert empirical_fpr < 0.015


def test_bloom_from_fpr_calibrates_monotonic_accuracy() -> None:
    keys = [f"k-{i}".encode() for i in range(4_000)]
    probes = [f"miss-{i}".encode() for i in range(10_000)]

    bf_loose = BloomFilter.from_fpr(len(keys), false_positive_rate=0.05)
    bf_tight = BloomFilter.from_fpr(len(keys), false_positive_rate=0.002)
    for k in keys:
        bf_loose.add(k)
        bf_tight.add(k)

    assert bf_tight.bits_per_key > bf_loose.bits_per_key
    fpr_loose = sum(1 for p in probes if bf_loose.might_contain(p)) / len(probes)
    fpr_tight = sum(1 for p in probes if bf_tight.might_contain(p)) / len(probes)
    assert fpr_tight < fpr_loose
    assert fpr_tight < 0.006


def test_sstable_empty_and_boundary_entries(tmp_path: Path) -> None:
    empty_path = tmp_path / "empty.sst"
    empty_meta = SSTableWriter.build(empty_path, [])
    assert empty_meta.entry_count == 0
    assert empty_meta.distinct_key_count == 0
    assert empty_meta.data_block_count == 0
    assert empty_meta.min_key is None
    assert empty_meta.max_key is None
    assert empty_meta.min_seq is None
    assert empty_meta.max_seq is None

    with SSTableReader.open(empty_path, verify_all_blocks=True) as reader:
        assert len(reader) == 0
        assert reader.get(b"missing") is None
        assert b"missing" not in reader
        assert "missing" not in reader
        assert not reader.may_contain(b"missing")
        assert list(reader.iter_entries()) == []
        assert list(reader.scan()) == []
        assert reader.verify_checksums() == 3  # filter + meta + index

    big_val = b"Z" * (DEFAULT_BLOCK_SIZE + 1024)
    entries = [
        _entry(b"", b"empty-key-val", 0, OpType.PUT),
        _entry(b"\x00\xff", b"", MAX_SEQ, OpType.DELETE),
        _entry(b"big", big_val, 7, OpType.PUT),
    ]
    edge_path = tmp_path / "edges.sst"
    meta = SSTableWriter.build(edge_path, entries)
    assert meta.entry_count == 3
    assert meta.min_key == b""
    assert meta.max_key == b"big"
    assert meta.min_seq == 0
    assert meta.max_seq == MAX_SEQ

    with SSTableReader.open(edge_path, verify_all_blocks=True) as reader:
        assert reader.get(b"") == b"empty-key-val"
        assert reader.get(b"", read_seq=0) == b"empty-key-val"
        assert reader.get(b"\x00\xff", read_seq=MAX_SEQ) is None
        tomb = reader.get_entry(b"\x00\xff", read_seq=MAX_SEQ)
        assert tomb is not None and tomb.is_tombstone and tomb.seq == MAX_SEQ
        assert reader.get(b"big") == big_val
        assert list(reader.iter_entries()) == entries
        assert list(reader.scan()) == [(b"", b"empty-key-val"), (b"big", big_val)]


def test_sstable_writer_validation_order_and_atomic_abort(tmp_path: Path) -> None:
    with pytest.raises(TypeError):
        SSTableWriter(tmp_path / "a.sst", block_size=True)
    with pytest.raises(ValueError):
        SSTableWriter(tmp_path / "a.sst", block_size=0)
    with pytest.raises(ValueError):
        SSTableWriter(tmp_path / "a.sst", restart_interval=0)
    with pytest.raises(ValueError):
        SSTableWriter(tmp_path / "a.sst", bits_per_key=-1)

    target = tmp_path / "ordered.sst"
    with pytest.raises(ValueError, match="strictly ordered"), SSTableWriter(target) as writer:
        writer.add(_entry(b"b", b"1", 5))
        writer.add(_entry(b"a", b"2", 6))

    assert not target.exists()
    assert list(tmp_path.iterdir()) == []

    # Duplicate exact InternalKey also rejected
    with pytest.raises(ValueError, match="strictly ordered"):
        SSTableWriter.build(
            target,
            [_entry(b"k", b"v1", 5), _entry(b"k", b"v2", 5)],
        )
    assert not target.exists()

    # Finalized writer rejects further operations
    writer = SSTableWriter(target)
    writer.add(_entry(b"k", b"v1", 1))
    writer.finish()
    with pytest.raises(ValueError, match="already finalized"):
        writer.add(_entry(b"z", b"v2", 2))
    with pytest.raises(ValueError, match="already finalized"):
        writer.finish()
    assert [p.name for p in tmp_path.iterdir()] == ["ordered.sst"]


def test_prefix_compression_and_4kb_data_blocks(tmp_path: Path) -> None:
    entries = [
        _entry(
            f"org/acme-prod/service-payments/customer/{i:06d}".encode(),
            f"payload-{i:06d}".encode(),
            seq=i + 1,
        )
        for i in range(600)
    ]
    raw_key_val_bytes = sum(len(e.user_key) + len(e.value) for e in entries)

    sst_path = tmp_path / "compressed.sst"
    meta = SSTableWriter.build(sst_path, entries, block_size=4096, restart_interval=16)

    assert meta.entry_count == 600
    assert meta.distinct_key_count == 600
    assert meta.data_block_count >= 4

    with SSTableReader.open(sst_path, verify_all_blocks=True) as reader:
        index = reader.index_entries()
        assert len(index) == meta.data_block_count

        total_data_bytes = 0
        for _, handle in index:
            assert handle.size <= DEFAULT_BLOCK_SIZE
            total_data_bytes += handle.size

        # Long shared prefixes compress far smaller than raw uncompressed key+val size
        assert total_data_bytes < raw_key_val_bytes * 0.55

        # Verify first block actually encodes periodic restart points
        first_block_view = reader._read_data_block(index[0][1])
        assert first_block_view.num_restarts > 1

        for idx in (0, 15, 16, 17, 299, 599):
            key = entries[idx].user_key
            assert reader.get(key) == entries[idx].value


def test_bloom_skips_data_block_reads_for_in_range_misses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entries = [
        _entry(f"key-{i * 2:05d}".encode(), f"v-{i}".encode(), seq=i + 1)
        for i in range(400)
    ]
    sst_path = tmp_path / "bloom_skip.sst"
    SSTableWriter.build(sst_path, entries, block_size=512, bits_per_key=12)

    with SSTableReader.open(sst_path) as reader:
        assert reader.has_bloom_filter
        block_reads = 0
        original_read = reader._read_data_block

        def tracked_read(handle):  # type: ignore[no-untyped-def]
            nonlocal block_reads
            block_reads += 1
            return original_read(handle)

        monkeypatch.setattr(reader, "_read_data_block", tracked_read)

        # In-range absent odd keys: Bloom filters almost all without touching data blocks
        absent_keys = [f"key-{i * 2 + 1:05d}".encode() for i in range(300)]
        for k in absent_keys:
            assert reader.get(k) is None
        assert block_reads <= 5

        # Same queries with use_bloom=False hit data blocks every single time
        block_reads = 0
        for k in absent_keys[:50]:
            assert reader.get(k, use_bloom=False) is None
        assert block_reads == 50

        # Present key hits exactly 1 data block
        block_reads = 0
        assert reader.get(b"key-00200") == b"v-100"
        assert block_reads == 1

    # Also verify Bloom-disabled SSTable works cleanly
    no_bloom_path = tmp_path / "no_bloom.sst"
    meta_no_bloom = SSTableWriter.build(no_bloom_path, entries, bits_per_key=0)
    assert meta_no_bloom.bloom_bits == 0
    assert meta_no_bloom.filter_handle.size == 0
    with SSTableReader.open(no_bloom_path, verify_all_blocks=True) as reader_nb:
        assert not reader_nb.has_bloom_filter
        assert reader_nb.bloom_filter is None
        assert reader_nb.get(b"key-00200") == b"v-100"
        assert reader_nb.get(b"key-00201") is None


def test_mvcc_versions_split_across_block_boundaries(tmp_path: Path) -> None:
    # Force tiny blocks so versions of the SAME user_key span consecutive data blocks!
    entries = [
        _entry(b"alpha", b"a-20", seq=20, op=OpType.PUT),
        _entry(b"alpha", b"a-10", seq=10, op=OpType.PUT),
        _entry(b"alpha", b"a-04", seq=4, op=OpType.PUT),
        _entry(b"beta", b"", seq=15, op=OpType.DELETE),
        _entry(b"beta", b"b-08", seq=8, op=OpType.PUT),
        _entry(b"gamma", b"g-06", seq=6, op=OpType.PUT),
    ]
    sst_path = tmp_path / "split_mvcc.sst"
    meta = SSTableWriter.build(sst_path, entries, block_size=32, restart_interval=2)
    assert meta.data_block_count >= 3

    with SSTableReader.open(sst_path, verify_all_blocks=True) as reader:
        # Point lookups across all versions spanning block boundaries
        assert reader.get(b"alpha", read_seq=1) is None
        assert reader.get(b"alpha", read_seq=4) == b"a-04"
        assert reader.get(b"alpha", read_seq=9) == b"a-04"
        assert reader.get(b"alpha", read_seq=10) == b"a-10"
        assert reader.get(b"alpha", read_seq=19) == b"a-10"
        assert reader.get(b"alpha", read_seq=20) == b"a-20"
        assert reader.get(b"alpha") == b"a-20"

        # Tombstone for beta in earlier block must suppress older PUT in later block!
        assert reader.get(b"beta", read_seq=8) == b"b-08"
        assert reader.get(b"beta", read_seq=15) is None
        assert reader.get(b"beta", read_seq=20) is None

        # Scans across split blocks respect read_seq and tombstone suppression
        assert list(reader.scan(read_seq=8)) == [
            (b"alpha", b"a-04"),
            (b"beta", b"b-08"),
            (b"gamma", b"g-06"),
        ]
        assert list(reader.scan(read_seq=15)) == [
            (b"alpha", b"a-10"),
            (b"gamma", b"g-06"),
        ]
        assert list(reader.scan(start_key=b"beta", read_seq=15)) == [(b"gamma", b"g-06")]


def test_memtable_flush_parity_against_random_mvcc_workload(tmp_path: Path) -> None:
    rng = random.Random(20260403)
    mem = SkipListMemTable(seed=11)
    key_space = [f"user:{i:03d}".encode() for i in range(40)]

    for seq in range(1, 500):
        k = rng.choice(key_space)
        if rng.random() < 0.75:
            mem.put(k, f"val-{seq}-{'x' * (seq % 19)}".encode(), seq=seq)
        else:
            mem.delete(k, seq=seq)

    sst_path = tmp_path / "flush.sst"
    meta = SSTableWriter.build(
        sst_path,
        mem.iter_entries(),
        block_size=256,
        restart_interval=4,
        bits_per_key=10,
    )
    assert meta.entry_count == len(mem)

    with SSTableReader.open(sst_path, verify_all_blocks=True) as reader:
        assert list(reader.iter_entries()) == list(mem.iter_entries())

        for _ in range(30):
            read_seq = rng.randint(0, 505)
            for probe in key_space:
                assert reader.get(probe, read_seq=read_seq) == mem.get(probe, read_seq=read_seq)
                assert reader.get_entry(probe, read_seq=read_seq) == mem.get_entry(
                    probe, read_seq=read_seq
                )

            k1, k2 = rng.choice(key_space), rng.choice(key_space)
            start = None if rng.random() < 0.2 else k1
            end = None if rng.random() < 0.2 else k2
            inclusive = rng.random() < 0.5
            assert list(
                reader.scan(start, end, read_seq=read_seq, inclusive_end=inclusive)
            ) == list(mem.scan(start, end, read_seq=read_seq, inclusive_end=inclusive))


def test_corrupt_blocks_and_footer_raise_checksum_and_corruption_errors(tmp_path: Path) -> None:
    entries = [
        _entry(f"item-{i:04d}".encode(), f"value-{i:04d}".encode(), seq=i + 1)
        for i in range(120)
    ]
    clean_path = tmp_path / "clean.sst"
    meta = SSTableWriter.build(clean_path, entries, block_size=256, restart_interval=4)
    clean_bytes = clean_path.read_bytes()

    with SSTableReader.open(clean_path) as clean_reader:
        index = clean_reader.index_entries()
        assert len(index) >= 4
        data_handle_1 = index[1][1]

    # 1. Corrupt byte inside Data Block 1 payload and Data Block 1 CRC trailer
    for label, flip_pos in (
        ("data_payload", data_handle_1.offset + 2),
        ("data_type", data_handle_1.offset + data_handle_1.size),
        ("data_crc", data_handle_1.end_offset - 1),
    ):
        bad_path = tmp_path / f"{label}.sst"
        mutated = bytearray(clean_bytes)
        mutated[flip_pos] ^= 0x01
        bad_path.write_bytes(bytes(mutated))

        # verify_all_blocks catches immediately on open
        with pytest.raises(SSTableChecksumError):
            SSTableReader.open(bad_path, verify_all_blocks=True)

        # Lazy read catches on accessing the corrupt block or verify_checksums()
        with SSTableReader.open(bad_path) as bad_reader:
            # First entry of block 1
            corrupt_key = index[0][0].user_key
            # Query the separator key of block 1 which lives inside block 1
            target_key = index[1][0].user_key
            assert corrupt_key != target_key
            with pytest.raises(SSTableChecksumError):
                bad_reader.get(target_key)
            with pytest.raises(SSTableChecksumError):
                list(bad_reader.iter_entries())
            with pytest.raises(SSTableChecksumError):
                bad_reader.verify_checksums()

    # 2. Corrupt Filter, Meta, and Index blocks -> open() raises SSTableChecksumError
    for label, handle in (
        ("filter_payload", meta.filter_handle),
        ("meta_payload", meta.meta_handle),
        ("index_payload", meta.index_handle),
    ):
        bad_path = tmp_path / f"{label}.sst"
        mutated = bytearray(clean_bytes)
        mutated[handle.offset + 1] ^= 0x40
        bad_path.write_bytes(bytes(mutated))
        with pytest.raises(SSTableChecksumError):
            SSTableReader.open(bad_path)

    # 3. Corrupt Footer checksum/offset vs Footer magic
    bad_footer_crc = tmp_path / "bad_footer_crc.sst"
    mutated_crc = bytearray(clean_bytes)
    mutated_crc[len(clean_bytes) - FOOTER_SIZE + 4] ^= 0x80
    bad_footer_crc.write_bytes(bytes(mutated_crc))
    with pytest.raises(SSTableChecksumError):
        SSTableReader.open(bad_footer_crc)

    bad_magic = tmp_path / "bad_magic.sst"
    mutated_magic = bytearray(clean_bytes)
    mutated_magic[-1] ^= 0x01
    assert bytes(mutated_magic[-len(SSTABLE_MAGIC) :]) != SSTABLE_MAGIC
    bad_magic.write_bytes(bytes(mutated_magic))
    with pytest.raises(SSTableCorruptionError):
        SSTableReader.open(bad_magic)

    # 4. Truncated / empty / non-SSTable files raise SSTableCorruptionError
    for label, content in (
        ("empty", b""),
        ("too_small", clean_bytes[: FOOTER_SIZE - 1]),
        ("truncated_mid_file", clean_bytes[:-BLOCK_TRAILER_SIZE]),
    ):
        trunc_path = tmp_path / f"{label}.sst"
        trunc_path.write_bytes(content)
        with pytest.raises(SSTableCorruptionError):
            SSTableReader.open(trunc_path)


def test_sstable_reader_closed_lifecycle_and_arg_validation(tmp_path: Path) -> None:
    sst_path = tmp_path / "lifecycle.sst"
    SSTableWriter.build(sst_path, [_entry(b"k1", b"v1", 1)])

    reader = SSTableReader.open(sst_path)
    with pytest.raises(TypeError):
        reader.get("not-bytes")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        reader.get(b"k1", read_seq=-1)
    with pytest.raises(TypeError):
        reader.scan(start_key="not-bytes")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        reader.iter_entries(end_key=123)  # type: ignore[arg-type]

    assert not reader.is_closed
    reader.close()
    reader.close()  # idempotent
    assert reader.is_closed

    with pytest.raises(ValueError, match="closed"):
        reader.get(b"k1")
    with pytest.raises(ValueError, match="closed"):
        reader.scan()
    with pytest.raises(ValueError, match="closed"):
        reader.iter_entries()
    with pytest.raises(ValueError, match="closed"):
        reader.verify_checksums()
    with pytest.raises(ValueError, match="closed"):
        reader.may_contain(b"k1")
