# StratumDB

Crash-safe embedded LSM-tree and MVCC snapshot storage engine in Python 3.11+.

## LSM-Tree Architecture

```mermaid
flowchart TD
    Client["Client Writes & Snapshot Reads"] --> Engine["DBEngine & MVCC Tx (Implemented)"]
    Engine -->|Append mutation| WAL["CRC32 Write-Ahead Log (Implemented)"]
    Engine -->|Insert sorted MVCC key| ActiveMT["Active SkipListMemTable (Implemented)"]
    ActiveMT -->|Freeze on size threshold| ImmMT["Immutable SkipListMemTable (Implemented)"]
    ImmMT -->|Flush| L0["L0 SSTables + Bloom Filters (Implemented)"]
    L0 -->|Leveled compaction| L1["L1+ SSTables & MANIFEST (Implemented)"]
    Engine -->|Point get & scan at read_seq| ReadPath["Multi-Level K-Way Merge Read Path (Implemented)"]
    ActiveMT --> ReadPath
    ImmMT --> ReadPath
    L0 --> ReadPath
    L1 --> ReadPath
```

## Implemented Features

- **MVCC Internal Key Ordering (`stratumdb.types`)**:
  - `OpType` (`DELETE = 0`, `PUT = 1`)
  - `InternalKey` ordered by `(user_key, -seq, op_type)` so newer sequence numbers sort before older versions for O(log N) snapshot seeks
  - `MemTableEntry` enforcing immutable key/value pairs and empty-value tombstones
- **Probabilistic SkipList MemTable (`stratumdb.memtable`)**:
  - `SkipListMemTable` supporting `put`, `delete`, `insert`, raw `get_entry`, point `get(..., read_seq=...)`, raw `iter_entries`, and deduplicated tombstone-aware bounded `scan(start_key, end_key, read_seq=...)`
- **CRC32 Write-Ahead Log (`stratumdb.wal`)**:
  - `WriteAheadLog` with little-endian binary record framing (`magic | crc32 | seq | op | key_len | val_len | key | val`), atomic multi-entry `write_batch` bracketing, configurable `FsyncMode` (`always`, `batch`, `none`), size-based and manual `rotate()` segment rotation, and `recover()` safely truncating torn or bitflipped tail frames without losing prior committed batches
- **Double-Hashed Bloom Filters (`stratumdb.bloom`)**:
  - `BloomFilter` using Kirsch-Mitzenmacher double hashing (`blake2b` 128-bit split + prime-sized bitset) calibrated to `bits_per_key` or target false-positive rate, with binary `to_bytes()` / `from_bytes()` serialization
- **Prefix-Compressed SSTables (`stratumdb.sstable`)**:
  - `SSTableWriter` and `mmap`-backed `SSTableReader` featuring 4KB prefix-compressed data blocks with periodic restart points, sparse index block, embedded Bloom filter block, per-block CRC32 checksums, and a 64-byte binary footer supporting MVCC `get(..., read_seq=...)` and `scan(...)`
- **Storage Engine & K-Way Merge Iterator (`stratumdb.engine`)**:
  - `DBEngine` and `WriteBatch` coordinating durable WAL appends, active-to-immutable MemTable rotation, atomic L0 SSTable flushes with sealed WAL segment pruning, cold reopen recovery, leveled compaction (`compact()`, `maybe_compact()`, `auto_compact=True`), and multi-level read precedence (`Active -> Immutable -> L0 -> L1+`)
  - `DBIterator` performing lazy deduplicating k-way merges across MemTables and SSTable levels while hiding overwritten versions and tombstones relative to `read_seq`
- **MANIFEST VersionLog (`stratumdb.manifest`)**:
  - `Manifest` and `VersionEdit` / `VersionSet` tracking live SSTable levels, sequence watermarks, monotonic file IDs, and round-robin compaction pointers in a CRC32-framed append log with torn-tail recovery and atomic `checkpoint()` log compaction
- **Leveled Compaction Engine (`stratumdb.compactor`)**:
  - `Compactor` implementing L0-to-L1+ overlapping key-range selection, user-key-aligned output SSTable splitting, k-way merge compaction, trivial moves, Bloom-assisted safe tombstone dropping (respecting `oldest_snapshot_seq` watermarks), and `gc_orphaned_sstables()` startup cleanup of orphaned SSTable files left by mid-compaction crashes
- **MVCC Snapshot Isolation & Conflict Detection (`stratumdb.tx`)**:
  - `TransactionManager`, `Transaction`, and `Snapshot` (`db.begin_tx()`, `db.snapshot()`, `get()`, `scan()`, `put()`, `delete()`, `commit()`, `rollback()`) providing repeatable Snapshot Isolation with read-your-own-writes
  - Optimistic first-committer-wins write-write conflict detection raising `TransactionConflictError` on overlapping committed keys without partial writes
  - Automatic active-snapshot watermark tracking (`db.oldest_snapshot_seq`) integrated into `DBEngine` compaction and `auto_compact` to prevent premature tombstone or version GC while snapshots or transactions remain open
- **CLI, Crash Fault-Injection & YCSB Benchmarks (`stratumdb.cli`, `stratumdb.benchmark`, `benchmarks/ycsb_bench.py`)**:
  - Command-line interface (`python -m stratumdb.cli`) supporting `put`, `get`, `scan`, `inspect-sstable`, `compact`, and `bench` (with `--hex` and `--json` support)
  - Crash fault-injection suite (`tests/test_crash_faults.py`) injecting truncated/corrupted WAL & MANIFEST frames, mid-flush/mid-compaction power-loss hooks, orphan SSTable cleanup, and multi-cycle crash recovery
  - Reproducible YCSB benchmark suite (`benchmarks/ycsb_bench.py` / `stratumdb.benchmark`) measuring load/mixed throughput, Bloom-ON vs Bloom-OFF point-read `p50`/`p95`/`p99` latency, and session write amplification via `db.stats()` (`EngineStats`)

## Quickstart

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

```python
from tempfile import TemporaryDirectory
from stratumdb import DBEngine, WriteBatch

with TemporaryDirectory() as tmpdir, DBEngine(tmpdir, memtable_size_bytes=4096) as db:
    s1 = db.put(b"user:1", b"alice")
    db.write_batch(WriteBatch().put(b"user:2", b"bob").put(b"user:1", b"alice-v2"))
    db.flush()
    db.delete(b"user:2")

    assert db.get(b"user:1", read_seq=s1) == b"alice"
    assert db.get(b"user:1") == b"alice-v2"
    assert db.get(b"user:2") is None
    assert list(db.scan(b"user:1", b"user:3")) == [(b"user:1", b"alice-v2")]

    db.compact()
    assert db.sstable_count(0) == 0
```

## CLI & Benchmarks

```bash
python -m stratumdb.cli put ./mydb user:1 alice --flush
python -m stratumdb.cli get ./mydb user:1
python -m stratumdb.cli scan ./mydb --start user:1
python -m stratumdb.cli inspect-sstable ./mydb/sst/000001.sst --verify --entries
python -m stratumdb.cli compact ./mydb
python -m stratumdb.cli bench --keys 10000
python benchmarks/ycsb_bench.py --keys 10000 --workload all
```

## Verification

```bash
pytest -q && python -m compileall -q src tests
ruff check src tests
mypy src
```
