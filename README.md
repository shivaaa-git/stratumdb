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
  - Command-line interface (`stratumdb` / `python -m stratumdb.cli`) supporting `put`, `get`, `scan`, `inspect-sstable`, `compact`, and `bench` (with `--hex` and `--json` support)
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
stratumdb put ./mydb user:1 alice --flush
stratumdb get ./mydb user:1
stratumdb scan ./mydb --start user:1
stratumdb inspect-sstable ./mydb/sst/000001.sst --verify --entries
stratumdb compact ./mydb
stratumdb bench --keys 10000
python benchmarks/ycsb_bench.py --keys 10000 --workload all
```

(`python -m stratumdb.cli` is also supported wherever the package is importable.)

## Docker Packaging

A multi-stage `Dockerfile` (`python:3.11-slim` builder + minimal non-root `stratum` runtime) packages the `stratumdb` CLI and standalone benchmark runner with `/data` configured as the working volume:

```bash
docker build -t stratumdb .
docker run --rm stratumdb --help

# Persist database files on the host under ./mydb
docker run --rm -v "$(pwd)/mydb:/data/mydb" stratumdb put /data/mydb user:1 alice --flush
docker run --rm -v "$(pwd)/mydb:/data/mydb" stratumdb get /data/mydb user:1
docker run --rm -v "$(pwd)/mydb:/data/mydb" stratumdb scan /data/mydb --start user:1

# Run the YCSB benchmark suite inside the container
docker run --rm stratumdb bench --keys 10000 --workload all
docker run --rm --entrypoint python stratumdb /opt/stratumdb/benchmarks/ycsb_bench.py --keys 10000 --workload all
```

## On-Disk Directory & Binary Byte Format

### Directory Layout

```text
<db_dir>/
├── MANIFEST          # CRC32-framed VersionEdit append log
├── wal/
│   ├── 000001.wal    # Sealed WAL segments (pruned once MemTable flushes)
│   └── 000002.wal    # Active WAL segment
└── sst/
    ├── 000001.sst    # Immutable L0 / L1+ SSTables
    └── 000002.sst
```

### Write-Ahead Log (`wal/<id:06d>.wal`)

All multi-byte integers are **little-endian**. Every WAL frame begins with a fixed **25-byte header** (`WAL_HEADER_STRUCT = "<4sIQBII"`):

| Byte Offset | Size | Type | Field | Description |
| --- | --- | --- | --- | --- |
| `0..3` | 4B | `4s` | `magic` | ASCII magic `SWAL` (`0x53 0x57 0x41 0x4C`) |
| `4..7` | 4B | `uint32` | `crc32` | `zlib.crc32` over bytes `8..end` (`seq \| op \| key_len \| val_len \| key \| val`), masked `& 0xFFFFFFFF` |
| `8..15` | 8B | `uint64` | `seq` | MVCC sequence number |
| `16` | 1B | `uint8` | `op` | `0 = DELETE`, `1 = PUT`, `2 = BATCH_BEGIN`, `3 = BATCH_COMMIT` |
| `17..20` | 4B | `uint32` | `key_len` | Byte length of `key` |
| `21..24` | 4B | `uint32` | `val_len` | Byte length of `val` |
| `25..25+K-1` | `key_len` | `bytes` | `key` | Logical `user_key` bytes (`b""` for batch markers) |
| `25+K..` | `val_len` | `bytes` | `val` | Value bytes (`PUT`), `b""` (`DELETE` / `BATCH_COMMIT`), or `<I` entry count (`BATCH_BEGIN`) |

- **Batch Atomicity**: Multi-entry `WriteBatch` commits are bracketed by `BATCH_BEGIN` (`val = struct.pack("<I", count)`) and `BATCH_COMMIT` (`key = b""`, `val = b""`).
- **Torn-Tail Recovery**: `WriteAheadLog.recover()` scans sequentially from segment start, stops at the first truncated frame, invalid magic, CRC32 mismatch, or unclosed `BATCH_BEGIN` bracket, truncates the active segment back to `last_committed_offset`, and drops later segments (unless `strict=True`, which raises `WALCorruptionError`).

### SSTable (`sst/<id:06d>.sst`)

SSTables are written sequentially via a staging `.tmp` file, `os.fsync()`, and atomic `os.replace()`:

```text
+------------------------------------------------------------------+
| Data Block 0 ... Data Block N-1   (4KB target + 5B block trailer)|
+------------------------------------------------------------------+
| Filter Block (Bloom SBLM)         (optional   + 5B block trailer)|
+------------------------------------------------------------------+
| Meta Block (stats & bounds)       (uvarints   + 5B block trailer)|
+------------------------------------------------------------------+
| Index Block (sparse block handles)(prefix-cmp + 5B block trailer)|
+------------------------------------------------------------------+
| Footer (64 bytes fixed, ends with magic "STRATUM1")              |
+------------------------------------------------------------------+
```

- **Per-Block Trailer (5 bytes, `<BI`)**: Every data, filter, meta, and index block payload is immediately followed by `compression_type` (`1B`, `0 = none`) and `crc32` (`4B`, `zlib.crc32(type_byte, zlib.crc32(payload)) & 0xFFFFFFFF`).
- **Prefix-Compressed Data & Index Blocks**:
  - Entries are sorted by `InternalKey(user_key, -seq, op_type)` (`OpType`: `DELETE = 0`, `PUT = 1`).
  - Each entry encodes `uvarint(shared_len) | uvarint(unshared_len) | uvarint(val_len) | uvarint((seq << 1) | op_type) | unshared_key | value`.
  - Every `restart_interval` entries (default `16`), `shared_len = 0` so binary search in `_BlockView` seeks directly to restart offsets without scanning from block byte 0.
  - Each block payload ends with `restart_offset[0..R-1]` (`R * 4B <I`) and `num_restarts` (`4B <I`).
  - Index block entries map each data block's last `InternalKey` to `uvarint(offset) + uvarint(size)`.
- **Filter Block (`SBLM`, 15-byte header `<4sBHII`)**:
  - `magic ("SBLM", 4B) | num_hashes (1B) | bits_per_key (2B, default 10) | num_bits (4B, next prime >= max(64, n * bpk)) | items_added (4B)` followed by `(num_bits + 7) // 8` LSB-first bitset bytes.
  - Probe positions use Kirsch-Mitzenmacher double hashing over a 16-byte `blake2b` digest unpacked as `<QQ` `(h1, h2)`: `g_i(x) = (h1 % m + i * ((h2 % (m - 1)) + 1)) mod m`.
- **Meta Block**: `uvarint` counters (`entry_count`, `distinct_key_count`, `data_block_count`, `block_size`, `restart_interval`, `bits_per_key`), `has_bounds` (`1B`), and if non-empty `uvarint(min_seq) | uvarint(max_seq) | uvarint(len(min_key)) | min_key | uvarint(len(max_key)) | max_key`.
- **64-Byte Footer (`SSTABLE_FOOTER_STRUCT = "<QQQQQQII8s"`)**:

| Byte Offset | Size | Type | Field | Description |
| --- | --- | --- | --- | --- |
| `0..7` | 8B | `uint64` | `meta_offset` | Byte offset of Meta Block payload |
| `8..15` | 8B | `uint64` | `meta_size` | Meta Block payload size (excluding 5B trailer) |
| `16..23` | 8B | `uint64` | `filter_offset` | Byte offset of Filter Block (`0` if Bloom disabled) |
| `24..31` | 8B | `uint64` | `filter_size` | Filter Block payload size (`0` if Bloom disabled) |
| `32..39` | 8B | `uint64` | `index_offset` | Byte offset of Index Block payload |
| `40..47` | 8B | `uint64` | `index_size` | Index Block payload size (excluding 5B trailer) |
| `48..51` | 4B | `uint32` | `format_version` | Format version (`1`) |
| `52..55` | 4B | `uint32` | `footer_crc32` | `zlib.crc32(magic, zlib.crc32(footer[0:52])) & 0xFFFFFFFF` |
| `56..63` | 8B | `8s` | `magic` | ASCII magic `STRATUM1` |

### MANIFEST (`MANIFEST`)

Append-only `VersionEdit` log framed with a **14-byte header** (`MANIFEST_HEADER_STRUCT = "<4sIBBI"`):
- `magic ("SMAN", 4B) | crc32 (4B) | version (1B = 1) | flags (1B = 0) | payload_len (4B)` followed by TLV fields (`1=COMPARATOR`, `2=NEXT_FILE_ID`, `3=LAST_SEQ`, `4=WAL_MIN_SEGMENT_ID`, `5=ADD_FILE`, `6=DELETE_FILE`, `7=COMPACT_POINTER`).
- `Manifest.recover()` truncates torn tail edits cleanly and `Manifest.checkpoint()` compacts the edit log via atomic temp-file replacement.

## Observed YCSB Benchmark Results

Measured directly with:

```bash
python benchmarks/ycsb_bench.py --keys 10000 --workload all
```

- **Environment**: `Darwin arm64`, `Python 3.11.18`
- **Parameters**: `keys=10000`, `reads=10000`, `value_size=128B`, `memtable_size_bytes=65536`, `l0_compaction_trigger=4`, `l1_max_bytes=524288`, `target_file_size_bytes=262144`, `bits_per_key=10`, `fsync=batch`, `distribution=zipfian`, `seed=42`

### Load & YCSB Workload Throughput / Latency

| Phase | Read / Write Mix | Throughput | Read p95 / p99 | Write p95 / p99 |
| --- | --- | --- | --- | --- |
| **Load (PUT + Flush)** | `0R / 10,000W` | `19,620 ops/s` (`2.64 MB/s`) | - | `14.4 us` / `31.3 us` (`p50=10.6 us`) |
| **YCSB-A (Update-Heavy)** | `4,877R / 5,123W` | `19,051 ops/s` | `48.3 us` / `53.2 us` | `12.3 us` / `25.3 us` |
| **YCSB-B (Read-Mostly)** | `9,493R / 507W` | `44,478 ops/s` | `47.2 us` / `51.6 us` | `16.0 us` / `27.3 us` |
| **YCSB-C (Read-Only)** | `10,000R / 0W` | `32,043 ops/s` | `47.4 us` / `54.8 us` | - |

### Point-Read Bloom Filter Comparison (10,000 Lookups Each)

| Lookup Type | Mode | Throughput | p50 | p95 | p99 | Speedup (Throughput / p95 / p99) |
| --- | --- | --- | --- | --- | --- | --- |
| **Positive (Existing Keys)** | **Bloom ON** | `32,079 ops/s` | `30.0 us` | `47.5 us` | `54.8 us` | `2.07x` / `2.59x` / `2.57x` |
| **Positive (Existing Keys)** | **Bloom OFF** | `15,480 ops/s` | `61.1 us` | `123.0 us` | `140.8 us` | baseline |
| **Negative (In-Range Misses)** | **Bloom ON** | `181,769 ops/s` | `4.9 us` | `6.2 us` | `30.9 us` | `18.38x` / `21.92x` / `5.12x` |
| **Negative (In-Range Misses)** | **Bloom OFF** | `9,889 ops/s` | `101.5 us` | `135.3 us` | `158.2 us` | baseline |

### Write Amplification & Resulting LSM Layout

| Metric | Observed Value |
| --- | --- |
| Logical bytes written | `2,203,830 B` |
| WAL bytes written | `2,594,580 B` |
| SSTable flush bytes | `2,176,043 B` |
| SSTable compaction bytes | `6,116,802 B` |
| MANIFEST bytes written | `11,592 B` |
| Total physical bytes written | `10,899,017 B` |
| **Write Amplification (Total)** | **`4.945x`** |
| **Write Amplification (SSTable only)** | **`3.763x`** |
| Live SSTables | `9` files (`1,537,558 B`): `L0=2 (70,958 B)`, `L1=2 (346,984 B)`, `L2=5 (1,119,616 B)` |

## Verification & CI

GitHub Actions (`.github/workflows/ci.yml`) enforces:
- `ruff check src tests benchmarks`
- `mypy --strict src benchmarks/ycsb_bench.py`
- `pytest -v tests/test_crash_faults.py` and full `pytest -q` across Python 3.11 & 3.12
- `python -m compileall -q src tests benchmarks` and CLI/benchmark smoke execution
- `docker build` + container CLI & benchmark smoke verification

Run locally:

```bash
pytest -q && ruff check src tests && mypy src
```
