# StratumDB

Crash-safe embedded LSM-tree and MVCC snapshot storage engine in Python 3.11+.

## LSM-Tree Architecture

```mermaid
flowchart TD
    Client["Client Writes & Snapshot Reads"] --> Engine["DBEngine & MVCC Tx (Planned)"]
    Engine -->|Append mutation| WAL["CRC32 Write-Ahead Log (Implemented)"]
    Engine -->|Insert sorted MVCC key| ActiveMT["Active SkipListMemTable (Implemented)"]
    ActiveMT -->|Freeze on size threshold| ImmMT["Immutable SkipListMemTable (Planned)"]
    ImmMT -->|Flush| L0["L0 SSTables + Bloom Filters (Implemented)"]
    L0 -->|Leveled compaction| L1["L1+ SSTables & MANIFEST (Planned)"]
    Engine -->|Point get & scan at read_seq| ReadPath["Multi-Level K-Way Merge Read Path (Planned)"]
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

## Quickstart

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

```python
from stratumdb import SkipListMemTable

mem = SkipListMemTable()
mem.put(b"user:1", b"alice", seq=1)
mem.put(b"user:2", b"bob", seq=2)
mem.put(b"user:1", b"alice-v2", seq=3)
mem.delete(b"user:2", seq=4)

assert mem.get(b"user:1", read_seq=1) == b"alice"
assert mem.get(b"user:1", read_seq=4) == b"alice-v2"
assert mem.get(b"user:2", read_seq=2) == b"bob"
assert mem.get(b"user:2", read_seq=4) is None

assert list(mem.scan(b"user:1", b"user:3", read_seq=4)) == [
    (b"user:1", b"alice-v2"),
]
```

## Verification

```bash
pytest -q && python -m compileall -q src tests
ruff check src tests
mypy src
```
