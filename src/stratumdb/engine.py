"""DBEngine coordinating MemTables, WAL durability, L0 flushes, and k-way scans."""

from __future__ import annotations

import heapq
import os
import re
import threading
from bisect import bisect_left
from collections.abc import Callable, Iterable, Iterator
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

from stratumdb.bloom import DEFAULT_BITS_PER_KEY
from stratumdb.memtable import SkipListMemTable
from stratumdb.sstable import (
    DEFAULT_BLOCK_SIZE,
    DEFAULT_RESTART_INTERVAL,
    SSTableMetadata,
    SSTableReader,
    SSTableWriter,
)
from stratumdb.types import (
    InternalKey,
    MemTableEntry,
    OpType,
    normalize_scan_bounds,
    past_end_key,
    resolve_read_seq,
    validate_bytes,
    validate_seq,
)
from stratumdb.wal import (
    DEFAULT_MAX_SEGMENT_BYTES,
    FsyncMode,
    WALRecoveryStats,
    WriteAheadLog,
)

DEFAULT_MEMTABLE_SIZE_BYTES: int = 4 * 1024 * 1024
_SST_PATTERN = re.compile(r"^(\d+)\.sst$")

_HeapItem = tuple[InternalKey, int, MemTableEntry, Iterator[MemTableEntry]]


@dataclass(frozen=True, slots=True)
class _SortedLevel:
    """Immutable view of non-overlapping SSTables sorted by key range for L1+."""

    tables: tuple[SSTableReader, ...]
    max_keys: tuple[bytes, ...]
    max_seq: int | None

    @classmethod
    def from_tables(cls, tables: Iterable[SSTableReader]) -> _SortedLevel:
        ordered = sorted(
            tables,
            key=lambda reader: (
                reader.metadata.min_key if reader.metadata.min_key is not None else b""
            ),
        )
        max_keys: list[bytes] = []
        prev_max: bytes | None = None
        max_seq: int | None = None
        for reader in ordered:
            meta = reader.metadata
            if meta.entry_count == 0 or meta.min_key is None or meta.max_key is None:
                raise ValueError(f"Sorted level SSTable {reader.path} cannot be empty")
            if prev_max is not None and meta.min_key <= prev_max:
                raise ValueError(
                    f"Overlapping key ranges in sorted level around {reader.path}"
                )
            prev_max = meta.max_key
            max_keys.append(meta.max_key)
            if meta.max_seq is not None:
                max_seq = meta.max_seq if max_seq is None else max(max_seq, meta.max_seq)
        return cls(tables=tuple(ordered), max_keys=tuple(max_keys), max_seq=max_seq)


def _validate_positive_int(value: object, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field_name} must be an int, got {type(value).__name__}")
    if value < 1:
        raise ValueError(f"{field_name} must be >= 1, got {value}")
    return value


def _validate_bits_per_key(value: object) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"bits_per_key must be an int or None, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"bits_per_key must be >= 0, got {value}")
    return value


def _validate_non_negative_int(value: object, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field_name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{field_name} must be >= 0, got {value}")
    return value


def _sst_filename(file_id: int) -> str:
    return f"{file_id:06d}.sst"


def _fsync_dir(directory: Path) -> None:
    try:
        fd = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _close_iterator(it: object) -> None:
    close_fn = getattr(it, "close", None)
    if callable(close_fn):
        with suppress(Exception):
            close_fn()


def _next_in_bounds(
    it: Iterator[MemTableEntry],
    *,
    start_key: bytes | None,
    end_key: bytes | None,
    inclusive_end: bool,
) -> MemTableEntry | None:
    while True:
        try:
            entry = next(it)
        except StopIteration:
            _close_iterator(it)
            return None
        if not isinstance(entry, MemTableEntry):
            _close_iterator(it)
            raise TypeError(
                f"Merge source yielded {type(entry).__name__}, expected MemTableEntry"
            )
        if start_key is not None and entry.user_key < start_key:
            continue
        if past_end_key(entry.user_key, end_key, inclusive_end):
            _close_iterator(it)
            return None
        return entry


def _merge_raw_entries(
    sources: Iterable[Iterable[MemTableEntry]],
    *,
    start_key: bytes | None = None,
    end_key: bytes | None = None,
    inclusive_end: bool = False,
) -> Iterator[MemTableEntry]:
    """Lazily k-way merge sorted ``MemTableEntry`` streams in ``InternalKey`` order."""
    start, end, empty_range = normalize_scan_bounds(start_key, end_key, inclusive_end)
    if empty_range:
        return

    heap: list[_HeapItem] = []
    iterators: list[Iterator[MemTableEntry]] = []
    try:
        for stream_idx, source in enumerate(sources):
            it = iter(source)
            iterators.append(it)
            first = _next_in_bounds(
                it,
                start_key=start,
                end_key=end,
                inclusive_end=inclusive_end,
            )
            if first is not None:
                heapq.heappush(heap, (first.key, stream_idx, first, it))

        while heap:
            _, stream_idx, entry, it = heapq.heappop(heap)
            nxt = _next_in_bounds(
                it,
                start_key=None,
                end_key=end,
                inclusive_end=inclusive_end,
            )
            if nxt is not None:
                heapq.heappush(heap, (nxt.key, stream_idx, nxt, it))
            yield entry
    finally:
        for it in iterators:
            _close_iterator(it)


def _iter_sorted_level(
    level: _SortedLevel,
    *,
    start_key: bytes | None,
    end_key: bytes | None,
    inclusive_end: bool,
    effective_seq: int | None,
) -> Iterator[MemTableEntry]:
    if not level.tables:
        return
    start_idx = bisect_left(level.max_keys, start_key) if start_key is not None else 0
    for idx in range(start_idx, len(level.tables)):
        table = level.tables[idx]
        meta = table.metadata
        if meta.min_key is not None and past_end_key(meta.min_key, end_key, inclusive_end):
            break
        if (
            effective_seq is not None
            and meta.min_seq is not None
            and meta.min_seq > effective_seq
        ):
            continue
        yield from table.iter_entries(
            start_key=start_key,
            end_key=end_key,
            inclusive_end=inclusive_end,
        )


def _table_overlaps_scan(
    meta: SSTableMetadata,
    *,
    start_key: bytes | None,
    end_key: bytes | None,
    inclusive_end: bool,
    effective_seq: int | None,
) -> bool:
    if meta.entry_count == 0:
        return False
    if (
        effective_seq is not None
        and meta.min_seq is not None
        and meta.min_seq > effective_seq
    ):
        return False
    if start_key is not None and meta.max_key is not None and meta.max_key < start_key:
        return False
    return not (
        end_key is not None
        and meta.min_key is not None
        and past_end_key(meta.min_key, end_key, inclusive_end)
    )


def _lookup_sorted_level(
    level: _SortedLevel,
    user_key: bytes,
    effective_seq: int,
    *,
    use_bloom: bool,
) -> MemTableEntry | None:
    if not level.tables:
        return None
    idx = bisect_left(level.max_keys, user_key)
    if idx >= len(level.tables):
        return None
    table = level.tables[idx]
    meta = table.metadata
    if meta.min_key is not None and user_key < meta.min_key:
        return None
    if meta.min_seq is not None and meta.min_seq > effective_seq:
        return None
    return table.get_entry(user_key, read_seq=effective_seq, use_bloom=use_bloom)


class WriteBatch:
    """Ordered batch of logical ``put`` and ``delete`` mutations for atomic commit."""

    def __init__(self) -> None:
        self._ops: list[tuple[OpType, bytes, bytes]] = []

    def put(self, user_key: bytes, value: bytes) -> WriteBatch:
        """Append a ``PUT`` mutation to the batch and return ``self``."""
        key_bytes = validate_bytes(user_key, "user_key")
        val_bytes = validate_bytes(value, "value")
        self._ops.append((OpType.PUT, key_bytes, val_bytes))
        return self

    def delete(self, user_key: bytes) -> WriteBatch:
        """Append a ``DELETE`` tombstone to the batch and return ``self``."""
        key_bytes = validate_bytes(user_key, "user_key")
        self._ops.append((OpType.DELETE, key_bytes, b""))
        return self

    def clear(self) -> None:
        """Remove all staged operations from the batch."""
        self._ops.clear()

    @property
    def is_empty(self) -> bool:
        """Return ``True`` when no operations are staged."""
        return not self._ops

    def __len__(self) -> int:
        return len(self._ops)

    def __iter__(self) -> Iterator[tuple[OpType, bytes, bytes]]:
        return iter(self._ops)


def _normalize_batch_ops(
    batch: WriteBatch | Iterable[tuple[bytes, bytes | None]],
) -> list[tuple[OpType, bytes, bytes]]:
    if isinstance(batch, WriteBatch):
        return list(batch)
    ops: list[tuple[OpType, bytes, bytes]] = []
    for item in batch:
        if not isinstance(item, tuple) or len(item) != 2:
            raise TypeError(
                "Each batch item must be a (key, value_or_none) 2-tuple or use WriteBatch"
            )
        raw_key, raw_val = item
        key_bytes = validate_bytes(raw_key, "user_key")
        if raw_val is None:
            ops.append((OpType.DELETE, key_bytes, b""))
        else:
            ops.append((OpType.PUT, key_bytes, validate_bytes(raw_val, "value")))
    return ops


class DBIterator:
    """Deduplicating k-way merge iterator across MemTables and SSTable levels.

    Yields live ``(user_key, value)`` pairs in ascending ``user_key`` order as of
    ``read_seq``, hiding overwritten versions and deletion tombstones.
    """

    def __init__(
        self,
        sources: Iterable[Iterable[MemTableEntry]],
        *,
        read_seq: int | None = None,
        start_key: bytes | None = None,
        end_key: bytes | None = None,
        inclusive_end: bool = False,
        ensure_open: Callable[[], None] | None = None,
    ) -> None:
        start, end, empty_range = normalize_scan_bounds(start_key, end_key, inclusive_end)
        self._read_seq = resolve_read_seq(read_seq)
        self._start_key = start
        self._end_key = end
        self._inclusive_end = inclusive_end
        self._ensure_open = ensure_open
        self._closed = False
        self._exhausted = empty_range
        self._last_resolved_key: bytes | None = None
        self._pending_sources: list[Iterable[MemTableEntry]] = (
            [] if empty_range else list(sources)
        )
        self._source_iters: list[Iterator[MemTableEntry]] = []
        self._heap: list[_HeapItem] | None = None

    @property
    def read_seq(self) -> int:
        """Snapshot sequence watermark observed by this iterator."""
        return self._read_seq

    @property
    def is_closed(self) -> bool:
        """Return ``True`` after :meth:`close` has been called."""
        return self._closed

    def __enter__(self) -> DBIterator:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def __iter__(self) -> DBIterator:
        return self

    def _close_source_iters(self) -> None:
        for it in self._source_iters:
            _close_iterator(it)
        self._source_iters.clear()

    def _init_heap(self) -> None:
        heap: list[_HeapItem] = []
        try:
            for stream_idx, source in enumerate(self._pending_sources):
                it = iter(source)
                self._source_iters.append(it)
                first = _next_in_bounds(
                    it,
                    start_key=self._start_key,
                    end_key=self._end_key,
                    inclusive_end=self._inclusive_end,
                )
                if first is not None:
                    heapq.heappush(heap, (first.key, stream_idx, first, it))
        except BaseException:
            self._close_source_iters()
            raise
        finally:
            self._pending_sources.clear()
        self._heap = heap

    def __next__(self) -> tuple[bytes, bytes]:
        if self._closed or self._exhausted:
            raise StopIteration
        if self._ensure_open is not None:
            self._ensure_open()

        if self._heap is None:
            self._init_heap()
        assert self._heap is not None

        while self._heap:
            _, stream_idx, entry, it = heapq.heappop(self._heap)
            nxt = _next_in_bounds(
                it,
                start_key=None,
                end_key=self._end_key,
                inclusive_end=self._inclusive_end,
            )
            if nxt is not None:
                heapq.heappush(self._heap, (nxt.key, stream_idx, nxt, it))

            if entry.user_key == self._last_resolved_key:
                continue
            if entry.seq > self._read_seq:
                continue

            self._last_resolved_key = entry.user_key
            if not entry.is_tombstone:
                return (entry.user_key, entry.value)

        self._exhausted = True
        self._close_source_iters()
        raise StopIteration

    def close(self) -> None:
        """Release underlying source iterators and mark this iterator closed."""
        if self._closed:
            return
        self._closed = True
        self._exhausted = True
        self._pending_sources.clear()
        if self._heap is not None:
            self._heap.clear()
        self._close_source_iters()


class DBEngine:
    """Crash-safe LSM-tree storage engine with WAL recovery, L0 flushes, and k-way scans."""

    def __init__(
        self,
        db_dir: str | Path,
        *,
        memtable_size_bytes: int = DEFAULT_MEMTABLE_SIZE_BYTES,
        fsync_mode: FsyncMode | str = FsyncMode.BATCH,
        wal_max_segment_bytes: int | None = DEFAULT_MAX_SEGMENT_BYTES,
        wal_sync_batch_size: int | None = None,
        block_size: int = DEFAULT_BLOCK_SIZE,
        restart_interval: int = DEFAULT_RESTART_INTERVAL,
        bits_per_key: int | None = DEFAULT_BITS_PER_KEY,
        auto_flush: bool = True,
        strict_wal_recovery: bool = False,
        verify_sstables_on_open: bool = False,
        create_if_missing: bool = True,
    ) -> None:
        self._db_dir = Path(db_dir)
        self._memtable_size_bytes = _validate_positive_int(
            memtable_size_bytes, "memtable_size_bytes"
        )
        self._block_size = _validate_positive_int(block_size, "block_size")
        self._restart_interval = _validate_positive_int(restart_interval, "restart_interval")
        self._bits_per_key = _validate_bits_per_key(bits_per_key)
        if not isinstance(auto_flush, bool):
            raise TypeError(f"auto_flush must be a bool, got {type(auto_flush).__name__}")
        self._auto_flush = auto_flush

        if self._db_dir.exists():
            if not self._db_dir.is_dir():
                raise NotADirectoryError(f"db_dir is not a directory: {self._db_dir}")
        elif not create_if_missing:
            raise FileNotFoundError(f"Database directory does not exist: {self._db_dir}")
        else:
            self._db_dir.mkdir(parents=True, exist_ok=True)

        self._wal_dir = self._db_dir / "wal"
        self._sst_dir = self._db_dir / "sst"
        self._wal_dir.mkdir(parents=True, exist_ok=True)
        self._sst_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._closed = False
        self._active_memtable = SkipListMemTable()
        self._immutable_memtables: list[tuple[SkipListMemTable, int | None]] = []
        self._l0_tables: list[SSTableReader] = []
        self._sorted_levels: dict[int, _SortedLevel] = {}
        self._next_file_id = 1
        self._last_seq = 0
        self._next_seq = 1
        self._wal: WriteAheadLog | None = None

        try:
            max_flushed_seq = self._load_existing_sstables(
                verify_all_blocks=verify_sstables_on_open
            )
            wal = WriteAheadLog(
                self._wal_dir,
                fsync_mode=fsync_mode,
                max_segment_bytes=wal_max_segment_bytes,
                sync_batch_size=wal_sync_batch_size,
                initial_next_seq=(max_flushed_seq + 1) if max_flushed_seq is not None else 1,
            )
            self._wal = wal
            recovered = wal.recover(strict=strict_wal_recovery)
            for entry in recovered:
                if max_flushed_seq is None or entry.seq > max_flushed_seq:
                    self._active_memtable.insert(entry)

            wal_max_seq = wal.last_recovery.max_seq if wal.last_recovery is not None else None
            self._last_seq = max(max_flushed_seq or 0, wal_max_seq or 0)
            self._next_seq = self._last_seq + 1
        except BaseException:
            self._cleanup_on_failed_init()
            raise

    @classmethod
    def open(
        cls,
        db_dir: str | Path,
        *,
        memtable_size_bytes: int = DEFAULT_MEMTABLE_SIZE_BYTES,
        fsync_mode: FsyncMode | str = FsyncMode.BATCH,
        wal_max_segment_bytes: int | None = DEFAULT_MAX_SEGMENT_BYTES,
        wal_sync_batch_size: int | None = None,
        block_size: int = DEFAULT_BLOCK_SIZE,
        restart_interval: int = DEFAULT_RESTART_INTERVAL,
        bits_per_key: int | None = DEFAULT_BITS_PER_KEY,
        auto_flush: bool = True,
        strict_wal_recovery: bool = False,
        verify_sstables_on_open: bool = False,
        create_if_missing: bool = True,
    ) -> DBEngine:
        """Open or create a :class:`DBEngine` instance at ``db_dir``."""
        return cls(
            db_dir,
            memtable_size_bytes=memtable_size_bytes,
            fsync_mode=fsync_mode,
            wal_max_segment_bytes=wal_max_segment_bytes,
            wal_sync_batch_size=wal_sync_batch_size,
            block_size=block_size,
            restart_interval=restart_interval,
            bits_per_key=bits_per_key,
            auto_flush=auto_flush,
            strict_wal_recovery=strict_wal_recovery,
            verify_sstables_on_open=verify_sstables_on_open,
            create_if_missing=create_if_missing,
        )

    def _cleanup_on_failed_init(self) -> None:
        self._closed = True
        if self._wal is not None:
            with suppress(Exception):
                self._wal.close()
            self._wal = None
        for reader in self._all_readers():
            with suppress(Exception):
                reader.close()
        self._l0_tables.clear()
        self._sorted_levels.clear()

    def _load_existing_sstables(self, *, verify_all_blocks: bool) -> int | None:
        discovered: list[tuple[int, Path]] = []
        max_file_id = 0
        for child in self._sst_dir.iterdir():
            if not child.is_file():
                continue
            if child.name.startswith(".") and child.name.endswith(".tmp"):
                child.unlink(missing_ok=True)
                continue
            match = _SST_PATTERN.match(child.name)
            if match is not None:
                file_id = int(match.group(1))
                max_file_id = max(max_file_id, file_id)
                discovered.append((file_id, child))

        # Load newest L0 SSTables first so L0 lookup order matches flush recency.
        discovered.sort(key=lambda item: item[0], reverse=True)
        max_flushed_seq: int | None = None
        for _, sst_path in discovered:
            reader = SSTableReader.open(sst_path, verify_all_blocks=verify_all_blocks)
            self._l0_tables.append(reader)
            if reader.metadata.max_seq is not None:
                max_flushed_seq = (
                    reader.metadata.max_seq
                    if max_flushed_seq is None
                    else max(max_flushed_seq, reader.metadata.max_seq)
                )

        self._next_file_id = max_file_id + 1
        return max_flushed_seq

    @property
    def db_dir(self) -> Path:
        """Root directory of the database."""
        return self._db_dir

    @property
    def wal_dir(self) -> Path:
        """Directory holding Write-Ahead Log segments."""
        return self._wal_dir

    @property
    def sst_dir(self) -> Path:
        """Directory holding immutable SSTable files."""
        return self._sst_dir

    @property
    def is_closed(self) -> bool:
        """Return ``True`` after :meth:`close` has been called."""
        return self._closed

    @property
    def memtable_size_bytes(self) -> int:
        """Configured approximate MemTable byte threshold triggering flush."""
        return self._memtable_size_bytes

    @property
    def last_seq(self) -> int:
        """Highest committed sequence number (``0`` if no writes yet)."""
        with self._lock:
            return self._last_seq

    @property
    def next_seq(self) -> int:
        """Next sequence number to assign on write."""
        with self._lock:
            return self._next_seq

    @property
    def active_memtable_bytes(self) -> int:
        """Approximate byte footprint of the active MemTable."""
        with self._lock:
            return self._active_memtable.approx_size_bytes

    @property
    def active_memtable_count(self) -> int:
        """Entry count in the active MemTable."""
        with self._lock:
            return len(self._active_memtable)

    @property
    def immutable_memtable_count(self) -> int:
        """Number of frozen immutable MemTables awaiting flush."""
        with self._lock:
            return len(self._immutable_memtables)

    @property
    def last_recovery(self) -> WALRecoveryStats | None:
        """WAL recovery statistics recorded when this engine opened."""
        assert self._wal is not None
        return self._wal.last_recovery

    def __enter__(self) -> DBEngine:
        self._ensure_open()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def _ensure_open(self) -> None:
        if self._closed:
            raise ValueError("DBEngine is closed")

    def _all_readers(self) -> list[SSTableReader]:
        readers = list(self._l0_tables)
        for level_num in sorted(self._sorted_levels):
            readers.extend(self._sorted_levels[level_num].tables)
        return readers

    def sstable_count(self, level: int | None = None) -> int:
        """Return total number of open SSTables, or count at a specific ``level``."""
        with self._lock:
            self._ensure_open()
            if level is None:
                return len(self._l0_tables) + sum(
                    len(lvl.tables) for lvl in self._sorted_levels.values()
                )
            lvl = _validate_non_negative_int(level, "level")
            if lvl == 0:
                return len(self._l0_tables)
            sorted_lvl = self._sorted_levels.get(lvl)
            return len(sorted_lvl.tables) if sorted_lvl is not None else 0

    def sstables(self, level: int | None = None) -> tuple[SSTableReader, ...]:
        """Return open SSTables in read-precedence order (all levels or a single level)."""
        with self._lock:
            self._ensure_open()
            if level is None:
                return tuple(self._all_readers())
            lvl = _validate_non_negative_int(level, "level")
            if lvl == 0:
                return tuple(self._l0_tables)
            sorted_lvl = self._sorted_levels.get(lvl)
            return sorted_lvl.tables if sorted_lvl is not None else ()

    def _register_sstable(
        self, path_or_reader: str | Path | SSTableReader, *, level: int = 0
    ) -> SSTableReader:
        """Attach an existing SSTable to ``level`` (used for multi-level integration)."""
        lvl = _validate_non_negative_int(level, "level")
        with self._lock:
            self._ensure_open()
            if isinstance(path_or_reader, SSTableReader):
                reader = path_or_reader
            else:
                reader = SSTableReader.open(path_or_reader)
            match = _SST_PATTERN.match(reader.path.name)
            if match is not None:
                self._next_file_id = max(self._next_file_id, int(match.group(1)) + 1)

            if lvl == 0:
                self._l0_tables.insert(0, reader)
            else:
                existing = self._sorted_levels.get(lvl)
                tables = list(existing.tables) if existing is not None else []
                tables.append(reader)
                self._sorted_levels[lvl] = _SortedLevel.from_tables(tables)
            return reader

    def _append_single_entry(self, op_type: OpType, key_bytes: bytes, val_bytes: bytes) -> int:
        with self._lock:
            self._ensure_open()
            assert self._wal is not None
            seq = self._next_seq
            entry = MemTableEntry(
                key=InternalKey(user_key=key_bytes, seq=seq, op_type=op_type),
                value=val_bytes,
            )
            self._wal.append(entry)
            self._active_memtable.insert(entry)
            self._last_seq = seq
            self._next_seq = seq + 1
            self._maybe_handle_memtable_full()
            return seq

    def put(self, user_key: bytes, value: bytes) -> int:
        """Insert or overwrite ``user_key`` with ``value`` and return the assigned ``seq``."""
        key_bytes = validate_bytes(user_key, "user_key")
        val_bytes = validate_bytes(value, "value")
        return self._append_single_entry(OpType.PUT, key_bytes, val_bytes)

    def delete(self, user_key: bytes) -> int:
        """Write a deletion tombstone for ``user_key`` and return the assigned ``seq``."""
        key_bytes = validate_bytes(user_key, "user_key")
        return self._append_single_entry(OpType.DELETE, key_bytes, b"")

    def write_batch(
        self,
        batch: WriteBatch | Iterable[tuple[bytes, bytes | None]],
    ) -> int:
        """Atomically apply a batch of mutations and return the highest assigned ``seq``."""
        ops = _normalize_batch_ops(batch)
        with self._lock:
            self._ensure_open()
            if not ops:
                return self._last_seq
            assert self._wal is not None
            base_seq = self._next_seq
            entries = [
                MemTableEntry(
                    key=InternalKey(user_key=key_bytes, seq=base_seq + idx, op_type=op),
                    value=val_bytes,
                )
                for idx, (op, key_bytes, val_bytes) in enumerate(ops)
            ]
            self._wal.write_batch(entries)
            for entry in entries:
                self._active_memtable.insert(entry)
            last_seq = entries[-1].seq
            self._last_seq = last_seq
            self._next_seq = last_seq + 1
            self._maybe_handle_memtable_full()
            return last_seq

    def _maybe_handle_memtable_full(self) -> None:
        if self._active_memtable.approx_size_bytes < self._memtable_size_bytes:
            return
        self._freeze_active_locked()
        if self._auto_flush:
            self._flush_immutables_locked()

    def _freeze_active_locked(self) -> bool:
        if self._active_memtable.is_empty:
            return False
        assert self._wal is not None
        self._wal.rotate()
        seal_seg_id = self._wal.current_segment_id
        self._immutable_memtables.insert(0, (self._active_memtable, seal_seg_id))
        self._active_memtable = SkipListMemTable()
        return True

    def freeze_memtable(self) -> bool:
        """Freeze the active MemTable into an immutable MemTable without flushing to disk."""
        with self._lock:
            self._ensure_open()
            return self._freeze_active_locked()

    def _flush_immutables_locked(self) -> list[SSTableMetadata]:
        assert self._wal is not None
        flushed: list[SSTableMetadata] = []
        # Flush oldest immutable MemTable first so L0 maintains chronological recency.
        while self._immutable_memtables:
            imm, seal_seg_id = self._immutable_memtables[-1]
            if imm.is_empty:
                self._immutable_memtables.pop()
                continue

            file_id = self._next_file_id
            sst_path = self._sst_dir / _sst_filename(file_id)
            meta = SSTableWriter.build(
                sst_path,
                imm.iter_entries(),
                block_size=self._block_size,
                restart_interval=self._restart_interval,
                bits_per_key=self._bits_per_key,
            )
            try:
                reader = SSTableReader.open(sst_path)
            except BaseException:
                sst_path.unlink(missing_ok=True)
                raise
            self._next_file_id = file_id + 1
            self._l0_tables.insert(0, reader)
            self._immutable_memtables.pop()
            _fsync_dir(self._sst_dir)
            if seal_seg_id is not None:
                self._wal.delete_segments_before(seal_seg_id)
            flushed.append(meta)
        return flushed

    def flush(self) -> SSTableMetadata | None:
        """Freeze active MemTable if non-empty and flush all pending MemTables to L0 SSTables."""
        with self._lock:
            self._ensure_open()
            self._freeze_active_locked()
            flushed = self._flush_immutables_locked()
            return flushed[-1] if flushed else None

    def sync(self) -> None:
        """Flush and ``os.fsync`` the active WAL segment."""
        with self._lock:
            self._ensure_open()
            assert self._wal is not None
            self._wal.sync()

    def _get_entry_locked(
        self,
        user_key: bytes,
        effective_seq: int,
        *,
        use_bloom: bool,
    ) -> MemTableEntry | None:
        best_entry: MemTableEntry | None = None

        def _consider(candidate: MemTableEntry | None) -> None:
            nonlocal best_entry
            if candidate is None:
                return
            if best_entry is None or candidate.key < best_entry.key:
                best_entry = candidate

        def _can_improve(max_seq: int | None) -> bool:
            if max_seq is None:
                return False
            return best_entry is None or max_seq >= best_entry.seq

        # 1. Active MemTable
        if (
            self._active_memtable.min_seq is not None
            and self._active_memtable.min_seq <= effective_seq
            and _can_improve(self._active_memtable.max_seq)
        ):
            _consider(self._active_memtable.get_entry(user_key, read_seq=effective_seq))

        # 2. Immutable MemTables (newest to oldest)
        for imm, _ in self._immutable_memtables:
            if (
                imm.min_seq is not None
                and imm.min_seq <= effective_seq
                and _can_improve(imm.max_seq)
            ):
                _consider(imm.get_entry(user_key, read_seq=effective_seq))

        # 3. L0 SSTables (newest to oldest; key ranges may overlap)
        for reader in self._l0_tables:
            meta = reader.metadata
            if (
                meta.min_seq is not None
                and meta.min_seq <= effective_seq
                and _can_improve(meta.max_seq)
            ):
                _consider(
                    reader.get_entry(user_key, read_seq=effective_seq, use_bloom=use_bloom)
                )

        # 4. L1+ SSTables (disjoint key ranges per level)
        for level_num in sorted(self._sorted_levels):
            sorted_lvl = self._sorted_levels[level_num]
            if not _can_improve(sorted_lvl.max_seq):
                continue
            _consider(
                _lookup_sorted_level(
                    sorted_lvl,
                    user_key,
                    effective_seq,
                    use_bloom=use_bloom,
                )
            )

        return best_entry

    def get_entry(
        self,
        user_key: bytes,
        read_seq: int | None = None,
        *,
        use_bloom: bool = True,
    ) -> MemTableEntry | None:
        """Return the newest visible ``MemTableEntry`` (including tombstones) at ``read_seq``."""
        key_bytes = validate_bytes(user_key, "user_key")
        with self._lock:
            self._ensure_open()
            effective_seq = (
                self._last_seq if read_seq is None else validate_seq(read_seq, "read_seq")
            )
            return self._get_entry_locked(
                key_bytes, effective_seq, use_bloom=use_bloom
            )

    def get(
        self,
        user_key: bytes,
        read_seq: int | None = None,
        *,
        use_bloom: bool = True,
    ) -> bytes | None:
        """Return the value visible at ``read_seq``, or ``None`` if missing or deleted."""
        entry = self.get_entry(user_key, read_seq=read_seq, use_bloom=use_bloom)
        if entry is None or entry.is_tombstone:
            return None
        return entry.value

    def __contains__(self, user_key: object) -> bool:
        if not isinstance(user_key, bytes):
            return False
        return self.get(user_key) is not None

    def _collect_scan_sources_locked(
        self,
        *,
        start_key: bytes | None,
        end_key: bytes | None,
        inclusive_end: bool,
        effective_seq: int | None,
    ) -> list[Iterable[MemTableEntry]]:
        sources: list[Iterable[MemTableEntry]] = []

        if not self._active_memtable.is_empty and (
            effective_seq is None
            or (
                self._active_memtable.min_seq is not None
                and self._active_memtable.min_seq <= effective_seq
            )
        ):
            sources.append(
                self._active_memtable.iter_entries(
                    start_key=start_key,
                    end_key=end_key,
                    inclusive_end=inclusive_end,
                )
            )

        for imm, _ in self._immutable_memtables:
            if not imm.is_empty and (
                effective_seq is None
                or (imm.min_seq is not None and imm.min_seq <= effective_seq)
            ):
                sources.append(
                    imm.iter_entries(
                        start_key=start_key,
                        end_key=end_key,
                        inclusive_end=inclusive_end,
                    )
                )

        for reader in self._l0_tables:
            if _table_overlaps_scan(
                reader.metadata,
                start_key=start_key,
                end_key=end_key,
                inclusive_end=inclusive_end,
                effective_seq=effective_seq,
            ):
                sources.append(
                    reader.iter_entries(
                        start_key=start_key,
                        end_key=end_key,
                        inclusive_end=inclusive_end,
                    )
                )

        for level_num in sorted(self._sorted_levels):
            sorted_lvl = self._sorted_levels[level_num]
            if any(
                _table_overlaps_scan(
                    reader.metadata,
                    start_key=start_key,
                    end_key=end_key,
                    inclusive_end=inclusive_end,
                    effective_seq=effective_seq,
                )
                for reader in sorted_lvl.tables
            ):
                sources.append(
                    _iter_sorted_level(
                        sorted_lvl,
                        start_key=start_key,
                        end_key=end_key,
                        inclusive_end=inclusive_end,
                        effective_seq=effective_seq,
                    )
                )

        return sources

    def iter_entries(
        self,
        start_key: bytes | None = None,
        end_key: bytes | None = None,
        *,
        inclusive_end: bool = False,
    ) -> Iterator[MemTableEntry]:
        """Yield raw internal entries in ``InternalKey`` order across all storage levels."""
        start, end, empty_range = normalize_scan_bounds(start_key, end_key, inclusive_end)
        with self._lock:
            self._ensure_open()
            if empty_range:
                return iter(())
            sources = self._collect_scan_sources_locked(
                start_key=start,
                end_key=end,
                inclusive_end=inclusive_end,
                effective_seq=None,
            )

        def _iterate() -> Iterator[MemTableEntry]:
            self._ensure_open()
            for entry in _merge_raw_entries(
                sources,
                start_key=start,
                end_key=end,
                inclusive_end=inclusive_end,
            ):
                self._ensure_open()
                yield entry

        return _iterate()

    def scan(
        self,
        start_key: bytes | None = None,
        end_key: bytes | None = None,
        read_seq: int | None = None,
        *,
        inclusive_end: bool = False,
    ) -> DBIterator:
        """Return a deduplicating k-way :class:`DBIterator` over ``[start_key, end_key)``."""
        start, end, empty_range = normalize_scan_bounds(start_key, end_key, inclusive_end)
        with self._lock:
            self._ensure_open()
            effective_seq = (
                self._last_seq if read_seq is None else validate_seq(read_seq, "read_seq")
            )
            sources = (
                []
                if empty_range
                else self._collect_scan_sources_locked(
                    start_key=start,
                    end_key=end,
                    inclusive_end=inclusive_end,
                    effective_seq=effective_seq,
                )
            )
        return DBIterator(
            sources,
            read_seq=effective_seq,
            start_key=start,
            end_key=end,
            inclusive_end=inclusive_end,
            ensure_open=self._ensure_open,
        )

    def close(self) -> None:
        """Sync and close the WAL and all open SSTable readers."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            first_exc: BaseException | None = None

            for reader in self._all_readers():
                try:
                    reader.close()
                except BaseException as exc:
                    if first_exc is None:
                        first_exc = exc

            self._l0_tables.clear()
            self._sorted_levels.clear()
            self._immutable_memtables.clear()
            self._active_memtable = SkipListMemTable()

            if self._wal is not None:
                try:
                    self._wal.close()
                except BaseException as exc:
                    if first_exc is None:
                        first_exc = exc
                finally:
                    self._wal = None

            if first_exc is not None:
                raise first_exc
