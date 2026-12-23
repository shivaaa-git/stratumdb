"""DBEngine coordinating MemTables, WAL durability, L0 flushes, and k-way scans."""

from __future__ import annotations

import heapq
import threading
import weakref
from bisect import bisect_left
from collections.abc import Callable, Iterable, Iterator
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

from stratumdb.bloom import DEFAULT_BITS_PER_KEY
from stratumdb.compactor import (
    DEFAULT_L0_COMPACTION_TRIGGER,
    DEFAULT_L1_MAX_BYTES,
    DEFAULT_LEVEL_SIZE_MULTIPLIER,
    DEFAULT_MAX_LEVELS,
    DEFAULT_TARGET_FILE_SIZE_BYTES,
    CompactionConfig,
    CompactionResult,
    CompactionStats,
    Compactor,
    gc_orphaned_sstables,
    parse_sst_file_id,
    sst_filename,
)
from stratumdb.manifest import (
    DEFAULT_COMPARATOR_NAME,
    FileMetaData,
    Manifest,
    ManifestRecoveryStats,
    VersionEdit,
    VersionSet,
)
from stratumdb.memtable import SkipListMemTable
from stratumdb.sstable import (
    DEFAULT_BLOCK_SIZE,
    DEFAULT_RESTART_INTERVAL,
    SSTableMetadata,
    SSTableReader,
    SSTableWriter,
)
from stratumdb.tx import Snapshot, Transaction, TransactionManager
from stratumdb.types import (
    InternalKey,
    MemTableEntry,
    OpType,
    fsync_dir,
    normalize_scan_bounds,
    past_end_key,
    resolve_read_seq,
    validate_bytes,
    validate_non_negative_int,
    validate_positive_int,
    validate_seq,
)
from stratumdb.wal import (
    DEFAULT_MAX_SEGMENT_BYTES,
    FsyncMode,
    WALRecoveryStats,
    WriteAheadLog,
)

DEFAULT_MEMTABLE_SIZE_BYTES: int = 4 * 1024 * 1024

_HeapItem = tuple[InternalKey, int, MemTableEntry, Iterator[MemTableEntry]]


@dataclass(frozen=True, slots=True)
class EngineStats:
    """Cumulative session I/O, space, and write-amplification metrics."""

    logical_bytes_written: int
    wal_bytes_written: int
    flush_bytes_written: int
    compaction_bytes_written: int
    manifest_bytes_written: int
    total_physical_bytes_written: int
    write_amplification: float
    sstable_write_amplification: float
    last_seq: int
    active_memtable_bytes: int
    active_memtable_count: int
    immutable_memtable_count: int
    total_sstables: int
    total_sstable_bytes: int
    level_counts: dict[int, int]
    level_bytes: dict[int, int]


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


def _validate_bits_per_key(value: object) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"bits_per_key must be an int or None, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"bits_per_key must be >= 0, got {value}")
    return value


def _file_meta_from_reader(
    level: int, file_id: int, reader: SSTableReader
) -> FileMetaData:
    meta = reader.metadata
    return FileMetaData(
        level=level,
        file_id=file_id,
        file_size=reader.file_size,
        entry_count=meta.entry_count,
        min_key=meta.min_key,
        max_key=meta.max_key,
        min_seq=meta.min_seq,
        max_seq=meta.max_seq,
    )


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
        on_close: Callable[[], None] | None = None,
    ) -> None:
        start, end, empty_range = normalize_scan_bounds(start_key, end_key, inclusive_end)
        self._read_seq = resolve_read_seq(read_seq)
        self._start_key = start
        self._end_key = end
        self._inclusive_end = inclusive_end
        self._ensure_open = ensure_open
        self._on_close = on_close
        self._notified_close = False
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

    def _notify_closed(self) -> None:
        if self._notified_close:
            return
        self._notified_close = True
        if self._on_close is not None:
            with suppress(Exception):
                self._on_close()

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
        self._notify_closed()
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
        self._notify_closed()


class DBEngine:
    """Crash-safe LSM-tree storage engine with WAL, MANIFEST, compaction, and scans."""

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
        auto_compact: bool = False,
        l0_compaction_trigger: int = DEFAULT_L0_COMPACTION_TRIGGER,
        l1_max_bytes: int = DEFAULT_L1_MAX_BYTES,
        level_size_multiplier: int = DEFAULT_LEVEL_SIZE_MULTIPLIER,
        target_file_size_bytes: int = DEFAULT_TARGET_FILE_SIZE_BYTES,
        max_levels: int = DEFAULT_MAX_LEVELS,
        manifest_fsync: bool = True,
        strict_wal_recovery: bool = False,
        strict_manifest_recovery: bool = False,
        verify_sstables_on_open: bool = False,
        create_if_missing: bool = True,
    ) -> None:
        self._db_dir = Path(db_dir)
        self._memtable_size_bytes = validate_positive_int(
            memtable_size_bytes, "memtable_size_bytes"
        )
        self._block_size = validate_positive_int(block_size, "block_size")
        self._restart_interval = validate_positive_int(restart_interval, "restart_interval")
        self._bits_per_key = _validate_bits_per_key(bits_per_key)
        for flag_name, flag_val in (
            ("auto_flush", auto_flush),
            ("auto_compact", auto_compact),
            ("manifest_fsync", manifest_fsync),
            ("strict_manifest_recovery", strict_manifest_recovery),
        ):
            if not isinstance(flag_val, bool):
                raise TypeError(f"{flag_name} must be a bool, got {type(flag_val).__name__}")
        self._auto_flush = auto_flush
        self._auto_compact = auto_compact
        self._compaction_config = CompactionConfig(
            l0_compaction_trigger=l0_compaction_trigger,
            l1_max_bytes=l1_max_bytes,
            level_size_multiplier=level_size_multiplier,
            target_file_size_bytes=target_file_size_bytes,
            max_levels=max_levels,
            block_size=self._block_size,
            restart_interval=self._restart_interval,
            bits_per_key=self._bits_per_key,
        )

        if self._db_dir.exists():
            if not self._db_dir.is_dir():
                raise NotADirectoryError(f"db_dir is not a directory: {self._db_dir}")
        elif not create_if_missing:
            raise FileNotFoundError(f"Database directory does not exist: {self._db_dir}")
        else:
            self._db_dir.mkdir(parents=True, exist_ok=True)

        self._wal_dir = self._db_dir / "wal"
        self._sst_dir = self._db_dir / "sst"
        self._manifest_path = self._db_dir / "MANIFEST"
        self._wal_dir.mkdir(parents=True, exist_ok=True)
        self._sst_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._closed = False
        self._snapshot_sources: weakref.WeakSet[TransactionManager] = weakref.WeakSet()
        self._tx_manager = TransactionManager(self, lock=self._lock)
        self._active_memtable = SkipListMemTable()
        self._immutable_memtables: list[tuple[SkipListMemTable, int | None]] = []
        self._l0_tables: list[SSTableReader] = []
        self._sorted_levels: dict[int, _SortedLevel] = {}
        self._readers_by_id: dict[int, SSTableReader] = {}
        self._retired_readers: list[SSTableReader] = []
        self._active_iterators: weakref.WeakSet[DBIterator] = weakref.WeakSet()
        self._next_file_id = 1
        self._last_seq = 0
        self._next_seq = 1
        self._last_gc_files: tuple[Path, ...] = ()
        self._last_compaction_stats: tuple[CompactionStats, ...] = ()
        self._logical_bytes_written = 0
        self._wal_bytes_written = 0
        self._flush_bytes_written = 0
        self._compaction_bytes_written = 0
        self._wal: WriteAheadLog | None = None
        self._manifest: Manifest | None = None
        self._compactor: Compactor | None = None

        try:
            max_flushed_seq = self._load_existing_state(
                verify_all_blocks=verify_sstables_on_open,
                manifest_fsync=manifest_fsync,
                strict_manifest_recovery=strict_manifest_recovery,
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
        auto_compact: bool = False,
        l0_compaction_trigger: int = DEFAULT_L0_COMPACTION_TRIGGER,
        l1_max_bytes: int = DEFAULT_L1_MAX_BYTES,
        level_size_multiplier: int = DEFAULT_LEVEL_SIZE_MULTIPLIER,
        target_file_size_bytes: int = DEFAULT_TARGET_FILE_SIZE_BYTES,
        max_levels: int = DEFAULT_MAX_LEVELS,
        manifest_fsync: bool = True,
        strict_wal_recovery: bool = False,
        strict_manifest_recovery: bool = False,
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
            auto_compact=auto_compact,
            l0_compaction_trigger=l0_compaction_trigger,
            l1_max_bytes=l1_max_bytes,
            level_size_multiplier=level_size_multiplier,
            target_file_size_bytes=target_file_size_bytes,
            max_levels=max_levels,
            manifest_fsync=manifest_fsync,
            strict_wal_recovery=strict_wal_recovery,
            strict_manifest_recovery=strict_manifest_recovery,
            verify_sstables_on_open=verify_sstables_on_open,
            create_if_missing=create_if_missing,
        )

    def _cleanup_on_failed_init(self) -> None:
        self._closed = True
        if self._wal is not None:
            with suppress(Exception):
                self._wal.close()
            self._wal = None
        if self._manifest is not None:
            with suppress(Exception):
                self._manifest.close()
            self._manifest = None
        for reader in [*self._all_readers(), *self._retired_readers]:
            with suppress(Exception):
                reader.close()
        self._l0_tables.clear()
        self._sorted_levels.clear()
        self._readers_by_id.clear()
        self._retired_readers.clear()

    def _load_existing_state(
        self,
        *,
        verify_all_blocks: bool,
        manifest_fsync: bool,
        strict_manifest_recovery: bool,
    ) -> int | None:
        manifest_exists = self._manifest_path.exists()
        manifest = Manifest(self._manifest_path, fsync=manifest_fsync)
        self._manifest = manifest
        version_set = manifest.recover(strict=strict_manifest_recovery)

        max_flushed_seq: int | None = None
        if manifest_exists:
            self._last_gc_files = gc_orphaned_sstables(
                self._sst_dir, version_set.live_file_ids()
            )
            for lvl in version_set.populated_levels():
                level_readers: list[SSTableReader] = []
                for meta in version_set.files_at(lvl):
                    sst_path = self._sst_dir / sst_filename(meta.file_id)
                    reader = SSTableReader.open(
                        sst_path, verify_all_blocks=verify_all_blocks
                    )
                    self._readers_by_id[meta.file_id] = reader
                    level_readers.append(reader)
                if lvl == 0:
                    self._l0_tables.extend(level_readers)
                else:
                    self._sorted_levels[lvl] = _SortedLevel.from_tables(level_readers)

            max_sst_seq = max(
                (
                    reader.metadata.max_seq
                    for reader in self._all_readers()
                    if reader.metadata.max_seq is not None
                ),
                default=None,
            )
            if version_set.last_seq > 0 or max_sst_seq is not None:
                max_flushed_seq = max(version_set.last_seq, max_sst_seq or 0)
            self._next_file_id = version_set.next_file_id
        else:
            # Fresh database or legacy pre-MANIFEST SSTable directory bootstrap.
            discovered: list[tuple[int, Path]] = []
            max_file_id = 0
            for child in self._sst_dir.iterdir():
                if not child.is_file():
                    continue
                if child.name.startswith(".") and child.name.endswith(".tmp"):
                    child.unlink(missing_ok=True)
                    continue
                file_id = parse_sst_file_id(child.name)
                if file_id is not None and file_id >= 1:
                    max_file_id = max(max_file_id, file_id)
                    discovered.append((file_id, child))

            discovered.sort(key=lambda item: item[0], reverse=True)
            bootstrap_files: list[FileMetaData] = []
            for file_id, sst_path in discovered:
                reader = SSTableReader.open(sst_path, verify_all_blocks=verify_all_blocks)
                self._l0_tables.append(reader)
                self._readers_by_id[file_id] = reader
                bootstrap_files.append(_file_meta_from_reader(0, file_id, reader))
                if reader.metadata.max_seq is not None:
                    max_flushed_seq = (
                        reader.metadata.max_seq
                        if max_flushed_seq is None
                        else max(max_flushed_seq, reader.metadata.max_seq)
                    )

            self._next_file_id = max_file_id + 1
            manifest.append_edit(
                VersionEdit(
                    added_files=tuple(bootstrap_files),
                    next_file_id=self._next_file_id,
                    last_seq=max_flushed_seq or 0,
                    comparator_name=DEFAULT_COMPARATOR_NAME,
                )
            )
            fsync_dir(self._db_dir)

        self._compactor = Compactor(
            self._sst_dir,
            manifest,
            config=self._compaction_config,
        )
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
    def manifest_path(self) -> Path:
        """Path to the MANIFEST VersionEdit append log."""
        return self._manifest_path

    @property
    def manifest(self) -> Manifest:
        """Active :class:`Manifest` managing LSM version history."""
        assert self._manifest is not None
        return self._manifest

    @property
    def version_set(self) -> VersionSet:
        """Current :class:`VersionSet` snapshot recorded by MANIFEST."""
        assert self._manifest is not None
        return self._manifest.version_set

    @property
    def last_gc_files(self) -> tuple[Path, ...]:
        """Orphaned SSTable/temp paths removed at database startup."""
        return self._last_gc_files

    @property
    def last_manifest_recovery(self) -> ManifestRecoveryStats | None:
        """MANIFEST recovery statistics recorded when this engine opened."""
        assert self._manifest is not None
        return self._manifest.last_recovery

    @property
    def last_compaction_stats(self) -> tuple[CompactionStats, ...]:
        """Metrics from the most recent compaction run."""
        with self._lock:
            return self._last_compaction_stats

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

    @property
    def oldest_snapshot_seq(self) -> int | None:
        """Smallest active snapshot/transaction ``read_seq`` watermark, if any."""
        with self._lock:
            return self._resolve_snapshot_watermark_locked(None)

    @property
    def active_snapshot_count(self) -> int:
        """Number of active snapshots and transactions pinning a watermark."""
        with self._lock:
            return sum(src.active_snapshot_count for src in self._snapshot_sources)

    @property
    def active_tx_count(self) -> int:
        """Number of currently active MVCC transactions."""
        with self._lock:
            return sum(src.active_tx_count for src in self._snapshot_sources)

    def _register_snapshot_source(self, source: TransactionManager) -> None:
        self._snapshot_sources.add(source)

    def _resolve_snapshot_watermark_locked(
        self, explicit_watermark: int | None
    ) -> int | None:
        candidates = [
            w
            for w in (src.oldest_snapshot_seq for src in self._snapshot_sources)
            if w is not None
        ]
        if explicit_watermark is not None:
            candidates.append(explicit_watermark)
        return min(candidates) if candidates else None

    def _record_committed_entries_locked(self, entries: Iterable[MemTableEntry]) -> None:
        active_sources = [
            src for src in self._snapshot_sources if src.active_tx_count > 0
        ]
        if not active_sources:
            return
        pairs = [(entry.user_key, entry.seq) for entry in entries]
        for src in active_sources:
            src.record_commits(pairs)

    def snapshot(self) -> Snapshot:
        """Capture an immutable MVCC :class:`Snapshot` pinned at current ``last_seq``."""
        return self._tx_manager.snapshot()

    def begin_tx(self, read_only: bool = False) -> Transaction:
        """Start an MVCC Snapshot Isolation :class:`Transaction`."""
        return self._tx_manager.begin_tx(read_only=read_only)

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
            lvl = validate_non_negative_int(level, "level")
            if lvl == 0:
                return len(self._l0_tables)
            sorted_lvl = self._sorted_levels.get(lvl)
            return len(sorted_lvl.tables) if sorted_lvl is not None else 0

    def level_bytes(self, level: int | None = None) -> int:
        """Return total SSTable byte size across all levels or a single ``level``."""
        with self._lock:
            self._ensure_open()
            if level is None:
                return sum(reader.file_size for reader in self._all_readers())
            lvl = validate_non_negative_int(level, "level")
            if lvl == 0:
                return sum(reader.file_size for reader in self._l0_tables)
            sorted_lvl = self._sorted_levels.get(lvl)
            return (
                sum(reader.file_size for reader in sorted_lvl.tables)
                if sorted_lvl is not None
                else 0
            )

    def sstables(self, level: int | None = None) -> tuple[SSTableReader, ...]:
        """Return open SSTables in read-precedence order (all levels or a single level)."""
        with self._lock:
            self._ensure_open()
            if level is None:
                return tuple(self._all_readers())
            lvl = validate_non_negative_int(level, "level")
            if lvl == 0:
                return tuple(self._l0_tables)
            sorted_lvl = self._sorted_levels.get(lvl)
            return sorted_lvl.tables if sorted_lvl is not None else ()

    def _register_sstable(
        self, path_or_reader: str | Path | SSTableReader, *, level: int = 0
    ) -> SSTableReader:
        """Attach an existing SSTable to ``level`` (used for multi-level integration)."""
        lvl = validate_non_negative_int(level, "level")
        with self._lock:
            self._ensure_open()
            opened_here = not isinstance(path_or_reader, SSTableReader)
            reader = (
                path_or_reader
                if isinstance(path_or_reader, SSTableReader)
                else SSTableReader.open(path_or_reader)
            )
            file_id = parse_sst_file_id(reader.path.name)
            try:
                if lvl == 0:
                    new_sorted = None
                else:
                    existing = self._sorted_levels.get(lvl)
                    tables = list(existing.tables) if existing is not None else []
                    tables.append(reader)
                    new_sorted = _SortedLevel.from_tables(tables)
            except BaseException:
                if opened_here:
                    reader.close()
                raise

            if (
                self._manifest is not None
                and file_id is not None
                and file_id >= 1
                and reader.path.parent == self._sst_dir
            ):
                file_meta = _file_meta_from_reader(lvl, file_id, reader)
                try:
                    self._manifest.append_edit(
                        VersionEdit(
                            added_files=(file_meta,),
                            next_file_id=max(self._next_file_id, file_id + 1),
                        )
                    )
                except BaseException:
                    if opened_here:
                        reader.close()
                    raise

            if lvl == 0:
                self._l0_tables.insert(0, reader)
            else:
                assert new_sorted is not None
                self._sorted_levels[lvl] = new_sorted

            if file_id is not None and file_id >= 1:
                self._next_file_id = max(self._next_file_id, file_id + 1)
                self._readers_by_id[file_id] = reader
            return reader

    def stats(self) -> EngineStats:
        """Return a snapshot of cumulative session I/O and LSM storage metrics."""
        with self._lock:
            self._ensure_open()
            assert self._manifest is not None
            manifest_bytes = self._manifest.bytes_written
            total_physical = (
                self._wal_bytes_written
                + self._flush_bytes_written
                + self._compaction_bytes_written
                + manifest_bytes
            )
            logical = self._logical_bytes_written
            waf = total_physical / logical if logical > 0 else 0.0
            sst_waf = (
                (self._flush_bytes_written + self._compaction_bytes_written) / logical
                if logical > 0
                else 0.0
            )
            level_counts: dict[int, int] = {}
            level_byte_sizes: dict[int, int] = {}
            if self._l0_tables:
                level_counts[0] = len(self._l0_tables)
                level_byte_sizes[0] = sum(r.file_size for r in self._l0_tables)
            for lvl in sorted(self._sorted_levels):
                tables = self._sorted_levels[lvl].tables
                if tables:
                    level_counts[lvl] = len(tables)
                    level_byte_sizes[lvl] = sum(r.file_size for r in tables)
            return EngineStats(
                logical_bytes_written=logical,
                wal_bytes_written=self._wal_bytes_written,
                flush_bytes_written=self._flush_bytes_written,
                compaction_bytes_written=self._compaction_bytes_written,
                manifest_bytes_written=manifest_bytes,
                total_physical_bytes_written=total_physical,
                write_amplification=waf,
                sstable_write_amplification=sst_waf,
                last_seq=self._last_seq,
                active_memtable_bytes=self._active_memtable.approx_size_bytes,
                active_memtable_count=len(self._active_memtable),
                immutable_memtable_count=len(self._immutable_memtables),
                total_sstables=sum(level_counts.values()),
                total_sstable_bytes=sum(level_byte_sizes.values()),
                level_counts=level_counts,
                level_bytes=level_byte_sizes,
            )

    def _append_single_entry(self, op_type: OpType, key_bytes: bytes, val_bytes: bytes) -> int:
        with self._lock:
            self._ensure_open()
            assert self._wal is not None
            seq = self._next_seq
            entry = MemTableEntry(
                key=InternalKey(user_key=key_bytes, seq=seq, op_type=op_type),
                value=val_bytes,
            )
            wal_written = self._wal.append(entry)
            self._wal_bytes_written += wal_written
            self._logical_bytes_written += len(key_bytes) + len(val_bytes)
            self._active_memtable.insert(entry)
            self._last_seq = seq
            self._next_seq = seq + 1
            self._record_committed_entries_locked((entry,))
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
            wal_written = self._wal.write_batch(entries)
            self._wal_bytes_written += wal_written
            self._logical_bytes_written += sum(
                len(entry.user_key) + len(entry.value) for entry in entries
            )
            for entry in entries:
                self._active_memtable.insert(entry)
            last_seq = entries[-1].seq
            self._last_seq = last_seq
            self._next_seq = last_seq + 1
            self._record_committed_entries_locked(entries)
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

    def _allocate_file_id_locked(self) -> int:
        file_id = self._next_file_id
        self._next_file_id = file_id + 1
        return file_id

    def _reclaim_retired_readers_locked(self) -> None:
        if self._closed or self._active_iterators or not self._retired_readers:
            return
        for reader in self._retired_readers:
            with suppress(Exception):
                reader.close()
        self._retired_readers.clear()

    def _apply_compaction_result_locked(self, result: CompactionResult) -> None:
        assert self._manifest is not None
        self._next_file_id = max(
            self._next_file_id, self._manifest.version_set.next_file_id
        )

        if result.plan.is_trivial_move:
            src = result.plan.source_files[0]
            dst = result.added_files[0]
            src_lvl = self._sorted_levels.get(src.level)
            if src_lvl is not None:
                remaining = [
                    r for r in src_lvl.tables if parse_sst_file_id(r.path.name) != src.file_id
                ]
                if remaining:
                    self._sorted_levels[src.level] = _SortedLevel.from_tables(remaining)
                else:
                    self._sorted_levels.pop(src.level, None)
            moved_reader = self._readers_by_id.get(src.file_id)
            if moved_reader is None:
                moved_reader = SSTableReader.open(self._sst_dir / sst_filename(dst.file_id))
                self._readers_by_id[dst.file_id] = moved_reader
            dst_lvl = self._sorted_levels.get(dst.level)
            dst_tables = list(dst_lvl.tables) if dst_lvl is not None else []
            dst_tables.append(moved_reader)
            self._sorted_levels[dst.level] = _SortedLevel.from_tables(dst_tables)
            return

        new_readers: list[tuple[FileMetaData, SSTableReader]] = []
        try:
            for meta in result.added_files:
                new_path = self._sst_dir / sst_filename(meta.file_id)
                new_readers.append((meta, SSTableReader.open(new_path)))
        except BaseException:
            for _, reader in new_readers:
                with suppress(Exception):
                    reader.close()
            raise

        deleted_ids_by_level: dict[int, set[int]] = {}
        for meta in result.deleted_files:
            deleted_ids_by_level.setdefault(meta.level, set()).add(meta.file_id)

        old_readers: list[SSTableReader] = []
        for meta in result.deleted_files:
            old_reader = self._readers_by_id.pop(meta.file_id, None)
            if old_reader is not None:
                old_readers.append(old_reader)

        if 0 in deleted_ids_by_level:
            del_l0 = deleted_ids_by_level[0]
            self._l0_tables = [
                r
                for r in self._l0_tables
                if parse_sst_file_id(r.path.name) not in del_l0
            ]

        for lvl, del_ids in deleted_ids_by_level.items():
            if lvl == 0:
                continue
            existing = self._sorted_levels.get(lvl)
            if existing is None:
                continue
            kept = [
                r
                for r in existing.tables
                if parse_sst_file_id(r.path.name) not in del_ids
            ]
            if kept:
                self._sorted_levels[lvl] = _SortedLevel.from_tables(kept)
            else:
                self._sorted_levels.pop(lvl, None)

        target_lvl = result.plan.target_level
        if not result.plan.is_trivial_move:
            self._compaction_bytes_written += result.stats.output_bytes
        if target_lvl == 0:
            for meta, reader in reversed(new_readers):
                self._l0_tables.insert(0, reader)
                self._readers_by_id[meta.file_id] = reader
        elif new_readers:
            existing_target = self._sorted_levels.get(target_lvl)
            combined = list(existing_target.tables) if existing_target is not None else []
            for meta, reader in new_readers:
                combined.append(reader)
                self._readers_by_id[meta.file_id] = reader
            self._sorted_levels[target_lvl] = _SortedLevel.from_tables(combined)

        if self._active_iterators:
            self._retired_readers.extend(old_readers)
        else:
            for old_reader in old_readers:
                with suppress(Exception):
                    old_reader.close()

        unlinked = False
        for meta in result.deleted_files:
            old_path = self._sst_dir / sst_filename(meta.file_id)
            if old_path.exists():
                old_path.unlink(missing_ok=True)
                unlinked = True
        if unlinked:
            fsync_dir(self._sst_dir)

    def _maybe_compact_locked(
        self,
        *,
        oldest_snapshot_seq: int | None = None,
    ) -> list[CompactionStats]:
        assert self._compactor is not None
        effective_watermark = self._resolve_snapshot_watermark_locked(
            oldest_snapshot_seq
        )
        results = self._compactor.maybe_compact(
            oldest_snapshot_seq=effective_watermark,
            readers_by_id=self._readers_by_id,
            allocate_file_id=self._allocate_file_id_locked,
            unlink_deleted=False,
            on_step=self._apply_compaction_result_locked,
        )
        stats = [res.stats for res in results]
        if stats:
            self._last_compaction_stats = tuple(stats)
        return stats

    def _flush_immutables_locked(self) -> list[SSTableMetadata]:
        assert self._wal is not None
        assert self._manifest is not None
        flushed: list[SSTableMetadata] = []
        # Flush oldest immutable MemTable first so L0 maintains chronological recency.
        while self._immutable_memtables:
            imm, seal_seg_id = self._immutable_memtables[-1]
            if imm.is_empty:
                self._immutable_memtables.pop()
                continue

            file_id = self._allocate_file_id_locked()
            sst_path = self._sst_dir / sst_filename(file_id)
            try:
                meta = SSTableWriter.build(
                    sst_path,
                    imm.iter_entries(),
                    block_size=self._block_size,
                    restart_interval=self._restart_interval,
                    bits_per_key=self._bits_per_key,
                )
            except BaseException:
                self._next_file_id = file_id
                raise

            reader: SSTableReader | None = None
            try:
                reader = SSTableReader.open(sst_path)
                fsync_dir(self._sst_dir)
                file_meta = _file_meta_from_reader(0, file_id, reader)
                edit_last_seq = max(
                    self._manifest.version_set.last_seq, imm.max_seq or 0
                )
                self._manifest.append_edit(
                    VersionEdit(
                        added_files=(file_meta,),
                        next_file_id=file_id + 1,
                        last_seq=edit_last_seq,
                        wal_min_segment_id=seal_seg_id,
                    )
                )
            except BaseException:
                if reader is not None:
                    with suppress(Exception):
                        reader.close()
                sst_path.unlink(missing_ok=True)
                self._next_file_id = file_id
                raise

            self._next_file_id = max(
                self._next_file_id, self._manifest.version_set.next_file_id
            )
            self._l0_tables.insert(0, reader)
            self._readers_by_id[file_id] = reader
            self._flush_bytes_written += file_meta.file_size
            self._immutable_memtables.pop()
            if seal_seg_id is not None:
                self._wal.delete_segments_before(seal_seg_id)
            flushed.append(meta)

        if flushed and self._auto_compact:
            self._maybe_compact_locked()
        return flushed

    def flush(self) -> SSTableMetadata | None:
        """Freeze active MemTable if non-empty and flush all pending MemTables to L0 SSTables."""
        with self._lock:
            self._ensure_open()
            self._freeze_active_locked()
            flushed = self._flush_immutables_locked()
            return flushed[-1] if flushed else None

    def maybe_compact(
        self,
        *,
        oldest_snapshot_seq: int | None = None,
    ) -> list[CompactionStats]:
        """Run leveled compactions if any level exceeds its configured threshold."""
        if oldest_snapshot_seq is not None:
            validate_seq(oldest_snapshot_seq, "oldest_snapshot_seq")
        with self._lock:
            self._ensure_open()
            return self._maybe_compact_locked(oldest_snapshot_seq=oldest_snapshot_seq)

    def compact(
        self,
        start_key: bytes | None = None,
        end_key: bytes | None = None,
        *,
        inclusive_end: bool = True,
        flush: bool = True,
        oldest_snapshot_seq: int | None = None,
    ) -> list[CompactionStats]:
        """Compact all files intersecting ``[start_key, end_key]`` down to bottommost level."""
        if not isinstance(flush, bool):
            raise TypeError(f"flush must be a bool, got {type(flush).__name__}")
        if oldest_snapshot_seq is not None:
            validate_seq(oldest_snapshot_seq, "oldest_snapshot_seq")
        with self._lock:
            self._ensure_open()
            assert self._compactor is not None
            if flush:
                self._freeze_active_locked()
                self._flush_immutables_locked()
            effective_watermark = self._resolve_snapshot_watermark_locked(
                oldest_snapshot_seq
            )
            results = self._compactor.compact_range(
                start_key,
                end_key,
                inclusive_end=inclusive_end,
                oldest_snapshot_seq=effective_watermark,
                readers_by_id=self._readers_by_id,
                allocate_file_id=self._allocate_file_id_locked,
                unlink_deleted=False,
                on_step=self._apply_compaction_result_locked,
            )
            stats = [res.stats for res in results]
            if stats:
                self._last_compaction_stats = tuple(stats)
            return stats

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
            it_ref: weakref.ref[DBIterator] | None = None
            engine_ref = weakref.ref(self)

            def _release() -> None:
                engine = engine_ref()
                if engine is None:
                    return
                with engine._lock:
                    if it_ref is not None:
                        target = it_ref()
                        if target is not None:
                            engine._active_iterators.discard(target)
                    engine._reclaim_retired_readers_locked()

            it = DBIterator(
                sources,
                read_seq=effective_seq,
                start_key=start,
                end_key=end,
                inclusive_end=inclusive_end,
                ensure_open=self._ensure_open,
                on_close=_release,
            )
            it_ref = weakref.ref(it)
            self._active_iterators.add(it)
            weakref.finalize(it, _release)
            return it

    def close(self) -> None:
        """Sync and close the WAL, MANIFEST, and all open SSTable readers."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            first_exc: BaseException | None = None

            for reader in [*self._all_readers(), *self._retired_readers]:
                try:
                    reader.close()
                except BaseException as exc:
                    if first_exc is None:
                        first_exc = exc

            self._l0_tables.clear()
            self._sorted_levels.clear()
            self._readers_by_id.clear()
            self._retired_readers.clear()
            self._immutable_memtables.clear()
            self._active_memtable = SkipListMemTable()

            if self._manifest is not None:
                try:
                    self._manifest.close()
                except BaseException as exc:
                    if first_exc is None:
                        first_exc = exc
                finally:
                    self._manifest = None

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
