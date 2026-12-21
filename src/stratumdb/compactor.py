"""Leveled LSM compaction engine, safe tombstone GC, and orphaned SSTable cleanup."""

from __future__ import annotations

import heapq
import re
from bisect import bisect_left
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import ExitStack, suppress
from dataclasses import dataclass
from pathlib import Path

from stratumdb.bloom import DEFAULT_BITS_PER_KEY
from stratumdb.manifest import FileMetaData, Manifest, VersionEdit, VersionSet
from stratumdb.sstable import (
    DEFAULT_BLOCK_SIZE,
    DEFAULT_RESTART_INTERVAL,
    SSTableReader,
    SSTableWriter,
)
from stratumdb.types import (
    MAX_SEQ,
    InternalKey,
    MemTableEntry,
    fsync_dir,
    validate_non_negative_int,
    validate_optional_bytes,
    validate_positive_int,
    validate_seq,
)

DEFAULT_L0_COMPACTION_TRIGGER: int = 4
DEFAULT_L1_MAX_BYTES: int = 10 * 1024 * 1024
DEFAULT_LEVEL_SIZE_MULTIPLIER: int = 10
DEFAULT_TARGET_FILE_SIZE_BYTES: int = 2 * 1024 * 1024
DEFAULT_MAX_LEVELS: int = 7

SST_FILENAME_PATTERN = re.compile(r"^(\d+)\.sst$")

_HeapItem = tuple[InternalKey, int, MemTableEntry, Iterator[MemTableEntry]]


def sst_filename(file_id: int) -> str:
    """Return canonical zero-padded SSTable filename for ``file_id``."""
    validate_positive_int(file_id, "file_id")
    return f"{file_id:06d}.sst"


def parse_sst_file_id(filename: str) -> int | None:
    """Parse numeric ``file_id`` from an SSTable filename, or ``None`` if unmatched."""
    match = SST_FILENAME_PATTERN.match(filename)
    return int(match.group(1)) if match is not None else None


def gc_orphaned_sstables(
    sst_dir: str | Path,
    live_file_ids: set[int] | frozenset[int],
) -> tuple[Path, ...]:
    """Delete stale temp files and ``.sst`` files not referenced by ``live_file_ids``."""
    root = Path(sst_dir)
    if not root.exists():
        return ()

    removed: list[Path] = []
    for child in root.iterdir():
        if not child.is_file():
            continue
        if child.name.startswith(".") and child.name.endswith(".tmp"):
            child.unlink(missing_ok=True)
            removed.append(child)
            continue
        file_id = parse_sst_file_id(child.name)
        if file_id is not None and file_id not in live_file_ids:
            child.unlink(missing_ok=True)
            removed.append(child)

    removed.sort()
    return tuple(removed)


@dataclass(frozen=True, slots=True)
class CompactionConfig:
    """Configuration controlling leveled compaction triggers and output sizing."""

    l0_compaction_trigger: int = DEFAULT_L0_COMPACTION_TRIGGER
    l1_max_bytes: int = DEFAULT_L1_MAX_BYTES
    level_size_multiplier: int = DEFAULT_LEVEL_SIZE_MULTIPLIER
    target_file_size_bytes: int = DEFAULT_TARGET_FILE_SIZE_BYTES
    max_levels: int = DEFAULT_MAX_LEVELS
    block_size: int = DEFAULT_BLOCK_SIZE
    restart_interval: int = DEFAULT_RESTART_INTERVAL
    bits_per_key: int | None = DEFAULT_BITS_PER_KEY

    def __post_init__(self) -> None:
        validate_positive_int(self.l0_compaction_trigger, "l0_compaction_trigger")
        validate_positive_int(self.l1_max_bytes, "l1_max_bytes")
        multiplier = validate_positive_int(self.level_size_multiplier, "level_size_multiplier")
        if multiplier < 2:
            raise ValueError(f"level_size_multiplier must be >= 2, got {multiplier}")
        validate_positive_int(self.target_file_size_bytes, "target_file_size_bytes")
        max_lvls = validate_positive_int(self.max_levels, "max_levels")
        if max_lvls < 2:
            raise ValueError(f"max_levels must be >= 2, got {max_lvls}")
        validate_positive_int(self.block_size, "block_size")
        validate_positive_int(self.restart_interval, "restart_interval")
        if self.bits_per_key is not None:
            validate_non_negative_int(self.bits_per_key, "bits_per_key")


@dataclass(frozen=True, slots=True)
class CompactionPlan:
    """Inputs and target level selected for a single compaction run."""

    source_level: int
    target_level: int
    source_files: tuple[FileMetaData, ...]
    target_files: tuple[FileMetaData, ...]
    is_trivial_move: bool = False


@dataclass(frozen=True, slots=True)
class CompactionStats:
    """Execution metrics summarizing one completed compaction."""

    source_level: int
    target_level: int
    input_files: int
    output_files: int
    input_bytes: int
    output_bytes: int
    entries_read: int
    entries_written: int
    tombstones_dropped: int
    versions_dropped: int
    is_trivial_move: bool


@dataclass(frozen=True, slots=True)
class CompactionResult:
    """Full outcome of a compaction including updated ``FileMetaData`` and stats."""

    plan: CompactionPlan
    stats: CompactionStats
    added_files: tuple[FileMetaData, ...]
    deleted_files: tuple[FileMetaData, ...]
    unlinked_paths: tuple[Path, ...]


def _key_range_of(files: Iterable[FileMetaData]) -> tuple[bytes | None, bytes | None]:
    min_key: bytes | None = None
    max_key: bytes | None = None
    for meta in files:
        if meta.min_key is not None:
            min_key = meta.min_key if min_key is None else min(min_key, meta.min_key)
        if meta.max_key is not None:
            max_key = meta.max_key if max_key is None else max(max_key, meta.max_key)
    return min_key, max_key


def _overlapping_files(
    files: Sequence[FileMetaData],
    start_key: bytes | None,
    end_key: bytes | None,
    *,
    inclusive_end: bool = True,
) -> tuple[FileMetaData, ...]:
    if start_key is None and end_key is None:
        return tuple(files)
    return tuple(
        meta
        for meta in files
        if meta.min_key is None
        or meta.overlaps_range(start_key, end_key, inclusive_end=inclusive_end)
    )


def _expand_l0_overlap(
    seed_files: Sequence[FileMetaData],
    all_l0: Sequence[FileMetaData],
) -> tuple[FileMetaData, ...]:
    selected: dict[int, FileMetaData] = {meta.file_id: meta for meta in seed_files}
    range_min, range_max = _key_range_of(selected.values())

    changed = True
    while changed:
        changed = False
        for meta in all_l0:
            if meta.file_id in selected:
                continue
            if meta.min_key is None or meta.overlaps_range(range_min, range_max):
                selected[meta.file_id] = meta
                changed = True
                if meta.min_key is not None:
                    range_min = (
                        meta.min_key if range_min is None else min(range_min, meta.min_key)
                    )
                if meta.max_key is not None:
                    range_max = (
                        meta.max_key if range_max is None else max(range_max, meta.max_key)
                    )

    # Order newest-first to match VersionSet.files_at(0)
    return tuple(sorted(selected.values(), key=lambda m: m.file_id, reverse=True))


class _DeeperLevelsChecker:
    """Checks whether deeper levels (> target_level) may contain an older version of a key."""

    def __init__(
        self,
        version_set: VersionSet,
        *,
        target_level: int,
        range_min: bytes | None,
        range_max: bytes | None,
        readers_by_id: Mapping[int, SSTableReader],
    ) -> None:
        self._readers_by_id = readers_by_id
        levels: list[tuple[tuple[FileMetaData, ...], tuple[bytes, ...]]] = []
        for lvl in version_set.populated_levels():
            if lvl <= target_level:
                continue
            overlapping = tuple(
                meta
                for meta in version_set.files_at(lvl)
                if meta.min_key is not None
                and meta.max_key is not None
                and meta.overlaps_range(range_min, range_max)
            )
            if overlapping:
                max_keys = tuple(meta.max_key for meta in overlapping if meta.max_key is not None)
                levels.append((overlapping, max_keys))
        self._levels = tuple(levels)

    @property
    def has_potential_overlap(self) -> bool:
        """Return ``True`` if any deeper level file overlaps the compaction key range."""
        return bool(self._levels)

    def may_contain(self, user_key: bytes) -> bool:
        """Return ``True`` if ``user_key`` could exist in any level deeper than target."""
        for files, max_keys in self._levels:
            idx = bisect_left(max_keys, user_key)
            if idx >= len(files):
                continue
            meta = files[idx]
            if meta.min_key is None or user_key < meta.min_key:
                continue
            reader = self._readers_by_id.get(meta.file_id)
            if reader is None or reader.may_contain(user_key):
                return True
        return False


def _chain_reader_entries(readers: Sequence[SSTableReader]) -> Iterator[MemTableEntry]:
    for reader in readers:
        yield from reader.iter_entries()


def _merge_sorted_streams(streams: Sequence[Iterator[MemTableEntry]]) -> Iterator[MemTableEntry]:
    heap: list[_HeapItem] = []
    for stream_idx, it in enumerate(streams):
        first = next(it, None)
        if first is not None:
            heapq.heappush(heap, (first.key, stream_idx, first, it))

    while heap:
        _, stream_idx, entry, it = heapq.heappop(heap)
        nxt = next(it, None)
        if nxt is not None:
            heapq.heappush(heap, (nxt.key, stream_idx, nxt, it))
        yield entry


class _CompactionCounters:
    __slots__ = ("entries_read", "entries_written", "tombstones_dropped", "versions_dropped")

    def __init__(self) -> None:
        self.entries_read = 0
        self.entries_written = 0
        self.tombstones_dropped = 0
        self.versions_dropped = 0


def _filter_mvcc_entries(
    merged: Iterator[MemTableEntry],
    *,
    watermark: int,
    deeper_checker: _DeeperLevelsChecker,
    counters: _CompactionCounters,
) -> Iterator[MemTableEntry]:
    current_user_key: bytes | None = None
    resolved_at_watermark = False

    for entry in merged:
        counters.entries_read += 1
        if entry.user_key != current_user_key:
            current_user_key = entry.user_key
            resolved_at_watermark = False

        if resolved_at_watermark:
            if entry.is_tombstone:
                counters.tombstones_dropped += 1
            else:
                counters.versions_dropped += 1
            continue

        if entry.seq > watermark:
            counters.entries_written += 1
            yield entry
            continue

        resolved_at_watermark = True
        if entry.is_tombstone and not deeper_checker.may_contain(entry.user_key):
            counters.tombstones_dropped += 1
            continue

        counters.entries_written += 1
        yield entry


class Compactor:
    """Leveled LSM compaction planner and executor backed by a :class:`Manifest`."""

    def __init__(
        self,
        sst_dir: str | Path,
        manifest: Manifest,
        *,
        config: CompactionConfig | None = None,
    ) -> None:
        self._sst_dir = Path(sst_dir)
        self._manifest = manifest
        self._config = config if config is not None else CompactionConfig()
        self._sst_dir.mkdir(parents=True, exist_ok=True)

    @property
    def sst_dir(self) -> Path:
        """Directory containing immutable SSTable files."""
        return self._sst_dir

    @property
    def manifest(self) -> Manifest:
        """Manifest log recording compacted version transitions."""
        return self._manifest

    @property
    def config(self) -> CompactionConfig:
        """Active compaction thresholds and SSTable output configuration."""
        return self._config

    def level_target_bytes(self, level: int) -> int:
        """Return target maximum byte budget for sorted level ``level >= 1``."""
        lvl = validate_positive_int(level, "level")
        scale = int(self._config.level_size_multiplier ** (lvl - 1))
        return self._config.l1_max_bytes * scale

    def needs_compaction(self, version_set: VersionSet | None = None) -> bool:
        """Return ``True`` if any level currently exceeds its compaction threshold."""
        return self.pick_compaction(version_set) is not None

    def pick_compaction(self, version_set: VersionSet | None = None) -> CompactionPlan | None:
        """Select the highest-priority leveled compaction plan, or ``None`` if balanced."""
        vs = version_set if version_set is not None else self._manifest.version_set

        best_level: int | None = None
        best_score = 0.0

        l0_files = vs.files_at(0)
        l0_score = len(l0_files) / self._config.l0_compaction_trigger
        if l0_score >= 1.0:
            best_level = 0
            best_score = l0_score

        for lvl in range(1, self._config.max_levels - 1):
            lvl_bytes = vs.level_bytes(lvl)
            if lvl_bytes == 0:
                continue
            score = lvl_bytes / self.level_target_bytes(lvl)
            if score >= 1.0 and score > best_score:
                best_level = lvl
                best_score = score

        if best_level is None:
            return None

        if best_level == 0:
            oldest_l0 = min(l0_files, key=lambda meta: meta.file_id)
            source_files = _expand_l0_overlap((oldest_l0,), l0_files)
            range_min, range_max = _key_range_of(source_files)
            target_files = _overlapping_files(vs.files_at(1), range_min, range_max)
            return CompactionPlan(
                source_level=0,
                target_level=1,
                source_files=source_files,
                target_files=target_files,
                is_trivial_move=False,
            )

        level_files = vs.files_at(best_level)
        if not level_files:
            return None

        pointer = vs.compact_pointers.get(best_level)
        selected = level_files[0]
        if pointer is not None:
            for candidate in level_files:
                if candidate.max_key is not None and candidate.max_key > pointer:
                    selected = candidate
                    break

        target_level = best_level + 1
        target_files = _overlapping_files(
            vs.files_at(target_level),
            selected.min_key,
            selected.max_key,
        )
        # Only trivial-move when deeper levels exist so tombstones reaching the bottom
        # level are still rewritten and dropped.
        has_deeper_overlap = any(
            _overlapping_files(vs.files_at(lvl), selected.min_key, selected.max_key)
            for lvl in vs.populated_levels()
            if lvl > target_level
        )
        is_trivial_move = len(target_files) == 0 and has_deeper_overlap
        return CompactionPlan(
            source_level=best_level,
            target_level=target_level,
            source_files=(selected,),
            target_files=target_files,
            is_trivial_move=is_trivial_move,
        )

    def _open_readers(
        self,
        files: Iterable[FileMetaData],
        readers_by_id: Mapping[int, SSTableReader],
        stack: ExitStack,
    ) -> list[SSTableReader]:
        result: list[SSTableReader] = []
        for meta in files:
            existing = readers_by_id.get(meta.file_id)
            if existing is not None and not existing.is_closed:
                result.append(existing)
            else:
                path = self._sst_dir / sst_filename(meta.file_id)
                result.append(stack.enter_context(SSTableReader.open(path)))
        return result

    def _execute_trivial_move(
        self,
        plan: CompactionPlan,
    ) -> CompactionResult:
        src = plan.source_files[0]
        moved = src.with_level(plan.target_level)
        compact_ptrs = (
            ((plan.source_level, src.max_key),)
            if src.max_key is not None
            else ()
        )
        edit = VersionEdit(
            added_files=(moved,),
            deleted_files=((src.level, src.file_id),),
            compact_pointers=compact_ptrs,
        )
        self._manifest.append_edit(edit)
        stats = CompactionStats(
            source_level=plan.source_level,
            target_level=plan.target_level,
            input_files=1,
            output_files=1,
            input_bytes=src.file_size,
            output_bytes=src.file_size,
            entries_read=src.entry_count,
            entries_written=src.entry_count,
            tombstones_dropped=0,
            versions_dropped=0,
            is_trivial_move=True,
        )
        return CompactionResult(
            plan=plan,
            stats=stats,
            added_files=(moved,),
            deleted_files=(src,),
            unlinked_paths=(),
        )

    def execute_plan(
        self,
        plan: CompactionPlan,
        *,
        oldest_snapshot_seq: int | None = None,
        readers_by_id: Mapping[int, SSTableReader] | None = None,
        allocate_file_id: Callable[[], int] | None = None,
        unlink_deleted: bool = True,
    ) -> CompactionResult:
        """Execute ``plan``, atomically commit ``VersionEdit``, and reclaim obsolete inputs."""
        if not isinstance(plan, CompactionPlan):
            raise TypeError(f"plan must be CompactionPlan, got {type(plan).__name__}")
        if oldest_snapshot_seq is not None:
            validate_seq(oldest_snapshot_seq, "oldest_snapshot_seq")

        if plan.is_trivial_move:
            return self._execute_trivial_move(plan)

        vs = self._manifest.version_set
        known_readers = readers_by_id if readers_by_id is not None else {}
        watermark = MAX_SEQ if oldest_snapshot_seq is None else oldest_snapshot_seq

        next_id_state = vs.next_file_id

        def _alloc_id() -> int:
            nonlocal next_id_state
            if allocate_file_id is not None:
                fid = allocate_file_id()
                next_id_state = max(next_id_state, fid + 1)
                return fid
            fid = next_id_state
            next_id_state += 1
            return fid

        all_inputs = plan.source_files + plan.target_files
        range_min, range_max = _key_range_of(all_inputs)
        deeper_checker = _DeeperLevelsChecker(
            vs,
            target_level=plan.target_level,
            range_min=range_min,
            range_max=range_max,
            readers_by_id=known_readers,
        )

        counters = _CompactionCounters()
        added_files: list[FileMetaData] = []
        created_paths: list[Path] = []
        writer: SSTableWriter | None = None
        current_file_id: int | None = None
        current_path: Path | None = None
        last_written_key: bytes | None = None

        def _finish_writer() -> None:
            nonlocal writer, current_file_id, current_path, last_written_key
            assert writer is not None and current_file_id is not None and current_path is not None
            meta = writer.finish()
            file_size = current_path.stat().st_size
            added_files.append(
                FileMetaData(
                    level=plan.target_level,
                    file_id=current_file_id,
                    file_size=file_size,
                    entry_count=meta.entry_count,
                    min_key=meta.min_key,
                    max_key=meta.max_key,
                    min_seq=meta.min_seq,
                    max_seq=meta.max_seq,
                )
            )
            writer = None
            current_file_id = None
            current_path = None
            last_written_key = None

        try:
            with ExitStack() as stack:
                streams: list[Iterator[MemTableEntry]] = []
                if plan.source_level == 0:
                    src_readers = self._open_readers(plan.source_files, known_readers, stack)
                    streams.extend(reader.iter_entries() for reader in src_readers)
                else:
                    ordered_src = sorted(
                        plan.source_files,
                        key=lambda m: m.min_key if m.min_key is not None else b"",
                    )
                    src_readers = self._open_readers(ordered_src, known_readers, stack)
                    if src_readers:
                        streams.append(_chain_reader_entries(src_readers))

                if plan.target_files:
                    ordered_dst = sorted(
                        plan.target_files,
                        key=lambda m: m.min_key if m.min_key is not None else b"",
                    )
                    dst_readers = self._open_readers(ordered_dst, known_readers, stack)
                    if dst_readers:
                        streams.append(_chain_reader_entries(dst_readers))

                merged = _merge_sorted_streams(streams)
                filtered = _filter_mvcc_entries(
                    merged,
                    watermark=watermark,
                    deeper_checker=deeper_checker,
                    counters=counters,
                )

                for entry in filtered:
                    if (
                        writer is not None
                        and entry.user_key != last_written_key
                        and writer.estimated_file_size >= self._config.target_file_size_bytes
                    ):
                        _finish_writer()

                    if writer is None:
                        current_file_id = _alloc_id()
                        current_path = self._sst_dir / sst_filename(current_file_id)
                        writer = SSTableWriter(
                            current_path,
                            block_size=self._config.block_size,
                            restart_interval=self._config.restart_interval,
                            bits_per_key=self._config.bits_per_key,
                        )
                        created_paths.append(current_path)

                    writer.add(entry)
                    last_written_key = entry.user_key

                if writer is not None:
                    _finish_writer()

            if created_paths:
                fsync_dir(self._sst_dir)

            src_max_key: bytes | None = None
            for meta in plan.source_files:
                if meta.max_key is not None:
                    src_max_key = (
                        meta.max_key if src_max_key is None else max(src_max_key, meta.max_key)
                    )
            compact_ptrs = (
                ((plan.source_level, src_max_key),)
                if plan.source_level >= 1 and src_max_key is not None
                else ()
            )

            edit = VersionEdit(
                added_files=tuple(added_files),
                deleted_files=tuple((meta.level, meta.file_id) for meta in all_inputs),
                next_file_id=next_id_state,
                compact_pointers=compact_ptrs,
            )
            self._manifest.append_edit(edit)
        except BaseException:
            if writer is not None and not writer.is_finalized:
                with suppress(Exception):
                    writer.abort()
            for path in created_paths:
                with suppress(OSError):
                    path.unlink(missing_ok=True)
            raise

        unlinked: list[Path] = []
        if unlink_deleted:
            for meta in all_inputs:
                old_path = self._sst_dir / sst_filename(meta.file_id)
                if old_path.exists():
                    old_path.unlink(missing_ok=True)
                    unlinked.append(old_path)
            if unlinked:
                fsync_dir(self._sst_dir)

        input_bytes = sum(meta.file_size for meta in all_inputs)
        output_bytes = sum(meta.file_size for meta in added_files)
        stats = CompactionStats(
            source_level=plan.source_level,
            target_level=plan.target_level,
            input_files=len(all_inputs),
            output_files=len(added_files),
            input_bytes=input_bytes,
            output_bytes=output_bytes,
            entries_read=counters.entries_read,
            entries_written=counters.entries_written,
            tombstones_dropped=counters.tombstones_dropped,
            versions_dropped=counters.versions_dropped,
            is_trivial_move=False,
        )
        return CompactionResult(
            plan=plan,
            stats=stats,
            added_files=tuple(added_files),
            deleted_files=all_inputs,
            unlinked_paths=tuple(unlinked),
        )

    def compact_once(
        self,
        *,
        oldest_snapshot_seq: int | None = None,
        readers_by_id: Mapping[int, SSTableReader] | None = None,
        allocate_file_id: Callable[[], int] | None = None,
        unlink_deleted: bool = True,
    ) -> CompactionResult | None:
        """Pick and execute one triggered compaction step, or return ``None``."""
        plan = self.pick_compaction()
        if plan is None:
            return None
        return self.execute_plan(
            plan,
            oldest_snapshot_seq=oldest_snapshot_seq,
            readers_by_id=readers_by_id,
            allocate_file_id=allocate_file_id,
            unlink_deleted=unlink_deleted,
        )

    def maybe_compact(
        self,
        *,
        oldest_snapshot_seq: int | None = None,
        readers_by_id: Mapping[int, SSTableReader] | None = None,
        allocate_file_id: Callable[[], int] | None = None,
        unlink_deleted: bool = True,
        max_steps: int = 128,
        on_step: Callable[[CompactionResult], None] | None = None,
    ) -> list[CompactionResult]:
        """Run leveled compactions until all levels meet thresholds (up to ``max_steps``)."""
        validate_positive_int(max_steps, "max_steps")
        results: list[CompactionResult] = []
        for _ in range(max_steps):
            result = self.compact_once(
                oldest_snapshot_seq=oldest_snapshot_seq,
                readers_by_id=readers_by_id,
                allocate_file_id=allocate_file_id,
                unlink_deleted=unlink_deleted,
            )
            if result is None:
                break
            if on_step is not None:
                on_step(result)
            results.append(result)
        return results

    def compact_range(
        self,
        start_key: bytes | None = None,
        end_key: bytes | None = None,
        *,
        inclusive_end: bool = True,
        oldest_snapshot_seq: int | None = None,
        readers_by_id: Mapping[int, SSTableReader] | None = None,
        allocate_file_id: Callable[[], int] | None = None,
        unlink_deleted: bool = True,
        on_step: Callable[[CompactionResult], None] | None = None,
    ) -> list[CompactionResult]:
        """Compact all files intersecting ``[start_key, end_key]`` down to bottommost level."""
        start = validate_optional_bytes(start_key, "start_key")
        end = validate_optional_bytes(end_key, "end_key")
        if (
            start is not None
            and end is not None
            and (start > end or (not inclusive_end and start == end))
        ):
            return []

        results: list[CompactionResult] = []
        vs = self._manifest.version_set
        rewritten_file_ids: set[int] = set()

        def _run_step(plan: CompactionPlan) -> CompactionResult:
            res = self.execute_plan(
                plan,
                oldest_snapshot_seq=oldest_snapshot_seq,
                readers_by_id=readers_by_id,
                allocate_file_id=allocate_file_id,
                unlink_deleted=unlink_deleted,
            )
            if on_step is not None:
                on_step(res)
            results.append(res)
            rewritten_file_ids.update(f.file_id for f in res.added_files)
            return res

        # Step 1: Compact all L0 files intersecting the requested range into L1.
        l0_files = vs.files_at(0)
        l0_seed = _overlapping_files(l0_files, start, end, inclusive_end=inclusive_end)
        if l0_seed:
            src_l0 = _expand_l0_overlap(l0_seed, l0_files)
            r_min, r_max = _key_range_of(src_l0)
            target_l1 = _overlapping_files(vs.files_at(1), r_min, r_max)
            _run_step(
                CompactionPlan(
                    source_level=0,
                    target_level=1,
                    source_files=src_l0,
                    target_files=target_l1,
                    is_trivial_move=False,
                )
            )
            vs = self._manifest.version_set

        # Step 2: Push overlapping files in L1+ down to the deepest overlapping level.
        overlapping_levels = [
            lvl
            for lvl in vs.populated_levels()
            if lvl >= 1
            and _overlapping_files(
                vs.files_at(lvl), start, end, inclusive_end=inclusive_end
            )
        ]
        if not overlapping_levels:
            return results

        bottom_lvl = max(overlapping_levels)
        for lvl in range(1, bottom_lvl):
            if lvl + 1 >= self._config.max_levels:
                break
            src_files = _overlapping_files(
                vs.files_at(lvl), start, end, inclusive_end=inclusive_end
            )
            if not src_files:
                continue
            r_min, r_max = _key_range_of(src_files)
            target_files = _overlapping_files(vs.files_at(lvl + 1), r_min, r_max)
            _run_step(
                CompactionPlan(
                    source_level=lvl,
                    target_level=lvl + 1,
                    source_files=src_files,
                    target_files=target_files,
                    is_trivial_move=False,
                )
            )
            vs = self._manifest.version_set

        # Rewrite any bottommost overlapping files not yet touched by this run so
        # previously snapshot-pinned tombstones or versions can be reclaimed.
        untouched_bottom = tuple(
            f
            for f in _overlapping_files(
                vs.files_at(bottom_lvl), start, end, inclusive_end=inclusive_end
            )
            if f.file_id not in rewritten_file_ids
        )
        if untouched_bottom:
            _run_step(
                CompactionPlan(
                    source_level=bottom_lvl,
                    target_level=bottom_lvl,
                    source_files=untouched_bottom,
                    target_files=(),
                    is_trivial_move=False,
                )
            )

        return results
