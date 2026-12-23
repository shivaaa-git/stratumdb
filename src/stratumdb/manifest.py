"""Crash-safe CRC32 MANIFEST append log and VersionSet state tracking."""

from __future__ import annotations

import os
import struct
import tempfile
import zlib
from contextlib import ExitStack, suppress
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import BinaryIO

from stratumdb.types import (
    fsync_dir,
    validate_bytes,
    validate_non_negative_int,
    validate_positive_int,
    validate_seq,
)

MANIFEST_MAGIC: bytes = b"SMAN"
MANIFEST_FORMAT_VERSION: int = 1
DEFAULT_COMPARATOR_NAME: str = "stratumdb.mvcc.v1"

_PREFIX_STRUCT = struct.Struct("<4sI")
_BODY_HEADER_STRUCT = struct.Struct("<BBI")
MANIFEST_HEADER_STRUCT = struct.Struct("<4sIBBI")
MANIFEST_HEADER_SIZE: int = MANIFEST_HEADER_STRUCT.size

_U32_STRUCT = struct.Struct("<I")
_U64_STRUCT = struct.Struct("<Q")
_ADD_FILE_STRUCT = struct.Struct("<IQQQBIIQQ")
_DELETE_FILE_STRUCT = struct.Struct("<IQ")
_COMPACT_PTR_STRUCT = struct.Struct("<II")

_FLAG_HAS_KEY_BOUNDS: int = 1 << 0
_FLAG_HAS_MIN_SEQ: int = 1 << 1
_FLAG_HAS_MAX_SEQ: int = 1 << 2


class _EditTag(IntEnum):
    """Binary TLV field tags inside an encoded ``VersionEdit`` payload."""

    COMPARATOR = 1
    NEXT_FILE_ID = 2
    LAST_SEQ = 3
    WAL_MIN_SEGMENT_ID = 4
    ADD_FILE = 5
    DELETE_FILE = 6
    COMPACT_POINTER = 7


class ManifestCorruptionError(Exception):
    """Raised during strict MANIFEST recovery when a corrupt or torn edit is found."""

    def __init__(self, path: Path, offset: int, reason: str) -> None:
        self.path = path
        self.offset = offset
        self.reason = reason
        super().__init__(f"Corrupt MANIFEST {path} at offset {offset}: {reason}")


@dataclass(frozen=True, slots=True)
class FileMetaData:
    """Immutable metadata describing a live SSTable tracked in a ``VersionSet``."""

    level: int
    file_id: int
    file_size: int
    entry_count: int
    min_key: bytes | None = None
    max_key: bytes | None = None
    min_seq: int | None = None
    max_seq: int | None = None

    def __post_init__(self) -> None:
        validate_non_negative_int(self.level, "level")
        validate_positive_int(self.file_id, "file_id")
        validate_non_negative_int(self.file_size, "file_size")
        validate_non_negative_int(self.entry_count, "entry_count")

        if (self.min_key is None) != (self.max_key is None):
            raise ValueError("min_key and max_key must either both be set or both be None")
        if self.min_key is not None:
            validate_bytes(self.min_key, "min_key")
            assert self.max_key is not None
            validate_bytes(self.max_key, "max_key")
            if self.min_key > self.max_key:
                raise ValueError("FileMetaData min_key cannot exceed max_key")

        if self.min_seq is not None:
            validate_seq(self.min_seq, "min_seq")
        if self.max_seq is not None:
            validate_seq(self.max_seq, "max_seq")
        if (
            self.min_seq is not None
            and self.max_seq is not None
            and self.min_seq > self.max_seq
        ):
            raise ValueError("FileMetaData min_seq cannot exceed max_seq")

    def overlaps_range(
        self,
        start_key: bytes | None,
        end_key: bytes | None,
        *,
        inclusive_end: bool = True,
    ) -> bool:
        """Return ``True`` if this file's key bounds intersect ``[start_key, end_key]``."""
        if self.min_key is None or self.max_key is None:
            return False
        if start_key is not None and self.max_key < start_key:
            return False
        if end_key is not None:
            if inclusive_end and self.min_key > end_key:
                return False
            if not inclusive_end and self.min_key >= end_key:
                return False
        return True

    def with_level(self, new_level: int) -> FileMetaData:
        """Return a copy of this metadata assigned to ``new_level``."""
        return FileMetaData(
            level=new_level,
            file_id=self.file_id,
            file_size=self.file_size,
            entry_count=self.entry_count,
            min_key=self.min_key,
            max_key=self.max_key,
            min_seq=self.min_seq,
            max_seq=self.max_seq,
        )


@dataclass(frozen=True, slots=True)
class VersionEdit:
    """Atomic LSM version delta persisted to the MANIFEST log."""

    added_files: tuple[FileMetaData, ...] = ()
    deleted_files: tuple[tuple[int, int], ...] = ()
    next_file_id: int | None = None
    last_seq: int | None = None
    wal_min_segment_id: int | None = None
    compact_pointers: tuple[tuple[int, bytes], ...] = ()
    comparator_name: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.added_files, tuple):
            object.__setattr__(self, "added_files", tuple(self.added_files))
        if not isinstance(self.deleted_files, tuple):
            object.__setattr__(self, "deleted_files", tuple(self.deleted_files))
        if not isinstance(self.compact_pointers, tuple):
            object.__setattr__(self, "compact_pointers", tuple(self.compact_pointers))

        for meta in self.added_files:
            if not isinstance(meta, FileMetaData):
                raise TypeError(
                    f"added_files items must be FileMetaData, got {type(meta).__name__}"
                )

        normalized_deletes: list[tuple[int, int]] = []
        for del_item in self.deleted_files:
            if not isinstance(del_item, tuple) or len(del_item) != 2:
                raise TypeError("deleted_files items must be (level, file_id) 2-tuples")
            lvl, fid = del_item
            normalized_deletes.append(
                (validate_non_negative_int(lvl, "level"), validate_positive_int(fid, "file_id"))
            )
        object.__setattr__(self, "deleted_files", tuple(normalized_deletes))

        normalized_ptrs: list[tuple[int, bytes]] = []
        for ptr_item in self.compact_pointers:
            if not isinstance(ptr_item, tuple) or len(ptr_item) != 2:
                raise TypeError("compact_pointers items must be (level, key) 2-tuples")
            lvl, ptr_key = ptr_item
            normalized_ptrs.append(
                (validate_non_negative_int(lvl, "level"), validate_bytes(ptr_key, "pointer_key"))
            )
        object.__setattr__(self, "compact_pointers", tuple(normalized_ptrs))

        if self.next_file_id is not None:
            validate_positive_int(self.next_file_id, "next_file_id")
        if self.last_seq is not None:
            validate_seq(self.last_seq, "last_seq")
        if self.wal_min_segment_id is not None:
            validate_non_negative_int(self.wal_min_segment_id, "wal_min_segment_id")
        if self.comparator_name is not None and not isinstance(self.comparator_name, str):
            raise TypeError(
                f"comparator_name must be str or None, got {type(self.comparator_name).__name__}"
            )

    @property
    def is_empty(self) -> bool:
        """Return ``True`` when this edit modifies no fields or files."""
        return (
            not self.added_files
            and not self.deleted_files
            and self.next_file_id is None
            and self.last_seq is None
            and self.wal_min_segment_id is None
            and not self.compact_pointers
            and self.comparator_name is None
        )

    def encode(self) -> bytes:
        """Serialize this ``VersionEdit`` into a binary payload."""
        buf = bytearray()
        if self.comparator_name is not None:
            raw_name = self.comparator_name.encode("utf-8")
            buf.append(_EditTag.COMPARATOR)
            buf.extend(_U32_STRUCT.pack(len(raw_name)))
            buf.extend(raw_name)

        if self.next_file_id is not None:
            buf.append(_EditTag.NEXT_FILE_ID)
            buf.extend(_U64_STRUCT.pack(self.next_file_id))

        if self.last_seq is not None:
            buf.append(_EditTag.LAST_SEQ)
            buf.extend(_U64_STRUCT.pack(self.last_seq))

        if self.wal_min_segment_id is not None:
            buf.append(_EditTag.WAL_MIN_SEGMENT_ID)
            buf.extend(_U64_STRUCT.pack(self.wal_min_segment_id))

        for level, file_id in self.deleted_files:
            buf.append(_EditTag.DELETE_FILE)
            buf.extend(_DELETE_FILE_STRUCT.pack(level, file_id))

        for meta in self.added_files:
            flags = 0
            min_key = b""
            max_key = b""
            if meta.min_key is not None:
                assert meta.max_key is not None
                flags |= _FLAG_HAS_KEY_BOUNDS
                min_key = meta.min_key
                max_key = meta.max_key
            min_seq = 0
            if meta.min_seq is not None:
                flags |= _FLAG_HAS_MIN_SEQ
                min_seq = meta.min_seq
            max_seq = 0
            if meta.max_seq is not None:
                flags |= _FLAG_HAS_MAX_SEQ
                max_seq = meta.max_seq

            buf.append(_EditTag.ADD_FILE)
            buf.extend(
                _ADD_FILE_STRUCT.pack(
                    meta.level,
                    meta.file_id,
                    meta.file_size,
                    meta.entry_count,
                    flags,
                    len(min_key),
                    len(max_key),
                    min_seq,
                    max_seq,
                )
            )
            buf.extend(min_key)
            buf.extend(max_key)

        for level, ptr_key in self.compact_pointers:
            buf.append(_EditTag.COMPACT_POINTER)
            buf.extend(_COMPACT_PTR_STRUCT.pack(level, len(ptr_key)))
            buf.extend(ptr_key)

        return bytes(buf)

    @classmethod
    def decode(cls, payload: bytes) -> VersionEdit:
        """Deserialize a binary payload into a validated :class:`VersionEdit`."""
        pos = 0
        limit = len(payload)
        added_files: list[FileMetaData] = []
        deleted_files: list[tuple[int, int]] = []
        compact_pointers: list[tuple[int, bytes]] = []
        next_file_id: int | None = None
        last_seq: int | None = None
        wal_min_segment_id: int | None = None
        comparator_name: str | None = None

        while pos < limit:
            tag_raw = payload[pos]
            pos += 1
            try:
                tag = _EditTag(tag_raw)
            except ValueError as exc:
                raise ValueError(f"Unknown VersionEdit field tag {tag_raw}") from exc

            if tag is _EditTag.COMPARATOR:
                if pos + _U32_STRUCT.size > limit:
                    raise ValueError("Truncated COMPARATOR length in VersionEdit")
                (name_len,) = _U32_STRUCT.unpack_from(payload, pos)
                pos += _U32_STRUCT.size
                if pos + name_len > limit:
                    raise ValueError("Truncated COMPARATOR bytes in VersionEdit")
                comparator_name = payload[pos : pos + name_len].decode("utf-8")
                pos += name_len
            elif tag is _EditTag.NEXT_FILE_ID:
                if pos + _U64_STRUCT.size > limit:
                    raise ValueError("Truncated NEXT_FILE_ID in VersionEdit")
                (next_file_id,) = _U64_STRUCT.unpack_from(payload, pos)
                pos += _U64_STRUCT.size
            elif tag is _EditTag.LAST_SEQ:
                if pos + _U64_STRUCT.size > limit:
                    raise ValueError("Truncated LAST_SEQ in VersionEdit")
                (last_seq,) = _U64_STRUCT.unpack_from(payload, pos)
                pos += _U64_STRUCT.size
            elif tag is _EditTag.WAL_MIN_SEGMENT_ID:
                if pos + _U64_STRUCT.size > limit:
                    raise ValueError("Truncated WAL_MIN_SEGMENT_ID in VersionEdit")
                (wal_min_segment_id,) = _U64_STRUCT.unpack_from(payload, pos)
                pos += _U64_STRUCT.size
            elif tag is _EditTag.DELETE_FILE:
                if pos + _DELETE_FILE_STRUCT.size > limit:
                    raise ValueError("Truncated DELETE_FILE in VersionEdit")
                level, file_id = _DELETE_FILE_STRUCT.unpack_from(payload, pos)
                pos += _DELETE_FILE_STRUCT.size
                deleted_files.append((level, file_id))
            elif tag is _EditTag.ADD_FILE:
                if pos + _ADD_FILE_STRUCT.size > limit:
                    raise ValueError("Truncated ADD_FILE header in VersionEdit")
                (
                    level,
                    file_id,
                    file_size,
                    entry_count,
                    flags,
                    min_key_len,
                    max_key_len,
                    min_seq_val,
                    max_seq_val,
                ) = _ADD_FILE_STRUCT.unpack_from(payload, pos)
                pos += _ADD_FILE_STRUCT.size
                key_bytes_needed = min_key_len + max_key_len
                if pos + key_bytes_needed > limit:
                    raise ValueError("Truncated ADD_FILE keys in VersionEdit")
                min_key_bytes = payload[pos : pos + min_key_len]
                pos += min_key_len
                max_key_bytes = payload[pos : pos + max_key_len]
                pos += max_key_len

                if flags & ~(_FLAG_HAS_KEY_BOUNDS | _FLAG_HAS_MIN_SEQ | _FLAG_HAS_MAX_SEQ):
                    raise ValueError(f"Unsupported ADD_FILE flags {flags:#x}")
                if not (flags & _FLAG_HAS_KEY_BOUNDS) and (min_key_len != 0 or max_key_len != 0):
                    raise ValueError("Unexpected key bytes without HAS_KEY_BOUNDS flag")

                added_files.append(
                    FileMetaData(
                        level=level,
                        file_id=file_id,
                        file_size=file_size,
                        entry_count=entry_count,
                        min_key=min_key_bytes if (flags & _FLAG_HAS_KEY_BOUNDS) else None,
                        max_key=max_key_bytes if (flags & _FLAG_HAS_KEY_BOUNDS) else None,
                        min_seq=min_seq_val if (flags & _FLAG_HAS_MIN_SEQ) else None,
                        max_seq=max_seq_val if (flags & _FLAG_HAS_MAX_SEQ) else None,
                    )
                )
            elif tag is _EditTag.COMPACT_POINTER:
                if pos + _COMPACT_PTR_STRUCT.size > limit:
                    raise ValueError("Truncated COMPACT_POINTER header in VersionEdit")
                level, key_len = _COMPACT_PTR_STRUCT.unpack_from(payload, pos)
                pos += _COMPACT_PTR_STRUCT.size
                if pos + key_len > limit:
                    raise ValueError("Truncated COMPACT_POINTER key in VersionEdit")
                compact_pointers.append((level, payload[pos : pos + key_len]))
                pos += key_len

        return cls(
            added_files=tuple(added_files),
            deleted_files=tuple(deleted_files),
            next_file_id=next_file_id,
            last_seq=last_seq,
            wal_min_segment_id=wal_min_segment_id,
            compact_pointers=tuple(compact_pointers),
            comparator_name=comparator_name,
        )


class VersionSet:
    """In-memory LSM version state reconstructed by replaying ``VersionEdit`` records."""

    def __init__(
        self,
        *,
        comparator_name: str = DEFAULT_COMPARATOR_NAME,
        next_file_id: int = 1,
        last_seq: int = 0,
        wal_min_segment_id: int | None = None,
    ) -> None:
        self._comparator_name = comparator_name
        self._next_file_id = validate_positive_int(next_file_id, "next_file_id")
        self._last_seq = validate_seq(last_seq, "last_seq")
        self._wal_min_segment_id = (
            validate_non_negative_int(wal_min_segment_id, "wal_min_segment_id")
            if wal_min_segment_id is not None
            else None
        )
        self._levels: dict[int, dict[int, FileMetaData]] = {}
        self._compact_pointers: dict[int, bytes] = {}

    @property
    def comparator_name(self) -> str:
        """Comparator identifier persisted in the manifest."""
        return self._comparator_name

    @property
    def next_file_id(self) -> int:
        """Next monotonically increasing SSTable file ID to allocate."""
        return self._next_file_id

    @property
    def last_seq(self) -> int:
        """Highest sequence watermark durably recorded in the manifest."""
        return self._last_seq

    @property
    def wal_min_segment_id(self) -> int | None:
        """Lowest WAL segment ID still required for unflushed data, if recorded."""
        return self._wal_min_segment_id

    @property
    def compact_pointers(self) -> dict[int, bytes]:
        """Copy of per-level compaction cursor keys."""
        return dict(self._compact_pointers)

    def copy(self) -> VersionSet:
        """Return an independent deep copy of this ``VersionSet``."""
        cloned = VersionSet(
            comparator_name=self._comparator_name,
            next_file_id=self._next_file_id,
            last_seq=self._last_seq,
            wal_min_segment_id=self._wal_min_segment_id,
        )
        cloned._levels = {lvl: dict(files) for lvl, files in self._levels.items()}
        cloned._compact_pointers = dict(self._compact_pointers)
        return cloned

    def populated_levels(self) -> tuple[int, ...]:
        """Return non-empty level numbers in ascending order."""
        return tuple(sorted(lvl for lvl, files in self._levels.items() if files))

    def max_level(self) -> int | None:
        """Return the deepest non-empty level number, or ``None`` if empty."""
        levels = self.populated_levels()
        return levels[-1] if levels else None

    def files_at(self, level: int) -> tuple[FileMetaData, ...]:
        """Return files at ``level`` in read-precedence order."""
        lvl = validate_non_negative_int(level, "level")
        files = self._levels.get(lvl)
        if not files:
            return ()
        if lvl == 0:
            return tuple(sorted(files.values(), key=lambda meta: meta.file_id, reverse=True))
        return tuple(
            sorted(
                files.values(),
                key=lambda meta: (meta.min_key if meta.min_key is not None else b"", meta.file_id),
            )
        )

    def get_file(self, level: int, file_id: int) -> FileMetaData | None:
        """Return metadata for ``(level, file_id)`` if present."""
        lvl = validate_non_negative_int(level, "level")
        fid = validate_positive_int(file_id, "file_id")
        files = self._levels.get(lvl)
        return files.get(fid) if files is not None else None

    def all_files(self) -> tuple[FileMetaData, ...]:
        """Return all live ``FileMetaData`` entries across every level."""
        result: list[FileMetaData] = []
        for lvl in self.populated_levels():
            result.extend(self.files_at(lvl))
        return tuple(result)

    def live_file_ids(self) -> set[int]:
        """Return the set of all live SSTable ``file_id``s referenced across all levels."""
        return {
            file_id
            for files in self._levels.values()
            for file_id in files
        }

    def level_bytes(self, level: int) -> int:
        """Return total SSTable byte footprint at ``level``."""
        lvl = validate_non_negative_int(level, "level")
        files = self._levels.get(lvl)
        return sum(meta.file_size for meta in files.values()) if files else 0

    def total_bytes(self) -> int:
        """Return total SSTable byte footprint across all levels."""
        return sum(
            meta.file_size
            for files in self._levels.values()
            for meta in files.values()
        )

    def apply(self, edit: VersionEdit) -> None:
        """Atomically validate and apply ``edit`` to this ``VersionSet``."""
        if not isinstance(edit, VersionEdit):
            raise TypeError(f"edit must be a VersionEdit instance, got {type(edit).__name__}")

        if (
            edit.comparator_name is not None
            and self._levels
            and edit.comparator_name != self._comparator_name
        ):
            raise ValueError(
                f"Comparator mismatch: expected {self._comparator_name!r}, "
                f"got {edit.comparator_name!r}"
            )

        staged_levels = {lvl: dict(files) for lvl, files in self._levels.items()}

        for level, file_id in edit.deleted_files:
            lvl_files = staged_levels.get(level)
            if lvl_files is None or file_id not in lvl_files:
                raise ValueError(
                    f"Cannot delete non-existent file ({level}, {file_id}) in VersionEdit"
                )
            del lvl_files[file_id]
            if not lvl_files:
                del staged_levels[level]

        live_ids = {fid for files in staged_levels.values() for fid in files}
        max_added_id = 0
        for meta in edit.added_files:
            if meta.file_id in live_ids:
                raise ValueError(
                    f"Duplicate live SSTable file_id {meta.file_id} in VersionEdit"
                )
            live_ids.add(meta.file_id)
            max_added_id = max(max_added_id, meta.file_id)
            staged_levels.setdefault(meta.level, {})[meta.file_id] = meta

        # Verify disjointness invariant for L1+ levels modified by additions.
        touched_sorted_levels = {meta.level for meta in edit.added_files if meta.level >= 1}
        for lvl in touched_sorted_levels:
            ordered = sorted(
                staged_levels[lvl].values(),
                key=lambda m: (m.min_key if m.min_key is not None else b"", m.file_id),
            )
            prev_max: bytes | None = None
            for meta in ordered:
                if meta.min_key is None or meta.max_key is None:
                    raise ValueError(f"Level {lvl} SSTable {meta.file_id} must have key bounds")
                if prev_max is not None and meta.min_key <= prev_max:
                    raise ValueError(
                        f"Overlapping key ranges in level {lvl} at file_id {meta.file_id}"
                    )
                prev_max = meta.max_key

        if edit.comparator_name is not None:
            self._comparator_name = edit.comparator_name
        self._levels = staged_levels
        self._next_file_id = max(
            self._next_file_id,
            edit.next_file_id or 0,
            max_added_id + 1 if max_added_id > 0 else 0,
        )
        if edit.last_seq is not None:
            self._last_seq = max(self._last_seq, edit.last_seq)
        if edit.wal_min_segment_id is not None:
            self._wal_min_segment_id = (
                edit.wal_min_segment_id
                if self._wal_min_segment_id is None
                else max(self._wal_min_segment_id, edit.wal_min_segment_id)
            )
        for lvl, ptr_key in edit.compact_pointers:
            self._compact_pointers[lvl] = ptr_key

    def to_snapshot_edit(self) -> VersionEdit:
        """Build a single self-contained ``VersionEdit`` capturing the full ``VersionSet``."""
        return VersionEdit(
            added_files=self.all_files(),
            next_file_id=self._next_file_id,
            last_seq=self._last_seq,
            wal_min_segment_id=self._wal_min_segment_id,
            compact_pointers=tuple(sorted(self._compact_pointers.items())),
            comparator_name=self._comparator_name,
        )


@dataclass(frozen=True, slots=True)
class ManifestRecoveryStats:
    """Summary metrics recorded by :meth:`Manifest.recover`."""

    edits_recovered: int
    truncated_bytes: int
    was_truncated: bool
    recovered_bytes: int


def _encode_frame(payload: bytes) -> bytes:
    body_header = _BODY_HEADER_STRUCT.pack(MANIFEST_FORMAT_VERSION, 0, len(payload))
    crc = zlib.crc32(payload, zlib.crc32(body_header)) & 0xFFFFFFFF
    return _PREFIX_STRUCT.pack(MANIFEST_MAGIC, crc) + body_header + payload


def _read_next_frame(
    fh: BinaryIO,
    offset: int,
    file_size: int,
) -> tuple[bytes | None, int, str | None]:
    remaining = file_size - offset
    if remaining < MANIFEST_HEADER_SIZE:
        return None, 0, f"Truncated frame header ({remaining} < {MANIFEST_HEADER_SIZE} bytes)"

    header = fh.read(MANIFEST_HEADER_SIZE)
    if len(header) != MANIFEST_HEADER_SIZE:
        return None, 0, "Unexpected EOF reading manifest header"

    magic, expected_crc, version, flags, payload_len = MANIFEST_HEADER_STRUCT.unpack(header)
    if magic != MANIFEST_MAGIC:
        return None, 0, f"Invalid manifest magic {magic!r}"
    if version != MANIFEST_FORMAT_VERSION:
        return None, 0, f"Unsupported manifest version {version}"
    if flags != 0:
        return None, 0, f"Unsupported manifest flags {flags:#x}"

    available = remaining - MANIFEST_HEADER_SIZE
    if payload_len > available:
        return None, 0, f"Truncated manifest payload (needed {payload_len}, have {available})"

    payload = fh.read(payload_len)
    if len(payload) != payload_len:
        return None, 0, "Unexpected EOF reading manifest payload"

    actual_crc = zlib.crc32(payload, zlib.crc32(header[8:])) & 0xFFFFFFFF
    if actual_crc != expected_crc:
        return (
            None,
            0,
            f"CRC32 mismatch (expected {expected_crc:#010x}, got {actual_crc:#010x})",
        )

    return payload, MANIFEST_HEADER_SIZE + payload_len, None


class Manifest:
    """Append-only CRC32-framed ``VersionEdit`` log with atomic checkpoints."""

    def __init__(
        self,
        path: str | Path,
        *,
        fsync: bool = True,
        auto_checkpoint_edits: int | None = None,
    ) -> None:
        self._path = Path(path)
        if not isinstance(fsync, bool):
            raise TypeError(f"fsync must be a bool, got {type(fsync).__name__}")
        self._fsync = fsync
        self._auto_checkpoint_edits = (
            validate_positive_int(auto_checkpoint_edits, "auto_checkpoint_edits")
            if auto_checkpoint_edits is not None
            else None
        )

        self._file: BinaryIO | None = None
        self._file_stack = ExitStack()
        self._closed = False
        self._recovered = False
        self._version_set = VersionSet()
        self._edit_count = 0
        self._file_size = 0
        self._bytes_written = 0
        self._last_recovery: ManifestRecoveryStats | None = None

        self._path.parent.mkdir(parents=True, exist_ok=True)
        if not self._path.exists():
            self._open_append()
            self._recovered = True

    @classmethod
    def open(
        cls,
        path: str | Path,
        *,
        fsync: bool = True,
        strict: bool = False,
        auto_checkpoint_edits: int | None = None,
    ) -> Manifest:
        """Open and immediately recover a :class:`Manifest` at ``path``."""
        manifest = cls(
            path,
            fsync=fsync,
            auto_checkpoint_edits=auto_checkpoint_edits,
        )
        manifest.recover(strict=strict)
        return manifest

    @property
    def path(self) -> Path:
        """Filesystem path of the MANIFEST log file."""
        return self._path

    @property
    def version_set(self) -> VersionSet:
        """Current in-memory :class:`VersionSet`."""
        return self._version_set

    @property
    def last_recovery(self) -> ManifestRecoveryStats | None:
        """Statistics from the most recent :meth:`recover` invocation."""
        return self._last_recovery

    @property
    def edit_count(self) -> int:
        """Number of ``VersionEdit`` records currently persisted in the log."""
        return self._edit_count

    @property
    def file_size(self) -> int:
        """Current byte length of the MANIFEST file."""
        return self._file_size

    @property
    def bytes_written(self) -> int:
        """Total framed bytes written to MANIFEST during this open session."""
        return self._bytes_written

    @property
    def is_closed(self) -> bool:
        """Return ``True`` after :meth:`close` has been called."""
        return self._closed

    def __enter__(self) -> Manifest:
        self._ensure_open()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def _ensure_open(self) -> None:
        if self._closed:
            raise ValueError("Manifest is closed")

    def _cleanup_stale_temps(self) -> None:
        prefix = f".{self._path.name}."
        for child in self._path.parent.iterdir():
            if child.is_file() and child.name.startswith(prefix) and child.name.endswith(".tmp"):
                child.unlink(missing_ok=True)

    def _open_append(self) -> None:
        stack = ExitStack()
        try:
            fh = stack.enter_context(self._path.open("ab"))
            size = self._path.stat().st_size
        except BaseException:
            stack.close()
            raise
        self._file_stack.close()
        self._file_stack = stack
        self._file = fh
        self._file_size = size

    def _close_file(self) -> None:
        if self._file is None:
            return
        try:
            self._file.flush()
            if self._fsync:
                os.fsync(self._file.fileno())
        finally:
            self._file_stack.close()
            self._file = None

    def _truncate_tail(self, valid_bytes: int) -> None:
        with self._path.open("r+b") as fh:
            fh.truncate(valid_bytes)
            fh.flush()
            if self._fsync:
                os.fsync(fh.fileno())

    def recover(self, *, strict: bool = False) -> VersionSet:
        """Replay MANIFEST edits, truncating torn or corrupt tail frames unless ``strict=True``."""
        self._ensure_open()
        self._close_file()
        self._cleanup_stale_temps()

        vs = VersionSet()
        edits_recovered = 0
        last_valid_offset = 0
        file_size = self._path.stat().st_size if self._path.exists() else 0
        corruption_reason: str | None = None

        if file_size > 0:
            with self._path.open("rb") as fh:
                offset = 0
                while offset < file_size:
                    payload, frame_size, err = _read_next_frame(fh, offset, file_size)
                    if err is not None:
                        corruption_reason = err
                        break
                    assert payload is not None
                    try:
                        edit = VersionEdit.decode(payload)
                        vs.apply(edit)
                    except (TypeError, ValueError, UnicodeDecodeError) as exc:
                        corruption_reason = f"Invalid VersionEdit payload: {exc}"
                        break
                    offset += frame_size
                    last_valid_offset = offset
                    edits_recovered += 1

        truncated_bytes = 0
        if corruption_reason is not None:
            if strict:
                raise ManifestCorruptionError(self._path, last_valid_offset, corruption_reason)
            truncated_bytes = file_size - last_valid_offset
            if truncated_bytes > 0:
                self._truncate_tail(last_valid_offset)

        self._version_set = vs
        self._edit_count = edits_recovered
        self._recovered = True
        self._open_append()
        self._last_recovery = ManifestRecoveryStats(
            edits_recovered=edits_recovered,
            truncated_bytes=truncated_bytes,
            was_truncated=truncated_bytes > 0,
            recovered_bytes=last_valid_offset,
        )
        return self._version_set

    def append_edit(self, edit: VersionEdit) -> VersionSet:
        """Validate, durably append, and apply a ``VersionEdit`` to the MANIFEST."""
        self._ensure_open()
        if not self._recovered:
            self.recover(strict=False)

        candidate = self._version_set.copy()
        candidate.apply(edit)
        frame = _encode_frame(edit.encode())

        if self._file is None:
            self._open_append()
        assert self._file is not None
        self._file.write(frame)
        self._file.flush()
        if self._fsync:
            os.fsync(self._file.fileno())

        self._version_set = candidate
        self._file_size += len(frame)
        self._bytes_written += len(frame)
        self._edit_count += 1

        if (
            self._auto_checkpoint_edits is not None
            and self._edit_count >= self._auto_checkpoint_edits
        ):
            self.checkpoint()

        return self._version_set

    def checkpoint(self) -> None:
        """Atomically rewrite MANIFEST as a single compacted snapshot ``VersionEdit``."""
        self._ensure_open()
        if not self._recovered:
            self.recover(strict=False)

        snapshot = self._version_set.to_snapshot_edit()
        frame = _encode_frame(snapshot.encode())
        self._close_file()

        fd, tmp_name = tempfile.mkstemp(
            dir=self._path.parent,
            prefix=f".{self._path.name}.",
            suffix=".tmp",
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(frame)
                fh.flush()
                if self._fsync:
                    os.fsync(fh.fileno())
            os.replace(tmp_path, self._path)
            if self._fsync:
                fsync_dir(self._path.parent)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            with suppress(Exception):
                self._open_append()
            raise

        self._edit_count = 1
        self._bytes_written += len(frame)
        self._open_append()

    def close(self) -> None:
        """Flush and close the underlying MANIFEST file handle."""
        if self._closed:
            return
        try:
            self._close_file()
        finally:
            self._closed = True
