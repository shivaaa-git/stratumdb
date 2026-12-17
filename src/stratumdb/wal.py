"""Crash-safe CRC32 Write-Ahead Log with atomic batches, fsync modes, and recovery."""

from __future__ import annotations

import os
import re
import struct
import zlib
from collections.abc import Iterable, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from enum import IntEnum, StrEnum
from pathlib import Path
from typing import BinaryIO

from stratumdb.types import (
    MAX_SEQ,
    InternalKey,
    MemTableEntry,
    OpType,
    validate_bytes,
    validate_seq,
)

WAL_MAGIC: bytes = b"SWAL"
_PREFIX_STRUCT = struct.Struct("<4sI")
_BODY_HEADER_STRUCT = struct.Struct("<QBII")
WAL_HEADER_STRUCT = struct.Struct("<4sIQBII")
WAL_HEADER_SIZE: int = WAL_HEADER_STRUCT.size
_BATCH_COUNT_STRUCT = struct.Struct("<I")
_SEGMENT_PATTERN = re.compile(r"^(\d+)\.wal$")
DEFAULT_MAX_SEGMENT_BYTES: int = 4 * 1024 * 1024


class FsyncMode(StrEnum):
    """Durability policy controlling when ``os.fsync`` is invoked."""

    ALWAYS = "always"
    BATCH = "batch"
    NONE = "none"


class WalRecordOp(IntEnum):
    """Binary operation codes stored in WAL record headers."""

    DELETE = int(OpType.DELETE)
    PUT = int(OpType.PUT)
    BATCH_BEGIN = 2
    BATCH_COMMIT = 3


class WALCorruptionError(Exception):
    """Raised during strict WAL recovery when a corrupt or torn frame is found."""

    def __init__(self, segment_path: Path, offset: int, reason: str) -> None:
        self.segment_path = segment_path
        self.offset = offset
        self.reason = reason
        super().__init__(f"Corrupt WAL segment {segment_path} at offset {offset}: {reason}")


@dataclass(frozen=True, slots=True)
class WALRecoveryStats:
    """Summary metrics recorded by :meth:`WriteAheadLog.recover`."""

    records_recovered: int
    segments_read: int
    truncated_bytes: int
    truncated_segments: tuple[Path, ...]
    max_seq: int | None


@dataclass(frozen=True, slots=True)
class _DecodedFrame:
    seq: int
    op: WalRecordOp
    key: bytes
    val: bytes
    size: int


def _normalize_fsync_mode(mode: FsyncMode | str) -> FsyncMode:
    if isinstance(mode, FsyncMode):
        return mode
    if not isinstance(mode, str):
        raise TypeError(f"fsync_mode must be FsyncMode or str, got {type(mode).__name__}")
    try:
        return FsyncMode(mode)
    except ValueError as exc:
        valid = ", ".join(m.value for m in FsyncMode)
        raise ValueError(f"fsync_mode must be one of ({valid}), got {mode!r}") from exc


def _validate_positive_int(value: int | None, field_name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field_name} must be an int or None, got {type(value).__name__}")
    if value < 1:
        raise ValueError(f"{field_name} must be >= 1, got {value}")
    return value


def _segment_filename(segment_id: int) -> str:
    return f"{segment_id:06d}.wal"


def _compute_frame_crc(body_header: bytes, key: bytes, val: bytes) -> int:
    crc = zlib.crc32(body_header)
    crc = zlib.crc32(key, crc)
    return zlib.crc32(val, crc) & 0xFFFFFFFF


def _encode_frame(seq: int, op: WalRecordOp, key: bytes, val: bytes) -> bytes:
    body_header = _BODY_HEADER_STRUCT.pack(seq, int(op), len(key), len(val))
    crc = _compute_frame_crc(body_header, key, val)
    return _PREFIX_STRUCT.pack(WAL_MAGIC, crc) + body_header + key + val


def _encode_entry(entry: MemTableEntry) -> bytes:
    return _encode_frame(
        seq=entry.seq,
        op=WalRecordOp(entry.op_type),
        key=entry.user_key,
        val=entry.value,
    )


def _encode_batch(entries: Sequence[MemTableEntry]) -> bytes:
    if len(entries) == 1:
        return _encode_entry(entries[0])

    parts = [
        _encode_frame(
            seq=entries[0].seq,
            op=WalRecordOp.BATCH_BEGIN,
            key=b"",
            val=_BATCH_COUNT_STRUCT.pack(len(entries)),
        )
    ]
    parts.extend(_encode_entry(entry) for entry in entries)
    parts.append(
        _encode_frame(
            seq=entries[-1].seq,
            op=WalRecordOp.BATCH_COMMIT,
            key=b"",
            val=b"",
        )
    )
    return b"".join(parts)


def _read_next_frame(
    fh: BinaryIO,
    offset: int,
    file_size: int,
) -> tuple[_DecodedFrame | None, str | None]:
    remaining = file_size - offset
    if remaining < WAL_HEADER_SIZE:
        return None, f"Truncated frame header ({remaining} < {WAL_HEADER_SIZE} bytes)"

    header_bytes = fh.read(WAL_HEADER_SIZE)
    if len(header_bytes) != WAL_HEADER_SIZE:
        return None, "Unexpected EOF reading frame header"

    magic, expected_crc, seq, op_raw, key_len, val_len = WAL_HEADER_STRUCT.unpack(header_bytes)
    if magic != WAL_MAGIC:
        return None, f"Invalid magic bytes {magic!r}"

    payload_len = key_len + val_len
    available = remaining - WAL_HEADER_SIZE
    if payload_len > available:
        return None, f"Truncated frame payload (needed {payload_len}, have {available})"

    payload_bytes = fh.read(payload_len)
    if len(payload_bytes) != payload_len:
        return None, "Unexpected EOF reading frame payload"

    actual_crc = zlib.crc32(payload_bytes, zlib.crc32(header_bytes[8:])) & 0xFFFFFFFF
    if actual_crc != expected_crc:
        return None, f"CRC32 mismatch (expected {expected_crc:#010x}, got {actual_crc:#010x})"

    try:
        op = WalRecordOp(op_raw)
    except ValueError:
        return None, f"Unknown WAL op code {op_raw}"

    return (
        _DecodedFrame(
            seq=seq,
            op=op,
            key=payload_bytes[:key_len],
            val=payload_bytes[key_len:],
            size=WAL_HEADER_SIZE + payload_len,
        ),
        None,
    )


class WriteAheadLog:
    """Segmented binary Write-Ahead Log with CRC32 framing and crash recovery.

    Record layout (little-endian):
    ``magic (4B) | crc32 (4B) | seq (8B) | op (1B) | key_len (4B) | val_len (4B) | key | val``.
    Multi-entry batches are bracketed with ``BATCH_BEGIN`` and ``BATCH_COMMIT``
    frames so torn or corrupted tail writes never partially apply a batch.
    """

    def __init__(
        self,
        wal_dir: str | Path,
        *,
        fsync_mode: FsyncMode | str = FsyncMode.BATCH,
        max_segment_bytes: int | None = DEFAULT_MAX_SEGMENT_BYTES,
        sync_batch_size: int | None = None,
        initial_next_seq: int = 1,
    ) -> None:
        self._wal_dir = Path(wal_dir)
        self._fsync_mode = _normalize_fsync_mode(fsync_mode)
        self._max_segment_bytes = _validate_positive_int(max_segment_bytes, "max_segment_bytes")
        self._sync_batch_size = _validate_positive_int(sync_batch_size, "sync_batch_size")
        self._next_seq = validate_seq(initial_next_seq, "initial_next_seq")

        self._wal_dir.mkdir(parents=True, exist_ok=True)
        self._file: BinaryIO | None = None
        self._file_stack = ExitStack()
        self._current_segment_id = 0
        self._current_segment_path = self._wal_dir / _segment_filename(1)
        self._current_size = 0
        self._dirty = False
        self._pending_sync_records = 0
        self._closed = False
        self._recovered = False
        self._last_recovery: WALRecoveryStats | None = None

        existing = self._list_segments_with_ids()
        if existing:
            self._current_segment_id, self._current_segment_path = existing[-1]
            self._current_size = self._current_segment_path.stat().st_size
        else:
            self._open_segment(1)
            self._recovered = True

    @property
    def wal_dir(self) -> Path:
        """Directory containing WAL segment files."""
        return self._wal_dir

    @property
    def fsync_mode(self) -> FsyncMode:
        """Configured durability sync policy."""
        return self._fsync_mode

    @property
    def max_segment_bytes(self) -> int | None:
        """Maximum segment byte size before automatic rotation, if enabled."""
        return self._max_segment_bytes

    @property
    def current_segment_id(self) -> int:
        """Numeric identifier of the active WAL segment."""
        return self._current_segment_id

    @property
    def current_segment_path(self) -> Path:
        """Filesystem path of the active WAL segment."""
        return self._current_segment_path

    @property
    def current_segment_size(self) -> int:
        """Current byte length of the active WAL segment."""
        return self._current_size

    @property
    def next_seq(self) -> int:
        """Next sequence number assigned when ``seq=None``."""
        return self._next_seq

    @property
    def is_closed(self) -> bool:
        """Return ``True`` after :meth:`close` has been called."""
        return self._closed

    @property
    def last_recovery(self) -> WALRecoveryStats | None:
        """Statistics captured during the most recent :meth:`recover` call."""
        return self._last_recovery

    def __enter__(self) -> WriteAheadLog:
        self._ensure_open()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def _ensure_open(self) -> None:
        if self._closed:
            raise ValueError("WriteAheadLog is closed")

    def _list_segments_with_ids(self) -> list[tuple[int, Path]]:
        found: list[tuple[int, Path]] = []
        if not self._wal_dir.exists():
            return found
        for child in self._wal_dir.iterdir():
            if not child.is_file():
                continue
            match = _SEGMENT_PATTERN.match(child.name)
            if match is not None:
                found.append((int(match.group(1)), child))
        found.sort(key=lambda item: item[0])
        return found

    def segments(self) -> list[Path]:
        """Return existing WAL segment paths sorted from oldest to newest."""
        return [path for _, path in self._list_segments_with_ids()]

    def _open_segment(self, segment_id: int) -> Path:
        path = self._wal_dir / _segment_filename(segment_id)
        stack = ExitStack()
        try:
            fh = stack.enter_context(path.open("ab"))
            size = path.stat().st_size
        except BaseException:
            stack.close()
            raise
        self._file_stack.close()
        self._file_stack = stack
        self._file = fh
        self._current_segment_id = segment_id
        self._current_segment_path = path
        self._current_size = size
        self._dirty = False
        self._pending_sync_records = 0
        return path

    def _ensure_writer_ready(self) -> None:
        if self._file is not None:
            return
        existing = self._list_segments_with_ids()
        if not existing:
            self._open_segment(1)
            return
        last_id, last_path = existing[-1]
        # Avoid appending after unverified bytes if writing without calling recover() first.
        if not self._recovered and last_path.stat().st_size > 0:
            self._open_segment(last_id + 1)
        else:
            self._open_segment(last_id)

    def _fsync_active(self) -> None:
        if self._file is None:
            return
        self._file.flush()
        os.fsync(self._file.fileno())
        self._dirty = False
        self._pending_sync_records = 0

    def _close_active_file(self, *, sync_if_dirty: bool) -> None:
        if self._file is None:
            return
        try:
            self._file.flush()
            if sync_if_dirty and self._dirty and self._fsync_mode is not FsyncMode.NONE:
                os.fsync(self._file.fileno())
        finally:
            self._file_stack.close()
            self._file = None
            self._dirty = False
            self._pending_sync_records = 0

    def _resolve_write_seq(self, seq: int | None) -> int:
        if seq is not None:
            return validate_seq(seq, "seq")
        if self._next_seq > MAX_SEQ:
            raise ValueError("Auto-incremented sequence number exceeded MAX_SEQ")
        return self._next_seq

    def _advance_next_seq(self, written_seq: int) -> None:
        self._next_seq = max(self._next_seq, written_seq + 1)

    def _maybe_rotate_for(self, payload_len: int) -> None:
        self._ensure_writer_ready()
        if (
            self._max_segment_bytes is not None
            and self._current_size > 0
            and self._current_size + payload_len > self._max_segment_bytes
        ):
            self.rotate()

    def _should_fsync(self, *, is_batch: bool) -> bool:
        if self._fsync_mode is FsyncMode.ALWAYS:
            return True
        if self._fsync_mode is not FsyncMode.BATCH:
            return False
        if is_batch:
            return True
        return (
            self._sync_batch_size is not None
            and self._pending_sync_records >= self._sync_batch_size
        )

    def _write_payload(self, payload: bytes, record_count: int, *, is_batch: bool) -> int:
        self._maybe_rotate_for(len(payload))
        assert self._file is not None
        self._file.write(payload)
        self._file.flush()
        self._current_size += len(payload)
        self._dirty = True
        self._pending_sync_records += record_count

        if self._should_fsync(is_batch=is_batch):
            self._fsync_active()

        return len(payload)

    def append(self, entry: MemTableEntry) -> int:
        """Append a single validated ``MemTableEntry`` and return bytes written."""
        self._ensure_open()
        if not isinstance(entry, MemTableEntry):
            raise TypeError(
                f"entry must be a MemTableEntry instance, got {type(entry).__name__}"
            )
        frame = _encode_entry(entry)
        written = self._write_payload(frame, record_count=1, is_batch=False)
        self._advance_next_seq(entry.seq)
        return written

    def put(self, user_key: bytes, value: bytes, seq: int | None = None) -> int:
        """Append a ``PUT`` record for ``user_key`` and return the sequence number used."""
        self._ensure_open()
        key_bytes = validate_bytes(user_key, "user_key")
        val_bytes = validate_bytes(value, "value")
        write_seq = self._resolve_write_seq(seq)
        entry = MemTableEntry(
            key=InternalKey(user_key=key_bytes, seq=write_seq, op_type=OpType.PUT),
            value=val_bytes,
        )
        self.append(entry)
        return write_seq

    def delete(self, user_key: bytes, seq: int | None = None) -> int:
        """Append a ``DELETE`` tombstone for ``user_key`` and return the sequence number used."""
        self._ensure_open()
        key_bytes = validate_bytes(user_key, "user_key")
        write_seq = self._resolve_write_seq(seq)
        entry = MemTableEntry(
            key=InternalKey(user_key=key_bytes, seq=write_seq, op_type=OpType.DELETE),
            value=b"",
        )
        self.append(entry)
        return write_seq

    def write_batch(self, entries: Iterable[MemTableEntry]) -> int:
        """Atomically append a batch of ``MemTableEntry`` items and return bytes written."""
        self._ensure_open()
        batch: list[MemTableEntry] = []
        for entry in entries:
            if not isinstance(entry, MemTableEntry):
                raise TypeError(
                    f"Every batch item must be a MemTableEntry, got {type(entry).__name__}"
                )
            batch.append(entry)

        if not batch:
            return 0

        payload = _encode_batch(batch)
        written = self._write_payload(payload, record_count=len(batch), is_batch=True)
        self._advance_next_seq(max(item.seq for item in batch))
        return written

    def sync(self) -> None:
        """Flush and ``os.fsync`` the active segment file if open."""
        self._ensure_open()
        self._fsync_active()

    def rotate(self) -> Path:
        """Seal the active segment and open a new numbered segment file."""
        self._ensure_open()
        self._close_active_file(sync_if_dirty=True)
        existing = self._list_segments_with_ids()
        max_existing_id = existing[-1][0] if existing else 0
        next_id = max(self._current_segment_id, max_existing_id) + 1
        return self._open_segment(next_id)

    def delete_segments_before(self, segment_id: int) -> list[Path]:
        """Delete sealed WAL segments whose numeric ID is strictly less than ``segment_id``."""
        self._ensure_open()
        if isinstance(segment_id, bool) or not isinstance(segment_id, int):
            raise TypeError(f"segment_id must be an int, got {type(segment_id).__name__}")
        if segment_id < 0:
            raise ValueError(f"segment_id must be >= 0, got {segment_id}")
        if segment_id > self._current_segment_id:
            raise ValueError(
                f"Cannot delete active segment {self._current_segment_id} "
                f"(requested < {segment_id})"
            )

        deleted: list[Path] = []
        for seg_id, path in self._list_segments_with_ids():
            if seg_id < segment_id:
                path.unlink()
                deleted.append(path)
        return deleted

    def _truncate_segment(self, seg_path: Path, valid_bytes: int) -> None:
        with open(seg_path, "r+b") as fh:
            fh.truncate(valid_bytes)
            fh.flush()
            if self._fsync_mode is not FsyncMode.NONE:
                os.fsync(fh.fileno())

    def _recover_segment(
        self,
        seg_path: Path,
        *,
        strict: bool,
    ) -> tuple[list[MemTableEntry], int, bool]:
        file_size = seg_path.stat().st_size
        if file_size == 0:
            return [], 0, False

        entries: list[MemTableEntry] = []
        offset = 0
        last_committed_offset = 0
        in_batch = False
        expected_batch_count = 0
        pending_batch: list[MemTableEntry] = []
        corruption_reason: str | None = None

        with open(seg_path, "rb") as fh:
            while offset < file_size:
                frame, err = _read_next_frame(fh, offset, file_size)
                if err is not None:
                    corruption_reason = err
                    break
                assert frame is not None

                if frame.op is WalRecordOp.BATCH_BEGIN:
                    if in_batch or len(frame.val) != _BATCH_COUNT_STRUCT.size or frame.key:
                        corruption_reason = "Malformed BATCH_BEGIN frame"
                        break
                    (expected_batch_count,) = _BATCH_COUNT_STRUCT.unpack(frame.val)
                    if expected_batch_count < 1:
                        corruption_reason = "BATCH_BEGIN count must be >= 1"
                        break
                    in_batch = True
                    pending_batch = []
                    offset += frame.size
                    continue

                if frame.op is WalRecordOp.BATCH_COMMIT:
                    if (
                        not in_batch
                        or frame.key
                        or frame.val
                        or len(pending_batch) != expected_batch_count
                    ):
                        corruption_reason = "Malformed or mismatched BATCH_COMMIT frame"
                        break
                    entries.extend(pending_batch)
                    pending_batch = []
                    in_batch = False
                    expected_batch_count = 0
                    offset += frame.size
                    last_committed_offset = offset
                    continue

                try:
                    entry = MemTableEntry(
                        key=InternalKey(
                            user_key=frame.key,
                            seq=frame.seq,
                            op_type=OpType(frame.op),
                        ),
                        value=frame.val,
                    )
                except (TypeError, ValueError) as exc:
                    corruption_reason = f"Invalid record entry: {exc}"
                    break

                offset += frame.size
                if in_batch:
                    pending_batch.append(entry)
                else:
                    entries.append(entry)
                    last_committed_offset = offset

        if in_batch and corruption_reason is None:
            corruption_reason = "Uncommitted batch at end of segment"

        if corruption_reason is not None:
            if strict:
                raise WALCorruptionError(seg_path, last_committed_offset, corruption_reason)
            truncated_bytes = file_size - last_committed_offset
            if truncated_bytes > 0:
                self._truncate_segment(seg_path, last_committed_offset)
            return entries, truncated_bytes, True

        return entries, 0, False

    def recover(self, *, strict: bool = False) -> list[MemTableEntry]:
        """Replay WAL segments in order, truncating torn or corrupted tail frames.

        When ``strict=True``, raises :exc:`WALCorruptionError` instead of
        truncating corrupted or incomplete trailing records.
        """
        self._ensure_open()
        self._close_active_file(sync_if_dirty=False)

        segments = self._list_segments_with_ids()
        recovered_entries: list[MemTableEntry] = []
        segments_read = 0
        total_truncated = 0
        truncated_paths: list[Path] = []
        max_seq: int | None = None
        resume_segment_id: int | None = None

        for idx, (seg_id, seg_path) in enumerate(segments):
            segments_read += 1
            seg_entries, truncated, hit_corruption = self._recover_segment(seg_path, strict=strict)
            recovered_entries.extend(seg_entries)
            for entry in seg_entries:
                max_seq = entry.seq if max_seq is None else max(max_seq, entry.seq)

            if truncated > 0:
                total_truncated += truncated
                truncated_paths.append(seg_path)

            if hit_corruption:
                for _, later_path in segments[idx + 1 :]:
                    later_size = later_path.stat().st_size
                    if later_size > 0:
                        total_truncated += later_size
                        truncated_paths.append(later_path)
                    later_path.unlink()
                resume_segment_id = seg_id
                break

        if max_seq is not None:
            self._advance_next_seq(max_seq)

        self._recovered = True
        self._last_recovery = WALRecoveryStats(
            records_recovered=len(recovered_entries),
            segments_read=segments_read,
            truncated_bytes=total_truncated,
            truncated_segments=tuple(truncated_paths),
            max_seq=max_seq,
        )

        if not segments:
            self._open_segment(1)
        elif resume_segment_id is not None:
            self._open_segment(resume_segment_id)
        else:
            self._open_segment(segments[-1][0])

        return recovered_entries

    def close(self) -> None:
        """Flush, sync (per ``fsync_mode``), and close the active WAL segment."""
        if self._closed:
            return
        try:
            self._close_active_file(sync_if_dirty=True)
        finally:
            self._closed = True
