"""Prefix-compressed SSTable writer and mmap reader with CRC32 block checksums."""

from __future__ import annotations

import mmap
import os
import struct
import tempfile
import zlib
from bisect import bisect_left
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from stratumdb.bloom import DEFAULT_BITS_PER_KEY, BloomFilter
from stratumdb.types import (
    MAX_SEQ,
    InternalKey,
    MemTableEntry,
    OpType,
    normalize_scan_bounds,
    past_end_key,
    resolve_read_seq,
    validate_bytes,
    validate_seq,
)

DEFAULT_BLOCK_SIZE: int = 4096
DEFAULT_RESTART_INTERVAL: int = 16

SSTABLE_MAGIC: bytes = b"STRATUM1"
SSTABLE_FORMAT_VERSION: int = 1

BLOCK_COMPRESSION_NONE: int = 0
_BLOCK_TRAILER_STRUCT = struct.Struct("<BI")
BLOCK_TRAILER_SIZE: int = _BLOCK_TRAILER_STRUCT.size

_U32_STRUCT = struct.Struct("<I")
_FOOTER_PREFIX_STRUCT = struct.Struct("<QQQQQQI")
SSTABLE_FOOTER_STRUCT = struct.Struct("<QQQQQQII8s")
FOOTER_SIZE: int = SSTABLE_FOOTER_STRUCT.size

_MAX_UVARINT_BYTES: int = 10


class SSTableCorruptionError(Exception):
    """Raised when an SSTable file fails structural or integrity validation."""

    def __init__(self, path: Path, offset: int, reason: str) -> None:
        self.path = path
        self.offset = offset
        self.reason = reason
        super().__init__(f"Corrupt SSTable {path} at offset {offset}: {reason}")


class SSTableChecksumError(SSTableCorruptionError):
    """Raised when an SSTable block or footer fails CRC32 verification."""


@dataclass(frozen=True, slots=True)
class BlockHandle:
    """Byte range locating an SSTable block payload (excluding its 5-byte trailer)."""

    offset: int
    size: int

    @property
    def end_offset(self) -> int:
        """Byte offset immediately after the block payload and its CRC32 trailer."""
        return self.offset + self.size + BLOCK_TRAILER_SIZE


@dataclass(frozen=True, slots=True)
class SSTableMetadata:
    """Summary metadata and block directory stored in an SSTable."""

    entry_count: int
    distinct_key_count: int
    data_block_count: int
    block_size: int
    restart_interval: int
    min_seq: int | None
    max_seq: int | None
    min_key: bytes | None
    max_key: bytes | None
    meta_handle: BlockHandle
    filter_handle: BlockHandle
    index_handle: BlockHandle
    bloom_bits_per_key: int | None
    bloom_bits: int
    bloom_hashes: int
    bloom_bytes: int


def _validate_positive_int(value: object, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field_name} must be an int, got {type(value).__name__}")
    if value < 1:
        raise ValueError(f"{field_name} must be >= 1, got {value}")
    return value


def _normalize_bits_per_key(bits_per_key: int | None) -> int:
    if bits_per_key is None:
        return 0
    if isinstance(bits_per_key, bool) or not isinstance(bits_per_key, int):
        raise TypeError(
            f"bits_per_key must be an int or None, got {type(bits_per_key).__name__}"
        )
    if bits_per_key < 0:
        raise ValueError(f"bits_per_key must be >= 0, got {bits_per_key}")
    return bits_per_key


def _encode_uvarint(value: int) -> bytes:
    if value < 0:
        raise ValueError(f"uvarint cannot encode negative value {value}")
    out = bytearray()
    while value >= 0x80:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    out.append(value)
    return bytes(out)


def _decode_uvarint(buf: bytes, pos: int, limit: int) -> tuple[int, int]:
    result = 0
    shift = 0
    for count in range(_MAX_UVARINT_BYTES):
        if pos >= limit:
            raise ValueError("Truncated uvarint in SSTable block")
        byte = buf[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if (byte & 0x80) == 0:
            if count == _MAX_UVARINT_BYTES - 1 and byte > 0x03:
                raise ValueError("uvarint exceeds 65-bit limit")
            return result, pos
        shift += 7
    raise ValueError("uvarint exceeded maximum byte length")


def _common_prefix_len(a: bytes, b: bytes) -> int:
    limit = min(len(a), len(b))
    idx = 0
    while idx < limit and a[idx] == b[idx]:
        idx += 1
    return idx


def _encode_block_handle(handle: BlockHandle) -> bytes:
    return _encode_uvarint(handle.offset) + _encode_uvarint(handle.size)


def _decode_block_handle(buf: bytes) -> BlockHandle:
    offset, pos = _decode_uvarint(buf, 0, len(buf))
    size, pos = _decode_uvarint(buf, pos, len(buf))
    if pos != len(buf):
        raise ValueError("Trailing bytes in encoded BlockHandle")
    return BlockHandle(offset=offset, size=size)


def _pack_block(payload: bytes, compression_type: int = BLOCK_COMPRESSION_NONE) -> bytes:
    type_byte = bytes((compression_type,))
    crc = zlib.crc32(type_byte, zlib.crc32(payload)) & 0xFFFFFFFF
    return payload + _BLOCK_TRAILER_STRUCT.pack(compression_type, crc)


def _read_verified_block(
    mm: mmap.mmap,
    file_size: int,
    handle: BlockHandle,
    path: Path,
    label: str,
) -> bytes:
    if handle.offset < 0 or handle.size < 0 or handle.end_offset > file_size:
        raise SSTableCorruptionError(
            path,
            handle.offset,
            f"{label} handle ({handle.offset}+{handle.size}) out of bounds for size {file_size}",
        )

    payload = mm[handle.offset : handle.offset + handle.size]
    trailer = mm[handle.offset + handle.size : handle.end_offset]
    compression_type, expected_crc = _BLOCK_TRAILER_STRUCT.unpack(trailer)
    actual_crc = zlib.crc32(trailer[:1], zlib.crc32(payload)) & 0xFFFFFFFF
    if actual_crc != expected_crc:
        raise SSTableChecksumError(
            path,
            handle.offset,
            f"{label} CRC32 mismatch (expected {expected_crc:#010x}, got {actual_crc:#010x})",
        )
    if compression_type != BLOCK_COMPRESSION_NONE:
        raise SSTableCorruptionError(
            path,
            handle.offset,
            f"Unsupported {label} compression type {compression_type}",
        )
    return payload


class _BlockBuilder:
    """Prefix-compressed block encoder with periodic full-key restart points."""

    def __init__(self, restart_interval: int) -> None:
        self._restart_interval = restart_interval
        self._buf = bytearray()
        self._restarts: list[int] = []
        self._entry_count = 0
        self._prev_user_key = b""
        self._last_key: InternalKey | None = None

    @property
    def is_empty(self) -> bool:
        return self._entry_count == 0

    @property
    def entry_count(self) -> int:
        return self._entry_count

    @property
    def last_key(self) -> InternalKey | None:
        return self._last_key

    def _entry_prefix_len(self, user_key: bytes) -> int:
        if self._entry_count % self._restart_interval == 0:
            return 0
        return _common_prefix_len(self._prev_user_key, user_key)

    def estimated_entry_size(self, key: InternalKey, value: bytes) -> int:
        """Estimate serialized byte increment for ``(key, value)`` inside this block."""
        shared = self._entry_prefix_len(key.user_key)
        unshared = len(key.user_key) - shared
        restart_extra = 4 if self._entry_count % self._restart_interval == 0 else 0
        return 16 + unshared + len(value) + restart_extra

    def estimated_size(self) -> int:
        """Current serialized block payload size including restart trailer."""
        return len(self._buf) + (len(self._restarts) + 1) * 4

    def add(self, key: InternalKey, value: bytes) -> None:
        """Append a sorted ``(InternalKey, value)`` entry to the block."""
        if self._entry_count % self._restart_interval == 0:
            self._restarts.append(len(self._buf))
            shared = 0
        else:
            shared = _common_prefix_len(self._prev_user_key, key.user_key)

        unshared = len(key.user_key) - shared
        seq_op_tag = (key.seq << 1) | int(key.op_type)

        self._buf.extend(_encode_uvarint(shared))
        self._buf.extend(_encode_uvarint(unshared))
        self._buf.extend(_encode_uvarint(len(value)))
        self._buf.extend(_encode_uvarint(seq_op_tag))
        if unshared:
            self._buf.extend(key.user_key[shared:])
        if value:
            self._buf.extend(value)

        self._prev_user_key = key.user_key
        self._last_key = key
        self._entry_count += 1

    def finish(self) -> bytes:
        """Finalize and return the block payload with restart offsets appended."""
        for restart_offset in self._restarts:
            self._buf.extend(_U32_STRUCT.pack(restart_offset))
        self._buf.extend(_U32_STRUCT.pack(len(self._restarts)))
        return bytes(self._buf)

    def reset(self) -> None:
        """Reset builder state for the next block."""
        self._buf.clear()
        self._restarts.clear()
        self._entry_count = 0
        self._prev_user_key = b""
        self._last_key = None


class _BlockView:
    """Decoder and restart-point binary-search view over a verified SSTable block."""

    __slots__ = ("_data_end", "_file_offset", "_path", "_payload", "_restarts")

    def __init__(self, payload: bytes, path: Path, file_offset: int) -> None:
        if len(payload) < 4:
            raise SSTableCorruptionError(
                path, file_offset, f"Block payload too short ({len(payload)} < 4 bytes)"
            )

        (num_restarts,) = _U32_STRUCT.unpack_from(payload, len(payload) - 4)
        trailer_bytes = (num_restarts + 1) * 4
        if trailer_bytes > len(payload):
            raise SSTableCorruptionError(
                path,
                file_offset,
                f"Block restart count {num_restarts} exceeds payload size {len(payload)}",
            )

        data_end = len(payload) - trailer_bytes
        if num_restarts == 0:
            if data_end != 0:
                raise SSTableCorruptionError(
                    path, file_offset, "Non-empty block has zero restart points"
                )
            restarts: tuple[int, ...] = ()
        else:
            restarts = struct.unpack_from(f"<{num_restarts}I", payload, data_end)
            if restarts[0] != 0:
                raise SSTableCorruptionError(
                    path, file_offset, f"First restart offset must be 0, got {restarts[0]}"
                )
            for idx in range(len(restarts)):
                offset = restarts[idx]
                if offset >= data_end:
                    raise SSTableCorruptionError(
                        path,
                        file_offset,
                        f"Restart offset {offset} past block data end {data_end}",
                    )
                if idx > 0 and offset <= restarts[idx - 1]:
                    raise SSTableCorruptionError(
                        path, file_offset, "Non-increasing restart offsets in block"
                    )

        self._payload = payload
        self._restarts = restarts
        self._data_end = data_end
        self._path = path
        self._file_offset = file_offset

    @property
    def num_restarts(self) -> int:
        return len(self._restarts)

    def _decode_at(
        self,
        pos: int,
        prev_user_key: bytes,
        *,
        require_full_key: bool = False,
    ) -> tuple[InternalKey, bytes, int]:
        try:
            shared, pos = _decode_uvarint(self._payload, pos, self._data_end)
            unshared, pos = _decode_uvarint(self._payload, pos, self._data_end)
            val_len, pos = _decode_uvarint(self._payload, pos, self._data_end)
            seq_op_tag, pos = _decode_uvarint(self._payload, pos, self._data_end)
        except ValueError as exc:
            raise SSTableCorruptionError(self._path, self._file_offset, str(exc)) from exc

        if require_full_key and shared != 0:
            raise SSTableCorruptionError(
                self._path,
                self._file_offset,
                f"Restart entry must have shared_len=0, got {shared}",
            )
        if shared > len(prev_user_key):
            raise SSTableCorruptionError(
                self._path,
                self._file_offset,
                f"Invalid prefix shared length {shared} > {len(prev_user_key)}",
            )
        if pos + unshared + val_len > self._data_end:
            raise SSTableCorruptionError(
                self._path,
                self._file_offset,
                "Entry key/value extends past block data boundary",
            )

        unshared_key = self._payload[pos : pos + unshared]
        pos += unshared
        user_key = prev_user_key[:shared] + unshared_key if shared else unshared_key
        value = self._payload[pos : pos + val_len]
        pos += val_len

        seq = seq_op_tag >> 1
        op_raw = seq_op_tag & 1
        try:
            validate_seq(seq)
            key = InternalKey(user_key=user_key, seq=seq, op_type=OpType(op_raw))
        except (TypeError, ValueError) as exc:
            raise SSTableCorruptionError(
                self._path, self._file_offset, f"Invalid block key: {exc}"
            ) from exc

        return key, value, pos

    def _find_restart_offset(self, target: InternalKey) -> int:
        if not self._restarts:
            return 0
        lo = 0
        hi = len(self._restarts) - 1
        best = 0
        while lo <= hi:
            mid = (lo + hi) // 2
            mid_key, _, _ = self._decode_at(
                self._restarts[mid], b"", require_full_key=True
            )
            if mid_key < target:
                best = mid
                lo = mid + 1
            elif mid_key == target:
                return self._restarts[mid]
            else:
                hi = mid - 1
        return self._restarts[best]

    def seek_first_ge(self, target: InternalKey) -> tuple[InternalKey, bytes] | None:
        """Return the first ``(key, value)`` in this block with ``key >= target``."""
        if not self._restarts:
            return None
        pos = self._find_restart_offset(target)
        prev_user_key = b""
        while pos < self._data_end:
            key, value, pos = self._decode_at(pos, prev_user_key)
            prev_user_key = key.user_key
            if key >= target:
                return key, value
        return None

    def iter_from(self, target: InternalKey | None = None) -> Iterator[tuple[InternalKey, bytes]]:
        """Yield ``(key, value)`` pairs from the first entry ``>= target`` to block end."""
        if not self._restarts:
            return
        pos = 0 if target is None else self._find_restart_offset(target)
        prev_user_key = b""
        seeking = target is not None
        while pos < self._data_end:
            key, value, pos = self._decode_at(pos, prev_user_key)
            prev_user_key = key.user_key
            if seeking:
                assert target is not None
                if key < target:
                    continue
                seeking = False
            yield key, value


def _encode_meta_block(
    *,
    entry_count: int,
    distinct_key_count: int,
    data_block_count: int,
    block_size: int,
    restart_interval: int,
    bits_per_key: int,
    min_seq: int | None,
    max_seq: int | None,
    min_key: bytes | None,
    max_key: bytes | None,
) -> bytes:
    parts = [
        _encode_uvarint(entry_count),
        _encode_uvarint(distinct_key_count),
        _encode_uvarint(data_block_count),
        _encode_uvarint(block_size),
        _encode_uvarint(restart_interval),
        _encode_uvarint(bits_per_key),
    ]
    if entry_count == 0:
        parts.append(b"\x00")
    else:
        assert min_seq is not None and max_seq is not None
        assert min_key is not None and max_key is not None
        parts.append(b"\x01")
        parts.append(_encode_uvarint(min_seq))
        parts.append(_encode_uvarint(max_seq))
        parts.append(_encode_uvarint(len(min_key)))
        parts.append(min_key)
        parts.append(_encode_uvarint(len(max_key)))
        parts.append(max_key)
    return b"".join(parts)


def _decode_meta_block(
    payload: bytes,
    path: Path,
    offset: int,
    *,
    meta_handle: BlockHandle,
    filter_handle: BlockHandle,
    index_handle: BlockHandle,
    bloom_bits: int,
    bloom_hashes: int,
    bloom_bytes: int,
) -> SSTableMetadata:
    limit = len(payload)
    try:
        entry_count, pos = _decode_uvarint(payload, 0, limit)
        distinct_key_count, pos = _decode_uvarint(payload, pos, limit)
        data_block_count, pos = _decode_uvarint(payload, pos, limit)
        block_size, pos = _decode_uvarint(payload, pos, limit)
        restart_interval, pos = _decode_uvarint(payload, pos, limit)
        bits_per_key, pos = _decode_uvarint(payload, pos, limit)
        if pos >= limit:
            raise ValueError("Missing bounds flag in meta block")
        has_bounds = payload[pos]
        pos += 1
        if has_bounds not in (0, 1):
            raise ValueError(f"Invalid bounds flag {has_bounds} in meta block")

        min_seq: int | None = None
        max_seq: int | None = None
        min_key: bytes | None = None
        max_key: bytes | None = None
        if has_bounds == 1:
            if entry_count == 0:
                raise ValueError("Empty SSTable cannot carry key bounds")
            min_seq, pos = _decode_uvarint(payload, pos, limit)
            max_seq, pos = _decode_uvarint(payload, pos, limit)
            validate_seq(min_seq, "min_seq")
            validate_seq(max_seq, "max_seq")
            min_len, pos = _decode_uvarint(payload, pos, limit)
            if pos + min_len > limit:
                raise ValueError("Truncated min_key in meta block")
            min_key = payload[pos : pos + min_len]
            pos += min_len
            max_len, pos = _decode_uvarint(payload, pos, limit)
            if pos + max_len > limit:
                raise ValueError("Truncated max_key in meta block")
            max_key = payload[pos : pos + max_len]
            pos += max_len
        elif entry_count != 0:
            raise ValueError("Non-empty SSTable missing key bounds")

        if pos != limit:
            raise ValueError("Trailing bytes in meta block")
        if block_size < 1 or restart_interval < 1:
            raise ValueError("Invalid block parameters in meta block")
    except ValueError as exc:
        raise SSTableCorruptionError(path, offset, f"Malformed meta block: {exc}") from exc

    return SSTableMetadata(
        entry_count=entry_count,
        distinct_key_count=distinct_key_count,
        data_block_count=data_block_count,
        block_size=block_size,
        restart_interval=restart_interval,
        min_seq=min_seq,
        max_seq=max_seq,
        min_key=min_key,
        max_key=max_key,
        meta_handle=meta_handle,
        filter_handle=filter_handle,
        index_handle=index_handle,
        bloom_bits_per_key=bits_per_key if bits_per_key > 0 else None,
        bloom_bits=bloom_bits,
        bloom_hashes=bloom_hashes,
        bloom_bytes=bloom_bytes,
    )


def _pack_footer(
    meta_handle: BlockHandle,
    filter_handle: BlockHandle,
    index_handle: BlockHandle,
) -> bytes:
    prefix = _FOOTER_PREFIX_STRUCT.pack(
        meta_handle.offset,
        meta_handle.size,
        filter_handle.offset,
        filter_handle.size,
        index_handle.offset,
        index_handle.size,
        SSTABLE_FORMAT_VERSION,
    )
    crc = zlib.crc32(SSTABLE_MAGIC, zlib.crc32(prefix)) & 0xFFFFFFFF
    return prefix + _U32_STRUCT.pack(crc) + SSTABLE_MAGIC


def _unpack_footer(
    footer_bytes: bytes,
    path: Path,
    footer_offset: int,
) -> tuple[BlockHandle, BlockHandle, BlockHandle]:
    (
        meta_off,
        meta_size,
        filter_off,
        filter_size,
        index_off,
        index_size,
        version,
        expected_crc,
        magic,
    ) = SSTABLE_FOOTER_STRUCT.unpack(footer_bytes)

    if magic != SSTABLE_MAGIC:
        raise SSTableCorruptionError(path, footer_offset, f"Invalid SSTable magic {magic!r}")

    actual_crc = zlib.crc32(magic, zlib.crc32(footer_bytes[: _FOOTER_PREFIX_STRUCT.size]))
    actual_crc &= 0xFFFFFFFF
    if actual_crc != expected_crc:
        raise SSTableChecksumError(
            path,
            footer_offset,
            f"Footer CRC32 mismatch (expected {expected_crc:#010x}, got {actual_crc:#010x})",
        )

    if version != SSTABLE_FORMAT_VERSION:
        raise SSTableCorruptionError(
            path, footer_offset, f"Unsupported SSTable format version {version}"
        )

    meta_handle = BlockHandle(meta_off, meta_size)
    filter_handle = BlockHandle(filter_off, filter_size)
    index_handle = BlockHandle(index_off, index_size)

    for label, handle, allow_zero in (
        ("meta", meta_handle, False),
        ("filter", filter_handle, True),
        ("index", index_handle, False),
    ):
        if allow_zero and handle.size == 0:
            if handle.offset != 0:
                raise SSTableCorruptionError(
                    path,
                    footer_offset,
                    f"{label} block handle with size=0 must have offset=0",
                )
            continue
        if handle.end_offset > footer_offset:
            raise SSTableCorruptionError(
                path,
                footer_offset,
                f"{label} block handle extends past footer ({handle.end_offset} > {footer_offset})",
            )

    return meta_handle, filter_handle, index_handle


class SSTableWriter:
    """Streaming writer producing immutable prefix-compressed SSTable files.

    Entries must be added in strictly ascending :class:`InternalKey` order.
    Writes are staged to a temporary sibling file and atomically renamed into
    place on :meth:`finish`.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        block_size: int = DEFAULT_BLOCK_SIZE,
        restart_interval: int = DEFAULT_RESTART_INTERVAL,
        bits_per_key: int | None = DEFAULT_BITS_PER_KEY,
    ) -> None:
        self._path = Path(path)
        self._block_size = _validate_positive_int(block_size, "block_size")
        self._restart_interval = _validate_positive_int(restart_interval, "restart_interval")
        self._bits_per_key = _normalize_bits_per_key(bits_per_key)

        self._path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            dir=self._path.parent,
            prefix=f".{self._path.name}.",
            suffix=".tmp",
        )
        self._tmp_path = Path(tmp_name)
        self._fh: BinaryIO = os.fdopen(fd, "wb")
        self._offset = 0
        self._finalized = False
        self._metadata: SSTableMetadata | None = None

        self._data_block = _BlockBuilder(self._restart_interval)
        self._index_block = _BlockBuilder(self._restart_interval)
        self._data_block_count = 0
        self._entry_count = 0
        self._distinct_keys: list[bytes] = []
        self._distinct_key_count = 0
        self._last_user_key: bytes | None = None
        self._last_key: InternalKey | None = None
        self._min_key: bytes | None = None
        self._max_key: bytes | None = None
        self._min_seq: int | None = None
        self._max_seq: int | None = None

    @property
    def path(self) -> Path:
        """Destination path for the finished SSTable."""
        return self._path

    @property
    def entry_count(self) -> int:
        """Number of entries added so far."""
        return self._entry_count

    @property
    def estimated_file_size(self) -> int:
        """Approximate byte size of the SSTable if finalized now."""
        return self._offset + self._data_block.estimated_size() + FOOTER_SIZE

    @property
    def is_finalized(self) -> bool:
        """Return ``True`` after :meth:`finish` or :meth:`abort`."""
        return self._finalized

    def __enter__(self) -> SSTableWriter:
        if self._finalized:
            raise ValueError("SSTableWriter is already finalized")
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        if exc_type is not None:
            self.abort()
        elif not self._finalized:
            self.finish()

    def _ensure_active(self) -> None:
        if self._finalized:
            raise ValueError("SSTableWriter is already finalized")

    def _write_block(self, payload: bytes) -> BlockHandle:
        offset = self._offset
        framed = _pack_block(payload)
        self._fh.write(framed)
        self._offset += len(framed)
        return BlockHandle(offset=offset, size=len(payload))

    def _flush_data_block(self) -> None:
        if self._data_block.is_empty:
            return
        last_key = self._data_block.last_key
        assert last_key is not None
        payload = self._data_block.finish()
        handle = self._write_block(payload)
        self._index_block.add(last_key, _encode_block_handle(handle))
        self._data_block.reset()
        self._data_block_count += 1

    def add(self, entry: MemTableEntry) -> None:
        """Append ``entry`` to the SSTable in strictly ascending ``InternalKey`` order."""
        self._ensure_active()
        if not isinstance(entry, MemTableEntry):
            raise TypeError(
                f"entry must be a MemTableEntry instance, got {type(entry).__name__}"
            )
        if self._last_key is not None and entry.key <= self._last_key:
            raise ValueError(
                f"SSTable entries must be strictly ordered; "
                f"got {entry.key!r} after {self._last_key!r}"
            )

        if (
            not self._data_block.is_empty
            and self._data_block.estimated_size()
            + self._data_block.estimated_entry_size(entry.key, entry.value)
            > self._block_size
        ):
            self._flush_data_block()

        self._data_block.add(entry.key, entry.value)
        self._last_key = entry.key
        self._entry_count += 1

        if self._min_key is None:
            self._min_key = entry.user_key
        self._max_key = entry.user_key
        self._min_seq = entry.seq if self._min_seq is None else min(self._min_seq, entry.seq)
        self._max_seq = entry.seq if self._max_seq is None else max(self._max_seq, entry.seq)

        if self._last_user_key != entry.user_key:
            self._last_user_key = entry.user_key
            self._distinct_key_count += 1
            if self._bits_per_key > 0:
                self._distinct_keys.append(entry.user_key)

    def finish(self) -> SSTableMetadata:
        """Flush remaining blocks, write filter/index/footer, fsync, and atomically commit."""
        self._ensure_active()
        try:
            self._flush_data_block()

            bloom: BloomFilter | None = None
            if self._bits_per_key > 0:
                bloom = BloomFilter.from_keys(
                    self._distinct_keys, bits_per_key=self._bits_per_key
                )
                filter_handle = self._write_block(bloom.to_bytes())
            else:
                filter_handle = BlockHandle(offset=0, size=0)

            meta_payload = _encode_meta_block(
                entry_count=self._entry_count,
                distinct_key_count=self._distinct_key_count,
                data_block_count=self._data_block_count,
                block_size=self._block_size,
                restart_interval=self._restart_interval,
                bits_per_key=self._bits_per_key,
                min_seq=self._min_seq,
                max_seq=self._max_seq,
                min_key=self._min_key,
                max_key=self._max_key,
            )
            meta_handle = self._write_block(meta_payload)
            index_handle = self._write_block(self._index_block.finish())

            footer = _pack_footer(meta_handle, filter_handle, index_handle)
            self._fh.write(footer)
            self._fh.flush()
            os.fsync(self._fh.fileno())
            self._fh.close()
            os.replace(self._tmp_path, self._path)
        except BaseException:
            self.abort()
            raise

        self._finalized = True
        self._metadata = SSTableMetadata(
            entry_count=self._entry_count,
            distinct_key_count=self._distinct_key_count,
            data_block_count=self._data_block_count,
            block_size=self._block_size,
            restart_interval=self._restart_interval,
            min_seq=self._min_seq,
            max_seq=self._max_seq,
            min_key=self._min_key,
            max_key=self._max_key,
            meta_handle=meta_handle,
            filter_handle=filter_handle,
            index_handle=index_handle,
            bloom_bits_per_key=self._bits_per_key if self._bits_per_key > 0 else None,
            bloom_bits=bloom.num_bits if bloom is not None else 0,
            bloom_hashes=bloom.num_hashes if bloom is not None else 0,
            bloom_bytes=bloom.num_bytes if bloom is not None else 0,
        )
        return self._metadata

    def abort(self) -> None:
        """Discard uncommitted writes and remove the temporary file."""
        if self._finalized:
            return
        self._finalized = True
        try:
            if not self._fh.closed:
                self._fh.close()
        finally:
            self._tmp_path.unlink(missing_ok=True)

    @classmethod
    def build(
        cls,
        path: str | Path,
        entries: Iterable[MemTableEntry],
        *,
        block_size: int = DEFAULT_BLOCK_SIZE,
        restart_interval: int = DEFAULT_RESTART_INTERVAL,
        bits_per_key: int | None = DEFAULT_BITS_PER_KEY,
    ) -> SSTableMetadata:
        """Write all sorted ``entries`` into a new SSTable at ``path``."""
        with cls(
            path,
            block_size=block_size,
            restart_interval=restart_interval,
            bits_per_key=bits_per_key,
        ) as writer:
            for entry in entries:
                writer.add(entry)
            return writer.finish()


class SSTableReader:
    """Memory-mapped reader for immutable prefix-compressed SSTable files."""

    def __init__(self, path: str | Path, *, verify_all_blocks: bool = False) -> None:
        self._path = Path(path)
        self._fh: BinaryIO | None = None
        self._mm: mmap.mmap | None = None
        self._closed = False
        self._file_size = 0
        self._bloom: BloomFilter | None = None
        self._index: tuple[tuple[InternalKey, BlockHandle], ...] = ()
        self._index_keys: tuple[InternalKey, ...] = ()

        try:
            fh = self._path.open("rb")
            self._fh = fh
            file_size = os.fstat(fh.fileno()).st_size
            self._file_size = file_size
            if file_size < FOOTER_SIZE:
                raise SSTableCorruptionError(
                    self._path,
                    0,
                    f"File too small for SSTable footer ({file_size} < {FOOTER_SIZE} bytes)",
                )

            mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
            self._mm = mm

            footer_offset = file_size - FOOTER_SIZE
            meta_handle, filter_handle, index_handle = _unpack_footer(
                mm[footer_offset:file_size], self._path, footer_offset
            )

            if filter_handle.size > 0:
                filter_payload = _read_verified_block(
                    mm, file_size, filter_handle, self._path, "filter block"
                )
                try:
                    self._bloom = BloomFilter.from_bytes(filter_payload)
                except ValueError as exc:
                    raise SSTableCorruptionError(
                        self._path, filter_handle.offset, f"Malformed filter block: {exc}"
                    ) from exc

            meta_payload = _read_verified_block(
                mm, file_size, meta_handle, self._path, "meta block"
            )
            self._metadata = _decode_meta_block(
                meta_payload,
                self._path,
                meta_handle.offset,
                meta_handle=meta_handle,
                filter_handle=filter_handle,
                index_handle=index_handle,
                bloom_bits=self._bloom.num_bits if self._bloom is not None else 0,
                bloom_hashes=self._bloom.num_hashes if self._bloom is not None else 0,
                bloom_bytes=self._bloom.num_bytes if self._bloom is not None else 0,
            )

            index_payload = _read_verified_block(
                mm, file_size, index_handle, self._path, "index block"
            )
            self._index, self._index_keys = self._decode_index(
                index_payload, index_handle.offset
            )
            if len(self._index) != self._metadata.data_block_count:
                raise SSTableCorruptionError(
                    self._path,
                    index_handle.offset,
                    f"Index count {len(self._index)} != metadata data_block_count "
                    f"{self._metadata.data_block_count}",
                )

            if verify_all_blocks:
                self.verify_checksums()
        except BaseException:
            self.close()
            raise

    @classmethod
    def open(cls, path: str | Path, *, verify_all_blocks: bool = False) -> SSTableReader:
        """Open an existing SSTable file at ``path`` for memory-mapped reads."""
        return cls(path, verify_all_blocks=verify_all_blocks)

    def _decode_index(
        self,
        index_payload: bytes,
        index_offset: int,
    ) -> tuple[tuple[tuple[InternalKey, BlockHandle], ...], tuple[InternalKey, ...]]:
        view = _BlockView(index_payload, self._path, index_offset)
        entries: list[tuple[InternalKey, BlockHandle]] = []
        keys: list[InternalKey] = []
        for sep_key, encoded_handle in view.iter_from():
            try:
                handle = _decode_block_handle(encoded_handle)
            except ValueError as exc:
                raise SSTableCorruptionError(
                    self._path, index_offset, f"Malformed index BlockHandle: {exc}"
                ) from exc
            if handle.end_offset > self._file_size - FOOTER_SIZE:
                raise SSTableCorruptionError(
                    self._path,
                    index_offset,
                    f"Data block handle ({handle.offset}+{handle.size}) out of bounds",
                )
            entries.append((sep_key, handle))
            keys.append(sep_key)
        return tuple(entries), tuple(keys)

    @property
    def path(self) -> Path:
        """Filesystem path of the SSTable."""
        return self._path

    @property
    def file_size(self) -> int:
        """Total byte size of the SSTable file."""
        return self._file_size

    @property
    def metadata(self) -> SSTableMetadata:
        """Decoded SSTable metadata and block handles."""
        return self._metadata

    @property
    def is_closed(self) -> bool:
        """Return ``True`` after :meth:`close` has been called."""
        return self._closed

    @property
    def has_bloom_filter(self) -> bool:
        """Return ``True`` if this SSTable contains a Bloom filter block."""
        return self._bloom is not None

    @property
    def bloom_filter(self) -> BloomFilter | None:
        """In-memory :class:`BloomFilter` decoded from the filter block, if present."""
        return self._bloom

    def index_entries(self) -> tuple[tuple[InternalKey, BlockHandle], ...]:
        """Return the sparse index ``(separator_key, BlockHandle)`` entries."""
        return self._index

    def __len__(self) -> int:
        return self._metadata.entry_count

    def __contains__(self, user_key: object) -> bool:
        if not isinstance(user_key, bytes):
            return False
        return self.get(user_key) is not None

    def __enter__(self) -> SSTableReader:
        self._ensure_open()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def _ensure_open(self) -> mmap.mmap:
        if self._closed or self._mm is None:
            raise ValueError("SSTableReader is closed")
        return self._mm

    def _read_data_block(self, handle: BlockHandle) -> _BlockView:
        mm = self._ensure_open()
        payload = _read_verified_block(
            mm, self._file_size, handle, self._path, "data block"
        )
        return _BlockView(payload, self._path, handle.offset)

    def may_contain(self, user_key: bytes) -> bool:
        """Return ``False`` if ``user_key`` is definitely absent per bounds/Bloom filter."""
        self._ensure_open()
        key_bytes = validate_bytes(user_key, "user_key")
        if self._metadata.entry_count == 0:
            return False
        assert self._metadata.min_key is not None and self._metadata.max_key is not None
        if key_bytes < self._metadata.min_key or key_bytes > self._metadata.max_key:
            return False
        if self._bloom is not None:
            return self._bloom.might_contain(key_bytes)
        return True

    def get_entry(
        self,
        user_key: bytes,
        read_seq: int | None = None,
        *,
        use_bloom: bool = True,
    ) -> MemTableEntry | None:
        """Return the newest ``MemTableEntry`` (including tombstones) at ``seq <= read_seq``."""
        self._ensure_open()
        key_bytes = validate_bytes(user_key, "user_key")
        effective_seq = resolve_read_seq(read_seq)

        if self._metadata.entry_count == 0:
            return None
        assert self._metadata.min_key is not None and self._metadata.max_key is not None
        if key_bytes < self._metadata.min_key or key_bytes > self._metadata.max_key:
            return None
        if use_bloom and self._bloom is not None and not self._bloom.might_contain(key_bytes):
            return None

        target = InternalKey.lookup_bound(key_bytes, effective_seq)
        block_idx = bisect_left(self._index_keys, target)
        if block_idx >= len(self._index):
            return None

        block_view = self._read_data_block(self._index[block_idx][1])
        found = block_view.seek_first_ge(target)
        if found is None:
            return None
        found_key, found_val = found
        if found_key.user_key != key_bytes:
            return None
        try:
            return MemTableEntry(key=found_key, value=found_val)
        except ValueError as exc:
            raise SSTableCorruptionError(
                self._path,
                self._index[block_idx][1].offset,
                f"Invalid entry in data block: {exc}",
            ) from exc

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

    def iter_entries(
        self,
        start_key: bytes | None = None,
        end_key: bytes | None = None,
        *,
        inclusive_end: bool = False,
    ) -> Iterator[MemTableEntry]:
        """Yield raw internal entries in ``InternalKey`` order within ``[start_key, end_key)``."""
        self._ensure_open()
        start, end, empty_range = normalize_scan_bounds(start_key, end_key, inclusive_end)
        return self._iter_entries_from(
            start_bound=InternalKey.lookup_bound(start, MAX_SEQ) if start is not None else None,
            end_key=end,
            inclusive_end=inclusive_end,
            empty_range=empty_range,
        )

    def _iter_entries_from(
        self,
        *,
        start_bound: InternalKey | None,
        end_key: bytes | None,
        inclusive_end: bool,
        empty_range: bool,
    ) -> Iterator[MemTableEntry]:
        if empty_range or not self._index:
            return
        if (
            end_key is not None
            and self._metadata.min_key is not None
            and past_end_key(self._metadata.min_key, end_key, inclusive_end)
        ):
            return

        start_idx = bisect_left(self._index_keys, start_bound) if start_bound is not None else 0
        for block_idx in range(start_idx, len(self._index)):
            handle = self._index[block_idx][1]
            block_view = self._read_data_block(handle)
            block_target = start_bound if block_idx == start_idx else None
            for key, value in block_view.iter_from(block_target):
                if past_end_key(key.user_key, end_key, inclusive_end):
                    return
                try:
                    yield MemTableEntry(key=key, value=value)
                except ValueError as exc:
                    raise SSTableCorruptionError(
                        self._path, handle.offset, f"Invalid entry in data block: {exc}"
                    ) from exc

    def __iter__(self) -> Iterator[MemTableEntry]:
        return self.iter_entries()

    def scan(
        self,
        start_key: bytes | None = None,
        end_key: bytes | None = None,
        read_seq: int | None = None,
        *,
        inclusive_end: bool = False,
    ) -> Iterator[tuple[bytes, bytes]]:
        """Yield deduplicated live ``(user_key, value)`` pairs visible at ``read_seq``."""
        self._ensure_open()
        start, end, empty_range = normalize_scan_bounds(start_key, end_key, inclusive_end)
        effective_seq = resolve_read_seq(read_seq)
        start_bound = (
            InternalKey.lookup_bound(start, effective_seq) if start is not None else None
        )

        def _iterate() -> Iterator[tuple[bytes, bytes]]:
            last_resolved_key: bytes | None = None
            for entry in self._iter_entries_from(
                start_bound=start_bound,
                end_key=end,
                inclusive_end=inclusive_end,
                empty_range=empty_range,
            ):
                if entry.user_key != last_resolved_key and entry.seq <= effective_seq:
                    last_resolved_key = entry.user_key
                    if not entry.is_tombstone:
                        yield (entry.user_key, entry.value)

        return _iterate()

    def verify_checksums(self) -> int:
        """Verify CRC32 checksums of footer, meta, filter, index, and every data block."""
        mm = self._ensure_open()
        footer_offset = self._file_size - FOOTER_SIZE
        meta_handle, filter_handle, index_handle = _unpack_footer(
            mm[footer_offset : self._file_size], self._path, footer_offset
        )

        blocks_verified = 0
        for _, handle in self._index:
            _read_verified_block(mm, self._file_size, handle, self._path, "data block")
            blocks_verified += 1

        if filter_handle.size > 0:
            _read_verified_block(
                mm, self._file_size, filter_handle, self._path, "filter block"
            )
            blocks_verified += 1

        _read_verified_block(mm, self._file_size, meta_handle, self._path, "meta block")
        blocks_verified += 1

        _read_verified_block(mm, self._file_size, index_handle, self._path, "index block")
        blocks_verified += 1
        return blocks_verified

    def close(self) -> None:
        """Close the memory-mapped view and underlying file handle."""
        if self._closed:
            return
        self._closed = True
        try:
            if self._mm is not None:
                self._mm.close()
                self._mm = None
        finally:
            if self._fh is not None:
                self._fh.close()
                self._fh = None
