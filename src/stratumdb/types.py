"""Core MVCC types, internal key ordering, and validation helpers."""

from __future__ import annotations

import os
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path

MAX_SEQ: int = (1 << 64) - 1


def validate_bytes(value: object, field_name: str) -> bytes:
    """Validate that ``value`` is a ``bytes`` object."""
    if not isinstance(value, bytes):
        raise TypeError(f"{field_name} must be bytes, got {type(value).__name__}")
    return value


def validate_optional_bytes(value: object, field_name: str) -> bytes | None:
    """Validate that ``value`` is ``None`` or a ``bytes`` object."""
    if value is None:
        return None
    return validate_bytes(value, field_name)


def validate_seq(seq: object, field_name: str = "seq") -> int:
    """Validate that ``seq`` is an unsigned 64-bit integer."""
    if isinstance(seq, bool) or not isinstance(seq, int):
        raise TypeError(f"{field_name} must be an int, got {type(seq).__name__}")
    if seq < 0 or seq > MAX_SEQ:
        raise ValueError(f"{field_name} must be in [0, {MAX_SEQ}], got {seq}")
    return seq


def validate_positive_int(value: object, field_name: str) -> int:
    """Validate that ``value`` is a non-boolean integer ``>= 1``."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field_name} must be an int, got {type(value).__name__}")
    if value < 1:
        raise ValueError(f"{field_name} must be >= 1, got {value}")
    return value


def validate_non_negative_int(value: object, field_name: str) -> int:
    """Validate that ``value`` is a non-boolean integer ``>= 0``."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field_name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{field_name} must be >= 0, got {value}")
    return value


def fsync_dir(directory: Path) -> None:
    """Best-effort ``os.fsync`` on a directory file descriptor for rename durability."""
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


def resolve_read_seq(read_seq: int | None) -> int:
    """Resolve optional snapshot ``read_seq``, defaulting ``None`` to ``MAX_SEQ``."""
    if read_seq is None:
        return MAX_SEQ
    return validate_seq(read_seq, "read_seq")


def normalize_scan_bounds(
    start_key: object,
    end_key: object,
    inclusive_end: bool,
) -> tuple[bytes | None, bytes | None, bool]:
    """Validate scan bounds and return ``(start, end, is_empty_range)``."""
    start = validate_optional_bytes(start_key, "start_key")
    end = validate_optional_bytes(end_key, "end_key")
    empty_range = (
        start is not None
        and end is not None
        and (start > end or (not inclusive_end and start == end))
    )
    return start, end, empty_range


def past_end_key(user_key: bytes, end_key: bytes | None, inclusive_end: bool) -> bool:
    """Return ``True`` once ``user_key`` advances past the configured scan upper bound."""
    if end_key is None:
        return False
    return user_key > end_key if inclusive_end else user_key >= end_key


class OpType(IntEnum):
    """Mutation operation type stored in an MVCC internal key."""

    DELETE = 0
    PUT = 1


@dataclass(frozen=True, slots=True, order=False)
class InternalKey:
    """Composite MVCC key ordered by ``(user_key, -seq, op_type)``.

    Newer sequence numbers sort before older ones for the same ``user_key``,
    allowing a single forward seek to locate the newest visible version at or
    below a snapshot ``read_seq``.
    """

    user_key: bytes
    seq: int
    op_type: OpType = OpType.PUT

    def __post_init__(self) -> None:
        validate_bytes(self.user_key, "user_key")
        validate_seq(self.seq, "seq")
        if not isinstance(self.op_type, OpType):
            raise TypeError(
                f"op_type must be an OpType instance, got {type(self.op_type).__name__}"
            )

    @property
    def is_tombstone(self) -> bool:
        """Return ``True`` when this key represents a deletion tombstone."""
        return self.op_type is OpType.DELETE

    @property
    def sort_key(self) -> tuple[bytes, int, OpType]:
        """Return the canonical comparison tuple ``(user_key, -seq, op_type)``."""
        return (self.user_key, -self.seq, self.op_type)

    @classmethod
    def lookup_bound(cls, user_key: bytes, read_seq: int = MAX_SEQ) -> InternalKey:
        """Return the smallest internal key matching ``user_key`` at ``seq <= read_seq``."""
        return cls(user_key=user_key, seq=read_seq, op_type=OpType.DELETE)

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, InternalKey):
            return NotImplemented
        return self.sort_key < other.sort_key

    def __le__(self, other: object) -> bool:
        if not isinstance(other, InternalKey):
            return NotImplemented
        return self.sort_key <= other.sort_key

    def __gt__(self, other: object) -> bool:
        if not isinstance(other, InternalKey):
            return NotImplemented
        return self.sort_key > other.sort_key

    def __ge__(self, other: object) -> bool:
        if not isinstance(other, InternalKey):
            return NotImplemented
        return self.sort_key >= other.sort_key


@dataclass(frozen=True, slots=True)
class MemTableEntry:
    """Immutable value or tombstone record stored inside a MemTable."""

    key: InternalKey
    value: bytes = b""

    def __post_init__(self) -> None:
        if not isinstance(self.key, InternalKey):
            raise TypeError(
                f"key must be an InternalKey instance, got {type(self.key).__name__}"
            )
        validate_bytes(self.value, "value")
        if self.key.is_tombstone and self.value:
            raise ValueError("Tombstone entries must have an empty value b''")

    @property
    def user_key(self) -> bytes:
        """Return the logical user key."""
        return self.key.user_key

    @property
    def seq(self) -> int:
        """Return the MVCC sequence number."""
        return self.key.seq

    @property
    def op_type(self) -> OpType:
        """Return the record operation type."""
        return self.key.op_type

    @property
    def is_tombstone(self) -> bool:
        """Return ``True`` if this entry deletes ``user_key``."""
        return self.key.is_tombstone

    @property
    def encoded_size(self) -> int:
        """Return logical byte footprint of the key, seq/op tag, and value."""
        return len(self.key.user_key) + len(self.value) + 9
