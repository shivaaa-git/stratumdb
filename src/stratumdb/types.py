"""Core MVCC types, internal key ordering, and validation helpers."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

MAX_SEQ: int = (1 << 64) - 1


def validate_bytes(value: object, field_name: str) -> bytes:
    """Validate that ``value`` is a ``bytes`` object."""
    if not isinstance(value, bytes):
        raise TypeError(f"{field_name} must be bytes, got {type(value).__name__}")
    return value


def validate_seq(seq: object, field_name: str = "seq") -> int:
    """Validate that ``seq`` is an unsigned 64-bit integer."""
    if isinstance(seq, bool) or not isinstance(seq, int):
        raise TypeError(f"{field_name} must be an int, got {type(seq).__name__}")
    if seq < 0 or seq > MAX_SEQ:
        raise ValueError(f"{field_name} must be in [0, {MAX_SEQ}], got {seq}")
    return seq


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
