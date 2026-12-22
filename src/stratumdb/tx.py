"""MVCC Snapshot Isolation transactions, conflict detection, and watermark tracking."""

from __future__ import annotations

import threading
import weakref
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from contextlib import suppress
from enum import StrEnum
from typing import Protocol, Self, cast

from stratumdb.types import (
    MemTableEntry,
    OpType,
    normalize_scan_bounds,
    past_end_key,
    validate_bytes,
)


class TransactionError(Exception):
    """Base exception raised for MVCC transaction lifecycle or conflict failures."""


class TransactionConflictError(TransactionError):
    """Raised on commit when another transaction committed an overlapping key."""

    def __init__(
        self,
        conflicting_keys: Iterable[bytes],
        *,
        tx_id: int | None = None,
        read_seq: int | None = None,
        conflict_seq: int | None = None,
    ) -> None:
        keys = tuple(sorted(set(conflicting_keys)))
        self.conflicting_keys = keys
        self.tx_id = tx_id
        self.read_seq = read_seq
        self.conflict_seq = conflict_seq
        preview = ", ".join(repr(k) for k in keys[:5])
        if len(keys) > 5:
            preview += f", ... (+{len(keys) - 5} more)"
        suffix = (
            f" for tx {tx_id} at read_seq={read_seq}"
            if tx_id is not None and read_seq is not None
            else ""
        )
        super().__init__(f"Write-write conflict on key(s) [{preview}]{suffix}")


class TransactionStateError(TransactionError, ValueError):
    """Raised when operating on an inactive or read-only transaction."""


class TransactionState(StrEnum):
    """Lifecycle states of an MVCC :class:`Transaction`."""

    ACTIVE = "active"
    COMMITTED = "committed"
    ABORTED = "aborted"


class ScanIterator(Protocol):
    """Structural protocol satisfied by :class:`stratumdb.engine.DBIterator`."""

    @property
    def is_closed(self) -> bool: ...

    def close(self) -> None: ...

    def __enter__(self) -> Self: ...

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None: ...

    def __iter__(self) -> Iterator[tuple[bytes, bytes]]: ...

    def __next__(self) -> tuple[bytes, bytes]: ...


class MVCCBackend(Protocol):
    """Minimal storage engine contract required by :class:`TransactionManager`."""

    @property
    def is_closed(self) -> bool: ...

    @property
    def last_seq(self) -> int: ...

    def get(
        self,
        user_key: bytes,
        read_seq: int | None = None,
        *,
        use_bloom: bool = True,
    ) -> bytes | None: ...

    def get_entry(
        self,
        user_key: bytes,
        read_seq: int | None = None,
        *,
        use_bloom: bool = True,
    ) -> MemTableEntry | None: ...

    def scan(
        self,
        start_key: bytes | None = None,
        end_key: bytes | None = None,
        read_seq: int | None = None,
        *,
        inclusive_end: bool = False,
    ) -> ScanIterator: ...

    def write_batch(self, batch: Iterable[tuple[bytes, bytes | None]]) -> int: ...


def _release_watermark_weak(
    manager_ref: weakref.ref[TransactionManager],
    token: int,
    tx_id: int | None,
) -> None:
    manager = manager_ref()
    if manager is not None:
        manager._release_watermark(token, tx_id=tx_id)


def _close_scan_iter(it: ScanIterator | None) -> None:
    if it is not None:
        with suppress(Exception):
            it.close()


class _TransactionScanIterator:
    """Lazy sorted merge of a DB snapshot scan with a transaction's write buffer."""

    def __init__(
        self,
        *,
        local_ops: list[tuple[bytes, OpType, bytes]],
        db_it: ScanIterator | None,
        read_seq: int,
        is_engine_closed: Callable[[], bool],
    ) -> None:
        self._local_ops = local_ops
        self._local_idx = 0
        self._db_it = db_it
        self._read_seq = read_seq
        self._is_engine_closed = is_engine_closed
        self._pending_db: tuple[bytes, bytes] | None = None
        self._db_exhausted = db_it is None
        self._closed = False

    @property
    def read_seq(self) -> int:
        """Snapshot sequence watermark observed by this scan."""
        return self._read_seq

    @property
    def is_closed(self) -> bool:
        """Return ``True`` after :meth:`close` has been called."""
        return self._closed

    def __enter__(self) -> _TransactionScanIterator:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def __iter__(self) -> _TransactionScanIterator:
        return self

    def _fill_db(self) -> None:
        if self._db_exhausted or self._pending_db is not None:
            return
        assert self._db_it is not None
        try:
            self._pending_db = next(self._db_it)
        except StopIteration:
            self._db_exhausted = True
            _close_scan_iter(self._db_it)
            self._db_it = None

    def __next__(self) -> tuple[bytes, bytes]:
        if self._closed:
            raise StopIteration
        if self._is_engine_closed():
            raise ValueError("DBEngine is closed")

        while True:
            self._fill_db()
            has_local = self._local_idx < len(self._local_ops)
            db_item = self._pending_db

            if not has_local and db_item is None:
                self.close()
                raise StopIteration

            if not has_local:
                assert db_item is not None
                self._pending_db = None
                return db_item

            lk, lop, lval = self._local_ops[self._local_idx]
            if db_item is None or lk < db_item[0]:
                self._local_idx += 1
                if lop is OpType.PUT:
                    return (lk, lval)
                continue

            if db_item[0] < lk:
                self._pending_db = None
                return db_item

            # Equal keys: local write shadows the snapshot entry.
            self._local_idx += 1
            self._pending_db = None
            if lop is OpType.PUT:
                return (lk, lval)

    def close(self) -> None:
        """Release the underlying DB scan iterator."""
        if self._closed:
            return
        self._closed = True
        self._pending_db = None
        self._db_exhausted = True
        self._local_ops.clear()
        _close_scan_iter(self._db_it)
        self._db_it = None


class Snapshot:
    """Immutable MVCC read-only point-in-time snapshot pinned against compaction GC."""

    def __init__(
        self,
        manager: TransactionManager,
        engine: MVCCBackend,
        *,
        read_seq: int,
        watermark_token: int,
    ) -> None:
        self._manager = manager
        self._engine = engine
        self._read_seq = read_seq
        self._watermark_token = watermark_token
        self._lock = threading.Lock()
        self._closed = False
        self._finalizer = weakref.finalize(
            self,
            _release_watermark_weak,
            weakref.ref(manager),
            watermark_token,
            None,
        )

    @property
    def read_seq(self) -> int:
        """Sequence number pinned by this snapshot."""
        return self._read_seq

    @property
    def is_closed(self) -> bool:
        """Return ``True`` after :meth:`release` or :meth:`close` has been called."""
        with self._lock:
            return self._closed

    @property
    def is_active(self) -> bool:
        """Return ``True`` while this snapshot remains open and pinned."""
        return not self.is_closed

    def _ensure_active(self) -> None:
        with self._lock:
            if self._closed:
                raise ValueError("Snapshot is closed")
        if self._engine.is_closed:
            raise ValueError("DBEngine is closed")

    def get(self, user_key: bytes, *, use_bloom: bool = True) -> bytes | None:
        """Return the value visible at this snapshot's ``read_seq``, or ``None``."""
        key_bytes = validate_bytes(user_key, "user_key")
        self._ensure_active()
        return self._engine.get(key_bytes, read_seq=self._read_seq, use_bloom=use_bloom)

    def get_entry(self, user_key: bytes, *, use_bloom: bool = True) -> MemTableEntry | None:
        """Return the newest visible ``MemTableEntry`` at ``read_seq``, or ``None``."""
        key_bytes = validate_bytes(user_key, "user_key")
        self._ensure_active()
        return self._engine.get_entry(
            key_bytes, read_seq=self._read_seq, use_bloom=use_bloom
        )

    def scan(
        self,
        start_key: bytes | None = None,
        end_key: bytes | None = None,
        *,
        inclusive_end: bool = False,
    ) -> ScanIterator:
        """Return a repeatable range iterator pinned at this snapshot's ``read_seq``."""
        self._ensure_active()
        return self._engine.scan(
            start_key=start_key,
            end_key=end_key,
            read_seq=self._read_seq,
            inclusive_end=inclusive_end,
        )

    def __contains__(self, user_key: object) -> bool:
        if not isinstance(user_key, bytes):
            return False
        return self.get(user_key) is not None

    def release(self) -> None:
        """Release the snapshot watermark pin (idempotent)."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._finalizer.detach()
        self._manager._release_watermark(self._watermark_token, tx_id=None)

    def close(self) -> None:
        """Alias for :meth:`release`."""
        self.release()

    def __enter__(self) -> Snapshot:
        self._ensure_active()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.release()


class Transaction:
    """Optimistic MVCC Snapshot Isolation transaction with buffered writes."""

    def __init__(
        self,
        manager: TransactionManager,
        engine: MVCCBackend,
        *,
        tx_id: int,
        read_seq: int,
        watermark_token: int,
        read_only: bool = False,
    ) -> None:
        self._manager = manager
        self._engine = engine
        self._tx_id = tx_id
        self._read_seq = read_seq
        self._watermark_token = watermark_token
        self._read_only = read_only
        self._state = TransactionState.ACTIVE
        self._commit_seq: int | None = None
        self._writes: dict[bytes, tuple[OpType, bytes]] = {}
        self._op_lock = threading.RLock()
        self._finalizer = weakref.finalize(
            self,
            _release_watermark_weak,
            weakref.ref(manager),
            watermark_token,
            tx_id,
        )

    @property
    def tx_id(self) -> int:
        """Unique monotonic identifier of this transaction."""
        return self._tx_id

    @property
    def read_seq(self) -> int:
        """Snapshot sequence number captured when this transaction began."""
        return self._read_seq

    @property
    def commit_seq(self) -> int | None:
        """Assigned commit sequence number, or ``None`` if not committed."""
        with self._op_lock:
            return self._commit_seq

    @property
    def read_only(self) -> bool:
        """Return ``True`` when this transaction disallows mutations."""
        return self._read_only

    @property
    def state(self) -> TransactionState:
        """Current lifecycle state (``ACTIVE``, ``COMMITTED``, or ``ABORTED``)."""
        with self._op_lock:
            return self._state

    @property
    def is_active(self) -> bool:
        """Return ``True`` while this transaction can read, write, or commit."""
        return self.state is TransactionState.ACTIVE

    @property
    def is_committed(self) -> bool:
        """Return ``True`` once this transaction has committed."""
        return self.state is TransactionState.COMMITTED

    @property
    def is_aborted(self) -> bool:
        """Return ``True`` once this transaction has been aborted or rolled back."""
        return self.state is TransactionState.ABORTED

    @property
    def write_keys(self) -> frozenset[bytes]:
        """Immutable view of keys staged in this transaction's write buffer."""
        with self._op_lock:
            return frozenset(self._writes)

    def _ensure_active_locked(self) -> None:
        if self._state is not TransactionState.ACTIVE:
            raise TransactionStateError(
                f"Transaction {self._tx_id} is {self._state.value}, not active"
            )

    def _ensure_writable_locked(self) -> None:
        self._ensure_active_locked()
        if self._read_only:
            raise TransactionStateError(
                f"Transaction {self._tx_id} is read-only and cannot modify keys"
            )

    def _finalize_state_locked(
        self,
        new_state: TransactionState,
        commit_seq: int | None = None,
    ) -> None:
        self._state = new_state
        if commit_seq is not None:
            self._commit_seq = commit_seq
        self._writes.clear()
        self._finalizer.detach()
        self._manager._release_watermark(
            self._watermark_token,
            tx_id=self._tx_id,
        )

    def get(self, user_key: bytes, *, use_bloom: bool = True) -> bytes | None:
        """Read ``user_key`` reflecting uncommitted local writes or the pinned snapshot."""
        key_bytes = validate_bytes(user_key, "user_key")
        with self._op_lock:
            self._ensure_active_locked()
            local = self._writes.get(key_bytes)
        if self._engine.is_closed:
            raise ValueError("DBEngine is closed")
        if local is not None:
            op, val = local
            return val if op is OpType.PUT else None
        return self._engine.get(key_bytes, read_seq=self._read_seq, use_bloom=use_bloom)

    def put(self, user_key: bytes, value: bytes) -> None:
        """Buffer a ``PUT`` mutation in this transaction's isolated write set."""
        key_bytes = validate_bytes(user_key, "user_key")
        val_bytes = validate_bytes(value, "value")
        with self._op_lock:
            self._ensure_writable_locked()
            if self._engine.is_closed:
                raise ValueError("DBEngine is closed")
            self._writes[key_bytes] = (OpType.PUT, val_bytes)

    def delete(self, user_key: bytes) -> None:
        """Buffer a ``DELETE`` tombstone in this transaction's isolated write set."""
        key_bytes = validate_bytes(user_key, "user_key")
        with self._op_lock:
            self._ensure_writable_locked()
            if self._engine.is_closed:
                raise ValueError("DBEngine is closed")
            self._writes[key_bytes] = (OpType.DELETE, b"")

    def scan(
        self,
        start_key: bytes | None = None,
        end_key: bytes | None = None,
        *,
        inclusive_end: bool = False,
    ) -> _TransactionScanIterator:
        """Scan ``[start_key, end_key)`` combining snapshot reads with buffered writes."""
        start, end, empty_range = normalize_scan_bounds(start_key, end_key, inclusive_end)
        with self._op_lock:
            self._ensure_active_locked()
            local_ops = (
                []
                if empty_range
                else sorted(
                    (
                        (k, op, val)
                        for k, (op, val) in self._writes.items()
                        if (start is None or k >= start)
                        and not past_end_key(k, end, inclusive_end)
                    ),
                    key=lambda item: item[0],
                )
            )
        if self._engine.is_closed:
            raise ValueError("DBEngine is closed")
        if empty_range:
            return _TransactionScanIterator(
                local_ops=[],
                db_it=None,
                read_seq=self._read_seq,
                is_engine_closed=lambda: self._engine.is_closed,
            )
        db_it = self._engine.scan(
            start_key=start,
            end_key=end,
            read_seq=self._read_seq,
            inclusive_end=inclusive_end,
        )
        return _TransactionScanIterator(
            local_ops=local_ops,
            db_it=db_it,
            read_seq=self._read_seq,
            is_engine_closed=lambda: self._engine.is_closed,
        )

    def commit(self) -> int:
        """Validate write-write conflicts and atomically commit buffered mutations."""
        return self._manager._commit_tx(self)

    def rollback(self) -> None:
        """Discard uncommitted mutations and release this transaction's snapshot watermark."""
        with self._op_lock:
            if self._state is TransactionState.COMMITTED:
                raise TransactionStateError(
                    f"Transaction {self._tx_id} is already committed and cannot be rolled back"
                )
            if self._state is TransactionState.ABORTED:
                return
            self._finalize_state_locked(TransactionState.ABORTED)

    def abort(self) -> None:
        """Alias for :meth:`rollback`."""
        self.rollback()

    def close(self) -> None:
        """Roll back the transaction if still active (idempotent cleanup)."""
        with self._op_lock:
            if self._state is TransactionState.ACTIVE:
                self._finalize_state_locked(TransactionState.ABORTED)

    def __enter__(self) -> Transaction:
        with self._op_lock:
            self._ensure_active_locked()
        if self._engine.is_closed:
            raise ValueError("DBEngine is closed")
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()


class TransactionManager:
    """Coordinates MVCC snapshots, conflict history, and GC watermark tracking."""

    def __init__(
        self,
        engine: MVCCBackend,
        *,
        lock: threading.RLock | None = None,
    ) -> None:
        self._engine = engine
        if lock is not None:
            self._commit_lock = lock
        else:
            engine_lock = getattr(engine, "_lock", None)
            self._commit_lock = (
                cast(threading.RLock, engine_lock)
                if engine_lock is not None
                else threading.RLock()
            )
        self._state_lock = threading.Lock()
        self._next_token = 1
        self._next_tx_id = 1
        self._active_watermarks: dict[int, int] = {}
        self._active_tx_ids: set[int] = set()
        self._active_tx_read_seqs: dict[int, int] = {}
        self._last_commit_seq: dict[bytes, int] = {}
        self._commit_queue: deque[tuple[int, bytes]] = deque()

        register_hook = getattr(engine, "_register_snapshot_source", None)
        if callable(register_hook):
            register_hook(self)

    @property
    def oldest_snapshot_seq(self) -> int | None:
        """Smallest ``read_seq`` among all active snapshots and transactions, if any."""
        with self._state_lock:
            if not self._active_watermarks:
                return None
            return min(self._active_watermarks.values())

    @property
    def active_snapshot_count(self) -> int:
        """Number of active snapshots and transactions currently pinning a watermark."""
        with self._state_lock:
            return len(self._active_watermarks)

    @property
    def active_tx_count(self) -> int:
        """Number of currently active transactions."""
        with self._state_lock:
            return len(self._active_tx_ids)

    def _prune_commit_history_locked(self) -> None:
        if not self._active_tx_read_seqs:
            self._last_commit_seq.clear()
            self._commit_queue.clear()
            return
        min_read_seq = min(self._active_tx_read_seqs.values())
        while self._commit_queue and self._commit_queue[0][0] <= min_read_seq:
            seq, key = self._commit_queue.popleft()
            if self._last_commit_seq.get(key) == seq:
                del self._last_commit_seq[key]

    def _register_watermark(
        self,
        read_seq: int,
        *,
        is_tx: bool,
        read_only: bool,
    ) -> tuple[int, int | None]:
        with self._state_lock:
            token = self._next_token
            self._next_token = token + 1
            self._active_watermarks[token] = read_seq
            tx_id: int | None = None
            if is_tx:
                tx_id = self._next_tx_id
                self._next_tx_id = tx_id + 1
                self._active_tx_ids.add(tx_id)
                if not read_only:
                    self._active_tx_read_seqs[tx_id] = read_seq
            return token, tx_id

    def _release_watermark(self, token: int, *, tx_id: int | None) -> None:
        with self._state_lock:
            self._active_watermarks.pop(token, None)
            if tx_id is not None:
                self._active_tx_ids.discard(tx_id)
                if self._active_tx_read_seqs.pop(tx_id, None) is not None:
                    self._prune_commit_history_locked()

    def record_commits(self, key_seqs: Iterable[tuple[bytes, int]]) -> None:
        """Record committed ``(user_key, seq)`` pairs for active-transaction conflict checks."""
        with self._state_lock:
            if not self._active_tx_read_seqs:
                return
            for key, seq in key_seqs:
                prev = self._last_commit_seq.get(key, -1)
                if seq > prev:
                    self._last_commit_seq[key] = seq
                    self._commit_queue.append((seq, key))

    def snapshot(self) -> Snapshot:
        """Capture and pin an immutable read-only MVCC :class:`Snapshot`."""
        with self._commit_lock:
            if self._engine.is_closed:
                raise ValueError("DBEngine is closed")
            read_seq = self._engine.last_seq
            token, _ = self._register_watermark(read_seq, is_tx=False, read_only=True)
            return Snapshot(
                self,
                self._engine,
                read_seq=read_seq,
                watermark_token=token,
            )

    def begin_tx(self, read_only: bool = False) -> Transaction:
        """Start an MVCC Snapshot Isolation :class:`Transaction` at current ``last_seq``."""
        if not isinstance(read_only, bool):
            raise TypeError(f"read_only must be a bool, got {type(read_only).__name__}")
        with self._commit_lock:
            if self._engine.is_closed:
                raise ValueError("DBEngine is closed")
            read_seq = self._engine.last_seq
            token, tx_id = self._register_watermark(
                read_seq,
                is_tx=True,
                read_only=read_only,
            )
            assert tx_id is not None
            return Transaction(
                self,
                self._engine,
                tx_id=tx_id,
                read_seq=read_seq,
                watermark_token=token,
                read_only=read_only,
            )

    def _find_conflicts(
        self,
        keys: Iterable[bytes],
        read_seq: int,
        current_seq: int,
    ) -> list[bytes]:
        if current_seq <= read_seq:
            return []

        conflicting: list[bytes] = []
        unchecked: list[bytes] = []
        with self._state_lock:
            for key in keys:
                if self._last_commit_seq.get(key, -1) > read_seq:
                    conflicting.append(key)
                else:
                    unchecked.append(key)

        for key in unchecked:
            entry = self._engine.get_entry(key, read_seq=current_seq, use_bloom=True)
            if entry is not None and entry.seq > read_seq:
                conflicting.append(key)
        return conflicting

    def _commit_tx(self, tx: Transaction) -> int:
        with self._commit_lock:
            if self._engine.is_closed:
                raise ValueError("DBEngine is closed")
            with tx._op_lock:
                tx._ensure_active_locked()
                if not tx._writes:
                    tx._finalize_state_locked(TransactionState.COMMITTED, tx.read_seq)
                    return tx.read_seq

                current_seq = self._engine.last_seq
                conflicts = self._find_conflicts(tx._writes, tx.read_seq, current_seq)
                if conflicts:
                    tx._finalize_state_locked(TransactionState.ABORTED)
                    raise TransactionConflictError(
                        conflicts,
                        tx_id=tx.tx_id,
                        read_seq=tx.read_seq,
                        conflict_seq=current_seq,
                    )

                batch = [
                    (key, val if op is OpType.PUT else None)
                    for key, (op, val) in tx._writes.items()
                ]
                try:
                    commit_seq = self._engine.write_batch(batch)
                except BaseException:
                    tx._finalize_state_locked(TransactionState.ABORTED)
                    raise

                # Record commits for custom backends that do not emit hooks via DBEngine.
                if not hasattr(self._engine, "_register_snapshot_source"):
                    self.record_commits(
                        (key, commit_seq) for key, _ in batch
                    )

                tx._finalize_state_locked(TransactionState.COMMITTED, commit_seq)
                return commit_seq
