"""Kirsch-Mitzenmacher double-hashed Bloom filter calibrated to bits-per-key."""

from __future__ import annotations

import hashlib
import math
import struct
from collections.abc import Iterable

from stratumdb.types import validate_bytes

DEFAULT_BITS_PER_KEY: int = 10
MIN_FILTER_BITS: int = 64
MAX_NUM_HASHES: int = 30
MAX_FILTER_BITS: int = 0xFFFFFFFF

BLOOM_MAGIC: bytes = b"SBLM"
_HASH_PAIR_STRUCT = struct.Struct("<QQ")
_BLOOM_HEADER_STRUCT = struct.Struct("<4sBHII")
BLOOM_HEADER_SIZE: int = _BLOOM_HEADER_STRUCT.size


def _validate_int_range(value: object, field_name: str, *, min_value: int, max_value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field_name} must be an int, got {type(value).__name__}")
    if value < min_value or value > max_value:
        raise ValueError(f"{field_name} must be in [{min_value}, {max_value}], got {value}")
    return value


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n in (2, 3):
        return True
    if n % 2 == 0 or n % 3 == 0:
        return False
    divisor = 5
    while divisor * divisor <= n:
        if n % divisor == 0 or n % (divisor + 2) == 0:
            return False
        divisor += 6
    return True


def _next_prime(min_value: int) -> int:
    candidate = max(2, min_value)
    if candidate == 2:
        return 2
    if candidate % 2 == 0:
        candidate += 1
    while not _is_prime(candidate):
        candidate += 2
    return candidate


def _optimal_num_hashes(bits_per_key: int) -> int:
    return max(1, min(MAX_NUM_HASHES, round(bits_per_key * math.log(2.0))))


def _probe_params(key: bytes, num_bits: int) -> tuple[int, int]:
    digest = hashlib.blake2b(key, digest_size=16).digest()
    h1, h2 = _HASH_PAIR_STRUCT.unpack(digest)
    base = h1 % num_bits
    step = (h2 % (num_bits - 1)) + 1
    return base, step


class BloomFilter:
    """Space-efficient probabilistic set using Kirsch-Mitzenmacher double hashing.

    Derives ``k`` independent-behaving probe indices from two 64-bit hashes via
    ``g_i(x) = (h1(x) + i * step(x)) mod m`` where ``m`` is prime (guaranteed
    coprime to every non-zero ``step`` in ``[1, m - 1]``).
    """

    def __init__(
        self,
        expected_keys: int,
        bits_per_key: int = DEFAULT_BITS_PER_KEY,
    ) -> None:
        capacity = _validate_int_range(
            expected_keys, "expected_keys", min_value=0, max_value=MAX_FILTER_BITS
        )
        bpk = _validate_int_range(bits_per_key, "bits_per_key", min_value=1, max_value=0xFFFF)

        self._expected_keys = capacity
        self._bits_per_key = bpk
        self._items_added = 0

        if capacity == 0:
            self._num_bits = 0
            self._num_hashes = 0
            self._bitset = bytearray()
            return

        target_bits = max(MIN_FILTER_BITS, capacity * bpk)
        num_bits = _next_prime(target_bits)
        if num_bits > MAX_FILTER_BITS:
            raise ValueError(f"Filter size {num_bits} bits exceeds uint32 limit {MAX_FILTER_BITS}")

        self._num_bits = num_bits
        self._num_hashes = _optimal_num_hashes(bpk)
        self._bitset = bytearray((num_bits + 7) // 8)

    @classmethod
    def from_keys(
        cls,
        keys: Iterable[bytes],
        bits_per_key: int = DEFAULT_BITS_PER_KEY,
    ) -> BloomFilter:
        """Build a Bloom filter calibrated to the unique ``keys`` in ``keys``."""
        unique_keys = list(dict.fromkeys(validate_bytes(k, "key") for k in keys))
        bf = cls(expected_keys=len(unique_keys), bits_per_key=bits_per_key)
        for key in unique_keys:
            bf.add(key)
        return bf

    @classmethod
    def from_fpr(
        cls,
        expected_keys: int,
        false_positive_rate: float = 0.01,
    ) -> BloomFilter:
        """Build an empty Bloom filter calibrated to a target ``false_positive_rate``."""
        if isinstance(false_positive_rate, bool) or not isinstance(
            false_positive_rate, (int, float)
        ):
            raise TypeError(
                f"false_positive_rate must be a float, got {type(false_positive_rate).__name__}"
            )
        fpr = float(false_positive_rate)
        if not math.isfinite(fpr) or fpr <= 0.0 or fpr >= 1.0:
            raise ValueError(
                f"false_positive_rate must be strictly between 0 and 1, got {false_positive_rate}"
            )
        bits_per_key = max(1, math.ceil(-math.log(fpr) / (math.log(2.0) ** 2)))
        return cls(expected_keys=expected_keys, bits_per_key=bits_per_key)

    @classmethod
    def from_bytes(cls, data: bytes) -> BloomFilter:
        """Deserialize a Bloom filter produced by :meth:`to_bytes`."""
        raw = validate_bytes(data, "data")
        if len(raw) < BLOOM_HEADER_SIZE:
            raise ValueError(
                f"Truncated BloomFilter header ({len(raw)} < {BLOOM_HEADER_SIZE} bytes)"
            )

        magic, num_hashes, bits_per_key, num_bits, items_added = _BLOOM_HEADER_STRUCT.unpack_from(
            raw, 0
        )
        if magic != BLOOM_MAGIC:
            raise ValueError(f"Invalid BloomFilter magic {magic!r}")
        if bits_per_key < 1:
            raise ValueError(f"Invalid BloomFilter bits_per_key {bits_per_key}")

        expected_bytes = (num_bits + 7) // 8
        actual_bytes = len(raw) - BLOOM_HEADER_SIZE
        if actual_bytes != expected_bytes:
            raise ValueError(
                f"BloomFilter payload size mismatch (expected {expected_bytes}, got {actual_bytes})"
            )

        if num_bits == 0:
            if num_hashes != 0 or items_added != 0:
                raise ValueError("Empty BloomFilter must have num_hashes=0 and items_added=0")
        elif num_hashes < 1 or num_hashes > MAX_NUM_HASHES:
            raise ValueError(f"Invalid BloomFilter num_hashes {num_hashes}")

        bf = cls.__new__(cls)
        bf._expected_keys = items_added
        bf._bits_per_key = bits_per_key
        bf._items_added = items_added
        bf._num_bits = num_bits
        bf._num_hashes = num_hashes
        bf._bitset = bytearray(raw[BLOOM_HEADER_SIZE:])
        return bf

    @property
    def expected_keys(self) -> int:
        """Key capacity used to calibrate the bit array."""
        return self._expected_keys

    @property
    def bits_per_key(self) -> int:
        """Configured bits-per-key sizing factor."""
        return self._bits_per_key

    @property
    def num_bits(self) -> int:
        """Total bit count ``m`` of the underlying bitset."""
        return self._num_bits

    @property
    def num_hashes(self) -> int:
        """Number of Kirsch-Mitzenmacher probe positions ``k`` per key."""
        return self._num_hashes

    @property
    def num_bytes(self) -> int:
        """Byte length of the bitset array."""
        return len(self._bitset)

    @property
    def items_added(self) -> int:
        """Number of :meth:`add` invocations recorded."""
        return self._items_added

    @property
    def is_empty(self) -> bool:
        """Return ``True`` when the filter has zero capacity or no added keys."""
        return self._num_bits == 0 or self._items_added == 0

    def add(self, key: bytes) -> None:
        """Insert ``key`` into the Bloom filter."""
        key_bytes = validate_bytes(key, "key")
        if self._num_bits == 0:
            raise ValueError("Cannot add keys to a zero-capacity BloomFilter")

        m = self._num_bits
        pos, step = _probe_params(key_bytes, m)
        bitset = self._bitset
        for _ in range(self._num_hashes):
            bitset[pos >> 3] |= 1 << (pos & 7)
            pos += step
            if pos >= m:
                pos -= m
        self._items_added += 1

    def might_contain(self, key: bytes) -> bool:
        """Return ``False`` if ``key`` is definitely absent, ``True`` if possibly present."""
        key_bytes = validate_bytes(key, "key")
        if self._num_bits == 0:
            return False

        m = self._num_bits
        pos, step = _probe_params(key_bytes, m)
        bitset = self._bitset
        for _ in range(self._num_hashes):
            if not (bitset[pos >> 3] & (1 << (pos & 7))):
                return False
            pos += step
            if pos >= m:
                pos -= m
        return True

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, bytes):
            return False
        return self.might_contain(key)

    def popcount(self) -> int:
        """Return the number of set bits in the filter."""
        if not self._bitset:
            return 0
        return int.from_bytes(self._bitset, "little").bit_count()

    def theoretical_fpr(self, num_keys: int | None = None) -> float:
        """Return expected false-positive probability ``(1 - exp(-k*n/m))^k``."""
        if self._num_bits == 0 or self._num_hashes == 0:
            return 0.0
        n = self._items_added if num_keys is None else _validate_int_range(
            num_keys, "num_keys", min_value=0, max_value=MAX_FILTER_BITS
        )
        if n == 0:
            return 0.0
        return (1.0 - math.exp(-self._num_hashes * n / self._num_bits)) ** self._num_hashes

    def to_bytes(self) -> bytes:
        """Serialize header and bitset into a self-describing binary payload."""
        header = _BLOOM_HEADER_STRUCT.pack(
            BLOOM_MAGIC,
            self._num_hashes,
            self._bits_per_key,
            self._num_bits,
            self._items_added,
        )
        return header + bytes(self._bitset)
