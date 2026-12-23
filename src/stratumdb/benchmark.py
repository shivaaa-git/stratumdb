"""Reproducible YCSB-style workload & Bloom filter benchmark engine for StratumDB."""

from __future__ import annotations

import argparse
import itertools
import math
import random
import tempfile
import time
from bisect import bisect_left
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, cast

from stratumdb.bloom import DEFAULT_BITS_PER_KEY
from stratumdb.compactor import DEFAULT_L0_COMPACTION_TRIGGER
from stratumdb.engine import DBEngine
from stratumdb.sstable import DEFAULT_BLOCK_SIZE, DEFAULT_RESTART_INTERVAL
from stratumdb.types import validate_non_negative_int, validate_positive_int
from stratumdb.wal import FsyncMode

Distribution = Literal["zipfian", "uniform"]
WorkloadName = Literal["all", "ycsb-a", "ycsb-b", "ycsb-c"]

DEFAULT_BENCH_KEYS: int = 10_000
DEFAULT_BENCH_VALUE_SIZE: int = 128
DEFAULT_BENCH_MEMTABLE_BYTES: int = 64 * 1024
DEFAULT_BENCH_L1_MAX_BYTES: int = 512 * 1024
DEFAULT_BENCH_TARGET_FILE_BYTES: int = 256 * 1024
DEFAULT_BENCH_SEED: int = 42

_WORKLOAD_READ_RATIOS: dict[str, float] = {
    "ycsb-a": 0.50,
    "ycsb-b": 0.95,
    "ycsb-c": 1.00,
}


@dataclass(frozen=True, slots=True)
class BenchmarkConfig:
    """Configuration for a reproducible YCSB & Bloom comparison benchmark."""

    keys: int = DEFAULT_BENCH_KEYS
    reads: int | None = None
    value_size: int = DEFAULT_BENCH_VALUE_SIZE
    memtable_size_bytes: int = DEFAULT_BENCH_MEMTABLE_BYTES
    l0_compaction_trigger: int = DEFAULT_L0_COMPACTION_TRIGGER
    l1_max_bytes: int = DEFAULT_BENCH_L1_MAX_BYTES
    target_file_size_bytes: int = DEFAULT_BENCH_TARGET_FILE_BYTES
    block_size: int = DEFAULT_BLOCK_SIZE
    restart_interval: int = DEFAULT_RESTART_INTERVAL
    bits_per_key: int = DEFAULT_BITS_PER_KEY
    fsync_mode: FsyncMode | str = FsyncMode.BATCH
    workload: WorkloadName = "all"
    distribution: Distribution = "zipfian"
    seed: int = DEFAULT_BENCH_SEED

    def __post_init__(self) -> None:
        validate_positive_int(self.keys, "keys")
        if self.reads is not None:
            validate_positive_int(self.reads, "reads")
        validate_positive_int(self.value_size, "value_size")
        validate_positive_int(self.memtable_size_bytes, "memtable_size_bytes")
        validate_positive_int(self.l0_compaction_trigger, "l0_compaction_trigger")
        validate_positive_int(self.l1_max_bytes, "l1_max_bytes")
        validate_positive_int(self.target_file_size_bytes, "target_file_size_bytes")
        validate_positive_int(self.block_size, "block_size")
        validate_positive_int(self.restart_interval, "restart_interval")
        validate_non_negative_int(self.bits_per_key, "bits_per_key")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError(f"seed must be an int, got {type(self.seed).__name__}")
        mode = (
            self.fsync_mode
            if isinstance(self.fsync_mode, FsyncMode)
            else FsyncMode(self.fsync_mode)
        )
        object.__setattr__(self, "fsync_mode", mode)
        if self.workload not in ("all", "ycsb-a", "ycsb-b", "ycsb-c"):
            raise ValueError(
                f"workload must be one of ('all', 'ycsb-a', 'ycsb-b', 'ycsb-c'), "
                f"got {self.workload!r}"
            )
        if self.distribution not in ("zipfian", "uniform"):
            raise ValueError(
                f"distribution must be 'zipfian' or 'uniform', got {self.distribution!r}"
            )

    @property
    def effective_reads(self) -> int:
        """Number of operations per read/workload phase."""
        return self.keys if self.reads is None else self.reads


@dataclass(frozen=True, slots=True)
class LatencyMetrics:
    """Throughput and microsecond percentile latency metrics for one phase."""

    count: int
    total_seconds: float
    ops_per_sec: float
    mean_us: float
    p50_us: float
    p95_us: float
    p99_us: float
    max_us: float


@dataclass(frozen=True, slots=True)
class BloomComparisonMetrics:
    """Point-read latency and throughput comparison with Bloom filters ON vs OFF."""

    read_count: int
    bloom_on: LatencyMetrics
    bloom_off: LatencyMetrics
    p95_speedup: float
    p99_speedup: float
    throughput_speedup: float


@dataclass(frozen=True, slots=True)
class WorkloadMetrics:
    """Throughput and latency results for a single YCSB workload."""

    name: str
    ops: int
    read_ops: int
    write_ops: int
    total_seconds: float
    ops_per_sec: float
    read_latency: LatencyMetrics | None
    write_latency: LatencyMetrics | None


@dataclass(frozen=True, slots=True)
class WriteAmplificationMetrics:
    """Physical vs logical bytes written and LSM level layout summary."""

    logical_bytes_written: int
    wal_bytes_written: int
    flush_bytes_written: int
    compaction_bytes_written: int
    manifest_bytes_written: int
    total_physical_bytes_written: int
    write_amplification: float
    sstable_write_amplification: float
    total_sstables: int
    total_sstable_bytes: int
    level_counts: dict[int, int]
    level_bytes: dict[int, int]


@dataclass(frozen=True, slots=True)
class BenchmarkReport:
    """Complete YCSB benchmark report including Bloom comparison and write amplification."""

    config: BenchmarkConfig
    load: LatencyMetrics
    load_throughput_mb_s: float
    workloads: tuple[WorkloadMetrics, ...]
    bloom_positive: BloomComparisonMetrics
    bloom_negative: BloomComparisonMetrics
    amplification: WriteAmplificationMetrics

    def to_dict(self) -> dict[str, Any]:
        """Serialize report into a JSON-friendly dictionary."""
        raw = asdict(self)
        raw["config"]["fsync_mode"] = str(self.config.fsync_mode)
        return raw


def _percentile(sorted_ns: list[int], pct: float) -> float:
    if not sorted_ns:
        return 0.0
    if len(sorted_ns) == 1:
        return sorted_ns[0] / 1_000.0
    pos = (len(sorted_ns) - 1) * (pct / 100.0)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return sorted_ns[lo] / 1_000.0
    frac = pos - lo
    interp_ns = sorted_ns[lo] * (1.0 - frac) + sorted_ns[hi] * frac
    return interp_ns / 1_000.0


def _summarize_latencies(samples_ns: list[int], total_seconds: float) -> LatencyMetrics:
    count = len(samples_ns)
    if count == 0:
        return LatencyMetrics(
            count=0,
            total_seconds=total_seconds,
            ops_per_sec=0.0,
            mean_us=0.0,
            p50_us=0.0,
            p95_us=0.0,
            p99_us=0.0,
            max_us=0.0,
        )
    ordered = sorted(samples_ns)
    ops_per_sec = count / total_seconds if total_seconds > 0.0 else 0.0
    mean_us = (sum(ordered) / count) / 1_000.0
    return LatencyMetrics(
        count=count,
        total_seconds=total_seconds,
        ops_per_sec=ops_per_sec,
        mean_us=mean_us,
        p50_us=_percentile(ordered, 50.0),
        p95_us=_percentile(ordered, 95.0),
        p99_us=_percentile(ordered, 99.0),
        max_us=ordered[-1] / 1_000.0,
    )


class _KeySampler:
    """Deterministic uniform or scrambled-Zipfian index sampler."""

    def __init__(self, n: int, distribution: Distribution, rng: random.Random) -> None:
        self._n = n
        self._distribution = distribution
        self._rng = rng
        self._cdf: list[float] | None = None
        self._perm: list[int] | None = None

        if distribution == "zipfian" and n > 1:
            perm = list(range(n))
            rng.shuffle(perm)
            self._perm = perm

            theta = 0.99
            weights = [1.0 / ((rank + 1) ** theta) for rank in range(n)]
            total = sum(weights)
            self._cdf = list(itertools.accumulate(w / total for w in weights))
            self._cdf[-1] = 1.0

    def next_index(self) -> int:
        if self._n == 1:
            return 0
        if self._distribution == "uniform" or self._cdf is None or self._perm is None:
            return self._rng.randrange(self._n)
        rank = bisect_left(self._cdf, self._rng.random())
        if rank >= self._n:
            rank = self._n - 1
        return self._perm[rank]


def _present_key(idx: int) -> bytes:
    return f"user:{idx * 2:08d}".encode("ascii")


def _absent_key(idx: int) -> bytes:
    return f"user:{idx * 2 + 1:08d}".encode("ascii")


def _make_value(rng: random.Random, value_size: int) -> bytes:
    return rng.randbytes(value_size)


def _run_point_read_probe(
    db: DBEngine,
    query_keys: list[bytes],
    *,
    use_bloom: bool,
    warmup_count: int,
) -> LatencyMetrics:
    for key in query_keys[:warmup_count]:
        db.get(key, use_bloom=use_bloom)

    samples_ns: list[int] = []
    append_sample = samples_ns.append
    perf_ns = time.perf_counter_ns
    t0 = perf_ns()
    for key in query_keys:
        op_start = perf_ns()
        db.get(key, use_bloom=use_bloom)
        append_sample(perf_ns() - op_start)
    elapsed_s = (perf_ns() - t0) / 1_000_000_000.0
    return _summarize_latencies(samples_ns, elapsed_s)


def _compare_bloom_reads(
    db: DBEngine,
    query_keys: list[bytes],
) -> BloomComparisonMetrics:
    warmup_count = min(len(query_keys), max(16, len(query_keys) // 10))
    bloom_off = _run_point_read_probe(
        db, query_keys, use_bloom=False, warmup_count=warmup_count
    )
    bloom_on = _run_point_read_probe(
        db, query_keys, use_bloom=True, warmup_count=warmup_count
    )
    p95_speedup = bloom_off.p95_us / bloom_on.p95_us if bloom_on.p95_us > 0.0 else 0.0
    p99_speedup = bloom_off.p99_us / bloom_on.p99_us if bloom_on.p99_us > 0.0 else 0.0
    tp_speedup = (
        bloom_on.ops_per_sec / bloom_off.ops_per_sec
        if bloom_off.ops_per_sec > 0.0
        else 0.0
    )
    return BloomComparisonMetrics(
        read_count=len(query_keys),
        bloom_on=bloom_on,
        bloom_off=bloom_off,
        p95_speedup=p95_speedup,
        p99_speedup=p99_speedup,
        throughput_speedup=tp_speedup,
    )


def _run_ycsb_workload(
    db: DBEngine,
    name: str,
    *,
    read_ratio: float,
    ops: int,
    present_keys: list[bytes],
    sampler: _KeySampler,
    rng: random.Random,
    value_size: int,
) -> WorkloadMetrics:
    op_plan: list[tuple[bool, bytes, bytes]] = []
    for _ in range(ops):
        is_read = rng.random() < read_ratio
        key = present_keys[sampler.next_index()]
        val = b"" if is_read else _make_value(rng, value_size)
        op_plan.append((is_read, key, val))

    read_latencies: list[int] = []
    write_latencies: list[int] = []
    perf_ns = time.perf_counter_ns
    t0 = perf_ns()
    for is_read, key, val in op_plan:
        op_start = perf_ns()
        if is_read:
            db.get(key, use_bloom=True)
            read_latencies.append(perf_ns() - op_start)
        else:
            db.put(key, val)
            write_latencies.append(perf_ns() - op_start)
    elapsed_s = (perf_ns() - t0) / 1_000_000_000.0

    read_ops = len(read_latencies)
    write_ops = len(write_latencies)
    return WorkloadMetrics(
        name=name,
        ops=ops,
        read_ops=read_ops,
        write_ops=write_ops,
        total_seconds=elapsed_s,
        ops_per_sec=ops / elapsed_s if elapsed_s > 0.0 else 0.0,
        read_latency=_summarize_latencies(read_latencies, elapsed_s) if read_ops else None,
        write_latency=_summarize_latencies(write_latencies, elapsed_s) if write_ops else None,
    )


def _execute_benchmark(config: BenchmarkConfig, target_dir: Path) -> BenchmarkReport:
    if target_dir.exists() and any(target_dir.iterdir()):
        raise ValueError(
            f"Benchmark directory {target_dir} must be empty or non-existent"
        )

    rng = random.Random(config.seed)
    present_keys = [_present_key(i) for i in range(config.keys)]
    load_values = [_make_value(rng, config.value_size) for _ in range(config.keys)]

    with DBEngine(
        target_dir,
        memtable_size_bytes=config.memtable_size_bytes,
        fsync_mode=config.fsync_mode,
        block_size=config.block_size,
        restart_interval=config.restart_interval,
        bits_per_key=config.bits_per_key,
        auto_flush=True,
        auto_compact=True,
        l0_compaction_trigger=config.l0_compaction_trigger,
        l1_max_bytes=config.l1_max_bytes,
        target_file_size_bytes=config.target_file_size_bytes,
    ) as db:
        # Phase 1: Initial load + flush so data sits in SSTables.
        load_latencies: list[int] = []
        perf_ns = time.perf_counter_ns
        t_load_start = perf_ns()
        for key, val in zip(present_keys, load_values, strict=True):
            op_start = perf_ns()
            db.put(key, val)
            load_latencies.append(perf_ns() - op_start)
        db.flush()
        load_elapsed_s = (perf_ns() - t_load_start) / 1_000_000_000.0
        load_metrics = _summarize_latencies(load_latencies, load_elapsed_s)
        load_bytes = sum(len(k) + len(v) for k, v in zip(present_keys, load_values, strict=True))
        load_mb_s = (
            (load_bytes / (1024.0 * 1024.0)) / load_elapsed_s
            if load_elapsed_s > 0.0
            else 0.0
        )

        # Phase 2: YCSB mixed / read-heavy workloads.
        sampler = _KeySampler(config.keys, config.distribution, rng)
        workload_names = (
            ("ycsb-a", "ycsb-b", "ycsb-c")
            if config.workload == "all"
            else (config.workload,)
        )
        workload_results: list[WorkloadMetrics] = []
        for wname in workload_names:
            w_res = _run_ycsb_workload(
                db,
                wname,
                read_ratio=_WORKLOAD_READ_RATIOS[wname],
                ops=config.effective_reads,
                present_keys=present_keys,
                sampler=sampler,
                rng=rng,
                value_size=config.value_size,
            )
            workload_results.append(w_res)
            if w_res.write_ops > 0:
                db.flush()

        # Phase 3: Bloom-ON vs Bloom-OFF point-read comparisons over disk SSTables.
        read_count = config.effective_reads
        pos_queries = [present_keys[sampler.next_index()] for _ in range(read_count)]
        neg_queries = [_absent_key(sampler.next_index()) for _ in range(read_count)]
        bloom_positive = _compare_bloom_reads(db, pos_queries)
        bloom_negative = _compare_bloom_reads(db, neg_queries)

        engine_stats = db.stats()
        amplification = WriteAmplificationMetrics(
            logical_bytes_written=engine_stats.logical_bytes_written,
            wal_bytes_written=engine_stats.wal_bytes_written,
            flush_bytes_written=engine_stats.flush_bytes_written,
            compaction_bytes_written=engine_stats.compaction_bytes_written,
            manifest_bytes_written=engine_stats.manifest_bytes_written,
            total_physical_bytes_written=engine_stats.total_physical_bytes_written,
            write_amplification=engine_stats.write_amplification,
            sstable_write_amplification=engine_stats.sstable_write_amplification,
            total_sstables=engine_stats.total_sstables,
            total_sstable_bytes=engine_stats.total_sstable_bytes,
            level_counts=dict(engine_stats.level_counts),
            level_bytes=dict(engine_stats.level_bytes),
        )

    return BenchmarkReport(
        config=config,
        load=load_metrics,
        load_throughput_mb_s=load_mb_s,
        workloads=tuple(workload_results),
        bloom_positive=bloom_positive,
        bloom_negative=bloom_negative,
        amplification=amplification,
    )


def run_ycsb_benchmark(
    config: BenchmarkConfig | None = None,
    *,
    db_dir: str | Path | None = None,
) -> BenchmarkReport:
    """Execute the YCSB benchmark suite and return structured performance metrics."""
    cfg = config if config is not None else BenchmarkConfig()
    if db_dir is not None:
        return _execute_benchmark(cfg, Path(db_dir))
    with tempfile.TemporaryDirectory(prefix="stratumdb-ycsb-") as tmp_dir:
        return _execute_benchmark(cfg, Path(tmp_dir))


def format_benchmark_report(report: BenchmarkReport) -> str:
    """Format a :class:`BenchmarkReport` as a concise multi-section terminal report."""
    cfg = report.config
    amp = report.amplification
    lines = [
        "StratumDB YCSB Benchmark Report",
        "=" * 72,
        (
            f"Config: keys={cfg.keys}, reads={cfg.effective_reads}, "
            f"value_size={cfg.value_size}B, memtable={cfg.memtable_size_bytes}B, "
            f"bits_per_key={cfg.bits_per_key}, fsync={FsyncMode(cfg.fsync_mode).value}, "
            f"dist={cfg.distribution}, seed={cfg.seed}"
        ),
        "",
        "Load Phase (PUT + Flush):",
        (
            f"  throughput={report.load.ops_per_sec:,.0f} ops/s "
            f"({report.load_throughput_mb_s:.2f} MB/s) | "
            f"p50={report.load.p50_us:.1f} us | "
            f"p95={report.load.p95_us:.1f} us | "
            f"p99={report.load.p99_us:.1f} us"
        ),
        "",
        "YCSB Workloads:",
    ]
    for w in report.workloads:
        read_part = (
            f"read p95={w.read_latency.p95_us:.1f} us / p99={w.read_latency.p99_us:.1f} us"
            if w.read_latency is not None
            else "read=n/a"
        )
        write_part = (
            f"write p95={w.write_latency.p95_us:.1f} us / p99={w.write_latency.p99_us:.1f} us"
            if w.write_latency is not None
            else "write=n/a"
        )
        lines.append(
            f"  {w.name.upper():<7} ({w.read_ops}R/{w.write_ops}W): "
            f"{w.ops_per_sec:,.0f} ops/s | {read_part} | {write_part}"
        )

    lines.extend(["", "Point-Read Bloom Filter Comparison:"])
    for label, cmp_m in (
        ("Positive (Existing Keys)", report.bloom_positive),
        ("Negative (In-Range Misses)", report.bloom_negative),
    ):
        lines.append(f"  {label} ({cmp_m.read_count} lookups):")
        lines.append(
            f"    Bloom ON : {cmp_m.bloom_on.ops_per_sec:>10,.0f} ops/s | "
            f"p50={cmp_m.bloom_on.p50_us:>7.1f} us | "
            f"p95={cmp_m.bloom_on.p95_us:>7.1f} us | "
            f"p99={cmp_m.bloom_on.p99_us:>7.1f} us"
        )
        lines.append(
            f"    Bloom OFF: {cmp_m.bloom_off.ops_per_sec:>10,.0f} ops/s | "
            f"p50={cmp_m.bloom_off.p50_us:>7.1f} us | "
            f"p95={cmp_m.bloom_off.p95_us:>7.1f} us | "
            f"p99={cmp_m.bloom_off.p99_us:>7.1f} us"
        )
        lines.append(
            f"    Speedup  : throughput={cmp_m.throughput_speedup:.2f}x | "
            f"p95={cmp_m.p95_speedup:.2f}x | p99={cmp_m.p99_speedup:.2f}x"
        )

    level_summary = ", ".join(
        f"L{lvl}={cnt} ({amp.level_bytes[lvl]:,} B)"
        for lvl, cnt in sorted(amp.level_counts.items())
    )
    lines.extend(
        [
            "",
            "Write Amplification & Storage Layout:",
            f"  Logical bytes written       : {amp.logical_bytes_written:,} B",
            f"  WAL bytes written           : {amp.wal_bytes_written:,} B",
            f"  SSTable flush bytes         : {amp.flush_bytes_written:,} B",
            f"  SSTable compaction bytes    : {amp.compaction_bytes_written:,} B",
            f"  MANIFEST bytes written      : {amp.manifest_bytes_written:,} B",
            f"  Total physical bytes written: {amp.total_physical_bytes_written:,} B",
            f"  Write Amplification (Total) : {amp.write_amplification:.3f}x",
            f"  Write Amplification (SST)   : {amp.sstable_write_amplification:.3f}x",
            (
                f"  Live SSTables               : {amp.total_sstables} files "
                f"({amp.total_sstable_bytes:,} B) [{level_summary or 'empty'}]"
            ),
        ]
    )
    return "\n".join(lines)


def add_benchmark_arguments(parser: argparse.ArgumentParser) -> None:
    """Attach standard YCSB benchmark flags to ``parser``."""
    parser.add_argument(
        "--keys",
        type=int,
        default=DEFAULT_BENCH_KEYS,
        help=f"Number of initial keys to load (default: {DEFAULT_BENCH_KEYS})",
    )
    parser.add_argument(
        "--reads",
        type=int,
        default=None,
        help="Operations per workload and Bloom probe phase (default: --keys)",
    )
    parser.add_argument(
        "--value-size",
        type=int,
        default=DEFAULT_BENCH_VALUE_SIZE,
        help=f"Value payload size in bytes (default: {DEFAULT_BENCH_VALUE_SIZE})",
    )
    parser.add_argument(
        "--memtable-size",
        type=int,
        default=DEFAULT_BENCH_MEMTABLE_BYTES,
        help=f"MemTable flush threshold in bytes (default: {DEFAULT_BENCH_MEMTABLE_BYTES})",
    )
    parser.add_argument(
        "--l0-trigger",
        type=int,
        default=DEFAULT_L0_COMPACTION_TRIGGER,
        help=f"L0 file count compaction trigger (default: {DEFAULT_L0_COMPACTION_TRIGGER})",
    )
    parser.add_argument(
        "--l1-max-bytes",
        type=int,
        default=DEFAULT_BENCH_L1_MAX_BYTES,
        help=f"L1 compaction byte threshold (default: {DEFAULT_BENCH_L1_MAX_BYTES})",
    )
    parser.add_argument(
        "--target-file-size",
        type=int,
        default=DEFAULT_BENCH_TARGET_FILE_BYTES,
        help=f"Target compacted SSTable bytes (default: {DEFAULT_BENCH_TARGET_FILE_BYTES})",
    )
    parser.add_argument(
        "--bits-per-key",
        type=int,
        default=DEFAULT_BITS_PER_KEY,
        help=f"Bloom filter bits per key (default: {DEFAULT_BITS_PER_KEY})",
    )
    parser.add_argument(
        "--fsync",
        choices=[m.value for m in FsyncMode],
        default=FsyncMode.BATCH.value,
        help=f"WAL fsync policy (default: {FsyncMode.BATCH.value})",
    )
    parser.add_argument(
        "--workload",
        choices=["all", "ycsb-a", "ycsb-b", "ycsb-c"],
        default="all",
        help="YCSB workload preset to execute (default: all)",
    )
    parser.add_argument(
        "--distribution",
        choices=["zipfian", "uniform"],
        default="zipfian",
        help="Key access distribution (default: zipfian)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_BENCH_SEED,
        help=f"PRNG seed for reproducible benchmarks (default: {DEFAULT_BENCH_SEED})",
    )
    parser.add_argument(
        "--db-dir",
        type=Path,
        default=None,
        help="Optional directory for benchmark DB files (uses temporary directory if omitted)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON metrics instead of formatted text",
    )


def benchmark_config_from_args(args: argparse.Namespace) -> BenchmarkConfig:
    """Build a validated :class:`BenchmarkConfig` from parsed CLI arguments."""
    return BenchmarkConfig(
        keys=args.keys,
        reads=args.reads,
        value_size=args.value_size,
        memtable_size_bytes=args.memtable_size,
        l0_compaction_trigger=args.l0_trigger,
        l1_max_bytes=args.l1_max_bytes,
        target_file_size_bytes=args.target_file_size,
        bits_per_key=args.bits_per_key,
        fsync_mode=FsyncMode(args.fsync),
        workload=cast(WorkloadName, args.workload),
        distribution=cast(Distribution, args.distribution),
        seed=args.seed,
    )
