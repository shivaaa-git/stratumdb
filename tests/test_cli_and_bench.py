"""Tests for EngineStats, CLI subcommands, and YCSB benchmark runner."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from stratumdb import DBEngine, EngineStats, FsyncMode
from stratumdb.benchmark import (
    BenchmarkConfig,
    BenchmarkReport,
    format_benchmark_report,
    run_ycsb_benchmark,
)
from stratumdb.cli import main as cli_main


def test_engine_io_stats_tracks_logical_wal_flush_and_compaction_bytes(
    tmp_path: Path,
) -> None:
    db = DBEngine(
        tmp_path / "stats-db",
        memtable_size_bytes=256,
        fsync_mode=FsyncMode.BATCH,
        manifest_fsync=False,
    )
    initial = db.stats()
    assert isinstance(initial, EngineStats)
    assert initial.logical_bytes_written == 0
    assert initial.wal_bytes_written == 0
    assert initial.flush_bytes_written == 0
    assert initial.compaction_bytes_written == 0
    assert initial.total_physical_bytes_written == initial.manifest_bytes_written
    assert initial.write_amplification == 0.0
    assert initial.sstable_write_amplification == 0.0

    for i in range(40):
        db.put(f"k:{i:04d}".encode(), f"v:{i:04d}-".encode() + b"x" * 32)
    db.delete(b"k:0000")
    db.flush()
    db.compact()

    after = db.stats()
    assert after.logical_bytes_written > 0
    assert after.wal_bytes_written > after.logical_bytes_written
    assert after.flush_bytes_written > 0
    assert after.compaction_bytes_written > 0
    assert after.manifest_bytes_written > 0
    assert after.total_physical_bytes_written == (
        after.wal_bytes_written
        + after.flush_bytes_written
        + after.compaction_bytes_written
        + after.manifest_bytes_written
    )
    assert after.write_amplification > 1.0
    assert after.sstable_write_amplification > 0.0
    assert after.total_sstables == db.sstable_count()
    assert after.total_sstable_bytes == db.level_bytes()
    db.close()


def test_ycsb_benchmark_produces_reproducible_metrics(tmp_path: Path) -> None:
    cfg = BenchmarkConfig(
        keys=250,
        reads=200,
        value_size=64,
        memtable_size_bytes=4096,
        l0_compaction_trigger=3,
        l1_max_bytes=16384,
        target_file_size_bytes=8192,
        fsync_mode=FsyncMode.NONE,
        workload="all",
        distribution="zipfian",
        seed=1234,
    )
    report1 = run_ycsb_benchmark(cfg, db_dir=tmp_path / "run1")
    report2 = run_ycsb_benchmark(cfg, db_dir=tmp_path / "run2")

    assert isinstance(report1, BenchmarkReport)
    assert report1.load.count == 250
    assert report1.load.ops_per_sec > 0.0
    assert report1.load.p95_us >= report1.load.p50_us
    assert report1.load.p99_us >= report1.load.p95_us

    assert [w.name for w in report1.workloads] == ["ycsb-a", "ycsb-b", "ycsb-c"]
    for w in report1.workloads:
        assert w.ops == 200
        assert w.ops_per_sec > 0.0

    # Bloom comparison captures real p95/p99 latency for both ON and OFF
    for cmp_metrics in (report1.bloom_positive, report1.bloom_negative):
        assert cmp_metrics.read_count == 200
        assert cmp_metrics.bloom_on.ops_per_sec > 0.0
        assert cmp_metrics.bloom_off.ops_per_sec > 0.0
        assert cmp_metrics.bloom_on.p99_us >= cmp_metrics.bloom_on.p95_us
        assert cmp_metrics.bloom_off.p99_us >= cmp_metrics.bloom_off.p95_us

    # Deterministic seed yields identical logical/WAL byte counts and tight reproducible WAF
    assert (
        report1.amplification.logical_bytes_written
        == report2.amplification.logical_bytes_written
    )
    assert (
        report1.amplification.wal_bytes_written
        == report2.amplification.wal_bytes_written
    )
    assert (
        abs(
            report1.amplification.write_amplification
            - report2.amplification.write_amplification
        )
        < 0.25
    )
    assert report1.amplification.logical_bytes_written > 0
    assert report1.amplification.total_physical_bytes_written > 0
    assert report1.amplification.write_amplification >= 1.0
    assert report1.amplification.total_sstables >= 1

    rendered = format_benchmark_report(report1)
    assert "Write Amplification" in rendered
    assert "Bloom ON" in rendered
    assert "Bloom OFF" in rendered
    assert "p95" in rendered
    assert "p99" in rendered

    payload = report1.to_dict()
    assert payload["amplification"]["write_amplification"] == (
        report1.amplification.write_amplification
    )


def test_cli_put_get_scan_compact_and_inspect_sstable(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    db_dir = tmp_path / "cli-db"

    # put (creates db, supports --flush and --json)
    assert cli_main(["put", str(db_dir), "alpha", "one", "--flush", "--json"]) == 0
    put_out = json.loads(capsys.readouterr().out)
    assert put_out["status"] == "ok"
    assert put_out["seq"] == 1
    assert put_out["flushed"] is True

    assert cli_main(["put", str(db_dir), "beta", "two", "--flush"]) == 0
    assert "seq=2" in capsys.readouterr().out

    # Overwrite alpha and add binary key/value via --hex
    assert cli_main(["put", str(db_dir), "alpha", "one-v2"]) == 0
    capsys.readouterr()
    assert cli_main(["put", str(db_dir), "00ff", "deadbeef", "--hex", "--flush"]) == 0
    capsys.readouterr()

    # get current and historical seq
    assert cli_main(["get", str(db_dir), "alpha"]) == 0
    assert capsys.readouterr().out.strip() == "one-v2"

    assert cli_main(["get", str(db_dir), "alpha", "--seq", "1", "--no-bloom"]) == 0
    assert capsys.readouterr().out.strip() == "one"

    assert cli_main(["get", str(db_dir), "00ff", "--hex", "--json"]) == 0
    hex_get = json.loads(capsys.readouterr().out)
    assert hex_get["found"] is True
    assert hex_get["value_hex"] == "deadbeef"

    # missing key exits 1
    assert cli_main(["get", str(db_dir), "nonexistent"]) == 1
    err = capsys.readouterr().err
    assert "not found" in err.lower()

    # scan with range & limit
    assert (
        cli_main(
            [
                "scan",
                str(db_dir),
                "--start",
                "alpha",
                "--end",
                "beta",
                "--inclusive-end",
                "--json",
            ]
        )
        == 0
    )
    scan_res = json.loads(capsys.readouterr().out)
    assert [(e["key"], e["value"]) for e in scan_res["entries"]] == [
        ("alpha", "one-v2"),
        ("beta", "two"),
    ]

    assert cli_main(["scan", str(db_dir), "--limit", "1"]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 1

    # inspect-sstable on flushed SSTables
    sst_files = sorted((db_dir / "sst").glob("*.sst"))
    assert len(sst_files) >= 2
    assert cli_main(["inspect-sstable", str(sst_files[0]), "--verify", "--entries", "--json"]) == 0
    inspected = json.loads(capsys.readouterr().out)
    assert inspected["verified_blocks"] >= 3
    assert inspected["metadata"]["entry_count"] >= 1
    assert len(inspected["entries"]) >= 1

    assert cli_main(["inspect-sstable", str(sst_files[0]), "--verify", "--entries"]) == 0
    inspected_text = capsys.readouterr().out
    assert "SSTable Inspection" in inspected_text
    assert "Verified" in inspected_text

    # compact
    assert cli_main(["compact", str(db_dir), "--json"]) == 0
    compact_res = json.loads(capsys.readouterr().out)
    assert compact_res["steps"]
    assert compact_res["level_counts"].get("0", 0) == 0


def test_cli_error_handling_and_bench_module_entrypoint(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    missing_db = tmp_path / "does-not-exist"
    assert cli_main(["get", str(missing_db), "k"]) == 1
    assert "does not exist" in capsys.readouterr().err.lower()

    assert cli_main(["scan", str(missing_db)]) == 1
    capsys.readouterr()

    assert cli_main(["compact", str(missing_db)]) == 1
    capsys.readouterr()

    assert cli_main(["inspect-sstable", str(tmp_path / "missing.sst")]) == 1
    capsys.readouterr()

    # Corrupt SSTable detection via inspect-sstable --verify
    corrupt_sst = tmp_path / "corrupt.sst"
    corrupt_sst.write_bytes(b"not-an-sstable")
    assert cli_main(["inspect-sstable", str(corrupt_sst), "--verify"]) == 1
    assert "error" in capsys.readouterr().err.lower()

    # Invalid hex input
    db_dir = tmp_path / "hex-db"
    assert cli_main(["put", str(db_dir), "zz", "00", "--hex"]) == 1
    assert "hex" in capsys.readouterr().err.lower()

    # Bench subcommand via python -m stratumdb.cli
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "stratumdb.cli",
            "bench",
            "--keys",
            "200",
            "--reads",
            "100",
            "--fsync",
            "none",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    bench_json = json.loads(proc.stdout)
    assert bench_json["config"]["keys"] == 200
    assert bench_json["bloom_negative"]["bloom_on"]["p95_us"] >= 0.0
    assert bench_json["bloom_negative"]["bloom_off"]["p99_us"] >= 0.0
    assert bench_json["amplification"]["write_amplification"] >= 1.0


def test_standalone_ycsb_bench_script_and_cli_text_output(tmp_path: Path) -> None:
    proc_script = subprocess.run(
        [
            sys.executable,
            "benchmarks/ycsb_bench.py",
            "--keys",
            "150",
            "--reads",
            "80",
            "--fsync",
            "none",
            "--workload",
            "ycsb-c",
            "--distribution",
            "uniform",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_script.returncode == 0, proc_script.stderr
    data = json.loads(proc_script.stdout)
    assert data["config"]["workload"] == "ycsb-c"
    assert data["config"]["distribution"] == "uniform"
    assert len(data["workloads"]) == 1
    assert data["workloads"][0]["name"] == "ycsb-c"

    proc_text = subprocess.run(
        [
            sys.executable,
            "-m",
            "stratumdb.cli",
            "bench",
            "--keys",
            "150",
            "--reads",
            "80",
            "--fsync",
            "none",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_text.returncode == 0, proc_text.stderr
    assert "StratumDB YCSB Benchmark Report" in proc_text.stdout
    assert "Bloom ON" in proc_text.stdout
    assert "Bloom OFF" in proc_text.stdout
    assert "Write Amplification (Total)" in proc_text.stdout
