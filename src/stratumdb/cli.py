"""Command-line interface for StratumDB (put, get, scan, inspect-sstable, compact, bench)."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from stratumdb.benchmark import (
    add_benchmark_arguments,
    benchmark_config_from_args,
    format_benchmark_report,
    run_ycsb_benchmark,
)
from stratumdb.engine import DBEngine
from stratumdb.manifest import ManifestCorruptionError
from stratumdb.sstable import SSTableCorruptionError, SSTableReader
from stratumdb.types import validate_non_negative_int
from stratumdb.wal import FsyncMode, WALCorruptionError


def _parse_bytes_arg(raw: str, *, as_hex: bool) -> bytes:
    if not as_hex:
        return raw.encode("utf-8")
    cleaned = raw.strip()
    if cleaned.startswith(("0x", "0X")):
        cleaned = cleaned[2:]
    try:
        return bytes.fromhex(cleaned)
    except ValueError as exc:
        raise ValueError(f"Invalid hex byte string {raw!r}: {exc}") from exc


def _format_bytes(data: bytes, *, as_hex: bool) -> str:
    if as_hex:
        return data.hex()
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return f"hex:{data.hex()}"


def _optional_bytes(raw: str | None, *, as_hex: bool) -> bytes | None:
    if raw is None:
        return None
    return _parse_bytes_arg(raw, as_hex=as_hex)


def _cmd_put(args: argparse.Namespace) -> int:
    key_bytes = _parse_bytes_arg(args.key, as_hex=args.hex)
    val_bytes = _parse_bytes_arg(args.value, as_hex=args.hex)
    with DBEngine(
        args.db_dir,
        fsync_mode=FsyncMode(args.fsync),
        create_if_missing=True,
    ) as db:
        seq = db.put(key_bytes, val_bytes)
        if args.flush:
            db.flush()

    if args.json:
        print(
            json.dumps(
                {
                    "status": "ok",
                    "seq": seq,
                    "key": _format_bytes(key_bytes, as_hex=args.hex),
                    "key_hex": key_bytes.hex(),
                    "value_bytes": len(val_bytes),
                    "flushed": bool(args.flush),
                },
                indent=2,
            )
        )
    else:
        flushed_note = " (flushed)" if args.flush else ""
        print(f"OK seq={seq}{flushed_note}")
    return 0


def _cmd_get(args: argparse.Namespace) -> int:
    key_bytes = _parse_bytes_arg(args.key, as_hex=args.hex)
    with DBEngine(args.db_dir, create_if_missing=False) as db:
        val = db.get(key_bytes, read_seq=args.seq, use_bloom=not args.no_bloom)

    if val is None:
        if args.json:
            print(
                json.dumps(
                    {
                        "found": False,
                        "key": _format_bytes(key_bytes, as_hex=args.hex),
                        "key_hex": key_bytes.hex(),
                        "value": None,
                    },
                    indent=2,
                )
            )
        else:
            print("Key not found", file=sys.stderr)
        return 1

    if args.json:
        print(
            json.dumps(
                {
                    "found": True,
                    "key": _format_bytes(key_bytes, as_hex=args.hex),
                    "key_hex": key_bytes.hex(),
                    "value": _format_bytes(val, as_hex=args.hex),
                    "value_hex": val.hex(),
                    "size": len(val),
                },
                indent=2,
            )
        )
    else:
        print(_format_bytes(val, as_hex=args.hex))
    return 0


def _cmd_scan(args: argparse.Namespace) -> int:
    start_bytes = _optional_bytes(args.start, as_hex=args.hex)
    end_bytes = _optional_bytes(args.end, as_hex=args.hex)
    limit = (
        validate_non_negative_int(args.limit, "limit")
        if args.limit is not None
        else None
    )

    entries_json: list[dict[str, Any]] = []
    count = 0
    with (
        DBEngine(args.db_dir, create_if_missing=False) as db,
        db.scan(
            start_key=start_bytes,
            end_key=end_bytes,
            read_seq=args.seq,
            inclusive_end=args.inclusive_end,
        ) as it,
    ):
        for key_b, val_b in it:
            if limit is not None and count >= limit:
                break
            count += 1
            if args.json:
                entries_json.append(
                    {
                        "key": _format_bytes(key_b, as_hex=args.hex),
                        "key_hex": key_b.hex(),
                        "value": _format_bytes(val_b, as_hex=args.hex),
                        "value_hex": val_b.hex(),
                    }
                )
            else:
                key_str = _format_bytes(key_b, as_hex=args.hex)
                val_str = _format_bytes(val_b, as_hex=args.hex)
                print(f"{key_str}\t{val_str}")

    if args.json:
        print(json.dumps({"count": count, "entries": entries_json}, indent=2))
    return 0


def _cmd_inspect_sstable(args: argparse.Namespace) -> int:
    sst_path: Path = args.sst_path
    if not sst_path.is_file():
        raise FileNotFoundError(f"SSTable file does not exist: {sst_path}")

    limit = (
        validate_non_negative_int(args.limit, "limit")
        if args.limit is not None
        else 50
    )

    with SSTableReader.open(sst_path, verify_all_blocks=False) as reader:
        verified_blocks: int | None = None
        if args.verify:
            verified_blocks = reader.verify_checksums()

        meta = reader.metadata
        index = reader.index_entries()
        bloom = reader.bloom_filter
        bloom_fpr = bloom.theoretical_fpr() if bloom is not None else None

        decoded_entries: list[dict[str, Any]] = []
        if args.entries:
            for idx, entry in enumerate(reader.iter_entries()):
                if limit > 0 and idx >= limit:
                    break
                decoded_entries.append(
                    {
                        "user_key": _format_bytes(entry.user_key, as_hex=args.hex),
                        "user_key_hex": entry.user_key.hex(),
                        "seq": entry.seq,
                        "op": entry.op_type.name,
                        "value_bytes": len(entry.value),
                        "value": (
                            None
                            if entry.is_tombstone
                            else _format_bytes(entry.value, as_hex=args.hex)
                        ),
                    }
                )

        if args.json:
            payload: dict[str, Any] = {
                "path": str(sst_path),
                "file_size": reader.file_size,
                "verified_blocks": verified_blocks,
                "metadata": {
                    "entry_count": meta.entry_count,
                    "distinct_key_count": meta.distinct_key_count,
                    "data_block_count": meta.data_block_count,
                    "block_size": meta.block_size,
                    "restart_interval": meta.restart_interval,
                    "min_seq": meta.min_seq,
                    "max_seq": meta.max_seq,
                    "min_key": (
                        _format_bytes(meta.min_key, as_hex=args.hex)
                        if meta.min_key is not None
                        else None
                    ),
                    "max_key": (
                        _format_bytes(meta.max_key, as_hex=args.hex)
                        if meta.max_key is not None
                        else None
                    ),
                    "meta_handle": asdict(meta.meta_handle),
                    "filter_handle": asdict(meta.filter_handle),
                    "index_handle": asdict(meta.index_handle),
                    "bloom_bits_per_key": meta.bloom_bits_per_key,
                    "bloom_bits": meta.bloom_bits,
                    "bloom_hashes": meta.bloom_hashes,
                    "bloom_bytes": meta.bloom_bytes,
                    "bloom_theoretical_fpr": bloom_fpr,
                },
                "index_count": len(index),
            }
            if args.entries:
                payload["entries"] = decoded_entries
            print(json.dumps(payload, indent=2))
            return 0

        min_k = (
            _format_bytes(meta.min_key, as_hex=args.hex)
            if meta.min_key is not None
            else "<none>"
        )
        max_k = (
            _format_bytes(meta.max_key, as_hex=args.hex)
            if meta.max_key is not None
            else "<none>"
        )
        data_bytes = sum(handle.size for _, handle in index)
        lines = [
            f"SSTable Inspection: {sst_path}",
            f"  File size          : {reader.file_size:,} B",
            (
                f"  Entries            : {meta.entry_count:,} "
                f"({meta.distinct_key_count:,} distinct keys)"
            ),
            (
                f"  Data blocks        : {meta.data_block_count} "
                f"(payload={data_bytes:,} B, target_block={meta.block_size:,} B, "
                f"restart_interval={meta.restart_interval})"
            ),
            f"  Seq range          : {meta.min_seq} .. {meta.max_seq}",
            f"  Key range          : {min_k!r} .. {max_k!r}",
            (
                "  Bloom filter       : "
                + (
                    f"{meta.bloom_bits_per_key} bpk, {meta.bloom_bits} bits, "
                    f"{meta.bloom_hashes} hashes, {meta.bloom_bytes:,} B, "
                    f"fpr={bloom_fpr:.5f}"
                    if bloom is not None and bloom_fpr is not None
                    else "disabled"
                )
            ),
            (
                "  Block handles      : "
                f"filter@{meta.filter_handle.offset}+{meta.filter_handle.size}, "
                f"meta@{meta.meta_handle.offset}+{meta.meta_handle.size}, "
                f"index@{meta.index_handle.offset}+{meta.index_handle.size}"
            ),
        ]
        if verified_blocks is not None:
            lines.append(f"  Checksums          : Verified {verified_blocks} blocks (CRC32 OK)")

        if decoded_entries:
            lines.append(f"  Entries (showing {len(decoded_entries)}):")
            for item in decoded_entries:
                if item["op"] == "DELETE":
                    lines.append(
                        f"    [{item['seq']}] DELETE {item['user_key']!r}"
                    )
                else:
                    lines.append(
                        f"    [{item['seq']}] PUT {item['user_key']!r} = "
                        f"{item['value']!r} ({item['value_bytes']} B)"
                    )

        print("\n".join(lines))
    return 0


def _cmd_compact(args: argparse.Namespace) -> int:
    start_bytes = _optional_bytes(args.start, as_hex=args.hex)
    end_bytes = _optional_bytes(args.end, as_hex=args.hex)
    with DBEngine(args.db_dir, create_if_missing=False) as db:
        steps = db.compact(
            start_key=start_bytes,
            end_key=end_bytes,
            inclusive_end=args.inclusive_end,
            flush=not args.no_flush,
        )
        post_stats = db.stats()

    if args.json:
        print(
            json.dumps(
                {
                    "steps": [asdict(step) for step in steps],
                    "step_count": len(steps),
                    "total_tombstones_dropped": sum(s.tombstones_dropped for s in steps),
                    "total_versions_dropped": sum(s.versions_dropped for s in steps),
                    "total_sstables": post_stats.total_sstables,
                    "total_sstable_bytes": post_stats.total_sstable_bytes,
                    "level_counts": post_stats.level_counts,
                    "level_bytes": post_stats.level_bytes,
                },
                indent=2,
            )
        )
        return 0

    if not steps:
        print("Compaction: no steps required")
    else:
        print(f"Compaction completed ({len(steps)} step(s)):")
        for idx, step in enumerate(steps, start=1):
            move_tag = " [trivial move]" if step.is_trivial_move else ""
            print(
                f"  {idx}. L{step.source_level}->L{step.target_level}{move_tag}: "
                f"files {step.input_files}->{step.output_files}, "
                f"bytes {step.input_bytes:,}->{step.output_bytes:,}, "
                f"entries {step.entries_read}->{step.entries_written}, "
                f"dropped(versions={step.versions_dropped}, tombstones={step.tombstones_dropped})"
            )

    lvl_summary = ", ".join(
        f"L{lvl}={cnt} ({post_stats.level_bytes[lvl]:,} B)"
        for lvl, cnt in sorted(post_stats.level_counts.items())
    )
    print(
        f"Levels: {post_stats.total_sstables} SSTables "
        f"({post_stats.total_sstable_bytes:,} B) [{lvl_summary or 'empty'}]"
    )
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    cfg = benchmark_config_from_args(args)
    report = run_ycsb_benchmark(cfg, db_dir=args.db_dir)
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(format_benchmark_report(report))
    return 0


def _add_hex_and_json(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--hex",
        action="store_true",
        help="Interpret and display keys/values as hexadecimal bytes",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON output",
    )


def build_parser() -> argparse.ArgumentParser:
    """Create the root CLI argument parser for ``stratumdb``."""
    parser = argparse.ArgumentParser(
        prog="stratumdb",
        description="StratumDB LSM-tree & MVCC snapshot storage engine CLI.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # put
    p_put = subparsers.add_parser("put", help="Insert or overwrite a key/value pair")
    p_put.add_argument("db_dir", type=Path, help="Database directory path")
    p_put.add_argument("key", type=str, help="User key (UTF-8, or hex with --hex)")
    p_put.add_argument("value", type=str, help="Value bytes (UTF-8, or hex with --hex)")
    p_put.add_argument(
        "--fsync",
        choices=[m.value for m in FsyncMode],
        default=FsyncMode.BATCH.value,
        help=f"WAL fsync policy (default: {FsyncMode.BATCH.value})",
    )
    p_put.add_argument(
        "--flush",
        action="store_true",
        help="Flush active MemTable to an L0 SSTable after writing",
    )
    _add_hex_and_json(p_put)
    p_put.set_defaults(handler=_cmd_put)

    # get
    p_get = subparsers.add_parser("get", help="Point lookup for a key")
    p_get.add_argument("db_dir", type=Path, help="Database directory path")
    p_get.add_argument("key", type=str, help="User key (UTF-8, or hex with --hex)")
    p_get.add_argument(
        "--seq",
        type=int,
        default=None,
        help="Optional MVCC snapshot read_seq",
    )
    p_get.add_argument(
        "--no-bloom",
        action="store_true",
        help="Bypass SSTable Bloom filters during lookup",
    )
    _add_hex_and_json(p_get)
    p_get.set_defaults(handler=_cmd_get)

    # scan
    p_scan = subparsers.add_parser("scan", help="Ordered range scan over live entries")
    p_scan.add_argument("db_dir", type=Path, help="Database directory path")
    p_scan.add_argument("--start", type=str, default=None, help="Inclusive start key")
    p_scan.add_argument("--end", type=str, default=None, help="End key (exclusive by default)")
    p_scan.add_argument(
        "--inclusive-end",
        action="store_true",
        help="Include --end key in scan results",
    )
    p_scan.add_argument(
        "--seq",
        type=int,
        default=None,
        help="Optional MVCC snapshot read_seq",
    )
    p_scan.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of entries to output",
    )
    _add_hex_and_json(p_scan)
    p_scan.set_defaults(handler=_cmd_scan)

    # inspect-sstable
    p_inspect = subparsers.add_parser(
        "inspect-sstable",
        help="Inspect SSTable metadata, block handles, Bloom filter, and entries",
    )
    p_inspect.add_argument("sst_path", type=Path, help="Path to an .sst file")
    p_inspect.add_argument(
        "--verify",
        action="store_true",
        help="Verify CRC32 checksums of every block and footer",
    )
    p_inspect.add_argument(
        "--entries",
        action="store_true",
        help="Decode and print internal MVCC entries",
    )
    p_inspect.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum decoded entries to print with --entries (default: 50; 0 for all)",
    )
    _add_hex_and_json(p_inspect)
    p_inspect.set_defaults(handler=_cmd_inspect_sstable)

    # compact
    p_compact = subparsers.add_parser(
        "compact",
        help="Flush and compact database SSTables down the LSM hierarchy",
    )
    p_compact.add_argument("db_dir", type=Path, help="Database directory path")
    p_compact.add_argument("--start", type=str, default=None, help="Optional range start key")
    p_compact.add_argument("--end", type=str, default=None, help="Optional range end key")
    p_compact.add_argument(
        "--inclusive-end",
        action="store_true",
        help="Include --end key in compaction range",
    )
    p_compact.add_argument(
        "--no-flush",
        action="store_true",
        help="Skip flushing the active MemTable before compacting",
    )
    _add_hex_and_json(p_compact)
    p_compact.set_defaults(handler=_cmd_compact)

    # bench
    p_bench = subparsers.add_parser(
        "bench",
        help="Run YCSB throughput, Bloom latency, and write amplification benchmarks",
    )
    add_benchmark_arguments(p_bench)
    p_bench.set_defaults(handler=_cmd_bench)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning a process exit status code."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    handler: Callable[[argparse.Namespace], int] = args.handler
    try:
        return handler(args)
    except (
        OSError,
        ValueError,
        TypeError,
        WALCorruptionError,
        ManifestCorruptionError,
        SSTableCorruptionError,
    ) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
