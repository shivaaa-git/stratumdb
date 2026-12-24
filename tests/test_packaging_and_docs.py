"""Tests verifying packaging, CI enforcement, and binary format docs."""

from __future__ import annotations

import re
import struct
import tomllib
import zlib
from pathlib import Path

import pytest

from stratumdb import (
    DBEngine,
    FsyncMode,
    InternalKey,
    MemTableEntry,
    OpType,
    SSTableWriter,
    WriteBatch,
)
from stratumdb.bloom import BLOOM_HEADER_SIZE, BLOOM_MAGIC
from stratumdb.manifest import (
    MANIFEST_FORMAT_VERSION,
    MANIFEST_HEADER_SIZE,
    MANIFEST_HEADER_STRUCT,
    MANIFEST_MAGIC,
)
from stratumdb.sstable import (
    BLOCK_COMPRESSION_NONE,
    BLOCK_TRAILER_SIZE,
    FOOTER_SIZE,
    SSTABLE_FOOTER_STRUCT,
    SSTABLE_FORMAT_VERSION,
    SSTABLE_MAGIC,
)
from stratumdb.wal import WAL_HEADER_SIZE, WAL_HEADER_STRUCT, WAL_MAGIC, WalRecordOp

REPO_ROOT = Path(__file__).resolve().parent.parent


def _read_wal_frames(raw: bytes) -> list[tuple[int, int, WalRecordOp, bytes, bytes]]:
    frames: list[tuple[int, int, WalRecordOp, bytes, bytes]] = []
    pos = 0
    while pos < len(raw):
        header = raw[pos : pos + WAL_HEADER_SIZE]
        assert len(header) == WAL_HEADER_SIZE
        magic, crc, seq, op_raw, key_len, val_len = WAL_HEADER_STRUCT.unpack(header)
        assert magic == WAL_MAGIC
        payload_start = pos + WAL_HEADER_SIZE
        payload_end = payload_start + key_len + val_len
        payload = raw[payload_start:payload_end]
        assert len(payload) == key_len + val_len
        actual_crc = zlib.crc32(payload, zlib.crc32(header[8:])) & 0xFFFFFFFF
        assert actual_crc == crc
        key = payload[:key_len]
        val = payload[key_len:]
        frames.append((crc, seq, WalRecordOp(op_raw), key, val))
        pos = payload_end
    return frames


def _verify_sstable_block(raw: bytes, offset: int, size: int) -> bytes:
    payload = raw[offset : offset + size]
    trailer = raw[offset + size : offset + size + BLOCK_TRAILER_SIZE]
    assert len(payload) == size
    assert len(trailer) == BLOCK_TRAILER_SIZE
    comp_type, expected_crc = struct.unpack("<BI", trailer)
    assert comp_type == BLOCK_COMPRESSION_NONE
    actual_crc = zlib.crc32(trailer[:1], zlib.crc32(payload)) & 0xFFFFFFFF
    assert actual_crc == expected_crc
    return payload


def test_wal_and_manifest_binary_framing_matches_spec(tmp_path: Path) -> None:
    db_dir = tmp_path / "fmt-db"
    with DBEngine(db_dir, fsync_mode=FsyncMode.NONE, manifest_fsync=False) as db:
        db.put(b"alpha", b"one")
        db.write_batch(WriteBatch().put(b"beta", b"two").delete(b"alpha"))

        # Verify pre-flush WAL frames directly (PUT + BATCH_BEGIN/entries/BATCH_COMMIT).
        pre_flush_wals = sorted((db_dir / "wal").glob("*.wal"))
        assert len(pre_flush_wals) == 1
        pre_frames = _read_wal_frames(pre_flush_wals[0].read_bytes())
        assert [f[2] for f in pre_frames] == [
            WalRecordOp.PUT,
            WalRecordOp.BATCH_BEGIN,
            WalRecordOp.PUT,
            WalRecordOp.DELETE,
            WalRecordOp.BATCH_COMMIT,
        ]
        assert pre_frames[0][1] == 1
        assert pre_frames[0][3] == b"alpha"
        assert pre_frames[0][4] == b"one"
        assert struct.unpack("<I", pre_frames[1][4])[0] == 2
        assert pre_frames[4][3] == b"" and pre_frames[4][4] == b""

        db.flush()
        db.put(b"gamma", b"three")

    wal_files = sorted((db_dir / "wal").glob("*.wal"))
    assert len(wal_files) == 1
    active_frames = _read_wal_frames(wal_files[0].read_bytes())
    assert len(active_frames) == 1
    _, seq, op, key, val = active_frames[0]
    assert seq == 4
    assert op is WalRecordOp.PUT
    assert key == b"gamma"
    assert val == b"three"

    # Inspect MANIFEST 14-byte CRC32 header framing.
    manifest_bytes = (db_dir / "MANIFEST").read_bytes()
    assert len(manifest_bytes) > MANIFEST_HEADER_SIZE
    m_pos = 0
    m_frames = 0
    while m_pos < len(manifest_bytes):
        m_hdr = manifest_bytes[m_pos : m_pos + MANIFEST_HEADER_SIZE]
        magic, crc, version, flags, payload_len = MANIFEST_HEADER_STRUCT.unpack(m_hdr)
        assert magic == MANIFEST_MAGIC
        assert version == MANIFEST_FORMAT_VERSION
        assert flags == 0
        payload_end = m_pos + MANIFEST_HEADER_SIZE + payload_len
        payload = manifest_bytes[m_pos + MANIFEST_HEADER_SIZE : payload_end]
        assert (zlib.crc32(payload, zlib.crc32(m_hdr[8:])) & 0xFFFFFFFF) == crc
        m_pos += MANIFEST_HEADER_SIZE + payload_len
        m_frames += 1
    assert m_frames >= 2


@pytest.mark.parametrize("bits_per_key", [10, 0])
def test_sstable_and_bloom_binary_layout_matches_spec(
    tmp_path: Path, bits_per_key: int
) -> None:
    sst_path = tmp_path / f"test_{bits_per_key}.sst"
    entries = [
        MemTableEntry(
            key=InternalKey(user_key=f"key:{i:04d}".encode(), seq=i + 1, op_type=OpType.PUT),
            value=f"val:{i:04d}".encode(),
        )
        for i in range(40)
    ]
    SSTableWriter.build(
        sst_path,
        entries,
        block_size=256,
        restart_interval=4,
        bits_per_key=bits_per_key,
    )

    raw = sst_path.read_bytes()
    assert len(raw) >= FOOTER_SIZE == 64
    footer = raw[-FOOTER_SIZE:]
    (
        meta_off,
        meta_size,
        filter_off,
        filter_size,
        index_off,
        index_size,
        version,
        footer_crc,
        magic,
    ) = SSTABLE_FOOTER_STRUCT.unpack(footer)

    assert magic == SSTABLE_MAGIC
    assert version == SSTABLE_FORMAT_VERSION
    expected_footer_crc = zlib.crc32(magic, zlib.crc32(footer[:52])) & 0xFFFFFFFF
    assert footer_crc == expected_footer_crc

    _verify_sstable_block(raw, meta_off, meta_size)
    index_payload = _verify_sstable_block(raw, index_off, index_size)
    (num_index_restarts,) = struct.unpack_from("<I", index_payload, len(index_payload) - 4)
    assert num_index_restarts >= 1

    if bits_per_key > 0:
        assert filter_size >= BLOOM_HEADER_SIZE
        filter_payload = _verify_sstable_block(raw, filter_off, filter_size)
        b_magic, num_hashes, bpk, num_bits, items_added = struct.unpack_from(
            "<4sBHII", filter_payload, 0
        )
        assert b_magic == BLOOM_MAGIC
        assert bpk == bits_per_key
        assert num_hashes >= 1
        assert items_added == 40
        assert len(filter_payload) == BLOOM_HEADER_SIZE + (num_bits + 7) // 8
    else:
        assert filter_off == 0
        assert filter_size == 0


def test_pyproject_exposes_cli_console_script(capsys: pytest.CaptureFixture[str]) -> None:
    import importlib

    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    target = data["project"]["scripts"]["stratumdb"]
    assert target == "stratumdb.cli:main"
    mod_name, attr_name = target.split(":", maxsplit=1)
    entrypoint = getattr(importlib.import_module(mod_name), attr_name)
    with pytest.raises(SystemExit) as exc_info:
        entrypoint(["--help"])
    assert exc_info.value.code == 0
    assert "StratumDB" in capsys.readouterr().out


def test_dockerfile_and_dockerignore_configuration() -> None:
    dockerfile = REPO_ROOT / "Dockerfile"
    dockerignore = REPO_ROOT / ".dockerignore"
    assert dockerfile.is_file(), "Dockerfile is missing"
    assert dockerignore.is_file(), ".dockerignore is missing"

    df_text = dockerfile.read_text(encoding="utf-8")
    assert "FROM python:3.11-slim AS builder" in df_text
    assert "FROM python:3.11-slim AS runtime" in df_text
    assert "WORKDIR /data" in df_text
    assert "USER stratum" in df_text
    assert 'ENTRYPOINT ["stratumdb"]' in df_text
    assert ".env" not in df_text

    di_lines = {
        line.strip()
        for line in dockerignore.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    for required_ignore in (".venv/", ".git/", "__pycache__/", ".pytest_cache/", ".env"):
        assert required_ignore in di_lines


def test_ci_workflow_enforces_ruff_mypy_and_crash_tests() -> None:
    ci_path = REPO_ROOT / ".github" / "workflows" / "ci.yml"
    assert ci_path.is_file()
    ci_text = ci_path.read_text(encoding="utf-8")

    assert "continue-on-error: true" not in ci_text
    assert "ruff check" in ci_text
    assert "mypy" in ci_text
    assert "tests/test_crash_faults.py" in ci_text
    assert "pytest -q" in ci_text
    assert "docker build" in ci_text


def test_readme_documents_binary_formats_docker_and_observed_benchmarks() -> None:
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert not re.search(r"\b(?:TODO|FIXME)\b", readme)

    for marker in (
        "SWAL",
        "BATCH_BEGIN",
        "BATCH_COMMIT",
        "STRATUM1",
        "SBLM",
        "SMAN",
        "64-byte",
        "25-byte",
        "docker build",
        "YCSB-A",
        "YCSB-B",
        "YCSB-C",
        "Bloom ON",
        "Bloom OFF",
        "Write Amplification",
    ):
        assert marker in readme, f"README.md missing documentation token: {marker!r}"
