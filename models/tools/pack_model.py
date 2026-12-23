#!/usr/bin/env python3
"""Pack a PyTorch zip checkpoint (.pth) into a trimmed, optionally quantized
safetensors bundle with optional gz, zst, or xz compression.

Uses only Python stdlib (no PyTorch required). Arbitrary pickle globals are
never executed. When extracted, the compressed file yields the exact
`.safetensors` file that Cutbase executes directly.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import lzma
import math
import pickle
import re
import shutil
import struct
import subprocess
import sys
import zipfile
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Tuple


class _TensorRef:
    __slots__ = ("storage", "offset", "size", "stride")

    def __init__(self, storage, offset: int, size: Tuple[int, ...], stride: Tuple[int, ...]):
        self.storage = storage
        self.offset = int(offset)
        self.size = tuple(int(s) for s in size)
        self.stride = tuple(int(s) for s in stride)


class _StorageType:
    def __init__(self, name: str):
        self.name = name

    def __call__(self, *args, **kwargs):
        return self.name


def _rebuild_tensor_v2(storage, offset, size, stride, _requires_grad, _hooks):
    return _TensorRef(storage, offset, size, stride)


def _noop(*args, **kwargs):
    return None


class _RestrictedUnpickler(pickle.Unpickler):
    """Only permits tensor metadata, OrderedDict, dict, list, tuple, primitives."""

    def find_class(self, mod: str, name: str):
        if mod == "torch._utils" and name == "_rebuild_tensor_v2":
            return _rebuild_tensor_v2
        if mod == "torch" and name.endswith("Storage"):
            return _StorageType(name)
        if mod == "collections" and name == "OrderedDict":
            return OrderedDict
        return _noop

    def persistent_load(self, pid):
        return (pid[1].name, str(pid[2]), int(pid[4]))


def _is_contiguous(size: Tuple[int, ...], stride: Tuple[int, ...]) -> bool:
    if not size:
        return True
    expected = 1
    for dim, st in zip(reversed(size), reversed(stride)):
        if dim != 1 and st != expected:
            return False
        expected *= dim
    return True


def _numel(size: Tuple[int, ...]) -> int:
    n = 1
    for d in size:
        n *= d
    return n


_LEGACY_MAGIC = bytes([
    0x80, 0x02, 0x8A, 0x0A, 0x6C, 0xFC, 0x9C, 0x46, 0xF9, 0x20, 0x6A, 0xA8, 0x50, 0x19, 0x2E,
])


def _storage_itemsize(stype: str) -> int:
    return {
        "FloatStorage": 4,
        "IntStorage": 4,
        "DoubleStorage": 8,
        "LongStorage": 8,
        "ComplexFloatStorage": 8,
        "HalfStorage": 2,
        "BFloat16Storage": 2,
        "ShortStorage": 2,
        "ByteStorage": 1,
        "CharStorage": 1,
        "BoolStorage": 1,
    }.get(stype, 1)


def _unpack_tensor(
    buf: bytes,
    stype: str,
    offset: int,
    size: Tuple[int, ...],
    stride: Tuple[int, ...],
) -> List[float]:
    if stype == "FloatStorage":
        itemsize, fmt = 4, "<f"
    elif stype == "DoubleStorage":
        itemsize, fmt = 8, "<d"
    else:
        itemsize, fmt = 2, "<e"
    count = _numel(size)
    if _is_contiguous(size, stride):
        start = offset * itemsize
        end = start + count * itemsize
        return [float(x) for x in struct.unpack(f"<{count}{fmt[1]}", buf[start:end])]
    # General strided copy into row-major order.
    unpack_one = struct.Struct(fmt).unpack_from
    out: List[float] = [0.0] * count
    if not size:
        out[0] = float(unpack_one(buf, offset * itemsize)[0])
        return out
    ndim = len(size)
    idx = [0] * ndim
    for flat in range(count):
        src = offset
        for d in range(ndim):
            src += idx[d] * stride[d]
        out[flat] = float(unpack_one(buf, src * itemsize)[0])
        for d in range(ndim - 1, -1, -1):
            idx[d] += 1
            if idx[d] < size[d]:
                break
            idx[d] = 0
    return out


def _load_legacy_pth(
    path: Path,
    skip_patterns: List[re.Pattern[str]] | None = None,
) -> Tuple[Dict[str, Tuple[Tuple[int, ...], List[float]]], int]:
    tensors: Dict[str, Tuple[Tuple[int, ...], List[float]]] = {}
    dropped = 0
    with path.open("rb") as f:
        _magic = _RestrictedUnpickler(f).load()
        _proto = _RestrictedUnpickler(f).load()
        _sys_info = _RestrictedUnpickler(f).load()
        raw_obj = _RestrictedUnpickler(f).load()
        keys = _RestrictedUnpickler(f).load()
        if not isinstance(raw_obj, dict) or not isinstance(keys, list):
            raise ValueError(f"{path}: unexpected legacy checkpoint structure")
        needed: Dict[str, str] = {}

        def _collect(obj):
            if isinstance(obj, dict):
                for v in obj.values():
                    _collect(v)
            elif isinstance(obj, _TensorRef):
                stype, skey, _ = obj.storage
                needed[skey] = stype

        _collect(raw_obj)
        storage_bytes: Dict[str, bytes] = {}
        for skey in keys:
            skey = str(skey)
            raw_count = f.read(8)
            if len(raw_count) != 8:
                raise ValueError(f"{path}: truncated legacy storage header for {skey!r}")
            count = struct.unpack("<Q", raw_count)[0]
            stype = needed.get(skey, "ByteStorage")
            nbytes = count * _storage_itemsize(stype)
            data = f.read(nbytes)
            if len(data) != nbytes:
                raise ValueError(f"{path}: truncated legacy storage bytes for {skey!r}")
            if skey in needed:
                storage_bytes[skey] = data

        def _walk(obj, key_prefix: str):
            nonlocal dropped
            for k, v in obj.items():
                full = f"{key_prefix}.{k}" if key_prefix else str(k)
                if isinstance(v, dict):
                    _walk(v, full)
                    continue
                if not isinstance(v, _TensorRef):
                    continue
                if skip_patterns and any(p.search(full) for p in skip_patterns):
                    dropped += 1
                    continue
                stype, skey, _ = v.storage
                if stype not in ("FloatStorage", "DoubleStorage", "HalfStorage"):
                    dropped += 1
                    continue
                tensors[full] = (
                    v.size,
                    _unpack_tensor(storage_bytes[skey], stype, v.offset, v.size, v.stride),
                )

        _walk(raw_obj, "")
    return tensors, dropped


def load_pth_float_tensors(
    path: Path,
    skip_patterns: List[re.Pattern[str]] | None = None,
) -> Tuple[Dict[str, Tuple[Tuple[int, ...], List[float]]], int]:
    """Return ({name: (shape, flat_f32_values)}, dropped_count) for kept float tensors."""
    with path.open("rb") as f:
        head = f.read(len(_LEGACY_MAGIC))
    if head == _LEGACY_MAGIC:
        return _load_legacy_pth(path, skip_patterns=skip_patterns)
    tensors: Dict[str, Tuple[Tuple[int, ...], List[float]]] = {}
    dropped = 0
    with zipfile.ZipFile(path, "r") as zf:
        pkl_entries = [n for n in zf.namelist() if n.endswith("data.pkl")]
        if not pkl_entries:
            raise ValueError(f"{path}: no data.pkl found (is this a torch>=1.6 zip .pth?)")
        pkl_name = pkl_entries[0]
        prefix = pkl_name[: -len("data.pkl")]
        raw_obj = _RestrictedUnpickler(io.BytesIO(zf.read(pkl_name))).load()
        if not isinstance(raw_obj, dict):
            raise ValueError(f"{path}: top-level checkpoint object is not a dict")

        def _walk(obj, key_prefix: str):
            nonlocal dropped
            for k, v in obj.items():
                full = f"{key_prefix}.{k}" if key_prefix else str(k)
                if isinstance(v, dict):
                    _walk(v, full)
                    continue
                if not isinstance(v, _TensorRef):
                    continue
                if skip_patterns and any(p.search(full) for p in skip_patterns):
                    dropped += 1
                    continue
                stype, skey, _ = v.storage
                if stype not in ("FloatStorage", "DoubleStorage", "HalfStorage"):
                    dropped += 1
                    continue
                entry = f"{prefix}data/{skey}"
                if entry not in storage_cache:
                    storage_cache[entry] = zf.read(entry)
                tensors[full] = (
                    v.size,
                    _unpack_tensor(storage_cache[entry], stype, v.offset, v.size, v.stride),
                )

        storage_cache: Dict[str, bytes] = {}
        _walk(raw_obj, "")
    return tensors, dropped


def _f32_to_bf16_bytes(values: List[float]) -> bytes:
    """Round-to-nearest-even float32 -> bfloat16 (little-endian u16)."""
    out = bytearray(len(values) * 2)
    for i, v in enumerate(values):
        bits = struct.unpack("<I", struct.pack("<f", v if math.isfinite(v) else 0.0))[0]
        # Round to nearest even on the upper 16 bits.
        rounding_bias = 0x7FFF + ((bits >> 16) & 1)
        bf16 = ((bits + rounding_bias) >> 16) & 0xFFFF
        struct.pack_into("<H", out, i * 2, bf16)
    return bytes(out)


def _quantize_int8_row(values: List[float], rows: int, cols: int) -> Tuple[bytes, bytes]:
    """Symmetric per-row i8 in -127..=127 (matching cutbase-ml::bytes::Quantized)."""
    q_bytes = bytearray(rows * cols)
    scales = bytearray(rows * 4)
    for r in range(rows):
        row = values[r * cols : (r + 1) * cols]
        peak = 0.0
        for v in row:
            if math.isfinite(v):
                a = abs(v)
                if a > peak:
                    peak = a
        scale = (peak / 127.0) if peak > 0.0 else 1.0
        inv = 1.0 / scale
        struct.pack_into("<f", scales, r * 4, scale)
        base = r * cols
        for c, v in enumerate(row):
            if not math.isfinite(v):
                q = 0
            else:
                q = int(round(v * inv))
                if q > 127:
                    q = 127
                elif q < -127:
                    q = -127
            q_bytes[base + c] = q & 0xFF
    return bytes(q_bytes), bytes(scales)


def _is_norm_stat(name: str) -> bool:
    return any(tok in name for tok in ("running_mean", "running_var", "ln_intra", "ln_inter"))


def build_safetensors(
    tensors: Dict[str, Tuple[Tuple[int, ...], List[float]]],
    dtype: str,
    keep_norms_f32: bool = True,
) -> bytes:
    header: Dict[str, dict] = {}
    payload = bytearray()

    for name, (shape, values) in tensors.items():
        if dtype == "f32" or (keep_norms_f32 and _is_norm_stat(name)):
            raw = struct.pack(f"<{len(values)}f", *values)
            st_dtype = "F32"
        elif dtype == "f16":
            clamped = [max(-65504.0, min(65504.0, v)) if math.isfinite(v) else 0.0 for v in values]
            raw = struct.pack(f"<{len(clamped)}e", *clamped)
            st_dtype = "F16"
        elif dtype == "bf16":
            raw = _f32_to_bf16_bytes(values)
            st_dtype = "BF16"
        elif dtype == "int8-row":
            if len(shape) >= 2 and _numel(shape) >= 128:
                rows = shape[0]
                cols = _numel(shape) // rows
                q_raw, s_raw = _quantize_int8_row(values, rows, cols)
                start = len(payload)
                payload.extend(q_raw)
                header[name] = {
                    "dtype": "I8",
                    "shape": list(shape),
                    "data_offsets": [start, len(payload)],
                }
                s_start = len(payload)
                payload.extend(s_raw)
                header[f"{name}.scale"] = {
                    "dtype": "F32",
                    "shape": [rows],
                    "data_offsets": [s_start, len(payload)],
                }
                continue
            raw = struct.pack(f"<{len(values)}f", *values)
            st_dtype = "F32"
        else:
            raise ValueError(f"unsupported dtype: {dtype}")

        start = len(payload)
        payload.extend(raw)
        header[name] = {
            "dtype": st_dtype,
            "shape": list(shape),
            "data_offsets": [start, len(payload)],
        }

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(header_bytes) % 8)) % 8
    header_bytes += b" " * pad
    return struct.pack("<Q", len(header_bytes)) + header_bytes + bytes(payload)


def compress_file(src: Path, method: str) -> Path:
    if method == "none":
        return src
    if method == "gz":
        dst = Path(f"{src}.gz")
        with src.open("rb") as fin, gzip.open(dst, "wb", compresslevel=9) as fout:
            shutil.copyfileobj(fin, fout)
        return dst
    if method == "xz":
        dst = Path(f"{src}.xz")
        with src.open("rb") as fin, lzma.open(dst, "wb", preset=9 | lzma.PRESET_EXTREME) as fout:
            shutil.copyfileobj(fin, fout)
        return dst
    if method == "zst":
        dst = Path(f"{src}.zst")
        zstd_bin = shutil.which("zstd")
        if zstd_bin:
            subprocess.run([zstd_bin, "--ultra", "-22", "-f", str(src), "-o", str(dst)], check=True)
            return dst
        try:
            import zstandard  # type: ignore

            cctx = zstandard.ZstdCompressor(level=22)
            with src.open("rb") as fin, dst.open("wb") as fout:
                cctx.copy_stream(fin, fout)
            return dst
        except ImportError as exc:
            raise RuntimeError(
                "zstd unavailable: install `zstd` CLI or `zstandard`, or use --compress xz/gz"
            ) from exc
    raise ValueError(f"unsupported compression: {method}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Trim, quantize, and super-compress a PyTorch .pth checkpoint into safetensors."
    )
    parser.add_argument("input", type=Path, help="Input .pth checkpoint")
    parser.add_argument("--out", type=Path, required=True, help="Output .safetensors path")
    parser.add_argument("--dtype", choices=("f32", "f16", "bf16", "int8-row"), default="f16")
    parser.add_argument("--strip-regex", action="append", default=[], help="Regex of tensor names to drop")
    parser.add_argument("--compress", choices=("none", "gz", "zst", "xz"), default="zst")
    parser.add_argument("--all-lowp", action="store_true", help="Do not keep norm stats in F32")
    args = parser.parse_args()

    patterns = [re.compile(p) for p in args.strip_regex]
    raw_bytes = args.input.stat().st_size
    kept, dropped = load_pth_float_tensors(args.input, skip_patterns=patterns)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    blob = build_safetensors(kept, args.dtype, keep_norms_f32=not args.all_lowp)
    args.out.write_bytes(blob)
    final_path = compress_file(args.out, args.compress)

    final_bytes = final_path.stat().st_size
    summary = {
        "input": str(args.input),
        "input_bytes": raw_bytes,
        "tensors_kept": len(kept),
        "tensors_dropped": dropped,
        "dtype": args.dtype,
        "keep_norms_f32": not args.all_lowp,
        "safetensors_path": str(args.out),
        "safetensors_bytes": len(blob),
        "safetensors_sha256": sha256_file(args.out),
        "output_path": str(final_path),
        "output_bytes": final_bytes,
        "output_sha256": sha256_file(final_path),
        "saved_percent": round((1.0 - final_bytes / raw_bytes) * 100.0, 2) if raw_bytes else 0.0,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
