#!/usr/bin/env python3
"""
model_inspector.py — Safe, Zero-Copy LLM Model File Inspector & Non-Destructive Editor

Safely inspects, exports metadata from, samples raw tensor slices from, and
non-destructively edits metadata in LLM weight files without loading full tensor
payloads into RAM.

Supported Formats:
  - .safetensors : 8-byte uint64 LE header length + UTF-8 JSON header via struct/json
  - .gguf        : Sequential binary header parser (GGUF magic, version, KV metadata,
                   embedded tokenizer vocabulary, tensor descriptors)
  - .onnx        : Graph & metadata inspection via onnx.load(..., load_external_data=False)
  - .bin         : Safe PyTorch ZIP archive + pickletools bytecode disassembly (NEVER calls torch.load)

Minimal Dependencies:
  pip install numpy onnx gguf

Examples:
  python3 model_inspector.py --inspect model.safetensors
  python3 model_inspector.py --inspect model.gguf
  python3 model_inspector.py --dump-text model.gguf --out metadata_dump.json
  python3 model_inspector.py --sample-weights model.safetensors --layer model.embed_tokens.weight
  python3 model_inspector.py --edit-meta model.safetensors --key description --value "Edited locally" --out model_edited.safetensors
"""

from __future__ import annotations

import argparse
import io
import json
import math
import mmap
import os
import pickletools
import struct
import sys
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Optional, Sequence, Tuple

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

try:
    import onnx
except ImportError:
    onnx = None  # type: ignore[assignment]

try:
    import gguf as gguf_lib
except ImportError:
    gguf_lib = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Constants & Type Tables
# ---------------------------------------------------------------------------

STREAM_CHUNK_SIZE = 8 * 1024 * 1024  # 8 MiB streaming copy chunks

SAFETENSORS_DTYPE_BYTES: Dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E5M2": 1,
    "F8_E4M3": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}

# GGUF Metadata Value Types (GGML spec)
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

GGUF_SCALAR_STRUCT: Dict[int, str] = {
    GGUF_TYPE_UINT8: "<B",
    GGUF_TYPE_INT8: "<b",
    GGUF_TYPE_UINT16: "<H",
    GGUF_TYPE_INT16: "<h",
    GGUF_TYPE_UINT32: "<I",
    GGUF_TYPE_INT32: "<i",
    GGUF_TYPE_FLOAT32: "<f",
    GGUF_TYPE_BOOL: "<?",
    GGUF_TYPE_UINT64: "<Q",
    GGUF_TYPE_INT64: "<q",
    GGUF_TYPE_FLOAT64: "<d",
}

GGUF_TYPE_NAMES: Dict[int, str] = {
    GGUF_TYPE_UINT8: "UINT8",
    GGUF_TYPE_INT8: "INT8",
    GGUF_TYPE_UINT16: "UINT16",
    GGUF_TYPE_INT16: "INT16",
    GGUF_TYPE_UINT32: "UINT32",
    GGUF_TYPE_INT32: "INT32",
    GGUF_TYPE_FLOAT32: "FLOAT32",
    GGUF_TYPE_BOOL: "BOOL",
    GGUF_TYPE_STRING: "STRING",
    GGUF_TYPE_ARRAY: "ARRAY",
    GGUF_TYPE_UINT64: "UINT64",
    GGUF_TYPE_INT64: "INT64",
    GGUF_TYPE_FLOAT64: "FLOAT64",
}

# GGML Tensor Quantization / Element Types: id -> (name, block_size, bytes_per_block)
GGML_QUANT_TYPES: Dict[int, Tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
}

PYTORCH_STORAGE_TYPES: Dict[str, Tuple[str, int]] = {
    "FloatStorage": ("F32", 4),
    "DoubleStorage": ("F64", 8),
    "HalfStorage": ("F16", 2),
    "BFloat16Storage": ("BF16", 2),
    "ByteStorage": ("U8", 1),
    "CharStorage": ("I8", 1),
    "ShortStorage": ("I16", 2),
    "IntStorage": ("I32", 4),
    "LongStorage": ("I64", 8),
    "BoolStorage": ("BOOL", 1),
}

SAFE_PICKLE_GLOBALS = {
    ("collections", "OrderedDict"),
    ("torch._utils", "_rebuild_tensor_v2"),
    ("torch._utils", "_rebuild_tensor"),
    ("torch._utils", "_rebuild_parameter"),
    ("torch", "FloatStorage"),
    ("torch", "DoubleStorage"),
    ("torch", "HalfStorage"),
    ("torch", "BFloat16Storage"),
    ("torch", "ByteStorage"),
    ("torch", "CharStorage"),
    ("torch", "ShortStorage"),
    ("torch", "IntStorage"),
    ("torch", "LongStorage"),
    ("torch", "BoolStorage"),
    ("torch", "Size"),
    ("builtins", "slice"),
    ("builtins", "dict"),
    ("builtins", "list"),
    ("builtins", "tuple"),
}


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------

@dataclass
class TensorInfo:
    name: str
    dtype: str
    shape: List[int]
    byte_offset: int
    byte_length: int
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def num_params(self) -> int:
        if not self.shape:
            return 1
        return math.prod(self.shape)


@dataclass
class GGUFMetaEntry:
    key: str
    value_type: int
    value: Any
    array_elem_type: Optional[int] = None


# ---------------------------------------------------------------------------
# Numeric Decoding Helpers
# ---------------------------------------------------------------------------

def _fp16_to_float(bits: int) -> float:
    return struct.unpack("<e", struct.pack("<H", bits))[0]


def _bf16_to_float(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits << 16))[0]


def decode_numeric_values(raw: bytes, dtype: str, count: int = 20) -> List[float]:
    """Decode up to `count` numerical values from a raw byte slice."""
    dtype_upper = dtype.upper()
    values: List[float] = []

    if dtype_upper == "F32":
        n = min(count, len(raw) // 4)
        values = list(struct.unpack(f"<{n}f", raw[: n * 4]))
    elif dtype_upper == "F64":
        n = min(count, len(raw) // 8)
        values = list(struct.unpack(f"<{n}d", raw[: n * 8]))
    elif dtype_upper == "F16":
        n = min(count, len(raw) // 2)
        values = list(struct.unpack(f"<{n}e", raw[: n * 2]))
    elif dtype_upper == "BF16":
        n = min(count, len(raw) // 2)
        u16s = struct.unpack(f"<{n}H", raw[: n * 2])
        values = [_bf16_to_float(u) for u in u16s]
    elif dtype_upper == "I8":
        n = min(count, len(raw))
        values = [float(x) for x in struct.unpack(f"<{n}b", raw[:n])]
    elif dtype_upper in ("U8", "BOOL"):
        n = min(count, len(raw))
        values = [float(x) for x in struct.unpack(f"<{n}B", raw[:n])]
    elif dtype_upper == "I16":
        n = min(count, len(raw) // 2)
        values = [float(x) for x in struct.unpack(f"<{n}h", raw[: n * 2])]
    elif dtype_upper == "U16":
        n = min(count, len(raw) // 2)
        values = [float(x) for x in struct.unpack(f"<{n}H", raw[: n * 2])]
    elif dtype_upper == "I32":
        n = min(count, len(raw) // 4)
        values = [float(x) for x in struct.unpack(f"<{n}i", raw[: n * 4])]
    elif dtype_upper == "U32":
        n = min(count, len(raw) // 4)
        values = [float(x) for x in struct.unpack(f"<{n}I", raw[: n * 4])]
    elif dtype_upper == "I64":
        n = min(count, len(raw) // 8)
        values = [float(x) for x in struct.unpack(f"<{n}q", raw[: n * 8])]
    elif dtype_upper == "U64":
        n = min(count, len(raw) // 8)
        values = [float(x) for x in struct.unpack(f"<{n}Q", raw[: n * 8])]
    elif dtype_upper == "Q8_0":
        # Q8_0 block: 2-byte fp16 scale + 32 signed int8 quants (34 bytes per 32 values)
        offset = 0
        while len(values) < count and offset + 34 <= len(raw):
            scale = struct.unpack_from("<e", raw, offset)[0]
            quants = struct.unpack_from("<32b", raw, offset + 2)
            for q in quants:
                if len(values) >= count:
                    break
                values.append(float(q) * float(scale))
            offset += 34
    elif dtype_upper == "Q4_0":
        # Q4_0 block: 2-byte fp16 scale + 16 packed bytes (32 4-bit unsigned values - 8)
        offset = 0
        while len(values) < count and offset + 18 <= len(raw):
            scale = struct.unpack_from("<e", raw, offset)[0]
            packed = raw[offset + 2 : offset + 18]
            lows = [((b & 0x0F) - 8) * float(scale) for b in packed]
            highs = [(((b >> 4) & 0x0F) - 8) * float(scale) for b in packed]
            for v in lows + highs:
                if len(values) >= count:
                    break
                values.append(v)
            offset += 18
    elif dtype_upper == "Q4_1":
        # Q4_1 block: fp16 scale + fp16 min + 16 packed bytes
        offset = 0
        while len(values) < count and offset + 20 <= len(raw):
            scale, min_val = struct.unpack_from("<ee", raw, offset)
            packed = raw[offset + 4 : offset + 20]
            lows = [(b & 0x0F) * float(scale) + float(min_val) for b in packed]
            highs = [((b >> 4) & 0x0F) * float(scale) + float(min_val) for b in packed]
            for v in lows + highs:
                if len(values) >= count:
                    break
                values.append(v)
            offset += 20
    else:
        raise ValueError(
            f"Unsupported dtype '{dtype}' for direct raw sampling. "
            f"Raw hex preview: {raw[:32].hex()}"
        )
    return values


def format_param_count(n: int) -> str:
    if n >= 1_000_000_000:
        return f"{n:,} ({n / 1e9:.2f}B)"
    if n >= 1_000_000:
        return f"{n:,} ({n / 1e6:.2f}M)"
    if n >= 1_000:
        return f"{n:,} ({n / 1e3:.2f}K)"
    return f"{n:,}"


def format_bytes(size: int) -> str:
    units = ["B", "KiB", "MiB", "GiB", "TiB"]
    val = float(size)
    for unit in units:
        if val < 1024.0 or unit == units[-1]:
            return f"{val:.2f} {unit}" if unit != "B" else f"{int(val)} B"
        val /= 1024.0
    return f"{size} B"


# ---------------------------------------------------------------------------
# 1. Safetensors Header-Only Parser & Non-Destructive Editor
# ---------------------------------------------------------------------------

def parse_safetensors_header(filepath: str) -> Dict[str, Any]:
    """Read ONLY the 8-byte header length and UTF-8 JSON header from a .safetensors file."""
    file_size = os.path.getsize(filepath)
    if file_size < 8:
        raise ValueError("Invalid .safetensors file: smaller than 8 bytes.")

    with open(filepath, "rb") as f:
        header_len_bytes = f.read(8)
        (header_len,) = struct.unpack("<Q", header_len_bytes)
        if header_len == 0 or 8 + header_len > file_size:
            raise ValueError(
                f"Corrupted .safetensors header length ({header_len} bytes) for file size {file_size}."
            )
        header_raw = f.read(header_len)

    header_json = json.loads(header_raw.decode("utf-8"))
    metadata = dict(header_json.get("__metadata__", {}))
    data_start = 8 + header_len

    tensors: List[TensorInfo] = []
    for key, val in header_json.items():
        if key == "__metadata__":
            continue
        start, end = val["data_offsets"]
        tensors.append(
            TensorInfo(
                name=key,
                dtype=str(val["dtype"]),
                shape=[int(d) for d in val["shape"]],
                byte_offset=data_start + int(start),
                byte_length=int(end) - int(start),
                extra={"relative_offsets": [int(start), int(end)]},
            )
        )

    return {
        "format": "safetensors",
        "version": "1.0",
        "file_size": file_size,
        "header_length": header_len,
        "data_start": data_start,
        "metadata": metadata,
        "raw_header": header_json,
        "tensors": tensors,
    }


def sample_safetensors_weights(filepath: str, layer_name: str, count: int = 20) -> Dict[str, Any]:
    parsed = parse_safetensors_header(filepath)
    tensor = next((t for t in parsed["tensors"] if t.name == layer_name), None)
    if tensor is None:
        available = [t.name for t in parsed["tensors"][:10]]
        raise KeyError(
            f"Layer '{layer_name}' not found. Sample available layers: {available}"
        )

    elem_size = SAFETENSORS_DTYPE_BYTES.get(tensor.dtype.upper(), 4)
    bytes_to_read = min(tensor.byte_length, count * elem_size)

    with open(filepath, "rb") as f:
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            raw = mm[tensor.byte_offset : tensor.byte_offset + bytes_to_read]

    values = decode_numeric_values(raw, tensor.dtype, count=count)
    return {
        "layer": tensor.name,
        "dtype": tensor.dtype,
        "shape": tensor.shape,
        "byte_offset": tensor.byte_offset,
        "bytes_read": len(raw),
        "raw_hex": raw[:32].hex(),
        "values": values,
    }


def edit_safetensors_metadata(filepath: str, key: str, value: str, out_path: str) -> Dict[str, Any]:
    """Non-destructively clone .safetensors with updated __metadata__ key and recalculated header length."""
    if os.path.abspath(filepath) == os.path.abspath(out_path):
        raise ValueError("Refusing to overwrite original file in place. Choose a different --out path.")

    parsed = parse_safetensors_header(filepath)
    new_header = dict(parsed["raw_header"])
    meta = dict(new_header.get("__metadata__", {}))
    old_val = meta.get(key)
    meta[key] = str(value)
    new_header["__metadata__"] = meta

    # Preserve relative tensor offsets (which are relative to 8 + new_header_len)
    new_header_bytes = json.dumps(new_header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    # Pad JSON header with trailing spaces to 8-byte alignment for zero-copy mmap alignment
    pad_len = (8 - (len(new_header_bytes) % 8)) % 8
    new_header_bytes += b" " * pad_len

    old_data_start = parsed["data_start"]
    new_data_start = 8 + len(new_header_bytes)
    payload_bytes = parsed["file_size"] - old_data_start

    with open(filepath, "rb") as src, open(out_path, "wb") as dst:
        dst.write(struct.pack("<Q", len(new_header_bytes)))
        dst.write(new_header_bytes)
        src.seek(old_data_start)
        remaining = payload_bytes
        while remaining > 0:
            chunk = src.read(min(STREAM_CHUNK_SIZE, remaining))
            if not chunk:
                break
            dst.write(chunk)
            remaining -= len(chunk)

    return {
        "format": "safetensors",
        "key": key,
        "old_value": old_val,
        "new_value": str(value),
        "old_header_length": parsed["header_length"],
        "new_header_length": len(new_header_bytes),
        "old_data_start": old_data_start,
        "new_data_start": new_data_start,
        "payload_bytes_copied": payload_bytes,
        "output_path": out_path,
    }


# ---------------------------------------------------------------------------
# 2. GGUF Sequential Binary Header Parser & Non-Destructive Editor
# ---------------------------------------------------------------------------

def _read_exact(f: BinaryIO, n: int) -> bytes:
    buf = f.read(n)
    if len(buf) != n:
        raise EOFError(f"Unexpected EOF while reading {n} bytes (got {len(buf)}).")
    return buf


def _gguf_read_string(f: BinaryIO) -> str:
    (length,) = struct.unpack("<Q", _read_exact(f, 8))
    if length > 256 * 1024 * 1024:
        raise ValueError(f"Unreasonable GGUF string length: {length}")
    return _read_exact(f, length).decode("utf-8", errors="replace")


def _gguf_write_string(buf: io.BytesIO, text: str) -> None:
    encoded = text.encode("utf-8")
    buf.write(struct.pack("<Q", len(encoded)))
    buf.write(encoded)


def _gguf_read_value(f: BinaryIO, val_type: int) -> Tuple[Any, Optional[int]]:
    if val_type in GGUF_SCALAR_STRUCT:
        fmt = GGUF_SCALAR_STRUCT[val_type]
        return struct.unpack(fmt, _read_exact(f, struct.calcsize(fmt)))[0], None
    if val_type == GGUF_TYPE_STRING:
        return _gguf_read_string(f), None
    if val_type == GGUF_TYPE_ARRAY:
        elem_type, count = struct.unpack("<IQ", _read_exact(f, 12))
        if elem_type in GGUF_SCALAR_STRUCT:
            fmt = GGUF_SCALAR_STRUCT[elem_type]
            item_size = struct.calcsize(fmt)
            raw = _read_exact(f, item_size * count)
            if count == 0:
                return [], elem_type
            return list(struct.unpack(f"<{count}{fmt[1:]}", raw)), elem_type
        items: List[Any] = []
        for _ in range(count):
            item, _ = _gguf_read_value(f, elem_type)
            items.append(item)
        return items, elem_type
    raise ValueError(f"Unknown GGUF metadata value type ID: {val_type}")


def _gguf_write_value(
    buf: io.BytesIO, val_type: int, value: Any, array_elem_type: Optional[int] = None
) -> None:
    if val_type in GGUF_SCALAR_STRUCT:
        buf.write(struct.pack(GGUF_SCALAR_STRUCT[val_type], value))
    elif val_type == GGUF_TYPE_STRING:
        _gguf_write_string(buf, str(value))
    elif val_type == GGUF_TYPE_ARRAY:
        assert array_elem_type is not None
        buf.write(struct.pack("<IQ", array_elem_type, len(value)))
        if array_elem_type in GGUF_SCALAR_STRUCT:
            fmt = GGUF_SCALAR_STRUCT[array_elem_type]
            if len(value) > 0:
                buf.write(struct.pack(f"<{len(value)}{fmt[1:]}", *value))
        else:
            for item in value:
                _gguf_write_value(buf, array_elem_type, item)
    else:
        raise ValueError(f"Cannot serialize GGUF value type ID: {val_type}")


def _align_offset(offset: int, alignment: int) -> int:
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


def parse_gguf_header(filepath: str) -> Dict[str, Any]:
    """Parse GGUF magic, version, KV metadata, tokenizer tokens, and tensor info sequentially."""
    file_size = os.path.getsize(filepath)
    with open(filepath, "rb") as f:
        magic = _read_exact(f, 4)
        if magic != b"GGUF":
            raise ValueError(f"Invalid GGUF magic bytes: {magic!r} (expected b'GGUF').")

        (version,) = struct.unpack("<I", _read_exact(f, 4))
        if version not in (1, 2, 3):
            raise ValueError(f"Unsupported GGUF version: {version}")

        if version == 1:
            tensor_count, kv_count = struct.unpack("<II", _read_exact(f, 8))
        else:
            tensor_count, kv_count = struct.unpack("<QQ", _read_exact(f, 16))

        kv_entries: List[GGUFMetaEntry] = []
        metadata: Dict[str, Any] = {}

        for _ in range(kv_count):
            key = _gguf_read_string(f)
            (val_type,) = struct.unpack("<I", _read_exact(f, 4))
            val, elem_type = _gguf_read_value(f, val_type)
            kv_entries.append(
                GGUFMetaEntry(key=key, value_type=val_type, value=val, array_elem_type=elem_type)
            )
            metadata[key] = val

        raw_tensors: List[Tuple[str, List[int], int, int]] = []
        for _ in range(tensor_count):
            name = _gguf_read_string(f)
            (n_dims,) = struct.unpack("<I", _read_exact(f, 4))
            dims = list(struct.unpack(f"<{n_dims}Q", _read_exact(f, 8 * n_dims)))
            (ggml_type_id,) = struct.unpack("<I", _read_exact(f, 4))
            (rel_offset,) = struct.unpack("<Q", _read_exact(f, 8))
            raw_tensors.append((name, dims, ggml_type_id, rel_offset))

        header_end = f.tell()

    alignment = int(metadata.get("general.alignment", 32))
    data_start = _align_offset(header_end, alignment)

    tensors: List[TensorInfo] = []
    for name, dims, ggml_type_id, rel_offset in raw_tensors:
        type_name, block_size, bytes_per_block = GGML_QUANT_TYPES.get(
            ggml_type_id, (f"GGML_{ggml_type_id}", 1, 4)
        )
        n_elements = math.prod(dims) if dims else 1
        n_blocks = math.ceil(n_elements / block_size)
        byte_len = n_blocks * bytes_per_block
        tensors.append(
            TensorInfo(
                name=name,
                dtype=type_name,
                shape=dims,
                byte_offset=data_start + rel_offset,
                byte_length=byte_len,
                extra={"ggml_type_id": ggml_type_id, "relative_offset": rel_offset},
            )
        )

    return {
        "format": "gguf",
        "version": str(version),
        "file_size": file_size,
        "header_length": header_end,
        "alignment": alignment,
        "data_start": data_start,
        "tensor_count": tensor_count,
        "kv_count": kv_count,
        "kv_entries": kv_entries,
        "metadata": metadata,
        "tensors": tensors,
    }


def sample_gguf_weights(filepath: str, layer_name: str, count: int = 20) -> Dict[str, Any]:
    parsed = parse_gguf_header(filepath)
    tensor = next((t for t in parsed["tensors"] if t.name == layer_name), None)
    if tensor is None:
        available = [t.name for t in parsed["tensors"][:10]]
        raise KeyError(
            f"Layer '{layer_name}' not found in GGUF. Sample available layers: {available}"
        )

    type_id = tensor.extra["ggml_type_id"]
    _, block_size, bytes_per_block = GGML_QUANT_TYPES.get(type_id, (tensor.dtype, 1, 4))
    blocks_needed = max(1, math.ceil(count / block_size))
    bytes_to_read = min(tensor.byte_length, blocks_needed * bytes_per_block)

    with open(filepath, "rb") as f:
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            raw = mm[tensor.byte_offset : tensor.byte_offset + bytes_to_read]

    values = decode_numeric_values(raw, tensor.dtype, count=count)
    return {
        "layer": tensor.name,
        "dtype": tensor.dtype,
        "shape": tensor.shape,
        "byte_offset": tensor.byte_offset,
        "bytes_read": len(raw),
        "raw_hex": raw[:32].hex(),
        "values": values,
    }


def _coerce_gguf_value(value_str: str, existing: Optional[GGUFMetaEntry]) -> Tuple[int, Any, Optional[int]]:
    if existing is not None:
        t = existing.value_type
        if t == GGUF_TYPE_STRING:
            return t, value_str, None
        if t == GGUF_TYPE_BOOL:
            return t, value_str.strip().lower() in ("true", "1", "yes"), None
        if t in (GGUF_TYPE_UINT8, GGUF_TYPE_INT8, GGUF_TYPE_UINT16, GGUF_TYPE_INT16,
                 GGUF_TYPE_UINT32, GGUF_TYPE_INT32, GGUF_TYPE_UINT64, GGUF_TYPE_INT64):
            return t, int(value_str), None
        if t in (GGUF_TYPE_FLOAT32, GGUF_TYPE_FLOAT64):
            return t, float(value_str), None
        if t == GGUF_TYPE_ARRAY:
            parsed_arr = json.loads(value_str)
            if not isinstance(parsed_arr, list):
                raise ValueError(f"Key '{existing.key}' expects a JSON array value.")
            return t, parsed_arr, existing.array_elem_type
    # New key: default to UTF-8 string
    return GGUF_TYPE_STRING, value_str, None


def edit_gguf_metadata(filepath: str, key: str, value: str, out_path: str) -> Dict[str, Any]:
    """Non-destructively clone a GGUF file with updated metadata and recalculated alignment padding."""
    if os.path.abspath(filepath) == os.path.abspath(out_path):
        raise ValueError("Refusing to overwrite original file in place. Choose a different --out path.")

    parsed = parse_gguf_header(filepath)
    version = int(parsed["version"])
    if version < 2:
        raise ValueError("Non-destructive GGUF editing requires GGUF v2 or v3.")

    kv_entries: List[GGUFMetaEntry] = list(parsed["kv_entries"])
    existing_idx = next((i for i, e in enumerate(kv_entries) if e.key == key), None)
    existing = kv_entries[existing_idx] if existing_idx is not None else None
    old_val = existing.value if existing is not None else None

    new_type, coerced_val, elem_type = _coerce_gguf_value(value, existing)
    new_entry = GGUFMetaEntry(key=key, value_type=new_type, value=coerced_val, array_elem_type=elem_type)
    if existing_idx is not None:
        kv_entries[existing_idx] = new_entry
    else:
        kv_entries.append(new_entry)

    # Re-serialize header + tensor info descriptors
    header_buf = io.BytesIO()
    header_buf.write(b"GGUF")
    header_buf.write(struct.pack("<IQQ", version, len(parsed["tensors"]), len(kv_entries)))

    for entry in kv_entries:
        _gguf_write_string(header_buf, entry.key)
        header_buf.write(struct.pack("<I", entry.value_type))
        _gguf_write_value(header_buf, entry.value_type, entry.value, entry.array_elem_type)

    # Tensor relative offsets remain aligned to `general.alignment` relative to `new_data_start`
    for tensor in parsed["tensors"]:
        _gguf_write_string(header_buf, tensor.name)
        header_buf.write(struct.pack("<I", len(tensor.shape)))
        header_buf.write(struct.pack(f"<{len(tensor.shape)}Q", *tensor.shape))
        header_buf.write(struct.pack("<I", tensor.extra["ggml_type_id"]))
        header_buf.write(struct.pack("<Q", tensor.extra["relative_offset"]))

    raw_header_bytes = header_buf.getvalue()
    alignment = int(
        next((e.value for e in kv_entries if e.key == "general.alignment"), parsed["alignment"])
    )
    new_data_start = _align_offset(len(raw_header_bytes), alignment)
    padding = b"\x00" * (new_data_start - len(raw_header_bytes))

    old_data_start = parsed["data_start"]
    payload_bytes = parsed["file_size"] - old_data_start

    with open(filepath, "rb") as src, open(out_path, "wb") as dst:
        dst.write(raw_header_bytes)
        dst.write(padding)
        src.seek(old_data_start)
        remaining = payload_bytes
        while remaining > 0:
            chunk = src.read(min(STREAM_CHUNK_SIZE, remaining))
            if not chunk:
                break
            dst.write(chunk)
            remaining -= len(chunk)

    return {
        "format": f"gguf v{version}",
        "key": key,
        "old_value": old_val,
        "new_value": coerced_val,
        "old_header_length": parsed["header_length"],
        "new_header_length": len(raw_header_bytes),
        "alignment": alignment,
        "old_data_start": old_data_start,
        "new_data_start": new_data_start,
        "payload_bytes_copied": payload_bytes,
        "output_path": out_path,
    }


# ---------------------------------------------------------------------------
# 3. ONNX Inspector (load_external_data=False)
# ---------------------------------------------------------------------------

ONNX_DTYPE_MAP: Dict[int, str] = {
    1: "F32",
    2: "U8",
    3: "I8",
    4: "U16",
    5: "I16",
    6: "I32",
    7: "I64",
    9: "BOOL",
    10: "F16",
    11: "F64",
    12: "U32",
    13: "U64",
    16: "BF16",
}


def parse_onnx_model(filepath: str) -> Dict[str, Any]:
    """Inspect ONNX model metadata, opset, graph inputs/outputs, nodes, and initializers."""
    if onnx is None:
        raise RuntimeError(
            "The 'onnx' package is required to inspect .onnx files. Install via: pip install onnx"
        )

    model = onnx.load(filepath, load_external_data=False)
    graph = model.graph

    metadata = {prop.key: prop.value for prop in model.metadata_props}
    opsets = [
        {"domain": op.domain or "ai.onnx", "version": int(op.version)}
        for op in model.opset_import
    ]

    def _describe_value_info(vi: Any) -> Dict[str, Any]:
        dims: List[Any] = []
        elem_type = "UNKNOWN"
        if vi.type.HasField("tensor_type"):
            tt = vi.type.tensor_type
            elem_type = ONNX_DTYPE_MAP.get(tt.elem_type, f"ONNX_{tt.elem_type}")
            for d in tt.shape.dim:
                if d.HasField("dim_value"):
                    dims.append(int(d.dim_value))
                elif d.HasField("dim_param"):
                    dims.append(d.dim_param)
                else:
                    dims.append("?")
        return {"name": vi.name, "dtype": elem_type, "shape": dims}

    inputs = [_describe_value_info(vi) for vi in graph.input]
    outputs = [_describe_value_info(vi) for vi in graph.output]
    nodes = [
        {
            "name": node.name or f"{node.op_type}_{idx}",
            "op_type": node.op_type,
            "inputs": list(node.input),
            "outputs": list(node.output),
        }
        for idx, node in enumerate(graph.node)
    ]

    tensors: List[TensorInfo] = []
    for init in graph.initializer:
        dtype = ONNX_DTYPE_MAP.get(init.data_type, f"ONNX_{init.data_type}")
        shape = [int(d) for d in init.dims]
        byte_len = len(init.raw_data) if init.raw_data else math.prod(shape or [1]) * SAFETENSORS_DTYPE_BYTES.get(dtype, 4)
        tensors.append(
            TensorInfo(
                name=init.name,
                dtype=dtype,
                shape=shape,
                byte_offset=0,
                byte_length=byte_len,
                extra={"external_data": len(init.external_data) > 0},
            )
        )

    return {
        "format": "onnx",
        "version": f"IR v{model.ir_version}",
        "file_size": os.path.getsize(filepath),
        "producer": f"{model.producer_name} {model.producer_version}".strip(),
        "graph_name": graph.name,
        "opsets": opsets,
        "metadata": metadata,
        "inputs": inputs,
        "outputs": outputs,
        "nodes": nodes,
        "tensors": tensors,
    }


def sample_onnx_weights(filepath: str, layer_name: str, count: int = 20) -> Dict[str, Any]:
    if onnx is None:
        raise RuntimeError("Install onnx via: pip install onnx")
    model = onnx.load(filepath, load_external_data=False)
    init = next((t for t in model.graph.initializer if t.name == layer_name), None)
    if init is None:
        available = [t.name for t in model.graph.initializer[:10]]
        raise KeyError(f"Initializer '{layer_name}' not found. Available: {available}")

    dtype = ONNX_DTYPE_MAP.get(init.data_type, f"ONNX_{init.data_type}")
    shape = [int(d) for d in init.dims]

    if init.raw_data:
        values = decode_numeric_values(init.raw_data, dtype, count=count)
        raw_hex = init.raw_data[:32].hex()
    elif init.float_data:
        values = [float(x) for x in init.float_data[:count]]
        raw_hex = struct.pack(f"<{len(values)}f", *values)[:32].hex()
    elif init.int32_data:
        values = [float(x) for x in init.int32_data[:count]]
        raw_hex = struct.pack(f"<{len(values)}i", *[int(v) for v in values])[:32].hex()
    elif init.int64_data:
        values = [float(x) for x in init.int64_data[:count]]
        raw_hex = struct.pack(f"<{len(values)}q", *[int(v) for v in values])[:32].hex()
    elif init.double_data:
        values = [float(x) for x in init.double_data[:count]]
        raw_hex = struct.pack(f"<{len(values)}d", *values)[:32].hex()
    else:
        raise ValueError(
            f"Initializer '{layer_name}' uses external data or has no inline tensor buffer."
        )

    return {
        "layer": layer_name,
        "dtype": dtype,
        "shape": shape,
        "byte_offset": 0,
        "bytes_read": len(init.raw_data) if init.raw_data else len(values) * 4,
        "raw_hex": raw_hex,
        "values": values,
    }


# ---------------------------------------------------------------------------
# 4. Safe Legacy PyTorch (.bin) Disassembler (Zero Code Execution!)
# ---------------------------------------------------------------------------

def parse_pytorch_bin_safe(filepath: str) -> Dict[str, Any]:
    """
    Safely inspect a PyTorch .bin ZIP archive by disassembling data.pkl with pickletools.
    NEVER calls torch.load() or pickle.loads().
    """
    file_size = os.path.getsize(filepath)
    if not zipfile.is_zipfile(filepath):
        raise ValueError(
            "File is not a valid PyTorch ZIP archive. Legacy non-ZIP pickle files are refused for safety."
        )

    with zipfile.ZipFile(filepath, "r") as zf:
        members = zf.namelist()
        pkl_entry = next((m for m in members if m.endswith("data.pkl")), None)
        if pkl_entry is None:
            raise ValueError(f"ZIP archive does not contain a data.pkl entry. Members: {members[:10]}")
        pkl_bytes = zf.read(pkl_entry)
        zip_infos = {info.filename: info for info in zf.infolist()}

    prefix = pkl_entry[: -len("data.pkl")]
    ops = list(pickletools.genops(pkl_bytes))

    # Capture disassembly text for transparent audit
    dis_buf = io.StringIO()
    pickletools.dis(pkl_bytes, out=dis_buf)
    disassembly_lines = dis_buf.getvalue().splitlines()

    # Static abstract interpretation of pickle stack (zero code execution!)
    imported_globals: List[Tuple[str, str]] = []
    suspicious_globals: List[Tuple[str, str]] = []
    tensors: List[TensorInfo] = []

    stack: List[Any] = []
    memo: Dict[int, Any] = {}
    mark = object()

    def _pop_to_mark() -> List[Any]:
        items: List[Any] = []
        while stack:
            top = stack.pop()
            if top is mark:
                break
            items.append(top)
        items.reverse()
        return items

    for opcode, arg, pos in ops:
        name = opcode.name
        if name == "PROTO":
            continue
        elif name == "FRAME":
            continue
        elif name in ("SHORT_BINUNICODE", "BINUNICODE", "UNICODE", "BINSTRING", "STRING", "SHORT_BINSTRING"):
            stack.append(arg)
        elif name in ("BININT", "BININT1", "BININT2", "INT", "LONG", "LONG1", "LONG4", "BINFLOAT", "FLOAT"):
            stack.append(arg)
        elif name == "NONE":
            stack.append(None)
        elif name == "NEWTRUE":
            stack.append(True)
        elif name == "NEWFALSE":
            stack.append(False)
        elif name == "MARK":
            stack.append(mark)
        elif name == "EMPTY_DICT":
            stack.append({})
        elif name == "EMPTY_LIST":
            stack.append([])
        elif name == "EMPTY_TUPLE":
            stack.append(())
        elif name == "TUPLE":
            stack.append(tuple(_pop_to_mark()))
        elif name == "TUPLE1":
            a = stack.pop() if stack else None
            stack.append((a,))
        elif name == "TUPLE2":
            b = stack.pop() if stack else None
            a = stack.pop() if stack else None
            stack.append((a, b))
        elif name == "TUPLE3":
            c = stack.pop() if stack else None
            b = stack.pop() if stack else None
            a = stack.pop() if stack else None
            stack.append((a, b, c))
        elif name == "GLOBAL":
            mod, cls = str(arg).split(" ", 1)
            imported_globals.append((mod, cls))
            if (mod, cls) not in SAFE_PICKLE_GLOBALS:
                suspicious_globals.append((mod, cls))
            stack.append(("__GLOBAL__", mod, cls))
        elif name == "STACK_GLOBAL":
            cls = stack.pop() if stack else ""
            mod = stack.pop() if stack else ""
            imported_globals.append((str(mod), str(cls)))
            if (str(mod), str(cls)) not in SAFE_PICKLE_GLOBALS:
                suspicious_globals.append((str(mod), str(cls)))
            stack.append(("__GLOBAL__", str(mod), str(cls)))
        elif name == "BINPERSID":
            pid = stack.pop() if stack else None
            stack.append(("__PERSID__", pid))
        elif name in ("BINPUT", "LONG_BINPUT", "PUT"):
            if stack:
                memo[int(arg)] = stack[-1]
        elif name == "MEMOIZE":
            if stack:
                memo[len(memo)] = stack[-1]
        elif name in ("BINGET", "LONG_BINGET", "GET"):
            stack.append(memo.get(int(arg)))
        elif name == "REDUCE":
            args = stack.pop() if stack else ()
            func = stack.pop() if stack else None
            if (
                isinstance(func, tuple)
                and len(func) == 3
                and func[0] == "__GLOBAL__"
                and func[2] in ("_rebuild_tensor_v2", "_rebuild_tensor")
                and isinstance(args, tuple)
                and len(args) >= 3
            ):
                storage_ref = args[0]
                storage_offset = int(args[1]) if isinstance(args[1], int) else 0
                shape = [int(d) for d in args[2]] if isinstance(args[2], (tuple, list)) else []
                storage_type = "FloatStorage"
                storage_key = ""
                device = "cpu"
                if (
                    isinstance(storage_ref, tuple)
                    and len(storage_ref) == 2
                    and storage_ref[0] == "__PERSID__"
                    and isinstance(storage_ref[1], tuple)
                    and len(storage_ref[1]) >= 4
                ):
                    pid_tuple = storage_ref[1]
                    st_global = pid_tuple[1]
                    if isinstance(st_global, tuple) and len(st_global) == 3:
                        storage_type = str(st_global[2])
                    storage_key = str(pid_tuple[2])
                    device = str(pid_tuple[3])
                stack.append(
                    {
                        "__tensor__": True,
                        "storage_type": storage_type,
                        "storage_key": storage_key,
                        "storage_offset": storage_offset,
                        "shape": shape,
                        "device": device,
                    }
                )
            elif (
                isinstance(func, tuple)
                and len(func) == 3
                and func[0] == "__GLOBAL__"
                and func[2] == "OrderedDict"
            ):
                stack.append({})
            else:
                stack.append(("__CALL__", func, args))
        elif name == "SETITEM":
            val = stack.pop() if stack else None
            key = stack.pop() if stack else None
            target = stack[-1] if stack else None
            if isinstance(target, dict) and isinstance(key, str):
                target[key] = val
                if isinstance(val, dict) and val.get("__tensor__"):
                    dtype, elem_bytes = PYTORCH_STORAGE_TYPES.get(val["storage_type"], ("F32", 4))
                    n_elems = math.prod(val["shape"]) if val["shape"] else 1
                    member_name = f"{prefix}data/{val['storage_key']}"
                    zinfo = zip_infos.get(member_name)
                    tensors.append(
                        TensorInfo(
                            name=key,
                            dtype=dtype,
                            shape=val["shape"],
                            byte_offset=val["storage_offset"] * elem_bytes,
                            byte_length=n_elems * elem_bytes,
                            extra={
                                "storage_type": val["storage_type"],
                                "storage_key": val["storage_key"],
                                "zip_member": member_name,
                                "zip_compressed_size": zinfo.compress_size if zinfo else 0,
                                "device": val["device"],
                            },
                        )
                    )
        elif name == "SETITEMS":
            items = _pop_to_mark()
            target = stack[-1] if stack else None
            if isinstance(target, dict):
                for i in range(0, len(items) - 1, 2):
                    k, v = items[i], items[i + 1]
                    if isinstance(k, str):
                        target[k] = v
                        if isinstance(v, dict) and v.get("__tensor__"):
                            dtype, elem_bytes = PYTORCH_STORAGE_TYPES.get(v["storage_type"], ("F32", 4))
                            n_elems = math.prod(v["shape"]) if v["shape"] else 1
                            member_name = f"{prefix}data/{v['storage_key']}"
                            zinfo = zip_infos.get(member_name)
                            tensors.append(
                                TensorInfo(
                                    name=k,
                                    dtype=dtype,
                                    shape=v["shape"],
                                    byte_offset=v["storage_offset"] * elem_bytes,
                                    byte_length=n_elems * elem_bytes,
                                    extra={
                                        "storage_type": v["storage_type"],
                                        "storage_key": v["storage_key"],
                                        "zip_member": member_name,
                                        "zip_compressed_size": zinfo.compress_size if zinfo else 0,
                                        "device": v["device"],
                                    },
                                )
                            )
        elif name == "APPEND":
            val = stack.pop() if stack else None
            if stack and isinstance(stack[-1], list):
                stack[-1].append(val)
        elif name == "APPENDS":
            items = _pop_to_mark()
            if stack and isinstance(stack[-1], list):
                stack[-1].extend(items)
        elif name == "POP":
            if stack:
                stack.pop()
        elif name == "STOP":
            break

    return {
        "format": "pytorch-bin (safe pickle disassembly)",
        "version": "ZIP + Pickle",
        "file_size": file_size,
        "pickle_entry": pkl_entry,
        "zip_members": members,
        "opcode_count": len(ops),
        "imported_globals": sorted(set(imported_globals)),
        "suspicious_globals": sorted(set(suspicious_globals)),
        "disassembly_lines": disassembly_lines,
        "metadata": {
            "archive.pickle_entry": pkl_entry,
            "archive.member_count": len(members),
            "pickle.opcode_count": len(ops),
            "security.code_executed": False,
            "security.suspicious_globals": [f"{m}.{c}" for m, c in sorted(set(suspicious_globals))],
        },
        "tensors": tensors,
    }


def sample_pytorch_bin_weights(filepath: str, layer_name: str, count: int = 20) -> Dict[str, Any]:
    parsed = parse_pytorch_bin_safe(filepath)
    tensor = next((t for t in parsed["tensors"] if t.name == layer_name), None)
    if tensor is None:
        available = [t.name for t in parsed["tensors"][:10]]
        raise KeyError(
            f"Layer '{layer_name}' not found in PyTorch archive. Sample available: {available}"
        )

    zip_member = tensor.extra["zip_member"]
    elem_size = SAFETENSORS_DTYPE_BYTES.get(tensor.dtype.upper(), 4)
    bytes_to_read = min(tensor.byte_length, count * elem_size)

    with zipfile.ZipFile(filepath, "r") as zf:
        with zf.open(zip_member, "r") as entry_stream:
            if tensor.byte_offset > 0:
                entry_stream.read(tensor.byte_offset)
            raw = entry_stream.read(bytes_to_read)

    values = decode_numeric_values(raw, tensor.dtype, count=count)
    return {
        "layer": tensor.name,
        "dtype": tensor.dtype,
        "shape": tensor.shape,
        "byte_offset": tensor.byte_offset,
        "bytes_read": len(raw),
        "raw_hex": raw[:32].hex(),
        "values": values,
    }


# ---------------------------------------------------------------------------
# Format Dispatcher & CLI Operations
# ---------------------------------------------------------------------------

def detect_format(filepath: str) -> str:
    ext = Path(filepath).suffix.lower()
    if ext == ".safetensors":
        return "safetensors"
    if ext == ".gguf":
        return "gguf"
    if ext == ".onnx":
        return "onnx"
    if ext in (".bin", ".pt", ".pth"):
        return "pytorch-bin"

    # Magic-byte fallback
    with open(filepath, "rb") as f:
        head = f.read(4)
    if head == b"GGUF":
        return "gguf"
    if head[:2] == b"PK":
        return "pytorch-bin"
    raise ValueError(
        f"Unsupported model format for '{filepath}'. Supported: .safetensors, .gguf, .onnx, .bin"
    )


def inspect_model(filepath: str) -> Dict[str, Any]:
    fmt = detect_format(filepath)
    if fmt == "safetensors":
        return parse_safetensors_header(filepath)
    if fmt == "gguf":
        return parse_gguf_header(filepath)
    if fmt == "onnx":
        return parse_onnx_model(filepath)
    return parse_pytorch_bin_safe(filepath)


def print_inspection_summary(info: Dict[str, Any], filepath: str) -> None:
    tensors: List[TensorInfo] = info["tensors"]
    total_params = sum(t.num_params for t in tensors)
    dtype_counts: Dict[str, int] = {}
    for t in tensors:
        dtype_counts[t.dtype] = dtype_counts.get(t.dtype, 0) + 1

    print("=" * 76)
    print(f"MODEL INSPECTION REPORT: {os.path.basename(filepath)}")
    print("=" * 76)
    print(f"Format           : {info['format']} (version {info['version']})")
    print(f"File Size        : {format_bytes(info['file_size'])} ({info['file_size']:,} bytes)")
    if "header_length" in info:
        print(f"Header Size      : {format_bytes(info['header_length'])} (data starts @ byte {info['data_start']:,})")
    print(f"Total Tensors    : {len(tensors):,}")
    print(f"Total Parameters : {format_param_count(total_params)}")
    print(
        "Dtypes / Quants  : "
        + (", ".join(f"{k}: {v}" for k, v in sorted(dtype_counts.items())) or "none")
    )

    # Architecture & key metadata
    meta = info.get("metadata", {})
    print("\n--- Architecture & Key Metadata ---")
    if not meta:
        print("  (No metadata entries present)")
    else:
        shown = 0
        for k, v in meta.items():
            if isinstance(v, list) and len(v) > 8:
                preview = f"[array of {len(v):,} items; first 5: {v[:5]!r}]"
            else:
                preview = repr(v) if len(repr(v)) <= 120 else repr(v)[:117] + "..."
            print(f"  {k}: {preview}")
            shown += 1
            if shown >= 30:
                remaining = len(meta) - shown
                if remaining > 0:
                    print(f"  ... ({remaining} more metadata keys; use --dump-text to export all)")
                break

    if info["format"] == "onnx":
        print(f"\n--- ONNX Computation Graph ({info['graph_name'] or 'unnamed'}) ---")
        print(f"  Opsets  : {info['opsets']}")
        print(f"  Inputs  : {len(info['inputs'])}  |  Outputs: {len(info['outputs'])}  |  Nodes: {len(info['nodes'])}")
        for node in info["nodes"][:12]:
            print(f"  [{node['op_type']}] {node['name']}  ({', '.join(node['inputs'])}) -> ({', '.join(node['outputs'])})")

    if info["format"].startswith("pytorch-bin"):
        suspicious = info.get("suspicious_globals", [])
        print("\n--- Safe Pickle Security Audit (No Code Executed) ---")
        print(f"  Opcodes Disassembled : {info['opcode_count']:,}")
        print(f"  Imported Globals     : {len(info['imported_globals'])}")
        if suspicious:
            print(f"  WARNING Suspicious   : {[f'{m}.{c}' for m, c in suspicious]}")
        else:
            print("  Security Status      : Clean (only standard PyTorch/Python tensor globals found)")

    print("\n--- Sample Tensors / Layers (first 15) ---")
    for t in tensors[:15]:
        shape_str = "x".join(str(d) for d in t.shape) if t.shape else "scalar"
        print(
            f"  {t.name:<50}  {t.dtype:<8}  [{shape_str:<16}]  "
            f"{t.num_params:>12,} params  @ 0x{t.byte_offset:08x}"
        )
    if len(tensors) > 15:
        print(f"  ... ({len(tensors) - 15:,} more tensors; use --dump-text to export full inventory)")
    print("=" * 76)


def dump_model_text(filepath: str, out_path: str) -> None:
    info = inspect_model(filepath)
    serializable: Dict[str, Any] = {
        "file": os.path.basename(filepath),
        "format": info["format"],
        "version": info["version"],
        "file_size": info["file_size"],
        "header_length": info.get("header_length"),
        "data_start": info.get("data_start"),
        "total_parameters": sum(t.num_params for t in info["tensors"]),
        "metadata": info.get("metadata", {}),
        "tensors": [
            {
                "name": t.name,
                "dtype": t.dtype,
                "shape": t.shape,
                "num_params": t.num_params,
                "byte_offset": t.byte_offset,
                "byte_length": t.byte_length,
            }
            for t in info["tensors"]
        ],
    }

    if info["format"] == "onnx":
        serializable["opsets"] = info["opsets"]
        serializable["inputs"] = info["inputs"]
        serializable["outputs"] = info["outputs"]
        serializable["nodes"] = info["nodes"]
    elif info["format"].startswith("pytorch-bin"):
        serializable["imported_globals"] = [f"{m}.{c}" for m, c in info["imported_globals"]]
        serializable["suspicious_globals"] = [f"{m}.{c}" for m, c in info["suspicious_globals"]]
        serializable["pickle_disassembly"] = info["disassembly_lines"]

    out_ext = Path(out_path).suffix.lower()
    with open(out_path, "w", encoding="utf-8") as f:
        if out_ext == ".json":
            json.dump(serializable, f, indent=2, ensure_ascii=False)
        else:
            f.write(f"MODEL FULL TEXT DUMP: {os.path.basename(filepath)}\n")
            f.write(f"Format: {info['format']} (version {info['version']})\n")
            f.write(f"File Size: {info['file_size']:,} bytes\n")
            f.write(f"Total Parameters: {serializable['total_parameters']:,}\n\n")
            f.write("=== METADATA & EMBEDDED VOCABULARY ===\n")
            f.write(json.dumps(serializable["metadata"], indent=2, ensure_ascii=False))
            f.write("\n\n=== TENSOR INVENTORY ===\n")
            for t in serializable["tensors"]:
                f.write(
                    f"{t['name']}\t{t['dtype']}\t{t['shape']}\t"
                    f"offset={t['byte_offset']}\tlen={t['byte_length']}\n"
                )
            if "pickle_disassembly" in serializable:
                f.write("\n=== SAFE PICKLE DISASSEMBLY ===\n")
                f.write("\n".join(serializable["pickle_disassembly"]) + "\n")
            if "nodes" in serializable:
                f.write("\n=== ONNX GRAPH NODES ===\n")
                f.write(json.dumps(serializable["nodes"], indent=2, ensure_ascii=False) + "\n")

    print(f"Successfully exported full metadata and inventory to: {out_path}")


def sample_weights(filepath: str, layer_name: str, count: int = 20) -> None:
    fmt = detect_format(filepath)
    if fmt == "safetensors":
        result = sample_safetensors_weights(filepath, layer_name, count=count)
    elif fmt == "gguf":
        result = sample_gguf_weights(filepath, layer_name, count=count)
    elif fmt == "onnx":
        result = sample_onnx_weights(filepath, layer_name, count=count)
    else:
        result = sample_pytorch_bin_weights(filepath, layer_name, count=count)

    print(f"Layer       : {result['layer']}")
    print(f"Dtype/Quant : {result['dtype']}")
    print(f"Shape       : {result['shape']}")
    print(f"Byte Offset : 0x{result['byte_offset']:08x} ({result['byte_offset']:,})")
    print(f"Bytes Read  : {result['bytes_read']} bytes")
    print(f"Raw Hex     : {result['raw_hex']}")
    print(f"\nFirst {len(result['values'])} Decoded Numerical Values:")
    for idx, val in enumerate(result["values"]):
        print(f"  [{idx:02d}] {val:+.8f}")


def edit_metadata(filepath: str, key: str, value: str, out_path: str) -> None:
    fmt = detect_format(filepath)
    if fmt == "safetensors":
        report = edit_safetensors_metadata(filepath, key, value, out_path)
    elif fmt == "gguf":
        report = edit_gguf_metadata(filepath, key, value, out_path)
    else:
        raise ValueError(
            f"Non-destructive --edit-meta is supported for .safetensors and .gguf files (got {fmt})."
        )

    print("Non-destructive metadata clone complete:")
    print(json.dumps(report, indent=2, ensure_ascii=False))


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="model_inspector.py",
        description=(
            "Safely inspect, dump metadata from, sample weights from, and non-destructively "
            "edit LLM model files (.safetensors, .gguf, .onnx, .bin) without loading full tensors into RAM."
        ),
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--inspect",
        metavar="FILEPATH",
        help="Inspect header metadata, parameter count, quantization types, and layer sample.",
    )
    mode.add_argument(
        "--dump-text",
        metavar="FILEPATH",
        help="Export all human-readable metadata, headers, and embedded vocabulary (requires --out).",
    )
    mode.add_argument(
        "--sample-weights",
        metavar="FILEPATH",
        help="Read the first 20 raw numerical values of a single tensor from disk (requires --layer).",
    )
    mode.add_argument(
        "--edit-meta",
        metavar="FILEPATH",
        help="Non-destructively clone .safetensors or .gguf with an updated metadata key (requires --key, --value, --out).",
    )

    parser.add_argument("--out", metavar="OUTPATH", help="Output file path for --dump-text or --edit-meta.")
    parser.add_argument("--layer", metavar="LAYER_NAME", help="Exact tensor/layer name for --sample-weights.")
    parser.add_argument("--key", metavar="KEY", help="Metadata key to set or update for --edit-meta.")
    parser.add_argument("--value", metavar="VALUE", help="New metadata value for --edit-meta.")
    parser.add_argument(
        "--count",
        type=int,
        default=20,
        help="Number of weight values to sample with --sample-weights (default: 20).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        if args.inspect:
            info = inspect_model(args.inspect)
            print_inspection_summary(info, args.inspect)
        elif args.dump_text:
            if not args.out:
                parser.error("--dump-text requires --out <output.txt|output.json>")
            dump_model_text(args.dump_text, args.out)
        elif args.sample_weights:
            if not args.layer:
                parser.error("--sample-weights requires --layer <layer_name>")
            sample_weights(args.sample_weights, args.layer, count=args.count)
        elif args.edit_meta:
            if args.key is None or args.value is None or not args.out:
                parser.error("--edit-meta requires --key <k> --value <v> --out <new_filepath>")
            edit_metadata(args.edit_meta, args.key, args.value, args.out)
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
