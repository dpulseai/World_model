"""
pipelines.world_model.exr_io
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Pure-Python OpenEXR single-channel depth reader & writer.
Supports reading ZIP-compressed (compression=3) and uncompressed (compression=0)
HALF (float16) and FLOAT (float32) scanline EXRs (such as World Labs Viewfinder
depth exports) without requiring native OpenEXR C++ bindings on Windows.
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path
import numpy as np

EXR_MAGIC = 20000630
COMPRESSION_NONE = 0
COMPRESSION_ZIPS = 2
COMPRESSION_ZIP = 3

PIXEL_UINT = 0
PIXEL_HALF = 1
PIXEL_FLOAT = 2


def _read_cstring(buf: bytes, offset: int) -> tuple[str, int]:
    end = buf.index(b"\x00", offset)
    return buf[offset:end].decode("ascii", errors="replace"), end + 1


def _undo_exr_predictor(raw: bytes) -> bytes:
    """Undo OpenEXR horizontal byte-difference predictor and byte interleaving."""
    arr = np.frombuffer(raw, dtype=np.uint8).copy()
    # 1. Undo delta predictor: t[i] = (t[i-1] + t[i] - 128) & 0xff
    # Vectorized prefix sum mod 256:
    if len(arr) > 1:
        # Stepwise: d[0] stays, d[1:] -= 128, then cumsum mod 256
        deltas = arr.astype(np.int32)
        deltas[1:] -= 128
        arr = (np.cumsum(deltas) & 0xFF).astype(np.uint8)
    # 2. De-interleave even/odd halves
    half = (len(arr) + 1) // 2
    out = np.empty_like(arr)
    out[0::2] = arr[:half]
    out[1::2] = arr[half:]
    return out.tobytes()


def read_exr_depth(source: bytes | str | Path) -> np.ndarray:
    """
    Read a single-channel (e.g. 'Y' or 'Z') scanline OpenEXR depth map into a
    float32 numpy array of shape (H, W).
    """
    buf = Path(source).read_bytes() if not isinstance(source, (bytes, bytearray)) else bytes(source)
    magic, version = struct.unpack_from("<II", buf, 0)
    if magic != EXR_MAGIC:
        raise ValueError(f"Not an OpenEXR file (magic={magic})")

    pos = 8
    headers: dict[str, tuple[str, bytes]] = {}
    while pos < len(buf):
        if buf[pos] == 0:
            pos += 1
            break
        name, pos = _read_cstring(buf, pos)
        atype, pos = _read_cstring(buf, pos)
        size = struct.unpack_from("<I", buf, pos)[0]
        pos += 4
        val = buf[pos : pos + size]
        pos += size
        headers[name] = (atype, val)

    # Parse dataWindow
    x_min, y_min, x_max, y_max = struct.unpack("<iiii", headers["dataWindow"][1])
    width = x_max - x_min + 1
    height = y_max - y_min + 1
    compression = headers["compression"][1][0]

    # Parse chlist (first channel)
    ch_bytes = headers["channels"][1]
    ch_name, ch_pos = _read_cstring(ch_bytes, 0)
    pixel_type = struct.unpack_from("<i", ch_bytes, ch_pos)[0]
    bytes_per_px = 2 if pixel_type == PIXEL_HALF else 4
    np_dtype = np.float16 if pixel_type == PIXEL_HALF else np.float32

    lines_per_block = 16 if compression == COMPRESSION_ZIP else 1
    num_blocks = (height + lines_per_block - 1) // lines_per_block
    offsets = struct.unpack_from(f"<{num_blocks}Q", buf, pos)

    depth = np.zeros((height, width), dtype=np.float32)
    for b_idx, off in enumerate(offsets):
        y_start, packed_size = struct.unpack_from("<ii", buf, off)
        payload = buf[off + 8 : off + 8 + packed_size]
        rows_in_block = min(lines_per_block, height - (y_start - y_min))
        expected_bytes = rows_in_block * width * bytes_per_px

        if compression == COMPRESSION_NONE:
            raw = payload
        elif compression in (COMPRESSION_ZIP, COMPRESSION_ZIPS):
            if len(payload) == expected_bytes:
                raw = payload
            else:
                decompressed = zlib.decompress(payload)
                raw = _undo_exr_predictor(decompressed)
        else:
            raise NotImplementedError(f"Unsupported EXR compression={compression}")

        block_arr = np.frombuffer(raw, dtype=np_dtype).reshape((rows_in_block, width)).astype(np.float32)
        y_rel = y_start - y_min
        depth[y_rel : y_rel + rows_in_block, :] = block_arr

    return depth


def write_exr_depth(depth: np.ndarray, dest: str | Path | None = None) -> bytes:
    """
    Write a (H, W) float32 depth array as a valid uncompressed FLOAT ('Y') OpenEXR.
    Returns the raw EXR bytes and optionally writes to `dest`.
    """
    arr = np.asarray(depth, dtype=np.float32)
    height, width = arr.shape

    def attr(name: str, atype: str, val: bytes) -> bytes:
        return name.encode("ascii") + b"\x00" + atype.encode("ascii") + b"\x00" + struct.pack("<I", len(val)) + val

    chlist = b"Y\x00" + struct.pack("<iiii", PIXEL_FLOAT, 0, 1, 1) + b"\x00"
    header = bytearray()
    header += struct.pack("<II", EXR_MAGIC, 2)
    header += attr("channels", "chlist", chlist)
    header += attr("compression", "compression", bytes([COMPRESSION_NONE]))
    box = struct.pack("<iiii", 0, 0, width - 1, height - 1)
    header += attr("dataWindow", "box2i", box)
    header += attr("displayWindow", "box2i", box)
    header += attr("lineOrder", "lineOrder", b"\x00")
    header += attr("pixelAspectRatio", "float", struct.pack("<f", 1.0))
    header += attr("screenWindowCenter", "v2f", struct.pack("<ff", 0.0, 0.0))
    header += attr("screenWindowWidth", "float", struct.pack("<f", 1.0))
    header += b"\x00"

    row_bytes = width * 4
    offset_table_start = len(header)
    data_start = offset_table_start + height * 8
    offsets = [data_start + y * (8 + row_bytes) for y in range(height)]

    out = bytearray(header)
    out += struct.pack(f"<{height}Q", *offsets)
    for y in range(height):
        out += struct.pack("<ii", y, row_bytes)
        out += arr[y].tobytes()

    raw_bytes = bytes(out)
    if dest is not None:
        p = Path(dest)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(raw_bytes)
    return raw_bytes
