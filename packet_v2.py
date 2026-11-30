"""SIITA v2 transmitted packet: quantized active measurements, encrypt-then-MAC.

Reviewer-driven corrections relative to crypto.py (v1):
  * fresh random 128-bit nonce per encryption; no plaintext digest anywhere;
  * only active measurements are serialized (no padded zeros);
  * counts, ratio map and quantizer scales are encrypted, not only authenticated;
  * HMAC-SHA256 tag covers header || nonce || ciphertext (encrypt-then-MAC),
    with separate derived keys for encryption and authentication;
  * fixed-size quantizer-scale table (`scale_rows`, authenticated), so a
    fixed-length packet's size depends only on rho, bits and the configuration;
  * the receiver conditions reconstruction on the realized ratios counts/n;
    the ratio map is only carried when explicitly requested (comparison runs);
  * the secret is a 256-bit key (32 bytes from the OS CSPRNG, stored as 64 hex
    characters). The v1 four-integer keys (~53 bits for 4-digit values) are
    not accepted by this format.

The primitives are the v1 ones: HMAC-SHA256 key derivation, the hyperchaotic
salt, SHAKE-256 keystream expansion and modular (cyclic) addition, here applied
byte-wise (mod 2^8) to the serialized payload.

Packet layout:  header (16 B, authenticated) | nonce (16 B) | ciphertext | tag (32 B)
"""

import hashlib
import hmac
import lzma
import secrets
import struct
import zlib
from pathlib import Path

import numpy as np
import torch

from .crypto import _hyperchaotic_salt

MAGIC = b"SIT2"
VERSION = 2
NONCE_BYTES = 16
TAG_BYTES = 32
HEADER = struct.Struct(">4sBHBBHBBHx")    # magic, version, image, block, bits, rho*1e4, coding, flags, scale_rows
CODINGS = {"none": 0, "zlib": 1, "lzma": 2}
FLAG_RATIO_MAP = 1                       # payload carries the float16 ratio map
LZMA_FILTERS = [{"id": lzma.FILTER_LZMA2, "preset": 9 | lzma.PRESET_EXTREME}]
KEY_BYTES = 32
# Public, documented test vector for reproducible experiments -- never use it to protect data.
TEST_KEY = hashlib.sha256(b"SIITA-v2 public test key - experiments only").digest()


class AuthenticationError(ValueError):
    pass


def generate_key():
    return secrets.token_bytes(KEY_BYTES)


def save_key(key, path):
    _check_key(key)
    Path(path).write_text(key.hex() + "\n", encoding="ascii")


def load_key(path):
    key = bytes.fromhex(Path(path).read_text(encoding="ascii").strip())
    _check_key(key)
    return key


def _check_key(key):
    if not isinstance(key, (bytes, bytearray)) or len(key) != KEY_BYTES:
        raise ValueError("SIITA v2 packets need a 256-bit (32-byte) key; v1 four-integer keys are not accepted")


def _subkey(key, purpose):
    _check_key(key)
    return hmac.new(bytes(key), b"SIITA-v2|" + purpose, hashlib.sha256).digest()


def _keystream(key, nonce, length):
    base = hmac.new(_subkey(key, b"enc"), nonce + b"|payload", hashlib.sha256).digest()
    seed = hashlib.sha256(base + _hyperchaotic_salt(base)).digest()
    return np.frombuffer(hashlib.shake_256(seed).digest(length), dtype=np.uint8)


def _tag(key, authenticated):
    return hmac.new(_subkey(key, b"mac"), authenticated, hashlib.sha256).digest()


# ---------------------------------------------------------------- quantization
def _active_layout(counts, n):
    """Boolean (blocks, n) mask of active rows plus the number of rows in use."""
    counts = counts.reshape(-1).cpu().numpy().astype(np.int64)
    mask = np.arange(n)[None, :] < counts[:, None]
    return counts, mask, int(counts.max())


def quantize(measurements, counts, bits):
    """Per-row symmetric uniform quantizer over the active values only.

    Values are ordered measurement-index-major (row m of every block, then
    row m+1), which groups similar magnitudes for the entropy coder.
    Returns (codes uint32, scales float16) with codes in [0, 2^bits).
    """
    x = measurements.detach().reshape(-1, measurements.shape[-1]).cpu().double().numpy()
    counts, mask, rows = _active_layout(counts, x.shape[1])
    levels = (1 << (bits - 1)) - 1
    scales = np.zeros(rows, dtype=np.float16)
    codes = []
    for m in range(rows):
        column = x[mask[:, m], m]
        peak = float(np.abs(column).max())
        scales[m] = np.float16(peak)
        if float(scales[m]) < peak:          # round the stored scale up so nothing clips
            scales[m] = np.nextafter(scales[m], np.float16(np.inf))
        scale = float(scales[m])
        if scale <= 0 or not np.isfinite(scale):
            scales[m] = 0
            q = np.zeros_like(column)
        else:
            q = np.clip(np.rint(column / scale * levels), -levels, levels)
        codes.append((q + levels).astype(np.uint32))
    return np.concatenate(codes) if codes else np.zeros(0, np.uint32), scales


def dequantize(codes, scales, counts, n, bits, like):
    counts, mask, rows = _active_layout(counts, n)
    levels = (1 << (bits - 1)) - 1
    out = np.zeros(mask.shape, dtype=np.float64)
    cursor = 0
    for m in range(rows):
        active = mask[:, m]
        size = int(active.sum())
        values = codes[cursor:cursor + size].astype(np.float64) - levels
        out[active, m] = values / levels * float(scales[m])
        cursor += size
    return torch.from_numpy(out).to(like.dtype).to(like.device).view_as(like)


def _pack_bits(codes, bits):
    shifts = np.arange(bits - 1, -1, -1, dtype=np.uint32)
    return np.packbits(((codes[:, None] >> shifts) & 1).astype(np.uint8).reshape(-1)).tobytes()


def _byte_planes(codes, bits):
    """Byte-aligned planes (most significant first) so the entropy coder sees symbol structure."""
    planes = (bits + 7) // 8
    return b"".join(((codes >> (8 * p)) & 0xFF).astype(np.uint8).tobytes() for p in reversed(range(planes)))


def _from_byte_planes(data, count, bits):
    planes = (bits + 7) // 8
    codes = np.zeros(count, dtype=np.uint32)
    for index, p in enumerate(reversed(range(planes))):
        codes |= np.frombuffer(data[index * count:(index + 1) * count], dtype=np.uint8).astype(np.uint32) << (8 * p)
    return codes


def _unpack_bits(data, count, bits):
    flat = np.unpackbits(np.frombuffer(data, dtype=np.uint8))[: count * bits]
    weights = (1 << np.arange(bits - 1, -1, -1, dtype=np.uint64)).astype(np.uint64)
    return (flat.reshape(count, bits).astype(np.uint64) * weights).sum(1).astype(np.uint32)


# --------------------------------------------------------------- serialization
def _compress(data, coding):
    if coding == "zlib":
        return zlib.compress(data, 9)
    if coding == "lzma":
        return lzma.compress(data, format=lzma.FORMAT_RAW, filters=LZMA_FILTERS)
    return data


def _decompress(data, coding):
    if coding == "zlib":
        return zlib.decompress(data)
    if coding == "lzma":
        return lzma.decompress(data, format=lzma.FORMAT_RAW, filters=LZMA_FILTERS)
    return data


def realized_ratio_map(counts, image_size, block_size):
    """Per-block realized sampling ratio counts/n, shaped like the model's ratio map."""
    side = image_size // block_size
    return (counts.float() / block_size ** 2).view(-1, 1, side, side)


def seal(measurements, counts, ratio_map, key, *, image_size, block_size, rho,
         bits=10, coding="lzma", send_ratio_map=False, scale_rows=None, nonce=None):
    """Quantize, serialize, compress, encrypt and authenticate one image.

    `scale_rows` fixes the size of the scale table (default block_size**2, i.e.
    every possible row); it must be at least max(counts).
    `nonce` must stay None outside reproducible experiments.
    """
    assert block_size * block_size <= 256, "uint8 count serialization assumes block_size <= 16"
    scale_rows = block_size * block_size if scale_rows is None else scale_rows
    codes, scales = quantize(measurements, counts, bits)
    if scales.size > scale_rows:
        raise ValueError(f"max(counts)={scales.size} exceeds scale_rows={scale_rows}")
    scales = np.concatenate([scales, np.zeros(scale_rows - scales.size, dtype=np.float16)])
    count_bytes = (counts.reshape(-1).cpu().numpy() - 1).astype(np.uint8).tobytes()
    flags = FLAG_RATIO_MAP if send_ratio_map else 0
    parts = [count_bytes, scales.tobytes()]
    if send_ratio_map:
        parts.append(ratio_map.detach().reshape(-1).cpu().numpy().astype(np.float16).tobytes())
    # Fixed-length mode packs bits tightly; entropy-coded modes use byte planes.
    parts.append(_pack_bits(codes, bits) if coding == "none" else _byte_planes(codes, bits))
    payload = np.frombuffer(_compress(b"".join(parts), coding), dtype=np.uint8)

    nonce = secrets.token_bytes(NONCE_BYTES) if nonce is None else nonce
    header = HEADER.pack(MAGIC, VERSION, image_size, block_size, bits,
                         int(round(rho * 10000)), CODINGS[coding], flags, scale_rows)
    stream = _keystream(key, nonce, payload.size)
    ciphertext = ((payload.astype(np.uint16) + stream) % 256).astype(np.uint8).tobytes()
    authenticated = header + nonce + ciphertext
    return authenticated + _tag(key, authenticated)


def open_packet(packet, key, like_measurements):
    """Verify the tag first; only then decrypt.

    Returns measurements, counts, ratio map, header dict. The ratio map is the
    transmitted one if the packet carries it, otherwise the realized counts/n.
    """
    authenticated, tag = packet[:-TAG_BYTES], packet[-TAG_BYTES:]
    if not hmac.compare_digest(_tag(key, authenticated), tag):
        raise AuthenticationError("Packet authentication failed: wrong key or modified packet")
    magic, version, image_size, block_size, bits, rho, coding_id, flags, scale_rows = HEADER.unpack_from(authenticated)
    if magic != MAGIC or version != VERSION:
        raise ValueError("Unsupported packet format")
    coding = {value: name for name, value in CODINGS.items()}[coding_id]
    nonce = authenticated[HEADER.size:HEADER.size + NONCE_BYTES]
    ciphertext = np.frombuffer(authenticated[HEADER.size + NONCE_BYTES:], dtype=np.uint8)
    stream = _keystream(key, nonce, ciphertext.size)
    payload = _decompress(((ciphertext.astype(np.int16) - stream) % 256).astype(np.uint8).tobytes(), coding)

    n = block_size * block_size
    blocks = (image_size // block_size) ** 2
    counts = np.frombuffer(payload[:blocks], dtype=np.uint8).astype(np.int64) + 1
    cursor = blocks
    scales = np.frombuffer(payload[cursor:cursor + 2 * scale_rows], dtype=np.float16)
    cursor += 2 * scale_rows
    side = image_size // block_size
    if flags & FLAG_RATIO_MAP:
        ratio_map = torch.from_numpy(
            np.frombuffer(payload[cursor:cursor + 2 * blocks], dtype=np.float16).astype(np.float32)
        ).view(1, 1, side, side).to(like_measurements.device)
        cursor += 2 * blocks
    counts_t = torch.from_numpy(counts).view(1, blocks).to(like_measurements.device)
    if not flags & FLAG_RATIO_MAP:
        ratio_map = realized_ratio_map(counts_t, image_size, block_size)
    unpack = _unpack_bits if coding == "none" else _from_byte_planes
    codes = unpack(payload[cursor:], int(counts.sum()), bits)
    measurements = dequantize(codes, scales, counts_t, n, bits, like_measurements)
    header = {"image_size": image_size, "block_size": block_size, "bits": bits,
              "rho": rho / 10000, "coding": coding, "scale_rows": scale_rows}
    return measurements, counts_t, ratio_map, header


def overhead_bytes():
    return HEADER.size + NONCE_BYTES + TAG_BYTES
