"""Image-dependent hyperchaotic-inspired keys and authenticated metadata."""

import hashlib
import hmac
import json
import secrets

import numpy as np
import torch

Q_BITS = 24
Q_LEVELS = 1 << Q_BITS          # 16,777,216 codes
Q_HALF = Q_LEVELS // 2


def tensor_to_uint8(image):
    values = ((image.detach().cpu().squeeze().numpy() + 1) * 127.5)
    return np.rint(values).clip(0, 255).astype(np.uint8)


def build_context(image, fresh_nonce=False):
    digest = hashlib.sha256(tensor_to_uint8(image).tobytes()).hexdigest()
    return {
        "sha256": digest,
        "nonce": secrets.token_hex(16) if fresh_nonce else digest[-32:],
    }


def _secret(keys):
    if len(keys) != 4 or any(int(key) < 0 for key in keys):
        raise ValueError("Exactly four non-negative user keys are required")
    return ",".join(str(int(key)) for key in keys).encode("ascii")


def _context_bytes(context):
    if set(context) != {"sha256", "nonce"}:
        raise ValueError("Invalid key context")
    return bytes.fromhex(context["sha256"]) + bytes.fromhex(context["nonce"])


def _seed(context, keys, label):
    base = hmac.new(
        _secret(keys), _context_bytes(context) + label, hashlib.sha256
    ).digest()
    return hashlib.sha256(base + _hyperchaotic_salt(base)).digest()


def _hyperchaotic_salt(seed, steps=64, dt=0.005):
    """Mix a short RK4 trajectory of the 4D system shown in the design."""
    raw = np.frombuffer(seed[:16], dtype=np.uint32).astype(np.float64)
    state = 0.1 + (raw / np.iinfo(np.uint32).max) * 0.8
    a, b, c, d, e, f = 10.0, 28.0, 8.0 / 3.0, 1.0, 1.0, 0.5

    def derivative(s):
        x1, x2, x3, x4 = s
        return np.array([
            a * (x2 - x1),
            b * x1 - x1 * x3 + x4,
            x1 * x2 - c * x3,
            -d * x2 - e * x4 + f * x1,
        ])

    trajectory = []
    for _ in range(steps):
        k1 = derivative(state)
        k2 = derivative(state + dt * k1 / 2)
        k3 = derivative(state + dt * k2 / 2)
        k4 = derivative(state + dt * k3)
        state = state + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        trajectory.append(state.copy())
    return np.asarray(trajectory, dtype=np.float64).tobytes()


def derive_tensor(context, keys, label, shape, device):
    """SHAKE expansion after image/key mixing; deterministic at the receiver."""
    count = int(np.prod(shape))
    data = hashlib.shake_256(_seed(context, keys, label.encode("ascii"))).digest(count)
    array = np.frombuffer(data, dtype=np.uint8).copy().astype(np.float32) / 256.0
    return torch.from_numpy(array.reshape(shape)).to(device)


def derive_words(context, keys, label, shape, device):
    """Three SHAKE-256 bytes per value -> integer key word in [0, 2^24)."""
    count = int(np.prod(shape))
    data = hashlib.shake_256(_seed(context, keys, label.encode("ascii"))).digest(3 * count)
    b = np.frombuffer(data, dtype=np.uint8).reshape(count, 3).astype(np.int64)
    words = (b[:, 0] << 16) | (b[:, 1] << 8) | b[:, 2]
    return torch.from_numpy(words.reshape(shape)).to(device)


def derive_keys(contexts, keys, measurement_shape, feature_shape, device):
    measurements, features, whitening = [], [], []
    for context in contexts:
        measurements.append(derive_words(context, keys, "hyperchaotic-measurements", measurement_shape, device))
        features.append(derive_tensor(context, keys, "hyperchaotic-features", feature_shape, device))
        whitening.append(derive_words(context, keys, "latent-whitening", feature_shape, device))
    return (
        torch.stack(measurements),
        torch.stack(features),
        torch.stack(whitening),
    )


def _to_code(value):
    return torch.round((value.detach().double() + 1.0) * Q_HALF).long()


def _from_code(code, like):
    return (code.double() / Q_HALF - 1.0).to(like.dtype)


def cyclic_add(value, key_words):
    code = _to_code(value).clamp(0, Q_LEVELS - 1)
    cipher = _from_code(torch.remainder(code + key_words, Q_LEVELS), value)
    # (value - value.detach()) is exactly zero; it only keeps the unit gradient that the
    # old torch.remainder version had, so training through encrypt/decrypt still works.
    return cipher + (value - value.detach())


def cyclic_remove(value, key_words):
    plain = _from_code(torch.remainder(_to_code(value) - key_words, Q_LEVELS), value)
    return plain + (value - value.detach())


def pack_measurements(measurements):
    """Reversibly map unbounded CS measurements into (-1, 1)."""
    return torch.atan(measurements) * (2.0 / np.pi)


def unpack_measurements(packed):
    packed = packed.clamp(-0.999999, 0.999999)
    return torch.tan(packed * (np.pi / 2.0))


def seal_metadata(context, counts, ratio_map, protected_alpha, keys):
    payload = {
        "context": context,
        "counts": counts.detach().cpu(),
        "ratio_map": ratio_map.detach().cpu(),
        "protected_alpha": protected_alpha.detach().cpu(),
    }
    digest = hmac.new(_secret(keys), digestmod=hashlib.sha256)
    digest.update(json.dumps(context, sort_keys=True).encode())
    for name in ("counts", "ratio_map", "protected_alpha"):
        digest.update(payload[name].numpy().tobytes())
    payload["tag"] = digest.hexdigest()
    return payload


def open_metadata(payload, keys, device):
    digest = hmac.new(_secret(keys), digestmod=hashlib.sha256)
    digest.update(json.dumps(payload["context"], sort_keys=True).encode())
    for name in ("counts", "ratio_map", "protected_alpha"):
        digest.update(payload[name].numpy().tobytes())
    if not hmac.compare_digest(digest.hexdigest(), payload.get("tag", "")):
        raise ValueError("Metadata authentication failed: wrong key or modified data")
    return (
        payload["context"],
        payload["counts"].to(device),
        payload["ratio_map"].to(device),
        payload["protected_alpha"].to(device),
    )
