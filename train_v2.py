"""SIITA v2 training for the single retraining round (REVISION_LOG Section 6).

Differences from engine.train (v1):
  * v2 forward: no keyed fusion, no in-network cipher; features from encoder(backproject(Y));
    RecNet conditioned on the realized ratios counts/n (straight-through to the ratio map)
  * sensing ratio drawn per batch from [0.10, 0.75] (or fixed, for the rho-0.25-only ablation)
  * optional straight-through soft measurement mask, so the allocator receives a gradient
    through measurement selection (the hard rounded mask is still used in the forward pass)
  * optional 8-bit quantization-aware training matching siita/packet_v2.py's per-row quantizer
  * seeded, saved split with near-duplicate screening; full seeding; checkpoint = best mean
    validation PSNR over the validation rhos; fixed epoch count, no early stopping
"""

import csv
import dataclasses
import hashlib
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from .config import ModelConfig
from .crypto import pack_measurements
from .metrics import psnr
from .network import SIITASystem

EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
SPLIT_FIELDS = ["file", "modality", "split", "group", "sha256", "phash"]


@dataclasses.dataclass
class TrainConfig:
    name: str
    seed: int = 0
    allocation: str = "learned"            # learned | uniform
    normalize_importance: bool = True      # Eq. (3) fix
    allocation_gradient: str = "soft_mask"  # soft_mask | ratio_only (v1 behaviour)
    mask_temperature: float = 2.0          # in measurement-row units
    rho_mode: str = "range"                # range | fixed
    rho_min: float = 0.10
    rho_max: float = 0.75
    rho_fixed: float = 0.25
    statistical_loss: bool = False         # R1.5 ablation: v1 cipher mean/std term
    qat_bits: int = 8                      # 0 = off
    epochs: int = 60
    batch_size: int = 2
    lr: float = 1e-4
    grad_clip: float = 1.0
    val_rhos: tuple = (0.10, 0.25, 0.50, 0.75)
    workers: int = 2
    max_steps: int = 0                     # smoke runs only
    max_val_images: int = 0                # smoke runs only


# The single retraining round (REVISION_LOG 6.3).
ROUND = [
    TrainConfig("M1_main_seed0", seed=0),
    TrainConfig("M1_main_seed1", seed=1),
    TrainConfig("M1_main_seed2", seed=2),
    TrainConfig("M2_uniform_seed0", seed=0, allocation="uniform"),
    TrainConfig("M3_statloss_seed0", seed=0, statistical_loss=True),
    TrainConfig("M4_no_eq3_fix_seed0", seed=0, normalize_importance=False),
    TrainConfig("M5_rho025_only_seed0", seed=0, rho_mode="fixed"),
]


# ------------------------------------------------------------------ split
def modality_of(name):
    return "chest_xray" if name.startswith("chest_xray") else name.split("_")[0]


def phash64(path):
    """64-bit DCT perceptual hash (32x32 grey, top-left 8x8 DCT, median threshold, DC excluded)."""
    from scipy.fft import dctn
    pixels = np.asarray(Image.open(path).convert("L").resize((32, 32), Image.BILINEAR), dtype=np.float64)
    block = dctn(pixels, norm="ortho")[:8, :8].flatten()
    bits = block > np.median(block[1:])
    return int("".join("1" if b else "0" for b in bits), 2)


def build_split(data_dir, seed=42, val_fraction=0.1, test_fraction=0.1, hamming=8):
    """Group exact and near duplicates (pHash Hamming <= `hamming`, same modality), then split
    whole groups, stratified by modality, so look-alike images never cross train/val/test."""
    root = Path(data_dir)
    paths = sorted(p for p in root.rglob("*") if p.suffix.lower() in EXTENSIONS)
    records = [{"file": p.relative_to(root).as_posix(), "modality": modality_of(p.name),
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "phash": phash64(p)} for p in paths]
    parent = list(range(len(records)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    pair_counts = {}
    for modality in sorted({r["modality"] for r in records}):
        idx = [i for i, r in enumerate(records) if r["modality"] == modality]
        bits = np.array([[(records[i]["phash"] >> (63 - k)) & 1 for k in range(64)] for i in idx], dtype=np.int32)
        distance = bits @ (1 - bits).T + (1 - bits) @ bits.T
        upper = np.triu(np.ones_like(distance, dtype=bool), 1)
        for t in (0, 4, 8, 12):
            pair_counts.setdefault(t, 0)
            pair_counts[t] += int(((distance <= t) & upper).sum())
        same_sha = np.array([[records[a]["sha256"] == records[b]["sha256"] for b in idx] for a in idx])
        for a, b in zip(*np.nonzero(((distance <= hamming) | same_sha) & upper)):
            parent[find(idx[a])] = find(idx[b])

    groups = {}
    for i in range(len(records)):
        groups.setdefault(find(i), []).append(i)
    rng = np.random.default_rng(seed)
    for gid, members in groups.items():
        for i in members:
            records[i]["group"] = gid
    for modality in sorted({r["modality"] for r in records}):
        mod_groups = [g for g, m in groups.items() if records[m[0]]["modality"] == modality]
        mod_groups = [mod_groups[i] for i in rng.permutation(len(mod_groups))]
        total = sum(len(groups[g]) for g in mod_groups)
        assigned = {"test": 0, "val": 0}
        for g in mod_groups:
            if assigned["test"] < test_fraction * total:
                split = "test"
            elif assigned["val"] < val_fraction * total:
                split = "val"
            else:
                split = "train"
            assigned[split] = assigned.get(split, 0) + len(groups[g])
            for i in groups[g]:
                records[i]["split"] = split
    for r in records:
        r["phash"] = f"{r['phash']:016x}"
    summary = {
        "seed": seed, "hamming_threshold": hamming, "images": len(records),
        "near_duplicate_pairs_by_threshold": pair_counts,
        "groups": len(groups), "groups_with_more_than_one_image": sum(len(m) > 1 for m in groups.values()),
        "images_in_multi_image_groups": sum(len(m) for m in groups.values() if len(m) > 1),
        "counts": {s: {m: sum(1 for r in records if r["split"] == s and r["modality"] == m)
                       for m in sorted({r["modality"] for r in records})} for s in ("train", "val", "test")},
    }
    return records, summary


def save_split(records, summary, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SPLIT_FIELDS)
        writer.writeheader()
        writer.writerows({k: r[k] for k in SPLIT_FIELDS} for r in records)
    path.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def load_split(path, split):
    with open(path, newline="") as handle:
        return [r["file"] for r in csv.DictReader(handle) if r["split"] == split]


class ImageList(Dataset):
    def __init__(self, root, files, image_size):
        self.paths = [Path(root) / f for f in files]
        self.transform = transforms.Compose([
            transforms.Grayscale(1), transforms.Resize((image_size, image_size)),
            transforms.ToTensor(), transforms.Normalize([0.5], [0.5]),
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        return self.transform(Image.open(self.paths[index]).convert("L"))


# ------------------------------------------------------------------ seeding
def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def _worker_init(worker_id):
    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _atomic_save(state, path):
    """A volume commit can run at any moment, so the checkpoint is never visible half-written."""
    temporary = Path(str(path) + ".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def code_hash():
    files = sorted(Path(__file__).parent.glob("*.py"))
    digest = hashlib.sha256()
    for f in files:
        digest.update(f.name.encode() + f.read_bytes())
    return digest.hexdigest()


# ------------------------------------------------------------------ v2 forward
def quantize_ste(measurements, hard_mask, bits):
    """Per-row symmetric quantizer over active values (as packet_v2), straight-through gradient."""
    levels = (1 << (bits - 1)) - 1
    scale = (measurements.detach().abs() * hard_mask).amax(dim=1, keepdim=True).clamp_min(1e-12)
    quantized = torch.round(measurements / scale * levels) / levels * scale
    return measurements + (quantized - measurements).detach()


def v2_forward(model, plain, rho, tc):
    sensing = model.sensing
    batch = plain.shape[0]
    side = model.config.image_size // model.config.block_size
    size = (model.config.image_size, model.config.image_size)
    if tc.allocation == "learned":
        importance = model.preprocessor(plain)[1]
    else:
        importance = torch.ones(batch, 1, side, side, device=plain.device)
    ratio_map, counts = sensing.allocate(importance, rho)
    hard = sensing.mask(counts)
    learned = tc.allocation == "learned"
    if learned and tc.allocation_gradient == "soft_mask":
        rows = sensing.row_index.to(plain.device).float() + 0.5
        soft = torch.sigmoid((ratio_map.flatten(1).unsqueeze(-1) * sensing.n - rows) / tc.mask_temperature)
        mask = hard + soft - soft.detach()
    else:
        mask = hard
    patches = F.unfold(plain, sensing.block_size, stride=sensing.block_size).transpose(1, 2)
    measurements = torch.einsum("mn,bln->blm", F.normalize(sensing.phi, dim=1), patches) * mask
    if tc.qat_bits:
        measurements = quantize_ste(measurements, hard, tc.qat_bits)
    realized = (counts.float() / sensing.n).view(batch, 1, side, side)
    ratio_input = realized + (ratio_map - ratio_map.detach()) if learned else realized
    guidance = model.decoder(model.encoder(sensing.backproject(measurements, counts, size)))
    preliminary = (model.recnet(measurements, counts, ratio_input, size) + 0.20 * guidance).clamp(-1, 1)
    return {"reconstruction": model.postnet(preliminary), "preliminary": preliminary,
            "guidance": guidance, "measurements": measurements}


def v2_loss(outputs, plain, tc):
    loss = (F.l1_loss(outputs["reconstruction"], plain) + 0.25 * F.l1_loss(outputs["preliminary"], plain)
            + 0.10 * F.l1_loss(outputs["guidance"], plain))
    if tc.statistical_loss:
        # Faithful replica of the v1 term: v1 applied it to cyclic_add(pack(Y), uniform key), whose
        # gradient reaches pack(Y) unchanged (straight-through). Same values and gradient here.
        packed = pack_measurements(outputs["measurements"])
        key = torch.rand_like(packed) * 2.0
        cipher = torch.remainder(packed.detach() + 1.0 + key, 2.0) - 1.0 + (packed - packed.detach())
        loss = loss + 0.05 * (cipher.mean().abs() + (cipher.std() - 0.577).abs())
    return loss


# ------------------------------------------------------------------ train
def train_v2(tc, data_root, split_file, output_dir, device, resume=True):
    seed_everything(tc.seed)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    config = ModelConfig(normalize_importance=tc.normalize_importance)
    model = SIITASystem(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=tc.lr)

    train_files, val_files = load_split(split_file, "train"), load_split(split_file, "val")
    if tc.max_val_images:
        val_files = val_files[: tc.max_val_images]
    generator = torch.Generator().manual_seed(tc.seed)
    train_loader = DataLoader(ImageList(data_root, train_files, config.image_size), tc.batch_size, shuffle=True,
                              num_workers=tc.workers, worker_init_fn=_worker_init, generator=generator, drop_last=True)
    val_loader = DataLoader(ImageList(data_root, val_files, config.image_size), 1, num_workers=tc.workers)
    rho_rng = np.random.default_rng(tc.seed + 10_000)

    start_epoch, best = 1, -float("inf")
    latest, log_path = output / "latest.pth", output / "training_log.csv"
    if resume and latest.exists():
        # Load on the CPU: torch RNG states must stay CPU ByteTensors; the model and optimizer
        # load_state_dict calls move their own tensors to the device.
        state = torch.load(latest, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_epoch, best = state["epoch"] + 1, state["best"]
        torch.set_rng_state(state["torch_rng"])
        rho_rng.bit_generator.state = state["rho_rng"]
        generator.set_state(state["loader_rng"])
    meta = {"train_config": dataclasses.asdict(tc), "model_config": config.to_dict(), "code_sha256": code_hash(),
            "torch": torch.__version__, "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
            "split_file": Path(split_file).name, "train_images": len(train_files), "val_images": len(val_files)}
    # Each resume keeps its own record, so a code change between sessions stays traceable.
    config_name = "run_config.json" if start_epoch == 1 else f"run_config_resume_epoch{start_epoch}.json"
    (output / config_name).write_text(json.dumps(meta, indent=2), encoding="utf-8")

    for epoch in range(start_epoch, tc.epochs + 1):
        started = time.time()
        model.train()
        running, steps, rhos = 0.0, 0, []
        for steps, plain in enumerate(train_loader, start=1):
            plain = plain.to(device)
            rho = float(rho_rng.uniform(tc.rho_min, tc.rho_max)) if tc.rho_mode == "range" else tc.rho_fixed
            rhos.append(rho)
            loss = v2_loss(v2_forward(model, plain, rho, tc), plain, tc)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
            optimizer.step()
            running += loss.item()
            if tc.max_steps and steps >= tc.max_steps:
                break

        model.eval()
        val = {}
        with torch.no_grad():
            for rho in tc.val_rhos:
                scores = [psnr(plain.to(device), v2_forward(model, plain.to(device), rho, tc)["reconstruction"])
                          for plain in val_loader]
                val[f"val_psnr_rho{rho:.2f}"] = sum(scores) / len(scores)
        val_mean = sum(val.values()) / len(val)
        row = {"epoch": epoch, "train_loss": running / max(1, steps), **val, "val_psnr_mean": val_mean,
               "rho_draws_mean": float(np.mean(rhos)), "seconds": time.time() - started}
        new_file = not log_path.exists()
        with open(log_path, "a", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            if new_file:
                writer.writeheader()
            writer.writerow(row)
        print(" | ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)

        checkpoint = {"config": config.to_dict(), "model": model.state_dict(), "train_config": dataclasses.asdict(tc)}
        if val_mean > best:
            best = val_mean
            _atomic_save({**checkpoint, "epoch": epoch, "val_psnr_mean": val_mean}, output / "best.pth")
        _atomic_save({**checkpoint, "optimizer": optimizer.state_dict(), "epoch": epoch, "best": best,
                      "torch_rng": torch.get_rng_state(), "rho_rng": rho_rng.bit_generator.state,
                      "loader_rng": generator.get_state()}, latest)
    return best
