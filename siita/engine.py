import csv
import time
from pathlib import Path

import torch

from .config import ModelConfig
from .crypto import open_metadata, seal_metadata
from .data import evaluation_loader, loaders
from . import packet_v2
from .io import load_image, load_model, save_checkpoint, save_image
from .losses import total_loss
from .metrics import (
    adjacent_correlation,
    effective_measurement_ratio,
    entropy,
    mae,
    npcr,
    psnr,
    ssim,
    total_packet_ratio,
    uaci,
)
from .network import SIITASystem


def device_for(name="auto"):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def smoke_test(device_name="auto"):
    device = device_for(device_name)
    config = ModelConfig(
        image_size=32, block_size=8, feature_channels=16,
        attention_heads=4, transformer_depth=1, reconstruction_phases=1,
    )
    model = SIITASystem(config).to(device)
    plain = torch.rand(1, 1, 32, 32, device=device) * 2 - 1
    outputs = model(plain, (11, 22, 33, 44), 0.25)
    loss, _ = total_loss(outputs, plain)
    loss.backward()
    print(
        f"smoke ok | device={device} | loss={loss.item():.4f} | "
        f"measurements={outputs['measurement_cipher'].shape}"
    )


def train(args):
    device = device_for(args.device)
    config = ModelConfig(
        image_size=args.image_size,
        block_size=args.block_size,
        feature_channels=args.feature_channels,
    )
    model = SIITASystem(config).to(device)
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    latest_ckpt = output_dir / "latest.pth"
    csv_path = output_dir / "training_loss_curve.csv"
    
    start_epoch = 1
    best = float("inf")
    
    if latest_ckpt.exists():
        print(f"Loading checkpoint {latest_ckpt} to resume training...")
        checkpoint = torch.load(latest_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        if csv_path.exists():
            try:
                with open(csv_path, "r", newline="", encoding="utf-8") as f:
                    reader = csv.reader(f)
                    rows = list(reader)
                    if len(rows) > 1:
                        last_epoch = int(rows[-1][0])
                        start_epoch = last_epoch + 1
                        print(f"Resuming from epoch {start_epoch}")
                        val_losses = [float(row[2]) for row in rows[1:] if len(row) >= 3]
                        if val_losses:
                            best = min(val_losses)
            except Exception as e:
                print(f"Error reading CSV to resume: {e}")

    training, validation = loaders(
        args.data_dir, args.image_size, args.batch_size, args.workers
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        running = 0.0
        steps = 0
        for steps, plain in enumerate(training, start=1):
            plain = plain.to(device)
            outputs = model(plain, args.keys, args.ratio)
            loss, _ = total_loss(outputs, plain)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running += loss.item()
            if args.max_steps and steps >= args.max_steps:
                break
        model.eval()
        validation_loss = 0.0
        validation_steps = 0
        with torch.no_grad():
            for validation_steps, plain in enumerate(validation, start=1):
                plain = plain.to(device)
                loss, _ = total_loss(model(plain, args.keys, args.ratio), plain)
                validation_loss += loss.item()
                if args.max_val_steps and validation_steps >= args.max_val_steps:
                    break
        validation_loss /= max(1, validation_steps)
        train_loss = running / max(1, steps)
        print(
            f"epoch {epoch}: train={train_loss:.4f} "
            f"validation={validation_loss:.4f}"
        )
        
        # Save loss to CSV
        for p in [csv_path, Path("training_loss_curve.csv")]:
            file_exists = p.exists()
            with open(p, "a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                if not file_exists:
                    writer.writerow(["epoch", "train_loss", "val_loss"])
                writer.writerow([epoch, train_loss, validation_loss])
            
        save_checkpoint(model, latest_ckpt)
        if validation_loss < best:
            best = validation_loss
            save_checkpoint(model, output_dir / "best.pth")


def perturb_one_pixel(image):
    changed = image.clone()
    pixels = ((changed + 1.0) * 127.5).round().clamp(0, 255)
    for sample in pixels:
        value = sample[0, 0, 0]
        sample[0, 0, 0] = value - 1 if value >= 255 else value + 1
    return pixels / 127.5 - 1.0


def _average(records, key):
    return sum(record[key] for record in records) / max(1, len(records))


@torch.no_grad()
def evaluate(args):
    device = device_for(args.device)
    model = load_model(args.ckpt, device).eval()
    loader = evaluation_loader(
        args.data_dir, model.config.image_size, args.batch_size, args.workers
    )
    profiles = [float(value) for value in args.profiles.split(",")]
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    records = []
    total_batches = min(len(loader), args.max_batches) if args.max_batches else len(loader)
    log_every = max(1, args.log_every)

    print(
        f"Evaluation started | device={device} | profiles={len(profiles)} | "
        f"batches/profile={total_batches} | batch_size={args.batch_size}"
    )

    for profile_index, profile in enumerate(profiles, start=1):
        profile_records = []
        profile_started = time.time()
        print(
            f"\nProfile {profile_index}/{len(profiles)} | "
            f"target sampling ratio={profile:.2f}"
        )
        for batch_index, plain in enumerate(loader, start=1):
            batch_started = time.time()
            plain = plain.to(device)
            outputs = model(plain, args.keys, profile)
            changed_outputs = model(perturb_one_pixel(plain), args.keys, profile)
            for index in range(plain.shape[0]):
                reference = plain[index:index + 1]
                reconstructed = outputs["reconstruction"][index:index + 1]
                measurement = outputs["measurement_cipher"][index:index + 1]
                changed_measurement = changed_outputs["measurement_cipher"][index:index + 1]
                feature = outputs["feature_cipher"][index:index + 1]
                changed_feature = changed_outputs["feature_cipher"][index:index + 1]
                counts = outputs["counts"][index:index + 1]
                sidecar = seal_metadata(
                    outputs["contexts"][index],
                    counts,
                    outputs["ratio_map"][index:index + 1],
                    outputs["protected_alpha"][index:index + 1],
                    args.keys,
                )
                wrong_keys = tuple(key + 1 for key in args.keys)
                wrong_key_rejected = 0.0
                try:
                    open_metadata(sidecar, wrong_keys, device)
                except ValueError:
                    wrong_key_rejected = 1.0
                record = {
                    "profile": profile,
                    "psnr_db": psnr(reference, reconstructed),
                    "ssim": ssim(reference, reconstructed),
                    "mae": mae(reference, reconstructed),
                    "active_measurement_ratio": effective_measurement_ratio(counts, reference),
                    "total_packet_ratio": total_packet_ratio(measurement, feature, reference),
                    "measurement_entropy": entropy(measurement),
                    "feature_entropy": entropy(feature),
                    "measurement_correlation": adjacent_correlation(measurement),
                    "feature_correlation": adjacent_correlation(feature),
                    "measurement_npcr_percent": npcr(measurement, changed_measurement),
                    "measurement_uaci_percent": uaci(measurement, changed_measurement),
                    "feature_npcr_percent": npcr(feature, changed_feature),
                    "feature_uaci_percent": uaci(feature, changed_feature),
                    "wrong_key_rejected": wrong_key_rejected,
                }
                records.append(record)
                profile_records.append(record)
            if batch_index % log_every == 0 or batch_index == total_batches:
                elapsed = time.time() - profile_started
                rate = batch_index / max(elapsed, 1e-9)
                eta = (total_batches - batch_index) / max(rate, 1e-9)
                print(
                    f"  [{batch_index:4d}/{total_batches}] "
                    f"images={len(profile_records):5d} "
                    f"PSNR={_average(profile_records, 'psnr_db'):.2f}dB "
                    f"SSIM={_average(profile_records, 'ssim'):.4f} "
                    f"M-NPCR={_average(profile_records, 'measurement_npcr_percent'):.2f}% "
                    f"batch={time.time() - batch_started:.2f}s "
                    f"elapsed={elapsed:.1f}s ETA={eta:.1f}s"
                )
            if args.max_batches and batch_index >= args.max_batches:
                break
        print(
            f"Profile {profile:.2f} completed in "
            f"{time.time() - profile_started:.1f}s"
        )

    columns = list(records[0])
    with (output / "evaluation_per_image.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)

    metric_columns = columns[1:]
    summaries = []
    for profile in profiles:
        subset = [record for record in records if record["profile"] == profile]
        summary = {"profile": profile, "images": len(subset)}
        summary.update({key: _average(subset, key) for key in metric_columns})
        summaries.append(summary)
    summary_columns = list(summaries[0])
    with (output / "evaluation_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_columns)
        writer.writeheader()
        writer.writerows(summaries)

    for summary in summaries:
        print(
            f"profile={summary['profile']:.2f} images={summary['images']} "
            f"PSNR={summary['psnr_db']:.2f}dB SSIM={summary['ssim']:.4f} "
            f"active_ratio={summary['active_measurement_ratio']:.4f} "
            f"packet_ratio={summary['total_packet_ratio']:.2f} "
            f"M-NPCR={summary['measurement_npcr_percent']:.2f}% "
            f"M-UACI={summary['measurement_uaci_percent']:.2f}%"
        )
    print(f"Saved evaluation results to {output}")


@torch.no_grad()
def encrypt_file(args):
    """v2 sender: adaptive CS -> quantize -> encrypt-then-MAC packet (siita/packet_v2.py)."""
    device = device_for(args.device)
    model = load_model(args.ckpt, device).eval()
    key = packet_v2.load_key(args.key_file)
    plain = load_image(args.input, model.config.image_size, device)
    ratio_map, counts = model.sensing.allocate(model.preprocessor(plain)[1], args.ratio)
    measurements = model.sensing.sample(plain, counts)
    packet = packet_v2.seal(
        measurements, counts, ratio_map, key,
        image_size=model.config.image_size, block_size=model.config.block_size,
        rho=args.ratio, bits=args.bits, coding=args.coding, scale_rows=model.sensing.max_count,
    )
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_bytes(packet)
    print(f"packet {args.output}: {len(packet)} bytes ({8 * len(packet) / plain.numel():.3f} bpp)")


@torch.no_grad()
def decrypt_file(args):
    """v2 receiver: verify tag, decrypt, reconstruct with locally generated features."""
    device = device_for(args.device)
    model = load_model(args.ckpt, device).eval()
    key = packet_v2.load_key(args.key_file)
    n = model.config.block_size ** 2
    blocks = (model.config.image_size // model.config.block_size) ** 2
    like = torch.zeros(1, blocks, n, device=device)
    measurements, counts, ratio_map, _ = packet_v2.open_packet(Path(args.input).read_bytes(), key, like)
    recovered, preliminary, _ = model.reconstruct(measurements, counts, ratio_map)
    save_image(preliminary, args.preliminary)
    save_image(recovered, args.output)


def keygen(args):
    packet_v2.save_key(packet_v2.generate_key(), args.output)
    print(f"256-bit key written to {args.output} -- keep it secret; it is needed to decrypt.")
