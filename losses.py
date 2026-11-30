import torch
import torch.nn.functional as F


def total_loss(outputs, plain):
    reconstruction = F.l1_loss(outputs["reconstruction"], plain)
    preliminary = F.l1_loss(outputs["preliminary"], plain)
    guidance = F.l1_loss(outputs["guidance"], plain)
    cipher_mean = outputs["measurement_cipher"].mean().abs()
    cipher_std = (outputs["measurement_cipher"].std() - 0.577).abs()
    total = reconstruction + 0.25 * preliminary + 0.10 * guidance
    total = total + 0.05 * (cipher_mean + cipher_std)
    return total, {
        "total": total.detach(),
        "reconstruction": reconstruction.detach(),
        "preliminary": preliminary.detach(),
        "guidance": guidance.detach(),
    }
