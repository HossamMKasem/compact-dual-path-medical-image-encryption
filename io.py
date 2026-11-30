from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from .config import ModelConfig
from .network import SIITASystem


def load_image(path, size, device):
    transform = transforms.Compose([
        transforms.Grayscale(1),
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),
    ])
    return transform(Image.open(path).convert("L")).unsqueeze(0).to(device)


def save_image(tensor, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    image = ((tensor.detach().cpu().squeeze().clamp(-1, 1) + 1) * 127.5)
    Image.fromarray(image.round().byte().numpy(), mode="L").save(path)


def save_checkpoint(model, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": model.config.to_dict(), "model": model.state_dict()}, path)


def load_model(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = SIITASystem(ModelConfig.from_dict(checkpoint["config"])).to(device)
    model.load_state_dict(checkpoint["model"])
    return model
