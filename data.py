from pathlib import Path

from PIL import Image
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms


class MedicalImages(Dataset):
    extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

    def __init__(self, root, image_size):
        self.paths = [
            path for path in Path(root).rglob("*")
            if path.suffix.lower() in self.extensions
        ]
        if not self.paths:
            raise FileNotFoundError(f"No medical images found under {root}")
        self.transform = transforms.Compose([
            transforms.Grayscale(1),
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        return self.transform(Image.open(self.paths[index]).convert("L"))


def loaders(root, image_size, batch_size, workers=0):
    dataset = MedicalImages(root, image_size)
    validation_size = max(1, int(0.1 * len(dataset)))
    training_size = len(dataset) - validation_size
    training, validation = random_split(dataset, [training_size, validation_size])
    return (
        DataLoader(training, batch_size, shuffle=True, num_workers=workers),
        DataLoader(validation, batch_size, num_workers=workers),
    )


def evaluation_loader(root, image_size, batch_size=1, workers=0):
    return DataLoader(
        MedicalImages(root, image_size), batch_size=batch_size,
        shuffle=False, num_workers=workers,
    )
