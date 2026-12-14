"""
dataset.py - Görüntüleri diskten okuyup modele verilecek hâle getirir.

PyTorch'ta veri iki parçayla okunur:
  - Dataset   : "i. görüntüyü ve etiketini ver" sorusunu cevaplar.
  - DataLoader: Dataset'ten görüntüleri gruplar (batch) hâlinde çeker.
"""

import json
import os

from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

import config


class KvasirDataset(Dataset):
    """Kvasir v2 görüntülerini okuyan sınıf."""

    def __init__(self, paths, labels, transform):
        self.paths = paths            # ör. ['polyps/abc.jpg', ...]
        self.labels = labels          # ör. [6, ...]
        self.transform = transform    # görüntüye uygulanacak işlemler

    def __len__(self):
        # Kümede kaç görüntü var?
        return len(self.paths)

    def __getitem__(self, i):
        # i. görüntüyü aç, RGB'ye çevir, dönüşümleri uygula
        image = Image.open(os.path.join(config.DATA_DIR, self.paths[i])).convert("RGB")
        return self.transform(image), self.labels[i]


def train_transform():
    """Eğitim görüntüleri için: boyutlandır + rastgele çoğaltma + normalize et."""
    return transforms.Compose([
        transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(p=config.AUG_HFLIP_PROB),
        transforms.RandomRotation(degrees=config.AUG_ROTATION_DEGREES),
        transforms.ColorJitter(brightness=config.AUG_BRIGHTNESS,
                               contrast=config.AUG_CONTRAST,
                               saturation=config.AUG_SATURATION),
        transforms.ToTensor(),   # görüntü -> sayı dizisi (tensör), değerler 0-1 arası
        transforms.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD),
    ])


def eval_transform():
    """Doğrulama ve test görüntüleri için: yalnızca boyutlandır + normalize et (rastgelelik yok)."""
    return transforms.Compose([
        transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD),
    ])


def get_dataloaders(fold_idx):
    """Verilen fold için train / val / test DataLoader'larını döndürür."""
    with open(config.SPLITS_FILE, encoding="utf-8") as f:
        fold = json.load(f)[f"fold_{fold_idx}"]

    def make_loader(part, transform, shuffle, drop_last):
        dataset = KvasirDataset(fold[part]["paths"], fold[part]["labels"], transform)
        return DataLoader(
            dataset,
            batch_size=config.BATCH_SIZE,
            shuffle=shuffle,          # eğitimde her epoch sırayı karıştır
            drop_last=drop_last,      # eğitimde yarım kalan son batch'i atla
            num_workers=config.NUM_WORKERS,
            pin_memory=True,
        )

    return {
        "train": make_loader("train", train_transform(), shuffle=True, drop_last=True),
        "val": make_loader("val", eval_transform(), shuffle=False, drop_last=False),
        "test": make_loader("test", eval_transform(), shuffle=False, drop_last=False),
    }
