"""Dataset, transforms and dataloaders for HAM10000 (reads the CSVs made by scripts/prepare_data.py)."""
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]  # fixed order -> label index
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

# Normalisation constants come from the pretrained backbone (ImageNet), NOT from our data,
# so no statistics are fitted on val/test.
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class HAMDataset(Dataset):
    def __init__(self, csv_path, transform=None):
        self.df = pd.read_csv(csv_path)
        self.paths = self.df["path"].tolist()
        self.labels = self.df["dx"].map(CLASS_TO_IDX).to_numpy()
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, int(self.labels[i])


def build_transforms(img_size, train):
    if train:
        # Dermoscopy has no canonical orientation -> flips/rotations are label-preserving.
        # Colour jitter is mild: colour is diagnostically relevant.
        return T.Compose([
            T.RandomResizedCrop(img_size, scale=(0.7, 1.0)),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.RandomRotation(30),
            T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1, hue=0.02),
            T.ToTensor(),
            T.Normalize(MEAN, STD),
        ])
    return T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])


def class_counts(csv_path):
    labels = pd.read_csv(csv_path)["dx"].map(CLASS_TO_IDX)
    return np.bincount(labels, minlength=len(CLASSES))


def _worker_init(worker_id):
    np.random.seed(torch.initial_seed() % 2**32)


def get_loaders(cfg, seed):
    d = cfg["data"]
    size = d["img_size"]
    ds = {
        "train": HAMDataset(f"{d['splits_dir']}/train.csv", build_transforms(size, True)),
        "val": HAMDataset(f"{d['splits_dir']}/val.csv", build_transforms(size, False)),
        "test": HAMDataset(f"{d['splits_dir']}/test.csv", build_transforms(size, False)),
    }
    g = torch.Generator().manual_seed(seed)
    common = dict(num_workers=d["num_workers"], pin_memory=True,
                  worker_init_fn=_worker_init, persistent_workers=d["num_workers"] > 0)
    return {
        "train": DataLoader(ds["train"], batch_size=d["batch_size"], shuffle=True,
                            drop_last=True, generator=g, **common),
        "val": DataLoader(ds["val"], batch_size=d["batch_size"] * 2, shuffle=False, **common),
        "test": DataLoader(ds["test"], batch_size=d["batch_size"] * 2, shuffle=False, **common),
    }
