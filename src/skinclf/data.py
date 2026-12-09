"""Data: đọc split CSV, dataset, transforms, weighted sampler."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class ShadesOfGray:
    """Chuẩn hoá màu Shades of Gray (Finlayson & Trezzi 2004), p = 6: ước lượng màu nguồn sáng
    e_c = (mean I_c^p)^(1/p) rồi chia mỗi kênh để nguồn sáng thành xám trung tính. Áp cho MỌI ảnh (train và test)."""

    def __init__(self, p: int = 6):
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        x = np.asarray(img, dtype=np.float32)
        e = np.power(np.mean(np.power(x, self.p), axis=(0, 1)), 1.0 / self.p)
        e = e / (np.linalg.norm(e) + 1e-6)
        x = x / (e * np.sqrt(3.0) + 1e-6)
        return Image.fromarray(np.clip(x, 0, 255).astype(np.uint8))

    def __repr__(self) -> str:
        return f"ShadesOfGray(p={self.p})"


def _color_constancy(name: str | None) -> list:
    if not name or name == "none":
        return []
    if name == "sog":
        return [ShadesOfGray(6)]
    raise ValueError(f"color_constancy lạ: {name}")


def build_transforms(img_size: int, train: bool, color_constancy: str | None = None) -> transforms.Compose:
    """Augmentation train mạnh (da lâm sàng chịu được lật/xoay/màu), eval center-crop.
    color_constancy ('sog') chạy trước mọi bước khác, giống nhau ở train và test."""
    cc = _color_constancy(color_constancy)
    if train:
        return transforms.Compose(
            cc + [
                transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0), ratio=(0.8, 1.25)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(p=0.3),
                transforms.RandAugment(num_ops=2, magnitude=7),
                transforms.ColorJitter(0.2, 0.2, 0.2, 0.02),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
                transforms.RandomErasing(p=0.25),
            ]
        )
    resize = int(round(img_size / 0.9))
    return transforms.Compose(
        cc + [
            transforms.Resize(resize),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def fine_label_map(csv_path: str | Path) -> tuple[list[str], list[int]]:
    """Nhãn bệnh chi tiết (cột diag) của tập train: (tên bệnh theo thứ tự, nhóm 3 lớp của từng bệnh)."""
    df = pd.read_csv(csv_path)
    m = df.groupby("diag")["label"].agg(lambda s: s.mode().iloc[0]).sort_index()
    return list(m.index), [int(v) for v in m.to_numpy()]


class SkinDataset(Dataset):
    """Đọc từ CSV [path, label]. label là index nguyên (0..C-1).

    meta=True (chỉ tập train của thí nghiệm) → trả thêm (nhãn bệnh chi tiết, FST) sau (ảnh, nhãn)."""

    def __init__(self, csv_path: str | Path, transform: transforms.Compose,
                 meta: bool = False, fine_classes: list[str] | None = None):
        self.df = pd.read_csv(csv_path)
        assert {"path", "label"}.issubset(self.df.columns), "CSV cần cột path,label"
        self.transform = transform
        self.labels = self.df["label"].to_numpy()
        self.meta = meta
        if meta:
            idx = {d: i for i, d in enumerate(fine_classes or [])}
            self.fine = self.df["diag"].map(idx).fillna(-1).astype(int).to_numpy() if fine_classes else \
                -np.ones(len(self.df), dtype=int)
            self.fst = self.df["fst"].fillna(0).astype(int).to_numpy() if "fst" in self.df else \
                np.zeros(len(self.df), dtype=int)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        # convert('RGB') để xử lý ảnh grayscale/CMYK/PNG-alpha
        img = Image.open(row["path"]).convert("RGB")
        if self.meta:
            return self.transform(img), int(row["label"]), int(self.fine[idx]), int(self.fst[idx])
        return self.transform(img), int(row["label"])


def make_weighted_sampler(labels: np.ndarray, num_classes: int, power: float = 1.0) -> WeightedRandomSampler:
    """Lấy mẫu có hoàn lại với trọng số lớp = tần suất^(-power).
    power = 1 → random oversampling 1:1 (mỗi lớp xuất hiện đều trong 1 epoch);
    power = 0,5 → oversampling một phần (với Fitz17k-C: lớp thiểu số ≈ 1:2 so với lớp đa số)."""
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    counts[counts == 0] = 1.0
    class_weight = np.power(counts, -power)
    sample_weight = class_weight[labels]
    return WeightedRandomSampler(
        weights=torch.as_tensor(sample_weight, dtype=torch.double),
        num_samples=len(labels),
        replacement=True,
    )


def undersample_indices(labels: np.ndarray, num_classes: int, seed: int) -> np.ndarray:
    """Random undersampling 1:1: giữ cố định một tập con ngẫu nhiên, mỗi lớp còn đúng số mẫu của lớp ít nhất."""
    rng = np.random.default_rng(seed)
    cap = np.bincount(labels, minlength=num_classes).min()
    idx = [rng.choice(np.flatnonzero(labels == c), size=cap, replace=False) for c in range(num_classes)]
    return np.sort(np.concatenate(idx))


def class_weights(labels: np.ndarray, num_classes: int, mode: str, beta: float = 0.999) -> torch.Tensor | None:
    """Trọng số lớp (alpha) cho focal loss. none | inverse | effective."""
    if mode == "none":
        return None
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    counts[counts == 0] = 1.0
    if mode == "inverse":
        w = 1.0 / counts
    elif mode == "effective":  # Cui et al. 2019, số mẫu hiệu dụng (1 − β^n) / (1 − β)
        w = (1.0 - beta) / (1.0 - np.power(beta, counts))
    else:
        raise ValueError(f"class_weight mode lạ: {mode}")
    w = w / w.sum() * num_classes  # chuẩn hoá quanh 1
    return torch.as_tensor(w, dtype=torch.float32)


def build_loaders(cfg, num_classes: int, meta: bool = False, fine_classes: list[str] | None = None):
    splits = Path(cfg.data["splits_dir"])
    img_size = cfg.data["img_size"]
    bs = cfg.train["batch_size"]
    nw = cfg.data["num_workers"]

    cc = cfg.data.get("color_constancy")
    train_ds = SkinDataset(splits / "train.csv", build_transforms(img_size, train=True, color_constancy=cc),
                           meta=meta, fine_classes=fine_classes)
    val_ds = SkinDataset(splits / "val.csv", build_transforms(img_size, train=False, color_constancy=cc))
    test_ds = SkinDataset(splits / "test.csv", build_transforms(img_size, train=False, color_constancy=cc))

    mode = cfg.data["sampler"]
    if mode == "balanced":
        sampler = make_weighted_sampler(train_ds.labels, num_classes)
        shuffle = False
    elif mode == "power":
        sampler = make_weighted_sampler(train_ds.labels, num_classes, float(cfg.data["sampler_power"]))
        shuffle = False
    elif mode == "under":
        idx = undersample_indices(train_ds.labels, num_classes, int(cfg.seed))
        print(f"[data] random undersampling 1:1 → {len(idx)} / {len(train_ds)} ảnh train")
        sampler = torch.utils.data.SubsetRandomSampler(idx.tolist())
        shuffle = False
    elif mode == "none":
        sampler = None
        shuffle = True
    else:
        raise ValueError(f"sampler lạ: {mode}")

    common = dict(num_workers=nw, pin_memory=True, persistent_workers=nw > 0)
    train_loader = DataLoader(
        train_ds, batch_size=bs, sampler=sampler, shuffle=shuffle,
        drop_last=True, **common,  # drop_last=True để mixup luôn có batch chẵn
    )
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, **common)
    test_loader = DataLoader(test_ds, batch_size=bs, shuffle=False, **common)
    return train_loader, val_loader, test_loader, train_ds.labels
