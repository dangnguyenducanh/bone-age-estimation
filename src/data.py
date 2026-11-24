"""RSNA Bone Age: labels, split, square-padded preprocessing cache, torch Dataset with augmentation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

DATA = Path(__file__).resolve().parent.parent / "data"
RAW = DATA / "boneage-training-dataset" / "boneage-training-dataset"
SIZE = 512
CACHE = DATA / f"hands_{SIZE}"
MEAN_RGB, STD_RGB = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])  # ImageNet encoder


def load_labels(seed=42):
    """id, boneage (months), male (0/1), split. One X-ray per child, so a row split is a patient split.

    The Kaggle test set has no bone ages, so train/val/test (80/10/10) all come from the labeled
    training CSV, stratified by sex and 5 bone-age bins.
    """
    df = pd.read_csv(DATA / "boneage-training-dataset.csv")
    df["male"] = df["male"].astype(float)
    strata = df.male.astype(int).astype(str) + "_" + pd.qcut(df.boneage, 5, labels=False).astype(str)
    rest, test = train_test_split(df.index, test_size=0.1, stratify=strata, random_state=seed)
    train, val = train_test_split(rest, test_size=1 / 9, stratify=strata[rest], random_state=seed)
    df["split"] = "train"
    df.loc[val, "split"], df.loc[test, "split"] = "val", "test"
    return df


def load_hand(path, size=SIZE):
    """Pad to a square first so the hand keeps its proportions, then resize."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    h, w = img.shape
    s = max(h, w)
    pad = np.zeros((s, s), np.uint8)
    pad[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = img
    return cv2.resize(pad, (size, size), interpolation=cv2.INTER_AREA)


def _cache_one(i):
    out = CACHE / f"{i}.png"
    if not out.exists():
        tmp = CACHE / f"{i}.tmp.png"
        cv2.imwrite(str(tmp), load_hand(RAW / f"{i}.png"))
        tmp.replace(out)


def build_cache(workers=16):
    """Preprocess every X-ray once (originals are up to 2080x1600) -> data/hands_512/<id>.png."""
    CACHE.mkdir(exist_ok=True)
    ids = pd.read_csv(DATA / "boneage-training-dataset.csv").id.tolist()
    with ProcessPoolExecutor(workers) as ex:
        list(ex.map(_cache_one, ids, chunksize=64))
    print(f"cache: {len(list(CACHE.glob('*.png')))} / {len(ids)} images")


def augment(img, rng):
    """Small rotation, shift, scale and brightness/contrast change (X-rays come from different machines).
    No horizontal flip: every image is a LEFT hand."""
    h, w = img.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-10, 10), rng.uniform(0.95, 1.05))
    m[:, 2] += rng.uniform(-0.05, 0.05, 2) * (w, h)
    img = cv2.warpAffine(img, m, (w, h), borderValue=0)
    return np.clip(img * rng.uniform(0.85, 1.15) + rng.uniform(-15, 15), 0, 255).astype(np.uint8)


def to_tensor(img):
    x = np.repeat((img.astype(np.float32) / 255)[..., None], 3, -1)
    return torch.from_numpy(((x - MEAN_RGB) / STD_RGB).transpose(2, 0, 1).astype(np.float32))


class Hands(torch.utils.data.Dataset):
    def __init__(self, df, mean, std, augment=False):
        self.ids, self.male = df.id.values, df.male.values.astype(np.float32)
        self.target = ((df.boneage.values - mean) / std).astype(np.float32)  # normalized target
        self.augment = augment

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        img = cv2.imread(str(CACHE / f"{self.ids[i]}.png"), cv2.IMREAD_GRAYSCALE)
        if self.augment:
            img = augment(img, np.random.default_rng())
        return to_tensor(img), torch.tensor([self.male[i]]), torch.tensor(self.target[i])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", action="store_true", help="build the 512 px preprocessing cache")
    if ap.parse_args().cache:
        build_cache()
    # self-check: padding keeps proportions, split is disjoint and complete
    tall = np.full((200, 100), 255, np.uint8)
    cv2.imwrite(str(DATA / "_selfcheck.png"), tall)
    sq = load_hand(DATA / "_selfcheck.png", size=100)
    (DATA / "_selfcheck.png").unlink()
    assert sq.shape == (100, 100) and sq[:, :20].max() == 0 and sq[:, 30:70].min() == 255  # black side bars
    if (DATA / "boneage-training-dataset.csv").exists():
        df = load_labels()
        assert df.id.is_unique and set(df.split) == {"train", "val", "test"}
        print(df.split.value_counts().to_dict(), "boneage mean/std:", round(df.boneage.mean(), 1), round(df.boneage.std(), 1))
    print("data self-check ok")
