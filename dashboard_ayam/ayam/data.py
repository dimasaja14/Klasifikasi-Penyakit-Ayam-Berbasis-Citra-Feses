"""Membaca dataset foto: cari semua gambar, tentukan kelas dari nama folder, buat kunci unik per foto.

Fungsi di file ini DIPAKAI JUGA di notebook latih Colab (disalin persis), supaya kunci foto
yang tersimpan di split.json dan test_predictions.csv sama dengan yang dibaca dashboard.
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

try:  # dipakai saat diimpor sebagai paket; saat disalin ke notebook, nilainya didefinisikan di sel sebelumnya
    from .config import IMG_EXT, SPLIT_DIR_NAMES
except ImportError:  # pragma: no cover
    pass


def make_keys(df: pd.DataFrame) -> list[str]:
    """Kunci unik tiap foto. Normalnya 'kelas/namafile'. Kalau bentrok (mis. train/cocci/1.jpg dan test/cocci/1.jpg
    sama-sama ada) dipakai 'folder_induk/kelas/namafile', dan jika masih bentrok, path relatif lengkap."""
    for builder in (
        lambda r: f"{r.cls}/{r.fname}",
        lambda r: f"{r.parent2}/{r.cls}/{r.fname}",
        lambda r: r.rel,
    ):
        keys = [builder(r) for r in df.itertuples()]
        if len(set(keys)) == len(keys):
            return keys
    return list(df["rel"])


def scan_dataset(root) -> pd.DataFrame:
    """Pindai folder dataset. Kelas = nama folder yang langsung memuat foto (folder 'train'/'test'/'val' diabaikan
    sebagai kelas). Kolom: path, rel, fname, cls, parent2, split_dir, key."""
    root = Path(root)
    rows, no_class = [], 0
    if root.exists():
        for dirpath, _dirs, files in os.walk(root):
            dp = Path(dirpath)
            for f in files:
                if Path(f).suffix.lower() not in IMG_EXT:
                    continue
                parent = dp.name
                if parent.lower() in SPLIT_DIR_NAMES or dp == root:
                    no_class += 1  # foto tanpa folder kelas
                    continue
                rel = (dp / f).relative_to(root).as_posix()
                parts = Path(rel).parts
                split_dir = next((p for p in parts[:-2] if p.lower() in SPLIT_DIR_NAMES), "")
                rows.append({
                    "path": str(dp / f), "rel": rel, "fname": f, "cls": parent,
                    "parent2": parts[-3] if len(parts) >= 3 else "", "split_dir": split_dir.lower(),
                })

    # Format Kaggle Chicken Disease: foto disimpan rata di Train/, sedangkan
    # pasangan nama file-label ada di train_data.csv.
    if not rows:
        for csv_path in sorted(root.rglob("*data*.csv")):
            table = pd.read_csv(csv_path)
            image_col = next((c for c in table.columns if c.lower() in {"image", "images", "filename", "file"}), None)
            label_col = next((c for c in table.columns if c.lower() in {"label", "labels", "class", "classes"}), None)
            if not image_col or not label_col:
                continue
            for item in table[[image_col, label_col]].itertuples(index=False, name=None):
                fname, label = str(item[0]), str(item[1])
                candidates = [
                    csv_path.parent / fname,
                    csv_path.parent / "Train" / fname,
                    root / fname,
                    root / "Train" / fname,
                ]
                image_path = next((p for p in candidates if p.is_file()), None)
                if image_path is None:
                    continue
                rel = image_path.relative_to(root).as_posix()
                rows.append({
                    "path": str(image_path),
                    "rel": rel,
                    "fname": fname,
                    "cls": label,
                    "parent2": "Train",
                    "split_dir": "train",
                })
            if rows:
                no_class = max(0, no_class - len(rows))
                break
    df = pd.DataFrame(rows, columns=["path", "rel", "fname", "cls", "parent2", "split_dir"])
    if len(df):
        df = df.sort_values(["cls", "rel"]).reset_index(drop=True)
        df["key"] = make_keys(df)
    else:
        df["key"] = []
    df.attrs["no_class"] = no_class
    return df
