"""Cek isi folder dataset: struktur, jumlah foto per kelas, foto rusak, dan duplikat nama.

Pakai (dari folder proyek):
    .venv\\Scripts\\python.exe scripts\\cek_dataset.py data
"""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image  # noqa: E402

from ayam.config import canon, display_name  # noqa: E402
from ayam.data import scan_dataset  # noqa: E402


def main() -> int:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "data")
    print(f"Folder: {root.resolve()}")
    if not root.exists():
        print("TIDAK ADA. Buat folder itu dan ekstrak dataset ke dalamnya (lihat README.md).")
        return 1
    df = scan_dataset(root)
    print(f"Foto terbaca: {len(df)} | foto tanpa folder kelas (diabaikan): {df.attrs.get('no_class', 0)}")
    if len(df) == 0:
        print("Tidak ada foto. Struktur yang dibaca: .../NAMA_KELAS/foto.jpg (boleh ada train/ dan test/ di atasnya).")
        print("Isi tingkat teratas folder:", [p.name for p in sorted(root.iterdir())][:20])
        return 1
    print("\nKelas (nama folder -> nama dikenali -> jumlah):")
    for c, n in df["cls"].value_counts().items():
        print(f"  {c:<22} -> {display_name(c):<18} {n:>6}")
    names = df["cls"].unique()
    canons = Counter(canon(c) for c in names)
    dup = [k for k, v in canons.items() if v > 1]
    if dup:
        print("\nPERHATIAN: beberapa folder dianggap kelas yang sama:", dup, "(mis. 'cocci' dan 'Coccidiosis'). Pastikan memang begitu.")
    if len(names) != 4:
        print(f"\nPERHATIAN: ditemukan {len(names)} kelas, padahal dataset ini seharusnya 4 (Coccidiosis, Healthy, NCD, Salmonella).")
    if df["split_dir"].str.len().gt(0).any():
        print("\nBagian bawaan dataset (folder):", dict(Counter(df["split_dir"]).most_common()))
        print("Catatan: notebook latih menggabungkan semuanya lalu membagi ulang 70/15/15, jadi pembagian bawaan tidak dipakai.")
    bad, sizes = [], []
    for p in df["path"]:
        try:
            with Image.open(p) as im:
                im.verify()
            with Image.open(p) as im:
                sizes.append(im.size)
        except Exception as e:  # noqa: BLE001
            bad.append((p, type(e).__name__))
    print(f"\nFoto rusak/tidak terbaca: {len(bad)}")
    for p, e in bad[:10]:
        print("  ", p, e)
    if sizes:
        w = sorted(s[0] for s in sizes)
        h = sorted(s[1] for s in sizes)
        mid = len(sizes) // 2
        print(f"Ukuran foto (lebar x tinggi): median {w[mid]}x{h[mid]}, terkecil {w[0]}x{h[0]}, terbesar {w[-1]}x{h[-1]}")
    same = df.groupby("fname")["cls"].nunique()
    n_same = int((same > 1).sum())
    print(f"Nama file yang sama muncul di lebih dari satu kelas: {n_same} (biasanya tidak masalah, kunci foto memakai nama kelas juga)")
    print("\nSelesai. Kirim keluaran ini kalau ada yang aneh.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
