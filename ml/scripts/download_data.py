"""Download the raw datasets into data/raw.

Kaggle datasets need a token: put kaggle.json in C:\\Users\\<you>\\.kaggle\\ (or set KAGGLE_API_TOKEN).
Usage: python ml/scripts/download_data.py [--only utsig,cedar,...]
"""
import argparse
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"

GDRIVE = {}  # UTSig is also on Kaggle, so Google Drive is not needed anymore

# downloaded one by one, smallest first (slow connection)
KAGGLE = {
    "asvar": "mazenmahmoud79/handsign",                              # Arabic, 70 writers, genuine + forged
    # "arabic2" (ahmedemadeldeen/arabic-signature-data) is an exact copy of ASVAR -> not used
    "utsig": "sinjinir1999/utsignature-verification",                # Persian, 115 writers, genuine + skilled forgeries
    "cedar_bhsig": "ishanikathuria/handwritten-signature-datasets",  # CEDAR (55) + BHSig260 Bengali (100) + Hindi (160)
    "combined": "manishvem/signatures-dataset",                      # 1487 people, genuine + forged, aggregated (dedup needed)
}


def unzip_all(folder: Path):
    for z in folder.glob("*.zip"):
        with zipfile.ZipFile(z) as f:
            f.extractall(folder)
        z.unlink()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    only = set(x for x in a.only.split(",") if x)
    for name, fid in GDRIVE.items():
        if only and name not in only:
            continue
        d = RAW / name
        d.mkdir(parents=True, exist_ok=True)
        if not any(d.iterdir()):
            import gdown
            gdown.download(id=fid, output=str(d / f"{name}.zip"), quiet=False)
            unzip_all(d)
        print(name, "ok")
    for name, slug in KAGGLE.items():
        if only and name not in only:
            continue
        d = RAW / name
        d.mkdir(parents=True, exist_ok=True)
        if not any(d.iterdir()):
            subprocess.run([sys.executable, "-m", "kaggle", "datasets", "download", "-d", slug, "-p", str(d), "--unzip"], check=True)
        print(name, "ok")


if __name__ == "__main__":
    main()
