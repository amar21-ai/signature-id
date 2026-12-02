"""Run data prep and training on Kaggle GPUs from this PC.

The raw datasets already live on Kaggle, so nothing big is uploaded from here:
a "prep" kernel attaches them and builds the processed set on Kaggle, and the
training kernels read the prep kernel's output.

python ml/scripts/kaggle_run.py code             # upload ml/ (sigver + scripts) as a private dataset; after every code change
python ml/scripts/kaggle_run.py push prep        # build processed data on Kaggle (once, or after preprocessing changes)
python ml/scripts/kaggle_run.py push teacher     # ConvNeXt-Tiny teacher
python ml/scripts/kaggle_run.py push student     # MobileNetV4 student distilled from the teacher (+ ONNX export)
python ml/scripts/kaggle_run.py push baseline    # classic Siamese contrastive baseline
python ml/scripts/kaggle_run.py status <stage>
python ml/scripts/kaggle_run.py fetch <stage>    # download outputs to models/kaggle/<stage>
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "tmp" / "kaggle"

RAW_DATASETS = [
    "mazenmahmoud79/handsign",
    "sinjinir1999/utsignature-verification",
    "ishanikathuria/handwritten-signature-datasets",
    "manishvem/signatures-dataset",
]

_USER = None


def user():
    global _USER
    if _USER is None:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        api.authenticate()  # works with kaggle.json or the newer ~/.kaggle/access_token
        _USER = api.get_config_value("username") or os.environ.get("KAGGLE_USERNAME")
        if not _USER:
            sys.exit("no Kaggle credentials found")
    return _USER


def kaggle(*args, check=True):
    print(">", "kaggle", *args, flush=True)
    return subprocess.run([sys.executable, "-m", "kaggle", *args], check=check)


def upload_code():
    folder = WORK / "ds_code"
    if folder.exists():
        shutil.rmtree(folder)
    shutil.copytree(ROOT / "ml", folder / "ml", ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "kaggle"))
    slug = f"{user()}/sigver-code"
    (folder / "dataset-metadata.json").write_text(json.dumps({"title": "sigver-code", "id": slug, "licenses": [{"name": "other"}]}))
    exists = subprocess.run([sys.executable, "-m", "kaggle", "datasets", "status", slug], capture_output=True).returncode == 0
    if exists:
        kaggle("datasets", "version", "-p", str(folder), "-m", "update", "--dir-mode", "zip", "-r", "zip")
    else:
        kaggle("datasets", "create", "-p", str(folder), "--dir-mode", "zip", "-r", "zip")


COMMON = r'''
import glob, os, subprocess, sys, tarfile, time
inp = "/kaggle/input"
def find(pattern):
    for depth in range(1, 7):
        hits = glob.glob(inp + "/*" * depth + "/" + pattern)
        if hits:
            return hits[0]
    raise FileNotFoundError(pattern)
code = os.path.dirname(os.path.dirname(find("sigver/__init__.py")))   # .../ml
# same OpenCV as the Android app (parity), headless build only
subprocess.run("pip uninstall -y -q opencv-python opencv-contrib-python opencv-python-headless", shell=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "opencv-python-headless==4.10.0.84", "timm>=1.0.15",
                "onnx", "onnxruntime", "onnxscript"], check=True)
env = dict(os.environ, PYTHONPATH=code, HF_HUB_DISABLE_SYMLINKS_WARNING="1")
def run(*args):
    print(">", *args, flush=True)
    subprocess.run([sys.executable, *args], check=True, env=env, cwd=code)
'''

PREP = COMMON + r'''
raw, out = "/tmp/sig/raw", "/tmp/sig/processed"
os.makedirs(raw, exist_ok=True)
links = {
    "asvar": os.path.dirname(find("HandSign-Arabia-Real")),
    "utsig": os.path.dirname(find("UTSig")),
    "cedar_bhsig": os.path.dirname(os.path.dirname(find("CEDAR/CEDAR"))),
    "combined": os.path.dirname(find("signature_ds_combined")),
}
for k, v in links.items():
    print(k, "->", v)
    os.symlink(v, os.path.join(raw, k))
env.update(SIGVER_RAW=raw, SIGVER_OUT=out, SIGVER_WORKERS="4")
run("scripts/build_index.py")
run("scripts/check_dups.py")
run("scripts/merge_dups.py")
t = time.time()
with tarfile.open("/kaggle/working/processed.tar", "w") as tf:
    tf.add(out, arcname="processed")
print("tar done", round(time.time() - t), "s")
'''

TRAIN = COMMON + r'''
tar = find("processed.tar")
with tarfile.open(tar) as tf:
    tf.extractall("/tmp/sig")
data = "/tmp/sig/processed"
teacher = (glob.glob(inp + "/**/teacher_best.pt", recursive=True) or [""])[0]
args = [a.replace("{TEACHER}", teacher) for a in ARGS]
out = "/kaggle/working/out"
os.makedirs(out, exist_ok=True)
run("-m", "sigver.train", "--data", data, "--out", out, "--workers", "4", *args)
role = args[args.index("--role") + 1]
best = f"{out}/{role}_best.pt"
run("-m", "sigver.evaluate", "--ckpt", best, "--data", data, "--split", "test", "--out", f"{out}/test_report.json")
if STAGE.startswith("student"):
    run("-m", "sigver.export", "--ckpt", best, "--data", data, "--out", f"{out}/export")
'''

STAGES = {
    "teacher": ["--role", "teacher", "--backbone", "teacher", "--epochs", "40", "--lr", "6e-4", "--P", "32", "--K", "4", "--F", "2"],
    "student": ["--role", "student", "--backbone", "student", "--epochs", "60", "--lr", "2e-3", "--backbone_mult", "0.3",
                "--P", "32", "--K", "4", "--F", "2", "--teacher", "{TEACHER}"],
    "student_forg": ["--role", "student", "--backbone", "student", "--epochs", "60", "--lr", "2e-3", "--backbone_mult", "0.3",  # P=24: same 192-image batch as before (P=32 with F=4 ran out of GPU memory)
                     "--P", "24", "--K", "4", "--F", "4", "--w_tri", "2.0", "--margin", "0.35", "--select", "skilled",
                     "--patience", "10", "--teacher", "{TEACHER}"],
    "student_noKD": ["--role", "teacher", "--backbone", "student", "--epochs", "60", "--lr", "2e-3", "--backbone_mult", "0.3",
                     "--P", "32", "--K", "4", "--F", "2"],
    "baseline": ["--role", "teacher", "--backbone", "student", "--loss", "contrastive", "--epochs", "40", "--lr", "1e-3"],
    "cross_cedar": ["--role", "teacher", "--backbone", "student", "--exclude", "cedar", "--epochs", "40", "--lr", "2e-3",
                    "--backbone_mult", "0.3"],
}


def slug(stage):
    return f"{user()}/sigver-{stage.replace('_', '-')}"


def push(stage):
    folder = WORK / f"kernel_{stage}"
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    if stage == "prep":
        script, datasets, kernels = PREP, RAW_DATASETS + [f"{user()}/sigver-code"], []
    else:
        script = f"ARGS = {STAGES[stage]!r}\nSTAGE = {stage!r}\n" + TRAIN
        datasets = [f"{user()}/sigver-code"]
        kernels = [slug("prep")] + ([slug("teacher")] if stage.startswith("student") and "{TEACHER}" in STAGES[stage] else [])
    (folder / "run.py").write_text(script)
    meta = {
        "id": slug(stage), "title": f"sigver-{stage.replace('_', '-')}", "code_file": "run.py",
        "language": "python", "kernel_type": "script", "is_private": True,
        "enable_gpu": True,  # prep also uses the GPU (duplicate check)
        "enable_internet": True, "dataset_sources": datasets, "kernel_sources": kernels,
    }
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    kaggle("kernels", "push", "-p", str(folder))


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    cmd = sys.argv[1]
    if cmd == "code":
        upload_code()
    elif cmd == "push":
        push(sys.argv[2])
    elif cmd == "status":
        kaggle("kernels", "status", slug(sys.argv[2]))
    elif cmd == "fetch":
        out = ROOT / "models" / "kaggle" / sys.argv[2]
        out.mkdir(parents=True, exist_ok=True)
        kaggle("kernels", "output", slug(sys.argv[2]), "-p", str(out))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
