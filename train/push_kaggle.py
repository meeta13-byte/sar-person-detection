"""Bundle sar/ and train.py into one script and run it on a Kaggle T4.

usage: python train/push_kaggle.py <kaggle-username> [--smoke]
"""
import base64
import io
import json
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    user, smoke = sys.argv[1], "--smoke" in sys.argv
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for f in sorted((ROOT / "sar").glob("*.py")):
            z.write(f, f"sar/{f.name}")
        z.write(ROOT / "train" / "train.py", "train.py")
    slug = "sar-person-smoke" if smoke else "sar-person-train"
    build = ROOT / "train" / "build"
    build.mkdir(exist_ok=True)
    (build / "run.py").write_text(f'''import base64, io, os, subprocess, sys, zipfile
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics"], check=True)
zipfile.ZipFile(io.BytesIO(base64.b64decode("{base64.b64encode(buf.getvalue()).decode()}"))).extractall("/tmp/code")
env = dict(os.environ, SMOKE="{int(smoke)}", PYTHONPATH="/tmp/code")
subprocess.run([sys.executable, "/tmp/code/train.py"], env=env, check=True)
''')
    (build / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{user}/{slug}", "title": slug, "code_file": "run.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
        "dataset_sources": ["nikolasgegenava/sard-search-and-rescue"],
    }, indent=2))
    subprocess.run(["kaggle", "kernels", "push", "-p", str(build),
                    "--accelerator", "NvidiaTeslaT4"], check=True)


if __name__ == "__main__":
    main()
