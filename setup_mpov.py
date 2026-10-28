import argparse
import hashlib
import json
from pathlib import Path
import shutil
import urllib.request
import zipfile


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--arcface", action="store_true", help="Include the InsightFace non-commercial research model")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent / "mpov"
    catalog = json.loads((root / "models.json").read_text())
    destination = root / "runtime" / "models"
    destination.mkdir(parents=True, exist_ok=True)
    entries = list(catalog["models"].values())
    for entry in entries:
        entry["url"] = f'https://media.githubusercontent.com/media/opencv/opencv_zoo/{catalog["opencv_commit"]}/models/{entry["path"]}'
    if args.arcface:
        entries.append({**catalog["arcface"], "file": "buffalo_l.zip"})
    receipt = {}
    for entry in entries:
        target = destination / entry["file"]
        if not target.exists() or hashlib.sha256(target.read_bytes()).hexdigest() != entry["sha256"]:
            partial = target.with_suffix(target.suffix + ".part")
            print(f'Downloading {entry["file"]}', flush=True)
            with urllib.request.urlopen(entry["url"], timeout=120) as response, partial.open("wb") as output:
                shutil.copyfileobj(response, output)
            if hashlib.sha256(partial.read_bytes()).hexdigest() != entry["sha256"]:
                raise RuntimeError(f'Checksum mismatch: {entry["file"]}')
            partial.replace(target)
        receipt[entry["file"]] = {"sha256": entry["sha256"], "url": entry["url"], "license": entry["license"]}
        if entry["file"] == "buffalo_l.zip":
            with zipfile.ZipFile(target) as archive:
                member = next(name for name in archive.namelist() if Path(name).name == "w600k_r50.onnx")
                with archive.open(member) as source, (destination / "w600k_r50.onnx").open("wb") as output:
                    shutil.copyfileobj(source, output)
            receipt["w600k_r50.onnx"] = {"sha256": hashlib.sha256((destination / "w600k_r50.onnx").read_bytes()).hexdigest(), "archive": "buffalo_l.zip"}
        print(f'Verified {entry["file"]}', flush=True)
    (destination / "receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
