"""Fetch the published model and GSM8K files and verify their repository hashes."""
import argparse
import hashlib
import json
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
MODEL_REV = "aa8e72537993ba99e69dfaafa59ed015b17504d1"
DATA_ID = "openai/gsm8k"
DATA_REV = "740312add88f781978c0658806c59bc2815b9866"


def matches(path, entry):
    if not path.exists() or path.stat().st_size != entry["size"]:
        return False
    if "lfs" in entry:
        digest = hashlib.sha256()
        expected = entry["lfs"]["sha256"]
    else:
        digest = hashlib.sha1(f"blob {entry['size']}\0".encode())
        expected = entry["blobId"]
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest() == expected


def fetch_file(job):
    url, entry, path = job
    path.parent.mkdir(parents=True, exist_ok=True)
    if matches(path, entry):
        print("verified existing", path.name, flush=True)
        return
    if path.exists():
        raise FileExistsError(f"Existing file does not match revision: {path}")
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".download") as tmp:
        for attempt in range(3):
            target = f"{url}?download=true&t={time.time_ns()}"
            result = subprocess.run(["curl", "-fsSL", "--connect-timeout", "15",
                                     "--speed-limit", "1024", "--speed-time", "45", "-o", tmp.name, target])
            if result.returncode == 0 and matches(Path(tmp.name), entry):
                # The temp handle removes its original name on close.
                path.hardlink_to(tmp.name)
                print("verified", path.name, entry["size"], flush=True)
                return
        raise RuntimeError(f"Download or digest verification failed: {path.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()
    jobs = []
    for api, route, repo, revision, dest in [
        ("models", "", MODEL_ID, MODEL_REV, args.model),
        ("datasets", "datasets/", DATA_ID, DATA_REV, Path("data/source")),
    ]:
        metadata = json.loads(subprocess.check_output([
            "curl", "-fsSL", "--retry", "3", "--max-time", "45",
            f"https://huggingface.co/api/{api}/{repo}/revision/{revision}?blobs=true"]))
        assert metadata["sha"] == revision
        for entry in metadata["siblings"]:
            name = entry["rfilename"]
            if api == "datasets" and not name.startswith("main/"):
                continue
            if name.startswith("."):
                continue
            jobs.append((f"https://huggingface.co/{route}{repo}/resolve/{revision}/{name}",
                         entry, dest / name))
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(fetch_file, jobs))


if __name__ == "__main__":
    main()
