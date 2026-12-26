"""Recover only the 96 historical 700k development trajectories from the public snapshot."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import shutil
import sys
import tarfile
import tempfile
import time
from urllib.request import urlopen

from get_assets import REPO, TAG, require, valid
from storage import Volumes, at, read_index

PATTERN = re.compile(r"usv_foundation_v12/results/v12/main_training_attempt003/fusion_seed_(41|73|109)/"
                     r"multi_dev_000700000/records/\d{3}_(Fixed3Parallel|NearestDistance|NoReinforcement|GenericALNS)"
                     r"\.(json|events\.jsonl|npz)")


def main(destination):
    meta = json.loads(Path(__file__).with_name("snapshot.json").read_bytes())
    require(meta["repository"] == REPO and meta["tag"] == TAG, "Unexpected release")
    group = next(g for g in meta["groups"] if g["name"] == "server")
    require(group["inventory"]["sha256"] == "eeefc0a6c9ebf054969c281806c266865369a520011ed5ce687439ba3e463cf8",
            "Unexpected inventory")
    with tempfile.TemporaryDirectory() as tmp:
        def get(entry):
            p = at(Path(tmp), entry["name"])
            for i in range(3):
                try:
                    with urlopen(f"https://github.com/{REPO}/releases/download/{TAG}/{p.name}", timeout=120) as src:
                        with p.open("wb") as out:
                            shutil.copyfileobj(src, out, length=1024**2)
                    require(valid(p, entry), "Release archive mismatch")
                    return p
                except OSError:
                    if i == 2:
                        raise
                    time.sleep(2**i)

        get(group["inventory"])
        rows = [r for r in read_index(Path(tmp), group["inventory"])["entries"]
                if PATTERN.fullmatch(r["path"]) and r.get("sha256") and "target" not in r]
        require(len(rows) == 288 and sum(r["size"] for r in rows) < 80*1024**2, "Unexpected panel")
        destination.mkdir(parents=True, exist_ok=False)
        shutil.copyfile(at(Path(tmp), group["inventory"]["name"]), destination / group["inventory"]["name"])
        with ThreadPoolExecutor(4) as pool:
            paths = list(pool.map(get, group["parts"]))
        wanted = {}
        for row in rows:
            wanted.setdefault(row["sha256"], []).append(row)
        with io.BufferedReader(Volumes(paths)) as stream, tarfile.open(fileobj=stream, mode="r|gz") as archive:
            for member in archive:
                key = member.name.removeprefix("blobs/")
                if key not in wanted:
                    continue
                require(member.isfile() and member.size == wanted[key][0]["size"], "Invalid archive size")
                data = archive.extractfile(member).read()
                require(sha256(data).hexdigest() == key, "Archive payload checksum mismatch")
                for row in wanted.pop(key):
                    path = at(destination, row["path"])
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(data)
        require(not wanted, "Incomplete verification")
        (destination / "trace-index.json").write_text(json.dumps(rows, indent=2))
        print("Verified", len(rows), "archived files")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
