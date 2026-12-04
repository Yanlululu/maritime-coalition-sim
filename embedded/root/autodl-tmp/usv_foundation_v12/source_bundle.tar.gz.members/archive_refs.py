"""Create pinned, byte-preserving reference checkouts; protect tracked files."""

import argparse
import os
import stat
import subprocess
from pathlib import Path


PINS = {
    "ARBoids": ("https://github.com/Yanlululu/upstream-arboids-archive.git", "67bfd8577c94b1e3a52deca4e77006eba1739c82"),
    "HeteroMRTA": ("https://github.com/Yanlululu/upstream-heteromrta-archive.git", "db51e29535e34bcaa8cb75f70be3fd28b0027988"),
}


def git(repo, *args):
    return subprocess.check_output(["git", "--no-optional-locks", "-C", str(repo), *args])


def archive(refs):
    refs.mkdir(parents=True, exist_ok=True)
    for name, (url, revision) in PINS.items():
        dest = refs / name
        if not (dest / ".git").exists():
            if dest.exists() and any(dest.iterdir()):
                raise FileExistsError(f"Existing non-Git directory: {dest}")
            subprocess.run(["git", "clone", "--no-checkout", "-c", "core.autocrlf=false", url, str(dest)], check=True)
            if os.name == "nt" and name == "ARBoids":
                train = dest / "train"
                train.mkdir(exist_ok=True)
                # Two different tracked directories in this commit differ only by case.
                subprocess.run(["fsutil", "file", "setCaseSensitiveInfo", str(train), "enable"], check=True)
                git(dest, "config", "core.ignorecase", "false")
            git(dest, "checkout", "--detach", revision)
        if git(dest, "rev-parse", "HEAD").decode().strip() != revision or git(dest, "status", "--porcelain"):
            raise ValueError(f"Existing checkout differs from {name}@{revision}: {dest}")
        paths = [dest / os.fsdecode(x) for x in git(dest, "ls-files", "-z").split(b"\0") if x]
        for path in paths:
            mode = path.stat().st_mode
            if mode & stat.S_IWUSR:
                path.chmod(mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
        print(f"{name} {revision}   {len(paths)} tracked files read-only")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=Path(__file__).resolve().parent.parent / "refs")
    archive(parser.parse_args().dest.resolve())
