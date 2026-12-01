"""Check out the pinned upstream dependencies from this repository's own mirrors."""

import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def git(directory, *args):
    return subprocess.run(["git", "-C", str(directory), *args], check=True,
                          text=True, stdout=subprocess.PIPE).stdout.strip()


def main():
    for name in ("arboids", "heteromrta"):
        subpath = f"third_party/{name}"
        pin = git(ROOT, "ls-files", "--stage", "--", subpath).split()[1]
        git(ROOT, "submodule", "init", "--", subpath)
        target = ROOT / subpath
        if not (target / ".git").exists():
            url = git(ROOT, "config", "--get", f"submodule.{name}.url")
            git(ROOT, "clone", "--no-checkout", "--", url, subpath)
            if name == "arboids":
                # Two upstream directories differ only in case. A sparse checkout
                # keeps the required dynamics usable on Windows and macOS.
                git(target, "sparse-checkout", "set", "--cone", "train/envs", "train/policy")
            git(target, "checkout", "--detach", pin)
            git(ROOT, "submodule", "absorbgitdirs", "--", subpath)
        actual = git(target, "rev-parse", "HEAD")
        if actual != pin:
            raise RuntimeError(f"{subpath} is at {actual}; expected {pin}. Check local work.")
        if name == "arboids" and not (target / "train" / "policy" / "SAC.py").is_file():
            git(target, "sparse-checkout", "add", "train/policy")
        exclude = Path(git(target, "rev-parse", "--path-format=absolute", "--git-path", "info/exclude"))
        exclude.parent.mkdir(parents=True, exist_ok=True)
        existing = exclude.read_text(encoding="utf-8") if exclude.exists() else ""
        if "__pycache__/" not in existing.splitlines():
            with exclude.open("a", encoding="utf-8") as stream:
                stream.write("\n__pycache__/\n")
        print(f"{subpath} {pin}")


if __name__ == "__main__":
    main()
