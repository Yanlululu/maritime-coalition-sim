"""Explicitly acquire pinned author source into a user-selected research cache.

No license grant is inferred. Do not include the resulting cache in release
assets. Existing nonmatching files are never overwritten.
"""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    args = parser.parse_args()
    bundled = Path(__file__).resolve().parent
    destination = args.source_root.resolve()
    if bundled == destination or bundled in destination.parents:
        raise ValueError("Use an external research cache, not the vendored release directory.")
    source = json.loads((bundled / "provenance.json").read_text(encoding="utf-8"))["sources"]["SADCHER"]
    for relative, info in source["files"].items():
        target = destination / relative
        content = target.read_bytes() if target.exists() else urlopen(info["source_url"], timeout=30).read()
        if hashlib.sha256(content).hexdigest() != info["sha256"]:
            raise ValueError(f"Pinned source mismatch: {relative}")
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
    print(json.dumps({"source_root": str(destination), "source_revision": source["source_revision"],
                      "file_count": len(source["files"]), "license": None, "release_redistribution": False}))


if __name__ == "__main__":
    main()
