"""Decode only authenticated data into new, non-overlapping paths."""
from __future__ import annotations
from collections import Counter, defaultdict
import gzip
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tarfile
import tempfile

from get_assets import digest, require, valid, REPO


def at(root, name):
    rel = PurePosixPath(name)
    require(name and "\\" not in name and "\0" not in name and not rel.is_absolute()
            and name == rel.as_posix() and not {"", ".", ".."}.intersection(name.split("/")),
            "Unsafe relative path")
    path = root.joinpath(*rel.parts)
    for part in path.parents:
        if part == root:
            break
        require(not part.is_symlink(), "Unexpected symlink in parent path")
    return path


def ensure_dir(path):
    require(not path.is_symlink(), "Refusing symlink at " + path.name)
    path.mkdir(parents=True, exist_ok=True)


def regular_ok(p, size, code):
    return p.is_file() and not p.is_symlink() and p.stat().st_size == size and digest(p) == code


def staging(dest):
    parent = dest / ".recovery"
    ensure_dir(parent)
    scratch = parent / "scratch"
    ensure_dir(scratch)
    return scratch


def install(p, data, size, code, row, scratch):
    ensure_dir(p.parent)
    if p.exists() or p.is_symlink():
        require(regular_ok(p, size, code), "Refusing to replace " + str(p))
        return
    with tempfile.NamedTemporaryFile(prefix=".usv-restore-", dir=scratch, delete=False) as out:
        tmp = Path(out.name)
        try:
            h = hashlib.sha256()
            for chunk in iter(lambda: data.read(1024**2), b""):
                out.write(chunk)
                h.update(chunk)
            require(out.tell() == size and h.hexdigest() == code, "Member checksum mismatch " + str(p))
            out.close()
            os.chmod(tmp, int(row["mode"]) & 0o777)
            ns = int(row["mtime_ns"])
            os.utime(tmp, ns=(ns, ns))
            # Never replace the user's file, including on an interrupted rerun.
            os.link(tmp, p)
        finally:
            out.close()
            tmp.unlink(missing_ok=True)


class Volumes(io.RawIOBase):
    """A sequential reader. The release need never be concatenated on disk."""
    def __init__(self, paths):
        self.paths = iter(paths)
        self.current = None

    def readable(self):
        return True

    def readinto(self, buffer):
        while True:
            if self.current is None:
                path = next(self.paths, None)
                if path is None:
                    return 0
                self.current = path.open("rb")
            n = self.current.readinto(buffer)
            if n:
                return n
            self.current.close()
            self.current = None

    def close(self):
        if self.current is not None:
            self.current.close()
        super().close()


def read_index(cache, rec):
    f = at(cache, rec["name"])
    require(valid(f, rec), "Inventory digest mismatch " + rec["name"])
    with gzip.open(f, "rb") as src:
        return json.load(src)


def link_target(root, path, target):
    require(not Path(target).is_absolute(), "Absolute target")
    actual = (path.parent / target).resolve(strict=True)
    require(actual.is_relative_to(root.resolve()), "Unsafe link")
    return actual


def restore_group(meta, cache, dest, verify_only=False):
    name = meta["name"]
    root = dest / name if name in ("server", "workstation") else dest
    if not verify_only:
        ensure_dir(root)
        scratch = staging(dest)
    require(not root.is_symlink() and root.is_dir(), "Invalid group directory")
    index = read_index(cache, meta["inventory"])
    require(index["format"] == "usv-byte-manifest-v1" and index["name"] == name
            and index["counts"] == meta["counts"], "Unexpected inventory")
    by_hash = defaultdict(list)
    dirs, links, names = [], [], set()
    for row in index["entries"]:
        path = at(root, row["path"])
        require(path not in names, "Duplicate path")
        names.add(path)
        if row.get("dir"):
            dirs.append((row, path))
            if not verify_only:
                ensure_dir(path)
        elif "target" in row:
            links.append((row, path))
        else:
            by_hash[row["sha256"]].append((row, path))
    require(len(by_hash) == meta["unique"], "Unique file count mismatch")
    if not verify_only:
        volumes = []
        for part in meta["parts"]:
            p = at(cache, part["name"])
            require(valid(p, part), "Missing or corrupt volume " + p.name)
            volumes.append(p)
        seen = set()
        with Volumes(volumes) as chunks, io.BufferedReader(chunks, 1024**2) as stream:
            with tarfile.open(mode="r|gz", fileobj=stream, bufsize=256*1024) as t:
                for member in t:
                    code = member.name.removeprefix("blobs/")
                    require(member.isfile() and member.name == "blobs/" + code
                            and code in by_hash and code not in seen, "Unknown or duplicate blob")
                    seen.add(code)
                    rows = by_hash[code]
                    row, path = rows[0]
                    require(member.size == row["size"], "Wrong blob size")
                    with t.extractfile(member) as src:
                        install(path, src, member.size, code, row, scratch)
                    # Duplicate content is restored as independent files.
                    for extra, copy in rows[1:]:
                        with path.open("rb") as src:
                            install(copy, src, extra["size"], code, extra, scratch)
        require(seen == set(by_hash), "Volume set incomplete")
        for row, path in links:
            link_target(root, path, row["target"])
            if not path.is_symlink():
                path.symlink_to(row["target"])
        for row, path in reversed(dirs):
            os.chmod(path, row["mode"] & 0o777)
            os.utime(path, ns=(row["mtime_ns"], row["mtime_ns"]))
    for row, path in dirs:
        require(path.is_dir() and not path.is_symlink(), "Missing directory " + str(path))
    for row, path in links:
        require(path.is_symlink() and os.readlink(path) == row["target"], "Changed link " + str(path))
        link_target(root, path, row["target"])
    stats = Counter()
    for code, rows in by_hash.items():
        for row, path in rows:
            require(regular_ok(path, row["size"], code), "Restored file does not match " + str(path))
            stats["files"] += 1
            stats["bytes"] += row["size"]
    require(all(stats[k] == meta["counts"][k] for k in ("files", "bytes")), "File totals disagree")
    print("Verified", name, dict(stats), "links", len(links), flush=True)
    return dict(stats, links=len(links), directories=len(dirs))


def restore_history(history, cache, dest, verify_only=False, rehydrate=False):
    stats = Counter()
    all_paths = set()
    root = dest / "history"
    if not verify_only:
        ensure_dir(root)
        scratch = staging(dest)
    require(root.is_dir() and not root.is_symlink(), "Missing history root")
    for item in history:
        index = read_index(cache, item["index"])
        require(index["release_tag"] == item["tag"] and index["repository"] == REPO, "Incorrect legacy archive")
        assets = {a["name"]: a for a in item["volumes"]}
        require(len(index["volumes"]) == len(assets), "Incomplete legacy volumes")
        for v in index["volumes"]:
            desc = assets.pop(v["asset"])
            require(desc["size"] == v["bytes"] and desc["id"] == int(v["asset_id"])
                    and desc["sha256"] == v["sha256"], "Incorrect historical volume")
            rows = {r.get("member", r["path"]): r for r in v["members"]}
            require(len(rows) == len(v["members"]) == v["member_count"], "Duplicate history entry")
            if not verify_only:
                volume = at(cache, desc["name"])
                require(valid(volume, desc), "Missing or corrupt history " + volume.name)
                remain = dict(rows)
                embedded = False
                with tarfile.open(volume, "r|*", bufsize=256*1024) as src:
                    for member in src:
                        if member.name == ".citf-archive-index.json":
                            require(not embedded and member.isfile() and member.size < 8 * 1024**2,
                                    "Invalid embedded history index")
                            with src.extractfile(member) as data:
                                index_data = json.load(data)
                            fields = ("path", "bytes", "sha256", "mode", "mtime_ns")
                            expected = sorted(tuple(r[k] for k in fields) for r in rows.values())
                            stored = sorted(tuple(r[k] for k in fields) for r in index_data["members"])
                            require(index_data["volume"] == desc["name"] and stored == expected,
                                    "Embedded and external history indexes disagree")
                            embedded = True
                            continue
                        require(member.isfile() and member.name in remain, "Unexpected historical tar entry " + member.name)
                        row = remain.pop(member.name)
                        require(member.size == row["bytes"], "Historical file size mismatch")
                        with src.extractfile(member) as data:
                            install(at(root, row["path"]), data, row["bytes"], row["sha256"], row, scratch)
                require(not remain, "Missing historical files")
            for row in rows.values():
                path = at(root, row["path"])
                require(path not in all_paths and regular_ok(path, row["bytes"], row["sha256"]),
                        "Historical file mismatch " + str(path))
                all_paths.add(path)
                if rehydrate and row["path"].startswith("usv_foundation_v12/"):
                    other = at(dest / "server", row["path"])
                    if not verify_only:
                        with path.open("rb") as f:
                            install(other, f, row["bytes"], row["sha256"], row, scratch)
                    require(regular_ok(other, row["bytes"], row["sha256"]), "Overlay failed")
                    stats["rehydrated"] += 1
                stats["files"] += 1
                stats["bytes"] += row["bytes"]
                if row["path"].startswith("usv_foundation_v12/"):
                    stats["v12_files"] += 1
            print("Verified", desc["name"], len(rows), flush=True)
    return dict(stats)


def check_import_trees(root, meta, indexes, rehydrate):
    """Restrict both Python's prefix and application imports to the verified inventories.

    Python can process .pth files before the checkpoint probe runs. Do this from
    the bootstrap interpreter before starting the bundled interpreter.
    """
    allowed = set()
    def allow(rel):
        p = PurePosixPath(rel)
        while p != PurePosixPath(".") and p not in allowed:
            allowed.add(p)
            p = p.parent
    for group in meta["groups"]:
        if group["name"] not in ("runtime", "runtime_metadata", "server"):
            continue
        prefix = "server/" if group["name"] == "server" else ""
        for row in read_index(indexes, group["inventory"])["entries"]:
            allow(prefix + row["path"])
    if rehydrate:
        for archive in meta["history"]:
            for volume in read_index(indexes, archive["index"])["volumes"]:
                for row in volume["members"]:
                    if row["path"].startswith("usv_foundation_v12/"):
                        allow("server/" + row["path"])
    def failed(exc):
        raise exc
    for name in ("runtime", "server"):
        main = root / name
        require(main.is_dir() and not main.is_symlink(), "Invalid import tree")
        for folder, dirs, files in os.walk(main, followlinks=False, onerror=failed):
            rel = PurePosixPath(Path(folder).relative_to(root).as_posix())
            for item in dirs + files:
                require(rel / item in allowed, "Unlisted import-tree entry " + str(rel / item))
    return True


def git(root, *args):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_TERMINAL_PROMPT="0", GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull)
    p = subprocess.run(["git", "-C", str(root), "-c", "core.hooksPath=/dev/null", *args],
                       capture_output=True, env=env)
    require(p.returncode == 0, "Git command failed in " + str(root) + " (" + args[0] + ")")
    return p.stdout


def source_checkout(dest, verify_only=False):
    """Re-create HEAD, original index, and actual dirty files without replacing them."""
    bundles = dest / "bundles"
    repo = dest / "workstation/work/foundation_v12"
    before = json.loads((bundles / "original-status.json").read_bytes())
    base = before["base"]
    source = before["source"]
    name = before["branch"]
    require(repo.is_dir() and not repo.is_symlink(), "No original checkout directory")
    if not (repo / ".git").exists() and not verify_only:
        with tempfile.TemporaryDirectory(dir=dest) as folder:
            stage = Path(folder)
            git(stage, "clone", "--quiet", "--no-checkout", "-b", "main", str(bundles / "research.bundle"), ".")
            git(stage, "read-tree", base)
            git(stage, "config", "core.autocrlf", "true")
            git(stage, "config", "core.filemode", "false")
            git(stage, "remote", "set-url", "origin", f"https://github.com/{REPO}.git")
            git(stage, "branch", name, source)
            os.rename(stage / ".git", repo / ".git")
    require((repo / ".git").is_dir() and not (repo / ".git").is_symlink(), "Missing Git metadata")
    require(git(repo, "rev-parse", "HEAD").decode().strip() == base, "Historical HEAD mismatch")
    require(git(repo, "rev-parse", name).decode().strip() == source, "Snapshot ref mismatch")
    require(git(repo, "write-tree").strip() == git(repo, "rev-parse", base + "^{tree}").strip(), "Original index mismatch")
    git(repo, "fsck", "--connectivity-only")
    pins = json.loads((bundles / "pinned.json").read_bytes())
    modules = {"upstream-arboids-archive": ("refs/ARBoids", "third_party/arboids"),
               "upstream-heteromrta-archive": ("refs/HeteroMRTA", "third_party/heteromrta")}
    require({r["name"] for r in pins} == set(modules), "Wrong submodule set")
    verified = {}
    for row in pins:
        pin = row["sha"]
        bundle = at(bundles, row["path"])
        require(valid(bundle, row), "Invalid submodule bundle")
        for sub in modules[row["name"]]:
            child = at(repo, sub)
            require(git(repo, "rev-parse", "HEAD:" + sub).decode().strip() == pin, "Gitlink mismatch")
            if not (child / ".git").exists() and not verify_only:
                require(not child.exists() or not any(child.iterdir()), "Submodule not empty")
                with tempfile.TemporaryDirectory(dir=dest) as folder:
                    folder = Path(folder)
                    tmp = folder / "checkout"
                    git(folder, "clone", "--quiet", "--no-checkout", "-b", "pinned", str(bundle), str(tmp))
                    git(tmp, "checkout", "--quiet", "--detach", pin)
                    git(tmp, "remote", "set-url", "origin", "https://github.com/Yanlululu/" + row["name"] + ".git")
                    if child.exists():
                        child.rmdir()
                    os.rename(tmp, child)
            require(git(child, "rev-parse", "HEAD").decode().strip() == pin, "Submodule commit mismatch")
            require(not git(child, "status", "--porcelain"), "Submodule differs from recorded commit")
            git(child, "fsck", "--connectivity-only")
            verified[sub] = pin
    status = sorted(r.decode() for r in git(repo, "status", "--porcelain=v1", "--no-renames", "-uall", "-z").split(b"\0") if r)
    require(status == before["status"], "Recovered working tree status differs from original")
    counts = Counter(s[:2] for s in status)
    print("Verified original Git state", base, source, dict(counts), "gitlinks", len(verified), flush=True)
    return {"base": base, "source": source, "gitlinks": verified, "status": dict(counts)}
