"""Verify the two pinned upstream trees and exercise HeteroMRTA's original clock."""
import argparse
from hashlib import sha1, sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import subprocess

import numpy as np

SOURCES = {
    "ARBoids": ("taojy687", "67bfd8577c94b1e3a52deca4e77006eba1739c82",
                "1894a3ba45912ba4f3cd73562b0ebe7093f42f14"),
    "HeteroMRTA": ("marmotlab", "db51e29535e34bcaa8cb75f70be3fd28b0027988",
                   "1a605085fe8e210a3a2dd380ed314a4be2b4f0ce"),
}


def git_object(kind, data):
    return sha1(f"{kind} {len(data)}\0".encode() + data).hexdigest()


def tree_id(files):
    entries = {}
    for name, (mode, oid) in files.items():
        head, _, rest = name.partition("/")
        if rest:
            entries.setdefault(head+"/", {})[rest] = (mode, oid)
        else:
            entries[head] = (mode, oid)
    raw = bytearray()
    for key in sorted(entries):
        mode, oid = ("40000", tree_id(entries[key])) if key.endswith("/") else entries[key]
        raw += (mode + " " + key.rstrip("/") + "\0").encode() + bytes.fromhex(oid)
    return git_object("tree", raw)


def verify(root, name):
    account, commit, tree = SOURCES[name]
    folder = root/name
    manifest = root/(name+"-manifest.json")
    if manifest.exists():
        meta = json.loads(manifest.read_bytes())
        if meta["commit"] != commit or meta["tree"] != tree:
            raise ValueError("Wrong upstream revision")
        records = meta["files"]
    else:
        def git(*cmd):
            return subprocess.check_output(["git", "-C", folder, *cmd])
        if git("rev-parse", "HEAD").decode().strip() != commit:
            raise ValueError("Wrong upstream checkout")
        records = []
        for raw in filter(None, git("ls-tree", "-rz", "HEAD").split(b"\0")):
            head, path = raw.split(b"\t", 1)
            mode, _, oid = head.decode().split()
            records.append(dict(path=path.decode(), mode=mode, git_blob_sha1=oid))
    files = {}
    for item in records:
        path = folder/item["path"]
        if not path.resolve().is_relative_to(folder.resolve()) or path.is_symlink():
            raise ValueError("Unexpected upstream path")
        data = path.read_bytes()
        oid = git_object("blob", data)
        if oid != item["git_blob_sha1"] or ("sha256" in item and sha256(data).hexdigest() != item["sha256"]):
            raise ValueError(f"Upstream bytes changed in {name}/{item['path']}")
        files[item["path"]] = (item["mode"], oid)
    if tree_id(files) != tree:
        raise ValueError(f"Incomplete source for {name}")
    return dict(url=f"https://github.com/{account}/{name}", commit=commit, tree=tree, files=len(files))


def original_clock(path):
    spec = spec_from_file_location("original_heteromrta_task_env", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    env = module.TaskEnv.__new__(module.TaskEnv)
    env.task_dic = {0: dict(ID=0, feasible_assignment=False, members=[0,1,2],
                            requirements=np.array([3]), time=5., finished=False)}
    env.agent_dic = {i:dict(route=[0],arrival_time=[t],abilities=[1]) for i,t in enumerate([1.,4.,10.])}
    env.max_waiting_time = 200.
    env.current_time = 0.
    env.depot_dic = {}
    env.task_update()
    task = env.task_dic[0]
    if task["time_start"] != 10. or task["time_finish"] != 15.:
        raise AssertionError("Unexpected upstream arrival clock")
    return dict(arrivals_s=[1.,4.,10.], exogenous_service_s=5.,
                start_s=task["time_start"], finish_s=task["time_finish"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, required=True)
    options = p.parse_args()
    result = {name:verify(options.assets, name) for name in SOURCES}
    result["original_HeteroMRTA_fixture"] = original_clock(options.assets/"HeteroMRTA/env/task_env.py")
    print(json.dumps(result, indent=2))
