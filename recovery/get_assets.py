"""Authenticated GitHub release download with bounded memory and checked resume."""
from __future__ import annotations
import concurrent.futures as futures
import contextlib
import hashlib
import http.client
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import threading
import time
import urllib.parse

REPO = "Yanlululu/maritime-coalition-sim"
TAG = "v1.2-dev-snapshot-20261216"
HOSTS = {"release-assets.githubusercontent.com", "objects.githubusercontent.com", "github-releases.githubusercontent.com"}
CHUNK = 16 * 1024**2


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def valid(p, row):
    return (p.is_file() and not p.is_symlink() and p.stat().st_size == row["size"]
            and digest(p) == row["sha256"])


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def credential():
    result = subprocess.run(["gh", "auth", "git-credential", "get"],
                            input=b"protocol=https\nhost=github.com\n\n",
                            capture_output=True, timeout=30)
    fields = dict(s.split(b"=", 1) for s in result.stdout.splitlines() if b"=" in s)
    require(not result.returncode and fields.get(b"password"), "Log in to GitHub CLI with read access to the private repository")
    return fields[b"password"].decode()


def signed_url(asset_id):
    # Send the account credential only to GitHub's API using verified TLS.
    with contextlib.closing(http.client.HTTPSConnection("api.github.com", timeout=60)) as client:
        client.request("GET", f"/repos/{REPO}/releases/assets/{int(asset_id)}",
                       headers={"User-Agent": "usv-github-recovery", "Accept": "application/octet-stream",
                                "Authorization": "Bearer " + credential(), "Cache-Control": "no-cache"})
        result = client.getresponse()
        url = result.getheader("Location", "")
        u = urllib.parse.urlsplit(url)
        require(result.status in (302, 307) and u.scheme == "https" and u.hostname in HOSTS
                and not u.username and not u.password and u.port in (443, None),
                f"Cannot retrieve asset {asset_id} (API HTTP {result.status})")
        return url


def range_to_file(url, path, start, end, total):
    u = urllib.parse.urlsplit(url)
    require(u.scheme == "https" and u.hostname in HOSTS, "Unrecognized asset host")
    offset = path.stat().st_size if path.exists() else 0
    require(offset <= end-start+1, "Oversized partial download")
    if offset == end-start+1:
        return
    headers = {"User-Agent": "usv-restore", "Accept-Encoding": "identity"}
    if start+offset or end+1 != total:
        headers["Range"] = f"bytes={start+offset}-{end}"
    with contextlib.closing(http.client.HTTPSConnection(u.hostname, timeout=100)) as client:
        client.request("GET", u.path + ("?" + u.query if u.query else ""), headers=headers)
        response = client.getresponse()
        if response.status in (401, 403, 404, 618):
            raise PermissionError("temporary link expired")
        if "Range" in headers:
            require(response.status == 206 and response.getheader("Content-Range") ==
                    f"bytes {start+offset}-{end}/{total}", "Server did not honor range")
        else:
            require(response.status == 200, f"Data HTTP {response.status}")
        require(int(response.getheader("Content-Length", -1)) == end-start+1-offset, "Unexpected response size")
        with path.open("ab") as f:
            while True:
                b = response.read1(512 * 1024)
                if not b:
                    break
                require(f.tell()+len(b) <= end-start+1, "Invalid chunk")
                f.write(b)
        require(path.stat().st_size == end-start+1, "Incomplete response")


class Partial:
    def __init__(self, dest, row, provider=signed_url):
        self.row, self.provider = row, provider
        self.lock = threading.Lock()
        self.url = None
        self.time = 0
        self.final = dest / row["name"]
        self.parts = dest / (row["name"] + ".partials")
        self.parts.mkdir(exist_ok=True)
        require(not self.parts.is_symlink() and not self.final.is_symlink(), "Symlink in download folder")
        self.spans = [(i, min(row["size"], i+CHUNK)-1) for i in range(0, row["size"], CHUNK)]

    def one(self, start, end):
        p = self.parts / str(start)
        require(not p.is_symlink(), "Symlink in partial download")
        if p.exists() and p.stat().st_size > end-start+1:
            require(p.is_file(), "Unsafe partial download")
            p.unlink()
        if p.exists() and p.stat().st_size == end-start+1:
            return
        for attempt in range(10):
            try:
                with self.lock:
                    if not self.url or time.monotonic()-self.time > 1300:
                        self.url = self.provider(self.row["id"])
                        self.time = time.monotonic()
                    address = self.url
                range_to_file(address, p, start, end, self.row["size"])
                return
            except Exception as exc:
                if isinstance(exc, PermissionError) or attempt in (3, 7):
                    with self.lock:
                        self.url = None
                if attempt == 9:
                    raise RuntimeError(f'Could not fetch {self.final.name} offset {start} ({type(exc).__name__}). Re-run to resume.') from None
                time.sleep(min(2**attempt, 15) + random.random())

    def finish(self):
        path = self.parts / "assemble"
        require(not path.is_symlink(), "Unsafe temporary file")
        with path.open("wb") as f:
            for start, _ in self.spans:
                with (self.parts / str(start)).open("rb") as chunk:
                    for b in iter(lambda: chunk.read(1024**2), b""):
                        f.write(b)
        if not valid(path, self.row):
            for start, _ in self.spans:
                (self.parts / str(start)).unlink(missing_ok=True)
            raise RuntimeError(f"SHA-256 mismatch for {self.final.name}. Run again to retrieve clean bytes.")
        os.replace(path, self.final)
        for start, _ in self.spans:
            (self.parts / str(start)).unlink()
        self.parts.rmdir()


def download(rows, dest, jobs=6, provider=signed_url):
    dest = Path(dest)
    dest.mkdir(exist_ok=True, parents=True)
    require(not dest.is_symlink(), "Unsafe download directory")
    if os.name == "posix":
        import fcntl
        with contextlib.ExitStack() as locks:
            for row in sorted(rows, key=lambda x: x["name"]):
                name = hashlib.sha256(row["name"].encode()).hexdigest()
                p = dest / (".usv-lock-" + name)
                require(not p.is_symlink(), "Unsafe download lock")
                guard = locks.enter_context(p.open("ab"))
                fcntl.flock(guard.fileno(), fcntl.LOCK_EX)
            return _download(rows, dest, jobs, provider)
    return _download(rows, dest, jobs, provider)


def _download(rows, dest, jobs=6, provider=signed_url):
    """Resume partial assets. Valid existing assets are always checked and reused."""
    dest = Path(dest)
    dest.mkdir(exist_ok=True, parents=True)
    require(1 <= jobs <= 32 and not dest.is_symlink(), "Invalid worker count or destination")
    tasks = {}
    owners = {}
    started = time.monotonic()
    done = 0
    since = started
    with futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        for row in rows:
            name = row["name"]
            require(name not in ("", ".", "..") and Path(name).name == name and "\\" not in name
                    and name not in owners, "Invalid or duplicate asset name")
            if valid(dest / name, row):
                continue
            require(not (dest / name).exists(), "Unexpected existing file " + name)
            obj = Partial(dest, row, provider)
            owners[name] = len(obj.spans)
            for a, b in obj.spans:
                tasks[pool.submit(obj.one, a, b)] = (obj, b-a+1)
        for job in futures.as_completed(tasks):
            job.result()
            obj, size = tasks[job]
            name = obj.row["name"]
            done += size
            owners[name] -= 1
            if owners[name] == 0:
                obj.finish()
                print("SHA256 OK", name, obj.row["size"], flush=True)
            now = time.monotonic()
            if now-since > 75:
                print("Fetched %.1f MiB at %.2f MiB/s" % (done/2**20, done/2**20/(now-started)), flush=True)
                since = now
    return done
