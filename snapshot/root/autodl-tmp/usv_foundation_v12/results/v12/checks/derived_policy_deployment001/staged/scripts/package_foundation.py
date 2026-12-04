"""Prepare evidence-checked release assets, without publishing or modifying inputs.

Every archive is an independent tar.gz containing whole source files. Files are
streamed directly into one archive at a time; there is no copied staging tree.
The decimal 2 GB limit is strict, including compression/container overhead.
An individual file too large for a volume is rejected, never truncated.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
VERSION = "v1.2-foundation"
MAX_ARCHIVE_BYTES = 2_000_000_000
from data.foundation_gates import MANDATORY_GROUPS
REQUIRED_GATES = set(MANDATORY_GROUPS)

TEXT_SUFFIXES = {".json", ".jsonl", ".md", ".txt", ".log", ".csv", ".yaml", ".yml", ".toml", ".sh", ".ps1", ".py", ".ini", ".cfg", ".pem", ".key"}
SECRET_PATTERNS = (
    re.compile(rb"gh[pousr]_[A-Za-z0-9]{20,}"),
    re.compile(rb"github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(rb"sk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{24,}"),
    re.compile(rb"-----BEGIN (?:[A-Z ]* )?PRIVATE KEY-----"),
    re.compile(rb'''["'](?:password|github_token|api_key|access_token)["']\s*:\s*["'][^"'\r\n]{8,}["']''', re.I),
)


class PackageError(ValueError):
    """Refusal before release preparation; evidence is left intact."""


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def within(path, root):
    return path == root or root in path.parents


def no_links(path):
    """Reject symlinks and Windows junctions in every existing path component."""
    path = Path(os.path.abspath(path))
    for component in (*reversed(path.parents), path):
        try:
            info = component.lstat()
        except FileNotFoundError:
            continue
        reparse = getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
        if stat.S_ISLNK(info.st_mode) or reparse:
            raise PackageError("Symlink or reparse-point input/output paths are forbidden")
    return path.resolve()


def member_name(value):
    name = str(value)
    path = PurePosixPath(name)
    if (not name or path.is_absolute() or "\\" in name or ":" in name or
            any(part in {"", ".", ".."} for part in name.split("/")) or
            any(ord(char) < 32 or ord(char) == 127 for char in name)):
        raise PackageError("Unsafe relative archive member or referenced path")
    return name


def relative_file(root, relative):
    path = no_links(Path(root) / member_name(relative))
    if not within(path, Path(root).resolve()) or not path.is_file():
        raise PackageError("Missing or escaped evidence file: " + member_name(relative))
    return path


def validate_roots(evidence_root, training_root, diagnostics, output):
    evidence, training = no_links(evidence_root), no_links(training_root)
    diagnostics = [no_links(p) for p in diagnostics]
    output = no_links(output)
    roots = [evidence, training, *diagnostics]
    if any(not p.is_dir() for p in roots):
        raise PackageError("Every explicitly supplied input must be an existing directory")
    if any(within(output, p) or within(p, output) for p in roots):
        raise PackageError("Output must not contain, or be contained in, any input directory")
    if within(evidence, training):
        raise PackageError("Training root must not contain the full evidence root")
    for index, directory in enumerate(diagnostics):
        if any(within(directory, other) or within(other, directory)
               for other in [evidence, training, *diagnostics[:index]]):
            raise PackageError("Diagnostic roots must be disjoint from each other and the main evidence")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise PackageError("Output must be new or empty; existing release assets are never overwritten")
    return evidence, training, diagnostics, output


def validate_gate_document(document):
    gates = document.get("gates", {})
    if document.get("schema") != "usv-foundation-gates-v1" or document.get("overall_status") != "PASS":
        raise PackageError("Actual acceptance_gates.json is not PASS")
    if not REQUIRED_GATES <= set(gates):
        raise PackageError("Missing user-required gates: " + ", ".join(sorted(REQUIRED_GATES - set(gates))))
    bad = [name for name, value in gates.items()
           if ((name in REQUIRED_GATES and value.get("mandatory") is not True) or
               (value.get("mandatory", True) and value.get("status") != "PASS"))]
    if bad:
        raise PackageError("Required gates must actually be mandatory and PASS: " + ", ".join(sorted(bad)))
    return {name: {"status": value["status"], "mandatory": value.get("mandatory", True)}
            for name, value in sorted(gates.items())}


def validate_actual_checks(directory):
    path = relative_file(directory, "actual_checks.json")
    document = read_json(path)
    rows = document.get("checks", [])
    from scripts.check_foundation import tested_source_hashes
    if document.get('source_unchanged_during_checks') is not True or document.get('tested_source_sha256') != tested_source_hashes():
        raise PackageError('Actual tests were not executed against the unchanged current source')
    if document.get("schema") != "usv-foundation-checks-v1" or not isinstance(rows, list):
        raise PackageError("Missing actual check execution records")
    if len(rows) != 2 or {row.get("name") for row in rows} != {"pytest", "smoke"}:
        raise PackageError("Exactly one real pytest and smoke receipt is required")
    output = []
    for row in rows:
        if row.get("executed") is not True or type(row.get("exit_code")) is not int or row["exit_code"] != 0 or not row.get("command") or not row.get("finished_at_utc"):
            raise PackageError("pytest and smoke must have actually executed successfully")
        log = relative_file(directory, row.get("log", "__missing__"))
        digest = sha256(log)
        if digest != row.get("log_sha256") or log.stat().st_size == 0:
            raise PackageError("Actual check log is empty or disagrees with its SHA256")
        if row["name"] == "pytest" and not re.search(r"\b[1-9][0-9]* passed\b", log.read_text(encoding="utf-8", errors="replace")):
            raise PackageError("pytest log has no actual positive pass count")
        if row['name'] == 'pytest':
            from scripts.check_foundation import junit_counts
            junit=relative_file(directory,row.get('junit','__missing__'))
            counts=junit_counts(junit)
            if sha256(junit)!=row.get('junit_sha256') or counts!=row.get('test_counts') or not counts['lean_gate_passed']:
                raise PackageError('Require40–60actualpassingtests,zero skips,and intact JUnit receipt')
        if row['name']=='smoke':
            smoke=relative_file(directory,row.get('smoke_json','__missing__'))
            if sha256(smoke)!=row.get('smoke_sha256') or read_json(smoke).get('status')!='PASS':
                raise PackageError('Actual smoke JSON does not match its execution receipt')
        output.append({"name": row["name"], "executed": True, "exit_code": 0,
                       "log": "evidence/checks/" + member_name(row["log"]), "sha256": digest})
    return output


def validate_full_checkpoint(saved, mode, seed):
    expected_baseline = "ARBoids" if mode == "fusion" else "SAC"
    settings, training = saved.get("config", {}), saved.get("training", {})
    required = {"actor", "critic", "target", "actor_optimizer", "critic_optimizer", "alpha_optimizer", "log_alpha"}
    if mode == "fusion":
        required |= {"log_adapter_alpha", "adapter_alpha_optimizer"}
    if (saved.get("checkpoint_kind") != "full_training_state" or
            settings.get("seed") != seed or settings.get("policy_mode") != mode or settings.get("baseline") != expected_baseline or
            any(training.get(key) is None for key in required) or int(training.get("updates", 0)) <= 0 or
            saved.get("replay") is None or saved.get("numpy_rng") is None or saved.get("torch_cpu_rng") is None):
        raise PackageError("lower.pt must retain the matching complete training, replay, optimizer and RNG state")


def verify_report_inputs(evidence, training):
    """Read only the report's allowlisted project/evidence/training references."""
    document = read_json(relative_file(evidence, "report/checksums.json"))
    if document.get("algorithm") != "SHA256" or document.get("all_evaluation_evidence_hashed") is not True or not document.get("files"):
        raise PackageError("Full report must hash all referenced raw evaluation evidence")
    verified = {}
    for row in document["files"]:
        path = no_links(row["path"])
        if not any(within(path, root) for root in (evidence, training, ROOT)) or not path.is_file():
            raise PackageError("A report checksum references missing or non-allowlisted input")
        if path in verified:
            raise PackageError("Duplicate report checksum entry")
        if path.stat().st_size != row.get("bytes") or sha256(path) != row.get("sha256"):
            raise PackageError("Evidence or implementation changed after the report; rebuild the actual report")
        verified[path] = row["sha256"]
    for relative in ("report/FOUNDATION_REPORT.md", "report/report.json", "report/acceptance_gates.json",
                     "report/training_curves.pdf", "report/representative_trajectories.pdf", "report/release_evidence_audit.json", "checks/actual_checks.json",
                     "checks/interface_audit.json", "checks/pytest-junit.xml", "report/credential_scan.json", "single/evaluation_manifest.json", "multi/evaluation_manifest.json", "ch4/dataset.jsonl", "ch5/dataset.jsonl"):
        if relative_file(evidence, relative) not in verified:
            raise PackageError("Report checksum coverage is incomplete: " + relative)
    return verified


def validate_release_audit(document):
    sections = document.get("sections", {})
    required = {"fusion", "provenance", "trajectories", "reinforcement", "ch5"}
    if (document.get("schema") != "usv-release-evidence-audit-v1" or document.get("passed") is not True or
            not required <= set(sections) or not document.get("inspected_files") or
            any(sections[name].get("passed") is not True or sections[name].get("errors") or
                sections[name].get("error_count") != 0 for name in required)):
        raise PackageError("Actual read-only release evidence audit and all five sections must PASS")
    counts = {name: sections[name].get("counts", {}) for name in required}
    expected_counts = (("provenance", "main_checkpoints", 6), ("provenance", "episode_records", 7200),
                       ("fusion", "audited_episodes", 7200), ("trajectories", "episode_npz_files", 7200),
                       ("reinforcement", "episode_event_logs", 7200))
    if (any(counts[section].get(key) != expected for section, key, expected in expected_counts) or
            not isinstance(counts["ch5"].get("rows"), int) or counts["ch5"]["rows"] < 3000 or
            counts["ch5"].get("audited_rows") != counts["ch5"]["rows"]):
        raise PackageError("Release evidence audit did not inspect every required episode and Ch5 row")
    return {name: sections[name]["counts"] for name in sorted(required)}


def preflight(evidence, training):
    gate_path = relative_file(evidence, "report/acceptance_gates.json")
    gates = validate_gate_document(read_json(gate_path))
    release_audit = validate_release_audit(read_json(relative_file(evidence, "report/release_evidence_audit.json")))
    checks = validate_actual_checks(evidence / "checks")
    interface=read_json(relative_file(evidence,'checks/interface_audit.json'))
    scan=read_json(relative_file(evidence,'report/credential_scan.json'))
    if interface.get('passed') is not True or scan.get('passed') is not True:
        raise PackageError('Interface audit and actual credential scan must both PASS')
    complete = read_json(relative_file(evidence, "pipeline_complete.json"))
    if complete.get("version") != VERSION or complete.get("status") != "PASS" or not complete.get("completed_at_utc"):
        raise PackageError("Full pipeline has no genuine completed PASS receipt")
    for key, relative in (("report_sha256", "report/FOUNDATION_REPORT.md"), ("acceptance_gates_sha256", "report/acceptance_gates.json"),
                          ("checkpoint_manifest_sha256", "main_checkpoint_manifest.json"), ("report_checksums_sha256", "report/checksums.json")):
        if sha256(relative_file(evidence, relative)) != complete.get(key):
            raise PackageError("Completed pipeline receipt no longer matches its evidence")
    report = read_json(relative_file(evidence, "report/report.json"))
    if report.get("foundation_version") != VERSION or report.get("overall_status") != "PASS" or report.get("gates") != read_json(gate_path)["gates"]:
        raise PackageError("Machine-readable report and acceptance gates disagree")
    pipeline = read_json(relative_file(evidence, "pipeline_manifest.json"))
    seeds = pipeline.get("definition", {}).get("seeds", [])
    if len(seeds) != 3 or len(set(seeds)) != 3 or any(type(seed) is not int for seed in seeds):
        raise PackageError("This release packager requires six formal runs: two roles and three distinct seeds")
    from scripts.full_foundation import main_checkpoints
    from control.sac import read_checkpoint
    _, current = main_checkpoints(training, seeds)
    declared = read_json(relative_file(evidence, "main_checkpoint_manifest.json"))
    identities = {(row["role"], row["seed"]): row for row in declared.get("models", [])}
    if declared.get("version") != VERSION or len(declared.get("models", [])) != 6 or set(identities) != {(m, s) for m in ("fusion", "sac") for s in seeds}:
        raise PackageError("Six formally frozen role/seed identities are required")
    models = []
    for model in current:
        mode, seed = model["role"], model["seed"]
        prior = identities[mode, seed]
        if any(prior.get(key) != model.get(key) for key in ("sha256", "provenance_sha256", "selected_checkpoint_SAC_updates")):
            raise PackageError("Frozen evaluation controller differs from the supplied formal training run")
        run = training / f"{mode}_seed_{seed}"
        required = ["config.json", "requested_config.json", "provenance.json", "summary.json", "train.jsonl", "validation.jsonl", "lower.pt", "best.pt"]
        if model.get('selection_evidence'):
            required += ['averaged_validation.jsonl','averaged_policy_summary.json','random_initial_validation.json','initial.pt']
        else:
            required += ['selection.json','stable_best.pt']
        for name in required:
            if relative_file(run, name).stat().st_size == 0:
                raise PackageError("A required main training artifact is empty")
        if not list((run / "checkpoints").glob("validation_*.pt")):
            raise PackageError("Actual validation policy snapshots are missing")
        provenance = read_json(run / "provenance.json")
        if provenance.get("mode") != mode or provenance.get("seed") != seed:
            raise PackageError("Formal training provenance has an inconsistent role or seed")
        saved = read_checkpoint(run / "lower.pt")
        validate_full_checkpoint(saved, mode, seed)
        updates = int(saved["training"]["updates"])
        if updates < model["selected_checkpoint_SAC_updates"]:
            raise PackageError("Final training snapshot predates the selected validation policy")
        del saved
        selected_relative = Path(model['checkpoint']).relative_to(run.resolve()).as_posix()
        stable = read_checkpoint(relative_file(run, selected_relative))
        if stable.get("checkpoint_kind") != "inference_only":
            raise PackageError("Selected policy must use the declared v1.2 inference snapshot contract")
        del stable
        models.append({"role": mode, "seed": seed, "directory": f"training/{mode}_seed_{seed}",
                       "selected_checkpoint":selected_relative, "selected_checkpoint_sha256": model["sha256"],
                       "selection_kind":'fixed_final_actor_parameter_mean' if model.get('selection_evidence') else 'raw_stable_best',
                       "provenance_sha256": model["provenance_sha256"],
                       "selected_checkpoint_SAC_updates": model["selected_checkpoint_SAC_updates"], "final_training_updates": updates})
    verified = verify_report_inputs(evidence, training)
    # Passing JSON alone is insufficient: require the complete measured grid on disk.
    for mode, expected in (("single", 4800), ("multi", 2400)):
        manifest_path = relative_file(evidence, mode + "/evaluation_manifest.json")
        manifest = read_json(manifest_path)
        definition = manifest.get("definition", {})
        records = list((evidence / mode / "episodes").rglob("*.json"))
        if definition.get("partial") is not False or set(definition.get("trained_seeds", [])) != set(seeds) or len(records) != expected:
            raise PackageError("Incomplete formal three-seed evaluation grid: " + mode)
        for path in records:
            if path.resolve() not in verified:
                raise PackageError("A raw evaluation record is not protected by the report checksums")
            record = read_json(path)
            for key in ("trajectory", "events"):
                target = relative_file(evidence / mode, record.get(key, "__missing__"))
                if target not in verified:
                    raise PackageError("A raw trajectory/event log is not protected by the report checksums")
    for kind, minimum in (("ch4", 15000), ("ch5", 3000)):
        summary = read_json(relative_file(evidence, kind + "/collection_summary.json"))
        path = relative_file(evidence, kind + "/dataset.jsonl")
        with path.open(encoding="utf-8") as stream:
            count = sum(bool(line.strip()) for line in stream)
        if count < minimum or summary.get("labels") != count or summary.get("dataset_sha256") != sha256(path):
            raise PackageError("Real collection count or checksum does not meet the required minimum: " + kind)
    for relative in ("calibration/efficacy_calibration.json", "calibration/calibration_fit_receipt.json", "scenario_audit.json"):
        relative_file(evidence, relative)
    for seed in seeds:
        relative_file(evidence, f"calibration/dev_seed_{seed}/dataset.jsonl")
    return {"gates": gates, "actual_checks": checks, "main_runs": models, "release_evidence_audit": release_audit,
            "pipeline_complete_sha256": sha256(evidence / "pipeline_complete.json"),
            "acceptance_gates_sha256": sha256(gate_path)}, verified


@dataclass(frozen=True)
class Asset:
    source: Path
    root: Path
    member: str
    size: int
    identity: tuple
    expected_sha256: str | None = None


def identity(info):
    return (info.st_size, info.st_mtime_ns, info.st_dev, info.st_ino)


def inventory(root, prefix, verified=None):
    root = no_links(root)
    output = []

    def visit(directory):
        for path in sorted(directory.iterdir()):
            resolved = no_links(path)
            if not within(resolved, root):
                raise PackageError("Input escaped its explicitly supplied root")
            info = path.lstat()
            if stat.S_ISDIR(info.st_mode):
                visit(path)
            elif stat.S_ISREG(info.st_mode):
                name = member_name(prefix + "/" + path.relative_to(root).as_posix())
                if path.name.endswith((".tmp", ".partial")):
                    raise PackageError("Unfinished temporary input exists; finish its producing task first")
                output.append(Asset(resolved, root, name, info.st_size, identity(info), (verified or {}).get(resolved)))
            else:
                raise PackageError("Only regular files may be archived; devices, sockets and FIFOs are forbidden")
    visit(root)
    return output


def collect_groups(evidence, training, diagnostics, receipt, verified):
    groups = {}
    for row in receipt["main_runs"]:
        name = f"{row['role']}_seed_{row['seed']}"
        groups["training-" + name] = inventory(training / name, "training/" + name, verified)
    all_training = inventory(training, "training", verified)
    known = {asset.source for rows in groups.values() for asset in rows}
    extras = [asset for asset in all_training if asset.source not in known]
    if any(asset.source.parent != training for asset in extras):
        raise PackageError("Training root contains an unrecognized run/directory; use a dedicated formal training root")
    if extras:
        groups["training-orchestration"] = extras
    for name in ("single", "multi", "ch4", "ch5", "calibration", "report", "checks"):
        groups[name] = inventory(evidence / name, "evidence/" + name, verified)
        if not groups[name]:
            raise PackageError("Required evidence collection is empty: " + name)
    known = {asset.source for rows in groups.values() for asset in rows}
    extra_evidence = [asset for asset in inventory(evidence, "evidence", verified) if asset.source not in known]
    if any(len(PurePosixPath(asset.member).parts) > 2 and PurePosixPath(asset.member).parts[1] != "console" for asset in extra_evidence):
        raise PackageError("Unexpected evidence subdirectory outside the explicit pipeline allowlist")
    groups["pipeline"] = extra_evidence
    for index, directory in enumerate(diagnostics, 1):
        rows = inventory(directory, f"diagnostics/diagnostic_{index:02d}")
        if not rows:
            raise PackageError("An explicitly requested diagnostic directory is empty")
        groups[f"diagnostic-{index:02d}"] = rows
    members = [asset.member for rows in groups.values() for asset in rows]
    if len(members) != len(set(members)):
        raise PackageError("Duplicate archive member names")
    return groups


def scan_credentials(asset):
    """Fail without printing matched bytes; originals are never sanitized/replaced."""
    if asset.source.name.lower() in {".env", "id_rsa", "id_ed25519", "credentials.json", "credentials"}:
        raise PackageError("Credential-like filename found in inputs; package refused")
    if any(pattern.search(asset.member.encode("utf-8")) for pattern in SECRET_PATTERNS):
        raise PackageError("Potential credential in a filename; no matched content is printed")
    if asset.source.suffix.lower() not in TEXT_SUFFIXES:
        return
    tail = b""
    with asset.source.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            window = tail + block
            if any(pattern.search(window) for pattern in SECRET_PATTERNS):
                raise PackageError("Potential credential detected in a text input; no matched content is printed")
            tail = window[-512:]


def tar_info(asset):
    info = tarfile.TarInfo(asset.member)
    info.size, info.mode, info.mtime = asset.size, 0o644, 0
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    return info


def tar_member_bytes(asset):
    return len(tar_info(asset).tobuf(tarfile.PAX_FORMAT)) + ((asset.size + 511) // 512) * 512


def padded_tar_size(member_bytes):
    size = member_bytes + 1024
    return math.ceil(size / tarfile.RECORDSIZE) * tarfile.RECORDSIZE


def tar_size(assets):
    return padded_tar_size(sum(tar_member_bytes(a) for a in assets))


def compressed_upper_bound(raw_bytes):
    # Deliberately conservative allowance for deflate blocks and gzip headers.
    return raw_bytes + math.ceil(raw_bytes / 100) + 4096


def plan_parts(groups, maximum=MAX_ARCHIVE_BYTES):
    if not 32768 <= maximum <= MAX_ARCHIVE_BYTES:
        raise PackageError("Archive limit must be between 32768 and 2000000000 bytes")
    plans = []
    for group, assets in groups.items():
        current, accumulated = [], 0
        for asset in assets:
            member_bytes = tar_member_bytes(asset)
            if compressed_upper_bound(padded_tar_size(member_bytes)) >= maximum:
                raise PackageError("One source file cannot fit a safe archive volume: " + asset.member + "; increase an artificially lowered limit or archive that file with a separately reviewed split format")
            if current and compressed_upper_bound(padded_tar_size(accumulated + member_bytes)) >= maximum:
                plans.append((group, current))
                current, accumulated = [], 0
            current.append(asset)
            accumulated += member_bytes
        if current:
            plans.append((group, current))
    counts = defaultdict(int)
    output = []
    for group, assets in plans:
        counts[group] += 1
        output.append({"name": f"{VERSION}-{group}.part-{counts[group]:03d}.tar.gz", "group": group,
                       "assets": assets, "source_bytes": sum(a.size for a in assets), "tar_bytes": tar_size(assets),
                       "compressed_upper_bound_bytes": compressed_upper_bound(tar_size(assets))})
    return output


class BoundedHashWriter:
    def __init__(self, stream, maximum, directory, reserve):
        self.stream, self.maximum, self.directory, self.reserve = stream, maximum, directory, reserve
        self.size, self.digest, self.next_disk_check = 0, hashlib.sha256(), 0

    def write(self, block):
        if self.size + len(block) >= self.maximum:
            raise PackageError("Actual archive would reach the strict upload-size limit")
        if self.size >= self.next_disk_check:
            if shutil.disk_usage(self.directory).free < self.reserve + len(block):
                raise PackageError("Free disk space fell below the reserved margin; inputs remain intact")
            self.next_disk_check = self.size + (16 << 20)
        written = self.stream.write(block)
        if written != len(block):
            raise PackageError("Short archive write")
        self.digest.update(block)
        self.size += written
        return written

    def flush(self):
        return self.stream.flush()


class HashingReader:
    def __init__(self, stream):
        self.stream, self.digest, self.size = stream, hashlib.sha256(), 0

    def read(self, count=-1):
        block = self.stream.read(count)
        self.digest.update(block)
        self.size += len(block)
        return block


def write_archive(plan, output, maximum=MAX_ARCHIVE_BYTES, reserve=1 << 30):
    destination = Path(output) / member_name(plan["name"])
    partial = destination.with_suffix(destination.suffix + ".partial")
    if destination.exists() or partial.exists():
        raise PackageError("Archive destination exists; never overwrite a prior package attempt")
    files = []
    try:
        with partial.open("xb") as stream:
            writer = BoundedHashWriter(stream, maximum, output, reserve)
            with gzip.GzipFile(filename="", mode="wb", compresslevel=6, fileobj=writer, mtime=0) as compressed:
                with tarfile.open(mode="w|", fileobj=compressed, format=tarfile.PAX_FORMAT) as archive:
                    for asset in plan["assets"]:
                        path = no_links(asset.source)
                        if not within(path, asset.root) or identity(path.stat()) != asset.identity:
                            raise PackageError("Source changed during packaging: " + asset.member)
                        flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
                        with os.fdopen(os.open(path, flags), "rb") as original:
                            if identity(os.fstat(original.fileno())) != asset.identity:
                                raise PackageError("Source changed before it could be opened: " + asset.member)
                            reader = HashingReader(original)
                            archive.addfile(tar_info(asset), reader)
                            digest = reader.digest.hexdigest()
                            if reader.size != asset.size or identity(os.fstat(original.fileno())) != asset.identity:
                                raise PackageError("Source size or identity changed while streaming: " + asset.member)
                            if asset.expected_sha256 and digest != asset.expected_sha256:
                                raise PackageError("Streaming hash disagrees with measured evidence: " + asset.member)
                        files.append({"path": asset.member, "bytes": asset.size, "sha256": digest})
            writer.flush()
            os.fsync(stream.fileno())
        if partial.stat().st_size != writer.size or writer.size >= maximum:
            raise PackageError("Final archive size verification failed")
        os.replace(partial, destination)
        return {"path": destination.name, "group": plan["group"], "bytes": writer.size,
                "sha256": writer.digest.hexdigest(), "source_bytes": plan["source_bytes"], "files": files}
    except BaseException:
        if partial.exists():
            partial.unlink()  # Only this invocation's newly owned temporary archive.
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-root", type=Path, required=True)
    parser.add_argument("--training-root", type=Path, required=True)
    parser.add_argument("--diagnostics-root", type=Path, action="append", default=[])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-archive-bytes", type=int, default=MAX_ARCHIVE_BYTES, help="Strict decimal-byte limit; may only lower the 2 GB ceiling")
    parser.add_argument("--reserve-free-bytes", type=int, default=1 << 30, help="Disk space retained beyond the conservative total archive estimate")
    parser.add_argument("--plan-only", action="store_true", help="Verify real evidence and print the disk/volume estimate without writing archives")
    args = parser.parse_args(argv)
    if args.reserve_free_bytes < 0:
        parser.error("reserve-free-bytes must be nonnegative")
    evidence, training, diagnostics, output = validate_roots(args.evidence_root, args.training_root, args.diagnostics_root, args.out)
    receipt, verified = preflight(evidence, training)
    groups = collect_groups(evidence, training, diagnostics, receipt, verified)
    plans = plan_parts(groups, args.max_archive_bytes)
    for rows in groups.values():
        for asset in rows:
            scan_credentials(asset)
    existing_parent = output
    while not existing_parent.exists():
        existing_parent = existing_parent.parent
    source_count = sum(len(p["assets"]) for p in plans)
    metadata_allowance = source_count * 1024 + (1 << 20)
    estimate = {"source_files": source_count, "source_bytes": sum(p["source_bytes"] for p in plans),
                "archive_count": len(plans), "compressed_upper_bound_bytes": sum(p["compressed_upper_bound_bytes"] for p in plans),
                "metadata_allowance_bytes": metadata_allowance, "reserve_free_bytes": args.reserve_free_bytes,
                "available_bytes_before": shutil.disk_usage(existing_parent).free}
    estimate["required_free_bytes"] = estimate["compressed_upper_bound_bytes"] + metadata_allowance + args.reserve_free_bytes
    print(json.dumps({"event": "verified_package_plan", **estimate}, sort_keys=True), flush=True)
    if estimate["required_free_bytes"] > estimate["available_bytes_before"]:
        raise PackageError("Conservative archive estimate exceeds free disk space; no input or prior research is deleted")
    if args.plan_only:
        return 0
    output.mkdir(parents=True, exist_ok=True)
    archives = []
    for plan in plans:
        archive = write_archive(plan, output, args.max_archive_bytes, args.reserve_free_bytes)
        archives.append(archive)
        print(json.dumps({"event": "archive_written", "path": archive["path"], "bytes": archive["bytes"], "sha256": archive["sha256"]}), flush=True)
    for rows in groups.values():
        for asset in rows:
            if no_links(asset.source) != asset.source or identity(asset.source.stat()) != asset.identity:
                raise PackageError("A source changed before packaging finished; no completion manifest will be written")
    document = {"schema": "usv-foundation-release-assets-v1", "foundation_version": VERSION,
                "prepared_at_utc": datetime.now(timezone.utc).isoformat(), "published": False,
                "archive_format": "independent tar.gz parts containing whole files; extract every part into one destination",
                "strict_archive_size_limit_bytes": args.max_archive_bytes, "evidence_verification": receipt,
                "source_policy": "Only explicit task roots; relative member names; regular files; no symlinks; original file bytes retained",
                "repository_code_and_frozen_libraries": "Provided separately by the matching Git release, not duplicated into these evidence archives",
                "estimate": estimate, "actual_archive_bytes": sum(a["bytes"] for a in archives),
                "available_bytes_after_archives": shutil.disk_usage(output).free, "archives": archives}
    payload = (json.dumps(document, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    if len(payload) >= args.max_archive_bytes:
        raise PackageError("ARTIFACTS.json itself would exceed the configured asset limit")
    artifact_path = output / "ARTIFACTS.json"
    with artifact_path.with_suffix('.json.partial').open("xb") as stream:
        stream.write(payload)
    lines = [f"{row['sha256']}  {row['path']}\n" for row in archives]
    lines.append(f"{hashlib.sha256(payload).hexdigest()}  ARTIFACTS.json\n")
    checksum_bytes = "".join(lines).encode("utf-8")
    if len(checksum_bytes) >= args.max_archive_bytes:
        raise PackageError("SHA256SUMS itself would exceed the configured asset limit")
    with (output / "SHA256SUMS.partial").open("xb") as stream:
        stream.write(checksum_bytes)
    artifact_path.with_suffix('.json.partial').replace(artifact_path)
    (output/'SHA256SUMS.partial').replace(output/'SHA256SUMS')
    from data.records import atomic_json
    atomic_json(output/'PACKAGE_COMPLETE.json', {'foundation_version':VERSION, 'prepared_not_published':True,
                'artifacts_sha256':hashlib.sha256(payload).hexdigest(), 'sha256sums_sha256':hashlib.sha256(checksum_bytes).hexdigest(),
                'completed_at_utc':datetime.now(timezone.utc).isoformat()})
    print(json.dumps({"event": "package_prepared_not_published", "archives": len(archives),
                      "archive_bytes": document["actual_archive_bytes"], "metadata_bytes": len(payload) + len(checksum_bytes),
                      "available_bytes_after": shutil.disk_usage(output).free}), flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (PackageError, OSError, KeyError, ValueError) as exc:
        print("Package refused: " + str(exc), file=sys.stderr)
        raise SystemExit(2)
