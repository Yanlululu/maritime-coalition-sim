"""Release refusal and streaming integrity tests; fixtures are not experiment data."""
import copy
import hashlib
import io
import json
from pathlib import Path
import stat
import tarfile
from types import SimpleNamespace

import pytest

from scripts.package_foundation import (
    BoundedHashWriter, PackageError, REQUIRED_GATES, inventory, member_name,
    no_links, plan_parts, preflight, scan_credentials, validate_actual_checks,
    validate_full_checkpoint, validate_gate_document, validate_roots, write_archive,
    verify_report_inputs,
)


def gate_fixture():
    return {"schema": "usv-foundation-gates-v1", "overall_status": "PASS",
            "gates": {name: {"mandatory": True, "status": "PASS"} for name in REQUIRED_GATES}}


def test_package_rejects_missing_failed_or_demoted_user_gates():
    document = gate_fixture()
    assert set(validate_gate_document(document)) == REQUIRED_GATES
    document["gates"]["optional_diagnostic"] = {"mandatory": False, "status": "FAIL"}
    assert validate_gate_document(document)["optional_diagnostic"]["status"] == "FAIL"
    for mutation in ("delete", "fail", "demote"):
        broken = copy.deepcopy(document)
        if mutation == "delete":
            del broken["gates"]["fusion_weight_non_collapse"]
        else:
            broken["gates"]["fusion_weight_non_collapse"]["status" if mutation == "fail" else "mandatory"] = "FAIL" if mutation == "fail" else False
        with pytest.raises(PackageError):
            validate_gate_document(broken)


def test_preflight_stops_on_actual_failed_gate_before_loading_weights(tmp_path):
    evidence = tmp_path / "evidence"
    (evidence / "report").mkdir(parents=True)
    document = gate_fixture()
    document["gates"]["data_volume_and_informativeness"]["status"] = "FAIL"
    (evidence / "report" / "acceptance_gates.json").write_text(json.dumps(document))
    with pytest.raises(PackageError, match="data_volume_and_informativeness"):
        preflight(evidence, tmp_path / "no_actual_training")


def test_actual_checks_need_real_receipt_and_unchanged_nonempty_log(tmp_path):
    rows = []
    for name, text in (("pytest", "5 passed in 0.01s\n"), ("smoke", "completed fixture smoke\n")):
        payload = text.encode()
        (tmp_path / (name + ".log")).write_bytes(payload)
        rows.append({"name": name, "executed": True, "exit_code": 0, "command": "unit test only",
                     "finished_at_utc": "2000-01-01T00:00:00+00:00", "log": name + ".log",
                     "log_sha256": hashlib.sha256(payload).hexdigest()})
    path = tmp_path / "actual_checks.json"
    path.write_text(json.dumps({"schema": "usv-foundation-checks-v1", "checks": rows}))
    assert len(validate_actual_checks(tmp_path)) == 2
    (tmp_path / "smoke.log").write_text("changed after check")
    with pytest.raises(PackageError, match="SHA256"):
        validate_actual_checks(tmp_path)
    rows[0]["executed"] = False
    path.write_text(json.dumps({"schema": "usv-foundation-checks-v1", "checks": rows}))
    with pytest.raises(PackageError, match="actually executed"):
        validate_actual_checks(tmp_path)


@pytest.mark.parametrize("name", ["../escape", "/absolute", "C:/drive", "folder\\file", "a//b", "a/./b", "line\nbreak"])
def test_archive_members_reject_escape_and_ambiguous_paths(name):
    with pytest.raises(PackageError):
        member_name(name)


def test_packaging_rejects_output_overlap_and_symlinks(tmp_path):
    evidence, training = tmp_path / "evidence", tmp_path / "training"
    evidence.mkdir()
    training.mkdir()
    with pytest.raises(PackageError, match="contain"):
        validate_roots(evidence, training, [], evidence / "release")
    outside = tmp_path / "outside.txt"
    outside.write_text("must not enter the archive")
    try:
        (evidence / "escape.txt").symlink_to(outside)
    except OSError:
        pytest.skip("host does not permit creation of symlinks")
    with pytest.raises(PackageError, match="Symlink"):
        inventory(evidence, "evidence")


@pytest.mark.parametrize("mode,attributes", [(stat.S_IFLNK, 0), (stat.S_IFREG, 0x400)])
def test_all_platforms_refuse_link_metadata_without_creation_privilege(tmp_path, monkeypatch, mode, attributes):
    path = tmp_path / "link-contract-fixture"
    original = Path.lstat

    def observed_lstat(candidate):
        if candidate == path:
            return SimpleNamespace(st_mode=mode, st_file_attributes=attributes)
        return original(candidate)

    monkeypatch.setattr(Path, "lstat", observed_lstat)
    with pytest.raises(PackageError, match="Symlink or reparse"):
        no_links(path)


def test_report_checksums_cannot_authorize_unrelated_files(tmp_path):
    evidence, training = tmp_path / "evidence", tmp_path / "training"
    (evidence / "report").mkdir(parents=True)
    training.mkdir()
    outside = tmp_path / "other_research.txt"
    outside.write_text("outside explicitly designated directories")
    document = {"algorithm": "SHA256", "all_evaluation_evidence_hashed": True,
                "files": [{"path": str(outside), "bytes": outside.stat().st_size,
                           "sha256": hashlib.sha256(outside.read_bytes()).hexdigest()}]}
    (evidence / "report" / "checksums.json").write_text(json.dumps(document))
    with pytest.raises(PackageError, match="non-allowlisted"):
        verify_report_inputs(evidence, training)


def test_training_snapshot_cannot_silently_drop_replay_or_adapter_optimizer():
    training = {key: {} for key in ("actor", "critic", "target", "actor_optimizer", "critic_optimizer", "alpha_optimizer", "adapter_alpha_optimizer")}
    training.update(updates=5, log_alpha=0., log_adapter_alpha=0.)
    saved = {"checkpoint_kind": "full_training_state", "config": {"seed": 41, "policy_mode": "fusion", "baseline": "ARBoids"},
             "training": training, "replay": {"fixture": True}, "numpy_rng": {}, "torch_cpu_rng": []}
    validate_full_checkpoint(saved, "fusion", 41)
    broken = copy.deepcopy(saved)
    broken["replay"] = None
    with pytest.raises(PackageError, match="complete training"):
        validate_full_checkpoint(broken, "fusion", 41)
    broken = copy.deepcopy(saved)
    broken["training"]["adapter_alpha_optimizer"] = None
    with pytest.raises(PackageError, match="complete training"):
        validate_full_checkpoint(broken, "fusion", 41)


def test_streamed_parts_preserve_every_file_and_actual_hash(tmp_path):
    source, output = tmp_path / "source", tmp_path / "output"
    source.mkdir()
    output.mkdir()
    originals = {}
    for index in range(4):
        payload = bytes(range(256)) * 80 + bytes([index])
        name = f"sample-{index}.bin"
        (source / name).write_bytes(payload)
        originals["evidence/" + name] = payload
    assets = inventory(source, "evidence")
    plans = plan_parts({"fixture": assets}, maximum=50_000)
    assert len(plans) > 1
    recovered = {}
    for plan in plans:
        record = write_archive(plan, output, maximum=50_000, reserve=0)
        payload = (output / record["path"]).read_bytes()
        assert len(payload) == record["bytes"] < 50_000
        assert hashlib.sha256(payload).hexdigest() == record["sha256"]
        with tarfile.open(output / record["path"], "r:gz") as archive:
            for member in archive.getmembers():
                assert member.isfile() and member.name not in recovered
                recovered[member.name] = archive.extractfile(member).read()
        for row in record["files"]:
            assert row["bytes"] == len(originals[row["path"]])
            assert row["sha256"] == hashlib.sha256(originals[row["path"]]).hexdigest()
    assert recovered == originals
    assert not list(output.glob("*.partial"))
    with pytest.raises(PackageError, match="never overwrite"):
        write_archive(plans[0], output, maximum=50_000, reserve=0)


def test_too_large_single_file_or_mutated_source_is_not_truncated(tmp_path):
    source, output = tmp_path / "source", tmp_path / "output"
    source.mkdir()
    output.mkdir()
    path = source / "large.bin"
    path.write_bytes(b"x" * 45_000)
    assets = inventory(source, "evidence")
    with pytest.raises(PackageError, match="One source file"):
        plan_parts({"fixture": assets}, maximum=50_000)
    plans = plan_parts({"fixture": assets}, maximum=100_000)
    path.write_bytes(b"changed")
    with pytest.raises(PackageError, match="Source changed"):
        write_archive(plans[0], output, maximum=100_000, reserve=0)
    assert not list(output.iterdir())
    assert path.read_bytes() == b"changed"


def test_actual_limit_and_secret_detection_do_not_print_matched_bytes(tmp_path):
    writer = BoundedHashWriter(io.BytesIO(), 5, tmp_path, 0)
    writer.write(b"1234")
    with pytest.raises(PackageError, match="strict upload-size limit"):
        writer.write(b"5")
    path = tmp_path / "fixture.log"
    secret = "gh" + "p_" + "a" * 35
    path.write_text("test fixture: " + secret)
    asset = inventory(tmp_path, "evidence")[0]
    with pytest.raises(PackageError) as error:
        scan_credentials(asset)
    assert secret not in str(error.value)
