from copy import deepcopy

from scripts.build_foundation_report import apply_release_audit


NAMES = ("fusion_weight_non_collapse", "evaluation_provenance", "empirical_training_plateau",
         "shared_multi_controller", "evaluation_records", "physical_holding_duration",
         "multi_target_3seed_and_reinforcement_activity", "ch5_schema_and_real_labels",
         "data_volume_and_informativeness")


def passing_inputs():
    gates = {name: {"status": "PASS", "mandatory": True} for name in NAMES}
    audit = {"passed": True, "sections": {name: {"passed": True, "errors": []} for name in
             ("fusion", "provenance", "trajectories", "reinforcement", "ch5")}}
    return gates, audit


def test_release_audit_cannot_erase_failure_or_missing_evidence():
    gates, audit = passing_inputs()
    gates["fusion_weight_non_collapse"]["status"] = "FAIL"
    gates["evaluation_records"]["status"] = "MISSING"
    apply_release_audit(gates, audit)
    assert gates["fusion_weight_non_collapse"]["status"] == "FAIL"
    assert gates["evaluation_records"]["status"] == "MISSING"


def test_missing_release_section_blocks_previously_passing_gate():
    gates, audit = passing_inputs()
    del audit["sections"]["provenance"]
    apply_release_audit(gates, audit)
    assert gates["evaluation_provenance"]["status"] == "MISSING"
    assert gates["release_evidence_integrity"]["status"] == "MISSING"


def test_actual_transition_failure_blocks_both_ch5_gates():
    gates, audit = passing_inputs()
    audit["passed"] = False
    audit["sections"]["ch5"] = {"passed": False, "errors": ["assignment transition disagrees"]}
    apply_release_audit(gates, audit)
    assert gates["ch5_schema_and_real_labels"]["status"] == "FAIL"
    assert gates["data_volume_and_informativeness"]["status"] == "FAIL"
    assert gates["release_evidence_integrity"]["status"] == "FAIL"


def test_all_audit_sections_required_even_with_true_top_level_claim():
    gates, audit = passing_inputs()
    original = deepcopy(audit)
    audit["sections"]["fusion"]["passed"] = False
    apply_release_audit(gates, audit)
    assert original["passed"] is True
    assert gates["fusion_weight_non_collapse"]["status"] == "FAIL"
    assert gates["release_evidence_integrity"]["mandatory"] is True
    assert gates["release_evidence_integrity"]["status"] == "FAIL"
