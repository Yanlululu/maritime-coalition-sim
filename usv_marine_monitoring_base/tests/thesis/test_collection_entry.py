"""Research collection must not silently bypass trained-policy/profile checks."""
import pytest
from thesis.collect import run


def test_collection_rejects_missing_profile_before_creating_an_experiment(tmp_path):
    checkpoint = tmp_path / 'not-a-policy.pt'
    checkpoint.write_bytes(b'not-a-policy')
    out = tmp_path / 'collection'
    with pytest.raises(ValueError, match='execution profile'):
        run(out, checkpoint, profile=None)
    assert not out.exists()


def test_collection_preflights_the_actual_policy_before_creating_jobs(tmp_path, monkeypatch):
    from thesis import controllers
    checkpoint = tmp_path / 'not-a-policy.pt'
    checkpoint.write_bytes(b'not-a-policy')
    out = tmp_path / 'collection'
    calls = []
    def reject(path, *, baseline):
        calls.append((path, baseline))
        raise ValueError('Untrained actor rejected by deployment loader')
    monkeypatch.setattr(controllers, 'ProfiledFusionController', reject)
    with pytest.raises(ValueError, match='Untrained actor'):
        run(out, checkpoint)
    assert len(calls) == 1 and calls[0][1] == 'ARBoids'
    assert not out.exists()
