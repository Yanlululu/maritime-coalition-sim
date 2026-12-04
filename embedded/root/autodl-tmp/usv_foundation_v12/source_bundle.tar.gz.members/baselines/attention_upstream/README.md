# Attention architecture provenance

`provenance.json` pins the architecture source revisions and exact file SHA256s.
HeteroMRTA's original attention network and parameters are included under its
Apache-2.0 license, retained at `HeteroMRTA/LICENSE`. Those files are unmodified.

No public license declaration was found for the pinned SADCHER repository.
Its source is **not redistributed here or in release assets**. For a local
research smoke, explicitly acquire the three pinned author files into a cache:

```console
python -X utf8 baselines/attention_upstream/fetch_sadcher.py --source-root /path/to/cache/SADCHER
```

Pass that directory to `scheduling.attention_smoke.smoke_attention_wrappers` via
`sadcher_source_root`. The loader checks every pinned file hash and uses the
original full network forward; the repository adapter has no heuristic fallback.
The supplied feature mapping is a USV adaptation with 9 robot / 8 task features.
Published native-domain weights require their own compatible feature mapping.

Smoke networks are explicitly random-initialized **untrained_smoke** models.
They test forward signatures, hard constraints, physical-clock isolation and
integration only. They are not trained baselines and establish no performance.
Training/evaluating an attention policy requires explicit source and checkpoint
provenance and strict, complete weight loading.
