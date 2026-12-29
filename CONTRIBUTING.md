# Contributing to `blazerops-evidence`

Contributions are welcome under the Apache-2.0 license.

## Design invariants

1. **Zero third-party runtime dependencies in core.** `blazerops_evidence` must
   import cleanly on Python 3.11+ with only the standard library (`numpy` is
   strictly optional under the `[bootstrap]` extra for `paired_bootstrap`).
2. **Wire compatibility.** Never drift `canonical_bytes`, `evidence_hash`,
   `evaluation_hash`, or the `RunBom` v1 schema without an explicit schema
   version bump.
3. **Every acceptance clause is load-bearing.** All acceptance mutants in
   `scripts/mutants_acceptance.py` must remain killed.

## Local checks

```bash
python -m pip install -e '.[test]'
pytest -q
python scripts/mutants_acceptance.py
python examples/geospatial_verifiable_pipeline.py
```
