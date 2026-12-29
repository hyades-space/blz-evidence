# blazerops-evidence

The BlazerOps evidence protocol: module-extensible artifact types and edge contracts (Layer 1), execution and custody bills of materials (`RunBom` + `ProofAttestation`, Layer 2), and generalized evaluation and acceptance records (`AcceptanceRecord` + `EvaluationRecord`, Layer 3).

Pure Python with zero runtime dependencies (optional `[bootstrap]` extra for vectorised `paired_bootstrap`).

## Running tests, mutation checks, examples, and benchmarks

```bash
pytest -q
python scripts/mutants_acceptance.py
python examples/tabular_verifiable_pipeline.py
python examples/geospatial_verifiable_pipeline.py
python benchmarks/run_benchmarks.py
```

See `README.pypi.md` for the public package overview and API quickstart, and `THREAT_MODEL.md` for what each attestation level guarantees and what remains outside scope.
