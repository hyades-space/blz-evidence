#!/usr/bin/env python3
"""Mutation check for csdp.acceptance (HYA-1121): every clause of the record, the bootstrap and the
decision rule must be load-bearing, so each mutant below must make the acceptance tests fail.

Usage (from the repo root, with pytest importable):
    python scripts/mutants_acceptance.py

Each mutant replaces exactly one snippet of bindings/python/csdp/acceptance.py, runs
bindings/python/tests/test_acceptance.py, and restores the file. A mutant the tests do not kill is
printed as SURVIVED and the script exits 1. The file is restored even on interrupt, and its hash is
checked at the end.
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "hyades_evidence" / "acceptance.py"
TESTS = ROOT / "tests" / "test_acceptance.py"

MUTANTS: list[tuple[str, str, str]] = [
    # (name, original snippet, replacement)
    ("no Bonferroni split", "return 1.0 - (1.0 - confidence) / criteria", "return confidence"),
    ("seed from 60 bits", "return int(digest[:16], 16)", "return int(digest[:15], 16)"),
    ("non-compact canonical bytes", 'separators=(",", ":")', 'separators=(", ", ": ")'),
    ("ascii-escaped canonical bytes", "ensure_ascii=False, separators", "ensure_ascii=True, separators"),
    ("floor quantile index", "k = math.ceil(level * resamples)", "k = math.floor(level * resamples)"),
    ("lower bound off by one", "lower=float(replicates[row, resamples - k])",
     "lower=float(replicates[row, resamples - k - 1])"),
    ("unpaired difference", "diff = cand - base", "diff = cand - base[::-1]"),
    ("unpaired replicate indices", "replicates[row, first:first + count] = values.take(idx).mean(axis=1)",
     "replicates[row, first:first + count] = values.take(np.roll(idx, row)).mean(axis=1)"),
    ("stream gamma changed", "_GAMMA = 0x9E3779B97F4A7C15", "_GAMMA = 0x9E3779B97F4A7C17"),
    ("finaliser shift changed", "z ^= z >> u64(27)", "z ^= z >> u64(26)"),
    ("counter starts at zero", "z = np.arange(start + 1, start + count + 1, dtype=u64)",
     "z = np.arange(start, start + count, dtype=u64)"),
    ("seed ignored", "    z += u64(seed)\n", ""),
    ("multiply-high drops the low product", "    z += low\n", ""),
    ("replicates overlap across batches", "_resample_indices(seed, first * n, count * n, n)",
     "_resample_indices(seed, first, count * n, n)"),
    ("last batch overruns", "count = min(per_batch, resamples - first)", "count = per_batch"),
    ("baseline finiteness unchecked", "if not (np.isfinite(cand).all() and np.isfinite(base).all()):",
     "if not np.isfinite(cand).all():"),
    ("seed above uint64 accepted", "if not 0 <= seed < 1 << 64:", "if not 0 <= seed:"),
    ("2**32 examples accepted", "if n >= 1 << 32:", "if n > 1 << 32:"),
    ("nested input accepted", "if cand.shape != (n,) or base.shape != (n,):", "if False:"),
    ("shorter baseline accepted", "if len(baseline) != n:", "if len(baseline) > n:"),
    ("changed identities ignored", "    if not evidence.identities_match:\n",
     "    if False:\n"),
    ("isolation ignored", "    if not _test_data_hidden(manifest, evidence.isolation):\n",
     "    if False:\n"),
    ("isolation matches any node", "h.node_key == p.node_key and h.run_id", "True and h.run_id"),
    ("isolation matches any run", "h.run_id == p.run_id and h.scope", "True and h.scope"),
    ("isolation ignores the scope", "and h.scope == SCOPE_INPUTS", "and True"),
    ("isolation needs no execution", "        and len(h.executions) > 0\n", "        and True\n"),
    ("empty candidate producer matches", "return bool(p.node_key and p.run_id) and any(",
     "return any("),
    ("empty candidate run matches", "return bool(p.node_key and p.run_id) and any(",
     "return bool(p.node_key) and any("),
    ("empty candidate node matches", "return bool(p.node_key and p.run_id) and any(",
     "return bool(p.run_id) and any("),
    ("parsed scope defaults to inputs", 'scope=h.get("scope", ""))', "scope=h.get(\"scope\", SCOPE_INPUTS))"),
    ("parsed isolation dropped", 'isolation=parse_isolation(e.get("isolation")),',
     "isolation=Isolation(),"),
    ("isolation not emitted", '            "isolation": self.isolation.to_manifest(),\n', ""),
    ("verify skips the limitation", "if TEST_DATA_LIMITATION not in record.limitations:", "if False:"),
    ("limitation text drifts", '"through briefs or feedback.")', '"through briefs.")'),
    ("test set dropped from the hash", '            "test_set": self.test_set.to_manifest(),\n', ""),
    ("test set producer dropped from the hash",
     'out["producer"] = {"run_id": self.producer.run_id, "node_key": self.producer.node_key}',
     'out["producer"] = {"run_id": self.producer.run_id, "node_key": ""}'),
    ("unset test set producer emitted as empty", "        if self.producer is not None:\n",
     "        if True:\n            self.producer = self.producer or TestSetProducer()\n"),
    ("statistics_error ignored", "if evidence.statistics_error or statistics is None:",
     "if statistics is None:"),
    ("support off by one", "if statistics.n < manifest.decision.min_support:",
     "if statistics.n < manifest.decision.min_support - 1:"),
    ("evaluator metric unchecked", "if statistics.reported_metric is not None and not math.isclose(",
     "if False and statistics.reported_metric is not None and not math.isclose("),
    ("absolute met on the mean", "abs_met, abs_exceeded = cand.upper <= d.absolute_limit",
     "abs_met, abs_exceeded = cand.mean <= d.absolute_limit"),
    ("absolute exceeded on the mean", "cand.lower > d.absolute_limit", "cand.mean > d.absolute_limit"),
    ("relative met on the mean", "rel_met, rel_exceeded = diff.upper <= d.relative_margin",
     "rel_met, rel_exceeded = diff.mean <= d.relative_margin"),
    ("relative exceeded at equality", "diff.lower > d.relative_margin", "diff.lower >= d.relative_margin"),
    ("higher-better margin sign", "rel_met, rel_exceeded = diff.lower >= -d.relative_margin",
     "rel_met, rel_exceeded = diff.lower >= d.relative_margin"),
    ("higher-better absolute sides swapped",
     "abs_met, abs_exceeded = cand.lower >= d.absolute_limit, cand.upper < d.absolute_limit",
     "abs_met, abs_exceeded = cand.upper >= d.absolute_limit, cand.lower < d.absolute_limit"),
    ("fail needs both criteria", "if abs_exceeded or rel_exceeded:", "if abs_exceeded and rel_exceeded:"),
    ("pass needs one criterion", "if abs_met and rel_met:", "if abs_met or rel_met:"),
    ("seed not checked", "            and s.seed == seed_from(evidence_hash(manifest)))",
     "            and True)"),
    ("resamples not checked", "and s.resamples == manifest.uncertainty.resamples",
     "and True"),
    ("bound order not checked",
     "ordered = all(b.lower <= b.mean <= b.upper for b in (s.candidate, s.baseline, s.difference))",
     "ordered = True"),
    ("reported metric finiteness unchecked", "        values.append(s.reported_metric)\n",
     "        pass\n"),
    ("verify skips the hash", "if record.evidence_hash != evidence_hash(record.manifest):", "if False:"),
    ("verify skips the reasons", "elif reasons != record.reasons:", "elif False:"),
    ("verify accepts unregistered reasons",
     "unknown = [r for r in record.reasons if r not in REASONS]", "unknown = []"),
    ("int64 emitted as a number", '"min_support": str(self.decision.min_support)',
     '"min_support": self.decision.min_support'),
    ("unset reported_metric emitted", "        if self.reported_metric is not None:  # proto3 optional",
     "        if True:  # proto3 optional"),
    ("undecided verdict blank", "else VERDICT_UNSPECIFIED", 'else ""'),
    ("unknown verdict tolerated", 'raise ValueError(f"unknown verdict {raw!r}") from None',
     "verdict = None"),
    ("evaluator dropped from the hash", '"evaluator": {\n                "code_artifact_id"',
     '"evaluator_": {\n                "code_artifact_id"'),
    ("required attestation ignored", "if not attestation_satisfies(observed, manifest.required_attestation):", "if False:"),
]


def run_tests() -> bool:
    """True when the acceptance tests pass."""
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    env.pop("PYTHONDONTWRITEBYTECODE", None)
    done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider",
                           str(TESTS)], cwd=ROOT, env=env, capture_output=True, text=True)
    return done.returncode == 0


def main() -> int:
    original = TARGET.read_text()
    digest = hashlib.sha256(original.encode()).hexdigest()
    if not run_tests():
        print("the unmutated tests fail; fix them first")
        return 2
    survived = []
    try:
        for name, old, new in MUTANTS:
            if original.count(old) != 1:
                print(f"STALE   {name}: snippet found {original.count(old)} times")
                survived.append(name)
                continue
            TARGET.write_text(original.replace(old, new))
            killed = not run_tests()
            print(f"{'killed ' if killed else 'SURVIVED'} {name}")
            if not killed:
                survived.append(name)
    finally:
        TARGET.write_text(original)
    assert hashlib.sha256(TARGET.read_text().encode()).hexdigest() == digest
    print(f"{len(MUTANTS) - len(survived)}/{len(MUTANTS)} killed")
    return 1 if survived else 0


if __name__ == "__main__":
    sys.exit(main())
