# Threat model

`blz-evidence` is designed so an independent reviewer can verify the custody claims and acceptance decision of a pipeline run offline, without trusting the author, agent, or notebook that produced the result — *up to the explicit attestation level and limitations recorded inside the artifact*.

You still need to review the declared contract dimensions, the acceptance manifest (metric, threshold, minimum support, and required attestation), and the recorded `limitations`. Like any verification protocol, `blz-evidence` guarantees specific properties and deliberately leaves others outside its scope.

## What a verified record guarantees

Assuming the trusted base below is intact and `verify(record)` (or `verify_evaluation(record)`) returns `[]`:

1. **Manifest integrity (`evidence_hash`).** The decision rule, metric, baseline and candidate artifact identities, test-set identity, and required attestation were hashed canonically and match the `evidence_hash` carried in the record. Post-hoc changes to thresholds, test-set digests, or verdicts break verification.
2. **Deterministic decision replay.** Re-running `decide(...)` on the manifest, recorded evidence facts, and stored statistics reproduces the exact `verdict` and `reasons`. Every reason code is registered; unregistered or spoofed reason strings are rejected.
3. **Deterministic resampling.** For `statistical_comparison`, `paired_bootstrap` seeds its SplitMix64 generator directly from `evidence_hash` (not wall-clock or OS entropy) and uses Bonferroni-split bounds (`bound_level(confidence)`). Given the same per-example scores and manifest, two machines produce identical intervals.
4. **Fail-closed attestation.** In a `RunBom`, `effective_attestation()` computes the meet (minimum) across all executed nodes (`platform_attested > self_attested > unattested`). Any executed node missing proof downgrades the whole run to `unattested`. Only nodes explicitly marked `executed=False` (passthrough pointers) are excluded from the meet.
5. **Explicit limitation custody.** An `AcceptanceRecord` fails `verify(...)` if its `limitations` omit the required isolation limitation (by default `TEST_DATA_LIMITATION`, or `DEFAULT_ISOLATION_LIMITATION` for open-source adopters).

## Attestation levels and trust boundaries

`blz-evidence` separates *protocol verification* from *runtime enforcement*:

| Level | Who witnessed the run? | What is defended | What is NOT defended |
| --- | --- | --- | --- |
| `unattested` | No proof attached, or any executed node lacked proof (including sampled development builds) | Prevents accidental promotion when a rule requires `self_attested` or `platform_attested` | Makes no custody claim |
| `self_attested` | The local script, notebook, or CI job emitted its own digests and isolation metadata | Catches accidental contract drift, leaky splits, noisy false wins, and post-hoc tampering of archived records | Does **not** stop a malicious or compromised script from forging its own input hashes or reading the test set and claiming it did not |
| `platform_attested` | An external execution runtime outside the worker sandbox witnessed consumed input bytes, container digests, and holdout isolation | Defends against untrusted user or agent code inside a worker sandbox fabricating input digests or reading hidden holdout inputs directly | Still relies on the external platform's broker, container isolation, and storage integrity |

## What is trusted

- **The `blz-evidence` verifier itself** (`types.py`, `contract.py`, `proof.py`, `bom.py`, `acceptance.py`, `evaluation.py`) and the Python standard library (`hashlib`, `json`, `math`, `datetime`). To guard against regressions in the acceptance referee, CI runs 61 targeted mutations (`scripts/mutants_acceptance.py`) on every commit and requires 61/61 killed.
- **For `paired_bootstrap`:** `numpy` (when the optional `[bootstrap]` extra is installed) and the caller supplying the paired per-example score arrays to the evaluator.
- **For `platform_attested` runs:** The external platform witnessing consumed inputs and enforcing holdout isolation (for example, BlazerOps brokered execution and `consumed-input.v1` receipts). `blz-evidence` checks the attested record; it cannot independently verify the host kernel or cloud IAM policies from a JSON file.
- **The contract and manifest definitions.** A weak contract (omitting `geo.crs` or `geo.units`) or a lenient manifest (`min_support=5`, `required_attestation=None`) will verify cleanly because it satisfied the weak rule that was asked for.

## What `blz-evidence` does NOT guarantee

- **Memory safety or low-level code correctness.** `blz-evidence` does not prove that a worker's Python, Rust, C++, or CUDA code is free of bugs or undefined behaviour. Deductive program verification tools (such as Lean 4, Verus, or Anthropic's Rattle) address code correctness; `blz-evidence` addresses empirical run custody and evaluation.
- **Indirect information leakage through prompts or humans.** Even when a platform hides holdout inputs from a training node's sandbox (`scope="inputs"`), an orchestrating agent or engineer who reads evaluation outputs across many iterations can still overfit to the test set indirectly. That is why every verified `AcceptanceRecord` must carry an explicit isolation limitation rather than claiming absolute zero-leakage.
- **Label accuracy or external ground-truth validity.** Sealing input bytes proves *which* bytes were read, not that human or third-party labels inside those bytes are error-free.
- **Cryptographic signatures / PKI.** `blz-evidence` currently uses canonical SHA-256 content digests (`evidence_hash`, `consumed_input_digest`) rather than asymmetric key signatures. If an adversary can rewrite both a stored record and its downstream references in an untrusted store, transport or storage integrity (such as append-only logs or signed attestations) must be layered around the JSON artifact.
- **Non-timezone-aware timestamps in temporal split checks.** `check_temporal_disjointness` fails closed (`ValueError`) on timezone-naive `datetime` objects and timezone-less ISO-8601 strings so host timezone or DST shifts cannot mask same-pass leakage.

## Known limits and operational guidance

- **Do not treat `self_attested` as equivalent to `platform_attested`.** For unattended agent loops or regulated sign-off, set `required_attestation=AttestationLevel.PLATFORM_ATTESTED` so local or sampled runs fail closed with `INSUFFICIENT_EVIDENCE (attestation_insufficient)`.
- **Do not treat `advisory_llm` outcomes as verified rewards.** `GeneralisationSwapOutcome.reward_authority` separates deterministic verifiers (`verified`) from human review (`human`) and proxy LLM judgement (`advisory_llm`). For unattended multi-candidate search or automated promotion gates, set `required_reward_authority=RewardAuthority.VERIFIED` on `EvaluationManifest` so proxy-LLM outcomes fail closed with `INSUFFICIENT_EVIDENCE (reward_authority_insufficient)`.
- **Review `limitations` and `reasons` alongside `verdict`.** Always inspect `verify(record)` on archived artifacts rather than trusting a summary string printed to stdout.
- **Keep contract modules aligned with real data semantics.** As shown in our California Sentinel-2 study, metadata fields (such as STAC `raster:bands` offsets) can disagree with pixel values on disk; pair Layer 1 metadata contracts with Layer 3 disjoint-holdout checks so silent radiometric drift is caught even when metadata appears consistent.
