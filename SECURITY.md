# Security Policy

## Reporting a Vulnerability

If you discover a security issue in `blazerops-evidence` — especially a bypass in
offline verification (`verify()`, `verify_evaluation()`), canonical hashing
(`evidence_hash`, `evaluation_hash`), or attestation lattice monotonicity
(`meet_attestation`, `effective_attestation`) — please report it privately to:

- **Email:** `contact@hyades.space`

Please include a minimal reproduction script, the version of `blazerops-evidence`,
and what invariant was broken. Do not open a public GitHub issue for an
unpatched verification bypass.

## Threat Model

See [`THREAT_MODEL.md`](THREAT_MODEL.md) for the exact security boundaries of
`unattested`, `self_attested`, and `platform_attested` records, what stays
trusted, and what is explicitly outside the library's scope.
