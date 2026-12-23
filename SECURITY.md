# Security policy

## Supported versions

Security fixes are provided for the latest stable release line (`1.0.x`).

## Reporting a vulnerability

Please report security vulnerabilities privately. Prefer opening a private
GitHub Security Advisory for this repository:

- <https://github.com/agreatbruno/pipe/security/advisories/new>

Do not disclose the vulnerability in a public issue, pull request, or
discussion before a fix is available. Include clear reproduction steps, the
affected version or commit, and any relevant input files or environment
details without including personal secrets or credentials.

## Scope notes

Pipe 1 is a local UCI chess engine and does not listen on network ports. It
can read local data such as PGN files, datasets, and NNUE network files when
requested. Treat untrusted PGN/NNUE inputs with caution and keep local
credentials, datasets, logs, and environment files out of commits and issues.
