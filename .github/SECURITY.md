# Security policy

## Supported versions

| Version | Supported |
| :--- | :--- |
| `1.9.x` | Yes |
| `< 1.9.0` | No |

## Local-first security boundaries

- Virtual Cryoprotectant Workspace binds to `127.0.0.1` by default and executes all chemical parsing, solvation calculations, GROMACS simulations, and active-learning plate builds locally.
- Uploaded `.csv`, `.orcacosmo`, and `.sigma` payloads are bounded by strict byte/file caps (`BodySizeLimitMiddleware`), parsed strictly as plain text, and never passed to `eval`, `exec`, or shell strings.
- All mutating `POST` endpoints enforce strict same-origin (`Origin` / `Sec-Fetch-Site`) CSRF validation.
- When launched with `--share` behind a reverse tunnel, remote requests cannot open host terminals, run local `ORCA` binaries, or trigger heavy `GROMACS` cocktail MD (`HTTP 403`), and all host filesystem paths are scrubbed from API responses and GROMACS logs.

## Reporting a vulnerability

Report security vulnerabilities privately by email to `sujalguptaofficial@gmail.com` with reproduction steps and affected routes. Do not open public issues for unpatched security vulnerabilities.
