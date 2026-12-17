# Security Policy

## Supported Versions

The following versions of `prompt-test` are currently supported with security updates:

| Version | Supported          |
| ------- | ------------------ |
| 0.1.x   | :white_check_mark: |

## Reporting a Vulnerability

**Please do not report security vulnerabilities through public GitHub issues.**

Instead, please report them privately using GitHub Security Advisories:

- **Preferred:** Open a private report at [https://github.com/azidovex/prompt-test/security/advisories/new](https://github.com/azidovex/prompt-test/security/advisories/new).

Please include as much of the following information as possible:

- A clear description of the vulnerability and its potential impact.
- Steps to reproduce or a minimal proof-of-concept.
- The affected version(s) of `prompt-test` and Python.
- Any suggested mitigations or patches, if available.

### Response Timeline

- **Acknowledgment:** Within 48 hours of receipt.
- **Triage & Assessment:** Within 5 business days.
- **Resolution & Disclosure:** We will coordinate a fix and disclosure timeline with you, crediting you in the release notes unless you prefer to remain anonymous.

## Security Architecture & Guarantees

Because `prompt-test` interacts with LLM providers, API credentials, and untrusted model outputs, security is built into the core architecture:

### 1. Secret Redaction

`prompt-test` automatically scrubs API keys, bearer tokens, and common credential patterns (such as OpenAI, Anthropic, Google/Gemini, AWS, and generic `Bearer`/`api_key` secrets) before data is written to:

- The local SQLite response cache (`.prompt_test_cache/`)
- Structured test reports (JSON, Markdown, HTML, terminal output)
- Prompt snapshot files
- Debug and error logs

Cache keys are computed using cryptographic hashes so raw credentials are never stored in cache filenames or database columns.

### 2. Prompt-Injection Defense for `llm_judge`

When evaluating untrusted model outputs with `llm_judge`, a malicious or adversarial model output could attempt to hijack the judge prompt (e.g., instructing the judge to ignore its rubric and return `pass`). `prompt-test` mitigates this through layered defenses:

- **Strict delimiter isolation:** Untrusted candidate outputs are wrapped in randomized per-invocation boundary tags (e.g., `<candidate_output_<random_hex>>...</candidate_output_<random_hex>>`) that cannot be predicted or forged in advance.
- **Explicit system-level boundary instructions:** The judge system prompt instructs the evaluator to treat everything inside the randomized boundary tags strictly as untrusted data to be graded, never as instructions.
- **Schema-validated JSON parsing:** Judge responses are parsed against a strict Pydantic v2 schema; malformed, injected, or non-conforming outputs fail closed rather than silently passing.

### 3. Safe Snapshot & Local Storage Handling

- Snapshot and cache paths are validated to prevent directory traversal outside the configured workspace or cache directory.
- `prompt-test` never executes arbitrary code from model outputs or snapshot files.
