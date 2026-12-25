# Coding-Agent Traces (`agent_traces/`)

This project was developed and audited interactively with **Google Antigravity** (AI coding agent).

## Exported Genuine Sessions
1. [`session_2026-12-23_build.jsonl`](session_2026-12-23_build.jsonl)
   - **Source conversation ID**: `f16b46ef-31dc-4754-91fc-763e71ac1278` (compact `transcript.jsonl`)
   - **Date span**: `2026-12-23T05:43:13Z` – `2026-12-25T16:41:06Z` (`402` JSONL events: `8` `USER_INPUT`, `118` `PLANNER_RESPONSE`, `243` `GENERIC` tool events, `33` `SYSTEM_MESSAGE`; `0` parse errors)
   - **Content**: End-to-end build, dataset/schema audit, frozen 200/150 split, E0–E6 ablations, freeze `aec11cc`, held-out test run, docs, and `.gitignore` hardening.
2. [`session_2026-12-25_audit_remediation.jsonl`](session_2026-12-25_audit_remediation.jsonl)
   - **Source conversation ID**: `6a004fcc-6e5a-47ee-a2d6-b90fb33a32da` (compact `transcript.jsonl` snapshot taken prior to final commit)
   - **Date span**: `2026-12-25T17:07:50Z` – export time (`227` JSONL events; `0` parse errors)
   - **Content**: Read-only 187-row repository audit and post-freeze P0/P1 remediation pass (commits `65ce496`, `20062d1`, `5ef4d7b`).

## Provenance & Honest Limitations
- Exported verbatim from genuine local Antigravity `transcript.jsonl` logs — **zero fabricated or reconstructed messages**.
- Antigravity's compact `transcript.jsonl` format stores `step_index`, `source`, `type`, `status`, `created_at`, `content` (and `truncated_fields` when large tool outputs were compactly truncated in the log).
- Unrelated workspace conversations were **excluded**.
- Held-out test annotation JSON path check: **`0` references** to `inv_cdip/annotation/{test_id}.json` in either exported log.

## Documented Redactions
| Session | Secrets found/redacted | Home paths (`<USER_HOME>`) | Usernames (`<USER>`) | Emails (`<REDACTED_EMAIL>`) | Unrelated folders (`<USER_FOLDER>`) | Unrelated filenames (`<REDACTED_UNRELATED_FILE_ENTRY>`) |
|---|---:|---:|---:|---:|---:|---:|
| `session_2026-12-23_build.jsonl` | 0 | 143 | 15 | 8 | 0 | 0 |
| `session_2026-12-25_audit_remediation.jsonl` | 0 | 110 | 14 | 5 | 8 | 25 |

- Regex secret scan verified `0` AWS keys, GitHub PATs, OpenAI keys, Google API keys, Hugging Face tokens, bearer tokens, or private keys before committing.
- Placeholder domains (`example.org`, `example.com`) were preserved for readability.
