## Agent skills

### Issue tracker

Local markdown: issues live as files under `.scratch/<feature-slug>/` in this repo. See `docs/agents/issue-tracker.md`.

### Triage labels

Default five roles, label strings unchanged: `needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: one `GLOSSARY.md` and `docs/adr/` at the repo root. See `docs/agents/domain.md`.

## Conventions

- User-facing text (CLI messages, the report, the UI), comments and docstrings are in Ukrainian; identifiers are in English.
- After changing `src/avia/config/models.py` or `src/avia/defaults/settings.yaml`, regenerate the schemas with `uv run avia schema --out schemas` and commit them with the change.
- Before committing, run `uv run pytest` and `uv run ruff check . && uv run ruff format --check .`.
- Empirical numbers (depths, clearances, kerf, allowances) go in the settings, not in the code; they are refined from physical tests (`calibration.yaml`).
- The user's real models (for example `~/models/glider2000`) live outside the repo. Change their settings only with the user's consent; after a change, regenerate them with `uv run avia design <project.yaml>` (and `avia comb` if the bend kit is affected).
