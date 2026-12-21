## Agent skills

### Issue tracker

Issues and specs live as local markdown files under `.scratch/<feature>/`. See `docs/agents/issue-tracker.md`.

### Triage labels

Uses the five default canonical triage labels (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`). See `docs/agents/triage-labels.md`.

### Domain docs

Single-context layout (`CONTEXT.md` and `docs/adr/` at the repo root). See `docs/agents/domain.md`.

### Coding standards & checks

- **Local checks** (syntax, CLI-flag parity, 4-GPU/`global_bs=1024`, PyTorch 2.6/offline rules): run `./scripts/check.sh` (installed as `.git/hooks/pre-commit` via `./scripts/install_hooks.sh`). Full unit tests run on Fox (`pt2` env).
- **Review standards** (DDP, checkpoint, FIFO-lockstep, and evaluation judgement calls): see `CODING_STANDARDS.md` during `/code-review`.

### Experiment log & Fox ops

Completed results, Gate A–D decisions, active Fox Slurm jobs, and cluster paths/constraints live in `docs/experiments.md` (keep updated as runs finish). Monitor Fox with `scripts/fox_status.sh` and inspect Memory Bank rank with `scripts/inspect_bank_rank.py`.
