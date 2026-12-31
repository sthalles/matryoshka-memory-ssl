## Agent skills

### Issue tracker

Issues and specs live as local markdown files under `.scratch/<feature>/`. See `docs/agents/issue-tracker.md`.

### Triage labels

Uses the five default canonical triage labels (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`). See `docs/agents/triage-labels.md`.

### Domain docs

Single-context layout (`CONTEXT.md` and `docs/adr/` at the repo root). See `docs/agents/domain.md`.

### Coding standards & checks

- **Local checks** (recursive syntax, CLI-flag parity, cluster & ADR-0007 YAML invariants, PyTorch 2.6/offline rules): run `./scripts/check.sh` (installed as `.git/hooks/pre-commit` via `./scripts/install_hooks.sh`). Full unit tests run on Fox (`pt2` env) or Olivia (`tests/test_dinov3_mrl.py` inside the GH200 container).
- **Review standards** (DDP, FSDP2, checkpoint, FIFO-lockstep, and evaluation judgement calls): see `CODING_STANDARDS.md` during `/code-review`.

### Branches, experiment log & cluster ops

- **Branches**: `main` holds the Fox classic ViT codebase; `feat/dinov3-backbone` holds the Olivia DINOv3/FSDP2 port (`dinov3_mrl/`). Keep DINOv3 code strictly on `feat/dinov3-backbone`.
- **Tracker & cluster ops**: Completed results, Gate A–D & ADR-0007 verdicts, active queues, SSH keepalive commands, and cluster constraints live in `docs/experiments.md`. Monitor Fox with `scripts/fox_status.sh`, Olivia with `scripts/olivia_status.sh`, and Memory Bank rank with `scripts/inspect_bank_rank.py`.
