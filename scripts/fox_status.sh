#!/usr/bin/env bash
set -euo pipefail

# Single-command Fox experiment dashboard (run over SSH on Fox):
#   ssh -n -T -o BatchMode=yes -S ~/.ssh/fox.sock fox.educloud.no \
#     "bash /fp/projects01/ec35/homes/ec-thallesss/representation_learning/src/methods/matryoshka-memory-ssl/scripts/fox_status.sh"

REPO_DIR="/fp/projects01/ec35/homes/ec-thallesss/representation_learning/src/methods/matryoshka-memory-ssl"
cd "${REPO_DIR}"

echo "=== SLURM QUEUE ==="
squeue -u "${USER}" -o "%.10i %.12P %.16j %.8t %.10M %.10l %.19S %.18b %R"

echo "=== ACCEL GPU AVAILABILITY ==="
sinfo -p accel -N -O "NodeList:10,StateCompact:8,Gres:22,GresUsed:24"

echo "=== RECENT JOBS (last 3 days) ==="
SINCE_DATE="$(date -d '3 days ago' +%Y-%m-%d 2>/dev/null || date -v-3d +%Y-%m-%d)"
sacct -u "${USER}" -S "${SINCE_DATE}" --format=JobID%14,JobName%18,State%12,Elapsed%12,ExitCode%8 -X

echo "=== LATEST LOG TAILS ==="
for run_dir in runs/*/; do
  [[ -d "${run_dir}" ]] || continue
  if [[ -f "${run_dir}/train.log" ]]; then
    last_line="$(grep -E 'Epoch:|Training time' "${run_dir}/train.log" | tail -n 1 || true)"
    if [[ -n "${last_line}" ]]; then
      echo "[${run_dir%/}] ${last_line}"
    fi
  fi
  if [[ -f "${run_dir}/linear_eval/linear_train.log" ]]; then
    last_lin="$(grep -E '^\[Epoch' "${run_dir}/linear_eval/linear_train.log" | tail -n 1 || true)"
    if [[ -n "${last_lin}" ]]; then
      echo "[${run_dir%/}/linear_eval] ${last_lin}"
    fi
  elif [[ -f "${run_dir}/linear_eval/linear_log.txt" ]]; then
    last_lin="$(tail -n 1 "${run_dir}/linear_eval/linear_log.txt" || true)"
    echo "[${run_dir%/}/linear_eval] ${last_lin}"
  fi
done
