#!/usr/bin/env bash
set -euo pipefail

# Single-command compact Olivia experiment dashboard (run over SSH on Olivia):
#   ssh -n -T -o BatchMode=yes -S ~/.ssh/olivia-ctrl thalva@olivia.sigma2.no \
#     "bash /cluster/projects/nn8104k/homes/silvatha/methods/matryoshka-memory-ssl/scripts/olivia_status.sh"

REPO_DIR="/cluster/projects/nn8104k/homes/silvatha/methods/matryoshka-memory-ssl"
WORK_DIR="/cluster/work/projects/nn8104k/silvatha/methods/matryoshka_dinov3"

echo "=== SLURM QUEUE ==="
squeue -u "${USER}" -o "%.10i %.16j %.8t %.12M %.12l %.19S %R"

echo "=== RECENT JOBS (last 3 days) ==="
SINCE_DATE="$(date -d '3 days ago' +%Y-%m-%d 2>/dev/null || date -v-3d +%Y-%m-%d)"
sacct -u "${USER}" -S "${SINCE_DATE}" --format=JobID%12,JobName%18,State%12,Elapsed%12,ExitCode%8 -X

echo "=== ACTIVE MRL JOB TAILS ==="
while read -r jid jname; do
  [[ -n "${jid}" ]] || continue
  out_path="$(scontrol show job "${jid}" 2>/dev/null | sed -n 's/.*StdOut=\([^ ]*\).*/\1/p' || true)"
  if [[ -n "${out_path}" && -f "${out_path}" ]]; then
    echo "--- [${jid} ${jname}] ${out_path} ---"
    grep -E 'Training  \[' "${out_path}" | tail -n 2 || true
    grep -E 'Bank Eff\. Rank' "${out_path}" | tail -n 1 || true
  fi
done < <(squeue -u "${USER}" -t R -h -o "%i %j" | grep -E ' mrl' || true)

echo "=== RECENT KNN SUMMARIES ==="
declare -A seen_knn=()
for knn_file in "${REPO_DIR}"/runs/*/knn_eval.txt "${WORK_DIR}"/*/eval*/knn_eval.txt "${WORK_DIR}"/*/knn_eval.txt; do
  [[ -f "${knn_file}" ]] || continue
  sig="$(grep -E '10-NN' "${knn_file}" | tail -n 1 || true)"
  if [[ -n "${sig}" && -n "${seen_knn[${sig}]:-}" ]]; then
    continue
  fi
  seen_knn["${sig}"]=1
  echo "[${knn_file}]"
  grep -E '10-NN' "${knn_file}" | tail -n 4 || true
done
