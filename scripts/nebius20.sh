#!/usr/bin/env bash
# Mit OpenAI Codex erstellt.
# Optionaler Ablauf für Versuch 20 auf dem Nebius-Server.
# Run from the Mac. The password stays in the SSH terminal.
set -euo pipefail
cd "$(dirname "$0")/.."
host=${1:?Usage: bash scripts/nebius20.sh USER@HOST}
[[ "$host" =~ ^[a-zA-Z0-9._-]+@[a-zA-Z0-9.-]+$ ]] || exit 2
remote="sky20-merino-$(date +%Y%m%d-%H%M%S)"
control=$(mktemp -d /tmp/sky20.XXXXXX)
opts=(-o "ControlPath=$control/socket" -o ControlMaster=auto -o ControlPersist=90)
function close_sky_connection() {
    ssh -S "$control/socket" -O exit "$host" >/dev/null 2>&1 || true
    rmdir "$control" 2>/dev/null || true
}
trap close_sky_connection EXIT
echo "Remote directory: $remote"
ssh "${opts[@]}" "$host" "bash -lc 'set -e
test -n \"\$CUDA_VISIBLE_DEVICES\" || { echo Missing-CUDA_VISIBLE_DEVICES; exit 1; }
~/hackathon/bin/python -c \"import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0),torch.cuda.mem_get_info()); assert torch.cuda.mem_get_info()[0]>8*1024**3\"
mkdir -m 700 ~/$remote'"
# Only images, model weights, scripts and reference data are copied.
export COPYFILE_DISABLE=1
tar -cf - src/nebius20_run.sh src/*.py src/sami/*.py data/processed/rgb_769_trim0 \
    checkpoints/dino15/model.safetensors checkpoints/dino15/config.json sample_submission.csv \
    experiments/results/advanced/predictions.csv experiments/results/native18/probabilities.npz \
    experiments/results/dino15/best_224.npz experiments/submissions/native18_selected/submission.csv |
    ssh "${opts[@]}" "$host" "cd ~/$remote && tar -xf -"
ssh "${opts[@]}" "$host" "bash -lc 'cd ~/$remote && bash src/nebius20_run.sh'"
mkdir -p experiments/results/highres20_tta experiments/submissions/highres20_tta
ssh "${opts[@]}" "$host" "cd ~/$remote && tar -cf - experiments/results/highres20_tta experiments/submissions/highres20_tta" | tar -xf -
echo 'Results downloaded. No leaderboard submission was sent.'
