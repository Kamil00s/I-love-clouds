#!/bin/bash
# Runs on your laptop. Follows the training log on the GPU machine; after every finished fold it
# runs verify_fold.py for that fold and copies the run's results back (backup).
#
# Set these first (nothing machine-specific is stored in the repo):
#   export SPARK_HOST=user@host            # ssh target of the GPU machine
#   export SPARK_KEY=~/.ssh/your_key       # ssh key (optional if your ssh config handles it)
#   export SPARK_DIR='~/skyclass'          # folder on the GPU machine with data/ code/ runs/
#   export SPARK_PY='~/venv/bin/python'    # python with torch + timm on the GPU machine
# Usage: src/watch_folds.sh ft_dinov2b skyclass-ft      (run name, tmux session name)
RUN=${1:-ft_dinov2b}
SESSION=${2:-skyclass-ft}
: "${SPARK_HOST:?set SPARK_HOST=user@host}"
DIR=${SPARK_DIR:-'~/skyclass'}
PY=${SPARK_PY:-python3}
LOCAL="$(cd "$(dirname "$0")/.." && pwd)/runs/$RUN"
SSH=(ssh -o BatchMode=yes -o ServerAliveInterval=30 ${SPARK_KEY:+-i "$SPARK_KEY"} "$SPARK_HOST")
RSH="ssh -o BatchMode=yes${SPARK_KEY:+ -i '$SPARK_KEY'}"
mkdir -p "$LOCAL"

backup() {
  rsync -a -e "$RSH" --exclude='*.pt' "$SPARK_HOST:$DIR/runs/$RUN/" "$LOCAL/" \
    && rsync -a -e "$RSH" "$SPARK_HOST:$DIR/runs/$RUN.log" "$LOCAL/train.log" \
    && echo "BACKUP ok -> runs/$RUN ($(ls "$LOCAL" | grep -c fold) fold files)"
}

verify() {  # optional fold number
  "${SSH[@]}" "cd $DIR && nice $PY code/verify_fold.py --run runs/$RUN --data data --log runs/$RUN.log ${1:+--fold $1} 2>&1 | grep -E '^(FAIL|WARN|RESULT)'"
}

"${SSH[@]}" "cd $DIR; tail -n 0 -f runs/$RUN.log & T=\$!; while tmux has-session -t $SESSION 2>/dev/null; do sleep 5; done; sleep 3; kill \$T; echo '=== tmux session ended ==='" 2>&1 |
while IFS= read -r line; do
  case "$line" in
    *"final (EMA"*)
      echo "$line"
      k=$(echo "$line" | sed -E 's/^fold ([0-9]).*/\1/')
      # the fold's files are written right after this line; wait for them
      for _ in $(seq 60); do "${SSH[@]}" "test -f $DIR/runs/$RUN/oof_fold$k.npy" && break; sleep 5; done
      verify "$k"
      backup ;;
    *"5-fold"*|*"per-class"*|*wrote*|*Traceback*|*Error*|*Killed*|*OOM*) echo "$line" ;;
    *"tmux session ended"*)
      echo "$line"
      verify
      backup ;;
  esac
done
