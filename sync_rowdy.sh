#!/usr/bin/env bash
# Sync this repo with its copy on rowdy (~/AI_ECE_Tutor/Model_Benchmarks).
#   ./sync_rowdy.sh push [path...]   local -> rowdy (code you edited)
#   ./sync_rowdy.sh pull [path...]   rowdy -> local (results, logs)
# Paths are relative to the repo root; none = the whole repo. Both directions use --update, so a
# file that is newer on the receiving side is never overwritten, and nothing is ever deleted.
# Weights, adapters, the container image, venvs and secrets never move.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REMOTE=rowdy:AI_ECE_Tutor/Model_Benchmarks
dir=${1:?usage: sync_rowdy.sh push|pull [path...]}; shift
EXCL=(--exclude .git --exclude '.venv*' --exclude .build --exclude '*.sif' --exclude 'container/.unison.*'
      --exclude '*.safetensors' --exclude '*.gguf' --exclude '*.bin' --exclude '*.pt' --exclude .env
      --exclude __pycache__ --exclude '*.pyc' --exclude .claude --exclude .agent_notes)
OPTS=(-a --update --max-size=200m "${EXCL[@]}" -e "ssh -o BatchMode=yes -o LogLevel=ERROR -o ControlMaster=auto -o ControlPath=$HOME/.ssh/cm-%r@%h:%p -o ControlPersist=15m")
cd "$ROOT"
paths=("$@"); [[ ${#paths[@]} -eq 0 ]] && paths=(.)
for p in "${paths[@]}"; do
  p=${p%/}
  case "$dir" in
    push) if [[ -d $p ]]; then rsync "${OPTS[@]}" "$p/" "$REMOTE/$p/"; else rsync "${OPTS[@]}" "$p" "$REMOTE/$(dirname "$p")/"; fi ;;
    pull) mkdir -p "$(dirname "$p")"
          if "$ROOT/rsh" "test -d ~/AI_ECE_Tutor/Model_Benchmarks/$p"; then
            mkdir -p "$p"; rsync "${OPTS[@]}" "$REMOTE/$p/" "$p/"
          else rsync "${OPTS[@]}" "$REMOTE/$p" "$(dirname "$p")/"; fi ;;
    *) echo "usage: sync_rowdy.sh push|pull [path...]" >&2; exit 2 ;;
  esac
done
