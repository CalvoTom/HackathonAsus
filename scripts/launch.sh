#!/usr/bin/env bash
# Launches a uv script from src/ on HF Jobs, always billed to the hackathon resource group.
#
# Usage:
#   scripts/launch.sh --flavor a10g-small --timeout 10m [--name E1] [--dry-run] \
#                     [-e KEY=VAL] [-v hf://...:/mnt] src/hk.py <sub-command> [args...]
#
# How it works: `hf jobs uv run local.py` would upload the script into the org bucket
# (ynov/jobs-artifacts), where a student has no write access (403). So:
#   1. src/ is pushed to a private code repo (HK_CODE_REPO, user namespace) -> commit SHA
#   2. the job (uv image) downloads exactly that commit with HF_TOKEN, then `uv run` the script
# Forced options: --namespace ynov, --resource-group-id, -s HF_TOKEN, --detach, --label hackathon.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ENV_FILE="$ROOT/.hackathon.env"
[ -f "$ENV_FILE" ] || { echo "ERROR: $ENV_FILE not found" >&2; exit 2; }
# shellcheck disable=SC1090
source "$ENV_FILE"
[ -n "${HF_RESOURCE_GROUP_ID:-}" ] || { echo "ERROR: HF_RESOURCE_GROUP_ID is empty in .hackathon.env" >&2; exit 2; }
NAMESPACE="${HF_NAMESPACE:-ynov}"
IMAGE="${HK_IMAGE:-ghcr.io/astral-sh/uv:python3.12-bookworm}"

# --- split: launcher options | script | script arguments
opts=(); script=""; sargs=(); has_flavor=0; has_timeout=0; dry=0
while [ $# -gt 0 ]; do
  if [ -z "$script" ]; then
    case "$1" in
      --flavor|--timeout|--name|-e|--env|-v|--volume|-l|--label|--image)
        [ "$1" = --flavor ] && has_flavor=1; [ "$1" = --timeout ] && has_timeout=1
        if [ "$1" = --image ]; then IMAGE="$2"; else opts+=("$1" "$2"); fi; shift 2 ;;
      --flavor=*) has_flavor=1; opts+=("$1"); shift ;;
      --timeout=*) has_timeout=1; opts+=("$1"); shift ;;
      --dry-run) dry=1; opts+=("$1"); shift ;;
      --namespace*|--resource-group-id*) echo "ERROR: $1 is forced by launch.sh" >&2; exit 2 ;;
      *.py) script="$1"; shift ;;
      *) echo "ERROR: unknown launcher option: $1" >&2; exit 2 ;;
    esac
  else
    case "$1" in *=hf_*|hf_*) echo "ERROR: something that looks like a token was passed as an argument" >&2; exit 2 ;; esac
    sargs+=("$1"); shift
  fi
done
[ -n "$script" ] || { echo "ERROR: no .py script given" >&2; exit 2; }
[ $has_flavor = 1 ]  || { echo "ERROR: --flavor is required (start small)" >&2; exit 2; }
[ $has_timeout = 1 ] || { echo "ERROR: --timeout is required (default 30m = silent kill)" >&2; exit 2; }
[ -f "$ROOT/$script" ] || [ -f "$script" ] || { echo "ERROR: $script not found" >&2; exit 2; }

# --- token for -s HF_TOKEN (read from the environment; otherwise the one from `hf auth login`)
if [ -z "${HF_TOKEN:-}" ]; then
  TOKEN_FILE="${HF_HOME:-$HOME/.cache/huggingface}/token"
  [ -f "$TOKEN_FILE" ] || { echo "ERROR: no HF token. Run: hf auth login" >&2; exit 2; }
  HF_TOKEN="$(cat "$TOKEN_FILE")"; export HF_TOKEN
fi

# --- 1. push the code (private repo) and pin the commit
CODE_REPO="${HK_CODE_REPO:?HK_CODE_REPO missing in .hackathon.env}"
if [ -f "$script" ]; then SRC_DIR="$(cd "$(dirname "$script")" && pwd)"; else SRC_DIR="$(cd "$(dirname "$ROOT/$script")" && pwd)"; fi
SCRIPT_NAME="$(basename "$script")"
if [ $dry = 1 ]; then
  REV="main (dry-run: code not pushed)"
else
  out="$(hf upload "$CODE_REPO" "$SRC_DIR" . --private --include "*.py" \
         --commit-message "launch ${SCRIPT_NAME} ${sargs[*]:0:6}" 2>&1)" || { echo "$out" >&2; exit 1; }
  REV="$(echo "$out" | grep -oE '[0-9a-f]{40}' | tail -1)"
  [ -n "$REV" ] || REV="main"
fi
echo "code: $CODE_REPO @ $REV"

# --- 2. launch: download the pinned code, then uv run (PEP 723 dependencies)
BOOT='repo="$1"; rev="$2"; shift 2; uvx --from huggingface_hub hf download "$repo" --revision "$rev" --include "*.py" --local-dir /kit >/dev/null && cd /kit && exec uv run "$@"'
exec hf jobs run \
  --namespace "$NAMESPACE" \
  --resource-group-id "$HF_RESOURCE_GROUP_ID" \
  -s HF_TOKEN \
  --detach \
  --label hackathon \
  "${opts[@]}" \
  "$IMAGE" bash -c "$BOOT" _ "$CODE_REPO" "${REV%% *}" "$SCRIPT_NAME" "${sargs[@]}"
