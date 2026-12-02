#!/usr/bin/env bash
# Syncs local secrets from /Users/area/white-circle-hackathon/.env (outside git!) into Modal Secrets.
set -euo pipefail

ENV_FILE="${1:-/Users/area/white-circle-hackathon/.env}"

if [ ! -f "$ENV_FILE" ]; then
  echo "Missing $ENV_FILE"
  echo "Create it from /Users/area/white-circle-hackathon/.env.example first."
  exit 1
fi

set -a
# shellcheck disable=SC1090
source "$ENV_FILE"
set +a

if ! command -v modal >/dev/null 2>&1; then
  echo "modal CLI not found. Install it with: uv tool install modal (or pip install -U modal)"
  exit 1
fi

if [ -n "${HF_TOKEN:-}" ]; then
  modal secret create huggingface-secret "HF_TOKEN=${HF_TOKEN}" --force
  echo "Synced Modal secret: huggingface-secret"
else
  echo "Warning: HF_TOKEN is empty in $ENV_FILE"
fi

if [ -n "${BASETEN_API_KEY:-}" ]; then
  modal secret create baseten-secret "BASETEN_API_KEY=${BASETEN_API_KEY}" --force
  echo "Synced Modal secret: baseten-secret"
else
  echo "Warning: BASETEN_API_KEY is empty in $ENV_FILE"
fi

if [ -n "${WANDB_API_KEY:-}" ]; then
  modal secret create wandb-secret "WANDB_API_KEY=${WANDB_API_KEY}" --force
  echo "Synced Modal secret: wandb-secret"
fi

echo "Done! All non-empty secrets synced to Modal."
