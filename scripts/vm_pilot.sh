#!/usr/bin/env bash
# DRAFT - NOT RUN (2026-12-09). Written from the kit's README at commit 5cf736f; adjust on the real machine.
# Runs a small pilot of the dev set on a rented x86 Linux machine with Docker. Keys never leave the machine.
#
# Before running, on the machine:
#   mkdir -p ~/.ple && chmod 700 ~/.ple
#   read -rsp "HF read token: " T && printf 'HF_TOKEN=%s\n' "$T" > ~/.ple/local.env && unset T && chmod 600 ~/.ple/local.env
#   (optional judge on your own Anthropic key: append JUDGE_BASE_URL=... and JUDGE_API_KEY=... the same way)
# usage: vm_pilot.sh <harness-repo-url> <model-id> [task,task,...]
set -euo pipefail
[[ $# -ge 2 ]] || { echo "usage: vm_pilot.sh <repo> <model-id> [tasks]"; exit 2; }
REPO="$1"; MODEL="$2"
[[ "$MODEL" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || { echo "unsafe model identifier"; exit 2; }
TASKS="${3:-wind-diaphragm-shear,lv-cable-sizing,heat-rejection-life-cycle-cost,footing-settlement-verification}"
KIT_COMMIT=5cf736f8b6e6f28eea71cae52de0c3bedaa88fa2
ENVF="$HOME/.ple/local.env"
test -f "$ENVF" || { echo "missing $ENVF"; exit 2; }
grep -q '^HF_TOKEN=' "$ENVF" || { echo "HF_TOKEN not in $ENVF"; exit 2; }
command -v docker >/dev/null || { echo "install Docker first"; exit 2; }
command -v uv >/dev/null || { echo "install uv first: https://docs.astral.sh/uv/"; exit 2; }
mkdir -p "$HOME/ple" && cd "$HOME/ple"
[ -d kit ] || git clone https://github.com/google-research/ple kit
git -C kit fetch -q && git -C kit checkout -q "$KIT_COMMIT"
[ -d harness ] || git clone "$REPO" harness
git -C harness pull -q --ff-only
RUN="$(mktemp -d "$HOME/ple/pilot-${MODEL}.XXXXXX")"
cp -r harness/. "$RUN/"
sed -i "s#^model_api: .*#model_api: google-cloud/${MODEL}#" "$RUN/submission.yaml"
uv tool install harbor==0.20.0 --with websockets
if ! grep -q '^MODEL_PROXY_KEY=' "$ENVF"; then
  printf 'MODEL_PROXY_KEY=%s\nMODEL_PROXY_URL=http://localhost:4000\n' "$(openssl rand -hex 24)" >> "$ENVF"
fi
set -a; . "$ENVF"; set +a
export VERTEXAI_PROJECT="${VERTEXAI_PROJECT:-$(gcloud config get-value project 2>/dev/null)}"
cd kit
pgrep -f model_proxy >/dev/null || (nohup kit/model_proxy/start.sh > "$HOME/ple/proxy.log" 2>&1 &)
sleep 20
uv run python -m kit check "$RUN" --env-file "$ENVF"
uv run python eval/run.py "$RUN" --env-file "$ENVF" --tasks "$TASKS"
echo "done: results are under kit/runs/ (results.json has per-task scores and token usage)"
