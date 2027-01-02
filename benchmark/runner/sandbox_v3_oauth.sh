#!/bin/bash
# Isolated Bare-benchmark environment wrapper for CodeVideo-v3.4 OAuth CLI execution on CW H100.
# Strictly preserves Bare general-purpose coding-agent invariants:
#   - Zero custom skills, plugins, memories, CLAUDE.md, AGENTS.md, or external judge helpers in agent PATH
#   - Isolated per-task $EVAL_HOME and $EVAL_WORK on node-local /tmp
#   - Direct outbound HTTPS allowed for Anthropic Enterprise & OpenAI ChatGPT Enterprise OAuth
set -euo pipefail

BASE="$(readlink -f <WORKSPACE_ROOT>)"
RENDER_ENV="$(readlink -f "${CV_RENDER_ENV:-$BASE/render_env}")"

: "${EVAL_HOME:?EVAL_HOME must be set}"
: "${EVAL_WORK:?EVAL_WORK must be set}"

mkdir -p \
    "$EVAL_HOME/tmp/claude" \
    "$EVAL_HOME/.claude" \
    "$EVAL_HOME/.codex" \
    "$EVAL_HOME/.blender" \
    "$EVAL_HOME/.config" \
    "$EVAL_HOME/.cache/npm" \
    "$EVAL_HOME/.local/share" \
    "/tmp/cv_cuda_cache_<USER>" \
    "/tmp/cv_optix_cache_<USER>" \
    "$EVAL_WORK"

EVAL_HOME="$(readlink -f "$EVAL_HOME")"
EVAL_WORK="$(readlink -f "$EVAL_WORK")"

export HOME="$EVAL_HOME"
export XDG_CONFIG_HOME="$EVAL_HOME/.config"
export XDG_CACHE_HOME="$EVAL_HOME/.cache"
export XDG_DATA_HOME="$EVAL_HOME/.local/share"
export CLAUDE_CONFIG_DIR="$EVAL_HOME/.claude"
export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1
export DISABLE_AUTOUPDATER=1
export DISABLE_TELEMETRY=1
export DISABLE_ERROR_REPORTING=1
export CODEX_HOME="$EVAL_HOME/.codex"
export BLENDER_USER_RESOURCES="$EVAL_HOME/.blender"
export NODE_PATH="$RENDER_ENV/web_render/node_modules"
export PLAYWRIGHT_BROWSERS_PATH="$RENDER_ENV/web_render/browsers"
export npm_config_cache="$EVAL_HOME/.cache/npm"
export npm_config_userconfig="$EVAL_HOME/.npmrc"
export PYTHONNOUSERSITE=1
export PYOPENGL_PLATFORM=egl
export GIT_CEILING_DIRECTORIES="$(dirname "$EVAL_WORK")"

if [ -d "$RENDER_ENV/syslibs" ]; then
    export LD_LIBRARY_PATH="$RENDER_ENV/syslibs/usr/lib/x86_64-linux-gnu:$RENDER_ENV/syslibs/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
fi

export PATH="$EVAL_HOME/bin:$RENDER_ENV/bin:/usr/local/bin:/usr/bin:/bin"
export TMPDIR="$EVAL_HOME/tmp"
export TEMP="$EVAL_HOME/tmp"
export TMP="$EVAL_HOME/tmp"
export CLAUDE_CODE_TMPDIR="$EVAL_HOME/tmp/claude"
export CUDA_CACHE_PATH="/tmp/cv_cuda_cache_<USER>"
export OPTIX_CACHE_PATH="/tmp/cv_optix_cache_<USER>"

cd "$EVAL_WORK"
exec "$@"
