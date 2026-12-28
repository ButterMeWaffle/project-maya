#!/bin/sh
# Entrypoint of the image that docker/nemochonk/Dockerfile builds.
#
# Project Maya runs NemoChonk as two processes: the engine (build/maya-nemochonk, a line protocol on stdin/stdout)
# and serve/server.py, which owns the OpenAI/Anthropic HTTP API and starts the engine from a JSON config. Maya's
# setup (maya.sh) writes that config but needs nvcc and g++, which the runtime image doesn't have. So this script
# writes the same config from environment variables, then starts the server.
#
# Environment (only NC_MODEL is required):
#   NC_MODEL        GGUF shard 1 (container path)
#   NC_MMPROJ       vision projector GGUF (optional)
#   NC_CTX          --max-context (default 262144)
#   NC_KV           --kv f16|q8|auto (default f16; never below int8)
#   NC_GPUS         container GPU indices for the engine (default 0,1,2)
#   NC_DRAFTING     --drafting auto|mtp|off (default auto)
#   NC_ARGS         extra engine args, shell-split (e.g. "--kv-streaming on --parallel 2 --layer-split 14,14,13")
#   NC_ENV          engine environment, space-separated KEY=VALUE (e.g. "MAYA_NC_TP=1")
#   NC_MODEL_NAME   model id the API reports (default nemochonk-nano-95b)
#   NC_DATA         writable folder for the tokenizer, config and logs (default /data)
#   NC_PORT         HTTP port (default 8080)
set -eu
: "${NC_MODEL:?NC_MODEL (GGUF shard 1) is required}"
DATA="${NC_DATA:-/data}"
PORT="${NC_PORT:-8080}"
PY=/opt/maya/.venv/bin/python
mkdir -p "$DATA"
# How long a stop waits for the engine to save its conversations is read by the server, not the engine.
for kv in ${NC_ENV:-}; do case "$kv" in MAYA_ENGINE_QUIT_S=*) export "$kv";; esac; done

# The Tekken tokenizer and chat template come out of the GGUF once, as Maya's setup step 6 does.
TOK="$DATA/tokenizer"
if [ ! -f "$TOK/chat_template.jinja" ] || [ ! -f "$TOK/vocab.json" ]; then
  echo "[entry] extracting the tokenizer from $NC_MODEL"
  "$PY" /opt/maya/tools/nemochonk_extract_tokenizer.py "$NC_MODEL" "$TOK"
fi

# The config written fresh on every start, from the environment.
"$PY" - "$DATA/config.json" "$TOK" <<'PY'
import json, os, shlex, sys
cfg_path, tok = sys.argv[1], sys.argv[2]
e = os.environ.get
gpus = [int(g) for g in e("NC_GPUS", "0,1,2").split(",") if g.strip() != ""]
args = ["--serve", "--backend", "cuda", "--model", e("NC_MODEL"),
        "--max-context", e("NC_CTX", "262144"), "--kv", e("NC_KV", "f16"),
        "--drafting", e("NC_DRAFTING", "auto")]
if len(gpus) > 1:
    args += ["--gpus", ",".join(str(i) for i in range(len(gpus)))]
if e("NC_MMPROJ"):
    args += ["--mmproj", e("NC_MMPROJ")]
args += shlex.split(e("NC_ARGS", ""))
env = dict(kv.split("=", 1) for kv in shlex.split(e("NC_ENV", "")) if "=" in kv)
cfg = {"exe": "/opt/maya/build/maya-nemochonk", "backend": "cuda", "gpu": gpus, "args": args, "cwd": "/opt/maya",
       "tokenizer": tok, "chat_template": os.path.join(tok, "chat_template.jinja"),
       "model_name": e("NC_MODEL_NAME", "nemochonk-nano-95b"),
       "log": os.path.join(os.path.dirname(cfg_path), "engine.log")}
if env:
    cfg["env"] = env
with open(cfg_path, "w", encoding="utf-8") as f:
    json.dump(cfg, f, indent=1)
print("[entry] engine args:", " ".join(args), "| env:", env or "-", flush=True)
PY

exec "$PY" /opt/maya/serve/server.py --engine maya --config "$DATA/config.json" --host 0.0.0.0 --port "$PORT"
