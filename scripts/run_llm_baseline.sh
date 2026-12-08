#!/usr/bin/env bash
# Interactive launcher for the LLM baseline (held-out test words).
# Asks for the provider, model, API key (hidden, never written to disk) and how
# many words to play, runs scripts/llm_baseline.py, then scores the games if the
# solver has been built (bash scripts/build_solver.sh) and refreshes the summary.
# Safe to re-run: finished games are skipped, so you can stop with Ctrl-C and resume.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python3}"

echo "LLM baseline: plays the 232 held-out test words, one API conversation per game."
echo "Providers: anthropic (Claude), openai (GPT), gemini (Google),"
echo "           compatible (any other OpenAI-compatible API, e.g. DeepSeek, Mistral, a local Ollama)"
read -r -p "Provider (default anthropic): " PROVIDER
PROVIDER="${PROVIDER:-anthropic}"
BASEURL=""
case "$PROVIDER" in
  anthropic|openai|gemini) ;;
  compatible) read -r -p "API base URL (the part before /chat/completions, e.g. https://api.deepseek.com/v1): " BASEURL
              [ -n "$BASEURL" ] || { echo "a base URL is required"; exit 1; } ;;
  *) echo "unknown provider: $PROVIDER"; exit 1 ;;
esac

read -r -p "Model ID (exactly as the provider's API names it): " MODEL
[ -n "$MODEL" ] || { echo "a model ID is required"; exit 1; }

case "$PROVIDER" in
  anthropic) KEYVAR=ANTHROPIC_API_KEY ;; openai) KEYVAR=OPENAI_API_KEY ;;
  gemini) KEYVAR=GEMINI_API_KEY ;; *) KEYVAR=LLM_API_KEY ;;
esac
if [ -z "${!KEYVAR:-}" ]; then
  read -r -s -p "$KEYVAR (input hidden, not saved): " KEY; echo
  [ -n "$KEY" ] || { echo "no key given"; exit 1; }
  export "$KEYVAR=$KEY"
  unset KEY
fi

read -r -p "How many words? Try 20 first to check cost (Enter = all 232): " LIMIT
read -r -p "Temperature [0 / none for reasoning models that reject it] (default 0): " TEMP
TEMP="${TEMP:-0}"
read -r -p "Max output tokens per reply (default 1024; use ~8000 for reasoning/thinking models, incl. Gemini 2.5+): " MAXTOK
MAXTOK="${MAXTOK:-1024}"

ARGS=(--provider "$PROVIDER" --model "$MODEL" --temperature "$TEMP" --max-tokens "$MAXTOK")
[ -n "$LIMIT" ] && ARGS+=(--limit "$LIMIT")
[ -n "$BASEURL" ] && ARGS+=(--base-url "$BASEURL")
"$PYTHON" scripts/llm_baseline.py "${ARGS[@]}"
unset "$KEYVAR"

TAG="$(printf '%s' "$MODEL" | sed -E 's/[^A-Za-z0-9.-]+/-/g')"
OUT="results/baselines/llm_${TAG}_heldout_test.json"
echo "games: $OUT"
echo "transcripts: results/baselines/llm_${TAG}_transcripts.jsonl"
SOLVER_OK=0
if [ -x third_party/selby/wordle_query ]; then
  # the binary may have been built for another OS (exit 126 = cannot execute, 127 = not found)
  rc=0; third_party/selby/wordle_query -h </dev/null >/dev/null 2>&1 || rc=$?
  [ "$rc" -ne 126 ] && [ "$rc" -ne 127 ] && SOLVER_OK=1
fi
if [ "$SOLVER_OK" = 1 ]; then
  echo "scoring decisions against the optimal solver..."
  "$PYTHON" scripts/score_games.py "$OUT" && "$PYTHON" scripts/summarize_results.py
else
  echo "Solver not built for this machine, so decisions were not scored (the games are saved)."
  echo "Either run 'bash scripts/build_solver.sh' and re-run this script, or send $OUT to be scored."
fi
