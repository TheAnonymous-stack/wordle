"""LLM baseline: an LLM plays Wordle through this harness (you run it with your API key).

The harness holds the hidden answer. The LLM only ever sees the rules, its own
previous guesses and their colour feedback; it never sees this code or the answer.
The harness, not the LLM, records every guess and whether the game was won.

One game = one conversation of at most six guesses. A reply that is not a valid
accepted word is rejected (as in the real game) and the LLM is asked again, up to
3 times per turn; rejected replies do not use up a guess but are logged.

Usage (held-out test words, as for the models):
  bash scripts/run_llm_baseline.sh   # asks for provider, model, key and limit
or
  export ANTHROPIC_API_KEY=...      # or OPENAI_API_KEY / GEMINI_API_KEY; asked for if unset
  python scripts/llm_baseline.py --provider anthropic --model <model-id> [--limit 20]
  python scripts/llm_baseline.py --provider openai    --model <model-id>
  python scripts/llm_baseline.py --provider gemini    --model <model-id>
  python scripts/llm_baseline.py --provider compatible --base-url <https://.../v1> --model <model-id>
    (any other service with an OpenAI-compatible chat-completions API; key from LLM_API_KEY)
Output: results/baselines/llm_<model>_heldout_test.json (same format as the
models' games, scored by scripts/score_games.py) and a full transcript log
results/baselines/llm_<model>_transcripts.jsonl. Reruns skip finished games.
Only the Python standard library is needed.
"""
import argparse
import getpass
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wordle import core  # noqa: E402

SYSTEM = """You are playing Wordle. A hidden answer is a common five-letter English word.
You have six guesses. Each guess must be a valid five-letter English word.
After each guess you receive feedback for each letter, in order:
  G = green: right letter, right position
  Y = yellow: the letter is in the answer but in a different position
  B = gray: the letter is not in the answer (or not as many times as you used it)
If a letter appears more often in your guess than in the answer, only as many copies
as appear in the answer are coloured; exact matches are coloured green first.
Think about which words are still possible, then reply with your guess on the last
line in the form: GUESS: XXXXX"""


API_KEY = None
BASE_URL = {  # OpenAI-style chat-completions endpoints (base URL; "chat/completions" is appended)
    "openai": "https://api.openai.com/v1/",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",
}
KEY_ENV = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY", "gemini": "GEMINI_API_KEY",
           "compatible": "LLM_API_KEY"}


def call_llm(provider, model, messages, temperature, max_tokens, base_url=None):
    if provider == "anthropic":
        url = "https://api.anthropic.com/v1/messages"
        headers = {"x-api-key": API_KEY, "anthropic-version": "2023-06-01",
                   "content-type": "application/json"}
        body = {"model": model, "max_tokens": max_tokens, "system": SYSTEM, "messages": messages}
        if temperature is not None:
            body["temperature"] = temperature
    elif provider in ("openai", "gemini", "compatible"):
        base = base_url or BASE_URL[provider]
        url = base.rstrip("/") + "/chat/completions"
        headers = {"Authorization": "Bearer " + API_KEY,
                   "content-type": "application/json"}
        body = {"model": model, "messages": [{"role": "system", "content": SYSTEM}] + messages}
        # OpenAI's current models want max_completion_tokens; other compatible APIs use max_tokens.
        body["max_completion_tokens" if provider == "openai" else "max_tokens"] = max_tokens
        if temperature is not None:
            body["temperature"] = temperature
    else:
        raise ValueError(provider)
    for attempt in range(6):
        try:
            req = urllib.request.Request(url, json.dumps(body).encode(), headers)
            with urllib.request.urlopen(req, timeout=600) as r:
                out = json.loads(r.read())
            if provider == "anthropic":
                text = "".join(b.get("text", "") for b in out["content"] if b.get("type") == "text")
                stop = out.get("stop_reason")
            else:
                text = out["choices"][0]["message"].get("content") or ""
                stop = out["choices"][0].get("finish_reason")
            if not text.strip() and stop in ("max_tokens", "length"):
                # the model's hidden thinking used up the whole output limit; not a real move
                raise SystemExit("The model used all --max-tokens on thinking and returned no text. "
                                 "Delete this model's llm_* files and re-run with a larger limit (e.g. 16000).")
            return text, stop
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 529) and attempt < 5:
                time.sleep(2 ** attempt * 5)
                continue
            raise RuntimeError(f"HTTP {e.code}: {e.read()[:500]!r}")
        except (TimeoutError, urllib.error.URLError) as e:   # slow reply or dropped connection
            if attempt < 5:
                print(f"  network problem ({e}); retrying", flush=True)
                time.sleep(2 ** attempt * 5)
                continue
            raise


def parse_guess(text):
    m = re.findall(r"GUESS:\s*([A-Za-z]{5})\b", text)
    if m:
        return m[-1].lower()
    words = re.findall(r"\b([A-Za-z]{5})\b", text)
    return words[-1].lower() if words else None


# An empty reply (e.g. stop_reason "refusal") is NOT resent: resending refused requests can get the
# model suspended for the organization. It is handled like any invalid reply (asked again, at most 4
# times per turn), exactly as in the first runs, and its stop reason is recorded.
EMPTY_RETRIES = 0


def play_one(answer, args, valid):
    messages = [{"role": "user", "content": "New game. Make your first guess."}]
    guesses, transcript, rejected = [], [], 0
    empty = []                                   # stop reasons of empty replies
    while len(guesses) < 6:
        for _ in range(4):
            reply, stop = call_llm(args.provider, args.model, messages, args.temperature,
                                   args.max_tokens, args.base_url)
            if not reply.strip():
                empty.append(stop)
            messages.append({"role": "assistant", "content": reply or "(no reply)"})
            g = parse_guess(reply)
            if g in valid:
                break
            rejected += 1
            messages.append({"role": "user", "content":
                             f"'{(g or '').upper()}' is not an accepted word. Guess again (GUESS: XXXXX)."})
        else:
            break                                    # gave up after repeated invalid replies
        fb = core.feedback(g, answer)
        guesses.append(g)
        if fb == "GGGGG":
            break
        messages.append({"role": "user", "content":
                         f"{g.upper()} -> {fb}. You have {6 - len(guesses)} guesses left. Next guess?"})
    won = bool(guesses) and guesses[-1] == answer
    return {"answer": answer, "guesses": guesses, "won": won, "rejected_replies": rejected,
            "empty_reply_stop_reasons": empty}, messages


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", choices=["anthropic", "openai", "gemini", "compatible"], required=True)
    ap.add_argument("--base-url", default=None,
                    help="API base URL for --provider compatible (e.g. https://api.example.com/v1)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--temperature", type=lambda v: None if v.lower() == "none" else float(v), default=0.0,
                    help='sampling temperature, or "none" to leave it out (reasoning models reject it)')
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--limit", type=int, default=None, help="play only the first N test words")
    args = ap.parse_args()
    global API_KEY
    if args.provider == "compatible" and not args.base_url:
        sys.exit("--provider compatible needs --base-url")
    env = KEY_ENV[args.provider]
    API_KEY = os.environ.get(env) or getpass.getpass(f"{env} (input hidden, not saved): ").strip()
    if not API_KEY:
        sys.exit("no API key given")
    splits = json.load(open(os.path.join(core.ROOT, "data", "splits.json")))
    words = splits["heldout"]["test"][: args.limit]
    valid = set(core.guesses())
    out_dir = os.path.join(core.ROOT, "results", "baselines")
    os.makedirs(out_dir, exist_ok=True)
    tag = re.sub(r"[^A-Za-z0-9.-]+", "-", args.model)
    path = os.path.join(out_dir, f"llm_{tag}_heldout_test.json")
    log_path = os.path.join(out_dir, f"llm_{tag}_transcripts.jsonl")
    games = json.load(open(path)) if os.path.exists(path) else {}
    meta = {"empty_retries": EMPTY_RETRIES, "provider": args.provider, "base_url": args.base_url, "model": args.model, "temperature": args.temperature,
            "max_tokens": args.max_tokens, "system_prompt": SYSTEM, "started": time.ctime()}
    with open(log_path, "a") as log:
        log.write(json.dumps({"meta": meta}) + "\n")
        for i, w in enumerate(words):
            if w in games:
                continue
            game, messages = play_one(w, args, valid)
            games[w] = game
            log.write(json.dumps({"answer": w, "game": game, "messages": messages}) + "\n")
            log.flush()
            json.dump(games, open(path, "w"))
            print(f"[{i + 1}/{len(words)}] {w}: {'won' if game['won'] else 'lost'} in "
                  f"{len(game['guesses'])} ({game['rejected_replies']} rejected, "
                  f"{len(game['empty_reply_stop_reasons'])} empty replies)", flush=True)
    wins = [g for g in games.values() if g["won"]]
    print(f"win rate {len(wins) / len(games):.3f}, mean guesses (fail=7) "
          f"{sum(len(g['guesses']) if g['won'] else 7 for g in games.values()) / len(games):.3f}")


if __name__ == "__main__":
    main()
