"""LLM baseline: an LLM plays Wordle through this harness (you run it with your API key).

The harness holds the hidden answer. The LLM only ever sees the rules, its own
previous guesses and their colour feedback; it never sees this code or the answer.
The harness, not the LLM, records every guess and whether the game was won.

One game = one conversation of at most six guesses. A reply that is not a valid
accepted word is rejected (as in the real game) and the LLM is asked again, up to
3 times per turn; rejected replies do not use up a guess but are logged.

Usage (held-out test words, as for the models):
  export ANTHROPIC_API_KEY=...      # or OPENAI_API_KEY=...
  python scripts/llm_baseline.py --provider anthropic --model <model-id> [--limit 20]
  python scripts/llm_baseline.py --provider openai    --model <model-id>
Output: results/baselines/llm_<model>_heldout_test.json (same format as the
models' games, scored by scripts/score_games.py) and a full transcript log
results/baselines/llm_<model>_transcripts.jsonl. Reruns skip finished games.
Only the Python standard library is needed.
"""
import argparse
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


def call_llm(provider, model, messages, temperature, max_tokens):
    if provider == "anthropic":
        url = "https://api.anthropic.com/v1/messages"
        headers = {"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01",
                   "content-type": "application/json"}
        body = {"model": model, "max_tokens": max_tokens, "temperature": temperature,
                "system": SYSTEM, "messages": messages}
    elif provider == "openai":
        url = "https://api.openai.com/v1/chat/completions"
        headers = {"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"],
                   "content-type": "application/json"}
        body = {"model": model, "temperature": temperature, "max_tokens": max_tokens,
                "messages": [{"role": "system", "content": SYSTEM}] + messages}
    else:
        raise ValueError(provider)
    for attempt in range(6):
        try:
            req = urllib.request.Request(url, json.dumps(body).encode(), headers)
            with urllib.request.urlopen(req, timeout=120) as r:
                out = json.loads(r.read())
            if provider == "anthropic":
                return "".join(b.get("text", "") for b in out["content"] if b.get("type") == "text")
            return out["choices"][0]["message"]["content"]
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 529) and attempt < 5:
                time.sleep(2 ** attempt * 5)
                continue
            raise RuntimeError(f"HTTP {e.code}: {e.read()[:500]!r}")


def parse_guess(text):
    m = re.findall(r"GUESS:\s*([A-Za-z]{5})\b", text)
    if m:
        return m[-1].lower()
    words = re.findall(r"\b([A-Za-z]{5})\b", text)
    return words[-1].lower() if words else None


def play_one(answer, args, valid):
    messages = [{"role": "user", "content": "New game. Make your first guess."}]
    guesses, transcript, rejected = [], [], 0
    while len(guesses) < 6:
        for _ in range(4):
            reply = call_llm(args.provider, args.model, messages, args.temperature, args.max_tokens)
            messages.append({"role": "assistant", "content": reply})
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
    return {"answer": answer, "guesses": guesses, "won": won, "rejected_replies": rejected}, messages


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", choices=["anthropic", "openai"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--limit", type=int, default=None, help="play only the first N test words")
    args = ap.parse_args()
    splits = json.load(open(os.path.join(core.ROOT, "data", "splits.json")))
    words = splits["heldout"]["test"][: args.limit]
    valid = set(core.guesses())
    out_dir = os.path.join(core.ROOT, "results", "baselines")
    os.makedirs(out_dir, exist_ok=True)
    tag = re.sub(r"[^A-Za-z0-9.-]+", "-", args.model)
    path = os.path.join(out_dir, f"llm_{tag}_heldout_test.json")
    log_path = os.path.join(out_dir, f"llm_{tag}_transcripts.jsonl")
    games = json.load(open(path)) if os.path.exists(path) else {}
    meta = {"provider": args.provider, "model": args.model, "temperature": args.temperature,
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
                  f"{len(game['guesses'])} ({game['rejected_replies']} rejected)", flush=True)
    wins = [g for g in games.values() if g["won"]]
    print(f"win rate {len(wins) / len(games):.3f}, mean guesses (fail=7) "
          f"{sum(len(g['guesses']) if g['won'] else 7 for g in games.values()) / len(games):.3f}")


if __name__ == "__main__":
    main()
