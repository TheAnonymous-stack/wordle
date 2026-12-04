"""Train one model (resumable). Works on CUDA (Colab), Apple MPS, or CPU.

Example:
  python scripts/train.py --setting closed --arch transformer --size medium
  python scripts/train.py --setting heldout --arch gru_turn --size small --seed 1

Checkpoints are chosen by validation performance in complete games
(mean guesses, counting a loss as 7), evaluated every --eval-every steps:
  closed world: games for all answers from the validation openings
  held out:     games for the 231 validation answers, model plays from scratch
Outputs go to runs/<run_name>/: best.pt, last.pt, log.jsonl, config.json.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wordle import core, models, play  # noqa: E402
from wordle.dataset import encode_history  # noqa: E402

ROOT = core.ROOT


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class ModelPolicy:
    """Greedy policy: argmax over the 12,972 accepted guesses (no masking)."""

    def __init__(self, model, device, batch=2048):
        self.model, self.device, self.batch = model, device, batch
        self.G = core.guesses()

    @torch.no_grad()
    def scores(self, histories):
        enc = [encode_history(h) for h in histories]
        L = torch.tensor(np.stack([e[0] for e in enc]), dtype=torch.long, device=self.device)
        C = torch.tensor(np.stack([e[1] for e in enc]), dtype=torch.long, device=self.device)
        N = torch.tensor([e[2] for e in enc], dtype=torch.long, device=self.device)
        return self.model(L, C, N)

    @torch.no_grad()
    def __call__(self, histories):
        was = self.model.training
        self.model.eval()
        out = []
        for s in range(0, len(histories), self.batch):
            idx = self.scores(histories[s:s + self.batch]).argmax(1).tolist()
            out += [self.G[i] for i in idx]
        self.model.train(was)
        return out


def validation_games(setting, splits, quick=False):
    if setting == "closed":
        ops = splits["openings"]["val"][: (2 if quick else 5)]
        items = [((o, a), a) for o in ops for a in core.answers()]
        return items, (lambda key: [key[0]])
    return list(splits["heldout"]["val"]), None


def test_games(setting, splits):
    """Closed world: every answer from each of the 5 test openings (11,575 games).
    Held out: the 232 test answers played from scratch."""
    if setting == "closed":
        items = [((o, a), a) for o in splits["openings"]["test"] for a in core.answers()]
        return {"test": (items, lambda key: [key[0]])}
    return {"test": (list(splits["heldout"]["test"]), None)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", choices=["closed", "heldout"], required=True)
    ap.add_argument("--arch", choices=["gru_turn", "gru_letter", "transformer"], required=True)
    ap.add_argument("--size", choices=["small", "medium", "large"], required=True)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--eval-every", type=int, default=2500)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--data", default=None, help="npz of training states")
    ap.add_argument("--runs-dir", default=os.path.join(ROOT, "runs"))
    ap.add_argument("--name", default=None)
    ap.add_argument("--weighting", choices=["visits", "uniform"], default="visits",
                    help="visits: sample each state as often as game decisions are made in it "
                         "(imitation of whole games); uniform: each distinct state equally")
    args = ap.parse_args()

    name = args.name or (f"{args.setting}_{args.arch}_{args.size}"
                         + (f"_L{args.layers}" if args.arch == "transformer" and args.layers != 4 else "")
                         + f"_s{args.seed}")
    out = os.path.join(args.runs_dir, name)
    os.makedirs(out, exist_ok=True)
    json.dump(vars(args), open(os.path.join(out, "config.json"), "w"), indent=1)
    if os.path.exists(os.path.join(out, "DONE")):
        print("already finished:", name)
        return

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = pick_device(args.device)
    data_path = args.data or os.path.join(ROOT, "data", f"train_{args.setting}.npz")
    D = np.load(data_path)
    Ls = torch.tensor(D["letters"], dtype=torch.long)
    Cs = torch.tensor(D["colors"], dtype=torch.long)
    Ns = torch.tensor(D["n_turns"], dtype=torch.long)
    Ts = torch.tensor(D["targets"], dtype=torch.long)
    n = len(Ns)
    if args.weighting == "visits" and "visits" in D.files:
        pool = torch.repeat_interleave(torch.arange(n), torch.tensor(D["visits"], dtype=torch.long))
    else:
        pool = torch.arange(n)
    if dev.type != "cpu":                       # small enough to keep on the accelerator
        Ls, Cs, Ns, Ts = Ls.to(dev), Cs.to(dev), Ns.to(dev), Ts.to(dev)
    print(f"{name}: {n} training states, {len(pool)} samples per epoch ({args.weighting}) on {dev}",
          flush=True)

    W = torch.tensor(core.words_to_array(core.guesses()).astype(np.int64))
    model = models.build_model(args.arch, args.size, W, layers=args.layers).to(dev)
    print(f"parameters: core {models.count_params(model.core):,}  total {models.count_params(model):,}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    def lr_at(step):
        if step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        t = (step - args.warmup) / max(1, args.steps - args.warmup)
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t)))

    step, best = 0, float("inf")
    last = os.path.join(out, "last.pt")
    if os.path.exists(last):
        ck = torch.load(last, map_location=dev)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        step, best = ck["step"], ck["best"]
        torch.set_rng_state(ck["rng"].cpu())
        print(f"resumed at step {step}", flush=True)

    splits = json.load(open(os.path.join(ROOT, "data", "splits.json")))
    val_items, val_prefix = validation_games(args.setting, splits, quick=True)
    policy = ModelPolicy(model, dev)
    log = open(os.path.join(out, "log.jsonl"), "a")
    gen = torch.Generator().manual_seed(args.seed * 100003 + step)
    perm, pos = pool[torch.randperm(len(pool), generator=gen)], 0
    model.train()
    t0, run_loss = time.time(), []
    while step < args.steps:
        if pos + args.batch > n:
            perm, pos = pool[torch.randperm(len(pool), generator=gen)], 0
        idx = perm[pos:pos + args.batch].to(Ls.device)
        pos += args.batch
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        scores = model(Ls[idx].to(dev), Cs[idx].to(dev), Ns[idx].to(dev))
        loss = models.optimal_set_loss(scores, Ts[idx].to(dev))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        run_loss.append(loss.item())
        if step % args.eval_every == 0 or step == args.steps:
            games = play.play_games(policy, val_items, val_prefix)
            summ = play.summarize(games)
            score = summ["mean_guesses_fail7"]
            rec = {"step": step, "train_loss": float(np.mean(run_loss)), "lr": lr_at(step),
                   "val_win_rate": summ["win_rate"], "val_mean_guesses": score,
                   "elapsed_s": time.time() - t0}
            run_loss = []
            if score < best:
                best = score
                torch.save({"model": model.state_dict(), "step": step, "args": vars(args)},
                           os.path.join(out, "best.pt"))
                rec["new_best"] = True
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n"); log.flush()
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step,
                        "best": best, "rng": torch.get_rng_state()}, last)
    # Final test games with the best checkpoint (scored later by scripts/score_games.py).
    ck = torch.load(os.path.join(out, "best.pt"), map_location=dev)
    model.load_state_dict(ck["model"])
    for split_name, (items, prefix) in test_games(args.setting, splits).items():
        games = play.play_games(policy, items, prefix)
        rec = {(f"{k[0]}|{k[1]}" if isinstance(k, tuple) else k): v for k, v in games.items()}
        json.dump(rec, open(os.path.join(out, f"games_{split_name}.json"), "w"))
        print(split_name, json.dumps(play.summarize(games)), flush=True)
    open(os.path.join(out, "DONE"), "w").write(str(best))
    print("finished", name, "best val mean guesses", best, "at step", ck["step"], flush=True)


if __name__ == "__main__":
    main()
