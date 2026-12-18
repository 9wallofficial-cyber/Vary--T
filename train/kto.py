"""KTO on agent trajectories: learn from our own FAILED runs, not only the passed ones.

KTO (Ethayarajh et al. 2024) needs only a binary label per example (desirable / undesirable), no pairs, and copes with
unequal numbers of each. For an agent run, the "output" is every assistant turn of the run (tool outputs are not trained:
the same assistant-only mask as SFT), and its log-probability is the sum over those tokens.

  r = log p_policy(run) - log p_ref(run)              (ref = the model right after SFT, scored ONCE before KTO starts)
  desirable:   loss = lam_d * (1 - sigmoid(beta * (r - z0)))
  undesirable: loss = lam_u * (1 - sigmoid(beta * (z0 - r)))
  z0 = max(0, mean r of the last 64 runs), not back-propagated   (a simple stand-in for the paper's KL estimate)

Light and fast: the reference scores are computed once (one forward pass per run, no second model in memory), logits are
computed only at the trained (assistant) positions, in chunks. A guard stops early if passed runs start losing
probability (the policy drifting away from what SFT taught), keeping the last healthy adapter.
"""
from __future__ import annotations

import math
import random
import time

import torch
import torch.nn.functional as F


def _parts(model):
    """decoder (returns hidden states) and output head, for a PEFT-wrapped Qwen3.5 (with or without Unsloth)"""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    dec = getattr(base, "model", None)
    head = base.get_output_embeddings() if hasattr(base, "get_output_embeddings") else base.lm_head
    if dec is None or head is None:
        raise RuntimeError("cannot find the decoder / output head of this model")
    return dec, head


def seq_logp(model, ex, device, chunk: int = 1024) -> torch.Tensor:
    """sum of log p(token) over the trained (assistant) tokens of one run"""
    dec, head = _parts(model)
    ids = torch.tensor([ex["input_ids"]], device=device)
    lab = torch.tensor(ex["labels"], device=device)
    h = dec(input_ids=ids).last_hidden_state[0, :-1]
    tgt = lab[1:]
    sel = tgt != -100
    h, tgt = h[sel], tgt[sel]
    total = torch.zeros((), device=device, dtype=torch.float32)
    for i in range(0, h.shape[0], chunk):
        lg = head(h[i:i + chunk]).float()
        total = total + torch.gather(F.log_softmax(lg, -1), 1, tgt[i:i + chunk, None]).sum()
    return total


def run_kto(model, good: list[dict], bad: list[dict], *, lr: float = 5e-6, beta: float = 0.1, epochs: float = 1.0, accum: int = 8,
            device="cuda", log=print, save=None, save_every: int = 50, seed: int = 3407, drift_stop: float = -3.0, deadline: float = 0.0) -> dict:
    """good/bad: tokenized runs ({"input_ids", "labels"}). save(tag) is called to write the adapter. Returns a summary."""
    rng = random.Random(seed)
    n_d, n_u = len(good), len(bad)
    lam_d = 1.0
    lam_u = lam_d * n_d / (n_u * 1.15)                 # keeps lam_d*n_d / (lam_u*n_u) inside the paper's [1, 4/3]
    items = [(ex, 1) for ex in good] + [(ex, 0) for ex in bad]
    rng.shuffle(items)

    model.eval()
    t0 = time.time()
    ref = []
    with torch.no_grad():
        for k, (ex, _) in enumerate(items):
            ref.append(float(seq_logp(model, ex, device)))
            if deadline and time.time() > deadline:
                log(f"kto: SKIPPED, out of time while scoring the reference ({k + 1}/{len(items)} done); keeping the SFT adapter")
                return {"steps": 0, "stopped_early": True, "healthy_checkpoint": None, "reward_passed": 0.0, "reward_failed": 0.0, "loss": 0.0}
            if k % 200 == 0:
                log(f"kto: reference scores {k}/{len(items)} ({time.time() - t0:.0f}s)")
    log(f"kto: reference scored in {time.time() - t0:.0f}s; {n_d} desirable, {n_u} undesirable, lam_u={lam_u:.3f}, beta={beta}, lr={lr}")

    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    order = [i for _ in range(max(1, math.ceil(epochs))) for i in rng.sample(range(len(items)), len(items))][: int(len(items) * epochs)]
    steps = math.ceil(len(order) / accum)
    warm = max(1, int(0.1 * steps))
    lr_at = lambda s: lr * (s + 1) / warm if s < warm else 0.5 * lr * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm)))
    window, r_good, r_bad, losses = [], [], [], []
    step, best_tag, drifted = 0, None, False
    opt.zero_grad(set_to_none=True)
    for k, i in enumerate(order):
        ex, y = items[i]
        r = seq_logp(model, ex, device) - ref[i]
        z0 = max(0.0, sum(window) / len(window)) if window else 0.0
        if y == 1:
            loss = lam_d * (1 - torch.sigmoid(beta * (r - z0)))
            r_good.append(float(r))
        else:
            loss = lam_u * (1 - torch.sigmoid(beta * (z0 - r)))
            r_bad.append(float(r))
        if not torch.isfinite(loss):
            log("kto: non-finite loss, run skipped")
            continue
        (loss / accum).backward()
        losses.append(float(loss))
        window = (window + [float(r)])[-64:]
        if (k + 1) % accum == 0 or k == len(order) - 1:
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            mg = sum(r_good[-100:]) / max(1, len(r_good[-100:]))
            mb = sum(r_bad[-100:]) / max(1, len(r_bad[-100:]))
            if step % 10 == 0 or step == steps:
                log(f"kto step {step}/{steps}: loss {sum(losses[-80:]) / max(1, len(losses[-80:])):.4f}  "
                    f"reward passed {mg:+.2f}  failed {mb:+.2f}  margin {mg - mb:+.2f}  ({time.time() - t0:.0f}s)")
            if deadline and time.time() > deadline:
                log(f"kto: time limit reached at step {step}/{steps}; saving what is trained so far")
                break
            if len(r_good) >= 50 and mg < drift_stop:
                log(f"kto: STOP early: passed runs are losing probability (mean reward {mg:.2f} < {drift_stop}); keeping the last healthy adapter")
                drifted = True
                break
            if save and step % save_every == 0:
                save("kto_latest")
                best_tag = "kto_latest"
    if save and not drifted:
        save("final")
    return {"steps": step, "stopped_early": drifted, "healthy_checkpoint": best_tag, "reward_passed": sum(r_good[-100:]) / max(1, len(r_good[-100:])),
            "reward_failed": sum(r_bad[-100:]) / max(1, len(r_bad[-100:])), "loss": sum(losses[-80:]) / max(1, len(losses[-80:]))}
