#!/usr/bin/env python3
"""merge a LoRA adapter zip into /work/base (CPU, exact W + alpha/r * B@A): merge_adapter.py adapter.zip /work/merged_x"""
import os, json, glob, shutil, sys, zipfile, torch
from safetensors import safe_open
from safetensors.torch import save_file
src, out = sys.argv[1], sys.argv[2]; base = "/work/base"
ad = out + "_adapter"; shutil.rmtree(ad, ignore_errors=True); os.makedirs(ad); zipfile.ZipFile(src).extractall(ad)
acs = glob.glob(ad + "/**/adapter_config.json", recursive=True); assert len(acs) == 1, f"expected one adapter_config.json, found {len(acs)}"
AD = os.path.dirname(acs[0]); cfg = json.load(open(acs[0])); scale = cfg["lora_alpha"] / cfg["r"]
assert not cfg.get("use_rslora") and not cfg.get("use_dora")
A, B = {}, {}
with safe_open(f"{AD}/adapter_model.safetensors", "pt") as f:
    for k in f.keys():
        n = k[len("base_model.model."):] if k.startswith("base_model.model.") else k
        if ".lora_A." in n: A[n.split(".lora_A.")[0]] = f.get_tensor(k).float()
        elif ".lora_B." in n: B[n.split(".lora_B.")[0]] = f.get_tensor(k).float()
assert A and set(A) == set(B)
shutil.rmtree(out, ignore_errors=True); os.makedirs(out); merged = set(); mx = 0.0
for sf in sorted(glob.glob(f"{base}/*.safetensors")):
    o = {}
    with safe_open(sf, "pt") as f:
        for k in f.keys():
            t = f.get_tensor(k); mod = k[:-7] if k.endswith(".weight") else None
            if mod in A:
                d = scale * (B[mod] @ A[mod]); assert d.shape == t.shape; mx = max(mx, float(d.abs().max())); t = (t.float() + d).to(t.dtype); merged.add(mod)
            o[k] = t.contiguous()
    save_file(o, f"{out}/{os.path.basename(sf)}", metadata={"format": "pt"})
assert not (set(A) - merged), "adapter did not match the base model"; assert mx > 0
for p in glob.glob(f"{base}/*"):
    if not p.endswith(".safetensors") and os.path.isfile(p): shutil.copy(p, out)
for n in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "processor_config.json"):
    if os.path.exists(f"{AD}/{n}"): shutil.copy(f"{AD}/{n}", out)
shutil.rmtree(ad, ignore_errors=True); print("MERGED", len(merged), "modules, largest change", mx)
