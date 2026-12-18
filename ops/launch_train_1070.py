#!/usr/bin/env python3
"""Run on the rented GTX 1070 box (as root). Round-3 training on this one small GPU.
   cd /root && unzip -oq train_1070_pack.zip -d /work/t1070 && setsid nohup python3 /work/t1070/launch_train_1070.py > /root/train_run.log 2>&1 < /dev/null &
Env: EPOCHS (default 1)  MAXROWS (default 0 = all rows)  MAXLEN (default 3072)."""
import os, sys, glob, json, subprocess, time
EPOCHS = os.environ.get("EPOCHS", "1"); MAXROWS = os.environ.get("MAXROWS", "0"); MAXLEN = os.environ.get("MAXLEN", "3072")
def log(*a): print(time.strftime("%H:%M"), *a, flush=True)
def sh(cmd, log_file, timeout=3600):
    log("run:", cmd[:110]); r = subprocess.run(f"set -o pipefail; ({cmd}) > {log_file} 2>&1", shell=True, executable="/bin/bash", timeout=timeout)
    return r.returncode == 0
def fail(msg): log("STAGE FAILED:", msg); sys.exit(1)
T = "/work/t1070"; VP = "/work/vt/bin/python"; os.makedirs("/work/t", exist_ok=True)
ac = glob.glob("/work/ad/**/adapter_config.json", recursive=True)
if not ac or not os.path.isdir("/work/base"): fail("round-2 adapter (/work/ad) or base model (/work/base) missing: the first setup must have finished")
AD = os.path.dirname(ac[0])
# 1. the GPU must be free (the llama server from the collection must be stopped)
free = int(subprocess.run("nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits", shell=True, capture_output=True, text=True).stdout.split()[0])
log("GPU free MiB:", free)
if free < 7000: fail(f"only {free} MiB free on the GPU. Stop the collection first:  pkill -f rent_round3.py; pkill -f harness; pkill llama-server; sleep 5")
# 2. python environment with a torch build that still has Pascal (sm_61) kernels
if not os.path.exists("/work/.done_vt"):
    ok = False
    for tv, idx in (("2.6.0", "cu124"), ("2.5.1", "cu124")):
        sh("rm -rf /work/vt; python3 -m venv /work/vt && /work/vt/bin/pip install -q --upgrade pip", "/work/vt1.log")
        if not sh(f"/work/vt/bin/pip install -q torch=={tv} --index-url https://download.pytorch.org/whl/{idx}", "/work/vt2.log", 3000): log("torch", tv, "install failed"); continue
        if not sh("/work/vt/bin/pip install -q 'transformers>=5.0.0' peft accelerate bitsandbytes safetensors sentencepiece protobuf huggingface_hub numpy", "/work/vt3.log", 3000): log("deps failed"); continue
        smoke = r'''
import torch, torch.nn as nn
print("torch", torch.__version__, "cuda", torch.version.cuda, "arch", torch.cuda.get_arch_list())
assert torch.cuda.is_available(), "no cuda"
x = torch.randn(256, 256, device="cuda"); print("matmul ok", float((x @ x).sum()) != 0)
import transformers; from transformers.models.qwen3_5 import Qwen3_5ForConditionalGeneration; print("transformers", transformers.__version__, "qwen3_5 ok")
import bitsandbytes as bnb, peft; print("bnb", bnb.__version__, "peft", peft.__version__)
l = bnb.nn.Linear4bit(512, 512, bias=False, compute_dtype=torch.float32, quant_type="nf4").cuda()
y = l(torch.randn(8, 512, device="cuda", requires_grad=True)); y.sum().backward(); print("4bit fwd+bwd fp32 ok")
'''
        open("/work/smoke.py", "w").write(smoke)
        if sh(f"{VP} /work/smoke.py", "/work/smoke.log", 600): ok = True; break
        log("smoke test failed with torch", tv, ":", open("/work/smoke.log").read()[-400:])
    if not ok: fail("could not get a working torch + bitsandbytes on this GPU. Send /work/smoke.log (last 40 lines) and /work/vt2.log to Claude")
    open("/work/.done_vt", "w").write("ok"); log(open("/work/smoke.log").read())
else: log("skip venv (already done)")
# 3. train (resumable: if this script is started again it continues from the last saved step)
log(f"TRAINING starts: epochs {EPOCHS}, rows {MAXROWS or 'all'}, max-len {MAXLEN}. Watch:  tail -f /work/t/train.log")
env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", TOKENIZERS_PARALLELISM="false", HF_HUB_DISABLE_TELEMETRY="1")
cmd = [VP, f"{T}/train_1070.py", "--data", f"{T}/sft/round3", "--adapter", AD, "--model", "/work/base", "--out", "/work/t", "--epochs", EPOCHS, "--max-len", MAXLEN, "--max-rows", MAXROWS, "--accum", "8", "--save-every", "10"]
rc = subprocess.run(cmd, env=env).returncode
log("train exit code", rc)
if rc != 0 or not os.path.isdir("/work/t/adapter"): fail("training stopped. Send the last 40 lines of /work/t/train.log and /root/train_run.log to Claude. (Start this script again to resume.)")
subprocess.run("cd /work/t && rm -f /work/out/adapter_round3.zip && mkdir -p /work/out && zip -rq /work/out/adapter_round3.zip adapter", shell=True)
log("DONE. adapter: /work/out/adapter_round3.zip")
