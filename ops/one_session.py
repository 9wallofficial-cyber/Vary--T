#!/usr/bin/env python3
"""THE FINAL SESSION, end to end on ONE rented GPU (V100 / T4 16 GB or RTX 3090 / 4090 / A5000+; compute capability 7.0 or newer).
setup -> train the final model -> build model files -> sealed test (base vs round 2 vs final vs final + new helpers) -> package.

On the machine (Ubuntu 22.04 + CUDA 12.x template, as root), with two files copied to /root:
    final_pack.zip       (training data, trainer, agent, eval pack, this script)
    adapter_round2.zip   (124,215,054 bytes)
then:
    cd /root && unzip -oq final_pack.zip -d /work/fp && setsid nohup python3 /work/fp/ops/one_session.py > /root/session.log 2>&1 < /dev/null &
    tail -f /root/session.log            (Ctrl+C stops watching, not the job)

Resumable: every finished stage leaves /work/.os_<stage>; start the same command again after any stop.
Results in /work/out: adapter_final.zip, final_Q4_K_M.gguf, eval_results.zip (with TABLE.txt), session_summary.txt.
Env: EPOCHS (2), LR (2e-4), MAXLEN (4096), SKIP_EVAL=1, EVAL_SCENARIOS (comma list, default all 721 tasks).
"""
import glob, json, os, shutil, subprocess, sys, threading, time

T0 = time.time()
def log(*a): print(time.strftime("%H:%M"), f"[{(time.time() - T0) / 3600:.1f} h]", *a, flush=True)
def sh(c, t=7200): return subprocess.run(c, shell=True, capture_output=True, text=True, timeout=t, executable="/bin/bash").stdout
def done(n): return os.path.exists(f"/work/.os_{n}")
def mark(n): open(f"/work/.os_{n}", "w").write(time.strftime("%F %T"))
def stage(name, cmd, logf, timeout=10800):
    if done(name):
        log("skip", name); return
    log("start", name)
    r = subprocess.run(f"set -o pipefail; ({cmd}) > {logf} 2>&1", shell=True, executable="/bin/bash", timeout=timeout)
    if r.returncode != 0:
        log(f"STAGE FAILED: {name}. Last lines of {logf}:"); print(sh(f"tail -n 30 {logf}"), flush=True); sys.exit(1)
    mark(name); log("done", name)

FP = "/work/fp"; OUT = "/work/out"; PY = "/work/venv/bin/python"
EPOCHS, LR, MAXLEN = os.environ.get("EPOCHS", "2"), os.environ.get("LR", "2e-4"), os.environ.get("MAXLEN", "4096")
os.makedirs(OUT, exist_ok=True)
os.makedirs("/work/eval_out", exist_ok=True)
for f in glob.glob(f"{FP}/prev_eval/*.json"):                  # base, round 2 and the first final model: same tasks, same settings, measured before
    dst = f"/work/eval_out/{os.path.basename(f)}"
    if not os.path.exists(dst): shutil.copy(f, dst)

# ---------------------------------------------------------------- 0. checks
for f in (f"{FP}/sft/final/train.jsonl", f"{FP}/sft/final/rejects.jsonl", f"{FP}/train/train_sft.py", f"{FP}/ops/rent_eval.py", f"{FP}/sa_eval.tar.gz", "/root/adapter_round2.zip"):
    if not os.path.exists(f):
        log(f"STAGE FAILED: missing {f}. Copy final_pack.zip and adapter_round2.zip to /root and unzip the pack to /work/fp."); sys.exit(1)
if os.path.getsize("/root/adapter_round2.zip") != 124215054:
    log("STAGE FAILED: /root/adapter_round2.zip is not 124,215,054 bytes (upload not finished?)"); sys.exit(1)
gpu = sh("nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader").strip()
log("GPU:", gpu, "| CPU cores:", os.cpu_count(), "| RAM:", sh("free -g | awk '/Mem:/{print $2}'").strip(), "GB")
try:
    name, mem, cc = [x.strip() for x in gpu.split("\n")[0].split(",")]
    mem_gb, cc_f = int(mem.split()[0]) / 1024, float(cc)
except Exception:
    log("STAGE FAILED: no NVIDIA GPU visible (nvidia-smi)"); sys.exit(1)
if cc_f < 7.0 or mem_gb < 15:
    log(f"STAGE FAILED: this GPU ({name}, {mem_gb:.0f} GB, compute {cc}) is too old or too small. Use a V100/T4 (16 GB) or newer: RTX 3090/4090, A5000+."); sys.exit(1)
ARCH = cc.replace(".", "")

# ---------------------------------------------------------------- 1. system, CUDA compiler, python
stage("apt", "export DEBIAN_FRONTEND=noninteractive; apt-get update -y && apt-get install -y build-essential cmake git curl zip unzip python3-venv python3-dev ca-certificates", "/work/apt.log")
def pick_nvcc():
    c12 = sorted(glob.glob("/usr/local/cuda-12*/bin/nvcc"), reverse=True)
    if cc_f < 7.5:                     # CUDA 13 compilers cannot build for Volta/Turing-older cards: use a CUDA 12 one
        return c12[0] if c12 else None
    return shutil.which("nvcc") or (c12[0] if c12 else next(iter(sorted(glob.glob("/usr/local/cuda*/bin/nvcc"), reverse=True)), None))
NVCC = pick_nvcc()
if not NVCC:
    stage("cuda", "export DEBIAN_FRONTEND=noninteractive; V=$(nvidia-smi | grep -o 'CUDA Version: [0-9]*\\.[0-9]*' | grep -o '[0-9]*\\.[0-9]*'); M=${V%.*}; N=${V#*.}; "
                  "[ \"$M\" -gt 12 ] && M=12 && N=4; curl -sLO https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb && "
                  "dpkg -i cuda-keyring_1.1-1_all.deb && apt-get update -y && apt-get install -y cuda-nvcc-$M-$N cuda-cudart-dev-$M-$N libcublas-dev-$M-$N cuda-nvml-dev-$M-$N", "/work/cuda.log")
    NVCC = pick_nvcc()
if not NVCC:
    log("STAGE FAILED: no CUDA compiler (nvcc). Use a template with the CUDA toolkit (devel image)."); sys.exit(1)
CUDA_ROOT = os.path.dirname(os.path.dirname(NVCC))
log("nvcc:", NVCC)

def build():   # llama.cpp for this GPU, in the background while the trainer installs and trains
    stage("llama", f"cd /work && (test -d llama.cpp || git clone --depth 1 https://github.com/ggml-org/llama.cpp) && cd llama.cpp && "
                   f"cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES={ARCH} -DCMAKE_CUDA_COMPILER={NVCC} -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release && "
                   "cmake --build build -j$(nproc) --target llama-quantize llama-server", "/work/llama_build.log")
bt = threading.Thread(target=build, daemon=True); bt.start()

stage("venv", "python3 -m venv /work/venv && /work/venv/bin/pip install -q --upgrade pip && /work/venv/bin/pip install -q --upgrade unsloth unsloth_zoo && "
              "/work/venv/bin/pip install -q -U 'transformers>=5.0.0' && /work/venv/bin/pip install -q gguf sentencepiece protobuf safetensors huggingface_hub", "/work/venv.log")
GPU_TEST = f"{PY} -c \"import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0), torch.cuda.get_arch_list()); x=torch.randn(512,512,device='cuda',dtype=torch.float16); print((x@x).float().sum().item()!=0)\""
if not done("gpu_check") and subprocess.run(GPU_TEST + " > /work/gpu_check.log 2>&1", shell=True).returncode != 0:
    log("this PyTorch build cannot use this GPU (" + sh("tail -n 2 /work/gpu_check.log").strip()[-160:] + "); installing one that supports it")
    stage("torch_fallback", f"/work/venv/bin/pip install -q 'torch==2.7.1' 'torchvision==0.22.1' --index-url https://download.pytorch.org/whl/cu126", "/work/torch_fallback.log")
stage("gpu_check", GPU_TEST, "/work/gpu_check.log")
stage("base", f"{PY} -c \"from huggingface_hub import snapshot_download; snapshot_download('unsloth/Qwen3.5-4B', local_dir='/work/base', "
              "allow_patterns=['*.safetensors','*.json','*.jinja','*.txt','tokenizer*'])\"", "/work/base.log")

# ---------------------------------------------------------------- 2. train the final model (fresh LoRA from the base, the round-2 recipe, all the data)
n_train = sum(1 for _ in open(f"{FP}/sft/final/train.jsonl"))
n_rej = sum(1 for _ in open(f"{FP}/sft/final/rejects.jsonl"))
log(f"training: SFT on {n_train} passed runs (epochs {EPOCHS}, lr {LR}, max-len {MAXLEN}, rank 16), then KTO with {n_rej} failed runs")
env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", PYTORCH_ALLOC_CONF="expandable_segments:True", TOKENIZERS_PARALLELISM="false",
           CUDA_VISIBLE_DEVICES="0")                      # training on GPU 0 (Unsloth trains on one GPU)
NGPU = len([l for l in gpu.split("\n") if l.strip()])
ARMS_EARLY = "base=base|--prompt v2 --budget-warn;r2=/root/adapter_round2.zip|--prompt v1 --budget-warn"
early = None
if NGPU >= 2 and os.environ.get("SKIP_EVAL") != "1":
    # a second GPU tests base and round 2 WHILE GPU 0 trains (they do not depend on the new model)
    bt.join()
    if os.path.exists("/work/llama.cpp/build/bin/llama-server"):
        log(f"{NGPU} GPUs: testing base and round 2 on GPU 1 while GPU 0 trains (progress: tail -n 3 /root/eval_early.log)")
        early = subprocess.Popen([sys.executable, f"{FP}/ops/rent_eval.py"], env=dict(os.environ, ARMS=ARMS_EARLY, GPUS="1", NO_TABLE="1",
                                 EVAL_PACK=f"{FP}/sa_eval.tar.gz", SCENARIOS=os.environ.get("EVAL_SCENARIOS", "")),
                                 stdout=open("/root/eval_early.log", "a"), stderr=subprocess.STDOUT)
if not done("train"):
    log("start train (progress: tail -n 3 /work/train.log)")
    p = subprocess.Popen([PY, f"{FP}/train/train_sft.py", "--data", f"{FP}/sft/final", "--out", "/work/train", "--model", "unsloth/Qwen3.5-4B",
                          "--epochs", EPOCHS, "--lr", LR, "--accum", "8", "--max-len", MAXLEN, "--no-gguf", "--save-steps", "25",
                          "--kto-bad", f"{FP}/sft/final/rejects.jsonl", "--kto-good", "900", "--kto-lr", os.environ.get("KTO_LR", "5e-6")],
                         stdout=open("/work/train.log", "a"), stderr=subprocess.STDOUT, env=env)
    last = 0
    while p.poll() is None:
        time.sleep(60)
        if time.time() - last > 600:
            last = time.time()
            tail = [l for l in sh("tail -c 4000 /work/train.log").replace("\r", "\n").split("\n") if "loss" in l or "it/s" in l or "s/it" in l]
            log("training:", (tail[-1] if tail else "(starting)")[-160:])
    if p.returncode != 0 or not os.path.isdir("/work/train/adapter"):
        log("STAGE FAILED: training. Last lines:"); print(sh("tail -n 40 /work/train.log"), flush=True); sys.exit(1)
    sh(f"cd /work/train && rm -f {OUT}/adapter_final.zip {OUT}/adapter_sft.zip && zip -qr {OUT}/adapter_final.zip adapter && "
       f"mkdir -p /work/sftzip && rm -rf /work/sftzip/adapter && cp -r adapter_sft /work/sftzip/adapter && cd /work/sftzip && zip -qr {OUT}/adapter_sft.zip adapter")
    mark("train"); log("done train ->", f"{OUT}/adapter_final.zip", os.path.getsize(f"{OUT}/adapter_final.zip") // 1000000, "MB")
else:
    log("skip train")
bt.join()
if early is not None:
    log("training done; waiting for the base / round-2 tests on GPU 1 to finish")
    early.wait()
    if early.returncode != 0:
        log("note: the early test stopped (see /root/eval_early.log); the remaining arms will run in the final stage")
if not os.path.exists("/work/llama.cpp/build/bin/llama-server"):
    log("STAGE FAILED: llama.cpp build. Last lines:"); print(sh("tail -n 30 /work/llama_build.log"), flush=True); sys.exit(1)

# ---------------------------------------------------------------- 3. sealed test: 4 arms, same tasks, same settings
if os.environ.get("SKIP_EVAL") != "1":
    prev = "".join(f"{n}=prev|x;" for n in ("base", "r2", "final1", "final1_plus") if os.path.exists(f"/work/eval_out/{n}.json"))
    A = f"{OUT}/adapter_final.zip"
    arms = (prev + f"sft2={OUT}/adapter_sft.zip|--prompt v1 --budget-warn;"                        # what SFT alone gives
            f"kto={A}|--prompt v1 --budget-warn;"                                                    # + KTO on our own failures
            f"kto_map={A}|--prompt v1 --budget-warn --repo-map --memory;"                            # + repo map and progress ledger
            f"kto_full={A}|--prompt v1 --budget-warn --repo-map --memory --precheck --max-steps 18;" # + code pre-check, 18 steps
            f"kto_best2={A}|--prompt v1 --budget-warn --repo-map --memory --precheck --max-steps 18 --attempts 2")  # + a 2nd try when the log looks doubtful
    eenv = dict(os.environ, ARMS=arms, EVAL_PACK=f"{FP}/sa_eval.tar.gz", SCENARIOS=os.environ.get("EVAL_SCENARIOS", ""),
                GPUS=",".join(str(i) for i in range(NGPU)))          # final and final+helpers run side by side when there are 2 GPUs
    log("start sealed test: base, round 2, final, final + new helpers (progress lines below)")
    r = subprocess.run([sys.executable, f"{FP}/ops/rent_eval.py"], env=eenv)
    if r.returncode != 0:
        log("STAGE FAILED: sealed test (see the lines above). The trained model is safe in", OUT); sys.exit(1)
    shutil.copy("/work/gguf/kto.gguf", f"{OUT}/final_Q4_K_M.gguf")
    shutil.copy("/work/eval_out/eval_results.zip", f"{OUT}/eval_results.zip")
    table = open("/work/eval_out/TABLE.txt").read()
else:
    table = "(sealed test skipped)"

# ---------------------------------------------------------------- 4. summary
summ = (f"FINAL SESSION {time.strftime('%F %H:%M')}  GPU {gpu}\ntraining rows {n_train}, epochs {EPOCHS}, lr {LR}, max-len {MAXLEN}\n"
        f"train log tail:\n{sh('tail -n 5 /work/train.log')}\nSEALED TEST (pass %):\n{table}\n")
open(f"{OUT}/session_summary.txt", "w").write(summ)
print(summ, flush=True)
log("ALL DONE. Copy to your PC (PowerShell, in Downloads):")
log("  scp -P <port> root@<host>:/work/out/eval_results.zip .   scp -P <port> root@<host>:/work/out/adapter_final.zip .   scp -P <port> root@<host>:/work/out/adapter_sft.zip .")
log("  scp -P <port> root@<host>:/work/out/final_Q4_K_M.gguf .   scp -P <port> root@<host>:/work/out/session_summary.txt .")
log("Then STOP the rented machine (it bills per minute).")
