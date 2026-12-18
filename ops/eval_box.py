#!/usr/bin/env python3
"""Sealed test only, on any CUDA box (1+ GPUs, >= 8 GB each): setup -> rent_eval.py with the new models.
In /root: eval2_pack.zip, adapter_final2.zip, adapter_sft2.zip
    mkdir -p /work/ep && unzip -oq /root/eval2_pack.zip -d /work/ep
    HOURS=4 setsid nohup python3 /work/ep/ops/eval_box.py > /root/eval.log 2>&1 < /dev/null &
Arms (two GPUs = two at a time): final2 + sft2 first, then final2_full + final2_best2. Results: /work/eval_out/eval_results.zip
"""
import glob, os, shutil, subprocess, sys, threading, time
T0 = time.time(); EP = "/work/ep"; PY = "/work/venv/bin/python"
DEADLINE = T0 + float(os.environ.get("HOURS", "4")) * 3600
def log(*a): print(time.strftime("%H:%M"), *a, flush=True)
def sh(c, t=7200): return subprocess.run(c, shell=True, capture_output=True, text=True, errors="replace", timeout=t, executable="/bin/bash").stdout
def done(n): return os.path.exists(f"/work/.eb_{n}")
def stage(name, cmd, logf):
    if done(name): log("skip", name); return
    log("start", name)
    if subprocess.run(f"({cmd}) > {logf} 2>&1", shell=True, executable="/bin/bash").returncode:
        log(f"STAGE FAILED: {name}"); print(sh(f"tail -n 30 {logf}"), flush=True); sys.exit(1)
    open(f"/work/.eb_{name}", "w").close(); log("done", name)
for f in ("/root/adapter_final2.zip", f"{EP}/sa_eval.tar.gz", f"{EP}/ops/rent_eval.py", f"{EP}/ops/merge_adapter.py"):
    if not os.path.exists(f): log("STAGE FAILED: missing", f); sys.exit(1)
os.makedirs("/work/eval_out", exist_ok=True)
for f in glob.glob(f"{EP}/prev_eval/*.json"):
    if not os.path.exists(f"/work/eval_out/{os.path.basename(f)}"): shutil.copy(f, "/work/eval_out/")
gpus = [l.split(",") for l in sh("nvidia-smi --query-gpu=index,name,memory.total,compute_cap --format=csv,noheader").strip().split("\n") if l.strip()]
log("GPUs:", "; ".join(",".join(x.strip() for x in g[1:]) for g in gpus), "| cores", os.cpu_count())
ARCH = ";".join(sorted({g[3].strip().replace(".", "") for g in gpus}))
stage("apt", "export DEBIAN_FRONTEND=noninteractive; apt-get update -y && apt-get install -y build-essential cmake git curl zip unzip python3-venv python3-dev ca-certificates", "/work/apt.log")
def nvcc():
    c = sorted(glob.glob("/usr/local/cuda-12*/bin/nvcc"), reverse=True)
    return shutil.which("nvcc") or (c[0] if c else next(iter(sorted(glob.glob("/usr/local/cuda*/bin/nvcc"), reverse=True)), None))
if not nvcc():
    stage("cuda", "export DEBIAN_FRONTEND=noninteractive; curl -sLO https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb && "
                  "dpkg -i cuda-keyring_1.1-1_all.deb && apt-get update -y && apt-get install -y cuda-nvcc-12-4 cuda-cudart-dev-12-4 libcublas-dev-12-4 cuda-nvml-dev-12-4", "/work/cuda.log")
NV = nvcc()
def nv_ver(n):
    import re
    m = re.search(r"release (\d+)\.(\d+)", sh(f"{n} --version")) if n else None
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)
MAXCC = max(float(g[3]) for g in gpus)
if MAXCC >= 12.0 and nv_ver(NV) < (12, 8):          # RTX 50xx (Blackwell, sm_120) needs CUDA 12.8 or newer to compile for it
    log(f"GPU compute {MAXCC}: needs CUDA >= 12.8, have {nv_ver(NV)}; installing CUDA 12.8 compiler")
    stage("cuda128", "export DEBIAN_FRONTEND=noninteractive; curl -sLO https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb && "
                     "dpkg -i cuda-keyring_1.1-1_all.deb && apt-get update -y && apt-get install -y cuda-nvcc-12-8 cuda-cudart-dev-12-8 libcublas-dev-12-8 cuda-nvml-dev-12-8", "/work/cuda128.log")
    NV = "/usr/local/cuda-12.8/bin/nvcc"
if not NV or not os.path.exists(NV): log("STAGE FAILED: no CUDA compiler"); sys.exit(1)
log("CUDA compiler:", NV, nv_ver(NV), "| GPU arch", ARCH)
def build():
    stage("llama", f"cd /work && (test -d llama.cpp || git clone --depth 1 https://github.com/ggml-org/llama.cpp) && cd llama.cpp && "
                   f"cmake -B build -DGGML_CUDA=ON '-DCMAKE_CUDA_ARCHITECTURES={ARCH}' -DCMAKE_CUDA_COMPILER={NV} -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release && "
                   "cmake --build build -j$(nproc) --target llama-quantize llama-server", "/work/llama_build.log")
bt = threading.Thread(target=build); bt.start()
# the eval only needs PyTorch on the CPU (merging the adapter); no GPU build, no driver problems
stage("venv", "python3 -m venv /work/venv && /work/venv/bin/pip install -q --upgrade pip && /work/venv/bin/pip install -q torch --index-url https://download.pytorch.org/whl/cpu && "
              "/work/venv/bin/pip install -q 'transformers>=5.0.0' gguf sentencepiece protobuf safetensors huggingface_hub numpy", "/work/venv.log")
stage("base", f"{PY} -c \"from huggingface_hub import snapshot_download; snapshot_download('unsloth/Qwen3.5-4B', local_dir='/work/base', "
              "allow_patterns=['*.safetensors','*.json','*.jinja','*.txt','tokenizer*'])\"", "/work/base.log")
# always unpack the pack's eval folder fresh: it carries the agent code being tested
shutil.rmtree("/work/ev", ignore_errors=True); os.makedirs("/work/ev"); sh(f"tar xzf {EP}/sa_eval.tar.gz -C /work/ev")
bt.join()
if not done("llama"): log("STAGE FAILED: llama.cpp build"); sys.exit(1)
A = "/root/adapter_final2.zip"
FULL = "--prompt v1 --budget-warn --repo-map --memory --precheck --max-steps 18"
prev = "".join(f"{os.path.basename(f)[:-5]}=prev|x;" for f in sorted(glob.glob("/work/eval_out/*.json")) if not f.endswith("_partial.json"))
arms = os.environ.get("ARMS") or (prev + f"final2_prove={A}|{FULL} --prove --step-cap 22")
if os.path.exists("/work/gguf/final2.gguf") and not os.path.exists("/work/gguf/final2_prove.gguf"):
    os.link("/work/gguf/final2.gguf", "/work/gguf/final2_prove.gguf")      # same model as last time: no rebuild
env = dict(os.environ, ARMS=arms, EVAL_PACK=f"{EP}/sa_eval.tar.gz", GPUS=",".join(g[0].strip() for g in gpus), DEADLINE=str(DEADLINE))
log("start sealed test on GPUs", env["GPUS"], "| stops by", time.strftime("%H:%M", time.localtime(DEADLINE)))
subprocess.run([sys.executable, f"{EP}/ops/rent_eval.py"], env=env)
os.makedirs("/work/out", exist_ok=True)
gg = next((g for g in sorted(glob.glob("/work/gguf/final2*.gguf")) if os.path.getsize(g) > 1e9), None)
if gg and not os.path.exists("/work/out/smallagent-4b-Q4_K_M.gguf"):
    shutil.copy(gg, "/work/out/smallagent-4b-Q4_K_M.gguf"); log("production model file: /work/out/smallagent-4b-Q4_K_M.gguf")
if os.path.exists("/work/eval_out/eval_results.zip"): shutil.copy("/work/eval_out/eval_results.zip", "/work/out/")
log("ALL DONE. Copy /work/out/* to your PC.")
