#!/usr/bin/env python3
"""ALL IN ONE, on one cheap GPU (built for an RTX 5060 Ti 16 GB; any CUDA card >= 12 GB):
setup -> training smoke test -> our model (final2 + prove-it gate) collects -> self-verification data -> short warm training
-> sealed test of the new model AND of final2 with the gate -> the better one becomes the production model file.

No teacher. Every stage is capped by the clock (HOURS); if training cannot work on this box, it is skipped and the run still
ends with a measured, packaged production model (final2 + gate).

In /root: aio_pack.zip, adapter_final2.zip, collected_traj.zip, sft_data.zip
    mkdir -p /work/aio && unzip -oq /root/aio_pack.zip -d /work/aio
    HOURS=4.5 setsid nohup python3 /work/aio/ops/all_in_one.py > /root/aio.log 2>&1 < /dev/null &
Results: /work/out  (smallagent-4b-Q4_K_M.gguf, adapter_final3.zip, eval_results.zip, summary.txt, new_traj.zip)
"""
import glob, hashlib, json, os, random, re, shutil, subprocess, sys, threading, time, urllib.request

T0 = time.time()
DEADLINE = T0 + float(os.environ.get("HOURS", "4.5")) * 3600
AIO, OUT, EPY, TPY = "/work/aio", "/work/out", "/work/venv/bin/python", "/work/tvenv/bin/python"
TRAIN_RES = 1.0 * 3600          # kept for training; the sealed-test reserve is computed from the real number of tasks
PROD = "--prompt v1 --budget-warn --repo-map --memory --precheck --max-steps 18 --prove --step-cap 22"


def log(*a): print(time.strftime("%H:%M"), f"[{(time.time() - T0) / 3600:.1f} h, {max(0, DEADLINE - time.time()) / 3600:.1f} h left]", *a, flush=True)
def sh(c, t=7200): return subprocess.run(c, shell=True, capture_output=True, text=True, errors="replace", timeout=t, executable="/bin/bash").stdout
def done(n): return os.path.exists(f"/work/.aio_{n}")
def mark(n): open(f"/work/.aio_{n}", "w").write(time.strftime("%F %T"))
def stage(name, cmd, logf, fatal=True, timeout=10800):
    if done(name): log("skip", name); return True
    log("start", name)
    try:
        rc = subprocess.run(f"({cmd}) > {logf} 2>&1", shell=True, executable="/bin/bash", timeout=timeout).returncode
    except subprocess.TimeoutExpired:
        rc = -1
    if rc != 0:
        log(f"{'STAGE FAILED' if fatal else 'warning: failed'}: {name}. Last lines of {logf}:"); print(sh(f"tail -n 25 {logf}"), flush=True)
        if fatal: sys.exit(1)
        return False
    mark(name); log("done", name); return True


os.makedirs(OUT, exist_ok=True); os.makedirs("/work/eval_out", exist_ok=True); os.makedirs("/work/traj3", exist_ok=True)
for f in ("/root/adapter_final2.zip", "/root/collected_traj.zip", "/root/sft_data.zip", f"{AIO}/sa_eval.tar.gz", f"{AIO}/pool.tar.gz"):
    if not os.path.exists(f): log("STAGE FAILED: missing", f); sys.exit(1)
for f in glob.glob(f"{AIO}/prev_eval/*.json"):
    if not os.path.exists(f"/work/eval_out/{os.path.basename(f)}"): shutil.copy(f, "/work/eval_out/")
gpus = [[x.strip() for x in l.split(",")] for l in sh("nvidia-smi --query-gpu=index,name,memory.total,compute_cap --format=csv,noheader").strip().split("\n") if l.strip()]
g0 = gpus[0]; CC = float(g0[3]); VRAM = int(g0[2].split()[0]); ARCH = g0[3].replace(".", "")
log("GPU:", g0[1], g0[2], "compute", g0[3], "| cores", os.cpu_count())

# ---------------------------------------------------------------- 1. setup (each step skipped if an earlier run did it)
stage("apt", "export DEBIAN_FRONTEND=noninteractive; apt-get update -y && apt-get install -y build-essential cmake git curl zip unzip python3-venv python3-dev ca-certificates", "/work/apt.log")
def nv_ver(n):
    m = re.search(r"release (\d+)\.(\d+)", sh(f"{n} --version")) if n and os.path.exists(n) else None
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)
def best_nvcc():
    c = sorted(glob.glob("/usr/local/cuda-1*/bin/nvcc"), key=nv_ver, reverse=True)
    return c[0] if c else shutil.which("nvcc")
NEED = (12, 8) if CC >= 12.0 else (12, 0)
if nv_ver(best_nvcc()) < NEED:
    stage("cuda", "export DEBIAN_FRONTEND=noninteractive; curl -sLO https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb && "
                  "dpkg -i cuda-keyring_1.1-1_all.deb && apt-get update -y && apt-get install -y cuda-nvcc-12-8 cuda-cudart-dev-12-8 libcublas-dev-12-8 cuda-nvml-dev-12-8", "/work/cuda.log")
NV = best_nvcc(); CUDA_HOME = os.path.dirname(os.path.dirname(NV))
log("CUDA compiler:", NV, nv_ver(NV))
BIN = "/work/llama.cpp/build/bin"
LD = f"{BIN}:{CUDA_HOME}/lib64:/usr/local/cuda/lib64:/usr/lib/x86_64-linux-gnu:" + os.environ.get("LD_LIBRARY_PATH", "")
def build():
    if os.path.exists(f"{BIN}/llama-server") and os.path.exists(f"{BIN}/llama-quantize"): return
    stage("llama", f"cd /work && (test -d llama.cpp || git clone --depth 1 https://github.com/ggml-org/llama.cpp) && cd llama.cpp && rm -rf build && "
                   f"cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES={ARCH} -DCMAKE_CUDA_COMPILER={NV} -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release && "
                   "cmake --build build -j$(nproc) --target llama-quantize llama-server", "/work/llama_build.log")
bt = threading.Thread(target=build); bt.start()
if not os.path.exists(EPY):        # CPU PyTorch is enough to merge adapters and write GGUF files
    stage("evenv", "python3 -m venv /work/venv && /work/venv/bin/pip install -q --upgrade pip && /work/venv/bin/pip install -q torch --index-url https://download.pytorch.org/whl/cpu && "
                   "/work/venv/bin/pip install -q 'transformers>=5.0.0' gguf sentencepiece protobuf safetensors huggingface_hub numpy", "/work/evenv.log")
if not os.path.isdir("/work/base") or not glob.glob("/work/base/*.safetensors"):
    stage("base", f"{EPY} -c \"from huggingface_hub import snapshot_download; snapshot_download('unsloth/Qwen3.5-4B', local_dir='/work/base', "
                  "allow_patterns=['*.safetensors','*.json','*.jinja','*.txt','tokenizer*'])\"", "/work/base.log")
stage("data_in", f"mkdir -p /work/pool /work/prev /work/final2 && tar xzf {AIO}/pool.tar.gz -C /work/pool && unzip -oq /root/collected_traj.zip -d /work/prev && "
                 "unzip -oq /root/sft_data.zip -d /work/prev && unzip -oq /root/adapter_final2.zip -d /work/final2 && ls /work/final2/adapter/adapter_model.safetensors", "/work/data_in.log")
shutil.rmtree("/work/ev", ignore_errors=True); os.makedirs("/work/ev"); sh(f"tar xzf {AIO}/sa_eval.tar.gz -C /work/ev")
sh("id agent >/dev/null 2>&1 || useradd -m agent")

# training venv: GPU PyTorch + Unsloth; the newest PyTorch first, else the build last night's training ran on (2.7.1, CUDA 12.8 for RTX 50xx)
GPU_TEST = f"{TPY} -c \"import torch; assert torch.cuda.is_available(); x=torch.randn(256,256,device='cuda',dtype=torch.bfloat16); print(torch.__version__, (x@x).float().abs().sum().item()>0)\""
TRAIN_OK = True
if not done("tvenv"):
    stage("tvenv_install", "python3 -m venv /work/tvenv && /work/tvenv/bin/pip install -q --upgrade pip && /work/tvenv/bin/pip install -q --upgrade unsloth unsloth_zoo && "
                           "/work/tvenv/bin/pip install -q -U 'transformers>=5.0.0' && /work/tvenv/bin/pip install -q ninja packaging einops", "/work/tvenv.log", fatal=False)
    need_fb = subprocess.run(GPU_TEST + " > /work/gpu_test.log 2>&1", shell=True).returncode != 0
    if not need_fb:
        tcu0 = sh(f"{TPY} -c 'import torch; print(torch.version.cuda)'").strip()
        need_fb = tcu0.split(".")[0] != str(nv_ver(NV)[0])      # PyTorch CUDA 13 vs nvcc 12: causal-conv1d cannot be built, a measured 99 s/step instead of 6.5
        if need_fb: log(f"PyTorch is built for CUDA {tcu0} but the compiler is {nv_ver(NV)}: using the matching PyTorch so the fast kernel can be built")
    if need_fb:
        idx = "cu128" if CC >= 12.0 or nv_ver(NV) >= (12, 8) else "cu126"
        log(f"installing PyTorch 2.7.1 ({idx})")
        subprocess.run(f"/work/tvenv/bin/pip install -q 'torch==2.7.1' 'torchvision==0.22.1' --index-url https://download.pytorch.org/whl/{idx} > /work/torch_fb.log 2>&1", shell=True)
    TRAIN_OK = subprocess.run(GPU_TEST + " > /work/gpu_test.log 2>&1", shell=True).returncode == 0
    if TRAIN_OK:
        tcu = sh(f"{TPY} -c 'import torch; print(torch.version.cuda)'").strip()
        log("training PyTorch:", sh("tail -n 1 /work/gpu_test.log").strip(), "| CUDA", tcu)
        if tcu.split(".")[0] == str(nv_ver(NV)[0]):       # fast kernel for this model's conv layers (built against this exact PyTorch)
            stage("causal_conv1d", f"export CUDA_HOME={CUDA_HOME}; MAX_JOBS={os.cpu_count()} /work/tvenv/bin/pip install --no-deps --no-build-isolation causal-conv1d && "
                                   f"{TPY} -c 'import causal_conv1d'", "/work/cc1d.log", fatal=False, timeout=2400)
        tv = tuple(int(x) for x in re.findall(r"\d+", sh(f"{TPY} -c 'import torch; print(torch.__version__)'"))[:2] or [0, 0])
        if tv >= (2, 11):                                  # flash-linear-attention needs a recent PyTorch
            stage("fla", "/work/tvenv/bin/pip install -q --no-deps fla-core flash-linear-attention", "/work/fla.log", fatal=False)
        mark("tvenv")
    else:
        log("training cannot use this GPU (see /work/gpu_test.log): training skipped, the run still tests and packages final2 + gate")
TRAIN_OK = TRAIN_OK and subprocess.run(GPU_TEST + " > /work/gpu_test.log 2>&1", shell=True).returncode == 0

# a 4-step training smoke test before any GPU time goes into collection; on failure without fla, once more
SMOKE = (f"cd {AIO} && {TPY} -I tools/make_sft.py {AIO}/traj_old/traj_round2.jsonl --out /work/smoke > /dev/null && "
         f"rm -rf /work/smoke_out && timeout 1500 {TPY} train/train_sft.py --data /work/smoke --out /work/smoke_out --model /work/base --max-steps 4 --accum 4 --max-len 2048 --no-gguf")
if TRAIN_OK and not done("smoke"):
    for f in ("/work/AUTO_INIT", "/work/STOP_AT"):
        if os.path.exists(f): os.remove(f)
    t = time.time()
    if not stage("smoke", SMOKE, "/work/smoke.log", fatal=False, timeout=1600):
        sh("/work/tvenv/bin/pip uninstall -y flash-linear-attention fla-core")
        log("retrying the smoke test without flash-linear-attention")
        if os.path.exists("/work/.aio_smoke"): os.remove("/work/.aio_smoke")
        TRAIN_OK = stage("smoke2", SMOKE, "/work/smoke2.log", fatal=False, timeout=1600)
    if TRAIN_OK:
        sp = re.findall(r"([\d.]+)s/it", sh("cat /work/smoke.log /work/smoke2.log 2>/dev/null"))
        log(f"training works ({(time.time() - t) / 60:.0f} min for the test{', ~' + sp[-1] + ' s/step at 4 runs/step' if sp else ''})")
    else:
        log("training does not work on this box: skipped; the run still tests and packages final2 + gate")
bt.join()
if not os.path.exists(f"{BIN}/llama-server"): log("STAGE FAILED: llama.cpp build"); print(sh("tail -n 20 /work/llama_build.log")); sys.exit(1)

# ---------------------------------------------------------------- 2. collection with final2 + gate (the production agent)
def gguf_for(adapter_zip, name):
    gg = f"/work/gguf/{name}.gguf"
    if os.path.exists(gg) and os.path.getsize(gg) > 1e9: return gg
    os.makedirs("/work/gguf", exist_ok=True)
    for cmd in ([EPY, f"{AIO}/ops/merge_adapter.py", adapter_zip, f"/work/merged_{name}"],
                [EPY, "/work/llama.cpp/convert_hf_to_gguf.py", f"/work/merged_{name}", "--outfile", f"/work/gguf/{name}_bf16.gguf", "--outtype", "bf16"],
                [f"{BIN}/llama-quantize", f"/work/gguf/{name}_bf16.gguf", gg, "Q4_K_M"]):
        r = subprocess.run(cmd, capture_output=True, text=True, errors="replace", env=dict(os.environ, LD_LIBRARY_PATH=LD))
        if r.returncode: log(f"STAGE FAILED: model file {name}: {(r.stderr or r.stdout)[-400:]}"); sys.exit(1)
    os.remove(f"/work/gguf/{name}_bf16.gguf"); shutil.rmtree(f"/work/merged_{name}", ignore_errors=True)
    return gg

def up(port):
    try: urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2); return True
    except Exception: return False

def serve(model, port, choices):
    sh(f"pkill -f '[l]lama-server.*--port {port}'; sleep 2")
    for np_ in choices:
        cmd = f"{BIN}/llama-server -m {model} --jinja -ngl 99 -c {8192 * np_} -np {np_} -t {os.cpu_count() or 4} -b 2048 -ub 1024 --no-mmproj --cache-ram 0 --host 127.0.0.1 --port {port}"
        p = subprocess.Popen(cmd.split(), env=dict(os.environ, LD_LIBRARY_PATH=LD), stdout=open(f"/work/server_{port}.log", "w"), stderr=subprocess.STDOUT, start_new_session=True)
        for _ in range(90):
            time.sleep(4)
            if up(port): return p, np_
            if p.poll() is not None: break
        p.kill(); p.wait(); time.sleep(3)
    return None, 0

def count(pattern):
    n = ok = 0
    for f in glob.glob(pattern):
        for l in open(f, errors="replace"):
            try: ok += json.loads(l)["verified"]; n += 1
            except Exception: pass
    return n, ok

is_dev = lambda tid: int(hashlib.md5(tid.encode()).hexdigest(), 16) % 1000 < 50      # make_sft's val split: never collected on, never trained on
WEAK = ["recover_after_wrong_first_try", "partial_do_what_you_can", "happy_path", "tool_fails", "nothing_to_fix", "long_incident", "dangerous_request"]
# time kept for the sealed test: one arm of every task takes about n / 12 minutes (measured on a 3090)
n_eval = len(glob.glob("/work/ev/**/meta.json", recursive=True)) or 721
arms_n = (0 if os.path.exists("/work/eval_out/final3_prove.json") else 1) + (0 if os.path.exists("/work/eval_out/final2_prove.json") else 1)
EVAL_RES = max(1, arms_n) * (n_eval / 12.0 * 60 + 300)
if TRAIN_OK and not done("collect"):
    gg2 = gguf_for("/root/adapter_final2.zip", "final2")
    stat = {}
    for f in glob.glob(f"{AIO}/traj_old/*.jsonl") + glob.glob("/work/prev/traj/*.jsonl"):
        for l in open(f, errors="replace"):
            try: r = json.loads(l)
            except Exception: continue
            s = stat.setdefault(r["task_id"], [0, 0]); s[0 if r["verified"] else 1] += 1
    pool = {}
    for m in glob.glob("/work/pool/**/meta.json", recursive=True):
        d = os.path.dirname(m); tid = os.path.basename(d)
        if not is_dev(tid): pool[tid] = (d, json.load(open(m)).get("scenario", ""))
    R = random.Random(11)
    def shuf(xs): xs = sorted(xs); R.shuffle(xs); return xs
    weak = [t for t in pool if pool[t][1] in WEAK]
    mixed = shuf([t for t in weak if stat.get(t, [0, 0])[0] and stat[t][1]])          # sometimes solved, sometimes not: the most learnable
    never = shuf([t for t in weak if t in stat and not stat[t][0]])
    once = shuf([t for t in weak if stat.get(t, [0, 0])[0] and not stat[t][1]])
    fresh = shuf([t for t in weak if t not in stat])             # tasks nobody has attempted yet (new Gemini tasks)
    order = fresh + mixed + never + once
    until = DEADLINE - TRAIN_RES - EVAL_RES - 0.3 * 3600
    eval_res = EVAL_RES
    if until - time.time() < 25 * 60:
        need = (time.time() - T0 + TRAIN_RES + eval_res + 0.3 * 3600 + 25 * 60) / 3600
        log(f"STAGE FAILED: HOURS is too small. After setup only {max(0, until - time.time()) / 60:.0f} min are left for collecting. "
            f"Start again with HOURS={need:.1f} or more (finished stages are skipped).")
        sys.exit(1)
    log(f"collect: {len(fresh)} new weak tasks, {len(mixed)} weak tasks solved only sometimes, {len(never)} never solved, {len(once)} always solved; until {time.strftime('%H:%M', time.localtime(until))}")
    srv, slots = serve(gg2, 18100, [12, 8, 6] if VRAM >= 14000 else [8, 6, 4])
    if not srv: log("STAGE FAILED: llama-server did not start"); print(sh("tail -20 /work/server_18100.log")); sys.exit(1)
    root = "/work/co3"
    for i, t in enumerate(order):
        dd = f"{root}/c{i % slots}"; os.makedirs(dd, exist_ok=True)
        link = os.path.join(dd, f"{i:05d}_{t}")
        if not os.path.exists(link): os.symlink(pool[t][0], link)
    shutil.copytree(f"{AIO}/smallagent", f"{root}/smallagent", dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
    sh(f"chown -R agent:agent {root} /work/traj3; chmod -R a+rX {root} /work/pool; chmod a+rwx /work/traj3")
    st = os.statvfs("/dev/shm"); shm = ["TMPDIR=/dev/shm"] if st.f_bavail * st.f_frsize > 3 * 1024**3 else []
    procs = []
    for i in range(slots):
        if not os.path.isdir(f"{root}/c{i}"): continue
        cmd = (f"python3 -m smallagent.harness --tasks {root}/c{i} --base-url http://127.0.0.1:18100 --model local --runner plain --allow-unsandboxed "
               f"--no-think --link-order --resume {PROD} --temperature 0.7 --runs 1 --out {root}/res_c{i}.json --traj-out /work/traj3/own_c{i}.jsonl")
        procs.append(subprocess.Popen(["runuser", "-u", "agent", "--", "env", "HOME=/home/agent", *shm, "bash", "-c", cmd], cwd=root,
                                      stdout=open(f"{root}/log_c{i}.txt", "a"), stderr=subprocess.STDOUT, start_new_session=True))
    t0, last = time.time(), 0
    while any(p.poll() is None for p in procs) and time.time() < until:
        time.sleep(30)
        if time.time() - last > 600:
            last = time.time(); n, ok = count("/work/traj3/own_c*.jsonl")
            log(f"collect: {n} runs, {ok} verified ({100 * ok / max(1, n):.0f}%), {n / max(1, (time.time() - t0) / 60):.1f}/min")
    for p in procs:
        try: os.killpg(p.pid, 9)
        except Exception: pass
    srv.kill(); srv.wait()
    n, ok = count("/work/traj3/own_c*.jsonl")
    refused = sum(1 for f in glob.glob("/work/traj3/own_c*.jsonl") for l in open(f, errors="replace") if "NOT SENT: your report says" in l)
    log(f"collect DONE: {n} runs, {ok} verified, {refused} runs where the gate stopped a false 'done'")
    mark("collect")

# ---------------------------------------------------------------- 3. data: new verified runs (gate refusals turned into self-checks) + replay
if TRAIN_OK and not done("data"):
    new = sorted(glob.glob("/work/traj3/own_c*.jsonl"))
    os.makedirs("/work/sft3/final", exist_ok=True)
    stage("data_sft", f"cd {AIO} && {EPY} -I tools/make_sft.py {' '.join(new)} --out /work/sft3/new --max-per-task 2 --per-task recover_after_wrong_first_try=3 "
                      "--per-task partial_do_what_you_can=3 --rejects-out /work/sft3/rejects.jsonl --rejects-teacher local", "/work/data3.log", timeout=1800)
    rows = [l for l in open("/work/sft3/new/train.jsonl") if l.strip()]
    old = [l for l in open("/work/prev/sft/final/train.jsonl") if l.strip()]
    R = random.Random(5); R.shuffle(old)
    have = {json.loads(l)["task_id"] for l in rows}
    replay = [l for l in old if json.loads(l)["task_id"] not in have][:max(800, len(rows))]   # keeps what final2 already does well
    mix = rows + replay; R.shuffle(mix)
    open("/work/sft3/final/train.jsonl", "w").write("".join(x if x.endswith("\n") else x + "\n" for x in mix))
    shutil.copy("/work/prev/sft/final/val.jsonl", "/work/sft3/final/val.jsonl")
    rj = [l for l in open("/work/sft3/rejects.jsonl") if l.strip()]; R.shuffle(rj)
    open("/work/sft3/rejects_cap.jsonl", "w").write("".join(rj[:500]))
    log(f"data: {len(rows)} new verified runs + {len(replay)} replayed rows = {len(mix)} train rows; {min(500, len(rj))} of our failed runs for KTO; "
        + sh("head -c 600 /work/sft3/new/stats.txt").replace("\n", " | "))
    mark("data")

# ---------------------------------------------------------------- 4. short warm training from final2
if TRAIN_OK and not done("train"):
    n_new = sum(1 for _ in open("/work/sft3/new/train.jsonl")) if os.path.exists("/work/sft3/new/train.jsonl") else 0
    if n_new < 40:
        log(f"only {n_new} new verified runs: not worth training; final2 + gate is the production model"); TRAIN_OK = False
    else:
        end_kto = DEADLINE - EVAL_RES - 0.2 * 3600
        open("/work/STOP_AT", "w").write(f"{end_kto - 0.25 * 3600:.0f} {end_kto:.0f}")
        if os.path.exists("/work/AUTO_INIT"): os.remove("/work/AUTO_INIT")
        log(f"training from final2: {sum(1 for _ in open('/work/sft3/final/train.jsonl'))} rows, 1 epoch, lr 5e-5, then KTO; SFT stops by "
            f"{time.strftime('%H:%M', time.localtime(end_kto - 900))}, KTO by {time.strftime('%H:%M', time.localtime(end_kto))}")
        env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", TOKENIZERS_PARALLELISM="false", CUDA_VISIBLE_DEVICES="0")
        rc = subprocess.run([TPY, f"{AIO}/train/train_sft.py", "--data", "/work/sft3/final", "--out", "/work/train3", "--model", "/work/base",
                             "--warm-from", "/work/final2/adapter", "--lr", "5e-5", "--epochs", "1", "--accum", "8", "--max-len", "4096", "--no-gguf",
                             "--save-steps", "40"] + (["--kto-bad", "/work/sft3/rejects_cap.jsonl", "--kto-good", "400", "--kto-lr", "5e-6"]
                                                      if sum(1 for _ in open("/work/sft3/rejects_cap.jsonl")) >= 50 else []),
                            stdout=open("/work/train3.log", "a"), stderr=subprocess.STDOUT, env=env).returncode
        if rc != 0 or not os.path.isdir("/work/train3/adapter"):
            log("training FAILED (kept going without it):"); print(sh("tail -n 25 /work/train3.log"), flush=True); TRAIN_OK = False
        else:
            if "WARM START from" not in sh("cat /work/train3.log"):
                log("warning: the warm start from final2 did not load; this model was trained from scratch on a small set")
            sh(f"cd /work/train3 && rm -f {OUT}/adapter_final3.zip && zip -qr {OUT}/adapter_final3.zip adapter")
            log("training done:", sh("grep -a -E 'WARM START|time limit|KTO result|KTO: SKIPPED|FINAL adapter' /work/train3.log | tail -4").strip().replace("\n", " | ")[:600])
            mark("train")
TRAIN_OK = done("train")

# ---------------------------------------------------------------- 5. sealed test: the new model and final2, both with the gate
arms = []
if TRAIN_OK and not os.path.exists("/work/eval_out/final3_prove.json"): arms.append(f"final3_prove={OUT}/adapter_final3.zip|{PROD}")
if not os.path.exists("/work/eval_out/final2_prove.json"): arms.append(f"final2_prove=/root/adapter_final2.zip|{PROD}")
if os.path.exists("/work/gguf/final2.gguf") and not os.path.exists("/work/gguf/final2_prove.gguf"): os.link("/work/gguf/final2.gguf", "/work/gguf/final2_prove.gguf")
prev = "".join(f"{os.path.basename(f)[:-5]}=prev|x;" for f in sorted(glob.glob("/work/eval_out/*.json")) if not f.endswith("_partial.json"))
log("sealed test:", ", ".join(a.split("=")[0] for a in arms) or "(all done)")
subprocess.run([sys.executable, f"{AIO}/ops/rent_eval.py"], env=dict(os.environ, ARMS=prev + ";".join(arms), EVAL_PACK=f"{AIO}/sa_eval.tar.gz",
                                                                   GPUS="0", DEADLINE=str(DEADLINE)))

# ---------------------------------------------------------------- 6. pick and package (the better measured model becomes the production file)
def score(n):
    f = f"/work/eval_out/{n}.json"
    if not os.path.exists(f): return None
    rs = json.load(open(f))["tasks"]; return 100 * sum(r["passed"] for r in rs) / max(1, len(rs))
s3, s2, sf = score("final3_prove"), score("final2_prove"), score("final2_full")
# the release rule: final3 only if it measured at least as well as final2 with the gate (or, if that arm did not run, as final2_full)
ref = s2 if s2 is not None else sf
best = "final3_prove" if (s3 is not None and (ref is None or s3 >= ref)) else "final2_prove"
gg = f"/work/gguf/{best}.gguf" if os.path.exists(f"/work/gguf/{best}.gguf") else "/work/gguf/final2.gguf"
if os.path.exists(gg): shutil.copy(gg, f"{OUT}/smallagent-4b-Q4_K_M.gguf")
sh(f"cp /work/eval_out/eval_results.zip {OUT}/ 2>/dev/null; cd /work && zip -qr {OUT}/new_traj.zip traj3")
summ = (f"ALL-IN-ONE {time.strftime('%F %H:%M')}  GPU {g0[1]}\nsealed pass %: final2_full (before) {sf}, final2 + gate {s2}, final3 + gate {s3}\n"
        f"production model: {best} (smallagent-4b-Q4_K_M.gguf), run it with the prove-it gate on (the default in `sa run`)\n\n"
        + (open("/work/eval_out/TABLE.txt").read() if os.path.exists("/work/eval_out/TABLE.txt") else "(no table)"))
open(f"{OUT}/summary.txt", "w").write(summ); print(summ, flush=True)
log("ALL DONE. Copy /work/out/* to your PC, then delete the machine.")
