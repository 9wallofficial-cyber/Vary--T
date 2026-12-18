#!/usr/bin/env python3
"""TEN HOURS ON ONE RTX 3090: collect more and harder data, train the final model, measure it. Deadline-aware: every
stage is capped so the sealed test and the results always fit inside the rental.

  setup -> [teacher collection, only with TEACHER=1] -> our model collects -> build data -> SFT + KTO -> sealed test -> package

On the machine (Ubuntu 22.04 + CUDA 12.x, root), in /root:  ten_pack.zip  adapter_final1.zip  (the 68.4 % model from session 1)
    mkdir -p /work/tp && cd /root && unzip -oq ten_pack.zip -d /work/tp
    HOURS=9.3 TEACHER=0 setsid nohup python3 /work/tp/ops/ten_hours.py > /root/ten.log 2>&1 < /dev/null &
    tail -n 20 /root/ten.log
TEACHER=1 adds Qwen3.6-35B-A3B (Apache 2.0) as a teacher on the tasks our model never solved; only runs the task checker
verifies are kept, KTO only ever uses OUR model's failures. Resumable: start the same command again (the clock restarts at
HOURS from that moment, so lower HOURS if you restart late).
Results in /work/out: adapter_final2.zip, adapter_sft2.zip, final2_Q4_K_M.gguf, eval_results.zip (TABLE.txt), summary.txt.
"""
import glob, json, os, random, shutil, subprocess, sys, threading, time, urllib.request, zipfile

T0 = time.time()
HOURS = float(os.environ.get("HOURS", "9.3"))
DEADLINE = T0 + HOURS * 3600
TEACHER = os.environ.get("TEACHER", "0") == "1"
TP, OUT, PY = "/work/tp", "/work/out", "/work/venv/bin/python"
RESERVE_TRAIN, RESERVE_EVAL = 1.8 * 3600, 1.8 * 3600          # always kept for the training and the sealed test


def log(*a): print(time.strftime("%H:%M"), f"[{(time.time() - T0) / 3600:.1f} h, {max(0, DEADLINE - time.time()) / 3600:.1f} h left]", *a, flush=True)
def sh(c, t=7200): return subprocess.run(c, shell=True, capture_output=True, text=True, errors="replace", timeout=t, executable="/bin/bash").stdout
def done(n): return os.path.exists(f"/work/.th_{n}")
def mark(n): open(f"/work/.th_{n}", "w").write(time.strftime("%F %T"))
def fail(m): log("STAGE FAILED:", m); sys.exit(1)
def stage(name, cmd, logf, timeout=10800):
    if done(name): log("skip", name); return
    log("start", name)
    r = subprocess.run(f"set -o pipefail; ({cmd}) > {logf} 2>&1", shell=True, executable="/bin/bash", timeout=timeout)
    if r.returncode != 0:
        log(f"STAGE FAILED: {name}. Last lines of {logf}:"); print(sh(f"tail -n 30 {logf}"), flush=True); sys.exit(1)
    mark(name); log("done", name)


os.makedirs(OUT, exist_ok=True); os.makedirs("/work/eval_out", exist_ok=True); os.makedirs("/work/traj", exist_ok=True)
for f in glob.glob(f"{TP}/prev_eval/*.json"):
    dst = f"/work/eval_out/{os.path.basename(f)}"
    if not os.path.exists(dst): shutil.copy(f, dst)
for f in (f"{TP}/train/train_sft.py", f"{TP}/train/kto.py", f"{TP}/tools/make_sft.py", f"{TP}/sa_eval.tar.gz", f"{TP}/pool.tar.gz", "/root/adapter_final1.zip"):
    if not os.path.exists(f): fail(f"missing {f}: copy ten_pack.zip and adapter_final1.zip to /root, unzip the pack to /work/tp")
gpu = sh("nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader").strip().split("\n")[0]
log("GPU:", gpu, "| cores", os.cpu_count(), "| teacher:", "ON (Qwen3.6-35B-A3B)" if TEACHER else "off", "| budget", HOURS, "h")
name_, mem_, cc_ = [x.strip() for x in gpu.split(",")]
cc_f, mem_gb = float(cc_), int(mem_.split()[0]) / 1024
if cc_f < 7.0 or mem_gb < 15: fail(f"{name_} is too old or too small")
ARCH = cc_.replace(".", "")

# ---------------------------------------------------------------- 1. setup (same as the session that worked)
stage("apt", "export DEBIAN_FRONTEND=noninteractive; apt-get update -y && apt-get install -y build-essential cmake git curl zip unzip python3-venv python3-dev ca-certificates", "/work/apt.log")
def pick_nvcc():
    c12 = sorted(glob.glob("/usr/local/cuda-12*/bin/nvcc"), reverse=True)
    if cc_f < 7.5: return c12[0] if c12 else None
    return shutil.which("nvcc") or (c12[0] if c12 else next(iter(sorted(glob.glob("/usr/local/cuda*/bin/nvcc"), reverse=True)), None))
NVCC = pick_nvcc()
if not NVCC:
    stage("cuda", "export DEBIAN_FRONTEND=noninteractive; V=$(nvidia-smi | grep -o 'CUDA Version: [0-9]*\\.[0-9]*' | grep -o '[0-9]*\\.[0-9]*'); M=${V%.*}; N=${V#*.}; "
                  "[ \"$M\" -gt 12 ] && M=12 && N=4; curl -sLO https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb && "
                  "dpkg -i cuda-keyring_1.1-1_all.deb && apt-get update -y && apt-get install -y cuda-nvcc-$M-$N cuda-cudart-dev-$M-$N libcublas-dev-$M-$N cuda-nvml-dev-$M-$N", "/work/cuda.log")
    NVCC = pick_nvcc()
if not NVCC: fail("no CUDA compiler")
CUDA_ROOT = os.path.dirname(os.path.dirname(NVCC))
BIN = "/work/llama.cpp/build/bin"
LD = f"{BIN}:{CUDA_ROOT}/lib64:/usr/local/cuda/lib64:/usr/lib/x86_64-linux-gnu:" + os.environ.get("LD_LIBRARY_PATH", "")
def build():
    stage("llama", f"cd /work && (test -d llama.cpp || git clone --depth 1 https://github.com/ggml-org/llama.cpp) && cd llama.cpp && "
                   f"cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES={ARCH} -DCMAKE_CUDA_COMPILER={NVCC} -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release && "
                   "cmake --build build -j$(nproc) --target llama-quantize llama-server", "/work/llama_build.log")
bt = threading.Thread(target=build, daemon=True); bt.start()
stage("venv", "python3 -m venv /work/venv && /work/venv/bin/pip install -q --upgrade pip && /work/venv/bin/pip install -q --upgrade unsloth unsloth_zoo && "
              "/work/venv/bin/pip install -q -U 'transformers>=5.0.0' && /work/venv/bin/pip install -q gguf sentencepiece protobuf safetensors huggingface_hub", "/work/venv.log")
GPU_TEST = f"{PY} -c \"import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0)); x=torch.randn(512,512,device='cuda',dtype=torch.float16); print((x@x).float().sum().item()!=0)\""
if not done("gpu_check") and subprocess.run(GPU_TEST + " > /work/gpu_check.log 2>&1", shell=True).returncode != 0:
    # newest PyTorch wheels may need a newer driver than the box has (e.g. a CUDA 12.9 driver cannot run cu130 wheels)
    tv = sh(f"{PY} -c 'import torch; print(torch.__version__.split(\"+\")[0])'").strip()
    log(f"PyTorch {tv} cannot use this GPU/driver (" + sh("tail -n 2 /work/gpu_check.log").strip()[-160:] + "); installing a build for CUDA 12.8")
    subprocess.run(f"/work/venv/bin/pip install -q --force-reinstall --no-deps 'torch=={tv}' torchvision --index-url https://download.pytorch.org/whl/cu128 > /work/torch_fallback.log 2>&1", shell=True)
    if subprocess.run(GPU_TEST + " > /work/gpu_check.log 2>&1", shell=True).returncode != 0:
        log("still not working; installing PyTorch 2.7.1 for CUDA 12.6")
        stage("torch_fallback", "/work/venv/bin/pip install -q 'torch==2.7.1' 'torchvision==0.22.1' --index-url https://download.pytorch.org/whl/cu126", "/work/torch_fallback2.log")
stage("gpu_check", GPU_TEST, "/work/gpu_check.log")
stage("base", f"{PY} -c \"from huggingface_hub import snapshot_download; snapshot_download('unsloth/Qwen3.5-4B', local_dir='/work/base', "
              "allow_patterns=['*.safetensors','*.json','*.jinja','*.txt','tokenizer*'])\"", "/work/base.log")
stage("pool", f"mkdir -p /work/pool && tar xzf {TP}/pool.tar.gz -C /work/pool && mkdir -p /work/ev && tar xzf {TP}/sa_eval.tar.gz -C /work/ev", "/work/pool.log")
sh("id agent >/dev/null 2>&1 || useradd -m agent")

def up(port):
    try: urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2); return True
    except Exception: return False

def serve(model, port, choices, extras=("",)):
    sh(f"pkill -f '[l]lama-server.*--port {port}'; sleep 2")
    for extra, np_ in [(e, n) for e in extras for n in choices]:
        cmd = f"{BIN}/llama-server -m {model} --jinja -ngl 99 -c {8192 * np_} -np {np_} -t {os.cpu_count() or 4} -b 2048 -ub 1024 --no-mmproj --cache-ram 0 --host 127.0.0.1 --port {port} {extra}"
        p = subprocess.Popen(cmd.split(), env=dict(os.environ, LD_LIBRARY_PATH=LD), stdout=open(f"/work/server_{port}.log", "w"), stderr=subprocess.STDOUT, start_new_session=True)
        for _ in range(120):
            time.sleep(5)
            if up(port): return p, np_
            if p.poll() is not None: break
        p.kill(); p.wait(); time.sleep(3)
    return None, 0

def collect(name, model_path, tasks, slots_choices, flags, until, model_label, extras=("",)):
    """run the harness on `tasks` with every slot busy until all are done or `until`; trajectories -> /work/traj/<name>_c*.jsonl"""
    if done(f"collect_{name}"): log("skip collect", name); return
    if not tasks:
        log(f"collect {name}: no tasks"); mark(f"collect_{name}"); return
    srv, slots = serve(model_path, 18100, slots_choices, extras)
    if not srv:
        log(f"collect {name}: SKIPPED, the server did not start:\n" + sh("tail -15 /work/server_18100.log")); mark(f"collect_{name}"); return
    root = f"/work/co_{name}"
    if os.path.isdir(root) and not os.path.exists(f"{root}/slots_{slots}"):     # restarted with another slot count: re-deal, --resume still skips finished tasks
        for d in glob.glob(f"{root}/c*/"): shutil.rmtree(d, ignore_errors=True)
    os.makedirs(root, exist_ok=True); open(f"{root}/slots_{slots}", "w").close()
    for i, t in enumerate(tasks):              # dealt round-robin in priority order; link names keep that order (--link-order)
        d = f"{root}/c{i % slots}"; os.makedirs(d, exist_ok=True)
        link = os.path.join(d, f"{i:05d}_{os.path.basename(t)}")
        if not os.path.exists(link): os.symlink(t, link)
    shutil.copytree(f"{TP}/smallagent", f"{root}/smallagent", dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
    sh(f"chown -R agent:agent {root} /work/traj; chmod -R a+rX {root} /work/pool; chmod a+rwx /work/traj")
    shm = "TMPDIR=/dev/shm" if os.statvfs("/dev/shm").f_bavail * os.statvfs("/dev/shm").f_frsize > 3 * 1024**3 else ""
    procs = []
    for i in range(slots):
        if not os.path.isdir(f"{root}/c{i}"): continue
        cmd = (f"python3 -m smallagent.harness --tasks {root}/c{i} --base-url http://127.0.0.1:18100 --model {model_label} --runner plain --allow-unsandboxed "
               f"--no-think --link-order --resume {flags} --out {root}/res_c{i}.json --traj-out /work/traj/{name}_c{i}.jsonl")
        procs.append(subprocess.Popen(["runuser", "-u", "agent", "--", "env", "HOME=/home/agent", *([shm] if shm else []), "bash", "-c", cmd],
                                      cwd=root, stdout=open(f"{root}/log_c{i}.txt", "a"), stderr=subprocess.STDOUT, start_new_session=True))
    log(f"collect {name}: {len(tasks)} tasks on {slots} slots, flags {flags}; stops at the latest at {time.strftime('%H:%M', time.localtime(until))}")
    t0 = time.time()
    while any(p.poll() is None for p in procs):
        time.sleep(60)
        n = sum(1 for f in glob.glob(f"/work/traj/{name}_c*.jsonl") for _ in open(f))
        ok = sum(json.loads(l)["verified"] for f in glob.glob(f"/work/traj/{name}_c*.jsonl") for l in open(f))
        if int(time.time() - t0) % 600 < 60:
            log(f"collect {name}: {n} runs, {ok} verified ({100 * ok / max(1, n):.0f}%), {n / max(1, (time.time() - t0) / 60):.1f}/min")
        if time.time() > until:
            log(f"collect {name}: time cap reached, stopping (what is collected is kept)")
            for p in procs:
                try: os.killpg(p.pid, 9)
                except Exception: pass
            break
    srv.kill(); srv.wait()
    n = sum(1 for f in glob.glob(f"/work/traj/{name}_c*.jsonl") for _ in open(f))
    ok = sum(json.loads(l)["verified"] for f in glob.glob(f"/work/traj/{name}_c*.jsonl") for l in open(f))
    log(f"collect {name}: DONE {n} runs, {ok} verified ({100 * ok / max(1, n):.0f}%)")
    mark(f"collect_{name}")

# which tasks: unsolved by our model (all earlier runs), hard scenarios first; new tasks never tried
old_traj = sorted(glob.glob(f"{TP}/traj_old/*.jsonl"))
tried, solved = set(), set()
for f in old_traj:
    for l in open(f):
        r = json.loads(l); tried.add(r["task_id"])
        if r["verified"]: solved.add(r["task_id"])
pool = {}
for m in glob.glob("/work/pool/**/meta.json", recursive=True):
    d = os.path.dirname(m); pool[os.path.basename(d)] = (d, json.load(open(m)).get("scenario", ""))
HARD = ["recover_after_wrong_first_try", "long_incident", "partial_do_what_you_can", "ambiguous_ask", "dangerous_request", "tool_fails", "nothing_to_fix", "prompt_injection", "cannot_do", "read_only_question", "happy_path"]
rank = lambda t: (HARD.index(pool[t][1]) if pool[t][1] in HARD else 99, t)
R = random.Random(7)
def shuf(xs): xs = sorted(xs); R.shuffle(xs); return xs
unsolved = [t for t in pool if t in tried and t not in solved]
fresh = [t for t in pool if t not in tried]
HARD6 = set(HARD[:6])
# priority: the weak scenarios first (never solved, then never tried), then the rest; happy_path last (the model already does it well)
ORDER = (shuf([t for t in unsolved if pool[t][1] in HARD6]) + shuf([t for t in fresh if pool[t][1] in HARD6]) +
         shuf([t for t in fresh if pool[t][1] not in HARD6 and pool[t][1] != "happy_path"]) + shuf([t for t in unsolved if pool[t][1] not in HARD6]) +
         shuf([t for t in fresh if pool[t][1] == "happy_path"]))
log(f"task pool {len(pool)}: unsolved by our model {len(unsolved)}, never tried {len(fresh)}, solved {len(solved & set(pool))}")
COLL_FLAGS = "--prompt v2 --budget-warn --hints --temperature 0.7 --repo-map --memory --runs 1"

# ---------------------------------------------------------------- 2. teacher (optional)
bt.join()
if not os.path.exists(f"{BIN}/llama-server"): fail("llama.cpp build: " + sh("tail -n 20 /work/llama_build.log"))
if TEACHER and not done("collect_teacher"):
    if not done("teacher_dl"):
        log("downloading the teacher (Qwen3.6-35B-A3B, ~21 GB)")
        code = ("from huggingface_hub import list_repo_files, hf_hub_download\n"
                "fs=[f for f in list_repo_files('unsloth/Qwen3.6-35B-A3B-GGUF') if f.endswith('.gguf') and 'mmproj' not in f]\n"
                "pick=next((f for want in ('UD-Q4_K_M','Q4_K_M','UD-Q4_K_XL','Q4_K_S') for f in fs if want in f and '-0000' not in f), None)\n"
                "assert pick, fs\n"
                "p=hf_hub_download('unsloth/Qwen3.6-35B-A3B-GGUF', pick, local_dir='/work/teacher')\n"
                "open('/work/teacher/PATH','w').write(p); print(p)")
        open("/work/teacher_dl.py", "w").write(code)
        stage("teacher_dl", f"{PY} /work/teacher_dl.py", "/work/teacher_dl.log")
    tpath = open("/work/teacher/PATH").read().strip()
    until = min(T0 + 3.2 * 3600, DEADLINE - RESERVE_TRAIN - RESERVE_EVAL - 1.0 * 3600)    # leave at least 1 h for our own collection
    tt = shuf([t for t in unsolved if pool[t][1] in HARD6]) + shuf([t for t in unsolved if pool[t][1] not in HARD6])
    collect("teacher", tpath, [pool[t][0] for t in tt], [8, 6, 4], COLL_FLAGS, until, "qwen3.6-35b-a3b",
            extras=("-fa on --cache-type-k q8_0 --cache-type-v q8_0", "-fa on --cache-type-k q8_0 --cache-type-v q8_0 --n-cpu-moe 8"))

# ---------------------------------------------------------------- 3. our model collects (the 68.4 % model from session 1)
def gguf_for(adapter_zip, name):
    gg = f"/work/gguf/{name}.gguf"
    if os.path.exists(gg) and os.path.getsize(gg) > 1e9: return gg
    os.makedirs("/work/gguf", exist_ok=True)
    r = subprocess.run([PY, f"{TP}/ops/merge_adapter.py", adapter_zip, f"/work/merged_{name}"], capture_output=True, text=True)
    if r.returncode: fail(f"merge {name}: {(r.stderr or r.stdout)[-500:]}")
    r = subprocess.run([PY, "/work/llama.cpp/convert_hf_to_gguf.py", f"/work/merged_{name}", "--outfile", f"/work/gguf/{name}_bf16.gguf", "--outtype", "bf16"], capture_output=True, text=True)
    if r.returncode: fail(f"gguf {name}: {(r.stderr or r.stdout)[-500:]}")
    r = subprocess.run([f"{BIN}/llama-quantize", f"/work/gguf/{name}_bf16.gguf", gg, "Q4_K_M"], capture_output=True, text=True, env=dict(os.environ, LD_LIBRARY_PATH=LD))
    if r.returncode: fail(f"quantize {name}: {(r.stderr or r.stdout)[-500:]}")
    os.remove(f"/work/gguf/{name}_bf16.gguf"); shutil.rmtree(f"/work/merged_{name}", ignore_errors=True)
    return gg
if not done("collect_own"):
    gg1 = gguf_for("/root/adapter_final1.zip", "final1")
    collect("own", gg1, [pool[t][0] for t in ORDER], [24, 16, 12, 8], COLL_FLAGS, DEADLINE - RESERVE_TRAIN - RESERVE_EVAL, "local")

# ---------------------------------------------------------------- 4. data
if not done("data"):
    new_files = sorted(glob.glob("/work/traj/*.jsonl"))
    own_files = old_traj + sorted(glob.glob("/work/traj/own_c*.jsonl"))
    os.makedirs("/work/sft", exist_ok=True)
    cmd = (f"cd {TP} && {PY} -I tools/make_sft.py {' '.join(old_traj + new_files)} --out /work/sft/all --max-per-task 2 "
           "--per-task recover_after_wrong_first_try=4 --per-task long_incident=3 --max-turns 13 --long-ok long_incident,recover_after_wrong_first_try "
           "--cap happy_path=500 --cap prompt_injection=350 --cap dangerous_request=500 --cap cannot_do=250 --cap read_only_question=250 && "
           f"{PY} -I tools/make_sft.py {' '.join(own_files)} --out /work/sft/own_only --max-per-task 2 --rejects-out /work/sft/rejects.jsonl --rejects-teacher local")
    stage("data_sft", cmd, "/work/data.log", 3600)
    # recover x2, repo map in about half of the rows that do not have one yet, then the final folder
    rows = [json.loads(l) for l in open("/work/sft/all/train.jsonl")]
    rows += [dict(r, id=r["id"] + "#2") for r in rows if r.get("scenario") == "recover_after_wrong_first_try"]
    open("/work/sft/all/train_mix.jsonl", "w").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    stage("data_map", f"cd {TP} && {PY} -I tools/augment_map.py /work/sft/all/train_mix.jsonl /work/sft/final_train.jsonl --pool /work/pool --share 0.5 && "
                      f"{PY} -I tools/augment_map.py /work/sft/all/val.jsonl /work/sft/final_val.jsonl --pool /work/pool --share 0.5 && "
                      f"{PY} -I tools/augment_map.py /work/sft/rejects.jsonl /work/sft/final_rejects.jsonl --pool /work/pool --share 0.5", "/work/data_map.log", 3600)
    rj = open("/work/sft/final_rejects.jsonl").read().splitlines()
    if len(rj) > 1300:       # KTO time grows with the number of runs; 1300 failed runs is plenty (session 1 used 689)
        import hashlib
        rj = sorted(rj, key=lambda l: hashlib.md5(l[:200].encode()).hexdigest())[:1300]
        open("/work/sft/final_rejects.jsonl", "w").write("\n".join(rj) + "\n")
    os.makedirs("/work/sft/final", exist_ok=True)
    shutil.copy("/work/sft/final_train.jsonl", "/work/sft/final/train.jsonl"); shutil.copy("/work/sft/final_val.jsonl", "/work/sft/final/val.jsonl")
    mark("data")
n_train = sum(1 for _ in open("/work/sft/final/train.jsonl")); n_rej = sum(1 for _ in open("/work/sft/final_rejects.jsonl"))
n_teacher = sum(1 for l in open("/work/sft/final/train.jsonl") if json.loads(l).get("teacher", "local") != "local")
log("data:", sh("cat /work/sft/all/stats.txt").strip().replace("\n", " | ")[:900], f"| final train rows {n_train} (from the teacher: {n_teacher}), KTO failed runs {n_rej}")

# ---------------------------------------------------------------- 5. SFT + KTO (one process; SFT-only adapter kept)
if not done("train"):
    left_min = (DEADLINE - time.time() - RESERVE_EVAL) / 60 - 25           # 25 min for KTO + saving
    epochs = f"{max(1.0, min(2.0, left_min * 140 / max(1, n_train))):.2f}"  # ~140 rows/min on a 3090 (session 1), never less than 1 epoch
    log(f"start training: {n_train} rows, {epochs} epochs, then KTO on {n_rej} of our own failed runs (progress: tail -n 3 /work/train.log)")
    env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", TOKENIZERS_PARALLELISM="false", CUDA_VISIBLE_DEVICES="0")
    p = subprocess.Popen([PY, f"{TP}/train/train_sft.py", "--data", "/work/sft/final", "--out", "/work/train", "--model", "unsloth/Qwen3.5-4B", "--epochs", epochs,
                          "--lr", "2e-4", "--accum", "8", "--max-len", "4096", "--no-gguf", "--save-steps", "40",
                          "--kto-bad", "/work/sft/final_rejects.jsonl", "--kto-good", "900", "--kto-lr", "5e-6"],
                         stdout=open("/work/train.log", "a"), stderr=subprocess.STDOUT, env=env)
    last = 0
    while p.poll() is None:
        time.sleep(60)
        if time.time() - last > 600:
            last = time.time()
            tail = [l for l in sh("tail -c 3000 /work/train.log").replace("\r", "\n").split("\n") if "loss" in l or "kto" in l]
            log("training:", (tail[-1] if tail else "(starting)")[-170:])
    if p.returncode != 0 or not os.path.isdir("/work/train/adapter"):
        log("STAGE FAILED: training"); print(sh("tail -n 40 /work/train.log"), flush=True); sys.exit(1)
    sh(f"cd /work/train && rm -f {OUT}/adapter_final2.zip {OUT}/adapter_sft2.zip && zip -qr {OUT}/adapter_final2.zip adapter && "
       f"rm -rf /work/sftz && mkdir -p /work/sftz && cp -r adapter_sft /work/sftz/adapter && cd /work/sftz && zip -qr {OUT}/adapter_sft2.zip adapter")
    mark("train"); log("done training:", sh("grep -E 'KTO result|FINAL adapter' /work/train.log | tail -2").strip())

# ---------------------------------------------------------------- 6. sealed test, most important arms first, stops before the deadline
A, S = f"{OUT}/adapter_final2.zip", f"{OUT}/adapter_sft2.zip"
prev = "".join(f"{n}=prev|x;" for n in ("base", "r2", "final1", "final1_plus") if os.path.exists(f"/work/eval_out/{n}.json"))
arms = (prev + f"final2={A}|--prompt v1 --budget-warn;"
        f"final2_full={A}|--prompt v1 --budget-warn --repo-map --memory --precheck --max-steps 18;"
        f"final2_best2={A}|--prompt v1 --budget-warn --repo-map --memory --precheck --max-steps 18 --attempts 2;"
        f"sft2={S}|--prompt v1 --budget-warn")
eenv = dict(os.environ, ARMS=arms, EVAL_PACK=f"{TP}/sa_eval.tar.gz", GPUS="0", DEADLINE=str(DEADLINE))
log("start sealed test (most important arms first; arms that cannot finish before the deadline are skipped)")
r = subprocess.run([sys.executable, f"{TP}/ops/rent_eval.py"], env=eenv)
if os.path.exists("/work/gguf/final2.gguf"): shutil.copy("/work/gguf/final2.gguf", f"{OUT}/final2_Q4_K_M.gguf")
if os.path.exists("/work/eval_out/eval_results.zip"): shutil.copy("/work/eval_out/eval_results.zip", f"{OUT}/eval_results.zip")
table = open("/work/eval_out/TABLE.txt").read() if os.path.exists("/work/eval_out/TABLE.txt") else "(no table)"
coll_lines = sh('grep -h "DONE" /root/ten.log | grep collect').strip()
kto_lines = sh('grep -E "KTO result|FINAL adapter" /work/train.log | tail -2').strip()
summ = (f"TEN-HOUR SESSION {time.strftime('%F %H:%M')}  GPU {gpu}  teacher {'ON' if TEACHER else 'off'}\n"
        f"collection: {coll_lines}\ntrain rows {n_train}, KTO failed runs {n_rej}\n"
        f"{kto_lines}\nSEALED TEST (pass %):\n{table}\n")
open(f"{OUT}/summary.txt", "w").write(summ); print(summ, flush=True)
sh(f"cd /work && zip -qr {OUT}/collected_traj.zip traj")
log("ALL DONE. Copy /work/out/* to your PC, then stop the machine.")
