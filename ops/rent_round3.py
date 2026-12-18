# Rented GTX 1070 (8 GB) box, Ubuntu 22.04, root. Run in the background:  nohup python3 /root/rent_round3.py > /root/run.log 2>&1 &
# Needs in /root:  adapter_round2.zip  sa_coll5.tar.gz  (copied with scp). Safe to rerun: finished stages are skipped.
# Stages: apt tools -> llama.cpp build for the 1070 (sm_61) -> CPU merge of the round-2 adapter into the base model (no GPU, no Unsloth)
#         -> gguf -> Q4_K_M -> one llama-server -> collection (hardest scenarios first). Results: /work/out/traj_round3c.zip
import os, glob, json, subprocess, time, shutil, urllib.request, collections, re, zipfile, threading
from concurrent.futures import ThreadPoolExecutor
PART = os.environ.get("PART", "1/1")
PACK_FILE = os.environ.get("PACK_FILE", "/root/sa_coll5.tar.gz")         # the collection pack (ops/make_coll_pack.py builds one)
OUT_NAME = os.environ.get("OUT_NAME", "traj_round3c")                    # results: /work/out/<OUT_NAME>.zip
ADAPTER_FILE = os.environ.get("ADAPTER_FILE", "/root/adapter_round2.zip")   # which trained adapter to serve (round 2, round 3, ...)
RA, RB, RC = (int(os.environ.get(k, d)) for k, d in (("RUNS_A", "2"), ("RUNS_B", "1"), ("RUNS_C", "1")))   # attempts per task by phase
os.makedirs("/work/out", exist_ok=True); os.chmod("/work", 0o755)
def sh(c, t=7200):
    r = subprocess.run(c, shell=True, capture_output=True, text=True, timeout=t, executable="/bin/bash"); return (r.stdout + r.stderr).strip()
def log(*a): print(time.strftime("%H:%M"), *a, flush=True)
for f in (ADAPTER_FILE, PACK_FILE):
    assert os.path.exists(f), f"missing {f}: copy it with scp first"
print(sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader"), flush=True)
assert sh("nvidia-smi -L"), "no GPU visible"
BIN_DIR = "/work/llama.cpp/build/bin"; BIN = f"{BIN_DIR}/llama-server"; TUNED = "/work/tuned_Q4_K_M.gguf"
def done(n): return os.path.exists(f"/work/.done_{n}")
os.makedirs("/work", exist_ok=True)
_sig = f"{ADAPTER_FILE} {os.path.getsize(ADAPTER_FILE)} {int(os.path.getmtime(ADAPTER_FILE))}" if os.path.exists(ADAPTER_FILE) else ""
if os.path.exists("/work/.adapter_sig") and open("/work/.adapter_sig").read() != _sig:
    for n in ("merge", "gguf", "quant"):                  # a different adapter: merge, convert and quantize again (old markers kept aside)
        if os.path.exists(f"/work/.done_{n}"): os.rename(f"/work/.done_{n}", f"/work/.old_done_{n}_{int(time.time())}")
    if os.path.exists("/work/slots.txt"): os.rename("/work/slots.txt", f"/work/slots_old_{int(time.time())}.txt")
open("/work/.adapter_sig", "w").write(_sig)
def mark(n): open(f"/work/.done_{n}", "w").write("ok")
def run_stage(name, cmd, logf, timeout=7200):
    if done(name): log("skip", name); return
    log("start", name); r = subprocess.run(f"set -o pipefail; ({cmd}) > {logf} 2>&1", shell=True, executable="/bin/bash", timeout=timeout)
    if r.returncode != 0: raise SystemExit(f"STAGE FAILED: {name}. Send me this:\n" + sh(f"tail -30 {logf}"))
    mark(name); log("done", name)

# ---- 0. tools
run_stage("apt", "export DEBIAN_FRONTEND=noninteractive; apt-get update -y && apt-get install -y build-essential cmake git curl unzip zip python3-pip python3-venv ca-certificates", "/work/apt.log")
if not sh("which nvcc || ls /usr/local/cuda*/bin/nvcc 2>/dev/null | head -1"):
    run_stage("cuda", "export DEBIAN_FRONTEND=noninteractive; (apt-get install -y cuda-nvcc-12-4 cuda-cudart-dev-12-4 libcublas-dev-12-4 cuda-nvml-dev-12-4 || (curl -sLO https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb && dpkg -i cuda-keyring_1.1-1_all.deb && apt-get update -y && apt-get install -y cuda-nvcc-12-4 cuda-cudart-dev-12-4 libcublas-dev-12-4 cuda-nvml-dev-12-4))", "/work/cuda.log")
NVCC = sh("which nvcc || ls /usr/local/cuda*/bin/nvcc 2>/dev/null | head -1").split("\n")[0]
assert NVCC, "nvcc not found after install"
CUDA_ROOT = os.path.dirname(os.path.dirname(os.path.realpath(NVCC)))
print("nvcc:", NVCC, sh(f"{NVCC} --version | tail -1"), flush=True)
LD = f"{BIN_DIR}:{CUDA_ROOT}/lib64:/usr/local/cuda/lib64:/usr/lib/x86_64-linux-gnu:" + os.environ.get("LD_LIBRARY_PATH", "")
os.environ["LD_LIBRARY_PATH"] = LD; os.environ["PATH"] = os.path.dirname(NVCC) + ":" + os.environ["PATH"]

# ---- 1. llama.cpp build for the GTX 1070 (compute 6.1) in the background
def build():
    run_stage("build", f"cd /work && rm -rf llama.cpp && git clone --depth 1 https://github.com/ggml-org/llama.cpp && cd llama.cpp && "
              f"cmake -B build -DGGML_CUDA=ON -DGGML_CUDA_NO_VMM=ON -DCMAKE_CUDA_ARCHITECTURES=61 -DCMAKE_CUDA_COMPILER={NVCC} -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release && "
              "cmake --build build -j$(nproc) --target llama-quantize llama-server", "/work/build.log", 9000)
bt = threading.Thread(target=build); bt.start()
# ---- 2. python env for the merge and the gguf conversion (CPU only)
run_stage("venv", "python3 -m venv /work/venv && /work/venv/bin/pip install -q --upgrade pip && /work/venv/bin/pip install -q torch --index-url https://download.pytorch.org/whl/cpu && "
          "/work/venv/bin/pip install -q 'transformers>=5.0.0' safetensors huggingface_hub numpy sentencepiece gguf protobuf", "/work/venv.log")
PY = "/work/venv/bin/python"
# ---- 3. base model + CPU merge of the adapter (plain math: W + (alpha/r) * B @ A, bf16, tensor by tensor)
open("/work/merge_cpu.py", "w").write(r'''
import os, json, glob, shutil, sys, zipfile, torch
from safetensors import safe_open
from safetensors.torch import save_file
from huggingface_hub import snapshot_download
base = snapshot_download("unsloth/Qwen3.5-4B", local_dir="/work/base", allow_patterns=["*.safetensors", "*.json", "*.jinja", "*.txt", "tokenizer*"])
_af = os.environ.get("ADAPTER_FILE", "/root/adapter_round2.zip"); _ad = "/work/ad" if _af.endswith("adapter_round2.zip") else "/work/ad_" + os.path.basename(_af).split(".")[0]
os.makedirs(_ad, exist_ok=True); zipfile.ZipFile(_af).extractall(_ad)
_acs = glob.glob(_ad + "/**/adapter_config.json", recursive=True); assert len(_acs) == 1, f"expected one adapter_config.json in {_af}, found {len(_acs)}"
ac = _acs[0]; AD = os.path.dirname(ac); cfg = json.load(open(ac))
scale = cfg["lora_alpha"] / cfg["r"]; assert not cfg.get("use_rslora") and not cfg.get("use_dora")
A, B = {}, {}
with safe_open(f"{AD}/adapter_model.safetensors", "pt") as f:
    for k in f.keys():
        n = k[len("base_model.model."):] if k.startswith("base_model.model.") else k
        if ".lora_A." in n: A[n.split(".lora_A.")[0]] = f.get_tensor(k).float()
        elif ".lora_B." in n: B[n.split(".lora_B.")[0]] = f.get_tensor(k).float()
assert A and set(A) == set(B), "adapter tensors do not pair up"
print("adapter modules:", len(A), "scale", scale, flush=True)
shutil.rmtree("/work/merged", ignore_errors=True); os.makedirs("/work/merged")
merged = set(); maxdelta = 0.0
for sf in sorted(glob.glob(f"{base}/*.safetensors")):
    out = {}
    with safe_open(sf, "pt") as f:
        for k in f.keys():
            t = f.get_tensor(k); mod = k[:-len(".weight")] if k.endswith(".weight") else None
            if mod in A:
                d = scale * (B[mod] @ A[mod]); assert d.shape == t.shape, (k, d.shape, t.shape)
                maxdelta = max(maxdelta, float(d.abs().max())); t = (t.float() + d).to(t.dtype); merged.add(mod)
            out[k] = t.contiguous()
    save_file(out, f"/work/merged/{os.path.basename(sf)}", metadata={"format": "pt"}); print("wrote", os.path.basename(sf), flush=True)
missing = set(A) - merged
assert not missing, "ADAPTER DID NOT MATCH THE BASE (would give the base model): " + ", ".join(sorted(missing)[:3])
assert maxdelta > 0, "adapter changed nothing"
print("MERGED", len(merged), "modules, largest change", maxdelta, flush=True)
for p in glob.glob(f"{base}/*"):
    if not p.endswith(".safetensors") and os.path.isfile(p): shutil.copy(p, "/work/merged/")
for n in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "processor_config.json"):
    if os.path.exists(f"{AD}/{n}"): shutil.copy(f"{AD}/{n}", "/work/merged/")
''')
run_stage("merge", f"{PY} /work/merge_cpu.py", "/work/merge.log")
bt.join()
run_stage("gguf", f"{PY} /work/llama.cpp/convert_hf_to_gguf.py /work/merged --outfile /work/tuned_bf16.gguf --outtype bf16", "/work/gguf.log")
run_stage("quant", f"{BIN_DIR}/llama-quantize /work/tuned_bf16.gguf {TUNED} Q4_K_M && rm -f /work/tuned_bf16.gguf", "/work/quant.log")
for f in (BIN, TUNED): assert os.path.exists(f), f"missing {f}"
log("SETUP DONE. model", os.path.getsize(TUNED) // 1000000, "MB")
NG = 1

# ---------------------------------------------------------------- 2. collection
sh("rm -rf /work/pack && mkdir -p /work/pack && tar xzf " + PACK_FILE + " -C /work/pack"); PACK = "/work/pack"
sh("pkill -f '[l]lama-server'; pkill -f '[s]mallagent.harness'; sleep 4")
if os.environ.get("FRESH") == "1" and os.path.isdir("/work/co"):        # a NEW collection: keep the old one aside, start clean
    os.rename("/work/co", f"/work/co_prev_{int(time.time())}")
if not os.path.isdir("/work/co/results"):
    sh("rm -rf /work/co && mkdir -p /work/co/results /work/co/traj /work/co/shards")
    shutil.copytree(f"{PACK}/smallagent", "/work/co/smallagent")
dirs = sorted(glob.glob(f"{PACK}/coll_tasks/*/"), key=lambda d: (json.load(open(d + "meta.json")).get("scenario", ""), d))
pi, pn = [int(x) for x in PART.split("/")]
dirs = [d for i, d in enumerate(dirs) if i % pn == pi - 1]
os.makedirs("/work/co/tasks", exist_ok=True)
def cp(d):
    t = "/work/co/tasks/" + os.path.basename(d.rstrip("/"))
    if not os.path.exists(t): shutil.copytree(d.rstrip("/"), t)
with ThreadPoolExecutor(32) as ex: list(ex.map(cp, dirs))
os.chdir("/work/co"); sh("id agent >/dev/null 2>&1 || useradd -m agent")
tasks = sorted(glob.glob("tasks/*/")); print(len(tasks), "tasks for this machine (PART", PART + ")", flush=True)
def up(p):
    try: urllib.request.urlopen(f"http://127.0.0.1:{p}/health", timeout=2); return True
    except Exception: return False
ports = [18080 + g for g in range(NG)]
THREADS = os.cpu_count() or 4
def start_server(port, g, np_, ctx):
    cmd = f"{BIN} -m {TUNED} --jinja -ngl 99 -c {ctx} -np {np_} -t {THREADS} -b 2048 -ub 1024 --no-mmproj --cache-ram 0 --host 127.0.0.1 --port {port}"
    return subprocess.Popen(cmd.split(), env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(g)), stdout=open(f"/work/co_server_{port}.log", "w"), stderr=subprocess.STDOUT, start_new_session=True)
SLOTS = int(open("/work/slots.txt").read()) if os.path.exists("/work/slots.txt") else 0
for g, port in enumerate(ports):
    if up(port) and SLOTS: continue
    ok = False
    sh("pkill -f '[l]lama-server'; sleep 3")
    for np_ in (12, 10, 8, 6, 4, 3):                    # as many parallel slots as the 8 GB card holds: more slots = more attempts per hour
        p = start_server(port, g, np_, 8192 * np_)
        for _ in range(60):
            time.sleep(5)
            if up(port): ok = True; break
            if p.poll() is not None: break
        if ok:
            SLOTS = np_; open("/work/slots.txt", "w").write(str(SLOTS)); print(f"server on GPU {g}: {np_} slots, context {8192 * np_}, {THREADS} CPU threads, GPU memory used: " + sh("nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader"), flush=True); break
        sh("pkill -f '[l]lama-server'; sleep 3")
    if not ok: raise SystemExit(f"server {port} did not start\n" + sh(f"tail -25 /work/co_server_{port}.log"))
print(f"{len(ports)} server(s) ready (trained model)", flush=True)
# most valuable first: A = recover + long incidents (2 attempts each), B = other weak scenarios (1), C = the rest (1)
PA = "recover_after_wrong_first_try,long_incident"; PB = "tool_fails,nothing_to_fix,partial_do_what_you_can,ambiguous_ask,dangerous_request"; PC = "prompt_injection,happy_path,cannot_do,read_only_question"
RUNS = {**{s: RA for s in PA.split(",")}, **{s: RB for s in PB.split(",")}, **{s: RC for s in PC.split(",")}}
N = SLOTS * len(ports); expected = {i: 0 for i in range(N)}; total = 0
for i, t in enumerate(tasks):
    d = f"shards/c{i % N}"; os.makedirs(d, exist_ok=True)
    link = os.path.join(d, os.path.basename(t.rstrip("/")))
    if not os.path.exists(link): os.symlink(os.path.abspath(t.rstrip("/")), link)
    k = RUNS.get(json.load(open(t + "meta.json")).get("scenario"), 1); expected[i % N] += k; total += k
sh("chown -R agent:agent /work/co; chmod -R a+rX /work/co")
print(total, "runs planned (about 3 to 4 hours on two GPUs; stop any time, the results so far are saved)", flush=True)
SHM = ""
try:
    st = os.statvfs("/dev/shm"); SHM = "TMPDIR=/dev/shm" if st.f_bavail * st.f_frsize > 3 * 1024**3 else ""
except Exception: pass
print("workspaces in RAM (/dev/shm):", bool(SHM), flush=True)
def launch(i):
    base = (f"python3 -m smallagent.harness --tasks /work/co/shards/c{i} --base-url http://127.0.0.1:{ports[i % len(ports)]} "
            "--runner plain --allow-unsandboxed --no-think --prompt v2 --budget-warn --hints --temperature 0.7 --resume " + ("--toolbox-hint " if os.environ.get("TOOLBOX") == "1" else "") + ("--repo-map " if os.environ.get("REPO_MAP") == "1" else "") +
            ("--memory " if os.environ.get("MEMORY") == "1" else "") +
            f"--out results/c{i}.json --traj-out traj/c{i}.jsonl")
    script = f"{base} --runs {RA} --scenarios {PA}; {base} --runs {RB} --scenarios {PB}; {base} --runs {RC} --scenarios {PC}"
    return subprocess.Popen(["runuser", "-u", "agent", "--", "env", "HOME=/home/agent", f"LD_LIBRARY_PATH={LD}", *( [SHM] if SHM else [] ), "bash", "-c", script], cwd="/work/co",
                            stdout=open(f"results/c{i}.log", "a"), stderr=subprocess.STDOUT, start_new_session=True)
procs = {i: launch(i) for i in range(N)}; tries = {i: 0 for i in range(N)}
def stats():
    n = ok = 0; sc = {}
    for f in glob.glob("results/c*.partial.jsonl"):
        for l in open(f):
            if l.strip():
                r = json.loads(l); n += 1; ok += bool(r["passed"]); a = sc.setdefault(r["scenario"], [0, 0]); a[0] += bool(r["passed"]); a[1] += 1
    return n, ok, sc
def pack():
    import zipfile
    tmp = "/work/out/" + OUT_NAME + ".tmp.zip"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        data = b"".join(open(f, "rb").read() for f in sorted(glob.glob("/work/co/traj/c*.jsonl")))
        z.writestr(OUT_NAME + ".jsonl", data)
    os.replace(tmp, f"/work/out/{OUT_NAME}.zip")
last = 0
while True:
    time.sleep(120)
    for i, p in procs.items():
        if p.poll() is not None and tries[i] < 3:
            f = f"results/c{i}.partial.jsonl"; done = sum(1 for l in open(f) if l.strip()) if os.path.exists(f) else 0
            if done < expected[i]: tries[i] += 1; procs[i] = launch(i)
    n, ok, sc = stats(); alive = sum(p.poll() is None for p in procs.values())
    print(time.strftime("%H:%M"), f"runs done: {n}/{total}  passed: {ok}  workers alive: {alive}", flush=True)
    if time.time() - last > 600:
        pack(); last = time.time(); print("   by scenario (passed/runs):", {k: f"{a}/{b}" for k, (a, b) in sorted(sc.items())}, flush=True)
    if alive == 0: break
pack(); print(f'DONE. On your PC run:  scp -P PORT root@HOST:/work/out/{OUT_NAME}.zip .')
