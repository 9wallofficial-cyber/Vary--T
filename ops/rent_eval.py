#!/usr/bin/env python3
"""Sealed-test comparison of several models on ONE rented GPU (built for the GTX 1070 box; any CUDA box works).
Arms run one after another on the same tasks with the same flags; only the model (and flags you choose) differ.

Needs on the box: what ops/rent_round3.py already set up (/work/llama.cpp built, /work/venv, /work/base),
plus in /root: sa_eval.tar.gz (ops/make_eval_pack.py) and the adapter zips named in ARMS.

  ARMS="base=base|--prompt v2 --budget-warn;r2=/root/adapter_round2.zip|--prompt v1 --budget-warn;r3=/root/adapter_round3.zip|--prompt v1 --budget-warn" \
  setsid nohup python3 /root/rent_eval.py > /root/eval.log 2>&1 < /dev/null &

Optional env: EVAL_PACK (default /root/sa_eval.tar.gz), SCENARIOS (comma list), RUNS (attempts per task, default 1),
TEMP (default 0.3), SLOTS (force a slot count). Results: /work/eval_out/<arm>.json, a side-by-side table in the log,
and /work/eval_out/eval_results.zip to copy home. Resumable: start it again and finished work is skipped.
"""
import glob, json, os, shutil, subprocess, sys, threading, time, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor

def log(*a): print(time.strftime("%H:%M"), *a, flush=True)
def sh(c, t=7200): return subprocess.run(c, shell=True, capture_output=True, text=True, errors="replace", timeout=t, executable="/bin/bash").stdout
def fail(m): log("STAGE FAILED:", m); sys.exit(1)

ARMS_S = os.environ.get("ARMS", "base=base|--prompt v2 --budget-warn;r2=/root/adapter_round2.zip|--prompt v1 --budget-warn")
EVAL_PACK = os.environ.get("EVAL_PACK", "/root/sa_eval.tar.gz")
SCEN = os.environ.get("SCENARIOS", "")
RUNS = int(os.environ.get("RUNS", "1"))
TEMP = os.environ.get("TEMP", "0.3")
DEADLINE = float(os.environ.get("DEADLINE", "0") or 0)      # unix time: arms that cannot finish before it are skipped, a running arm stops (kept as <arm>_partial.json)
ARM_MIN = {}                                                  # measured minutes per run of finished arms
GPUS = [g.strip() for g in os.environ.get("GPUS", "0").split(",") if g.strip()]     # arms run in parallel, one per GPU
BIN_DIR = "/work/llama.cpp/build/bin"; PY = "/work/venv/bin/python"
CUDA_ROOT = next((d for d in sorted(glob.glob("/usr/local/cuda-12*"), reverse=True)), "/usr/local/cuda")
LD = f"{BIN_DIR}:{CUDA_ROOT}/lib64:/usr/local/cuda/lib64:/usr/lib/x86_64-linux-gnu:" + os.environ.get("LD_LIBRARY_PATH", "")
arms = []
for part in [p for p in ARMS_S.split(";") if p.strip()]:
    name, _, rest = part.partition("=")
    src, _, flags = rest.partition("|")
    arms.append((name.strip(), src.strip(), flags.strip()))
log("arms:", ", ".join(f"{n} ({s})" for n, s, _ in arms))
for need in (f"{BIN_DIR}/llama-server", f"{BIN_DIR}/llama-quantize", PY, "/work/base", EVAL_PACK):
    if not os.path.exists(need): fail(f"missing {need}: run ops/rent_round3.py once first (it builds and downloads these), and copy the eval pack")
DONE_ARMS = {n for n, _, _ in arms if os.path.exists(f"/work/eval_out/{n}.json")}      # results kept from an earlier session
for n, s, _ in arms:
    if n not in DONE_ARMS and s != "base" and not os.path.exists(s): fail(f"arm {n}: adapter {s} not found")
os.makedirs("/work/gguf", exist_ok=True); os.makedirs("/work/eval_out", exist_ok=True)
log("GPU:", sh("nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader").strip())

# ---------------------------------------------------------------- 1. one Q4_K_M file per arm
MERGE = r'''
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
'''
open("/work/eval_merge.py", "w").write(MERGE)
built = {}
for name, src, _ in arms:
    if name in DONE_ARMS:
        continue
    gg = f"/work/gguf/{name}.gguf"
    if src in built and not os.path.exists(gg):            # two arms, same model (e.g. with and without helpers): one file
        os.link(built[src], gg)
    if os.path.exists(gg) and os.path.getsize(gg) > 1_000_000_000:
        built.setdefault(src, gg)
        log(f"model {name}: ready ({os.path.getsize(gg) // 1000000} MB)"); continue
    t0 = time.time()
    hf = "/work/base"
    if src != "base":
        r = subprocess.run([PY, "/work/eval_merge.py", src, f"/work/merged_{name}"], capture_output=True, text=True)
        if r.returncode: fail(f"merge {name}: {(r.stderr or r.stdout)[-600:]}")
        log(r.stdout.strip().split("\n")[-1]); hf = f"/work/merged_{name}"
    r = subprocess.run([PY, "/work/llama.cpp/convert_hf_to_gguf.py", hf, "--outfile", f"/work/gguf/{name}_bf16.gguf", "--outtype", "bf16"], capture_output=True, text=True)
    if r.returncode: fail(f"gguf {name}: {(r.stderr or r.stdout)[-600:]}")
    r = subprocess.run([f"{BIN_DIR}/llama-quantize", f"/work/gguf/{name}_bf16.gguf", gg, "Q4_K_M"], capture_output=True, text=True, env=dict(os.environ, LD_LIBRARY_PATH=LD))
    if r.returncode: fail(f"quantize {name}: {(r.stderr or r.stdout)[-600:]}")
    os.remove(f"/work/gguf/{name}_bf16.gguf")
    if src != "base": shutil.rmtree(f"/work/merged_{name}", ignore_errors=True)
    built[src] = gg
    log(f"model {name}: built in {(time.time() - t0) / 60:.0f} min ({os.path.getsize(gg) // 1000000} MB)")

# ---------------------------------------------------------------- 2. tasks
if not os.path.isdir("/work/ev/tasks"):
    shutil.rmtree("/work/ev", ignore_errors=True); os.makedirs("/work/ev")
    sh(f"tar xzf {EVAL_PACK} -C /work/ev")
    if not os.path.isdir("/work/ev/tasks"): fail("the eval pack has no tasks/ folder (build it with ops/make_eval_pack.py)")
os.chdir("/work/ev"); sh("id agent >/dev/null 2>&1 || useradd -m agent")
tasks = sorted(glob.glob("tasks/*/"))
if SCEN:
    keep = set(SCEN.split(","))
    tasks = [t for t in tasks if json.load(open(t + "meta.json")).get("scenario") in keep]
log(f"{len(tasks)} sealed tasks x {RUNS} run(s) per arm")

def up(p):
    try: urllib.request.urlopen(f"http://127.0.0.1:{p}/health", timeout=2); return True
    except Exception: return False

def serve(gg, gpu, port):
    sh(f"pkill -f '[l]lama-server.*--port {port}'; sleep 2")     # a server left on this port by an earlier stopped run: never reuse it
    try:
        vram = int(sh(f"nvidia-smi -i {gpu} --query-gpu=memory.total --format=csv,noheader,nounits").split()[0])
    except Exception:
        vram = 8192
    choices = [int(os.environ["SLOTS"])] if os.environ.get("SLOTS") else ([24, 16, 12, 8] if vram >= 20000 else [12, 10, 8, 6, 4])
    for np_ in choices:
        cmd = f"{BIN_DIR}/llama-server -m {gg} --jinja -ngl 99 -c {8192 * np_} -np {np_} -t {max(2, (os.cpu_count() or 4) // max(1, len(GPUS)))} -b 2048 -ub 1024 --no-mmproj --cache-ram 0 --host 127.0.0.1 --port {port}"
        p = subprocess.Popen(cmd.split(), env=dict(os.environ, LD_LIBRARY_PATH=LD, CUDA_VISIBLE_DEVICES=str(gpu)),
                             stdout=open(f"/work/ev_server_{port}.log", "w"), stderr=subprocess.STDOUT, start_new_session=True)
        for _ in range(60):
            time.sleep(5)
            if up(port): return p, np_
            if p.poll() is not None: break
        p.kill(); p.wait(); time.sleep(3)
    raise RuntimeError("llama-server did not start:\n" + sh(f"tail -20 /work/ev_server_{port}.log"))

SHM = ""
try:
    st = os.statvfs("/dev/shm"); SHM = "TMPDIR=/dev/shm" if st.f_bavail * st.f_frsize > 3 * 1024**3 else ""
except Exception: pass

# ---------------------------------------------------------------- 3. arms (in parallel when several GPUs are given)
def run_arm(name, flags, gpu):
    final = f"/work/eval_out/{name}.json"
    port = 18090 + int(gpu)
    srv, slots = serve(f"/work/gguf/{name}.gguf", gpu, port)
    log(f"arm {name}: server on GPU {gpu} with {slots} slots; flags: {flags}")
    shard_root = f"/work/ev/shards_{name}"; os.makedirs(shard_root, exist_ok=True)
    for i, t in enumerate(tasks):
        d = f"{shard_root}/c{i % slots}"; os.makedirs(d, exist_ok=True)
        link = os.path.join(d, os.path.basename(t.rstrip("/")))
        if not os.path.exists(link): os.symlink(os.path.abspath(t.rstrip("/")), link)
    os.makedirs("/work/ev/res", exist_ok=True)
    sh("chown -R agent:agent /work/ev; chmod -R a+rX /work/ev")
    procs = []
    for i in range(slots):
        if not os.path.isdir(f"{shard_root}/c{i}"): continue
        cmd = (f"python3 -m smallagent.harness --tasks {shard_root}/c{i} --base-url http://127.0.0.1:{port} --runner plain --allow-unsandboxed "
               f"--no-think --approvals allow --temperature {TEMP} --runs {RUNS} --resume {flags} --out res/{name}_c{i}.json")
        procs.append(subprocess.Popen(["runuser", "-u", "agent", "--", "env", "HOME=/home/agent", f"LD_LIBRARY_PATH={LD}", *([SHM] if SHM else []), "bash", "-c", cmd],
                                      cwd="/work/ev", stdout=open(f"/work/ev/res/{name}_c{i}.log", "a"), stderr=subprocess.STDOUT, start_new_session=True))
    t0, total = time.time(), len(tasks) * RUNS
    while any(p.poll() is None for p in procs):
        time.sleep(120)
        done_ = sum(1 for f in glob.glob(f"/work/ev/res/{name}_c*.partial.jsonl") for _ in open(f))
        ok = sum(json.loads(l)["passed"] for f in glob.glob(f"/work/ev/res/{name}_c*.partial.jsonl") for l in open(f))
        rate = done_ / max(1, (time.time() - t0) / 60)
        log(f"arm {name}: {done_}/{total} done, {ok} passed ({100 * ok / max(1, done_):.1f}%), {rate:.1f}/min, about {(total - done_) / max(rate, 0.1) / 60:.1f} h left")
        if DEADLINE and time.time() > DEADLINE - 240:
            for p in procs:
                try: os.killpg(p.pid, 9)
                except Exception: pass
            srv.kill(); srv.wait()
            recs = [json.loads(l) for f in sorted(glob.glob(f"/work/ev/res/{name}_c*.partial.jsonl")) for l in open(f)]
            json.dump({"model": name, "flags": flags, "partial": True, "tasks": recs}, open(f"/work/eval_out/{name}_partial.json", "w"))
            log(f"arm {name}: STOPPED at the deadline after {len(recs)} runs (kept as {name}_partial.json, not in the table: not all tasks)")
            return
    ARM_MIN[name] = (time.time() - t0) / 60 / max(1, total)
    srv.kill(); srv.wait()
    recs = [json.loads(l) for f in sorted(glob.glob(f"/work/ev/res/{name}_c*.partial.jsonl")) for l in open(f)]
    json.dump({"model": name, "flags": flags, "prompt": "v2" if "--prompt v2" in flags else "v1", "budget_warn": "--budget-warn" in flags,
               "tasks": recs}, open(final, "w"))
    log(f"arm {name}: FINISHED {len(recs)} runs, {sum(r['passed'] for r in recs)} passed ({100 * sum(r['passed'] for r in recs) / max(1, len(recs)):.1f}%)")


todo = [(n, f) for n, _, f in arms if not os.path.exists(f"/work/eval_out/{n}.json")]
for n, _, _ in arms:
    if os.path.exists(f"/work/eval_out/{n}.json"):
        log(f"arm {n}: already done")
errors = []
def worker(gpu):
    while True:
        with lock:
            if not todo: return
            name, flags = todo.pop(0)
        if DEADLINE:
            per = (min(ARM_MIN.values()) if ARM_MIN else 0.045) * len(tasks) * RUNS * (1.8 if "--attempts" in flags else 1.0)
            if time.time() + per * 60 + 360 > DEADLINE:
                log(f"arm {name}: SKIPPED, needs about {per:.0f} min and only {(DEADLINE - time.time()) / 60:.0f} min are left"); continue
        try:
            run_arm(name, flags, gpu)
        except Exception as e:
            errors.append(f"{name}: {e}")
lock = threading.Lock()
ths = [threading.Thread(target=worker, args=(g,)) for g in GPUS]
for t in ths: t.start()
for t in ths: t.join()
if errors:
    log("ARMS WITH ERRORS (table shows the rest):", "; ".join(errors))
if os.environ.get("NO_TABLE") == "1":
    log("arms done (table later)"); sys.exit(0)

# ---------------------------------------------------------------- 4. the table
WEAK = {"recover_after_wrong_first_try", "long_incident", "partial_do_what_you_can", "ambiguous_ask", "tool_fails", "nothing_to_fix"}
arms = [a for a in arms if os.path.exists(f"/work/eval_out/{a[0]}.json")]
if not arms: fail("no arm finished")
res = {n: json.load(open(f"/work/eval_out/{n}.json"))["tasks"] for n, _, _ in arms}
scen = sorted({r["scenario"] for rs in res.values() for r in rs})
def rate(rs): return f"{100 * sum(r['passed'] for r in rs) / len(rs):5.1f}" if rs else "    -"
lines = [f"{'scenario':32}{'n':>5}" + "".join(f"{n:>9}" for n, _, _ in arms)]
for s in scen:
    lines.append(f"{s:32}{len([r for r in res[arms[0][0]] if r['scenario'] == s]):5}" + "".join(f"{rate([r for r in res[n] if r['scenario'] == s]):>9}" for n, _, _ in arms))
lines.append(f"{'WEAK SIX (pooled)':32}{len([r for r in res[arms[0][0]] if r['scenario'] in WEAK]):5}" + "".join(f"{rate([r for r in res[n] if r['scenario'] in WEAK]):>9}" for n, _, _ in arms))
lines.append(f"{'OVERALL':32}{len(res[arms[0][0]]):5}" + "".join(f"{rate(res[n]):>9}" for n, _, _ in arms))
lines.append(f"{'median steps':32}{'':5}" + "".join(f"{sorted(r['steps'] for r in res[n])[len(res[n]) // 2] if res[n] else 0:>9}" for n, _, _ in arms))
table = "\n".join(lines)
open("/work/eval_out/TABLE.txt", "w").write(table + "\n")
print(table, flush=True)
with zipfile.ZipFile("/work/eval_out/eval_results.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in glob.glob("/work/eval_out/*.json") + ["/work/eval_out/TABLE.txt"]:
        z.write(f, os.path.basename(f))
log("DONE. Results: /work/eval_out/eval_results.zip   (paired CIs: tools/compare.py A.json B.json)")
