# ROUND 3 TRAINING: continue from the round-2 adapter. Works on Kaggle (T4) and Colab (T4). No keys, no Drive.
# Needs two files anywhere under /kaggle/input or /content or the current folder:  train_pack_round3.zip  and  adapter_round2.zip
# Output: adapter_round3.zip (in /kaggle/working or /content) + training.log. Takes about 1 to 2 hours on a T4.
import os, sys, glob, subprocess, time, zipfile, shutil, json
T0 = time.time()
def log(*a):
    s = f"[{(time.time()-T0)/60:5.1f} min] " + " ".join(str(x) for x in a)
    print(s, flush=True); open(os.path.join(OUT, "training.log"), "a").write(s + "\n")
KAGGLE = os.path.isdir("/kaggle/working")
OUT = "/kaggle/working" if KAGGLE else ("/content" if os.path.isdir("/content") else os.getcwd())
WORK = "/tmp/r3" if KAGGLE else "/content/r3"; os.makedirs(WORK, exist_ok=True)
def find(name):
    for root in ("/kaggle/input", "/content", os.getcwd(), os.path.expanduser("~")):
        for p in glob.glob(os.path.join(root, "**", name), recursive=True):
            return p
    return None
pack, ad = find("train_pack_round3.zip"), find("adapter_round2.zip")
log("GPU:", subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader", shell=True, capture_output=True, text=True).stdout.strip())
log("pack:", pack, "| adapter:", ad)
if not pack or not ad: sys.exit("STOP: upload train_pack_round3.zip and adapter_round2.zip (Kaggle: as a dataset; Colab: drag into Files). Names must match.")
if os.path.getsize(ad) != 124215054: log("WARNING: adapter_round2.zip size", os.path.getsize(ad), "expected 124215054 (upload may be incomplete)")
subprocess.run(["unzip", "-oq", pack, "-d", WORK], check=True)
subprocess.run(["unzip", "-oq", ad, "-d", WORK + "/adapter_round2"], check=True)
cfg = glob.glob(WORK + "/adapter_round2/**/adapter_config.json", recursive=True)
if not cfg: sys.exit("STOP: adapter_config.json not found after unzip")
ADIR = os.path.dirname(cfg[0]); log("adapter folder:", ADIR)
log("installing (5 to 8 min)")
for c in ("pip install -q --upgrade unsloth unsloth_zoo 2>&1 | tail -2", "pip install -q -U 'transformers>=5.0.0' 2>&1 | tail -2"):
    subprocess.run(c, shell=True)
env = dict(os.environ, PYTORCH_ALLOC_CONF="expandable_segments:True", CUDA_VISIBLE_DEVICES="0", TOKENIZERS_PARALLELISM="false")
log("preflight (tokenizer only)")
r = subprocess.run([sys.executable, WORK + "/train/preflight.py", WORK + "/sft/round3"], capture_output=True, text=True, env=env)
tail = r.stdout[-700:]; log(tail)
if "OK to train" not in r.stdout: sys.exit("STOP: preflight did not say OK to train. Send training.log to Claude.")
log("TRAINING starts: 2 epochs, lr 1e-4, accum 8, max-len 4096, continuing from round 2")
cmd = [sys.executable, WORK + "/train/train_sft.py", "--data", WORK + "/sft/round3", "--out", WORK + "/out", "--epochs", "2", "--lr", "1e-4", "--accum", "8",
       "--max-len", "4096", "--no-gguf", "--init-adapter", ADIR, "--save-steps", "60"]
p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
last = 0
for line in p.stdout:
    if any(k in line for k in ("loss", "examples", "trainable", "continuing", "adapter", "Error", "error", "Traceback", "OutOfMemory")):
        log(line.strip()[:220])
    if time.time() - last > 600:   # keep a copy of the newest checkpoint in the output folder every 10 min (survives a crash)
        last = time.time()
        for ck in sorted(glob.glob(WORK + "/out/ckpt/checkpoint-*"), key=os.path.getmtime)[-1:]:
            shutil.make_archive(OUT + "/checkpoint_latest", "zip", ck)
p.wait(); log("train exit code", p.returncode)
if p.returncode != 0 or not os.path.isdir(WORK + "/out/adapter"):
    sys.exit("STOP: training failed. Send training.log (last 40 lines) to Claude.")
shutil.make_archive(OUT + "/adapter_round3", "zip", WORK + "/out/adapter")
log("DONE. adapter_round3.zip:", os.path.getsize(OUT + "/adapter_round3.zip"), "bytes in", OUT)
try:
    from google.colab import files; files.download(OUT + "/adapter_round3.zip")
except Exception as e: log("(download by hand from the Files panel)", type(e).__name__)
