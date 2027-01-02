# DAVID-AI BUILDER BRAIN (session DAY_N): a second brain, trained beside the main one, that learns to BUILD complete apps and websites.
# Base: Yi-Coder-9B-Chat in 4-bit NF4 (same base as the main brain, so the two adapters can be merged into one brain later).
# Lessons: daily/builder/builder_lessons.jsonl in seundeeun-collab/david-ai-models. Every lesson comes from a real project that
# was built AND PASSED ITS TESTS before it was used (FastAPI, Flask, Express, Express+TypeScript, React+Vite, Go, SQL; 8 app types).
# Each project is taught 5 ways: TEAM PLAN (Product Manager -> Architect -> Engineer -> QA -> deploy), every file with the reason
# it is built that way, the whole project at once when it fits, a step-by-step "how I built it", and frontend <-> backend wiring.
# EXAM (real, nothing simulated): the brain builds a NEW app it never saw (a club members app) file by file in each stack; the files
# it writes are saved to disk next to the reference tests, and the real test command is run. Score = projects whose tests pass.
# Keep-best: the adapter is carried from session to session; if the exam drops clearly below the best, the best adapter is kept.
import os, sys, re, json, time, random, math, subprocess, glob, gc, shutil, urllib.request
os.environ.setdefault("HF_HOME", "/tmp/hf")
T0 = time.time()
DRY = os.environ.get("DRY") == "1"
DAY = int(os.environ.get("DAY", "DAY_N"))
W = "/tmp/bw" if DRY else "/kaggle/working"; os.makedirs(W, exist_ok=True); os.chdir(W)
IN = "/tmp/bw_prev" if DRY else "/kaggle/input"
RAW = "https://raw.githubusercontent.com/seundeeun-collab/david-ai-models/main/daily/builder/"
def sh(c): print("$", c, flush=True); return subprocess.run(c, shell=True).returncode
if not DRY:
    sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
    sh("pip install -q peft==0.13.2 \"bitsandbytes>=0.43.3\" sentencepiece fastapi==0.115.6 httpx flask pytest")
    sh("(apt-get -qq update && apt-get -qq install -y sqlite3 nodejs npm) >/dev/null 2>&1 || echo apt-failed")
    sh("mkdir -p /tmp/nm && cd /tmp/nm && npm init -y >/dev/null && npm i -s express@4 helmet@8 >/dev/null 2>&1 || echo npm-failed")
LIB = f"{W}/builder_lib"; os.makedirs(LIB, exist_ok=True)
for name in ("common.py", "st_python.py", "st_node.py", "st_more.py", "builder_lessons.jsonl"):
    if not os.path.exists(f"{LIB}/{name}"):
        src = os.environ.get("BUILDER_SRC")
        if src: shutil.copy(f"{src}/{name}", f"{LIB}/{name}")
        else: urllib.request.urlretrieve(RAW + name, f"{LIB}/{name}")
sys.path.insert(0, LIB)
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model, PeftModel
from common import E
import st_python, st_node, st_more
BASE = "01-ai/Yi-Coder-9B-Chat"
DEV = "cpu" if DRY else "cuda"
TRAIN_HOURS = 0.01 if DRY else 6.0
MAXLEN = 256 if DRY else 2048
LORA_R = 8 if DRY else 32
LR = 1e-4
SYSTEM = ("You are DAVID-AI Builder, built and trained by Seun. You build complete, production-grade apps and websites. "
          "Always plan first as a team (Product Manager, Architect, Engineer, QA), write every file in full under a ### path heading "
          "with one code block, explain why each file is built that way, test it, and say how to deploy it.")
tok = AutoTokenizer.from_pretrained("hf-internal-testing/llama-tokenizer" if DRY else BASE, trust_remote_code=False)
if tok.pad_token is None: tok.pad_token = tok.eos_token
if DRY and not tok.chat_template:
    tok.chat_template = "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
END = "<|im_end|>" if "<|im_end|>" in tok.get_vocab() else tok.eos_token
def prompt(u): return tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": u}], tokenize=False, add_generation_prompt=True)
def encode(u, a):
    pi = tok(prompt(u), add_special_tokens=False)["input_ids"]; ai = tok(a + END, add_special_tokens=False)["input_ids"]
    if len(pi) + len(ai) > MAXLEN: return None   # never teach a cut-off file
    return (pi + ai, [-100] * len(pi) + ai)
lessons = [json.loads(x) for x in open(f"{LIB}/builder_lessons.jsonl")]
random.seed(DAY); random.shuffle(lessons)
nv = max(8, len(lessons) // 20)
val = [x for x in (encode(l["u"], l["a"]) for l in lessons[:nv]) if x]
train = [x for x in (encode(l["u"], l["a"]) for l in lessons[nv:]) if x]
if DRY: train, val = train[:40], val[:8]
print(f"builder session {DAY}: lessons {len(lessons)} -> train {len(train)} val {len(val)} (longer than {MAXLEN} tokens skipped)", flush=True)

def load_base():
    if DRY:
        from transformers import LlamaConfig
        if not os.path.exists(f"{W}/tiny"):
            torch.manual_seed(0); AutoModelForCausalLM.from_config(LlamaConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64,
                num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)).save_pretrained(f"{W}/tiny")
        return AutoModelForCausalLM.from_pretrained(f"{W}/tiny").to(DEV)
    from transformers import BitsAndBytesConfig
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
    return AutoModelForCausalLM.from_pretrained(BASE, quantization_config=q, torch_dtype=torch.float16, device_map={"": 0}, low_cpu_mem_usage=True)
prev_score = {}
_s = sorted(glob.glob(f"{IN}/**/builder_score.json", recursive=True))
if _s: prev_score = json.load(open(_s[0]))
LINEAGE_BEST = prev_score.get("lineage_best")
_m = sorted(glob.glob(f"{IN}/**/david-ai-builder-lora/adapter_config.json", recursive=True))
START = os.path.dirname(_m[0]) if _m else None
print("starting from", START or "a fresh builder LoRA on Yi-Coder-9B-Chat", flush=True)
model = load_base()
if not DRY:
    from peft import prepare_model_for_kbit_training
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
model.gradient_checkpointing_enable(); model.enable_input_require_grads(); model.config.use_cache = False
if START: model = PeftModel.from_pretrained(model, START, is_trainable=True)
else: model = get_peft_model(model, LoraConfig(r=LORA_R, lora_alpha=2 * LORA_R, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
model.print_trainable_parameters()
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.0)
scaler = torch.amp.GradScaler(enabled=not DRY)
BS, ACC = (2, 1) if DRY else (1, 16)
def batch(items):
    L = max(len(i) for i, _ in items)
    ids = torch.tensor([i + [tok.pad_token_id] * (L - len(i)) for i, _ in items]); lab = torch.tensor([l + [-100] * (L - len(l)) for _, l in items])
    att = torch.tensor([[1] * len(i) + [0] * (L - len(i)) for i, _ in items]); return ids.to(DEV), lab.to(DEV), att.to(DEV)
@torch.no_grad()
def val_loss():
    model.eval(); tot = 0
    for k in range(0, len(val), BS):
        i, l, a = batch(val[k:k + BS])
        with torch.autocast("cuda", dtype=torch.float16, enabled=not DRY): tot += model(input_ids=i, attention_mask=a, labels=l).loss.item()
    model.train(); return tot / max(1, math.ceil(len(val) / BS))
chunks = [train[k:k + BS] for k in range(0, len(train), BS)]
steps_total = max(1, len(chunks) // ACC)
v0 = val_loss(); print("val loss start", round(v0, 4), "optimizer steps per epoch", steps_total, flush=True)
model.save_pretrained(f"{W}/lora_best")
model.train(); step = 0; best = v0; deadline = (time.time() + 60) if DRY else (T0 + TRAIN_HOURS * 3600)
for epoch in range(3):
    random.shuffle(chunks)
    for k, ch in enumerate(chunks):
        i, l, a = batch(ch)
        try:
            with torch.autocast("cuda", dtype=torch.float16, enabled=not DRY): loss = model(input_ids=i, attention_mask=a, labels=l).loss / ACC
            scaler.scale(loss).backward()
        except torch.cuda.OutOfMemoryError:
            print("OOM on a long lesson, skipped", flush=True); opt.zero_grad(set_to_none=True); torch.cuda.empty_cache(); continue
        if (k + 1) % ACC: continue
        lr = LR * min(1, (step + 1) / 20) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, step / (3 * steps_total)))))
        for g in opt.param_groups: g["lr"] = lr
        scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); step += 1
        if step % 10 == 0: print(f"step {step} epoch {epoch} train loss {loss.item() * ACC:.4f} {(time.time() - T0) / 3600:.2f}h", flush=True)
        if step % 60 == 0 or (DRY and step % 5 == 0):
            v = val_loss(); print(f"step {step}: val loss {v:.4f}", flush=True)
            if v < best: best = v; model.save_pretrained(f"{W}/lora_best")
        if time.time() > deadline: break
    if time.time() > deadline: break
v = val_loss(); print(f"final val loss {v:.4f}", flush=True)
if v < best: best = v; model.save_pretrained(f"{W}/lora_best")
del model, opt; gc.collect()
if not DRY: torch.cuda.empty_cache()
model = PeftModel.from_pretrained(load_base(), f"{W}/lora_best"); model.eval(); model.config.use_cache = True

# ---------- EXAM: build a brand-new app it never saw, then run the real tests ----------
@torch.no_grad()
def gen(u, n=1400):
    ids = tok(prompt(u), return_tensors="pt", add_special_tokens=False).to(DEV)
    out = model.generate(**ids, max_new_tokens=(40 if DRY else n), do_sample=False, repetition_penalty=1.05, pad_token_id=tok.pad_token_id)
    return tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
def code_of(ans):
    m = re.search(r"```[\w+-]*\n(.*?)```", ans, re.S)
    return m.group(1) if m else None
MEMBER = E(("member", "members", [("name", "str", True), ("email", "str", True), ("age", "int", True), ("active", "bool", True)], "a club members app"))
have_node = subprocess.run("which node", shell=True).returncode == 0 and os.path.exists("/tmp/nm/node_modules/express")
have_sqlite = subprocess.run("which sqlite3", shell=True).returncode == 0
EXAM = [("fastapi", st_python.fastapi, "python -m pytest -q"), ("flask", st_python.flask, "python -m pytest -q")]
if have_node: EXAM.append(("express", st_node.express, "ln -sf /tmp/nm/node_modules node_modules && node --test"))
if have_sqlite: EXAM.append(("sql", st_more.sql, "sh test.sh"))
TESTS = ("tests/", "test/", "test.sh", "requirements.txt", "package.json", "pytest.ini", "go.mod", "tsconfig.json")
results = []; lines = []
for key, g, cmd in EXAM:
    pr = g(MEMBER); files = dict(pr["files"]); tree = "\n".join(sorted(files)); written = 0; valid = 0
    for fp in pr["order"]:
        if fp.startswith(TESTS) or fp in ("Dockerfile", ".github/workflows/ci.yml") or fp.endswith("package.json"): continue
        u = f"Project: {MEMBER.purpose} ({pr['stack']}).\nFiles:\n{tree}\n\nWrite `{fp}` in full and explain why it is built this way."
        ans = gen(u); code = code_of(ans); written += 1
        lines.append(f"===== [builder] EXAM {key} {fp} =====\n{ans}\n")
        if code: valid += 1; files[fp] = code
        else: files[fp] = "# the model wrote no code block\n"
    d = f"/tmp/exam_{key}"; shutil.rmtree(d, ignore_errors=True)
    for fp, c in files.items():
        os.makedirs(os.path.dirname(os.path.join(d, fp)) or d, exist_ok=True); open(os.path.join(d, fp), "w").write(c)
    r = subprocess.run(cmd, shell=True, cwd=d, capture_output=True, text=True, timeout=300)
    ok = r.returncode == 0
    results.append({"stack": key, "pass": ok, "files_written": written, "files_with_code": valid, "test_output": (r.stdout + r.stderr)[-600:]})
    print(f"exam {key}: {'PASS' if ok else 'FAIL'} ({valid}/{written} files had code)", flush=True)
# plan answer (checked for the team plan parts)
pa = gen("Build a production-ready a club members app using Python · FastAPI · SQLite · pytest.", 700)
lines.append(f"===== [builder] PLAN =====\n{pa}\n")
plan_ok = all(w in pa.lower() for w in ("product manager", "architect", "engineer", "qa"))
passed = sum(r["pass"] for r in results)
score = round((passed + 0.5 * plan_ok) / (len(results) + 0.5), 3)
open(f"{W}/builder_exam.txt", "w").write("\n".join(lines))
rolled_back = bool(START) and LINEAGE_BEST is not None and score < LINEAGE_BEST - 0.15
shutil.copytree(START if rolled_back else f"{W}/lora_best", f"{W}/david-ai-builder-lora"); tok.save_pretrained(f"{W}/david-ai-builder-lora")
lineage = max(score, LINEAGE_BEST or 0)
json.dump({"brain": "builder", "model": "DAVID-AI Builder 9B (Yi-Coder-9B-Chat, 4-bit QLoRA r32, adapter carried)", "session": DAY, "start": START,
           "lessons": len(lessons), "train": len(train), "val_loss_start": v0, "best_val_loss": best, "steps": step,
           "exam_passed": f"{passed}/{len(results)}", "plan_ok": plan_ok, "score": score, "lineage_best": lineage, "rolled_back": rolled_back, "exam": results},
          open(f"{W}/builder_score.json", "w"), indent=2)
sh(f"rm -rf {W}/lora_best {W}/tiny; du -sh {W}/*")
print(f"builder score {score} (exam {passed}/{len(results)}, plan {plan_ok}) DONE in {(time.time() - T0) / 3600:.2f} h", flush=True)
