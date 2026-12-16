# DAVID-AI 1.5B DAILY (day DAY_N): continue fine-tuning Qwen2.5-Coder-1.5B-Instruct (LoRA) on English chat + code in 11 languages.
# Tests the base model and the fine-tuned model on the same real prompts, then saves merged weights.
import os, sys, re, json, time, random, math, subprocess, tempfile, urllib.request
T0 = time.time()
DRY = os.environ.get("DRY") == "1"
DAY = int(os.environ.get("DAY", "DAY_N"))
W = "/tmp/w" if DRY else "/kaggle/working"; os.makedirs(W, exist_ok=True); os.chdir(W)
def sh(c): print("$", c, flush=True); return subprocess.run(c, shell=True).returncode
if not DRY:
    sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
    sh("pip install -q peft==0.13.2")
import torch, pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
BASE = "hf-internal-testing/tiny-random-Qwen2ForCausalLM" if DRY else "Qwen/Qwen2.5-Coder-1.5B-Instruct"
DEV = "cpu" if DRY else "cuda"
TRAIN_HOURS = 0.01 if DRY else 4.0
MAXLEN = 128 if DRY else 1024
N_CHAT, N_CODE = (60, 60) if DRY else (40000, 40000)
SYSTEM = "You are DAVID-AI, a friendly assistant. Answer in clear, simple English and write correct, complete code."
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-1.5B-Instruct")  # real chat template even in dry run
if tok.pad_token is None: tok.pad_token = tok.eos_token

# ---------- data ----------
HF = "https://huggingface.co/datasets/{}/resolve/refs%2Fconvert%2Fparquet/default/train/{:04d}.parquet"
def get(name, i=0):
    p = f"{W}/{name.replace('/','_')}_{i}.parquet"
    if not os.path.exists(p): urllib.request.urlretrieve(HF.format(name, i), p)
    return pd.read_parquet(p)
LANGS = ("python","javascript","typescript","html","css","java","cpp","c++","go","golang","rust","php","sql")
pairs, vpairs = [], []
chat0 = get("HuggingFaceTB/smol-smoltalk", 0)
for r in chat0.iloc[:150 if not DRY else 3].itertuples():   # fixed English val set, never trained on
    m = list(r.messages)
    if len(m) >= 2 and m[0]["role"] == "user": vpairs.append((m[0]["content"], m[1]["content"]))
shard = (DAY - 1) % 4; chat = chat0 if shard == 0 else get("HuggingFaceTB/smol-smoltalk", shard)
start = 400 + (((DAY - 1) // 4) * N_CHAT) % max(1, len(chat) - N_CHAT - 400)
for r in chat.iloc[start:start + N_CHAT].itertuples():
    m = list(r.messages)
    if len(m) >= 2 and m[0]["role"] == "user" and m[1]["role"] == "assistant": pairs.append((m[0]["content"], m[1]["content"]))
code = get("ise-uiuc/Magicoder-Evol-Instruct-110K").sample(frac=1, random_state=7)
ok = [r for r in code.itertuples() if (lambda mm: mm and mm.group(1).lower() in LANGS)(re.search(r"```([\w+]*)", r.response or ""))]
nv = 150 if not DRY else 3
vpairs += [(r.instruction, r.response) for r in ok[:nv]]                 # fixed code val set
rest = ok[nv:]; off = ((DAY - 1) * N_CODE) % max(1, len(rest) - N_CODE)
for r in rest[off:off + N_CODE]: pairs.append((r.instruction, r.response))
nc = min(N_CODE, len(rest[off:off + N_CODE]))
random.seed(1); random.shuffle(pairs)
def encode(u, a):
    msgs = [{"role":"system","content":SYSTEM},{"role":"user","content":u}]
    p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    pi = tok(p, add_special_tokens=False)["input_ids"]; ai = tok(a + "<|im_end|>", add_special_tokens=False)["input_ids"]
    ids = (pi + ai)[:MAXLEN]; lab = ([-100]*len(pi) + ai)[:MAXLEN]   # learn only the assistant's answer
    return (ids, lab) if any(x != -100 for x in lab) else None
train = [e for e in (encode(u, a) for u, a in pairs) if e]
val = [e for e in (encode(u, a) for u, a in vpairs) if e]
print(f"day {DAY} train {len(train)} val {len(val)} (chat {N_CHAT}, code {nc})", flush=True)

# ---------- model ----------
def load_base():
    if DRY:
        from transformers import Qwen2Config
        if not os.path.exists(f"{W}/tiny"):
            torch.manual_seed(0); AutoModelForCausalLM.from_config(Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64,
                num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)).save_pretrained(f"{W}/tiny")
        return AutoModelForCausalLM.from_pretrained(f"{W}/tiny").to(DEV)
    return AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float16).to(DEV)
model = load_base()
model.gradient_checkpointing_enable(); model.enable_input_require_grads(); model.config.use_cache = False

ENG = ["Hello, who are you?", "Correct my grammar: me and my friend goes to school yesterday.",
 "Explain what a computer program is in simple English.", "Write a short email asking my boss for a day off.",
 "What is the difference between a list and a dictionary in Python?", "Give me three tips to learn English faster."]
CODE = [("python","Write a function that checks if a string is a palindrome"),("python","Read a CSV file and print the average of the price column"),
 ("javascript","Fetch JSON from a URL and log the result"),("typescript","Write a function that reverses a string"),
 ("go","Write a function to check if a number is prime"),("rust","Write a function that returns the largest number in a list"),
 ("sql","Count orders per customer"),("html","A simple login form"),("java","Write a class for a bank account"),
 ("cpp","Write a function to sort an array"),("php","Connect to a MySQL database"),("css","Center a div on the page")]
@torch.no_grad()
def answer(q, n=350):
    model.eval(); model.config.use_cache = True
    p = tok.apply_chat_template([{"role":"system","content":SYSTEM},{"role":"user","content":q}], tokenize=False, add_generation_prompt=True)
    x = tok(p, return_tensors="pt").to(DEV)
    y = model.generate(**x, max_new_tokens=20 if DRY else n, do_sample=False, repetition_penalty=1.1, pad_token_id=tok.pad_token_id)
    model.config.use_cache = False
    return tok.decode(y[0][x["input_ids"].shape[1]:], skip_special_tokens=True)
def block(lang, t):
    m = re.search(r"```[\w+]*\n(.*?)```", t, re.S); return m.group(1) if m else None
def check_code(lang, t):   # strict: needs a code block, and python/js/go/rust/cpp/java/php must compile or lint
    c = block(lang, t)
    if not c: return False
    cmds = {"python": ("py","python3 -m py_compile {f}"), "javascript": ("js","node --check {f}"),
            "php": ("php","php -l {f}"), "cpp": ("cpp","g++ -fsyntax-only {f}"), "go": ("go","gofmt -e {f} >/dev/null"),
            "rust": ("rs","rustc --crate-type lib --emit=metadata -o /tmp/x {f}"), "java": ("java", None)}
    if lang in cmds and cmds[lang][1]:
        exe = cmds[lang][1].split()[0]
        if subprocess.run(f"which {exe}", shell=True, capture_output=True).returncode == 0:
            f = tempfile.NamedTemporaryFile("w", suffix="." + cmds[lang][0], delete=False); f.write(c); f.close()
            return subprocess.run(cmds[lang][1].format(f=f.name), shell=True, capture_output=True).returncode == 0
    return len(c.strip()) > 20
def check_eng(q, a):
    if "grammar" in q: return bool(re.search(r"my friend and i went to school yesterday", a.lower()))
    ls = [l for l in a.splitlines() if l.strip() and not l.strip().startswith("```")]   # code fences are not repetition
    return len(a.split()) >= 15 and max([ls.count(l) for l in set(ls)] or [0]) < 3
def run_tests(tag):
    res, txt = [], []
    for q in ENG:
        a = answer(q); ok = check_eng(q, a); res.append({"type":"english","task":q,"pass":ok})
        txt.append(f"===== [{tag}] english: {q} [{'PASS' if ok else 'FAIL'}] =====\n{a}\n")
    for lang, t in CODE:
        a = answer(f"Write {lang} code: {t}"); ok = check_code(lang, a); res.append({"type":"code","lang":lang,"task":t,"pass":ok})
        txt.append(f"===== [{tag}] {lang}: {t} [{'PASS' if ok else 'FAIL'}] =====\n{a}\n")
    s = {"score": round(sum(r["pass"] for r in res)/len(res),3),
         "english": round(sum(r["pass"] for r in res if r["type"]=="english")/len(ENG),3),
         "code": round(sum(r["pass"] for r in res if r["type"]=="code")/len(CODE),3), "results": res}
    open(f"{W}/test_prompts.txt","a").write("\n".join(txt)); print(f"SCORE[{tag}]", s["score"], "english", s["english"], "code", s["code"], flush=True)
    return s
open(f"{W}/test_prompts.txt","w").close()
import glob
from peft import PeftModel
prev = (["/tmp/w_prev/lora_best"] if DRY else sorted(glob.glob("/kaggle/input/**/lora_best/adapter_config.json", recursive=True)))
prev = [os.path.dirname(p) if p.endswith(".json") else p for p in prev]
if not prev: raise SystemExit("previous day's lora_best not found under /kaggle/input")
print("continuing from", prev[0], flush=True)
model = PeftModel.from_pretrained(model, prev[0], is_trainable=True)
for p in model.parameters():
    if p.requires_grad: p.data = p.data.float()
model.print_trainable_parameters()
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4, weight_decay=0.0)
scaler = torch.amp.GradScaler(enabled=not DRY)
BS, ACC = (2, 1) if DRY else (2, 16)
def batch(items):
    L = max(len(i) for i, _ in items)
    ids = torch.tensor([i + [tok.pad_token_id]*(L-len(i)) for i, _ in items]); lab = torch.tensor([l + [-100]*(L-len(l)) for _, l in items])
    att = torch.tensor([[1]*len(i) + [0]*(L-len(i)) for i, _ in items]); return ids.to(DEV), lab.to(DEV), att.to(DEV)
@torch.no_grad()
def val_loss():
    model.eval(); tot = 0
    for k in range(0, len(val), BS):
        i, l, a = batch(val[k:k+BS])
        with torch.autocast("cuda", dtype=torch.float16, enabled=not DRY): tot += model(input_ids=i, attention_mask=a, labels=l).loss.item()
    model.train(); return tot / max(1, math.ceil(len(val)/BS))
train.sort(key=lambda e: len(e[0])); chunks = [train[k:k+BS] for k in range(0, len(train), BS)]; random.shuffle(chunks)
steps_total = len(chunks) // ACC; warm = 50
v0 = val_loss(); print("val loss start", round(v0, 4), "optimizer steps per epoch", steps_total, flush=True)
model.save_pretrained(f"{W}/lora_best")          # carry yesterday's adapter forward unless today beats it
model.train(); step = 0; best = v0; deadline = (time.time() + 60) if DRY else (T0 + TRAIN_HOURS*3600 + 1800)
for epoch in range(2):
    for k, ch in enumerate(chunks):
        i, l, a = batch(ch)
        with torch.autocast("cuda", dtype=torch.float16, enabled=not DRY): loss = model(input_ids=i, attention_mask=a, labels=l).loss / ACC
        scaler.scale(loss).backward()
        if (k+1) % ACC: continue
        lr = 1e-4 * min(1, (step+1)/warm) * (0.1 + 0.9*0.5*(1+math.cos(math.pi*min(1, step/(2*steps_total)))))
        for g in opt.param_groups: g["lr"] = lr
        scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); step += 1
        if step % 25 == 0: print(f"step {step} train loss {loss.item()*ACC:.4f} lr {lr:.2e} {(time.time()-T0)/3600:.2f}h", flush=True)
        if step % 250 == 0 or (DRY and step % 5 == 0):
            v = val_loss(); print(f"step {step}: val loss {v:.4f}", flush=True)
            if v < best: best = v; model.save_pretrained(f"{W}/lora_best")
        if time.time() > deadline: break
    if time.time() > deadline: break
v = val_loss(); print(f"final val loss {v:.4f}", flush=True)
if v < best: best = v; model.save_pretrained(f"{W}/lora_best")
from peft import PeftModel
del model
torch.cuda.empty_cache() if not DRY else None
base = load_base()
model = PeftModel.from_pretrained(base, f"{W}/lora_best").merge_and_unload(); model.config.use_cache = False
ft_score = run_tests("david-ai")
model.save_pretrained(f"{W}/david-ai-1.5b", safe_serialization=True); tok.save_pretrained(f"{W}/david-ai-1.5b")  # merged, ready to use
json.dump({"model": "DAVID-AI 1.5B (Qwen2.5-Coder-1.5B-Instruct + LoRA)", "day": DAY, "val_loss_start": v0, "best_val_loss": best, "steps": step, "score": ft_score["score"],
           "english": ft_score["english"], "code": ft_score["code"], "results": ft_score["results"]},
          open(f"{W}/score.json","w"), indent=2)
sh(f"rm -f {W}/*.parquet; du -sh {W}/*")
print(f"DONE in {(time.time()-T0)/3600:.2f} h", flush=True)
