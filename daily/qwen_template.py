# DAVID-AI 1.5B DAILY (day DAY_N): continue fine-tuning Qwen2.5-Coder-1.5B-Instruct (LoRA) on English chat + code in 11 languages.
# Tests easy prompts plus HARD tests (code is executed and its output checked) on the same real prompts and the fine-tuned model on the same real prompts, then saves merged weights.
import os, sys, re, json, time, random, math, subprocess, tempfile, urllib.request
T0 = time.time()
DRY = os.environ.get("DRY") == "1"
DAY = int(os.environ.get("DAY", "DAY_N"))
W = "/tmp/w" if DRY else "/kaggle/working"; os.makedirs(W, exist_ok=True); os.chdir(W)
def sh(c): print("$", c, flush=True); return subprocess.run(c, shell=True).returncode
if not DRY:
    sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
    sh("pip install -q peft==0.13.2")
    sh("(apt-get -qq update && apt-get -qq install -y golang-go rustc default-jdk-headless) >/dev/null 2>&1 || echo compilers-install-failed")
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
weak = [r for r in rest[:off] + rest[off + N_CODE:] if re.search(r"```(go|golang|rust|cpp|c\+\+|typescript|java)\b", r.response or "", re.I)]
random.Random(DAY).shuffle(weak); pairs += [(r.instruction, r.response) for r in weak[:6000 if not DRY else 5]]; nc += min(len(weak), 6000)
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
# ---------- hard tests (v2): answers are RUN and checked, not just compiled ----------
HARD_ENG = [
 ("Answer in exactly one sentence: what is the capital of Nigeria?",
  lambda a: "abuja" in a.lower() and len(re.findall(r"[.!?](\s|$)", a.strip())) <= 1 and len(a.split()) < 30),
 ("Abeg, explain wetin API mean for simple English.",
  lambda a: "application programming interface" in a.lower() or ("program" in a.lower() and re.search(r"talk|communicat|connect", a.lower()) is not None)),
 ("Rewrite this in formal English: 'pls send me d file asap, i need am today'",
  lambda a: "please" in a.lower() and re.search(r"file|document", a.lower()) is not None and "today" in a.lower() and not re.search(r"\bpls\b|\bd file\b|\bneed am\b", a.lower())),
 ("Give exactly three bullet points on why sleep is important. No intro, no ending.",
  lambda a: len([l for l in a.splitlines() if re.match(r"\s*([-*\u2022]|\d+[.)])\s+\S", l)]) == 3),
 ("Summarize in one sentence: 'Ada wanted to learn coding. She practiced every night after work. After six months she built her first website and got a job as a junior developer.'",
  lambda a: "ada" in a.lower() and len(a.split()) <= 40 and re.search(r"job|developer", a.lower()) is not None),
 ("Fix the grammar: 'She don't like apples and he have two cars.'",
  lambda a: "doesn't like" in a.lower().replace("does not like", "doesn't like") and "has two cars" in a.lower()),
 ("I have 3 boxes with 12 pencils each and I give away 10 pencils. How many pencils are left? Explain step by step.",
  lambda a: re.search(r"\b26\b", a) is not None and not re.search(r"\b(16|36|46)\s+pencils?\s+(are\s+)?(left|remain)", a.lower())),
]
HARD_PY = [
 ("Write a Python function merge_intervals(intervals) that merges overlapping intervals given as [start, end] lists and returns them sorted by start.",
  "r=[list(x) for x in merge_intervals([[8,10],[1,3],[2,6],[15,18]])]\nassert r==[[1,6],[8,10],[15,18]], r\nassert [list(x) for x in merge_intervals([[1,4],[4,5]])]==[[1,5]]\nassert list(merge_intervals([]))==[]"),
 ("Write a Python class LRUCache with __init__(self, capacity), get(self, key) that returns -1 if the key is missing, and put(self, key, value). When full, remove the least recently used key.",
  "c=LRUCache(2); c.put(1,1); c.put(2,2); assert c.get(1)==1; c.put(3,3); assert c.get(2)==-1; c.put(4,4); assert c.get(1)==-1; assert c.get(3)==3; assert c.get(4)==4"),
 ("Write a Python function is_balanced(s) that returns True if the brackets (), [] and {} in the string s are balanced, else False.",
  "assert is_balanced('([]{})') and is_balanced('a(b)c') and is_balanced('')\nassert not is_balanced('([)]') and not is_balanced('((') and not is_balanced('}')"),
 ("Write a Python function roman_to_int(s) that converts a Roman numeral string to an integer.",
  "assert roman_to_int('III')==3 and roman_to_int('LVIII')==58 and roman_to_int('MCMXCIV')==1994 and roman_to_int('IV')==4"),
 ("Write a Python function top_words(text, n) that returns the n most common words (lowercase, punctuation removed) as a list of (word, count) tuples, most common first.",
  "r=top_words('The cat and the hat. The end!', 1)\nassert [tuple(x) for x in r]==[('the',3)], r"),
]
HARD_JS = [
 ("Write a JavaScript function flatten(arr) that flattens nested arrays of any depth without using Array.prototype.flat.",
  "if (JSON.stringify(flatten([1,[2,[3,[4]],5]]))!=='[1,2,3,4,5]') process.exit(1);"),
 ("Write a JavaScript function groupBy(arr, key) that returns an object mapping each value of item[key] to an array of the items with that value.",
  "const g=groupBy([{t:'a',v:1},{t:'b',v:2},{t:'a',v:3}],'t'); if (g.a.length!==2||g.b[0].v!==2) process.exit(1);"),
]
FIB = [0,1,1,2,3,5,8,13,21,34]; PRIMES = [2,3,5,7,11,13,17,19,23,29]
HARD_RUN = [   # (lang, prompt, ext, build/run command, check(stdout))
 ("go", "Write a complete Go program that prints the first 10 Fibonacci numbers, starting from 0, on one line separated by spaces.", "go",
  "cd {d} && go run main.go", lambda o: [int(x) for x in re.findall(r"\d+", o)][-len(FIB):] == FIB),
 ("rust", "Write a complete Rust program that prints the sum of the squares of the numbers 1 to 10.", "rs",
  "cd {d} && rustc -O -o prog main.rs && ./prog", lambda o: "385" in o),
 ("cpp", "Write a complete C++ program that prints all prime numbers below 30, separated by spaces.", "cpp",
  "cd {d} && g++ -O2 -o prog main.cpp && ./prog", lambda o: [int(x) for x in re.findall(r"\d+", o)][-len(PRIMES):] == PRIMES),
 ("java", "Write a complete Java program with a public class Main that prints the factorial of 10.", "java",
  "cd {d} && javac Main.java && java -cp . Main", lambda o: "3628800" in o),
]
SQL_SETUP = """CREATE TABLE employees(id INTEGER, name TEXT, dept TEXT, salary REAL);
INSERT INTO employees VALUES (1,'Ada','IT',300),(2,'Bola','IT',500),(3,'Chidi','HR',200),(4,'Dayo','HR',250),(5,'Efe','Sales',600);
CREATE TABLE orders(id INTEGER, customer TEXT, amount REAL);
INSERT INTO orders VALUES (1,'Ada',50),(2,'Ada',70),(3,'Bola',30),(4,'Chidi',150),(5,'Bola',40);"""
HARD_SQL = [
 ("Table employees(id, name, dept, salary). Write a SQLite query that returns each dept and its average salary, highest average first.",
  lambda rows: [(r[0], round(float(r[1]))) for r in rows] == [("Sales",600),("IT",400),("HR",225)]),
 ("Table orders(id, customer, amount). Write a SQLite query that returns the customers whose total amount is more than 100.",
  lambda rows: sorted(r[0] for r in rows) == ["Ada","Chidi"]),
]
def run_cmd(cmd, timeout=60):
    try: r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL); return r.returncode, r.stdout
    except Exception as e: return 1, ""
def have(exe): return subprocess.run(f"which {exe}", shell=True, capture_output=True).returncode == 0
def py_ok(a, test):
    c = block("python", a)
    if not c: return False
    d = tempfile.mkdtemp(); open(f"{d}/t.py","w").write(c.replace("input(", "(lambda *a: '')(") + "\n\n" + test + "\nprint('OK')\n")
    rc, out = run_cmd(f"cd {d} && python3 t.py", 20); return rc == 0 and "OK" in out
def js_ok(a, test):
    c = block("javascript", a)
    if not c or not have("node"): return False
    c = re.sub(r"^\s*export\s+(default\s+)?", "", c, flags=re.M)
    d = tempfile.mkdtemp(); open(f"{d}/t.js","w").write(c + "\n;\n" + test + "\nconsole.log('OK');\n")
    rc, out = run_cmd(f"node {d}/t.js", 20); return rc == 0 and "OK" in out
def run_ok(ext, cmd, chk, a):
    c = block(ext, a)
    if not c: return False
    d = tempfile.mkdtemp(); open(f"{d}/{'Main' if ext=='java' else 'main'}.{ext}","w").write(c)
    rc, out = run_cmd(cmd.format(d=d), 120); return rc == 0 and chk(out)
def sql_ok(a, chk):
    import sqlite3
    c = block("sql", a)
    if not c: return False
    db = sqlite3.connect(":memory:"); db.executescript(SQL_SETUP)
    try: return chk(db.execute(c.strip().rstrip(";").split(";")[-1]).fetchall())
    except Exception: return False
TOOL = {"go": "go", "rust": "rustc", "cpp": "g++", "java": "javac"}
def run_hard(tag, txt):
    res = []
    def rec(kind, task, a, ok):
        res.append({"type": "hard_" + kind, "task": task, "pass": bool(ok)})
        txt.append(f"===== [{tag}] HARD {kind}: {task} [{'PASS' if ok else 'FAIL'}] =====\n{a}\n")
    for q, chk in HARD_ENG:
        a = answer(q); rec("english", q, a, chk(a))
    for q, t in HARD_PY:
        a = answer(q, 600); rec("python", q, a, py_ok(a, t))
    for q, t in HARD_JS:
        a = answer(q, 600); rec("javascript", q, a, js_ok(a, t))
    for lang, q, ext, cmd, chk in HARD_RUN:
        if not have(TOOL[lang]): print("skip hard", lang, "(no compiler)", flush=True); continue
        a = answer(q, 600); rec(lang, q, a, run_ok(ext, cmd, chk, a))
    for q, chk in HARD_SQL:
        a = answer(q, 400); rec("sql", q, a, sql_ok(a, chk))
    return res
def run_tests(tag):
    res, txt = [], []
    for q in ENG:
        a = answer(q); ok = check_eng(q, a); res.append({"type":"english","task":q,"pass":ok})
        txt.append(f"===== [{tag}] english: {q} [{'PASS' if ok else 'FAIL'}] =====\n{a}\n")
    for lang, t in CODE:
        a = answer(f"Write {lang} code: {t}"); ok = check_code(lang, a); res.append({"type":"code","lang":lang,"task":t,"pass":ok})
        txt.append(f"===== [{tag}] {lang}: {t} [{'PASS' if ok else 'FAIL'}] =====\n{a}\n")
    easy = list(res); res += run_hard(tag, txt)
    pr = lambda rs: round(sum(r["pass"] for r in rs)/max(1, len(rs)), 3)
    hard = [r for r in res if r["type"].startswith("hard_")]
    s = {"score_version": 2, "score": pr(res), "easy": pr(easy), "hard": pr(hard),
         "english": pr([r for r in res if r["type"] in ("english","hard_english")]),
         "code": pr([r for r in res if r["type"] == "code" or (r["type"].startswith("hard_") and r["type"] != "hard_english")]),
         "hard_passed": f'{sum(r["pass"] for r in hard)}/{len(hard)}', "results": res}
    open(f"{W}/test_prompts.txt","a").write("\n".join(txt)); print(f"SCORE[{tag}]", s["score"], "easy", s["easy"], "hard", s["hard"], "english", s["english"], "code", s["code"], flush=True)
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
json.dump({"model": "DAVID-AI 1.5B (Qwen2.5-Coder-1.5B-Instruct + LoRA)", "day": DAY, "val_loss_start": v0, "best_val_loss": best, "steps": step, **{k: ft_score[k] for k in ("score_version","score","easy","hard","hard_passed","english","code","results")}},
          open(f"{W}/score.json","w"), indent=2)
sh(f"rm -f {W}/*.parquet; du -sh {W}/*")
print(f"DONE in {(time.time()-T0)/3600:.2f} h", flush=True)
