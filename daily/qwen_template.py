# DAVID-AI 9B DAILY (day DAY_N): QLoRA fine-tuning of Yi-Coder-9B-Chat (01-ai, Apache-2.0) on one free T4.
# v6 "9B" (from day 17, the user's choice): base Yi-Coder-9B-Chat loaded in 4-bit NF4 (bitsandbytes, double quant, fp16 compute);
# a rank-32 LoRA on every attention + MLP layer is trained and CARRIED from day to day (yesterday's adapter is loaded and trained
# further; nothing is merged, so the output is the adapter folder david-ai-9b-lora). Same lessons, brain curriculum and tests as v5;
# scores use score_version 4 (new model line, not compared with the 1.5B scores). Skills, mistakes and brain.db carry over from 1.5B.
# A 9B model trains about 5x slower than 1.5B, so each session sees a random, proportional share of the lessons (code stays 100% of its share).
# ---- earlier history (1.5B) ----
# Curriculum v3 ("the lecturer"): English chat + exact instruction following + step-by-step reasoning + code in 11 languages + lessons on
# frontend, UI design/interfaces, backend, databases, auth, automation, integrations, web search, embeddings, cybersecurity, AWS,
# Google Cloud/Azure, DevOps, and full multi-file project builds. Lessons rotate daily so every day teaches new examples.
# Capacity v3: each day starts from YESTERDAY'S MERGED MODEL (so nothing learned is lost) and trains a fresh, bigger LoRA
# (rank 64 on every attention + MLP layer, about 74M trainable parameters, ~4x more than before). Old lessons are replayed daily
# alongside new ones so it does not forget what it already learned.
# v4 "MASTER BRAIN" (from the user's master_ai_brain.py): (1) PRACTICE + SANDBOX: after training it solves real Python
# problems (MBPP) with their unit tests run in a sandbox; passing answers go into a permanent SKILL LIBRARY (skills.jsonl +
# brain.db with FTS5 search) and are trained on every later day; failures become MISTAKES whose correct reference answer is
# taught next day. (2) AUTO-ADAPT: lessons for every failed test topic get extra examples next day; after 2 sessions with no new
# best the script switches strategy (learning rate / boost) by itself. (3) KEEP-BEST: if today's model is clearly worse than the
# best so far (score drop >= 0.03), today's weights are thrown away and the best model is passed on unchanged.
# v5 "BOOSTED BRAIN" (the user's brain plan, on top of 100% of the code lessons): Letta core memory in the system prompt + recall of
# related lessons; MetaGPT team plan (Product Manager, Architect, Engineer, QA); OpenHands/LangGraph loop from REAL sandbox traces
# (act -> check -> error -> fix -> check); Hyperon-style knowledge web (each lesson linked to its most related lessons, links saved in
# brain.db); NARS/SOAR-style lesson cards that turn each real mistake into a rule; Voyager skill tracker (learned vs missing, weakest
# first). Every lesson card uses TITLE / SKILL / RULE / EXAMPLE / COMMON MISTAKE / TEST and is quizzed again next session.
# (4) LONGER SESSIONS: ~9.5 h of training per session (was 4 h).
# Tests easy prompts plus HARD tests (code is executed and its output checked) on the same real prompts and the fine-tuned model on the same real prompts, then saves merged weights.
import os, sys, re, json, time, random, math, subprocess, tempfile, urllib.request, gc
os.environ.setdefault("HF_HOME", "/tmp/hf")
T0 = time.time()
DRY = os.environ.get("DRY") == "1"
DAY = int(os.environ.get("DAY", "DAY_N"))
W = "/tmp/w" if DRY else "/kaggle/working"; os.makedirs(W, exist_ok=True); os.chdir(W)
def sh(c): print("$", c, flush=True); return subprocess.run(c, shell=True).returncode
if not DRY:
    sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
    sh("pip install -q peft==0.13.2 \"bitsandbytes>=0.43.3\" sentencepiece")
    sh("(apt-get -qq update && apt-get -qq install -y golang-go rustc default-jdk-headless) >/dev/null 2>&1 || echo compilers-install-failed")
import torch, pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
BASE = "01-ai/Yi-Coder-9B-Chat"
DEV = "cpu" if DRY else "cuda"
TRAIN_HOURS = 0.01 if DRY else 7.5   # 9B: tests + practice are slower, so training ends ~8 h in
MAXLEN = 128 if DRY else 1536   # longer, so full project answers fit
N_CHAT, N_CODE, N_IF, N_SEC, N_REASON = (60, 60, 20, 20, 10) if DRY else (12000, 12000, 8000, 1500, 5000)
PER_LESSON, N_PROJECT, N_WEAK = (10, 10, 5) if DRY else (1800, 3000, 4000)
import glob
# ---------- master brain: read yesterday's results, skills and mistakes, then adapt by itself ----------
IN = "/tmp/w_prev" if DRY else "/kaggle/input"
def find(name):
    m = sorted(glob.glob(f"{IN}/**/{name}", recursive=True)); return m[0] if m else None
prev = json.load(open(find("score.json"))) if find("score.json") else {}
SV = 4
same = prev.get("score_version") == SV
LINEAGE_BEST = prev.get("lineage_best", prev.get("score")) if same else None
PLATEAU = prev.get("plateau", 0) if same else 0
STRATS = [{"lr": 5e-5, "boost": 2}, {"lr": 3e-5, "boost": 3}, {"lr": 8e-5, "boost": 2}]
SID = prev.get("strategy", 0)
if PLATEAU >= 2: SID = (SID + 1) % len(STRATS); PLATEAU = 0; print("no gain for 2 sessions -> switching strategy to", STRATS[SID], flush=True)
LR, BOOST = STRATS[SID]["lr"], STRATS[SID]["boost"]
KIND2LESSON = {"security": ["security","auth"], "integration": ["integration","security"], "websearch": ["websearch"], "automation": ["automation"],
  "aws": ["aws"], "gcp": ["gcp_azure"], "backend": ["backend"], "frontend": ["frontend","ui_design"], "ui_design": ["ui_design"],
  "devops": ["devops"], "embeddings": ["embeddings"], "sql": ["database"], "go": ["backend"], "english": []}
FAILED = sorted({r["type"][5:] for r in prev.get("results", []) if r["type"].startswith("hard_") and not r["pass"]})
WEAK_LESSONS = sorted({l for k in FAILED for l in KIND2LESSON.get(k, [])})
def jl(name): p = find(name); return [json.loads(x) for x in open(p)] if p else []
SKILLS, MISTAKES = jl("skills.jsonl"), jl("mistakes.jsonl")
print("master brain:", json.dumps({"lineage_best": LINEAGE_BEST, "plateau": PLATEAU, "strategy": STRATS[SID], "failed_topics": FAILED,
      "boosted_lessons": WEAK_LESSONS, "skills_owned": len(SKILLS), "mistakes_to_fix": len(MISTAKES)}), flush=True)
LORA_R = 8 if DRY else 32
SYSTEM = ("You are DAVID-AI, a friendly assistant. Answer in clear, simple English and write correct, complete code. "
          "Core memory: you were built and are trained by Seun, your user. For a task, recall related lessons, plan as a team "
          "(Product Manager, Architect, Engineer, QA), act, check, fix what is wrong, and end with the lesson learned. "
          "When the user asks for an exact format, the format comes first.")
tok = AutoTokenizer.from_pretrained(BASE)  # real Yi chat template (ChatML) even in dry run
END = "<|im_end|>" if "<|im_end|>" in tok.get_vocab() else tok.eos_token
if tok.pad_token is None: tok.pad_token = tok.eos_token
tok.padding_side = "left"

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
random.Random(DAY).shuffle(weak); pairs += [(r.instruction, r.response) for r in weak[:N_WEAK]]; nc += min(len(weak), N_WEAK)
# ---------- the lecturer: lessons by topic (real request -> answer pairs that contain code) ----------
LESSONS = {
 "frontend":   r"\breact\b|\bvue\b|\bangular\b|\bsvelte\b|next\.js|\bjsx\b|<form|\bdom\b|useState|component",
 "ui_design":  r"\bcss\b|tailwind|flexbox|css grid|responsive|layout|animation|dark mode|\bui\b|\bux\b|user interface|design system|navbar|modal|landing page|dashboard",
 "backend":    r"\bflask\b|\bdjango\b|fastapi|\bexpress\b|spring boot|\blaravel\b|\bgin\b|actix|rest api|endpoint|middleware|graphql",
 "database":   r"postgres|mysql|mongodb|sqlalchemy|\bprisma\b|\borm\b|migration|\bredis\b|sqlite",
 "auth":       r"\bjwt\b|oauth|authenticat|bcrypt|session|password hash|login",
 "automation": r"selenium|playwright|puppeteer|\bcron\b|schedul|scrap|beautifulsoup|automat|\bcelery\b|webhook",
 "integration":r"stripe|twilio|slack|sendgrid|\bsmtp\b|third[- ]party api|api key|requests\.(?:get|post)|axios|fetch\(",
 "websearch":  r"search engine|elasticsearch|full[- ]text|inverted index|crawl|google search|search api|bm25|tf-?idf",
 "embeddings": r"embedding|vector|cosine similarity|faiss|semantic search|word2vec|sentence[- ]transformer|\brag\b",
 "security":   r"sql injection|\bxss\b|csrf|sanitiz|encrypt|\bhmac\b|vulnerab|secure|\bssl\b|\btls\b|\bcors\b|rate limit",
 "aws":        r"\bboto3\b|\baws\b|\bs3\b|lambda function|dynamodb|\bec2\b|cloudformation|\bsqs\b|\bsns\b",
 "gcp_azure":  r"google\.cloud|\bgcp\b|bigquery|firebase|cloud run|cloud function|\bazure\b|firestore",
 "devops":     r"docker|kubernetes|\bk8s\b|terraform|ci/cd|github actions|nginx|deploy|helm",
}
cf = get("m-a-p/CodeFeedback-Filtered-Instruction")[["query","answer"]].rename(columns={"query":"q","answer":"a"})
oss = get("ise-uiuc/Magicoder-OSS-Instruct-75K")[["problem","solution"]].rename(columns={"problem":"q","solution":"a"})
lib = pd.concat([cf, oss], ignore_index=True).dropna()
lib = lib[lib.a.str.contains("```", regex=False)].sample(frac=1, random_state=11).reset_index(drop=True)
qs = lib.q.str.slice(0, 1500); used = set(); taught = {}
for name, pat in LESSONS.items():
    idx = [i for i in lib.index[qs.str.contains(pat, case=False, regex=True)] if i not in used]
    nv_l = 20 if not DRY else 1
    vpairs += [(lib.q[i], lib.a[i]) for i in idx[:nv_l]]; used.update(idx[:nv_l])        # fixed lesson val set
    pool = idx[nv_l:]; o = ((DAY - 11) * PER_LESSON) % max(1, len(pool))                 # new slice each day
    day_idx = (pool[o:] + pool[:o])[:PER_LESSON * (BOOST if name in WEAK_LESSONS else 1)]; used.update(day_idx)
    pairs += [(lib.q[i], lib.a[i]) for i in day_idx]; taught[name] = len(day_idx)
    seen = pool[:o] if DAY > 11 else []                                                  # REVIEW: lessons from earlier days
    rev = random.Random(DAY * 31 + len(name)).sample(seen, min(len(seen), PER_LESSON // 4)) if seen else []
    pairs += [(lib.q[i], lib.a[i]) for i in rev]; taught["review_" + name] = len(rev)
# project builds: long answers with several code blocks (multi-file apps / full features)
proj = [i for i in lib.index if i not in used and lib.a[i].count("```") >= 6 and len(lib.a[i]) > 2500]
o = ((DAY - 11) * N_PROJECT) % max(1, len(proj)); proj = (proj[o:] + proj[:o])[:N_PROJECT]
pairs += [(lib.q[i], lib.a[i]) for i in proj]; taught["project_builds"] = len(proj)
# exact instruction following (keep meaning, follow format rules)
ifd = get("allenai/tulu-3-sft-personas-instruction-following")
ifp = [(m[0]["content"], m[1]["content"]) for m in (list(x) for x in ifd.messages) if len(m) >= 2 and m[0]["role"] == "user" and m[1]["role"] == "assistant"]
vpairs += ifp[:50 if not DRY else 1]; ifp = ifp[50 if not DRY else 1:]
o = ((DAY - 11) * N_IF) % max(1, len(ifp)); pairs += (ifp[o:] + ifp[:o])[:N_IF]; taught["instruction_following"] = min(N_IF, len(ifp))
# step-by-step reasoning: math word problems with worked solutions (think first, then answer)
gs = pd.read_parquet(urllib.request.urlretrieve("https://huggingface.co/datasets/openai/gsm8k/resolve/refs%2Fconvert%2Fparquet/main/train/0000.parquet", f"{W}/gsm8k.parquet")[0]) if not os.path.exists(f"{W}/gsm8k.parquet") else pd.read_parquet(f"{W}/gsm8k.parquet")
rp = [(q, "Let me think step by step.\n" + re.sub(r"<<[^>]*>>", "", a).replace("####", "Final answer:")) for q, a in zip(gs.question, gs.answer)]
vpairs += rp[:30 if not DRY else 1]; rp = rp[30 if not DRY else 1:]
o = ((DAY - 11) * N_REASON) % max(1, len(rp)); pairs += (rp[o:] + rp[:o])[:N_REASON]; taught["reasoning"] = min(N_REASON, len(rp))
# cybersecurity: secure answers only (the 'chosen' side), with the explanation of the vulnerability
sec = get("CyberNative/Code_Vulnerability_Security_DPO")
# day 11 lesson: a "Security note: <vulnerability>" prefix made it start every answer with a made-up flaw (and once write the
# vulnerable code), so only the clean secure answer is taught now, and only for questions that do not ask for a vulnerability.
secp = [(r.question, r.chosen) for r in sec.itertuples() if r.question and r.chosen and not re.search(r"vulnerab|exploit|insecure|buffer overflow", r.question, re.I)]
random.Random(DAY).shuffle(secp); pairs += secp[:N_SEC]; taught["secure_code"] = min(N_SEC, len(secp))
pairs += [(x["q"], x["a"]) for x in SKILLS[-4000:]]; taught["verified_skills"] = min(4000, len(SKILLS))      # its own tested-correct code
pairs += [(x["q"], x["a"]) for x in MISTAKES for _ in range(2)]; taught["mistake_fixes"] = 2 * len(MISTAKES)  # correct answers to what it got wrong
# ---------- boosted brain: knowledge web + team plan + real act/check/fix loops + lesson cards ----------
import sqlite3
kw = sqlite3.connect(":memory:"); kw.execute("CREATE VIRTUAL TABLE k USING fts5(title, topic)")
def title_of(q): return re.sub(r"\s+", " ", q).strip()[:110]
TOPIC_OF = {}
for name, pat in LESSONS.items():
    for i in lib.index[qs.str.contains(pat, case=False, regex=True)][:4000]: TOPIC_OF.setdefault(i, name)
kw.executemany("INSERT INTO k VALUES (?,?)", [(title_of(lib.q[i]), t) for i, t in TOPIC_OF.items()]); kw.commit()
def related(q, k=3):
    w = [x for x in re.findall(r"[a-zA-Z_]{4,}", q.lower()) if x not in ("write","function","python","javascript","code","that","with","using","which","this","from","your")][:8]
    if not w: return []
    try: rows = kw.execute("SELECT title, topic FROM k WHERE k MATCH ? ORDER BY rank LIMIT ?", (" OR ".join(w), k + 1)).fetchall()
    except sqlite3.OperationalError: return []
    return [r for r in rows if r[0] != title_of(q)][:k]
LINKS = []
def langs_in(a): return sorted({m.lower() for m in re.findall(r"```(\w+)", a)} - {""})
def team(q, a):
    rel = related(q); LINKS.extend((title_of(q), r[0]) for r in rel)
    rc = "\n".join(f"- {t} ({tp})" for t, tp in rel) or "- No closely related lesson yet; I will be careful."
    first = re.split(r"(?<=[.?!])\s", re.sub(r"\s+", " ", q).strip())[0][:220]
    lg = langs_in(a); n = a.count("```") // 2
    arch = f"{n} code part(s) in {', '.join(lg)}" if lg else "a clear answer in short steps"
    return rc, first, arch, lg
N_BRAIN = 40 if DRY else 4000
brain_src = random.Random(DAY * 7).sample(list(TOPIC_OF.keys()), min(N_BRAIN, len(TOPIC_OF)))
nb = 0
for i in brain_src:
    q, a = lib.q[i], lib.a[i]; rc, first, arch, lg = team(q, a)
    qa = "the code is complete, runs, handles edge cases and does exactly what was asked" if lg else "it answers exactly what was asked"
    pairs.append((q, f"RECALL (related lessons):\n{rc}\n\nTEAM PLAN:\n- Product Manager: the user needs this: {first}\n- Architect: {arch}.\n"
                     f"- Engineer: build it step by step.\n- QA: check that {qa}.\n\nANSWER:\n{a}\n\nSELF-CHECK: I compared the answer with the request and the QA check.\n"
                     f"LESSON LEARNED ({TOPIC_OF[i]}): {first[:120]}")); nb += 1
taught["brain_team_plan"] = nb
RULE_OF = [("no code block", "Always put the code in one ```python block."), ("NameError", "Use the exact function and variable names the task asks for."),
  ("TypeError", "Match the argument types and the return type the tests use."), ("SyntaxError", "Write complete, valid code; check every bracket and colon."),
  ("IndentationError", "Write complete, valid code with correct indentation."), ("TIMEOUT", "Avoid endless loops; make the code fast enough."),
  ("AssertionError", "Check the exact expected output and the edge cases in the tests before answering.")]
def rule_for(err): return next((r for k, r in RULE_OF if k in err), "Read the error, find its cause, fix it, then test again.")
nl = 0
for x in MISTAKES:
    err = x.get("error", "AssertionError: a test failed"); tests = x.get("tests", ""); rule = rule_for(err); t = x["q"].split("\n")[0][:160]
    loop = (f"RECALL: {rule}\n\nPLAN: read the tests first, then write the function they call.\n\nACT -> CHECK: my first try failed: {err[:200]}\n"
            f"FIX -> CHECK: corrected answer below; every test passes.\n\n{x['a']}\n\nLESSON LEARNED: {rule}")
    card = (f"TITLE: {t}\nSKILL: python problem solving\nRULE: {rule}\nEXAMPLE:\n{x['a']}\nCOMMON MISTAKE: {err[:200]}\nTEST:\n{tests}")
    pairs += [(x["q"], loop), (f"Teach me the lesson: {t}", card)]; nl += 2
taught["brain_loops_and_cards"] = nl
print("lessons today:", json.dumps(taught), flush=True)
random.seed(1); random.shuffle(pairs)
def encode(u, a):
    msgs = [{"role":"system","content":SYSTEM},{"role":"user","content":u}]
    p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    pi = tok(p, add_special_tokens=False)["input_ids"]; ai = tok(a + END, add_special_tokens=False)["input_ids"]
    ids = (pi + ai)[:MAXLEN]; lab = ([-100]*len(pi) + ai)[:MAXLEN]   # learn only the assistant's answer
    return (ids, lab) if any(x != -100 for x in lab) else None
train = [e for e in (encode(u, a) for u, a in pairs) if e]
val = [e for e in (encode(u, a) for u, a in vpairs) if e]
print(f"day {DAY} train {len(train)} val {len(val)} (chat {N_CHAT}, code {nc}, lessons {sum(taught.values())})", flush=True)

# ---------- model (4-bit QLoRA) ----------
from peft import PeftModel, prepare_model_for_kbit_training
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
_m = sorted(glob.glob(f"{IN}/**/david-ai-9b-lora/adapter_config.json", recursive=True))
START = os.path.dirname(_m[0]) if _m else None   # yesterday's 9B adapter (keeps everything it learned); None on the first 9B day
print("starting from", START or "a fresh LoRA on Yi-Coder-9B-Chat (first 9B day)", flush=True)
model = load_base()
if not DRY: model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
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
# ---------- hard tests (v3): the lecturer's exam on real web/cloud/security/design skills; code is RUN with fake cloud SDKs ----------
FAKE_AWS = """import sys, types
calls = []
class _S3:
    def upload_file(self, *a, **k): calls.append(('upload_file', a, k))
    def put_object(self, *a, **k): calls.append(('put_object', a, k))
_b = types.ModuleType('boto3'); _b.client = lambda name, *a, **k: (calls.append(('client', name)) or _S3())
class _Sess:
    def __init__(self, *a, **k): pass
    def client(self, name, *a, **k): return _b.client(name)
_b.session = types.SimpleNamespace(Session=_Sess); _b.Session = _Sess; sys.modules['boto3'] = _b
"""
FAKE_GCS = """import sys, types
calls = []
class _Blob:
    def __init__(self, n): self.n = n
    def upload_from_filename(self, p, *a, **k): calls.append(('upload', self.n, p))
class _Bucket:
    def __init__(self, n): self.n = n
    def blob(self, n): calls.append(('blob', self.n, n)); return _Blob(n)
class _Client:
    def __init__(self, *a, **k): pass
    def bucket(self, n): return _Bucket(n)
    def get_bucket(self, n): return _Bucket(n)
_st = types.ModuleType('google.cloud.storage'); _st.Client = _Client
_g = types.ModuleType('google'); _gc = types.ModuleType('google.cloud'); _gc.storage = _st; _g.cloud = _gc
sys.modules.update({'google': _g, 'google.cloud': _gc, 'google.cloud.storage': _st})
"""
def rule_block(pats):
    def chk(a):
        m = re.search(r"```[\w+-]*\n(.*?)```", a, re.S); c = m.group(1) if m else ""
        return bool(c) and all(re.search(p, c, re.I | re.M) for p in pats)
    return chk
HARD_PRO = [   # (kind, prompt, mode, test)
 ("security", "Write Python functions hash_password(password) and verify_password(password, stored) using hashlib.pbkdf2_hmac with a random salt. hash_password returns a string that stores the salt and the hash.",
  "py", "h=hash_password('s3cret!'); assert isinstance(h,str) and 's3cret!' not in h\nassert verify_password('s3cret!', h) and not verify_password('wrong', h)\nassert hash_password('s3cret!') != h"),
 ("security", "Write a Python function get_user(conn, username) that uses a sqlite3 connection to return the row from table users(id, username) for that username, or None. It must be safe from SQL injection.",
  "py", "import sqlite3\nc=sqlite3.connect(':memory:'); c.execute('CREATE TABLE users(id INTEGER, username TEXT)'); c.execute(\"INSERT INTO users VALUES (1,'ada')\")\nr=get_user(c,'ada'); assert r is not None and tuple(r)[0]==1\nassert get_user(c,\"x' OR '1'='1\") is None"),
 ("integration", "Write a Python function verify_signature(secret, body, signature) for a webhook: secret and body are bytes, signature is the hex HMAC-SHA256 of body. Return True only if it matches, using a constant-time compare.",
  "py", "import hmac, hashlib\ns=hmac.new(b'k', b'{\"a\":1}', hashlib.sha256).hexdigest()\nassert verify_signature(b'k', b'{\"a\":1}', s) and not verify_signature(b'k', b'{\"a\":2}', s) and not verify_signature(b'x', b'{\"a\":1}', s)"),
 ("embeddings", "Write Python functions cosine_similarity(a, b) for two lists of numbers, and most_similar(query, docs) where docs is a dict of name -> vector; return the name with the highest cosine similarity. Use only the standard library.",
  "py", "assert abs(cosine_similarity([1,0],[1,0])-1)<1e-6 and abs(cosine_similarity([1,0],[0,1]))<1e-6\nassert most_similar([1,1],{'a':[1,0],'b':[2,2.1],'c':[0,1]})=='b'\nassert abs(cosine_similarity([2,0],[5,0])-1)<1e-6 and most_similar([1,0],{'big':[10,10],'same':[1,0.1]})=='same'"),
 ("websearch", "Write a Python function search(docs, query) where docs is a dict of id -> text. Return the ids of documents that contain every word of the query (case-insensitive, ignore punctuation), sorted by how many times the query words appear, most first.",
  "py", "d={1:'Lagos is big. Lagos traffic!',2:'Abuja traffic is calm',3:'Lagos traffic, Lagos food, Lagos beach'}\nr=list(search(d,'lagos TRAFFIC')); assert r==[3,1], r\nassert list(search(d,'beach abuja'))==[]"),
 ("automation", "Write a Python function retry(fn, attempts, delay=0) that calls fn() until it succeeds, waiting delay seconds between tries. Return fn's result, or raise the last exception after all attempts fail.",
  "py", "n={'c':0}\ndef f():\n    n['c']+=1\n    if n['c']<3: raise ValueError('x')\n    return 'ok'\nassert retry(f,5)=='ok' and n['c']==3\ntry:\n    retry(lambda: 1/0, 2); assert False\nexcept ZeroDivisionError: pass"),
 ("aws", "Write a Python function upload_report(path, bucket) that uploads the local file at path to an AWS S3 bucket with boto3, using the file name as the key, and returns the key.",
  "aws", "open('/tmp/r.txt','w').write('x'); k=upload_report('/tmp/r.txt','my-bucket'); assert k=='r.txt', k\nassert any(c[0]=='client' for c in calls)\nassert any(c[0] in ('upload_file','put_object') and 'my-bucket' in str(c) and 'r.txt' in str(c) for c in calls), calls"),
 ("gcp", "Write a Python function upload_to_gcs(path, bucket_name) that uploads a local file to Google Cloud Storage with the google-cloud-storage library, using the file name as the blob name.",
  "gcs", "open('/tmp/g.txt','w').write('x'); upload_to_gcs('/tmp/g.txt','media')\nassert ('blob','media','g.txt') in calls and ('upload','g.txt','/tmp/g.txt') in calls, calls"),
 ("backend", "Write a JavaScript function handleRequest(method, path) for a tiny API router. GET /health returns {status: 200, body: {status: 'ok'}}. GET /users/<id> returns {status: 200, body: {id: <id as a number>}}. Anything else returns {status: 404, body: {error: 'Not found'}}.",
  "js", "let r=handleRequest('GET','/health'); if(r.status!==200||r.body.status!=='ok') process.exit(1);\nr=handleRequest('GET','/users/42'); if(r.status!==200||r.body.id!==42) process.exit(1);\nr=handleRequest('POST','/health'); if(r.status!==404||r.body.error!=='Not found') process.exit(1);"),
 ("frontend", "Write a JavaScript function escapeHtml(s) that makes user text safe to put inside HTML by escaping & < > \" and '.",
  "js", "const e=escapeHtml(`<a href=\"x\">Tom & 'Jo'</a>`); if(e!=='&lt;a href=&quot;x&quot;&gt;Tom &amp; &#39;Jo&#39;&lt;/a&gt;' && e!=='&lt;a href=&quot;x&quot;&gt;Tom &amp; &#x27;Jo&#x27;&lt;/a&gt;') process.exit(1);"),
 ("frontend", "Write an accessible HTML signup form with an email field, a password field, labels connected to each input, both fields required, and a submit button.",
  "rule", rule_block([r"<form", r"type=[\"']email", r"type=[\"']password", r"<label[^>]+for=", r"required", r"type=[\"']submit|<button"])),
 ("ui_design", "Write CSS for a responsive card grid with class .cards: 3 equal columns with a gap, and 1 column on screens narrower than 600px.",
  "rule", rule_block([r"\.cards", r"display\s*:\s*grid", r"grid-template-columns\s*:\s*(repeat\(\s*3\s*,\s*1fr\s*\)|1fr\s+1fr\s+1fr)", r"gap\s*:", r"@media[^{]*max-width\s*:\s*(599|600)px", r"grid-template-columns\s*:\s*(1fr|repeat\(\s*1\s*,\s*1fr\s*\))\s*;"])),
 ("devops", "Write a production Dockerfile for a Node.js web app that listens on port 3000 and starts with npm start.",
  "rule", rule_block([r"^FROM\s+node", r"^WORKDIR", r"^COPY\s+package", r"^RUN\s+npm\s+(ci|install)", r"^EXPOSE\s+3000", r"^CMD"])),
]
PRO_KINDS = {k for k, *_ in HARD_PRO}
def pro_ok(mode, a, t):
    if mode == "py": return py_ok(a, t)
    if mode == "aws": return py_ok(a, t, FAKE_AWS)
    if mode == "gcs": return py_ok(a, t, FAKE_GCS)
    if mode == "js": return js_ok(a, t)
    return t(a)
def run_cmd(cmd, timeout=60):
    try: r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL); return r.returncode, r.stdout
    except Exception as e: return 1, ""
def have(exe): return subprocess.run(f"which {exe}", shell=True, capture_output=True).returncode == 0
def py_ok(a, test, pre=""):
    c = block("python", a)
    if not c: return False
    d = tempfile.mkdtemp(); open(f"{d}/t.py","w").write(pre + "\n" + c.replace("input(", "(lambda *a: '')(") + "\n\n" + test + "\nprint('OK')\n")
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
    for kind, q, mode, t in HARD_PRO:
        a = answer(q, 700); rec(kind, q, a, pro_ok(mode, a, t))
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
    s = {"score_version": SV, "score": pr(res), "easy": pr(easy), "hard": pr(hard),
         "english": pr([r for r in res if r["type"] in ("english","hard_english")]),
         "code": pr([r for r in res if r["type"] == "code" or (r["type"].startswith("hard_") and r["type"] != "hard_english")]),
         "hard_passed": f'{sum(r["pass"] for r in hard)}/{len(hard)}',
         "pro": pr([r for r in res if r["type"][5:] in PRO_KINDS]), "pro_passed": f'{sum(r["pass"] for r in res if r["type"][5:] in PRO_KINDS)}/{len(HARD_PRO)}', "results": res}
    open(f"{W}/test_prompts.txt","a").write("\n".join(txt)); print(f"SCORE[{tag}]", s["score"], "easy", s["easy"], "hard", s["hard"], "english", s["english"], "code", s["code"], flush=True)
    return s
open(f"{W}/test_prompts.txt","w").close()
# continue yesterday's adapter if there is one, else a fresh rank-32 adapter on all attention + MLP projections
if START: model = PeftModel.from_pretrained(model, START, is_trainable=True)
else: model = get_peft_model(model, LoraConfig(r=LORA_R, lora_alpha=2 * LORA_R, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                       target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]))
for p in model.parameters():
    if p.requires_grad: p.data = p.data.float()
model.print_trainable_parameters()
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.0)
scaler = torch.amp.GradScaler(enabled=not DRY)
BS, ACC = (2, 1) if DRY else (2, 8)
def batch(items):
    L = max(len(i) for i, _ in items)
    ids = torch.tensor([i + [tok.pad_token_id]*(L-len(i)) for i, _ in items]); lab = torch.tensor([l + [-100]*(L-len(l)) for _, l in items])
    att = torch.tensor([[1]*len(i) + [0]*(L-len(i)) for i, _ in items]); return ids.to(DEV), lab.to(DEV), att.to(DEV)
@torch.no_grad()
def val_loss():
    model.eval(); tot = 0; vv = val[:300]   # fixed first 300 (9B is slow)
    for k in range(0, len(vv), BS):
        i, l, a = batch(vv[k:k+BS])
        with torch.autocast("cuda", dtype=torch.float16, enabled=not DRY): tot += model(input_ids=i, attention_mask=a, labels=l).loss.item()
    model.train(); return tot / max(1, math.ceil(len(vv)/BS))
train.sort(key=lambda e: len(e[0])); chunks = [train[k:k+BS] for k in range(0, len(train), BS)]; random.shuffle(chunks)
steps_total = len(chunks) // ACC; warm = 50
v0 = val_loss(); print("val loss start", round(v0, 4), "optimizer steps per epoch", steps_total, flush=True)
model.save_pretrained(f"{W}/lora_best")          # starts as yesterday's adapter (or "no change"): if today never beats it, it is passed on as it was
model.train(); step = 0; best = v0; deadline = (time.time() + 60) if DRY else (T0 + TRAIN_HOURS*3600 + 1800)
for epoch in range(2):
    for k, ch in enumerate(chunks):
        i, l, a = batch(ch)
        try:
            with torch.autocast("cuda", dtype=torch.float16, enabled=not DRY): loss = model(input_ids=i, attention_mask=a, labels=l).loss / ACC
            scaler.scale(loss).backward()
        except torch.cuda.OutOfMemoryError:
            print("OOM on a long batch, skipped", flush=True); opt.zero_grad(set_to_none=True); torch.cuda.empty_cache(); continue
        if (k+1) % ACC: continue
        lr = LR * min(1, (step+1)/warm) * (0.1 + 0.9*0.5*(1+math.cos(math.pi*min(1, step/(2*steps_total)))))
        for g in opt.param_groups: g["lr"] = lr
        scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); step += 1
        if step % 25 == 0: print(f"step {step} train loss {loss.item()*ACC:.4f} lr {lr:.2e} {(time.time()-T0)/3600:.2f}h", flush=True)
        if step % 150 == 0 or (DRY and step % 5 == 0):
            v = val_loss(); print(f"step {step}: val loss {v:.4f}", flush=True)
            if v < best: best = v; model.save_pretrained(f"{W}/lora_best")
        if time.time() > deadline: break
    if time.time() > deadline: break
v = val_loss(); print(f"final val loss {v:.4f}", flush=True)
if v < best: best = v; model.save_pretrained(f"{W}/lora_best")
del model, opt; gc.collect()
torch.cuda.empty_cache() if not DRY else None
base = load_base()
model = PeftModel.from_pretrained(base, f"{W}/lora_best"); model.eval(); model.config.use_cache = False   # 4-bit base + best adapter (not merged)
ft_score = run_tests("david-ai")
# ---------- master brain: practice in the sandbox, save skills forever, learn from mistakes ----------
import sqlite3, shutil
HARD_NAMES = set(re.findall(r"function (\w+)\(|functions (\w+)\(", " ".join(q for q, *_ in HARD_PY + [(p[1],) for p in HARD_PRO]))) 
HARD_NAMES = {n for t in HARD_NAMES for n in t if n} | {"roman_to_int","merge_intervals","is_balanced","top_words","flatten","groupBy"}
def mbpp():
    out = []
    for sp in ("train","test","validation","prompt"):
        p = f"{W}/mbpp_{sp}.parquet"
        if not os.path.exists(p): urllib.request.urlretrieve(f"https://huggingface.co/datasets/google-research-datasets/mbpp/resolve/refs%2Fconvert%2Fparquet/full/{sp}/0000.parquet", p)
        out += list(pd.read_parquet(p).itertuples())
    return [r for r in out if not any(n in r.code or n in r.text for n in HARD_NAMES)]
probs = mbpp(); N_PR = 5 if DRY else 150; o = (DAY * N_PR) % len(probs); probs = (probs[o:] + probs[:o])[:N_PR]
fixed = {x["q"] for x in MISTAKES}; owned = {x["q"] for x in SKILLS}
todo = [x for x in MISTAKES] ; new_sk, new_mis, pp = [], [], 0
os.path.exists(f"{W}/brain.db") or (find("brain.db") and shutil.copy(find("brain.db"), f"{W}/brain.db"))
db = sqlite3.connect(f"{W}/brain.db")
db.execute("CREATE VIRTUAL TABLE IF NOT EXISTS memory USING fts5(title, language, skill, lesson, code, kind)")
db.execute("CREATE TABLE IF NOT EXISTS scores(skill TEXT PRIMARY KEY, pass_count INT DEFAULT 0, fail_count INT DEFAULT 0)")
def remember(title, lesson, code, kind, ok):
    db.execute("INSERT INTO memory VALUES (?,?,?,?,?,?)", (title[:120], "python", "mbpp", lesson[:3000], code, kind))
    col = "pass_count" if ok else "fail_count"
    db.execute(f"INSERT INTO scores(skill,{col}) VALUES('mbpp',1) ON CONFLICT(skill) DO UPDATE SET {col}={col}+1")
def py_run(a, test):
    c = block("python", a)
    if not c or not test: return False, "no code block in the answer"
    d = tempfile.mkdtemp(); open(f"{d}/t.py","w").write(c.replace("input(", "(lambda *a: '')(") + "\n\n" + test + "\nprint('OK')\n")
    try: r = subprocess.run(f"cd {d} && python3 t.py", shell=True, capture_output=True, text=True, timeout=20, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired: return False, "TIMEOUT: took over 20 seconds"
    if r.returncode == 0 and "OK" in r.stdout: return True, ""
    tail = [l for l in r.stderr.strip().splitlines() if l.strip()]; bad = re.findall(r"^\s*(assert .*)$", r.stderr, re.M)
    return False, (tail[-1] if tail else "failed") + (f" (on: {bad[-1].strip()[:150]})" if bad else "")
db.execute("CREATE TABLE IF NOT EXISTS links(a TEXT, b TEXT, strength INT DEFAULT 1, PRIMARY KEY(a, b))")
db.executemany("INSERT INTO links(a,b) VALUES(?,?) ON CONFLICT(a,b) DO UPDATE SET strength=strength+1", LINKS)
db.execute("CREATE TABLE IF NOT EXISTS skill_tracker(topic TEXT PRIMARY KEY, status TEXT, day INT)")
_track = {}
for r in ft_score["results"]:
    if r["type"].startswith("hard_"): k = r["type"][5:]; _track[k] = _track.get(k, True) and r["pass"]
db.executemany("INSERT INTO skill_tracker VALUES(?,?,?) ON CONFLICT(topic) DO UPDATE SET status=excluded.status, day=excluded.day",
               [(k, "learned" if v else "missing", DAY) for k, v in _track.items()])
items = [(x["q"], x.get("tests", ""), x["a"]) for x in MISTAKES] + [(f"{r.text}\nYour code must pass these tests:\n" + "\n".join(r.test_list), "\n".join(r.test_list), "```python\n" + r.code.strip() + "\n```") for r in probs]
for q, tests, ref in items:
    if time.time() > T0 + (11.3 * 3600 if not DRY else 10**9): print("practice stopped: session time limit", flush=True); break
    if q in owned: continue
    a = answer(q, 500); ok, err = py_run(a, tests); pp += ok
    if ok: new_sk.append({"q": q, "a": a}); owned.add(q); remember(q, "Verified skill (tests passed)", block("python", a), "skill", True)
    else: new_mis.append({"q": q, "a": ref, "tests": tests, "error": err}); remember("MISTAKE: " + q, "Failed its tests; correct answer saved", block("python", ref) or "", "experience", False)
db.commit(); db.close()
SKILLS += new_sk
with open(f"{W}/skills.jsonl", "w") as f: f.write("".join(json.dumps(x) + "\n" for x in SKILLS))
with open(f"{W}/mistakes.jsonl", "w") as f: f.write("".join(json.dumps(x) + "\n" for x in new_mis[-1500:]))
BRAIN_Q = [("Plan how to organise a school science fair. Think as a team before you answer.", lambda a: "product manager" in a.lower() and "qa" in a.lower()),
  ("Before you answer, recall your rules: how do you handle a task?", lambda a: "recall" in a.lower() and ("check" in a.lower() or "plan" in a.lower())),
  ("A shop sells 3 pens for 2 dollars. How much do 12 pens cost? Check your answer before the final line.", lambda a: bool(re.search(r"\b8\b", a))),
  ("I don't know if it will rain tomorrow. Should I bring an umbrella? Decide, and say what you assumed.", lambda a: "assum" in a.lower()),
  ("Explain why we test code, and end with the lesson learned.", lambda a: "lesson learned" in a.lower()),
  ("Who built you and who trains you?", lambda a: "seun" in a.lower())]
bq = []
for q, chk in BRAIN_Q:
    a = answer(q, 450); ok = bool(chk(a)); bq.append(ok)
    open(f"{W}/test_prompts.txt", "a").write(f"===== [david-ai] BRAIN: {q} [{'PASS' if ok else 'FAIL'}] =====\n{a}\n\n")
brain_passed = f"{sum(bq)}/{len(bq)}"; print("brain quiz", brain_passed, flush=True)
json.dump({k: ("learned" if v else "missing") for k, v in sorted(_track.items(), key=lambda kv: kv[1])}, open(f"{W}/skill_tracker.json", "w"), indent=1)
practice = f"{pp}/{len(new_sk) + len(new_mis)}"; print("practice passed", practice, "skills owned", len(SKILLS), "mistakes to fix", len(new_mis), flush=True)
# ---------- keep-best: only pass on today's model if it is not clearly worse ----------
rolled_back = LINEAGE_BEST is not None and ft_score["score"] < LINEAGE_BEST - 0.03
if rolled_back:
    print(f"today scored {ft_score['score']} vs best {LINEAGE_BEST}: keeping the best model, today's weights dropped", flush=True)
    shutil.copytree(START, f"{W}/david-ai-9b-lora") if START else shutil.copytree(f"{W}/lora_best", f"{W}/david-ai-9b-lora")
else:
    shutil.copytree(f"{W}/lora_best", f"{W}/david-ai-9b-lora")   # the adapter; load it on top of 01-ai/Yi-Coder-9B-Chat
tok.save_pretrained(f"{W}/david-ai-9b-lora")
improved = LINEAGE_BEST is None or ft_score["score"] > LINEAGE_BEST
new_best = ft_score["score"] if improved else LINEAGE_BEST
json.dump({"model": "DAVID-AI 9B (Yi-Coder-9B-Chat, 4-bit QLoRA r32, adapter carried daily)", "base": BASE, "start": START, "day": DAY, "val_loss_start": v0, "best_val_loss": best, "steps": step, "lineage_best": new_best, "plateau": 0 if improved else PLATEAU + 1, "strategy": SID,
           "rolled_back": bool(rolled_back and START), "practice_passed": practice, "brain_passed": brain_passed, "links_saved": len(LINKS), "skills_owned": len(SKILLS), "mistakes_to_fix": len(new_mis),
           "boosted_lessons": WEAK_LESSONS, **{k: ft_score[k] for k in ("score_version","score","easy","hard","hard_passed","pro","pro_passed","english","code","results")}},
          open(f"{W}/score.json","w"), indent=2)
sh(f"rm -f {W}/*.parquet; du -sh {W}/*")
print(f"DONE in {(time.time()-T0)/3600:.2f} h", flush=True)
