import os, sys, subprocess, tempfile, json, importlib
from common import all_entities
def write(files, d):
    for p, c in files.items():
        fp = os.path.join(d, p); os.makedirs(os.path.dirname(fp), exist_ok=True); open(fp, "w").write(c)
def verify(proj, keep=None):
    d = keep or tempfile.mkdtemp(prefix="b_")
    write(proj["files"], d)
    r = subprocess.run(proj.get("offline_test", proj["test"]), shell=True, cwd=d, capture_output=True, text=True, timeout=900)
    return r.returncode == 0, (r.stdout + r.stderr)[-1500:], d
if __name__ == "__main__":
    mod, fn = sys.argv[1], sys.argv[2]; which = sys.argv[3] if len(sys.argv) > 3 else "all"
    g = getattr(importlib.import_module(mod), fn)
    for e in all_entities():
        if which != "all" and e.name != which: continue
        ok, out, d = verify(g(e)); print(fn, e.name, "PASS" if ok else "FAIL"); 
        if not ok: print(out); break
