import json
from common import lit
TT = {"str": "string", "int": "number", "float": "number", "bool": "boolean"}
def react(e):
    fields = e.fields
    empty = "{ " + ", ".join(f'{f}: {"false" if t=="bool" else ("0" if t in ("int","float") else chr(34)*2)}' for f, t, r in fields) + " }"
    inputs = []
    for f, t, r in fields:
        lab = f.capitalize()
        if t == "bool":
            inputs.append(f'''      <label className="check">
        <input type="checkbox" checked={{form.{f}}} onChange={{(ev) => set("{f}", ev.target.checked)}} /> {lab}
      </label>''')
        else:
            typ = "number" if t in ("int", "float") else ("email" if f == "email" else "text")
            extra = (' min={0} step="' + ("1" if t == "int" else "0.01") + '"') if t in ("int", "float") else ""
            val = f"form.{f}"
            conv = "Number(ev.target.value)" if t in ("int", "float") else "ev.target.value"
            inputs.append(f'''      <label>
        {lab}
        <input type="{typ}"{extra} value={{{val}}} {"required " if r else ""}onChange={{(ev) => set("{f}", {conv})}} />
      </label>''')
    show = " · ".join("{" + f"String(item.{f})" + "}" for f, t, r in fields[1:])
    f = {}
    f["src/types.ts"] = f"export interface {e.Name}Input {{\n" + "\n".join(f"  {a}: {TT[t]};" for a, t, r in fields) + f"\n}}\n\nexport interface {e.Name} extends {e.Name}Input {{\n  id: number;\n}}\n"
    f["src/api.ts"] = f'''import type {{ {e.Name}, {e.Name}Input }} from "./types";

// The API address comes from the build environment (VITE_API_URL), so the same code works locally and in production.
const BASE = (import.meta.env.VITE_API_URL ?? "http://localhost:8000") + "/api/{e.plural}";

async function request<T>(url: string, init?: RequestInit): Promise<T> {{
  const res = await fetch(url, {{ headers: {{ "content-type": "application/json" }}, ...init }});
  if (!res.ok) {{
    const body = await res.json().catch(() => ({{}}));
    throw new Error(body.error ?? body.detail ?? `Request failed (${{res.status}})`);
  }}
  return (res.status === 204 ? undefined : await res.json()) as T;
}}

export const api = {{
  list: () => request<{e.Name}[]>(BASE),
  create: (data: {e.Name}Input) => request<{e.Name}>(BASE, {{ method: "POST", body: JSON.stringify(data) }}),
  update: (id: number, data: {e.Name}Input) => request<{e.Name}>(`${{BASE}}/${{id}}`, {{ method: "PUT", body: JSON.stringify(data) }}),
  remove: (id: number) => request<void>(`${{BASE}}/${{id}}`, {{ method: "DELETE" }}),
}};
'''
    f["src/components/{}Form.tsx".format(e.Name)] = f'''import {{ useState, type FormEvent }} from "react";
import type {{ {e.Name}Input }} from "../types";

export const EMPTY: {e.Name}Input = {empty};

interface Props {{
  initial?: {e.Name}Input;
  submitLabel: string;
  onSubmit: (data: {e.Name}Input) => Promise<void>;
  onCancel?: () => void;
}}

/** One form for both "add" and "edit". It keeps its own state and shows saving and error states. */
export function {e.Name}Form({{ initial = EMPTY, submitLabel, onSubmit, onCancel }}: Props) {{
  const [form, setForm] = useState<{e.Name}Input>(initial);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const set = <K extends keyof {e.Name}Input>(key: K, value: {e.Name}Input[K]) => setForm((f) => ({{ ...f, [key]: value }}));

  async function submit(ev: FormEvent) {{
    ev.preventDefault();
    setSaving(true);
    setError(null);
    try {{
      await onSubmit(form);
      if (!onCancel) setForm(EMPTY);
    }} catch (err) {{
      setError((err as Error).message);
    }} finally {{
      setSaving(false);
    }}
  }}

  return (
    <form className="card form" onSubmit={{submit}}>
{chr(10).join(inputs)}
      {{error && <p role="alert" className="error">{{error}}</p>}}
      <div className="row">
        <button type="submit" disabled={{saving}}>{{saving ? "Saving…" : submitLabel}}</button>
        {{onCancel && <button type="button" className="ghost" onClick={{onCancel}}>Cancel</button>}}
      </div>
    </form>
  );
}}
'''
    f["src/App.tsx"] = f'''import {{ useEffect, useState }} from "react";
import {{ api }} from "./api";
import type {{ {e.Name} }} from "./types";
import {{ {e.Name}Form }} from "./components/{e.Name}Form";

export default function App() {{
  const [items, setItems] = useState<{e.Name}[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [editing, setEditing] = useState<number | null>(null);

  useEffect(() => {{
    api.list().then(setItems).catch((err) => setError(err.message)).finally(() => setLoading(false));
  }}, []);

  async function remove(id: number) {{
    if (!confirm("Delete this {e.name}?")) return;
    await api.remove(id);
    setItems((list) => list.filter((i) => i.id !== id));
  }}

  return (
    <main className="container">
      <h1>{e.Plural}</h1>
      <p className="muted">{e.purpose.capitalize()}.</p>
      <{e.Name}Form submitLabel="Add {e.name}" onSubmit={{async (data) => {{ const item = await api.create(data); setItems((l) => [...l, item]); }}}} />
      {{loading && <p className="muted">Loading…</p>}}
      {{error && <p role="alert" className="error">Could not load {e.plural}: {{error}}</p>}}
      {{!loading && !error && items.length === 0 && <p className="muted">No {e.plural} yet. Add the first one above.</p>}}
      <ul className="list">
        {{items.map((item) =>
          editing === item.id ? (
            <li key={{item.id}}>
              <{e.Name}Form
                initial={{item}}
                submitLabel="Save"
                onCancel={{() => setEditing(null)}}
                onSubmit={{async (data) => {{ const saved = await api.update(item.id, data); setItems((l) => l.map((i) => (i.id === item.id ? saved : i))); setEditing(null); }}}}
              />
            </li>
          ) : (
            <li key={{item.id}} className="card item">
              <div>
                <strong>{{item.{e.first}}}</strong>
                <span className="muted"> {show}</span>
              </div>
              <div className="row">
                <button className="ghost" onClick={{() => setEditing(item.id)}}>Edit</button>
                <button className="danger" onClick={{() => remove(item.id)}}>Delete</button>
              </div>
            </li>
          ),
        )}}
      </ul>
    </main>
  );
}}
'''
    f["src/main.tsx"] = '''import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import App from "./App";
import "./styles.css";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
'''
    f["src/styles.css"] = CSS
    f["src/vite-env.d.ts"] = '/// <reference types="vite/client" />\n'
    f["index.html"] = f'<!doctype html>\n<html lang="en">\n  <head>\n    <meta charset="UTF-8" />\n    <meta name="viewport" content="width=device-width, initial-scale=1.0" />\n    <meta name="description" content="{e.purpose.capitalize()}" />\n    <title>{e.Plural}</title>\n  </head>\n  <body>\n    <div id="root"></div>\n    <script type="module" src="/src/main.tsx"></script>\n  </body>\n</html>\n'
    f["vite.config.ts"] = 'import { defineConfig } from "vite";\nimport react from "@vitejs/plugin-react";\n\nexport default defineConfig({ plugins: [react()] });\n'
    f["tsconfig.json"] = json.dumps({"compilerOptions": {"target": "ES2020", "lib": ["ES2020", "DOM", "DOM.Iterable"], "module": "ESNext", "moduleResolution": "bundler", "jsx": "react-jsx", "strict": True, "noEmit": True, "skipLibCheck": True, "isolatedModules": True}, "include": ["src"]}, indent=2) + "\n"
    f["package.json"] = json.dumps({"name": f"{e.name}-web", "private": True, "version": "1.0.0", "type": "module", "scripts": {"dev": "vite", "build": "tsc && vite build", "preview": "vite preview"},
        "dependencies": {"react": "^18.3.1", "react-dom": "^18.3.1"}, "devDependencies": {"@types/react": "^18.3.12", "@types/react-dom": "^18.3.1", "@vitejs/plugin-react": "^4.3.4", "typescript": "^5.7.2", "vite": "^5.4.11"}}, indent=2) + "\n"
    f[".env.example"] = "VITE_API_URL=http://localhost:8000\n"
    return dict(stack="TypeScript · React 18 · Vite · typed API client", lang="typescript", files=f, test="npm install --silent && npm run build",
        offline_test="ln -s /root/nm/node_modules node_modules && node node_modules/typescript/bin/tsc && node node_modules/vite/bin/vite.js build --logLevel error", run="npm run dev",
        order=["src/types.ts","src/api.ts",f"src/components/{e.Name}Form.tsx","src/App.tsx","src/main.tsx","src/styles.css","index.html","vite.config.ts","tsconfig.json","package.json"],
        why={"src/types.ts":"The same shapes the API returns, so the UI and the backend agree on field names.",
             "src/api.ts":"Every network call goes through one request() helper that turns HTTP errors into readable messages. The API address comes from VITE_API_URL.",
             f"src/components/{e.Name}Form.tsx":"One reusable form for adding and editing. It has labels for every input (accessibility), shows a saving state and shows errors with role=alert.",
             "src/App.tsx":"The page handles all four states a user meets: loading, error, empty list and the list itself. Edit swaps a row for the form; delete asks first.",
             "src/styles.css":"A small design system: CSS variables for colours and spacing, a responsive centred column, visible focus rings and a dark-mode version.",
             "vite.config.ts":"Vite gives a fast dev server and an optimised production build in dist/."},
        pairs_with="fastapi")
CSS = ''':root {
  --bg: #f7f7f8; --card: #fff; --text: #16161a; --muted: #6b6b76; --accent: #4f46e5; --danger: #dc2626;
  --radius: 12px; --gap: 12px;
  font-family: system-ui, -apple-system, "Segoe UI", sans-serif; color: var(--text); background: var(--bg);
}
@media (prefers-color-scheme: dark) {
  :root { --bg: #0f0f12; --card: #1a1a20; --text: #f2f2f5; --muted: #9a9aa5; }
}
* { box-sizing: border-box; }
body { margin: 0; }
.container { max-width: 720px; margin: 0 auto; padding: 32px 16px; }
h1 { margin: 0 0 4px; font-size: 1.75rem; }
.muted { color: var(--muted); }
.card { background: var(--card); border-radius: var(--radius); padding: 16px; box-shadow: 0 1px 3px rgb(0 0 0 / 0.08); }
.form { display: grid; gap: var(--gap); margin: 16px 0; }
label { display: grid; gap: 4px; font-size: 0.9rem; font-weight: 500; }
label.check { display: flex; align-items: center; gap: 8px; }
input { font: inherit; padding: 10px 12px; border: 1px solid #d4d4d8; border-radius: 8px; background: transparent; color: inherit; }
input[type="checkbox"] { width: 18px; height: 18px; }
button { font: inherit; padding: 10px 16px; border: 0; border-radius: 8px; background: var(--accent); color: #fff; cursor: pointer; }
button:disabled { opacity: 0.6; cursor: wait; }
button.ghost { background: transparent; color: var(--accent); }
button.danger { background: transparent; color: var(--danger); }
:focus-visible { outline: 3px solid var(--accent); outline-offset: 2px; }
.row { display: flex; gap: 8px; align-items: center; }
.list { list-style: none; padding: 0; display: grid; gap: var(--gap); }
.item { display: flex; justify-content: space-between; align-items: center; gap: var(--gap); flex-wrap: wrap; }
.error { color: var(--danger); margin: 0; }
'''
def go(e):
    GT = {"str": "string", "int": "int", "float": "float64", "bool": "bool"}
    fl = "\n".join(f'\t{a.capitalize()} {GT[t]} `json:"{a}"`' for a, t, r in e.fields)
    checks = []
    for a, t, r in e.fields:
        A = a.capitalize()
        if t == "str" and r:
            checks.append(f'\tif strings.TrimSpace(in.{A}) == "" {{\n\t\terrs["{a}"] = "required text"\n\t}}' + (f' else if !strings.Contains(in.{A}, "@") {{\n\t\terrs["{a}"] = "must contain @"\n\t}}' if a == "email" else ""))
        elif t in ("int", "float"):
            checks.append(f'\tif in.{A} < 0 {{\n\t\terrs["{a}"] = "must be 0 or more"\n\t}}')
    b, b2 = e.body(), e.body(True); bad = dict(b); bad[e.first] = ""
    f = {}
    f["go.mod"] = f"module example.com/{e.name}api\n\ngo 1.22\n"
    f["store.go"] = f'''package main

import (
	"sort"
	"sync"
)

// {e.Name}Input is what clients send; {e.Name} is what we store and return.
type {e.Name}Input struct {{
{fl}
}}

type {e.Name} struct {{
	ID int `json:"id"`
	{e.Name}Input
}}

// Store keeps {e.plural} in memory. A mutex makes it safe when many requests run at once.
type Store struct {{
	mu     sync.RWMutex
	items  map[int]{e.Name}
	nextID int
}}

func NewStore() *Store {{ return &Store{{items: map[int]{e.Name}{{}}, nextID: 1}} }}

func (s *Store) List() []{e.Name} {{
	s.mu.RLock()
	defer s.mu.RUnlock()
	out := make([]{e.Name}, 0, len(s.items))
	for _, it := range s.items {{
		out = append(out, it)
	}}
	sort.Slice(out, func(i, j int) bool {{ return out[i].ID < out[j].ID }})
	return out
}}

func (s *Store) Get(id int) ({e.Name}, bool) {{
	s.mu.RLock()
	defer s.mu.RUnlock()
	it, ok := s.items[id]
	return it, ok
}}

func (s *Store) Create(in {e.Name}Input) {e.Name} {{
	s.mu.Lock()
	defer s.mu.Unlock()
	it := {e.Name}{{ID: s.nextID, {e.Name}Input: in}}
	s.items[it.ID] = it
	s.nextID++
	return it
}}

func (s *Store) Update(id int, in {e.Name}Input) ({e.Name}, bool) {{
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, ok := s.items[id]; !ok {{
		return {e.Name}{{}}, false
	}}
	it := {e.Name}{{ID: id, {e.Name}Input: in}}
	s.items[id] = it
	return it, true
}}

func (s *Store) Delete(id int) bool {{
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, ok := s.items[id]; !ok {{
		return false
	}}
	delete(s.items, id)
	return true
}}
'''
    f["handlers.go"] = f'''package main

import (
	"encoding/json"
	"net/http"
	"strconv"
	"strings"
)

func writeJSON(w http.ResponseWriter, status int, v any) {{
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}}

func validate(in {e.Name}Input) map[string]string {{
	errs := map[string]string{{}}
{chr(10).join(checks)}
	return errs
}}

func decode(w http.ResponseWriter, r *http.Request) ({e.Name}Input, bool) {{
	var in {e.Name}Input
	dec := json.NewDecoder(http.MaxBytesReader(w, r.Body, 1<<20))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&in); err != nil {{
		writeJSON(w, http.StatusBadRequest, map[string]string{{"error": "invalid JSON"}})
		return in, false
	}}
	if errs := validate(in); len(errs) > 0 {{
		writeJSON(w, http.StatusBadRequest, map[string]any{{"errors": errs}})
		return in, false
	}}
	return in, true
}}

// NewRouter uses Go 1.22 method patterns like "GET /api/{e.plural}/{{id}}", so no router library is needed.
func NewRouter(s *Store) http.Handler {{
	mux := http.NewServeMux()
	mux.HandleFunc("GET /health", func(w http.ResponseWriter, r *http.Request) {{
		writeJSON(w, 200, map[string]string{{"status": "ok"}})
	}})
	mux.HandleFunc("GET /api/{e.plural}", func(w http.ResponseWriter, r *http.Request) {{
		writeJSON(w, 200, s.List())
	}})
	mux.HandleFunc("GET /api/{e.plural}/{{id}}", func(w http.ResponseWriter, r *http.Request) {{
		id, _ := strconv.Atoi(r.PathValue("id"))
		if it, ok := s.Get(id); ok {{
			writeJSON(w, 200, it)
			return
		}}
		writeJSON(w, 404, map[string]string{{"error": "{e.name} not found"}})
	}})
	mux.HandleFunc("POST /api/{e.plural}", func(w http.ResponseWriter, r *http.Request) {{
		if in, ok := decode(w, r); ok {{
			writeJSON(w, 201, s.Create(in))
		}}
	}})
	mux.HandleFunc("PUT /api/{e.plural}/{{id}}", func(w http.ResponseWriter, r *http.Request) {{
		id, _ := strconv.Atoi(r.PathValue("id"))
		in, ok := decode(w, r)
		if !ok {{
			return
		}}
		if it, found := s.Update(id, in); found {{
			writeJSON(w, 200, it)
			return
		}}
		writeJSON(w, 404, map[string]string{{"error": "{e.name} not found"}})
	}})
	mux.HandleFunc("DELETE /api/{e.plural}/{{id}}", func(w http.ResponseWriter, r *http.Request) {{
		id, _ := strconv.Atoi(r.PathValue("id"))
		if s.Delete(id) {{
			w.WriteHeader(http.StatusNoContent)
			return
		}}
		writeJSON(w, 404, map[string]string{{"error": "{e.name} not found"}})
	}})
	return mux
}}

var _ = strings.TrimSpace
'''
    f["main.go"] = '''package main

import (
	"context"
	"log"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"
)

func main() {
	port := os.Getenv("PORT")
	if port == "" {
		port = "8080"
	}
	srv := &http.Server{
		Addr:              ":" + port,
		Handler:           NewRouter(NewStore()),
		ReadHeaderTimeout: 5 * time.Second, // stops slow-client attacks
	}
	go func() {
		log.Printf("listening on :%s", port)
		if err := srv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
			log.Fatal(err)
		}
	}()
	stop := make(chan os.Signal, 1)
	signal.Notify(stop, syscall.SIGINT, syscall.SIGTERM)
	<-stop
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	_ = srv.Shutdown(ctx) // finish open requests, then exit
}
'''
    f["handlers_test.go"] = f'''package main

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func do(t *testing.T, h http.Handler, method, path, body string) *httptest.ResponseRecorder {{
	t.Helper()
	req := httptest.NewRequest(method, path, strings.NewReader(body))
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	return rec
}}

const good = `{json.dumps(b)}`
const changed = `{json.dumps(b2)}`
const bad = `{json.dumps(bad)}`

func TestCRUD(t *testing.T) {{
	h := NewRouter(NewStore())
	rec := do(t, h, "POST", "/api/{e.plural}", good)
	if rec.Code != 201 {{
		t.Fatalf("create: got %d %s", rec.Code, rec.Body)
	}}
	var it {e.Name}
	_ = json.Unmarshal(rec.Body.Bytes(), &it)
	if it.ID != 1 {{
		t.Fatalf("id: got %d", it.ID)
	}}
	if rec = do(t, h, "PUT", "/api/{e.plural}/1", changed); rec.Code != 200 {{
		t.Fatalf("update: got %d", rec.Code)
	}}
	if rec = do(t, h, "DELETE", "/api/{e.plural}/1", ""); rec.Code != 204 {{
		t.Fatalf("delete: got %d", rec.Code)
	}}
	if rec = do(t, h, "GET", "/api/{e.plural}/1", ""); rec.Code != 404 {{
		t.Fatalf("get after delete: got %d", rec.Code)
	}}
}}

func TestBadInput(t *testing.T) {{
	h := NewRouter(NewStore())
	for _, body := range []string{{bad, "{{oops", `{{"unknown": 1}}`}} {{
		if rec := do(t, h, "POST", "/api/{e.plural}", body); rec.Code != 400 {{
			t.Fatalf("body %q: got %d", body, rec.Code)
		}}
	}}
}}
'''
    f["Dockerfile"] = "FROM golang:1.22-alpine AS build\nWORKDIR /src\nCOPY . .\nRUN CGO_ENABLED=0 go build -ldflags='-s -w' -o /app .\n\nFROM gcr.io/distroless/static-debian12:nonroot\nCOPY --from=build /app /app\nEXPOSE 8080\nENTRYPOINT [\"/app\"]\n"
    return dict(stack="Go · net/http (Go 1.22 routing) · no dependencies · go test", lang="go", files=f, test="go vet ./... && go test ./...",
        offline_test="export GOFLAGS=-mod=mod GOCACHE=/root/.gocache; go vet ./... && go test ./...", run="go run .",
        order=["store.go","handlers.go","main.go","handlers_test.go","go.mod","Dockerfile"],
        why={"store.go":"Embedding the input struct inside the stored struct reuses the fields. A sync.RWMutex makes the map safe when many requests run at the same time.",
             "handlers.go":"Go 1.22 routing patterns need no router library. Input is size-limited, unknown fields are rejected, and every field is validated.",
             "main.go":"A server with timeouts and graceful shutdown on SIGTERM, reading PORT from the environment.",
             "handlers_test.go":"httptest runs the router without a network, covering the whole CRUD cycle and bad input.",
             "Dockerfile":"Builds a static binary, then ships it in a tiny distroless image that runs as non-root."})
def sql(e):
    from st_python import sql_schema
    b = e.body(); b2 = e.body(True)
    def v(x): return ("1" if x else "0") if isinstance(x, bool) else (f"'{x}'" if isinstance(x, str) else str(x))
    names = [f for f, _, _ in e.fields]
    num = next((f for f, t, _ in e.fields if t in ("int", "float")), None)
    f = {}
    checks = []
    for a, t, r in e.fields:
        if t == "str" and r: checks.append(f"CHECK (length(trim({a})) > 0)")
        elif t in ("int", "float"): checks.append(f"CHECK ({a} >= 0)")
        elif t == "bool": checks.append(f"CHECK ({a} IN (0, 1))")
    schema = sql_schema(e).replace("\n);", ",\n    created_at TEXT NOT NULL DEFAULT (datetime('now')),\n    " + ",\n    ".join(checks) + "\n);")
    f["migrations/001_create.sql"] = f"-- {e.Plural}: rules live in the database too, so no bad row can get in from any app.\nBEGIN;\n{schema}\nCREATE INDEX IF NOT EXISTS idx_{e.plural}_{e.first} ON {e.plural}({e.first});\nCOMMIT;\n"
    f["seed.sql"] = f"INSERT INTO {e.plural} ({', '.join(names)}) VALUES\n  ({', '.join(v(b[n]) for n in names)}),\n  ({', '.join(v(b2[n]) for n in names)});\n"
    q = [f"-- All {e.plural}, newest first\nSELECT * FROM {e.plural} ORDER BY created_at DESC, id DESC;",
         f"-- Search by {e.first} (use a bound parameter in apps, never string concatenation)\nSELECT id, {e.first} FROM {e.plural} WHERE {e.first} LIKE '%' || 'Sample' || '%';"]
    if num: q.append(f"-- Summary numbers\nSELECT COUNT(*) AS total, SUM({num}) AS sum_{num}, ROUND(AVG({num}), 2) AS avg_{num}, MAX({num}) AS max_{num} FROM {e.plural};")
    f["queries.sql"] = "\n\n".join(q) + "\n"
    f["test.sh"] = f'''#!/bin/sh
set -e
rm -f test.db
sqlite3 test.db < migrations/001_create.sql
sqlite3 test.db < seed.sql
[ "$(sqlite3 test.db 'SELECT COUNT(*) FROM {e.plural}')" = "2" ]
sqlite3 test.db < queries.sql > /dev/null
# the database must refuse a bad row
if sqlite3 test.db "INSERT INTO {e.plural} ({', '.join(names)}) VALUES ({', '.join("''" if n == e.first else v(b[n]) for n in names)})" 2>/dev/null; then echo "bad row accepted"; exit 1; fi
echo ok
'''
    return dict(stack="SQL · SQLite · migrations · CHECK constraints · indexes", lang="sql", files=f, test="sh test.sh", offline_test="sh test.sh", run="sqlite3 app.db < migrations/001_create.sql",
        order=["migrations/001_create.sql","seed.sql","queries.sql","test.sh"],
        why={"migrations/001_create.sql":"A numbered migration inside a transaction. CHECK constraints repeat the app's rules inside the database, and an index makes searches fast.",
             "seed.sql":"Sample rows so developers and tests start with real data.",
             "queries.sql":"Report queries: ordering, search and summary numbers with COUNT/SUM/AVG/MAX.",
             "test.sh":"Builds a fresh database, loads seed data, runs every query and proves a bad row is refused."})
