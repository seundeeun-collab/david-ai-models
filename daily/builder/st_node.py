import json
from common import lit
def js_validate(e, ts=False):
    lines = []
    for f, t, r in e.fields:
        if t == "str" and r:
            lines.append(f'  if (typeof body.{f} !== "string" || body.{f}.trim() === "") errors.{f} = "required text";' + (f'\n  else if (!body.{f}.includes("@")) errors.{f} = "must contain @";' if f == "email" else ""))
        elif t == "str": lines.append(f'  if (body.{f} !== undefined && typeof body.{f} !== "string") errors.{f} = "must be text";')
        elif t == "int": lines.append(f'  if (!Number.isInteger(body.{f}) || body.{f} < 0) errors.{f} = "must be a whole number 0 or more";')
        elif t == "float": lines.append(f'  if (typeof body.{f} !== "number" || !Number.isFinite(body.{f}) || body.{f} < 0) errors.{f} = "must be a number 0 or more";')
        else: lines.append(f'  if (typeof body.{f} !== "boolean") errors.{f} = "must be true or false";')
    clean = ", ".join((f'{f}: body.{f} ?? ""' if (t == "str" and not r) else f"{f}: body.{f}") for f, t, r in e.fields)
    if ts:
        return f'''import type {{ {e.Name}Input }} from "./types.js";

export type Errors = Record<string, string>;

/** Checks a request body. Returns the clean input, or the list of errors. */
export function validate(body: any): {{ data?: {e.Name}Input; errors?: Errors }} {{
  if (!body || typeof body !== "object" || Array.isArray(body)) return {{ errors: {{ body: "send a JSON object" }} }};
  const errors: Errors = {{}};
{chr(10).join(lines)}
  if (Object.keys(errors).length) return {{ errors }};
  return {{ data: {{ {clean} }} }};
}}
'''
    return f'''/** Checks a request body. Returns {{ data }} when valid or {{ errors }} when not. */
export function validate(body) {{
  if (!body || typeof body !== "object" || Array.isArray(body)) return {{ errors: {{ body: "send a JSON object" }} }};
  const errors = {{}};
{chr(10).join(lines)}
  if (Object.keys(errors).length) return {{ errors }};
  return {{ data: {{ {clean} }} }};
}}
'''
def js_store(e, ts=False):
    T = (lambda s: s) if ts else (lambda s: "")
    return f'''import {{ readFileSync, writeFileSync, renameSync, existsSync }} from "node:fs";
{('import type { ' + e.Name + ', ' + e.Name + 'Input } from "./types.js";' + chr(10)) if ts else ""}
/** Keeps {e.plural} in memory and saves them to a JSON file after every change.
 *  Writes go to a temp file first, then rename, so a crash never leaves a half-written file. */
export class {e.Name}Store {{
{T(f"  private items: {e.Name}[] = [];{chr(10)}  private nextId = 1;{chr(10)}  constructor(private file: string | null) {{")}{"" if ts else "  constructor(file) {" + chr(10) + "    this.file = file;" + chr(10) + "    this.items = [];" + chr(10) + "    this.nextId = 1;"}
    if (file && existsSync(file)) {{
      const saved = JSON.parse(readFileSync(file, "utf8"));
      this.items = saved.items;
      this.nextId = saved.nextId;
    }}
  }}

  {T("private ")}save(){T(": void")} {{
    if (!this.file) return;
    const tmp = this.file + ".tmp";
    writeFileSync(tmp, JSON.stringify({{ items: this.items, nextId: this.nextId }}));
    renameSync(tmp, this.file);
  }}

  list(){T(f": {e.Name}[]")} {{
    return [...this.items];
  }}

  get(id{T(": number")}){T(f": {e.Name} | undefined")} {{
    return this.items.find((item) => item.id === id);
  }}

  create(data{T(f": {e.Name}Input")}){T(f": {e.Name}")} {{
    const item = {{ id: this.nextId++, ...data }};
    this.items.push(item);
    this.save();
    return item;
  }}

  update(id{T(": number")}, data{T(f": {e.Name}Input")}){T(f": {e.Name} | undefined")} {{
    const i = this.items.findIndex((item) => item.id === id);
    if (i === -1) return undefined;
    this.items[i] = {{ id, ...data }};
    this.save();
    return this.items[i];
  }}

  delete(id{T(": number")}){T(": boolean")} {{
    const before = this.items.length;
    this.items = this.items.filter((item) => item.id !== id);
    if (this.items.length === before) return false;
    this.save();
    return true;
  }}
}}
'''
def js_app(e, ts=False):
    T = (lambda s: s) if ts else (lambda s: "")
    return f'''import express{T(", { type Request, type Response, type NextFunction }")} from "express";
import helmet from "helmet";
import {{ {e.Name}Store }} from "./store.js";
import {{ validate }} from "./validate.js";

/** Builds the {e.Name} API. Pass a file path to save data, or null to keep it in memory (tests). */
export function createApp(file{T(": string | null")} = null) {{
  const store = new {e.Name}Store(file);
  const app = express();
  app.use(helmet());
  app.use(express.json({{ limit: "100kb" }}));

  app.get("/health", (_req, res) => res.json({{ status: "ok" }}));

  app.get("/api/{e.plural}", (_req, res) => res.json(store.list()));

  app.get("/api/{e.plural}/:id", (req, res) => {{
    const item = store.get(Number(req.params.id));
    if (!item) return res.status(404).json({{ error: "{e.name} not found" }});
    res.json(item);
  }});

  app.post("/api/{e.plural}", (req, res) => {{
    const {{ data, errors }} = validate(req.body);
    if (errors) return res.status(400).json({{ errors }});
    res.status(201).json(store.create(data{T("!")}));
  }});

  app.put("/api/{e.plural}/:id", (req, res) => {{
    const {{ data, errors }} = validate(req.body);
    if (errors) return res.status(400).json({{ errors }});
    const item = store.update(Number(req.params.id), data{T("!")});
    if (!item) return res.status(404).json({{ error: "{e.name} not found" }});
    res.json(item);
  }});

  app.delete("/api/{e.plural}/:id", (req, res) => {{
    if (!store.delete(Number(req.params.id))) return res.status(404).json({{ error: "{e.name} not found" }});
    res.status(204).end();
  }});

  // Bad JSON and unexpected errors: answer with JSON, never leak a stack trace.
  app.use((err{T(": any")}, _req{T(": Request")}, res{T(": Response")}, _next{T(": NextFunction")}) => {{
    const status = err.type === "entity.parse.failed" ? 400 : 500;
    if (status === 500) console.error(err);
    res.status(status).json({{ error: status === 400 ? "invalid JSON" : "server error" }});
  }});

  return app;
}}
'''
def js_server(ts=False):
    return '''import { createApp } from "./app.js";

const port = Number(process.env.PORT ?? 3000);
const server = createApp(process.env.DATA_FILE ?? "data.json").listen(port, () => {
  console.log(`API listening on http://localhost:${port}`);
});

// Finish open requests before stopping (Docker and cloud platforms send SIGTERM).
process.on("SIGTERM", () => server.close(() => process.exit(0)));
'''
def js_test(e, ts=False):
    b, b2 = e.body(), e.body(True); bad = dict(b); bad[e.first] = ""
    imp = "../dist/app.js" if ts else "../src/app.js"
    return f'''import {{ test, before, after }} from "node:test";
import assert from "node:assert/strict";
import {{ createApp }} from "{imp}";

const GOOD = {json.dumps(b)};
const CHANGED = {json.dumps(b2)};
const BAD = {json.dumps(bad)};
let server, base;

before(() => new Promise((done) => {{
  server = createApp(null).listen(0, () => {{
    base = `http://127.0.0.1:${{server.address().port}}`;
    done();
  }});
}}));
after(() => server.close());

const call = (method, path, body) => fetch(base + path, {{
  method,
  headers: {{ "content-type": "application/json" }},
  body: body ? JSON.stringify(body) : undefined,
}});

test("full create, read, update, delete", async () => {{
  let r = await call("POST", "/api/{e.plural}", GOOD);
  assert.equal(r.status, 201);
  const item = await r.json();
  assert.equal(item.{e.first}, GOOD.{e.first});
  assert.equal((await (await call("GET", "/api/{e.plural}")).json()).length, 1);
  r = await call("PUT", `/api/{e.plural}/${{item.id}}`, CHANGED);
  assert.equal(r.status, 200);
  assert.equal((await r.json()).{e.first}, CHANGED.{e.first});
  assert.equal((await call("DELETE", `/api/{e.plural}/${{item.id}}`)).status, 204);
  assert.equal((await call("GET", `/api/{e.plural}/${{item.id}}`)).status, 404);
}});

test("rejects bad input and bad JSON", async () => {{
  assert.equal((await call("POST", "/api/{e.plural}", BAD)).status, 400);
  const r = await fetch(base + "/api/{e.plural}", {{ method: "POST", headers: {{ "content-type": "application/json" }}, body: "{{oops" }});
  assert.equal(r.status, 400);
}});

test("missing item is 404", async () => {{
  assert.equal((await call("PUT", "/api/{e.plural}/999", GOOD)).status, 404);
  assert.equal((await call("DELETE", "/api/{e.plural}/999")).status, 404);
}});
'''
DOCKER_NODE = '''FROM node:22-alpine AS build
WORKDIR /app
COPY package*.json ./
RUN npm ci
COPY . .
{build}
FROM node:22-alpine
WORKDIR /app
ENV NODE_ENV=production
COPY package*.json ./
RUN npm ci --omit=dev
COPY --from=build /app/{src} ./{src}
USER node
EXPOSE 3000
CMD ["node", "{src}/server.js"]
'''
CI_NODE = '''name: ci
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-node@v4
        with:
          node-version: 22
          cache: npm
      - run: npm ci
      - run: npm test
'''
def express(e):
    f = {"src/validate.js": js_validate(e), "src/store.js": js_store(e), "src/app.js": js_app(e), "src/server.js": js_server(), "test/api.test.js": js_test(e)}
    f["package.json"] = json.dumps({"name": f"{e.name}-api", "version": "1.0.0", "private": True, "type": "module",
        "scripts": {"start": "node src/server.js", "dev": "node --watch src/server.js", "test": "node --test"},
        "dependencies": {"express": "^4.21.2", "helmet": "^8.0.0"}, "engines": {"node": ">=20"}}, indent=2) + "\n"
    f["Dockerfile"] = DOCKER_NODE.format(build="", src="src")
    f[".github/workflows/ci.yml"] = CI_NODE; f[".gitignore"] = "node_modules\ndata.json\n"
    return dict(stack="JavaScript · Node.js · Express · helmet · node:test", lang="javascript", files=f,
        test="npm install --silent && npm test", offline_test="ln -s /root/nm/node_modules node_modules && node --test", run="npm run dev",
        order=["src/validate.js","src/store.js","src/app.js","src/server.js","test/api.test.js","package.json","Dockerfile",".github/workflows/ci.yml"],
        why={"src/validate.js":"Express does not check input, so validate() checks each field's type and range and returns clear errors.",
             "src/store.js":"The store saves to a JSON file with write-then-rename, so a crash never corrupts the data. Swap it for a database later without touching the routes.",
             "src/app.js":"createApp() builds the app without starting it, so tests can start it on a random port. helmet adds security headers; a JSON size limit stops huge bodies; the error handler never leaks stack traces.",
             "src/server.js":"The only file that listens on a port. It reads PORT from the environment (cloud platforms set it) and shuts down cleanly on SIGTERM.",
             "test/api.test.js":"Uses Node's built-in test runner and fetch against a real running server.",
             "Dockerfile":"Installs only production packages and runs as the non-root node user.",
             ".github/workflows/ci.yml":"CI installs with npm ci and runs the tests on every push."})
def ts_types(e):
    TT = {"str": "string", "int": "number", "float": "number", "bool": "boolean"}
    fl = "\n".join(f"  {f}: {TT[t]};" for f, t, r in e.fields)
    return f"export interface {e.Name}Input {{\n{fl}\n}}\n\nexport interface {e.Name} extends {e.Name}Input {{\n  id: number;\n}}\n"
def express_ts(e):
    f = {"src/types.ts": ts_types(e), "src/validate.ts": js_validate(e, True), "src/store.ts": js_store(e, True), "src/app.ts": js_app(e, True), "src/server.ts": js_server(True), "test/api.test.js": js_test(e, True)}
    f["tsconfig.json"] = json.dumps({"compilerOptions": {"target": "ES2022", "module": "NodeNext", "moduleResolution": "NodeNext", "outDir": "dist", "rootDir": "src", "strict": True, "esModuleInterop": True, "skipLibCheck": True}, "include": ["src"]}, indent=2) + "\n"
    f["package.json"] = json.dumps({"name": f"{e.name}-api-ts", "version": "1.0.0", "private": True, "type": "module",
        "scripts": {"build": "tsc", "start": "node dist/server.js", "test": "tsc && node --test"},
        "dependencies": {"express": "^4.21.2", "helmet": "^8.0.0"}, "devDependencies": {"typescript": "^5.7.2", "@types/express": "^4.17.21", "@types/node": "^22.10.0"}}, indent=2) + "\n"
    f["Dockerfile"] = DOCKER_NODE.format(build="RUN npm run build\n", src="dist")
    f[".github/workflows/ci.yml"] = CI_NODE; f[".gitignore"] = "node_modules\ndist\ndata.json\n"
    return dict(stack="TypeScript · Node.js · Express · strict types · node:test", lang="typescript", files=f,
        test="npm install --silent && npm test", offline_test="ln -s /root/nm/node_modules node_modules && node node_modules/typescript/bin/tsc && node --test", run="npm run build && npm start",
        order=["src/types.ts","src/validate.ts","src/store.ts","src/app.ts","src/server.ts","test/api.test.js","tsconfig.json","package.json","Dockerfile"],
        why={"src/types.ts":"One interface for the input and one for the saved record (with id). Every other file imports these, so a wrong field name is a compile error.",
             "src/validate.ts":"Types only exist at compile time; requests arrive at runtime, so validate() still checks every field.",
             "src/store.ts":"A typed store that saves with write-then-rename so data is never half-written.",
             "src/app.ts":"createApp() wires helmet, a JSON size limit, the routes and a JSON error handler.",
             "src/server.ts":"Listens on PORT and shuts down cleanly on SIGTERM.",
             "test/api.test.js":"Tests the compiled app in dist/ with real HTTP calls.",
             "tsconfig.json":"strict mode catches null and type mistakes; NodeNext makes ES modules work in Node.",
             "Dockerfile":"Two stages: build TypeScript in the first, ship only dist/ and production packages in the second."})
