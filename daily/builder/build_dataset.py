import json, random, hashlib
from common import all_entities, rules
import st_python, st_node, st_more
STACKS = [("fastapi", st_python.fastapi), ("flask", st_python.flask), ("express", st_node.express), ("express_ts", st_node.express_ts),
          ("react", st_more.react), ("go", st_more.go), ("sql", st_more.sql)]
FENCE = {"py": "python", "js": "javascript", "ts": "typescript", "tsx": "tsx", "go": "go", "sql": "sql", "css": "css", "html": "html",
         "json": "json", "yml": "yaml", "sh": "bash", "txt": "text", "ini": "ini", "mod": "go"}
def fence(p): 
    base = p.rsplit("/", 1)[-1]
    if base == "Dockerfile": return "dockerfile"
    return FENCE.get(base.rsplit(".", 1)[-1], "text")
def tree(files): return "\n".join(sorted(files))
def deploy(key, e):
    if key == "react":
        return ("DEPLOY: `npm run build` makes static files in dist/. Host them on Vercel, Netlify, AWS S3 + CloudFront or Firebase Hosting. "
                "Set VITE_API_URL to the live API address at build time, and add the site's address to the API's allowed CORS origins.")
    if key == "sql":
        return "DEPLOY: run the migrations in order on the real database (SQLite file, or the same SQL on PostgreSQL such as AWS RDS or Cloud SQL) before the new app version starts."
    return ("DEPLOY: build the Docker image, push it to a registry, then run it on Google Cloud Run (`gcloud run deploy --source .`), "
            "AWS App Runner or ECS, Azure Container Apps, Fly.io or Render. Each platform sets PORT and sends SIGTERM on shutdown, which the app already handles. "
            "Keep secrets (database URLs, keys) in the platform's secret manager, never in the code.")
ASK_PLAN = ["Build a production-ready {p} using {s}.", "I want {p}. Use {s}. Plan it like a senior engineer, then tell me every file.",
            "Create {p} ({s}). It must be production grade: validation, tests, Docker, CI.", "Design the project structure for {p} with {s} and explain how you will build it."]
ASK_FILE = ["Project: {p} ({s}).\nFiles:\n{t}\n\nWrite `{f}` in full and explain why it is built this way.",
            "We are building {p} with {s}. The project has these files:\n{t}\n\nNow write the complete `{f}`.",
            "Next file for the {s} project ({p}): `{f}`. Files in the project:\n{t}\n\nGive the full code, then the reason for each design choice."]
def plan(key, e, pr):
    f = pr["files"]
    lines = ["TEAM PLAN", f"Product Manager: the user needs {e.purpose}. They must be able to create, list, view, edit and delete {e.plural}. Rules:"]
    lines += [f"- {r}" for r in rules(e)]
    lines += ["- every error gets a clear message and the right HTTP status (400/422 bad input, 404 missing, 201 created, 204 deleted)" if key not in ("react", "sql") else
              ("- the page shows loading, error and empty states, and works on phones" if key == "react" else "- the database itself refuses bad rows")]
    lines += [f"Architect: {pr['stack']}. Files:", "```text", tree(f), "```"]
    lines += [f"- `{p}`: {w}" for p, w in pr["why"].items()]
    lines += ["Engineer: I write the files in this order, because each one only uses files written before it: " + ", ".join(f"`{p}`" for p in pr["order"]) + "."]
    lines += [f"QA: the tests run with `{pr['test']}`. They check the full create, read, update, delete cycle, bad input and missing items." if key not in ("react",)
              else f"QA: `{pr['test']}` type-checks every file and makes the production build; then I test loading, empty, error, add, edit and delete by hand against the running API."]
    lines += [f"RUN LOCALLY: `{pr['run']}`", deploy(key, e), "LESSON LEARNED: plan the rules and files first, build from the data layer outwards, and prove it works with tests before deploying."]
    return "\n".join(lines)
def main():
    out = []; pid = 0
    for e in all_entities():
        for key, gen in STACKS:
            pr = gen(e); pid += 1; p = e.purpose; s = pr["stack"]; t = tree(pr["files"])
            h = int(hashlib.md5(f"{e.name}{key}".encode()).hexdigest(), 16)
            for k in range(2):
                out.append({"kind": "plan", "stack": key, "u": ASK_PLAN[(h + k) % len(ASK_PLAN)].format(p=p, s=s), "a": plan(key, e, pr)})
            for fpath in pr["files"]:
                code = pr["files"][fpath]
                if not code.strip(): continue
                why = pr["why"].get(fpath, "A supporting file the project needs to install, build or run.")
                for k in range(2 if fpath in pr["why"] else 1):
                    out.append({"kind": "file", "stack": key, "u": ASK_FILE[(h + k) % len(ASK_FILE)].format(p=p, s=s, t=t, f=fpath),
                                "a": f"### {fpath}\n```{fence(fpath)}\n{code.rstrip()}\n```\n\nWHY: {why}"})
            whole = "\n\n".join(f"### {fp}\n```{fence(fp)}\n{c.rstrip()}\n```" for fp, c in pr["files"].items() if c.strip())
            if len(whole) < 7000:
                out.append({"kind": "whole", "stack": key, "u": f"Write every file of {p} using {s}. Put each file under a ### path heading.",
                            "a": plan(key, e, pr) + "\n\nFILES\n\n" + whole + f"\n\nCHECK: `{pr['test']}` passes."})
            out.append({"kind": "howto", "stack": key, "u": f"How did you build the {s} version of {p}? Teach me step by step.",
                        "a": "\n".join(f"{i+1}. `{fp}`: {pr['why'].get(fp, 'supporting file')}" for i, fp in enumerate(pr["order"])) +
                             f"\n{len(pr['order'])+1}. Run `{pr['test']}` and fix anything that fails before moving on.\n{len(pr['order'])+2}. {deploy(key, e)}"})
        fa, rx = st_python.fastapi(e), st_more.react(e)
        out.append({"kind": "fullstack", "stack": "react+fastapi", "u": f"Connect a React frontend to a FastAPI backend for {e.purpose}. How do the two talk to each other in development and production?",
                    "a": f"The backend exposes /api/{e.plural} (see `app/main.py`). The frontend calls it only through `src/api.ts`, whose address comes from VITE_API_URL.\n"
                         f"1. Development: run `uvicorn app.main:app --reload` (port 8000) and `npm run dev` (port 5173). The API allows http://localhost:5173 through CORS_ORIGINS, so the browser may call it.\n"
                         f"2. Production: deploy the API container (for example Cloud Run or AWS App Runner), then build the frontend with VITE_API_URL set to the API address, host dist/ (Vercel, Netlify, S3 + CloudFront), and set CORS_ORIGINS on the API to the site's address.\n"
                         f"3. Both sides share the same field names ({', '.join(f for f, _, _ in e.fields)}), typed in `app/schemas.py` and `src/types.ts`.\n"
                         f"4. Errors travel as JSON (`detail` from FastAPI), and `src/api.ts` turns them into the message the form shows.\n"
                         "LESSON LEARNED: keep one API client file and one source of truth for field names, and configure addresses with environment variables, never hard-coded."})
    print(len(out), "lessons from", pid, "verified projects")
    with open("builder_lessons.jsonl", "w") as f:
        for x in out: f.write(json.dumps(x) + "\n")
main()
