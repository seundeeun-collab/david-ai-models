from common import lit
PYT = {"str": "str", "int": "int", "float": "float", "bool": "bool"}
SQLT = {"str": "TEXT", "int": "INTEGER", "float": "REAL", "bool": "INTEGER"}
def sql_schema(e):
    cols = ",\n    ".join(f"{f} {SQLT[t]} NOT NULL" + (" DEFAULT ''" if t == "str" and not r else "") for f, t, r in e.fields)
    return f"CREATE TABLE IF NOT EXISTS {e.plural} (\n    id INTEGER PRIMARY KEY AUTOINCREMENT,\n    {cols}\n);"
def repo_py(e):
    names = [f for f, _, _ in e.fields]; cols = ", ".join(names); qs = ", ".join("?" for _ in names)
    sets = ", ".join(f"{f} = ?" for f in names)
    bools = [f for f, t, _ in e.fields if t == "bool"]
    conv = "".join(f"\n        d[\"{b}\"] = bool(d[\"{b}\"])" for b in bools)
    return f'''"""Data access for {e.plural}: every SQL query lives here, so the web layer never writes SQL."""
import sqlite3
from contextlib import closing

SCHEMA = """{sql_schema(e)}"""

class {e.Name}Repository:
    def __init__(self, path: str):
        self.path = path
        with closing(self._conn()) as c, c:
            c.execute(SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        return conn

    @staticmethod
    def _row(row):
        if row is None:
            return None
        d = dict(row){conv}
        return d

    def list(self):
        with closing(self._conn()) as c:
            return [self._row(r) for r in c.execute("SELECT * FROM {e.plural} ORDER BY id")]

    def get(self, item_id: int):
        with closing(self._conn()) as c:
            return self._row(c.execute("SELECT * FROM {e.plural} WHERE id = ?", (item_id,)).fetchone())

    def create(self, data: dict):
        with closing(self._conn()) as c, c:
            cur = c.execute("INSERT INTO {e.plural} ({cols}) VALUES ({qs})", ({", ".join(f'data["{f}"]' for f in names)},))
            new_id = cur.lastrowid
        return self.get(new_id)

    def update(self, item_id: int, data: dict):
        with closing(self._conn()) as c, c:
            cur = c.execute("UPDATE {e.plural} SET {sets} WHERE id = ?", ({", ".join(f'data["{f}"]' for f in names)}, item_id))
            if cur.rowcount == 0:
                return None
        return self.get(item_id)

    def delete(self, item_id: int) -> bool:
        with closing(self._conn()) as c, c:
            return c.execute("DELETE FROM {e.plural} WHERE id = ?", (item_id,)).rowcount > 0
'''
def pyd_fields(e):
    out = []
    for f, t, r in e.fields:
        if t == "str" and r: out.append(f"    {f}: str = Field(min_length=1, max_length=200)" + ("\n\n    @field_validator(\"email\")\n    @classmethod\n    def email_has_at(cls, v: str) -> str:\n        if \"@\" not in v:\n            raise ValueError(\"email must contain @\")\n        return v.strip()" if f == "email" else ""))
        elif t == "str": out.append(f"    {f}: str = Field(default=\"\", max_length=500)")
        elif t in ("int", "float"): out.append(f"    {f}: {PYT[t]} = Field(ge=0)")
        else: out.append(f"    {f}: bool")
    # email validator must come after fields: move validators to end
    plain = [x.split("\n\n")[0] for x in out]; vals = [x.split("\n\n", 1)[1] for x in out if "\n\n" in x]
    return "\n".join(plain) + ("\n\n" + "\n\n".join(vals) if vals else "")
def tests_py(e, style):
    b, b2 = e.body(), e.body(True)
    bl = "{" + ", ".join(f'"{k}": {lit(v, "py")}' for k, v in b.items()) + "}"
    b2l = "{" + ", ".join(f'"{k}": {lit(v, "py")}' for k, v in b2.items()) + "}"
    bad = dict(b); bad[e.first] = ""
    badl = "{" + ", ".join(f'"{k}": {lit(v, "py")}' for k, v in bad.items()) + "}"
    if style == "fastapi":
        head = "from fastapi.testclient import TestClient\nfrom app.main import create_app\n\n\ndef make_client(tmp_path):\n    return TestClient(create_app(str(tmp_path / \"test.db\")))\n"
        bad_code = 422; js = "json="
    else:
        head = "from app import create_app\n\n\ndef make_client(tmp_path):\n    app = create_app(str(tmp_path / \"test.db\"))\n    app.testing = True\n    return app.test_client()\n"
        bad_code = 400; js = "json="
    j = "r.json()" if style == "fastapi" else "r.get_json()"
    return f'''{head}
GOOD = {bl}
CHANGED = {b2l}
BAD = {badl}


def test_full_crud(tmp_path):
    c = make_client(tmp_path)
    r = c.post("/api/{e.plural}", {js}GOOD)
    assert r.status_code == 201
    item = {j}
    assert item["id"] == 1 and item["{e.first}"] == GOOD["{e.first}"]
    assert len(c.get("/api/{e.plural}").{"json()" if style == "fastapi" else "get_json()"}) == 1
    r = c.put(f"/api/{e.plural}/{{item['id']}}", {js}CHANGED)
    assert r.status_code == 200 and {j}["{e.first}"] == CHANGED["{e.first}"]
    assert c.delete(f"/api/{e.plural}/{{item['id']}}").status_code == 204
    assert c.get(f"/api/{e.plural}/{{item['id']}}").status_code == 404


def test_rejects_bad_input(tmp_path):
    c = make_client(tmp_path)
    assert c.post("/api/{e.plural}", {js}BAD).status_code == {bad_code}
    assert c.get("/api/{e.plural}").{"json()" if style == "fastapi" else "get_json()"} == []


def test_missing_item_is_404(tmp_path):
    c = make_client(tmp_path)
    assert c.put("/api/{e.plural}/99", {js}GOOD).status_code == 404
    assert c.delete("/api/{e.plural}/99").status_code == 404


def test_health(tmp_path):
    assert make_client(tmp_path).get("/health").status_code == 200
'''
def docker_py(cmd, port=8000):
    return f'''FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN useradd --create-home appuser && mkdir -p /data && chown appuser /data
USER appuser
ENV DB_PATH=/data/app.db
EXPOSE {port}
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:{port}/health')"
CMD {cmd}
'''
CI_PY = '''name: ci
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - run: pip install -r requirements.txt
      - run: pytest -q
'''
def fastapi(e):
    f = {}
    f["app/__init__.py"] = ""
    f["app/repository.py"] = repo_py(e)
    f["app/schemas.py"] = f'''"""Input rules: FastAPI rejects bad input with 422 before our code runs."""
from pydantic import BaseModel, Field, field_validator


class {e.Name}In(BaseModel):
{pyd_fields(e)}


class {e.Name}Out({e.Name}In):
    id: int
'''
    f["app/main.py"] = f'''"""{e.Name} API: FastAPI + SQLite. Run: uvicorn app.main:app --reload"""
import os
from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware

from .repository import {e.Name}Repository
from .schemas import {e.Name}In, {e.Name}Out


def create_app(db_path: str | None = None) -> FastAPI:
    repo = {e.Name}Repository(db_path or os.environ.get("DB_PATH", "app.db"))
    app = FastAPI(title="{e.Name} API", version="1.0.0")
    origins = os.environ.get("CORS_ORIGINS", "http://localhost:5173").split(",")
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["*"], allow_headers=["*"])

    @app.get("/health")
    def health():
        return {{"status": "ok"}}

    @app.get("/api/{e.plural}", response_model=list[{e.Name}Out])
    def list_{e.plural}():
        return repo.list()

    @app.get("/api/{e.plural}/{{item_id}}", response_model={e.Name}Out)
    def get_{e.name}(item_id: int):
        item = repo.get(item_id)
        if item is None:
            raise HTTPException(status_code=404, detail="{e.name} not found")
        return item

    @app.post("/api/{e.plural}", response_model={e.Name}Out, status_code=201)
    def create_{e.name}(body: {e.Name}In):
        return repo.create(body.model_dump())

    @app.put("/api/{e.plural}/{{item_id}}", response_model={e.Name}Out)
    def update_{e.name}(item_id: int, body: {e.Name}In):
        item = repo.update(item_id, body.model_dump())
        if item is None:
            raise HTTPException(status_code=404, detail="{e.name} not found")
        return item

    @app.delete("/api/{e.plural}/{{item_id}}", status_code=204)
    def delete_{e.name}(item_id: int):
        if not repo.delete(item_id):
            raise HTTPException(status_code=404, detail="{e.name} not found")
        return Response(status_code=204)

    return app


app = create_app()
'''
    f["tests/test_api.py"] = tests_py(e, "fastapi")
    f["requirements.txt"] = "fastapi==0.115.6\nuvicorn[standard]==0.34.0\nhttpx==0.28.1\npytest==8.3.4\n"
    f["Dockerfile"] = docker_py('["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]')
    f[".github/workflows/ci.yml"] = CI_PY
    f["pytest.ini"] = "[pytest]\npythonpath = .\n"
    return dict(stack="Python · FastAPI · SQLite · pytest", lang="python", files=f,
        test="pip install -q -r requirements.txt >/dev/null 2>&1; python -m pytest -q", offline_test="python -m pytest -q",
        run="uvicorn app.main:app --reload", order=["app/repository.py","app/schemas.py","app/main.py","tests/test_api.py","requirements.txt","Dockerfile",".github/workflows/ci.yml"],
        why={"app/repository.py":"All SQL lives in one class. Queries use ? placeholders, so user input can never change the SQL (no SQL injection).",
             "app/schemas.py":"Pydantic models are the input rules. FastAPI checks every request against them and answers 422 on bad input.",
             "app/main.py":"create_app() builds the app from a database path, so tests can use a fresh temporary database. Each route maps one HTTP verb to one repository call and returns the right status code (201, 204, 404).",
             "tests/test_api.py":"Tests cover the full create/read/update/delete cycle, bad input and missing items, using a temporary database.",
             "Dockerfile":"A slim image that runs as a non-root user, keeps the database in /data and has a health check.",
             ".github/workflows/ci.yml":"CI runs the tests on every push, so broken code never reaches production."})
def flask(e):
    f = {}
    checks = []
    for fn, t, r in e.fields:
        if t == "str" and r:
            checks.append(f'    if not isinstance(data.get("{fn}"), str) or not data["{fn}"].strip():\n        errors["{fn}"] = "required text"' + (f'\n    elif "@" not in data["{fn}"]:\n        errors["{fn}"] = "must contain @"' if fn == "email" else ""))
        elif t == "str":
            checks.append(f'    if not isinstance(data.get("{fn}", ""), str):\n        errors["{fn}"] = "must be text"')
        elif t == "int":
            checks.append(f'    if isinstance(data.get("{fn}"), bool) or not isinstance(data.get("{fn}"), int) or data["{fn}"] < 0:\n        errors["{fn}"] = "must be a whole number 0 or more"')
        elif t == "float":
            checks.append(f'    if isinstance(data.get("{fn}"), bool) or not isinstance(data.get("{fn}"), (int, float)) or data["{fn}"] < 0:\n        errors["{fn}"] = "must be a number 0 or more"')
        else:
            checks.append(f'    if not isinstance(data.get("{fn}"), bool):\n        errors["{fn}"] = "must be true or false"')
    clean = ", ".join(f'"{fn}": data.get("{fn}", "")' if (t == "str" and not r) else (f'"{fn}": float(data["{fn}"])' if t == "float" else f'"{fn}": data["{fn}"]') for fn, t, r in e.fields)
    f["app/__init__.py"] = f'''"""{e.Name} API: Flask + SQLite. Run: flask --app app run --debug"""
import os
from flask import Flask, jsonify, request

from .repository import {e.Name}Repository
from .validation import validate


def create_app(db_path: str | None = None) -> Flask:
    app = Flask(__name__)
    repo = {e.Name}Repository(db_path or os.environ.get("DB_PATH", "app.db"))

    @app.get("/health")
    def health():
        return {{"status": "ok"}}

    @app.get("/api/{e.plural}")
    def list_{e.plural}():
        return jsonify(repo.list())

    @app.get("/api/{e.plural}/<int:item_id>")
    def get_{e.name}(item_id):
        item = repo.get(item_id)
        return (jsonify(item), 200) if item else ({{"error": "{e.name} not found"}}, 404)

    @app.post("/api/{e.plural}")
    def create_{e.name}():
        data, errors = validate(request.get_json(silent=True))
        if errors:
            return {{"errors": errors}}, 400
        return jsonify(repo.create(data)), 201

    @app.put("/api/{e.plural}/<int:item_id>")
    def update_{e.name}(item_id):
        data, errors = validate(request.get_json(silent=True))
        if errors:
            return {{"errors": errors}}, 400
        item = repo.update(item_id, data)
        return (jsonify(item), 200) if item else ({{"error": "{e.name} not found"}}, 404)

    @app.delete("/api/{e.plural}/<int:item_id>")
    def delete_{e.name}(item_id):
        return ("", 204) if repo.delete(item_id) else ({{"error": "{e.name} not found"}}, 404)

    @app.after_request
    def security_headers(resp):
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["X-Frame-Options"] = "DENY"
        return resp

    return app
'''
    f["app/repository.py"] = repo_py(e)
    f["app/validation.py"] = f'''"""Checks a JSON body. Returns (clean_data, errors); errors is empty when the body is valid."""


def validate(data):
    if not isinstance(data, dict):
        return None, {{"body": "send a JSON object"}}
    errors = {{}}
{chr(10).join(checks)}
    if errors:
        return None, errors
    return {{{clean}}}, {{}}
'''
    f["tests/test_api.py"] = tests_py(e, "flask")
    f["requirements.txt"] = "flask==3.1.0\ngunicorn==23.0.0\npytest==8.3.4\n"
    f["Dockerfile"] = docker_py('["gunicorn", "-w", "2", "-b", "0.0.0.0:8000", "app:create_app()"]')
    f[".github/workflows/ci.yml"] = CI_PY
    f["pytest.ini"] = "[pytest]\npythonpath = .\n"
    return dict(stack="Python · Flask · SQLite · pytest · gunicorn", lang="python", files=f,
        test="pip install -q -r requirements.txt >/dev/null 2>&1; python -m pytest -q", offline_test="python -m pytest -q", run="flask --app app run --debug",
        order=["app/repository.py","app/validation.py","app/__init__.py","tests/test_api.py","requirements.txt","Dockerfile",".github/workflows/ci.yml"],
        why={"app/repository.py":"All SQL lives in one class with ? placeholders, which blocks SQL injection.",
             "app/validation.py":"Flask does not check input for you, so validate() checks every field's type and range and returns clear error messages.",
             "app/__init__.py":"The app factory create_app() takes the database path (tests use a temporary one). Routes return 201/204/400/404 correctly and add security headers.",
             "tests/test_api.py":"Tests run the whole create/read/update/delete cycle, bad input and missing items.",
             "Dockerfile":"Runs under gunicorn (a production server, not the debug server) as a non-root user.",
             ".github/workflows/ci.yml":"CI runs the tests on every push."})
