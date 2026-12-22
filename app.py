# /// script
# requires-python = ">=3.11"
# dependencies = ["starlette>=1.0,<2", "uvicorn", "httpx", "mcp==2.4.*"]
# ///
"""Local GUI harness for Muse Glimmer. Start with: uv run app.py"""
import argparse, asyncio, contextlib, inspect, json, os, re, secrets, shutil, signal, webbrowser
from pathlib import Path

import httpx, uvicorn
from mcp import ClientSession, StdioServerParameters, stdio_client
from mcp.client.stdio import get_default_environment
from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.responses import HTMLResponse, JSONResponse, StreamingResponse
from starlette.routing import Route

ROOT = Path(__file__).resolve().parent
CHATS = ROOT / "chats"
MCP_FILE = ROOT / "mcp.json"
TOKEN = secrets.token_urlsafe(32)
MAX_OUT = 12_000  # characters of tool output given to the model (about 20s of reading)

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--model", default="lmstudio-community/Muse-Glimmer-1.5-30B-MLX-4bit")
ap.add_argument("--port", type=int, default=8765)
ap.add_argument("--model-port", type=int, default=8080)
ap.add_argument("--workspace", type=Path, default=ROOT / "workspace", help="folder the file tools may use")
ap.add_argument("--no-browser", action="store_true")
args = ap.parse_args()
WORK = args.workspace.expanduser().resolve()
MODEL_URL = f"http://127.0.0.1:{args.model_port}"


# ---------- built-in tools ----------
def inside(path: str) -> Path:
    p = (WORK / path).resolve()
    if not p.is_relative_to(WORK):
        raise ValueError("Path is outside the workspace folder")
    return p


def clip(s: str) -> str:
    return s if len(s) <= MAX_OUT else s[:MAX_OUT] + f"\n[cut off: {len(s) - MAX_OUT} more characters]"


def list_files(path="."):
    base, out = inside(path), []
    for d, dirs, files in os.walk(base):
        dirs[:] = sorted(x for x in dirs if not x.startswith(".") and x not in ("node_modules", "__pycache__"))
        for f in sorted(files):
            out.append(str((Path(d) / f).relative_to(WORK)))
            if len(out) >= 300:
                return "\n".join(out) + "\n[stopped at 300 files]"
    return "\n".join(out) or "(no files)"


def read_file(path, start_line=1):
    lines = inside(path).read_text(errors="replace").splitlines(keepends=True)
    return clip("".join(lines[max(int(start_line), 1) - 1:])) or "(empty)"


def write_file(path, content):
    p = inside(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content)
    return f"Wrote {len(content)} characters to {path}"


def edit_file(path, old_text, new_text):
    p = inside(path)
    s = p.read_text()
    n = s.count(old_text) if old_text else 0
    if n != 1:
        raise ValueError(f"old_text must appear exactly once in the file; it appears {n} times")
    p.write_text(s.replace(old_text, new_text))
    return f"Edited {path}"


async def run_command(command):
    p = await asyncio.create_subprocess_shell(
        command, cwd=WORK, stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT, start_new_session=True)
    try:
        out, _ = await asyncio.wait_for(p.communicate(), 120)
    except (asyncio.TimeoutError, asyncio.CancelledError) as e:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(p.pid, signal.SIGKILL)
        if isinstance(e, asyncio.CancelledError):
            raise
        raise ValueError("Command stopped after 120 seconds")
    return clip(out.decode(errors="replace")) + f"\n[exit code {p.returncode}]"


def spec(fn, desc, ask, **props):
    optional = {"start_line"} | ({"path"} if fn is list_files else set())
    return fn, ask, {"name": fn.__name__, "description": desc, "parameters": {
        "type": "object", "properties": {k: {"type": t, "description": d} for k, (t, d) in props.items()},
        "required": [k for k in props if k not in optional]}}


P = ("string", "Path relative to the workspace")
BUILTIN = {s[2]["name"]: s for s in (
    spec(list_files, "List files in the workspace folder, recursively.", False, path=P),
    spec(read_file, "Read a text file in the workspace.", False, path=P,
         start_line=("integer", "First line to read, from 1")),
    spec(write_file, "Create or completely replace a text file in the workspace.", True, path=P,
         content=("string", "The full file content")),
    spec(edit_file, "Replace one exact piece of text in a workspace file.", True, path=P,
         old_text=("string", "Exact text to replace; must occur once"), new_text=("string", "Replacement text")),
    spec(run_command, "Run a shell command on the user's Mac, starting in the workspace folder.", True,
         command=("string", "The zsh/sh command")),
)}


# ---------- MCP ----------
class Server:
    """One MCP connection, opened and closed inside a single task."""

    def __init__(self, name, cfg):
        self.name, self.cfg, self.status, self.tools = name, cfg, "connecting", {}
        self.session, self.closing = None, asyncio.Event()
        self.task = asyncio.create_task(self.run())

    @contextlib.asynccontextmanager
    async def streams(self):
        c = self.cfg
        if "url" in c:
            async with create_mcp_http_client(headers=c.get("headers")) as h:
                async with streamable_http_client(c["url"], http_client=h) as s:
                    yield s
        else:
            env = {**get_default_environment(), "PATH": os.environ.get("PATH", ""), **c.get("env", {})}
            async with stdio_client(StdioServerParameters(command=c["command"], args=c.get("args", []), env=env)) as s:
                yield s

    async def run(self):
        try:
            async with self.streams() as s, ClientSession(s[0], s[1]) as session:
                await asyncio.wait_for(session.initialize(), 60)
                cursor = None
                while True:
                    r = await session.list_tools(cursor=cursor) if cursor else await session.list_tools()
                    for t in r.tools:
                        full = re.sub(r"[^A-Za-z0-9_-]", "_", f"{self.name}__{t.name}")[:64]
                        self.tools[full] = (t.name, {"name": full, "description": t.description or "",
                                                     "parameters": t.input_schema})
                    cursor = getattr(r, "next_cursor", None)
                    if not cursor:
                        break
                self.session, self.status = session, "connected"
                await self.closing.wait()
                self.status = "closed"
        except Exception as e:
            while isinstance(e, BaseExceptionGroup):
                e = e.exceptions[0]
            self.status = f"error: {type(e).__name__}: {e}"[:300]
        finally:
            self.session = None

    async def call(self, full, arguments):
        if not self.session:
            raise ValueError(f"MCP server {self.name} is not connected")
        r = await self.session.call_tool(self.tools[full][0], arguments, read_timeout_seconds=120)
        parts = [getattr(c, "text", None) or f"[{c.type} content not shown]" for c in getattr(r, "content", [])]
        text = clip("\n".join(parts) or json.dumps(getattr(r, "structured_content", None)))
        if getattr(r, "is_error", False):
            raise ValueError(text)
        return text

    async def close(self):
        self.closing.set()
        _, pending = await asyncio.wait([self.task], timeout=5)
        for t in pending:
            t.cancel()


servers: dict[str, Server] = {}
mcp_error = ""


async def load_mcp():
    global mcp_error
    await asyncio.gather(*(s.close() for s in servers.values()))
    servers.clear()
    mcp_error = ""
    try:
        cfg = json.loads(MCP_FILE.read_text()).get("mcpServers", {}) if MCP_FILE.exists() else {}
        for name, c in cfg.items():
            if not c.get("disabled"):
                servers[name] = Server(name, c)
    except (ValueError, AttributeError) as e:
        mcp_error = f"mcp.json could not be read: {e}"


# ---------- model server ----------
model_proc = None


async def ensure_model():
    """Use a model server that is already up; otherwise start one and own it."""
    global model_proc
    async with httpx.AsyncClient() as c:
        with contextlib.suppress(httpx.HTTPError):
            await c.get(MODEL_URL + "/v1/models", timeout=3)
            print(f"Using the model server already running on port {args.model_port}")
            return
    exe = shutil.which("mlx_vlm.server") or str(Path.home() / ".local/bin/mlx_vlm.server")
    log = open(ROOT / "model-server.log", "w")
    model_proc = await asyncio.create_subprocess_exec(
        exe, "--model", args.model, "--host", "127.0.0.1", "--port", str(args.model_port),
        stdout=log, stderr=log, start_new_session=True)
    print("Starting Glimmer (log: model-server.log)")


# ---------- web API ----------
def api(fn):
    async def wrapped(req):
        if not secrets.compare_digest(req.headers.get("x-token", ""), TOKEN):
            return JSONResponse({"error": "Reload the page: this app was restarted."}, 403)
        return await fn(req)
    return wrapped


async def index(req):
    nonce = secrets.token_urlsafe(16)
    html = (ROOT / "index.html").read_text().replace("__NONCE__", nonce).replace("__TOKEN__", TOKEN)
    return HTMLResponse(html, headers={
        "Cache-Control": "no-store", "X-Frame-Options": "DENY",
        "Content-Security-Policy": f"default-src 'none'; script-src 'nonce-{nonce}'; style-src 'unsafe-inline'; "
                                   "img-src data:; connect-src 'self'; base-uri 'none'; form-action 'none'"})


@api
async def tools(req):
    if req.method == "POST":
        await load_mcp()
    groups = [{"name": "Built in", "status": "connected",
               "tools": [{**s, "ask": ask, "once": n == "run_command"} for n, (_, ask, s) in BUILTIN.items()]}]
    groups += [{"name": s.name, "status": s.status, "tools": [{**t, "ask": True} for _, t in s.tools.values()]}
               for s in servers.values()]
    return JSONResponse({"groups": groups, "workspace": str(WORK), "mcp_file": str(MCP_FILE), "error": mcp_error})


@api
async def call_tool(req):
    b = await req.json()
    name, a = b["name"], b["arguments"]
    try:
        if name in BUILTIN:
            fn = BUILTIN[name][0]
            out = await fn(**a) if inspect.iscoroutinefunction(fn) else await asyncio.to_thread(fn, **a)
        else:
            srv = next((s for s in servers.values() if name in s.tools), None)
            if not srv:
                raise ValueError(f"Unknown tool: {name}")
            out = await srv.call(name, a)
        return JSONResponse({"ok": True, "output": out})
    except Exception as e:
        return JSONResponse({"ok": False, "output": f"Error: {type(e).__name__}: {e}"})


@api
async def chat(req):
    body = {**await req.json(), "model": args.model, "stream": True, "stream_options": {"include_usage": True}}

    def event(**k):
        return f"data: {json.dumps(k)}\n\n"

    async def stream():
        async with httpx.AsyncClient(timeout=httpx.Timeout(None, connect=5)) as c:
            for _ in range(240):  # the model takes a while to load after launch
                try:
                    async with c.stream("POST", MODEL_URL + "/v1/chat/completions", json=body) as r:
                        if r.status_code == 200:
                            async for chunk in r.aiter_bytes():
                                yield chunk
                            return
                        detail = (await r.aread()).decode(errors="replace")[:500]
                        if r.status_code != 503:
                            yield event(error=f"Model server error {r.status_code}: {detail}")
                            return
                except httpx.ConnectError:
                    if not model_proc or model_proc.returncode is not None:
                        yield event(error="The model server isn't running. Restart the app; see model-server.log.")
                        return
                except httpx.HTTPError as e:
                    yield event(error=f"Lost the model server: {type(e).__name__}")
                    return
                yield event(status="Loading Glimmer…")
                await asyncio.sleep(1)
            yield event(error="Glimmer took too long to load. See model-server.log.")

    return StreamingResponse(stream(), media_type="text/event-stream")


def chat_path(req):
    cid = req.path_params["id"]
    return CHATS / f"{cid}.json" if re.fullmatch(r"[a-z0-9-]{8,40}", cid) else None


@api
async def chats(req):
    out = []
    for p in CHATS.glob("*.json"):
        with contextlib.suppress(ValueError, KeyError):
            d = json.loads(p.read_text())
            out.append({"id": d["id"], "title": d["title"], "at": p.stat().st_mtime})
    return JSONResponse(sorted(out, key=lambda c: -c["at"]))


@api
async def one_chat(req):
    p = chat_path(req)
    if not p:
        return JSONResponse({"error": "bad id"}, 400)
    if req.method == "PUT":
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(await req.json()))
        tmp.replace(p)
    elif req.method == "DELETE":
        p.unlink(missing_ok=True)
    elif p.exists():
        return JSONResponse(json.loads(p.read_text()))
    else:
        return JSONResponse({"error": "not found"}, 404)
    return JSONResponse({"ok": True})


@contextlib.asynccontextmanager
async def lifespan(app):
    CHATS.mkdir(exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    await ensure_model()
    await load_mcp()
    url = f"http://127.0.0.1:{args.port}"
    print(f"\n  Glimmer is at {url}\n  Workspace: {WORK}\n  Press Ctrl+C to quit\n")
    if not args.no_browser:
        asyncio.get_running_loop().call_later(1, webbrowser.open, url)
    yield
    await asyncio.gather(*(s.close() for s in servers.values()))
    if model_proc and model_proc.returncode is None:
        model_proc.terminate()
        try:
            await asyncio.wait_for(model_proc.wait(), 10)
        except asyncio.TimeoutError:
            model_proc.kill()


app = Starlette(lifespan=lifespan, routes=[
    Route("/", index), Route("/api/tools", tools, methods=["GET", "POST"]),
    Route("/api/tool", call_tool, methods=["POST"]), Route("/api/chat", chat, methods=["POST"]),
    Route("/api/chats", chats), Route("/api/chats/{id}", one_chat, methods=["GET", "PUT", "DELETE"]),
], middleware=[Middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])])

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning", timeout_graceful_shutdown=3)
