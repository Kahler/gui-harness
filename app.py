# /// script
# requires-python = ">=3.11"
# dependencies = ["starlette>=1.0,<2", "uvicorn", "httpx", "mcp==2.4.*"]
# ///
"""Local GUI harness for Muse Glimmer. Start with: uv run app.py"""
import argparse, asyncio, atexit, base64, contextlib, difflib, hashlib, inspect, json, os, re, secrets, shutil, signal, tempfile, webbrowser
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
UNDO = ROOT / "undo"
MCP_FILE = ROOT / "mcp.json"
KEYS = ROOT / ".env"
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


# write_file and edit_file only work out the new content. change() saves it, so that
# previews, stale checks and undo behave the same for both.
def write_file(path, content):
    return content


def edit_file(path, old_text, new_text):
    s = inside(path).read_bytes().decode()  # bytes, so Windows line endings survive
    n = s.count(old_text) if old_text else 0
    if n != 1:
        raise ValueError(f"old_text must appear exactly once in the file; it appears {n} times")
    return s.replace(old_text, new_text)


CHANGES = {"write_file": write_file, "edit_file": edit_file}


def digest(b):
    return "missing" if b is None else hashlib.sha256(b).hexdigest()


def plan(name, a):
    p = inside(a["path"])
    if p.is_dir():
        raise ValueError("That path is a folder")
    return p, p.read_bytes() if p.exists() else None, CHANGES[name](**a).encode()


def preview(name, a):
    p, before, after = plan(name, a)
    try:
        old = (before or b"").decode().splitlines()
        lines = list(difflib.unified_diff(old, after.decode().splitlines(), lineterm="", n=3))[2:]
    except UnicodeDecodeError:
        lines = ["(the current file is not text)"]
    if len(lines) > 4000:
        lines = lines[:4000] + [f"({len(lines) - 4000} more lines not shown)"]
    return {"ok": True, "exists": before is not None, "seen": digest(before), "diff": "\n".join(lines)}


def change(name, a, seen):
    p, before, after = plan(name, a)
    if seen and digest(before) != seen:
        raise ValueError("The file changed after the user reviewed this edit. Read it again and retry.")
    uid = secrets.token_hex(12)
    UNDO.mkdir(exist_ok=True)
    (UNDO / f"{uid}.json").write_text(json.dumps({
        "path": str(p), "after": digest(after), "before": None if before is None else base64.b64encode(before).decode()}))
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(after)
    return f"{'Created' if before is None else 'Updated'} {a['path']}", uid


def undo_change(uid):
    f = UNDO / f"{uid}.json"
    if not re.fullmatch(r"[0-9a-f]{24}", uid) or not f.exists():
        raise ValueError("There is no saved copy for this change")
    d = json.loads(f.read_text())
    p = Path(d["path"])
    if p.resolve() != p or not p.is_relative_to(WORK):
        raise ValueError("That file is not in the current workspace")
    if digest(p.read_bytes() if p.exists() else None) != d["after"]:
        raise ValueError("The file has changed since then, so undoing would lose newer work")
    if d["before"] is None:
        p.unlink()
    else:
        p.write_bytes(base64.b64decode(d["before"]))
    f.unlink()


# ---------- command sandbox ----------
# Commands may write only to the workspace and a temp folder, may not read common secrets,
# and may not ask other programs (or this app) to act for them.
SECRETS = [".ssh", ".aws", ".gnupg", ".netrc", ".git-credentials", ".docker", ".kube", ".config/gh", ".config/gcloud",
           ".cache/huggingface/token", ".claude", ".claude.json", ".codex", "Library/Keychains", "Library/Cookies",
           "Library/Application Support/Google/Chrome", "Library/Application Support/Firefox", "Library/Safari",
           "Library/Messages", "Library/Mail"]
SANDBOX = """(version 1)
(allow default)
(deny file-write*)
(allow file-write* (subpath (param "WORK")) (subpath (param "TMP"))
  (literal "/dev/null") (literal "/dev/zero") (literal "/dev/tty") (literal "/dev/dtracehelper") (regex #"^/dev/fd/"))
(deny file-read* file-write* %s)
(deny appleevent-send)
(deny job-creation)
(deny process-exec (literal "/usr/bin/open") (literal "/usr/bin/osascript") (literal "/bin/launchctl")
  (literal "/usr/bin/crontab") (literal "/usr/bin/at"))
(deny mach-lookup (global-name "com.apple.coreservices.launchservicesd") (global-name "com.apple.coreservices.appleevents"))
(deny network-outbound (remote ip "localhost:%d") (literal "/private/var/run/docker.sock") (subpath (param "HOME")))
"""
TMP = Path(tempfile.mkdtemp(prefix="glimmer-")).resolve()


def sandboxed(command):
    home = Path.home().resolve()
    # The app's own data is off limits too, unless the workspace is the app folder itself.
    private = [home / s for s in SECRETS] + [CHATS, UNDO, MCP_FILE, KEYS]
    rules = " ".join(f"(subpath {json.dumps(str(p), ensure_ascii=False)})" for p in private)
    return ["/usr/bin/sandbox-exec", "-D", f"WORK={WORK}", "-D", f"TMP={TMP}", "-D", f"HOME={home}",
            "-p", SANDBOX % (rules, args.port), "/bin/zsh", "-c", command]


async def run_command(command):
    env = {**os.environ, "TMPDIR": str(TMP), "XDG_CACHE_HOME": str(TMP), "UV_CACHE_DIR": str(TMP / "uv"),
           "PIP_CACHE_DIR": str(TMP / "pip"), "npm_config_cache": str(TMP / "npm")}
    p = await asyncio.create_subprocess_exec(
        *sandboxed(command), cwd=WORK, env=env, stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE,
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
    optional = {"start_line", "part"} | ({"path"} if fn is list_files else set())
    return fn, ask, {"name": fn.__name__, "description": desc, "parameters": {
        "type": "object", "properties": {k: {"type": t, "description": d} for k, (t, d) in props.items()},
        "required": [k for k in props if k not in optional]}}


P = ("string", "Path relative to the workspace")
# Shown to the user and never used by the tool itself. It comes first so the page can show it while the rest is written.
WHY = ("string", "What this does, for the user to read: 3 to 8 plain words in the language the user writes in (Danish if they write Danish), like 'Check the game for errors'")
BUILTIN = {s[2]["name"]: s for s in (
    spec(list_files, "List files in the workspace folder, recursively.", False, path=P),
    spec(read_file, "Read a text file in the workspace.", False, path=P,
         start_line=("integer", "First line to read, from 1")),
    spec(write_file, "Create or completely replace a text file in the workspace.", True, purpose=WHY, path=P,
         content=("string", "The full file content")),
    spec(edit_file, "Replace one exact piece of text in a workspace file.", True, purpose=WHY, path=P,
         old_text=("string", "Exact text to replace; must occur once"), new_text=("string", "Replacement text")),
    spec(run_command, "Run a zsh command in the workspace folder. It can write only inside the workspace.", True,
         purpose=WHY, command=("string", "The zsh command")),
)}


# ---------- web (Tavily) ----------
TAVILY = os.environ.get("GLIMMER_TAVILY_URL", "https://api.tavily.com")
pages: dict[str, str] = {}  # recently read pages, so later parts cost nothing


def web_key():
    """Read on every use, so a new key works without a restart."""
    with contextlib.suppress(OSError):
        for line in KEYS.read_text().splitlines():
            name, _, value = line.partition("=")
            if name.strip() == "TAVILY_API_KEY":
                return value.strip().strip("\"'")
    return ""


async def tavily(path, body):
    try:
        async with httpx.AsyncClient(timeout=45) as c:
            r = await c.post(f"{TAVILY}/{path}", json=body, headers={"Authorization": f"Bearer {web_key()}"})
    except httpx.HTTPError as e:
        raise ValueError(f"Could not reach Tavily ({type(e).__name__})")
    if r.status_code != 200:
        raise ValueError({401: "Tavily did not accept the API key. The user should check it in the .env file.",
                          429: "Too many searches at once. Wait a moment.",
                          432: "The Tavily plan's credits are used up.", 433: "The Tavily spending limit is reached.",
                          }.get(r.status_code, f"Tavily returned error {r.status_code}"))
    return r.json()


def same_link(url):
    """Compare links without the parts that don't change which page they mean."""
    return re.sub(r"^(https?://)?(www\.)?", "", url.strip().split("#")[0], flags=re.I).rstrip("/.,;:!?)]}>'\"")


async def web_search(query, links):
    r = await tavily("search", {"query": query, "max_results": 6, "search_depth": "basic"})
    found = r.get("results", [])
    text = "\n\n".join(f"{i}. {x['title']}\n{x['url']}\n{x['content'][:700]}" for i, x in enumerate(found, 1))
    return text or "No results", [x["url"] for x in found]


async def read_page(url, links, part=1):
    # Only links from a search or from the user. Otherwise a malicious page could have the
    # model open an address that has private data written into it.
    if same_link(url) not in {same_link(x) for x in links}:
        raise ValueError("Only links from web_search results or from the user can be opened. Search for the page first.")
    if url not in pages:
        r = await tavily("extract", {"urls": [url], "format": "markdown"})
        if not r.get("results"):
            raise ValueError("That page could not be read. Try another result.")
        while len(pages) >= 20:
            pages.pop(next(iter(pages)))
        # Pictures and long link targets cost reading time and say little.
        text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", r["results"][0]["raw_content"] or "")
        pages[url] = re.sub(r"\n\s*\n\s*\n+", "\n\n", re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)).strip()
    text, n = pages[url], max(int(part), 1)
    total = max(1, -(-len(text) // MAX_OUT))
    body = text[(n - 1) * MAX_OUT:n * MAX_OUT] or "(nothing here)"
    return body + (f"\n[part {n} of {total}]" if total > 1 else ""), []


WEB = {s[2]["name"]: s for s in (
    spec(web_search, "Search the web. Returns titles, links and short summaries.", False,
         query=("string", "What to search for. Never include private data.")),
    spec(read_page, "Read the text of a web page found with web_search or given by the user.", False,
         url=("string", "The link"), part=("integer", "For long pages: which part to read, from 1")),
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
    # Keep what the model has already read, so each step only reads what is new.
    # Memory only: chats are not written to a disk cache.
    env = {**os.environ, "APC_ENABLED": "1", "APC_DISK_ENABLED": "0", "APC_CHECKPOINT_ENTRIES": "8",
           "APC_CHECKPOINT_INTERVAL_TOKENS": "512"}
    exe = shutil.which("mlx_vlm.server") or str(Path.home() / ".local/bin/mlx_vlm.server")
    log = open(ROOT / "model-server.log", "w")
    model_proc = await asyncio.create_subprocess_exec(
        exe, "--model", args.model, "--host", "127.0.0.1", "--port", str(args.model_port),
        stdout=log, stderr=log, start_new_session=True, env=env)
    print("Starting Glimmer (log: model-server.log)")


# ---------- dictation ----------
MAX_SOUND = 16_000 * 2 * 610  # bytes: a little over the ten minutes the page allows
ears, ears_lock = None, asyncio.Lock()


async def hear(pcm, languages):
    """Text for a recording. The speech model runs in dictate.py, started on first use and then kept ready."""
    global ears
    async with ears_lock:
        if not ears or ears.returncode is not None:
            with open(ROOT / "dictate.log", "w") as log:
                ears = await asyncio.create_subprocess_exec(
                    shutil.which("uv") or str(Path.home() / ".local/bin/uv"), "run", str(ROOT / "dictate.py"),
                    stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=log,
                    start_new_session=True, limit=2**20)
        line = b""
        with contextlib.suppress(ConnectionError):
            ears.stdin.write(json.dumps({"bytes": len(pcm), "languages": languages}).encode() + b"\n" + pcm)
            await ears.stdin.drain()
            line = await ears.stdout.readline()
        if not line:
            await ears.wait()  # so that the next try starts it again
            return {"error": "The speech model stopped. Try again, or see dictate.log."}
        return json.loads(line)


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
    ready = bool(web_key())
    groups.append({"name": "Web", "status": "connected" if ready else f"Add a Tavily key to {KEYS} to turn this on",
                   "tools": [{**s, "ask": ask} for _, ask, s in WEB.values()] if ready else []})
    groups += [{"name": s.name, "status": s.status, "tools": [{**t, "ask": True} for _, t in s.tools.values()]}
               for s in servers.values()]
    return JSONResponse({"groups": groups, "workspace": str(WORK), "mcp_file": str(MCP_FILE), "error": mcp_error})


@api
async def call_tool(req):
    b = await req.json()
    name, a = b["name"], b["arguments"]
    if name in BUILTIN:
        a.pop("purpose", None)  # only for the user to read
    try:
        if name in CHANGES:
            out, uid = await asyncio.to_thread(change, name, a, b.get("seen"))
            return JSONResponse({"ok": True, "output": out, "undo": uid})
        if name in WEB:
            out, links = await WEB[name][0](**a, links=b.get("links") or [])
            return JSONResponse({"ok": True, "output": out, "links": links})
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
async def preview_tool(req):
    b = await req.json()
    b["arguments"].pop("purpose", None)
    try:
        return JSONResponse(await asyncio.to_thread(preview, b["name"], b["arguments"]))
    except Exception as e:
        return JSONResponse({"ok": False, "output": f"Error: {type(e).__name__}: {e}"})


@api
async def dictate(req):
    """An empty recording just gets the speech model ready."""
    pcm = bytearray()
    async for part in req.stream():
        pcm += part
        if len(pcm) > MAX_SOUND:
            return JSONResponse({"error": "That recording is too long."}, 413)
    return JSONResponse(await hear(bytes(pcm), req.query_params.get("languages", "").split(",")))


@api
async def undo(req):
    try:
        await asyncio.to_thread(undo_change, (await req.json())["id"])
        return JSONResponse({"ok": True})
    except Exception as e:
        return JSONResponse({"ok": False, "error": str(e)})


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
    shutil.rmtree(TMP, ignore_errors=True)
    if model_proc and model_proc.returncode is None:
        model_proc.terminate()
        try:
            await asyncio.wait_for(model_proc.wait(), 10)
        except asyncio.TimeoutError:
            model_proc.kill()


app = Starlette(lifespan=lifespan, routes=[
    Route("/", index), Route("/api/tools", tools, methods=["GET", "POST"]),
    Route("/api/tool", call_tool, methods=["POST"]), Route("/api/chat", chat, methods=["POST"]),
    Route("/api/preview", preview_tool, methods=["POST"]), Route("/api/undo", undo, methods=["POST"]),
    Route("/api/dictate", dictate, methods=["POST"]),
    Route("/api/chats", chats), Route("/api/chats/{id}", one_chat, methods=["GET", "PUT", "DELETE"]),
], middleware=[Middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])])

def stop_leftovers():
    """Runs on every exit. A second Ctrl+C skips the normal shutdown, which would leave Glimmer in memory."""
    if model_proc and model_proc.returncode is None:
        with contextlib.suppress(ProcessLookupError):
            os.kill(model_proc.pid, signal.SIGTERM)
    if ears and ears.returncode is None:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(ears.pid, signal.SIGTERM)
    shutil.rmtree(TMP, ignore_errors=True)


if __name__ == "__main__":
    atexit.register(stop_leftovers)
    # Closing the terminal window should quit properly too.
    signal.signal(signal.SIGHUP, lambda *_: os.kill(os.getpid(), signal.SIGTERM))
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning", timeout_graceful_shutdown=3)
