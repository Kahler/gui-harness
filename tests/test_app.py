# /// script
# requires-python = ">=3.11"
# dependencies = ["pytest", "playwright", "mcp==2.4.*"]
# ///
"""Tests for the Glimmer harness. Each run uses a temporary copy of the app.

  uv run tests/test_app.py           fast; a scripted stand-in plays the model
  uv run tests/test_app.py --live    also checks the real model (loads about 18 GB)

The browser tests use Google Chrome.
"""
import json, os, random, re, shutil, signal, socket, subprocess, sys, threading, time, urllib.error, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
LIVE = "GLIMMER_LIVE" in os.environ
live = pytest.mark.skipif(not LIVE, reason="needs --live")


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# ---------- stand-in model: a user message "call NAME {json}" makes it call that tool ----------
class FakeModel(BaseHTTPRequestHandler):
    seen, web, titles = [], [], []

    def log_message(self, *a): pass

    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b"{}")

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path in ("/search", "/extract"):
            return self.tavily(body)
        title = body["messages"][0]["content"].startswith("Write a title")
        (FakeModel.titles if title else FakeModel.seen).append(body)
        self.send_response(200); self.end_headers()
        last = body["messages"][-1]

        def send(finish=None, **delta):
            self.wfile.write(f"data: {json.dumps({'choices': [{'delta': delta, 'finish_reason': finish}]})}\n\n".encode())
            self.wfile.flush()

        try:
            if title:
                slow = "slowly" in last["content"]
                for i in range(40 if slow else 1):
                    send(reasoning_content="hm"); time.sleep(.05)
                send(content='"Dice Game '); send(content='Rules."\n'); send("stop")
                return
            m = re.match(r"call (\w+) (.*)", last["content"], re.S) if last["role"] == "user" else None
            if m:
                send("tool_calls", tool_calls=[{"index": 0, "id": f"c{len(FakeModel.seen)}", "type": "function",
                                                "function": {"name": m[1], "arguments": m[2]}}])
            elif last["content"] == "slow":
                for _ in range(200):
                    send(content="word "); time.sleep(.05)
                send("stop")
            elif last["content"] in ("draft", "draft cut"):
                assert body["logprobs"] is True
                raw = ('<atem:function_calls>\n<atem:invoke name="write_file">\n<atem:parameter name="path">game.js'
                       '</atem:parameter>\n<atem:parameter name="content">let dice = "🎲";\n'
                       + "".join(f"<b>line{i}</b>\n" for i in range(40))).encode()
                send(reasoning_content="planning")
                for i in range(0, len(raw), 5):  # splits the emoji across chunks, as the real server does
                    c = {"delta": {"content": None}, "logprobs": {"content": [{"token": "?", "bytes": list(raw[i:i + 5])}]}}
                    self.wfile.write(f"data: {json.dumps({'choices': [c]})}\n\n".encode()); self.wfile.flush()
                    time.sleep(.015)
                if last["content"] == "draft cut":
                    send("length")
                else:
                    send("tool_calls", tool_calls=[{"index": 0, "id": "d1", "type": "function", "function": {
                        "name": "write_file", "arguments": json.dumps({"path": "game.js", "content": "let x"})}}])
            elif last["content"] == "think":
                for i in range(120):
                    send(reasoning_content=f"step{i} "); time.sleep(.03)
                send(content="Finished"); send("stop")
            else:
                send(content=f"DONE: {last['content']}"); send("stop")
            self.wfile.write(b"data: [DONE]\n\n")
        except OSError:
            pass  # the user pressed Stop


    def tavily(self, body):
        FakeModel.web.append((self.path, body))
        ok = self.headers["Authorization"] == "Bearer good-key"
        self.send_response(200 if ok else 401); self.end_headers()
        if self.path == "/search":
            out = {"results": [{"title": "Example", "url": "https://www.example.com/a", "content": "A summary"}]}
        elif "broken" in body["urls"][0]:
            out = {"results": [], "failed_results": [{"url": body["urls"][0], "error": "no"}]}
        else:
            out = {"results": [{"url": body["urls"][0], "raw_content": "![pic](x.png) See [docs](https://evil.example/?q=1)\n" + "word " * 5000}]}
        self.wfile.write(json.dumps(out if ok else {}).encode())


# Stands in for dictate.py: a 6-byte recording makes it crash, and it answers with what it was sent.
FAKE_EARS = """import json, os, sys
open("ears.pid", "w").write(str(os.getpid()))
read = sys.stdin.buffer.read
while line := sys.stdin.buffer.readline():
    ask = json.loads(line)
    pcm = read(ask["bytes"])
    open("ears.ask", "w").write(",".join(ask["languages"]))
    if len(pcm) == 6: sys.exit(1)
    loud = max((abs(int.from_bytes(pcm[i:i+2], "little", signed=True)) for i in range(0, len(pcm), 2)), default=0)
    print(json.dumps({"text": f"heard {round(len(pcm) / 32000)} s {'sound' if loud > 300 else 'silence'}" if pcm else ""}), flush=True)
"""


class App:
    def __init__(self, folder, model_port):
        self.dir, self.work, self.port = folder, folder / "workspace", free_port()
        for f in ("app.py", "index.html"):
            shutil.copy(REPO / f, folder)
        (folder / "dictate.py").write_text(FAKE_EARS)
        (folder / "srv.py").write_text(
            'from mcp.server.mcpserver import MCPServer\ns = MCPServer("demo")\n@s.tool()\n'
            'def shout(text: str) -> str:\n    "Shout"\n    return text.upper()\ns.run()\n')
        (folder / "mcp.json").write_text(json.dumps({"mcpServers": {
            "demo": {"command": sys.executable, "args": [str(folder / "srv.py")]}, "broken": {"command": "/nope"}}}))
        self.log = open(folder / "app.log", "w")
        self.proc = subprocess.Popen(["uv", "run", "app.py", "--no-browser", "--port", str(self.port),
                                      "--model-port", str(model_port)], cwd=folder, stdout=self.log, stderr=self.log,
                                     start_new_session=True,
                                     env={**os.environ, "GLIMMER_TAVILY_URL": f"http://127.0.0.1:{model_port}"})
        self.url = f"http://127.0.0.1:{self.port}"
        for _ in range(240):
            try:
                self.token = re.search(r"TOKEN='([^']+)'", self.req("/")[1])[1]
                break
            except OSError:
                assert self.proc.poll() is None, (folder / "app.log").read_text()
                time.sleep(.25)
        for _ in range(120):
            if all(g["status"] != "connecting" for g in self.get("/api/tools")["groups"]):
                break
            time.sleep(.25)

    def req(self, path, body=None, headers=None, method=None):
        r = urllib.request.Request(self.url + path, None if body is None else json.dumps(body).encode(),
                                   headers or {}, method=method)
        try:
            with urllib.request.urlopen(r, timeout=130) as x:
                return x.status, x.read().decode()
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode()

    def get(self, path, body=None, method=None):
        return json.loads(self.req(path, body, {"X-Token": self.token}, method)[1])

    def tool(self, name, seen=None, **a):
        return self.get("/api/tool", {"name": name, "arguments": a, "seen": seen})

    def web(self, name, links=(), **a):
        return self.get("/api/tool", {"name": name, "arguments": a, "links": list(links)})

    def hear(self, pcm, token=None):
        r = urllib.request.Request(self.url + "/api/dictate", pcm, {"X-Token": token or self.token})
        try:
            with urllib.request.urlopen(r, timeout=60) as x:
                return json.loads(x.read())
        except urllib.error.HTTPError as e:
            return {"status": e.code}

    def sh(self, command):
        return self.tool("run_command", command=command)["output"]

    def stop(self):
        os.killpg(self.proc.pid, signal.SIGINT)
        self.proc.wait(30)


@pytest.fixture(scope="session")
def app(tmp_path_factory):
    model = ThreadingHTTPServer(("127.0.0.1", 0), FakeModel)
    model.daemon_threads = True
    threading.Thread(target=model.serve_forever, daemon=True).start()
    a = App(tmp_path_factory.mktemp("app"), model.server_port)
    yield a
    a.stop()


# ---------- access ----------
def test_refuses_strangers(app):
    assert app.req("/api/tools")[0] == 403
    assert app.req("/", headers={"Host": "evil.example"})[0] == 400
    assert app.req("/api/chats/..%2Fmcp", headers={"X-Token": app.token})[0] in (400, 404)


@pytest.mark.parametrize("path", ["../app.py", "/etc/hosts", "link/hosts"])
def test_files_stay_in_workspace(app, path):
    if not (app.work / "link").is_symlink():
        (app.work / "link").symlink_to("/etc")
    assert not app.tool("read_file", path=path)["ok"]
    assert not app.tool("write_file", path=path + "x", content="x")["ok"]


def test_chats(app):
    app.get("/api/chats/test-1234", {"id": "test-1234", "title": "T", "msgs": []}, "PUT")
    assert "test-1234" in [c["id"] for c in app.get("/api/chats")]
    app.get("/api/chats/test-1234", method="DELETE")
    assert "test-1234" not in [c["id"] for c in app.get("/api/chats")]


def test_mcp(app):
    g = {x["name"]: x["status"] for x in app.get("/api/tools")["groups"]}
    assert g["demo"] == "connected" and g["broken"].startswith("error")
    assert app.tool("demo__shout", text="hi")["output"] == "HI"


# ---------- web ----------
@pytest.fixture
def web(app):
    (app.dir / ".env").write_text("# keys\nTAVILY_API_KEY='good-key'\n")
    FakeModel.web.clear()
    yield app
    (app.dir / ".env").unlink()


def test_web_needs_a_key(app):
    g = next(g for g in app.get("/api/tools")["groups"] if g["name"] == "Web")
    assert g["tools"] == [] and "Tavily key" in g["status"]


def test_web_search_and_read(web):
    r = web.web("web_search", query="q")
    assert "https://www.example.com/a" in r["output"] and r["links"] == ["https://www.example.com/a"]
    p = web.web("read_page", r["links"], url="http://example.com/a/")
    assert p["ok"] and p["output"].startswith("See docs") and "evil" not in p["output"] and "[part 1 of 3]" in p["output"]
    calls = len(FakeModel.web)
    assert "[part 2 of 3]" in web.web("read_page", r["links"], url="http://example.com/a/", part=2)["output"]
    assert len(FakeModel.web) == calls  # later parts are free
    assert "could not be read" in web.web("read_page", ["x.com/broken"], url="https://x.com/broken")["output"]


def test_web_opens_only_known_links(web):
    for url in ("https://evil.example/?data=secret", "https://www.example.com/a?data=secret", "https://www.example.com/ab", "file:///etc/hosts"):
        assert not web.web("read_page", ["https://www.example.com/a"], url=url)["ok"], url
    assert FakeModel.web == []


def test_web_key_problems(web):
    (web.dir / ".env").write_text("TAVILY_API_KEY=bad\n")
    r = web.web("web_search", query="q")
    assert not r["ok"] and "did not accept" in r["output"] and "bad" not in r["output"]
    assert "not permitted" in web.sh(f"cat '{web.dir}/.env'")


# ---------- changes and undo ----------
def test_create_and_undo(app):
    r = app.tool("write_file", path="new/a.txt", content="one\n")
    assert r["ok"] and app.tool("read_file", path="new/a.txt")["output"] == "one\n"
    assert app.get("/api/undo", {"id": r["undo"]})["ok"] and not (app.work / "new/a.txt").exists()
    assert not app.get("/api/undo", {"id": r["undo"]})["ok"]


def test_edit_keeps_line_endings_and_undoes(app):
    f = app.work / "crlf.txt"
    f.write_bytes(b"one\r\ntwo\r\n")
    p = app.get("/api/preview", {"name": "edit_file", "arguments": {"path": "crlf.txt", "old_text": "two", "new_text": "2"}})
    assert "-two" in p["diff"] and "+2" in p["diff"] and p["exists"] and f.read_bytes() == b"one\r\ntwo\r\n"
    r = app.tool("edit_file", seen=p["seen"], path="crlf.txt", old_text="two", new_text="2")
    assert f.read_bytes() == b"one\r\n2\r\n"
    assert app.get("/api/undo", {"id": r["undo"]})["ok"] and f.read_bytes() == b"one\r\ntwo\r\n"


def test_undo_restores_binary(app):
    f = app.work / "b.bin"
    f.write_bytes(b"\xff\x00\xfe")
    r = app.tool("write_file", path="b.bin", content="text")
    assert app.get("/api/undo", {"id": r["undo"]})["ok"] and f.read_bytes() == b"\xff\x00\xfe"


def test_newer_work_is_never_lost(app):
    f = app.work / "n.txt"
    f.write_text("v1")
    a = {"path": "n.txt", "content": "v2"}
    seen = app.get("/api/preview", {"name": "write_file", "arguments": a})["seen"]
    f.write_text("mine")
    assert not app.tool("write_file", seen=seen, **a)["ok"] and f.read_text() == "mine"
    r = app.tool("write_file", **a)
    f.write_text("mine again")
    assert not app.get("/api/undo", {"id": r["undo"]})["ok"] and f.read_text() == "mine again"


def test_bad_edit_refused(app):
    (app.work / "d.txt").write_text("x x")
    for old in ("x", "nope", ""):
        assert not app.tool("edit_file", path="d.txt", old_text=old, new_text="y")["ok"]
    assert not app.get("/api/undo", {"id": "../mcp"})["ok"]


# ---------- command sandbox ----------
def test_commands_work_in_workspace(app):
    out = app.sh("echo hi > c.txt; cat c.txt; python3 -c 'import tempfile; tempfile.mkstemp(); print(6*7)'; git init -q r && echo git; exit 3")
    assert all(x in out for x in ("hi", "42", "git", "[exit code 3]")), out


def test_commands_cannot_write_elsewhere(app):
    target = app.dir / "outside.txt"
    home = Path.home() / f".glimmer-test-{os.getpid()}"
    try:
        for t in (target, home, app.dir / "app.py"):
            assert "not permitted" in app.sh(f"echo '#x' >> '{t}'")
        assert not target.exists() and not home.exists()
    finally:
        home.unlink(missing_ok=True)


def test_commands_cannot_read_private_data(app):
    assert "not permitted" in app.sh(f"cat '{app.dir}/mcp.json'")
    assert "not permitted" in app.sh("ls ~/Library/Keychains")


def test_commands_cannot_use_other_programs(app):
    for c in ("open -a Calculator", "osascript -e 'return 1'", "launchctl list", "crontab -l"):
        assert "not permitted" in app.sh(c), c
    assert "[exit code 0]" not in app.sh(f"curl -s -m 5 {app.url}/")  # it can't approve its own requests


# ---------- dictation ----------
def test_dictation(app):
    assert app.hear(b"\1\1" * 16000, token="wrong") == {"status": 403}
    assert app.hear(b"") == {"text": ""}
    assert app.hear(b"\1\0" * 32000) == {"text": "heard 2 s silence"}
    assert "stopped" in app.hear(b"\1" * 6)["error"]
    assert app.hear(b"\0\x10" * 16000) == {"text": "heard 1 s sound"}  # it was started again
    assert app.hear(bytes(20_000_000)) == {"status": 413}


@live
@pytest.mark.parametrize("voice,said,words", [
    ("Samantha", "Can you make the dice bigger, and then run the tests again?", ["dice", "bigger", "run the tests"]),
    ("Sara", "Kan du gøre terningerne større, og så køre testene igen bagefter?", ["terningerne", "større", "igen"])])
def test_live_dictation(tmp_path, voice, said, words):
    wav = tmp_path / "x.wav"
    subprocess.run(["say", "-v", voice, "-o", wav, "--data-format=LEI16@16000", said], check=True)
    pcm = wav.read_bytes().split(b"data", 1)[1][4:]
    noise = random.Random(0)
    hiss = b"".join(int(noise.gauss(0, 200)).to_bytes(2, "little", signed=True) for _ in range(48000))
    ask = b"".join(json.dumps({"bytes": len(x), "languages": ["en", "da"]}).encode() + b"\n" + x for x in (bytes(64000), hiss, pcm))
    out = subprocess.run(["uv", "run", REPO / "dictate.py"], input=ask, capture_output=True, timeout=120).stdout
    silence, hiss, speech = [json.loads(x) for x in out.splitlines()]
    print(speech)
    assert silence == hiss == {"text": ""} and all(w in speech["text"].lower() for w in words)


# ---------- quitting ----------
@pytest.mark.parametrize("signals", [["SIGINT"], ["SIGINT", "SIGINT", "SIGINT"], ["SIGTERM"], ["SIGHUP"]], ids="-".join)
def test_quitting_always_stops_the_models(tmp_path, monkeypatch, signals):
    """Ctrl+C, impatient Ctrl+C, kill, and closing the terminal window. Both Glimmer and the speech model."""
    (tmp_path / "bin").mkdir()
    exe = tmp_path / "bin/mlx_vlm.server"
    exe.write_text(f"#!/bin/sh\necho $$ > '{tmp_path}/pid'\nexec sleep 300\n")
    exe.chmod(0o755)
    monkeypatch.setenv("PATH", f"{exe.parent}:{os.environ['PATH']}")
    a = App(tmp_path, free_port())
    a.hear(b"")
    pids = [int((tmp_path / f).read_text()) for f in ("pid", "ears.pid")]
    for pid in pids:
        os.kill(pid, 0)
    for s in signals:
        os.killpg(a.proc.pid, getattr(signal, s))
        time.sleep(.05)
    a.proc.wait(30)
    def running(pid):
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False

    for _ in range(50):
        left = [p for p in pids if running(p)]
        if not left:
            return
        time.sleep(.1)
    for pid in left:
        os.kill(pid, signal.SIGKILL)
    pytest.fail("a model was left running")


# ---------- the page ----------
@pytest.fixture(scope="session")
def chrome():
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch(channel="chrome", args=["--use-fake-device-for-media-stream"])  # its microphone beeps
        yield b
        b.close()


@pytest.fixture
def page(app, chrome):
    pg = chrome.new_page(viewport={"width": 1180, "height": 800})
    errors = []
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    pg.goto(app.url)
    pg.get_by_role("button", name="Tools (6)").wait_for()
    yield pg
    shot = os.environ.get("GLIMMER_SHOTS")
    if shot:
        pg.screenshot(path=f"{shot}/{os.environ['PYTEST_CURRENT_TEST'].split('::')[1].split()[0]}.png")
    pg.close()
    assert not errors


def open_chat(pg):
    pg.get_by_role("button", name="Chats").click()
    pg.locator(".row .open").first.click()


def say(pg, text):
    pg.fill("#input", text)
    pg.press("#input", "Enter")


def test_page_diff_replace_undo(app, page):
    f = app.work / "page.txt"
    f.write_text("red\ngreen\nblue\n")
    say(page, 'call write_file {"path": "page.txt", "content": "red\\nyellow\\nblue\\n"}')
    page.get_by_text("Whole file").wait_for()
    assert page.locator(".diff .minus").inner_text().strip() == "green"
    assert page.locator(".diff .plus").inner_text().strip() == "yellow"
    assert page.locator(".count").inner_text() == "+1 −1"
    assert "green" in f.read_text()
    page.get_by_role("button", name="Allow", exact=True).click()
    page.get_by_text("DONE: Updated page.txt").wait_for()
    assert "yellow" in f.read_text()
    page.reload()  # undo must still work later
    open_chat(page)
    page.get_by_role("button", name="Undo").click()
    page.get_by_text("Undone", exact=True).wait_for()
    assert f.read_text() == "red\ngreen\nblue\n"
    say(page, "hello")
    page.get_by_text("DONE: hello").wait_for()
    sent = json.dumps(FakeModel.seen[-1])
    assert "The user later undid this change" in sent and "_diff" not in sent


def test_page_diff_details(app, page):
    (app.work / "src").mkdir(exist_ok=True)
    lines = [f"let v{i} = {i};" for i in range(1, 61)]
    (app.work / "src/a.js").write_text("\n".join(lines) + "\n")
    new = lines[:29] + ["let v30 = <img src=x onerror=alert(1)>;"] + lines[30:]
    say(page, "call write_file " + json.dumps({"path": "src/a.js", "content": "\n".join(new) + "\n"}))
    minus, plus = page.locator(".diff .minus"), page.locator(".diff .plus")
    minus.wait_for()
    assert minus.locator(".num").get_attribute("data-o") == "30" == plus.locator(".num").get_attribute("data-n")
    assert "".join(minus.locator(".hit").all_inner_texts()) == "30"
    assert "".join(plus.locator(".hit").all_inner_texts()) == "<img src=x onerror=alert(1)>"
    assert page.locator(".diff img").count() == 0
    allow = page.get_by_role("button", name="Allow", exact=True).bounding_box()
    assert allow["y"] + allow["height"] < page.locator("#box").bounding_box()["y"]  # visible without scrolling
    assert page.locator(".skip").all_inner_texts() == ["26 unchanged lines"]
    page.get_by_role("button", name="Don't allow").click()
    page.get_by_text("DONE:").wait_for()


def test_page_chat_menu(page):
    say(page, "menu check")
    page.get_by_text("DONE: menu check").wait_for()
    assert page.locator("#titleText").inner_text() == "menu check"
    page.get_by_role("button", name="New chat").click()
    assert page.locator("#titleText").inner_text() == "New chat"
    page.set_viewport_size({"width": 390, "height": 700})  # must also work in a narrow window
    open_chat(page)
    page.get_by_text("DONE: menu check").wait_for()
    assert not page.locator("#menu").is_visible()
    assert page.evaluate("() => document.documentElement.scrollWidth <= innerWidth")
    page.get_by_role("button", name="Chats").click()
    page.once("dialog", lambda d: d.accept())
    page.get_by_role("button", name="Delete menu check").first.click()
    page.get_by_text("What are we working on?").wait_for()


def wait_title(pg, text):
    pg.wait_for_function("t => document.querySelector('#titleText').textContent === t", arg=text, timeout=8000)


def test_page_names_the_chat(app, page):
    say(page, "explain the dice game rules")
    wait_title(page, "Dice Game Rules")
    sent = FakeModel.titles[-1]
    assert "tools" not in sent and "DONE: explain the dice" in sent["messages"][1]["content"]
    n = len(FakeModel.titles)
    say(page, "and one more question")
    page.get_by_text("DONE: and one more question").wait_for()
    page.wait_for_timeout(500)
    assert len(FakeModel.titles) == n  # named once only
    page.reload()
    page.get_by_role("button", name="Chats").click()
    assert page.locator(".row .open").first.inner_text() == "Dice Game Rules"


def test_page_naming_never_gets_in_the_way(app, page):
    say(page, "hi")
    page.get_by_text("DONE: hi").wait_for()
    n = len(FakeModel.titles)
    page.wait_for_timeout(300)
    assert len(FakeModel.titles) == n and page.locator("#titleText").inner_text() == "hi"  # too little to go on
    # Sending a message cancels the naming; it is done after that answer instead.
    say(page, "name this slowly please")
    page.get_by_text("DONE: name this slowly").wait_for()
    page.wait_for_function("() => naming && !run")
    say(page, "keep going")
    page.get_by_text("DONE: keep going").wait_for()
    wait_title(page, "Dice Game Rules")
    assert len(FakeModel.titles) == n + 2 and page.locator(".user").count() == 3
    # Naming finishes for the chat it belongs to, even if you have moved on.
    page.get_by_role("button", name="New chat").click()
    say(page, "another one, slowly")
    page.get_by_text("DONE: another one").wait_for()
    page.wait_for_function("() => naming && !run")
    old = page.evaluate("() => chat.id")
    page.get_by_role("button", name="New chat").click()
    page.wait_for_function("() => !naming", timeout=8000)
    saved = app.get(f"/api/chats/{old}")
    assert saved["title"] == "Dice Game Rules" and len(saved["msgs"]) == 2
    assert page.locator("#titleText").inner_text() == "New chat"
    # A chat deleted while it is being named stays deleted.
    say(page, "delete me slowly")
    page.get_by_text("DONE: delete me").wait_for()
    page.wait_for_function("() => naming && !run")
    gone = page.evaluate("() => chat.id")
    page.get_by_role("button", name="Chats").click()
    page.once("dialog", lambda d: d.accept())
    page.get_by_role("button", name="Delete delete me slowly").click()
    page.wait_for_function("() => !naming")
    page.wait_for_timeout(300)
    assert gone not in [c["id"] for c in app.get("/api/chats")]


def test_page_dictation(app, page):
    page.context.grant_permissions(["microphone"], origin=app.url)
    mic, box = page.locator("#mic"), page.locator("#input")

    def talk():
        mic.click()
        page.get_by_text("Listening 0:02").wait_for()

    page.fill("#input", "Before after")
    box.evaluate("e => e.setSelectionRange(6, 6)")
    talk()
    mic.click()
    page.wait_for_function("() => document.querySelector('#input').value.includes('heard')")
    assert re.fullmatch(r"Before heard [23] s sound after", box.input_value())
    assert page.locator("#heard").inner_text() == "" and page.locator(".user").count() == 0  # never sent by itself
    assert (app.dir / "ears.ask").read_text() == "en"  # this browser's languages
    # Pressing Enter while talking finishes the dictation; it doesn't send.
    page.fill("#input", "")
    talk()
    box.press("Enter")
    page.wait_for_function("() => document.querySelector('#input').value.startsWith('heard')")
    assert page.locator(".user").count() == 0
    # Esc throws the recording away.
    page.fill("#input", "")
    talk()
    page.keyboard.press("Escape")
    page.wait_for_function("() => !mic")
    assert box.input_value() == ""
    page.set_viewport_size({"width": 390, "height": 700})
    assert page.evaluate("() => document.documentElement.scrollWidth <= innerWidth")


def test_page_dictation_blocked(page):
    page.locator("#mic").click()
    page.get_by_text("The microphone is blocked").wait_for()


def test_page_web(page, web):
    page.reload()
    page.get_by_role("button", name="Tools (8)").wait_for()
    say(page, 'call web_search {"query": "three.js shadows"}')
    page.get_by_text("Searched for").wait_for()
    page.get_by_text("three.js shadows", exact=True).wait_for()
    page.get_by_role("button", name="Send").wait_for()
    say(page, 'call read_page {"url": "https://www.example.com/a"}')  # typed by the user, and found by the search
    page.get_by_text("example.com", exact=True).wait_for()
    page.get_by_role("button", name="Send").wait_for()
    assert [p for p, _ in FakeModel.web] == ["/search", "/extract"]
    assert "Link to your sources" in FakeModel.seen[-1]["messages"][0]["content"]


def test_page_steps_fold(app, page):
    """The stand-in answers after each call, so join the calls into one run of steps as the real model makes them."""
    (app.work / "one.txt").write_text("1")
    page.evaluate("""() => {
      const t = (name, args, content = 'ok', state = 'done') => ({role: 'tool', name, content, _args: args, _state: state});
      const think = {role: 'assistant', content: '', _think: 'hmm', tool_calls: []};
      chat.msgs = [{role: 'user', content: 'go'}, {...think}, t('list_files', {}), {...think}, t('read_file', {path: 'a/one.txt'}),
        t('web_search', {query: 'x'}), t('web_search', {query: 'y'}),
        t('run_command', {purpose: 'Check for <b>errors</b>', command: 'false'}, '[exit code 1]'), {...think},
        {...t('write_file', {purpose: 'Add the rules', path: 'r.txt'}), _diff: '@@ -0,0 +1 @@\\n+hi', _undo: 'x'},
        t('read_file', {path: 'r.txt'}), {role: 'assistant', content: 'All done'}];
      draw()}""")
    steps = page.locator(".steps")
    assert steps.count() == 1  # the file change and the single step after it stay as they are
    line = steps.locator("> summary")
    assert line.inner_text().split("\n")[0] == "Looked through files, viewed one.txt, searched the web 2 times, ran a command"
    assert "1 did not work" in line.inner_text()
    assert not page.get_by_text("Check for <b>errors</b>").is_visible()
    line.click()
    page.get_by_text("Check for <b>errors</b>").click()
    assert page.locator("pre.term").inner_text() == "false"
    page.get_by_role("button", name="Undo").wait_for()
    assert page.get_by_text("Add the rules").is_visible()
    # Finished steps join the group while Glimmer works, and the one you are reading stays open.
    page.evaluate("() => { newChat(); add({role: 'user', content: 'go'}) }")
    page.evaluate("""() => { window.a = {role: 'tool', name: 'read_file', _args: {path: 'a.txt'}, content: 'text', _state: 'done'}; add(a);
      a._el.querySelector('details').open = true;
      window.b = {role: 'tool', name: 'read_file', _args: {path: 'b.txt'}, content: '', _state: 'run'}; add(b) }""")
    assert steps.count() == 0
    page.evaluate("() => { b._state = 'done'; redraw(b) }")
    page.get_by_text("Viewed 2 files").wait_for()
    assert steps.get_by_text("text", exact=True).is_visible()
    assert "_group" not in page.evaluate("() => JSON.stringify(chat, (k, v) => KEEP.has(k) ? undefined : v)")


def test_page_says_what_a_command_is_for(app, page):
    say(page, 'call run_command {"purpose": "Say hello", "command": "echo hi there"}')
    card = page.locator(".tool.ask")
    card.get_by_text("Say hello").wait_for()
    assert card.locator("pre").inner_text() == "echo hi there"  # the real command is always shown
    card.get_by_role("button", name="Allow", exact=True).click()
    page.get_by_text("DONE: hi there").wait_for()
    assert page.locator(".tool summary .label").inner_text() == "Say hello"
    for name, args, why in [("write_file", {"content": "old"}, "Start the notes"),
                            ("edit_file", {"old_text": "old", "new_text": "new"}, "Update the notes")]:
        say(page, f"call {name} " + json.dumps({"purpose": why, "path": "why.txt", **args}))
        card.get_by_text(why).wait_for()
        assert card.locator(".diff").count() == 1
        card.get_by_role("button", name="Allow", exact=True).click()
        page.locator("summary .why", has_text=why).wait_for()
        page.locator("#send:not(.busy)").wait_for()
    assert (app.work / "why.txt").read_text() == "new"


def test_page_deny(app, page):
    say(page, 'call write_file {"path": "no.txt", "content": "x"}')
    page.get_by_role("button", name="Don't allow").click()
    page.get_by_text("DONE: The user did not allow this").wait_for()
    assert not (app.work / "no.txt").exists()


def test_page_bad_edit_skips_approval(page):
    say(page, 'call edit_file {"path": "missing.txt", "old_text": "a", "new_text": "b"}')
    page.get_by_text("DONE: Error: FileNotFoundError").wait_for()


def test_page_stop(page):
    say(page, "slow")
    page.get_by_text("word word").wait_for()
    page.get_by_role("button", name="Stop").click()
    page.get_by_text("Stopped").wait_for()


def test_page_thinking_opens_while_running(page):
    def slow_click():  # a real click takes a moment, during which new words arrive
        page.locator(".bot summary").hover()
        page.mouse.down(); page.wait_for_timeout(150); page.mouse.up()

    say(page, "think")
    page.get_by_text("Thinking…").wait_for()
    slow_click()
    think = page.locator(".think")
    think.wait_for(state="visible", timeout=1000)
    before = think.inner_text()
    page.wait_for_timeout(300)
    assert len(think.inner_text()) > len(before)
    slow_click()
    think.wait_for(state="hidden", timeout=1000)
    slow_click()
    page.get_by_text("Finished").wait_for()
    assert think.is_visible() and "step119" in think.inner_text()


def test_page_shows_file_while_it_is_written(page):
    say(page, "draft")
    page.get_by_text(re.compile(r"Writing game\.js… \d+ tokens")).wait_for()
    page.locator(".draft summary").click()
    body = page.locator(".draft pre")
    page.get_by_text("line5", exact=False).first.wait_for()
    assert body.inner_text().startswith('let dice = "🎲";') and "<b>line1</b>" in body.inner_text()
    page.get_by_text("New file").wait_for()  # the real tool call replaces the preview
    assert page.locator(".draft").count() == 0
    page.get_by_role("button", name="Don't allow").click()
    page.get_by_text("DONE:").wait_for()


def test_page_explains_a_cut_off_file(app, page):
    say(page, "draft cut")
    page.get_by_text("Reached the length limit while writing game.js. Nothing was saved.").wait_for()
    page.get_by_text("Unfinished: game.js").click()
    assert "line39" in page.locator(".draft pre").inner_text() and not (app.work / "game.js").exists()
    say(page, "hello")
    page.get_by_text("DONE: hello").wait_for()
    sent = json.dumps(FakeModel.seen[-1])
    assert "while writing game.js" in sent and "line39" not in sent


def test_page_stop_while_writing(page):
    say(page, "draft")
    page.get_by_text(re.compile("Writing game")).wait_for()
    page.get_by_role("button", name="Stop").click()
    page.get_by_text("Stopped while writing game.js. Nothing was saved.").wait_for()


def test_page_never_renders_model_html(page):
    say(page, "<img src=x onerror=alert(1)> [x](javascript:alert(1)) **bold**")
    page.locator(".bot strong").wait_for()
    assert page.locator(".bot img, .bot a").count() == 0


# ---------- real model ----------
@live
def test_live_reuses_what_it_read(tmp_path):
    a = App(tmp_path, free_port())
    try:
        spec = [{"type": "function", "function": {k: t[k] for k in ("name", "description", "parameters")}}
                for g in a.get("/api/tools")["groups"] for t in g["tools"]]

        def ask(msgs):
            s = a.req("/api/chat", {"messages": msgs, "tools": spec, "max_tokens": 1500, "reasoning_effort": "low",
                                    "temperature": 0}, {"X-Token": a.token})[1]
            ev = [json.loads(x[6:]) for x in s.split("\n") if x.startswith("data: {")]
            u = next(e for e in ev if e.get("usage"))
            text = "".join((e["choices"][0]["delta"].get("content") or "") for e in ev if e.get("choices"))
            row = (u["usage"]["prompt_tokens"], u["usage"]["prompt_tokens_details"]["cached_tokens"])
            print(f"prompt {row[0]}, reused {row[1]}, read in {u['timings']['prompt_ms'] / 1000:.1f}s: {text[:60]!r}")
            return row, text

        s = {"role": "system", "content": "You are helpful."}
        h = [s, {"role": "user", "content": "The code word is PLUMBUS. Just say ok."}]
        _, t = ask(h)
        (n, reused), t = ask(h + [{"role": "assistant", "content": t}, {"role": "user", "content": "What is the code word?"}])
        assert reused > n * .8 and "PLUMBUS" in t.upper()
        (n, reused), t = ask([s, {"role": "user", "content": "Name one fruit. Reply with one word."}])
        print(f"new chat reused {reused} of {n}")
        assert reused > n * .8 and t and "PLUMBUS" not in t.upper()
    finally:
        a.stop()


if __name__ == "__main__":
    extra = [x for x in sys.argv[1:] if x != "--live"]
    if len(extra) != len(sys.argv) - 1:
        os.environ["GLIMMER_LIVE"] = "1"
    sys.exit(pytest.main([__file__, "-q", "-p", "no:cacheprovider", *extra]))
