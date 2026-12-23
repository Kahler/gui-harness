# Glimmer

A local chat and agent app for Muse Glimmer 1.5 on Apple Silicon.

    ./run_ai                                   # opens http://127.0.0.1:8765
    ./run_ai --workspace ~/some/project        # let it work in another folder

Needs `mlx_vlm.server` (`uv tool install mlx-vlm`).

- **Files:** Glimmer can read the workspace freely. Edits show a diff, ask first, and can be undone.
- **Commands:** always ask first, and run in a macOS sandbox. They can write only to the workspace and a
  temporary folder, and can't read common secrets (SSH keys, keychains, browser data). They can still use
  the internet and read other files. The sandbox limits accidents; it is not a guarantee against hostile code.
- **Web:** `web_search` and `read_page` use [Tavily](https://tavily.com). Put `TAVILY_API_KEY=...` in `.env`.
  Searches and page addresses are sent to Tavily. Glimmer can open only links that a search returned or you typed.
- **Dictation:** the microphone button turns speech into text with Whisper large-v3-turbo, on this Mac. The first use
  downloads the model (1.6 GB). Recordings are never saved.
- **Steps:** Glimmer says what each command and file change is for. Finished steps fold into one line; file changes
  stay visible.
- **Chat names:** after the first answer, Glimmer names the chat in the background.
- **MCP:** put servers in `mcp.json` (`{"mcpServers": {...}}`). They run outside the sandbox.
- **Private data:** `chats/`, `undo/`, `workspace/`, `mcp.json` and `.env` stay out of Git.

## Tests

    uv run tests/test_app.py          # under a minute, no model needed; uses Google Chrome
    uv run tests/test_app.py --live   # also checks the real model
