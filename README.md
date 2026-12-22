# Glimmer

A local chat and agent app for Muse Glimmer 1.5 on Apple Silicon.

    uv run app.py                              # opens http://127.0.0.1:8765
    uv run app.py --workspace ~/some/project   # let it work in another folder

Needs `mlx_vlm.server` (`uv tool install mlx-vlm`).

- **Files:** Glimmer can read the workspace freely. Edits show a diff, ask first, and can be undone.
- **Commands:** always ask first, and run in a macOS sandbox. They can write only to the workspace and a
  temporary folder, and can't read common secrets (SSH keys, keychains, browser data). They can still use
  the internet and read other files. The sandbox limits accidents; it is not a guarantee against hostile code.
- **MCP:** put servers in `mcp.json` (`{"mcpServers": {...}}`). They run outside the sandbox.
- **Private data:** `chats/`, `undo/`, `workspace/` and `mcp.json` stay out of Git.

## Tests

    uv run tests/test_app.py          # about 10 seconds, no model needed; uses Google Chrome
    uv run tests/test_app.py --live   # also checks the real model
