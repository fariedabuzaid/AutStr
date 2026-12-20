"""Minimal MCP server (stdio, JSON-RPC 2.0) with one tool, `run`, that executes
a command in the sbx sandbox.

Why not the Bash tool: Claude's Bash tool hands its command line to a shell on
the host, so in `sbx printf %s "$SECRET"` the host shell expands `$SECRET`
(and performs redirections such as `>> $GITHUB_ENV`) before sbx clears the
environment. This server passes the command string as a single argv element
to sbx, which runs it with `bash -c` *inside* the sandbox, where the
environment is empty. No host shell is involved.

The server is installed root-owned outside the workspace by sbx-setup.sh and
started by Claude Code with an empty environment (see implement.yml and
prepare-release.yml). Standard library only; run with `python3 -I`.

Resources: a sandboxed command that eats the runner's memory takes the runner
down with it ("The hosted runner lost communication with the server", the #78
run). So each command runs at lower CPU priority, is the kernel's first OOM
victim, and is killed by a watchdog once its process tree's resident memory
passes MEM_LIMIT; the agent is told so and can retry with a smaller input.
"""
import json
import os
import signal
import subprocess
import sys
import tempfile
import time

SBX = "/usr/local/bin/sbx"
TIMEOUT = 1800  # seconds per command
LIMIT = 30000   # characters of output returned to the agent
POLL = 0.5      # seconds between memory checks
PAGE = os.sysconf("SC_PAGE_SIZE")


def _mem_total() -> int:
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 16 * 2**30


# Bytes of resident memory a command's process tree may use: 60 % of the
# machine (about 9.5 GB on a 16 GB runner), leaving room for Claude Code and
# the runner itself.
MEM_LIMIT = int(_mem_total() * 0.6)


def _tree_rss(root: int) -> int:
    """Resident bytes of `root` and all its descendants (host /proc)."""
    children, rss = {}, {}
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        try:
            with open(f"/proc/{name}/stat") as f:
                fields = f.read().rsplit(")", 1)[1].split()
            with open(f"/proc/{name}/statm") as f:
                rss[int(name)] = int(f.read().split()[1]) * PAGE
        except (OSError, IndexError, ValueError):
            continue
        children.setdefault(int(fields[1]), []).append(int(name))
    total, todo, seen = 0, [root], set()
    while todo:
        pid = todo.pop()
        if pid in seen:
            continue
        seen.add(pid)
        total += rss.get(pid, 0)
        todo.extend(children.get(pid, ()))
    return total


def _deprioritise() -> None:
    """In the child before exec: lower CPU priority, first OOM victim."""
    try:
        os.nice(10)
    except OSError:
        pass
    try:
        with open("/proc/self/oom_score_adj", "w") as f:
            f.write("1000")
    except OSError:
        pass

TOOL = {
    "name": "run",
    "description": (
        "Run one shell command in the project's sandbox (bash -c inside a "
        "bubblewrap sandbox: no network, empty environment, the project's venv "
        "on PATH, the repository as working directory, .git read-only). "
        "Pipes, && and redirections work inside the command. Returns the exit "
        "code and the combined stdout/stderr (long output is shortened in the "
        "middle). A command is killed after 30 minutes, or when its processes "
        "together use more than about 60 % of the machine's memory."
    ),
    "inputSchema": {
        "type": "object",
        "properties": {"command": {"type": "string", "description": "Shell command, e.g. python -m pytest -q tests/test_exmod.py"}},
        "required": ["command"],
    },
}


def run(command: str) -> str:
    with tempfile.TemporaryFile() as buf:
        proc = subprocess.Popen(
            [SBX, command], stdin=subprocess.DEVNULL, stdout=buf,
            stderr=subprocess.STDOUT, env={"PATH": "/usr/bin:/bin"},
            preexec_fn=_deprioritise,
        )
        start, code, peak = time.monotonic(), None, 0
        while code is None:
            try:
                code = proc.wait(timeout=POLL)
                break
            except subprocess.TimeoutExpired:
                pass
            peak = max(peak, _tree_rss(proc.pid))
            if peak > MEM_LIMIT:
                code = (f"killed: the command's processes used {peak / 2**30:.1f} GB, "
                        f"more than the limit of {MEM_LIMIT / 2**30:.1f} GB")
            elif time.monotonic() - start > TIMEOUT:
                code = f"timeout after {TIMEOUT} s"
            else:
                continue
            _kill_tree(proc)
        buf.seek(0)
        out = buf.read().decode("utf-8", "replace")
    if len(out) > LIMIT:
        half = LIMIT // 2
        out = out[:half] + f"\n[... {len(out) - LIMIT} characters omitted ...]\n" + out[-half:]
    return f"exit code: {code}\n{out}"


def _kill_tree(proc: subprocess.Popen) -> None:
    """Kill the sandbox. bwrap's --die-with-parent takes the namespace down
    with it; the descendants are killed as well in case one escaped that."""
    pids = [proc.pid]
    try:
        children = {}
        for name in os.listdir("/proc"):
            if name.isdigit():
                try:
                    with open(f"/proc/{name}/stat") as f:
                        children.setdefault(int(f.read().rsplit(")", 1)[1].split()[1]), []).append(int(name))
                except (OSError, IndexError, ValueError):
                    pass
        i = 0
        while i < len(pids):
            pids.extend(children.get(pids[i], ()))
            i += 1
    except OSError:
        pass
    for pid in pids:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
    proc.wait()


def reply(msg_id, result=None, error=None) -> None:
    msg = {"jsonrpc": "2.0", "id": msg_id}
    if error is not None:
        msg["error"] = error
    else:
        msg["result"] = result
    sys.stdout.write(json.dumps(msg) + "\n")
    sys.stdout.flush()


def main() -> None:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            reply(None, error={"code": -32700, "message": "parse error"})
            continue
        method, msg_id = msg.get("method"), msg.get("id")
        if msg_id is None:  # notification (e.g. notifications/initialized)
            continue
        if method == "initialize":
            version = (msg.get("params") or {}).get("protocolVersion", "2024-11-05")
            reply(msg_id, {"protocolVersion": version, "capabilities": {"tools": {}},
                           "serverInfo": {"name": "sbx", "version": "1"}})
        elif method == "ping":
            reply(msg_id, {})
        elif method == "tools/list":
            reply(msg_id, {"tools": [TOOL]})
        elif method == "tools/call":
            params = msg.get("params") or {}
            command = (params.get("arguments") or {}).get("command")
            if params.get("name") != "run" or not isinstance(command, str) or not command.strip():
                reply(msg_id, error={"code": -32602, "message": "call the tool 'run' with a non-empty 'command'"})
                continue
            text = run(command)
            failed = not text.startswith("exit code: 0\n")
            reply(msg_id, {"content": [{"type": "text", "text": text}], "isError": failed})
        else:
            reply(msg_id, error={"code": -32601, "message": f"unknown method {method}"})


if __name__ == "__main__":
    main()
