"""Start the HTTP Data MCP server, run client_demo.py against it, save the output.

uv run python mcp_server/examples/run_demo.py
"""

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import IO

ROOT = Path(__file__).resolve().parents[2]
CLIENT = Path(__file__).with_name("client_demo.py")
OUTPUT = ROOT / "results" / "mcp_reuse_demo.txt"
HOST = "127.0.0.1"
PORT = 8001
DEMO_TOKEN = "demo-token-not-a-secret"
DEMO_CUSTOMER_ID = 1
STARTUP_TIMEOUT_S = 30.0
SERVER_CMD = [
    sys.executable,
    "-m",
    "mcp_server",
    "--transport",
    "http",
    "--host",
    HOST,
    "--port",
    str(PORT),
]


def wait_for_port(host: str, port: int, timeout_s: float) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        with socket.socket() as sock:
            sock.settimeout(0.5)
            if sock.connect_ex((host, port)) == 0:
                return True
        time.sleep(0.3)
    return False


def run_client(server_log: IO[str]) -> tuple[int, str]:
    """Run the demo client against a freshly started server; return (exit code, output)."""
    env = {**os.environ, "MCP_TOKENS": json.dumps({DEMO_TOKEN: DEMO_CUSTOMER_ID})}
    server = subprocess.Popen(
        SERVER_CMD, cwd=ROOT, env=env, stdout=server_log, stderr=server_log, text=True
    )
    try:
        if not wait_for_port(HOST, PORT, STARTUP_TIMEOUT_S):
            return 1, f"server did not open port {PORT} within {STARTUP_TIMEOUT_S}s\n"
        client_env = {**os.environ, "MCP_URL": f"http://{HOST}:{PORT}/mcp", "MCP_TOKEN": DEMO_TOKEN}
        client = subprocess.run(
            [sys.executable, str(CLIENT)],
            cwd=ROOT,
            env=client_env,
            capture_output=True,
            text=True,
            check=False,
        )
    finally:
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()
    output = client.stdout + (f"\nSTDERR\n{client.stderr}" if client.stderr else "")
    return client.returncode, output


def main() -> int:
    with tempfile.TemporaryFile(mode="w+", encoding="utf-8") as server_log:
        code, output = run_client(server_log)
        if code != 0:
            server_log.seek(0)
            output += f"\nSERVER LOG\n{server_log.read()}"
    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text(output, encoding="utf-8")
    print(output)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
