#!/usr/bin/env python3
"""Exercise the opt-in Rattle HTTP example on loopback; no existing server or credentials."""
import http.client
import json
import os
from pathlib import Path
import re
import select
import subprocess
import sys

token = "disposable-rattle-http-smoke-token"
prefix = Path(__file__).resolve().parent
binary = Path(sys.argv[1]).resolve() if len(sys.argv) == 2 else prefix / "upstream/build/server"

def request(port, method, path, expected, body=None, authenticated=False):
    headers = {}
    payload = None
    if body is not None:
        headers["Content-Type"] = "application/json"
        payload = json.dumps(body)
    if authenticated:
        headers["Authorization"] = "Bearer " + token
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=4)
    try:
        conn.request(method, path, body=payload, headers=headers)
        resp = conn.getresponse()
        data = resp.read()
        if resp.status != expected:
            raise RuntimeError(f"{method} {path}: expected {expected}, got {resp.status}")
        return data
    finally:
        conn.close()

with subprocess.Popen(
    [str(binary), "0", "--quiet", "--workers", "2"],
    stdout=subprocess.PIPE,
    env={"PATH": os.defpath, "RATTLE_HTTP_TOKEN": token},
) as proc:
    try:
        if not select.select([proc.stdout], [], [], 10)[0]:
            raise RuntimeError("server did not announce a loopback port")
        announcement = proc.stdout.readline().decode("ascii").strip()
        m = re.fullmatch(r"listening on http://127\.0\.0\.1:([0-9]+)", announcement)
        if not m:
            raise RuntimeError(f"unexpected listen announcement: {announcement!r}")
        port = int(m[1])
        request(port, "GET", "/health", 200)
        request(port, "HEAD", "/health", 200)
        request(port, "POST", "/notes", 401, {"text": "blocked sample"})
        note = json.loads(request(port, "POST", "/notes", 201, {"text": "Rattle smoke"}, True))
        node = f"/notes/{int(note['id'])}"
        info = json.loads(request(port, "GET", node, 200))
        if info["text"] != "Rattle smoke":
            raise RuntimeError("the saved note differed from the submitted note")
        request(port, "DELETE", node, 204, authenticated=True)
        request(port, "GET", node, 404)
        print("7/7 loopback HTTP checks passed")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=3)
