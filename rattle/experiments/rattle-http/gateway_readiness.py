#!/usr/bin/env python3
"""Readiness probes for an isolated loopback gateway with a synthetic fixture tool.

Not a browser OAuth login test. Requires a staging-only token and does not
print it. The fixture tool parity_probe must echo its nonce in structuredContent
and emit one MCP progress event ahead of the final result.
"""
import argparse
import http.client
import json
import os
from urllib.parse import urlparse

PROTOCOL = "2025-06-18"
ACCEPT = "application/json, text/event-stream"
NONCE = "rattle-http-readiness"
TOKEN_ENV = "RATTLE_PARITY_TEST_TOKEN"
MAX = 65536


def json_body(response):
    return json.loads(response.read(MAX))


def run(port, token):
    host = "127.0.0.1"
    origin = f"http://{host}:{port}"
    checks = {}
    session = None

    def req(method, path, payload=None, *, auth=True, accept=ACCEPT):
        conn = http.client.HTTPConnection(host, port, timeout=3)
        headers = {"Accept": accept, "MCP-Protocol-Version": PROTOCOL}
        if auth:
            headers["Authorization"] = "Bearer " + token
        if session:
            headers["Mcp-Session-Id"] = session
        data = None
        if payload is not None:
            data = json.dumps(payload)
            headers["Content-Type"] = "application/json"
        try:
            conn.request(method, path, data, headers)
            return conn, conn.getresponse()
        except BaseException:
            conn.close()
            raise

    def inspect(label, operation, validator):
        try:
            conn, response = operation()
            try:
                ok = bool(validator(response))
                checks[label] = {"http": response.status, "passed": ok}
                return ok
            finally:
                conn.close()
        except (OSError, ValueError, TypeError, AttributeError, http.client.HTTPException) as err:
            checks[label] = {"passed": False, "error": type(err).__name__}
            return False

    def rpc(method, rid=None, **params):
        msg = {"jsonrpc": "2.0", "method": method}
        if rid is not None:
            msg["id"] = rid
        if params:
            msg["params"] = params
        return msg

    def metadata(response):
        if response.status != 200:
            return False
        data = json_body(response)
        return (data.get("resource") == origin + "/mcp"
                and any(urlparse(u).scheme == "https" and urlparse(u).netloc
                        for u in data.get("authorization_servers", [])))

    def initialize(response):
        nonlocal session
        if response.status != 200:
            return False
        result = json_body(response).get("result", {})
        session = response.getheader("Mcp-Session-Id")
        return result.get("protocolVersion") == PROTOCOL and "tools" in result.get("capabilities", {})

    def event_pair(response):
        if (response.status != 200
                or not response.getheader("Content-Type", "").startswith("text/event-stream")):
            return False
        progress = False
        for _ in range(60):
            line = response.readline(8192)
            if not line:
                return False
            if not line.startswith(b"data:"):
                continue
            msg = json.loads(line[5:])
            if msg.get("method") == "notifications/progress":
                progress |= msg.get("params", {}).get("progressToken") == NONCE
            if msg.get("id") == 3:
                result = msg.get("result", {})
                return (progress and not result.get("isError")
                        and result.get("structuredContent", {}).get("nonce") == NONCE)
        return False

    inspect("oauth_discovery",
            lambda: req("GET", "/.well-known/oauth-protected-resource/mcp", auth=False),
            metadata)
    inspect("oauth_challenge",
            lambda: req("POST", "/mcp", rpc("ping", 0), auth=False),
            lambda r: r.status == 401 and "resource_metadata=" in r.getheader("WWW-Authenticate", ""))
    ready = inspect("mcp_initialize", lambda: req("POST", "/mcp", rpc(
        "initialize", 1, protocolVersion=PROTOCOL, capabilities={},
        clientInfo={"name": "loopback-parity", "version": "1"})), initialize)
    if not ready:
        for key in ("mcp_initialized", "mcp_tools_list", "mcp_streamed_call"):
            checks[key] = {"passed": False, "blocked_by": "mcp_initialize"}
    else:
        inspect("mcp_initialized", lambda: req("POST", "/mcp", rpc("notifications/initialized")),
                lambda r: r.status == 202)
        inspect("mcp_tools_list", lambda: req("POST", "/mcp", rpc("tools/list", 2)),
                lambda r: r.status == 200 and any(t.get("name") == "parity_probe"
                                                 for t in json_body(r).get("result", {}).get("tools", [])))
        inspect("mcp_streamed_call", lambda: req("POST", "/mcp", rpc(
            "tools/call", 3, name="parity_probe", arguments={"nonce": NONCE},
            _meta={"progressToken": NONCE})), event_pair)
    return checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", type=int)
    args = parser.parse_args()
    token = os.environ.get(TOKEN_ENV)
    if not token:
        parser.error(f"set {TOKEN_ENV} to the synthetic staging credential")
    details = run(args.port, token)
    print(json.dumps(details, indent=2))
    raise SystemExit(0 if all(x["passed"] for x in details.values()) else 1)
