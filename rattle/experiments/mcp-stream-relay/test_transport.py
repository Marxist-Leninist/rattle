# SPDX-License-Identifier: Apache-2.0
"""Reproducible loopback transport tests; no credentials or production dependencies."""
import concurrent.futures
import http.client
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

RELAY = Path(sys.argv[1]).resolve()
EVENT = threading.Event()
FRAME = b'data: {"event":"first"}\n\n'
SECOND = b'data: {"event":"second"}\n\n'
PRIVATE_TOOL = "owner_only"
CALLS = []

class Origin(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *args): pass
    def answer(self, status, body=b"", headers=()):
        self.send_response(status)
        for k, v in headers: self.send_header(k, v)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def do_GET(self):
        if self.path == "/.well-known/oauth-protected-resource":
            return self.answer(200, b'{"resource":"https://example.test/mcp"}')
        if self.path == "/authorize":
            return self.answer(302, headers=(("Location", "/login"),))
        if self.path != "/mcp":
            return self.answer(404)
        if self.headers.get("Authorization") != "Bearer demo-read":
            return self.answer(401, headers=(("WWW-Authenticate","Bearer"),))
        self.send_response(200)
        self.send_header("Content-Type","text/event-stream")
        self.send_header("Content-Length",str(len(FRAME)+len(SECOND)))
        self.end_headers()
        self.wfile.write(FRAME)
        self.wfile.flush()
        if EVENT.wait(4):
            self.wfile.write(SECOND)
    def do_POST(self):
        self.connection.settimeout(4)
        body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        token = self.headers.get("Authorization")
        if token not in ("Bearer demo-read", "Bearer demo-owner"):
            return self.answer(401, headers=(("WWW-Authenticate","Bearer"),))
        req = json.loads(body)
        name = req.get("params",{}).get("name")
        if name == PRIVATE_TOOL and token != "Bearer demo-owner":
            return self.answer(403)
        CALLS.append(name)
        return self.answer(200, body, (("Content-Type","application/json"),))

class Client(http.client.HTTPConnection):
    def __init__(self, path):
        super().__init__("example.test", timeout=5)
        self.path = str(path)
    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.path)

def wire_call(path, token, name, data=""):
    c = Client(path)
    try:
        req = json.dumps({"jsonrpc":"2.0","id":9,"method":"tools/call",
                          "params":{"name":name,"arguments":{"data":data}}}, ensure_ascii=False).encode()
        c.request("POST","/mcp",req,{"Authorization": token})
        res = c.getresponse()
        return res.status,res.read(),req
    finally:
        c.close()

def start(path, port, idle):
    p = subprocess.Popen([RELAY,path,str(port),str(idle)],stderr=subprocess.PIPE)
    for _ in range(500):
        if p.poll() is not None:
            raise AssertionError(p.communicate()[1].decode())
        if (path/"relay.sock").exists():
            return p
        time.sleep(.01)
    p.terminate()
    p.wait(3)
    raise AssertionError("relay socket did not appear")

def main():
    srv = ThreadingHTTPServer(("127.0.0.1",0),Origin)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever,daemon=True).start()
    with tempfile.TemporaryDirectory(prefix="mcp-relay-") as tmp:
        root = Path(tmp)
        root.chmod(0o755)
        assert subprocess.run([RELAY,root,str(srv.server_port),"3"],capture_output=True).returncode == 1
        root.chmod(0o700)
        proc = start(root,srv.server_port,3)
        path = root/"relay.sock"
        try:
            assert subprocess.run([RELAY,root,str(srv.server_port),"3"],capture_output=True).returncode == 1
            c = Client(path)
            c.request("GET","/.well-known/oauth-protected-resource")
            r = c.getresponse()
            assert r.status == 200 and json.loads(r.read())["resource"].endswith("/mcp")
            c.request("GET","/authorize")
            r = c.getresponse()
            assert r.status == 302 and r.getheader("Location") == "/login"
            r.read()
            c.request("GET","/mcp")
            r = c.getresponse()
            assert r.status == 401 and r.getheader("WWW-Authenticate") == "Bearer"
            r.read()
            c.close()
            assert wire_call(path,"Bearer demo-read",PRIVATE_TOOL)[0] == 403
            assert wire_call(path,"Bearer invalid","echo")[0] == 401
            code,payload,expected = wire_call(path,"Bearer demo-owner",PRIVATE_TOOL,"π跨"*400000)
            assert code == 200 and payload == expected and CALLS.count(PRIVATE_TOOL) == 1
            c = Client(path)
            c.request("GET","/mcp",headers={"Authorization":"Bearer demo-read"})
            r = c.getresponse()
            assert r.status == 200 and r.getheader("Content-Type") == "text/event-stream"
            assert r.read(len(FRAME)) == FRAME
            # The origin won't send the second event until we see the first.
            EVENT.set()
            assert r.read() == SECOND
            c.close()
            def call(i):
                code,out,req = wire_call(path,"Bearer demo-read","echo",str(i))
                return code == 200 and out == req
            with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
                assert all(pool.map(call,range(100)))
            assert CALLS.count("echo") == 100
            # Bare transport test for write half-close: origin replies only after EOF.
            with socket.create_server(("127.0.0.1",0)) as raw:
                half = root/"half"; half.mkdir(mode=0o700)
                peer = start(half,raw.getsockname()[1],3)
                try:
                    raw.settimeout(3)
                    with socket.socket(socket.AF_UNIX) as client:
                        client.settimeout(3)
                        client.connect(str(half/"relay.sock"))
                        client.sendall(b"request")
                        client.shutdown(socket.SHUT_WR)
                        with raw.accept()[0] as back:
                            back.settimeout(3)
                            assert back.makefile("rb").read() == b"request"
                            back.sendall(b"response")
                            back.shutdown(socket.SHUT_WR)
                            assert client.makefile("rb").read() == b"response"
                finally:
                    peer.terminate()
                    peer.wait(3)
            with socket.socket(socket.AF_UNIX) as idle:
                idle.settimeout(5)
                idle.connect(str(path))
                assert idle.recv(1) == b""
            assert proc.poll() is None
        finally:
            proc.terminate()
            proc.wait(3)
            srv.shutdown()
    print("PASS: private socket; discovery and redirect; origin 401/403; owner access; >2 MB byte parity; incremental SSE; 100 exactly-once calls; half-close; idle deadline")

if __name__ == "__main__":
    main()

