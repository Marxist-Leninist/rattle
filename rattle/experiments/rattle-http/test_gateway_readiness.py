from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json, threading
from gateway_readiness import run, NONCE, PROTOCOL
class Fixture(BaseHTTPRequestHandler):
    fail = None
    def log_message(self,*args): pass
    def answer(self,status,body=b"",mtype="application/json",headers=None):
        self.send_response(status)
        self.send_header("Content-Type",mtype)
        self.send_header("Content-Length",str(len(body)))
        for k,v in (headers or {}).items(): self.send_header(k,v)
        self.end_headers()
        self.wfile.write(body)
    def do_GET(self):
        if self.fail=="oauth": self.answer(404); return
        self.answer(200,json.dumps({"resource":f"http://127.0.0.1:{self.server.server_port}/mcp","authorization_servers":["https://example.invalid"]}).encode())
    def do_POST(self):
        req=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.headers.get("Authorization") != "Bearer smoke-fixture-only":
            self.answer(401,headers={"WWW-Authenticate":'Bearer resource_metadata="http://127.0.0.1/metadata"'}); return
        method=req["method"]
        if method=="notifications/initialized": self.answer(202); return
        if self.fail=="mcp" and method=="initialize": self.answer(404); return
        result={
            "initialize":{"protocolVersion":PROTOCOL,"capabilities":{"tools":{}}},
            "tools/list":{"tools":[{"name":"parity_probe"}]},
            "tools/call":{"structuredContent":{"nonce":NONCE}},
        }[method]
        msg={"jsonrpc":"2.0","id":req["id"],"result":result}
        if method=="tools/call":
            if self.fail=="sse": self.answer(200,json.dumps(msg).encode()); return
            first={"jsonrpc":"2.0","method":"notifications/progress","params":{"progressToken":NONCE}}
            body="".join("data: "+json.dumps(item)+"\n\n" for item in [first,msg]).encode()
            self.answer(200,body,"text/event-stream"); return
        self.answer(200,json.dumps(msg).encode())
for case in (None,"oauth","mcp","sse"):
    Fixture.fail=case
    with ThreadingHTTPServer(("127.0.0.1",0),Fixture) as s:
        t=threading.Thread(target=s.serve_forever,daemon=True);t.start()
        try: result=run(s.server_port,"smoke-fixture-only")
        finally: s.shutdown();t.join()
    failed=[k for k,v in result.items() if not v["passed"]]
    assert (not failed) if case is None else {
        "oauth":"oauth_discovery","mcp":"mcp_initialize","sse":"mcp_streamed_call"}[case] in failed
    print(case or "positive",failed)
