import { spawnSync } from "node:child_process";
import { Buffer } from "node:buffer";
const [python, bridge, worker] = process.argv.slice(2);
if (!python || !bridge || !worker) throw new Error("usage: node bridge.mjs PYTHON BRIDGE WORKER");
const payload = Buffer.from("hello from JS\n", "utf8");
const p = spawnSync(python, [bridge, worker], {
  input: payload, maxBuffer: 8192, timeout: 5000, shell: false
});
if (p.error || p.status !== 0) throw p.error || new Error("worker failed");
if (!p.stdout.equals(payload)) throw new Error("echo mismatch");
process.stdout.write(p.stdout);
