const assert = require("assert");
const rattle = require("./rattle_openq.node");
assert.strictEqual(rattle.ctSelect(1, 424242, 999999), 424242);
assert.strictEqual(rattle.ctSelect(0, 424242, 999999), 999999);
const buf = new Uint8Array(64);
assert.strictEqual(rattle.sliceValid(buf, 8, 32), true);
assert.strictEqual(rattle.sliceValid(buf, 48, 32), false);
console.log("NODE_JS_NAPI_LIVE_PASS: ctSelect + Uint8Array proved slice guard verified");
