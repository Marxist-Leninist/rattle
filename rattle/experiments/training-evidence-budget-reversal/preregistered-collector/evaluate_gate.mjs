// SPDX-License-Identifier: Apache-2.0
// Actual integrated host invoked on verified collector output.
// Requires exact native artifact from the previously published qualification.
import {readFileSync,writeFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
import assert from 'node:assert/strict';
import {createNativeRunner,evaluate} from './integrated-policy.mjs';
const hash=p=>createHash('sha256').update(readFileSync(p)).digest('hex');
const expected=process.argv[2],observed=JSON.parse(readFileSync('OBSERVED.json'));
assert.equal(observed.plan_sha256,expected);assert.equal(hash('PLAN.json'),expected);
assert.equal(hash('RUN-MANIFEST.json'),process.argv[3]);assert.equal(observed.receipt_manifest_sha256,process.argv[3]);assert.equal(hash('OBSERVED.json'),process.argv[4]);
const native=createNativeRunner(process.argv[5],'3b189036f5ea5a57940a0e62498076322e005ae9694b4f714f6dc5ddafca9720');
const prereg=JSON.parse(readFileSync('PLAN.json'));
const r=evaluate({a:observed.observed.slow_sgd,b:observed.observed.fast_sgd,plan:observed.plan,future:{axis:'tokens',target:prereg.future_target_tokens,estimand_id:'same-frozen-byte-target-and-cohort'}},native,new Set());
assert.equal(r.final_horizon.status,'abstain');assert.equal(r.final_horizon.order,0);
assert.equal(r.final_horizon.reason,'no_verified_final_horizon_intervals');
writeFileSync('GATE-RESULT.json',JSON.stringify(r,null,2)+'\n');
writeFileSync('NATIVE-FRAMES.json',JSON.stringify(native.records)+'\n');
console.log(JSON.stringify({observed:r.observed,final_horizon:r.final_horizon,native_calls:native.records.length},null,2));
