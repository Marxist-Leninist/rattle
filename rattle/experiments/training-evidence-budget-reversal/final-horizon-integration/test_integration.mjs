import assert from 'node:assert/strict';
import {readFileSync,writeFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
import {spawnSync} from 'node:child_process';
import {assess,observedReversal} from './observed-policy.mjs';
import {evaluate,createNativeRunner,makeEvidence,canonicalDigest} from './integrated-policy.mjs';
const path=process.argv[2]||'./horizon_runtime.elf';
const digest=createHash('sha256').update(readFileSync(path)).digest('hex');
const native=createNativeRunner(path,digest);
const original=readFileSync('observed-original.mjs','utf8');
assert.equal(original.slice(original.indexOf('"use strict";'),original.indexOf('function run(){'))+"\nexport {intervalOrder,reverse,armFields,fields,valid,sameScope,sameArm,distinctArms,credit,assess,independent,observedReversal};\n",readFileSync('observed-policy.mjs','utf8'));
const orig=spawnSync(process.execPath,['observed-original.mjs'],{encoding:'utf8',timeout:15000});assert.equal(orig.status,0);assert(!orig.stderr);const oldRegression=JSON.parse(orig.stdout);
const a={study:"frozen-synthetic-01",arm_id:"dense",config_digest:"dense-fixed",cohort_digest:"seed-1-3",continuation_id:"dense-run1",metric:"bpb",unit:"microbpb",evaluation:"heldout",holdout:"set1",tokenizer:"t1",source_manifest:"m1",device_profile:"d1",timing_protocol:"wall1",budget_axis:"tokens",evidence:"point_or_interval",tokens:1000,gpu_ticks:100,params:100,steps:100,warmup:10,seeds:3,lower:300,upper:300};
const b={...a,arm_id:"loop",config_digest:"loop-fixed",continuation_id:"loop-run1",lower:350,upper:350};
const plan={axis:"tokens",target:1000,min_tokens:500,min_gpu_ticks:50,min_params:100,min_seeds:3,min_tpp_milli:2000};
const future={axis:"tokens",target:10000,estimand_id:"heldout-bpb-frozen-cohort-mean"};
const model={kind:"monotone_nonincreasing_common_floor",floor:50};
function prior(r,loss){return {...r,tokens:500,gpu_ticks:50,steps:50,lower:loss,upper:loss};}
const histories={a:[prior(a,400),a],b:[prior(b,410),b]},base={a,b,plan,future,model,histories},cov='a'.repeat(64);
function evidence(q,intervals){return {a:makeEvidence(q.a,q.future,q.plan,...intervals[0],"synthetic-independent-coverage-fixture",cov),b:makeEvidence(q.b,q.future,q.plan,...intervals[1],"synthetic-independent-coverage-fixture",cov)};}
const approvals=e=>new Set([canonicalDigest(e.a),canonicalDigest(e.b)]),results=[];
function check(name,q,wantOrder,wantReason,approved=new Set(),wantWorld=null){
 const start=native.records.length,r=evaluate(q,native,approved),fallback=q&&typeof q==="object"?q:{};
 assert.deepEqual(r.observed,assess(fallback.a,fallback.b,fallback.plan),name+" old gate changed");
 assert.equal(r.final_horizon.order,wantOrder,name+JSON.stringify(r.final_horizon));assert.equal(r.final_horizon.reason,wantReason,name);
 if(wantWorld)assert.equal(r.final_horizon.worlds.state,wantWorld,name);
 assert.equal(r.native_receipt.frame_count,native.records.length-start);assert.equal(r.native_receipt.frames_sha256,canonicalDigest(native.records.slice(start)));
 results.push({name,request:q??null,approved:[...approved],result:r});return r;
}
const no=check('strong observed A future unknown',base,0,'no_verified_final_horizon_intervals',new Set(),'constructive_opposite_worlds');
assert(no.observed.eligible&&no.observed.order===1);assert.deepEqual(no.final_horizon.worlds.worlds.map(w=>w.endpoints),[[300,350],[300,50]]);assert.deepEqual(no.final_horizon.worlds.worlds.map(w=>w.strict_order),[1,2]);
const small={...base,plan:{...plan,min_tokens:2000}},provisional=check('tiny provisional A',small,0,'no_verified_final_horizon_intervals',new Set(),'constructive_opposite_worlds');assert(!provisional.observed.eligible&&provisional.observed.order===1);
const reversed={...base,a:b,b:a,histories:{a:histories.b,b:histories.a}},rr=check('symmetric B',reversed,0,'no_verified_final_horizon_intervals',new Set(),'constructive_opposite_worlds');assert.deepEqual(rr.final_horizon.worlds.worlds.map(w=>w.endpoints),[[350,300],[50,300]]);
const floorA={...a,lower:50,upper:50};check('floor exception',{...base,a:floorA,histories:{a:[prior(floorA,100),floorA],b:histories.b}},0,'no_verified_final_horizon_intervals',new Set(),'floor_precludes_strict_overtake_but_tie_possible');
const tieB={...b,lower:300,upper:300};check('equal latest',{...base,b:tieB,histories:{a:histories.a,b:[prior(tieB,400),tieB]}},0,'no_verified_final_horizon_intervals',new Set(),'equal_latest_no_strict_observed_order');
for(const [name,ints,rank,reason] of [
 ['future A',[[100,120],[150,190]],1,'reviewed_final_intervals_strictly_separated'],
 ['future B reversal',[[240,260],[90,120]],2,'reviewed_final_intervals_strictly_separated'],
 ['overlap',[[100,200],[150,250]],0,'final_intervals_overlap_or_touch'],
 ['touch',[[100,150],[150,200]],0,'final_intervals_overlap_or_touch'],
 ['point tie',[[100,100],[100,100]],0,'final_intervals_overlap_or_touch'],
 ['contradict floor',[[0,49],[100,120]],0,'interval_inconsistent_with_assumed_continuations'],
 ['contradict upper',[[301,350],[90,100]],0,'interval_inconsistent_with_assumed_continuations']
]){const e=evidence(base,ints);check(name,{...base,finalIntervals:e},rank,reason,approvals(e));}
const e=evidence(base,[[100,120],[150,190]]),ok=approvals(e);
check('untrusted self approval',{...base,finalIntervals:e,approved:[...ok]},0,'interval_receipt_not_independently_approved');
check('one reviewed',{...base,finalIntervals:e},0,'interval_receipt_not_independently_approved',new Set([canonicalDigest(e.a)]));
check('altered prior approved interval',{...base,finalIntervals:{a:{...e.a,lower:90},b:e.b}},0,'interval_receipt_not_independently_approved',ok);
for(const [key,val] of [["target",9999],["horizon",8999],["estimand_id","trainloss"],["axis","gpu_time"],["current_digest","f".repeat(64)],["scope",{...e.a.scope,holdout:"wrong"}],["arm",{...e.a.arm,config_digest:"other"}],["arm",{...e.a.arm,cohort_digest:"different"}],["arm",{...e.a.arm,continuation_id:"fresh"}]]){
 let changed={a:{...e.a,[key]:val},b:e.b};check("reviewed mismatch "+key+" "+results.length,{...base,finalIntervals:changed},0,'mismatched_final_scope_identity_horizon_or_estimand',approvals(changed));
}
for(const [key,val] of [["upper",99],["lower",-1],["upper",1e12+1],["coverage_artifact_sha256","not-digest"],["coverage_method",""],["kind","early_interval"],["lower",null]]){
 let changed={a:{...e.a,[key]:val},b:e.b};check("malformed "+key+" "+results.length,{...base,finalIntervals:changed},0,'malformed_interval_evidence',approvals(changed));
}
const swap={a:e.b,b:e.a};check('swapped receipts',{...base,finalIntervals:swap},0,'mismatched_final_scope_identity_horizon_or_estimand',approvals(swap));
check('missing interval',{...base,finalIntervals:{a:e.a}},0,'no_verified_final_horizon_intervals',ok);
check('missing future',{...base,future:null},0,'missing_or_invalid_future_horizon');
check('zero horizon',{...base,future:{...future,target:plan.target}},0,'missing_or_invalid_future_horizon');
check('different axis',{...base,future:{...future,axis:"gpu_time"}},0,'missing_or_invalid_future_horizon');
check('malformed request',null,0,'invalid_observed_input');
check('unmatched scope',{...base,b:{...b,holdout:"other"}},0,'incomparable_observed_scope');
check('duplicate arm',{...base,b:{...b,arm_id:a.arm_id}},0,'incomparable_observed_scope');
let x=check('nonmonotone history',{...base,histories:{a:[prior(a,200),a],b:histories.b}},0,'no_verified_final_horizon_intervals');assert.equal(x.final_horizon.worlds.reason,'history_not_exact_monotone_or_same_arm');
x=check('wrong latest',{...base,histories:{a:[prior(a,400),{...a,lower:301,upper:301}],b:histories.b}},0,'no_verified_final_horizon_intervals');assert.equal(x.final_horizon.worlds.reason,'history_latest_not_observed_record');
x=check('no common floor',{...base,model:null},0,'no_verified_final_horizon_intervals');assert.equal(x.final_horizon.worlds.reason,'no_common_floor_continuation_model');
const futureA={...a,tokens:10000,gpu_ticks:1000,steps:1000,lower:260,upper:260},futureB={...b,tokens:10000,gpu_ticks:1000,steps:1000,lower:120,upper:120},latePlan={...plan,target:10000};
assert.equal(observedReversal(a,b,futureA,futureB,plan,latePlan).state,"observed_reversal");assert.equal(native.call(4,1,2),1);assert.equal(observedReversal(a,b,futureB,futureA,plan,latePlan).reason,"arm_identity_or_continuation_mismatch");
let grid=0,world=0;for(let i=0;i<5;i++)for(let j=i;j<5;j++)for(let k=0;k<5;k++)for(let l=k;l<5;l++){
 const g=Array.from({length:j-i+1},(_,z)=>i+z),h=Array.from({length:l-k+1},(_,z)=>k+z);const want=g.every(x=>h.every(y=>x<y))?1:h.every(y=>g.every(x=>y<x))?2:0;
 assert.equal(native.call(6,1,i,j,k,l),want);grid++;
}
for(let f=0;f<4;f++)for(let x=f;x<6;x++)for(let y=f;y<6;y++){
 const want=x<y?(x===f?3:1):y<x?(y===f?4:2):0;assert.equal(native.call(7,f,x,y,1+((x+y)%7)),want);world++;
}
for(const bad of [[6,2,1,2,3,4],[6,1,3,2,4,5],[7,0,1,2,0],[7,5,4,6,1],[7,0,1e12+1,2,1]])assert.throws(()=>native.call(...bad),/native_rejected/);
assert.throws(()=>createNativeRunner(path,'0'.repeat(64)),/native_artifact_identity/);
const frames=JSON.stringify(native.records),receipts=JSON.stringify(results);writeFileSync('native-frames.json',frames);writeFileSync('integration-receipts.json',receipts);
const report={actual_host_scenarios:results.length,all_old_gate_outputs_unchanged:true,passed_new_scenarios:results.length,original_regression:oldRegression,native_calls:native.records.length,native_op_counts:Object.fromEntries([...new Set(native.records.map(x=>x.op))].map(op=>[op,native.records.filter(r=>r.op===op).length])),native_independent_interval_grid:grid,native_independent_world_grid:world,native_invalid_numeric_controls:5,native_artifact_mismatch_control:1,real_later_reversal_synthetic_same_arm_control:true,swapped_late_arm_control:true,native_elf_sha256:digest,native_frames_sha256:createHash('sha256').update(frames).digest('hex'),host_receipts_sha256:createHash('sha256').update(receipts).digest('hex'),scope:"synthetic host and actual native numeric checker; registry provenance and interval coverage not authenticated or mathematically certified"};
writeFileSync('integration-result.json',JSON.stringify(report,null,2)+'\n');console.log(JSON.stringify(report,null,2));
