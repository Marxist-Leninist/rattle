// SPDX-License-Identifier: Apache-2.0
import {createHash} from 'node:crypto';
import {readFileSync} from 'node:fs';
import {spawnSync} from 'node:child_process';
import {assess,valid,sameScope,sameArm,distinctArms,credit,intervalOrder,fields,armFields} from './observed-policy.mjs';
const MAX=(1n<<64n)-1n,LIM=1e12;
const idkeys=[...armFields,"params","warmup","seeds"];
const text=x=>typeof x==="string"&&x.length>0;
const uint=x=>Number.isSafeInteger(x)&&x>=0;
const digest=x=>typeof x==="string"&&/^[0-9a-f]{64}$/.test(x);
const select=(o,ks)=>Object.fromEntries(ks.map(k=>[k,o[k]]));
const canon=x=>Array.isArray(x)?x.map(canon):x!==null&&typeof x==="object"?Object.fromEntries(Object.keys(x).sort().map(k=>[k,canon(x[k])])):x;
const hash=x=>createHash('sha256').update(x).digest('hex');
export const canonicalDigest=x=>hash(JSON.stringify(canon(x)));
const same=(a,b)=>canonicalDigest(a)===canonicalDigest(b);
const sameKeys=(o,keys)=>o&&typeof o==="object"&&!Array.isArray(o)&&Object.keys(o).sort().join()===keys.slice().sort().join();
const comparable=(a,b,p)=>distinctArms(a,b)&&sameScope(a,b)&&a.budget_axis===p.axis&&credit(a)===p.target&&credit(b)===p.target&&[a,b].every(r=>r.evaluation==="heldout"&&r.evidence==="point_or_interval");
export function createNativeRunner(exe,expectedSha){
 if(!digest(expectedSha)||hash(readFileSync(exe))!==expectedSha)throw Error("native_artifact_identity");
 const records=[];
 function call(op,...args){
  if(!uint(op)||op>255||args.length>10||!args.every(uint))throw Error("native_input_domain");
  const frame=Buffer.alloc(81);frame[0]=op;
  args.forEach((value,i)=>frame.writeBigUInt64BE(BigInt(value),1+8*i));
  const z=spawnSync(exe,[],{input:frame,timeout:2000,maxBuffer:1024});
  if(z.status!==0||z.error||z.stdout.length!==8||z.stderr.length)throw Error("native_process_failure");
  const value=z.stdout.readBigUInt64LE();
  records.push({op,frame:frame.toString('hex'),output:z.stdout.toString('hex')});
  if(value===MAX)throw Error("native_rejected_numeric_domain");
  if(value>4n)throw Error("native_invalid_status");
  return Number(value);
 }
 return {call,records,artifact_sha256:expectedSha};
}
function observedNumeric(a,b,p,observed,native){
 const eq=(actual,want)=>{if(actual!==Number(want))throw Error("native_observed_disagreement");return actual;};
 const scoped=distinctArms(a,b)&&sameScope(a,b)&&a.budget_axis===p.axis&&[a,b].every(r=>r.evaluation==="heldout"&&r.evidence==="point_or_interval");
 const budget=eq(native.call(1,p.axis==="tokens"?1:2,a.tokens,b.tokens,a.gpu_ticks,b.gpu_ticks,p.target),credit(a)===p.target&&credit(b)===p.target);
 const ready=r=>eq(native.call(3,r.tokens,r.gpu_ticks,r.params,r.steps,r.seeds,p.min_tokens,p.min_gpu_ticks,p.min_params,r.warmup,p.min_seeds),r.tokens>=p.min_tokens&&r.gpu_ticks>=p.min_gpu_ticks&&r.params>=p.min_params&&r.steps>=r.warmup&&r.seeds>=p.min_seeds);
 const tpp=r=>eq(native.call(2,r.tokens,r.params,p.min_tpp_milli),BigInt(r.tokens)*1000n>=BigInt(r.params)*BigInt(p.min_tpp_milli));
 const order=eq(native.call(0,a.lower,a.upper,b.lower,b.upper),intervalOrder([a.lower,a.upper],[b.lower,b.upper]));
 const ar=ready(a),br=ready(b),at=tpp(a),bt=tpp(b);
 const eligible=eq(native.call(5,Number(scoped),budget,ar,br,at,bt,order),observed.eligible?observed.order:0);
 return {scoped,budget,ar,br,at,bt,order,eligible};
}
const evidenceKeys=["kind","scope","arm","current_digest","axis","target","horizon","estimand_id","lower","upper","coverage_method","coverage_artifact_sha256"];
export function makeEvidence(r,future,p,lower,upper,coverageMethod,coverageArtifact){
 return {kind:"final_horizon_interval_v1",scope:select(r,fields),arm:select(r,idkeys),current_digest:canonicalDigest(r),axis:future.axis,target:future.target,horizon:future.target-p.target,estimand_id:future.estimand_id,lower,upper,coverage_method:coverageMethod,coverage_artifact_sha256:coverageArtifact};
}
function review(e,r,p,future,approved){
 if(!sameKeys(e,evidenceKeys)||e.kind!=="final_horizon_interval_v1"||![e.lower,e.upper].every(uint)||e.lower>e.upper||e.upper>LIM||!text(e.coverage_method)||!digest(e.coverage_artifact_sha256)||!digest(e.current_digest))return {reason:"malformed_interval_evidence"};
 if(!same(e.scope,select(r,fields))||!same(e.arm,select(r,idkeys))||e.current_digest!==canonicalDigest(r)||e.axis!==future.axis||e.target!==future.target||e.horizon!==future.target-p.target||e.estimand_id!==future.estimand_id)return {reason:"mismatched_final_scope_identity_horizon_or_estimand"};
 const receipt=canonicalDigest(e);
 if(!(approved instanceof Set)||!approved.has(receipt))return {reason:"interval_receipt_not_independently_approved"};
 return {receipt};
}
function constructive(model,histories,a,b,p,future,native){
 if(!model||!histories)return {reason:"no_common_floor_continuation_model"};
 if(model.kind!=="monotone_nonincreasing_common_floor"||!uint(model.floor)||model.floor>LIM)return {reason:"invalid_floor_assumption"};
 const hs=[histories.a,histories.b],last=[a,b];
 if(!hs.every(x=>Array.isArray(x)&&x.length>0&&x.length<=4096)||hs[0].length!==hs[1].length)return {reason:"invalid_or_unmatched_history"};
 for(let i=0;i<hs[0].length;i++){
  const x=hs[0][i],y=hs[1][i];
  if(!valid(x)||!valid(y)||!sameScope(x,a)||!sameScope(y,b)||!distinctArms(x,y)||credit(x)!==credit(y))return {reason:"invalid_or_unmatched_history"};
  for(let k=0;k<2;k++){const r=hs[k][i],prev=hs[k][i-1];if(!sameArm(r,last[k])||r.evaluation!=="heldout"||r.evidence!=="point_or_interval"||r.lower!==r.upper||r.lower<model.floor||r.upper>LIM||(prev&&(!sameArm(prev,r)||credit(r)<=credit(prev)||prev.lower<r.lower)))return {reason:"history_not_exact_monotone_or_same_arm"};}
 }
 if(!hs.every((x,k)=>same(x.at(-1),last[k])))return {reason:"history_latest_not_observed_record"};
 const floor=model.floor,h=future.target-p.target,x=a.lower,y=b.lower;
 const code=native.call(7,floor,x,y,h);
 const expected=x<y?(floor<x?1:3):y<x?(floor<y?2:4):0;
 if(code!==expected)throw Error("native_world_disagreement");
 const base={assumption:"hypothetical monotone common floor, not established for real training",floor,horizon:h,history_digests:hs.map(canonicalDigest),native_code:code,proof:"TrialLimits.antt opposite_worlds/attainable_bounds/floor_persists"};
 if(code===1||code===2){
  const reverse=code===1?[x,floor]:[floor,y];
  return {...base,state:"constructive_opposite_worlds",worlds:[{endpoints:[x,y],strict_order:code,recipe:"hold both newest values for all h future observations"},{endpoints:reverse,strict_order:3-code,recipe:"hold current winner; move other to floor at first future observation, hold through h"}]};
 }
 return {...base,state:code===3||code===4?"floor_precludes_strict_overtake_but_tie_possible":"equal_latest_no_strict_observed_order"};
}
// Registry is separately supplied by the trusted host; not authenticated here.
export function evaluate(request,native,trustedReviewDigests=new Set()){
 const {a,b,plan,future,finalIntervals,model,histories}=request&&typeof request==="object"&&!Array.isArray(request)?request:{};
 let observed=assess(a,b,plan),start=native.records.length,numeric=null,worlds=null;
 const finish=(status,reason,order=0,review_receipts=[])=>{
  let rows=native.records.slice(start);
  return {observed,current_numeric:numeric,final_horizon:{status,reason,order,review_receipts,worlds},native_receipt:{artifact_sha256:native.artifact_sha256,frame_count:rows.length,frames_sha256:canonicalDigest(rows)},scope:"current matched-budget evidence and conditional future interval order; no authentication, certified coverage or causal extrapolation"};
 };
 if(observed.status==="invalid")return finish("abstain","invalid_observed_input");
 if(!future||future.axis!==plan.axis||!uint(future.target)||future.target<=plan.target||!text(future.estimand_id))return finish("abstain","missing_or_invalid_future_horizon");
 try{
  numeric=observedNumeric(a,b,plan,observed,native);
  if(!comparable(a,b,plan))return finish("abstain","incomparable_observed_scope");
  worlds=constructive(model,histories,a,b,plan,future,native);
  if(!finalIntervals||!finalIntervals.a||!finalIntervals.b){if(native.call(6,0,0,0,0,0)!==0)throw Error("native_missing_review_not_abstain");return finish("abstain","no_verified_final_horizon_intervals");}
  let ra=review(finalIntervals.a,a,plan,future,trustedReviewDigests),rb=review(finalIntervals.b,b,plan,future,trustedReviewDigests);
  if(ra.reason||rb.reason){if(native.call(6,0,0,0,0,0)!==0)throw Error("native_unreviewed_not_abstain");return finish("abstain",ra.reason||rb.reason);}
  const ea=finalIntervals.a,eb=finalIntervals.b;
  if(worlds.native_code!==undefined&&(ea.upper<worlds.floor||eb.upper<worlds.floor||ea.lower>a.lower||eb.lower>b.lower))return finish("abstain","interval_inconsistent_with_assumed_continuations");
  const rank=native.call(6,1,ea.lower,ea.upper,eb.lower,eb.upper);
  if(rank!==intervalOrder([ea.lower,ea.upper],[eb.lower,eb.upper]))throw Error("native_final_disagreement");
  return rank===0?finish("abstain","final_intervals_overlap_or_touch",0,[ra.receipt,rb.receipt]):finish("conditional_strict_rank","reviewed_final_intervals_strictly_separated",rank,[ra.receipt,rb.receipt]);
 }catch(e){return finish("abstain",String(e.message||e));}
}
