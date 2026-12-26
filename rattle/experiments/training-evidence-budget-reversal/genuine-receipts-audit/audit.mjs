// SPDX-License-Identifier: Apache-2.0
// Actual archived-report adapter. No native executable, GPU, or training launch.
// The exact integrated host is imported unchanged. Unavailable metadata stays absent.
import {readFileSync,writeFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
import assert from 'node:assert/strict';
import {evaluate} from './integrated-policy.mjs';
import {assess,observedReversal,valid,fields,armFields} from './observed-policy.mjs';
const data=JSON.parse(readFileSync('receipt-extracts.json'));
const hash=b=>createHash('sha256').update(b).digest('hex');
assert.equal(hash(readFileSync('integrated-policy.mjs')),'4d35e7ab6622106a3460be08fc92e25d652902284bab95b97e849e7a1a8e25b2');
assert.equal(hash(readFileSync('observed-policy.mjs')),'5c836645c3f6e740638143c32197080ddfb7f3979a4733e847629ea12040a6c9');
// Deliberately not a simulated native runner: any call is a failure.
let unexpectedNativeCalls=0;
const nativeUnavailable={records:[],artifact_sha256:null,call(){unexpectedNativeCalls++;throw Error("no native artifact admitted");}};
const numericFields=["tokens","gpu_ticks","params","steps","warmup","seeds","lower","upper"];
const requiredPlan=["axis","target","min_tokens","min_gpu_ticks","min_params","min_seeds","min_tpp_milli"];
function partial(r,dev=false){
 const p={study:r.study,arm_id:r.arm,metric:dev?"validation_predictive_bpb":r.metric_scope||"heldout_predictive_bpb",unit:"bits_per_byte",evaluation:"heldout",evidence:"unverified",device_profile:r.device,seeds:1};
 if(Number.isSafeInteger(r.parameters))p.params=r.parameters;
 if(Number.isSafeInteger(r.steps))p.steps=r.steps;
 if(Number.isSafeInteger(r.tokens))p.tokens=r.tokens;
 if(r.holdout)p.holdout=r.holdout+(r.heldout_offset_sha256?":"+r.heldout_offset_sha256:"");
 if(r.study.startsWith("W32")||r.study.startsWith("W128"))p.tokenizer="byte-level";
 if(r.study==="W128-K32")p.source_manifest=data.manifest_sha256;
 if(r.workspace)p.device_profile += "|"+r.workspace;
 // Preserve different actual target semantics, never rename train-only wall time into GPU ticks.
 p.timing_protocol="nominal train-only wall budget; exact hardware GPU ticks not provided";
 return p;
}
function missing(p){return [...fields,...armFields,...numericFields].filter(k=>!Object.hasOwn(p,k));}
function commonMissing(a,b){return {a_missing_required_fields:missing(a),b_missing_required_fields:missing(b),plan_missing_preregistered_fields:requiredPlan,additional_reasons:["reported nominal wall target is not actual equal tokens or GPU time ticks","individual actual training wall overshoots differ; no documented exact-time normalization","no preregistered maturity/readiness floors","no approved final-horizon interval receipts or trusted review registry"]};}
const comparisons=[];
function audit(a,b,kind="nominal_budget_descriptive",objectiveMatch=true){
 const pa=partial(a),pb=partial(b);
 assert(!valid(pa));assert(!valid(pb));
 const result=evaluate({a:pa,b:pb,plan:null,future:null},nativeUnavailable,new Set());
 assert.deepEqual(result.observed,assess(pa,pb,null));assert.equal(result.observed.order,0);assert.equal(result.observed.status,"invalid");
 assert.equal(result.final_horizon.order,0);assert.equal(result.final_horizon.status,"abstain");assert.equal(result.native_receipt.frame_count,0);
 const exclusions=commonMissing(pa,pb);
 if(!objectiveMatch)exclusions.additional_reasons.push("predictive estimands differ (AR token NLL versus one-step MMSE proxy); no cross-objective rank");
 if(a.workspace!==b.workspace)exclusions.additional_reasons.push("CUDA workspace differs; cannot ascribe memory/performance comparison to algorithm alone");
 if(a.parameters!==null&&b.parameters!==null&&a.parameters!==b.parameters)exclusions.additional_reasons.push("parameter count differs; nominal wall comparison is not parameter matched");
 if(a.predictive_distribution!==b.predictive_distribution)exclusions.additional_reasons.push("fixed predictive distributions/draws differ; finite reported categorical score is not an exact diffusion marginal or equal inference compute");
 comparisons.push({kind,a:a.id,b:b.id,partial_inputs:{a:pa,b:pb,plan:null,future:null},source_refs:[a.source_key,b.source_key],reported_values:{a_final_bpb:a.heldout_final_bpb,b_final_bpb:b.heldout_final_bpb,a_nominal_wall_s:a.requested_wall_s,b_nominal_wall_s:b.requested_wall_s,a_actual_wall_s:a.observed_train_wall_s,b_actual_wall_s:b.observed_train_wall_s},descriptive_order:objectiveMatch?(a.heldout_final_bpb<b.heldout_final_bpb?1:b.heldout_final_bpb<a.heldout_final_bpb?2:0):null,exclusions,actual_gate:result});
}
const rows=data.rows;const study=(s)=>rows.filter(r=>r.study===s);
for(const s of ["W32-K16","W32-K32","W128-K32"]){
 let rs=study(s);for(let i=0;i<rs.length;i++)for(let j=i+1;j<rs.length;j++)if(rs[i].seed===rs[j].seed)audit(rs[i],rs[j]);
}
const h=study("Huginn-wall25");
for(const seed of [101,102,103]){
 const rs=h.filter(r=>r.seed===seed),get=n=>rs.find(x=>x.arm===n);
 for(const k of [16,32,64]){
  audit(get("looped_bptt_k"+k),get("huginn_trunc4_k"+k),"same_depth_AR_nominal_budget");
  audit(get("dblock_1pass_stab"),get("huginn_trunc4_k"+k),"incomparable_objective_control",false);
 }
 const ds=rs.filter(r=>r.arm.startsWith("dblock"));for(let i=0;i<ds.length;i++)for(let j=i+1;j<ds.length;j++)audit(ds[i],ds[j],"one_step_MMSE_nominal_budget");
}
for(const r of data.calibration){
 const make=(arm,value)=>({study:r.study,arm_id:r.id+"/"+arm,metric:"same_checkpoint_categorical_mixture_test_bpb_M16_T"+r.context_tokens,unit:"bits_per_byte",evaluation:"heldout",evidence:"unverified",tokenizer:"byte-level",reported_test_bpb:value});
 const a=make("raw_tau1",r.raw_bpb),b=make("safe_calibration",r.safe_bpb),result=evaluate({a,b,plan:null,future:null},nativeUnavailable,new Set());
 assert.equal(result.observed.status,"invalid");assert.equal(result.final_horizon.order,0);assert.equal(result.native_receipt.frame_count,0);
 comparisons.push({kind:"same_checkpoint_inference_calibration_not_training",a:a.arm_id,b:b.arm_id,partial_inputs:{a,b,plan:null,future:null},reported_values:{raw:r.raw_bpb,safe:r.safe_bpb,old:r.old_bpb,draws:r.draws,context:r.context_tokens,calibration_gate_admit:r.gate_admit},exclusions:{...commonMissing(a,b),additional_reasons:["inference-only same-checkpoint temperature comparison, not a new training trial","calibration gate acceptance is not independently reviewed final-horizon coverage"]},descriptive_order:r.raw_bpb<r.safe_bpb?1:r.safe_bpb<r.raw_bpb?2:0,actual_gate:result});
}
const mean=x=>x.reduce((a,b)=>a+b,0)/x.length;
const summary={};
for(const s of ["W32-K16","W32-K32","W128-K32","Huginn-wall25"]){
 const rs=study(s),arms=[...new Set(rs.map(x=>x.arm))];
 summary[s]=arms.map(arm=>{
  const a=rs.filter(x=>x.arm===arm),f=mean(a.map(x=>x.heldout_final_bpb)),r=a.every(x=>Number.isFinite(x.heldout_rollback_bpb))?mean(a.map(x=>x.heldout_rollback_bpb)):null;
  const reported=data.reported_summary[s][arm];
  assert(Math.abs(f-reported.final)<(s==="Huginn-wall25"?0.00011:1e-10),s+"/"+arm+" final");
  if(r!==null&&reported.rollback!==null)assert(Math.abs(r-reported.rollback)<(s==="Huginn-wall25"?0.00011:1e-10),s+"/"+arm+" rollback");
  return {arm,seeds:a.map(x=>x.seed),final_bpb_mean_recomputed:f,rollback_bpb_mean_recomputed:r,actual_train_wall_s_range:[Math.min(...a.map(x=>x.observed_train_wall_s)),Math.max(...a.map(x=>x.observed_train_wall_s))],parameters:a[0].parameters,mean_tokens:a.every(x=>Number.isSafeInteger(x.tokens))?mean(a.map(x=>x.tokens)):null,metric_scope:a[0].metric_scope||a[0].predictive_distribution,teacher_gen_ppl_mean:s==="Huginn-wall25"?mean(a.map(x=>x.teacher_gen_ppl)):null};
 }).sort((a,b)=>s==="Huginn-wall25" ? a.metric_scope.localeCompare(b.metric_scope)||a.final_bpb_mean_recomputed-b.final_bpb_mean_recomputed : a.final_bpb_mean_recomputed-b.final_bpb_mean_recomputed);
 if(s==="Huginn-wall25"){const grouped={};for(const v of summary[s]) (grouped[v.metric_scope]??=[]).push(v);summary[s]=grouped;}
}
const w=study("W128-K32"),dev=[];
for(let i=0;i<4;i++){
 const a=w.filter(x=>x.arm==="standard"),b=w.filter(x=>x.arm==="loop");
 dev.push({nominal_probe_s:15*(i+1),standard_mean:mean(a.map(x=>x.dev_probes[i].dev_bpb)),loop_mean:mean(b.map(x=>x.dev_probes[i].dev_bpb)),standard_actual_s:a.map(x=>x.dev_probes[i].training_seconds),loop_actual_s:b.map(x=>x.dev_probes[i].training_seconds),scope:"validation probes; different elapsed seconds/steps, not exact matched test budgets"});
}
const reversals=[];
for(const seed of [6201,6202,6203]){
 const a=w.find(x=>x.arm==="standard"&&x.seed===seed),b=w.find(x=>x.arm==="loop"&&x.seed===seed);
 const p=(r,i)=>({...partial(r,true),steps:r.dev_probes[i].step,reported_dev_bpb:r.dev_probes[i].dev_bpb});
 const er=observedReversal(p(a,0),p(b,0),p(a,1),p(b,1),null,null);
 assert.equal(er.state,"not_comparable");
 reversals.push({seed,actual_15s_nominal:[a.dev_probes[0],b.dev_probes[0]],actual_30s_nominal:[a.dev_probes[1],b.dev_probes[1]],descriptive_reversal:(a.dev_probes[0].dev_bpb<b.dev_probes[0].dev_bpb)!==(a.dev_probes[1].dev_bpb<b.dev_probes[1].dev_bpb),actual_observed_reversal_gate:er});
}
assert.equal(unexpectedNativeCalls,0);
const report={schema:"archived-real-receipts-final-horizon-audit-v1",source_identities:data.report_sources,source_run_rows:rows.length,calibration_context_checkpoint_rows:data.calibration.length,actual_gate_invocations:comparisons.length,all_observed_gate_invalid:comparisons.every(x=>x.actual_gate.observed.status==="invalid"),all_final_abstain:comparisons.every(x=>x.actual_gate.final_horizon.status==="abstain"&&x.actual_gate.final_horizon.order===0),native_calls:unexpectedNativeCalls,eligible_current_rankings:0,admitted_final_rankings:0,descriptive_summary:summary,w128_dev_nominal_order:dev,w128_dev_reversal_controls:reversals,scope:"measured archived sample outcomes; gate fails preconditions before native, no native execution, no proof or extrapolation of real future training"};
writeFileSync('gate-audit.json',JSON.stringify(report,null,2)+'\n');writeFileSync('pair-decisions.json',JSON.stringify(comparisons)+'\n');
console.log(JSON.stringify({actual_gate_invocations:report.actual_gate_invocations,source_run_rows:rows.length,calibration_rows:data.calibration.length,all_final_abstain:report.all_final_abstain,native_calls:unexpectedNativeCalls,dev,reversals:reversals.map(r=>({seed:r.seed,descriptive_reversal:r.descriptive_reversal,gate:r.actual_observed_reversal_gate}))},null,2));
