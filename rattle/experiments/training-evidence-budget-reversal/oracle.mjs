// SPDX-License-Identifier: Apache-2.0
console.log(JSON.stringify((function(){
"use strict";
function intervalOrder(a,b){if(a[1]<b[0])return 1;if(b[1]<a[0])return 2;return 0}
function reverse(a,b){return (a===1&&b===2)||(a===2&&b===1)}
const armFields=["arm_id","config_digest","cohort_digest","continuation_id"];
const fields=["study","metric","unit","evaluation","holdout","tokenizer","source_manifest","device_profile","timing_protocol","budget_axis"];
function valid(r){return r&&typeof r==="object"&&[...fields,...armFields].every(k=>typeof r[k]==="string"&&r[k].length>0)&&["tokens","gpu_time"].includes(r.budget_axis)&&["heldout","train"].includes(r.evaluation)&&["point_or_interval","unverified"].includes(r.evidence)&&["tokens","gpu_ticks","params","steps","warmup","seeds","lower","upper"].every(k=>Number.isSafeInteger(r[k])&&r[k]>=0)&&r.params>0&&r.lower<=r.upper}
function sameScope(a,b){return fields.every(k=>a[k]===b[k])}
function sameArm(a,b){return armFields.every(k=>a[k]===b[k])&&a.params===b.params&&a.warmup===b.warmup&&a.seeds===b.seeds&&b.tokens>=a.tokens&&b.gpu_ticks>=a.gpu_ticks&&b.steps>=a.steps}
function distinctArms(a,b){return a.arm_id!==b.arm_id}
const credit=r=>r.budget_axis==="tokens"?r.tokens:r.gpu_ticks;
function assess(a,b,plan){
 if(!valid(a)||!valid(b)||!plan||!["tokens","gpu_time"].includes(plan.axis)||!["target","min_tokens","min_gpu_ticks","min_params","min_seeds","min_tpp_milli"].every(k=>Number.isSafeInteger(plan[k])&&plan[k]>=0))return {status:"invalid",reasons:["malformed"],order:0};
 let why=[]; const both=f=>f(a)&&f(b);
 if(!sameScope(a,b)||a.budget_axis!==plan.axis)why.push("incomparable_scope_or_budget_axis");
 if(!distinctArms(a,b))why.push("duplicate_arm_identity");
 if(a.evaluation!=="heldout"||b.evaluation!=="heldout")why.push("not_matched_heldout");
 if(!both(r=>r.evidence==="point_or_interval"))why.push("missing_verified_evidence");
 if(credit(a)!==plan.target||credit(b)!==plan.target)why.push("unequal_or_non_target_budget");
 if(!both(r=>r.tokens>=plan.min_tokens))why.push("below_token_floor");
 if(!both(r=>r.gpu_ticks>=plan.min_gpu_ticks))why.push("below_gpu_time_floor");
 if(!both(r=>r.params>=plan.min_params))why.push("below_model_scale_floor");
 if(!both(r=>r.seeds>=plan.min_seeds))why.push("too_few_independent_seeds");
 if(!both(r=>BigInt(r.tokens)*1000n>=BigInt(r.params)*BigInt(plan.min_tpp_milli)))why.push("insufficient_tokens_per_parameter");
 if(!both(r=>r.steps>=r.warmup))why.push("warmup_incomplete");
 const comparable=distinctArms(a,b)&&sameScope(a,b)&&a.budget_axis===plan.axis&&credit(a)===plan.target&&credit(b)===plan.target&&both(r=>r.evaluation==="heldout"&&r.evidence==="point_or_interval");
 const order=comparable?intervalOrder([a.lower,a.upper],[b.lower,b.upper]):0;
 if(comparable&&order===0)why.push("overlap_or_tie");
 return {status:why.length?"provisional_or_abstain":"eligible_observed_order",reasons:why,order,eligible:why.length===0};
}
function independent(a,b,p){
 if(!valid(a)||!valid(b)||!p)return false;
 let f=r=>r.evaluation==="heldout"&&r.evidence==="point_or_interval"&&(r.budget_axis==="tokens"?r.tokens:r.gpu_ticks)===p.target&&r.tokens>=p.min_tokens&&r.gpu_ticks>=p.min_gpu_ticks&&r.params>=p.min_params&&r.seeds>=p.min_seeds&&1000n*BigInt(r.tokens)>=BigInt(r.params)*BigInt(p.min_tpp_milli)&&r.steps>=r.warmup;
 return a.arm_id!==b.arm_id&&a.budget_axis===p.axis&&fields.every(k=>a[k]===b[k])&&f(a)&&f(b)&&(a.upper<b.lower||b.upper<a.lower);
}
function observedReversal(earlyA,earlyB,lateA,lateB,pEarly,pLate){
 let e=assess(earlyA,earlyB,pEarly),l=assess(lateA,lateB,pLate);
 // Ordered arm identity must be bound to fixed configuration and seed cohort/continuation.
 if(e.status==="invalid"||l.status==="invalid"||!pEarly||!pLate||!valid(earlyA)||!valid(earlyB)||!valid(lateA)||!valid(lateB)||!sameScope(earlyA,lateA)||!sameScope(earlyB,lateB)||pEarly.axis!==pLate.axis||pLate.target<=pEarly.target)return {state:"not_comparable",reason:"scope_or_budget"};
 if(!distinctArms(earlyA,earlyB)||!distinctArms(lateA,lateB)||!sameArm(earlyA,lateA)||!sameArm(earlyB,lateB))return {state:"not_comparable",reason:"arm_identity_or_continuation_mismatch"};
 if(!e.order||!l.order)return {state:"unresolved"};
 return {state:reverse(e.order,l.order)?"observed_reversal":"same_observed_order"};
}
function run(){
 let checks=0,rev=0,rng=20261226;let random=n=>(rng=(Math.imul(rng,1664525)+1013904223)>>>0)%n;
 for(let a=0;a<8;a++)for(let b=a;b<8;b++)for(let c=0;c<8;c++)for(let d=c;d<8;d++){let x=intervalOrder([a,b],[c,d]);let g=Array.from({length:b-a+1},(_,i)=>a+i),h=Array.from({length:d-c+1},(_,i)=>c+i);let y=g.every(v=>h.every(w=>v<w))?1:h.every(w=>g.every(v=>w<v))?2:0;if(x!==y)throw Error("order");checks++}
 for(let e=0;e<=2;e++)for(let l=0;l<=2;l++){if(reverse(e,l)!==([1,2].includes(e)&&[1,2].includes(l)&&e!==l))throw Error("reversal");rev++}
 const rec={study:"frozen",arm_id:"dense",config_digest:"frozen-dense",cohort_digest:"seeds1-3",continuation_id:"dense-run1",metric:"bpb",unit:"microbpb",evaluation:"heldout",holdout:"set1",tokenizer:"t1",source_manifest:"m1",device_profile:"d1",timing_protocol:"wall1",budget_axis:"tokens",evidence:"point_or_interval",tokens:1000,gpu_ticks:100,params:100,steps:100,warmup:10,seeds:3,lower:100,upper:101};
 const p={axis:"tokens",target:1000,min_tokens:500,min_gpu_ticks:50,min_params:100,min_seeds:3,min_tpp_milli:2000};
 let b={...rec,arm_id:"loop",config_digest:"frozen-loop",continuation_id:"loop-run1",lower:105,upper:110};if(!assess(rec,b,p).eligible)throw Error("valid not admitted");
 let failures=0;const mods=[["metric","trainloss"],["evaluation","train"],["evidence","unverified"],["tokens",900],["gpu_ticks",5],["params",10],["seeds",1],["warmup",101],["upper",110],["holdout","other"],["budget_axis","gpu_time"],["device_profile","other"],["lower",110]];
 for(const [k,v] of mods){if(assess({...rec,[k]:v},b,p).eligible)throw Error(k);failures++}
 let e={...rec,tokens:100,gpu_ticks:10,steps:2};let eb={...b,tokens:100,gpu_ticks:10,steps:2};let ep={...p,target:100};let la={...rec,lower:120,upper:121};let lb={...b,lower:110,upper:111};
 if(observedReversal(e,eb,la,lb,ep,p).state!=="observed_reversal")throw Error("early provisional still records reversal");
 if(observedReversal({...e,evaluation:"train"},eb,la,lb,ep,p).state!=="not_comparable")throw Error("metric switch");
 let armControls=0;
 const sameLateA={...rec,lower:80,upper:81},sameLateB={...b,lower:110,upper:111};
 if(observedReversal(e,eb,sameLateA,sameLateB,ep,p).state!=="same_observed_order")throw Error("same rank");
 const rejectArm=(a,b,c,d)=>{let r=observedReversal(a,b,c,d,ep,p);if(r.state!=="not_comparable"||r.reason!=="arm_identity_or_continuation_mismatch")throw Error("arm mismatch");armControls++};
 rejectArm(e,eb,sameLateB,sameLateA);
 rejectArm(e,eb,la,{...lb,arm_id:la.arm_id});
 for(const [k,v] of [["config_digest","changed"],["cohort_digest","other-seeds"],["continuation_id","fresh-run"],["params",200],["warmup",11],["seeds",4],["steps",1]])rejectArm(e,eb,{...la,[k]:v},lb);
 if(assess(rec,{...b,arm_id:rec.arm_id},p).eligible)throw Error("duplicate arm pair");
 armControls++;
 let synthetic=0,eligible=0;for(let i=0;i<3000;i++){let a={...rec,tokens:random(3)?1000:500,params:100+random(400),gpu_ticks:random(200),steps:random(100),seeds:1+random(4),lower:random(20)};a.upper=a.lower+random(5);let c={...b,tokens:random(3)?1000:500,params:100+random(400),gpu_ticks:random(200),steps:random(100),seeds:1+random(4),lower:random(20)};c.upper=c.lower+random(5);if(random(8)===0)c.holdout="other";let q={...p,min_tpp_milli:random(10000),min_params:100+random(250)};let o=assess(a,c,q);if(o.eligible!==independent(a,c,q))throw Error("gate mismatch");eligible+=Number(o.eligible);synthetic++}
 return {interval_pair_cases:checks,reversal_cases:rev,explicit_invalid_or_premature_controls_rejected:failures,arm_identity_controls_rejected:armControls,stable_order_fixture:"same observed order",synthetic_policy_cases:synthetic,synthetic_eligible:eligible,synthetic_abstentions:synthetic-eligible,early_reversal_fixture:"observed but early rank provisional",metric_switch_fixture:"not_comparable"};
}
return run();

})(),null,2));
