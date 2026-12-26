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

export {intervalOrder,reverse,armFields,fields,valid,sameScope,sameArm,distinctArms,credit,assess,independent,observedReversal};
