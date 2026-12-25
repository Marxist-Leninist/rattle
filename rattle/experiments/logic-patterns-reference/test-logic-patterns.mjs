import { receipt,maskOp,pattern,decodeReceipt,compileMasks } from './logic-patterns.mjs';
import assert from 'node:assert/strict';
let n=0,ops=0;
for(let a=0;a<256;a++)for(let b=0;b<256;b++){
 const bad=(a&(~b))&255;
 const want=bad?bad:a===0?512:256;
 assert.equal(receipt(a,b),want);n++;
 for(const [op,value] of [["and",a&b],["or",a|b],["implies",(~a|b)&255],["iff",~(a^b)&255]]){
  assert.equal(maskOp(op,a,b),value);ops++;
 }
}
for(let a=0;a<256;a++){assert.equal(maskOp("not",a),~a&255);ops++;}
const P=["atom",0],Q=["atom",1],R=["atom",2],N=a=>["not",a],I=(a,b)=>["implies",a,b],O=(a,b)=>["or",a,b],A=(a,b)=>["and",a,b];
const cases=[
 ["modus ponens",[I(P,Q),P],Q,"VALID"],
 ["modus tollens",[I(P,Q),N(Q)],N(P),"VALID"],
 ["disjunctive syllogism",[O(P,Q),N(P)],Q,"VALID"],
 ["hypothetical syllogism",[I(P,Q),I(Q,R)],I(P,R),"VALID"],
 ["affirming consequent",[I(P,Q),Q],P,"INVALID"],
 ["denying antecedent",[I(P,Q),N(P)],N(Q),"INVALID"],
 ["affirming a disjunct",[O(P,Q),P],N(Q),"INVALID"],
 ["inconsistent premises",[P,N(P)],Q,"VALID_VACUOUS"],
 ["empty premises tautology",[],O(P,N(P)),"VALID"],
 ["empty premises contingent",[],P,"INVALID"],
 ["conjunction elimination",[A(P,Q)],P,"VALID"]
];
for(const [name,p,c,want] of cases){
 let o=pattern(p,c);assert.equal(o.status,want,name);
 if(want==="INVALID"){
  assert.ok(o.witnesses.length>0);
  for(const w of o.witnesses){const i=Number(w.P)+2*Number(w.Q)+4*Number(w.R);assert.equal((o.premise_mask>>i)&1,1);assert.equal((o.conclusion_mask>>i)&1,0);}
 }
 if(want==="VALID_VACUOUS")assert.equal(o.premise_mask,0);
}
const masks=compileMasks([I(P,Q),Q],P);
assert.deepEqual(masks,{premise_mask:204,conclusion_mask:170});
let called=0;assert.equal(pattern([I(P,Q),Q],P,(a,b)=>{called++;return receipt(a,b)}).packed_receipt,68);assert.equal(called,1);
let rejected=0;
for(const f of [()=>pattern([],["atom",3]),()=>pattern([],["xor",P,Q]),()=>pattern([],["not",P,Q]),()=>pattern(Array(9).fill(P),Q),()=>pattern([],(()=>{let x=P;for(let i=0;i<34;i++)x=["not",x];return x;})()),()=>decodeReceipt(256,204,170),()=>maskOp("x",1,1),()=>pattern([I(P,Q),Q],P,()=>256),()=>pattern([],P,null)]){
 assert.throws(f);rejected++;
}
for(const x of [-1,256,1.5,Infinity,"1",null]){assert.equal(receipt(x,10),768);assert.equal(receipt(10,x),768);rejected+=2;}
console.log("LOGIC_PATTERN_REFERENCE_PASS",n,"table-pair receipts,",ops,"logic operator cases,",cases.length,"named forms,",rejected,"malformed rejects; JS reference, not Rattle native proof");
