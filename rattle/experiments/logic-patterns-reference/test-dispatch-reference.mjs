import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {readFileSync} from 'node:fs';
import {audit,dispatchTile,individuallyRemovable,P,Q,R,D,F,T} from './dispatch-reference.mjs';
const file=readFileSync(new URL('./logic-patterns.mjs',import.meta.url));
assert.equal(createHash('sha256').update(file).digest('hex'),'5f47f9aa1875012af9db321ac4c60bdcdd8556a53833eee70c08e8e780c6b811');
const a=audit();
for(const [key,num] of Object.entries({ungated:32,gated:256,negated:128,vacuous:512,redundantP:256,forward:256,reverse:256}))assert.equal(a.cases[key].packed_receipt,num);
assert.deepEqual(a.cases.ungated.witnesses,[{P:true,Q:false,R:true}]);
assert.equal(a.cases.gated.premise_mask,128);
assert.equal(a.cases.redundantP.premise_mask,128);
assert.equal(a.cases.vacuous.premise_mask,0);
const named=[{name:'D',formula:D},{name:'F',formula:F},{name:'P',formula:P}];
const rem=individuallyRemovable(named,T);
assert.deepEqual(rem.removals.map(x=>x.individuallyRemovable),[false,false,true]);
const independent=individuallyRemovable([{name:'P1',formula:P},{name:'P2',formula:P}],P);
assert.deepEqual(independent.removals.map(x=>x.individuallyRemovable),[true,true]);
assert.equal(individuallyRemovable([],P).full.packed_receipt,85);
assert.equal(individuallyRemovable([{name:'D',formula:D},{name:'F',formula:F},{name:'not Q',formula:['not',Q]}],T).removals.length,0);
let states=0,packed=0,scalar=0,checks=0;
for(const n of [7,8])for(const w of [1,2,4])for(const r of [false,true]){
 states++;
 for(let seed=0;seed<16;seed++){
  const bytes=Uint8Array.from({length:n},(_,i)=>(seed*31+i*103)%256);
  const expected=Array.from(bytes).reduce((a,b)=>a+b,0);
  const actual=dispatchTile(bytes,w,r);
  assert.equal(actual.value,expected);
  assert.equal(actual.route,n===8&&w===2&&r?'packed-pair':'scalar');
  actual.route==='packed-pair'?packed++:scalar++;checks++;
 }
}
let rejected=0;
for(const fn of [()=>dispatchTile([],2,true),()=>dispatchTile(new Uint8Array(9),2,true),()=>dispatchTile(new Uint8Array(8),3,true),()=>dispatchTile(new Uint8Array(8),2,1),()=>dispatchTile(new Uint8Array(8),2,true,()=>512),()=>dispatchTile(new Uint8Array(8),2,true,()=>32),()=>individuallyRemovable([{name:'P',formula:P},{name:'P',formula:Q}],T)]){
 assert.throws(fn);rejected++;
}
console.log(JSON.stringify({scope:'JS reference only, actual Rattle still unqualified',receiptFixtures:7,states,checks,packed,scalar,rejected,individualRemovals:rem.removals.map(x=>[x.name,x.individuallyRemovable]),jointRemovalCounterexample:85},null,2));
