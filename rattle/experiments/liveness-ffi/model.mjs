import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";

const sha = x => createHash("sha256").update(x).digest("hex");
const eq = (a,b) => JSON.stringify(a) === JSON.stringify(b);
const check = (p,msg) => { if(!p) throw new Error(msg); };

// Bounded liveness under an explicit progress assumption.
// A tick is a logical scheduler/worker opportunity, not wall-clock time.
const rank = (n,b,B) => n === 0 ? 0 : (n-1)*(B+1)+b+1;
function successors(n,b,B,unfair=false) {
  if (n===0) return [];
  const moves = [[n-1,B]];
  if (b>0) moves.push([n,b-1]);
  if (unfair) moves.push([n,b]); // permits permanent stutter
  return moves;
}
function liveness() {
  let states=0, edges=0, worst=0;
  for(let B=0;B<=8;B++) {
    const memo=new Map();
    function longest(n,b) {
      if(n===0)return 0;
      const key=n+","+b;
      if(memo.has(key))return memo.get(key);
      let length=0;
      for(const [N,K] of successors(n,b,B)) {
        check(rank(N,K,B)<rank(n,b,B),"nondecreasing rank");
        length=Math.max(length,1+longest(N,K));
      }
      memo.set(key,length);
      return length;
    }
    for(let n=0;n<=32;n++)for(let b=0;b<=B;b++){
      states++;
      for(const [N,K] of successors(n,b,B)){
        edges++;check(rank(N,K,B)<rank(n,b,B),"rank");
      }
      const L=longest(n,b);
      assert.equal(L,rank(n,b,B));
      worst=Math.max(worst,L);
    }
  }
  const counter=successors(1,0,0,true).find(([n,b])=>rank(n,b,0)>=rank(1,0,0));
  assert.deepEqual(counter,[1,0]);
  return {states,edges,worstLogicalTicks:worst,unfairCounterexample:counter};
}

// A deliberately tiny trace semantics. Observe branches and table addresses;
// all values, branchless primitive operands and arithmetic latency are outside
// this model. The result is an explicit declassification.
function scan(table,s) {
  assert.equal(table.length,16);
  check(Number.isInteger(s)&&s>=0&&s<16,"secret index");
  let out=0,trace=[];
  for(let i=0;i<16;i++){
    trace.push(["branch","loop",true],["load",i],["op","eq"],["op","mask"],["op","or"]);
    const mask=(-Number(i===s))&255;
    out|=table[i]&mask;
  }
  trace.push(["branch","loop",false],["return"]);
  return {out,trace};
}
function direct(table,s) {return {out:table[s],trace:[["load",s],["return"]]};}
function traces() {
  let pairs=0, functional=0;
  const tables=[Array.from({length:16},(_,i)=>i),Array(16).fill(255),Array.from({length:16},(_,i)=>(i*53+9)&255)];
  for(const table of tables){
    const runs=Array.from({length:16},(_,s)=>scan(table,s));
    for(let s=0;s<16;s++){
      assert.equal(runs[s].out,table[s]);functional++;
      for(let t=0;t<16;t++){check(eq(runs[s].trace,runs[t].trace),"trace leak");pairs++;}
    }
  }
  check(!eq(direct(tables[0],0).trace,direct(tables[0],1).trace),"negative failed");
  return {pairs,functional,negative:"direct access leaks index",scope:"abstract traces, not native timing"};
}

// Finite foreign-language interface experiment: independent evaluator over a
// restricted provider IR, exact source emission, and consumer proof composition.
// The C compiler, ABI, symbol resolution and native execution remain assumed.
const domain=127;
const provider={name:"rattle_add127",abi:"u8(u8,u8)",pre:{a:[0,127],b:[0,127]},post:"result=a+b",effect:"pure",ir:{op:"add",args:["a","b"]}};
function emit(p) {
  check(eq(p,provider),"provider schema/contract mismatch");
  return "#include <stdint.h>\n/* Precondition: a,b <= 127; enforced by caller. */\nuint8_t rattle_add127(uint8_t a, uint8_t b) { return (uint8_t)(a + b); }\n";
}
const providerSource=emit(provider);
// A source argument is accepted for read-only, stdin-based verification; normal
// execution checks the sibling provider.c file, including byte-for-byte identity.
const actualSource=process.argv[2] ? Buffer.from(process.argv[2],"base64").toString("utf8") : readFileSync(new URL("./provider.c",import.meta.url),"utf8");
const receipt={schema:1,target:"abstract-u8-provider-v1",contractSha256:sha(JSON.stringify(provider)),sourceSha256:sha(providerSource),domain};
function evalIR(ir,a,b) {
  check(eq(ir,{op:"add",args:["a","b"]}),"unsupported provider IR");
  return (a+b)&255;
}
function compose(p,c,r,mutate=false) {
  check(eq(p,provider),"unreviewed contract/model");
  check(eq(r,receipt),"receipt mismatch");
  check(c===emit(p)&&sha(c)===r.sourceSha256,"source mismatch");
  let cases=0;
  for(let a=0;a<=domain;a++)for(let b=0;b<=domain;b++){
    const z=evalIR(p.ir,a,b);
    check(z===a+b,"provider postcondition");
    // Caller adds 1, requiring foreign result <=254 to avoid overflow.
    const consumed=(z+1+(mutate?1:0))&255;
    check(consumed===a+b+1,"consumer composition");
    cases++;
  }
  return cases;
}
function reject(fn){try{fn()}catch{return true}return false;}
function ffi(){
  const cases=compose(provider,actualSource,receipt);
  const negatives=[
    reject(()=>compose(provider,providerSource.replace("a + b","a - b"),receipt)),
    reject(()=>compose({...provider,abi:"u16(u8,u8)"},providerSource,receipt)),
    reject(()=>compose(provider,providerSource,{...receipt,target:"native"})),
    reject(()=>compose(provider,providerSource,receipt,true))
  ];
  assert(negatives.every(Boolean));
  return {cases,negativeControls:negatives.length,receipt,scope:"finite IR and generated C source identity, not compiled C theorem"};
}
console.log(JSON.stringify({liveness:liveness(),constantTrace:traces(),ffi:ffi()},null,2));
