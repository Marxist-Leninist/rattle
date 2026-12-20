import {readFileSync} from 'node:fs';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
const bytes=readFileSync('rattlec.wasm');
const mod=new WebAssembly.Module(bytes);
assert.deepEqual(WebAssembly.Module.imports(mod),[]);
const wasm=new WebAssembly.Instance(mod,{}).exports;
const encoder=new TextEncoder(), decoder=new TextDecoder();
function compile(source) {
  const input=encoder.encode(source); assert(input.length>0&&input.length<65536);
  const ptr=wasm.alloc(input.length);
  new Uint8Array(wasm.memory.buffer,ptr,input.length).set(input);
  const at=wasm.compile(ptr,input.length), len=wasm.result_len(); wasm.dealloc(ptr,input.length);
  assert(len>=20&&len<1048576);
  const out=new Uint8Array(wasm.memory.buffer,at,len).slice();
  const v=new DataView(out.buffer);
  const [status,soN,asmN,errN,instructions]=[0,4,8,12,16].map(n=>v.getUint32(n,true));
  assert.equal(20+soN+asmN+errN,len);
  const so=Buffer.from(out.slice(20,20+soN));
  return {status,so,error:decoder.decode(out.slice(20+soN+asmN)),instructions,asm:decoder.decode(out.slice(20+soN,20+soN+asmN))};
}
let hello;
for(const name of ['hello','counter']){
 const src=readFileSync(name+'.rt','utf8');if(name==='hello')hello=src;
 const a=compile(src), b=compile(src);
 assert.equal(a.status,0,a.error);assert.deepEqual(a.so,b.so);
 assert.equal(a.so.subarray(0,4).toString('hex'),'7f454c46');assert.equal(a.so.readUInt16LE(18),247);
 console.log(JSON.stringify({case:name,bytes:a.so.length,instructions:a.instructions,elfMachine:a.so.readUInt16LE(18),deterministic:true,sha:createHash('sha256').update(a.so).digest('hex')}));
}
assert(hello.includes('result ≡ 0'));
const impossible=compile(hello.replace('result ≡ 0','result ≡ 1'));
assert.equal(impossible.status,0,impossible.error);
assert.deepEqual(impossible.so,compile(hello).so);
const lines=hello.split('\n');const row=lines.findIndex(s=>s.includes('log("hello from Rattle");'));
assert(row>=0);lines[row]='    let invalid = ;';
const invalid=compile(lines.join('\n'));assert.notEqual(invalid.status,0);assert.equal(invalid.so.length,0);assert.match(invalid.error,new RegExp('^'+(row+1)+':\\d+:'));
console.log(JSON.stringify({case:'scope',imports:0,contradictoryContractHadSameBytes:true,compileFailureSourceLine:row+1,diagnostic:invalid.error}));
