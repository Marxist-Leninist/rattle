/* Independent CPU simulation of the fused PTX row admission graph. Not PTX execution. */
function primitives(){
function bfloat(u){const sign=u>>>15, ex=(u>>>7)&255, f=u&127;if(ex===255)return {sign,kind:f?'nan':'inf'};if(!ex&&!f)return {sign,kind:'zero',m:0n,p:0};return {sign,kind:'finite',m:BigInt(ex?128+f:f),p:ex?ex-127-7:-133}}
function floorlog(m){return m.toString(2).length-1}
function rn(m,p){if(p>=0)return m<<BigInt(p);const n=BigInt(-p),d=1n<<n,q=m>>n,r=m&(d-1n);return q+BigInt(r*2n>d||(r*2n===d&&(q&1n)===1n))}
function halfExact(b,s){if(b.kind==='nan'||b.kind==='inf')return null;if(b.kind==='zero')return b.sign<<15;const e=floorlog(b.m)+b.p-s;if(e>0)throw Error('bad block scale');let bits;if(e>=-14){bits=(e+15)*1024+Number(rn(b.m,b.p-s-e+10))-1024}else{bits=Number(rn(b.m,b.p-s+24))}return (b.sign<<15)|bits}
function halfNum(b,s){if(b.kind==='nan'||b.kind==='inf')return null;if(b.kind==='zero')return b.sign<<15;let x=Number(b.m)*2**(b.p-s);
 const R=t=>{const a=Math.floor(t),f=t-a;return a+Number(f>0.5||(f===0.5&&a%2===1))};let out;
 if(x<2**-14){out=R(x*2**24)}else{let e=Math.floor(Math.log2(x));while(x<2**e)e--;while(x>=2**(e+1))e++;out=(e+15)*1024+R(x*2**(10-e))-1024}
 return (b.sign<<15)|out}
function decodeHalf(h){let s=h>>>15,e=(h>>>10)&31,m=h&1023;if(!e)return {m:BigInt(m),p:-24,s};return {m:BigInt(m+1024),p:e-15-10,s}}
function eqDyad(m,p,n,q){if(!m&&!n)return true;const lo=Math.min(p,q);return (m<<BigInt(p-lo))===(n<<BigInt(q-lo))}
return {bfloat,floorlog,halfExact,halfNum,decodeHalf,eqDyad};
}
function model(){
function packTree(row){
 let t=Array.from({length:256},()=>[0,255,0]);
 for(let lane=0;lane<256;lane++)for(let i=lane;i<row.length;i+=256){let u=row[i],e=(u>>7)&255,f=u&127;if(e===255)t[lane][2]|=1;else if(e===0){if(f)t[lane][2]|=2}else{t[lane][0]=Math.max(t[lane][0],e);t[lane][1]=Math.min(t[lane][1],e)}}
 const combine=(a,b)=>[Math.max(a[0],b[0]),Math.min(a[1],b[1]),a[2]|b[2]];
 for(let mask of [16,8,4,2,1]){let prev=t;t=t.map((a,i)=>combine(a,prev[i^mask]))}
 let g=[0,255,0];for(let i=0;i<8;i++)g=combine(g,t[i*32]);let [hi,lo,f]=g;if(hi&&hi-lo>18)f|=4;if(!row.length)f|=8;
 const exp=hi?hi-131:0;
 return{flag:f,exp,output:f?null:row.map(u=>{let e=(u>>7)&255,s=u&32768;return e?s|((19-hi+e)<<10)|((u&127)<<3):s})}
}
function ref(row){let es=[],flag=0;for(let u of row){let e=(u>>7)&255,f=u&127;if(e===255)flag|=1;else if(e===0){if(f)flag|=2}else es.push(e)}let hi=es.length?Math.max(...es):0,lo=es.length?Math.min(...es):255;if(hi-lo>18)flag|=4;if(!row.length)flag|=8;return{flag,exp:hi?hi-131:0}}
return{packTree,ref};}
const m=primitives(),x=model();let seed=23;const rand=n=>(seed=(Math.imul(seed,1664525)+1013904223)>>>0)%n;let cases=0,valid=0,invalid=0,words=0,detected=0;let sizes=[0,1,2,31,32,33,255,256,257,511,512,513,1024,4096,8193];
function test(row){const a=x.packTree(row),b=x.ref(row);if(a.flag!==b.flag||a.exp!==b.exp)throw Error("reduce");cases++;if(a.flag){invalid++;if(a.output!==null)throw Error("invalid wrote")}else{valid++;for(let i=0;i<row.length;i++){const d=m.bfloat(row[i]),h=m.decodeHalf(a.output[i]);if(d.sign!==h.s||!m.eqDyad(d.m,d.p,h.m,h.p+a.exp))throw Error("pack mismatch");words++}}}
for(const n of sizes){for(let j=0;j<12;j++){let hi=19+rand(230),delta=rand(19),row=Array.from({length:n},()=>rand(8)===0?(rand(2)<<15):((rand(2)<<15)|((hi-rand(delta+1))<<7)|rand(128)));if(n)row[rand(n)]=hi<<7;test(row);if(n){for(let bad of [1,0x7f80,0x7fc1,((hi-19)<<7)]){let q=row.slice();q[rand(n)]=bad;test(q);detected++}}}}
let boundary=0;for(let i=0;i<257;i++){let row=Array(257).fill(0x3f80);row[i]=0x3600;const r=x.packTree(row);if(r.flag!==4)throw Error("wide flag lost");boundary++}
console.log(JSON.stringify({cases,valid,invalid,words,invalidInject:detected,allLaneWideBoundary:boundary,sizes}));