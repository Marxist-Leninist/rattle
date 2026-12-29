/* Exact BF16 -> block-scaled FP16 and FP32 accumulation reference.
 * Experimental CPU/V8 oracle only. Not Rattle-native, PTX, or GPU proof.
 * A block scale is floor(log2(max abs(nonzero BF16))). IEEE binary32
 * sequential RN accumulation and exponent-aware output rounding assumed.
 * No device FTZ, tensor reduction order, or model speed claim.
 * Run: node oracle.js
 */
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
function dotHarness(){
function run(m){
 const bf=(sign,e,f=0)=>((sign<<15)|((e+127)<<7)|f);
 const dz={m:0n,p:0};
 const d=(x)=>x.kind==="zero"?dz:{m:(x.sign?-1n:1n)*x.m,p:x.p};
 const dh=(x)=>({m:(x.s?-1n:1n)*x.m,p:x.p});
 const add=(a,b)=>{if(!a.m)return b;if(!b.m)return a;let p=Math.min(a.p,b.p);return {m:(a.m<<BigInt(a.p-p))+(b.m<<BigInt(b.p-p)),p}};
 const neg=a=>({m:-a.m,p:a.p});const abs=a=>({m:a.m<0n?-a.m:a.m,p:a.p});const sub=(a,b)=>add(a,neg(b));const mul=(a,b)=>({m:a.m*b.m,p:a.p+b.p});
 const num=a=>Number(a.m)*2**a.p;
 const le=(a,b)=>{const t=sub(a,b);return t.m<=0n};
 const scale=arr=>Math.max(...arr.filter(x=>x.kind==="finite").map(x=>m.floorlog(x.m)+x.p),-133);
 let random=123456;const rand=n=>(random=(Math.imul(random,1103515245)+12345)>>>0)%n;
 const data=[];
 for(let i=0;i<512;i++){let n=[1,2,4,8,16,32,64,128][i%8], ex1=rand(250)-125,ex2=rand(250)-125;let a=[],b=[];for(let j=0;j<n;j++){let x= Math.max(-126,ex1-rand(i%3===0?12:45)),y=Math.max(-126,ex2-rand(i%3===0?12:45));a.push(bf(rand(2),x,rand(128)));b.push(bf(rand(2),y,rand(128)))}data.push([a,b]);}
 data.push([[bf(0,80),bf(0,80),bf(0,63)],[bf(0,80),bf(1,80),bf(0,63)]]);
 data.push([[bf(0,100),bf(0,100)],[bf(0,100),bf(1,100)]]);
 // Tests exact exponent-aware restore vs naive float32 exp2 product.
 let finiteOut=0,overflow=0,subnormal=0,zero=0,exactQuant=0,approxQuant=0,bounds=0,rawBoundFails=0,naiveFailure=0, allTerms=0;let examples=[];
 const buf=new ArrayBuffer(4), dv=new DataView(buf);
 function f32dy(x){if(!Number.isFinite(x))return null;dv.setFloat32(0,x,true);let u=dv.getUint32(0,true),sg=u>>>31,ex=(u>>>23)&255,f=u&0x7fffff;return {m:BigInt((sg?-1:1)*(ex?0x800000+f:f)),p:ex?ex-127-23:-149}}
 for(let [aa,bb] of data){const a=aa.map(m.bfloat),b=bb.map(m.bfloat),sa=scale(a),sb=scale(b),s=sa+sb;let original=dz,quant=dz,quantAbs=dz,termDiff=dz,acc=0;
 for(let k=0;k<a.length;k++){let ad=d(a[k]),bd=d(b[k]),oa=mul(ad,bd);original=add(original,oa);let x=dh(m.decodeHalf(m.halfExact(a[k],sa))),y=dh(m.decodeHalf(m.halfExact(b[k],sb)));let pr=mul(x,y),raw=num(pr);if(Math.fround(raw)!==raw)throw Error("half product not exact");quant=add(quant,pr);quantAbs=add(quantAbs,abs(pr));termDiff=add(termDiff,abs(sub(oa,{m:pr.m,p:pr.p+s})));acc=Math.fround(acc+raw);allTerms++}
 let accD=f32dy(acc),err=abs(sub(accD,quant)),n=a.length; // gamma_n=(n*2^-24)/(1-n*2^-24), multiplication bound exact cross product
 let gammaLeft=mul(err,{m:BigInt(2**24-n),p:0}),gammaRight=mul(quantAbs,{m:BigInt(n),p:0});if(!le(gammaLeft,gammaRight))throw Error("bound violated");
 let scaledExact={m:accD.m,p:accD.p+s},unrounded=acc*2**s;
 const quantExact=termDiff.m===0n;if(quantExact)exactQuant++;else approxQuant++;
 let exactBefore=abs(sub(original,scaledExact));let combined=add(termDiff,{m:err.m,p:err.p+s});if(!le(exactBefore,combined))throw Error("triangle bound violated");
 let out=Math.fround(unrounded),naive=Math.fround(acc*Math.fround(2**s));
 if(!Object.is(out,naive)&&!(Number.isNaN(out)&&Number.isNaN(naive))){naiveFailure++;if(examples.length<3)examples.push({s,acc,out:String(out),naive:String(naive)})}
 if(!Number.isFinite(out)){overflow++;continue}
 finiteOut++;if(out===0)zero++;else if(Math.abs(out)<2**-126)subnormal++;
 const restored=f32dy(out),restoreErr=abs(sub(restored,scaledExact));if(!le(abs(sub(restored,original)),add(combined,restoreErr)))throw Error("restore bound");bounds++;
 }
 return {cases:data.length,products:allTerms,exactQuant,approxQuant,finiteOut,overflow,subnormal,zero,finiteBoundVerified:bounds,naiveFailure,examples};
}
return run;
}
const m=primitives();
const gaps=[0,7,14,15,17,18,19,20,21,22,23,24,25,40,100,260];
let finite=0,nonfinite=0,comparisons=0,byGap={};
for(let gap of gaps)byGap[gap]={exact:0,loss:0,zero:0};
for(let u=0;u<65536;u++){
 const b=m.bfloat(u);
 if(b.kind==='nan'||b.kind==='inf'){nonfinite++;if(m.halfExact(b,0)!==null)throw Error('nonfinite');continue}
 finite++;const top=b.kind==='zero'?0:m.floorlog(b.m)+b.p;
 for(const gap of gaps){
  const s=top+gap,h=m.halfExact(b,s),r=m.halfNum(b,s);
  if(h!==r)throw Error('numeric mismatch');comparisons++;
  const dh=m.decodeHalf(h),ok=b.kind==='zero'?(h&32767)===0:m.eqDyad(dh.m,dh.p+s,b.m,b.p);
  if(gap<=17&&!ok)throw Error('exactness threshold');
  if(ok)byGap[gap].exact++;else byGap[gap].loss++;
  if(b.kind==='finite'&&(h&32767)===0)byGap[gap].zero++;
 }
}
const dot=dotHarness()(m);
if(dot.naiveFailure<2||dot.finiteBoundVerified!==dot.finiteOut)throw Error('control or bound failed');
const receipt={finite,nonfinite,comparisons,byGap,dot};
console.log(JSON.stringify(receipt,null,2));