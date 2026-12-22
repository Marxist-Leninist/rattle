// Independent mathematical checks; no Rattle native executable is called.
let n=0;
let max=0;
const vs=[0,1,127,254,255], ws=[1,2,127,254,255],zs=[0,...ws];
for(let a of ws) for(let b of zs) for(let x of vs) for(let y of vs){
  let num=BigInt(a)*BigInt(x)+BigInt(b)*BigInt(y),den=BigInt(a+b);
  if(!(den>0n&&num<=130050n&&num>=BigInt(Math.min(x,y))*den&&num<=BigInt(Math.max(x,y))*den))throw Error("failed");
  n++;
}
let seed=42;
const rand=()=>((seed=(Math.imul(seed,1664525)+1013904223)>>>0)/2**32);
for(let t=0;t<20000;t++){
  let a=1+Math.floor(rand()*255),b=Math.floor(rand()*256),x=Math.floor(rand()*256),y=Math.floor(rand()*256);
  let num=BigInt(a)*BigInt(x)+BigInt(b)*BigInt(y),den=BigInt(a+b),m=BigInt(1+Math.floor(rand()*256));
  if(num*(m*den)!==(m*num)*den)throw Error("scale");
  if(num<BigInt(Math.min(x,y))*den||num>BigInt(Math.max(x,y))*den)throw Error("convex");
  n++;
}
for(let t=0;t<1000;t++){
  let q=[rand(),rand(),rand()],k=Array.from({length:5},()=>[rand(),rand(),rand()]),v=Array.from({length:5},()=>rand()*2-1);
  let weights=k.map(x=>Math.exp(x.reduce((a,b,i)=>a+b*q[i],0)/Math.sqrt(3)));
  let z=weights.reduce((a,b)=>a+b);
  let a=weights.reduce((s,w,i)=>s+w/z*v[i],0), b=weights.reduce((s,w,i)=>s+w*v[i],0)/z;
  max=Math.max(max,Math.abs(a-b));
}
if(max>1e-14)throw Error("float disagreement");
console.log(JSON.stringify({exactCases:n,softmaxCases:1000,maxAbs:max}));
