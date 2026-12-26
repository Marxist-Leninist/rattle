// SPDX-License-Identifier: Apache-2.0
const result=(function(){
"use strict";
const abs=x=>x<0n?-x:x;
function gcd(a,b){a=abs(a);b=abs(b);while(b){[a,b]=[b,a%b]}return a}
function Q(n,d=1n){n=BigInt(n);d=BigInt(d);if(!d)throw Error("zero denominator");if(d<0n){n=-n;d=-d}let k=gcd(n,d);return [n/k,d/k]}
const add=(a,b)=>Q(a[0]*b[1]+b[0]*a[1],a[1]*b[1]), neg=a=>[-a[0],a[1]],sub=(a,b)=>add(a,neg(b)),mul=(a,b)=>Q(a[0]*b[0],a[1]*b[1]),div=(a,b)=>Q(a[0]*b[1],a[1]*b[0]),eq=(a,b)=>a[0]===b[0]&&a[1]===b[1],z=()=>Q(0n),one=()=>Q(1n),sgn=a=>a[0]>0n?1:a[0]<0n?-1:0;
const vec=(n,fn)=>Array.from({length:n},(_,i)=>fn(i));
const mat=(n,fn)=>vec(n,i=>vec(n,j=>fn(i,j)));
const sum=xs=>xs.reduce(add,z());
function validQ(q){return Array.isArray(q)&&q.length===2&&typeof q[0]==="bigint"&&typeof q[1]==="bigint"&&q[1]>0n&&gcd(q[0],q[1])===1n}
function validA(A){let n=A?.length;return Array.isArray(A)&&Number.isInteger(n)&&n>0&&A.every(r=>Array.isArray(r)&&r.length===n&&r.every(validQ))&&A.every((r,i)=>r.every((x,j)=>eq(x,A[j][i])))}
function quadratic(A,v){return sum(v.flatMap((x,i)=>v.map((y,j)=>mul(mul(x,A[i][j]),y))))}
function solve(A){
 if(!validA(A))throw Error("invalid symmetric rational matrix");
 const n=A.length,B=mat(n,(i,j)=>A[i][j]),L=mat(n,(i,j)=>i===j?one():z()),D=vec(n,z),basis=mat(n,(i,j)=>i===j?one():z());
 for(let k=0;k<n;k++){
  const d=B[k][k];if(sgn(d)<0)return {kind:"negative",v:basis[k]};
  if(!sgn(d)){
   let j=k+1;while(j<n&&!sgn(B[k][j]))j++;
   if(j<n){const b=B[k][j],c=B[j][j],t=div(neg(b),add(Q(abs(c[0]),c[1]),one()));return {kind:"negative",v:basis[k].map((x,i)=>add(x,mul(t,basis[j][i])))}}
   continue;
  }
  D[k]=d;
  for(let i=k+1;i<n;i++)L[i][k]=div(B[i][k],d);
  for(let i=k+1;i<n;i++)for(let j=k+1;j<n;j++)B[i][j]=sub(B[i][j],mul(L[i][k],B[k][j]));
  for(let i=k+1;i<n;i++)basis[i]=basis[i].map((x,j)=>sub(x,mul(L[i][k],basis[k][j])));
 }
 return {kind:"psd",L,D,rank:D.filter(x=>sgn(x)>0).length};
}
function verify(A,c){
 if(!validA(A)||!c||typeof c!=="object")return false;let n=A.length;
 if(c.kind==="negative")return Array.isArray(c.v)&&c.v.length===n&&c.v.every(validQ)&&sgn(quadratic(A,c.v))<0;
 if(c.kind!=="psd"||!Array.isArray(c.L)||c.L.length!==n||!Array.isArray(c.D)||c.D.length!==n||!c.D.every(x=>validQ(x)&&sgn(x)>=0)||c.rank!==c.D.filter(x=>sgn(x)>0).length)return false;
 if(!c.L.every((r,i)=>Array.isArray(r)&&r.length===n&&r.every((x,j)=>validQ(x)&&(i===j?eq(x,one()):i<j?eq(x,z()):true))))return false;
 return A.every((r,i)=>r.every((x,j)=>eq(x,sum(c.D.map((d,k)=>mul(mul(c.L[i][k],d),c.L[j][k]))))));
}
function det(A){if(A.length===0)return one();return sum(A[0].map((x,j)=>mul(j%2?neg(x):x,det(A.slice(1).map(r=>r.filter((_,k)=>k!==j))))))}
function oracle(A){for(let m=1;m<(1<<A.length);m++){let idx=vec(A.length,i=>i).filter(i=>m&(1<<i));if(sgn(det(idx.map(i=>idx.map(j=>A[i][j]))))<0)return false}return true}
function run(){
 let s=0x1967abcd; const rnd=n=>(s=(Math.imul(s,1664525)+1013904223)>>>0)%n;
 const rat=()=>Q(BigInt(rnd(13)-6),BigInt(rnd(4)+1));let psd=0,negative=0,mutants=0,rankDef=0,nativeCandidate=0,maxdim=0;
 for(let i=0;i<900;i++){
  const n=1+rnd(5);maxdim=Math.max(maxdim,n);let A;
  if(i%2===0){const k=rnd(n+1),R=vec(n,()=>vec(k,rat));A=mat(n,(a,b)=>sum(R[a].map((x,j)=>mul(x,R[b][j]))))}
  else{A=mat(n,(a,b)=>a<=b?rat():z());for(let a=0;a<n;a++)for(let b=0;b<a;b++)A[a][b]=A[b][a]}
  const cert=solve(A);if(!verify(A,cert)||oracle(A)!==(cert.kind==="psd"))throw Error("oracle mismatch "+i);
  if(cert.kind==="psd"){psd++;if(cert.rank<n)rankDef++;let bad={...cert,D:cert.D.slice()};bad.D[0]=add(bad.D[0],one());if(verify(A,bad))throw Error("mutant diagonal");let bad2={...cert,rank:cert.rank+1};if(verify(A,bad2))throw Error("mutant rank");mutants+=2}
  else{negative++;if(verify(A,{kind:"negative",v:vec(n,z)}))throw Error("zero witness");mutants++}
 }
 for(const [A,want] of [[[[Q(0),Q(1)],[Q(1),Q(0)]],false],[[[Q(1),Q(1)],[Q(1),Q(1)]],true],[[[Q(2)]],true],[[[Q(-1)]],false]]){const c=solve(A);if(!verify(A,c)||(c.kind==="psd")!==want||oracle(A)!==want)throw Error("edge");}
 for(const A of [[],[[Q(1),Q(2)]],[[Q(1),Q(2)],[Q(3),Q(1)]],[[[1n,0n]]],[[[2n,2n]]]]){let ok=false;try{solve(A)}catch(e){ok=true}if(!ok)throw Error("invalid passed");mutants++}
 return {cases:900,psd,negative,rank_deficient_psd:rankDef,negative_controls_rejected:mutants,additional_edge_cases:4,max_dimension:maxdim,scope:"exact rational source oracle; no native Rattle execution or formal real theorem"};
}
return run();

})();
function schurTests(){
 let seed=20261226;const rand=n=>(seed=(Math.imul(seed,1664525)+1013904223)>>>0)%n;
 const pair=x=>x<0n?[0n,-x]:[x,0n];let crossed=0,altered=0,omit=0;
 for(let i=0;i<2400;i++){
  let a=BigInt(1+rand(1000000)),b=BigInt(rand(2000001)-1000000),c=BigInt(rand(2000001)-1000000),d=BigInt(rand(2000001)-1000000);
  let y=a*c-b*d,[bp,bn]=pair(b),[cp,cn]=pair(c),[dp,dn]=pair(d),[yp,yn]=pair(y);
  let l=a*cp+bp*dn+bn*dp+yn,r=a*cn+bp*dp+bn*dn+yp;if(l!==r)throw Error("cross equality");crossed++;
  let [ap,an]=pair(y+1n);if(a*cp+bp*dn+bn*dp+an===a*cn+bp*dp+bn*dn+ap)throw Error("off by one");altered++;
  if(a*cp+bp*dn+yn!==r)omit++;
 }return {crossed,altered,omitted_cross_term_detected:omit};}

console.log(JSON.stringify({...result,schur:schurTests()},null,2));
