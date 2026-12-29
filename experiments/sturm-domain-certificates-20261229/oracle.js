function sturmLibrary(){
 const abs=x=>x<0n?-x:x;
 function gcd(a,b){a=abs(a);b=abs(b);while(b){[a,b]=[b,a%b]}return a}
 function Q(n,d=1n){n=BigInt(n);d=BigInt(d);if(!d)throw Error("zero denominator");if(d<0n){n=-n;d=-d}let g=gcd(n,d);return [n/g,d/g]}
 const Z=Q(0), O=Q(1), add=(a,b)=>Q(a[0]*b[1]+b[0]*a[1],a[1]*b[1]),neg=a=>[-a[0],a[1]],sub=(a,b)=>add(a,neg(b)),mul=(a,b)=>Q(a[0]*b[0],a[1]*b[1]),div=(a,b)=>Q(a[0]*b[1],a[1]*b[0]);
 const cmp=(a,b)=>{let n=a[0]*b[1]-b[0]*a[1];return n<0n?-1:n>0n?1:0};
 const trim=a=>{a=a.slice();while(a.length&&!a.at(-1)[0])a.pop();return a};
 const poly=a=>trim(a.map(x=>Array.isArray(x)?Q(...x):Q(x)));
 const diff=a=>trim(a.slice(1).map((x,i)=>mul(x,Q(i+1))));
 function evalP(a,x){let y=Z;for(let i=a.length-1;i>=0;i--)y=add(mul(y,x),a[i]);return y}
 function addP(a,b){return trim(Array.from({length:Math.max(a.length,b.length)},(_,i)=>add(a[i]||Z,b[i]||Z)))}
 function scale(a,c){return trim(a.map(x=>mul(x,c)))}
 function times(a,b){let c=[];for(let i=0;i<a.length;i++)for(let j=0;j<b.length;j++)c[i+j]=add(c[i+j]||Z,mul(a[i],b[j]));return trim(Array.from(c,x=>x||Z))}
 function dm(a,b){a=trim(a);b=trim(b);if(!b.length)throw Error("zero divisor");let c=Array(Math.max(0,a.length-b.length+1)).fill(Z);while(a.length>=b.length){let s=a.length-b.length,k=div(a.at(-1),b.at(-1));c[s]=k;for(let i=0;i<b.length;i++)a[i+s]=sub(a[i+s],mul(k,b[i]));a=trim(a)}return [trim(c),a]}
 function pgcd(a,b){while(b.length){[a,b]=[b,dm(a,b)[1]]}return a.length?scale(a,div(O,a.at(-1))):[]}
 function squarefree(p){p=trim(p);if(!p.length)throw Error("zero polynomial");if(p.length===1)return [O];let g=pgcd(p,diff(p)),[q,r]=dm(p,g);if(r.length)throw Error("invalid gcd");return scale(q,div(O,q.at(-1)))}
 function chain(p){let s=squarefree(p);let list=[s];if(s.length===1)return list;let b=diff(s);list.push(b);while(b.length){let r=scale(dm(list.at(-2),b)[1],Q(-1));if(!r.length)break;
 // Positive normalization preserves sign variations, reduces intermediate size.
 r=scale(r,Q(r.at(-1)[1],abs(r.at(-1)[0])));list.push(r);b=r}
 if(list.at(-1).length!==1)throw Error("nonconstant Sturm tail");return list}
 function variations(c,x){let last=0,v=0;for(let p of c){let s=cmp(evalP(p,x),Z);if(s){if(last&&last!==s)v++;last=s}}return v}
 function count(c,l,r){if(cmp(l,r)>=0||!evalP(c[0],l)[0]||!evalP(c[0],r)[0])throw Error("invalid non-root endpoints");return variations(c,l)-variations(c,r)}
 function bound(p){let max=0n;for(let i=0;i<p.length-1;i++){let t=div(p[i],p.at(-1));let a=abs(t[0]);let v=(a+t[1]-1n)/t[1];if(v>max)max=v}return max+2n}
 function isolate(p,bits=12,cap=200000){if(!Number.isInteger(bits)||bits<0||bits>128)throw Error("unsupported precision");let c=chain(p),B=bound(c[0]),L=Q(-B),R=Q(B),total=count(c,L,R),target=Q(1,1n<<BigInt(bits)),pending=[[L,R,total]],out=[],steps=0;
 while(pending.length){if(++steps>cap)throw Error("isolation budget exhausted");let [l,r,n]=pending.pop();if(!n)continue;if(n===1&&cmp(sub(r,l),target)<=0){out.push([l,r]);continue}
 let m=mul(add(l,r),Q(1,2)),tries=0;while(!evalP(c[0],m)[0]){if(++tries>c[0].length)throw Error("split failed");m=mul(add(l,m),Q(1,2))}
 let left=count(c,l,m),right=count(c,m,r);if(left<0||right<0||left+right!==n)throw Error("root conservation");
 if(right)pending.push([m,r,right]);if(left)pending.push([l,m,left]);
 }
 return {intervals:out,B,total,steps,bits}
 }
 function verify(p,cert){if(!cert||!Number.isInteger(cert.bits)||cert.bits<0||cert.bits>128||!Array.isArray(cert.intervals)||!Number.isInteger(cert.total)||typeof cert.B!=="bigint")return false;
 const canonical=x=>Array.isArray(x)&&x.length===2&&typeof x[0]==="bigint"&&typeof x[1]==="bigint"&&x[1]>0n&&gcd(x[0],x[1])===1n;
 if(cert.intervals.some(v=>!Array.isArray(v)||v.length!==2||!v.every(canonical)))return false;
 let c=chain(p),B=bound(c[0]),L=Q(-B),R=Q(B),t=count(c,L,R),w=Q(1,1n<<BigInt(cert.bits));if(cert.B!==B||cert.total!==t||t!==cert.intervals.length)return false;let prev=L;
 try{for(let [a,b] of cert.intervals){if(cmp(a,prev)<0||cmp(a,b)>=0||cmp(b,R)>0||cmp(sub(b,a),w)>0||count(c,a,b)!==1)return false;if(cmp(prev,a)<0&&count(c,prev,a)!==0)return false;prev=b}return cmp(prev,R)===0||count(c,prev,R)===0}catch{return false}}
 return {Q,poly,cmp,add,sub,mul,div,times,evalP,pgcd,squarefree,chain,count,isolate,verify};
}
module.exports=sturmLibrary();
