// Source-only reference; no native compiler proof or GPU claim.
const cap=(k,r)=>Math.min(k,r);
const finite=w=>Number.isFinite(decode(w));
const decode=w=>{const b=new ArrayBuffer(4),v=new DataView(b);v.setUint32(0,w);return v.getFloat32(0);};
const rank=(w,i)=>(w<0x80000000?0x80000000+w:0x100000000-w)*256+(255-i);
const less=(a,b)=>a.rank>b.rank?-1:a.rank<b.rank?1:0;
function leaf(row,ids,k){
 const picks=[],covered=new Set(),good=new Set();let bad=false;
 for(const i of ids){if(!Number.isInteger(i)||i<0||i>=row.length||covered.has(i))throw Error('duplicate or missing partition ID');
 covered.add(i);const [w,m]=row[i]; if(!Number.isInteger(w)||w<0||w>0xffffffff||!Number.isInteger(m)||m<0||m>1){bad=true;continue;}
 if(m===1){if(!finite(w)){bad=true;continue;}good.add(i);picks.push({id:i,rank:rank(w,i)});}}
 picks.sort(less);return{bad,count:good.size,picks:picks.slice(0,k),covered};
}
function merge(a,b,k,variant=''){
 if([...a.covered].some(x=>b.covered.has(x)))throw Error('overlapping partitions');
 let i=0,j=0;const picks=[];
 while(picks.length<k&&(i<a.picks.length||j<b.picks.length)){
  if(j>=b.picks.length||(i<a.picks.length&&a.picks[i].rank>b.picks[j].rank))picks.push(a.picks[i++]);
  else picks.push(b.picks[j++]);
 }
 return{bad:variant==='drop-invalid'?false:a.bad||b.bad,count:variant==='wrong-count'?picks.length:a.count+b.count,picks,covered:new Set([...a.covered,...b.covered])};
}
function topk(row,parts,k,variant=''){
 if(!Number.isInteger(k)||k<1||k>8||row.length<1||row.length>256||k>row.length)return null;
 let levels=parts.map(p=>leaf(row,p,k));if(!levels.length)throw Error('no partitions');
 while(levels.length>1){const next=[];for(let i=0;i<levels.length;i+=2)next.push(i+1<levels.length?merge(levels[i],levels[i+1],k,variant):levels[i]);levels=next;}
 const v=levels[0];if(v.covered.size!==row.length)throw Error('incomplete coverage');
 return {ids:v.bad||v.count<k?null:v.picks.map(p=>p.id),bad:v.bad,count:v.count};
}
function ref(row,k){
 const ranked=[];let bad=false;
 row.forEach(([w,m],i)=>{if(!Number.isInteger(w)||w<0||w>0xffffffff||!Number.isInteger(m)||m<0||m>1){bad=true;return;}
 if(m===1){const x=decode(w);if(!Number.isFinite(x)){bad=true;return;}ranked.push([x,i]);}});
 ranked.sort((a,b)=>a[0]===b[0]?a[1]-b[1]:a[0]>b[0]?-1:1);
 return {ids:bad||ranked.length<k?null:ranked.slice(0,k).map(x=>x[1]),bad,count:ranked.length};
}
let state=88129;const rnd=()=>{state=(Math.imul(state,1664525)+1013904223)>>>0;return state;};
const pool=[0,0x80000000,1,0x80000001,0x3f800000,0xbf800000,0x7f7fffff,0xff7fffff,0x7f800000,0xff800000,0x7fc00000];
let cases=0,valid=0,invalid=0,short=0,countChecks=0,partitions=0,expert255=0,wrongCount=0,wrongBad=0;
function test(row,parts,k){
 const a=topk(row,parts,k),b=ref(row,k);if(JSON.stringify(a)!==JSON.stringify(b))throw Error(JSON.stringify({a,b,k,parts}));
 cases++;partitions+=parts.length;countChecks++;if(a.bad)invalid++;else if(a.ids===null)short++;else valid++;
 if(a.ids?.includes(255))expert255++;
 if(JSON.stringify(topk(row,parts,k,'wrong-count'))!==JSON.stringify(b))wrongCount++;
 if(JSON.stringify(topk(row,parts,k,'drop-invalid'))!==JSON.stringify(b))wrongBad++;
}
for(let n=1;n<=256;n++){
 for(let s=0;s<9;s++){
  const p=1+(rnd()%Math.min(65, n+7));const parts=Array.from({length:p+2},()=>[]);
  const row=Array.from({length:n},(_,i)=>[s<3?pool[rnd()%8]:s===3?pool[rnd()%pool.length]:rnd(),s===0?0:s===1?(i===n-1?1:0):((rnd()>>>29)>2?1:0)]);
  for(let i=0;i<n;i++)parts[rnd()%p].push(i);
  // Non-contiguous and odd-sized leaves; reverse row assignment within each leaf.
  parts.forEach(p=>p.reverse());
  for(let k=1;k<=Math.min(8,n);k++)test(row,parts,k);
 }
}
const a=Array.from({length:256},()=>[0,0]);a[255]=[0x80000000,1];test(a,[[],[255],Array.from({length:255},(_,i)=>i),[]],1);
a[2]=[0x7fc00000,1];test(a,[[255], [2],Array.from({length:255},(_,i)=>i).filter(i=>i!==2)],1);
a[2]=[0x7fc00000,0];a[7]=[0,1];test(a,[[255],[7],Array.from({length:255},(_,i)=>i).filter(i=>i!==7)],2);
let malformedReject=0;for(const p of [[[0],[0]],[[1]],[[0],[-1]],[]]){try{topk([[0,1]],p,1);throw Error('accepted');}catch(e){if(e.message==='accepted')throw e;malformedReject++;}}
let identity=0;for(let k=1;k<=8;k++)for(let r=0;r<=256;r++)for(let s=0;s<=256-r;s++){
 if(cap(k,r+s)!==cap(k,cap(k,r)+cap(k,s))||(r+s<k)!==(cap(k,r)+cap(k,s)<k))throw Error('rank identity');identity++;
}
console.log(JSON.stringify({cases,valid,invalid,short,countChecks,partitions,expert255,wrongCount,wrongBad,malformedReject,identity}, null, 2));

