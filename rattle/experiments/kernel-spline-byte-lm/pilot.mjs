import {readFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
const pin=['16fe87b06e802f094b3fbb0894b137bca2b16ef1','5577fa036f0353fc485451c99d62ad8ed332d6de'];
const inputs=process.argv.slice(2);
if(inputs.length!==2)throw Error('Usage: node pilot.mjs /path/to/upstream/LICENSE /path/to/upstream/README.md');
const docs=inputs.map((path,i)=>{const b=readFileSync(path);const sha=createHash('sha1').update('blob '+b.length+'\0').update(b).digest('hex');if(sha!==pin[i])throw Error('Source blob mismatch for '+path);return b.toString('utf8');});
function run(documents) {
const V=256,L=3,lambda=.65,bandwidth=.65,alpha=.3;
const encode=s=>{const out=[];for(const c of s){let n=c.codePointAt(0);if(n<128)out.push(n);else if(n<2048)out.push(192|(n>>6),128|(n&63));else if(n<65536)out.push(224|(n>>12),128|((n>>6)&63),128|(n&63));else out.push(240|(n>>18),128|((n>>12)&63),128|((n>>6)&63),128|(n&63));}return Uint8Array.from(out)};
const docs=documents.map(encode);
const train=[],cal=[],test=[];
for(const d of docs){let a=Math.floor(d.length*.65),b=Math.floor(d.length*.80);train.push(d.slice(0,a));cal.push(d.slice(a,b));test.push(d.slice(b));}
const key=(d,i,j=L)=>Array.from(d.slice(i-j,i)).join(',');
const hist=[new Map(),new Map(),new Map(),new Map()],unigram=new Float64Array(V).fill(1);
for(const d of train) for(let i=0;i<d.length;i++){unigram[d[i]]++; for(let j=1;j<=Math.min(i,L);j++){const k=key(d,i,j);let a=hist[j].get(k);if(!a)hist[j].set(k,a={counts:new Map(),total:0});a.counts.set(d[i],(a.counts.get(d[i])||0)+1);a.total++;}}
const norm=a=>{let z=a.reduce((s,x)=>s+x,0);if(!Number.isFinite(z)||z<=0)throw Error('invalid mass');return Float64Array.from(a,x=>x/z)};
const pprior=norm(unigram);
const anchors=[...hist[L]].map(([k,a])=>({k:k.split(',').map(Number),...a}));
const W=Array.from({length:L+1},(_,h)=>Math.exp(-h/(bandwidth*bandwidth)));
const cache=new Map();
function predict(d,i){
 const k=key(d,i); if(cache.has(k))return cache.get(k);
 let base=Float64Array.from(pprior);
 for(let j=1;j<=L;j++){let a=hist[j].get(key(d,i,j));if(a){let s=5;for(let b=0;b<V;b++)base[b]*=s/(s+a.total);for(const [b,c]of a.counts)base[b]+=c/(s+a.total);}}
 let pooled=Float64Array.from(pprior,x=>alpha*x);
 const q=k.split(',').map(Number);
 for(const a of anchors){let h=0;for(let j=0;j<L;j++)h+=q[j]!==a.k[j]?1:0;let w=W[h];for(const [b,c] of a.counts)pooled[b]+=w*c;}
 pooled=norm(pooled);cache.set(k,{base,pooled});return {base,pooled};
}
const knots=[0,.01,.05,.2,.5,1];
const reactions={identity:knots,soft:[0,.015,.07,.24,.55,1],sharp:[0,.005,.025,.14,.46,1],sharp2:[0,.003,.015,.1,.4,1]};
function react(p,y){return norm(Float64Array.from(p,x=>{let i=1;while(i<knots.length-1&&x>knots[i])i++;let t=(x-knots[i-1])/(knots[i]-knots[i-1]);return y[i-1]+t*(y[i]-y[i-1]);}));}
function evolve(base,pooled,y){let p=base;for(let n=0;n<2;n++){p=Float64Array.from(p,(x,i)=>(1-lambda)*x+lambda*pooled[i]);p=react(p,y);}return p;}
const models=['trigram','kernel','identity','soft','sharp','sharp2'];
function evalset(set){let sum=Object.fromEntries(models.map(m=>[m,0])),n=0;
for(const d of set)for(let i=L;i<d.length;i++){let {base,pooled}=predict(d,i),v=d[i];let p={trigram:base[v],kernel:pooled[v]};for(const [m,y] of Object.entries(reactions))p[m]=evolve(base,pooled,y)[v];for(const m of models){if(!(p[m]>0&&p[m]<=1))throw Error('invalid probability');sum[m]-=Math.log(p[m]);}n++;}
return {n,nll:Object.fromEntries(models.map(m=>[m,sum[m]/n])),bits:Object.fromEntries(models.map(m=>[m,sum[m]/n/Math.log(2)]))};}
let validation=evalset(cal);const selectedNonIdentity=['soft','sharp','sharp2'].sort((a,b)=>validation.nll[a]-validation.nll[b])[0];
let heldout=evalset(test);
return {splits:docs.map((d,i)=>({bytes:d.length,train:train[i].length,calibration:cal[i].length,heldout:test[i].length})),anchors:anchors.length,validation,selectedNonIdentity,heldout};
}
console.log(JSON.stringify(run(docs),null,2));
