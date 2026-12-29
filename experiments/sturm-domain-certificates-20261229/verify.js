function run(m){
const {Q,poly,times,cmp,isolate,verify,mul}=m;let total=0,roots=0,mut=0,maxSteps=0;
function check(p,known,bits=12){let c=isolate(p,bits);if(!verify(p,c)||c.total!==known.length)throw Error("count/cert mismatch");for(let i=0;i<known.length;i++){let [l,r]=c.intervals[i],x=known[i];if(x&&!(cmp(l,x)<0&&cmp(x,r)<0))throw Error("containment")}total++;roots+=c.total;maxSteps=Math.max(maxSteps,c.steps);if(c.intervals.length){for(let z of [{...c,intervals:c.intervals.slice(1)},{...c,intervals:[[Q(-1),Q(1)],...c.intervals.slice(1)]}]){if(verify(p,z))throw Error("mutation accepted");mut++}}}
for(let i=1;i<=180;i++){let vals=[Q(-3*i-1,7),Q(-1,3+i),Q(0),Q(i+1,9),Q(2*i+7,5)].slice(0,i%5+1).sort(cmp);let p=poly([1]);for(let j=0;j<vals.length;j++){let f=poly([[-vals[j][0],vals[j][1]],1]);p=times(p,f);if((i+j)%3===0)p=times(p,f)}if(i%2)p=times(p,poly([i+1,0,1]));check(p,vals)}
check(poly([0,-2,0,1]),[null,Q(0),null],24);check(poly([1,0,1]),[],20);
let x=Q(1),y=Q((1n<<48n)+1n,1n<<48n);check(times(poly([-1,1]),poly([[-y[0],y[1]],1])),[x,y],54);check(poly([1]),[],12);
let rejected=0;for(let f of [()=>isolate(poly([])),()=>isolate(poly([0,1]),129),()=>isolate(poly([0,1]),64,1)]){try{f()}catch{rejected++}}if(rejected!==3)throw Error("negative accepted");
let cases=0,checked=0,malformed=0;
for(let n of [2,3,5,7,11,13,97]){let p=poly([-n,0,1]),c=isolate(p,30);if(!verify(p,c)||c.total!==2)throw Error("count");let [[a,b],[x,y]]=c.intervals;if(!(cmp(b,Q(0))<0&&cmp(x,Q(0))>0&&cmp(mul(a,a),Q(n))>0&&cmp(mul(b,b),Q(n))<0&&cmp(mul(x,x),Q(n))<0&&cmp(mul(y,y),Q(n))>0))throw Error("independent square bounds");cases++;checked+=4;}
const p=poly([-2,0,1]),c=isolate(p,20);for(let bad of [null,{}, {...c,bits:-1},{...c,bits:129},{...c,bits:1.2},{...c,total:NaN},{...c,B:1},{...c,intervals:[[[1n,0n],[1n,2n]]]},{...c,intervals:[[[2n,2n],[3n,2n]]]},{...c,intervals:[null]}]){if(verify(p,bad))throw Error("malformed accepted");malformed++}
return {cases:total,roots,mutants:mut,rejected,maxSteps,arbitraryPrecisionRational:true,nativeRattle:false,independentIrrationalCases:cases,independentSquaredBounds:checked,malformedRejected:malformed}
} 
console.log(JSON.stringify(run(require("./oracle.js"))));
