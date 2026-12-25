// Browser-portable mirror of Rattle scalar table ABI (not a compiled Rattle artifact).
// No eval, text inference, hidden classification, or empirical truth claim.
const WEIGHTS=[1,2,4,8,16,32,64,128];
function goodMask(x){return Number.isInteger(x)&&x>=0&&x<=255;}
function bit(x,w){return Math.floor(x/w)%2;}
export function maskOp(op,a,b=0){
 if(!goodMask(a)||!goodMask(b))throw new TypeError("invalid mask");
 const f={not:(x,y)=>1-x,and:(x,y)=>x*y,or:(x,y)=>x+y-x*y,
  implies:(x,y)=>1-x*(1-y),iff:(x,y)=>x*y+(1-x)*(1-y)}[op];
 if(!f)throw new TypeError("invalid op");
 return WEIGHTS.reduce((s,w)=>s+w*f(bit(a,w),bit(b,w)),0);
}
export function receipt(p,c){
 if(!goodMask(p)||!goodMask(c))return 768;
 const bad=WEIGHTS.reduce((s,w)=>s+w*bit(p,w)*(1-bit(c,w)),0);
 return bad || (p===0?512:256);
}
export function decodeReceipt(r,p,c){
 if(!Number.isInteger(r)||r<0||r>768||r!==receipt(p,c))throw new TypeError("receipt mismatch");
 const status=["INVALID","VALID","VALID_VACUOUS","MALFORMED"][Math.floor(r/256)];
 const counter=r%256;
 const witnesses=[];
 if(status==="INVALID")for(let i=0;i<8;i++)if(bit(counter,WEIGHTS[i]))
   witnesses.push({P:!!(i%2),Q:!!(Math.floor(i/2)%2),R:!!(Math.floor(i/4)%2)});
 return {schema:"rattle-logic-patterns/v1",status,premise_mask:goodMask(p)?p:null,
  conclusion_mask:goodMask(c)?c:null,counterexample_mask:counter,witnesses,packed_receipt:r,
  scope:"three-atom classical propositional truth table; no empirical-premise verification"};
}
export function compileMasks(premises,conclusion){
 if(!Array.isArray(premises)||premises.length>8)throw new TypeError("premise count");
 let count=0;
 function compile(node,depth){
  if(++count>128||depth>32||!Array.isArray(node))throw new TypeError("formula limit");
  const [op,a,b]=node;
  if(op==="atom"&&node.length===2&&Number.isInteger(a)&&a>=0&&a<=2)return [170,204,240][a];
  if(op==="not"&&node.length===2)return maskOp(op,compile(a,depth+1));
  if(["and","or","implies","iff"].includes(op)&&node.length===3)
    return maskOp(op,compile(a,depth+1),compile(b,depth+1));
  throw new TypeError("formula grammar");
 }
 let p=255;
 for(const prem of premises)p=maskOp("and",p,compile(prem,0));
 const c=compile(conclusion,0);
 return {premise_mask:p,conclusion_mask:c};
}

export function pattern(premises,conclusion,checker=receipt){
 if(typeof checker!=="function")throw new TypeError("checker");
 const {premise_mask:p,conclusion_mask:c}=compileMasks(premises,conclusion);
 return decodeReceipt(checker(p,c),p,c);
}
