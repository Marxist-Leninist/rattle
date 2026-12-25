// Reference integration; no native Rattle proof or machine-code dispatch claim.
import {pattern,receipt} from './logic-patterns.mjs';
const P=['atom',0],Q=['atom',1],R=['atom',2];
const and=(a,b)=>['and',a,b],not=a=>['not',a],imp=(a,b)=>['implies',a,b];
const D=imp(R,Q),F=and(P,R),T=and(P,Q);
export const predicates=Object.freeze({P:'full tile (exactly 8 bytes)',Q:'width supports packed layout (2 bytes)',R:'packed mode configured'});
export function audit(checker=receipt){
 const cases={ungated:pattern([F],T,checker),gated:pattern([D,F],T,checker),
  negated:pattern([D,F],not(T),checker),vacuous:pattern([D,F,not(Q)],T,checker),
  redundantP:pattern([D,F,P],T,checker),forward:pattern([D,F],and(F,Q),checker),
  reverse:pattern([D,and(F,Q)],F,checker)};
 return {predicates,cases};
}
export function individuallyRemovable(named,conclusion,checker=receipt){
 if(!Array.isArray(named)||named.length>8||named.some(x=>!x||typeof x.name!=='string'||!x.name.length)||new Set(named.map(x=>x.name)).size!==named.length)throw new TypeError('named premise input');
 const full=pattern(named.map(x=>x.formula),conclusion,checker);
 if(full.packed_receipt!==256)return {full,removals:[],scope:'only nonvacuous obligations are candidates'};
 const removals=named.map((x,i)=>({name:x.name,without:pattern(named.filter((_,j)=>j!==i).map(y=>y.formula),conclusion,checker)}))
 .map(x=>({...x,individuallyRemovable:x.without.packed_receipt===256}));
 return {full,removals,scope:'one premise removed at a time; not a joint deletion certificate'};
}
export function dispatchTile(bytes,width,packedConfigured,checker=receipt){
 if(!(bytes instanceof Uint8Array)||bytes.length>8||![1,2,4].includes(width)||typeof packedConfigured!=='boolean')throw new TypeError('tile configuration');
 const p=bytes.length===8,q=width===2,r=packedConfigured;
 // This independent runtime check establishes D on the actual supplied configuration.
 const domain=!r||q,guard=p&&r;
 const obligation=pattern([D,F],T,checker);
 let route='scalar',value=0;
 // Reference sum using two byte lanes at a time. No memory access based on untrusted masks.
 if(domain&&guard&&obligation.packed_receipt===256){
  for(let i=0;i<8;i+=2){const word=bytes[i]+256*bytes[i+1];value+=(word%256)+Math.floor(word/256);}
  route='packed-pair';
 }else{
  for(const byte of bytes)value+=byte;
 }
 return {value,route,domain,guard,predicates:{P:p,Q:q,R:r},obligation};
}
export {P,Q,R,D,F,T};
