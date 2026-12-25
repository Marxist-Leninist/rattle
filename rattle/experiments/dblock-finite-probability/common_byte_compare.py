"""Exact toy induced-byte likelihood comparison across tokenizations.
For a real model, need normalized sequence/EOS support and certified byte event.
Do not substitute canonical token path for sum of all decoded histories.
"""
from fractions import Fraction as F
from itertools import product
import hashlib
from metric_oracle_v3 import need,pmf,nll_interval_from_mass,bits
def finite_token_distribution(tokens,conditional,max_tokens,limit=10000):
 need(type(tokens) in (tuple,list) and 1<=len(tokens)<=5 and all(type(t) is bytes and len(t)>0 for t in tokens),'token vocabulary')
 need(type(max_tokens) is int and 0<=max_tokens<=5,'history horizon')
 V=len(tokens);eos=V;out={};seen=0
 def walk(history,text,mass):
  nonlocal seen
  seen+=1;need(seen<=limit,'enumeration bound')
  p=pmf(conditional(history));need(len(p)==V+1,'EOS pmf')
  if len(history)==max_tokens:need(p[eos]==1,'terminal EOS not certain')
  out[text]=out.get(text,F(0))+mass*p[eos]
  if len(history)<max_tokens:
   for i,w in enumerate(p[:V]):
    if w:walk(history+(i,),text+tokens[i],mass*w)
 walk((),b'',F(1));need(sum(out.values())==1,'byte distribution mass')
 return out
def target_byte_mass(target,tokens,conditional,max_tokens):
 need(type(target) is bytes and 1<=len(tokens)<=5 and all(type(t) is bytes and len(t)>0 for t in tokens),'target/vocab')
 need(type(max_tokens) is int and 0<=max_tokens<=5,'history horizon')
 V=len(tokens);seen=0
 def rec(history,i):
  nonlocal seen
  seen+=1;need(seen<=10000,'target enumeration')
  p=pmf(conditional(history));need(len(p)==V+1,'EOS pmf')
  if len(history)==max_tokens:need(p[V]==1,'terminal EOS not certain')
  if i==len(target):return p[V]
  if len(history)==max_tokens:return F(0)
  return sum((p[j]*rec(history+(j,),i+len(tok)) for j,tok in enumerate(tokens) if p[j] and target.startswith(tok,i)),F(0))
 return rec((),0)
def condition_length(dist,T):
 need(type(T) is int and T>=0,'length')
 z=sum(v for k,v in dist.items() if len(k)==T);need(z>0,'length event support')
 return {k:v/z for k,v in dist.items() if len(k)==T and v}
def event_sha(b):return hashlib.sha256(b).hexdigest()
def aggregate(records):
 need(type(records) is list and records,'records')
 seen=set();total=0;lo=F(0);hi=F(0)
 for r in records:
  need(type(r) is dict and set(r)=={'document_sha','bytes','p_lower','p_upper'},'document schema')
  h=r['document_sha'];need(type(h) is str and len(h)==64 and h not in seen and all(c in '0123456789abcdef' for c in h),'document identity')
  n=r['bytes'];need(type(n) is int and n>0,'byte denominator');seen.add(h);total+=n
  a,b=nll_interval_from_mass(r['p_lower'],r['p_upper']);lo+=a
  hi=None if hi is None or b is None else hi+b
 # Convert total natural-log bounds to bits / total exact bytes.
 lo_bits=bits((lo,lo))[0]/total
 hi_bits=None if hi is None else bits((hi,hi))[1]/total
 return dict(lower=lo_bits,upper=hi_bits,byte_count=total,doc_ids=sorted((r['document_sha'],r['bytes']) for r in records))
def compare_models(a,b):
 required={'model_sha','dataset_sha','split_sha','event_condition','normalized_byte_certificate_sha','tokenizer_sha','records','selection_split','evaluation_split'}
 for z in (a,b):
  need(type(z) is dict and set(z)==required,'comparison schema')
  for k in ('model_sha','dataset_sha','split_sha','normalized_byte_certificate_sha','tokenizer_sha'):
   need(type(z[k]) is str and len(z[k])==64 and all(c in '0123456789abcdef' for c in z[k]),'certificate metadata')
  need(z['selection_split'] in ('dev','none') and z['evaluation_split'] in ('dev','test'),'test selection')
 if any(a[k]!=b[k] for k in ('dataset_sha','split_sha','event_condition','evaluation_split')):return 'ABSTAIN_OBSERVABLE'
 aa,bb=aggregate(a['records']),aggregate(b['records'])
 if aa['doc_ids']!=bb['doc_ids']:return 'ABSTAIN_DOCUMENT_OR_DENOMINATOR'
 # Tokenizer can differ ONLY because each model has an independent certificate
 # of the same normalized induced byte event; certificates must be validated
 # externally, not forged by passing a digest string.
 if aa['upper'] is not None and aa['upper']<bb['lower']:return 'A_CERTIFIED_BETTER'
 if bb['upper'] is not None and bb['upper']<aa['lower']:return 'B_CERTIFIED_BETTER'
 return 'ABSTAIN_BOUND_OVERLAP'
