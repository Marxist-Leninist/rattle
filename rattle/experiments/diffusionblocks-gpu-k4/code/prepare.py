import argparse,hashlib,json,pathlib,re
import pyarrow.parquet as pq
P=pathlib.Path
def sha(b):return hashlib.sha256(b).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--train',required=True);p.add_argument('--validation',required=True);p.add_argument('--test',required=True);p.add_argument('--out',required=True);a=p.parse_args()
 out=P(a.out);out.mkdir(exist_ok=False); seen=set();m={'schema':'wikitext-byte-document.v1','tokenizer':'UTF-8 bytes 0..255 (no cross-document windows)','split_source':'original cached WikiText Parquet train/validation/test','splits':{}}
 # Prefer keeping val/test; training duplicates excluded from training.
 for key in ('test','validation','train'):
  source=P(getattr(a,key));rows=pq.read_table(source,columns=['text']).column(0).to_pylist();docs=[];cur=[]
  for r in rows:
   if re.match(r'^\s*=\s[^=\n].*?\s=\s*$',r.strip()):
    if cur:docs.append(''.join(cur).encode('utf-8'));cur=[]
   cur.append(r)
  if cur:docs.append(''.join(cur).encode('utf-8'))
  entries=[];pos=0;dups=0
  with (out/(key+'.bin')).open('wb') as f:
   for doc in docs:
    if len(doc)<257:continue
    h=sha(doc)
    if h in seen:dups+=1;continue
    seen.add(h);entries.append({'offset':pos,'length':len(doc),'sha256':h});f.write(doc);pos+=len(doc)
  assert len(entries)>10 and pos>100000,(key,len(entries),pos)
  m['splits'][key]={'source_sha256':sha(source.read_bytes()),'rows':len(rows),'doc_count':len(entries),'duplicate_docs_removed':dups,'bytes':pos,'sha256':sha((out/(key+'.bin')).read_bytes()),'documents':entries}
 (out/'manifest.json').write_text(json.dumps(m,indent=2)+'\n')
 print({k:{x:v[x] for x in ('rows','doc_count','duplicate_docs_removed','bytes','sha256')} for k,v in m['splits'].items()})
if __name__=='__main__':main()
