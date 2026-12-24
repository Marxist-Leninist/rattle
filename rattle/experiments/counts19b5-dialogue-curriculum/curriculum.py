"""Whole-dialogue dataset staging; no trainer or model changes."""
import argparse, hashlib, json, re, sqlite3, unicodedata
from collections import Counter
from pathlib import Path

MAX_LINE=2_000_000
MAX_DIALOGUE_BYTES=262_144
MIN_MESSAGES=10
MAX_MESSAGES=40
MAX_TOKENS=65536
SOURCES={
 "ultrachat-h4": "MIT",
 "ultrachat-thunlp": "MIT",
 "appliedlucent": "Apache-2.0",
 "fixture": "local synthetic test only",
}
PII=re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|\b(?:\d[ -]?){9,19}\b",re.I)
def digest(s): return hashlib.sha256(s.encode("utf-8")).hexdigest()
def canonical(x): return json.dumps(x,ensure_ascii=False,separators=(",",":"),sort_keys=True)
def norm(s):
    if not isinstance(s,str): raise ValueError("nonstring")
    return unicodedata.normalize("NFC",s).strip()
def fingerprint(s): return " ".join(s.split())
def split(root,seed):
    x=int(digest("split:"+seed+":"+root)[:16],16)%10000
    return "train" if x<8000 else "validation" if x<9000 else "test"
def gate(n,nt,remaining):
    return MIN_MESSAGES<=n<=MAX_MESSAGES and n%2==0 and 0<nt<=MAX_TOKENS and nt<=remaining
def tokenizer(mode):
    if mode=="utf8-smoke": return lambda s: len(s.encode("utf-8"))
    if mode!="o200k_base": raise ValueError("unknown tokenizer")
    import tiktoken
    e=tiktoken.get_encoding(mode)
    return lambda s: len(e.encode_ordinary(s))
def normalize(row,count):
    if not isinstance(row,dict) or row.get("source") not in SOURCES: raise ValueError("source")
    source=row["source"]
    msgs=row.get("messages")
    if source=="ultrachat-thunlp" and msgs is None:
        src_list=row.get("data")
        if not isinstance(src_list,list): raise ValueError("roles")
        msgs=[{"role":"user" if i%2==0 else "assistant","content":v} for i,v in enumerate(src_list)]
    if not isinstance(msgs,list) or not MIN_MESSAGES<=len(msgs)<=MAX_MESSAGES or len(msgs)%2:
        raise ValueError("message_count")
    out=[]
    for i,m in enumerate(msgs):
        role="user" if i%2==0 else "assistant"
        if not isinstance(m,dict) or m.get("role")!=role: raise ValueError("roles")
        s=norm(m.get("content"))
        if not s or PII.search(s): raise ValueError("empty_or_pii_heuristic")
        if any(ord(c)<32 and c not in "\t\n\r" for c in s): raise ValueError("controls")
        out.append({"role":role,"content":s})
    payload=canonical(out)
    if len(payload.encode("utf-8"))>MAX_DIALOGUE_BYTES: raise ValueError("bytes")
    # Separate text events and exact token exposure count. This serialization is NOT the deployed Count tokenizer/template.
    n=sum(count(m["content"]) for m in out)
    a=sum(count(m["content"]) for m in out if m["role"]=="assistant")
    if not gate(len(out),n,MAX_TOKENS) or a<=0: raise ValueError("tokens")
    key=digest(canonical([(m["role"],fingerprint(m["content"])) for m in out]))
    opening="p:"+digest(fingerprint(out[0]["content"]))
    family=row.get("family_id")
    if family is not None:
        family=norm(family)
        if not family or len(family)>256: raise ValueError("family")
        family="f:"+digest(source+":"+family)
    return key,opening,family,payload,len(out),n,a,source
def init(db):
    db.execute("PRAGMA temp_store=FILE")
    db.execute("PRAGMA cache_size=-32768")
    db.executescript("""
      CREATE TABLE nodes(id TEXT PRIMARY KEY,parent TEXT NOT NULL);
      CREATE TABLE dialogs(id TEXT PRIMARY KEY,prompt TEXT NOT NULL,payload TEXT NOT NULL,
           n INTEGER NOT NULL,tokens INTEGER NOT NULL,assistant INTEGER NOT NULL,source TEXT NOT NULL);
      CREATE TABLE final(id TEXT PRIMARY KEY,grp TEXT NOT NULL,split TEXT NOT NULL,ord TEXT NOT NULL);
    """)
def root(db,k):
    db.execute("INSERT OR IGNORE INTO nodes VALUES (?,?)",(k,k))
    trail=[]
    while True:
        p=db.execute("SELECT parent FROM nodes WHERE id=?",(k,)).fetchone()[0]
        if p==k: break
        trail.append(k); k=p
    db.executemany("UPDATE nodes SET parent=? WHERE id=?",((k,x) for x in trail))
    return k
def union(db,a,b):
    a,b=sorted((root(db,a),root(db,b)))
    if a!=b: db.execute("UPDATE nodes SET parent=? WHERE id=?",(a,b))
def ingest(db,stream,count,seed,allow_fixture=False,source_manifest=None):
    stats=Counter()
    input_hash=hashlib.sha256()
    while True:
        line=stream.readline(MAX_LINE+1)
        if not line: break
        if len(line)>MAX_LINE: raise ValueError("oversize_input_line: abort, never truncate")
        input_hash.update(line)
        stats["input"]+=1
        try:
            raw=json.loads(line)
            if not isinstance(raw,dict): raise ValueError("source")
            src=raw.get("source")
            if not isinstance(src,str): raise ValueError("source")
            if (allow_fixture and src!="fixture") or (not allow_fixture and src not in (source_manifest or {})): raise ValueError("source")
            key,p,f,payload,n,t,a,source=normalize(raw,count)
        except (ValueError,UnicodeError) as e:
            # Do not log raw input or arbitrary exception contents.
            reason=str(e)
            stats["reject:"+reason if reason in {"source","roles","message_count","nonstring","empty_or_pii_heuristic","controls","bytes","tokens","family"} else "reject:malformed"]+=1
            continue
        root(db,p)
        if f: union(db,p,f)
        old=db.execute("SELECT payload,source FROM dialogs WHERE id=?",(key,)).fetchone()
        if old:
            stats["duplicate"]+=1
            # Stable canonical representative independent of arrival order.
            if (payload,source)<tuple(old):
                db.execute("UPDATE dialogs SET payload=?,n=?,tokens=?,assistant=?,source=? WHERE id=?",(payload,n,t,a,source,key))
        else:
            db.execute("INSERT INTO dialogs VALUES (?,?,?,?,?,?,?)",(key,p,payload,n,t,a,source))
            stats["unique"]+=1
        if stats["input"]%1000==0: db.commit()
    db.commit()
    # Full grouping pass after all lineage unions, not online split-by-row.
    cur=db.execute("SELECT id,prompt FROM dialogs ORDER BY id")
    for key,p in cur:
        g=root(db,p)
        # Use stable minimum node ID as component identity.
        db.execute("INSERT INTO final VALUES (?,?,?,?)",(key,g,split(g,seed),digest("order:"+seed+":"+key)))
    db.execute("CREATE INDEX final_split_order ON final(split,ord,id)")
    db.commit()
    return stats,input_hash.hexdigest()
def choose(db,budget,outdir,seed,count_mode):
    # Exact same subset for both order-only curricula, selecting complete dialogues.
    # Greedy fit across hash order; never silently claim exact external count-entry budget.
    db.execute("CREATE TEMP TABLE chosen(id TEXT PRIMARY KEY)")
    spent=0; ast=0; docs=0
    for key,t,a,n in db.execute("SELECT d.id,d.tokens,d.assistant,d.n FROM dialogs d JOIN final f USING(id) WHERE f.split='train' ORDER BY f.ord,f.id"):
        if gate(n,t,budget-spent):
            db.execute("INSERT INTO chosen VALUES (?)",(key,))
            spent+=t; ast+=a; docs+=1
    for label,order in [("mixed","f.ord,f.id"),("long_first","d.n DESC,d.tokens DESC,f.ord,f.id"),
                        ("validation","f.ord,f.id"),("test","f.ord,f.id")]:
        if label in ("mixed","long_first"):
            where="JOIN chosen c USING(id) "
        else: where="WHERE f.split='"+label+"' "
        with (outdir/(label+".jsonl")).open("x",encoding="utf-8") as out:
            for key,payload,g,t,a,source in db.execute("SELECT d.id,d.payload,f.grp,d.tokens,d.assistant,d.source FROM dialogs d JOIN final f USING(id) "+where+"ORDER BY "+order):
                out.write(canonical(dict(id=key,group=g,messages=json.loads(payload),content_units=t,assistant_units=a,source=source))+"\n")
    split_counts={s:dict(dialogues=n,content_units=t,assistant_units=a) for s,n,t,a in db.execute("SELECT split,count(*),sum(tokens),sum(assistant) FROM final JOIN dialogs USING(id) GROUP BY split")}
    leak=db.execute("SELECT count(*) FROM (SELECT grp FROM final GROUP BY grp HAVING count(DISTINCT split)>1)").fetchone()[0]
    assert leak==0 and spent<=budget
    def hash_ids(query):
        h=hashlib.sha256()
        for (key,) in db.execute(query): h.update((key+"\n").encode())
        return h.hexdigest()
    membership=hash_ids("SELECT id FROM chosen ORDER BY id")
    evaluation=hash_ids("SELECT split || ':' || id FROM final WHERE split!='train' ORDER BY split,id")
    return dict(train_membership_sha256=membership,eval_sha256=evaluation,seed=seed,tokenizer=count_mode,unit_definition="sum of standalone content-token lengths; excludes template",requested_budget=budget,matched_content_units=spent,matched_assistant_units=ast,matched_dialogues=docs,splits=split_counts,cross_split_group_leaks=leak)
def audit_receipts(a,b,floor=400_000_000):
    # Reports produced by actual trainer, not estimated from dialogue length.
    # Same starting model, tokenizer/template, corpus membership hash, update budget, data seed,
    # and evaluation set required. Receipts must use identical distinct-key semantics.
    keys=("base_sha256","tokenizer_sha256","template_sha256","train_membership_sha256","eval_sha256","seed","entry_definition","training_config_sha256")
    if any(not a.get(k) or a.get(k)!=b.get(k) for k in keys): raise ValueError("unmatched experiment identity")
    for k in keys:
        if k.endswith("sha256") and not re.fullmatch("[0-9a-f]{64}",str(a[k])): raise ValueError("invalid identity hash")
    if a.get("entry_definition")!="distinct-new-surviving": raise ValueError("ambiguous retained-entry definition")
    if a.get("curriculum")==b.get("curriculum") or {a.get("curriculum"),b.get("curriculum")}!={"mixed","long_first"}: raise ValueError("arms")
    metrics=("content_units","assistant_units","candidate_count_updates","distinct_new_retained_entries")
    for k in metrics:
        if type(a.get(k)) is not int or type(b.get(k)) is not int or min(a[k],b[k])<=0: raise ValueError("invalid metrics")
    if any(a[k]!=b[k] for k in metrics[:3]): raise ValueError("unmatched actual exposure")
    if min(a["distinct_new_retained_entries"],b["distinct_new_retained_entries"])<floor: raise ValueError("below retained entry floor")
    if any(r["distinct_new_retained_entries"]>r["candidate_count_updates"] for r in (a,b)): raise ValueError("impossible retained count")
    if a["distinct_new_retained_entries"]!=b["distinct_new_retained_entries"]: raise ValueError("unmatched retained cardinality")
    return {"matched":True,"floor":floor,"retained":{r["curriculum"]:r["distinct_new_retained_entries"] for r in (a,b)}}
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--input",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--budget",type=int,required=True);p.add_argument("--seed",default="counts19.5b-v1")
    p.add_argument("--tokenizer",choices=["utf8-smoke","o200k_base"],required=True)
    p.add_argument("--fixture",action="store_true",help="local synthetic test only, never mixed with real rows")
    p.add_argument("--sources",type=Path,help="operator-reviewed source license and pinned revision JSON")
    args=p.parse_args()
    if args.fixture == bool(args.sources): p.error("choose exactly one of --fixture or --sources")
    if args.tokenizer=="utf8-smoke" and not args.fixture: p.error("UTF8 smoke units are fixture-only")
    sources=json.loads(args.sources.read_text()) if args.sources else {}
    if not args.fixture and (not isinstance(sources,dict) or not sources or any(k not in SOURCES or k=="fixture" or not isinstance(v,dict) or v.get("license")!=SOURCES[k] or not re.fullmatch("[0-9a-f]{40}",v.get("revision","")) or v.get("synthetic_reviewed") is not True for k,v in sources.items())): p.error("sources requires pinned revisions, stated licenses and explicit synthetic review")
    if not 0<args.budget<2**63: p.error("invalid budget")
    args.out.mkdir() # fresh only, no mutation of existing outputs
    db=sqlite3.connect(args.out/"staging.sqlite")
    init(db)
    with args.input.open("rb") as f: stats,input_sha=ingest(db,f,tokenizer(args.tokenizer),args.seed,args.fixture,sources)
    result=choose(db,args.budget,args.out,args.seed,args.tokenizer)
    db.close()
    result["ingest"]=dict(stats)
    result["input_sha256"]=input_sha
    result["source_manifest"]=sources
    result["fixture_only"]=args.fixture
    (args.out/"manifest.json").write_text(json.dumps(result,sort_keys=True,indent=2)+"\n")
    print(json.dumps(result,sort_keys=True))
if __name__=="__main__": main()
