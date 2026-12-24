import io,json,sqlite3,tempfile,random,pathlib
from curriculum import *
def row(i,n=10,opening=None,family=None,source="fixture"):
    m=[]
    for j in range(n):
        role="user" if j%2==0 else "assistant"
        s=(opening if opening is not None else f"What makes plant leaf variation {i} interesting?") if j==0 else (f"Can we examine the growth of fern leaves at stage {i}-{j}?" if role=="user" else f"At stage {i}-{j}, compare leaf shape and humidity before drawing conclusions.")
        m.append(dict(role=role,content=s))
    return dict(source=source,messages=m,family_id=family)
samples=[row(i,10+2*(i%8)) for i in range(240)]
# Duplicate and linked lineage; links from exact opening and source family are transitive.
samples += [row(900,10,"A linked botanical question", "branch-a"),row(901,12,"A different botanical question","branch-a"),row(902,10,"A different botanical question","branch-b"),row(903,14,"Another linked question","branch-b")]
samples += [samples[0], row(800,9), row(801,42)]
bad=row(802);bad["messages"][1]["content"]="example@example.invalid"
bad2=row(803);bad2["messages"][1]["role"]="user"
samples += [bad,bad2, {"source":"unknown"}]
def run(rows,d):
    db=sqlite3.connect(d/"db")
    init(db)
    stats,_=ingest(db,io.BytesIO("".join(canonical(r)+"\n" for r in rows).encode()),tokenizer("utf8-smoke"),"fixed",True)
    report=choose(db,25000,d,"fixed","utf8-smoke")
    data={label:[json.loads(l) for l in (d/(label+".jsonl")).read_text().splitlines()] for label in ["mixed","long_first","validation","test"]}
    linked=[normalize(r,tokenizer("utf8-smoke"))[0] for r in samples[240:244]]
    groups={db.execute("SELECT grp FROM final WHERE id=?",(k,)).fetchone()[0] for k in linked}
    assert len(groups)==1
    assert stats["duplicate"]==1 and stats["unique"]==244 and sum(v for k,v in stats.items() if k.startswith("reject:"))==5
    assert {v["id"] for v in data["mixed"]}=={v["id"] for v in data["long_first"]}
    assert report["matched_content_units"]==sum(v["content_units"] for v in data["mixed"])
    assert report["matched_assistant_units"]==sum(v["assistant_units"] for v in data["long_first"])
    assert sorted([len(v["messages"]) for v in data["long_first"]],reverse=True)==[len(v["messages"]) for v in data["long_first"]]
    assert len({v["id"] for v in data["mixed"]+data["validation"]+data["test"]})==len(data["mixed"]+data["validation"]+data["test"])
    db.close()
    return stats,report,data
with tempfile.TemporaryDirectory() as t:
    a=pathlib.Path(t)/"a";a.mkdir()
    b=pathlib.Path(t)/"b";b.mkdir()
    x=run(samples,a)
    y=samples[:];random.Random(2).shuffle(y)
    assert x==run(y,b)
    print(json.dumps({"fixture":x[1],"ingest":dict(x[0])},sort_keys=True))
    # Full CLI smoke with installed actual tokenizer, source adapter schema fixture
    raw=[row(i,10+2*(i%4),source="fixture") for i in range(24)]
    dest=pathlib.Path(t)/"source_fixture.jsonl"
    dest.write_text("".join(canonical(r)+"\n" for r in raw))
    import subprocess,sys
    subprocess.run([sys.executable,"curriculum.py","--input",str(dest),"--out",str(pathlib.Path(t)/"actual"),"--budget","10000","--tokenizer","o200k_base","--fixture"],check=True)
for m in range(45):
    for t in (0,1,65536,65537):
        for remain in (0,1,65535,65536,65537,2**63-1):
            expected=10<=m<=40 and m%2==0 and 0<t<=65536 and t<=remain
            assert gate(m,t,remain)==expected
r=dict(base_sha256="1"*64,tokenizer_sha256="2"*64,template_sha256="3"*64,train_membership_sha256="a"*64,eval_sha256="b"*64,seed="s",entry_definition="distinct-new-surviving",training_config_sha256="c"*64,curriculum="mixed",content_units=100,assistant_units=60,candidate_count_updates=500_000_000,distinct_new_retained_entries=400_000_000)
s=dict(r,curriculum="long_first")
assert audit_receipts(r,s)["matched"]
for change in ({"distinct_new_retained_entries":399_999_999},{"distinct_new_retained_entries":400_000_001},{"content_units":101},{"eval_sha256":"bad"},{"candidate_count_updates":399_999_999},{"distinct_new_retained_entries":True}):
    try: audit_receipts(r,dict(s,**change))
    except ValueError: pass
    else: raise AssertionError(change)
print("PASS deterministic group/whole dialogue/exact exposure/receipt gate; 1080 boundary combinations")
