#!/usr/bin/env python3
"""Partition the exact generated full oracle table, no sampling, no proof bypass."""
import hashlib,json,pathlib,re,sys
SOURCE="8fcd3db7dfd63d18ee947bd5725b7790dbc4c15126b840b99958d5f4303359fc"
ROWS="1f6b0345a8429424ec256126ef26a5d670c77f9a7480eed84de538b069046a7b"
N=17828;COLS=23;BLOCK=400
def sha(b): return hashlib.sha256(b).hexdigest()
def canonical(rows):return json.dumps(rows,separators=(",",":")).encode()
def parse(src):
    start=f"static ROWS: [[u64; {COLS}]; {N}] = [\n"
    pre,sep,tail=src.partition(start)
    if sep!=start:raise ValueError("missing exact full static header")
    body,sep,driver=tail.partition("];\n")
    if sep!="];\n" or driver.count(f"while i < {N} ")!=1 or driver.count(f"if i=={N} ")!=1:raise ValueError("unexpected driver/header")
    rows=[]
    for line in body.splitlines():
        if not line.endswith(","):raise ValueError("unrecognized row")
        row=json.loads(line[:-1])
        if type(row)!=list or len(row)!=COLS or any(type(v)!=int or not 0<=v<2**64 for v in row):raise ValueError("row shape/range")
        rows.append(row)
    if len(rows)!=N or sha(canonical(rows))!=ROWS:raise ValueError("full rows pin")
    return pre,driver,rows
def render(pre,driver,rows):
    c=len(rows)
    return pre+f"static ROWS: [[u64; {COLS}]; {c}] = [\n"+''.join('['+','.join(str(v) for v in row)+'],\n' for row in rows)+'];\n'+driver.replace(f"while i < {N} ",f"while i < {c} ").replace(f"if i=={N} ",f"if i=={c} ")
def audit(entries,rows):
    at=0;rebuilt=[]
    for e in entries:
        a,b,part=e["start"],e["end_exclusive"],e["rows"]
        if a!=at or not (a<b<=N) or len(part)!=b-a or len(part)>BLOCK or part!=rows[a:b]:raise ValueError("overlap/gap/content")
        if sha(canonical(part))!=e["rows_sha256"]:raise ValueError("chunk digest")
        rebuilt.extend(part);at=b
    if at!=N or rebuilt!=rows or sha(canonical(rebuilt))!=ROWS:raise ValueError("reconstruction")
    return True
def main(src,d):
    raw=src.read_bytes()
    if sha(raw)!=SOURCE:raise ValueError("source SHA mismatch")
    pre,driver,rows=parse(raw.decode())
    entries=[]
    for a in range(0,N,BLOCK):
        b=min(a+BLOCK,N);p=rows[a:b];content=render(pre,driver,p)
        entries.append(dict(start=a,end_exclusive=b,count=b-a,rows=p,rows_sha256=sha(canonical(p)),source_sha256=sha(content.encode()),file=f"chunk-{a:05d}-{b:05d}.rt"))
    assert len(entries)==45 and audit(entries,rows)
    # Independently reject gaps, duplicate coverage, bad digest and changed contents.
    checks=[]
    for variant in ("missing","duplicate","reordered","changed","digest"):
        x=[dict(e) for e in entries]
        if variant=="missing": x.pop(1)
        elif variant=="duplicate":x.insert(1,x[0])
        elif variant=="reordered":x[1],x[2]=x[2],x[1]
        elif variant=="changed":
            x[0]["rows"]=[row[:] for row in x[0]["rows"]];x[0]["rows"][0][0]+=1
        else:x[0]["rows_sha256"]="0"*64
        try:audit(x,rows)
        except ValueError:checks.append(variant)
        else:raise AssertionError("control did not reject: "+variant)
    d.mkdir(mode=0o700)
    readback=[]
    for e in entries:
        path=d/e["file"];content=render(pre,driver,e["rows"])
        with path.open("x") as out:out.write(content)
        assert sha(path.read_bytes())==e["source_sha256"]
        # Parse each generated source independently to reconstruct the rows.
        body=path.read_text().partition(f"static ROWS: [[u64; {COLS}]; {e['count']}] = [\n")[2].partition("];\n")[0]
        recovered=[json.loads(line[:-1]) for line in body.splitlines()]
        readback.append(dict(e,rows=recovered))
    assert audit(readback,rows)
    manifest=dict(full_source_sha256=SOURCE,full_rows_sha256=ROWS,rows=N,columns=COLS,block_limit=BLOCK,chunks=[{k:v for k,v in e.items() if k!="rows"} for e in entries],complete_ordered_reconstruction=True,negative_controls=checks,compiled_chunks=0,scope="source partition coverage only; proof/typing/verdict separate")
    (d/"manifest.json").write_text(json.dumps(manifest,indent=2,sort_keys=True)+"\n")
    print(json.dumps({k:v for k,v in manifest.items() if k!="chunks"},sort_keys=True))
if __name__=="__main__": main(pathlib.Path(sys.argv[1]),pathlib.Path(sys.argv[2]))

