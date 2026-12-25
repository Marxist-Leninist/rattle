# Write into one file every line of gfx928 assembly that the given files hold, for the census of `gfx928.py`. The files
# are read as data only: of a file of JSON records (`.jsonl`) every string in every record is taken apart into lines, and
# of any other file its lines are. A line that begins like an instruction, behind blanks, is kept as it is. What the
# records are is not asked: a folder is walked for its files, and a string that holds a listing gives its lines.
#
# Usage: python -I -B corpus.py <output file> <file or folder>...
#        python -I -B gfx928.py --census <output file>
import json
import os
import re
import sys

out_path, roots = sys.argv[1], sys.argv[2:]
line_rx = re.compile(r"^[ \t]+((?:s|v|ds|global|flat|buffer|scratch)_[a-z0-9_]+)(?:[ \t]+(.*?))?[ \t]*;?.?$")
files = []


def walk(root):
    if os.path.isfile(root):
        files.append(root)
        return
    for folder, _dirs, names in os.walk(root):
        for n in names:
            if n.endswith(".jsonl"):
                files.append(os.path.join(folder, n))


def strings(v):
    if isinstance(v, str):
        yield v
    elif isinstance(v, dict):
        for x in v.values():
            yield from strings(x)
    elif isinstance(v, list):
        for x in v:
            yield from strings(x)


for r in roots:
    walk(r)
kept = read = 0
with open(out_path, "w", encoding="utf-8", newline="\n") as out:
    for p in files:
        try:
            with open(p, encoding="utf-8", errors="replace") as f:
                for raw in f:
                    try:
                        v = json.loads(raw)
                    except ValueError:
                        continue
                    read += 1
                    for s in strings(v):
                        for line in s.split("\n"):
                            if line_rx.match(line.rstrip("\r")):
                                out.write(line.rstrip() + "\n")
                                kept += 1
        except OSError:
            continue
print("%d files, %d records, %d instruction lines" % (len(files), read, kept))
