# The sixteen changes that an audit of the first version of `Dcu` made up on its own, apart from `negative.py`: does
# any claim or theorem notice them? The audit found fifteen noticed by nothing. They are kept apart from
# `negative.py` because the author of the claims did not choose them, and they are kept in the audit's form, except
# that five entries are re-anchored to text that has changed since: S2, S3, S5, V2, and T1, whose list of replacements
# was empty. A change counts as noticed when the checker refuses a declaration in a file other than the one changed;
# a change whose text is not found once in its file is said not to apply, and counts as missed.
# Works on a copy of `Dcu` outside the tree; changes nothing in the tree.
# Usage: python -I -B auditprobe.py <gpu-model/dcu/tests> <antt.exe>
import io, json, os, shutil, subprocess, sys, tempfile

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
tests, exe = sys.argv[1], sys.argv[2]
antt_dir = os.path.normpath(os.path.join(tests, "..", "antt"))
LAM, CONS, MAPS = "\u03bb", "\u2237", "\u21a6"
SCOPED, INTERP, EVENT, STATE, CHECKED = ("Memory/Scoped.antt", "Exec/Interp.antt", "Base/Event.antt", "State/State.antt",
                                         "Examples/Checked.antt")

mut = [
    (SCOPED, "S1 store buffer kept per wave, not per lane",
     "    buf = set s.buf (a, l) (w " + CONS + " get s.buf (a, l));\n"
     "    pend = lanes-keeping a l (get s.buf (a, l)) (w " + CONS + " get s.buf (a, l)) s.pend }",
     "    buf = set s.buf (a, 0) (w " + CONS + " get s.buf (a, 0));\n"
     "    pend = lanes-keeping a l (get s.buf (a, 0)) (w " + CONS + " get s.buf (a, 0)) s.pend }"),
    (SCOPED, "S2 an atomic does not see other lanes' un-landed writes",
     "      ++ List.flatMap (" + LAM + " p. landed L a sp x op p.0 p.1) ways",
     "      ++ []"),
    (SCOPED, "S3 a write that makes its way is published to every wave, whatever the scope",
     "    if L.group d == L.group a then [ shown ] else List.flatMap (publishes L a) (publishes L d shown)",
     "    List.flatMap (publishes L a) (publishes L d shown)"),
    (SCOPED, "S4 other lanes of the same wave cannot see this lane's write",
     "if d == a && c == l then [] else", "if d == a then [] else"),
    (SCOPED, "S5 a lane reads what its work-group has been shown before its own buffer",
     "    elim (first sp x (get s.buf (a, l))) [\n"
     "      some v " + MAPS + " v\n"
     "      | none " + MAPS + " elim (first sp x (shown (L.group a) s)) [ some v " + MAPS + " v | none " + MAPS +
     " get (words (L.group a) sp s.glob) x ] ]",
     "    elim (first sp x (shown (L.group a) s)) [\n"
     "      some v " + MAPS + " v\n"
     "      | none " + MAPS + " elim (first sp x (get s.buf (a, l))) [ some v " + MAPS + " v | none " + MAPS +
     " get (words (L.group a) sp s.glob) x ] ]"),
    (SCOPED, "S6 a lane's held writes are no longer first in, first seen",
     "    buf = set s.buf (a, l) (w " + CONS + " get s.buf (a, l));",
     "    buf = set s.buf (a, l) (get s.buf (a, l) ++ [ w ]);"),
    (INTERP, "I1 s_cmp compares the operands the other way round",
     "flagged (tested c (src s a) (src s b)) (onward s))", "flagged (tested c (src s b) (src s a)) (onward s))"),
    (INTERP, "I3 s_and_saveexec does not save EXEC", "(put64 (dpair n) s.exec s)))", "s))"),
    (INTERP, "I4 s_barrier does not count the phase", "  pure (onward (record s { bar = suc s.bar }))", "  pure (onward s)"),
    (INTERP, "I5 v_atomic ignores the offset",
     "atomic-lanes n sp a off op b (l " + CONS + " rest) s = elim (place (address s a off l)) [",
     "atomic-lanes n sp a off op b (l " + CONS + " rest) s = elim (place (address s a 0 l)) ["),
    (EVENT, "E1 an atomic sub adds", "applied (sub v) old = w-sub old v", "applied (sub v) old = w-add old v"),
    (EVENT, "A1 min and max are swapped",
     "applied (minimum v) old = min old v\napplied (maximum v) old = max old v",
     "applied (minimum v) old = max old v\napplied (maximum v) old = min old v"),
    (STATE, "T1 SCC is set when the wave enters",
      [("eqPair, false, if", "eqPair, false, true, if"), ("  scc = false;", "  scc = true;")], []),
    (STATE, "T2 EXEC is 1 when the wave enters, every lane still at work", "  exec = 2 ^ n - 1;", "  exec = 1;"),
    (CHECKED, "V1 `within` is always true",
     "within ss ts = List.all ss (" + LAM + " s. List.any ts (" + LAM + " t. s == t))", "within ss ts = true"),
    (CHECKED, "V2 `snap` reads the share, not device memory", "snap cells m = List.map (" + LAM + " x. get m.vm x) cells",
     "snap cells m = List.map (" + LAM + " x. get (get m.lds 0) x) cells"),
]


def path(p):
    return os.path.abspath(p).replace("\\", "/")


def run(lib, title=""):
    p = subprocess.run([exe, "check", "--no-cache", "Dcu"], cwd=lib, env=dict(os.environ, TERM="dumb"), capture_output=True,
                       text=True, encoding="utf-8", errors="replace")
    out = [l for l in (p.stdout + p.stderr).splitlines() if l.strip()]
    refused = []
    for l in out:
        if ".antt:" in l and " in `" in l:
            at, name = l.split(".antt:")[0].replace("\\", "/") + ".antt", l.split(" in `")[1].split("`")[0]
            if "declaration(s)" not in l and (at, name) not in refused:
                refused.append((at, name))
    last = [l for l in out if "library checked together" in l]
    i = last[-1].find("library `") if last else -1
    SHOW = os.environ.get("SHOW", "")
    if SHOW and SHOW in title:
        for l in out:
            if l.strip():
                print("      | " + l[:230])
    return p.returncode, refused, (last[-1][i:][-110:] if i >= 0 else (out[-1][-160:] if out else ""))


tmp = tempfile.mkdtemp(prefix="dcu-auditprobe-")
try:
    lib, src = os.path.join(tmp, "antt"), os.path.join(tmp, "src")
    shutil.copytree(os.path.join(antt_dir, "Dcu"), os.path.join(lib, "Dcu"))
    os.makedirs(src)
    io.open(os.path.join(src, "Lib.antt"), "w", encoding="utf-8", newline="").write("")
    project = json.load(io.open(os.path.join(antt_dir, "antt-project.json"), encoding="utf-8"))
    for name in ("X86", "std", "native"):
        project["mounts"][name] = path(os.path.join(antt_dir, project["mounts"][name]))
    io.open(os.path.join(lib, "antt-project.json"), "w", encoding="utf-8", newline="").write(json.dumps(project, indent=2) + "\n")
    io.open(os.path.join(tmp, "antt-project.json"), "w", encoding="utf-8", newline="").write(json.dumps({
        "name": "Probe", "src": "src",
        "mounts": {"Dcu": path(lib), "X86": project["mounts"]["X86"], "std": project["mounts"]["std"],
                   "native": project["mounts"]["native"]},
        "native-extensions": project["native-extensions"]}, indent=2) + "\n")
    originals = {f: io.open(os.path.join(lib, "Dcu", f), encoding="utf-8", newline="").read() for f in {m[0] for m in mut}}
    rc, refused, summary = run(lib)
    print("as the tree: exit=%d %s" % (rc, summary))
    missed = 0
    for f, title, a, b in mut:
        text = originals[f]
        pairs = [(a, b)] if isinstance(a, str) else list(a)
        if any(text.count(x) != 1 for x, _ in pairs):
            print("CANNOT APPLY  %s: %s" % (title, [text.count(x) for x, _ in pairs]))
            continue
        for x, y in pairs:
            text = text.replace(x, y)
        io.open(os.path.join(lib, "Dcu", f), "w", encoding="utf-8", newline="").write(text)
        rc, refused, summary = run(lib, title)
        outside = sorted({n for at, n in refused if at != "Dcu/" + f})
        inside = sorted({n for at, n in refused if at == "Dcu/" + f})
        io.open(os.path.join(lib, "Dcu", f), "w", encoding="utf-8", newline="").write(originals[f])
        missed += 0 if outside else 1
        print("%s  %s\n      exit=%d; refused elsewhere: %s%s" % (
            "NOTICED " if outside else "MISSED  ", title, rc, ", ".join(outside) or "nothing",
            ("; refused in the file changed: " + ", ".join(inside)) if inside else ""))
    rc, refused, summary = run(lib)
    print("restored: exit=%d %s" % (rc, summary))
    print("%d of %d missed" % (missed, len(mut)))
finally:
    shutil.rmtree(tmp, ignore_errors=True)
