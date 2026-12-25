# Hold the code of `Dcu/Examples/Code.antt` to the listings in `../asm`: each list there is what `gfx928.py` makes of
# the listing of the same name, term for term, and no listing is without its list or the other way round. So the code
# that the checker runs and the theorems speak of is the code of the listings, or this says not. It reads the text of
# the module only: nothing here says what the checker makes of a term.
#
# Usage: python -I asmcheck.py
import io
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gfx928  # noqa: E402

tests_dir = os.path.dirname(os.path.abspath(__file__))
asm_dir = os.path.normpath(os.path.join(tests_dir, "..", "asm"))
code = os.path.normpath(os.path.join(tests_dir, "..", "antt", "Dcu", "Examples", "Code.antt"))

SIG = re.compile(r"^unfoldable pub ([a-z0-9-]+) : (\([a-z ]+ : Nat\) \u2192 )?List Insn$")


def lists(text):
    # Of the module: the name of each list of instructions, with the lines from its signature to its end.
    found, lines = {}, text.split("\n")
    i = 0
    while i < len(lines):
        m = SIG.match(lines[i])
        if m:
            name, block = m.group(1), [lines[i]]
            j = i + 1
            while j < len(lines) and not lines[j].endswith(" ]"):
                block.append(lines[j])
                j += 1
            if j < len(lines):
                block.append(lines[j])
            if name in found:
                print("%s: `%s` is defined twice" % (os.path.basename(code), name))
                return None
            found[name] = "\n".join(block)
            i = j + 1
            continue
        i += 1
    return found


def listing(name):
    # The list the module must hold for the listing `name`. Its parameters are the names that stand in `{...}` in the
    # listing, in the order of their first coming.
    path = os.path.join(asm_dir, name + ".s")
    text = io.open(path, encoding="utf-8").read()
    params = []
    for expr in re.findall(r"\{([^}]*)\}", text):
        for p in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", expr):
            if p not in params:
                params.append(p)
    terms = gfx928.load(text, path)
    ty = "(%s : Nat) \u2192 List Insn" % " ".join(params) if params else "List Insn"
    decl = "%s-code" % name
    head = "unfoldable pub %s : %s\n%s%s = " % (decl, ty, decl, (" " + " ".join(params)) if params else "")
    return decl, head + gfx928.items(terms)


def main():
    text = io.open(code, encoding="utf-8").read()
    found = lists(text)
    if found is None:
        return 1
    bad = 0
    names = sorted(f[:-2] for f in os.listdir(asm_dir) if f.endswith(".s"))
    for name in names:
        decl, want = listing(name)
        have = found.get(decl)
        if have is None:
            print("%s: the listing `%s.s` has no list in it" % (os.path.basename(code), name))
            bad += 1
        elif have != want:
            print("%s: the list `%s` is not what `gfx928.py` makes of `../asm/%s.s`:" % (os.path.basename(code), decl, name))
            for a, b in zip(have.split("\n"), want.split("\n")):
                if a != b:
                    print("    the module has:      %s\n    the listing gives:   %s" % (a.strip(), b.strip()))
                    break
            else:
                print("    the two differ in the number of their instructions: %d and %d" % (len(have.split("\n")), len(want.split("\n"))))
            bad += 1
    for decl in sorted(found):
        if decl[:-5] not in names:
            print("%s: the list `%s` has no listing in `../asm`" % (os.path.basename(code), decl))
            bad += 1
    print("%d listings, %d lists in the module: %s" % (len(names), len(found), "the same" if not bad else "%d apart" % bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main())
