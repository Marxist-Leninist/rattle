#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Translation validation of the optimized Linux x86-64 controller and foreign adapters."""
import argparse
import ctypes as C
from hashlib import sha256
import json
from pathlib import Path
import shutil
from struct import unpack_from
import subprocess
import sys

HERE = Path(__file__).resolve().parent
CALLS = "setup spawn poll deadline stop grace pause reap release".split()
CONTROLLERS = ("main", "supervise", "escalate")


def digest(data):
    return sha256(data).hexdigest()


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def bv(x, n=64):
    return f"(_ bv{x % (1 << n)} {n})"


def op(operator, *args):
    return f"({operator} {' '.join(args)})"


def low(x):
    return f"((_ extract 31 0) {x})"


def sx(x):
    return f"((_ sign_extend 32) {low(x)})"


def eq(x, y):
    return op("=", x, y)


def no(x):
    return op("not", x)


def ite(test, yes, otherwise):
    return op("ite", test, yes, otherwise)


def lt(x, y):
    return op("bvslt", x, y)


def both(*args):
    return op("and", *args) if args else "true"


def either(*args):
    return op("or", *args) if args else "false"


def z3lib():
    lib = C.CDLL("libz3.so.4")
    ptr, string = C.c_void_p, C.c_char_p
    for name, result, params in [
            ("Z3_get_full_version", string, []), ("Z3_mk_config", ptr, []),
            ("Z3_mk_context", ptr, [ptr]), ("Z3_del_config", None, [ptr]),
            ("Z3_eval_smtlib2_string", string, [ptr, string]), ("Z3_del_context", None, [ptr])]:
        fn = getattr(lib, name)
        fn.argtypes = params
        fn.restype = result

    def solve(data):
        config = lib.Z3_mk_config()
        ctx = lib.Z3_mk_context(config)
        try:
            return lib.Z3_eval_smtlib2_string(ctx, data).decode().split()
        finally:
            lib.Z3_del_context(ctx)
            lib.Z3_del_config(config)
    return lib.Z3_get_full_version().decode(), solve


def oracle(tool):
    if not tool:
        return z3lib()

    def solve(data):
        proc = subprocess.run([tool, "-in", "-smt2"], input=data, capture_output=True,
                              timeout=60, check=True)
        check(not proc.stderr, "unexpected Z3 diagnostic")
        return proc.stdout.decode().split()
    return subprocess.check_output([tool, "--version"], text=True).strip(), solve


class Query:
    def __init__(self):
        self.names = set()
        self.premises = []
        self.goals = []
        self.witnesses = {}

    def var(self, name):
        self.names.add(name)
        return name

    def render(self):
        lines = ["(set-logic QF_BV)", "(set-option :timeout 30000)"]
        lines.extend(f"(declare-const {v} (_ BitVec 64))" for v in sorted(self.names))
        lines.extend(f"(assert {c})" for c in self.premises)
        lines.append("(check-sat)")
        for predicate in [no(both(*self.goals)), *self.witnesses.values()]:
            lines.extend(["(push 1)", "(assert " + predicate + ")", "(check-sat)", "(pop 1)"])
        return ("\n".join(lines)+"\n").encode()


def specification(q, role):
    """Independent return and call trace by source-level case for one iteration."""
    v = {k: sx(q.var("out_"+k)) for k in CALLS + ["kill", "supervise", "escalate"]}
    z, bad = bv(0), bv(-5)
    cases = []

    def case(label, trace, guard, result):
        cases.append((label, trace.split(), guard, result))

    def fail(x):
        return ite(lt(x, z), x, bad)

    def status(x):
        return ite(either(lt(x, bv(-4095)), lt(bv(320), x)), bad,
                   ite(lt(x, z), x, ite(eq(x, z), bv(256),
                       op("bvsub", x, ite(lt(bv(256), x), bv(128), bv(1))))))

    if role == "main":
        x = v["supervise"]
        q.premises.append(no(lt(bv(255), x)))
        case("failure", "supervise release", lt(x, z), bv(125))
        case("normal", "supervise release", no(lt(x, z)), x)
        return cases

    poll = status(v["poll"])
    live = eq(poll, bv(256))
    if role == "supervise":
        x, y, d, esc = (v[k] for k in ("setup", "spawn", "deadline", "escalate"))
        q.premises.append(either(lt(esc, z), eq(esc, bv(124))))
        case("usage", "setup", eq(x, bv(2)), bv(2))
        case("setup-failed", "setup", both(no(eq(x, z)), no(eq(x, bv(2)))), fail(x))
        case("spawn-failed", "setup spawn", both(eq(x, z), no(eq(y, z))), fail(y))
        go = both(eq(x, z), eq(y, z))
        case("collected", "setup spawn poll", both(go, no(live)), poll)
        go = both(go, live)
        pre = "setup spawn poll deadline"
        case("deadline", pre+" escalate", both(go, eq(d, bv(1))), esc)
    else:
        t, d, k = v["stop"], v["grace"], v["kill"]
        case("term-failed", "stop", no(eq(t, z)), fail(t))
        case("wait-failed", "stop poll", both(eq(t, z), lt(poll, z)), poll)
        case("graceful", "stop poll", both(eq(t, z), no(lt(poll, z)), no(live)), bv(124))
        go = both(eq(t, z), live)
        pre = "stop poll grace"
        killing = both(go, eq(d, bv(1)))
        case("kill-failed", pre+" kill", both(killing, no(eq(k, z))), fail(k))
        reap = status(v["reap"])
        done = both(killing, eq(k, z))
        case("reap-failed", pre+" kill reap", both(done, lt(reap, z)), reap)
        case("invalid-running", pre+" kill reap", both(done, eq(reap, bv(256))), bad)
        case("escalated", pre+" kill reap", both(done, no(lt(reap, z)), no(eq(reap, bv(256)))), bv(124))
    case("clock-failed", pre, both(go, no(eq(d, z)), no(eq(d, bv(1)))), fail(d))
    paused = both(go, eq(d, z))
    case("pause-failed", pre+" pause", both(paused, no(eq(v["pause"], z))), fail(v["pause"]))
    case("repeat", pre+" pause", both(paused, eq(v["pause"], z)), None)
    return cases


def controllers(image, role):
    """Lift all admitted machine instructions and compare every exit or retry."""
    q = Query()
    cases = specification(q, role)
    start, code, _ = image.function("monitor::"+role)
    over, _, _ = image.function("_overflow")
    calls = {image.function("monitor::sg_"+n+"::adapter")[0]: n for n in CALLS}
    for name in ("supervise", "escalate"):
        calls[image.function("monitor::"+name)[0]] = name
    # PUSH RBX, CMP RSP,R15, JL overflow. All other stack operations are
    # paired POP RBX, RET. No instruction touches the saved frame.
    check(code[:6] == bytes.fromhex("534c39fc0f8c") and
          start+10+unpack_from("<i", code, 6)[0] == over, "unsupported controller guard")
    stack, floor = q.var("sp"), q.var("floor")
    q.premises += [lt(bv(1024), stack), lt(stack, bv(1 << 47)),
                   no(lt(floor, bv(0))), lt(floor, op("bvsub", stack, bv(512)))]
    q.goals.append(no(lt(op("bvsub", stack, bv(8)), floor)))
    reached, covered, paths = set(range(10)), set(), []
    boundaries = {}
    todo = [(10, {}, {}, [], [])]
    loop = None
    visits = 0

    def record(events, path, value):
        condition = both(*path)
        paths.append(condition)
        agrees = []
        for label, trace, guard, expected in cases:
            if trace == events and (value is None) == (expected is None):
                agrees.append(guard if value is None else both(guard, eq(value, expected)))
                covered.add(label)
        q.goals.append(op("=>", condition, either(*agrees)))
        if value is not None:
            contract = no(lt(bv(255), value))
            if role == "escalate":
                contract = either(lt(value, bv(0)), eq(value, bv(124)))
            if role == "main":
                contract = both(contract, no(lt(value, bv(0))))
            q.goals.append(op("=>", condition, contract))

    while todo:
        pc, regs, flags, path, events = todo.pop()
        while True:
            visits += 1
            check(visits <= 5000 and 10 <= pc < len(code), "bad branch or control cycle")
            b = code[pc:]
            if b[:2] == b"\x5b\xc3":
                reached.update((pc, pc+1))
                boundaries[pc] = 2
                record(events, path, regs["a"])
                break
            branch = None
            n = 0
            if b[0] == 0xe8:
                n = 5
                name = calls[start+pc+n+unpack_from("<i", b, 1)[0]]
                if name == "poll":
                    if "poll" in events:
                        check(pc == loop, "wrong loop header")
                        record(events, path, None)
                        break
                    check(loop in (None, pc), "ambiguous loop header")
                    loop = pc
                if name == "stop":
                    name = "kill" if "stop" in events else "stop"
                    q.goals.append(op("=>", both(*path), eq(regs["di"], bv(int(name == "kill")))))
                elif name == "release":
                    q.goals.append(op("=>", both(*path), eq(regs["di"], sx("out_supervise"))))
                check(name not in events, "unexpected repeated action")
                events.append(name)
                # Every reached call site treats all volatile registers and
                # flags as clobbered. The next poll is independent of RBX.
                saved = {k: regs[k] for k in ("b",) if k in regs and name != "poll"}
                regs = dict(saved, a="out_"+name)
                flags = {}
            elif b[0] in (0x74, 0x75, 0x7d, 0x7f, 0xeb, 0xe9, 0x0f):
                near = b[0] in (0xe9, 0x0f)
                n = (6 if b[0] == 0x0f else 5) if near else 2
                cond = (b[1]-16 if b[0] == 0x0f else b[0])
                disp = int.from_bytes(b[2:n] if b[0] == 0x0f else b[1:n], "little", signed=True)
                branch = pc+n+disp
                if cond not in (0xeb, 0xe9):
                    test = flags[cond]
                    todo.append((branch, regs.copy(), flags.copy(), path+[test], events.copy()))
                    path.append(no(test))
                    branch = None
            elif b[:3].hex() in ("4c8bd0","488bfb","488bc3","488bc1","498bc2","498bca"):
                dst, src = {"4c8bd0":("t","a"),"488bfb":("di","b"),"488bc3":("a","b"),
                            "488bc1":("a","c"),"498bc2":("a","t"),"498bca":("c","t")}[b[:3].hex()]
                regs[dst] = regs[src]
                n = 3
            elif b[:3].hex() in ("4963da","4d63d2"):
                regs["b" if b[0] == 0x49 else "t"] = sx(regs["t"])
                n = 3
            elif b[:2] == b"\x33\xff":
                regs["di"] = bv(0)
                flags = {}
                n = 2
            elif b[0] in (0xb8, 0xb9, 0xbf):
                regs[{0xb8:"a", 0xb9:"c", 0xbf:"di"}[b[0]]] = bv(unpack_from("<I", b, 1)[0])
                n = 5
            elif b[:3].hex() in ("48c7c0","48c7c1","49c7c3"):
                regs[{0xc0:"a",0xc1:"c",0xc3:"u"}[b[2]]] = bv(unpack_from("<i", b, 3)[0])
                n = 7
            elif b[:3] == bytes.fromhex("498d4a"):
                regs["c"] = op("bvadd", regs["t"], bv(unpack_from("<b", b, 3)[0]))
                n = 4
            elif b[:4].hex() in ("480f4ccb","490f4cca","490f4ddb","4d0f4dd3"):
                dst, src = {0xcb:("c","b"),0xca:("c","t"),0xdb:("b","u"),0xd3:("t","u")}[b[3]]
                test = flags[0x7d]
                regs[dst] = ite(test if b[2] == 0x4d else no(test), regs[src], regs[dst])
                n = 4
            else:
                for prefix, reg, width in [("4585d2","t",0),("85db","b",0),("85c9","c",0),
                                            ("83fb","b",1),("4183fa","t",1),
                                            ("4181fa","t",4),("81f9","c",4)]:
                    if b.startswith(bytes.fromhex(prefix)):
                        n = len(prefix)//2+width
                        x, y = low(regs[reg]), bv(int.from_bytes(b[len(prefix)//2:n],"little",signed=True),32)
                        flags = {0x74:eq(x,y), 0x75:no(eq(x,y)), 0x7d:no(lt(x,y)), 0x7f:lt(y,x)}
                        break
            check(n and pc+n <= len(code), f"unsupported instruction in {role} at {pc:x}")
            boundaries[pc] = n
            reached.update(range(pc, pc+n))
            pc = pc+n if branch is None else branch
    check(len(reached) == len(code) == 10+sum(boundaries.values()), "unvisited or overlapping bytes")
    check(covered == {c[0] for c in cases}, "missing policy case")
    q.goals.append(either(*paths))
    for label, _, guard, _ in cases:
        q.witnesses[label] = guard
    return q


def adapter(image, name):
    """Match a fully specified adapter template and lift its stack arithmetic."""
    symbol = "sg_"+name
    veneer, _, _ = image.resolve(symbol)
    pc, data, _ = image.function("monitor::"+symbol+"::adapter")
    over, trap, _ = image.function("_overflow")
    check(trap == bytes.fromhex("cc0f0b"), "stack overflow trap changed")
    cursor = 0

    def take(hex_bytes):
        nonlocal cursor
        raw = bytes.fromhex(hex_bytes)
        check(data[cursor:cursor+len(raw)] == raw, "unsupported adapter operation")
        cursor += len(raw)

    def edge(target):
        nonlocal cursor
        dest = pc+cursor+4+unpack_from("<i", data, cursor)[0]
        check(dest == target, "wrong adapter edge")
        cursor += 4

    q = Query()
    sp, floor = q.var("sp"), q.var("floor")
    q.premises += [lt(bv(1024), sp), lt(sp, bv(1 << 47)), eq(op("bvand", sp, bv(7)), bv(0)),
                   no(lt(floor, bv(0))), lt(floor, op("bvsub", sp, bv(512)))]
    has_arg = name in ("stop", "release")
    take("4c8d54240849897ae0")        # R10 = SP+8. Spill RDI at R10-32.
    r10 = op("bvadd", sp, bv(8))
    spill = op("bvsub", r10, bv(32))
    if has_arg:
        take("49897ae0")              # Second store of same RDI.
    take("48896c24f8488d6c24f8")    # Preserve RBP at SP-8.
    bp = op("bvsub", sp, bv(8))
    take("48c7c070ffffff4803c44883e0f0493bc70f8c")
    aligned = op("bvand", op("bvsub", sp, bv(144)), bv(-16))
    edge(over)
    take("488be0")
    csp = op("bvsub", aligned, bv(8))
    q.goals += [no(lt(aligned, floor)), eq(op("bvand", aligned, bv(15)), bv(0)),
                lt(floor, csp), lt(aligned, spill), lt(spill, bp), lt(bp, sp),
                eq(op("bvand", spill, bv(7)), bv(0))]
    if has_arg:
        take("498b7ae04863ff")         # Reload the low signed word into RDI.
        displacement = unpack_from("<b", data, cursor-4)[0]
        q.goals.append(eq(op("bvadd", r10, bv(displacement)), spill))
    take("e8")
    edge(veneer)
    take("4c8d5510498942e0498b42e0") # Recover R10 = RBP+16, spill/reload RAX.
    q.goals.append(eq(op("bvadd", bp, bv(16)), r10))
    take("0fb6c0" if name == "release" else "4863c0")
    take("488d6508488b6d00c3")
    q.goals.append(eq(op("bvadd", bp, bv(8)), sp))
    check(cursor == len(data), "adapter trailing bytes")
    q.witnesses["word-aligned"] = eq(op("bvand", sp, bv(15)), bv(8))
    q.witnesses["double-word-aligned"] = eq(op("bvand", sp, bv(15)), bv(0))
    return q


def mutate(image, symbol, pattern, replacement):
    _, data, offset = image.function("monitor::"+symbol)
    old, new = bytes.fromhex(pattern), bytes.fromhex(replacement)
    check(len(old) == len(new) and data.count(old) == 1, "ambiguous fault fixture")
    at = offset+data.index(old)
    return type(image)(image.raw[:at]+new+image.raw[at+len(old):])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("monitor", type=Path)
    p.add_argument("--library", type=Path, default=HERE.parent.parent)
    p.add_argument("--z3", default=shutil.which("z3"), help="Defaults to z3 or the system libz3.so.4")
    p.add_argument("--emit", type=Path)
    args = p.parse_args()
    sys.dont_write_bytecode = True
    abi = args.library.resolve() / "verification" / "abi"
    sys.path.insert(0, str(abi))
    from image import Image
    files = [args.monitor, HERE / "linked.py", abi / "image.py"]
    original = [digest(file.read_bytes()) for file in files]
    image = Image(args.monitor.read_bytes())
    version, solve = oracle(args.z3)
    if args.emit:
        args.emit.mkdir(exist_ok=True, parents=True)
    results = {}
    faults = {}
    intervals = []

    def reserve(symbol):
        address, data, _ = image.function(symbol)
        high = address+len(data)
        check(all(high <= lo or end <= address for lo, end in intervals), "overlap")
        intervals.append((address, high))
        return len(data)

    def run(label, q, mutant=False):
        data = q.render()
        if args.emit:
            (args.emit/(label+".smt2")).write_bytes(data)
        answers = solve(data)
        check(answers == ["sat", "sat" if mutant else "unsat"]+["sat"]*len(q.witnesses),
              label+" unexpected solver answers "+str(answers))
        return {"checks":len(q.goals), "query_sha256":digest(data), "witnesses":list(q.witnesses)}

    for name in CONTROLLERS:
        results[name] = dict(run(name, controllers(image, name)), bytes=reserve("monitor::"+name))
    for name in CALLS:
        results[name] = dict(run(name, adapter(image, name)),
                             bytes=reserve("monitor::sg_"+name+"::adapter"),
                             veneer_bytes=reserve("sg_"+name))
    for label, role, old, new in [
            ("failure-exit", "main", "b87d000000", "b87c000000"),
            ("usage", "supervise", "b802000000", "b803000000"),
            ("signal-bias", "supervise", "498d4a80", "498d4a81"),
            ("deadline", "supervise", "83fb01", "83fb02"),
            ("force", "escalate", "bf01000000", "bf00000000"),
            ("grace", "escalate", "83fb01", "83fb02"),
            ("live-reap", "escalate", "48c7c0fbffffff", "48c7c0faffffff")]:
        faulty = mutate(image, role, old, new)
        result = run("fault-"+label, controllers(faulty, role), True)
        faults[label] = {"result":"counterexample","query_sha256":result["query_sha256"]}
    for label, name, old, new, expected in [
            ("unaligned","pause","4883e0f0","4883e0f8","unsupported adapter operation"),
            ("altered-argument","stop","498b7ae0","498b7ae8","unsupported adapter operation"),
            ("wrong-result","release","0fb6c0","4863c0","unsupported adapter operation"),
            ("redirect","stop","e823030000","e824030000","wrong adapter edge")]:
        faulty = mutate(image, "sg_"+name+"::adapter", old, new)
        try:
            adapter(faulty, name)
        except ValueError as err:
            check(str(err) == expected, "unrelated rejection")
            faults[label] = {"result":"rejected", "reason":str(err)}
        else:
            raise ValueError("undetected fault "+label)
    check([digest(file.read_bytes()) for file in files] == original, "input changed")
    print(json.dumps({"monitor_sha256":original[0], "checker_sha256":original[1],
                      "image_reader_sha256":original[2], "proofs":results, "controls":faults,
                      "z3":version, "selected_bytes":sum(hi-lo for lo,hi in intervals),
                      "whole_executable_proved":False}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
