#!/usr/bin/env python3
# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""What fill.py reads and writes. With a proof kit, check the guessed interval and a stalled loop too."""
import contextlib
import importlib.util
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("fill", HERE / "fill.py" if (HERE / "fill.py").is_file() else HERE.parent / "fill.py")
fill = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fill)

LARGEST = """ghost { from native.List use get_elem? };

pub fn largest(numbers: &[i32]) -> Option<i32>
    ensures no_larger { (most n : ℤ) (i : ℕ) → result ≡ Some most → get_elem? numbers.now i ≡ Some n → n ≤ℤ most }
{
    let mut most = numbers[0];
    for &n in numbers {
        if n > most {
            most = n; // not `}` here
        }
    }
    Some(most)
}
"""

COUNT = """pub fn count_words(text: &str) -> usize
    ensures { result ≡ specs.word_count text.now }
{
    let mut count = 0;
    let mut in_word = false;
    for byte in text.bytes() {
        if !in_word { count += 1; }
        in_word = byte != b' ';
    }
    count
}
"""

SPECS = """abbrev pub words_starting : (in_word : Bool) (text : List ℕ) → ℕ
words_starting _ [] = 0
words_starting in_word (byte ∷ rest) = words_starting true rest

abbrev pub word_count : (text : List ℕ) → ℕ
word_count text = words_starting false text
"""


def one(source):
    f = next(fill.functions(source))
    return f, next(fill.loops(f))


class Fill(unittest.TestCase):
    def test_a_bracket_in_a_literal_opens_nothing(self):
        for literal in ("b'['", "'{'", "')'", "'\\''", "'\\u{7b}'", '"("', '"\\"{"', 'r#"}"{"#', "b'\\\\'", '"// {"', '"/* ("',
                        '"fn x( {"', '"for y in z {"'):
            body = COUNT.replace("b' '", literal) + "\npub fn after<'a>(x: &'a str, y: &'a str) -> u8 { 'top: loop { break 'top; } 0 }\n"
            found = list(fill.functions(body))
            self.assertEqual([f.name for f in found], ["count_words", "after"], literal)
            self.assertEqual([loop.name for loop in fill.loops(found[0])], ["byte"], literal)
            self.assertEqual(fill.tail(found[0].body), "count", literal)

    def test_a_literal_stays_as_it_is_written(self):
        said = "fn f<'a>(x: &'a u8) { g('x', ':', \"a, (b) // c\", b'\\n') }"
        self.assertEqual(fill.strip_comments(said + " // end '"), said + " ")
        # A clause is pasted into proofs/: a blanked literal would make it say something else.
        f = next(fill.functions("fn f(x: u8) -> u8 ensures { result ≡ specs.g ':' \"a,b\" x } { x }"))
        self.assertEqual(f.clauses, ["result ≡ specs.g ':' \"a,b\" x"])

    def test_block_comments_nest(self):
        said = 'fn f() /* a /* b */ 6" { */ { g("x") }'
        self.assertEqual(fill.strip_comments(said), 'fn f()  { g("x") }')
        self.assertEqual([f.body.strip() for f in fill.functions(said)], ['g("x")'])

    def test_the_root_of_a_crate_may_be_a_rs_file(self):
        for root in ("lib.rs", "main.rs", None):
            with tempfile.TemporaryDirectory() as folder:
                package = Path(folder)
                (package / "src").mkdir()
                (package / "proofs").mkdir()
                (package / "Rattle.json").write_text('{"name": "p"}', encoding="utf-8")
                (package / "proofs/Lib.antt").write_text(fill.DEFAULT + "\n", encoding="utf-8")
                if root:
                    (package / "src" / root).write_text("fn f() {}\n", encoding="utf-8")
                # The search reads the root before it runs a prover, and there is none to run here.
                said = fill.fill(package, "no-such-cargo-rattle")
                self.assertEqual(said[0], None)
                self.assertIn("a trial run stopped" if root else "there is no src/", said[1], root)

    def test_the_contract_is_said_of_what_the_loop_has_passed(self):
        f, loop = one(LARGEST)
        self.assertEqual((loop.name, loop.kind, loop.list), ("n", "for", "now.args.numbers.now"))
        said = fill.candidates(f, loop, {})
        self.assertIn("(n : ℤ) (i : ℕ) → i < (length now.args.numbers.now - length now.n-iterator) → "
                      "get_elem? now.args.numbers.now i ≡ Some n → n ≤ℤ now.most", said)

    def test_a_premise_that_the_value_decides_is_gone(self):
        self.assertEqual(fill.decided("(i : ℕ) (most : ℤ) → (Some now.m) ≡ Some most → P most i"), "(i : ℕ) → P now.m i")
        self.assertEqual(fill.decided("(most : ℤ) → (Some now.m) ≡ Some most → P most"), "P now.m")
        self.assertIsNone(fill.decided("false ≡ true → P"))

    def test_many_colons_in_binders_take_no_time(self):
        clause = "(i : ℕ) " + "(::)" * 60 + " get_elem? v i ≡ None"
        start = time.monotonic()
        self.assertIsNone(fill.restricted(clause, "now.k"))
        self.assertLess(time.monotonic() - start, 5)

    def test_the_index_may_be_bound_before_another_name(self):
        said = fill.restricted("(i : ℕ) (x : ℤ) → get_elem? v i ≡ Some x → P x", "now.k")
        self.assertEqual(said, "(i : ℕ) (x : ℤ) → i < now.k → get_elem? v i ≡ Some x → P x")

    def test_what_is_left_of_a_spec_takes_the_variables_of_the_loop(self):
        f, loop = one(COUNT)
        said = fill.candidates(f, loop, fill.spec_bodies(SPECS))
        self.assertIn("now.count + specs.words_starting now.in_word now.byte-iterator ≡ specs.word_count now.args.text.now", said)
        self.assertFalse([c for c in said if "now.in_word +" in c], "a Bool isn't added up")

    def test_the_record_says_what_is_left_of_the_list(self):
        f, loop = one(LARGEST)
        text = fill.record("largest", "", ["from native.List use get_elem?"], {"largest": [(loop, fill.base(loop))]})
        self.assertIn("loop-n = λ now. (drop (length now.args.numbers.now - length now.n-iterator) now.args.numbers.now ≡ "
                      "now.n-iterator) × (length now.n-iterator ≤ length now.args.numbers.now);", text)
        self.assertEqual(text.count("get_elem?"), 1, "what the .rt file brings isn't imported again")

    def test_a_while_over_a_list_gets_its_bound_and_measure(self):
        f, loop = one("pub fn f(xs: &[u32]) { let mut i = 0; while i < xs.len() { i += 1; } }")
        self.assertEqual(fill.base(loop), ["now.i ≤ length now.args.xs.now"])
        self.assertEqual(loop.measure, "(length now.args.xs - now.i)")

    def test_a_local_limit_can_be_fixed_or_move(self):
        for decl, body in [("let cap", "i += 1;"), ("let mut cap", "cap -= 1;")]:
            with self.subTest(decl=decl):
                _, loop = one("fn f(limit: usize) { let mut i = 0; " + decl + ": usize = limit; "
                              "'walk: while i < cap && i != 4 { " + body + " } }")
                self.assertEqual(loop.name, "walk")
                self.assertEqual(loop.measure, "(now.cap - now.i)")
                self.assertEqual(fill.base(loop), ["now.i ≤ now.cap"] +
                                 (["now.cap ≤ now.cap-initial"] if "mut" in decl else []))

    def test_counting_down_to_a_bound_or_zero(self):
        for guard, distance in [("n > 0", "now.n"), ("n != 0", "now.n"),
                                ("n > floor", "(now.n - now.args.floor)"), ("n != 7", None)]:
            with self.subTest(guard=guard):
                _, loop = one(f"fn f(mut n: u32, floor: u32) {{ while {guard} {{ n -= 1; }} }}")
                self.assertEqual(loop.measure, distance)

    def test_each_partition_stops_at_its_own_end(self):
        f, loop = one("""pub fn cut(xs: &[u8], k: u8) -> usize
            ensures before { (j : ℕ) → j < result → left xs.now j k }
            ensures after { (t : ℕ) → result ≤ t → right xs.now t k }
            ensures untouched { (j : ℕ) → j < k → property result j }
        {
            let mut low = 0;
            let mut high = xs.len();
            while low < high { if xs[low] < k { low += 1; } else { high -= 1; } }
            low
        }""")
        self.assertEqual(fill.partitions(f, loop, {("cut", "in_bounds-xs")}), [
            "now.high ≤ length now.args.xs.now",
            "(j : ℕ) → j < now.low → left now.args.xs.now j now.args.k",
            "(t : ℕ) → now.high ≤ t → right now.args.xs.now t now.args.k",
        ])

    def test_a_range_over_a_list_is_a_walk_over_it(self):
        f, loop = one("pub fn f(xs: &[u32]) { for i in 0..xs.len() { } }")
        self.assertEqual(loop.left, "(drop now.i now.args.xs.now)")

    def test_proofs_that_somebody_wrote_are_left_alone(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "proofs").mkdir()
            (Path(d) / "proofs/Lib.antt").write_text(fill.DEFAULT + "\nmine = refl\n", encoding="utf-8")
            files, why = fill.fill(d, "no-such-cargo-rattle")
            self.assertIsNone(files)
            self.assertIn("nothing of yours is changed", why)


# A stand-in for `prove`: what it says depends only on the trial's files, as FAKE_* tell it.
FAKE = """import json, os, sys, time
from pathlib import Path
record = Path("proofs/Invariants.antt")
text = record.read_text(encoding="utf-8") if record.is_file() else ""
mode = os.environ.get("FAKE_MODE", "")
def goal(name):
    print(json.dumps({"reason": "goal", "declaration": "f", "name": name}))
if os.environ.get("FAKE_EDIT"):
    Path(os.environ["FAKE_EDIT"]).write_text("mine\\n", encoding="utf-8")
if mode == "hang" and text:
    time.sleep(30)
with open(os.environ["FAKE_LOG"], "a", encoding="utf-8") as log:
    log.write(json.dumps({"argv": sys.argv[1:], "cache": os.environ.get("CARGO_RATTLE_PROVE_CACHE")}) + "\\n")
good = "now.args.xs.now ≡" in text or "≤ length" in text
proved = bool(text) and good and mode in ("", "exit")
if not proved:
    goal("loop-x-init" if mode == "init" and text else "returns")
    if mode == "error" and text:
        print(json.dumps({"reason": "error", "severity": "error"}))
print(json.dumps({"reason": "prove-finished", "verdict": "proved" if proved else "refused"}))
sys.exit(1 if mode == "exit" or not proved else 0)
"""

LOOPING = """pub fn f(xs: &[u32]) -> u32
    ensures { result ≡ specs.total xs.now }
{
    let mut sum = 0;
    for x in xs { sum += x; }
    sum
}
"""


class Search(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        d = Path(folder.name)
        self.p, self.fake, self.log = d / "p", d / "fake.py", d / "log"
        (self.p / "src").mkdir(parents=True)
        (self.p / "proofs").mkdir()
        (self.p / "src/lib.rt").write_text(LOOPING, encoding="utf-8")
        (self.p / "Rattle.json").write_text('{"name": "f"}', encoding="utf-8")
        (self.p / "proofs/Lib.antt").write_text(fill.TEMPLATE + "\n" + fill.DEFAULT + "\n", encoding="utf-8")
        self.fake.write_text(FAKE, encoding="utf-8")
        self.tree = self.bytes()
        for name in ("FAKE_MODE", "FAKE_EDIT"):
            os.environ.pop(name, None)
            self.addCleanup(os.environ.pop, name, None)
        os.environ["FAKE_LOG"] = str(self.log)

    def bytes(self):
        return {str(f.relative_to(self.p)): f.read_bytes() for f in self.p.rglob("*") if f.is_file()}

    def run_fill(self, mode="", **kw):
        os.environ["FAKE_MODE"] = mode
        return fill.fill(self.p, self.fake, **kw)

    def test_a_guess_that_the_prover_takes_is_returned_and_nothing_is_written(self):
        files, runs = self.run_fill(options=["--step-limit", "7"])
        self.assertEqual(sorted(files), ["Invariants.antt", "Lib.antt"])
        self.assertGreater(runs, 1)
        self.assertEqual(self.bytes(), self.tree)
        said = self.log.read_text(encoding="utf-8").splitlines()
        self.assertTrue(all('"--step-limit", "7"' in line and '"cache": "0"' in line for line in said))

    def test_what_the_prover_does_not_take_is_not_returned(self):
        for mode in ("refused", "exit", "init", "error"):
            with self.subTest(mode):
                self.assertIsNone(self.run_fill(mode)[0])
                self.assertEqual(self.bytes(), self.tree)

    def test_a_clause_whose_run_broke_or_whose_loop_goal_is_open_is_dropped(self):
        for mode in ("init", "error"):
            said = []
            self.run_fill(mode, log=said.append)
            tried = [line for line in said if line.startswith(("keep ", "drop "))]
            self.assertTrue(tried)
            self.assertTrue(all(line.startswith("drop ") for line in tried), tried)

    def test_somebody_s_files_are_left_alone(self):
        lib = self.p / "proofs/Lib.antt"
        for extra in ("-- why: mine\n", "{- mine -}\n"):
            lib.write_text(extra + fill.DEFAULT + "\n", encoding="utf-8")
            self.assertIn("nothing of yours", self.run_fill()[1])
        lib.write_text(fill.DEFAULT + "\n", encoding="utf-8")
        (self.p / "proofs/Mine.antt").write_text("", encoding="utf-8")
        self.assertIn("nothing of yours", self.run_fill()[1])

    def test_a_file_that_changes_while_it_runs_is_not_written_over(self):
        os.environ["FAKE_EDIT"] = str(self.p / "proofs/Lib.antt")
        files, why = self.run_fill()
        self.assertIsNone(files)
        self.assertIn("changed while", why)

    def test_the_search_ends_in_time(self):
        start = time.monotonic()
        files, why = self.run_fill("hang", seconds=4)
        self.assertLess(time.monotonic() - start, 20)
        self.assertIsNone(files)
        self.assertIn("within 4 seconds", why)

    def test_a_package_with_a_link_is_not_copied(self):
        try:
            os.symlink(self.p, self.p / "src/round", target_is_directory=True)
        except OSError:
            self.skipTest("no right to make a link")
        self.assertIn("is a link", self.run_fill()[1])


def load_cargo_rattle():
    from importlib.machinery import SourceFileLoader
    path = HERE / "cargo-rattle" if (HERE / "cargo-rattle").is_file() else HERE.parent / "cargo-rattle"
    loader = SourceFileLoader("cargo_rattle", str(path))
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader("cargo_rattle", loader))
    loader.exec_module(module)
    return module


@unittest.skipUnless((Path(os.environ.get("RATTLE_COMPILER", ".")) / "prove/KIT.json").is_file(),
                     "needs a compiler package with proofs")
class CheckedInterval(unittest.TestCase):
    def test_an_interval_is_checked_and_must_shrink(self):
        source = """ghost { from native.List use get_elem? as at_index };

#[total]
pub fn before(xs: &[u8], stop: u8) -> usize
    ensures seen { (j : ℕ) → j < result → (v : ℕ) → at_index xs.now j ≡ Some v → v < stop }
{
    let mut pos = 0;
    while pos < xs.len() && xs[pos] < stop { pos += 1; }
    pos
}

#[total]
pub fn trim(xs: &[u8]) -> usize
    ensures range { result ≤ length xs.now }
{
    let mut start = 0;
    let mut end = xs.len();
    while start < end {
        if xs[start] == 0 { start += 1; } else { end -= 1; }
    }
    start
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "src").mkdir()
            (root / "proofs").mkdir()
            (root / "Rattle.json").write_text('{"name":"trim","version":"0.1.0",'
                                              '"crates":{"trim":{"path":".","deps":["std"]}}}', encoding="utf-8")
            (root / "proofs/Lib.antt").write_text(fill.DEFAULT + "\n", encoding="utf-8")
            program = root / "src/lib.rt"
            program.write_text(source, encoding="utf-8")
            cmd = [sys.executable, "-B", load_cargo_rattle().__file__, "prove", "--offline", "--no-cache", "-j", "2"]

            def prove(*flags):
                return subprocess.run([*cmd, *flags], cwd=root, capture_output=True, text=True, timeout=600)

            guessed = prove("--fill")
            self.assertEqual(guessed.returncode, 0, guessed.stderr)
            self.assertEqual(program.read_text(encoding="utf-8"), source)
            self.assertTrue((root / "proofs/Invariants.antt").is_file())
            program.write_text(source.replace("start += 1", "start += 0"), encoding="utf-8")
            stalled = prove("--message-format", "json")
            self.assertEqual(stalled.returncode, 101, stalled.stderr)
            rows = [json.loads(line) for line in stalled.stdout.splitlines()]
            self.assertEqual(rows[-1]["verdict"], "refused")
            self.assertIn("loop-start-smaller", [r["name"] for r in rows if r["reason"] == "goal"])


class Writing(unittest.TestCase):
    """What cargo-rattle does with the files that a search found."""

    def setUp(self):
        self.cr = load_cargo_rattle()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.proofs = Path(folder.name) / "proofs"
        self.proofs.mkdir()
        (self.proofs / "Lib.antt").write_bytes(b"old\r\n")

    def write(self, prove):
        self.cr.cmd_prove = prove
        self.cr._prove_filled(None, self.proofs, {"Invariants.antt": "i\n", "Lib.antt": "new\n"},
                              {"Invariants.antt": None, "Lib.antt": b"old\r\n"})

    def now(self):
        return {p.name: p.read_bytes() for p in self.proofs.iterdir()}

    def test_a_proof_that_holds_keeps_them(self):
        self.write(lambda args: None)
        self.assertEqual(self.now(), {"Invariants.antt": b"i\n", "Lib.antt": b"new\n"})

    def test_a_refusal_or_an_interrupt_puts_every_byte_back(self):
        for stop in (SystemExit(101), KeyboardInterrupt()):
            def prove(args, stop=stop):
                raise stop
            with self.assertRaises(type(stop)):
                self.write(prove)
            self.assertEqual(self.now(), {"Lib.antt": b"old\r\n"})

    def test_an_edit_during_the_last_run_stays(self):
        def prove(args):
            (self.proofs / "Lib.antt").write_bytes(b"mine\n")
            raise SystemExit(101)
        with self.assertRaises(SystemExit):
            self.write(prove)
        self.assertEqual(self.now(), {"Lib.antt": b"mine\n"})


# A `prove --fill` of its own process, to be stopped: in the search, or in the proof that follows it.
HELPER = """import importlib.util, os, sys, time, types
from importlib.machinery import SourceFileLoader
from pathlib import Path
original, where, stage, folder = sys.argv[1], Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
loader = SourceFileLoader("cargo_rattle", original)
cr = importlib.util.module_from_spec(importlib.util.spec_from_loader("cargo_rattle", loader))
loader.exec_module(cr)
if stage == "search":
    cr.__file__ = str(where / "cargo-rattle")
    job = types.SimpleNamespace(project=types.SimpleNamespace(folder=folder), threads=2,
                                compiler=types.SimpleNamespace(exe=folder / "rattle"))
    cr._prove_fill(types.SimpleNamespace(), job)
else:
    def prove(args):
        (where / "ready").write_text("", encoding="utf-8")
        time.sleep(60)
    cr.cmd_prove = prove
    cr._prove_filled(None, folder / "proofs", {"Invariants.antt": "i\\n", "Lib.antt": "new\\n"},
                     {"Invariants.antt": None, "Lib.antt": b"old\\r\\n"})
"""

# The `prove` of a trial that does not end: it says who it is.
SLOW = """import os, time
with open(os.environ["FAKE_LOG"], "a", encoding="utf-8") as log:
    log.write("%d\\n" % os.getpid())
time.sleep(60)
"""


@unittest.skipUnless(sys.platform.startswith("linux"), "`prove` is for Linux only")
class Stopped(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.where = Path(folder.name)
        self.p = self.where / "p"
        for part in ("src", "proofs"):
            (self.p / part).mkdir(parents=True)
        self.lib = self.p / "proofs/Lib.antt"
        self.cr_path = HERE / "cargo-rattle" if (HERE / "cargo-rattle").is_file() else HERE.parent / "cargo-rattle"
        (self.where / "helper.py").write_text(HELPER, encoding="utf-8")

    def start(self, stage):
        env = dict(os.environ, FAKE_LOG=str(self.where / "log"), TMPDIR=str(self.where))
        run = subprocess.Popen([sys.executable, "-B", str(self.where / "helper.py"), str(self.cr_path), str(self.where),
                                stage, str(self.p)], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.addCleanup(run.wait)
        self.addCleanup(run.kill)
        return run

    def wait_for(self, is_so):
        end = time.monotonic() + 30
        while not is_so():
            self.assertLess(time.monotonic(), end, "it did not come to pass")
            time.sleep(0.05)

    def wait_for_trial(self, run, log):
        """Until a trial of RUN has said who it is in LOG. How long the start takes is the machine's: this compiles
        cargo-rattle and copies the package, which on a busy machine took over 30 seconds. So it has no time limit
        of its own; a search that ends, or ten minutes without a trial, fail."""
        end = time.monotonic() + 600
        while not (log.is_file() and log.read_text().endswith("\n")):
            self.assertIsNone(run.poll(), "the search ended before it started a trial")
            self.assertLess(time.monotonic(), end, "no trial after ten minutes")
            time.sleep(0.05)

    def proofs(self):
        return {p.name: p.read_bytes() for p in (self.p / "proofs").iterdir()}

    def stop_the_final_run(self, how):
        self.lib.write_bytes(b"old\r\n")
        run = self.start("final")
        self.wait_for((self.where / "ready").is_file)
        run.send_signal(how)
        run.wait(30)
        return run

    def test_a_signal_in_the_proof_after_the_search_puts_every_byte_back(self):
        for how in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
            with self.subTest(how.name):
                (self.where / "ready").unlink(missing_ok=True)
                self.stop_the_final_run(how)
                self.assertEqual(self.proofs(), {"Lib.antt": b"old\r\n"})
                self.assertFalse((self.p / "target/fill-pending").exists())

    def test_a_stopped_search_leaves_no_trial_running(self):
        (self.p / "src/lib.rt").write_text(LOOPING, encoding="utf-8")
        (self.p / "Rattle.json").write_text('{"name": "f"}', encoding="utf-8")
        self.lib.write_text(fill.DEFAULT + "\n", encoding="utf-8")
        shutil.copy(HERE / "fill.py" if (HERE / "fill.py").is_file() else HERE.parent / "fill.py", self.where)
        (self.where / "cargo-rattle").write_text(SLOW, encoding="utf-8")
        log = self.where / "log"

        def running(pid):
            try:
                return "State:\tZ" not in Path("/proc/%d/status" % pid).read_text()
            except OSError:
                return False

        for how in (signal.SIGTERM, signal.SIGKILL):
            with self.subTest(how.name):
                log.unlink(missing_ok=True)
                run = self.start("search")
                try:
                    self.wait_for_trial(run, log)
                    trials = [int(line) for line in log.read_text().split()]
                    run.send_signal(how)
                    run.wait(30)
                    try:
                        self.wait_for(lambda: not any(map(running, trials)))
                    finally:
                        for pid in filter(running, trials):
                            os.kill(pid, signal.SIGKILL)
                finally:
                    # A round that failed leaves no search behind, whose trial would write into the next one's log.
                    run.kill()
                    run.wait()

    def note(self):
        """What the next `prove` says, up to where it would start to prove."""
        cr = load_cargo_rattle()

        class Job:
            project = types.SimpleNamespace(folder=self.p)
            lock = outer_lock = None

            def __init__(self, args):
                pass

            def run(self):
                raise KeyboardInterrupt

        cr.Prove = Job
        said = io.StringIO()
        with contextlib.redirect_stderr(said), self.assertRaises(SystemExit):
            cr.cmd_prove(types.SimpleNamespace())
        return said.getvalue()

    def test_the_next_run_names_what_a_killed_one_left(self):
        self.stop_the_final_run(signal.SIGKILL)
        self.assertEqual(sorted(self.proofs()), ["Invariants.antt", "Lib.antt"])
        said = self.note()
        self.assertIn("proofs/Invariants.antt and proofs/Lib.antt: unproved guesses", said)
        self.assertEqual(sorted(self.proofs()), ["Invariants.antt", "Lib.antt"], "it is only told of")
        self.assertNotIn("unproved guesses", self.note(), "once is enough")

    def test_what_the_user_has_changed_is_not_called_a_guess(self):
        self.stop_the_final_run(signal.SIGKILL)
        self.lib.write_bytes(b"mine\n")
        (self.p / "proofs/Invariants.antt").write_bytes(b"mine too\n")
        self.assertNotIn("unproved guesses", self.note())


if __name__ == "__main__":
    unittest.main()
