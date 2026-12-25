# SPDX-License-Identifier: Apache-2.0
"""Source-derived synthetic fixtures, not native compiler captures."""
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest
from open_goals import parse, matching

# Exact source-derived strings from render.rt, sources.rt, terms/text.rt and
# the expected substrings in rattle/tests/prover/refusals.sh.
UNANSWERED = """error: `f` has goals that proofs/ doesn't answer
 --> main.rt:1:1
  |
1 | fn f(a: u8) -> u8 ensures { a < result } {
  | ^
    given a : ℕ
    goal returns-then-a-eq0, line 1 : ⟦a < result⟧
      -- witness
    no longer known: if-a-eq0
    goal returns, line 2 : ⟦a < result⟧ where a = args.a, result = args.a + 1

found 1 error"""
TACTIC = """error: `ring-push` has goals that its tactic doesn't prove
  --> C:\\work dir\\main.rt:40:5
   |
40 |     pub fn push() { /* goal not-a-real-goal : x */ }
   |     ^^^
    goal returns-then-len-eq8-clause-full, line 43 : (self.new ≡ self.old)
    goal prove-2, line 44 : ⊤

found 1 error"""
NO_SOURCE = """error: `derived-Δ` has goals that its tactic doesn't prove
goal prove : ⊥

found 1 error"""

def naive_indented_only(log):
    """Illustrative pre-fix parser: stop at first unindented nonempty line."""
    items = []
    active = False
    for line in log.splitlines():
        if line.startswith("error: ") and "has goals that its tactic doesn't prove" in line:
            active = True
        elif active and line and not line[0].isspace():
            active = False
        elif active and line.lstrip().startswith("goal "):
            items.append(line.strip())
    return items

class Tests(unittest.TestCase):
    def test_unanswered(self):
        r=parse(UNANSWERED)
        self.assertEqual(r["status"],"complete_open_goals")
        self.assertEqual([g["name"] for g in r["diagnostics"][0]["goals"]],["returns-then-a-eq0","returns"])
        self.assertEqual(r["diagnostics"][0]["goals"][1]["claim"],"⟦a < result⟧ where a = args.a, result = args.a + 1")
        self.assertEqual(r["diagnostics"][0]["kind"],"unanswered")
    def test_tactic_hard_source_excerpt(self):
        r=parse(TACTIC)
        self.assertEqual(r["status"],"complete_open_goals")
        self.assertEqual(r["goal_count"],2)
        self.assertEqual(r["diagnostics"][0]["location"],{"path":"C:\\work dir\\main.rt","line":40,"column":5})
        self.assertEqual(r["diagnostics"][0]["goals"][0]["line"],43)
        self.assertEqual(r["diagnostics"][0]["kind"],"tactic_failed")
    def test_missing_source(self):
        r=parse(NO_SOURCE)
        self.assertEqual(r["status"],"complete_open_goals")
        self.assertEqual(r["diagnostics"][0]["function"],"derived-Δ")
        self.assertIsNone(r["diagnostics"][0]["location"])
        self.assertIsNone(r["diagnostics"][0]["goals"][0]["line"])
    def test_multi_error_headers(self):
        r=parse(UNANSWERED.replace("found 1 error","")+TACTIC.replace("found 1 error","found 2 errors"))
        self.assertEqual(r["goal_count"],4); self.assertEqual(r["status"],"complete_open_goals")
    def test_crlf(self):
        self.assertEqual(parse(TACTIC.replace("\n","\r\n")),parse(TACTIC))
    def test_report_without_trailing_newline(self):
        self.assertEqual(parse(UNANSWERED),parse(UNANSWERED+"\n"))
    def test_baseline_regression(self):
        self.assertEqual(len(naive_indented_only(TACTIC)),0)
        self.assertEqual(parse(TACTIC)["goal_count"],2)
        self.assertEqual(len(naive_indented_only(UNANSWERED)),0)
    def test_truncated(self):
        self.assertEqual(parse(TACTIC.split("found")[0])["status"],"incomplete")
    def test_missing_goal(self):
        r=parse("error: `f` has goals that proofs/ doesn't answer\nfound 1 error")
        self.assertEqual(r["status"],"incomplete")
    def test_unknown_goal_syntax(self):
        r=parse(TACTIC.replace("goal prove-2, line 44 :","goal prove-2 at 44:"))
        self.assertEqual(r["status"],"incomplete")
    def test_unexpected_unindented(self):
        r=parse(TACTIC.replace("    goal prove-2","goal prove-2"))
        self.assertEqual(r["status"],"incomplete")
    def test_unrecognized_indent(self):
        r=parse(TACTIC.replace("    goal prove-2","  goal prove-2"))
        self.assertEqual(r["status"],"incomplete")
    def test_unrelated_error(self):
        r=parse(TACTIC.replace("found 1 error","error: parse failed\nfound 2 errors"))
        self.assertEqual(r["status"],"mixed_errors")
        self.assertEqual(r["unrelated_errors"][0]["message"],"parse failed")
    def test_incorrect_error_count(self):
        self.assertEqual(parse(TACTIC.replace("found 1 error","found 2 errors"))["status"],"incomplete")
    def test_duplicate_footer(self):
        self.assertEqual(parse(TACTIC+"\nfound 1 error")["status"],"incomplete")
    def test_after_footer(self):
        self.assertEqual(parse(TACTIC+"\nerror: another failure")["status"],"incomplete")
    def test_orphan(self):
        self.assertEqual(parse("goal returns : ⊥\nfound 0 errors")["status"],"incomplete")
    def test_empty_does_not_imply_proved(self):
        self.assertEqual(parse("")["status"],"incomplete")
        self.assertEqual(parse("found 0 errors")["status"],"no_open_goal_records")
    def test_exact_identity(self):
        r=parse(TACTIC)
        self.assertFalse(matching(r,[["ring-push","clause-full"],["ring-push","prove-2"]]))
        self.assertFalse(matching(r,[["ring-push","returns-then-len-eq8-clause-full"]]))
        self.assertTrue(matching(r,[["ring-push","prove-2"],["ring-push","returns-then-len-eq8-clause-full"]]))
    def test_expect_rejects_unrelated(self):
        r=parse(TACTIC.replace("found 1 error","error: parse failed\nfound 2 errors"))
        self.assertFalse(matching(r,[["ring-push","returns-then-len-eq8-clause-full"],["ring-push","prove-2"]]))
    def test_cli_stdin_file_and_expect(self):
        script=pathlib.Path(__file__).with_name("open_goals.py")
        def cli(text,*args):
            return subprocess.run([sys.executable,str(script),*args],input=text.encode(),capture_output=True)
        result=cli(TACTIC,"--expect","ring-push","prove-2","--expect","ring-push","returns-then-len-eq8-clause-full")
        self.assertEqual(result.returncode,0);self.assertTrue(json.loads(result.stdout)["expected_exact_match"])
        self.assertEqual(cli(TACTIC,"--expect","ring-push","clause-full").returncode,2)
        self.assertEqual(cli("found 0 errors").returncode,2)
        with tempfile.TemporaryDirectory() as d:
            p=pathlib.Path(d)/"stderr.txt";p.write_text(NO_SOURCE,encoding="utf8")
            result=cli("",str(p))
            self.assertEqual(result.returncode,0);self.assertEqual(json.loads(result.stdout)["goal_count"],1)
    def test_cli_invalid_utf8(self):
        script=pathlib.Path(__file__).with_name("open_goals.py")
        p=subprocess.run([sys.executable,str(script)],input=b"\xff",capture_output=True)
        self.assertEqual(p.returncode,2);self.assertEqual(json.loads(p.stdout)["status"],"unreadable")

if __name__=="__main__":
    unittest.main(verbosity=2)
