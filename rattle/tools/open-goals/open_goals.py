#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Convert Rattle's pinned text open-goal diagnostics to JSON, not a proof verdict."""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys

MAX_BYTES = 16 * 1024 * 1024
HEADER = re.compile(r"^error: `([^`\r\n]+)` has goals that (proofs/ doesn't answer|its tactic doesn't prove)$")
LOCATION = re.compile(r"^\s*--> (.+):([0-9]+):([0-9]+)$")
GOAL = re.compile(r"^(?: {4})?goal (\S+?)(?:, line ([0-9]+))? : (.+)$")
GOAL_LIKE = re.compile(r"^\s*goal\b")
COUNT = re.compile(r"^found ([0-9]+) errors?$")

def parse(text: str) -> dict:
    """Parse only complete, recognizable compiler reports. Keep unrelated errors visible."""
    diagnostics, warnings, others, reported = [], [], [], []
    current = None
    footer_at = None

    def finish():
        nonlocal current
        if current is not None:
            if not current["goals"]:
                warnings.append({"line": current["log_line"], "reason": "no_recognized_goal_in_header"})
            diagnostics.append(current)
            current = None

    # splitlines() handles both LF and CRLF; never parse source excerpts as goals.
    for i, line in enumerate(text.splitlines(), 1):
        header = HEADER.fullmatch(line)
        if header:
            finish()
            if footer_at is not None:
                warnings.append({"line": i, "reason": "diagnostic_after_footer"})
            function, reason = header.groups()
            current = {"function": function, "kind": "unanswered" if reason.startswith("proofs/") else "tactic_failed",
                       "log_line": i, "location": None, "goals": []}
            continue
        if line.startswith("error: "):
            finish()
            others.append({"log_line": i, "message": line[7:]})
            if footer_at is not None:
                warnings.append({"line": i, "reason": "diagnostic_after_footer"})
            continue
        count = COUNT.fullmatch(line)
        if count:
            finish()
            reported.append(int(count.group(1)))
            footer_at = i
            continue
        if current is None:
            if GOAL_LIKE.match(line):
                warnings.append({"line": i, "reason": "goal_without_header"})
            continue
        # The arrow belongs to the function diagnostic; goal locations are separate.
        location = LOCATION.fullmatch(line)
        if location and not current["goals"]:
            if current["location"] is not None:
                warnings.append({"line": i, "reason": "multiple_locations_in_header"})
            else:
                path, source_line, column = location.groups()
                current["location"] = {"path": path, "line": int(source_line), "column": int(column)}
            continue
        goal = GOAL.fullmatch(line)
        if goal:
            name, source_line, claim = goal.groups()
            # With an excerpt, the compiler indents every subsequent message line by four spaces.
            # Unindented goals are only legitimate when the source lookup failed.
            if current["location"] is not None and not line.startswith("    "):
                warnings.append({"line": i, "reason": "unexpected_unindented_goal"})
                continue
            current["goals"].append({"name": name, "line": int(source_line) if source_line is not None else None,
                                     "claim": claim, "log_line": i})
        elif GOAL_LIKE.match(line):
            warnings.append({"line": i, "reason": "unrecognized_goal_line"})

    finish()
    if len(reported) != 1:
        warnings.append({"line": None, "reason": "missing_or_multiple_error_footer"})
    elif reported[0] != len(diagnostics) + len(others):
        warnings.append({"line": footer_at, "reason": "error_count_mismatch"})
    n = sum(len(d["goals"]) for d in diagnostics)
    status = ("incomplete" if warnings else "mixed_errors" if others else
              "complete_open_goals" if n else "no_open_goal_records")
    return {"schema": "rattle-open-goals/v1", "status": status,
            "scope": "extracted text only; not a compiler or proof result",
            "reported_error_count": reported[0] if len(reported) == 1 else None,
            "goal_count": n, "diagnostics": diagnostics, "unrelated_errors": others, "warnings": warnings}

def matching(report: dict, expected: list[list[str]]) -> bool:
    """Exact full-name multiset equality (not a suffix or regex)."""
    actual = Counter((d["function"], g["name"]) for d in report["diagnostics"] for g in d["goals"])
    return report["status"] == "complete_open_goals" and actual == Counter(map(tuple, expected))

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("log", nargs="?", default="-", help="compiler stderr file or - for stdin")
    ap.add_argument("--expect", action="append", nargs=2, metavar=("FUNCTION", "GOAL"),
                    help="require exactly this full function/goal pair; repeat as necessary")
    args = ap.parse_args(argv)
    try:
        if args.log == "-":
            raw = sys.stdin.buffer.read(MAX_BYTES + 1)
        else:
            with Path(args.log).open("rb") as f:
                raw = f.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise ValueError("input exceeds 16 MiB")
        report = parse(raw.decode("utf-8"))
    except (ValueError, OSError, UnicodeError) as exc:
        print(json.dumps({"schema": "rattle-open-goals/v1", "status": "unreadable",
                          "scope": "no proof verdict", "error": str(exc)}, ensure_ascii=False))
        return 2
    if args.expect:
        report["expected_exact_match"] = matching(report, args.expect)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "complete_open_goals" and report.get("expected_exact_match", True) else 2

if __name__ == "__main__":
    raise SystemExit(main())
