#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Publish verified Pure-Rattle RL Engine + AGILLM-3 700M Chat Anti-Collapse RL Suite
to both public (Marxist-Leninist/rattle) and private (Marxist-Leninist/rattle-private)
GitHub forks via atomic GraphQL updateRefs CAS (force=False, explicit beforeOid) with
full byte-for-byte readback verification."""
from __future__ import annotations

import argparse
import base64
import json
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

REPOSITORIES = ("Marxist-Leninist/rattle", "Marxist-Leninist/rattle-private")
PREFIX = "experiments/rattle-rl-agillm700m-20261227"
BRANCH = "experiments/rattle-rl-agillm700m-20261227"
LABEL = "Rattle Zero-Axiom RL Engine (GRPO/RLOO/DPO/SimPO/k3-KL/Online-LSE) + AGILLM-3 700M Chat RL"
ZERO_OID = "0" * 40
UPDATE_REFS = """mutation($input: UpdateRefsInput!) {
  updateRefs(input: $input) { clientMutationId }
}"""


class APIError(RuntimeError):
    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status


def api(endpoint, method="GET", payload=None):
    cmd = ["gh", "api", endpoint, "--method", method]
    if payload is not None:
        cmd += ["--input", "-"]
    p = subprocess.run(
        cmd,
        input=json.dumps(payload) if payload is not None else None,
        text=True, capture_output=True, timeout=90,
    )
    doc = json.loads(p.stdout) if p.stdout.strip() else {}
    if isinstance(doc, dict) and doc.get("errors"):
        raise APIError("GraphQL error: " + json.dumps(doc["errors"])[:1200])
    if p.returncode:
        m = re.search(r"HTTP (\d{3})", p.stderr)
        raise APIError(
            f"gh api failed ({method} {endpoint}): {p.stderr[:1000]}",
            int(m.group(1)) if m else None,
        )
    return doc


def ref_oid(repo, branch, missing=False):
    try:
        return api(f"repos/{repo}/git/ref/heads/{quote(branch, safe='/')}")["object"]["sha"]
    except APIError as e:
        if missing and e.status == 404:
            return ZERO_OID
        raise


def read_bytes(repo, path, commit):
    doc = api(f"repos/{repo}/contents/{quote(path, safe='/')}?ref={quote(commit, safe='')}")
    if doc.get("encoding") != "base64":
        doc = api(f"repos/{repo}/git/blobs/{doc['sha']}")
    return base64.b64decode("".join(doc["content"].split()), validate=True)


def updated_readme(original, prefix, summary_line):
    bullet = f"- [{LABEL}]({prefix}/): {summary_line}\n"
    marker = "## Latest experiment updates (27 December 2026)\n\n"
    if f"- [{LABEL}](" in original:
        lines = original.splitlines(keepends=True)
        return "".join(bullet if l.startswith(f"- [{LABEL}](") else l for l in lines)
    if marker in original:
        return original.replace(marker, marker + bullet, 1)
    first, sep, rest = original.partition("\n")
    return first + "\n\n" + marker + bullet + ("\n" + rest if sep else "")


def publish_repo(repo, files, prefix, branch, summary_line, commit_msg, update_main=True):
    repo_id = api(f"repos/{repo}")["node_id"]

    def upload(item):
        name, raw = item
        blob = api(f"repos/{repo}/git/blobs", "POST", {
            "encoding": "base64", "content": base64.b64encode(raw).decode("ascii"),
        })
        return {"path": name, "mode": "100644", "type": "blob", "sha": blob["sha"]}

    with ThreadPoolExecutor(max_workers=4) as pool:
        entries = list(pool.map(upload, sorted(files.items())))
    pkg_tree = api(f"repos/{repo}/git/trees", "POST", {"tree": entries})["sha"]

    committed = None
    updated_rm = None
    for attempt in range(6):
        head = ref_oid(repo, "main")
        branch_head = ref_oid(repo, branch, missing=True)
        commit_obj = api(f"repos/{repo}/git/commits/{head}")
        orig_rm = read_bytes(repo, "README.md", head).decode("utf-8")
        updated_rm = updated_readme(orig_rm, prefix, summary_line)
        rb = api(f"repos/{repo}/git/blobs", "POST", {"encoding": "utf-8", "content": updated_rm})
        tree = api(f"repos/{repo}/git/trees", "POST", {
            "base_tree": commit_obj["tree"]["sha"],
            "tree": [
                {"path": prefix, "mode": "040000", "type": "tree", "sha": pkg_tree},
                {"path": "README.md", "mode": "100644", "type": "blob", "sha": rb["sha"]},
            ],
        })
        new_c = api(f"repos/{repo}/git/commits", "POST", {
            "message": commit_msg, "tree": tree["sha"], "parents": [head],
        })["sha"]
        updates = [{"name": "refs/heads/" + branch, "beforeOid": branch_head, "afterOid": new_c, "force": False}]
        if update_main:
            updates.insert(0, {"name": "refs/heads/main", "beforeOid": head, "afterOid": new_c, "force": False})
        try:
            api("graphql", "POST", {"query": UPDATE_REFS, "variables": {"input": {"repositoryId": repo_id, "refUpdates": updates}}})
            committed = new_c
            break
        except APIError:
            if attempt == 5:
                raise
            time.sleep(1.0)

    def verify(item):
        name, raw = item
        got = read_bytes(repo, prefix + "/" + name, committed)
        if got != raw:
            raise RuntimeError(f"Readback byte mismatch: {repo} {name}")
        return name

    with ThreadPoolExecutor(max_workers=4) as pool:
        verified = list(pool.map(verify, sorted(files.items())))
    if read_bytes(repo, "README.md", committed) != updated_rm.encode("utf-8"):
        raise RuntimeError(f"README readback mismatch: {repo}")
    return {
        "repository": repo,
        "commit": committed,
        "branch": branch,
        "updated_main": update_main,
        "files_verified": len(verified),
        "url": f"https://github.com/{repo}/tree/{committed}/{prefix}",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=Path, required=True)
    ap.add_argument("--summary", required=True)
    ap.add_argument("--commit-msg", required=True)
    ap.add_argument("--receipt", type=Path, required=True)
    args = ap.parse_args()

    files = {}
    for p in sorted(args.stage.rglob("*")):
        if p.is_file():
            files[p.relative_to(args.stage).as_posix()] = p.read_bytes()

    out = {"schema": "rattle-rl-publish-receipt-v1", "files": len(files), "repos": []}
    for repo in REPOSITORIES:
        rec = publish_repo(repo, files, PREFIX, BRANCH, args.summary, args.commit_msg, update_main=True)
        out["repos"].append(rec)
        print(f"[PUBLISHED] {repo} @ {rec['commit']} ({rec['files_verified']} files byte-verified): {rec['url']}", flush=True)
    args.receipt.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
