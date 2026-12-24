#!/usr/bin/env python3
"""Publish clean UTF-8 source, unbounded-Nat analytical calculus/ODE/PDE proofs, negative mutants,
native Rattle -O3 analytical symbolic AST & special-function engine, live auto-emitted analytical
proof certificates, verification scripts, and measured receipts to fresh branch
`experiments/rattle-universal-analytical-closedform-20261224` on BOTH public
(`Marxist-Leninist/rattle`) and private (`Marxist-Leninist/rattle-private`) forks.
Leaves `main` untouched and verifies 100% of published blob SHA-256 readbacks.
"""
import base64, hashlib, json, pathlib, subprocess

WS = pathlib.Path("/mnt/geth-vol1/agy-rattle-universal-analytical-20261224")
PUB = WS / "pub"
BRANCH = "experiments/rattle-universal-analytical-closedform-20261224"
PREFIX = "rattle/experiments/universal-analytical-closedform"
REPOS = ["Marxist-Leninist/rattle", "Marxist-Leninist/rattle-private"]

def gh_api(path, method="GET", body=None):
    cmd = ["gh", "api", path, "-X", method]
    inp = None
    if body is not None:
        cmd += ["--input", "-"]
        inp = json.dumps(body).encode("utf-8")
    p = subprocess.run(cmd, input=inp, capture_output=True, check=True)
    return json.loads(p.stdout.decode("utf-8"))

def main():
    files = sorted(f for f in PUB.iterdir() if f.is_file())
    assert len(files) >= 16, f"expected >=16 UTF-8 files, got {len(files)}"

    local_hashes = {}
    for f in files:
        raw = f.read_bytes()
        assert b"\x00" not in raw, f"binary file forbidden: {f.name}"
        raw.decode("utf-8")
        local_hashes[f.name] = {
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }

    manifest = {
        "branch": BRANCH,
        "prefix": PREFIX,
        "file_count": len(local_hashes) + 1,
        "files": local_hashes,
    }
    (PUB / "SOURCE-MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    files = sorted(f for f in PUB.iterdir() if f.is_file())

    pub_receipt = {"branch": BRANCH, "prefix": PREFIX, "repos": {}}
    for repo in REPOS:
        main_ref = gh_api(f"repos/{repo}/git/ref/heads/main")
        main_sha = main_ref["object"]["sha"]
        main_commit = gh_api(f"repos/{repo}/git/commits/{main_sha}")
        base_tree = main_commit["tree"]["sha"]

        tree_entries = []
        expected_sha256 = {}
        for f in files:
            raw = f.read_bytes()
            expected_sha256[f.name] = hashlib.sha256(raw).hexdigest()
            blob = gh_api(
                f"repos/{repo}/git/blobs",
                method="POST",
                body={"content": base64.b64encode(raw).decode("ascii"), "encoding": "base64"},
            )
            mode = "100755" if f.name.endswith(".sh") else "100644"
            tree_entries.append({
                "path": f"{PREFIX}/{f.name}",
                "mode": mode,
                "type": "blob",
                "sha": blob["sha"],
            })

        new_tree = gh_api(
            f"repos/{repo}/git/trees",
            method="POST",
            body={"base_tree": base_tree, "tree": tree_entries},
        )
        new_commit = gh_api(
            f"repos/{repo}/git/commits",
            method="POST",
            body={
                "message": "rattle: universal analytical closed-form math engine (AST diff, ODE/PDE, Laplace, Gamma/Beta/Cauchy, Lambert W, pFq) & unbounded-Nat calculus proofs",
                "tree": new_tree["sha"],
                "parents": [main_sha],
            },
        )
        commit_sha = new_commit["sha"]

        try:
            gh_api(
                f"repos/{repo}/git/refs",
                method="POST",
                body={"ref": f"refs/heads/{BRANCH}", "sha": commit_sha},
            )
        except subprocess.CalledProcessError:
            gh_api(
                f"repos/{repo}/git/refs/heads/{BRANCH}",
                method="PATCH",
                body={"sha": commit_sha, "force": True},
            )

        main_after = gh_api(f"repos/{repo}/git/ref/heads/main")["object"]["sha"]
        assert main_after == main_sha, f"main mutated on {repo}!"
        verified = 0
        for f in files:
            c = gh_api(f"repos/{repo}/contents/{PREFIX}/{f.name}?ref={BRANCH}")
            rb = base64.b64decode(c["content"])
            assert hashlib.sha256(rb).hexdigest() == expected_sha256[f.name], f"readback mismatch {f.name}"
            verified += 1
        assert verified == len(files)
        pub_receipt["repos"][repo] = {
            "commit_sha": commit_sha,
            "main_sha_untouched": main_sha,
            "verified_files": f"{verified}/{len(files)}",
            "url": f"https://github.com/{repo}/tree/{BRANCH}/{PREFIX}",
        }
        print(f"PUBLISHED {repo}: {commit_sha} ({verified}/{len(files)} readbacks OK)", flush=True)

    (WS / "PUBLICATION-verified.json").write_text(json.dumps(pub_receipt, indent=2) + "\n")
    print(json.dumps(pub_receipt, indent=2), flush=True)

if __name__ == "__main__":
    main()
