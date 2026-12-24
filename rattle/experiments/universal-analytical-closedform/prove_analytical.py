import sys, pathlib as P, subprocess as S, time, json, os, signal

root = P.Path(__file__).resolve().parent
src_dir = root / "src"
parent = P.Path("/mnt/geth-vol1/dot-rattle-standalone-verdict.cXc1kP")
sys.path.insert(0, str(parent))
import rattle_proof as rp

p, e = rp.load_profile(parent / "profile.json")
assert rp.actual_pins(e) == p["pins"]
host = P.Path("/opt/sg-private/claude-rattle-i5-20261221/fork/rattle/logic/linux/host/src")
hostpins = json.loads((parent / "HOST-SOURCE.json").read_text())
assert {f: rp.filehash(host / f) for f in hostpins} == hostpins
checked = parent / "checked-linux"
assert rp.treehash(checked) == "1a77f4b99a16fd223e14c6440d196472aad52be4f2b1918706bdd436a81e404b"

base_args = [
    "--threads", "1",
    "--crate-name", "bench",
    "--logic-hashes", str(parent / "linux.hashes"),
    "--checked-logic", str(checked),
]
for n, f in p["logic"]:
    base_args += ["--logic", n + "=" + f]
base_args += ["--logic", "RattleLinuxHost=" + str(host)]

def run(step, src, dest, antt_extra=None):
    extra = list(antt_extra or [])
    t = time.monotonic()
    logp = root / (dest + ".log")
    peak = 0
    with logp.open("wb") as f:
        v = S.Popen(
            [str(e["compiler"]), step, "--output", str(root / dest), *base_args, *extra, str(src)],
            cwd=root, stdout=f, stderr=S.STDOUT, start_new_session=True,
        )
        while v.poll() is None:
            try:
                rss = int(next(x.split()[1] for x in open(f"/proc/{v.pid}/status") if x.startswith("VmRSS:")))
            except (OSError, StopIteration):
                rss = 0
            peak = max(peak, rss)
            avail = int(next(x.split()[1] for x in open("/proc/meminfo") if x.startswith("MemAvailable:")))
            if rss > 1500000 or avail < 8388608 or time.monotonic() - t > 180:
                os.killpg(v.pid, signal.SIGTERM)
                v.wait(timeout=5)
                break
            time.sleep(0.25)
        v.wait()
    rec = {
        "step": step, "src": str(src), "dest": dest, "rc": v.returncode,
        "sec": round(time.monotonic() - t, 3), "peak_rss_kib": peak,
        "sha256": rp.filehash(root / dest) if (root / dest).is_file() else None,
    }
    print("STEP", json.dumps(rec), flush=True)
    if v.returncode != 0 and dest.startswith("bench."):
        print(logp.read_text(errors="replace")[-3500:], flush=True)
    return rec

good_antt = ["--antt", f"Lib.antt={src_dir}/Lib.antt", "--antt", f"AnalyticalClosedForm.antt={src_dir}/AnalyticalClosedForm.antt"]
bad_antt = ["--antt", f"Lib.antt={src_dir}/Lib.antt", "--antt", f"AnalyticalClosedForm.antt={src_dir}/AnalyticalClosedFormBad.antt"]

r1 = run("theorem", src_dir / "main.rt", "bench.theorem", good_antt)
assert r1["rc"] == 0, "theorem failed"
r2 = run("typing", root / "bench.theorem", "bench.typing", good_antt)
assert r2["rc"] == 0, "typing failed"
r3 = run("verdict", root / "bench.typing", "bench.elf", good_antt)
assert r3["rc"] == 0, "verdict failed"

elf_run = S.run([str(root / "bench.elf")], capture_output=True)
print("ELF_RC", elf_run.returncode, flush=True)
assert elf_run.returncode == 42

mut_results = []
for name, msrc, mantt in [
    ("mutant_leibniz_missing_term", src_dir / "mutant_leibniz_missing_term.rt", good_antt),
    ("mutant_dalembert_wrong_speed", src_dir / "mutant_dalembert_wrong_speed.rt", good_antt),
    ("mutant_bernoulli_bad_factor", src_dir / "mutant_bernoulli_bad_factor.rt", good_antt),
    ("mutant_richardson_bypass", src_dir / "mutant_richardson_bypass.rt", good_antt),
    ("AnalyticalClosedFormBad.antt", src_dir / "main.rt", bad_antt),
]:
    mr = run("theorem", msrc, f"neg_{name}.theorem", mantt)
    assert mr["rc"] != 0, f"MUTANT UNEXPECTEDLY PASSED: {name}"
    mut_results.append({"mutant": name, "rc": mr["rc"], "rejected": True, "sec": mr["sec"]})

out = {
    "theorem": r1, "typing": r2, "verdict": r3,
    "elf_exit_code": elf_run.returncode,
    "negative_mutants": mut_results,
    "all_mutants_rejected": len(mut_results) == 5 and all(m["rejected"] for m in mut_results),
}
(root / "PROOF-RECEIPT.json").write_text(json.dumps(out, indent=2) + chr(10))
print("ALL_ANALYTICAL_PROOFS_AND_MUTANTS_OK", flush=True)
