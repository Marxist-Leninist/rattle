import sys, pathlib as P, subprocess as S, time, json, os, signal

root = P.Path(__file__).resolve().parent
parent = P.Path('/mnt/geth-vol1/dot-rattle-standalone-verdict.cXc1kP')
sys.path.insert(0, str(parent))
import rattle_proof as rp

p, e = rp.load_profile(parent / "profile.json")
assert rp.actual_pins(e) == p["pins"]
host = P.Path("/opt/sg-private/claude-rattle-i5-20261221/fork/rattle/logic/linux/host/src")
hostpins = json.loads((parent / "HOST-SOURCE.json").read_text())
assert {f: rp.filehash(host / f) for f in hostpins} == hostpins
checked = parent / "checked-linux"
assert rp.treehash(checked) == "1a77f4b99a16fd223e14c6440d196472aad52be4f2b1918706bdd436a81e404b"

args = [
    "--threads", "1",
    "--crate-name", "bench",
    "--logic-hashes", str(parent / "linux.hashes"),
    "--checked-logic", str(checked),
]
for n, f in p["logic"]:
    args += ["--logic", n + "=" + f]
args += ["--logic", "RattleLinuxHost=" + str(host)]

records = []

def run(step, src, dest, extra=None):
    extra = extra or []
    t = time.monotonic()
    logp = root / (dest + ".log")
    peak = 0
    with logp.open("wb") as f:
        v = S.Popen(
            [str(e["compiler"]), step, "--output", str(root / dest), *args, *extra, str(root / src)],
            cwd=root, stdout=f, stderr=S.STDOUT, start_new_session=True,
        )
        while v.poll() is None:
            try:
                rss = int(next(x.split()[1] for x in open(f"/proc/{v.pid}/status") if x.startswith("VmRSS:")))
            except (OSError, StopIteration):
                rss = 0
            peak = max(peak, rss)
            avail = int(next(x.split()[1] for x in open("/proc/meminfo") if x.startswith("MemAvailable:")))
            if rss > 1500000 or avail < 6000000 or time.monotonic() - t > 120:
                os.killpg(v.pid, signal.SIGTERM)
                v.wait(timeout=5)
                print("RESOURCE_GUARD", step, rss, avail, flush=True)
                break
            time.sleep(0.25)
        v.wait()
    rec = {
        "step": step,
        "src": src,
        "dest": dest,
        "rc": v.returncode,
        "sec": round(time.monotonic() - t, 3),
        "peak_rss_kib": peak,
        "sha256": rp.filehash(root / dest) if (root / dest).is_file() else None,
    }
    records.append(rec)
    print(json.dumps(rec), flush=True)
    if v.returncode != 0:
        print("--- LOG TAIL ---", flush=True)
        print(logp.read_text(errors="replace")[-2500:], flush=True)
    return v.returncode == 0 and (root / dest).is_file()

antt_extra = [
    "--antt", "Lib.antt=" + str(root / "Lib.antt"),
    "--antt", "AdamWSteps.antt=" + str(root / "AdamWSteps.antt"),
]

assert run("theorem", "main.rt", "bench.theorem", antt_extra), "theorem failed"
assert run("typing", "bench.theorem", "bench.typing"), "typing failed"
assert run("verdict", "bench.theorem", "bench.elf"), "verdict failed"

v = S.run([str(root / "bench.elf")], timeout=10)
print("NATIVE_BENCH_ELF_EXIT", v.returncode, flush=True)
assert v.returncode == 42

# 4 Negative mutants (3 .rt + 1 .antt) that Rattle theorem MUST reject!
src = (root / "main.rt").read_text()
mutants = [
    (
        "mutant_spill_bound.rt",
        "RegBudget { needed, min_spills: needed - regs_avail, spare_regs: 0 }",
        "RegBudget { needed, min_spills: 0, spare_regs: 0 }",
        "register_budget",
    ),
    (
        "mutant_unsafe_isa.rt",
        "else if has_avx2 == 1 && n >= 16 {",
        "else if n >= 16 {",
        "select_isa_tier",
    ),
    (
        "mutant_bad_partition.rt",
        "let bulk = n - tail;",
        "let bulk = n;",
        "partition_exact",
    ),
]
mutant_results = []
for mfile, old_s, new_s, fn_name in mutants:
    assert src.count(old_s) == 1, f"missing pattern in {mfile}"
    (root / mfile).write_text(src.replace(old_s, new_s))
    ok = run("theorem", mfile, mfile.replace(".rt", ".theorem"), antt_extra)
    assert not ok, f"MUTANT ACCEPTED: {mfile}"
    logtxt = (root / (mfile.replace(".rt", ".theorem") + ".log")).read_text(errors="replace")
    assert fn_name in logtxt, f"mutant {mfile} did not fail on {fn_name}"
    mutant_results.append({"mutant": mfile, "target_fn": fn_name, "rejected": True})
    print(f"NEGATIVE_MUTANT_REJECTED: {mfile} ({fn_name})", flush=True)

bad_antt = (
    (root / "AdamWSteps.antt").read_text()
    + "\npub bad_neg_step64_1step : (s : Registers) (m : Memory) → machine_steps (neg-step64-runs s m) ≤ 1\n"
    + "unfolding neg-step64-runs\n"
    + "bad_neg_step64_1step s m = omega\n"
)
(root / "AdamWStepsBad.antt").write_text(bad_antt)
bad_ok = run("theorem", "main.rt", "bad_antt.theorem", [
    "--antt", "Lib.antt=" + str(root / "Lib.antt"),
    "--antt", "AdamWSteps.antt=" + str(root / "AdamWStepsBad.antt"),
])
assert not bad_ok, "BAD ANTT MUTANT ACCEPTED!"
mutant_results.append({"mutant": "AdamWStepsBad.antt", "target_fn": "bad_neg_step64_1step", "rejected": True})
print("NEGATIVE_ANTT_MUTANT_REJECTED: AdamWStepsBad.antt", flush=True)

assert rp.actual_pins(e) == p["pins"]
(root / "proof_receipts.json").write_text(json.dumps({
    "steps": records,
    "mutants": mutant_results,
    "native_elf_exit": v.returncode,
    "pins_verified": True,
}, indent=2))
print("ALL_ADAMW_PROOFS_AND_MUTANTS_PASS", flush=True)
