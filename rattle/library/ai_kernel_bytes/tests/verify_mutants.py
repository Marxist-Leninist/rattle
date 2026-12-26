#!/usr/bin/env python3
"""Change executable bodies only; all original contracts/specs stay fixed."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    original = (ROOT/'src/lib.rt').read_text()
    specs_sha = sha(ROOT/'specs/InstructionBytes.antt')
    mutants = {
        'wrong_first_byte': ('out[pos] = (word % 256) as u8;', 'out[pos] = (word / 256 % 256) as u8;'),
        'wrong_next_position': ('    pos + 4\n}', '    pos + 3\n}'),
        'swapped_instruction_halves': ('let next = write_le64(out, pos, low);\n    write_le64(out, next, high)', 'let next = write_le64(out, pos, high);\n    write_le64(out, next, low)'),
        'clobbered_prefix': ('    out[pos] = (word % 256) as u8;', '    out[0] = 0;\n    out[pos] = (word % 256) as u8;'),
    }
    rows = []
    for name, (old,new) in mutants.items():
        assert original.count(old) == 1, name
        folder = ROOT/'build/mutants'/name
        folder.mkdir(parents=True,exist_ok=True)
        source = folder/'mutant.rt'
        source.write_text(original.replace(old,new,1))
        proc = subprocess.run([sys.executable,str(ROOT/'build_checked.py'),'--theorem-only','--source',str(source),'--build-dir',str(folder/'check')],capture_output=True,text=True,timeout=600)
        (folder/'stdout.log').write_text(proc.stdout)
        (folder/'stderr.log').write_text(proc.stderr)
        diagnostic = (folder/'check/theorem.stderr').read_text() + (folder/'check/theorem.stdout').read_text()
        expected_goal = 'returns-clause-next' if name == 'wrong_next_position' else 'returns-clause-bytes'
        row = {'mutant':name,'returncode':proc.returncode,'source_sha256':sha(source),'spec_sha256':specs_sha,'diagnostic_sha256':hashlib.sha256(diagnostic.encode()).hexdigest(),'expected_goal':expected_goal,'rejected':proc.returncode==1 and expected_goal in diagnostic}
        rows.append(row)
        print(json.dumps(row),flush=True)
        assert proc.returncode == 1, (name,proc.returncode)
        assert expected_goal in diagnostic, (name,diagnostic[-1200:])
        assert "has goals that its tactic doesn't prove" in diagnostic, (name,diagnostic[-1200:])
        assert sha(ROOT/'specs/InstructionBytes.antt') == specs_sha
    receipt = {'all_rejected':True,'contracts_and_specs_unchanged':True,'mutants':rows}
    (ROOT/'build/mutant_verification.json').write_text(json.dumps(receipt,indent=2)+'\n')

if __name__ == '__main__':
    main()
