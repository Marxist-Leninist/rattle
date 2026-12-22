#!/usr/bin/env python3
"""Adapt an executable ISA scan only for a true shared object without an ELF entry."""
import importlib.util,json,pathlib,struct,subprocess,sys
p=pathlib.Path(sys.argv[1]); old=sys.argv[2]
spec=importlib.util.spec_from_file_location('gate',old); gate=importlib.util.module_from_spec(spec);spec.loader.exec_module(gate)
data=p.read_bytes(); assert data[:6]==b'\x7fELF\x02\x01'
type_,machine=struct.unpack_from('<HH',data,16);entry,phoff=struct.unpack_from('<QQ',data,24);phsize,phnum=struct.unpack_from('<HH',data,54)
assert type_==3 and machine==62 and entry==0 and phsize==56 and 0<phnum<=256
assert all(struct.unpack_from('<I',data,phoff+i*phsize)[0]!=3 for i in range(phnum)), 'PT_INTERP executable, not library'
exports=subprocess.check_output(['nm','-D','--defined-only',str(p)],text=True).splitlines()
for name in ('ct_blocks','ct_rank'):
 assert any(x.split()[-1]==name and x.split()[-2]=='T' for x in exports),f'missing function export {name}'
report=gate.scan(str(p)); by=report['by_symbol']; assert by.get('entry')=={'STRAY_TRANSFER':1},'unexpected entry report'
# Remove exactly the no-entry diagnostic; all unsupported instructions, bad transfers,
# misalignments, and other gate findings still reject. Save both counts.
remaining=report['rejected']-1
report['shared_library_no_entry']=True; report['rejected_after_shared_entry_rule']=remaining
print(json.dumps(report,indent=1));sys.exit(bool(remaining))
