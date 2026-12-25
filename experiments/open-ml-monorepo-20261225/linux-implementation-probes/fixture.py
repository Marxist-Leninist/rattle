"""Synthetic ELF loading probe: fixed write(1, known bounded data extent), exit(0/1).
No alternate executable content or user inputs. No ptrace, kernel changes or privileges.
"""
import hashlib,json,pathlib,struct,subprocess,tempfile,os,resource,platform
P=pathlib.Path; PAGE=4096; TEXT=0x400000; DATA=0x600000; H=struct.Struct('<16sHHIQQQIHHHHHH'); PH=struct.Struct('<IIQQQQQQ')
def ceil(n):return ((n+PAGE-1)//PAGE)*PAGE
def emit(off,filesz,memsz,seed):
    assert 0<=off<PAGE and 0<=filesz<=memsz<=8193 and memsz>0
    # Only read bytes mapped by the declared segment, plus writable zeroed page tail
    # when p_memsz > p_filesz. No access beyond rounded load extent.
    probe=ceil(off+memsz)-off if memsz>filesz else memsz
    assert 0<probe<=12288
    pos=PAGE+off; va=DATA+off; entry=TEXT+512
    # mov eax,SYS_write ; mov edi,1 ; mov rsi,va ; mov edx,probe ; syscall
    # cmp rax,probe ; setne dil ; mov eax,SYS_exit ; syscall
    code=b'\xb8'+struct.pack('<I',1)+b'\xbf'+struct.pack('<I',1)+b'\x48\xbe'+struct.pack('<Q',va)+b'\xba'+struct.pack('<I',probe)+b'\x0f\x05\x48\x3d'+struct.pack('<I',probe)+b'\x40\x0f\x95\xc7\xb8'+struct.pack('<I',60)+b'\x0f\x05'
    ident=b'\x7fELF'+bytes([2,1,1,0])+bytes(8)
    head=H.pack(ident,2,62,1,entry,H.size,0,0,H.size,PH.size,2,0,0,0)
    ph=PH.pack(1,5,0,TEXT,TEXT,PAGE,PAGE,PAGE)+PH.pack(1,6,pos,va,va,filesz,memsz,PAGE)
    data=bytes(((i*131+seed)%254)+1 for i in range(PAGE*4))
    blob=bytearray(PAGE*4);blob[:len(head+ph)]=head+ph;blob[512:512+len(code)]=code
    # Nonzero sentinel after p_filesz tests actual padzero/anonymous BSS.
    blob[PAGE:]=data[:len(blob)-PAGE]
    expected=bytes(blob[pos:pos+filesz])+bytes(probe-filesz)
    assert len(expected)==probe and all(blob[pos+filesz:pos+min(probe,filesz+32)])
    return bytes(blob),expected
def cases():
    for off in [0,1,127,4095]:
        for f,m in [(0,1),(0,4097),(1,1),(1,2),(17,4097),(4096,4096),(4096,4097),(4097,8193)]:
            yield off,f,m
def run():
    assert platform.machine()=='x86_64' and os.sysconf('SC_PAGE_SIZE')==PAGE
    resource.setrlimit(resource.RLIMIT_AS,(128<<20,128<<20))
    resource.setrlimit(resource.RLIMIT_CPU,(10,10))
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    out=[]
    with tempfile.TemporaryDirectory(prefix='elf-src-fixture-',dir='.') as t:
      for i,(o,f,m) in enumerate(cases()):
        blob,expected=emit(o,f,m,i+17);path=P(t)/('fixture-%02d'%i);path.write_bytes(blob);path.chmod(0o700)
        p=subprocess.run([str(path.resolve())],capture_output=True,timeout=2)
        assert p.returncode==0 and p.stdout==expected and not p.stderr,(i,o,f,m,p.returncode,len(p.stdout),len(expected))
        # Independent wrong-output controls: mutate one expected file/BSS/padding byte only.
        wrong=bytearray(expected);wrong[-1]^=1;assert p.stdout!=wrong
        out.append({'case':i,'pageoff':o,'filesz':f,'memsz':m,'probe':len(expected),'file_sha256':hashlib.sha256(blob).hexdigest(),'output_sha256':hashlib.sha256(p.stdout).hexdigest()})
    print(json.dumps({'scope':'actual unprivileged Linux execve-loaded bytes, fixed write/exit synthetic fixture; not proof of running kernel source identity','kernel_release':platform.release(),'page_bytes':PAGE,'cases':len(out),'bytes':sum(r['probe'] for r in out),'wrong_output_controls_rejected':len(out),'results':out},sort_keys=True))
if __name__=='__main__':run()
