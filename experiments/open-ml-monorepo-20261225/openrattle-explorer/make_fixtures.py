import pathlib,struct,random,hashlib
P=pathlib.Path('isolated-fixtures');P.mkdir(exist_ok=True);r=random.Random(251225)
for count in [0,1,17,1000,100000]:
 blocks=[];block=bytearray(65536);at=0;last=None
 for i in range(count):
  name=(r.choice(['file','File','Straße','文件','😀','a007','x-'])+str(r.randrange(1000000))+r.choice(['.txt','.TXT','.rs',''])).encode('utf-16-le');need=68+len(name);off=(at+7)&~7
  if off+need>65536:
   blocks.append(block);block=bytearray(65536);off=0;last=None
  if last is not None:struct.pack_into('<I',block,last,off-last)
  struct.pack_into('<Q',block,off+24,(11644473600000+i*1000)*10000);struct.pack_into('<Q',block,off+40,r.randrange(2**45));struct.pack_into('<I',block,off+56,16 if i%7==0 else 128);struct.pack_into('<I',block,off+60,len(name));block[off+68:off+68+len(name)]=name;last=off;at=off+need
 if last is not None:blocks.append(block)
 raw=b''.join(blocks);p=P/f'folder-{count}.bin';p.write_bytes(raw)
 if count==1000:
  bad=bytearray(raw);struct.pack_into('<I',bad,0,0xffffffff);struct.pack_into('<I',bad,60,65535);(P/'folder-damaged.bin').write_bytes(bad)
print([(p.name,p.stat().st_size,hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(P.glob('*.bin'))])
