import sys
buf=sys.stdin.buffer
n=0
cnt=sys.argv[1]=='builtin'
while (b:=buf.read(32768)):
 if cnt: n+=b.count(b"\n")
 else:
  for x in b:n+=x==10
print(n)
