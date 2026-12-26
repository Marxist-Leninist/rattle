# Independent exact finite-domain oracle, not Rattle native code.
for q in range(65537):
    d=abs(q-32768)
    assert 1073741824-d*d==q*(65536-q)
    assert 0<=q*(65536-q)<=1073741824
print('65537/65537 midpoint identity and quarter bound exact')
