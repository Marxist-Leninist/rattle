import random, unittest, time
from prompt_memory import PromptMemory, MAX_PROMPT_TOKENS, MAX_MATCH
def oracle(p,h):
    v={}
    for i in range(len(p)):
        for n in range(9,min(i,len(h)-i-1,MAX_MATCH)+1):
            if tuple(p[i-n:i])==tuple(h[-n:]):
                v.setdefault(n,[]).append(p[i])
    if not v: return None
    n=max(v); tokens=v[n]
    return (tokens[0],n,len(tokens)) if len(set(tokens))==1 else None
class Test(unittest.TestCase):
    def test_long_dependency(self):
        a=list(range(100,120))
        p=a+[7]+[0]*3900+a
        q=a+[8]+[0]*3900+a
        self.assertEqual(p[-8:],q[-8:])
        self.assertEqual(PromptMemory(p).predict(p),(7,20,1))
        self.assertEqual(PromptMemory(q).predict(q),(8,20,1))
    def test_ambiguity(self):
        a=list(range(100,120))
        p=[1]+a+[7]+[2]+a+[8]+[3]+a
        self.assertIsNone(PromptMemory(p).predict(p))
    def test_overlap_no_generated_evidence(self):
        p=[1]*12
        self.assertIsNone(PromptMemory(p).predict(p))
        p=list(range(12)); h=p+[1]*30
        self.assertIsNone(PromptMemory(p).predict(h))
    def test_bound(self):
        with self.assertRaises(ValueError): PromptMemory([0]*4097)
        a=list(range(200))
        p=a+[77]+[999]*3500+a
        self.assertEqual(PromptMemory(p).predict(p),(77,128,1))
    def test_oracle(self):
        rng=random.Random(3517)
        for _ in range(1000):
            p=[rng.randrange(7) for i in range(rng.randrange(9,75))]
            if rng.randrange(2):
                a=p[:rng.randrange(9,len(p)+1)]; p=p+[rng.randrange(8)]+a
            h=p+[rng.randrange(7) for _ in range(rng.randrange(0,4))]
            self.assertEqual(PromptMemory(p).predict(h),oracle(p,h))
    def test_dense_z_path(self):
        for p in ([1]*180, ([1]*9+[2])*80, ([1]*9+[2]+[1]*9+[3])*40):
            for h in (p, p+[1]*12, p+[2,1,1]):
                self.assertEqual(PromptMemory(p).predict(h),oracle(p,h))
    def test_request_local(self):
        a=list(range(20)); p=a+[7]+[777]*64+a
        self.assertEqual(PromptMemory(p).predict(p),(7,20,1))
        self.assertIsNone(PromptMemory(a).predict(a))
if __name__=='__main__': unittest.main()
