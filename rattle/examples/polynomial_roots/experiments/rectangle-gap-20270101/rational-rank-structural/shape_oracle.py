"""Independent exhaustive structural oracle (small n). Per-case bitset."""
import pathlib,sys
p=pathlib.Path(sys.argv[1])
bits=[]
def digits(n,b,k):
 return tuple((n//b**i)%b for i in range(k))
for n in range(4):
 b=n+1
 for m in range(n+2):
  for rc in range(b**m):
   reps=digits(rc,b,m)
   for kc in range(b**n):
    ranks=digits(kc,b,n)
    assigned=set(enumerate(ranks))
    valid=m<=n and all(k<m for k in ranks) and set((idx,k) for k,idx in enumerate(reps))<=assigned
    bits.append(valid)
data=[sum(int(v)<<i for i,v in enumerate(bits[k:k+8])) for k in range(0,len(bits),8)]
with p.open('a') as f:
 f.write('\n#[test]\nfn structural_exhaustive_independent_bits(){\n')
 f.write('let expected:Vec<u8>=vec!['+','.join(str(x)+'u8' for x in data)+'];\n')
 f.write('''let mut count=0usize;
 for n in 0..4usize {
  let base=n+1;
  for m in 0..n+2 {
   let mut rep_lim=1usize;
   for _ in 0..m {rep_lim*=base;}
   let mut rank_lim=1usize;
   for _ in 0..n {rank_lim*=base;}
   for r in 0..rep_lim {
    let mut reps:Vec<usize>=vec![];
    let mut q=r;
    for _ in 0..m {reps.push(q%base);q/=base;}
    for k in 0..rank_lim {
     let mut ranks:Vec<u32>=vec![];
     let mut z=k;
     for _ in 0..n {ranks.push((z%base) as u32);z/=base;}
     let exact=((expected[count/8]>>(count%8))&1)!=0;
     assert_eq!(verify_rank_shape(n,&reps,&ranks),exact);
     count+=1;
    }
   }
  }
 }
''')
 f.write(f' assert_eq!(count,{len(bits)}usize);\n')
 f.write(' assert!(!verify_rank_shape(2,&[0,1],&[0]));\n assert!(!verify_rank_shape(2,&[0,1],&[0,4294967295u32]));\n}\n')
print('cases',len(bits),'valid',sum(bits),'invalid',len(bits)-sum(bits),'bytes',len(data))
