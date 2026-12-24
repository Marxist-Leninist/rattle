fn greatest_divisor(mut one: usize, mut other: usize) -> usize {
    'euclid: while other != 0 {
        (one, other) = (other, one % other);
    }
    one
}
fn oracle(a:usize,b:usize)->usize { if a==0{return b} if b==0{return a} let shift=(a|b).trailing_zeros(); let mut a=a>>a.trailing_zeros(); let mut b=b>>b.trailing_zeros(); loop { if a>b {std::mem::swap(&mut a,&mut b)} b-=a; if b==0{return a<<shift} b>>=b.trailing_zeros(); } }
fn main(){if std::env::args().any(|x|x=="negative"){assert_eq!(greatest_divisor(0,7),0);return;}let mut count=0u64; for a in 0..256 {for b in 0..256 {assert_eq!(greatest_divisor(a,b),oracle(a,b));count+=1;}}let q=[0,1,2,3,usize::MAX,usize::MAX-1,usize::MAX/2,1usize<<(usize::BITS-1)];for &a in &q {for &b in &q {assert_eq!(greatest_divisor(a,b),oracle(a,b));count+=1;}}let mut x=0x9e3779b97f4a7c15usize;for _ in 0..100000 {let a={x^=x<<13;x^=x>>7;x^=x<<17;x};let b={x^=x<<13;x^=x>>7;x^=x<<17;x};assert_eq!(greatest_divisor(a,b),oracle(a,b));count+=1;}println!("MATCHED {}",count);}
