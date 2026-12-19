use std::io::{self,Read,Write};
fn main()->io::Result<()>{
 let mut buf=[0u8;32768];let mut n=0u64; let mut r=io::stdin().lock();
 loop{match r.read(&mut buf){
  Ok(0)=>break,Ok(m)=>{let mut hits=0;for b in &buf[..m]{hits+=(*b==10)as u64;}n+=hits;},
  Err(e) if e.kind()==io::ErrorKind::Interrupted=>continue,
  Err(e)=>return Err(e),
 }}
 let mut w=io::stdout().lock();writeln!(w,"{n}")?;w.flush()
}
