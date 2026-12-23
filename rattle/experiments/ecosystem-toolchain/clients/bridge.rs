use std::io::Write;
use std::process::{Command, Stdio};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.len() != 3 {
        return Err("usage: bridge PYTHON BRIDGE WORKER".into());
    }
    let input = b"hello from Rust\n";
    let mut child = Command::new(&args[0])
        .args(&args[1..])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()?;
    child.stdin.take().unwrap().write_all(input)?;
    let out = child.wait_with_output()?;
    if !out.status.success() || out.stdout != input {
        return Err("worker failed or echo mismatch".into());
    }
    std::io::stdout().write_all(&out.stdout)?;
    Ok(())
}
