#![forbid(unsafe_code)]

mod app;

use std::io::{Read, Write};
use std::time::{SystemTime, UNIX_EPOCH};

fn read_input(path: &str) -> Result<Vec<u8>, String> {
    if path == "-" {
        let mut buf = Vec::new();
        std::io::stdin()
            .read_to_end(&mut buf)
            .map_err(|e| format!("stdin read failed: {}", e))?;
        Ok(buf)
    } else {
        std::fs::read(path).map_err(|e| format!("read '{}' failed: {}", path, e))
    }
}

fn write_output(path: &str, data: &[u8]) -> Result<(), String> {
    if path == "-" {
        std::io::stdout()
            .write_all(data)
            .map_err(|e| format!("stdout write failed: {}", e))
    } else {
        std::fs::write(path, data).map_err(|e| format!("write '{}' failed: {}", path, e))
    }
}

fn now_us() -> u64 {
    match SystemTime::now().duration_since(UNIX_EPOCH) {
        Ok(d) => d.as_micros() as u64,
        Err(_) => 0,
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if let Err(err) = app::run_cli(&args, read_input, write_output, now_us) {
        eprintln!("error: {}", err);
        std::process::exit(1);
    }
}
