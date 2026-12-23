// SPDX-License-Identifier: Apache-2.0

//! Packs a file into a `.7z` archive with PPMd, and unpacks such an archive.
//!
//! ```sh
//! ppmd7z pack FILE ARCHIVE [ORDER [MEGABYTES]]
//! ppmd7z unpack ARCHIVE FILE
//! ```
//!
//! It doesn't write over a file. It exits with 0, or with 1 after an error, and then leaves no
//! file. If a signal ends it, as for Ctrl+C or a limit on the size of files, a part can stay.

mod archive;
mod crc32;

use archive::Entry;
use crc32::Crc32;
use ppmd::{Error, MAX_MEMORY, Model};
use std::ffi::OsString;
use std::fmt;
use std::fs::{self, File};
use std::io::{self, ErrorKind, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::process::ExitCode;

const USAGE: &str = "ppmd7z pack FILE ARCHIVE [ORDER [MEGABYTES]]
ppmd7z unpack ARCHIVE FILE

ORDER is from 2 to 64, and 8 if left out. MEGABYTES is the memory for the model, from 1 to 3071,
and 64 if left out.";

/// How much is read or written at once.
const CHUNK: usize = 1 << 16;

fn main() -> ExitCode {
    let args: Vec<OsString> = std::env::args_os().collect();
    let done = match args.get(1).and_then(|word| word.to_str()) {
        Some("pack") if args.len() >= 4 && args.len() <= 6 => {
            let order = number(args.get(4), 8);
            let megabytes = number(args.get(5), 64);
            match (order, megabytes) {
                (Some(order), Some(megabytes)) => pack(&args[2], &args[3], order, megabytes),
                _ => Err(Failure::Usage),
            }
        }
        Some("unpack") if args.len() == 4 => unpack(&args[2], &args[3]),
        _ => Err(Failure::Usage),
    };
    match done {
        Ok(()) => ExitCode::SUCCESS,
        Err(failure) => {
            // `eprintln!` would panic if this can't be written.
            let _ = writeln!(io::stderr(), "{failure}");
            ExitCode::FAILURE
        }
    }
}

fn number(word: Option<&OsString>, default: u32) -> Option<u32> {
    match word {
        Some(word) => word.to_str()?.parse().ok(),
        None => Some(default),
    }
}

/// Why a file was not made.
pub enum Failure {
    Usage,
    Io(io::Error),
    Archive(&'static str),
}

impl From<io::Error> for Failure {
    fn from(error: io::Error) -> Failure {
        Failure::Io(error)
    }
}

impl fmt::Display for Failure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Failure::Usage => f.write_str(USAGE),
            Failure::Io(error) => write!(f, "ppmd7z: {error}"),
            Failure::Archive(why) => write!(f, "ppmd7z: {why}"),
        }
    }
}

fn pack(from: &OsString, to: &OsString, order: u32, megabytes: u32) -> Result<(), Failure> {
    let Some(memory) = megabytes.checked_mul(1 << 20) else {
        return Err(Failure::Usage);
    };
    let mut model = match Model::new(order, memory) {
        Ok(model) => model,
        Err(Error::Room) => return Err(Failure::Archive(NO_ROOM)),
        Err(_) => return Err(Failure::Usage),
    };
    let mut input = File::open(from)?;
    let mut output = File::create_new(to)?;
    let name = Path::new(from).file_name().unwrap_or_default();
    let name = name.to_string_lossy();
    let done = write_archive(&mut model, &mut input, &mut output, &name, order, memory);
    keep_if(done, &output, to)
}

fn unpack(from: &OsString, to: &OsString) -> Result<(), Failure> {
    let mut input = File::open(from)?;
    let entry = archive::read(&mut input)?;
    let mut output = File::create_new(to)?;
    let done = write_data(&mut input, &entry, &mut output);
    keep_if(done, &output, to)
}

/// Removes a file that wasn't finished.
fn keep_if(done: Result<(), Failure>, file: &File, path: &OsString) -> Result<(), Failure> {
    // A disk on the network may say only now that it is full. Dropping the file would ignore that.
    let done = done.and_then(|()| file.sync_all().map_err(Failure::Io));
    if done.is_err() {
        let _ = fs::remove_file(path);
    }
    done
}

fn write_archive(
    model: &mut Model,
    input: &mut File,
    output: &mut File,
    name: &str,
    order: u32,
    memory: u32,
) -> Result<(), Failure> {
    // The start says where the header is, which isn't known yet.
    output.write_all(&[0; archive::START])?;
    let mut entry = Entry {
        order,
        memory,
        size: 0,
        crc: None,
        at: archive::START as u64,
        packed: 0,
    };
    let mut crc = Crc32::new();
    let mut encoder = model.encoder();
    let mut chunk = vec![0; CHUNK];
    loop {
        let count = match input.read(&mut chunk) {
            Ok(0) => break,
            Ok(count) => count,
            Err(error) if error.kind() == ErrorKind::Interrupted => continue,
            Err(error) => return Err(Failure::Io(error)),
        };
        crc.update(&chunk[..count]);
        entry.size += count as u64;
        encoder.write(&chunk[..count]);
        let part = encoder.take();
        entry.packed += part.len() as u64;
        output.write_all(&part)?;
    }
    if entry.size != 0 {
        let part = encoder.finish();
        entry.packed += part.len() as u64;
        output.write_all(&part)?;
    }
    entry.crc = Some(crc.value());
    let header = archive::header(&entry, name);
    output.write_all(&header)?;
    output.seek(SeekFrom::Start(0))?;
    output.write_all(&archive::start(entry.packed, &header))?;
    Ok(())
}

fn write_data(input: &mut File, entry: &Entry, output: &mut File) -> Result<(), Failure> {
    if entry.size == 0 {
        return Ok(());
    }
    let mut model = match Model::new(entry.order, entry.memory) {
        Ok(model) => model,
        Err(Error::Room) => return Err(Failure::Archive(NO_ROOM)),
        Err(Error::Memory) if entry.memory > MAX_MEMORY => {
            return Err(Failure::Archive(
                "the archive needs more memory than this program can use",
            ));
        }
        Err(_) => return Err(Failure::Archive(DAMAGED)),
    };
    input.seek(SeekFrom::Start(entry.at))?;
    let packed = archive::take(input, entry.packed)?;
    let Ok(mut decoder) = model.decoder(&packed) else {
        return Err(Failure::Archive(DAMAGED));
    };
    let mut crc = Crc32::new();
    let mut chunk = vec![0; CHUNK];
    let mut left = entry.size;
    while left != 0 {
        let part = left.min(CHUNK as u64) as usize;
        match decoder.read(&mut chunk[..part]) {
            Ok(count) if count == part => {}
            _ => return Err(Failure::Archive(DAMAGED)),
        }
        crc.update(&chunk[..part]);
        output.write_all(&chunk[..part])?;
        left -= part as u64;
    }
    if !decoder.is_finished() || entry.crc.is_some_and(|sum| sum != crc.value()) {
        return Err(Failure::Archive(DAMAGED));
    }
    Ok(())
}

const DAMAGED: &str = "the archive is damaged";
const NO_ROOM: &str = "there isn't enough memory for the model";
