// SPDX-License-Identifier: Apache-2.0

//! As much of the `.7z` format as an archive needs that holds one file, packed with PPMd.
//!
//! The format is described in `7zFormat.txt` of the LZMA SDK. An archive is a start of 32 bytes,
//! the packed data and a header, which has numbers that say what follows. A header can also be
//! compressed or encrypted, and that isn't read here. 7-Zip leaves the header of one file plain.

use crate::Failure;
use crate::crc32::crc32;
use std::fs::File;
use std::io::{ErrorKind, Read, Seek, SeekFrom};

/// The one file of an archive.
pub struct Entry {
    pub order: u32,
    pub memory: u32,
    pub size: u64,
    pub crc: Option<u32>,
    /// Where its packed data starts in the archive, and how long that is.
    pub at: u64,
    pub packed: u64,
}

/// The bytes before the packed data.
pub const START: usize = 32;

/// They begin with this. The last two are the version of the format.
const SIGNATURE: [u8; 8] = [b'7', b'z', 0xbc, 0xaf, 0x27, 0x1c, 0, 4];

/// No header of one file is this long.
const MOST: u64 = 1 << 20;

// What follows in a header.
const END: u8 = 0;
const HEADER: u8 = 1;
const STREAMS: u8 = 4;
const FILES: u8 = 5;
const PACKED: u8 = 6;
const FOLDERS: u8 = 7;
const PARTS: u8 = 8;
const SIZES: u8 = 9;
const SUMS: u8 = 10;
const FOLDER: u8 = 11;
const UNPACKED: u8 = 12;
const COUNTS: u8 = 13;
const EMPTY: u8 = 14;
const EMPTY_FILE: u8 = 15;
const ANTI: u8 = 16;
const NAMES: u8 = 17;
const COMPRESSED: u8 = 23;

/// One coder with five bytes of settings, whose name has three.
const ONE_CODER: [u8; 6] = [1, 0x23, 3, 4, 1, 5];

/// The header for an archive of this one file.
pub fn header(entry: &Entry, name: &str) -> Vec<u8> {
    let mut out = vec![HEADER];
    if entry.size != 0 {
        out.extend_from_slice(&[STREAMS, PACKED, 0, 1, SIZES]);
        push_number(&mut out, entry.packed);
        out.extend_from_slice(&[END, FOLDERS, FOLDER, 1, 0]);
        out.extend_from_slice(&ONE_CODER);
        out.push(entry.order as u8);
        out.extend_from_slice(&entry.memory.to_le_bytes());
        out.push(UNPACKED);
        push_number(&mut out, entry.size);
        // The checksum could be here already, but some programs look for the parts of each folder.
        out.extend_from_slice(&[END, PARTS]);
        if let Some(sum) = entry.crc {
            out.extend_from_slice(&[SUMS, 1]);
            out.extend_from_slice(&sum.to_le_bytes());
        }
        out.extend_from_slice(&[END, END]);
    }
    out.extend_from_slice(&[FILES, 1]);
    if entry.size == 0 {
        out.extend_from_slice(&[EMPTY, 1, 0x80, EMPTY_FILE, 1, 0x80]);
    }
    let mut text = vec![0];
    for unit in name.encode_utf16() {
        text.extend_from_slice(&unit.to_le_bytes());
    }
    text.extend_from_slice(&[0, 0]);
    out.push(NAMES);
    push_number(&mut out, text.len() as u64);
    out.extend_from_slice(&text);
    out.extend_from_slice(&[END, END]);
    out
}

/// The start of an archive that has this much packed data and then this header.
pub fn start(packed: u64, header: &[u8]) -> [u8; START] {
    let mut out = [0; START];
    out[..8].copy_from_slice(&SIGNATURE);
    out[12..20].copy_from_slice(&packed.to_le_bytes());
    out[20..28].copy_from_slice(&(header.len() as u64).to_le_bytes());
    out[28..].copy_from_slice(&crc32(header).to_le_bytes());
    let sum = crc32(&out[12..]);
    out[8..12].copy_from_slice(&sum.to_le_bytes());
    out
}

/// A number takes from 1 to 9 bytes. The first starts with as many ones as there are bytes after
/// it.
fn push_number(out: &mut Vec<u8>, value: u64) {
    let mut more = 0;
    while more < 8 && value >> (7 * (more + 1)) != 0 {
        more += 1;
    }
    let ones = !(0xffu32 >> more) as u8;
    let high = if more < 8 {
        (value >> (8 * more)) as u8
    } else {
        0
    };
    out.push(ones | high);
    let mut i = 0;
    while i < more {
        out.push((value >> (8 * i)) as u8);
        i += 1;
    }
}

const NOT_ONE: Failure =
    Failure::Archive("this isn't an archive of one file that was packed with PPMd");
const CUT: Failure = Failure::Archive("the archive is cut short or damaged");

/// Reads this many bytes, which has to be at most `MOST` or what the file is known to have.
pub fn take(input: &mut File, count: u64) -> Result<Vec<u8>, Failure> {
    let mut out = Vec::new();
    let Ok(Ok(())) = usize::try_from(count).map(|count| out.try_reserve_exact(count)) else {
        return Err(Failure::Archive("there isn't enough memory for the data"));
    };
    out.resize(count as usize, 0);
    match input.read_exact(&mut out) {
        Ok(()) => Ok(out),
        Err(error) if error.kind() == ErrorKind::UnexpectedEof => Err(CUT),
        Err(error) => Err(Failure::Io(error)),
    }
}

/// Finds out what is in an archive.
pub fn read(input: &mut File) -> Result<Entry, Failure> {
    let mut start = Vec::new();
    input.take(START as u64).read_to_end(&mut start)?;
    if start.len() < START || start[..7] != SIGNATURE[..7] {
        return Err(Failure::Archive("this isn't a .7z archive"));
    }
    if crc32(&start[12..]) != u32_at(&start, 8) {
        return Err(CUT);
    }
    let (offset, length) = (u64_at(&start, 12), u64_at(&start, 20));
    if length == 0 || length > MOST {
        return Err(NOT_ONE);
    }
    let Some(place) = offset.checked_add(START as u64) else {
        return Err(CUT);
    };
    input.seek(SeekFrom::Start(place))?;
    let header = take(input, length)?;
    if crc32(&header) != u32_at(&start, 28) {
        return Err(CUT);
    }
    if header[0] == COMPRESSED {
        return Err(Failure::Archive(
            "the archive's header is compressed or encrypted, as it is for more than one file",
        ));
    }
    let entry = Header {
        bytes: &header,
        at: 0,
    }
    .entry()
    .ok_or(NOT_ONE)?;
    match entry.at.checked_add(entry.packed) {
        Some(end) if end <= place => Ok(entry),
        _ => Err(CUT),
    }
}

fn u32_at(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}

fn u64_at(bytes: &[u8], at: usize) -> u64 {
    u32_at(bytes, at) as u64 | (u32_at(bytes, at + 4) as u64) << 32
}

/// What is left of a header. Each of these returns `None` if it has something else than is needed.
struct Header<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Header<'a> {
    fn entry(&mut self) -> Option<Entry> {
        self.expect(&[HEADER])?;
        let mut entry = Entry {
            order: 0,
            memory: 0,
            size: 0,
            crc: None,
            at: START as u64,
            packed: 0,
        };
        let mut next = self.byte()?;
        if next == STREAMS {
            self.streams(&mut entry)?;
            next = self.byte()?;
        }
        if next != FILES || self.number()? != 1 {
            return None;
        }
        // These are names, times and so on. One says that there is no data, and another that this
        // is then an empty file and not a folder.
        let (mut empty, mut file) = (false, false);
        loop {
            let kind = self.byte()?;
            if kind == END {
                break;
            }
            let length = self.number()?;
            let property = self.bytes(length)?;
            // 7-Zip fills gaps with a kind that can have no bytes.
            let set = property.first().is_some_and(|byte| byte & 0x80 != 0);
            if kind == ANTI && set {
                // This one says that a file is to be deleted.
                return None;
            }
            empty |= kind == EMPTY && set;
            file |= kind == EMPTY_FILE && set;
        }
        self.expect(&[END])?;
        if self.at == self.bytes.len() && empty == (entry.packed == 0) && (file || !empty) {
            Some(entry)
        } else {
            None
        }
    }

    fn streams(&mut self, entry: &mut Entry) -> Option<()> {
        self.expect(&[PACKED])?;
        entry.at = entry.at.checked_add(self.number()?)?;
        self.expect(&[1, SIZES])?;
        entry.packed = self.number()?;
        let mut next = self.byte()?;
        if next == SUMS {
            // The packed data's own.
            self.sum()?;
            next = self.byte()?;
        }
        if next != END {
            return None;
        }
        self.expect(&[FOLDERS, FOLDER, 1, 0])?;
        // Some programs write more than five bytes of settings.
        self.expect(&ONE_CODER[..5])?;
        let count = self.number()?;
        let settings = self.bytes(count)?;
        if count < 5 {
            return None;
        }
        entry.order = settings[0] as u32;
        entry.memory = u32_at(settings, 1);
        self.expect(&[UNPACKED])?;
        entry.size = self.number()?;
        next = self.byte()?;
        if next == SUMS {
            entry.crc = Some(self.sum()?);
            next = self.byte()?;
        }
        if next != END {
            return None;
        }
        next = self.byte()?;
        if next == PARTS {
            next = self.byte()?;
            if next == COUNTS {
                self.expect(&[1])?;
                next = self.byte()?;
            }
            if next == SUMS && entry.crc.is_none() {
                entry.crc = Some(self.sum()?);
                next = self.byte()?;
            }
            if next != END {
                return None;
            }
            next = self.byte()?;
        }
        if next == END && entry.size != 0 && entry.packed != 0 {
            Some(())
        } else {
            None
        }
    }

    /// A checksum after a byte that says that there is one.
    fn sum(&mut self) -> Option<u32> {
        self.expect(&[1])?;
        Some(u32_at(self.bytes(4)?, 0))
    }

    fn byte(&mut self) -> Option<u8> {
        let byte = *self.bytes.get(self.at)?;
        self.at += 1;
        Some(byte)
    }

    fn bytes(&mut self, count: u64) -> Option<&'a [u8]> {
        let rest = &self.bytes[self.at..];
        if count > rest.len() as u64 {
            return None;
        }
        self.at += count as usize;
        Some(&rest[..count as usize])
    }

    fn expect(&mut self, bytes: &[u8]) -> Option<()> {
        if self.bytes(bytes.len() as u64)? == bytes {
            Some(())
        } else {
            None
        }
    }

    fn number(&mut self) -> Option<u64> {
        let first = self.byte()?;
        let more = first.leading_ones();
        let mut value = 0;
        let mut i = 0;
        while i < more {
            value |= (self.byte()? as u64) << (8 * i);
            i += 1;
        }
        if more < 7 {
            value |= ((first & 0x7f >> more) as u64) << (8 * more);
        }
        Some(value)
    }
}
