//! A wrapper around the link step of a Linux executable that leaves the
//! relative relocations of LLVM's read-only data to the runtime. It runs
//! the command it is given. When that is a link, it then reorders the
//! output's packed relocation table, so that the entries between
//! `RELRO_START` and `RELRO_END` come last, and shortens the size the
//! loader reads to exclude them. The two words the linker script reserves
//! ahead of `RELRO_START` tell the runtime where the entries it has to
//! apply are linked, and their size in bytes.
//! An output that is not laid out so is left as the linker wrote it.
//! Built by `zrtl_native::build::emit_deferred_initializers` with the
//! build's own `rustc`, and named to the compiler driver with `-wrapper`.

use std::ffi::{OsStr, OsString};
use std::fs::File;
use std::io;
use std::ops::Range;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::process::{Command, exit};

/// The symbols the linker script puts around LLVM's read-only data.
const RELRO_START: &[u8] = b"__zyntax_llvm_relro_start";
const RELRO_END: &[u8] = b"__zyntax_llvm_relro_end";

const SHT_PROGBITS: u32 = 1;
const SHT_SYMTAB: u32 = 2;
const SHT_DYNAMIC: u32 = 6;
const SHT_RELR: u32 = 19;
const DT_RELRSZ: u64 = 35;
const SYMBOL_BYTES: usize = 24;
/// The size of the two words ahead of `RELRO_START`.
const NOTE_BYTES: u64 = 16;

fn main() {
    let args: Vec<OsString> = std::env::args_os().skip(1).collect();
    let Some((program, rest)) = args.split_first() else {
        eprintln!("zyntax-link: no command given");
        exit(1);
    };
    let status = match Command::new(program).args(rest).status() {
        Ok(status) => status,
        Err(e) => {
            eprintln!(
                "zyntax-link: cannot run {}: {e}",
                Path::new(program).display()
            );
            exit(1);
        }
    };
    if !status.success() {
        exit(status.code().unwrap_or(1));
    }
    let Some(out) = link_output(program, rest) else {
        return;
    };
    if let Err(e) = defer_relocations(&out) {
        eprintln!("zyntax-link: {}: {e}", out.display());
        exit(1);
    }
}

/// The file a command of the compiler driver links, when it is a link.
fn link_output(program: &OsStr, args: &[OsString]) -> Option<PathBuf> {
    if Path::new(program).file_stem()? != "collect2" {
        return None;
    }
    args.windows(2)
        .find(|pair| pair[0] == "-o")
        .map(|pair| PathBuf::from(&pair[1]))
}

struct Section {
    kind: u32,
    address: u64,
    offset: u64,
    size: usize,
    link: usize,
}

fn u16_at(bytes: &[u8], at: usize) -> Option<usize> {
    Some(u16::from_le_bytes(bytes.get(at..at + 2)?.try_into().ok()?) as usize)
}

fn u32_at(bytes: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?))
}

fn u64_at(bytes: &[u8], at: usize) -> Option<u64> {
    Some(u64::from_le_bytes(bytes.get(at..at + 8)?.try_into().ok()?))
}

fn read(file: &File, offset: u64, len: usize) -> io::Result<Vec<u8>> {
    let mut bytes = vec![0; len];
    file.read_exact_at(&mut bytes, offset)?;
    Ok(bytes)
}

/// Move the relocations of LLVM's read-only data in the 64-bit
/// little-endian executable at `path` behind the part of the table the
/// loader applies. False when the file is no such executable or its
/// layout is not the one described above.
fn defer_relocations(path: &Path) -> io::Result<bool> {
    let file = File::options().read(true).write(true).open(path)?;
    if file.metadata()?.len() < 64 {
        return Ok(false);
    }
    let header = read(&file, 0, 64)?;
    if !header.starts_with(b"\x7fELF\x02\x01") {
        return Ok(false);
    }
    let Some(sections) = sections(&file, &header)? else {
        return Ok(false);
    };
    let find = |kind| sections.iter().find(|section| section.kind == kind);
    let (Some(symbols), Some(table), Some(dynamic)) =
        (find(SHT_SYMTAB), find(SHT_RELR), find(SHT_DYNAMIC))
    else {
        return Ok(false);
    };
    let Some(names) = sections.get(symbols.link) else {
        return Ok(false);
    };
    let Some(range) = llvm_range(
        &read(&file, symbols.offset, symbols.size)?,
        &read(&file, names.offset, names.size)?,
    ) else {
        return Ok(false);
    };

    let Some(note_at) = sections
        .iter()
        .filter(|section| section.kind == SHT_PROGBITS)
        .find_map(|section| {
            let at = range.start.checked_sub(section.address + NOTE_BYTES)?;
            (at + NOTE_BYTES <= section.size as u64).then_some(section.offset + at)
        })
    else {
        return Ok(false);
    };

    // The loader reads the table's size from the dynamic section.
    let entries = read(&file, dynamic.offset, dynamic.size)?;
    let Some(size_at) = (0..entries.len() / 16)
        .map(|i| i * 16)
        .find(|&at| u64_at(&entries, at) == Some(DT_RELRSZ))
        .map(|at| at + 8)
    else {
        return Ok(false);
    };
    if u64_at(&entries, size_at) != Some(table.size as u64) {
        return Ok(false);
    }

    let words: Vec<u64> = read(&file, table.offset, table.size)?
        .chunks_exact(8)
        .filter_map(|word| u64_at(word, 0))
        .collect();
    let Some((kept, deferred)) = split_table(&words, &range) else {
        return Ok(false);
    };
    if deferred.is_empty() {
        return Ok(false);
    }
    let reordered: Vec<u8> = kept
        .iter()
        .chain(&deferred)
        .flat_map(|word| word.to_le_bytes())
        .collect();
    file.write_all_at(&reordered, table.offset)?;
    let applied = (kept.len() * 8) as u64;
    file.write_all_at(&applied.to_le_bytes(), dynamic.offset + size_at as u64)?;
    let mut note = (table.address + applied).to_le_bytes().to_vec();
    note.extend(((deferred.len() * 8) as u64).to_le_bytes());
    file.write_all_at(&note, note_at)?;
    Ok(true)
}

/// The section headers of `file`.
fn sections(file: &File, header: &[u8]) -> io::Result<Option<Vec<Section>>> {
    let (Some(offset), Some(entry), Some(count)) = (
        u64_at(header, 0x28),
        u16_at(header, 0x3a),
        u16_at(header, 0x3c),
    ) else {
        return Ok(None);
    };
    if offset == 0 || entry < 64 {
        return Ok(None);
    }
    let bytes = read(file, offset, entry * count)?;
    Ok(bytes
        .chunks_exact(entry)
        .map(|section| {
            Some(Section {
                kind: u32_at(section, 0x04)?,
                address: u64_at(section, 0x10)?,
                offset: u64_at(section, 0x18)?,
                size: u64_at(section, 0x20)? as usize,
                link: u32_at(section, 0x28)? as usize,
            })
        })
        .collect())
}

/// The addresses between the two symbols of the linker script.
fn llvm_range(symbols: &[u8], names: &[u8]) -> Option<Range<u64>> {
    let address_of = |wanted: &[u8]| {
        symbols.chunks_exact(SYMBOL_BYTES).find_map(|symbol| {
            let name = names.get(u32_at(symbol, 0)? as usize..)?;
            let named = name.starts_with(wanted) && name.get(wanted.len()) == Some(&0);
            if named { u64_at(symbol, 8) } else { None }
        })
    };
    Some(address_of(RELRO_START)?..address_of(RELRO_END)?)
}

/// A packed relative relocation table split into the words that relocate
/// nothing in `range` and those that relocate nothing outside it. An even
/// word names one address, and each odd word after it is a bitmap of the
/// 63 words that follow; such a run is kept whole. `None` when a run
/// crosses an end of `range`.
fn split_table(words: &[u64], range: &Range<u64>) -> Option<(Vec<u64>, Vec<u64>)> {
    let (mut kept, mut deferred) = (Vec::new(), Vec::new());
    let mut at = 0;
    while at < words.len() {
        let first = words[at];
        if first & 1 != 0 {
            return None;
        }
        let bitmaps = words[at + 1..].iter().take_while(|&&w| w & 1 != 0).count();
        let run = &words[at..at + 1 + bitmaps];
        let last = run[1..]
            .iter()
            .enumerate()
            .rev()
            .find(|&(_, &bitmap)| bitmap > 1)
            .map_or(first, |(i, &bitmap)| {
                let highest = 63 - u64::from(bitmap.leading_zeros());
                first + (i as u64 * 63 + highest) * 8
            });
        if range.contains(&first) && range.contains(&last) {
            deferred.extend_from_slice(run);
        } else if last < range.start || first >= range.end {
            kept.extend_from_slice(run);
        } else {
            return None;
        }
        at += run.len();
    }
    Some((kept, deferred))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_table_splits_into_whole_runs() {
        // 0x1000, 0x1008 and 0x1200; then 0x3000 to 0x3010; then 0x5000.
        let words = [0x1000, 0b11, 0b11, 0x3000, 0b111, 0x5000, 1];
        let (kept, deferred) = split_table(&words, &(0x3000..0x3018)).unwrap();
        assert_eq!(kept, [0x1000, 0b11, 0b11, 0x5000, 1]);
        assert_eq!(deferred, [0x3000, 0b111]);
    }

    #[test]
    fn a_run_across_an_end_of_the_range_is_not_split() {
        // The run relocates 0x1000, 0x1008 and 0x1200.
        let words = [0x1000, 0b11, 0b11];
        assert!(split_table(&words, &(0x1000..0x1208)).is_some());
        assert!(split_table(&words, &(0x1000..0x1200)).is_none());
        assert!(split_table(&words, &(0x1008..0x2000)).is_none());
        // A bitmap with no address before it.
        assert!(split_table(&[0b11], &(0..0x1000)).is_none());
    }

    #[test]
    fn only_a_link_has_an_output() {
        let args: Vec<OsString> = ["a.o", "-o", "a"].map(OsString::from).to_vec();
        let out = link_output(OsStr::new("/usr/libexec/gcc/collect2"), &args);
        assert_eq!(out, Some(PathBuf::from("a")));
        assert_eq!(link_output(OsStr::new("/usr/libexec/gcc/cc1"), &args), None);
    }
}
