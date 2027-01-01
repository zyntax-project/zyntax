//! Executables that carry a program for the runtime in them.
//!
//! The running executable is copied and the program's image put after its
//! last byte, followed by a trailer that says how long the image is. At
//! start a runtime looks for the trailer at the end of its own file, and
//! with one runs that program instead of reading a command line.

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

/// Closes an executable that carries a program.
const MAGIC: &[u8; 8] = b"ZYNTEXE1";
/// The image's length, then the magic.
const TRAILER_LEN: usize = 8 + MAGIC.len();

/// Why an executable was not written or its program not read.
#[derive(Debug, thiserror::Error)]
pub enum ExecutableError {
    #[error("cannot read the running executable: {0}")]
    Runtime(io::Error),
    #[error("cannot write {}: {error}", .path.display())]
    Output { path: PathBuf, error: io::Error },
    #[error("{} is the running executable", .0.display())]
    Itself(PathBuf),
    #[error("the program in this executable is damaged: {0}")]
    Damaged(&'static str),
}

/// The running executable's file. Linux names it even when its path has
/// been replaced since the process started.
fn running() -> io::Result<File> {
    #[cfg(target_os = "linux")]
    if let Ok(file) = File::open("/proc/self/exe") {
        return Ok(file);
    }
    File::open(std::env::current_exe()?)
}

/// Write to `output` an executable that runs the program `image` holds:
/// this one, with the image after it. `output` is replaced whole or left
/// as it was.
pub fn write_executable(image: &[u8], output: &Path) -> Result<(), ExecutableError> {
    let runtime = running().map_err(ExecutableError::Runtime)?;
    let itself = std::env::current_exe().and_then(|path| path.canonicalize());
    if let (Ok(itself), Ok(output_path)) = (itself, output.canonicalize())
        && itself == output_path
    {
        return Err(ExecutableError::Itself(output.to_path_buf()));
    }
    append(runtime, image, output).map_err(|error| ExecutableError::Output {
        path: output.to_path_buf(),
        error,
    })
}

fn append(mut runtime: File, image: &[u8], output: &Path) -> io::Result<()> {
    let permissions = runtime.metadata()?.permissions();
    let directory = match output.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    };
    // A file of its own, moved into place: a copy written over an
    // executable that runs, or ran, would change what is mapped.
    let mut file = tempfile::Builder::new()
        .prefix(".zyntax-build-")
        .tempfile_in(directory)?;
    io::copy(&mut runtime, file.as_file_mut())?;
    file.write_all(image)?;
    file.write_all(&(image.len() as u64).to_le_bytes())?;
    file.write_all(MAGIC)?;
    file.flush()?;
    file.as_file().set_permissions(writable(permissions))?;
    file.persist(output).map_err(|e| e.error)?;
    Ok(())
}

/// `permissions` with the owner allowed to write, so a runtime installed
/// read-only builds programs their owner can replace.
#[cfg(unix)]
fn writable(mut permissions: std::fs::Permissions) -> std::fs::Permissions {
    use std::os::unix::fs::PermissionsExt;
    permissions.set_mode(permissions.mode() | 0o200);
    permissions
}

#[cfg(not(unix))]
fn writable(mut permissions: std::fs::Permissions) -> std::fs::Permissions {
    permissions.set_readonly(false);
    permissions
}

/// The program image the running executable carries, or `None` when it is
/// the runtime alone. Held for the rest of the process.
pub fn attached_program() -> Result<Option<&'static [u8]>, ExecutableError> {
    // A file that cannot be read cannot be told from the runtime alone.
    let Ok(mut file) = running() else {
        return Ok(None);
    };
    attached_to(&mut file).map(|image| image.map(|bytes| &*bytes.leak()))
}

fn attached_to(file: &mut File) -> Result<Option<Vec<u8>>, ExecutableError> {
    let Ok(size) = file.seek(SeekFrom::End(0)) else {
        return Ok(None);
    };
    let Some(image_end) = size.checked_sub(TRAILER_LEN as u64) else {
        return Ok(None);
    };
    let mut trailer = [0; TRAILER_LEN];
    file.seek(SeekFrom::Start(image_end))
        .and_then(|_| file.read_exact(&mut trailer))
        .map_err(ExecutableError::Runtime)?;
    let (length, magic) = trailer.split_at(8);
    if magic != MAGIC {
        return Ok(None);
    }
    let length = u64::from_le_bytes(length.try_into().expect("eight bytes of the trailer"));
    let start = image_end
        .checked_sub(length)
        .ok_or(ExecutableError::Damaged("its length is wrong"))?;
    let mut image = Vec::new();
    image
        .try_reserve_exact(length as usize)
        .map_err(|_| ExecutableError::Damaged("its length is wrong"))?;
    file.seek(SeekFrom::Start(start))
        .and_then(|_| file.take(length).read_to_end(&mut image))
        .map_err(ExecutableError::Runtime)?;
    if image.len() as u64 != length {
        return Err(ExecutableError::Damaged("it is cut short"));
    }
    Ok(Some(image))
}

/// Where a program built from `source` goes when nothing says: the
/// current directory, under the source's name without its extension and
/// with the platform's for executables. `None` when that leaves the
/// source's own name, or no name at all.
pub fn default_output(source: &Path) -> Option<PathBuf> {
    let mut name = source.file_stem()?.to_os_string();
    name.push(std::env::consts::EXE_SUFFIX);
    (source.file_name() != Some(name.as_os_str())).then(|| PathBuf::from(name))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn executable_of(runtime: &[u8], image: &[u8], directory: &Path) -> PathBuf {
        let source = directory.join("runtime");
        std::fs::write(&source, runtime).unwrap();
        let output = directory.join("program");
        append(File::open(&source).unwrap(), image, &output).unwrap();
        output
    }

    #[test]
    fn an_executable_carries_its_image() {
        let directory = tempfile::tempdir().unwrap();
        for image in [&b"the image"[..], b""] {
            let output = executable_of(b"runtime bytes", image, directory.path());
            let bytes = std::fs::read(&output).unwrap();
            assert!(bytes.starts_with(b"runtime bytes"));
            let attached = attached_to(&mut File::open(&output).unwrap()).unwrap();
            assert_eq!(attached.as_deref(), Some(image));
        }
    }

    #[test]
    fn a_plain_executable_carries_none() {
        let directory = tempfile::tempdir().unwrap();
        for contents in [
            &b"short"[..],
            b"",
            b"longer than a trailer is, by some bytes",
        ] {
            let path = directory.path().join("plain");
            std::fs::write(&path, contents).unwrap();
            let attached = attached_to(&mut File::open(&path).unwrap()).unwrap();
            assert_eq!(attached, None);
        }
    }

    #[test]
    fn a_length_past_the_start_is_refused() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("damaged");
        let mut bytes = b"runtime".to_vec();
        bytes.extend_from_slice(&u64::MAX.to_le_bytes());
        bytes.extend_from_slice(MAGIC);
        std::fs::write(&path, bytes).unwrap();
        assert!(matches!(
            attached_to(&mut File::open(&path).unwrap()),
            Err(ExecutableError::Damaged(_))
        ));
    }

    #[cfg(unix)]
    #[test]
    fn a_built_program_runs_and_can_be_replaced() {
        use std::os::unix::fs::PermissionsExt;
        let directory = tempfile::tempdir().unwrap();
        let source = directory.path().join("runtime");
        std::fs::write(&source, b"runtime").unwrap();
        std::fs::set_permissions(&source, std::fs::Permissions::from_mode(0o555)).unwrap();
        let output = directory.path().join("program");
        append(File::open(&source).unwrap(), b"first", &output).unwrap();
        append(File::open(&source).unwrap(), b"second", &output).unwrap();
        let mode = std::fs::metadata(&output).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o755);
        let attached = attached_to(&mut File::open(&output).unwrap()).unwrap();
        assert_eq!(attached.as_deref(), Some(&b"second"[..]));
    }

    #[test]
    fn a_program_is_named_after_its_source() {
        let named = |source: &str| default_output(Path::new(source));
        let exe = |name: &str| PathBuf::from(format!("{name}{}", std::env::consts::EXE_SUFFIX));
        assert_eq!(named("src/hello.lua"), Some(exe("hello")));
        assert_eq!(named("a.b.py"), Some(exe("a.b")));
        #[cfg(unix)]
        assert_eq!(named("hello"), None);
        assert_eq!(named(".."), None);
    }
}
