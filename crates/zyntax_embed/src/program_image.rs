//! A whole program, compiled ahead of its run.
//!
//! The image holds the optimised HIR of every function the program
//! reaches, those of the libraries it links included, and the machine
//! code compiled from them. The ids in it are the ones the build gave, so
//! the process that loads it must claim them before it makes any of its
//! own. [`TieredRuntime::program_image`](crate::TieredRuntime::program_image)
//! writes one and
//! [`TieredRuntime::load_program_image`](crate::TieredRuntime::load_program_image)
//! makes it the running program.

use serde::{Deserialize, Serialize};
use zyntax_compiler::bytecode::{self, LazyModule};
use zyntax_compiler::hir::HirId;
use zyntax_compiler::portable_code::{ImageBytes, PortableImage};
use zyntax_typed_ast::TypeId;

/// Opens an image. The digit changes when the layout does.
const MAGIC: &[u8; 8] = b"ZYNTIMG1";

/// The magic, the checksum of all that follows it, the compiler the image
/// was made with and the length of the directory.
const HEADER_LEN: usize = CHECKED_FROM + 32 + 4;
/// Where the bytes the checksum covers start.
const CHECKED_FROM: usize = MAGIC.len() + 4;

/// Why an image does not load.
#[derive(Debug, thiserror::Error)]
pub enum ProgramImageError {
    #[error("not a compiled program")]
    NotAnImage,
    #[error("the compiled program was made by another build of this runtime")]
    OtherBuild,
    #[error("the compiled program is damaged: {0}")]
    Damaged(String),
}

/// Which functions of a program an image carries machine code of. The
/// others start where a run starts them, in the interpreter, and are
/// compiled from the image's HIR as they get hot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageCode {
    Whole,
    /// Those of the libraries it links: for a program that sees when its
    /// objects die. A compiled frame may hold an object past its last
    /// use, which the collector then keeps; the interpreter's do not.
    Libraries,
}

/// A run of bytes after the directory.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
struct Extent {
    at: u64,
    len: u64,
}

/// What a library module's ids were shifted by while the program was
/// lowered against it.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct Library {
    pub language: String,
    pub module: String,
    pub id_base: u32,
}

#[derive(Debug, Serialize, Deserialize)]
struct Directory {
    entry: String,
    libraries: Vec<Library>,
    /// The first ids the build had not given out.
    next_hir_id: u32,
    next_type_id: u32,
    /// Whether the runtime reads the bodies themselves, as it does those
    /// of a program with effect handlers or state machines.
    whole_bodies: bool,
    hir: Extent,
    /// The machine code of `hir`, once per way the runtime may ask for it.
    code: Vec<Extent>,
    resources: Vec<(String, Extent)>,
}

/// What an image is written from.
pub(crate) struct Parts<'a> {
    pub entry: &'a str,
    pub libraries: Vec<Library>,
    pub whole_bodies: bool,
    /// The program's module as a split image.
    pub hir: Vec<u8>,
    pub code: Vec<Vec<u8>>,
    /// What the frontend stores beside the program, by name.
    pub resources: &'a [(&'a str, &'a [u8])],
}

impl Parts<'_> {
    /// The image, claiming for it every id given out so far.
    pub(crate) fn encode(self) -> Result<Vec<u8>, String> {
        let mut blobs: Vec<u8> = Vec::new();
        let mut put = |bytes: &[u8]| {
            let at = blobs.len() as u64;
            blobs.extend_from_slice(bytes);
            Extent {
                at,
                len: bytes.len() as u64,
            }
        };
        let directory = Directory {
            entry: self.entry.to_string(),
            libraries: self.libraries,
            next_hir_id: HirId::next_unminted(),
            next_type_id: TypeId::next().as_u32(),
            whole_bodies: self.whole_bodies,
            hir: put(&self.hir),
            code: self.code.iter().map(|code| put(code)).collect(),
            resources: self
                .resources
                .iter()
                .map(|(name, bytes)| (name.to_string(), put(bytes)))
                .collect(),
        };
        let directory = postcard::to_allocvec(&directory).map_err(|e| e.to_string())?;
        let directory_len =
            u32::try_from(directory.len()).map_err(|_| "its directory is too large".to_string())?;

        let mut image = Vec::with_capacity(HEADER_LEN + directory.len() + blobs.len());
        image.extend_from_slice(MAGIC);
        image.extend_from_slice(&[0; 4]);
        image.extend_from_slice(&zyntax_compiler::BUILD_ID_BYTES);
        image.extend_from_slice(&directory_len.to_le_bytes());
        image.extend_from_slice(&directory);
        image.extend_from_slice(&blobs);
        let sum = crc32fast::hash(&image[CHECKED_FROM..]);
        image[MAGIC.len()..CHECKED_FROM].copy_from_slice(&sum.to_le_bytes());
        Ok(image)
    }
}

/// An image read in place.
#[derive(Debug)]
pub struct ProgramImage {
    directory: Directory,
    blobs: &'static [u8],
}

impl ProgramImage {
    /// Check `bytes` and claim the ids in them, which from then on no
    /// module lowered in this process is given. Read an image before
    /// anything is lowered or decoded: ids already given out may be its.
    pub fn read(bytes: &'static [u8]) -> Result<Self, ProgramImageError> {
        if bytes.len() < HEADER_LEN || !bytes.starts_with(MAGIC) {
            return Err(ProgramImageError::NotAnImage);
        }
        let word = |at: usize| {
            u32::from_le_bytes(
                bytes[at..at + 4]
                    .try_into()
                    .expect("four bytes of the header"),
            )
        };
        if crc32fast::hash(&bytes[CHECKED_FROM..]) != word(MAGIC.len()) {
            return Err(ProgramImageError::Damaged(
                "its checksum does not match".into(),
            ));
        }
        if bytes[CHECKED_FROM..CHECKED_FROM + 32] != zyntax_compiler::BUILD_ID_BYTES {
            return Err(ProgramImageError::OtherBuild);
        }
        let blobs_at = HEADER_LEN + word(HEADER_LEN - 4) as usize;
        let directory = bytes
            .get(HEADER_LEN..blobs_at)
            .ok_or_else(|| ProgramImageError::Damaged("its directory is cut short".into()))?;
        let directory: Directory = postcard::from_bytes(directory)
            .map_err(|e| ProgramImageError::Damaged(e.to_string()))?;
        HirId::ensure_counter_above(directory.next_hir_id);
        TypeId::reserve_at_least(directory.next_type_id);
        Ok(Self {
            directory,
            blobs: &bytes[blobs_at..],
        })
    }

    /// The function the program is entered through.
    pub fn entry(&self) -> &str {
        &self.directory.entry
    }

    /// What the frontend stored under `name`.
    pub fn resource(&self, name: &str) -> Result<Option<&'static [u8]>, ProgramImageError> {
        self.directory
            .resources
            .iter()
            .find(|(stored, _)| stored == name)
            .map(|(_, extent)| self.blob(*extent))
            .transpose()
    }

    pub(crate) fn libraries(&self) -> &[Library] {
        &self.directory.libraries
    }

    pub(crate) fn whole_bodies(&self) -> bool {
        self.directory.whole_bodies
    }

    /// The program's module at the ids it was built with, with its
    /// machine code unless `without_code`.
    pub(crate) fn module(&self, without_code: bool) -> Result<LazyModule, ProgramImageError> {
        let hir = self.blob(self.directory.hir)?;
        let module = bytecode::deserialize_module_lazy_at(hir, 0, false)
            .map_err(|e| ProgramImageError::Damaged(e.to_string()))?;
        if !without_code {
            let code = self
                .directory
                .code
                .iter()
                .map(|extent| {
                    PortableImage::new(ImageBytes::Static(self.blob(*extent)?))
                        .map_err(ProgramImageError::Damaged)
                })
                .collect::<Result<Vec<_>, _>>()?;
            module.set_portable_code(code);
        }
        Ok(module)
    }

    fn blob(&self, extent: Extent) -> Result<&'static [u8], ProgramImageError> {
        let range = || {
            let at = usize::try_from(extent.at).ok()?;
            self.blobs
                .get(at..at.checked_add(usize::try_from(extent.len).ok()?)?)
        };
        range().ok_or_else(|| ProgramImageError::Damaged("a part lies outside it".into()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image() -> Vec<u8> {
        Parts {
            entry: "start",
            libraries: Vec::new(),
            whole_bodies: false,
            hir: vec![1, 2, 3],
            code: Vec::new(),
            resources: &[("text", &b"abc"[..]), ("empty", &b""[..])],
        }
        .encode()
        .expect("encodes")
    }

    #[test]
    fn an_image_reads_back() {
        let image = ProgramImage::read(image().leak()).expect("reads");
        assert_eq!(image.entry(), "start");
        assert_eq!(image.resource("text").unwrap(), Some(&b"abc"[..]));
        assert_eq!(image.resource("empty").unwrap(), Some(&b""[..]));
        assert_eq!(image.resource("other").unwrap(), None);
    }

    #[test]
    fn reading_an_image_claims_its_ids() {
        let bytes = image();
        let taken = HirId::new();
        // As if the build had given out ids this process has not.
        let mut directory: Directory = {
            let len = u32::from_le_bytes(bytes[HEADER_LEN - 4..HEADER_LEN].try_into().unwrap());
            postcard::from_bytes(&bytes[HEADER_LEN..HEADER_LEN + len as usize]).unwrap()
        };
        directory.next_hir_id = taken.as_u32() + 1_000_000;
        let body = postcard::to_allocvec(&directory).unwrap();
        let mut moved = bytes[..HEADER_LEN].to_vec();
        moved[HEADER_LEN - 4..].copy_from_slice(&(body.len() as u32).to_le_bytes());
        moved.extend_from_slice(&body);
        let sum = crc32fast::hash(&moved[CHECKED_FROM..]);
        moved[MAGIC.len()..CHECKED_FROM].copy_from_slice(&sum.to_le_bytes());

        ProgramImage::read(moved.leak()).expect("reads");
        assert!(HirId::new().as_u32() > directory.next_hir_id);
    }

    #[test]
    fn a_damaged_image_is_refused() {
        let whole = image();
        for at in MAGIC.len()..whole.len() {
            let mut bytes = whole.clone();
            bytes[at] ^= 0x40;
            assert!(
                matches!(
                    ProgramImage::read(bytes.leak()),
                    Err(ProgramImageError::Damaged(_))
                ),
                "byte {at} changed"
            );
        }
        let short = whole[..whole.len() - 1].to_vec();
        assert!(ProgramImage::read(short.leak()).is_err());
        assert!(matches!(
            ProgramImage::read(b"something else entirely, long enough to hold a header"),
            Err(ProgramImageError::NotAnImage)
        ));
    }

    #[test]
    fn an_image_of_another_build_is_refused() {
        let mut bytes = image();
        bytes[CHECKED_FROM] ^= 1;
        let sum = crc32fast::hash(&bytes[CHECKED_FROM..]);
        bytes[MAGIC.len()..CHECKED_FROM].copy_from_slice(&sum.to_le_bytes());
        assert!(matches!(
            ProgramImage::read(bytes.leak()),
            Err(ProgramImageError::OtherBuild)
        ));
    }
}
