//! A file can be a named pipe, so each read and write of one is a region.

#[path = "../../test_support/regions.rs"]
mod regions;

use regions::regions;
use zrtl::{string_as_str, string_new};
use zrtl_fs::*;

#[test]
fn a_read_or_a_write_is_a_region() {
    let file = |name: &str| {
        let name = format!("zrtl_fs_regions_{}_{name}", std::process::id());
        std::env::temp_dir().join(name)
    };
    let (here, there) = (file("a"), file("b"));
    let path = string_new(here.to_str().unwrap());
    let other = string_new(there.to_str().unwrap());
    let text = string_new("text");
    unsafe {
        assert_eq!(regions(|| fs_write_file(path, text)), (0, 1));
        assert_eq!(regions(|| fs_append_file(path, text)), (0, 1));
        assert_eq!(regions(|| fs_copy(path, other)), (8, 1));
        let (read, made) = regions(|| fs_read_file(other));
        assert_eq!((string_as_str(read), made), (Some("texttext"), 1));
        let (bytes, made) = regions(|| fs_read_bytes(other));
        assert_eq!((zrtl::array_length(bytes), made), (8, 1));
        assert_eq!(regions(|| fs_write_bytes(path, bytes)), (0, 1));
    }
    let _ = std::fs::remove_file(here);
    let _ = std::fs::remove_file(there);
}
