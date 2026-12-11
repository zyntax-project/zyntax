//! `..` of a dynamic value and an integer, or the `tostring` of one, is
//! one call that joins the string to the digits. The output is what the
//! reference implementation prints, a metamethod's operands included: a
//! number for `a .. n` and its text for `a .. tostring(n)`.

use std::path::Path;
use std::process::Command;

#[test]
fn a_string_joined_to_an_integer_answers_as_the_two_texts_do() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let output = Command::new(env!("CARGO_BIN_EXE_zylua"))
        .arg("run")
        .arg(dir.join("concat_with_int.lua"))
        .output()
        .expect("zylua starts");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let expected = std::fs::read_to_string(dir.join("concat_with_int.expected")).unwrap();
    assert_eq!(String::from_utf8_lossy(&output.stdout), expected);
}
