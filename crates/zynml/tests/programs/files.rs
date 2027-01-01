//! Reading, writing and looking for files.

use crate::prints;

#[test]
fn what_is_written_is_read_back() {
    let dir = tempfile::tempdir().expect("a directory");
    let path = dir.path().join("note.txt");
    let path = path.to_str().expect("a path in UTF-8");
    // As text in the program, where a backslash starts an escape.
    let path = path.replace('\\', "\\\\");
    prints(
        &format!(
            r#"
def main() {{
    let path = "{path}"
    println(file_write(path, "hey"))
    println(file_exists(path))
    if file_exists(path) {{
        println("there")
    }}
    println(file_exists("{path}.none"))
    let text = file_read(path)
    println(f"[{{text:>5}}]")
    println(text == "hey")
}}
"#
        ),
        &["0", "true", "there", "false", "[  hey]", "true"],
    );
}
