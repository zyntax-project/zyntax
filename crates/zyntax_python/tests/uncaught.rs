//! What a program that ends on an exception writes to stderr.

use std::process::Command;

#[test]
fn an_uncaught_exception_is_shown_by_its_own_str() {
    let dir = std::env::temp_dir().join(format!("zypy-uncaught-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("a directory for the program");
    let program = dir.join("own_str.py");
    // Its `__str__` calls functions that are themselves checked for a
    // pending exception.
    std::fs::write(
        &program,
        "def pad(s):\n\
         \x20   if len(s) > 100:\n\
         \x20       raise ValueError(\"long\")\n\
         \x20   return \"<\" + s + \">\"\n\
         class E(Exception):\n\
         \x20   def __init__(self, x):\n\
         \x20       self.x = x\n\
         \x20   def __str__(self):\n\
         \x20       return pad(self.x) + str(int(\"7\"))\n\
         raise E(\"boom\")\n",
    )
    .expect("the program is written");
    let output = Command::new(env!("CARGO_BIN_EXE_zypy"))
        .arg("run")
        .arg(&program)
        .output()
        .expect("zypy starts");
    let _ = std::fs::remove_dir_all(&dir);
    let shown = String::from_utf8_lossy(&output.stderr);
    assert!(shown.contains("E: <boom>7"), "got: {shown}");
    assert_eq!(output.status.code(), Some(1));
}
