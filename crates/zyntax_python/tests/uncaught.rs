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

#[test]
fn an_int_past_64_bits_says_how_to_have_wider_ones() {
    for (name, source, said) in [
        (
            "computed",
            "n = 1\nfor i in range(100):\n    n *= 2\nprint(n)\n",
            "OverflowError",
        ),
        (
            "constant",
            "x = 2**62\nfor i in range(3):\n    x = x + x\nprint(x)\n",
            "OverflowError",
        ),
        ("text", "print(int(\"1\" + \"0\" * 30))\n", "OverflowError"),
    ] {
        past_64_bits(name, source, said);
    }
}

fn past_64_bits(name: &str, source: &str, said: &str) {
    let path = std::env::temp_dir().join(format!("zypy-overflow-{name}-{}.py", std::process::id()));
    std::fs::write(&path, source).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_zypy"))
        .arg("run")
        .arg(&path)
        .output()
        .unwrap();
    let _ = std::fs::remove_file(&path);
    assert!(!out.status.success());
    assert_eq!(String::from_utf8_lossy(&out.stdout), "");
    let shown = String::from_utf8_lossy(&out.stderr);
    assert!(shown.contains(said), "{shown}");
    assert!(shown.contains("# zypy: bigint"), "{shown}");
}

/// An operation that always fails is no reason not to run the program: it
/// raises where it stands, after what comes before it.
#[test]
fn what_always_raises_raises_where_it_runs() {
    for (name, source, said) in [
        (
            "method",
            "print(1)\ndata = bytes([104, 105])\nprint(data.encode())\n",
            "AttributeError: 'bytes' object has no attribute 'encode'",
        ),
        (
            "argument",
            "print(1)\ndata = b\"abc\"\nprint(data.find(\"a\"))\n",
            "TypeError: argument should be integer or bytes-like object, not 'str'",
        ),
        (
            "with",
            "class A:\n    pass\nprint(1)\nwith A() as a:\n    pass\n",
            "TypeError: 'A' object does not support the context manager protocol \
             (missed __exit__ method)",
        ),
    ] {
        let path =
            std::env::temp_dir().join(format!("zypy-raises-{name}-{}.py", std::process::id()));
        std::fs::write(&path, source).expect("the program is written");
        let out = Command::new(env!("CARGO_BIN_EXE_zypy"))
            .arg("run")
            .arg(&path)
            .output()
            .expect("zypy starts");
        let _ = std::fs::remove_file(&path);
        let shown = String::from_utf8_lossy(&out.stderr);
        assert!(shown.contains(said), "{name}: {shown}");
        assert_eq!(String::from_utf8_lossy(&out.stdout), "1\n", "{name}");
        assert_eq!(out.status.code(), Some(1), "{name}");
    }
}
