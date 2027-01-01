//! Executables `zylua build` writes do what `zylua run` does with the
//! same file, from wherever they are started.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

const SHAPES: &str = r#"
local shapes = {}
function shapes.area(w, h) return w * h end
return shapes
"#;

/// Requires a file, reads its arguments and its input, compiles more of
/// itself, and ends with a status of its own.
const PROGRAM: &str = r##"
local shapes = require("shapes")
print(shapes.area(3, 4), arg[1], select("#", ...), ...)
print("read " .. io.read("l"), io.read("n"))
local product = load("local a, b = ... return a * b + #arg")
print(product(6, 7))
print(load(string.dump(function(n) return n + 1 end))(41))
local t, sum = {}, 0.0
for i = 1, 2000 do t[#t + 1] = i % 7 end
for _, v in ipairs(t) do sum = sum + v / 2 end
print(#t, sum, table.concat(t, ",", 1, 8))
print(select(2, pcall(error, { code = 5 })).code)
io.stderr:write("to stderr\n")
os.exit(3)
"##;

const PROGRAM_PRINTS: &str = "12\tone\t2\tone\ttwo words
read a line\t12.5
44
42
2000\t3000.0\t1,2,3,4,5,6,0,1
5
";

/// A directory of sources and the executables built from them.
struct Project {
    root: PathBuf,
}

impl Project {
    fn new(name: &str, files: &[(&str, &str)]) -> Self {
        let root = std::env::temp_dir().join(format!("zylua-built-{name}-{}", std::process::id()));
        std::fs::create_dir_all(root.join("elsewhere")).expect("a directory for the program");
        for (file, text) in files {
            std::fs::write(root.join(file), text).expect("a source is written");
        }
        Self { root }
    }

    /// `program` from `directory`, without the environment's overrides.
    fn start(
        &self,
        program: &Path,
        directory: &str,
        args: &[&str],
        envs: &[(&str, &str)],
        input: &str,
    ) -> Output {
        let mut command = Command::new(program);
        for (key, _) in std::env::vars_os() {
            let name = key.to_string_lossy();
            if name.starts_with("ZYNTAX_") || name.starts_with("ZYLUA_") {
                command.env_remove(&key);
            }
        }
        let mut child = command
            .current_dir(self.root.join(directory))
            .args(args)
            .envs(envs.iter().copied())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("the program starts");
        // A program that reads nothing may be gone before this.
        let _ = child.stdin.take().unwrap().write_all(input.as_bytes());
        child.wait_with_output().expect("the program ends")
    }

    fn zylua(&self, args: &[&str], input: &str) -> Output {
        let zylua = Path::new(env!("CARGO_BIN_EXE_zylua"));
        self.start(zylua, "", args, &[], input)
    }

    /// The executable built from `source`.
    fn build(&self, source: &str) -> PathBuf {
        let output = format!("elsewhere/{source}.out");
        let built = self.zylua(&["build", source, "-o", &output], "");
        assert!(built.status.success(), "{}", shown(&built));
        assert!(built.stdout.is_empty(), "{}", shown(&built));
        self.root.join(output)
    }
}

impl Drop for Project {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

fn shown(output: &Output) -> String {
    format!(
        "{:?}\nstdout: {}\nstderr: {}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

#[test]
fn a_built_program_does_what_its_run_does() {
    let project = Project::new("same", &[("program.lua", PROGRAM), ("shapes.lua", SHAPES)]);
    let (args, input) = (["one", "two words"], "a line\n12.5\n");
    let run = project.zylua(&["run", "program.lua", args[0], args[1]], input);
    assert_eq!(
        String::from_utf8_lossy(&run.stdout),
        PROGRAM_PRINTS,
        "{}",
        shown(&run)
    );
    let program = project.build("program.lua");
    // What it was built from is not needed.
    for source in ["program.lua", "shapes.lua"] {
        std::fs::remove_file(project.root.join(source)).unwrap();
    }
    let built = project.start(&program, "elsewhere", &args, &[], input);
    assert_eq!(
        String::from_utf8_lossy(&built.stdout),
        PROGRAM_PRINTS,
        "{}",
        shown(&built)
    );
    assert_eq!(built.status.code(), Some(3), "{}", shown(&built));
    assert_eq!(built.stderr, run.stderr, "{}", shown(&built));
}

#[test]
fn an_uncaught_error_reads_as_in_a_run() {
    let source = "local function check(v)\n  if not v then error('nothing to check') end\nend\n\
                  print('before')\ncheck(false)\n";
    let project = Project::new("uncaught", &[("fails.lua", source)]);
    let run = project.zylua(&["run", "fails.lua"], "");
    let program = project.build("fails.lua");
    let built = project.start(&program, "elsewhere", &[], &[], "");
    for output in [&run, &built] {
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("fails.lua:2: nothing to check"),
            "{}",
            shown(output)
        );
        assert_eq!(output.stdout, b"before\n", "{}", shown(output));
        assert_eq!(output.status.code(), Some(1), "{}", shown(output));
    }
    assert_eq!(built.stderr, run.stderr);
}

/// A program of loops, closures, tables and strings, with no input.
const WORK: &str = r#"
local function counter()
  local n = 0
  return function(by) n = n + by; return n end
end
local count, words = counter(), {}
for i = 1, 3000 do
  count(i % 5)
  words[i % 10 + 1] = "w" .. i
end
local m = setmetatable({}, { __index = function(_, k) return k .. "!" end })
print(count(0), table.concat(words, " "), m.key, 7 // 2, 7 / 2)
"#;

const WORK_PRINTS: &str =
    "6000\tw3000 w2991 w2992 w2993 w2994 w2995 w2996 w2997 w2998 w2999\tkey!\t3\t3.5\n";

#[test]
fn a_built_program_runs_the_code_it_carries() {
    let project = Project::new("code", &[("work.lua", WORK)]);
    let program = project.build("work.lua");
    let traced = [
        ("ZYNTAX_TRACE_PORTABLE", "1"),
        ("ZYNTAX_TRACE_LOWER_PHASES", "1"),
    ];
    let mut ladders = vec![traced.to_vec()];
    if cfg!(feature = "llvm-backend") {
        ladders.push([&traced[..], &[("ZYLUA_LLVM", "1")]].concat());
    }
    for envs in ladders {
        let output = project.start(&program, "elsewhere", &[], &envs, "");
        assert_eq!(
            String::from_utf8_lossy(&output.stdout),
            WORK_PRINTS,
            "{}",
            shown(&output)
        );
        assert!(output.status.success(), "{}", shown(&output));
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains("[portable] placed"), "{stderr}");
        assert!(stderr.contains("[ZYLUA] load"), "{stderr}");
        for absent in ["[ZYLUA] parse", "[COMPILE] lower", "no machine code"] {
            assert!(!stderr.contains(absent), "{absent}: {stderr}");
        }
    }
    // Without its machine code it is compiled from the HIR it carries.
    let output = project.start(
        &program,
        "elsewhere",
        &[],
        &[("ZYNTAX_DISABLE_PORTABLE_CODE", "1")],
        "",
    );
    assert_eq!(
        String::from_utf8_lossy(&output.stdout),
        WORK_PRINTS,
        "{}",
        shown(&output)
    );
}

#[test]
fn a_loaded_chunk_calls_what_the_program_put_in_the_library() {
    let source = "math.sqrt = function(x) return x + 1 end\n\
                  string.upper = function(x) return 'U' .. x end\n\
                  print(load(\"return math.sqrt(9), string.upper('c'), math.floor(1.5)\")())\n";
    let project = Project::new("replaced", &[("replaced.lua", source)]);
    let program = project.build("replaced.lua");
    let built = project.start(&program, "elsewhere", &[], &[], "");
    assert_eq!(
        String::from_utf8_lossy(&built.stdout),
        "10\tUc\t1\n",
        "{}",
        shown(&built)
    );
}

/// An object whose last use is over is finalized by the next collection,
/// the program's own or one a loop's allocation starts.
#[test]
fn a_built_program_sees_its_objects_die() {
    let source = r#"
local died = {}
local mt = { __gc = function(o) died[#died + 1] = o.name end }
local u = setmetatable({ name = "loop" }, mt)
for i = 1, 20000000 do
  u = {}
  if died[1] then break end
end
print(died[1])
local function build(name)
  local o = setmetatable({ name = name, n = 0 }, mt)
  o.n = o.n + 1
  return o.n
end
build("call")
collectgarbage()
print(died[2])
"#;
    let project = Project::new("deaths", &[("deaths.lua", source)]);
    let program = project.build("deaths.lua");
    let traced = [("ZYNTAX_TRACE_PORTABLE", "1")];
    let built = project.start(&program, "elsewhere", &[], &traced, "");
    assert_eq!(
        String::from_utf8_lossy(&built.stdout),
        "loop\ncall\n",
        "{}",
        shown(&built)
    );
    // The library still comes compiled.
    let stderr = String::from_utf8_lossy(&built.stderr);
    assert!(stderr.contains("[portable] placed"), "{stderr}");
}

#[test]
fn a_damaged_program_says_so() {
    let project = Project::new("damaged", &[("work.lua", WORK)]);
    let program = project.build("work.lua");
    let mut bytes = std::fs::read(&program).unwrap();
    let at = bytes.len() - 64;
    bytes[at] ^= 0xff;
    let damaged = program.with_extension("damaged");
    std::fs::copy(&program, &damaged).unwrap();
    std::fs::write(&damaged, bytes).unwrap();
    let output = project.start(&damaged, "elsewhere", &[], &[], "");
    assert_eq!(output.status.code(), Some(4), "{}", shown(&output));
    assert!(output.stdout.is_empty(), "{}", shown(&output));
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("damaged"),
        "{}",
        shown(&output)
    );
}

#[test]
fn what_does_not_compile_is_not_built() {
    let project = Project::new(
        "refused",
        &[("bad.lua", "local x = = 1\n"), ("plain", WORK)],
    );
    let run = project.zylua(&["run", "bad.lua"], "");
    let built = project.zylua(&["build", "bad.lua", "-o", "bad"], "");
    assert_eq!(built.stderr, run.stderr, "{}", shown(&built));
    assert_eq!(built.status.code(), Some(1), "{}", shown(&built));
    assert!(!project.root.join("bad").exists());

    // Nor is a source or the runtime written over.
    let unnamed = project.zylua(&["build", "plain"], "");
    if cfg!(unix) {
        assert_eq!(unnamed.status.code(), Some(2), "{}", shown(&unnamed));
        assert_eq!(
            std::fs::read_to_string(project.root.join("plain")).unwrap(),
            WORK
        );
    }
    let itself = project.zylua(&["build", "plain", "-o", env!("CARGO_BIN_EXE_zylua")], "");
    assert_eq!(itself.status.code(), Some(2), "{}", shown(&itself));
}
