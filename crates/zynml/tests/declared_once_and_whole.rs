//! A name is given to one thing, an impl gives what its trait asks for, and
//! an alias is the type it stands for.

use zynml::{ZynML, ZynMLConfig, ZynMLRuntimeProfile};

fn load(src: &str, profile: ZynMLRuntimeProfile) -> Result<ZynML, String> {
    let mut z = ZynML::with_config(ZynMLConfig {
        runtime_profile: profile,
        ..ZynMLConfig::default()
    })
    .expect("runtime");
    z.load_source(src).map_err(|e| format!("{e:#}"))?;
    Ok(z)
}

const PROFILES: [ZynMLRuntimeProfile; 2] = [
    ZynMLRuntimeProfile::Classic,
    ZynMLRuntimeProfile::TieredDevelopment,
];

fn returns(src: &str, expected: i64) {
    for profile in PROFILES {
        let mut z = load(src, profile).unwrap_or_else(|e| panic!("{e}\n{src}"));
        let got: i64 = z.call_with_result("main").expect("should run");
        assert_eq!(got, expected, "{src}");
    }
}

fn refused(src: &str, says: &str) {
    for profile in PROFILES {
        let err = load(src, profile).err().expect("should be refused");
        assert!(err.contains(says), "expected {says:?} in {err}");
    }
}

#[test]
fn a_function_declared_twice() {
    refused(
        r#"
def f(): i64 { return 1 }
def f(): i64 { return 2 }
def main(): i64 { return f() }
"#,
        "the function 'f' is declared twice",
    );
}

#[test]
fn a_field_declared_twice() {
    refused(
        r#"
struct P { x: i64, x: i64 }
def main(): i64 { return 1 }
"#,
        "the field 'x' is declared twice",
    );
}

#[test]
fn an_impl_that_leaves_a_method_out() {
    refused(
        r#"
trait Shape { def area(self): i64
def sides(self): i64 }
struct Square { s: i64 }
impl Shape for Square { def area(self): i64 { return self.s * self.s } }
def main(): i64 { return 1 }
"#,
        "'Shape' needs a method 'sides'",
    );
}

#[test]
fn an_alias_is_its_target() {
    returns(
        r#"
type Id = i64
type Pair = (Id, Id)
struct Row { id: Id }
def next(a: Id): Id { return a + 1 }
def both(a: Id): Pair { return (a, a + 1) }
def main(): i64 {
    let first: Id = 5
    let (p, q) = both(3)
    let row = Row { id: 9 }
    return next(first) * 1000 + p * 100 + q * 10 + row.id
}
"#,
        6349,
    );
}

#[test]
fn await_outside_an_async_function() {
    refused(
        r#"
async def f(a: i64): i64 { return a + 1 }
def main(): i64 { return await f(4) }
"#,
        "await is only allowed inside an async function",
    );
}

#[test]
fn a_method_a_built_in_type_has() {
    for (ty, method) in [("String", "len"), ("String", "length"), ("List", "push")] {
        refused(
            &format!(
                "import prelude\nimpl {ty} {{\n def {method}(self): i64 {{ return 7 }}\n}}\n\
                 def main(): i64 {{ return 1 }}\n"
            ),
            &format!("{ty} already has a method '{method}'"),
        );
    }
}

#[test]
fn a_type_of_the_program_has_its_own_len() {
    returns(
        r#"
struct Box { n: i64 }
impl Box {
    def len(self): i64 { return self.n }
}
def main(): i64 {
    let b = Box { n: 4 }
    return b.len()
}
"#,
        4,
    );
}
