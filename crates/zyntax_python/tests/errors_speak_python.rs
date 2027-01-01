//! What a program is told when zypy cannot compile it: the Python
//! construct by its Python name, what zypy compiles in its place, and
//! what to write instead.

fn render(source: &str) -> String {
    let err = zyntax_python::parse_program(source).expect_err("is not compiled");
    err.render("prog.py", source, false)
}

#[test]
fn a_method_zypy_lacks_names_the_type_and_the_methods_it_has() {
    let shown = render("f = open(\"x\")\nprint(f.fileno())\n");
    assert!(
        shown.contains("the `file` method `fileno()`"),
        "got: {shown}"
    );
    assert!(shown.contains("method call"), "got: {shown}");
    assert!(shown.contains("`readline`"), "got: {shown}");
    assert!(!shown.contains("this frontend"), "got: {shown}");
    assert!(!shown.contains("argument(s)"), "got: {shown}");
}

#[test]
fn a_method_python_does_not_define_is_the_error_python_raises() {
    let shown = render("data = bytes([104, 105])\nprint(data.encode())\n");
    assert!(
        shown.contains("'bytes' object has no attribute 'encode'"),
        "got: {shown}"
    );
    assert!(shown.contains("Did you mean `decode`?"), "got: {shown}");
    assert!(!shown.contains("not supported yet"), "got: {shown}");
}

#[test]
fn a_bytes_method_given_text_is_the_type_error_python_raises() {
    let shown = render("data = b\"abc\"\nprint(data.find(\"a\"))\n");
    assert!(
        shown.contains("argument should be integer or bytes-like object, not 'str'"),
        "got: {shown}"
    );
    assert!(shown.contains("`.encode()`"), "got: {shown}");
}

#[test]
fn a_method_with_an_unsupported_argument_count_says_so_in_words() {
    let shown = render("f = open(\"x\", \"w\")\nf.write(\"a\", \"b\")\n");
    assert!(
        shown.contains("`file.write()` with 2 arguments"),
        "got: {shown}"
    );
    let shown = render("f = open(\"x\", \"w\")\nf.read(1, 2)\n");
    assert!(shown.contains("with 2 arguments"), "got: {shown}");
}

#[test]
fn a_keyword_argument_it_cannot_place_says_how_to_call_instead() {
    let shown = render("print(\"a\".upper(key=2))\n");
    assert!(shown.contains("keyword arguments"), "got: {shown}");
    assert!(
        shown.contains("pass the arguments by position"),
        "got: {shown}"
    );
    assert!(shown.contains("call"), "got: {shown}");
}

#[test]
fn a_with_of_a_class_without_the_protocol_names_the_protocol() {
    let shown = render("class A:\n    pass\nwith A() as a:\n    pass\n");
    assert!(
        shown.contains("__enter__") && shown.contains("__exit__"),
        "got: {shown}"
    );
    assert!(shown.contains("`try`/`finally`"), "got: {shown}");
}

#[test]
fn a_statement_is_labelled_as_python_names_it() {
    let shown = render("def f():\n    type T = int\nf()\n");
    assert!(shown.contains("type alias"), "got: {shown}");
}

/// A special method nothing would call is refused by name, where running
/// the program without it would print a wrong answer.
#[test]
fn a_special_method_nothing_calls_is_named() {
    for (method, params) in [
        ("__getattr__", "self, name"),
        ("__getattribute__", "self, name"),
        ("__delattr__", "self, name"),
        ("__del__", "self"),
        ("__new__", "cls"),
        ("__divmod__", "self, other"),
        ("__missing__", "self, key"),
        ("__get__", "self, obj, kind"),
        ("__set_name__", "self, owner, name"),
        ("__class_getitem__", "cls, item"),
        ("__instancecheck__", "cls, item"),
    ] {
        let shown = render(&format!(
            "class A:\n    def {method}({params}):\n        print(1)\nprint(A())\n"
        ));
        assert!(shown.contains(&format!("`{method}`")), "got: {shown}");
    }
}

#[test]
fn a_comparison_method_returning_more_than_a_truth_is_named() {
    let shown =
        render("class A:\n    def __eq__(self, other):\n        return 'yes'\nprint(A() == 1)\n");
    assert!(
        shown.contains("`__eq__` returning something other than a bool"),
        "got: {shown}"
    );
}

#[test]
fn a_second_class_of_one_name_is_named() {
    let shown = render("class A:\n    x = 1\na = A()\nclass A:\n    x = 2\nprint(a.x, A().x)\n");
    assert!(shown.contains("a second class named `A`"), "got: {shown}");
}

#[test]
fn a_builtin_record_taken_as_a_value_is_named() {
    let shown = render("x = Ellipsis\nprint(x)\n");
    assert!(shown.contains("Ellipsis"), "got: {shown}");
}

/// No slice value exists for its `__getitem__` to take.
#[test]
fn a_slice_of_an_instance_is_named() {
    let shown =
        render("class S:\n    def __getitem__(self, k):\n        return k\nprint(S()[1:2])\n");
    assert!(shown.contains("slicing an instance of `S`"), "got: {shown}");
}

#[test]
fn a_class_method_that_cannot_be_given_the_subclass_is_refused() {
    let shown = render(
        "class B:\n    @classmethod\n    def make(cls, x): return (lambda: cls(x))()\n    \
         def __init__(self, x): self.x = x\nclass D(B): pass\nprint(D.make(1).x)\n",
    );
    assert!(shown.contains("the class method `make` of `B`"), "{shown}");
    assert!(shown.contains("called through `D`"), "{shown}");
}

#[test]
fn a_static_method_with_packed_arguments_is_refused_as_a_value() {
    let shown = render("class B:\n    @staticmethod\n    def s(*xs): return xs\nv = B.s\n");
    assert!(shown.contains("takes *args"), "{shown}");
    assert!(shown.contains("used as a value"), "{shown}");
}
