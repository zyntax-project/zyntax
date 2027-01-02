// Node.js smoke test for the zyntax_wasm shim.
//
// Loads the wasm-pack `--target nodejs` output (`pkg-node/`) and
// exercises the same `run()` API the browser will. This is the
// real end-to-end check that:
//
//   1. wasm-bindgen's bindings work when invoked from JS.
//   2. The whole ZynML pipeline (parse → lower → interpret) executes
//      inside the wasm module.
//   3. Surface types (RunResult getters, ErrorKind enum) round-trip
//      between JS and Rust correctly.
//
// Run:
//
//   ./build.sh node
//   node test/node_smoke.mjs
//
// Or via the package.json shortcut (no extra deps needed):
//
//   npm test

import { run, call_async, version, ErrorKind } from "../web/zynml.mjs";

let failed = 0;
function check(label, cond, detail) {
    const status = cond ? "ok" : "FAIL";
    console.log(`  ${status} - ${label}${detail ? `  ${detail}` : ""}`);
    if (!cond) failed++;
}

async function main() {
    console.log("zyntax_wasm Node.js smoke test");
    console.log("==============================");

    const v = await version();
    check("version() returns a string", typeof v === "string");
    check("version() identifies zyntax_wasm", v.includes("zyntax_wasm"), `(${v})`);

    {
        const r = await run("def main(): i64 { return 42 }");
        check("trivial main() ok", r.ok === true, `output=${r.output}`);
        check("trivial main() output is '42'", r.output === "42", `got '${r.output}'`);
        check(
            "trivial main() errorKind is None",
            r.errorKind === ErrorKind.None,
            `(got ${r.errorKind})`,
        );
    }

    {
        const r = await run("def main(): i64 { return 6 * 7 }");
        check("arithmetic main() ok", r.ok === true);
        check("arithmetic main() output is '42'", r.output === "42", `got '${r.output}'`);
    }

    {
        const r = await run("def main(): i64 { return 7"); // missing brace
        check("parse error is not ok", r.ok === false);
        check(
            "parse error classifies as CompileError",
            r.errorKind === ErrorKind.CompileError,
            `(got ${r.errorKind})`,
        );
    }

    // Functions run as WebAssembly made during the run. Each case is one
    // shape that has to cross between the two.
    const programs = [
        ["a call", "def trivial(): i64 { return 99 }\ndef main(): i64 { return trivial() + trivial() }\n", "198"],
        [
            "a host symbol",
            "def hot(): i64 { return __zw_test_double(21) }\ndef main(): i64 { return hot() + hot() }\n",
            "84",
        ],
        [
            "recursion",
            "def fib(n: i64): i64 {\n    if n < 2 { return n }\n    return fib(n - 1) + fib(n - 2)\n}\n" +
                "def main(): i64 { return fib(24) }\n",
            "46368",
        ],
        [
            "a loop",
            "def sum(n: i64): i64 {\n    let s = 0\n    let i = 0\n    while i < n {\n" +
                "        s = s + i * i\n        i = i + 1\n    }\n    return s\n}\n" +
                "def main(): i64 { return sum(1000) }\n",
            "332833500",
        ],
        [
            "floats",
            "def mean(a: f64, b: f64): f64 { return (a + b) / 2.0 }\ndef main(): f64 { return mean(1.0, 2.5) }\n",
            "1.75",
        ],
        [
            "a string comparison",
            "def compare(a: String, b: String): i64 {\n    let mut bits: i64 = 0\n    if a == b { bits = bits + 1 }\n    if a != b { bits = bits + 2 }\n    if a < b { bits = bits + 4 }\n    if a <= b { bits = bits + 8 }\n    if a > b { bits = bits + 16 }\n    if a >= b { bits = bits + 32 }\n    return bits\n}\n" +
                "def main(): i64 {\n    return (compare(\"ab\", \"b\") * 100 + compare(\"b\", \"ab\")) * 100 + compare(\"ab\", \"ab\")\n}\n",
            "145041",
        ],
        [
            "the characters of a string",
            "\ndef has(text: String, c: char): bool {\n    let mut i = 0\n    while i < text.len() {\n        if text[i] == c { return true }\n        i = i + 1\n    }\n    return false\n}\n\ndef hash(text: String): i64 {\n    let mut i = 0\n    let mut h: i64 = 7\n    while i < text.len() {\n        h = (h * 31 + (text[i] as i64)) % 1000003\n        i = i + 1\n    }\n    return h\n}\n\ndef main(): i64 {\n    let mut bits: i64 = 0\n    if has(\"héllo\", 'é') { bits = bits + 10 }\n    if has(\"hello\", 'é') { bits = bits + 1 }\n    if 233 as char == 'é' { bits = bits + 20 }\n    return (hash(\"aé€😀aé€😀aé€😀aé€😀aé€😀aé€😀aé€😀aé€😀aé€😀aé€😀aé€😀aé€😀aé€😀aé€😀aé€😀aé€😀aé€😀aé€😀aé€😀aé€😀\") * 1000003 + hash(\"plain text\")) * 100 + bits\n}\n",
            "34745725805430",
        ],
        [
            "loops and slices",
            "def letters(text: String): i64 {\n    let mut h: i64 = 7\n    for c in text { h = (h * 31 + (c as i64)) % 1000003 }\n    return h\n}\n\ndef total(xs: List<i64>): i64 {\n    let mut n: i64 = 0\n    for x in xs {\n        if x == 2 { continue }\n        if x == 90 { break }\n        n = n * 10 + x\n    }\n    return n\n}\n\ndef main(): i64 {\n    let text = \"aé€😀z\"\n    let xs: List<i64> = [1, 2, 3, 4, 90, 5]\n    let mut h = letters(text) + letters(text[1..4]) + letters(text[0:5:2])\n    h = h * 1000 + total(xs)\n    h = h * 100 + total(xs[1:4:2]) + total(xs[0..=2])\n    return h\n}\n",
            "232917713417",
        ],
        [
            "the text of a character",
            "def main(): i64 {\n    let a = \"hé\"[1] as String\n    let b = 'x' as String\n    return a.len() + b.len() + ((a == \"é\") as i64)\n}\n",
            "3",
        ],
    ];
    for (const [label, source, expected] of programs) {
        const r = await run(source);
        check(`${label} runs`, r.ok === true, `output=${r.output}`);
        check(`${label} gives ${expected}`, r.output === expected, `got '${r.output}'`);
    }

    {
        const r = await run(
            "def quotient(a: i64, b: i64): i64 { return a / b }\ndef main(): i64 { return quotient(7, 0) }\n",
        );
        check("a division by zero is not ok", r.ok === false, `output=${r.output}`);
        check("it is a RuntimeError", r.errorKind === ErrorKind.RuntimeError, `(got ${r.errorKind})`);
        check("its message says why", /by zero/.test(r.output), `got '${r.output}'`);
    }

    {
        const r = await run(
            "def at(s: String, i: i64): char { return s[i] }\n" +
                "def main(): i64 { return at(\"héllo\", 5) as i64 }\n",
        );
        check("a position past the end is not ok", r.ok === false, `output=${r.output}`);
        check("it is a RuntimeError", r.errorKind === ErrorKind.RuntimeError, `(got ${r.errorKind})`);
        check(
            "its message names the index and the length",
            /string index 5 is out of range: the string has 5 characters/.test(r.output),
            `got '${r.output}'`,
        );
    }

    for (const [body, says] of [
        ["return xs[i]", "list index 3 is out of range: the list has 3 elements"],
        ["xs[0 - i] = 1\n    return 0", "list index -3 is out of range: the list has 3 elements"],
        ["return xs[1..i + 1].len()", "list slice 1..4 is out of range: the list has 3 elements"],
        ["return \"é€\"[i..1].len()", "string slice 3..1 is out of range: the string has 2 characters"],
    ]) {
        const r = await run(
            `def act(xs: List<i64>, i: i64): i64 {\n    ${body}\n}\n` +
                "def main(): i64 { return act([1, 2, 3], 3) }\n",
        );
        check(`${says} is not ok`, r.ok === false, `output=${r.output}`);
        check("it is a RuntimeError", r.errorKind === ErrorKind.RuntimeError, `(got ${r.errorKind})`);
        check("its message says why", r.output.includes(says), `got '${r.output}'`);
    }

    // A task that fails after it was parked reports its error.
    {
        const r = await call_async(
            "def quotient(a: i64, b: i64): i64 { return a / b }\n" +
                "async def main(): i64 {\n" +
                "    let d = 0\n" +
                "    await sleep(5)\n" +
                "    return quotient(7, d)\n" +
                "}\n",
        );
        check("a parked task that fails is not ok", r.ok === false, `output=${r.output}`);
        check(
            "a parked task that fails is a RuntimeError",
            r.errorKind === ErrorKind.RuntimeError,
            `(got ${r.errorKind})`,
        );
        check("its message says why", /by zero/.test(r.output), `got '${r.output}'`);
    }

    // Two tasks parked at once each resume in their own program.
    {
        const task = (ms, value) =>
            "def twice(x: i64): i64 { return x * 2 }\n" +
            "async def main(): i64 {\n" +
            `    let v = ${value}\n` +
            `    await sleep(${ms})\n` +
            `    await sleep(${ms})\n` +
            "    return twice(v)\n" +
            "}\n";
        const both = await Promise.all([call_async(task(20, 5)), call_async(task(5, 8))]);
        const outputs = both.map((r) => r.output).join(",");
        check("two parked tasks finish with their own values", outputs === "10,16", `got '${outputs}'`);
    }

    console.log("");
    if (failed === 0) {
        console.log("All checks passed.");
        process.exit(0);
    } else {
        console.error(`${failed} check(s) failed.`);
        process.exit(1);
    }
}

main().catch((e) => {
    console.error("uncaught error:", e);
    process.exit(2);
});
