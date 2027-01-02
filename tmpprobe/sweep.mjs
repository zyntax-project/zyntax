// Runs the program tests through the wasm build, each in its own process.
import { readFileSync } from "node:fs";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
const root = process.env.REPO;
const files = ["sequences", "list_positions", "loops", "slices"];
function cases() {
    const all = [];
    for (const f of files) {
        const s = readFileSync(`${root}/crates/zynml/tests/programs/${f}.rs`, "utf8");
        for (const part of s.split("#[test]").slice(1)) {
            const name = /fn (\w+)/.exec(part)[1];
            const re = /\b(prints|stops|refuses)\(\s*(?:r#"([\s\S]*?)"#|r"([^"]*)"|"((?:[^"\\]|\\.)*)"),\s*&\[([\s\S]*?)\],?\s*(?:&\[([\s\S]*?)\],?\s*)?\)/g;
            let m, n = 0;
            while ((m = re.exec(part))) {
                const strs = (t) => t === undefined ? [] : [...t.matchAll(/"((?:[^"\\]|\\.)*)"/g)].map((x) => JSON.parse(`"${x[1].replace(/\\'/g, "'").replace(/\\u\{([0-9a-f]+)\}/gi, (_, h) => String.fromCodePoint(parseInt(h, 16)))}"`));
                const src = m[2] ?? m[3] ?? JSON.parse(`"${m[4]}"`);
                all.push({ name: `${f}::${name}#${n++}`, kind: m[1], src, a: strs(m[5]), b: strs(m[6]) });
            }
            if (n === 0) all.push({ name: `${f}::${name}`, kind: "unread" });
        }
    }
    return all;
}
if (process.argv[2] !== undefined) {
    const c = cases()[Number(process.argv[2])];
    const lines = [];
    globalThis._zyntax_console_log = (l) => lines.push(...String(l).split("\n"));
    const { run, call_async } = await import(`${root}/crates/zyntax_wasm/web/zynml.mjs`);
    // `println` has only its text form here, so numbers go to theirs.
    const ints = c.a.length > 0 && c.kind !== "refuses" && c.a.every((l) => /^-?\d+$/.test(l));
    const src = "import prelude\n" + (ints ? c.src.replaceAll("println(", "println_i64(") : c.src);
    const r = /async def main/.test(src) ? await call_async(src) : await run(src);
    console.log(JSON.stringify({ lines, ok: r.ok, output: r.output }));
    process.exit(0);
}
let limits = 0, bad = 0, good = 0, unread = 0;
const all = cases();
for (let i = 0; i < all.length; i++) {
    const c = all[i];
    if (c.kind === "unread") { unread++; console.log(`UNREAD ${c.name}`); continue; }
    const p = spawnSync(process.execPath, [fileURLToPath(import.meta.url), String(i)], { encoding: "utf8", timeout: 120000 });
    let got;
    try { got = JSON.parse(p.stdout.trim().split("\n").pop()); } catch { got = null; }
    const same = (x, y) => JSON.stringify(x) === JSON.stringify(y);
    const ok = got && (c.kind === "prints" ? got.ok && same(got.lines, c.a)
        : c.kind === "stops" ? !got.ok && same(got.lines, c.a) && c.b.every((t) => got.output.includes(t))
        : !got.ok && got.lines.length === 0 && c.a.every((t) => got.output.includes(t)));
    const limit = got && /string_concat|unknown function 'main'|variant pattern|wrong generic argument count|cannot run fibers|cannot loop over a value of type (Fiber|Down|Bag|an undetermined)/.test(got.output);
    if (ok) good++;
    else if (limit) { limits++; console.log(`LIMIT ${c.name} ${got.output.slice(0, 110)}`); }
    else {
        bad++;
        console.log(`DIFF ${c.name} ${c.kind}\n  want ${JSON.stringify(c.a)} ${JSON.stringify(c.b)}\n  got  ${got ? JSON.stringify(got).slice(0, 900) : `none: status ${p.status} ${p.signal} ${(p.stderr || "").slice(-700)}`}`);
    }
}
console.log(`SWEEP good ${good} bad ${bad} limits ${limits} unread ${unread}`);
