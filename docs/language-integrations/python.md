# Python in zypy

## Integers

By default an `int` is 64 bits wide, which keeps loops and index arithmetic as
fast as the machine allows. An operation whose exact result does not fit raises
`OverflowError`. This holds for `+`, `-`, `*`, `**`, `<<`, `//`, negation,
`abs`, `round`, `sum`, `int(...)` and the `math` functions, on typed and on
dynamic values. A result is never cut to 64 bits. Where a mask keeps only low
bits, as in `(h * 33 + c) & 0xffffffff`, the masked result is exact and nothing
is raised.

An int literal wider than 64 bits is refused when the program compiles, and
`2**100` raises when it runs.

If a program needs Python's unbounded ints, ask for big integers in one of two
ways. Put the comment `# zypy: bigint` before the first statement. Or run the
program with the environment variable `ZYPY_BIGINT=1` set. CPython ignores the
comment, so the same file runs on both.

With big integers on:

- If the result of `+`, `-`, `*`, `**` or `<<` on ints does not fit 64 bits,
  the result is a wider integer. A result that fits is the ordinary machine
  int, so a wide integer never equals a narrow one.
- Integer literals of any size work.
- `int(...)`, `abs`, `sum`, `pow` (also with a modulus), `divmod` and
  `isinstance(x, int)` accept wide integers.
- `math.factorial`, `gcd`, `lcm`, `isqrt`, `comb` and `prod` accept them too.
- Lists, tuples, dicts and sets hold ints as dynamic values, so any element can
  be a wide integer.

Wide integers cost time. Each `+`, `-`, `*` and `**` is a call that checks for
overflow, and the containers of ints are no longer typed. Use the switch for
programs whose answers need it.

What does not work with a wide integer:

- Format specs that change digits, such as `f"{n:,}"`, `f"{n:x}"` and
  `f"{n:030}"`. The value prints in decimal, and only alignment and width apply.
- `%d` formatting, `bin`, `hex` and `oct`.
- `range` and indexing with a value that does not fit 64 bits.
- `round` of an int or a float to an int past 64 bits, and `round` of a wide
  integer. Each raises.
- Augmented assignment to a computed target, such as `xs[f(i)] += n`.

The wide integer type is written in Python, in
`crates/zyntax_python/stdlib/bigint.py`, and compiled with the program.
