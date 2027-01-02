# Python in zypy

## Integers

An `int` whose type is known when the program compiles is a 64-bit machine
word, which keeps loops and index arithmetic as fast as the machine allows. An
int in a dynamic value has no limit: a result that does not fit 64 bits becomes
a wide int, and a result that fits is the machine int again, so each value has
one form.

No operation gives a wrong answer. Where the exact result does not fit a typed
int, the program raises `OverflowError`.

These are exact in every program, whatever their size:

- An int literal, and a constant such as `2**100`.
- `x ** n`, unless `n` is a small literal as in `x ** 2`.
- `math.factorial`, `comb`, `perm`, `lcm`, `gcd` of dynamic values and
  `math.prod`, `int.from_bytes`, and `int(text, base)`.
- Every operation on dynamic values: arithmetic, `divmod`, shifts, bit
  operations, comparison (also with floats), `hash`, `str`, `repr`, `%d`,
  `format` and f-string specs, and wide ints as dict keys and list elements.
- A product or sum under a mask of at most 64 bits, as in
  `(h * 33 + c) & 0xffffffffffffffff`, or modulo a power of two up to `2**64`.
- `a * b % m` and `(a * b + c) % m`, whatever the size of the product.

These raise `OverflowError` past 64 bits:

- `+`, `-`, `*`, `<<`, `//`, negation, `abs` and `sum` of typed ints, such as a
  factorial written as a loop over `range`.
- `int(text)`, `int(x)`, `round(x)`, `math.floor(x)` and `math.ceil(x)`, whose
  result is a typed int.
- `range`, an index, a repeat count, and a store into an `array('q')`.

For a program that needs more, make every int dynamic in one of two ways. Put
the comment `# zypy: bigint` before the first statement. Or run the program
with the environment variable `ZYPY_BIGINT=1` set. CPython ignores the comment,
so the same file runs on both. Every operation of the first two cases in the
list above is then exact too. `range`, indexes and repeat counts keep the
64-bit limit, as their values are machine words.

Dynamic ints cost time. Each operation is a call, and the containers of ints
are no longer typed. Use the switch for programs whose answers need it.
