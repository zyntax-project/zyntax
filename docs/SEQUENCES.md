# Lists, loops and slices in ZynML

```zynml
def main() {
    let xs: List<i64> = [10, 20, 30]
    for x in xs { println(x) }      // 10, 20, 30
    println(xs[1])                  // 20
    println(xs[1..3].len())         // 2
    for c in "hé" { println(c) }    // h, é
}
```

## Positions in a list

`xs[i]` reads the element at position `i`, and `xs[i] = v` writes it. The
first position is 0. A position is an integer of at most 64 bits. One below
zero, or at the length or past it, ends the program with an error, for a read
and for a write:

```
list index 3 is out of range: the list has 3 elements
```

A position below zero does not count from the end. The last element is
`xs[xs.len() - 1]`.

## What a loop goes over

| `for x in ...` | `x` is |
| --- | --- |
| `a..b`, `a..=b`, `range(n)`, `range(a, b)` | each number |
| a `List<T>`, or an array `[T; N]` | each element, a `T` |
| a `String` | each character, a `char` |
| a `Fiber<T>` | each value it yields, a `T` |
| a type with `next(self): Option<T>`, such as one with `impl Iterator` | each `T`, until `next` gives `None` |
| a type with `into_iter(self)` that gives one of the above two | what that gives |

A loop over anything else is a compile error that names the type. ZynML has no
map type to loop over.

`next` gets its receiver as any method does: a struct is copied for the call,
unless it is marked `@reference`. So a type whose `next` moves on by writing to
its own fields has to be a `@reference` struct, or the loop sees the first
value again and again. See [Reference types](REFERENCE_TYPES.md).

What the loop goes over is worked out once, before the first step. The loop
holds on to it, so a name given another value inside the loop does not change
what the loop goes over.

`x` is a variable of the loop, as in `let x = xs[i]`. Giving it another value
does not write to the list.

### A list that changes in its loop

The loop reads the length of the list on every step, before it reads the
element. It reads the element at positions 0, 1, 2 and so on, and ends when
the position reaches the length:

- Elements added at the end are visited too. A loop that adds one on every
  step does not end.
- When the list gets shorter, the loop ends where the list now ends.

It never reads outside the list.

## Slices

`xs[a..b]` is a new list with the elements from `a` up to `b`, without `b`.
`s[a..b]` is a new string, and its positions count characters.

| Form | Gives |
| --- | --- |
| `xs[a..b]`, `xs[a:b]` | from `a` up to `b` |
| `xs[a..=b]` | from `a` to `b`, with `b` |
| `xs[a:]`, `xs[:b]` | from `a` to the end, from the start up to `b` |
| `xs[a:b:n]`, `xs[a::n]`, `xs[:b:n]`, `xs[::n]` | every `n`th of them |

In the forms with `:`, a bound is a name, a literal or an expression in
parentheses. The forms with `..` take any expression, and need both bounds.

Both bounds have to be from 0 to the length, and the start not past the end.
Anything else ends the program with an error. A step has to be above zero.

```
list slice 2..9 is out of range: the list has 5 elements
string slice 3..2 ends before it starts: the string has 5 characters
```

A slice of a list is a list of its own. Writing to it, or adding to it, leaves
the first list as it was. The elements are copied as an assignment copies
them: two lists that hold the same inner list share that inner list. A slice
cannot be assigned to.

A slice of a tensor is a tensor, by the rules of the tensor library.

## Ahead of time and in the browser

`zyntax compile` and the browser build take programs without the prelude. Both
loop over ranges, lists, arrays and text, check positions, and take slices of
lists and text. A loop over a `Fiber`, or over a type by its `next` or
`into_iter`, does not build there. Neither refuses a position in a number, or a
slice of one.

With `zyntax compile --backend llvm` a list has to be a literal without a
declared type, held in a local: one declared `List<T>`, one that grows, a slice
of a list, and a list passed to a function do not build. Loops over text and
slices of text do.

## Methods of the program

A call of a method that a list or a string already has goes to that one. An
`impl` that declares one by the same name is refused; give it another name. A
list has `len`, `length`, `push`, `append`, `pop_last`, `insert_at`,
`remove_at`, `clear`, `reserve`, `with_capacity`, `truncate`, `append_all`,
`append_range` and `resize_filled`. A string has `len` and `length`, and a
number `sqrt` and `abs`.
