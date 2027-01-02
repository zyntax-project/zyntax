# Lists and loops in ZynML

```zynml
def main() {
    let xs: List<i64> = [10, 20, 30]
    for x in xs { println(x) }      // 10, 20, 30
    println(xs[1])                  // 20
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
