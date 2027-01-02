# Lists, loops, iterators and slices in ZynML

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
| a type with `into_iter(self)` that gives one of the above two, such as one with `impl IntoIterator` | what that gives |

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

## Iterators

An iterator gives one value at a time. `next()` gives `Some(value)`, and then
`None` once there are no more. The prelude declares two traits for this:

| Trait | Says | Who has it |
| --- | --- | --- |
| `Iterator` | `next(self): Option<Item>` | what a list or a string gives, a `Fiber<T>`, each adapter below |
| `IntoIterator` | `into_iter(self): IntoIter` | a `List<T>`, a `String`, and every `Iterator`, which gives itself |

`Item` is the type of the values: `T` for a `List<T>` and a `Fiber<T>`, `char`
for a `String`.

```zynml
import prelude

def main() {
    let s = "héllo"
    println(s.into_iter().filter(def(c): c != 'l').collect_string())  // héo
    println([1, 2, 3].into_iter().map(def(x): x * x).sum())           // 14
}
```

A list and a string are not iterators themselves. An iterator has a position,
and each `into_iter()` makes a new one, so two loops over one string do not
disturb each other. This is why the methods below are called on what
`into_iter()` gives.

An iterator holds the list or the string it reads, not a copy. A list that
changes is seen as a loop sees it. An iterator over a list or a string that
has given `None` gives `None` from then on, also when the list grows. `for`
reads a list, a string and a range without making an iterator, and visits the
same values in the same order.

### Methods of every iterator

These give an iterator and read nothing until it is asked for a value:

| Method | Gives |
| --- | --- |
| `map(f)` | `f(x)` for each `x` |
| `filter(pred)` | each `x` for which `pred(x)` holds |
| `take(n)`, `skip(n)` | the first `n` values, those after the first `n` |
| `enumerate()` | `(0, x)`, `(1, y)` and so on |
| `zip(other)` | pairs, until one of the two has no more |
| `chain(other)` | its own values, then those of `other` |
| `flat_map(f)` | the values of each `f(x)` |

`other`, and what `flat_map` is given by `f`, can be anything with
`IntoIterator`. The two parts of a pair `p` are `p[0]` and `p[1]`, or
`let (a, b) = p`.

These read the values:

| Method | Gives |
| --- | --- |
| `collect()` | a `List` of them |
| `collect_string()` | the text that characters make |
| `fold(init, f)` | `f(f(init, x), y)` and so on |
| `count()`, `sum()` | how many there are; what they add up to, 0 for none |
| `min()`, `max()`, `first()`, `last()` | one of them, or `None` |
| `find(pred)`, `position(pred)` | the first for which `pred` holds, its position, or `None` |
| `any(pred)`, `all(pred)` | whether `pred` holds for one, for each |
| `for_each(f)` | nothing; calls `f` with each |

`sum` needs numbers, `min` and `max` need values that `<` compares, and
`collect_string` needs characters. Anything else is a compile error.

`fold`, `find`, `any`, `all`, `count`, `first`, `last` and `for_each` are
functions too, which take anything with `IntoIterator` first: `count("abc")`.

### A function that takes anything to go over

```zynml
def tail<I: IntoIterator>(xs: I): List<I::Item> {
    return xs.into_iter().skip(1).collect()
}

def total<I: IntoIterator<Item=i64>>(xs: I): i64 {
    return xs.into_iter().sum()
}
```

`I: IntoIterator` asks that `I` has the trait, `I::Item` is the type of its
values, and `IntoIterator<Item=i64>` asks for one type of value. An argument
that does not fit is a compile error:

```
type i64 does not implement 'IntoIterator', which 'total' asks of its type parameter 'I'
```

### An iterator of the program

```zynml
@reference
struct Countdown { left: i64 }

impl Iterator for Countdown {
    type Item = i64
    def next(self): Option<i64> {
        if self.left == 0 { return None }
        self.left = self.left - 1
        return Some(self.left + 1)
    }
}
```

`Countdown { left: 3 }` goes into a loop, has every method above, and is
accepted wherever `IntoIterator` is asked for. It has to be a `@reference`
struct, for the reason given under the table of loops.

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

`zyntax compile` and the browser build take programs without the prelude, so
neither has iterators or checks the bounds of type parameters. Both loop over
ranges, lists, arrays and text, check positions, and take slices of lists and
text. A loop over a `Fiber`, or over a type by its `next` or `into_iter`, does
not build there. Neither refuses a position in a number, or a slice of one.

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
