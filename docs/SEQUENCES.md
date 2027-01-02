# Lists in ZynML

```zynml
def main() {
    let xs: List<i64> = [10, 20, 30]
    println(xs[1])                  // 20
    println(xs.len())               // 3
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
