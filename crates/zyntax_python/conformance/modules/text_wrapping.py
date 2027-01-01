import textwrap
from textwrap import dedent, indent
print(textwrap.dedent("  a\n  b"))
print(dedent("""
    def f():
        return 1

    x = 2
    """))
print(repr(dedent("\ta\n\t  b\n \n\tc")))
print(indent("a\n\nb\n", "> "), end="")
print(indent("a\n\nb\n", "+ ", lambda line: True), end="")
text = "The quick brown-fox jumped over the lazy dog. It was not amused -- not at all, a supercalifragilistic day."
for w in (10, 20, 40):
    for line in textwrap.wrap(text, w): print("|" + line)
    print()
print(textwrap.fill(text, width=30, initial_indent="* ", subsequent_indent="  "))
print(textwrap.shorten("Hello  world, this is long", width=18), textwrap.shorten("Hello world", 20, placeholder="..."))
print(textwrap.wrap("averyveryverylongword x", 8, break_long_words=False))
print(textwrap.wrap(""), textwrap.wrap("one two three four five six", 9, max_lines=2))
w = textwrap.TextWrapper(width=12); print(w.wrap("one two three four"), w.fill("aa bb cc dd ee"))
