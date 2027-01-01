# The functions of the standard `textwrap` module.


def dedent(text):
    lines = text.split("\n")
    margin = ""
    found = False
    for line in lines:
        body = line.lstrip(" \t")
        if body.strip() == "":
            continue
        indent = line[:len(line) - len(body)]
        if not found:
            margin = indent
            found = True
            continue
        shared = 0
        while shared < len(margin) and shared < len(indent) and margin[shared] == indent[shared]:
            shared += 1
        margin = margin[:shared]
    out: list[str] = []
    for line in lines:
        if line.strip() == "":
            out.append("")
        else:
            out.append(line[len(margin):])
    return "\n".join(out)


def indent(text, prefix, predicate=None):
    out: list[str] = []
    for line in text.splitlines(True):
        wanted = line.strip() != "" if predicate is None else bool(predicate(line))
        out.append(prefix + line if wanted else line)
    return "".join(out)


def _is_word(c):
    return c.isalnum() or c == "_"


def _expand(text, tabsize):
    return text.expandtabs(tabsize)


# `text` cut into words, each run of spaces a chunk of its own. A word is cut
# after a hyphen between letters, and at a dash of two hyphens or more.
def _chunks(text, on_hyphens):
    chunks: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        j = i
        if text[i] == " ":
            while j < n and text[j] == " ":
                j += 1
            chunks.append(text[i:j])
            i = j
            continue
        while j < n and text[j] != " ":
            j += 1
        word = text[i:j]
        i = j
        if not on_hyphens or "-" not in word:
            chunks.append(word)
            continue
        start = 0
        k = 0
        size = len(word)
        while k < size:
            if word[k] != "-":
                k += 1
                continue
            end = k
            while end < size and word[end] == "-":
                end += 1
            if end - k >= 2:
                # A dash between words is a chunk of its own.
                if k > start and end < size and _is_word(word[end]):
                    chunks.append(word[start:k])
                    chunks.append(word[k:end])
                    start = end
                k = end
                continue
            if (k - start >= 2 and word[k - 1].isalpha() and word[k - 2].isalpha()
                    and k + 2 < size and word[k + 1].isalpha() and (word[k + 2].isalpha() or word[k + 2] == "-")):
                chunks.append(word[start:k + 1])
                start = k + 1
            k += 1
        if start < size:
            chunks.append(word[start:])
    return chunks


class TextWrapper:
    def __init__(self, width=70, initial_indent="", subsequent_indent="", expand_tabs=True,
                 replace_whitespace=True, fix_sentence_endings=False, break_long_words=True,
                 drop_whitespace=True, break_on_hyphens=True, tabsize=8, max_lines=None,
                 placeholder=" [...]"):
        self.width: int = width
        self.initial_indent: str = initial_indent
        self.subsequent_indent: str = subsequent_indent
        self.expand_tabs: bool = expand_tabs
        self.replace_whitespace: bool = replace_whitespace
        self.break_long_words: bool = break_long_words
        self.drop_whitespace: bool = drop_whitespace
        self.break_on_hyphens: bool = break_on_hyphens
        self.tabsize: int = tabsize
        self.max_lines: int = -1 if max_lines is None else max_lines
        self.placeholder: str = placeholder
        if fix_sentence_endings:
            raise NotImplementedError("textwrap with fix_sentence_endings")

    def wrap(self, text) -> list[str]:
        width = self.width
        if width <= 0:
            raise ValueError(f"invalid width {width!r} (must be > 0)")
        if self.max_lines != -1:
            own = self.subsequent_indent if self.max_lines > 1 else self.initial_indent
            if len(own) + len(self.placeholder.lstrip()) > width:
                raise ValueError("placeholder too large for max width")
        if self.expand_tabs:
            text = _expand(text, self.tabsize)
        if self.replace_whitespace:
            for c in "\t\n\v\f\r":
                text = text.replace(c, " ")
        chunks = _chunks(text, self.break_on_hyphens)
        chunks.reverse()
        lines: list[str] = []
        while len(chunks) > 0:
            own = self.subsequent_indent if len(lines) > 0 else self.initial_indent
            room = width - len(own)
            line: list[str] = []
            length = 0
            if self.drop_whitespace and chunks[-1].strip() == "" and len(lines) > 0:
                chunks.pop()
            while len(chunks) > 0:
                size = len(chunks[-1])
                if length + size > room:
                    break
                line.append(chunks.pop())
                length += size
            if len(chunks) > 0 and len(chunks[-1]) > room:
                space = 1 if room < 1 else room - length
                if self.break_long_words:
                    word = chunks[-1]
                    end = space
                    if self.break_on_hyphens and len(word) > space:
                        hyphen = word.rfind("-", 0, space)
                        if hyphen > 0 and word[:hyphen].strip("-") != "":
                            end = hyphen + 1
                    line.append(word[:end])
                    chunks[-1] = word[end:]
                elif len(line) == 0:
                    line.append(chunks.pop())
                length = sum([len(piece) for piece in line])
            if self.drop_whitespace and len(line) > 0 and line[-1].strip() == "":
                length -= len(line[-1])
                line.pop()
            if len(line) == 0:
                continue
            last = (len(chunks) == 0
                    or self.drop_whitespace and len(chunks) == 1 and chunks[0].strip() == "")
            if (self.max_lines == -1 or len(lines) + 1 < self.max_lines
                    or last and length <= room):
                lines.append(own + "".join(line))
                continue
            # The last line allowed ends in the placeholder.
            placed = False
            while len(line) > 0:
                if line[-1].strip() != "" and length + len(self.placeholder) <= room:
                    line.append(self.placeholder)
                    lines.append(own + "".join(line))
                    placed = True
                    break
                length -= len(line[-1])
                line.pop()
            if not placed:
                if len(lines) > 0:
                    previous = lines[-1].rstrip()
                    if len(previous) + len(self.placeholder) <= width:
                        lines[-1] = previous + self.placeholder
                        break
                lines.append(own + self.placeholder.lstrip())
            break
        return lines

    def fill(self, text) -> str:
        return "\n".join(self.wrap(text))


def wrap(text, width=70, *, initial_indent="", subsequent_indent="", expand_tabs=True,
         replace_whitespace=True, fix_sentence_endings=False, break_long_words=True,
         drop_whitespace=True, break_on_hyphens=True, tabsize=8, max_lines=None,
         placeholder=" [...]") -> list[str]:
    wrapper = TextWrapper(width, initial_indent, subsequent_indent, expand_tabs, replace_whitespace,
                          fix_sentence_endings, break_long_words, drop_whitespace, break_on_hyphens, tabsize, max_lines, placeholder)
    return wrapper.wrap(text)


def fill(text, width=70, *, initial_indent="", subsequent_indent="", expand_tabs=True,
         replace_whitespace=True, fix_sentence_endings=False, break_long_words=True,
         drop_whitespace=True, break_on_hyphens=True, tabsize=8, max_lines=None,
         placeholder=" [...]") -> str:
    wrapper = TextWrapper(width, initial_indent, subsequent_indent, expand_tabs, replace_whitespace,
                          fix_sentence_endings, break_long_words, drop_whitespace, break_on_hyphens, tabsize, max_lines, placeholder)
    return wrapper.fill(text)


def shorten(text, width, *, initial_indent="", subsequent_indent="", expand_tabs=True,
            replace_whitespace=True, fix_sentence_endings=False, break_long_words=True,
            drop_whitespace=True, break_on_hyphens=True, tabsize=8,
            placeholder=" [...]") -> str:
    wrapper = TextWrapper(width, initial_indent, subsequent_indent, expand_tabs, replace_whitespace,
                          fix_sentence_endings, break_long_words, drop_whitespace, break_on_hyphens, tabsize, 1, placeholder)
    return wrapper.fill(" ".join(text.strip().split()))
