# The readers and writers of the standard `csv` module.

QUOTE_MINIMAL = 0
QUOTE_ALL = 1
QUOTE_NONNUMERIC = 2
QUOTE_NONE = 3


class Error(Exception):
    pass


def _option(given: Any, default: str) -> str:
    return default if given is None else given


# How a file is written: `dialect` names one, and the keywords replace parts
# of it.
class _Format:
    def __init__(self, dialect: Any, delimiter: Any, quotechar: Any, escapechar: Any,
                 doublequote: bool, skipinitialspace: bool, lineterminator: Any, quoting: Any):
        tab = False
        ending = "\r\n"
        always = QUOTE_MINIMAL
        if dialect == "excel-tab":
            tab = True
        elif dialect == "unix":
            ending = "\n"
            always = QUOTE_ALL
        elif dialect != "excel":
            raise Error("unknown dialect")
        self.delimiter: str = _option(delimiter, "\t" if tab else ",")
        self.quotechar: str = _option(quotechar, '"')
        self.escapechar: str = _option(escapechar, "")
        self.doublequote: bool = doublequote
        self.skipinitialspace: bool = skipinitialspace
        self.lineterminator: str = _option(lineterminator, ending)
        self.quoting: int = always if quoting is None else quoting
        if len(self.delimiter) != 1:
            raise TypeError('"delimiter" must be a 1-character string')
        if len(self.quotechar) != 1:
            raise TypeError('"quotechar" must be a 1-character string')


class reader:
    def __init__(self, csvfile, dialect="excel", *, delimiter=None, quotechar=None, escapechar=None,
                 doublequote=True, skipinitialspace=False, lineterminator=None, quoting=None, strict=False):
        self._lines: Any = iter(csvfile)
        self._format = _Format(dialect, delimiter, quotechar, escapechar, doublequote,
                               skipinitialspace, lineterminator, quoting)
        self._strict: bool = strict
        self.line_num = 0

    def __iter__(self):
        return self

    def __next__(self) -> list[Any]:
        form = self._format
        delimiter = form.delimiter
        quote = "" if form.quoting == QUOTE_NONE else form.quotechar
        escape = form.escapechar
        row: list[Any] = []
        piece: list[str] = []
        in_quotes = False
        # A quoted field, whose text is a string whatever it says.
        quoted = False
        # No character of the field has been read.
        fresh = True
        after_quote = False
        line: str = next(self._lines)
        while True:
            self.line_num += 1
            i = 0
            n = len(line)
            if not in_quotes and len(row) == 0 and fresh and line.rstrip("\r\n") == "":
                return row
            ended = False
            while i < n:
                c = line[i]
                i += 1
                if in_quotes:
                    if escape != "" and c == escape and i < n:
                        piece.append(line[i])
                        i += 1
                    elif c == quote:
                        if form.doublequote and i < n and line[i] == quote:
                            piece.append(quote)
                            i += 1
                        else:
                            in_quotes = False
                            after_quote = True
                    else:
                        piece.append(c)
                    continue
                if c == delimiter:
                    row.append(self._field("".join(piece), quoted))
                    piece = []
                    fresh = True
                    quoted = False
                    after_quote = False
                    continue
                if c == "\n" or c == "\r":
                    ended = True
                    break
                if fresh and form.skipinitialspace and c == " ":
                    continue
                if fresh and quote != "" and c == quote:
                    in_quotes = True
                    quoted = True
                    fresh = False
                    continue
                if after_quote and self._strict:
                    raise Error("'" + delimiter + "' expected after '" + quote + "'")
                fresh = False
                if escape != "" and c == escape and i < n:
                    piece.append(line[i])
                    i += 1
                    continue
                piece.append(c)
            if not in_quotes:
                row.append(self._field("".join(piece), quoted))
                return row
            # The field goes on in the next line.
            try:
                line = next(self._lines)
            except StopIteration:
                if self._strict:
                    raise Error("unexpected end of data")
                row.append(self._field("".join(piece), quoted))
                return row

    def _field(self, text: str, quoted: bool) -> Any:
        if self._format.quoting == QUOTE_NONNUMERIC and not quoted:
            return float(text)
        return text


class writer:
    def __init__(self, csvfile: Any, dialect="excel", *, delimiter=None, quotechar=None, escapechar=None,
                 doublequote=True, skipinitialspace=False, lineterminator=None, quoting=None, strict=False):
        self._file: Any = csvfile
        self._format = _Format(dialect, delimiter, quotechar, escapechar, doublequote,
                               skipinitialspace, lineterminator, quoting)

    def _text(self, value: Any, alone: bool) -> str:
        form = self._format
        number = isinstance(value, (int, float))
        text = "" if value is None else str(value)
        wanted = form.quoting == QUOTE_ALL or form.quoting == QUOTE_NONNUMERIC and not number
        special = False
        for c in text:
            if (c == form.delimiter or c == form.quotechar or c == "\n" or c == "\r"
                    or c == form.escapechar):
                special = True
        if form.quoting == QUOTE_NONE:
            if not special and not (alone and text == ""):
                return text
            if form.escapechar == "":
                if text == "":
                    raise Error("single empty field record must be quoted")
                raise Error("need to escape, but no escapechar set")
            out: list[str] = []
            for c in text:
                if c == form.delimiter or c == form.quotechar or c == "\n" or c == "\r" or c == form.escapechar:
                    out.append(form.escapechar)
                out.append(c)
            return "".join(out)
        if not wanted and not special and not (alone and text == ""):
            return text
        if form.doublequote:
            text = text.replace(form.quotechar, form.quotechar + form.quotechar)
        else:
            if form.escapechar == "":
                if form.quotechar in text:
                    raise Error("need to escape, but no escapechar set")
            else:
                text = text.replace(form.quotechar, form.escapechar + form.quotechar)
        return form.quotechar + text + form.quotechar

    def writerow(self, row):
        values = list(row)
        alone = len(values) == 1
        cells: list[str] = []
        for value in values:
            cells.append(self._text(value, alone))
        line = self._format.delimiter.join(cells) + self._format.lineterminator
        self._file.write(line)
        return len(line)

    def writerows(self, rows):
        for row in rows:
            self.writerow(row)


class DictReader:
    def __init__(self, f, fieldnames=None, restkey=None, restval=None, dialect="excel", *, delimiter=None, quotechar=None, escapechar=None,
                 doublequote=True, skipinitialspace=False, lineterminator=None, quoting=None, strict=False):
        self._fieldnames: Any = None if fieldnames is None else list(fieldnames)
        self.restkey: Any = restkey
        self.restval: Any = restval
        self.reader = reader(f, dialect, delimiter=delimiter, quotechar=quotechar, escapechar=escapechar,
                             doublequote=doublequote, skipinitialspace=skipinitialspace,
                             lineterminator=lineterminator, quoting=quoting, strict=strict)
        self.line_num = 0

    @property
    def fieldnames(self) -> Any:
        if self._fieldnames is None:
            try:
                self._fieldnames = next(self.reader)
            except StopIteration:
                pass
            self.line_num = self.reader.line_num
        return self._fieldnames

    def __iter__(self):
        return self

    def __next__(self) -> dict[Any, Any]:
        if self.line_num == 0:
            self.fieldnames
        row = next(self.reader)
        self.line_num = self.reader.line_num
        while len(row) == 0:
            row = next(self.reader)
        names: Any = self.fieldnames
        d: dict[Any, Any] = {}
        for i in range(len(names)):
            d[names[i]] = row[i] if i < len(row) else self.restval
        if len(row) > len(names):
            d[self.restkey] = row[len(names):]
        return d


class DictWriter:
    def __init__(self, f: Any, fieldnames, restval="", extrasaction="raise", dialect="excel", *, delimiter=None, quotechar=None, escapechar=None,
                 doublequote=True, skipinitialspace=False, lineterminator=None, quoting=None, strict=False):
        self.fieldnames: Any = list(fieldnames)
        self.restval: Any = restval
        if extrasaction != "raise" and extrasaction != "ignore":
            raise ValueError(f"extrasaction ({extrasaction}) must be 'raise' or 'ignore'")
        self.extrasaction: str = extrasaction
        self.writer = writer(f, dialect, delimiter=delimiter, quotechar=quotechar, escapechar=escapechar,
                             doublequote=doublequote, skipinitialspace=skipinitialspace,
                             lineterminator=lineterminator, quoting=quoting, strict=strict)

    def writeheader(self):
        return self.writer.writerow(self.fieldnames)

    def writerow(self, rowdict: Any):
        if self.extrasaction == "raise":
            wrong: list[str] = []
            for key in rowdict:
                if key not in self.fieldnames:
                    wrong.append(repr(key))
            if len(wrong) > 0:
                raise ValueError("dict contains fields not in fieldnames: " + ", ".join(wrong))
        row: list[Any] = []
        for name in self.fieldnames:
            row.append(rowdict.get(name, self.restval))
        return self.writer.writerow(row)

    def writerows(self, rowdicts):
        for rowdict in rowdicts:
            self.writerow(rowdict)
