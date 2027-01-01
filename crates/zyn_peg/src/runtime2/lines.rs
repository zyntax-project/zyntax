//! Where a statement ends with its line.
//!
//! Whitespace between tokens includes newlines, so a rule that has to
//! know whether the next token starts a line asks for it with
//! `SAME_LINE`. The answer depends on the position alone, which keeps
//! memoized rules valid.

/// The runs of whitespace and comments that hold a newline ending a
/// statement, as start and end offsets in order.
///
/// A newline inside `(` or `[` ends nothing; one inside `{` does, at any
/// depth. Text in double quotes is not looked into.
pub(super) fn statement_breaks(input: &str) -> Vec<(usize, usize)> {
    let text = input.as_bytes();
    let mut breaks = Vec::new();
    // The open brackets, and for an f-string's replacement field the
    // quotes its text goes on to after `}`.
    let mut open: Vec<Open> = Vec::new();
    let mut at = 0;
    while at < text.len() {
        let gap = skip_gap(text, at);
        if gap > at {
            let joins = matches!(open.last(), Some(Open::Round | Open::Field(_)));
            if !joins && text[at..gap].contains(&b'\n') {
                breaks.push((at, gap));
            }
            at = gap;
            continue;
        }
        match text[at] {
            b'(' | b'[' => open.push(Open::Round),
            b'{' => open.push(Open::Block),
            b')' | b']' => {
                open.pop();
            }
            b'}' => {
                if let Some(Open::Field(quotes)) = open.pop() {
                    at = skip_text(text, at + 1, quotes, &mut open, true);
                    continue;
                }
            }
            b'"' => {
                let quotes = if text[at..].starts_with(b"\"\"\"") {
                    3
                } else {
                    1
                };
                let replaces = at > 0
                    && text[at - 1] == b'f'
                    && !(at > 1 && (text[at - 2].is_ascii_alphanumeric() || text[at - 2] == b'_'));
                at = skip_text(text, at + quotes, quotes, &mut open, replaces);
                continue;
            }
            _ => {}
        }
        at += 1;
    }
    breaks
}

enum Open {
    /// `(` or `[`.
    Round,
    /// `{`.
    Block,
    /// The `{` of an f-string with this many quotes at each end.
    Field(usize),
}

/// The end of the whitespace and comments at `at`.
fn skip_gap(text: &[u8], mut at: usize) -> usize {
    loop {
        while at < text.len() && text[at].is_ascii_whitespace() {
            at += 1;
        }
        if text[at..].starts_with(b"//") {
            while at < text.len() && text[at] != b'\n' {
                at += 1;
            }
        } else if text[at..].starts_with(b"/*") {
            let mut depth = 0;
            while at < text.len() {
                if text[at..].starts_with(b"/*") {
                    depth += 1;
                    at += 2;
                } else if text[at..].starts_with(b"*/") {
                    depth -= 1;
                    at += 2;
                    if depth == 0 {
                        break;
                    }
                } else {
                    at += 1;
                }
            }
        } else {
            return at.min(text.len());
        }
    }
}

/// The end of the text at `at`, past its closing quotes, or past the `{`
/// of a replacement field where it `replaces`.
fn skip_text(
    text: &[u8],
    mut at: usize,
    quotes: usize,
    open: &mut Vec<Open>,
    replaces: bool,
) -> usize {
    while at < text.len() {
        match text[at] {
            b'\\' => at += 2,
            b'"' if quotes == 1 || text[at..].starts_with(b"\"\"\"") => return at + quotes,
            b'{' if replaces && text.get(at + 1) == Some(&b'{') => at += 2,
            b'{' if replaces => {
                open.push(Open::Field(quotes));
                return at + 1;
            }
            _ => at += 1,
        }
    }
    text.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What starts a line: the first character after each break.
    fn starts(input: &str) -> String {
        statement_breaks(input)
            .into_iter()
            .filter_map(|(_, end)| input[end..].chars().next())
            .collect()
    }

    #[test]
    fn a_newline_ends_a_statement_outside_round_brackets() {
        assert_eq!(starts("a\nb // c\n  /* d\n */ e"), "be");
        assert_eq!(starts("a(b\n c)\nd"), "d");
        assert_eq!(starts("a({\n b\n})\nc"), "b}c");
        assert_eq!(starts("a [\n 1]\nc"), "c");
    }

    #[test]
    fn brackets_and_newlines_in_text_do_not_count() {
        assert_eq!(starts("\"(\"\na"), "a");
        assert_eq!(starts("\"\\\"(\"\na"), "a");
        assert_eq!(starts("\"\"\"(\n\" x\"\"\"\na"), "a");
        assert_eq!(starts("f\"({{ {x[\"(\"]} (\"\na"), "a");
    }
}
