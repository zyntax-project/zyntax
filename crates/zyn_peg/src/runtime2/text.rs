//! What the text of a string literal stands for.

/// The characters a string literal stands for: its quotes are taken off
/// and its escapes read. Three quotes at each end hold text that may have
/// quotes and newlines in it.
pub(super) fn string_value(literal: &str) -> Result<String, String> {
    for quotes in ["\"\"\"", "\""] {
        if let Some(inner) = literal
            .strip_prefix(quotes)
            .and_then(|rest| rest.strip_suffix(quotes))
        {
            return unescape(inner);
        }
    }
    Err(format!("{literal} is not a string"))
}

/// `text` with its escapes read: `\n`, `\t`, `\r`, `\0`, `\\`, `\"`, `\'`,
/// `\xNN` up to `7f` and `\u{...}`. A backslash at the end of a line joins
/// it to the next.
pub(super) fn unescape(text: &str) -> Result<String, String> {
    let mut out = String::with_capacity(text.len());
    let mut rest = text.chars();
    while let Some(c) = rest.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match rest.next() {
            Some('n') => out.push('\n'),
            Some('t') => out.push('\t'),
            Some('r') => out.push('\r'),
            Some('0') => out.push('\0'),
            Some(c @ ('\\' | '"' | '\'')) => out.push(c),
            Some('\n') => {}
            Some('x') => {
                let digits: String = rest.by_ref().take(2).collect();
                let code = (digits.len() == 2)
                    .then(|| u8::from_str_radix(&digits, 16).ok())
                    .flatten()
                    .filter(u8::is_ascii)
                    .ok_or_else(|| {
                        format!("\\x{digits} is not a character: \\x takes two digits up to 7f")
                    })?;
                out.push(code as char);
            }
            Some('u') => {
                let tail = rest.as_str();
                let (digits, after) = tail
                    .strip_prefix('{')
                    .and_then(|tail| tail.split_once('}'))
                    .ok_or("\\u is written with its code in braces, as in \\u{e9}")?;
                let c = u32::from_str_radix(digits, 16)
                    .ok()
                    .and_then(char::from_u32)
                    .ok_or_else(|| format!("\\u{{{digits}}} is not a character"))?;
                out.push(c);
                rest = after.chars();
            }
            Some(other) => {
                return Err(format!(
                    "\\{other} is not an escape; write \\\\ for a backslash"
                ));
            }
            None => return Err("a backslash at the end escapes nothing".to_string()),
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_string_loses_one_pair_of_quotes() {
        assert_eq!(string_value(r#""a""#).unwrap(), "a");
        assert_eq!(string_value(r#""""#).unwrap(), "");
        assert_eq!(string_value(r#""\"a\"""#).unwrap(), "\"a\"");
        assert_eq!(
            string_value("\"\"\"x \"q\"\ny\"\"\"").unwrap(),
            "x \"q\"\ny"
        );
        assert_eq!(string_value(r#""""""""#).unwrap(), "");
    }

    #[test]
    fn escapes_stand_for_their_characters() {
        assert_eq!(
            unescape(r#"\n\t\r\0\\\"\'\x41\u{1F600}"#).unwrap(),
            "\n\t\r\0\\\"'A\u{1F600}"
        );
        assert_eq!(unescape("a\\\nb").unwrap(), "ab");
    }

    #[test]
    fn an_unknown_escape_is_refused() {
        for text in [r"\q", r"\x4", r"\xff", r"\xé", r"\u41", r"\u{110000}", r"\"] {
            assert!(unescape(text).is_err(), "{text}");
        }
    }
}
