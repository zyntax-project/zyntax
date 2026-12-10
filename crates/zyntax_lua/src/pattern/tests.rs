use super::*;

/// The set a bracket class is read as holds what the class matches.
#[test]
fn a_set_holds_what_its_class_matches() {
    let classes: [&[u8]; 10] = [
        b"[^ ]",
        b"[abc]",
        b"[a-z]",
        b"[^a-z]",
        b"[%w_]",
        b"[%a%d-]",
        b"[^%s]",
        b"[%W]",
        b"[a-c%.x]",
        b"[z-a]",
    ];
    for pat in classes {
        let m = Matcher::new(b"", pat);
        let set = m.set_of(0, pat.len() - 1);
        for b in 0..=255u8 {
            assert_eq!(
                set.contains(b),
                m.match_bracket_class(b, 0, pat.len() - 1),
                "{} on {b}",
                String::from_utf8_lossy(pat)
            );
        }
    }
}

#[test]
fn capture_kinds_follow_the_pattern() {
    assert_eq!(capture_kinds(b"[^ ]+"), Some(vec![]));
    assert_eq!(
        capture_kinds(b"(%a+)=()(%d+)"),
        Some(vec![false, true, false])
    );
    assert_eq!(capture_kinds(b"[(]%((x)%)"), Some(vec![false]));
    assert_eq!(capture_kinds(b"%b()(.)"), Some(vec![false]));
    assert_eq!(capture_kinds(b"%f[%w](%w+)"), Some(vec![false]));
    assert_eq!(capture_kinds(b"[]](a)"), Some(vec![false]));
    assert_eq!(capture_kinds(b"(a"), None);
    assert_eq!(capture_kinds(b"a)"), None);
    assert_eq!(capture_kinds(b"a%"), None);
    assert_eq!(capture_kinds(b"[a"), None);
}

fn found(s: &str, p: &str) -> Option<(usize, usize)> {
    let r = find(s.as_bytes(), p.as_bytes(), 0);
    if r < 0 {
        return None;
    }
    Some(STATE.with(|st| (st.borrow().start, st.borrow().end)))
}

fn caps(s: &str, p: &str) -> Vec<String> {
    let r = find(s.as_bytes(), p.as_bytes(), 0);
    assert!(r >= 0, "no match of {p:?} in {s:?}");
    let level = STATE.with(|st| st.borrow().level);
    let n = if level == 0 { 1 } else { level };
    (0..n)
        .map(|i| match capture_text(i).unwrap() {
            CaptureValue::Bytes(a, b) => s[a..b].to_string(),
            CaptureValue::Position(p) => p.to_string(),
        })
        .collect()
}

#[test]
fn classes_sets_and_quantifiers() {
    assert_eq!(found("hello world", "o w"), Some((4, 7)));
    assert_eq!(found("hello", "^h.-l"), Some((0, 3)));
    assert_eq!(found("hello", "l+"), Some((2, 4)));
    assert_eq!(found("abc123", "%d+"), Some((3, 6)));
    assert_eq!(found("abc123", "[%a]+"), Some((0, 3)));
    assert_eq!(found("a-b", "[a%-]+"), Some((0, 2)));
    assert_eq!(found("x]y", "[]]"), Some((1, 2)));
    assert_eq!(found("hello", "^ello"), None);
    assert_eq!(found("hello", "lo$"), Some((3, 5)));
    assert_eq!(found("hello", "xyz"), None);
    assert_eq!(found("aaa", "a-"), Some((0, 0)));
    assert_eq!(found("", ""), Some((0, 0)));
}

/// The matches `gmatch` finds by walking `next` over the subject.
fn walk(next: impl Fn(usize, i64) -> i64) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let (mut from, mut last) = (0usize, -1i64);
    loop {
        let e = next(from, last);
        if e < 0 {
            return out;
        }
        let (start, end) = STATE.with(|st| (st.borrow().start, st.borrow().end));
        out.push((start, end));
        from = e as usize;
        last = e;
    }
}

/// A pattern of one item and `+` or `*` is scanned, and it finds the
/// matches the general matcher finds.
#[test]
fn a_run_pattern_matches_as_the_general_matcher_does() {
    let patterns: [&[u8]; 16] = [
        b"[^ ]+", b"[^ ]*", b"%a+", b"%S*", b"%w+", b"[%w_]+", b"[a-c]*", b".+", b".*", b"x+",
        b"%.+", b"[^,]+", b"%d*", b"[]]+", b"[^]]*", b"%u+",
    ];
    let subjects: [&[u8]; 9] = [
        b"",
        b" ",
        b"alpha1 beta22  gamma",
        b"a,b,,c",
        b"x]]y]",
        b"xxx xx x",
        b"12.5e3 .. ..",
        b"\xff\x80 abc \x00z",
        b"ABC def GHI",
    ];
    for pat in patterns {
        assert!(read_simple(pat).is_some(), "{pat:?} is a run pattern");
        for src in subjects {
            let fast = walk(|from, last| gmatch_next(src, pat, from, last));
            let general = walk(|from, last| gmatch_next_general(src, pat, from, last));
            assert_eq!(fast, general, "{:?} over {:?}", pat, src);
        }
    }
}

#[test]
fn other_patterns_are_left_to_the_general_matcher() {
    let not_runs: [&[u8]; 14] = [
        b"", b"^a+", b"(a)+", b"a", b"a-", b"a?", b"a+b", b"%b()+", b"%f[a]+", b"%1+", b"[a+",
        b"a+$", b"$+", b"a**",
    ];
    for pat in not_runs {
        assert!(read_simple(pat).is_none(), "{pat:?} is not a run pattern");
    }
}

#[test]
fn captures_balance_and_frontier() {
    assert_eq!(caps("key=value", "(%w+)=(%w+)"), vec!["key", "value"]);
    assert_eq!(caps("hello", "()ll()"), vec!["3", "5"]);
    assert_eq!(caps("f(a(b)c)d", "%b()"), vec!["(a(b)c)"]);
    assert_eq!(caps("THE (quick) fox", "%f[%a]%a+"), vec!["THE"]);
    assert_eq!(caps("abab", "(ab)%1"), vec!["ab"]);
    assert_eq!(caps("  x", "^%s*(.-)%s*$"), vec!["x"]);
}

#[test]
fn malformed_patterns_are_errors() {
    assert_eq!(find(b"x", b"%", 0), -2);
    assert_eq!(find(b"x", b"[a", 0), -2);
    // A capture left open matches; reading it is the error.
    assert_eq!(find(b"x", b"(x", 0), 0);
    assert!(capture_text(0).is_err());
    assert_eq!(find(b"x", b"%1", 0), -2);
}

#[test]
fn replacement_expands_captures() {
    assert!(find(b"hello world", b"(o) (w)", 0) >= 0);
    let mut out = Vec::new();
    expand(b"hello world", b"[%2%1%%%0]", &mut out).unwrap();
    assert_eq!(out, b"[wo%o w]");
    assert!(expand(b"", b"%z", &mut out).is_err());
    assert!(expand(b"", b"%3", &mut out).is_err());
    assert!(find(b"abc", b"b", 0) >= 0);
    out.clear();
    expand(b"abc", b"<%1>", &mut out).unwrap();
    assert_eq!(out, b"<b>");
}
