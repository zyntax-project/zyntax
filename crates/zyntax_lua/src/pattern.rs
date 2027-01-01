//! Lua patterns, matched as the reference does: a backtracking
//! matcher over bytes with classes, sets, the four quantifiers,
//! anchors, `%b`, `%f` and up to 32 captures, position captures
//! included. A match's captures stay in a per-thread state the
//! library reads back one by one.

use std::cell::RefCell;
use std::mem::MaybeUninit;

pub const MAX_CAPTURES: usize = 32;
const MAX_DEPTH: usize = 200;

const CAP_UNFINISHED: isize = -1;
const CAP_POSITION: isize = -2;

const ESC: u8 = b'%';
const SPECIALS: &[u8] = b"^$*+?.([%-";

/// A capture: where it starts and how long it is, or one of the two
/// markers while unfinished or for a position capture.
#[derive(Clone, Copy)]
pub struct Capture {
    pub start: usize,
    pub len: isize,
}

pub struct Matcher<'a> {
    src: &'a [u8],
    pat: &'a [u8],
    depth: usize,
    pub level: usize,
    /// Written from the first on as captures open: only the first
    /// `level` are ever read, so the array is not cleared.
    capture: [MaybeUninit<Capture>; MAX_CAPTURES],
}

type MatchResult = Result<Option<usize>, String>;

/// The captures `pat` makes, in order, each whether it is a position
/// capture `()`; `None` for a pattern this scan cannot read plainly (an
/// unbalanced parenthesis, a dangling escape or set), which the matcher
/// then reports.
pub fn capture_kinds(pat: &[u8]) -> Option<Vec<bool>> {
    let mut kinds = Vec::new();
    let mut open = 0usize;
    let mut i = 0;
    while i < pat.len() {
        match pat[i] {
            ESC => {
                let class = *pat.get(i + 1)?;
                i += 2;
                match class {
                    b'b' => {
                        pat.get(i + 1)?;
                        i += 2;
                    }
                    b'f' if pat.get(i) == Some(&b'[') => i = set_end(pat, i)?,
                    b'f' => return None,
                    _ => {}
                }
            }
            b'[' => i = set_end(pat, i)?,
            b'(' if pat.get(i + 1) == Some(&b')') => {
                kinds.push(true);
                i += 2;
            }
            b'(' => {
                kinds.push(false);
                open += 1;
                i += 1;
            }
            b')' => {
                open = open.checked_sub(1)?;
                i += 1;
            }
            _ => i += 1,
        }
    }
    (open == 0 && kinds.len() <= MAX_CAPTURES).then_some(kinds)
}

/// Past the set at `i` (`pat[i]` is `[`), as the reference's `classEnd`
/// reads it: a leading `^`, then a first member taken whatever it is.
fn set_end(pat: &[u8], mut i: usize) -> Option<usize> {
    i += 1;
    if pat.get(i) == Some(&b'^') {
        i += 1;
    }
    if pat.get(i) == Some(&b']') {
        i += 1;
    }
    loop {
        match *pat.get(i)? {
            ESC => {
                pat.get(i + 1)?;
                i += 2;
            }
            b']' => return Some(i + 1),
            _ => i += 1,
        }
    }
}

/// Whether any byte of the pattern has a meaning.
pub fn has_specials(pat: &[u8]) -> bool {
    pat.iter().any(|b| SPECIALS.contains(b))
}

fn is_alpha(c: u8) -> bool {
    c.is_ascii_alphabetic()
}
fn is_cntrl(c: u8) -> bool {
    c < 32 || c == 127
}
fn is_graph(c: u8) -> bool {
    (33..=126).contains(&c)
}
fn is_punct(c: u8) -> bool {
    is_graph(c) && !c.is_ascii_alphanumeric()
}
fn is_space(c: u8) -> bool {
    matches!(c, b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r')
}

/// `%a`, `%d` and the rest; an upper-case letter is the complement.
fn match_class(c: u8, class: u8) -> bool {
    let res = match class.to_ascii_lowercase() {
        b'a' => is_alpha(c),
        b'c' => is_cntrl(c),
        b'd' => c.is_ascii_digit(),
        b'g' => is_graph(c),
        b'l' => c.is_ascii_lowercase(),
        b'p' => is_punct(c),
        b's' => is_space(c),
        b'u' => c.is_ascii_uppercase(),
        b'w' => c.is_ascii_alphanumeric(),
        b'x' => c.is_ascii_hexdigit(),
        b'z' => c == 0,
        _ => return class == c,
    };
    if class.is_ascii_uppercase() {
        !res
    } else {
        res
    }
}

/// A set of bytes as four words.
#[derive(Clone, Copy)]
struct ByteSet([u64; 4]);

impl ByteSet {
    #[inline]
    fn add(&mut self, b: u8) {
        self.0[(b >> 6) as usize] |= 1 << (b & 63);
    }

    #[inline]
    fn add_all(&mut self, other: [u64; 4]) {
        for (w, o) in self.0.iter_mut().zip(other) {
            *w |= o;
        }
    }

    #[inline]
    fn invert(&mut self) {
        for w in &mut self.0 {
            *w = !*w;
        }
    }

    #[inline]
    fn contains(&self, b: u8) -> bool {
        self.0[(b >> 6) as usize] >> (b & 63) & 1 != 0
    }
}

/// The bytes `%c` matches, made the first time a class letter is used.
fn class_set(class: u8) -> [u64; 4] {
    static SETS: [std::sync::OnceLock<[u64; 4]>; 256] = [const { std::sync::OnceLock::new() }; 256];
    *SETS[class as usize].get_or_init(|| {
        let mut set = ByteSet([0; 4]);
        for b in 0..=255u8 {
            if match_class(b, class) {
                set.add(b);
            }
        }
        set.0
    })
}

impl<'a> Matcher<'a> {
    pub fn new(src: &'a [u8], pat: &'a [u8]) -> Self {
        Matcher {
            src,
            pat,
            depth: MAX_DEPTH,
            level: 0,
            capture: [const { MaybeUninit::uninit() }; MAX_CAPTURES],
        }
    }

    /// Capture `i`, one already opened.
    fn cap(&self, i: usize) -> Capture {
        debug_assert!(i < self.level);
        // SAFETY: a capture below `level` was written when it opened.
        unsafe { self.capture[i].assume_init() }
    }

    fn cap_mut(&mut self, i: usize) -> &mut Capture {
        debug_assert!(i < self.level);
        // SAFETY: as in `cap`.
        unsafe { self.capture[i].assume_init_mut() }
    }

    /// The captures opened so far.
    fn opened(&self) -> &[Capture] {
        // SAFETY: the first `level` captures were written when they opened.
        unsafe { std::slice::from_raw_parts(self.capture.as_ptr().cast::<Capture>(), self.level) }
    }

    pub fn reset(&mut self) {
        self.level = 0;
        self.depth = MAX_DEPTH;
    }

    /// Where the item starting at `p` ends: past its class or set.
    fn class_end(&self, mut p: usize) -> Result<usize, String> {
        let c = self.pat[p];
        p += 1;
        if c == ESC {
            if p >= self.pat.len() {
                return Err("malformed pattern (ends with '%')".into());
            }
            return Ok(p + 1);
        }
        if c == b'[' {
            if p < self.pat.len() && self.pat[p] == b'^' {
                p += 1;
            }
            // One byte is taken before the first look for `]`, so a
            // set may start with a literal one.
            loop {
                if p >= self.pat.len() {
                    return Err("malformed pattern (missing ']')".into());
                }
                let cc = self.pat[p];
                p += 1;
                if cc == ESC && p < self.pat.len() {
                    p += 1;
                }
                if p < self.pat.len() && self.pat[p] == b']' {
                    return Ok(p + 1);
                }
            }
        }
        Ok(p)
    }

    /// `[set]` from `p` (the `[`) to `ec` (the `]`): whether `c` is in it.
    fn match_bracket_class(&self, c: u8, mut p: usize, ec: usize) -> bool {
        let mut sig = true;
        p += 1;
        if self.pat[p] == b'^' {
            sig = false;
            p += 1;
        }
        while p < ec {
            if self.pat[p] == ESC {
                p += 1;
                if match_class(c, self.pat[p]) {
                    return sig;
                }
                p += 1;
            } else if p + 2 < ec && self.pat[p + 1] == b'-' {
                if self.pat[p] <= c && c <= self.pat[p + 2] {
                    return sig;
                }
                p += 3;
            } else {
                if self.pat[p] == c {
                    return sig;
                }
                p += 1;
            }
        }
        !sig
    }

    /// The bytes the set `[...]` at `p..=ec` matches, read as
    /// [`Self::match_bracket_class`] reads it.
    fn set_of(&self, c: usize, ec: usize) -> ByteSet {
        let mut p = c + 1;
        let mut set = ByteSet([0; 4]);
        let mut sig = true;
        if self.pat[p] == b'^' {
            sig = false;
            p += 1;
        }
        while p < ec {
            if self.pat[p] == ESC {
                p += 1;
                set.add_all(class_set(self.pat[p]));
                p += 1;
            } else if p + 2 < ec && self.pat[p + 1] == b'-' {
                let (lo, hi) = (self.pat[p], self.pat[p + 2]);
                let mut b = lo as usize;
                while b <= hi as usize {
                    set.add(b as u8);
                    b += 1;
                }
                p += 3;
            } else {
                set.add(self.pat[p]);
                p += 1;
            }
        }
        if !sig {
            set.invert();
        }
        set
    }

    /// Whether the byte at `s` matches the single item `p..ep`.
    fn single_match(&self, s: usize, p: usize, ep: usize) -> bool {
        if s >= self.src.len() {
            return false;
        }
        let c = self.src[s];
        match self.pat[p] {
            b'.' => true,
            ESC => match_class(c, self.pat[p + 1]),
            b'[' => self.match_bracket_class(c, p, ep - 1),
            pc => pc == c,
        }
    }

    fn match_balance(&self, s: usize, p: usize) -> Result<Option<usize>, String> {
        if p + 1 >= self.pat.len() {
            return Err("malformed pattern (missing arguments to '%b')".into());
        }
        if s >= self.src.len() || self.src[s] != self.pat[p] {
            return Ok(None);
        }
        let (b, e) = (self.pat[p], self.pat[p + 1]);
        let mut cont = 1;
        let mut s = s + 1;
        while s < self.src.len() {
            let c = self.src[s];
            if c == e {
                cont -= 1;
                if cont == 0 {
                    return Ok(Some(s + 1));
                }
            } else if c == b {
                cont += 1;
            }
            s += 1;
        }
        Ok(None)
    }

    fn max_expand(&mut self, s: usize, p: usize, ep: usize) -> MatchResult {
        let mut i = 0;
        if self.pat[p] == b'[' {
            // A set is read once for the whole run, not once per byte.
            let set = self.set_of(p, ep - 1);
            while s + i < self.src.len() && set.contains(self.src[s + i]) {
                i += 1;
            }
        } else {
            while self.single_match(s + i, p, ep) {
                i += 1;
            }
        }
        // The longest run first, then shorter ones.
        loop {
            if let Some(res) = self.do_match(s + i, ep + 1)? {
                return Ok(Some(res));
            }
            if i == 0 {
                return Ok(None);
            }
            i -= 1;
        }
    }

    fn min_expand(&mut self, mut s: usize, p: usize, ep: usize) -> MatchResult {
        loop {
            if let Some(res) = self.do_match(s, ep + 1)? {
                return Ok(Some(res));
            }
            if self.single_match(s, p, ep) {
                s += 1;
            } else {
                return Ok(None);
            }
        }
    }

    fn start_capture(&mut self, s: usize, p: usize, what: isize) -> MatchResult {
        if self.level >= MAX_CAPTURES {
            return Err("too many captures".into());
        }
        self.capture[self.level].write(Capture {
            start: s,
            len: what,
        });
        self.level += 1;
        let res = self.do_match(s, p)?;
        if res.is_none() {
            self.level -= 1;
        }
        Ok(res)
    }

    fn end_capture(&mut self, s: usize, p: usize) -> MatchResult {
        let l = self.capture_to_close()?;
        let start = self.cap(l).start;
        self.cap_mut(l).len = (s - start) as isize;
        let res = self.do_match(s, p)?;
        if res.is_none() {
            self.cap_mut(l).len = CAP_UNFINISHED;
        }
        Ok(res)
    }

    fn capture_to_close(&self) -> Result<usize, String> {
        let mut level = self.level;
        while level > 0 {
            level -= 1;
            if self.cap(level).len == CAP_UNFINISHED {
                return Ok(level);
            }
        }
        Err("invalid pattern capture".into())
    }

    /// `%1`..`%9`: the capture's text again.
    fn match_capture(&self, s: usize, l: u8) -> Result<Option<usize>, String> {
        let l = self.check_capture(l)?;
        let cap = self.cap(l);
        let len = cap.len as usize;
        if self.src.len() - s >= len && self.src[cap.start..cap.start + len] == self.src[s..s + len]
        {
            Ok(Some(s + len))
        } else {
            Ok(None)
        }
    }

    fn check_capture(&self, l: u8) -> Result<usize, String> {
        let l = l as isize - b'1' as isize;
        if l < 0 || l as usize >= self.level || self.cap(l as usize).len == CAP_UNFINISHED {
            return Err(format!("invalid capture index %{} in pattern", l + 1));
        }
        Ok(l as usize)
    }

    /// The end of a match of `pat[p..]` at `s`, or none.
    fn do_match(&mut self, mut s: usize, mut p: usize) -> MatchResult {
        if self.depth == 0 {
            return Err("pattern too complex".into());
        }
        self.depth -= 1;
        let result = 'outer: loop {
            if p >= self.pat.len() {
                break Some(s);
            }
            match self.pat[p] {
                b'(' => {
                    let res = if p + 1 < self.pat.len() && self.pat[p + 1] == b')' {
                        self.start_capture(s, p + 2, CAP_POSITION)?
                    } else {
                        self.start_capture(s, p + 1, CAP_UNFINISHED)?
                    };
                    break res;
                }
                b')' => break self.end_capture(s, p + 1)?,
                b'$' if p + 1 == self.pat.len() => {
                    break if s == self.src.len() { Some(s) } else { None };
                }
                ESC if p + 1 < self.pat.len() => match self.pat[p + 1] {
                    b'b' => match self.match_balance(s, p + 2)? {
                        Some(next) => {
                            s = next;
                            p += 4;
                            continue 'outer;
                        }
                        None => break None,
                    },
                    b'f' => {
                        p += 2;
                        if p >= self.pat.len() || self.pat[p] != b'[' {
                            return Err("missing '[' after '%f' in pattern".into());
                        }
                        let ep = self.class_end(p)?;
                        let previous = if s == 0 { 0 } else { self.src[s - 1] };
                        let current = if s < self.src.len() { self.src[s] } else { 0 };
                        if !self.match_bracket_class(previous, p, ep - 1)
                            && self.match_bracket_class(current, p, ep - 1)
                        {
                            p = ep;
                            continue 'outer;
                        }
                        break None;
                    }
                    d @ b'0'..=b'9' => match self.match_capture(s, d)? {
                        Some(next) => {
                            s = next;
                            p += 2;
                            continue 'outer;
                        }
                        None => break None,
                    },
                    _ => {}
                },
                _ => {}
            }
            // A single item, with its quantifier.
            let ep = self.class_end(p)?;
            let epc = if ep < self.pat.len() { self.pat[ep] } else { 0 };
            if !self.single_match(s, p, ep) {
                if epc == b'*' || epc == b'?' || epc == b'-' {
                    p = ep + 1;
                    continue 'outer;
                }
                break None;
            }
            match epc {
                b'?' => {
                    if let Some(res) = self.do_match(s + 1, ep + 1)? {
                        break Some(res);
                    }
                    p = ep + 1;
                    continue 'outer;
                }
                b'+' => break self.max_expand(s + 1, p, ep)?,
                b'*' => break self.max_expand(s, p, ep)?,
                b'-' => break self.min_expand(s, p, ep)?,
                _ => {
                    s += 1;
                    p = ep;
                    continue 'outer;
                }
            }
        };
        self.depth += 1;
        Ok(result)
    }

    /// A match of the whole pattern starting exactly at `s`.
    pub fn match_at(&mut self, s: usize) -> MatchResult {
        self.reset();
        self.do_match(s, 0)
    }
}

/// The last match on this thread: the subject's span and the captures.
pub struct MatchState {
    pub start: usize,
    pub end: usize,
    pub level: usize,
    pub capture: [Capture; MAX_CAPTURES],
    /// The last pattern read for [`simple_of`], so a `gmatch` step
    /// reads it once, not once per match.
    kept: Kept,
}

const KEPT: usize = 32;

#[derive(Clone, Copy)]
struct Kept {
    len: usize,
    pat: [u8; KEPT],
    simple: Option<(ByteSet, usize)>,
}

impl MatchState {
    const EMPTY: MatchState = MatchState {
        start: 0,
        end: 0,
        level: 0,
        capture: [Capture { start: 0, len: 0 }; MAX_CAPTURES],
        kept: Kept {
            len: usize::MAX,
            pat: [0; KEPT],
            simple: None,
        },
    };
}

thread_local! {
    // No destructor and a constant start, so a read is a plain thread-local
    // access.
    pub static STATE: RefCell<MatchState> = const { RefCell::new(MatchState::EMPTY) };
    static ERROR: RefCell<String> = const { RefCell::new(String::new()) };
}

/// Use this thread's [`STATE`] in the caller's own body: a closure given to
/// `LocalKey::with` may be compiled as a function apart from it, which a
/// step taken once per match would pay for.
#[inline(always)]
fn with_state<R>(f: impl FnOnce(&RefCell<MatchState>) -> R) -> R {
    let st = STATE.with(std::ptr::from_ref);
    // SAFETY: the state has no destructor, so it lives as long as the
    // thread, and the borrow ends with this call.
    f(unsafe { &*st })
}

fn record(m: &Matcher<'_>, start: usize, end: usize) {
    STATE.with(|st| {
        let mut st = st.borrow_mut();
        st.start = start;
        st.end = end;
        st.level = m.level;
        st.capture[..m.level].copy_from_slice(m.opened());
    });
}

/// Hold the text of the last pattern error, for `error_text`.
pub fn set_error(e: String) {
    ERROR.with(|slot| *slot.borrow_mut() = e);
}

/// The text of the last pattern error.
pub fn error_text() -> String {
    ERROR.with(|slot| slot.borrow().clone())
}

fn record_error(e: String) -> i64 {
    set_error(e);
    -2
}

/// Lua's `posrelatI`: a 1-based position, negative from the end.
pub fn position(pos: i64, len: usize) -> usize {
    let len = len as i64;
    if pos > 0 {
        pos as usize
    } else if pos == 0 || pos < -len {
        1
    } else {
        (len + pos + 1) as usize
    }
}

/// `string.find`/`string.match`'s search: the first match at or after
/// byte `init`, honouring a leading `^`. The match's start, or -1 for
/// none, or -2 with the error recorded.
pub fn find(src: &[u8], pat: &[u8], init: usize) -> i64 {
    let (anchor, pat) = match pat.first() {
        Some(b'^') => (true, &pat[1..]),
        _ => (false, pat),
    };
    let mut m = Matcher::new(src, pat);
    let mut s = init;
    loop {
        match m.match_at(s) {
            Ok(Some(e)) => {
                record(&m, s, e);
                return s as i64;
            }
            Ok(None) => {}
            Err(e) => return record_error(e),
        }
        s += 1;
        if s > src.len() || anchor {
            return -1;
        }
    }
}

/// A match exactly at byte `s`, for the `gmatch`/`gsub` loops, which
/// step the position themselves: the match's end, -1 or -2.
pub fn match_here(src: &[u8], pat: &[u8], s: usize) -> i64 {
    let mut m = Matcher::new(src, pat);
    match m.match_at(s) {
        Ok(Some(e)) => {
            record(&m, s, e);
            e as i64
        }
        Ok(None) => -1,
        Err(e) => record_error(e),
    }
}

/// The first match at or after byte `init` that does not end at `last`,
/// as `gmatch` takes it (an empty match where the last one ended is
/// passed over): its end, -1 when none is left, or -2 for an error. One
/// matcher serves every start the scan tries.
pub fn gmatch_next(src: &[u8], pat: &[u8], init: usize, last: i64) -> i64 {
    match with_state(|st| gmatch_next_simple(st, src, pat, init, last)) {
        Some(end) => end,
        None => gmatch_next_general(src, pat, init, last),
    }
}

/// [`gmatch_next`] for a pattern [`simple_of`] reads, None for another.
#[inline]
fn gmatch_next_simple(
    st: &RefCell<MatchState>,
    src: &[u8],
    pat: &[u8],
    init: usize,
    last: i64,
) -> Option<i64> {
    let mut st = st.borrow_mut();
    let (set, min) = simple_of(&mut st.kept, pat)?;
    let Some((start, end)) = gmatch_next_run(src, &set, min, init, last) else {
        return Some(-1);
    };
    st.start = start;
    st.end = end;
    st.level = 0;
    Some(end as i64)
}

/// The first match at or after `init` of a pattern of one item and `+`
/// or `*` that does not end at `last`: the bytes the item takes, scanned
/// directly.
#[inline]
fn gmatch_next_run(
    src: &[u8],
    set: &ByteSet,
    min: usize,
    init: usize,
    last: i64,
) -> Option<(usize, usize)> {
    let mut at = init;
    while at <= src.len() {
        let mut e = at;
        while e < src.len() && set.contains(src[e]) {
            e += 1;
        }
        if e - at >= min && e as i64 != last {
            return Some((at, e));
        }
        at += 1;
    }
    None
}

/// The set and fewest repeats of a pattern that is one item (a class, a
/// set, `.` or a byte) followed by `+` or `*`, with no anchor and no
/// capture: such a pattern matches the longest run of the set from a
/// start, so no backtracking is needed. None for any other pattern, which
/// the general matcher reads. The last pattern read is kept in `kept`.
fn simple_of(kept: &mut Kept, pat: &[u8]) -> Option<(ByteSet, usize)> {
    if pat.len() > KEPT {
        return read_simple(pat);
    }
    if kept.len != pat.len() || kept.pat[..pat.len()] != *pat {
        kept.simple = read_simple(pat);
        kept.pat[..pat.len()].copy_from_slice(pat);
        kept.len = pat.len();
    }
    kept.simple
}

fn read_simple(pat: &[u8]) -> Option<(ByteSet, usize)> {
    let first = *pat.first()?;
    if matches!(first, b'^' | b'(' | b')' | b'$') {
        return None;
    }
    let m = Matcher::new(b"", pat);
    let ep = m.class_end(0).ok()?;
    let min = match pat.get(ep) {
        Some(b'+') => 1,
        Some(b'*') => 0,
        _ => return None,
    };
    if ep + 1 != pat.len() {
        return None;
    }
    let set = match first {
        ESC => {
            let class = *pat.get(1)?;
            if class.is_ascii_digit() || matches!(class, b'b' | b'f') {
                return None;
            }
            ByteSet(class_set(class))
        }
        b'[' => m.set_of(0, ep - 1),
        b'.' => ByteSet([u64::MAX; 4]),
        byte => {
            let mut set = ByteSet([0; 4]);
            set.add(byte);
            set
        }
    };
    Some((set, min))
}

fn gmatch_next_general(src: &[u8], pat: &[u8], init: usize, last: i64) -> i64 {
    let mut m = Matcher::new(src, pat);
    let mut at = init;
    while at <= src.len() {
        match m.match_at(at) {
            Ok(Some(e)) if e as i64 != last => {
                record(&m, at, e);
                return e as i64;
            }
            Ok(_) => {}
            Err(e) => return record_error(e),
        }
        at += 1;
    }
    -1
}

/// `%0`..`%9` and `%%` in a `gsub` replacement string, with the last
/// match's captures. An error names the misuse.
pub fn expand(src: &[u8], repl: &[u8], out: &mut Vec<u8>) -> Result<(), String> {
    let mut i = 0;
    while i < repl.len() {
        let c = repl[i];
        i += 1;
        if c != ESC {
            out.push(c);
            continue;
        }
        if i >= repl.len() {
            return Err("invalid use of '%' in replacement string".into());
        }
        let d = repl[i];
        i += 1;
        match d {
            ESC => out.push(ESC),
            b'0' => {
                let (a, b) = STATE.with(|st| (st.borrow().start, st.borrow().end));
                out.extend_from_slice(&src[a..b]);
            }
            b'1'..=b'9' => match capture_text((d - b'1') as usize)? {
                CaptureValue::Bytes(a, b) => out.extend_from_slice(&src[a..b]),
                CaptureValue::Position(p) => out.extend_from_slice(p.to_string().as_bytes()),
            },
            _ => return Err("invalid use of '%' in replacement string".into()),
        }
    }
    Ok(())
}

pub enum CaptureValue {
    Bytes(usize, usize),
    Position(usize),
}

/// Capture `i` of the last match as `get_onecapture` gives it: `%0` (or
/// the only capture of a pattern without any) is the whole match.
///
/// Read once per match, so it is inlined into its callers: the span then
/// stays in registers, and the errors are made out of line.
#[inline]
pub fn capture_text(i: usize) -> Result<CaptureValue, String> {
    with_state(|st| {
        let st = st.borrow();
        if i >= st.level {
            if i == 0 {
                return Ok(CaptureValue::Bytes(st.start, st.end));
            }
            return Err(no_capture(i));
        }
        let Capture { start, len } = st.capture[i];
        match len {
            CAP_UNFINISHED => Err(unfinished_capture()),
            CAP_POSITION => Ok(CaptureValue::Position(start + 1)),
            _ => Ok(CaptureValue::Bytes(start, start + len as usize)),
        }
    })
}

#[cold]
fn no_capture(i: usize) -> String {
    format!("invalid capture index %{}", i + 1)
}

#[cold]
fn unfinished_capture() -> String {
    "unfinished capture".into()
}

#[cfg(test)]
mod tests;
