//! A parsing machine for `GrammarIR`.
//!
//! The interpreter walks `PatternIR` trees on every parse, so each node
//! costs an enum dispatch and a recursive call, and backtracking rides
//! on the Rust call stack. This module compiles the same patterns once,
//! when a grammar is loaded, into a flat instruction sequence executed
//! by a loop with explicit backtrack and call stacks.
//!
//! Compilation happens in memory at load time. Nothing is generated as
//! source, so a grammar stays something a program reads at runtime.
//!
//! The instruction set is the one a PEG needs and no more: match a
//! terminal, call a rule, manage the choice points that make ordered
//! choice and repetition work, and shape the value a rule returns.
//! `Choice` pushes a backtrack entry, `Commit` drops it, and a failure
//! unwinds to the most recent one.
//!
//! Values are built in a single register: a terminal writes what it
//! matched, a sequence leaves the last element's value behind, and a
//! repetition accumulates into a list stack. Rules whose form the
//! compiler does not cover run on the interpreter, so a grammar always
//! parses whether or not the machine can express all of it.

use super::interpreter::GrammarInterpreter;
use super::memo::MemoEntry;
use super::state::{ParseResult, ParsedValue, ParserState, ends_in_word};
use crate::grammar::{CharClass, GrammarIR, PatternIR, RuleIR, RuleModifier};
use std::collections::HashMap;
use zyntax_typed_ast::Span;

/// One instruction. Positions are indices into [`Program::code`].
#[derive(Debug, Clone)]
pub enum Instr {
    /// Match a literal, or fail. `desc` is what a failure reports,
    /// built once here rather than formatted on every mismatch.
    /// A `whole_word` one is not the front of a longer word.
    Literal {
        text: String,
        whole_word: bool,
        desc: String,
    },
    /// Match one character of a class, or fail.
    Class(CharClass),
    /// Match any one character, or fail at end of input.
    AnyChar,
    /// Match the start of input.
    Soi,
    /// Match the end of input.
    Eoi,
    /// Match, consuming nothing, where the next token is on the line of
    /// the token before it.
    SameLine,
    /// Skip whitespace and comments.
    SkipWs,
    /// Set the value register to nothing.
    SetNone,
    /// Enter a rule.
    Call {
        rule: usize,
        /// Bind the rule's value under this name on success.
        binding: Option<String>,
    },
    /// Leave the current rule with the value register as its result.
    Ret,
    /// Skip to `alt` when the byte ahead cannot begin this
    /// alternative. Placed before the alternative's choice point, so
    /// an alternative ruled out this way costs one test rather than
    /// everything it would have run before failing.
    Guard {
        set: usize,
        alt: usize,
        /// What the alternative behind this guard would have reported
        /// had it been tried and failed, or `usize::MAX` for one
        /// nothing can be said about.
        expect: usize,
    },
    /// Push a backtrack entry that resumes at `alt` on failure.
    Choice { alt: usize },
    /// Push the backtrack entry a repetition leaves through. It
    /// behaves as [`Instr::Choice`] does; keeping it apart says
    /// whether a parse gave up on an alternative or finished a loop.
    LoopChoice { alt: usize },
    /// Drop the most recent backtrack entry and continue at `next`.
    Commit { next: usize },
    /// Fail, unwinding to the most recent backtrack entry.
    Fail,
    /// Bind the value register under a name.
    Bind(String),
    /// Wrap the value register as a present optional.
    OptSome,
    /// Set the value register to an absent optional, and bind it under
    /// `binding` so an action can still read the name.
    OptNone { binding: Option<String> },
    /// Open a list for a repetition.
    ListBegin,
    /// Jump to `body` when the open list is empty. Lets a repetition
    /// run its separator on every pass but the first.
    IfEmpty { body: usize },
    /// End one pass of a repetition: append the value register to the
    /// open list and go round again, or leave for `exit` when the pass
    /// consumed nothing or the list is full.
    RepeatEnd {
        body: usize,
        exit: usize,
        max: Option<usize>,
    },
    /// Close a repetition's list into the value register, failing if it
    /// is shorter than `min`.
    ListEnd { min: usize, binding: Option<String> },
    /// Begin a lookahead. `negative` inverts the sense; either way the
    /// position is restored when it ends. `end` is where a negative
    /// lookahead resumes once its inner pattern has failed.
    BeginLook { negative: bool, end: usize },
    /// End a lookahead begun by [`Instr::BeginLook`].
    EndLook { negative: bool },
}

/// One rule's place in a compiled program.
pub struct RuleSlot {
    /// Where the rule's code begins, or `None` for a rule the compiler
    /// could not express, which runs on the interpreter instead.
    pub entry: Option<usize>,
    /// The id this rule memoizes under, shared with the interpreter so
    /// both halves read and write the same packrat entries.
    pub memo_id: usize,
    pub atomic: bool,
    pub name: String,
}

/// A compiled grammar.
///
/// Owns everything it names, so a host compiles a grammar once and
/// keeps the program for every parse against it. Borrowing the
/// grammar instead tied the program to a single parse, which is what
/// made every parse recompile all of it.
#[derive(Default)]
pub struct Program {
    /// Every rule's code, concatenated.
    pub code: Vec<Instr>,
    /// Every rule in the grammar, whether or not the machine runs it.
    pub rules: Vec<RuleSlot>,
    /// Where a rule name lands in [`Self::rules`].
    pub index_of: HashMap<String, usize>,
    /// Rules the compiler could not express, by name. These keep
    /// running on the tree-walking interpreter, so a grammar using a
    /// form the machine does not cover still parses.
    pub unsupported: Vec<String>,
    /// What a guarded alternative expects, named so a guard that skips
    /// one can still say what it was.
    pub expectations: Vec<String>,
    /// The byte sets [`Instr::Guard`] tests against.
    pub sets: Vec<ByteSet>,
}

impl Program {
    /// Instructions emitted, for reporting.
    pub fn len(&self) -> usize {
        self.code.len()
    }

    pub fn is_empty(&self) -> bool {
        self.code.is_empty()
    }

    /// Rules the machine can run.
    pub fn supported(&self) -> usize {
        self.rules.len() - self.unsupported.len()
    }

    /// Fraction of rules the machine can run, as a percentage.
    pub fn coverage(&self) -> f64 {
        if self.rules.is_empty() {
            return 0.0;
        }
        100.0 * self.supported() as f64 / self.rules.len() as f64
    }

    /// Look up a rule by name.
    pub fn rule_index(&self, name: &str) -> Option<usize> {
        self.index_of.get(name).copied()
    }

    /// Whether the machine can run a rule by name.
    pub fn runs(&self, name: &str) -> bool {
        self.rule_index(name)
            .is_some_and(|i| self.rules[i].entry.is_some())
    }
}

/// Compile a grammar into a program.
///
/// `memo_ids` comes from the interpreter, so a rule the machine runs
/// and a rule the interpreter runs memoize under the same id and can
/// reuse each other's results.
///
/// A rule the compiler cannot express is recorded in
/// [`Program::unsupported`] rather than failing the whole grammar, so
/// coverage can grow one form at a time without the machine having to
/// be complete before it is useful.
pub fn compile(grammar: &GrammarIR, memo_ids: &HashMap<String, usize>) -> Program {
    let mut rule_index: Vec<(&String, &RuleIR)> = grammar.rules.iter().collect();
    // A stable order so entry indices are reproducible across runs.
    rule_index.sort_by(|a, b| a.0.cmp(b.0));

    // Rule indices have to exist before any body is compiled, because a
    // rule can call one that appears later.
    let mut index_of: HashMap<String, usize> = HashMap::with_capacity(rule_index.len());
    for (i, (name, _)) in rule_index.iter().enumerate() {
        index_of.insert((*name).clone(), i);
    }

    let firsts = rule_firsts(&rule_index, &index_of);

    // Bodies by name, so a guard can follow a reference to what the
    // rule it names expects.
    let rule_patterns: HashMap<String, &PatternIR> = rule_index
        .iter()
        .map(|(name, rule)| ((*name).clone(), &rule.pattern))
        .collect();

    let mut program = Program {
        code: Vec::new(),
        rules: Vec::with_capacity(rule_index.len()),
        index_of,
        unsupported: Vec::new(),
        sets: Vec::new(),
        expectations: Vec::new(),
    };

    let mut bodies: Vec<Option<Vec<Instr>>> = Vec::with_capacity(rule_index.len());
    for (_, rule) in &rule_index {
        // Both modifiers stop whitespace being skipped between the
        // elements of this rule. They part company over the value: see
        // `RuleSlot::atomic`.
        let atomic = matches!(
            rule.modifier,
            Some(RuleModifier::Atomic) | Some(RuleModifier::Compound)
        );
        let mut out = Vec::new();
        let mut ctx = Ctx {
            index_of: &program.index_of,
            firsts: &firsts,
            sets: &mut program.sets,
            expectations: &mut program.expectations,
            rules: &rule_patterns,
        };
        match emit(&rule.pattern, atomic, &mut ctx, &mut out) {
            Ok(()) => {
                out.push(Instr::Ret);
                bodies.push(Some(out));
            }
            Err(()) => bodies.push(None),
        }
    }

    for (i, (name, rule)) in rule_index.iter().enumerate() {
        let entry = match &bodies[i] {
            Some(body) => {
                let at = program.code.len();
                // Offsets inside a body are relative to its start.
                program.code.extend(body.iter().map(|i| rebase(i, at)));
                Some(at)
            }
            None => {
                program.unsupported.push((*name).clone());
                None
            }
        };
        program.rules.push(RuleSlot {
            entry,
            memo_id: memo_ids.get(*name).copied().unwrap_or(usize::MAX),
            // Only `@` replaces the rule's value with the text it
            // matched. `$` keeps the structured value, which is what
            // lets a rule hold its parts together and still refuse to
            // skip whitespace between them.
            atomic: rule.modifier == Some(RuleModifier::Atomic),
            name: (*name).clone(),
        });
    }

    program
}

// =========================================================================
// First bytes
// =========================================================================

/// The bytes a pattern can begin with.
///
/// `any` means the pattern gives no useful answer: it matches nothing
/// in particular, it can match the empty string, or it is a form this
/// analysis does not read. An alternative whose set is `any` is always
/// tried, which is what the machine did before any of this.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct ByteSet {
    bits: [u64; 4],
    any: bool,
}

impl ByteSet {
    fn empty() -> Self {
        ByteSet {
            bits: [0; 4],
            any: false,
        }
    }

    fn anything() -> Self {
        ByteSet {
            bits: [0; 4],
            any: true,
        }
    }

    fn of(b: u8) -> Self {
        let mut s = ByteSet::empty();
        s.add(b);
        s
    }

    fn add(&mut self, b: u8) {
        self.bits[(b >> 6) as usize] |= 1u64 << (b & 63);
    }

    fn add_range(&mut self, from: char, to: char) {
        if !from.is_ascii() || !to.is_ascii() {
            self.any = true;
            return;
        }
        for b in from as u8..=to as u8 {
            self.add(b);
        }
    }

    fn merge(&mut self, other: &ByteSet) {
        self.any |= other.any;
        for (a, b) in self.bits.iter_mut().zip(other.bits.iter()) {
            *a |= b;
        }
    }

    fn is_any(&self) -> bool {
        self.any
    }

    fn is_empty(&self) -> bool {
        !self.any && self.bits == [0; 4]
    }

    /// Whether a byte can begin this pattern.
    pub fn contains(&self, b: u8) -> bool {
        self.any || self.bits[(b >> 6) as usize] & (1u64 << (b & 63)) != 0
    }
}

/// The bytes a character class can match.
fn class_first(class: &CharClass) -> ByteSet {
    let mut set = ByteSet::empty();
    match class {
        CharClass::Single(c) => {
            if c.is_ascii() {
                set.add(*c as u8);
            } else {
                return ByteSet::anything();
            }
        }
        CharClass::Range(a, b) => set.add_range(*a, *b),
        CharClass::Builtin(name) => match name.as_str() {
            "ASCII_DIGIT" => set.add_range('0', '9'),
            "ASCII_ALPHA" => {
                set.add_range('a', 'z');
                set.add_range('A', 'Z');
            }
            "ASCII_ALPHANUMERIC" => {
                set.add_range('a', 'z');
                set.add_range('A', 'Z');
                set.add_range('0', '9');
            }
            "ASCII_HEX_DIGIT" => {
                set.add_range('0', '9');
                set.add_range('a', 'f');
                set.add_range('A', 'F');
            }
            "NEWLINE" => {
                set.add(b'\n');
                set.add(b'\r');
            }
            _ => return ByteSet::anything(),
        },
        CharClass::Union(classes) => {
            for class in classes {
                set.merge(&class_first(class));
            }
        }
        // A negated class is read as matching anything rather than
        // worked out, since getting it wrong skips an alternative that
        // would have matched.
        CharClass::Negation(_) => return ByteSet::anything(),
    }
    set
}

/// The bytes a pattern can begin with, given what is known of the
/// rules it calls.
///

/// What an alternative would have reported had it been tried and
/// failed.
///
/// A guard decides an alternative on the byte ahead of it and skips the
/// ones that byte rules out, which is the whole point, but a skipped
/// alternative never reaches the code that records what it wanted. The
/// reader is then told only about the alternatives that did run: where
/// a grammar offered a list of types, the message named whichever one
/// happened to be last. Naming it here keeps the saving and the message
/// both.
fn pattern_expectation(
    pattern: &PatternIR,
    rules: &HashMap<String, &PatternIR>,
    depth: usize,
) -> Option<String> {
    // A rule that calls itself, directly or round a cycle, would
    // otherwise be followed forever.
    const DEEPEST: usize = 4;
    if depth > DEEPEST {
        return None;
    }
    match pattern {
        // Follow the reference: what the rule itself expects is what
        // the reader would have been told had it been tried, and
        // matching that is the point.
        PatternIR::RuleRef { rule_name, .. } => rules
            .get(rule_name.as_str())
            .and_then(|inner| pattern_expectation(inner, rules, depth + 1))
            .or_else(|| Some(rule_name.clone())),
        PatternIR::Literal(text) => Some(format!("'{text}'")),
        // What a sequence begins with is what decides whether it is
        // worth trying, so that is what it expects.
        PatternIR::Sequence(items) => items
            .iter()
            .find_map(|p| pattern_expectation(p, rules, depth)),
        PatternIR::Choice(alts) => {
            let named: Vec<String> = alts
                .iter()
                .filter_map(|p| pattern_expectation(p, rules, depth))
                .collect();
            (!named.is_empty()).then(|| named.join(" | "))
        }
        PatternIR::Optional(inner)
        | PatternIR::PositiveLookahead(inner)
        | PatternIR::Repeat { pattern: inner, .. } => pattern_expectation(inner, rules, depth),
        _ => None,
    }
}

/// Anything uncertain answers `any`, so a guard built from this never
/// skips an alternative that could have matched.
fn pattern_first(
    pattern: &PatternIR,
    index_of: &HashMap<String, usize>,
    rules: &[ByteSet],
) -> ByteSet {
    match pattern {
        PatternIR::Literal(s) => match s.as_bytes().first() {
            Some(b) => ByteSet::of(*b),
            // An empty literal matches without consuming.
            None => ByteSet::anything(),
        },
        PatternIR::CharClass(c) => class_first(c),
        PatternIR::Any => ByteSet::anything(),
        // These match without consuming, so the byte ahead says
        // nothing about them.
        PatternIR::StartOfInput
        | PatternIR::EndOfInput
        | PatternIR::SameLine
        | PatternIR::Whitespace => ByteSet::anything(),
        PatternIR::RuleRef { rule_name, .. } => match rule_name.as_str() {
            "ASCII_DIGIT" | "ASCII_ALPHA" | "ASCII_ALPHANUMERIC" | "ASCII_HEX_DIGIT" => {
                class_first(&CharClass::Builtin(rule_name.clone()))
            }
            name => match index_of.get(name) {
                Some(i) => rules[*i],
                None => ByteSet::anything(),
            },
        },
        // Only the first element is read. A sequence whose first
        // element can match empty would need the second as well, and
        // whitespace between them can start with anything, so the
        // first element answering `any` ends it there.
        PatternIR::Sequence(items) => match items.first() {
            Some(first) => pattern_first(first, index_of, rules),
            None => ByteSet::anything(),
        },
        PatternIR::Choice(alts) => {
            let mut set = ByteSet::empty();
            for alt in alts {
                set.merge(&pattern_first(alt, index_of, rules));
            }
            set
        }
        // These match the empty string, so any byte can follow them.
        PatternIR::Optional(_) => ByteSet::anything(),
        PatternIR::Repeat { min, .. } if *min == 0 => ByteSet::anything(),
        // A repetition skips whitespace before its first pass.
        PatternIR::Repeat { .. } => ByteSet::anything(),
        PatternIR::PositiveLookahead(_) | PatternIR::NegativeLookahead(_) => ByteSet::anything(),
    }
}

/// Work out what byte each rule can begin with.
///
/// Rules call each other, so this grows the answer until it stops
/// changing. A rule left with nothing can begin with no byte at all,
/// which for a rule reachable only through itself is true but not
/// worth trusting, so it reads as `any`.
fn rule_firsts(rules: &[(&String, &RuleIR)], index_of: &HashMap<String, usize>) -> Vec<ByteSet> {
    let mut firsts = vec![ByteSet::empty(); rules.len()];
    loop {
        let mut changed = false;
        for (i, (_, rule)) in rules.iter().enumerate() {
            let next = pattern_first(&rule.pattern, index_of, &firsts);
            if next != firsts[i] {
                firsts[i] = next;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    for set in firsts.iter_mut() {
        if set.is_empty() {
            *set = ByteSet::anything();
        }
    }
    firsts
}

/// Shift a body-relative jump target to where the body was placed.
fn rebase(instr: &Instr, base: usize) -> Instr {
    let mut out = instr.clone();
    match &mut out {
        Instr::Guard { alt, .. } => *alt += base,
        Instr::Choice { alt } => *alt += base,
        Instr::LoopChoice { alt } => *alt += base,
        Instr::Commit { next } => *next += base,
        Instr::IfEmpty { body } => *body += base,
        Instr::RepeatEnd { body, exit, .. } => {
            *body += base;
            *exit += base;
        }
        Instr::BeginLook { end, .. } => *end += base,
        _ => {}
    }
    out
}

/// The binding a repetition or optional accumulates into.
///
/// Only a bound rule reference directly under the operator collects;
/// a binding nested deeper keeps whatever the last pass wrote, which
/// is what the interpreter does.
fn direct_binding(pattern: &PatternIR) -> Option<String> {
    match pattern {
        PatternIR::RuleRef {
            binding: Some(name),
            ..
        } => Some(name.clone()),
        _ => None,
    }
}

/// Emit code for one pattern, appending to `out`.
///
/// Returns `Err(())` for a form the machine does not cover yet, which
/// drops the whole rule to the interpreter rather than emitting
/// something that would parse differently.
/// What emitting needs to know beyond the pattern itself.
struct Ctx<'a> {
    index_of: &'a HashMap<String, usize>,
    /// What byte each rule can begin with.
    firsts: &'a [ByteSet],
    /// Sets the guards test against, collected as they are emitted.
    sets: &'a mut Vec<ByteSet>,
    /// What each guarded alternative expects, collected alongside.
    expectations: &'a mut Vec<String>,
    /// Rule bodies, so a reference can be followed to what it expects.
    rules: &'a HashMap<String, &'a PatternIR>,
}

fn emit(
    pattern: &PatternIR,
    atomic: bool,
    ctx: &mut Ctx<'_>,
    out: &mut Vec<Instr>,
) -> Result<(), ()> {
    match pattern {
        PatternIR::Literal(s) => {
            out.push(Instr::Literal {
                text: s.clone(),
                whole_word: !atomic && ends_in_word(s),
                desc: format!("'{}'", s),
            });
            Ok(())
        }
        PatternIR::CharClass(c) => {
            out.push(Instr::Class(c.clone()));
            Ok(())
        }
        PatternIR::Any => {
            out.push(Instr::AnyChar);
            Ok(())
        }
        PatternIR::StartOfInput => {
            out.push(Instr::Soi);
            Ok(())
        }
        PatternIR::EndOfInput => {
            out.push(Instr::Eoi);
            Ok(())
        }
        PatternIR::SameLine => {
            out.push(Instr::SameLine);
            Ok(())
        }
        PatternIR::Whitespace => {
            out.push(Instr::SkipWs);
            out.push(Instr::SetNone);
            Ok(())
        }
        PatternIR::RuleRef { rule_name, binding } => {
            // The built-in names win over a grammar rule of the same
            // name, the order the interpreter resolves them in.
            match rule_name.as_str() {
                "SOI" => out.push(Instr::Soi),
                "EOI" => out.push(Instr::Eoi),
                "SAME_LINE" => out.push(Instr::SameLine),
                "ANY" => out.push(Instr::AnyChar),
                "ASCII_DIGIT" | "ASCII_ALPHA" | "ASCII_ALPHANUMERIC" | "ASCII_HEX_DIGIT" => {
                    out.push(Instr::Class(CharClass::Builtin(rule_name.clone())))
                }
                name => {
                    let rule = *ctx.index_of.get(name).ok_or(())?;
                    out.push(Instr::Call {
                        rule,
                        binding: binding.clone(),
                    });
                    return Ok(());
                }
            }
            if let Some(name) = binding {
                out.push(Instr::Bind(name.clone()));
            }
            Ok(())
        }
        PatternIR::Sequence(items) => {
            if items.is_empty() {
                out.push(Instr::SetNone);
                return Ok(());
            }
            for (i, item) in items.iter().enumerate() {
                if !atomic && i > 0 {
                    out.push(Instr::SkipWs);
                }
                emit(item, atomic, ctx, out)?;
            }
            Ok(())
        }
        PatternIR::Choice(alts) => {
            if alts.is_empty() {
                out.push(Instr::Fail);
                return Ok(());
            }
            // Each alternative but the last is guarded by a choice
            // point: on failure the machine resumes at the next one.
            let mut commit_sites = Vec::new();
            for (i, alt) in alts.iter().enumerate() {
                let last = i + 1 == alts.len();
                // The last alternative has nowhere to skip to, so it
                // is tried whatever the byte ahead says.
                let guard_site = if last {
                    None
                } else {
                    let set = pattern_first(alt, ctx.index_of, ctx.firsts);
                    if set.is_any() {
                        None
                    } else {
                        ctx.sets.push(set);
                        let expect = match pattern_expectation(alt, ctx.rules, 0) {
                            Some(named) => {
                                ctx.expectations.push(named);
                                ctx.expectations.len() - 1
                            }
                            None => usize::MAX,
                        };
                        out.push(Instr::Guard {
                            set: ctx.sets.len() - 1,
                            alt: usize::MAX,
                            expect,
                        });
                        Some(out.len() - 1)
                    }
                };
                let choice_site = if last {
                    None
                } else {
                    out.push(Instr::Choice { alt: usize::MAX });
                    Some(out.len() - 1)
                };
                emit(alt, atomic, ctx, out)?;
                if let Some(site) = choice_site {
                    out.push(Instr::Commit { next: usize::MAX });
                    commit_sites.push(out.len() - 1);
                    let here = out.len();
                    if let Instr::Choice { alt } = &mut out[site] {
                        *alt = here;
                    }
                    if let Some(site) = guard_site {
                        if let Instr::Guard { alt, .. } = &mut out[site] {
                            *alt = here;
                        }
                    }
                }
            }
            let end = out.len();
            for site in commit_sites {
                if let Instr::Commit { next } = &mut out[site] {
                    *next = end;
                }
            }
            Ok(())
        }
        PatternIR::Optional(inner) => {
            out.push(Instr::Choice { alt: usize::MAX });
            let site = out.len() - 1;
            emit(inner, atomic, ctx, out)?;
            out.push(Instr::OptSome);
            out.push(Instr::Commit { next: usize::MAX });
            let commit_site = out.len() - 1;
            let absent = out.len();
            out.push(Instr::OptNone {
                binding: direct_binding(inner),
            });
            let end = out.len();
            if let Instr::Choice { alt } = &mut out[site] {
                *alt = absent;
            }
            if let Instr::Commit { next } = &mut out[commit_site] {
                *next = end;
            }
            Ok(())
        }
        PatternIR::Repeat {
            pattern,
            min,
            max,
            separator,
        } => {
            // Whitespace is skipped before every pass, including the
            // first, and the choice point is taken after it, so a pass
            // that fails leaves the position past that whitespace.
            out.push(Instr::ListBegin);
            let top = out.len();
            if !atomic {
                out.push(Instr::SkipWs);
            }
            out.push(Instr::LoopChoice { alt: usize::MAX });
            let choice_site = out.len() - 1;
            let mut empty_site = None;
            if let Some(sep) = separator {
                out.push(Instr::IfEmpty { body: usize::MAX });
                empty_site = Some(out.len() - 1);
                emit(sep, atomic, ctx, out)?;
                if !atomic {
                    out.push(Instr::SkipWs);
                }
            }
            let body = out.len();
            if let Some(site) = empty_site {
                if let Instr::IfEmpty { body: target } = &mut out[site] {
                    *target = body;
                }
            }
            emit(pattern, atomic, ctx, out)?;
            out.push(Instr::RepeatEnd {
                body: top,
                exit: usize::MAX,
                max: *max,
            });
            let repeat_site = out.len() - 1;
            let exit = out.len();
            if let Instr::LoopChoice { alt } = &mut out[choice_site] {
                *alt = exit;
            }
            if let Instr::RepeatEnd { exit: target, .. } = &mut out[repeat_site] {
                *target = exit;
            }
            out.push(Instr::ListEnd {
                min: *min,
                binding: direct_binding(pattern),
            });
            Ok(())
        }
        PatternIR::PositiveLookahead(inner) => {
            out.push(Instr::BeginLook {
                negative: false,
                end: usize::MAX,
            });
            let site = out.len() - 1;
            emit(inner, atomic, ctx, out)?;
            out.push(Instr::EndLook { negative: false });
            let here = out.len();
            if let Instr::BeginLook { end, .. } = &mut out[site] {
                *end = here;
            }
            Ok(())
        }
        PatternIR::NegativeLookahead(inner) => {
            out.push(Instr::BeginLook {
                negative: true,
                end: usize::MAX,
            });
            let site = out.len() - 1;
            emit(inner, atomic, ctx, out)?;
            out.push(Instr::EndLook { negative: true });
            let here = out.len();
            if let Instr::BeginLook { end, .. } = &mut out[site] {
                *end = here;
            }
            Ok(())
        }
    }
}

// =========================================================================
// Execution
// =========================================================================

/// Why a backtrack entry was pushed.
#[derive(Clone, Copy)]
enum CpKind {
    /// An alternative to try.
    Alt,
    /// A repetition to leave.
    Loop,
    /// A lookahead in progress.
    Look { negative: bool },
}

/// A point to resume from when something fails.
struct Choicepoint {
    pc: usize,
    pos: usize,
    bindings: usize,
    lists: usize,
    kind: CpKind,
    /// Instructions run when this entry was pushed, so abandoning it
    /// says how much work the alternative did before giving up.
    steps: u64,
    /// Work already written off when this entry was pushed. An
    /// alternative inside an abandoned alternative would otherwise
    /// have its instructions counted once at every level above it.
    wasted: u64,
}

/// One rule in flight.
struct Frame {
    rule: usize,
    /// Where to resume in the caller, or `usize::MAX` for the rule the
    /// machine was entered on.
    return_pc: usize,
    start_pos: usize,
    /// The caller's bindings, restored when the rule leaves.
    bindings: usize,
    /// Stack depths on entry, so a failing rule leaves nothing behind.
    cp_floor: usize,
    list_floor: usize,
}

/// What entering a rule decided.
enum Enter {
    /// Run the body from this frame.
    Run(Frame),
    /// The memo already had a result.
    Value(ParsedValue),
    /// The memo already had a failure, or the rule is left-recursive.
    Fail,
}

/// Enter a rule: check the memo, mark it in progress, and open a
/// binding scope. This is the interpreter's rule prologue, so both
/// halves agree on what a rule costs and what it remembers.
fn enter(
    program: &Program,
    rule: usize,
    state: &mut ParserState<'_>,
    return_pc: usize,
    cp_floor: usize,
    list_floor: usize,
) -> Enter {
    let memo_id = program.rules[rule].memo_id;
    let start_pos = state.pos();

    if let Some(entry) = state.check_memo(memo_id) {
        return match entry.clone() {
            MemoEntry::Success { value, end_pos } => {
                state.set_pos(end_pos);
                Enter::Value(value)
            }
            MemoEntry::Failure => {
                state.set_pos(start_pos);
                let _: ParseResult<()> = state.fail("memoized failure");
                Enter::Fail
            }
            MemoEntry::InProgress => {
                state.set_pos(start_pos);
                let _: ParseResult<()> = state.fail("left recursion detected");
                Enter::Fail
            }
        };
    }
    state.store_memo(memo_id, MemoEntry::InProgress);

    // Each rule has its own binding scope, so an inner rule cannot
    // overwrite a name its caller is still holding.
    let bindings = state.save_bindings();
    state.clear_bindings();

    Enter::Run(Frame {
        rule,
        return_pc,
        start_pos,
        bindings,
        cp_floor,
        list_floor,
    })
}

/// Counts of the work a parse did, reported under ZYNPEG_MACHINE_STATS.
///
/// Each count stands for allocation the parse cannot avoid today: a
/// character class builds a string per character, a bind owns its name
/// twice, an atomic rule copies the text it matched, and a memo entry
/// holds a deep clone of a rule's whole value. Which of those to
/// attack is a question about their counts, not their plausibility.
#[derive(Default)]
struct Stats {
    calls: u64,
    memo_hits: u64,
    memo_stores: u64,
    classes: u64,
    literals: u64,
    binds: u64,
    atomic_rets: u64,
    actions: u64,
    fails: u64,
    skip_ws: u64,
    alt_fail_cold: u64,
    alt_fail_warm: u64,
    loop_exits: u64,
    steps: u64,
    wasted_steps: u64,
    guarded: u64,
}

/// Whether to count, read once per process.
fn stats_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("ZYNPEG_MACHINE_STATS").is_some())
}

impl Stats {
    fn report(&self, input: usize) {
        let per = |n: u64| n as f64 / input.max(1) as f64;
        eprintln!(
            "[MACHINE] {} bytes  calls {} ({:.2}/byte)  memo hit {} store {}  \
             class {} ({:.2}/byte)  literal {}  bind {} ({:.2}/byte)  \
             atomic-ret {}  action {}  fail {}",
            input,
            self.calls,
            per(self.calls),
            self.memo_hits,
            self.memo_stores,
            self.classes,
            per(self.classes),
            self.literals,
            self.binds,
            per(self.binds),
            self.atomic_rets,
            self.actions,
            self.fails,
        );
        eprintln!(
            "[MACHINE] skip-ws {} ({:.2}/byte)",
            self.skip_ws,
            per(self.skip_ws)
        );
        let alts = self.alt_fail_cold + self.alt_fail_warm;
        eprintln!(
            "[MACHINE] alternatives abandoned {} : {} consumed nothing ({:.0}%), {} had consumed input",
            alts,
            self.alt_fail_cold,
            100.0 * self.alt_fail_cold as f64 / alts.max(1) as f64,
            self.alt_fail_warm,
        );
        eprintln!("[MACHINE] repetitions ended {}", self.loop_exits);
        eprintln!(
            "[MACHINE] instructions {} : {} run inside alternatives later abandoned ({:.0}%)",
            self.steps,
            self.wasted_steps,
            100.0 * self.wasted_steps as f64 / self.steps.max(1) as f64,
        );
        eprintln!(
            "[MACHINE] alternatives skipped on the byte ahead {}",
            self.guarded
        );
    }
}

/// Run a compiled rule.
///
/// The caller has already checked that `rule` has machine code; a rule
/// it calls that does not is run by the interpreter and its result
/// taken back here.
pub fn run(
    program: &Program,
    interp: &GrammarInterpreter<'_>,
    rule: usize,
    state: &mut ParserState<'_>,
) -> ParseResult<ParsedValue> {
    let mut stats = Stats::default();
    let input = state.input_len();
    let result = run_counted(program, interp, rule, state, &mut stats);
    if stats_enabled() {
        stats.report(input);
    }
    result
}

fn run_counted(
    program: &Program,
    interp: &GrammarInterpreter<'_>,
    rule: usize,
    state: &mut ParserState<'_>,
    stats: &mut Stats,
) -> ParseResult<ParsedValue> {
    let counting = stats_enabled();
    let mut frames: Vec<Frame> = Vec::with_capacity(64);
    let mut cps: Vec<Choicepoint> = Vec::with_capacity(64);
    let mut lists: Vec<Vec<ParsedValue>> = Vec::with_capacity(16);
    let mut v = ParsedValue::None;

    let mut pc = match enter(program, rule, state, usize::MAX, 0, 0) {
        Enter::Run(frame) => {
            let entry = program.rules[frame.rule].entry.expect("machine rule");
            frames.push(frame);
            entry
        }
        Enter::Value(value) => {
            let end = state.pos();
            return ParseResult::Success(value, end);
        }
        Enter::Fail => return ParseResult::Failure(state.furthest_error()),
    };

    'step: loop {
        let mut failed = false;
        if counting {
            stats.steps += 1;
        }

        match &program.code[pc] {
            Instr::Literal {
                text,
                whole_word,
                desc,
            } => {
                if state.check(text) && !(*whole_word && state.word_goes_on(text.len())) {
                    for _ in text.chars() {
                        state.advance();
                    }
                    v = ParsedValue::None;
                    pc += 1;
                    if counting {
                        stats.literals += 1;
                    }
                } else {
                    let _: ParseResult<()> = state.fail(desc);
                    failed = true;
                    if counting {
                        stats.fails += 1;
                    }
                }
            }

            Instr::Class(class) => match interp.execute_char_class(class, state) {
                ParseResult::Success(value, _) => {
                    v = value;
                    pc += 1;
                    if counting {
                        stats.classes += 1;
                    }
                }
                ParseResult::Failure(_) => {
                    failed = true;
                    if counting {
                        stats.fails += 1;
                    }
                }
            },

            Instr::AnyChar => match state.advance() {
                Some(c) => {
                    v = ParsedValue::Text(c.to_string());
                    pc += 1;
                }
                None => {
                    let _: ParseResult<()> = state.fail("any character");
                    failed = true;
                }
            },

            Instr::Soi => {
                if state.pos() == 0 {
                    v = ParsedValue::None;
                    pc += 1;
                } else {
                    let _: ParseResult<()> = state.fail("start of input");
                    failed = true;
                }
            }

            Instr::Eoi => {
                if state.is_eof() {
                    v = ParsedValue::None;
                    pc += 1;
                } else {
                    let _: ParseResult<()> = state.fail("end of input");
                    failed = true;
                }
            }

            Instr::SameLine => match state.same_line() {
                ParseResult::Success(..) => {
                    v = ParsedValue::None;
                    pc += 1;
                }
                ParseResult::Failure(_) => failed = true,
            },

            Instr::SkipWs => {
                state.skip_ws();
                pc += 1;
                if counting {
                    stats.skip_ws += 1;
                }
            }

            Instr::SetNone => {
                v = ParsedValue::None;
                pc += 1;
            }

            Instr::Bind(name) => {
                state.set_binding(name, v.clone());
                pc += 1;
                if counting {
                    stats.binds += 1;
                }
            }

            Instr::Fail => failed = true,

            Instr::Guard { set, alt, expect } => {
                // No byte ahead means nothing this guard protects can
                // match, since a set that admits the empty string is
                // never given one.
                let admits = state
                    .peek_byte()
                    .is_some_and(|b| program.sets[*set].contains(b));
                if admits {
                    pc += 1;
                } else {
                    // Skipped, but not silently: what it would have
                    // reported still belongs at this position, or the
                    // reader is told about the alternatives that ran
                    // and not the one they meant.
                    if let Some(named) = program.expectations.get(*expect) {
                        state.note_expected(named);
                    }
                    pc = *alt;
                    if counting {
                        stats.guarded += 1;
                    }
                }
            }

            Instr::Choice { alt } | Instr::LoopChoice { alt } => {
                cps.push(Choicepoint {
                    pc: *alt,
                    pos: state.pos(),
                    bindings: state.save_bindings(),
                    lists: lists.len(),
                    kind: match &program.code[pc] {
                        Instr::LoopChoice { .. } => CpKind::Loop,
                        _ => CpKind::Alt,
                    },
                    steps: stats.steps,
                    wasted: stats.wasted_steps,
                });
                pc += 1;
            }

            Instr::Commit { next } => {
                cps.pop();
                pc = *next;
            }

            Instr::OptSome => {
                let inner = std::mem::replace(&mut v, ParsedValue::None);
                v = ParsedValue::Optional(Some(Box::new(inner)));
                pc += 1;
            }

            Instr::OptNone { binding } => {
                if let Some(name) = binding {
                    state.set_binding(name, ParsedValue::Optional(None));
                }
                v = ParsedValue::Optional(None);
                pc += 1;
            }

            Instr::ListBegin => {
                lists.push(Vec::new());
                pc += 1;
            }

            Instr::IfEmpty { body } => {
                if lists.last().is_some_and(|l| l.is_empty()) {
                    pc = *body;
                } else {
                    pc += 1;
                }
            }

            Instr::RepeatEnd { body, exit, max } => {
                let cp = cps.pop().expect("repetition choice point");
                if state.pos() == cp.pos {
                    // A pass that consumed nothing would repeat
                    // forever. Drop it and leave.
                    state.restore_bindings(cp.bindings);
                    pc = *exit;
                } else {
                    let item = std::mem::replace(&mut v, ParsedValue::None);
                    let list = lists.last_mut().expect("repetition list");
                    list.push(item);
                    pc = match max {
                        Some(m) if list.len() >= *m => *exit,
                        _ => *body,
                    };
                }
            }

            Instr::ListEnd { min, binding } => {
                let items = lists.pop().expect("repetition list");
                if items.len() < *min {
                    let _: ParseResult<()> = state.fail(&format!(
                        "expected at least {} items, got {}",
                        min,
                        items.len()
                    ));
                    failed = true;
                } else {
                    if let Some(name) = binding {
                        state.set_binding(name, ParsedValue::List(items.clone()));
                        if counting {
                            stats.binds += 1;
                        }
                    }
                    v = ParsedValue::List(items);
                    pc += 1;
                }
            }

            Instr::BeginLook { negative, end } => {
                cps.push(Choicepoint {
                    pc: *end,
                    pos: state.pos(),
                    bindings: state.save_bindings(),
                    lists: lists.len(),
                    kind: CpKind::Look {
                        negative: *negative,
                    },
                    steps: stats.steps,
                    wasted: stats.wasted_steps,
                });
                pc += 1;
            }

            Instr::EndLook { negative } => {
                // The inner pattern matched. Either way the lookahead
                // consumes nothing, so unwind to where it began.
                let floor = frames.last().map_or(0, |f| f.cp_floor);
                let mut resumed = None;
                while cps.len() > floor {
                    let cp = cps.pop().expect("lookahead choice point");
                    if matches!(cp.kind, CpKind::Look { .. }) {
                        resumed = Some(cp);
                        break;
                    }
                }
                let cp = resumed.expect("lookahead choice point");
                state.set_pos(cp.pos);
                state.restore_bindings(cp.bindings);
                lists.truncate(cp.lists);
                if *negative {
                    let _: ParseResult<()> = state.fail("negative lookahead matched");
                    failed = true;
                } else {
                    v = ParsedValue::None;
                    pc += 1;
                }
            }

            Instr::Call { rule: callee, .. } => {
                let callee = *callee;
                match program.rules[callee].entry {
                    Some(entry) => {
                        match enter(program, callee, state, pc + 1, cps.len(), lists.len()) {
                            Enter::Run(frame) => {
                                frames.push(frame);
                                pc = entry;
                                if counting {
                                    stats.calls += 1;
                                }
                            }
                            Enter::Value(value) => {
                                if let Instr::Call {
                                    binding: Some(name),
                                    ..
                                } = &program.code[pc]
                                {
                                    state.set_binding(name, value.clone());
                                    if counting {
                                        stats.binds += 1;
                                    }
                                }
                                v = value;
                                pc += 1;
                                if counting {
                                    stats.memo_hits += 1;
                                }
                            }
                            Enter::Fail => {
                                failed = true;
                                if counting {
                                    stats.memo_hits += 1;
                                }
                            }
                        }
                    }
                    // A form the machine does not express yet. The
                    // interpreter runs that rule and hands the value
                    // back, so coverage can grow one rule at a time.
                    None => {
                        let slot = &program.rules[callee];
                        match interp.execute_rule_with_id(
                            interp.machine_rule(callee),
                            slot.memo_id,
                            state,
                        ) {
                            ParseResult::Success(value, _) => {
                                if let Instr::Call {
                                    binding: Some(name),
                                    ..
                                } = &program.code[pc]
                                {
                                    state.set_binding(name, value.clone());
                                }
                                v = value;
                                pc += 1;
                            }
                            ParseResult::Failure(_) => failed = true,
                        }
                    }
                }
            }

            Instr::Ret => {
                let frame = frames.pop().expect("frame");
                let slot = &program.rules[frame.rule];
                let rule_ir = interp.machine_rule(frame.rule);
                let end_pos = state.pos();

                let mut value = std::mem::replace(&mut v, ParsedValue::None);
                if counting && slot.atomic {
                    stats.atomic_rets += 1;
                }
                if slot.atomic {
                    // An atomic rule's value is the text it matched,
                    // which `text()` reads back through this name.
                    let text = state.slice(frame.start_pos, end_pos).to_string();
                    state.set_binding("__text__", ParsedValue::Text(text.clone()));
                    value = ParsedValue::Text(text);
                }

                let produced = match &rule_ir.action {
                    Some(action) => {
                        if counting {
                            stats.actions += 1;
                        }
                        let span = Span::new(frame.start_pos, end_pos);
                        match interp.execute_action(action, state, span) {
                            Ok(result) => Some(result),
                            Err(e) => {
                                let _: ParseResult<()> = state.fail(&e);
                                None
                            }
                        }
                    }
                    None => Some(value),
                };

                state.restore_bindings(frame.bindings);
                lists.truncate(frame.list_floor);
                cps.truncate(frame.cp_floor);

                match produced {
                    Some(result) => {
                        if counting {
                            stats.memo_stores += 1;
                        }
                        state.store_memo_at(
                            frame.start_pos,
                            slot.memo_id,
                            MemoEntry::Success {
                                value: result.clone(),
                                end_pos,
                            },
                        );
                        if frame.return_pc == usize::MAX {
                            return ParseResult::Success(result, end_pos);
                        }
                        if let Instr::Call {
                            binding: Some(name),
                            ..
                        } = &program.code[frame.return_pc - 1]
                        {
                            state.set_binding(name, result.clone());
                            if counting {
                                stats.binds += 1;
                            }
                        }
                        v = result;
                        pc = frame.return_pc;
                    }
                    None => {
                        state.store_memo_at(frame.start_pos, slot.memo_id, MemoEntry::Failure);
                        if frames.is_empty() {
                            return ParseResult::Failure(state.furthest_error());
                        }
                        failed = true;
                    }
                }
            }
        }

        if !failed {
            continue;
        }

        // Unwind to the nearest point that can resume: a choice point
        // in this rule, or the rule itself, whose caller then fails in
        // turn.
        loop {
            let floor = frames.last().map_or(0, |f| f.cp_floor);
            if cps.len() > floor {
                let cp = cps.pop().expect("choice point");
                if counting && matches!(cp.kind, CpKind::Loop) {
                    stats.loop_exits += 1;
                }
                if counting && matches!(cp.kind, CpKind::Alt) {
                    let ran = stats.steps - cp.steps;
                    let already = stats.wasted_steps - cp.wasted;
                    stats.wasted_steps += ran.saturating_sub(already);
                }
                if counting && matches!(cp.kind, CpKind::Alt) {
                    // An alternative that gave up without consuming
                    // anything is one a test on the next byte could
                    // have skipped before it ran.
                    if state.pos() == cp.pos {
                        stats.alt_fail_cold += 1;
                    } else {
                        stats.alt_fail_warm += 1;
                    }
                }
                state.set_pos(cp.pos);
                state.restore_bindings(cp.bindings);
                lists.truncate(cp.lists);
                match cp.kind {
                    CpKind::Alt | CpKind::Loop => {
                        pc = cp.pc;
                        continue 'step;
                    }
                    // The inner pattern failed, which is what a
                    // negative lookahead is looking for.
                    CpKind::Look { negative: true } => {
                        v = ParsedValue::None;
                        pc = cp.pc;
                        continue 'step;
                    }
                    CpKind::Look { negative: false } => continue,
                }
            }

            let frame = frames.pop().expect("frame");
            let slot = &program.rules[frame.rule];
            state.set_pos(frame.start_pos);
            state.restore_bindings(frame.bindings);
            lists.truncate(frame.list_floor);
            state.store_memo_at(frame.start_pos, slot.memo_id, MemoEntry::Failure);
            if frames.is_empty() {
                return ParseResult::Failure(state.furthest_error());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grammar::{GrammarIR, RuleIR};
    use zyntax_typed_ast::TypedASTBuilder;
    use zyntax_typed_ast::type_registry::TypeRegistry;

    fn grammar_with(rules: Vec<(&str, PatternIR)>) -> GrammarIR {
        let mut g = GrammarIR::default();
        for (name, pattern) in rules {
            g.rules.insert(
                name.to_string(),
                RuleIR {
                    name: name.to_string(),
                    pattern,
                    action: None,
                    modifier: None,
                    return_type: None,
                },
            );
        }
        g
    }

    fn ids(grammar: &GrammarIR) -> HashMap<String, usize> {
        grammar
            .rules
            .keys()
            .enumerate()
            .map(|(i, n)| (n.clone(), i))
            .collect()
    }

    fn compiled(grammar: &GrammarIR) -> Program {
        compile(grammar, &ids(grammar))
    }

    /// Run a rule on the machine and report what it produced and how
    /// far it got.
    fn parse(grammar: &GrammarIR, rule: &str, input: &str) -> Option<(ParsedValue, usize)> {
        let interp = GrammarInterpreter::new(grammar);
        let program = compiled(grammar);
        let index = program.rule_index(rule).expect("rule");
        let mut builder = TypedASTBuilder::new();
        let mut registry = TypeRegistry::new();
        let mut state = ParserState::new(input, &mut builder, &mut registry);
        match run(&program, &interp, index, &mut state) {
            ParseResult::Success(v, pos) => Some((v, pos)),
            ParseResult::Failure(_) => None,
        }
    }

    fn lit(s: &str) -> PatternIR {
        PatternIR::Literal(s.to_string())
    }

    #[test]
    fn a_sequence_emits_its_elements_in_order() {
        let g = grammar_with(vec![("r", PatternIR::Sequence(vec![lit("a"), lit("b")]))]);
        let p = compiled(&g);
        assert_eq!(p.unsupported.len(), 0, "a sequence of literals compiles");
        // literal, skip-ws, literal, ret
        assert_eq!(p.code.len(), 4);
        assert!(matches!(p.code[0], Instr::Literal { .. }));
        assert!(matches!(p.code[3], Instr::Ret));
    }

    #[test]
    fn a_choice_guards_every_alternative_but_the_last() {
        let g = grammar_with(vec![(
            "r",
            PatternIR::Choice(vec![lit("a"), lit("b"), lit("c")]),
        )]);
        let p = compiled(&g);
        let choices = p
            .code
            .iter()
            .filter(|i| matches!(i, Instr::Choice { .. }))
            .count();
        assert_eq!(choices, 2, "three alternatives need two choice points");
    }

    #[test]
    fn a_choice_point_resumes_at_the_next_alternative() {
        let g = grammar_with(vec![("r", PatternIR::Choice(vec![lit("a"), lit("b")]))]);
        let p = compiled(&g);
        // A guard on the byte ahead comes first, then the choice
        // point; both send a rejected alternative to the same place.
        let Instr::Guard { alt: guarded, .. } = p.code[0] else {
            panic!("expected a guard first, got {:?}", p.code[0]);
        };
        let Instr::Choice { alt } = p.code[1] else {
            panic!("expected a choice point second, got {:?}", p.code[1]);
        };
        assert_eq!(guarded, alt, "guard and choice point agree on where to go");
        assert!(
            matches!(&p.code[alt], Instr::Literal { text, .. } if text == "b"),
            "the choice point lands on the second alternative, got {:?}",
            p.code[alt]
        );
    }

    #[test]
    fn a_repetition_loops_back_to_its_own_pass() {
        let g = grammar_with(vec![(
            "r",
            PatternIR::Repeat {
                pattern: Box::new(lit("a")),
                min: 0,
                max: None,
                separator: None,
            },
        )]);
        let p = compiled(&g);
        let Some(Instr::RepeatEnd { body, .. }) = p
            .code
            .iter()
            .find(|i| matches!(i, Instr::RepeatEnd { .. }))
            .cloned()
        else {
            panic!("expected a repetition end, got {:?}", p.code);
        };
        assert!(
            matches!(p.code[body], Instr::SkipWs),
            "a pass begins by skipping whitespace, got {:?}",
            p.code[body]
        );
    }

    #[test]
    fn a_rule_body_is_placed_at_its_own_entry() {
        // Two rules, so the second body's jumps have to be shifted.
        let g = grammar_with(vec![
            ("a", PatternIR::Choice(vec![lit("x"), lit("y")])),
            ("b", PatternIR::Choice(vec![lit("p"), lit("q")])),
        ]);
        let p = compiled(&g);
        let second = p.rules[1].entry.expect("second rule compiles");
        let Instr::Choice { alt } = p.code[second + 1] else {
            panic!("expected a choice point, got {:?}", p.code[second + 1]);
        };
        assert!(
            alt > second,
            "a jump target lands inside its own body, got {alt} for a body at {second}"
        );
        assert!(
            matches!(&p.code[alt], Instr::Literal { text, .. } if text == "q"),
            "got {:?}",
            p.code[alt]
        );
    }

    #[test]
    fn a_guard_carries_the_bytes_its_alternative_can_begin_with() {
        let g = grammar_with(vec![("r", PatternIR::Choice(vec![lit("ab"), lit("cd")]))]);
        let p = compiled(&g);
        let Instr::Guard { set, .. } = p.code[0] else {
            panic!("expected a guard, got {:?}", p.code[0]);
        };
        assert!(p.sets[set].contains(b'a'), "the alternative begins with a");
        assert!(!p.sets[set].contains(b'c'), "c begins the other one");
    }

    #[test]
    fn an_alternative_that_cannot_begin_here_is_skipped() {
        let g = grammar_with(vec![("r", PatternIR::Choice(vec![lit("aaa"), lit("b")]))]);
        assert_eq!(
            parse(&g, "r", "b").map(|(_, pos)| pos),
            Some(1),
            "the second alternative still matches"
        );
    }

    #[test]
    fn a_guard_never_skips_an_alternative_that_could_match() {
        // A choice whose alternatives share an opening byte has to try
        // both, and one that can match empty cannot be guarded at all.
        let g = grammar_with(vec![
            (
                "r",
                PatternIR::Choice(vec![
                    PatternIR::Sequence(vec![lit("a"), lit("b")]),
                    PatternIR::Sequence(vec![lit("a"), lit("c")]),
                ]),
            ),
            (
                "opt",
                PatternIR::Choice(vec![PatternIR::Optional(Box::new(lit("x"))), lit("y")]),
            ),
        ]);
        assert_eq!(parse(&g, "r", "a c").map(|(_, p)| p), Some(3));
        assert!(
            parse(&g, "opt", "y").is_some(),
            "an alternative matching the empty string is always tried"
        );
    }

    #[test]
    fn a_sequence_of_literals_consumes_them() {
        let g = grammar_with(vec![("r", PatternIR::Sequence(vec![lit("a"), lit("b")]))]);
        assert_eq!(parse(&g, "r", "a b").map(|(_, pos)| pos), Some(3));
        assert_eq!(parse(&g, "r", "a c").map(|(_, pos)| pos), None);
    }

    #[test]
    fn a_choice_falls_through_to_a_later_alternative() {
        let g = grammar_with(vec![(
            "r",
            PatternIR::Choice(vec![
                PatternIR::Sequence(vec![lit("a"), lit("b")]),
                PatternIR::Sequence(vec![lit("a"), lit("c")]),
            ]),
        )]);
        assert_eq!(
            parse(&g, "r", "a c").map(|(_, pos)| pos),
            Some(3),
            "the second alternative retries from where the first began"
        );
    }

    #[test]
    fn a_repetition_collects_what_it_matched() {
        let g = grammar_with(vec![
            (
                "r",
                PatternIR::Repeat {
                    pattern: Box::new(PatternIR::RuleRef {
                        rule_name: "item".to_string(),
                        binding: Some("i".to_string()),
                    }),
                    min: 0,
                    max: None,
                    separator: None,
                },
            ),
            ("item", lit("a")),
        ]);
        let (value, pos) = parse(&g, "r", "a a a").expect("parses");
        let ParsedValue::List(items) = value else {
            panic!("a repetition returns a list, got {value:?}");
        };
        assert_eq!(items.len(), 3);
        assert_eq!(pos, 5);
    }

    #[test]
    fn a_repetition_below_its_minimum_fails() {
        let g = grammar_with(vec![(
            "r",
            PatternIR::Repeat {
                pattern: Box::new(lit("a")),
                min: 2,
                max: None,
                separator: None,
            },
        )]);
        assert!(parse(&g, "r", "a b").is_none(), "one item is not two");
        assert_eq!(parse(&g, "r", "a a").map(|(_, pos)| pos), Some(3));
    }

    #[test]
    fn a_word_is_matched_whole() {
        let g = grammar_with(vec![("r", lit("as")), ("x", lit("x")), ("op", lit("+="))]);
        let end = |rule, input| parse(&g, rule, input).map(|(_, pos)| pos);
        assert_eq!(end("r", "as b"), Some(2));
        assert_eq!(end("r", "as(b)"), Some(2));
        assert_eq!(end("r", "async"), None);
        assert_eq!(end("r", "as_b"), None);
        assert_eq!(end("x", "x600"), Some(1), "one character is no word");
        assert_eq!(end("op", "+=b"), Some(2));
    }

    #[test]
    fn a_line_ends_what_has_to_go_on_in_it() {
        let g = grammar_with(vec![(
            "r",
            PatternIR::Sequence(vec![
                lit("("),
                lit("a"),
                lit(")"),
                PatternIR::SameLine,
                lit("-"),
            ]),
        )]);
        let end = |input| parse(&g, "r", input).map(|(_, pos)| pos);
        assert_eq!(end("(a) -"), Some(5));
        assert_eq!(end("(a\n) -"), Some(6));
        assert_eq!(end("(a)\n-"), None);
    }

    #[test]
    fn a_repetition_stops_at_its_maximum() {
        let g = grammar_with(vec![(
            "r",
            PatternIR::Repeat {
                pattern: Box::new(lit("a")),
                min: 0,
                max: Some(2),
                separator: None,
            },
        )]);
        let (value, pos) = parse(&g, "r", "aaa").expect("parses");
        let ParsedValue::List(items) = value else {
            panic!("expected a list, got {value:?}");
        };
        assert_eq!(items.len(), 2, "the third item is left for the caller");
        assert_eq!(pos, 2);
    }

    #[test]
    fn a_separated_repetition_runs_its_separator_between_items() {
        let g = grammar_with(vec![(
            "r",
            PatternIR::Repeat {
                pattern: Box::new(lit("a")),
                min: 0,
                max: None,
                separator: Some(Box::new(lit(","))),
            },
        )]);
        let (value, pos) = parse(&g, "r", "a, a, a").expect("parses");
        let ParsedValue::List(items) = value else {
            panic!("expected a list, got {value:?}");
        };
        assert_eq!(items.len(), 3);
        assert_eq!(pos, 7);
    }

    #[test]
    fn an_absent_optional_consumes_nothing() {
        let g = grammar_with(vec![(
            "r",
            PatternIR::Sequence(vec![PatternIR::Optional(Box::new(lit("a"))), lit("b")]),
        )]);
        let (_, pos) = parse(&g, "r", "b").expect("parses without the optional");
        assert_eq!(pos, 1);
        assert_eq!(parse(&g, "r", "a b").map(|(_, p)| p), Some(3));
    }

    #[test]
    fn an_optional_reports_whether_it_matched() {
        let g = grammar_with(vec![("r", PatternIR::Optional(Box::new(lit("a"))))]);
        assert!(matches!(
            parse(&g, "r", "a"),
            Some((ParsedValue::Optional(Some(_)), 1))
        ));
        assert!(matches!(
            parse(&g, "r", "z"),
            Some((ParsedValue::Optional(None), 0))
        ));
    }

    #[test]
    fn a_negative_lookahead_succeeds_on_what_it_rejects() {
        let g = grammar_with(vec![(
            "r",
            PatternIR::Sequence(vec![
                PatternIR::NegativeLookahead(Box::new(lit("a"))),
                lit("b"),
            ]),
        )]);
        assert_eq!(parse(&g, "r", "b").map(|(_, pos)| pos), Some(1));
        assert!(parse(&g, "r", "a").is_none());
    }

    #[test]
    fn a_positive_lookahead_consumes_nothing() {
        let g = grammar_with(vec![(
            "r",
            PatternIR::Sequence(vec![
                PatternIR::PositiveLookahead(Box::new(lit("a"))),
                lit("a"),
            ]),
        )]);
        assert_eq!(parse(&g, "r", "a").map(|(_, pos)| pos), Some(1));
    }

    #[test]
    fn a_rule_the_machine_cannot_run_falls_back_to_the_interpreter() {
        let g = grammar_with(vec![
            (
                "r",
                PatternIR::Sequence(vec![
                    PatternIR::RuleRef {
                        rule_name: "inner".to_string(),
                        binding: None,
                    },
                    lit("!"),
                ]),
            ),
            ("inner", lit("hi")),
        ]);
        let interp = GrammarInterpreter::new(&g);
        let mut program = compiled(&g);
        // Take away the callee's code, leaving the caller to reach it
        // the way it reaches a form the compiler does not cover.
        let inner = program.rule_index("inner").expect("rule");
        program.rules[inner].entry = None;

        let index = program.rule_index("r").expect("rule");
        let mut builder = TypedASTBuilder::new();
        let mut registry = TypeRegistry::new();
        let mut state = ParserState::new("hi!", &mut builder, &mut registry);
        let result = run(&program, &interp, index, &mut state);
        assert!(
            matches!(result, ParseResult::Success(_, 3)),
            "the interpreter ran the callee, got {result:?}"
        );
    }

    #[test]
    fn the_machine_and_the_interpreter_agree() {
        let source = r#"
            @language { name: "MachineTest", version: "1.0" }

            program = { SOI ~ items:item* ~ EOI }
            item = { list | word }
            list = { "[" ~ items:word* ~ "]" }
            word = @{ ASCII_ALPHA ~ (ASCII_ALPHANUMERIC | "_")* }
            WHITESPACE = _{ " " | "\t" | "\n" }
        "#;
        let grammar = crate::grammar::parse_grammar(source).expect("grammar parses");
        let interp = GrammarInterpreter::new(&grammar);
        let program = compiled(&grammar);
        assert_eq!(program.unsupported.len(), 0, "every rule compiles");

        for input in ["a b c", "[x y] z", "[]", "a [b] c d", "", "a ["] {
            let mut b1 = TypedASTBuilder::new();
            let mut r1 = TypeRegistry::new();
            let mut s1 = ParserState::new(input, &mut b1, &mut r1);
            let expected = interp.parse_rule("program", &mut s1);

            let mut b2 = TypedASTBuilder::new();
            let mut r2 = TypeRegistry::new();
            let mut s2 = ParserState::new(input, &mut b2, &mut r2);
            let index = program.rule_index("program").expect("rule");
            let actual = run(&program, &interp, index, &mut s2);

            match (&expected, &actual) {
                (ParseResult::Success(a, p), ParseResult::Success(b, q)) => {
                    assert_eq!(p, q, "same end position on {input:?}");
                    assert_eq!(
                        format!("{a:?}"),
                        format!("{b:?}"),
                        "same value on {input:?}"
                    );
                }
                (ParseResult::Failure(_), ParseResult::Failure(_)) => {}
                _ => panic!(
                    "machine and interpreter disagree on {input:?}: {expected:?} vs {actual:?}"
                ),
            }
        }
    }
}
