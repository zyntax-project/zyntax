//! A name the frontend keeps.

use std::cmp::Ordering;
use std::fmt;
use std::ops::Deref;
use zyntax_typed_ast::InternedString;

/// A name kept by handle into the global interner. Copying it allocates
/// nothing, two names are equal when their handles are, and its text is
/// read without a lock. It prints, compares and derefs as its text.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
pub(crate) struct Name(InternedString);

impl Name {
    pub(crate) fn new(text: &str) -> Self {
        Self(InternedString::new_global(text))
    }

    pub(crate) fn as_str(self) -> &'static str {
        self.0.as_str().unwrap_or_default()
    }

    /// The same name as the core compiler's handle.
    pub(crate) fn interned(self) -> InternedString {
        self.0
    }
}

impl Deref for Name {
    type Target = str;

    fn deref(&self) -> &str {
        self.as_str()
    }
}

impl AsRef<str> for Name {
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

impl From<&str> for Name {
    fn from(text: &str) -> Self {
        Self::new(text)
    }
}

impl PartialEq<str> for Name {
    fn eq(&self, other: &str) -> bool {
        self.as_str() == other
    }
}

impl PartialEq<&str> for Name {
    fn eq(&self, other: &&str) -> bool {
        self.as_str() == *other
    }
}

impl PartialEq<String> for Name {
    fn eq(&self, other: &String) -> bool {
        self.as_str() == other.as_str()
    }
}

impl PartialEq<Name> for str {
    fn eq(&self, other: &Name) -> bool {
        self == other.as_str()
    }
}

impl PartialEq<Name> for &str {
    fn eq(&self, other: &Name) -> bool {
        *self == other.as_str()
    }
}

impl Ord for Name {
    fn cmp(&self, other: &Self) -> Ordering {
        self.as_str().cmp(other.as_str())
    }
}

impl PartialOrd for Name {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl fmt::Display for Name {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self.as_str(), f)
    }
}

impl fmt::Debug for Name {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self.as_str(), f)
    }
}

#[cfg(test)]
mod tests {
    use super::Name;

    #[test]
    fn a_name_reads_as_its_text() {
        let a = Name::new("point");
        let b = Name::from("point");
        assert_eq!(a, b);
        assert_eq!(a, "point");
        assert_eq!("point", a);
        assert_eq!(format!("{a}|{a:?}|{a:>7}"), "point|\"point\"|  point");
        assert!(a.starts_with("poi"));
        assert!(Name::new("a") < Name::new("b"));
        assert!(Name::new("b") > Name::new("a"));
        assert_eq!(Name::default().as_str(), Name::default().as_str());
    }
}
