//! A strict reader for the subset of XML 1.0 that `vasprun.xml` and the
//! Quantum ESPRESSO data file are written in.
//!
//! # Why a reader of its own
//!
//! The workspace has no XML dependency, and adding any dependency is a decision.
//! Two formats need elements, attributes and numbers in character data, and
//! nothing else XML offers; what they do not need — document type
//! definitions and the entities those declare — is where an XML reader is
//! dangerous on text of someone else's choosing. So this module reads a
//! subset and refuses the rest by name and line, which is the rule of the
//! crate ([`crate::text`]).
//!
//! # What is read, and from which section
//!
//! The rules are those of *Extensible Markup Language (XML) 1.0 (Fifth
//! Edition)*, W3C Recommendation of 26 November 2008, read on 2026-10-14.
//! Section numbers, and production numbers in parentheses, are that
//! document's.
//!
//! | construct | rule | here |
//! |-----------|------|------|
//! | characters | §2.2 (2) `Char` | a control character other than tab, line feed and carriage return, U+FFFE or U+FFFF is refused, written out or as a reference |
//! | white space | §2.3 (3) `S` | space, tab, carriage return, line feed |
//! | names | §2.3 (4)–(5) | **ASCII only**: a letter, `_` or `:`, then letters, digits, `_`, `:`, `-`, `.`; a name with any other character is refused |
//! | attribute values | §2.3 (10), §3.1 (41) | either quote; `<` inside is refused; references are resolved; a tab or line break becomes a space (§3.3.3) |
//! | character data | §2.4 (14) | kept; `]]>` in it is refused |
//! | comments | §2.5 (15) | skipped; `--` inside one is refused, and so is the ending `--->` |
//! | processing instructions | §2.6 (16)–(17) | skipped, anywhere; a target `xml` is refused except as the declaration |
//! | CDATA sections | §2.7 (18)–(21) | **refused**: neither format writes them |
//! | XML declaration | §2.8 (23)–(26), §2.9 (32), §4.3.3 (80)–(81) | read for form at the very start; see "Encoding" |
//! | document type declaration | §2.8 (28) | **refused**, and with it every entity declaration |
//! | line ends | §2.11 | `CR LF` and a lone `CR` become one `LF` in character data, and count as one line |
//! | tags | §3.1 (40), (42), (44) | start, end and empty-element tags; an end tag must name the element it closes; an attribute may appear once |
//! | references | §4.1 (66)–(68), §4.6 | `&lt;` `&gt;` `&amp;` `&apos;` `&quot;`, `&#N;`, `&#xH;`; any other entity is refused by name |
//! | document | §2.1 (1), §2.8 (22), (27) | one root element; only comments, processing instructions and white space around it |
//!
//! # Where the subset is narrower than XML
//!
//! - **No mixed content.** An element holds child elements or character
//!   data. White space between children is dropped; any other character data
//!   beside a child element is refused. Both formats are written this way,
//!   and a reader of numbers has no use for the general case.
//! - **Namespaces are not processed.** A prefix is part of the name
//!   (`qes:espresso`) and `xmlns` attributes are attributes like any other.
//!   A consumer that cares which namespace a prefix names reads the
//!   attribute.
//! - **Encoding.** The text arrives as a `&str`, so it was decoded before it
//!   was handed over. The `encoding` and `standalone` pseudo-attributes of
//!   the declaration are checked for form and otherwise not acted on. A byte
//!   order mark at the very start is skipped.
//! - **Ceilings.** Elements nest at most [`MAX_DEPTH`] deep and a tag holds
//!   at most [`MAX_ATTRIBUTES`] attributes. The reader keeps its own stack
//!   of open elements and the tree is a flat table, so neither reading nor
//!   dropping a document recurses.
//!
//! # Lines
//!
//! Every element records the line of its start tag, and
//! [`Element::tokens`] gives each white-space separated token of an
//! element's character data with the line it stands on, so a consumer can
//! blame the line of one bad number in a vector that runs over many.
//!
//! # Memory
//!
//! The tree borrows names and uninterrupted character data from the source.
//! Before it is built, the source is surveyed once — its characters checked,
//! its `<`, `=` and `&` counted — and a bound on what the tree can occupy is
//! reserved against the memory budget of the context for as long as the
//! [`Document`] lives.

use std::borrow::Cow;

use qemicore_common::ctx::{Ctx, MemoryBudget};
use qemicore_common::{QError, Result};

use crate::text::{self, excerpt, invalid, unsupported};

/// Deepest nesting of elements the reader accepts.
///
/// Both formats read through this module nest a handful of elements deep;
/// the ceiling is there so that a hostile nest is refused by a count and not
/// by the memory it would take.
pub const MAX_DEPTH: usize = 64;

/// Most attributes one tag may hold.
///
/// Uniqueness of attribute names is checked by comparing each against those
/// before it; the ceiling keeps that comparison small on a tag written to
/// make it large.
pub const MAX_ATTRIBUTES: usize = 64;

/// How often, in bytes, the survey of the source polls for cancellation.
const SURVEY_STRIDE: usize = 1 << 16;

/// "No such node" in the links of the tree.
const NONE: usize = usize::MAX;

fn is_space(byte: u8) -> bool {
    matches!(byte, b' ' | b'\t' | b'\r' | b'\n')
}

fn is_name_start(byte: u8) -> bool {
    byte.is_ascii_alphabetic() || matches!(byte, b'_' | b':')
}

fn is_name_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b':' | b'-' | b'.')
}

/// §2.2 (2) `Char`.
fn is_xml_char(c: char) -> bool {
    matches!(
        c,
        '\t' | '\n' | '\r' | '\u{20}'..='\u{d7ff}' | '\u{e000}'..='\u{fffd}' | '\u{10000}'..='\u{10ffff}'
    )
}

/// Line breaks in `bytes[from..to]`, as §2.11 counts them: `CR LF` is one.
fn line_breaks(bytes: &[u8], from: usize, to: usize) -> usize {
    let mut breaks = 0;
    for at in from..to.min(bytes.len()) {
        match bytes.get(at) {
            Some(b'\n') => breaks += 1,
            Some(b'\r') if bytes.get(at + 1) != Some(&b'\n') => breaks += 1,
            _ => {}
        }
    }
    breaks
}

/// Where a piece of an element's character data came from.
#[derive(Debug, Clone, Copy)]
struct Mark {
    /// Byte offset of the piece in the element's text.
    offset: usize,
    /// Source line the piece starts on.
    line: usize,
}

/// Character data that is not one uninterrupted run of the source: it held
/// a reference, a carriage return, or a comment or processing instruction.
#[derive(Debug, Default)]
struct Pieces {
    text: String,
    marks: Vec<Mark>,
}

#[derive(Debug)]
enum Text {
    Empty,
    /// `source[start..end]`, beginning on `line`.
    Run {
        start: usize,
        end: usize,
        line: usize,
    },
    Pieces(Box<Pieces>),
}

#[derive(Debug)]
struct Node<'a> {
    name: &'a str,
    line: usize,
    first_attribute: usize,
    attribute_count: usize,
    first_child: usize,
    next_sibling: usize,
    text: Text,
}

#[derive(Debug)]
struct Attribute<'a> {
    name: &'a str,
    value: Cow<'a, str>,
}

/// A reservation of the tree's bound, released when the document is dropped.
#[derive(Debug)]
struct Held<'a> {
    budget: &'a MemoryBudget,
    bytes: u64,
}

impl Drop for Held<'_> {
    fn drop(&mut self) {
        self.budget.release(self.bytes);
    }
}

/// A parsed document: one root element and what it holds.
#[derive(Debug)]
pub struct Document<'a> {
    format: &'static str,
    source: &'a str,
    nodes: Vec<Node<'a>>,
    attributes: Vec<Attribute<'a>>,
    root: usize,
    held: Held<'a>,
}

impl<'a> Document<'a> {
    /// The root element.
    pub fn root(&self) -> Element<'_, 'a> {
        Element {
            document: self,
            index: self.root,
        }
    }

    /// Number of elements in the document.
    pub fn elements(&self) -> usize {
        self.nodes.len()
    }

    /// Bytes reserved against the memory budget while this document lives:
    /// the bound on the tree computed before it was built.
    pub fn reserved_bytes(&self) -> u64 {
        self.held.bytes
    }
}

fn text_of<'t>(source: &'t str, node: &'t Node<'_>) -> &'t str {
    match &node.text {
        Text::Empty => "",
        Text::Run { start, end, .. } => source.get(*start..*end).unwrap_or(""),
        Text::Pieces(pieces) => &pieces.text,
    }
}

/// One element of a [`Document`].
#[derive(Debug, Clone, Copy)]
pub struct Element<'d, 'a> {
    document: &'d Document<'a>,
    index: usize,
}

impl<'d, 'a> Element<'d, 'a> {
    fn node(self) -> Option<&'d Node<'a>> {
        self.document.nodes.get(self.index)
    }

    /// The element's name, prefix included.
    pub fn name(self) -> &'d str {
        self.node().map_or("", |node| node.name)
    }

    /// The line of the element's start tag, counted from one.
    pub fn line(self) -> usize {
        self.node().map_or(0, |node| node.line)
    }

    /// The value of the attribute `name`, references resolved.
    pub fn attribute(self, name: &str) -> Option<&'d str> {
        let node = self.node()?;
        let end = node.first_attribute.checked_add(node.attribute_count)?;
        self.document
            .attributes
            .get(node.first_attribute..end)?
            .iter()
            .find(|attribute| attribute.name == name)
            .map(|attribute| attribute.value.as_ref())
    }

    /// The child elements, in document order.
    pub fn children(self) -> Children<'d, 'a> {
        Children {
            document: self.document,
            next: self.node().map_or(NONE, |node| node.first_child),
        }
    }

    /// The child elements called `name`, in document order.
    pub fn named(self, name: &str) -> impl Iterator<Item = Element<'d, 'a>> {
        self.children().filter(move |child| child.name() == name)
    }

    /// The one child called `name`, or `None` when there is none.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] at the line of the second when there are two.
    pub fn optional(self, name: &str) -> Result<Option<Self>> {
        let mut found = self.named(name);
        let first = found.next();
        match found.next() {
            Some(second) => Err(second.invalid(format!(
                "a second `<{name}>` in the `<{}>` opened on line {}",
                self.name(),
                self.line()
            ))),
            None => Ok(first),
        }
    }

    /// The one child called `name`.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] at this element's line when there is none,
    /// at the line of the second when there are two.
    pub fn required(self, name: &str) -> Result<Self> {
        self.optional(name)?
            .ok_or_else(|| self.invalid(format!("`<{}>` holds no `<{name}>`", self.name())))
    }

    /// The element's character data, references resolved and line ends
    /// normalised; empty for an element that holds child elements.
    pub fn text(self) -> &'d str {
        self.node()
            .map_or("", |node| text_of(self.document.source, node))
    }

    /// The white-space separated tokens of the character data, each with the
    /// line it starts on.
    pub fn tokens(self) -> Tokens<'d> {
        let (text, line, marks): (&'d str, usize, &'d [Mark]) = match self.node() {
            Some(node) => match &node.text {
                Text::Empty => ("", node.line, &[]),
                Text::Run { line, .. } => (text_of(self.document.source, node), *line, &[]),
                Text::Pieces(pieces) => (pieces.text.as_str(), node.line, pieces.marks.as_slice()),
            },
            None => ("", 0, &[]),
        };
        Tokens {
            text,
            at: 0,
            line,
            marks,
            next_mark: 0,
        }
    }

    /// A malformed-input error at this element's line.
    pub fn invalid(self, message: impl Into<String>) -> QError {
        invalid(self.document.format, self.line(), message)
    }

    /// An unsupported-construct error at this element's line.
    pub fn unsupported(self, what: &str, hint: &str) -> QError {
        unsupported(self.document.format, self.line(), what, hint)
    }

    /// The label errors of this document carry (`vasprun`, `qe_xml`).
    pub fn format(self) -> &'static str {
        self.document.format
    }
}

/// The child elements of an [`Element`], in document order.
#[derive(Debug, Clone)]
pub struct Children<'d, 'a> {
    document: &'d Document<'a>,
    next: usize,
}

impl<'d, 'a> Iterator for Children<'d, 'a> {
    type Item = Element<'d, 'a>;

    fn next(&mut self) -> Option<Self::Item> {
        let node = self.document.nodes.get(self.next)?;
        let element = Element {
            document: self.document,
            index: self.next,
        };
        self.next = node.next_sibling;
        Some(element)
    }
}

/// The tokens of an element's character data, each with its line.
#[derive(Debug, Clone)]
pub struct Tokens<'d> {
    text: &'d str,
    at: usize,
    line: usize,
    marks: &'d [Mark],
    next_mark: usize,
}

impl Tokens<'_> {
    /// Take the line of every piece that starts at or before the cursor.
    fn sync(&mut self) {
        while let Some(mark) = self.marks.get(self.next_mark)
            && mark.offset <= self.at
        {
            self.line = mark.line;
            self.next_mark += 1;
        }
    }
}

impl<'d> Iterator for Tokens<'d> {
    /// The line a token starts on, and the token.
    type Item = (usize, &'d str);

    fn next(&mut self) -> Option<Self::Item> {
        let bytes = self.text.as_bytes();
        loop {
            self.sync();
            match bytes.get(self.at) {
                Some(b'\n') => self.line += 1,
                Some(byte) if is_space(*byte) => {}
                _ => break,
            }
            self.at += 1;
        }
        let start = self.at;
        let line = self.line;
        while bytes.get(self.at).is_some_and(|byte| !is_space(*byte)) {
            self.at += 1;
        }
        if self.at == start {
            return None;
        }
        // Both ends stand beside ASCII white space or an end of the text.
        self.text.get(start..self.at).map(|token| (line, token))
    }
}

/// One token of `element`'s character data as a number.
///
/// A token that is not a finite number is an error at the token's own line;
/// a token of asterisks, which is what a Fortran field too narrow for its
/// value prints, is named as that.
fn number(
    element: Element<'_, '_>,
    read: fn(&str) -> Option<f64>,
    line: usize,
    token: &str,
) -> Result<f64> {
    read(token).ok_or_else(|| {
        let shown = excerpt(token, 32);
        let message = if token.bytes().all(|byte| byte == b'*') {
            format!(
                "`{shown}` in `<{}>`: a field that overflowed its Fortran format is not a number",
                element.name()
            )
        } else {
            format!("`{shown}` in `<{}>` is not a finite number", element.name())
        };
        invalid(element.format(), line, message)
    })
}

/// Every number of `element`'s character data, appended to `out`, which may
/// grow to `limit` values and no further.
///
/// `read` is the number grammar of the format: [`text::decimal`] or
/// [`text::fortran_decimal`].
pub(crate) fn reals(
    element: Element<'_, '_>,
    read: fn(&str) -> Option<f64>,
    limit: usize,
    out: &mut Vec<f64>,
) -> Result<()> {
    for (line, token) in element.tokens() {
        let value = number(element, read, line, token)?;
        if out.len() >= limit {
            return Err(invalid(
                element.format(),
                line,
                format!(
                    "`<{}>` holds more than the {limit} numbers it declares",
                    element.name()
                ),
            ));
        }
        out.push(value);
    }
    Ok(())
}

/// Exactly `N` numbers from `element`'s character data.
pub(crate) fn fixed<const N: usize>(
    element: Element<'_, '_>,
    read: fn(&str) -> Option<f64>,
) -> Result<[f64; N]> {
    let mut values = [0.0; N];
    let mut count = 0usize;
    for (line, token) in element.tokens() {
        let value = number(element, read, line, token)?;
        let Some(slot) = values.get_mut(count) else {
            return Err(invalid(
                element.format(),
                line,
                format!(
                    "`<{}>` holds more than the {N} numbers expected",
                    element.name()
                ),
            ));
        };
        *slot = value;
        count += 1;
    }
    if count != N {
        return Err(element.invalid(format!(
            "`<{}>` holds {count} numbers where {N} are expected",
            element.name()
        )));
    }
    Ok(values)
}

/// Admit `rows` records of `bytes_per_row` bytes each against the memory
/// budget of `ctx`: what a consumer is about to build from a document.
///
/// Checked and not held, because the record is returned to the caller; the
/// document itself is held, so the check is made on top of it.
pub(crate) fn admit_rows(ctx: &Ctx, rows: usize, bytes_per_row: usize) -> Result<()> {
    let bytes = u64::try_from(rows)
        .ok()
        .zip(u64::try_from(bytes_per_row).ok())
        .and_then(|(rows, each)| rows.checked_mul(each))
        .unwrap_or(u64::MAX);
    ctx.memory().check(bytes)
}

/// Poll for cancellation every [`text::CANCEL_STRIDE`] steps of a loop.
pub(crate) fn poll(ctx: &Ctx, step: usize) -> Result<()> {
    if step.is_multiple_of(text::CANCEL_STRIDE) {
        ctx.check_cancelled()?;
    }
    Ok(())
}

struct Open {
    node: usize,
    last_child: usize,
}

struct Parser<'a> {
    format: &'static str,
    source: &'a str,
    bytes: &'a [u8],
    at: usize,
    line: usize,
    nodes: Vec<Node<'a>>,
    attributes: Vec<Attribute<'a>>,
    open: Vec<Open>,
    root: usize,
}

/// Append to a node's character data as an owned piece that starts on
/// `line`, keeping what the node already held.
fn append(source: &str, node: &mut Node<'_>, line: usize, write: impl FnOnce(&mut String)) {
    let mut pieces = match std::mem::replace(&mut node.text, Text::Empty) {
        Text::Pieces(pieces) => pieces,
        Text::Run { start, end, line } => Box::new(Pieces {
            text: source.get(start..end).unwrap_or("").to_owned(),
            marks: vec![Mark { offset: 0, line }],
        }),
        Text::Empty => Box::default(),
    };
    pieces.marks.push(Mark {
        offset: pieces.text.len(),
        line,
    });
    write(&mut pieces.text);
    node.text = Text::Pieces(pieces);
}

impl<'a> Parser<'a> {
    fn bad(&self, message: impl Into<String>) -> QError {
        invalid(self.format, self.line, message)
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.at).copied()
    }

    fn looking_at(&self, prefix: &str) -> bool {
        self.bytes
            .get(self.at..)
            .is_some_and(|rest| rest.starts_with(prefix.as_bytes()))
    }

    fn slice(&self, from: usize, to: usize) -> &'a str {
        self.source.get(from..to).unwrap_or("")
    }

    /// Byte offset of the next `needle` at or after `from`.
    fn find(&self, needle: &str, from: usize) -> Option<usize> {
        let rest = self.source.get(from..)?;
        rest.find(needle).and_then(|at| from.checked_add(at))
    }

    /// Move the cursor to `to`, counting the line breaks passed.
    fn advance_to(&mut self, to: usize) {
        let to = to.min(self.bytes.len());
        if to > self.at {
            self.line += line_breaks(self.bytes, self.at, to);
            self.at = to;
        }
    }

    /// Skip white space; whether there was any.
    fn skip_space(&mut self) -> bool {
        let mut end = self.at;
        while self.bytes.get(end).is_some_and(|byte| is_space(*byte)) {
            end += 1;
        }
        let skipped = end > self.at;
        self.advance_to(end);
        skipped
    }

    fn name(&mut self, what: &str) -> Result<&'a str> {
        let outside_ascii = || {
            unsupported(
                self.format,
                self.line,
                &format!("{what} with a character outside ASCII"),
                "names are read as ASCII letters, digits, `_`, `:`, `-` and `.`",
            )
        };
        let start = self.at;
        match self.peek() {
            Some(byte) if is_name_start(byte) => {}
            Some(byte) if byte >= 0x80 => return Err(outside_ascii()),
            _ => return Err(self.bad(format!("{what} is expected here"))),
        }
        let mut end = start;
        while self.bytes.get(end).is_some_and(|byte| is_name_byte(*byte)) {
            end += 1;
        }
        if self.bytes.get(end).is_some_and(|byte| *byte >= 0x80) {
            return Err(outside_ascii());
        }
        self.at = end;
        Ok(self.slice(start, end))
    }

    /// `<!-- … -->`, §2.5.
    fn comment(&mut self) -> Result<()> {
        let opened = self.line;
        let Some(dashes) = self.find("--", self.at + 4) else {
            return Err(invalid(
                self.format,
                opened,
                "a comment that is never closed",
            ));
        };
        self.advance_to(dashes);
        if self.bytes.get(dashes + 2) != Some(&b'>') {
            return Err(self.bad("`--` inside a comment"));
        }
        self.advance_to(dashes + 3);
        Ok(())
    }

    /// `<?target …?>`, §2.6: skipped.
    fn instruction(&mut self) -> Result<()> {
        let opened = self.line;
        self.at += 2;
        let target = self.name("a processing-instruction target")?;
        if target.eq_ignore_ascii_case("xml") {
            return Err(
                self.bad("an XML declaration that is not at the very start of the document")
            );
        }
        if !self.looking_at("?>") && !self.peek().is_some_and(is_space) {
            return Err(self.bad(format!(
                "the processing instruction `<?{target}` is malformed"
            )));
        }
        let Some(end) = self.find("?>", self.at) else {
            return Err(invalid(
                self.format,
                opened,
                format!("the processing instruction `<?{target}` is never closed"),
            ));
        };
        self.advance_to(end + 2);
        Ok(())
    }

    /// One pseudo-attribute of the XML declaration, `S name Eq "value"`, or
    /// `None` with the cursor where it was when the next thing is not `name`.
    fn pseudo_attribute(&mut self, name: &str) -> Result<Option<&'a str>> {
        let (at, line) = (self.at, self.line);
        let spaced = self.skip_space();
        if !spaced || !self.looking_at(name) {
            self.at = at;
            self.line = line;
            return Ok(None);
        }
        self.at += name.len();
        self.skip_space();
        if self.peek() != Some(b'=') {
            return Err(self.bad(format!("`{name}` in the XML declaration has no `=`")));
        }
        self.at += 1;
        self.skip_space();
        let Some(quote @ (b'"' | b'\'')) = self.peek() else {
            return Err(self.bad(format!(
                "the value of `{name}` in the XML declaration is not quoted"
            )));
        };
        let start = self.at + 1;
        let length = self
            .bytes
            .get(start..)
            .and_then(|rest| {
                rest.iter()
                    .position(|byte| *byte == quote || *byte == b'\n')
            })
            .filter(|length| self.bytes.get(start + length) == Some(&quote));
        let Some(length) = length else {
            return Err(self.bad(format!(
                "the value of `{name}` in the XML declaration is never closed"
            )));
        };
        self.at = start + length + 1;
        Ok(Some(self.slice(start, start + length)))
    }

    /// `<?xml version="1.0" encoding="…" standalone="…"?>`, §2.8 (23).
    fn declaration(&mut self) -> Result<()> {
        self.at += 5;
        let version = self
            .pseudo_attribute("version")?
            .ok_or_else(|| self.bad("the XML declaration does not begin with `version`"))?;
        let minor = version.strip_prefix("1.").unwrap_or("");
        if minor.is_empty() || !minor.bytes().all(|byte| byte.is_ascii_digit()) {
            return Err(self.bad(format!(
                "XML version `{}` is not of the form `1.x`",
                excerpt(version, 16)
            )));
        }
        if let Some(encoding) = self.pseudo_attribute("encoding")? {
            let mut bytes = encoding.bytes();
            let well_formed = bytes.next().is_some_and(|byte| byte.is_ascii_alphabetic())
                && bytes
                    .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'));
            if !well_formed {
                return Err(self.bad(format!(
                    "`{}` is not the name of an encoding",
                    excerpt(encoding, 32)
                )));
            }
        }
        if let Some(standalone) = self.pseudo_attribute("standalone")?
            && !matches!(standalone, "yes" | "no")
        {
            return Err(self.bad("`standalone` is neither `yes` nor `no`"));
        }
        self.skip_space();
        if !self.looking_at("?>") {
            return Err(self.bad("the XML declaration is malformed or never closed"));
        }
        self.at += 2;
        Ok(())
    }

    /// `&…;` at the cursor, §4.1: the character it stands for.
    fn reference(&mut self) -> Result<char> {
        let start = self.at + 1;
        let mut end = start;
        while self
            .bytes
            .get(end)
            .is_some_and(|byte| is_name_byte(*byte) || *byte == b'#')
        {
            end += 1;
        }
        if self.bytes.get(end) != Some(&b';') || end == start {
            return Err(self.bad("a `&` that begins no reference; a literal one is `&amp;`"));
        }
        let body = self.slice(start, end);
        let code = |digits: &str, radix: u32| {
            if digits.is_empty() {
                return None;
            }
            let mut value = 0u32;
            for digit in digits.chars() {
                value = value
                    .checked_mul(radix)?
                    .checked_add(digit.to_digit(radix)?)?;
            }
            char::from_u32(value).filter(|c| is_xml_char(*c))
        };
        let illegal = || {
            self.bad(format!(
                "`&{};` does not refer to an XML character",
                excerpt(body, 32)
            ))
        };
        let character = match body {
            "lt" => '<',
            "gt" => '>',
            "amp" => '&',
            "apos" => '\'',
            "quot" => '"',
            _ => {
                if let Some(digits) = body.strip_prefix("#x") {
                    code(digits, 16).ok_or_else(illegal)?
                } else if let Some(digits) = body.strip_prefix('#') {
                    code(digits, 10).ok_or_else(illegal)?
                } else if body.bytes().next().is_some_and(is_name_start) && !body.contains('#') {
                    return Err(unsupported(
                        self.format,
                        self.line,
                        &format!("the entity reference `&{};`", excerpt(body, 32)),
                        "only the five predefined entities and character references are read; \
                         no document type definition is",
                    ));
                } else {
                    return Err(illegal());
                }
            }
        };
        self.at = end + 1;
        Ok(character)
    }

    /// A quoted attribute value at the cursor, normalised (§3.3.3).
    fn attribute_value(&mut self, key: &str) -> Result<Cow<'a, str>> {
        let Some(quote @ (b'"' | b'\'')) = self.peek() else {
            return Err(self.bad(format!("the value of attribute `{key}` is not quoted")));
        };
        let opened = self.line;
        let start = self.at + 1;
        let Some(length) = self
            .bytes
            .get(start..)
            .and_then(|rest| rest.iter().position(|byte| *byte == quote))
        else {
            return Err(invalid(
                self.format,
                opened,
                format!("the value of attribute `{key}` is never closed"),
            ));
        };
        let end = start + length;
        let raw = self.slice(start, end);
        self.at = start;
        if let Some(angle) = raw.find('<') {
            self.advance_to(start + angle);
            return Err(self.bad(format!("`<` in the value of attribute `{key}`")));
        }
        let plain = !raw
            .bytes()
            .any(|byte| matches!(byte, b'&' | b'\t' | b'\n' | b'\r'));
        let value = if plain {
            self.at = end;
            Cow::Borrowed(raw)
        } else {
            let mut value = String::with_capacity(raw.len());
            while self.at < end {
                match self.peek() {
                    Some(b'&') => value.push(self.reference()?),
                    Some(b'\r') => {
                        value.push(' ');
                        let pair = self.bytes.get(self.at + 1) == Some(&b'\n');
                        self.advance_to(self.at + 1 + usize::from(pair));
                    }
                    Some(b'\t' | b'\n') => {
                        value.push(' ');
                        self.advance_to(self.at + 1);
                    }
                    Some(_) => {
                        let run = self
                            .bytes
                            .get(self.at..end)
                            .and_then(|rest| {
                                rest.iter()
                                    .position(|byte| matches!(byte, b'&' | b'\t' | b'\n' | b'\r'))
                            })
                            .map_or(end, |length| self.at + length);
                        value.push_str(self.slice(self.at, run));
                        self.at = run;
                    }
                    None => break,
                }
            }
            Cow::Owned(value)
        };
        // The closing quote.
        self.at = end + 1;
        Ok(value)
    }

    /// The character data of the innermost open element, or `""`.
    fn open_text(&self) -> &str {
        self.open
            .last()
            .and_then(|open| self.nodes.get(open.node))
            .map_or("", |node| text_of(self.source, node))
    }

    fn mixed(&self, line: usize) -> QError {
        let name = self
            .open
            .last()
            .and_then(|open| self.nodes.get(open.node))
            .map_or("", |node| node.name);
        unsupported(
            self.format,
            line,
            &format!("character data beside child elements in `<{name}>` (mixed content)"),
            "an element is read as child elements or as character data, not both",
        )
    }

    fn open_element(&mut self, name: &'a str, line: usize, first_attribute: usize) -> Result<()> {
        let index = self.nodes.len();
        if self.open.is_empty() {
            if self.root != NONE {
                return Err(invalid(
                    self.format,
                    line,
                    format!("`<{name}>` after the root element has closed"),
                ));
            }
            self.root = index;
        } else {
            if self.open.len() >= MAX_DEPTH {
                return Err(unsupported(
                    self.format,
                    line,
                    &format!("elements nested more than {MAX_DEPTH} deep"),
                    "",
                ));
            }
            if !self.open_text().bytes().all(is_space) {
                return Err(self.mixed(line));
            }
        }
        if let Some(open) = self.open.last_mut() {
            let previous = std::mem::replace(&mut open.last_child, index);
            if let Some(parent) = self.nodes.get_mut(open.node) {
                parent.text = Text::Empty;
                if previous == NONE {
                    parent.first_child = index;
                }
            }
            if let Some(sibling) = self.nodes.get_mut(previous) {
                sibling.next_sibling = index;
            }
        }
        self.nodes.push(Node {
            name,
            line,
            first_attribute,
            attribute_count: self.attributes.len().saturating_sub(first_attribute),
            first_child: NONE,
            next_sibling: NONE,
            text: Text::Empty,
        });
        self.open.push(Open {
            node: index,
            last_child: NONE,
        });
        Ok(())
    }

    /// `<name attribute="value" …>` or `<name …/>`, §3.1.
    fn start_tag(&mut self) -> Result<()> {
        let line = self.line;
        self.at += 1;
        let name = self.name("an element name")?;
        let first_attribute = self.attributes.len();
        let empty = loop {
            let spaced = self.skip_space();
            match self.peek() {
                Some(b'>') => {
                    self.at += 1;
                    break false;
                }
                Some(b'/') if self.looking_at("/>") => {
                    self.at += 2;
                    break true;
                }
                None => {
                    return Err(invalid(
                        self.format,
                        line,
                        format!("the tag `<{name}` is never closed"),
                    ));
                }
                Some(_) => {
                    if !spaced {
                        return Err(self.bad(format!(
                            "white space is missing before an attribute of `<{name}>`"
                        )));
                    }
                    if self.attributes.len().saturating_sub(first_attribute) >= MAX_ATTRIBUTES {
                        return Err(unsupported(
                            self.format,
                            self.line,
                            &format!("a tag with more than {MAX_ATTRIBUTES} attributes"),
                            "",
                        ));
                    }
                    let key = self.name("an attribute name")?;
                    self.skip_space();
                    if self.peek() != Some(b'=') {
                        return Err(self.bad(format!("attribute `{key}` has no `=`")));
                    }
                    self.at += 1;
                    self.skip_space();
                    let value = self.attribute_value(key)?;
                    let repeated = self
                        .attributes
                        .get(first_attribute..)
                        .is_some_and(|seen| seen.iter().any(|attribute| attribute.name == key));
                    if repeated {
                        return Err(
                            self.bad(format!("attribute `{key}` appears twice in `<{name}>`"))
                        );
                    }
                    self.attributes.push(Attribute { name: key, value });
                }
            }
        };
        self.open_element(name, line, first_attribute)?;
        if empty {
            self.open.pop();
        }
        Ok(())
    }

    /// `</name>`, §3.1 (42).
    fn end_tag(&mut self) -> Result<()> {
        let line = self.line;
        self.at += 2;
        let name = self.name("an element name")?;
        self.skip_space();
        if self.peek() != Some(b'>') {
            return Err(invalid(
                self.format,
                line,
                format!("the end tag `</{name}` is never closed"),
            ));
        }
        self.at += 1;
        let Some(node) = self.open.last().and_then(|open| self.nodes.get(open.node)) else {
            return Err(invalid(
                self.format,
                line,
                format!("`</{name}>` closes no open element"),
            ));
        };
        if node.name != name {
            return Err(invalid(
                self.format,
                line,
                format!(
                    "`</{name}>` closes the `<{}>` opened on line {}",
                    node.name, node.line
                ),
            ));
        }
        self.open.pop();
        Ok(())
    }

    /// Append the source run `from..to` to the innermost open element.
    fn literal(&mut self, from: usize, to: usize) -> Result<()> {
        let piece = self.slice(from, to);
        if let Some(end) = piece.find("]]>") {
            self.advance_to(from + end);
            return Err(self.bad("`]]>` in character data; write `]]&gt;`"));
        }
        let line = self.line;
        let Some((index, has_children)) = self
            .open
            .last()
            .map(|open| (open.node, open.last_child != NONE))
        else {
            return Ok(());
        };
        if has_children {
            if let Some(stray) = piece.bytes().position(|byte| !is_space(byte)) {
                self.advance_to(from + stray);
                return Err(self.mixed(self.line));
            }
        } else if let Some(node) = self.nodes.get_mut(index) {
            if matches!(node.text, Text::Empty) && !piece.contains('\r') {
                node.text = Text::Run {
                    start: from,
                    end: to,
                    line,
                };
            } else {
                append(self.source, node, line, |text| {
                    let mut characters = piece.chars().peekable();
                    while let Some(character) = characters.next() {
                        if character == '\r' {
                            // §2.11: `CR LF` and a lone `CR` are one line feed.
                            characters.next_if_eq(&'\n');
                            text.push('\n');
                        } else {
                            text.push(character);
                        }
                    }
                });
            }
        }
        self.advance_to(to);
        Ok(())
    }

    /// Append one referenced character to the innermost open element.
    fn referenced(&mut self, character: char, line: usize) -> Result<()> {
        let Some((index, has_children)) = self
            .open
            .last()
            .map(|open| (open.node, open.last_child != NONE))
        else {
            return Ok(());
        };
        if has_children {
            if !matches!(character, ' ' | '\t' | '\r' | '\n') {
                return Err(self.mixed(line));
            }
        } else if let Some(node) = self.nodes.get_mut(index) {
            append(self.source, node, line, |text| text.push(character));
        }
        Ok(())
    }

    /// Everything from the cursor to the next `<`, §2.4.
    fn character_data(&mut self) -> Result<()> {
        let end = self
            .bytes
            .get(self.at..)
            .and_then(|rest| rest.iter().position(|byte| *byte == b'<'))
            .map_or(self.bytes.len(), |length| self.at + length);
        if self.open.is_empty() {
            let stray = self
                .bytes
                .get(self.at..end)
                .and_then(|rest| rest.iter().position(|byte| !is_space(*byte)));
            if let Some(stray) = stray {
                self.advance_to(self.at + stray);
                return Err(self.bad("text outside the root element"));
            }
            self.advance_to(end);
            return Ok(());
        }
        while self.at < end {
            let stop = self
                .bytes
                .get(self.at..end)
                .and_then(|rest| rest.iter().position(|byte| *byte == b'&'))
                .map_or(end, |length| self.at + length);
            if stop > self.at {
                self.literal(self.at, stop)?;
            }
            if stop < end {
                let line = self.line;
                let character = self.reference()?;
                self.referenced(character, line)?;
            }
        }
        Ok(())
    }

    /// `<!…` that is not a comment: named and refused.
    fn declaration_markup(&self) -> QError {
        if self.looking_at("<![CDATA[") {
            return unsupported(
                self.format,
                self.line,
                "a CDATA section",
                "character data is read between tags, with `&lt;` and `&amp;` for `<` and `&`",
            );
        }
        let keyword: String = self
            .bytes
            .get(self.at + 2..)
            .unwrap_or(&[])
            .iter()
            .take(16)
            .take_while(|byte| byte.is_ascii_alphabetic())
            .map(|byte| char::from(*byte))
            .collect();
        match keyword.as_str() {
            "DOCTYPE" => unsupported(
                self.format,
                self.line,
                "a document type declaration (`<!DOCTYPE`)",
                "document type definitions and the entities they declare are not read",
            ),
            "ENTITY" => unsupported(
                self.format,
                self.line,
                "an entity declaration (`<!ENTITY`)",
                "only the five predefined entities are read",
            ),
            _ => self.bad(format!(
                "`<!{keyword}` opens neither a comment nor anything this reader knows"
            )),
        }
    }
}

/// Check every character of the source and bound what its tree can occupy.
fn survey(ctx: &Ctx, format: &str, text: &str) -> Result<u64> {
    let bytes = text.as_bytes();
    let (mut tags, mut equals, mut references) = (0u64, 0u64, 0u64);
    let mut line = 1usize;
    for (at, &byte) in bytes.iter().enumerate() {
        if at.is_multiple_of(SURVEY_STRIDE) {
            ctx.check_cancelled()?;
        }
        match byte {
            b'<' => tags += 1,
            b'=' => equals += 1,
            b'&' => references += 1,
            b'\n' => line += 1,
            b'\r' => {
                if bytes.get(at + 1) != Some(&b'\n') {
                    line += 1;
                }
            }
            0..=8 | 0x0b | 0x0c | 0x0e..=0x1f => {
                return Err(invalid(
                    format,
                    line,
                    format!("the control character U+{byte:04X} is not an XML character"),
                ));
            }
            // U+FFFE and U+FFFF in UTF-8.
            0xef if bytes.get(at + 1) == Some(&0xbf)
                && matches!(bytes.get(at + 2), Some(0xbe | 0xbf)) =>
            {
                return Err(invalid(
                    format,
                    line,
                    "U+FFFE and U+FFFF are not XML characters",
                ));
            }
            _ => {}
        }
    }
    // Every element costs a `<`, every attribute an `=`, and every piece of
    // interrupted character data a `<` or an `&`. Vectors grow by doubling,
    // hence the twos.
    let size = |bytes: usize| u64::try_from(bytes).unwrap_or(u64::MAX);
    let node = size(size_of::<Node<'_>>()).saturating_add(size(size_of::<Pieces>()));
    let pieces = tags
        .saturating_add(references.saturating_mul(2))
        .saturating_add(1);
    let bound = tags
        .saturating_mul(node)
        .saturating_add(equals.saturating_mul(size(size_of::<Attribute<'_>>())))
        .saturating_add(pieces.saturating_mul(size(size_of::<Mark>())))
        .saturating_add(size(text.len()))
        .saturating_mul(2);
    Ok(bound)
}

/// Parse `text` as a document of the subset this module reads.
///
/// `format` labels the errors (`vasprun:line 12`). The bound on the tree is
/// reserved against the memory budget of `ctx` until the returned document
/// is dropped.
///
/// # Errors
/// [`QError::InvalidInput`] with a line for text that is not well-formed
/// XML: a character XML does not allow, a mismatched or unclosed tag, a
/// repeated attribute, an unquoted attribute value, `--` in a comment, text
/// or a second element outside the root, no root at all.
/// [`QError::Unsupported`] with a line for well-formed XML outside the
/// subset: a document type declaration, an entity other than the five
/// predefined, a CDATA section, mixed content, a name outside ASCII,
/// nesting beyond [`MAX_DEPTH`], more than [`MAX_ATTRIBUTES`] attributes on
/// a tag; and for a source above
/// [`MAX_SOURCE_BYTES`](crate::text::MAX_SOURCE_BYTES).
/// [`QError::MemoryExceeded`] and [`QError::Cancelled`] from the context.
pub fn parse<'a>(ctx: &'a Ctx, format: &'static str, text: &'a str) -> Result<Document<'a>> {
    text::admit(ctx, format, text, 1)?;
    let bound = survey(ctx, format, text)?;
    ctx.memory().reserve(bound)?;
    let held = Held {
        budget: ctx.memory(),
        bytes: bound,
    };
    let mut parser = Parser {
        format,
        source: text,
        bytes: text.as_bytes(),
        at: 0,
        line: 1,
        nodes: Vec::new(),
        attributes: Vec::new(),
        open: Vec::new(),
        root: NONE,
    };
    if text.starts_with('\u{feff}') {
        parser.at = '\u{feff}'.len_utf8();
    }
    if parser.looking_at("<?xml")
        && parser
            .bytes
            .get(parser.at + 5)
            .is_some_and(|byte| is_space(*byte))
    {
        parser.declaration()?;
    }
    let mut events = 0usize;
    while let Some(byte) = parser.peek() {
        if events.is_multiple_of(text::CANCEL_STRIDE) {
            ctx.check_cancelled()?;
        }
        events = events.wrapping_add(1);
        if byte != b'<' {
            parser.character_data()?;
        } else if parser.looking_at("<!--") {
            parser.comment()?;
        } else if parser.looking_at("<!") {
            return Err(parser.declaration_markup());
        } else if parser.looking_at("<?") {
            parser.instruction()?;
        } else if parser.looking_at("</") {
            parser.end_tag()?;
        } else {
            parser.start_tag()?;
        }
    }
    if let Some(node) = parser
        .open
        .last()
        .and_then(|open| parser.nodes.get(open.node))
    {
        return Err(invalid(
            format,
            node.line,
            format!("`<{}>` is never closed", node.name),
        ));
    }
    if parser.root == NONE {
        return Err(invalid(
            format,
            parser.line,
            "the document has no root element",
        ));
    }
    Ok(Document {
        format,
        source: text,
        nodes: parser.nodes,
        attributes: parser.attributes,
        root: parser.root,
        held,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const SMALL: &str = "<?xml version=\"1.0\" encoding='UTF-8'?>\n\
        <!-- a comment -->\n\
        <root a=\"1\" b='two \"quoted\" words'>\n\
        \x20 <leaf  k = \"v\" >  1.5 -2\n\
        \x20 3e4 </leaf>\n\
        \x20 <empty/>\n\
        \x20 <qes:name xmlns:qes=\"urn:x\">te>xt</qes:name>\n\
        </root>\n\
        <?trailer done?>\n";

    fn first<'d, 'a>(element: Element<'d, 'a>, name: &str) -> Element<'d, 'a> {
        element
            .named(name)
            .next()
            .unwrap_or_else(|| panic!("no <{name}>"))
    }

    /// `format:line N: message` of the refusal of `text`.
    fn refusal(text: &str) -> String {
        let ctx = Ctx::new();
        match parse(&ctx, "xml", text).expect_err(text) {
            QError::InvalidInput { field, message } => format!("invalid {field}: {message}"),
            QError::Unsupported { what, hint } => {
                format!("unsupported {what} {}", hint.unwrap_or_default())
            }
            other => panic!("unexpected error {other:?}"),
        }
    }

    #[test]
    fn a_document_reads_as_elements_attributes_and_text() {
        let ctx = Ctx::new();
        let document = parse(&ctx, "xml", SMALL).unwrap();
        assert_eq!(document.elements(), 4);
        let root = document.root();
        assert_eq!((root.name(), root.line()), ("root", 3));
        assert_eq!(root.attribute("a"), Some("1"));
        assert_eq!(root.attribute("b"), Some("two \"quoted\" words"));
        assert_eq!(root.attribute("c"), None);
        // White space between children is not character data of the parent.
        assert_eq!(root.text(), "");
        let names: Vec<&str> = root.children().map(Element::name).collect();
        assert_eq!(names, ["leaf", "empty", "qes:name"]);

        let leaf = first(root, "leaf");
        assert_eq!((leaf.line(), leaf.attribute("k")), (4, Some("v")));
        assert_eq!(leaf.text(), "  1.5 -2\n  3e4 ");
        let tokens: Vec<(usize, &str)> = leaf.tokens().collect();
        assert_eq!(tokens, [(4, "1.5"), (4, "-2"), (5, "3e4")]);

        let empty = first(root, "empty");
        assert_eq!((empty.line(), empty.text()), (6, ""));
        assert_eq!(empty.children().count(), 0);
        assert_eq!(empty.tokens().count(), 0);

        // A prefix is part of the name and `xmlns` is an attribute.
        let prefixed = first(root, "qes:name");
        assert_eq!(prefixed.attribute("xmlns:qes"), Some("urn:x"));
        assert_eq!(prefixed.text(), "te>xt");
        assert!(root.named("name").next().is_none());

        assert_eq!(root.required("leaf").unwrap().line(), 4);
        assert!(root.optional("absent").unwrap().is_none());
        let missing = root.required("absent").unwrap_err();
        assert_eq!(
            missing,
            invalid("xml", 3, "`<root>` holds no `<absent>`".to_owned())
        );
    }

    #[test]
    fn a_repeated_child_is_refused_where_one_is_expected() {
        let ctx = Ctx::new();
        let document = parse(&ctx, "xml", "<a>\n<b/>\n<c/>\n<b/>\n</a>").unwrap();
        let QError::InvalidInput { field, message } = document.root().optional("b").unwrap_err()
        else {
            panic!("wrong variant");
        };
        assert_eq!(field, "xml:line 4");
        assert!(message.contains("a second `<b>`"), "{message}");
        assert_eq!(document.root().named("b").count(), 2);
    }

    #[test]
    fn the_five_entities_and_character_references_resolve() {
        let ctx = Ctx::new();
        let text = "<a v=\"&lt;&gt;&amp;&apos;&quot;&#65;&#x42;&#x63;\">\
                    x&lt;y&gt;z &amp; &apos;q&apos; &quot;r&quot; &#65;&#x42;&#x0063;&#233;&#x1F600;</a>";
        let document = parse(&ctx, "xml", text).unwrap();
        let root = document.root();
        assert_eq!(root.attribute("v"), Some("<>&'\"ABc"));
        assert_eq!(root.text(), "x<y>z & 'q' \"r\" ABc\u{e9}\u{1f600}");
    }

    #[test]
    fn attribute_values_are_normalised() {
        let ctx = Ctx::new();
        // §3.3.3: a literal tab or line break becomes a space, `CR LF` one
        // space; a referenced one is kept as the character it names.
        let text = "<a v=\"p\tq\nr\r\ns\rt\" w='x&#10;y&#9;z' u='plain'\n/>";
        let document = parse(&ctx, "xml", text).unwrap();
        let root = document.root();
        assert_eq!(root.attribute("v"), Some("p q r s t"));
        assert_eq!(root.attribute("w"), Some("x\ny\tz"));
        assert_eq!(root.attribute("u"), Some("plain"));
        // The line of an element after a value that spans lines.
        let document = parse(&ctx, "xml", "<a>\n<b v='1\n2\r\n3'/>\n<c/>\n</a>").unwrap();
        assert_eq!(first(document.root(), "b").line(), 2);
        assert_eq!(first(document.root(), "c").line(), 5);
    }

    #[test]
    fn line_ends_are_normalised_and_counted_once() {
        let ctx = Ctx::new();
        // §2.11: `CR LF` and a lone `CR` are each one line feed.
        let text = "<a>\r\n<b>1\r\n2\r3\n4</b>\r<c/>\r\n</a>";
        let document = parse(&ctx, "xml", text).unwrap();
        let b = first(document.root(), "b");
        assert_eq!(b.line(), 2);
        assert_eq!(b.text(), "1\n2\n3\n4");
        let tokens: Vec<(usize, &str)> = b.tokens().collect();
        assert_eq!(tokens, [(2, "1"), (3, "2"), (4, "3"), (5, "4")]);
        assert_eq!(first(document.root(), "c").line(), 6);
    }

    #[test]
    fn tokens_carry_their_lines_through_comments_and_references() {
        let ctx = Ctx::new();
        let text = "<a>\n\
                    1 2\n\
                    <!-- a comment\n\
                    over two lines -->3\n\
                    4&#10;5 &#x36;\n\
                    <?skip\nthis?> 7.<!---->5\n\
                    </a>";
        let document = parse(&ctx, "xml", text).unwrap();
        let tokens: Vec<(usize, &str)> = document.root().tokens().collect();
        // `&#10;` separates tokens without being a line of the source, and a
        // comment inside a token does not split it.
        assert_eq!(
            tokens,
            [
                (2, "1"),
                (2, "2"),
                (4, "3"),
                (5, "4"),
                (5, "5"),
                (5, "6"),
                (7, "7.5"),
            ]
        );
    }

    #[test]
    #[allow(
        clippy::float_cmp,
        reason = "a decimal read from text is compared with the same decimal typed here"
    )]
    fn numbers_are_read_strictly_with_the_line_of_the_token() {
        let ctx = Ctx::new();
        let document = parse(&ctx, "xml", "<v>\n 1.5 -2e1\n 0.25\n</v>").unwrap();
        let root = document.root();
        assert_eq!(fixed::<3>(root, text::decimal).unwrap(), [1.5, -20.0, 0.25]);
        let mut values = Vec::new();
        reals(root, text::decimal, 3, &mut values).unwrap();
        assert_eq!(values, [1.5, -20.0, 0.25]);

        let located = |error: QError| match error {
            QError::InvalidInput { field, message } => (field, message),
            other => panic!("unexpected error {other:?}"),
        };
        // Too few is blamed on the element, too many on the extra token.
        let (field, message) = located(fixed::<4>(root, text::decimal).unwrap_err());
        assert_eq!(field, "xml:line 1");
        assert!(message.contains("holds 3 numbers where 4"), "{message}");
        let (field, message) = located(fixed::<2>(root, text::decimal).unwrap_err());
        assert_eq!(field, "xml:line 3");
        assert!(message.contains("more than the 2 numbers"), "{message}");
        let mut values = Vec::new();
        let (field, _) = located(reals(root, text::decimal, 2, &mut values).unwrap_err());
        assert_eq!((field.as_str(), values.len()), ("xml:line 3", 2));

        for (bad, why) in [
            ("nan", "not a finite number"),
            ("inf", "not a finite number"),
            ("1e999", "not a finite number"),
            ("0x10", "not a finite number"),
            ("********", "overflowed its Fortran format"),
            ("1.0d0", "not a finite number"),
        ] {
            let text = format!("<v>\n 1.5\n {bad} 2\n</v>");
            let document = parse(&ctx, "xml", &text).unwrap();
            let (field, message) = located(fixed::<3>(document.root(), text::decimal).unwrap_err());
            assert_eq!(field, "xml:line 3", "{bad}");
            assert!(message.contains(why), "{bad}: {message}");
        }
        // The Fortran grammar admits the `D` exponent and nothing else new.
        let document = parse(&ctx, "xml", "<v>1.0d0 -2.5D+01</v>").unwrap();
        assert_eq!(
            fixed::<2>(document.root(), text::fortran_decimal).unwrap(),
            [1.0, -25.0]
        );
    }

    #[test]
    fn comments_instructions_and_the_declaration_are_read_for_form() {
        let ctx = Ctx::new();
        for good in [
            "<a/>",
            "\u{feff}<a/>",
            "<?xml version=\"1.0\"?><a/>",
            "<?xml version='1.1' encoding=\"ISO-8859-1\" standalone='no' ?>\n<a/>",
            "\u{feff}<?xml version=\"1.0\" standalone=\"yes\"?><a/>",
            "<?xml-stylesheet href=\"x\"?><a/>",
            "<!----><a/><!-- - -->\n<?pi?>\n",
            "<!-- <b> & </b> ]]> --><a><?pi a > b?><!-- > --></a>",
            "<a ></a >",
            "<a\n x\n =\n '1'\n/>",
            "<_a.b-c:d1/>",
        ] {
            let document = parse(&ctx, "xml", good).unwrap_or_else(|e| panic!("{good}: {e}"));
            assert_eq!(document.elements(), 1, "{good}");
        }
        for (bad, why) in [
            ("<?xml version=\"2.0\"?><a/>", "not of the form `1.x`"),
            ("<?xml version=\"1.\"?><a/>", "not of the form `1.x`"),
            (
                "<?xml encoding=\"UTF-8\"?><a/>",
                "does not begin with `version`",
            ),
            (
                "<?xml version=\"1.0\" encoding=\"8bit\"?><a/>",
                "not the name of an encoding",
            ),
            (
                "<?xml version=\"1.0\" standalone=\"maybe\"?><a/>",
                "neither `yes` nor `no`",
            ),
            (
                "<?xml version=\"1.0\" bogus=\"1\"?><a/>",
                "malformed or never closed",
            ),
            ("<?xml version=\"1.0\"><a/>", "malformed or never closed"),
            ("<?xml version=1.0?><a/>", "is not quoted"),
            ("<?xml version=\"1.0?>\n<a/>", "never closed"),
            (" <?xml version=\"1.0\"?><a/>", "not at the very start"),
            ("<a/><?XML version=\"1.0\"?>", "not at the very start"),
            ("<a/><?pi x", "never closed"),
            ("<a/><?pi", "is malformed"),
            ("<a/><?pi+x?>", "is malformed"),
            ("<a/><??>", "target is expected"),
        ] {
            let message = refusal(bad);
            assert!(
                message.starts_with("invalid xml:line 1:"),
                "{bad}: {message}"
            );
            assert!(message.contains(why), "{bad}: {message}");
        }
    }

    #[test]
    fn what_is_not_well_formed_is_refused_with_its_line() {
        for (bad, line, why) in [
            (
                "<a>\n<b>\n</a>",
                3,
                "`</a>` closes the `<b>` opened on line 2",
            ),
            ("<a>\n<b>", 2, "`<b>` is never closed"),
            ("<a>\n<b></b>", 1, "`<a>` is never closed"),
            ("</a>", 1, "closes no open element"),
            ("<a/>\n</a>", 2, "closes no open element"),
            ("<a x=\"1\"\n x=\"2\"/>", 2, "attribute `x` appears twice"),
            ("<a>\n</a>\ntext", 3, "text outside the root element"),
            ("text\n<a/>", 1, "text outside the root element"),
            ("<a/>\n&amp;", 2, "text outside the root element"),
            ("<a/>\n<b/>", 2, "`<b>` after the root element has closed"),
            ("", 1, "no root element"),
            (" \n \n", 3, "no root element"),
            ("<!-- only a comment -->\n", 2, "no root element"),
            ("<a x=1/>", 1, "attribute `x` is not quoted"),
            ("<a\n x=\"1/>", 2, "attribute `x` is never closed"),
            ("<a x/>", 1, "attribute `x` has no `=`"),
            ("<a\nx=\"a<b\"/>", 2, "`<` in the value of attribute `x`"),
            (
                "<a x=\"1\"y=\"2\"/>",
                1,
                "white space is missing before an attribute",
            ),
            ("<a x='&bogus'/>", 1, "begins no reference"),
            ("<a\n", 1, "the tag `<a` is never closed"),
            ("<a></a", 1, "the end tag `</a` is never closed"),
            ("<a></ a>", 1, "an element name is expected"),
            ("<1a/>", 1, "an element name is expected"),
            ("< a/>", 1, "an element name is expected"),
            ("<a/ >", 1, "white space is missing"),
            ("<a 1='2'/>", 1, "an attribute name is expected"),
            ("<a>\n<!-- x -- y -->\n</a>", 2, "`--` inside a comment"),
            ("<a>\n<!-- x\n--->\n</a>", 3, "`--` inside a comment"),
            ("<a>\n<!-- x\n</a>", 2, "a comment that is never closed"),
            ("<a>\n<!x>\n</a>", 2, "opens neither a comment"),
            ("<a>\n& </a>", 2, "begins no reference"),
            ("<a>&;</a>", 1, "begins no reference"),
            ("<a>&amp</a>", 1, "begins no reference"),
            ("<a>&#0;</a>", 1, "does not refer to an XML character"),
            ("<a>&#x1F;</a>", 1, "does not refer to an XML character"),
            ("<a>&#xD800;</a>", 1, "does not refer to an XML character"),
            ("<a>&#xFFFE;</a>", 1, "does not refer to an XML character"),
            ("<a>&#x110000;</a>", 1, "does not refer to an XML character"),
            (
                "<a>&#99999999999999999999;</a>",
                1,
                "does not refer to an XML character",
            ),
            ("<a>&#;</a>", 1, "does not refer to an XML character"),
            ("<a>&#x;</a>", 1, "does not refer to an XML character"),
            ("<a>&#12a;</a>", 1, "does not refer to an XML character"),
            ("<a>\n1 ]]> 2</a>", 2, "`]]>` in character data"),
            ("<a>\n\n\u{1}</a>", 3, "U+0001 is not an XML character"),
            ("<a>\n\u{0}</a>", 2, "U+0000 is not an XML character"),
            ("<a>\u{c}</a>", 1, "U+000C is not an XML character"),
            ("<a>\n\u{ffff}</a>", 2, "U+FFFE and U+FFFF"),
            ("<a x='\u{fffe}'/>", 1, "U+FFFE and U+FFFF"),
        ] {
            let message = refusal(bad);
            let located = format!("invalid xml:line {line}:");
            assert!(message.starts_with(&located), "{bad:?}: {message}");
            assert!(message.contains(why), "{bad:?}: {message}");
        }
    }

    #[test]
    fn what_is_outside_the_subset_is_refused_by_name() {
        for (text, line, why) in [
            (
                "<?xml version=\"1.0\"?>\n<!DOCTYPE a [<!ENTITY x \"y\">]>\n<a>&x;</a>",
                2,
                "a document type declaration",
            ),
            (
                // The entity-expansion attack: refused before any entity is read.
                "<!DOCTYPE lolz [\n<!ENTITY lol \"lol\">\n<!ENTITY lol2 \"&lol;&lol;\">\n]>\n\
                 <lolz>&lol2;</lolz>",
                1,
                "a document type declaration",
            ),
            (
                "<!DOCTYPE a SYSTEM \"file:///etc/passwd\"><a/>",
                1,
                "a document type declaration",
            ),
            ("<a>\n<!ENTITY x \"y\">\n</a>", 2, "an entity declaration"),
            ("<a>\n&nbsp;</a>", 2, "the entity reference `&nbsp;`"),
            ("<a v='&x;'/>", 1, "the entity reference `&x;`"),
            ("<a>\n<![CDATA[1 2]]>\n</a>", 2, "a CDATA section"),
            (
                "<a>\ntext<b/></a>",
                2,
                "character data beside child elements in `<a>`",
            ),
            (
                "<a><b/>\n\ntext</a>",
                3,
                "character data beside child elements in `<a>`",
            ),
            (
                "<a><b/>&#65;</a>",
                1,
                "character data beside child elements in `<a>`",
            ),
            (
                "<a>\n<\u{e9}l/></a>",
                2,
                "an element name with a character outside ASCII",
            ),
            (
                "<a>\n<el\u{e9}/></a>",
                2,
                "an element name with a character outside ASCII",
            ),
            (
                "<a \u{e9}='1'/>",
                1,
                "an attribute name with a character outside ASCII",
            ),
        ] {
            let message = refusal(text);
            let located = format!("unsupported xml:line {line}:");
            assert!(message.starts_with(&located), "{text:?}: {message}");
            assert!(message.contains(why), "{text:?}: {message}");
        }
        // White space, written out or referenced, beside children is not
        // mixed content; non-ASCII text and attribute values are text.
        let ctx = Ctx::new();
        let document = parse(
            &ctx,
            "xml",
            "<a> <b v='\u{e9}'>\u{e5}</b>&#32;\n<c/>&#x9;</a>",
        )
        .unwrap();
        assert_eq!(document.root().text(), "");
        assert_eq!(first(document.root(), "b").text(), "\u{e5}");
        assert_eq!(first(document.root(), "b").attribute("v"), Some("\u{e9}"));
    }

    #[test]
    fn the_ceilings_are_exact_and_a_hostile_nest_is_refused_by_count() {
        let ctx = Ctx::new();
        let nest = |depth: usize| format!("{}{}", "<a>\n".repeat(depth), "</a>".repeat(depth));
        let deepest = nest(MAX_DEPTH);
        let document = parse(&ctx, "xml", &deepest).unwrap();
        assert_eq!(document.elements(), MAX_DEPTH);
        let mut depth = 0;
        let mut element = Some(document.root());
        while let Some(current) = element {
            depth += 1;
            assert_eq!(current.line(), depth);
            element = current.children().next();
        }
        assert_eq!(depth, MAX_DEPTH);
        drop(document);

        let message = refusal(&nest(MAX_DEPTH + 1));
        let located = format!("unsupported xml:line {}:", MAX_DEPTH + 1);
        assert!(message.starts_with(&located), "{message}");
        assert!(message.contains("nested more than 64 deep"), "{message}");
        // Deep enough to exhaust the stack of a reader that recursed.
        let message = refusal(&"<a>".repeat(1_000_000));
        assert!(message.contains("nested more than 64 deep"), "{message}");

        // Width is not depth.
        let wide = format!("<a>{}</a>", "<b/>".repeat(10_000));
        let document = parse(&ctx, "xml", &wide).unwrap();
        assert_eq!(document.root().children().count(), 10_000);
        drop(document);

        let attributes = |count: usize| {
            let mut tag = String::from("<a");
            for index in 0..count {
                tag.push_str(&[" k", &index.to_string(), "='", &index.to_string(), "'"].concat());
            }
            tag + "/>"
        };
        let text = attributes(MAX_ATTRIBUTES);
        let document = parse(&ctx, "xml", &text).unwrap();
        assert_eq!(document.root().attribute("k63"), Some("63"));
        drop(document);
        let message = refusal(&attributes(MAX_ATTRIBUTES + 1));
        assert!(message.contains("more than 64 attributes"), "{message}");
    }

    #[test]
    fn the_tree_is_reserved_while_the_document_lives() {
        let ctx = Ctx::new();
        let document = parse(&ctx, "xml", SMALL).unwrap();
        let reserved = document.reserved_bytes();
        assert!(reserved >= 2 * u64::try_from(SMALL.len()).unwrap());
        assert_eq!(ctx.memory().used(), reserved);
        let second = parse(&ctx, "xml", SMALL).unwrap();
        assert_eq!(ctx.memory().used(), 2 * reserved);
        drop(document);
        drop(second);
        assert_eq!(ctx.memory().used(), 0);
        // A refused document holds nothing.
        assert!(parse(&ctx, "xml", "<a><b></a>").is_err());
        assert_eq!(ctx.memory().used(), 0);

        // The bound is the admission: one byte under it is refused before a
        // node is built, and exactly it is enough.
        let enough = Ctx::new().with_memory_limit(reserved);
        assert!(parse(&enough, "xml", SMALL).is_ok());
        let short = Ctx::new().with_memory_limit(reserved - 1);
        assert!(matches!(
            parse(&short, "xml", SMALL),
            Err(QError::MemoryExceeded { requested_bytes, .. }) if requested_bytes == reserved
        ));
        assert_eq!(short.memory().used(), 0);
        let starved = Ctx::new().with_memory_limit(16);
        assert!(matches!(
            parse(&starved, "xml", SMALL),
            Err(QError::MemoryExceeded { .. })
        ));
    }

    #[test]
    fn a_cancelled_context_stops_the_reader() {
        let ctx = Ctx::new();
        ctx.cancel_token().cancel();
        assert!(matches!(
            parse(&ctx, "xml", SMALL),
            Err(QError::Cancelled { .. })
        ));
        assert_eq!(ctx.memory().used(), 0);
        assert!(matches!(poll(&ctx, 0), Err(QError::Cancelled { .. })));
        assert!(poll(&ctx, 1).is_ok());
    }

    #[test]
    fn a_source_above_the_ceiling_is_refused_by_size() {
        let ctx = Ctx::new();
        let huge = " ".repeat(text::MAX_SOURCE_BYTES + 1);
        assert!(matches!(
            parse(&ctx, "xml", &huge),
            Err(QError::Unsupported { .. })
        ));
    }

    #[test]
    fn rows_are_admitted_against_the_budget() {
        let ctx = Ctx::new().with_memory_limit(1000);
        assert!(admit_rows(&ctx, 10, 100).is_ok());
        assert!(matches!(
            admit_rows(&ctx, 11, 100),
            Err(QError::MemoryExceeded {
                requested_bytes: 1100,
                ..
            })
        ));
        assert!(matches!(
            admit_rows(&ctx, usize::MAX, usize::MAX),
            Err(QError::MemoryExceeded { .. })
        ));
    }
}
