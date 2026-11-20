//! Borrowing CIF 1.1 tokenization and flat data-block/loop grammar.
use super::{at, unsupported};
use qemicore_common::{Result, ctx::Ctx};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy)]
pub(super) struct Token<'a> {
    pub text: &'a str,
    pub line: usize,
    pub bare: bool,
}
impl Token<'_> {
    fn tag(self) -> bool {
        self.bare && self.text.starts_with('_')
    }
    fn control(self) -> bool {
        if !self.bare {
            return false;
        }
        let t = self.text.to_ascii_lowercase();
        self.tag()
            || t.starts_with("data_")
            || t.starts_with("save_")
            || ["loop_", "stop_", "global_"].contains(&t.as_str())
    }
}
pub(super) struct Column<'a> {
    pub values: Vec<Token<'a>>,
    pub group: usize,
}
pub(super) struct Block<'a> {
    pub name: &'a str,
    pub items: BTreeMap<String, Column<'a>>,
}

pub(super) fn blocks<'a>(ctx: &Ctx, text: &'a str) -> Result<Vec<Block<'a>>> {
    if text.trim_start().starts_with("#\\#CIF_2.0") {
        return Err(unsupported(
            "CIF 2.0 is not supported by the CIF 1.1 reader",
        ));
    }
    let tokens = Lexer {
        ctx,
        text,
        index: 0,
        line: 1,
        column: 0,
    }
    .tokens()?;
    let mut out: Vec<Block<'a>> = Vec::new();
    let mut index = 0;
    let mut group = 0;
    while index < tokens.len() {
        ctx.check_cancelled()?;
        let t = tokens[index];
        let lower = t.text.to_ascii_lowercase();
        if t.bare && lower.starts_with("data_") {
            start_block(&mut out, t)?;
            index += 1;
            continue;
        }
        let block = out
            .last_mut()
            .ok_or_else(|| at(t.line, "expected a data_ block header"))?;
        if t.bare && lower == "loop_" {
            group += 1;
            index += 1;
            let start = index;
            while index < tokens.len() && tokens[index].tag() {
                ctx.check_cancelled()?;
                index += 1;
            }
            let tags = &tokens[start..index];
            if tags.is_empty() {
                return Err(at(t.line, "loop requires tags"));
            }
            let start = index;
            while index < tokens.len() && !tokens[index].control() {
                ctx.check_cancelled()?;
                index += 1;
            }
            let values = &tokens[start..index];
            if values.is_empty() || values.len() % tags.len() != 0 {
                return Err(at(t.line, "empty or incomplete loop row"));
            }
            for (col, tag) in tags.iter().enumerate() {
                ctx.check_cancelled()?;
                let mut data = Vec::new();
                for row in values.chunks_exact(tags.len()) {
                    ctx.check_cancelled()?;
                    data.push(row[col]);
                }
                insert(
                    block,
                    *tag,
                    Column {
                        values: data,
                        group,
                    },
                )?;
            }
        } else if t.tag() {
            let value = tokens
                .get(index + 1)
                .copied()
                .filter(|t| !t.control())
                .ok_or_else(|| at(t.line, "data tag requires a value"))?;
            insert(
                block,
                t,
                Column {
                    values: vec![value],
                    group: 0,
                },
            )?;
            index += 2;
        } else if t.control() {
            return Err(unsupported(
                "save frames, nested loops and STAR global/stop controls are not structure input",
            ));
        } else {
            return Err(at(t.line, "value without a data tag or loop"));
        }
    }
    Ok(out)
}
fn start_block<'a>(blocks: &mut Vec<Block<'a>>, t: Token<'a>) -> Result<()> {
    let name = &t.text[5..];
    if name.is_empty()
        || name.len() > 75
        || blocks.iter().any(|b| b.name.eq_ignore_ascii_case(name))
    {
        return Err(at(
            t.line,
            "data-block name must be unique and contain 1–75 characters",
        ));
    }
    blocks.push(Block {
        name,
        items: BTreeMap::new(),
    });
    Ok(())
}
fn insert<'a>(block: &mut Block<'a>, tag: Token<'_>, column: Column<'a>) -> Result<()> {
    let key = tag.text.to_ascii_lowercase();
    if !(2..=75).contains(&key.len()) || block.items.insert(key, column).is_some() {
        return Err(at(
            tag.line,
            "data tag must be unique and contain 2–75 characters including underscore",
        ));
    }
    Ok(())
}

struct Lexer<'c, 'a> {
    ctx: &'c Ctx,
    text: &'a str,
    index: usize,
    line: usize,
    column: usize,
}
impl<'a> Lexer<'_, 'a> {
    fn step(&mut self) -> Result<u8> {
        if self.index.is_multiple_of(256) {
            self.ctx.check_cancelled()?;
        }
        let c = self.text.as_bytes()[self.index];
        if !(c == b'\t' || c == b'\r' || c == b'\n' || (32..=126).contains(&c)) {
            return Err(unsupported(
                "CIF 1.1 input requires printable ASCII, tab and line terminators",
            ));
        }
        self.index += 1;
        if c == b'\r'
            || (c == b'\n' && (self.index < 2 || self.text.as_bytes()[self.index - 2] != b'\r'))
        {
            self.line += 1;
        }
        if c == b'\n' || c == b'\r' {
            self.column = 0;
        } else {
            self.column += 1;
            if self.column > 2048 {
                return Err(at(
                    self.line,
                    "CIF 1.1 lines may not exceed 2048 characters",
                ));
            }
        }
        Ok(c)
    }
    fn tokens(mut self) -> Result<Vec<Token<'a>>> {
        let mut out = Vec::new();
        while self.index < self.text.len() {
            self.ctx.check_cancelled()?;
            let c = self.text.as_bytes()[self.index];
            if c.is_ascii_whitespace() {
                self.step()?;
                continue;
            }
            if c == b'#' {
                while self.index < self.text.len()
                    && !matches!(self.text.as_bytes()[self.index], b'\r' | b'\n')
                {
                    self.step()?;
                }
                continue;
            }
            let line = self.line;
            let token = if c == b';' && self.column == 0 {
                self.text_field()?
            } else if c == b'\'' || c == b'"' {
                self.quoted(c)?
            } else {
                if matches!(c, b'$' | b'[' | b']') {
                    return Err(at(line, "reserved leading character in unquoted value"));
                }
                let start = self.index;
                while self.index < self.text.len()
                    && !self.text.as_bytes()[self.index].is_ascii_whitespace()
                {
                    self.step()?;
                }
                Token {
                    text: &self.text[start..self.index],
                    line,
                    bare: true,
                }
            };
            out.push(token);
        }
        Ok(out)
    }
    fn quoted(&mut self, quote: u8) -> Result<Token<'a>> {
        let line = self.line;
        self.step()?;
        let start = self.index;
        while self.index < self.text.len() {
            let c = self.text.as_bytes()[self.index];
            if matches!(c, b'\n' | b'\r') {
                return Err(at(line, "quoted character value crosses a line"));
            }
            if c == quote
                && (self.index + 1 == self.text.len()
                    || self.text.as_bytes()[self.index + 1].is_ascii_whitespace())
            {
                let end = self.index;
                self.step()?;
                return Ok(Token {
                    text: &self.text[start..end],
                    line,
                    bare: false,
                });
            }
            self.step()?;
        }
        Err(at(line, "unterminated quoted character value"))
    }
    fn text_field(&mut self) -> Result<Token<'a>> {
        let line = self.line;
        self.step()?;
        let start = self.index;
        while self.index < self.text.len() {
            if self.column == 0 && self.text.as_bytes()[self.index] == b';' {
                let end = self.index;
                self.step()?;
                if self.index < self.text.len()
                    && !self.text.as_bytes()[self.index].is_ascii_whitespace()
                {
                    return Err(at(
                        self.line,
                        "text terminator must be followed by whitespace",
                    ));
                }
                return Ok(Token {
                    text: &self.text[start..end],
                    line,
                    bare: false,
                });
            }
            self.step()?;
        }
        Err(at(line, "unterminated semicolon text field"))
    }
}
