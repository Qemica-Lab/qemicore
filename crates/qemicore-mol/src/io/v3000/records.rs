use super::{invalid, unsupported};
use crate::io::{
    column, require_ascii,
    topology::{MAX_INPUT_BYTES, MAX_INPUT_LINES, MAX_LINE_BYTES},
};
use qemicore_common::Result;
use std::{iter::Enumerate, str::Lines};

pub(super) struct Records<'a> {
    lines: Enumerate<Lines<'a>>,
}

pub(super) struct Record {
    pub(super) line: usize,
    pub(super) fields: Vec<String>,
}

impl Record {
    pub(super) fn matches(&self, expected: &[&str]) -> bool {
        self.fields.len() == expected.len()
            && self
                .fields
                .iter()
                .zip(expected)
                .all(|(a, b)| a.eq_ignore_ascii_case(b))
    }

    pub(super) fn expect(&self, expected: &[&str]) -> Result<()> {
        if !self.matches(expected) {
            return Err(unsupported(
                self.line,
                &format!(
                    "expected {}; extra blocks/annotations are not represented",
                    expected.join(" ")
                ),
            ));
        }
        Ok(())
    }
}

impl<'a> Records<'a> {
    pub(super) fn new(text: &'a str) -> Result<Self> {
        if text.len() > MAX_INPUT_BYTES
            || text.lines().take(MAX_INPUT_LINES + 1).count() > MAX_INPUT_LINES
        {
            return Err(invalid(0, "input exceeds one MiB or 40000 lines"));
        }
        if let Some((i, _)) = text
            .lines()
            .enumerate()
            .find(|(_, l)| l.len() > MAX_LINE_BYTES)
        {
            return Err(invalid(i + 1, "physical line exceeds 4096 bytes"));
        }
        let mut lines = text.lines().enumerate();
        for i in 1..=4 {
            let (_, line) = lines
                .next()
                .ok_or_else(|| invalid(i, "missing molfile header"))?;
            require_ascii(line, i, "V3000")?;
            if i == 4 && !column(line, 34, 39).trim().eq_ignore_ascii_case("V3000") {
                return Err(invalid(i, "expected V3000 version tag"));
            }
        }
        Ok(Self { lines })
    }

    pub(super) fn next(&mut self) -> Result<Record> {
        let mut assembled = String::new();
        let mut first = None;
        loop {
            let (i, physical) = self
                .lines
                .next()
                .ok_or_else(|| invalid(first.unwrap_or(0), "truncated V3000 record"))?;
            let line = *first.get_or_insert(i + 1);
            require_ascii(physical, i + 1, "V3000")?;
            let physical = physical.trim_end();
            if !physical
                .get(..7)
                .is_some_and(|p| p.eq_ignore_ascii_case("M  V30 "))
            {
                return Err(invalid(i + 1, "expected M  V30 record prefix"));
            }
            let payload = &physical[7..];
            let fragment = payload.strip_suffix('-').unwrap_or(payload);
            if assembled.len() + fragment.len() > MAX_LINE_BYTES {
                return Err(invalid(
                    line,
                    "assembled continuation record exceeds 4096 bytes",
                ));
            }
            assembled.push_str(fragment);
            if fragment.len() == payload.len() {
                return Ok(Record {
                    line,
                    fields: tokens(&assembled, line)?,
                });
            }
        }
    }

    pub(super) fn finish(&mut self) -> Result<()> {
        let (i, line) = self
            .lines
            .next()
            .ok_or_else(|| invalid(0, "missing M END"))?;
        require_ascii(line, i + 1, "V3000")?;
        if !line.trim_end().eq_ignore_ascii_case("M  END") {
            return Err(unsupported(
                i + 1,
                "expected M END; trailing chemical records are not represented",
            ));
        }
        // SDF data and subsequent records are intentionally not chemical input.
        Ok(())
    }
}

fn tokens(text: &str, line: usize) -> Result<Vec<String>> {
    let mut chars = text.chars().peekable();
    let mut fields = Vec::new();
    while let Some(c) = chars.next() {
        if c.is_ascii_whitespace() {
            continue;
        }
        let mut field = String::new();
        if c == '"' {
            loop {
                match chars.next() {
                    Some('"') if chars.peek() == Some(&'"') => {
                        chars.next();
                        field.push('"');
                    }
                    Some('"') => break,
                    Some(c) => field.push(c),
                    None => return Err(invalid(line, "unterminated quoted token")),
                }
            }
            if chars.peek().is_some_and(|c| !c.is_ascii_whitespace()) {
                return Err(invalid(line, "quoted token needs a separating space"));
            }
        } else {
            field.push(c);
            while chars.peek().is_some_and(|c| !c.is_ascii_whitespace()) {
                let c = chars.next().expect("peeked character");
                if c == '"' {
                    return Err(invalid(line, "quote inside an unquoted token"));
                }
                field.push(c);
            }
        }
        fields.push(field);
    }
    Ok(fields)
}
