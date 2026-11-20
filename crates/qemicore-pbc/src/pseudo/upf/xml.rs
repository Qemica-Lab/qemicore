//! Small bounded UPF tokenizer. No DTD, external entities or general XML engine.
use super::super::invalid;
use qemicore_common::{Result, ctx::Ctx};
use std::collections::BTreeMap;

pub(super) struct Node<'a> {
    pub name: &'a str,
    pub attributes: BTreeMap<String, String>,
    pub text: &'a str,
    pub children: Vec<Node<'a>>,
}

pub(super) fn parse<'a>(ctx: &Ctx, text: &'a str) -> Result<Node<'a>> {
    let mut parser = Parser {
        ctx,
        rest: text,
        nodes: 0,
    };
    parser.space()?;
    let root = parser.node(0)?;
    parser.space()?;
    if !parser.rest.is_empty() {
        return Err(invalid("trailing UPF data"));
    }
    Ok(root)
}

struct Parser<'a, 'ctx> {
    ctx: &'ctx Ctx,
    rest: &'a str,
    nodes: usize,
}

impl<'a> Parser<'a, '_> {
    fn space(&mut self) -> Result<()> {
        loop {
            self.ctx.check_cancelled()?;
            self.rest = self.rest.trim_start();
            if let Some(comment) = self.rest.strip_prefix("<!--") {
                let end = comment
                    .find("-->")
                    .ok_or_else(|| invalid("unclosed comment"))?;
                if comment[..end].contains("--") {
                    return Err(invalid("invalid XML comment"));
                }
                self.rest = &comment[end + 3..];
            } else {
                return Ok(());
            }
        }
    }

    fn node(&mut self, depth: usize) -> Result<Node<'a>> {
        self.ctx.check_cancelled()?;
        self.nodes += 1;
        if depth > 3 || self.nodes > 256 {
            return Err(invalid("UPF nesting/node limit"));
        }
        let input = self
            .rest
            .strip_prefix('<')
            .ok_or_else(|| invalid("expected UPF tag"))?;
        let mut quote = None;
        let mut end = None;
        for (i, c) in input.char_indices() {
            if i > 16_384 {
                return Err(invalid("UPF tag is too long"));
            }
            if let Some(q) = quote {
                if c == q {
                    quote = None;
                }
            } else if c == '\'' || c == '"' {
                quote = Some(c);
            } else if c == '>' {
                end = Some(i);
                break;
            }
        }
        let end = end.ok_or_else(|| invalid("unclosed UPF tag"))?;
        let tag = input[..end].trim();
        let empty = tag.ends_with('/');
        let tag = if empty {
            tag[..tag.len() - 1].trim_end()
        } else {
            tag
        };
        let name_end = tag.find(char::is_whitespace).unwrap_or(tag.len());
        let name = &tag[..name_end];
        if name.is_empty()
            || !name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'.')
        {
            return Err(invalid("unsupported XML declaration, entity or tag"));
        }
        let attributes = attrs(&tag[name_end..])?;
        self.rest = &input[end + 1..];
        let mut node = Node {
            name,
            attributes,
            text: "",
            children: Vec::new(),
        };
        if empty {
            return Ok(node);
        }
        let close = format!("</{name}>");
        if name == "PP_INFO" {
            // Human input decks may contain '<' and '&', and are not XML.
            let end = self
                .rest
                .find(&close)
                .ok_or_else(|| invalid("unclosed PP_INFO"))?;
            node.text = &self.rest[..end];
            self.rest = &self.rest[end + close.len()..];
            return Ok(node);
        }
        self.space()?;
        if !self.rest.starts_with('<') {
            let end = self
                .rest
                .find('<')
                .ok_or_else(|| invalid("unclosed array"))?;
            node.text = &self.rest[..end];
            self.rest = &self.rest[end..];
        }
        loop {
            self.space()?;
            if let Some(rest) = self.rest.strip_prefix(&close) {
                self.rest = rest;
                return Ok(node);
            }
            if !node.text.trim().is_empty() || self.rest.starts_with("</") {
                return Err(invalid("mixed text/children or mismatched UPF closing tag"));
            }
            node.children.push(self.node(depth + 1)?);
        }
    }
}

fn attrs(mut text: &str) -> Result<BTreeMap<String, String>> {
    let mut result = BTreeMap::new();
    while !text.trim().is_empty() {
        text = text.trim_start();
        let end = text
            .find(|c: char| c == '=' || c.is_whitespace())
            .ok_or_else(|| invalid("attribute without value"))?;
        let key = &text[..end];
        if key.is_empty() || !key.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
            return Err(invalid("invalid attribute name"));
        }
        text = text[end..]
            .trim_start()
            .strip_prefix('=')
            .ok_or_else(|| invalid("expected attribute '='"))?
            .trim_start();
        let quote = text
            .chars()
            .next()
            .filter(|c| *c == '\'' || *c == '"')
            .ok_or_else(|| invalid("attribute must be quoted"))?;
        text = &text[1..];
        let end = text
            .find(quote)
            .ok_or_else(|| invalid("unclosed attribute"))?;
        let value = decode(&text[..end])?;
        if result.len() >= 64 || result.insert(key.to_owned(), value).is_some() {
            return Err(invalid("duplicate or excessive UPF attributes"));
        }
        text = &text[end + 1..];
        if !text.is_empty() && !text.starts_with(char::is_whitespace) {
            return Err(invalid("missing attribute separator"));
        }
    }
    Ok(result)
}

fn decode(text: &str) -> Result<String> {
    if text.contains('<') {
        return Err(invalid("literal '<' in attribute"));
    }
    let mut result = String::new();
    let mut rest = text;
    while let Some(start) = rest.find('&') {
        result.push_str(&rest[..start]);
        rest = &rest[start..];
        let end = rest.find(';').ok_or_else(|| invalid("unclosed entity"))?;
        result.push(match &rest[..=end] {
            "&amp;" => '&',
            "&lt;" => '<',
            "&gt;" => '>',
            "&quot;" => '"',
            "&apos;" => '\'',
            _ => {
                return Err(invalid(
                    "unsupported entity (no external entity resolution)",
                ));
            }
        });
        rest = &rest[end + 1..];
    }
    result.push_str(rest);
    Ok(result)
}
