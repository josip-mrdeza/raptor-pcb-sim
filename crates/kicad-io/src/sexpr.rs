use pcb_core::{CancellationToken, CancelledError};
use thiserror::Error;

/// Parsed S-expression node representing KiCad `.kicad_pcb` / `.kicad_sch` trees.
#[derive(Debug, Clone, PartialEq)]
pub enum SExpr {
    Atom(String),
    Str(String),
    List(Vec<SExpr>),
}

impl SExpr {
    pub fn as_list(&self) -> Option<&[SExpr]> {
        match self {
            SExpr::List(items) => Some(items),
            _ => None,
        }
    }

    pub fn as_text(&self) -> Option<&str> {
        match self {
            SExpr::Atom(s) | SExpr::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        self.as_text()?.parse::<f32>().ok()
    }

    pub fn as_u32(&self) -> Option<u32> {
        self.as_text()?.parse::<u32>().ok()
    }

    /// Returns the leading tag atom if this node is a non-empty list starting with an atom.
    pub fn tag(&self) -> Option<&str> {
        match self {
            SExpr::List(items) => items.first()?.as_text(),
            _ => None,
        }
    }

    /// Finds the first direct child list with the given tag.
    pub fn find_child(&self, tag: &str) -> Option<&SExpr> {
        self.as_list()?.iter().find(|n| n.tag() == Some(tag))
    }

    /// Iterates direct child lists with the given tag.
    pub fn children_with_tag<'a>(&'a self, tag: &'a str) -> impl Iterator<Item = &'a SExpr> {
        self.as_list()
            .unwrap_or(&[])
            .iter()
            .filter(move |n| n.tag() == Some(tag))
    }

    /// Returns text of the first argument after the tag (`(tag val)` -> `Some("val")`).
    pub fn first_arg_text(&self) -> Option<&str> {
        self.as_list()?.get(1)?.as_text()
    }

    /// Returns the first child's first argument text (`(parent (tag val))` -> `Some("val")`).
    pub fn child_arg_text(&self, tag: &str) -> Option<&str> {
        self.find_child(tag)?.first_arg_text()
    }

    /// Returns the first child's first argument parsed as `f32`.
    pub fn child_arg_f32(&self, tag: &str) -> Option<f32> {
        self.child_arg_text(tag)?.parse::<f32>().ok()
    }

    /// Parses `(tag x y)` into `[x, y]`.
    pub fn child_xy(&self, tag: &str) -> Option<[f32; 2]> {
        let items = self.find_child(tag)?.as_list()?;
        Some([items.get(1)?.as_f32()?, items.get(2)?.as_f32()?])
    }

    /// Parses `(tag x y [angle])` into `(x, y, angle_deg)`.
    pub fn child_xya(&self, tag: &str) -> Option<(f32, f32, f32)> {
        let items = self.find_child(tag)?.as_list()?;
        let x = items.get(1)?.as_f32()?;
        let y = items.get(2)?.as_f32()?;
        let a = items.get(3).and_then(SExpr::as_f32).unwrap_or(0.0);
        Some((x, y, a))
    }
}

#[derive(Debug, Error)]
pub enum ParseError {
    #[error("unexpected end of input at line {line}, col {col}")]
    UnexpectedEof { line: usize, col: usize },
    #[error("unexpected closing parenthesis ')' at line {line}, col {col}")]
    UnexpectedClose { line: usize, col: usize },
    #[error("unterminated string literal at line {line}, col {col}")]
    UnterminatedString { line: usize, col: usize },
    #[error("parse cancelled")]
    Cancelled,
}

impl From<CancelledError> for ParseError {
    fn from(_: CancelledError) -> Self {
        ParseError::Cancelled
    }
}

/// Parses a KiCad S-expression string with cooperative cancellation checks every 4,096 tokens.
pub fn parse_sexpr(input: &str, cancel: &CancellationToken) -> Result<SExpr, ParseError> {
    let bytes = input.as_bytes();
    let mut i = 0usize;
    let mut line = 1usize;
    let mut col = 1usize;
    let mut stack: Vec<Vec<SExpr>> = Vec::with_capacity(64);
    let mut root: Option<SExpr> = None;
    let mut token_count = 0usize;

    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            if b == b'\n' {
                line += 1;
                col = 1;
            } else {
                col += 1;
            }
            i += 1;
            continue;
        }
        // Skip `;` line comments
        if b == b';' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }

        token_count += 1;
        if token_count & 4095 == 0 {
            cancel.check()?;
        }

        match b {
            b'(' => {
                stack.push(Vec::new());
                i += 1;
                col += 1;
            }
            b')' => {
                let Some(finished) = stack.pop() else {
                    return Err(ParseError::UnexpectedClose { line, col });
                };
                let node = SExpr::List(finished);
                if let Some(parent) = stack.last_mut() {
                    parent.push(node);
                } else {
                    root = Some(node);
                    break;
                }
                i += 1;
                col += 1;
            }
            b'"' => {
                let start_line = line;
                let start_col = col;
                i += 1;
                col += 1;
                let mut s = String::new();
                let mut closed = false;
                while i < bytes.len() {
                    let ch = bytes[i];
                    if ch == b'\\' && i + 1 < bytes.len() {
                        let next = bytes[i + 1];
                        match next {
                            b'n' => s.push('\n'),
                            b'r' => s.push('\r'),
                            b't' => s.push('\t'),
                            b'"' => s.push('"'),
                            b'\\' => s.push('\\'),
                            other => s.push(other as char),
                        }
                        i += 2;
                        col += 2;
                    } else if ch == b'"' {
                        i += 1;
                        col += 1;
                        closed = true;
                        break;
                    } else {
                        if ch == b'\n' {
                            line += 1;
                            col = 1;
                        } else {
                            col += 1;
                        }
                        let rest = &input[i..];
                        let ch_utf8 = rest.chars().next().unwrap();
                        s.push(ch_utf8);
                        i += ch_utf8.len_utf8();
                    }
                }
                if !closed {
                    return Err(ParseError::UnterminatedString {
                        line: start_line,
                        col: start_col,
                    });
                }
                let node = SExpr::Str(s);
                if let Some(parent) = stack.last_mut() {
                    parent.push(node);
                } else {
                    root = Some(node);
                }
            }
            _ => {
                let start = i;
                while i < bytes.len() {
                    let ch = bytes[i];
                    if ch.is_ascii_whitespace() || ch == b'(' || ch == b')' || ch == b'"' {
                        break;
                    }
                    i += 1;
                    col += 1;
                }
                let node = SExpr::Atom(input[start..i].to_string());
                if let Some(parent) = stack.last_mut() {
                    parent.push(node);
                } else {
                    root = Some(node);
                }
            }
        }
    }

    if !stack.is_empty() {
        return Err(ParseError::UnexpectedEof { line, col });
    }
    root.ok_or(ParseError::UnexpectedEof { line, col })
}
