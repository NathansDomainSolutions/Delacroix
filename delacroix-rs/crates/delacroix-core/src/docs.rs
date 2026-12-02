//! Documents and reading them from disk (`.txt`, `.md`, `.docx`).

use quick_xml::events::Event;
use quick_xml::Reader;
use serde::{Deserialize, Serialize};
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use thiserror::Error;

use crate::text::Voice;

/// What kind of text a document is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Tag {
    /// Training text: Delacroix learns which words go together, their order,
    /// and its sentence skeletons from it.
    Text,
    /// The user's own words (the chat): first-person words become `SELF`.
    Author,
    /// What a significant other says to the user: their "you" is `SELF`, and
    /// their labels pull the self point (Woelfel & Fink 1980, pp. 153, 167).
    Other,
}

impl Tag {
    /// Who is speaking in a document with this tag.
    pub fn voice(self) -> Voice {
        match self {
            Tag::Text => Voice::Text,
            Tag::Author => Voice::Author,
            Tag::Other => Voice::Other,
        }
    }
}

fn one() -> f64 {
    1.0
}

/// One training document.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Document {
    /// A display name (usually the file name).
    pub name: String,
    /// The full text.
    pub text: String,
    /// Text, author or a significant other (the speaker is `name`).
    pub tag: Tag,
    /// How much this speaker matters to the user (significant others only).
    #[serde(default = "one")]
    pub significance: f64,
}

impl Document {
    /// Build a document.
    pub fn new(name: impl Into<String>, text: impl Into<String>, tag: Tag) -> Self {
        Document { name: name.into(), text: text.into(), tag, significance: 1.0 }
    }

    /// Words of a significant other; `name` is the speaker.
    pub fn other(name: impl Into<String>, text: impl Into<String>, significance: f64) -> Self {
        Document { significance, ..Document::new(name, text, Tag::Other) }
    }

    /// The speaker's name for a significant other: the file name without its
    /// extension or significance ("Mom.txt" and "Mom@3.txt" → "Mom").
    pub fn speaker(&self) -> &str {
        let stem = self.name.rsplit_once('.').map_or(self.name.as_str(), |(stem, _)| stem);
        stem.split_once('@').map_or(stem, |(name, _)| name).trim()
    }

    /// A document read from a file. For significant others, a file named
    /// `Name@N.txt` gives the speaker significance `N` (default 1).
    pub fn from_file(name: impl Into<String>, text: impl Into<String>, tag: Tag) -> Self {
        let name = name.into();
        let mut d = Document::new(name.clone(), text, tag);
        if tag == Tag::Other {
            let stem = name.rsplit_once('.').map_or(name.as_str(), |(stem, _)| stem);
            if let Some(w) = stem.split_once('@').and_then(|(_, w)| w.trim().parse::<f64>().ok()) {
                d.significance = if w.is_finite() && w > 0.0 { w } else { 1.0 };
            }
        }
        d
    }

    /// Is this the author's own writing?
    pub fn is_author(&self) -> bool {
        self.tag == Tag::Author
    }

    /// Does this document teach word order and sentence skeletons? Training
    /// text and the chat do; significant others only move the self point.
    pub fn teaches_style(&self) -> bool {
        self.tag != Tag::Other
    }
}

/// Why a document could not be read.
#[derive(Debug, Error)]
pub enum ReadError {
    /// File system error.
    #[error("cannot read {path}: {source}")]
    Io {
        /// The file.
        path: PathBuf,
        /// The cause.
        source: std::io::Error,
    },
    /// The `.docx` archive is broken.
    #[error("cannot open Word document {0}: {1}")]
    Docx(PathBuf, String),
    /// Not a `.txt`, `.md` or `.docx` file.
    #[error("unsupported file type: {0} (use .txt, .md or .docx)")]
    Unsupported(PathBuf),
}

/// File extensions that can be read.
pub const EXTENSIONS: [&str; 3] = ["txt", "md", "docx"];

fn extension(path: &Path) -> String {
    path.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase()
}

/// Read one file as text. `.txt` and `.md` are UTF-8 (a BOM is stripped,
/// invalid bytes are replaced); `.docx` yields the `w:t` text, one line per
/// paragraph.
pub fn read_document(path: &Path) -> Result<String, ReadError> {
    let io = |source| ReadError::Io { path: path.to_path_buf(), source };
    match extension(path).as_str() {
        "txt" | "md" => {
            let bytes = fs::read(path).map_err(io)?;
            let bytes = bytes.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(&bytes);
            Ok(String::from_utf8_lossy(bytes).into_owned())
        }
        "docx" => {
            let file = fs::File::open(path).map_err(io)?;
            docx_text(file).map_err(|e| ReadError::Docx(path.to_path_buf(), e))
        }
        _ => Err(ReadError::Unsupported(path.to_path_buf())),
    }
}

/// All readable files below `dir` (recursively), sorted by path.
pub fn readable_files(dir: &Path) -> Result<Vec<PathBuf>, ReadError> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let entries = fs::read_dir(&d).map_err(|source| ReadError::Io { path: d.clone(), source })?;
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                stack.push(p);
            } else if EXTENSIONS.contains(&extension(&p).as_str()) {
                out.push(p);
            }
        }
    }
    out.sort();
    Ok(out)
}

/// Read every readable file below `dir` as documents with the given tag.
pub fn read_folder(dir: &Path, tag: Tag) -> Result<Vec<Document>, ReadError> {
    readable_files(dir)?
        .into_iter()
        .map(|p| {
            let text = read_document(&p)?;
            let name = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            Ok(Document::from_file(name, text, tag))
        })
        .collect()
}

/// Extract the text of `word/document.xml` from a `.docx` archive.
pub fn docx_text<R: Read + std::io::Seek>(reader: R) -> Result<String, String> {
    let mut archive = zip::ZipArchive::new(reader).map_err(|e| e.to_string())?;
    let mut xml = String::new();
    archive
        .by_name("word/document.xml")
        .map_err(|e| e.to_string())?
        .read_to_string(&mut xml)
        .map_err(|e| e.to_string())?;
    docx_xml_text(&xml)
}

/// The text of `w:t` nodes, with one line per `w:p` paragraph.
pub fn docx_xml_text(xml: &str) -> Result<String, String> {
    let mut reader = Reader::from_str(xml);
    let mut out = String::new();
    let mut in_text = false;
    loop {
        match reader.read_event().map_err(|e| e.to_string())? {
            Event::Start(e) if e.name().as_ref() == "w:t" => in_text = true,
            Event::End(e) => match e.name().as_ref() {
                "w:t" => in_text = false,
                "w:p" => out.push('\n'),
                _ => {}
            },
            Event::Empty(e) => match e.name().as_ref() {
                "w:tab" => out.push('\t'),
                "w:br" => out.push('\n'),
                "w:p" => out.push('\n'),
                _ => {}
            },
            Event::Text(t) if in_text => out.push_str(&t.xml10_content()),
            Event::GeneralRef(r) if in_text => {
                if let Ok(Some(c)) = r.resolve_char_ref() {
                    out.push(c);
                } else {
                    out.push_str(match r.xml10_content().as_ref() {
                        "amp" => "&",
                        "lt" => "<",
                        "gt" => ">",
                        "quot" => "\"",
                        "apos" => "'",
                        _ => "",
                    });
                }
            }
            Event::Eof => break,
            _ => {}
        }
    }
    Ok(out)
}

/// Deterministic generated prose of about `bytes` bytes, for benchmarks:
/// pseudo-words with a skewed (Zipf-like) frequency, mixed with stopwords,
/// in sentences of 8–20 words.
pub fn synthetic_text(bytes: usize) -> String {
    const SYLLABLES: [&str; 16] =
        ["ka", "lo", "mi", "ne", "ru", "sa", "ti", "vo", "el", "an", "or", "is", "da", "pe", "gu", "ho"];
    const SMALL: [&str; 6] = ["the", "of", "and", "in", "is", "a"];
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next = move || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (state >> 33) as f64 / (1u64 << 31) as f64
    };
    let word = |k: usize| {
        let (a, b, c) = (k % 16, (k / 16) % 16, k / 256);
        let mut w = format!("{}{}", SYLLABLES[a], SYLLABLES[b]);
        if c > 0 {
            w.push_str(SYLLABLES[c % 16]);
        }
        w
    };
    let mut out = String::with_capacity(bytes + 64);
    while out.len() < bytes {
        let len = 8 + (next() * 13.0) as usize;
        for i in 0..len {
            let w = if next() < 0.3 {
                SMALL[(next() * 6.0) as usize].to_string()
            } else {
                word((4000.0 * next().powi(3)) as usize)
            };
            if i == 0 {
                let mut c = w.chars();
                out.extend(c.next().map(|f| f.to_ascii_uppercase()));
                out.extend(c);
            } else {
                out.push(' ');
                out.push_str(&w);
            }
        }
        out.push_str(". ");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn significant_other_file_names() {
        let d = Document::from_file("Mom@3.txt", "You are brave.", Tag::Other);
        assert_eq!((d.speaker(), d.significance), ("Mom", 3.0));
        let d = Document::from_file("Coach.md", "You are lazy.", Tag::Other);
        assert_eq!((d.speaker(), d.significance), ("Coach", 1.0));
    }

    #[test]
    fn docx_paragraphs_and_entities() {
        let xml = r#"<w:document><w:body><w:p><w:r><w:t>Stars &amp; light</w:t></w:r></w:p><w:p><w:r><w:t xml:space="preserve">Second </w:t><w:t>line</w:t></w:r></w:p></w:body></w:document>"#;
        assert_eq!(docx_xml_text(xml).unwrap(), "Stars & light\nSecond line\n");
    }

    #[test]
    fn docx_roundtrip_through_zip() {
        use std::io::{Cursor, Write};
        let mut buf = Cursor::new(Vec::new());
        {
            let mut z = zip::ZipWriter::new(&mut buf);
            z.start_file("word/document.xml", zip::write::SimpleFileOptions::default()).unwrap();
            z.write_all(b"<w:p><w:t>Hello</w:t></w:p>").unwrap();
            z.finish().unwrap();
        }
        buf.set_position(0);
        assert_eq!(docx_text(buf).unwrap(), "Hello\n");
    }
}
