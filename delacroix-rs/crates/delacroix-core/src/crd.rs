//! ThoughtView `.crd` coordinate files (CATPAC manual, chs. 7–8).
//!
//! 1. Header: a Fortran format such as `(6F12.4)`, then three integers (number
//!    of concepts, number of REAL dimensions, TOTAL dimensions), then an
//!    optional title of up to 40 characters. The integers may be packed
//!    (`018012018`) or spaced.
//! 2. Coordinates, concept by concept, in fixed-width fields of the header's
//!    width, wrapping across lines. Columns after the real ones are imaginary.
//! 3. Optional labels, one per line.
//! 4. Optional standard errors, one per concept, in `(11F7.3)` format.

use crate::engine::Engine;
use regex::Regex;
use std::sync::OnceLock;
use thiserror::Error;

/// Longest title and label.
pub const MAX_TEXT: usize = 40;
/// Largest count the three-digit header fields can hold.
pub const MAX_COUNT: usize = 999;
const ERR_WIDTH: usize = 7;
const ERR_PER_LINE: usize = 11;

/// Why a `.crd` file could not be read or written.
#[derive(Debug, Error, PartialEq)]
pub enum CrdError {
    /// The first line is not a valid header.
    #[error("bad header line: {0}")]
    Header(String),
    /// Too few coordinate values.
    #[error("expected {expected} coordinates, found {found}")]
    Truncated {
        /// Values needed.
        expected: usize,
        /// Values found.
        found: usize,
    },
    /// A field is not a number.
    #[error("not a number: {0:?}")]
    Number(String),
    /// A value does not fit in the field width.
    #[error("value {0} does not fit in the format")]
    TooWide(f64),
    /// Counts are inconsistent or exceed 999.
    #[error("{0}")]
    Shape(String),
}

/// A Fortran `(rFw.d)` edit descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FortranFormat {
    /// Fields per record.
    pub repeat: usize,
    /// Field width in characters.
    pub width: usize,
    /// Digits after the decimal point.
    pub decimals: usize,
}

impl std::fmt::Display for FortranFormat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "({}F{}.{})", self.repeat, self.width, self.decimals)
    }
}

/// The contents of one `.crd` (or `.ROT`) file.
#[derive(Clone, Debug, PartialEq)]
pub struct CrdFile {
    /// Coordinate field format.
    pub format: FortranFormat,
    /// Number of concepts.
    pub concepts: usize,
    /// Number of real dimensions.
    pub real_dims: usize,
    /// Number of dimensions in total (real + imaginary).
    pub total_dims: usize,
    /// Title (up to 40 characters).
    pub title: String,
    /// `concepts × total_dims` values, concept by concept.
    pub coords: Vec<f64>,
    /// One label per concept (`C1…Cn` when the file has none).
    pub labels: Vec<String>,
    /// Did the file contain labels?
    pub has_labels: bool,
    /// Standard errors (point radii), if present.
    pub errors: Option<Vec<f64>>,
}

fn header_regexes() -> &'static (Regex, Regex) {
    static R: OnceLock<(Regex, Regex)> = OnceLock::new();
    R.get_or_init(|| {
        (
            Regex::new(r"^\s*\(\s*(\d*)\s*[FfEeDdGg]\s*(\d+)\s*\.\s*(\d+)\s*\)").expect("regex"),
            Regex::new(r"\)\s*(\d{1,3})\s*(\d{1,3})\s*(\d{1,3})(.*)").expect("regex"),
        )
    })
}

/// Parse one fixed-width Fortran field (implied decimals when there is no point).
fn number(field: &str, decimals: usize) -> Result<f64, CrdError> {
    let t = field.trim();
    if t.is_empty() {
        return Ok(0.0);
    }
    let s = t.replace(['D', 'd'], "E");
    let bad = || CrdError::Number(t.to_string());
    if s.contains('.') || s.contains(['E', 'e']) {
        s.parse().map_err(|_| bad())
    } else {
        Ok(s.parse::<i64>().map_err(|_| bad())? as f64 / 10f64.powi(decimals as i32))
    }
}

/// Split a line into fixed-width fields (the last one may be short).
fn fields(line: &str, width: usize) -> Vec<String> {
    let chars: Vec<char> = line.trim_end().chars().collect();
    chars.chunks(width.max(1)).map(|c| c.iter().collect()).collect()
}

fn truncate(s: &str) -> String {
    s.trim().chars().take(MAX_TEXT).collect()
}

/// Do the remaining lines hold exactly `n` standard errors?
fn errors_in(lines: &[&str], n: usize) -> Option<Vec<f64>> {
    let mut out = Vec::new();
    for line in lines {
        for f in fields(line, ERR_WIDTH) {
            if !f.contains('.') {
                return None;
            }
            out.push(number(&f, 3).ok()?);
        }
    }
    (out.len() == n).then_some(out)
}

/// Parse a `.crd` file.
pub fn parse(text: &str) -> Result<CrdFile, CrdError> {
    let mut lines = text.lines();
    let header = lines.next().unwrap_or("").trim_end_matches('\r');
    let (fmt_re, count_re) = header_regexes();
    let bad = || CrdError::Header(header.to_string());
    let f = fmt_re.captures(header).ok_or_else(bad)?;
    let num = |s: &str| s.parse::<usize>().map_err(|_| bad());
    let format = FortranFormat {
        repeat: if f[1].is_empty() { 1 } else { num(&f[1])? },
        width: num(&f[2])?,
        decimals: num(&f[3])?,
    };
    let c = count_re.captures(header).ok_or_else(bad)?;
    let (concepts, real_dims, total_dims) = (num(&c[1])?, num(&c[2])?, num(&c[3])?);
    if real_dims > total_dims || format.width == 0 {
        return Err(CrdError::Shape(format!("real dimensions {real_dims} exceed total {total_dims}")));
    }
    let title = truncate(&c[4]);
    let expected = concepts * total_dims;
    let mut coords = Vec::with_capacity(expected);
    let mut rest: Vec<&str> = Vec::new();
    for line in lines.by_ref() {
        let line = line.trim_end_matches('\r');
        if coords.len() >= expected {
            rest.push(line);
            break;
        }
        for field in fields(line, format.width) {
            if coords.len() < expected {
                coords.push(number(&field, format.decimals)?);
            }
        }
    }
    if coords.len() < expected {
        return Err(CrdError::Truncated { expected, found: coords.len() });
    }
    rest.extend(lines.map(|l| l.trim_end_matches('\r')));
    let rest: Vec<&str> = rest.into_iter().filter(|l| !l.trim().is_empty()).collect();
    let defaults = || (1..=concepts).map(|k| format!("C{k}")).collect::<Vec<_>>();
    let (labels, has_labels, errors) = if rest.is_empty() {
        (defaults(), false, None)
    } else if let Some(e) = errors_in(&rest, concepts) {
        (defaults(), false, Some(e))
    } else {
        let take = rest.len().min(concepts);
        let mut labels: Vec<String> = rest[..take].iter().map(|l| truncate(l)).collect();
        labels.extend(defaults().into_iter().skip(take));
        (labels, true, errors_in(&rest[take..], concepts))
    };
    Ok(CrdFile { format, concepts, real_dims, total_dims, title, coords, labels, has_labels, errors })
}

fn field(v: f64, width: usize, decimals: usize) -> Result<String, CrdError> {
    let s = format!("{v:>width$.decimals$}");
    if s.len() > width {
        Err(CrdError::TooWide(v))
    } else {
        Ok(s)
    }
}

/// Write a `.crd` file. Every concept starts a new line.
pub fn write(file: &CrdFile) -> Result<String, CrdError> {
    let (n, r, t) = (file.concepts, file.real_dims, file.total_dims);
    if n > MAX_COUNT || t > MAX_COUNT || r > t || file.coords.len() != n * t || file.labels.len() != n {
        return Err(CrdError::Shape("counts must be at most 999 and match the data".into()));
    }
    let fm = file.format;
    let mut out = format!("{fm}{n:03}{r:03}{t:03}{}\n", truncate(&file.title));
    for i in 0..n {
        let row = &file.coords[i * t..(i + 1) * t];
        for chunk in row.chunks(fm.repeat.max(1)) {
            for &v in chunk {
                out.push_str(&field(v, fm.width, fm.decimals)?);
            }
            out.push('\n');
        }
    }
    if file.has_labels {
        for l in &file.labels {
            out.push_str(&truncate(l));
            out.push('\n');
        }
    }
    if let Some(errors) = &file.errors {
        for chunk in errors.chunks(ERR_PER_LINE) {
            for &e in chunk {
                out.push_str(&field(e, ERR_WIDTH, 3)?);
            }
            out.push('\n');
        }
    }
    Ok(out)
}

impl CrdFile {
    /// Coordinates of concept `i` (real axes, then imaginary).
    pub fn point(&self, i: usize) -> &[f64] {
        &self.coords[i * self.total_dims..(i + 1) * self.total_dims]
    }

    /// Is dimension `k` (0-based) imaginary?
    pub fn is_imaginary(&self, k: usize) -> bool {
        k >= self.real_dims
    }

    /// The live engine space: current positions on every axis, real then
    /// imaginary, with labels. The header's three-digit fields hold at most
    /// 999 concepts and 999 axes; a larger space is an error rather than
    /// silently losing concepts or axes.
    pub fn from_engine(engine: &Engine, title: &str) -> Result<CrdFile, CrdError> {
        let pts = engine.signed_points();
        let (n, real, total) = (pts.n(), pts.real_dims, pts.dims());
        if n > MAX_COUNT || total > MAX_COUNT {
            return Err(CrdError::Shape(format!(
                "{n} concepts and {total} axes: a .crd header holds at most {MAX_COUNT} of each"
            )));
        }
        let coords: Vec<f64> = (0..n).flat_map(|i| pts.row(i).to_vec()).collect();
        let biggest = coords.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let width = (format!("{biggest:.4}").len() + 3).max(10);
        Ok(CrdFile {
            format: FortranFormat { repeat: (80 / width).max(1), width, decimals: 4 },
            concepts: n,
            real_dims: real,
            total_dims: total,
            title: truncate(title),
            coords,
            labels: engine.vocab().words()[..n].iter().map(|w| truncate(w)).collect(),
            has_labels: true,
            errors: None,
        })
    }
}

/// Read a `.crd` or `.ROT` file from disk.
pub fn read(path: &std::path::Path) -> Result<CrdFile, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    parse(&String::from_utf8_lossy(&bytes)).map_err(|e| format!("{}: {e}", path.display()))
}

/// Write a `.crd` file to disk.
pub fn save(file: &CrdFile, path: &std::path::Path) -> Result<(), String> {
    let text = write(file).map_err(|e| e.to_string())?;
    std::fs::write(path, text).map_err(|e| format!("{}: {e}", path.display()))
}
