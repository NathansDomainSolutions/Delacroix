//! Known-answer checks: "measure something where you know the answer, and see
//! if your algorithm gives the right answer" (J. Woelfel, 2026).
//!
//! A distance table (CSV) goes straight into Galileo's scaling, with no text
//! and no links in between, so the scaling itself can be checked against
//! answers known in advance: objects in a room (flat, three axes), cities on
//! the globe measured along the surface (curved, so imaginary axes appear),
//! or a set of judgments that no flat space can hold ("people like hot tea and
//! iced tea but not lukewarm tea"). Every check also runs the round trip:
//! the coordinates must rebuild the table.
//!
//! Format: the first row names the columns; every other row starts with its
//! name, followed by the distances. Commas, semicolons or tabs separate cells.
//! The upper triangle may be left empty; an asymmetric table is averaged, and
//! the largest asymmetry is reported.

use crate::space::{RoundTrip, Space, SpaceError};
use std::fmt::Write as _;
use thiserror::Error;

/// A labelled, symmetric distance table.
#[derive(Clone, Debug, PartialEq)]
pub struct Table {
    /// Row and column names.
    pub labels: Vec<String>,
    /// Distances, `n × n`, row-major, zero diagonal.
    pub d: Vec<f64>,
    /// Largest `|d_ij − d_ji|` before averaging.
    pub max_asymmetry: f64,
}

/// Why a table could not be read.
#[derive(Debug, Error, PartialEq)]
pub enum TableError {
    /// Fewer than two objects.
    #[error("the table needs a header row and at least two objects")]
    TooSmall,
    /// A row has the wrong number of cells.
    #[error("row {row} ({label}) has {got} distances, expected {expected}")]
    Ragged {
        /// 1-based row number.
        row: usize,
        /// The row's name.
        label: String,
        /// Cells found.
        got: usize,
        /// Cells expected.
        expected: usize,
    },
    /// A cell is not a nonnegative number.
    #[error("row {row}, column {col}: \"{text}\" is not a nonnegative number")]
    BadNumber {
        /// 1-based row number.
        row: usize,
        /// 1-based column number.
        col: usize,
        /// The cell.
        text: String,
    },
    /// A pair has no distance in either triangle.
    #[error("no distance between {0} and {1}")]
    Missing(String, String),
}

fn cells(line: &str) -> Vec<String> {
    let sep = if line.contains('\t') {
        '\t'
    } else if line.contains(';') {
        ';'
    } else {
        ','
    };
    line.split(sep).map(|c| c.trim().trim_matches('"').to_string()).collect()
}

/// Read a distance table (see the module documentation for the format).
pub fn parse_csv(text: &str) -> Result<Table, TableError> {
    let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty() && !l.trim_start().starts_with('#')).collect();
    let n = lines.len().saturating_sub(1);
    if n < 2 {
        return Err(TableError::TooSmall);
    }
    let mut labels = Vec::with_capacity(n);
    let mut raw: Vec<Option<f64>> = vec![None; n * n];
    for (r, line) in lines[1..].iter().enumerate() {
        let c = cells(line);
        if c.len() < 2 || c.len() > n + 1 {
            let label = c.first().cloned().unwrap_or_default();
            return Err(TableError::Ragged { row: r + 2, label, got: c.len().saturating_sub(1), expected: n });
        }
        labels.push(c[0].clone());
        for (k, cell) in c[1..].iter().enumerate() {
            if cell.is_empty() {
                continue;
            }
            match cell.parse::<f64>() {
                Ok(x) if x.is_finite() && x >= 0.0 => raw[r * n + k] = Some(x),
                _ => return Err(TableError::BadNumber { row: r + 2, col: k + 2, text: cell.clone() }),
            }
        }
    }
    let mut d = vec![0.0; n * n];
    let mut max_asymmetry = 0.0f64;
    for i in 0..n {
        for j in i + 1..n {
            let x = match (raw[i * n + j], raw[j * n + i]) {
                (Some(a), Some(b)) => {
                    max_asymmetry = max_asymmetry.max((a - b).abs());
                    (a + b) / 2.0
                }
                (Some(a), None) | (None, Some(a)) => a,
                (None, None) => return Err(TableError::Missing(labels[i].clone(), labels[j].clone())),
            };
            d[i * n + j] = x;
            d[j * n + i] = x;
        }
    }
    Ok(Table { labels, d, max_asymmetry })
}

/// The result of scaling a known table.
#[derive(Clone, Debug)]
pub struct Check {
    /// The table.
    pub table: Table,
    /// Its Galileo space (every axis kept).
    pub space: Space,
    /// How exactly the coordinates rebuild the table.
    pub roundtrip: RoundTrip,
    /// Triangles that break the triangle inequality, and all triangles.
    pub broken: (usize, usize),
}

/// Scale a table with classical (Young–Householder–Torgerson) scaling,
/// keeping every eigenvector, and run the round trip.
pub fn check(table: Table) -> Result<Check, SpaceError> {
    let n = table.labels.len();
    let space = Space::from_distances(&table.d, n, 1e-9)?;
    let squared: Vec<f64> = table.d.iter().map(|x| x * x).collect();
    let roundtrip = space.round_trip(&squared);
    let scale = table.d.iter().fold(0.0f64, |m, &x| m.max(x));
    let tol = 1e-9 * scale;
    let (mut broken, mut all) = (0, 0);
    if n <= 400 {
        for a in 0..n {
            for b in a + 1..n {
                for c in b + 1..n {
                    all += 1;
                    let (ab, ac, bc) = (table.d[a * n + b], table.d[a * n + c], table.d[b * n + c]);
                    if ab > ac + bc + tol || ac > ab + bc + tol || bc > ab + ac + tol {
                        broken += 1;
                    }
                }
            }
        }
    }
    Ok(Check { table, space, roundtrip, broken: (broken, all) })
}

impl Check {
    /// A plain-text report: the spectrum, warp, round trip and coordinates.
    pub fn report(&self) -> String {
        let s = &self.space;
        let (pos, neg, zero) = s.spectrum_counts();
        let rt = &self.roundtrip;
        let scale = self.table.d.iter().fold(0.0f64, |m, &x| m.max(x)).max(1e-300);
        let mut out = String::new();
        let _ =
            writeln!(out, "{} objects · {pos} real axes · {neg} imaginary axes · {zero} zero", self.table.labels.len());
        let _ = writeln!(out, "Warp factor {:.6} (1 = flat, Euclidean)", s.warp());
        let _ = writeln!(out, "Broken triangles: {} of {}", self.broken.0, self.broken.1);
        if self.table.max_asymmetry > 0.0 {
            let _ = writeln!(
                out,
                "The table was asymmetric (up to {:.4}); each pair was averaged.",
                self.table.max_asymmetry
            );
        }
        let verdict = if rt.passes() { "PASS: the coordinates regenerate the table." } else { "FAIL" };
        let _ = writeln!(
            out,
            "Round trip ({} pairs): largest error {:.3e}, rms {:.3e} — {verdict}",
            rt.pairs, rt.max_error, rt.rms_error
        );
        let _ = writeln!(
            out,
            "Throwing the imaginary axes away instead: largest error {:.4} ({:.2}% of the largest distance).",
            rt.max_error_real_only,
            100.0 * rt.max_error_real_only / scale
        );
        let _ = writeln!(
            out,
            "\nEigenvalues: {}",
            s.eigenvalues.iter().map(|x| format!("{x:.4}")).collect::<Vec<_>>().join("  ")
        );
        let show = s.real.dims.min(3);
        let _ = writeln!(out, "\nCoordinates (first {show} real axes, then imaginary axes as ×i):");
        for (i, l) in self.table.labels.iter().enumerate() {
            let real: Vec<String> = s.real.row(i)[..show].iter().map(|x| format!("{x:>10.3}")).collect();
            let imag: Vec<String> = if s.imag.dims > 0 {
                s.imag.row(i).iter().take(3).map(|x| format!("{x:>9.3}i")).collect()
            } else {
                Vec::new()
            };
            let _ = writeln!(out, "{l:<16}{}{}", real.join(""), imag.join(""));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lower_triangle_and_separators() {
        let t = parse_csv(",a,b,c\na,0\nb;3;0\nc\t4\t5\t0\n").unwrap();
        assert_eq!(t.labels, ["a", "b", "c"]);
        assert_eq!(t.d, vec![0.0, 3.0, 4.0, 3.0, 0.0, 5.0, 4.0, 5.0, 0.0]);
        assert!(matches!(parse_csv(",a,b\na,0,x\nb,1,0"), Err(TableError::BadNumber { .. })));
        assert_eq!(parse_csv(",a\na,0"), Err(TableError::TooSmall));
    }

    #[test]
    fn right_triangle_is_flat_and_exact() {
        let c = check(parse_csv(",a,b,c\na,0,3,4\nb,3,0,5\nc,4,5,0").unwrap()).unwrap();
        assert!(c.space.eigenvalues.iter().all(|&x| x >= -1e-12));
        assert!((c.space.warp() - 1.0).abs() < 1e-12);
        assert!(c.roundtrip.max_error < 1e-9, "{:?}", c.roundtrip);
        assert_eq!(c.broken, (0, 1));
    }
}
