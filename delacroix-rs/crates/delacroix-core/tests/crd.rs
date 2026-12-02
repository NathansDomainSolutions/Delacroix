//! §9 `.crd` files: every fixture parses as expected and round-trips exactly.

use delacroix_core::crd::{parse, write, CrdFile};
use std::path::{Path, PathBuf};

fn fixture(name: &str) -> CrdFile {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures").join(name);
    parse(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn round_trip(f: &CrdFile) {
    let again = parse(&write(f).unwrap()).unwrap();
    assert_eq!(&again, f);
}

#[test]
fn packed_header_with_labels_and_an_imaginary_column() {
    let f = fixture("packed.crd");
    assert_eq!((f.format.repeat, f.format.width, f.format.decimals), (8, 10, 4));
    assert_eq!((f.concepts, f.real_dims, f.total_dims), (3, 2, 3));
    assert_eq!(f.title, "Packed header");
    assert_eq!(f.labels, vec!["STARS", "LIGHT", "WATER"]);
    assert!(f.has_labels && f.errors.is_none());
    assert_eq!(f.point(2), &[0.0, -3.125, 1.0]);
    assert!(f.is_imaginary(2) && !f.is_imaginary(1));
    round_trip(&f);
}

#[test]
fn spaced_header_missing_labels_with_errors() {
    let f = fixture("spaced.crd");
    assert_eq!((f.concepts, f.real_dims, f.total_dims), (4, 3, 3));
    assert_eq!(f.title, "Spaced header");
    assert!(!f.has_labels);
    assert_eq!(f.labels, vec!["C1", "C2", "C3", "C4"]);
    assert_eq!(f.errors, Some(vec![0.1, 0.2, 0.3, 0.4]));
    assert_eq!(f.point(3), &[-1.0, -2.0, -3.0]);
    round_trip(&f);
}

#[test]
fn wide_lines_hold_more_values_than_the_repeat() {
    let f = fixture("wide.crd");
    assert_eq!(f.format.repeat, 2);
    assert_eq!(f.coords, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    assert_eq!(f.labels, vec!["North", "South"]);
    round_trip(&f);
}

#[test]
fn lowercase_format_wrapped_rows_imaginary_axes_labels_and_errors() {
    let f = fixture("lower.crd");
    assert_eq!((f.concepts, f.real_dims, f.total_dims), (2, 5, 8));
    assert_eq!(f.title, "Lower case title");
    assert_eq!(f.point(0), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    assert_eq!(f.point(1)[7], -8.0);
    assert_eq!(f.labels, vec!["first concept", "second concept"]);
    assert_eq!(f.errors, Some(vec![0.05, 1.25]));
    assert_eq!((5..8).filter(|&k| f.is_imaginary(k)).count(), 3);
    round_trip(&f);
}

#[test]
fn implied_decimals_and_crlf() {
    let f = fixture("implied.crd");
    assert_eq!(f.coords, vec![1.25, -2.5, 0.05]);
    round_trip(&f);
    let f = fixture("crlf.crd");
    assert_eq!(f.coords, vec![1.5, -2.25, 0.125, 3.0]);
    assert_eq!(f.labels, vec!["alpha", "beta"]);
    round_trip(&f);
}

#[test]
fn malformed_files_are_errors() {
    assert!(parse("").is_err());
    assert!(parse("no format 1 2 3").is_err());
    assert!(parse("(6F12.4)  2  2  2\n      1.0000").is_err());
    assert!(parse("(6F12.4)  1  1  1\n         abc").is_err());
}

/// Real ThoughtView files, if a `thoughtview` folder exists nearby (optional).
#[test]
fn real_thoughtview_files_if_present() {
    let mut dirs: Vec<PathBuf> = Vec::new();
    let mut here = Some(Path::new(env!("CARGO_MANIFEST_DIR")).to_path_buf());
    for _ in 0..5 {
        let Some(d) = here else { break };
        for name in ["thoughtview", "ThoughtView"] {
            if d.join(name).is_dir() {
                dirs.push(d.join(name));
            }
        }
        here = d.parent().map(Path::to_path_buf);
    }
    for dir in dirs {
        for entry in std::fs::read_dir(dir).unwrap().flatten() {
            let p = entry.path();
            let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase();
            if ext == "crd" || ext == "rot" {
                let copy = std::fs::read(&p).unwrap();
                let f = parse(&String::from_utf8_lossy(&copy)).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
                if f.concepts <= 999 {
                    round_trip(&f);
                }
            }
        }
    }
}
