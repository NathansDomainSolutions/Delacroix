//! §9 Store: full round trip, empty engine, corrupt files rejected.

use delacroix_core::store::{from_bytes, load, save, to_bytes, StoreError, VERSION};
use delacroix_core::{Config, Document, Engine, Tag};

fn trained() -> Engine {
    let docs = vec![
        Document::new("t", "Stars give light. Gardens grow in light. Water reflects the stars.", Tag::Text),
        Document::new("me", "I love the stars. My garden is green. Stars are bright.", Tag::Author),
    ];
    let e = Engine::train(docs, Config::default(), None, &|_, _| {}).unwrap();
    // Include chat state (messages, free concepts, extra mass) in the round trip.
    let (_, moved) = e.respond("stars are very bright. garden remains the same");
    moved.unwrap()
}

fn same(a: &Engine, b: &Engine) {
    assert_eq!(a.model(), b.model());
    assert_eq!(a.state(), b.state());
    assert_eq!(a.respond("stars light").0.text, b.respond("stars light").0.text);
}

#[test]
fn full_round_trip() {
    let e = trained();
    assert!(!e.state().messages.is_empty() && !e.state().extra_mass.is_empty());
    same(&e, &from_bytes(&to_bytes(&e).unwrap()).unwrap());
    let path = std::env::temp_dir().join(format!("galileo-store-test-{}.galileo", std::process::id()));
    save(&e, &path).unwrap();
    same(&e, &load(&path).unwrap());
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn empty_engine_round_trips() {
    let e = Engine::new(Config::default());
    let back = from_bytes(&to_bytes(&e).unwrap()).unwrap();
    assert!(back.is_empty());
    assert_eq!(e.model(), back.model());
}

#[test]
fn wrong_magic_and_version_are_rejected() {
    let mut bytes = to_bytes(&trained()).unwrap();
    bytes[0] = b'X';
    assert!(matches!(from_bytes(&bytes), Err(StoreError::BadMagic)));
    let mut bytes = to_bytes(&trained()).unwrap();
    bytes[8..12].copy_from_slice(&(VERSION + 1).to_le_bytes());
    assert!(matches!(from_bytes(&bytes), Err(StoreError::BadVersion(_))));
    assert!(matches!(from_bytes(b"GALI"), Err(StoreError::BadMagic)));
}

#[test]
fn corrupt_files_are_errors_not_panics() {
    let bytes = to_bytes(&trained()).unwrap();
    for cut in [9, 14, 20, bytes.len() / 2, bytes.len() - 1] {
        assert!(from_bytes(&bytes[..cut]).is_err(), "truncated at {cut}");
    }
    let mut extra = bytes.clone();
    extra.push(0);
    assert!(from_bytes(&extra).is_err(), "trailing bytes");
    // Flip bytes all over the file: every result must be Ok or Err, never a panic.
    for k in (16..bytes.len()).step_by(7) {
        let mut b = bytes.clone();
        b[k] ^= 0xA5;
        let _ = from_bytes(&b);
    }
}

#[test]
fn broken_invariants_are_rejected() {
    let e = trained();
    let mut model = e.model().clone();
    let n = model.w.n();
    let v = model.w.get(0, 1);
    model.w.set(0, 1, v + 0.25);
    assert_eq!(model.w.n(), n);
    let bad = Engine::assemble(model, e.state().clone());
    let err = from_bytes(&to_bytes(&bad).unwrap()).unwrap_err();
    assert!(matches!(err, StoreError::Corrupt(_)), "{err}");
}
