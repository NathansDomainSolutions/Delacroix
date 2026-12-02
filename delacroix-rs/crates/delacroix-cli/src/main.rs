#![forbid(unsafe_code)]
//! `delacroix-cli`: the headless side of Delacroix.
//!
//! ```text
//! delacroix-cli train [--config cfg.json]
//!                   [--author PATH]... [--other PATH]... [PATH]... --out state.delacroix
//! delacroix-cli ask STATE "query" [--save]
//! delacroix-cli scale TABLE.csv      (known-answer check of a distance table)
//! delacroix-cli measure [--cases] [--words a,b] PATH...   (the measurement test bench)
//! delacroix-cli export-crd STATE OUT.crd
//! delacroix-cli bench [--mb 1] [--neurons 2000]
//! delacroix-cli benchmark STATE TEST.txt [--out report.json] [--tokens tokens.json] [--prompt 2]
//! delacroix-cli config
//! ```

use delacroix_core::crd::{self, CrdFile};
use delacroix_core::docs::{read_document, read_folder, synthetic_text};
use delacroix_core::{store, Config, Document, Engine, Tag};
use anyhow::{bail, Context, Result};
use std::path::{Path, PathBuf};
use std::time::Instant;

const USAGE: &str = "usage:
  delacroix-cli train [--config cfg.json]
                    [--author PATH]... [--other PATH]... [PATH]... --out STATE
      PATH is a .txt/.md/.docx file or a folder; --author marks your own writing;
      --other marks what a significant other says to you (one file per person,
      named after them; Mom@3.txt makes Mom three times as significant)
  delacroix-cli ask STATE \"query\" [--save]
      answers in its own words; --save keeps what the input did to the mind
      (messages settled, the thought swinging)
  delacroix-cli scale TABLE.csv
      known-answer check: scale a distance table (first row and column are the
      names), keep every axis, and test that the coordinates rebuild the table
      (examples in delacroix-rs/examples/known)
  delacroix-cli measure [--neurons N]
                      [--cases] [--words a,b,c] [--block 25] PATH...
      the measurement test bench: warp, real/imaginary axes, round trip on
      every axis, split-half reliability (alternate blocks of sentences) and
      nearest neighbours; --cases splits files at lines holding only -1
  delacroix-cli export-crd STATE OUT.crd
  delacroix-cli bench [--mb 1] [--neurons 2000]
  delacroix-cli benchmark STATE TEST.txt [--out report.json] [--tokens tokens.json]
                        [--prompt 2] [--show 400]
      accuracy on held-out text, rankings only (no normalisation): next token,
      next content word, and rebuilding each sentence from its first words;
      --tokens writes the same token streams for a comparison model
  delacroix-cli config            print the default configuration as JSON";

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    // The geometry runs on an NVIDIA GPU when there is one; DELACROIX_CPU=1 forces the CPU.
    #[cfg(feature = "cuda")]
    if let Err(why) = delacroix_gpu::install() {
        if matches!(args.first().map(String::as_str), Some("train" | "bench")) {
            eprintln!("(using the CPU: {why})");
        }
    }
    if let Err(e) = run(&args) {
        eprintln!("error: {e:#}");
        std::process::exit(1);
    }
}

fn run(args: &[String]) -> Result<()> {
    match args.first().map(String::as_str) {
        Some("train") => train(&args[1..]),
        Some("ask") => ask(&args[1..]),
        Some("export-crd") => export(&args[1..]),
        Some("scale") => scale(&args[1..]),
        Some("measure") => measure(&args[1..]),
        Some("bench") => bench(&args[1..]),
        Some("benchmark") => benchmark(&args[1..]),
        Some("config") => {
            let mut defaults = serde_json::to_value(Config::default())?;
            if let Some(fields) = defaults.as_object_mut() {
                fields.remove("fink");
            }
            println!("{}", serde_json::to_string_pretty(&defaults)?);
            Ok(())
        }
        Some(cmd) if !matches!(cmd, "help" | "--help" | "-h") => bail!("unknown command {cmd}"),
        _ => {
            println!("{USAGE}");
            Ok(())
        }
    }
}

/// Read a file or every readable file in a folder.
fn documents(path: &Path, tag: Tag) -> Result<Vec<Document>> {
    if path.is_dir() {
        return Ok(read_folder(path, tag)?);
    }
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    Ok(vec![Document::from_file(name, read_document(path)?, tag)])
}

fn value<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a str> {
    *i += 1;
    args.get(*i).map(String::as_str).with_context(|| format!("{flag} needs a value"))
}

/// Documents from a file whose cases are separated by lines holding only
/// `-1` (Pony's case delimiter); each case is one document.
fn cases(path: &Path) -> Result<Vec<Document>> {
    let text = read_document(path)?;
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let mut out = Vec::new();
    let mut current = String::new();
    for line in text.lines() {
        if line.trim() == "-1" {
            if !current.trim().is_empty() {
                out.push(Document::new(format!("{name}#{}", out.len()), std::mem::take(&mut current), Tag::Text));
            }
            current.clear();
        } else {
            current.push_str(line);
            current.push('\n');
        }
    }
    if !current.trim().is_empty() {
        out.push(Document::new(format!("{name}#{}", out.len()), current, Tag::Text));
    }
    Ok(out)
}

/// The measurement test bench: warp, axes, round trip, split-half
/// reliability and nearest neighbours, per input.
fn measure(args: &[String]) -> Result<()> {
    let mut config = Config::default();
    let (mut inputs, mut words, mut block, mut split_cases) = (Vec::new(), Vec::new(), 25usize, false);
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--config" => {
                let text = std::fs::read_to_string(value(args, &mut i, "--config")?)?;
                config = serde_json::from_str(&text).context("reading the config JSON")?;
            }
            "--neurons" => config.max_neurons = value(args, &mut i, "--neurons")?.parse()?,
            "--boundary" => config.sentence_boundary_weight = value(args, &mut i, "--boundary")?.parse()?,
            "--block" => block = value(args, &mut i, "--block")?.parse()?,
            "--words" => words = value(args, &mut i, "--words")?.split(',').map(|w| w.trim().to_string()).collect(),
            "--cases" => split_cases = true,
            opt if opt.starts_with("--") => bail!("unknown measurement option {opt}"),
            p => inputs.push(PathBuf::from(p)),
        }
        i += 1;
    }
    config.check_application_method().map_err(anyhow::Error::msg)?;
    if inputs.is_empty() {
        bail!("usage: delacroix-cli measure [--cases] [--words a,b] [--block N] PATH...");
    }
    println!(
        "rule: {} · window: {} · {} neurons",
        config.distance.name(),
        config.window_shape.name(),
        config.max_neurons
    );
    for path in &inputs {
        let docs = if split_cases { cases(path)? } else { documents(path, Tag::Text)? };
        let start = Instant::now();
        let engine = Engine::train(docs.clone(), config.clone(), None, &|_, _| {})?;
        let s = delacroix_core::bench::summary(&engine);
        let rel = delacroix_core::bench::split_half(&docs, &config, block)?;
        let rt = &s.roundtrip;
        println!("\n{} ({} documents, {:.1?})", path.display(), docs.len(), start.elapsed());
        println!(
            "  {} concepts · warp {:.4} · {} real, {} imaginary, {} zero axes · imaginary share {:.3}",
            s.concepts, s.warp, s.real, s.imag, s.zero, s.imag_share
        );
        println!(
            "  round trip (every axis): d² within {:.1e} of the largest; distances max {:.2e}, rms {:.2e} over {} pairs; real axes only: max {:.3}",
            rt.relative(), rt.max_error, rt.rms_error, rt.pairs, rt.max_error_real_only
        );
        if rel.pairs < 3 {
            println!(
                "  split-half reliability: undefined ({} shared concepts, {} pairs: the text fits in too few blocks of {} sentences; try a smaller --block)",
                rel.shared,
                rel.pairs,
                block.max(1)
            );
        } else {
            println!(
                "  split-half reliability r = {:.3} ({} shared concepts, {} pairs, blocks of {} sentences)",
                rel.r,
                rel.shared,
                rel.pairs,
                block.max(1)
            );
        }
        let probe: Vec<String> =
            if words.is_empty() { engine.vocab().words().iter().take(3).cloned().collect() } else { words.clone() };
        for w in &probe {
            match delacroix_core::bench::neighbours(&engine, w, 6) {
                Some(n) => {
                    let list: Vec<String> = n.iter().map(|(x, d)| format!("{x} {d:.2}")).collect();
                    println!("  nearest {w}: {}", list.join(", "));
                }
                None => println!("  nearest {w}: (not a concept)"),
            }
        }
    }
    Ok(())
}

fn train(args: &[String]) -> Result<()> {
    let (mut docs, mut out, mut config) = (Vec::new(), None, Config::default());
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => out = Some(PathBuf::from(value(args, &mut i, "--out")?)),
            "--author" => docs.extend(documents(Path::new(value(args, &mut i, "--author")?), Tag::Author)?),
            "--other" => docs.extend(documents(Path::new(value(args, &mut i, "--other")?), Tag::Other)?),
            "--config" => {
                let text = std::fs::read_to_string(value(args, &mut i, "--config")?)?;
                config = serde_json::from_str(&text).context("reading the config JSON")?;
            }
            opt if opt.starts_with("--") => bail!("unknown training option {opt}"),
            p => docs.extend(documents(Path::new(p), Tag::Text)?),
        }
        i += 1;
    }
    config.fink.enabled = false;
    config.check_application_method().map_err(anyhow::Error::msg)?;
    let out = out.context("--out STATE is required")?;
    if docs.is_empty() {
        bail!("no documents given");
    }
    let start = Instant::now();
    let engine = Engine::train(docs, config, None, &|f, what| {
        eprintln!("[{:3.0}%] {:>8.2?}  {what}", f * 100.0, start.elapsed())
    })?;
    store::save(&engine, &out)?;
    let m = engine.model();
    println!(
        "Trained {} concepts, {} sentences, warp {:.4}, in {:.2?}. Saved {}.",
        m.vocab.len(),
        m.sentences.len(),
        engine.warp(),
        start.elapsed(),
        out.display()
    );
    let rt = &m.roundtrip;
    println!(
        "Round trip (every axis): squared distances to within {:.1e} of the largest, distances to within \
         {:.2e} (rms {:.2e}, {} pairs){}; without the imaginary axes the error would be {:.2}.",
        rt.relative(),
        rt.max_error,
        rt.rms_error,
        rt.pairs,
        if rt.passes() { " — PASS" } else { " — FAIL" },
        rt.max_error_real_only
    );
    eprintln!("(geometry: {})", delacroix_core::accel::report());
    for inf in &engine.state().influences {
        println!(
            "{} (significance {}) says you are {}: SELF moved from {:.2} to {:.2} away from that.",
            inf.name,
            inf.significance,
            inf.labels.join(", "),
            inf.before,
            inf.after
        );
    }
    Ok(())
}

fn benchmark(args: &[String]) -> Result<()> {
    use delacroix_core::benchmark::{run, tokens, Settings};
    let (state, test) = match args {
        [s, t, ..] => (PathBuf::from(s), PathBuf::from(t)),
        _ => bail!("usage: delacroix-cli benchmark STATE TEST.txt [--out report.json] [--tokens tokens.json]"),
    };
    let (mut out, mut token_out, mut settings) = (PathBuf::from("report.json"), None, Settings::default());
    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => out = PathBuf::from(value(args, &mut i, "--out")?),
            "--tokens" => token_out = Some(PathBuf::from(value(args, &mut i, "--tokens")?)),
            "--prompt" => settings.prompt = value(args, &mut i, "--prompt")?.parse()?,
            "--show" => settings.show = value(args, &mut i, "--show")?.parse()?,
            a => bail!("unexpected argument {a}"),
        }
        i += 1;
    }
    let engine = store::load(&state)?;
    let text = read_document(&test)?;
    if let Some(path) = token_out {
        std::fs::write(&path, serde_json::to_string(&tokens(&engine, &text, settings.prompt))?)?;
        eprintln!("(token streams written to {})", path.display());
    }
    let start = Instant::now();
    let report = run(&engine, &text, &settings);
    eprintln!("(benchmarked {} tokens in {:.2?})", report.tokens_scored, start.elapsed());
    for r in &report.results {
        let a = r.next_token.as_ref().map_or("       -".into(), |a| format!("{:>8.3}", a.top1));
        let b = &r.next_content_word;
        println!(
            "{:<16} next-token top1 {a}   content top1 {:.3} top5 {:.3} mrr {:.3}   rebuilt {:.3} exact {:.3}",
            r.name, b.top1, b.top5, b.mrr, r.reconstruction.token_accuracy, r.reconstruction.exact
        );
    }
    println!("memory used by the scorers: {} bytes", report.memory.total_bytes);
    std::fs::write(&out, serde_json::to_string(&report)?)?;
    eprintln!("(report written to {})", out.display());
    Ok(())
}

fn ask(args: &[String]) -> Result<()> {
    let (state, query) = match args {
        [s, q, ..] => (PathBuf::from(s), q.clone()),
        _ => bail!("usage: delacroix-cli ask STATE \"query\" [--save]"),
    };
    let mut save = false;
    for a in &args[2..] {
        match a.as_str() {
            "--save" => save = true,
            a => bail!("unexpected argument {a}"),
        }
    }
    let engine = store::load(&state)?;
    let mut config = engine.config().clone();
    config.fink.enabled = false;
    let engine = engine.with_config(config);
    engine.config().check_application_method().map_err(anyhow::Error::msg)?;
    let start = Instant::now();
    let (reply, digest) = engine.answer(&query);
    let took = start.elapsed();
    println!("{}", reply.text);
    for m in &reply.messages {
        eprintln!("(message: {} — force {:.2})", m.message.text, m.message.force);
    }
    eprintln!("(answered in {took:.2?})");
    if let (true, Some(d)) = (save, digest) {
        let start = Instant::now();
        let moved = engine.digest(&d);
        eprintln!("(digested in {:.2?})", start.elapsed());
        store::save(&moved, &state)?;
        eprintln!("(saved to {})", state.display());
    }
    Ok(())
}

fn scale(args: &[String]) -> Result<()> {
    let [path] = args else { bail!("usage: delacroix-cli scale TABLE.csv") };
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {path}"))?;
    let table = delacroix_core::known::parse_csv(&text)?;
    let check = delacroix_core::known::check(table)?;
    print!("{}", check.report());
    Ok(())
}

fn export(args: &[String]) -> Result<()> {
    let [state, out] = args else { bail!("usage: delacroix-cli export-crd STATE OUT.crd") };
    let engine = store::load(Path::new(state))?;
    let file = CrdFile::from_engine(&engine, "Galileo space")?;
    crd::save(&file, Path::new(out)).map_err(anyhow::Error::msg)?;
    println!("Wrote {} concepts × {} dimensions ({} real) to {out}", file.concepts, file.total_dims, file.real_dims);
    Ok(())
}

fn bench(args: &[String]) -> Result<()> {
    let (mut mb, mut neurons) = (1.0f64, 2000usize);
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--mb" => mb = value(args, &mut i, "--mb")?.parse()?,
            "--neurons" => neurons = value(args, &mut i, "--neurons")?.parse()?,
            a => bail!("unexpected argument {a}"),
        }
        i += 1;
    }
    let text = synthetic_text((mb * 1_000_000.0) as usize);
    let config = Config { max_neurons: neurons, ..Config::default() };
    let start = Instant::now();
    let engine = Engine::train(vec![Document::new("bench", text, Tag::Text)], config, None, &|_, _| {})?;
    println!(
        "train: {:.2?} ({} concepts, {} sentences)",
        start.elapsed(),
        engine.vocab().len(),
        engine.model().sentences.len()
    );
    if engine.vocab().len() < 11 {
        bail!("benchmark requires at least 11 learned concepts");
    }
    let query = format!("{} {}", engine.vocab().word(3), engine.vocab().word(10));
    let reps = 50;
    let start = Instant::now();
    for _ in 0..reps {
        std::hint::black_box(engine.answer(&query));
    }
    println!("reply: {:.2?} per query", start.elapsed() / reps);
    let start = Instant::now();
    std::hint::black_box(engine.strategies(1, 2));
    println!("AMG (pool 12, up to 4 concepts): {:.2?}", start.elapsed());
    println!("geometry: {}", delacroix_core::accel::report());
    Ok(())
}
