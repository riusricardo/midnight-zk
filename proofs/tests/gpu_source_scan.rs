//! The execution rule's static guard: a GPU operation completes on the GPU or
//! fails its proof, so the files that reach the GPU backend (those that name
//! `gpu_accel`) call a CPU implementation of an operation the GPU also
//! computes only where [`CPU_SITES`] lists it, each site marked in the source
//! with `// cpu: <reason>` (on the line or the line above). A new call fails
//! this test until it is marked and listed, which is where a reviewer sees it.
//!
//! It needs no GPU and no feature: it reads `src/` at test time, so a new file
//! that names `gpu_accel` is covered without an edit here.

use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

/// The CPU implementations of what the GPU also computes on this line: the
/// curves crate's transform, the CPU multi-scalar multiplications and the
/// quotient numerator's evaluation.
const CPU_CALLS: &[&str] = &[
    "midnight_curves::fft::best_fft",
    "msm_cpu",
    "msm_cpu_nonzero",
    "msm_best",
    "multi_exp",
    "evaluate_numerator",
];

/// Every call of a [`CPU_CALLS`] function in the scanned files: the file under
/// `src/`, its marker's reason, and how many such sites the file has.
///
/// - `routed`: the routing or a batch's plan named the CPU before any GPU call
///   (CPU mode, Auto below the threshold, a type without a GPU path, the CPU's
///   planned share or the sample it is timed on); never reached after a GPU
///   error;
/// - `definition`: inside the CPU implementation itself;
/// - `no-gpu build`: compiled only without the `gpu` feature.
const CPU_SITES: &[(&str, &str, usize)] = &[
    ("plonk/prover.rs", "routed", 1),
    ("poly/kzg/msm.rs", "definition", 3),
    ("poly/kzg/msm.rs", "routed", 1),
    ("poly/kzg/params.rs", "routed", 1),
    ("utils/fft.rs", "no-gpu build", 2),
    ("utils/fft.rs", "routed", 2),
];

fn src_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("src")
}

fn rust_sources(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            rust_sources(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

/// `line` without its string literals and its `//` comment.
fn code_of(line: &str) -> String {
    let mut code = String::new();
    let mut chars = line.chars().peekable();
    let mut in_literal = false;
    while let Some(c) = chars.next() {
        if in_literal {
            match c {
                '\\' => drop(chars.next()),
                '"' => in_literal = false,
                _ => {}
            }
        } else if c == '"' {
            in_literal = true;
            code.push(' ');
        } else if c == '/' && chars.peek() == Some(&'/') {
            break;
        } else {
            code.push(c);
        }
    }
    code
}

/// Whether `code` calls a [`CPU_CALLS`] function: its name, not part of a
/// longer one, followed by `(` or a turbofish, and not after `fn`.
fn calls_the_cpu(code: &str) -> bool {
    let name_char = |c: char| c.is_alphanumeric() || c == '_';
    CPU_CALLS.iter().any(|&name| {
        code.match_indices(name).any(|(at, _)| {
            let before = &code[..at];
            let after = code[at + name.len()..].trim_start();
            !before.ends_with(name_char)
                && !before.trim_end().ends_with("fn")
                && (after.starts_with('(') || after.starts_with("::<"))
        })
    })
}

/// The marker of a CPU site: the text after `// cpu: ` on `line`.
fn cpu_marker(line: &str) -> Option<&str> {
    line.split_once("// cpu: ").map(|(_, reason)| reason.trim())
}

/// The CPU sites of one file's text (its unit tests cut off): line number,
/// text and marker.
fn cpu_sites(raw: &str) -> Vec<(usize, String, Option<String>)> {
    let lines: Vec<&str> = raw.split("#[cfg(test)]").next().unwrap().lines().collect();
    let mut sites = Vec::new();
    for (n, line) in lines.iter().enumerate() {
        if calls_the_cpu(&code_of(line)) {
            let marker = cpu_marker(line)
                .or_else(|| n.checked_sub(1).and_then(|above| cpu_marker(lines[above])));
            sites.push((n + 1, line.trim().to_string(), marker.map(str::to_string)));
        }
    }
    sites
}

#[test]
fn the_gpu_files_compute_on_the_cpu_only_where_listed() {
    let mut files = Vec::new();
    rust_sources(&src_dir(), &mut files);
    let mut found = BTreeMap::new();
    let mut unmarked = Vec::new();
    let mut scanned = 0;
    for file in &files {
        let raw = fs::read_to_string(file).unwrap();
        if !raw.contains("gpu_accel") {
            continue;
        }
        scanned += 1;
        let name = file.strip_prefix(src_dir()).unwrap().to_string_lossy().replace('\\', "/");
        for (line, text, marker) in cpu_sites(&raw) {
            match marker {
                Some(reason) => *found.entry((name.clone(), reason)).or_insert(0usize) += 1,
                None => unmarked.push(format!("src/{name}:{line}: {text}")),
            }
        }
    }
    assert!(
        scanned > 0,
        "no file names gpu_accel: the scan read nothing"
    );
    assert!(
        unmarked.is_empty(),
        "CPU work without a `// cpu: <reason>` marker (see CPU_SITES):\n{}",
        unmarked.join("\n")
    );
    let expected: BTreeMap<_, _> = CPU_SITES
        .iter()
        .map(|&(file, reason, count)| ((file.to_string(), reason.to_string()), count))
        .collect();
    assert_eq!(found, expected, "the CPU sites differ from CPU_SITES");
}

/// The scan sees what it must and nothing else.
#[test]
fn the_cpu_scan_finds_calls_and_skips_the_rest() {
    let sample = "\
use crate::poly::kzg::msm::{msm_cpu, msm_best};
fn msm_cpu<C>(coeffs: &[u8]) {}
fn routed(data: &mut [u8]) {
    // msm_best(a, b) in a comment
    eprintln!(\"Using BLST multi_exp (size: {} points)\", n);
    try_msm_cpu(data);
    let a = msm_cpu::<C>(data); // cpu: routed
    // cpu: definition
    let b = G1Projective::multi_exp(bases, coeffs);
    crate::utils::fft::best_fft(data, omega, k);
    midnight_curves::fft::best_fft(data, omega, k);
}
#[cfg(test)]
mod tests { fn t() { msm_best(a, b); } }
";
    let sites: Vec<(usize, Option<String>)> =
        cpu_sites(sample).into_iter().map(|(line, _, marker)| (line, marker)).collect();
    assert_eq!(
        sites,
        [
            (7, Some("routed".to_string())),
            (9, Some("definition".to_string())),
            (11, None),
        ]
    );
}
