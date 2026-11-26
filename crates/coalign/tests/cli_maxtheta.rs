//! B6: positional Max-θ ties are decided on the exact integer
//! distance, through the CLI.

use std::path::Path;
use std::process::Command;

const BIN: &str = env!("CARGO_BIN_EXE_coalign");

fn run(args: &[&str]) -> String {
    let out = Command::new(BIN).args(args).output().unwrap();
    assert!(
        out.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap().trim().to_string()
}

fn write(dir: &Path, name: &str, text: &str) -> String {
    let p = dir.join(name);
    std::fs::write(&p, text).unwrap();
    p.to_str().unwrap().to_string()
}

/// Train `a ↔ x`, `b ↔ y`, then align one `a` with twelve `x` (and twelve `a` with one `x`)
/// with Dice and Max-θ. Target columns 5 and 6 are equidistant from the midpoint: the lower
/// index, 5, wins (the float distance gave 6). `--ties first` takes column 0.
#[test]
fn positional_max_theta_ties_take_the_lower_index_in_both_directions() {
    let dir = tempfile::tempdir().unwrap();
    let d = dir.path();
    let (ts, tt) = (write(d, "t.s", "a\nb\n"), write(d, "t.t", "x\ny\n"));
    let model = d.join("m.tda").to_str().unwrap().to_string();
    let base = ["--metric", "dice", "--solver", "max-theta"];
    for threads in ["1", "8"] {
        let mut args = vec!["train", ts.as_str(), tt.as_str(), "--save", &model];
        args.extend(base);
        args.extend(["--threads", threads]);
        run(&args);
        let one = write(d, "one.txt", "a\n");
        let twelve_x = write(d, "twelve_x.txt", &format!("{}\n", ["x"; 12].join(" ")));
        let twelve_a = write(d, "twelve_a.txt", &format!("{}\n", ["a"; 12].join(" ")));
        let one_x = write(d, "one_x.txt", "x\n");
        let align = |src: &str, tgt: &str, dir: &str, extra: &[&str]| {
            let mut args = vec!["align", model.as_str(), src, tgt, "--direction", dir];
            args.extend(base);
            args.extend(["--threads", threads]);
            args.extend(extra);
            run(&args)
        };
        // 1 × 12: inv chooses a column.
        assert_eq!(
            align(&one, &twelve_x, "inv", &[]),
            "0-5",
            "threads {threads}"
        );
        assert_eq!(align(&one, &twelve_x, "inv", &["--ties", "first"]), "0-0");
        // 12 × 1: fwd chooses a row.
        assert_eq!(
            align(&twelve_a, &one_x, "fwd", &[]),
            "5-0",
            "threads {threads}"
        );
        assert_eq!(align(&twelve_a, &one_x, "fwd", &["--ties", "first"]), "0-0");
    }
}
