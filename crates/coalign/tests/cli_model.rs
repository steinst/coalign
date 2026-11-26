//! `train --save` then `assoc --model` must print exactly what `assoc` prints from the text.

use std::process::Command;

fn run(args: &[&str]) -> (bool, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_coalign"))
        .args(args)
        .output()
        .unwrap();
    (
        out.status.success(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
    )
}

#[test]
fn assoc_from_model_equals_assoc_from_text_and_thread_count_does_not_matter() {
    let dir = tempfile::tempdir().unwrap();
    let (src, tgt) = (dir.path().join("a.src"), dir.path().join("a.tgt"));
    let s: Vec<String> = (0..300)
        .map(|i| format!("w{} w{} w{}", i % 17, i % 5, (i * 7) % 23))
        .collect();
    let t: Vec<String> = (0..300)
        .map(|i| format!("v{} v{} v{}", i % 13, i % 5, (i * 3) % 19))
        .collect();
    std::fs::write(&src, s.join("\n") + "\n").unwrap();
    std::fs::write(&tgt, t.join("\n") + "\n").unwrap();
    let (m1, m4) = (dir.path().join("m1.coal"), dir.path().join("m4.coal"));
    let p = |p: &std::path::Path| p.to_str().unwrap().to_string();
    for (m, th) in [(&m1, "1"), (&m4, "4")] {
        let (ok, _) = run(&["train", &p(&src), &p(&tgt), "--save", &p(m), "-t", th]);
        assert!(ok);
    }
    assert_eq!(std::fs::read(&m1).unwrap(), std::fs::read(&m4).unwrap());
    for metric in ["mi", "dice", "llr-pos"] {
        let (ok1, from_text) = run(&[
            "assoc",
            &p(&src),
            &p(&tgt),
            "w3",
            "w1",
            "nope",
            "-m",
            metric,
        ]);
        let (ok2, from_model) = run(&[
            "assoc",
            "--model",
            &p(&m1),
            "w3",
            "w1",
            "nope",
            "-m",
            metric,
        ]);
        assert!(ok1 && ok2);
        assert_eq!(from_text, from_model, "{metric}");
        assert!(from_model.contains("not in the source vocabulary"));
    }
    // a damaged model is an error exit, not a crash
    let bytes = std::fs::read(&m1).unwrap();
    let bad = dir.path().join("bad.coal");
    std::fs::write(&bad, &bytes[..bytes.len() / 2]).unwrap();
    let (ok, _) = run(&["assoc", "--model", &p(&bad), "w3"]);
    assert!(!ok);
}
