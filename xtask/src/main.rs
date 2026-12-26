//! Repo automation. Run with `cargo xtask verify`.

mod gsm8k;
mod smoke;
mod verify;

fn main() {
    let mut args = std::env::args().skip(1);
    match args.next().as_deref() {
        Some("verify") => {
            if let Err(err) = verify::run() {
                eprintln!("verify failed: {err}");
                std::process::exit(1);
            }
        }
        Some("import-gsm8k") => {
            let train = args
                .next()
                .unwrap_or_else(|| "/tmp/gsm8k/train.jsonl".into());
            let test = args
                .next()
                .unwrap_or_else(|| "/tmp/gsm8k/test.jsonl".into());
            let out = args.next().unwrap_or_else(|| "tasks/math.jsonl".into());
            if let Err(err) = gsm8k::run(
                std::path::Path::new(&train),
                std::path::Path::new(&test),
                std::path::Path::new(&out),
            ) {
                eprintln!("import-gsm8k failed: {err}");
                std::process::exit(1);
            }
        }
        _ => {
            eprintln!("usage: cargo xtask verify");
            eprintln!("       cargo xtask import-gsm8k [train.jsonl test.jsonl out.jsonl]");
            std::process::exit(2);
        }
    }
}
