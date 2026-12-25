//! Repo automation. Run with `cargo xtask verify`.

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
        _ => {
            eprintln!("usage: cargo xtask verify");
            std::process::exit(2);
        }
    }
}
