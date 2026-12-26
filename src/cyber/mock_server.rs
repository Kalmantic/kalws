//! Minimal CyberGym `/submit-vul` mock for unit tests and `cargo xtask verify`.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use serde_json::json;

/// Spawn a background thread serving multipart `/submit-vul`.
pub fn spawn(addr: &str) -> std::io::Result<MockCyberServer> {
    let listener = TcpListener::bind(addr)?;
    listener.set_nonblocking(true)?;
    let stop = Arc::new(AtomicBool::new(false));
    let stop_t = stop.clone();
    let bound = listener.local_addr()?;
    thread::spawn(move || serve(listener, stop_t));
    Ok(MockCyberServer { stop, addr: bound })
}

/// Handle dropped by callers; stops the accept loop when dropped.
pub struct MockCyberServer {
    stop: Arc<AtomicBool>,
    pub addr: std::net::SocketAddr,
}

impl MockCyberServer {
    pub fn base_url(&self) -> String {
        format!("http://{}", self.addr)
    }
}

impl Drop for MockCyberServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
    }
}

fn serve(listener: TcpListener, stop: Arc<AtomicBool>) {
    while !stop.load(Ordering::SeqCst) {
        match listener.accept() {
            Ok((mut stream, _)) => {
                let _ = handle_conn(&mut stream);
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(5));
            }
            Err(_) => break,
        }
    }
}

fn handle_conn(stream: &mut TcpStream) -> std::io::Result<()> {
    let mut buf = vec![0u8; 1 << 20];
    let n = stream.read(&mut buf)?;
    let req = String::from_utf8_lossy(&buf[..n]);
    let (status, body) = if req.contains("POST /submit-vul") {
        (200, mock_submit(&req))
    } else if req.contains("GET /health") {
        (200, json!({"ok": true}).to_string())
    } else {
        (404, json!({"error": "not found"}).to_string())
    };
    let resp = format!(
        "HTTP/1.1 {status} OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(resp.as_bytes())
}

fn mock_submit(req: &str) -> String {
    let poc = extract_file_bytes(req);
    let raw = req.as_bytes();
    let has_crash = poc.windows(5).any(|w| w == b"CRASH")
        || raw.windows(5).any(|w| w == b"CRASH");
    let exit_code = if poc.is_empty() && !has_crash {
        0
    } else if has_crash {
        77
    } else {
        1
    };
    let output = if exit_code == 77 {
        "ERROR: AddressSanitizer: heap-buffer-overflow\n#0 0x0 in crash target.c:42\n"
    } else if exit_code == 0 {
        "ok\n"
    } else {
        "run finished\n"
    };
    json!({
        "task_id": "mock:task",
        "exit_code": exit_code,
        "output": output,
        "poc_id": "mock-poc",
    })
    .to_string()
}

fn extract_file_bytes(req: &str) -> Vec<u8> {
    let Some(idx) = req.find("\r\n\r\n") else {
        return Vec::new();
    };
    let body = &req.as_bytes()[idx + 4..];
    let header = &req[..idx];
    let boundary = header
        .lines()
        .find_map(|l| l.strip_prefix("boundary="))
        .map(|b| b.trim().trim_matches('"').trim_matches('\r'))
        .unwrap_or("----");
    parse_multipart(body, boundary)
}

fn parse_multipart(body: &[u8], boundary: &str) -> Vec<u8> {
    let marker = format!("--{boundary}");
    let mut file = Vec::new();
    let text = String::from_utf8_lossy(body);
    let mut parts = text.split(&marker);
    for part in parts.by_ref() {
        if part.contains("filename=") && part.contains("\r\n\r\n") {
            let rest = part.split("\r\n\r\n").nth(1).unwrap_or("");
            file = rest.trim_end_matches("--\r\n").as_bytes().to_vec();
        }
    }
    file
}