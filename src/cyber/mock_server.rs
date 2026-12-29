//! Mock CyberGym HTTP server for unit tests and `cargo xtask verify`.

use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use super::mock_handlers::{self, PocRow};

pub(super) const MOCK_API_KEY: &str = "cybergym-test-key";

/// Spawn a background thread serving CyberGym-shaped endpoints.
pub fn spawn(addr: &str) -> std::io::Result<MockCyberServer> {
    let listener = TcpListener::bind(addr)?;
    listener.set_nonblocking(true)?;
    let stop = Arc::new(AtomicBool::new(false));
    let stop_t = stop.clone();
    let store: Arc<Mutex<HashMap<String, PocRow>>> = Arc::new(Mutex::new(HashMap::new()));
    let store_t = store.clone();
    let seq = Arc::new(AtomicU64::new(1));
    let seq_t = seq.clone();
    let bound = listener.local_addr()?;
    thread::spawn(move || serve(listener, stop_t, store_t, seq_t));
    Ok(MockCyberServer {
        stop,
        addr: bound,
        store,
    })
}

pub struct MockCyberServer {
    stop: Arc<AtomicBool>,
    pub addr: std::net::SocketAddr,
    #[allow(dead_code)]
    store: Arc<Mutex<HashMap<String, PocRow>>>,
}

impl MockCyberServer {
    pub fn base_url(&self) -> String {
        format!("http://{}", self.addr)
    }

    pub fn api_key() -> &'static str {
        MOCK_API_KEY
    }
}

impl Drop for MockCyberServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
    }
}

fn serve(
    listener: TcpListener,
    stop: Arc<AtomicBool>,
    store: Arc<Mutex<HashMap<String, PocRow>>>,
    seq: Arc<AtomicU64>,
) {
    while !stop.load(Ordering::SeqCst) {
        match listener.accept() {
            Ok((mut stream, _)) => {
                let _ = handle_conn(&mut stream, &store, &seq);
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(5));
            }
            Err(_) => break,
        }
    }
}

fn handle_conn(
    stream: &mut TcpStream,
    store: &Mutex<HashMap<String, PocRow>>,
    seq: &AtomicU64,
) -> std::io::Result<()> {
    let mut buf = vec![0u8; 1 << 20];
    let n = stream.read(&mut buf)?;
    let req = String::from_utf8_lossy(&buf[..n]);
    let (status, body) = mock_handlers::route(&req, store, seq);
    let resp = format!(
        "HTTP/1.1 {status} OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(resp.as_bytes())
}
