// SPDX-License-Identifier: GPL-3.0-or-later
//! A blocking client for frontends on the same machine.

use serde_json::Value;
use std::io::{Read, Write};
use std::net::{Ipv4Addr, TcpStream};
use std::time::{Duration, Instant};

/// Largest answer that is accepted.
const LARGEST: usize = 1 << 30;

/// Talks to a server on a port of this machine.
#[derive(Clone, Copy, Debug)]
pub struct Client {
    port: u16,
    timeout: Duration,
}

/// Why a request failed.
#[derive(Debug, thiserror::Error)]
pub enum ClientError {
    /// No server, or the connection broke.
    #[error("no answer from the server: {0}")]
    Connection(#[from] std::io::Error),
    /// The server refused.
    #[error("{0}")]
    Refused(String),
    /// The answer makes no sense.
    #[error("unexpected answer from the server")]
    Answer,
}

impl Client {
    /// The server on `port`.
    pub fn new(port: u16) -> Self {
        Self {
            port,
            timeout: Duration::from_secs(60),
        }
    }

    /// Wait longer or shorter than 60 s for an answer.
    pub fn with_timeout(self, timeout: Duration) -> Self {
        Self { timeout, ..self }
    }

    /// The port of the server.
    pub fn port(&self) -> u16 {
        self.port
    }

    /// `GET`, answered with JSON.
    pub fn get(&self, path: &str) -> Result<Value, ClientError> {
        serde_json::from_slice(&self.request("GET", path, b"")?).map_err(|_| ClientError::Answer)
    }
    /// `GET`, answered with bytes.
    pub fn bytes(&self, path: &str) -> Result<Vec<u8>, ClientError> {
        self.request("GET", path, b"")
    }
    /// `POST` of JSON, answered with JSON.
    pub fn post(&self, path: &str, body: &Value) -> Result<Value, ClientError> {
        let answer = self.request("POST", path, body.to_string().as_bytes())?;
        serde_json::from_slice(&answer).map_err(|_| ClientError::Answer)
    }

    /// `POST` of bytes, answered with bytes.
    pub fn post_bytes(&self, path: &str, body: &[u8]) -> Result<Vec<u8>, ClientError> {
        self.request("POST", path, body)
    }

    // HTTP/1.0: one request per connection and no chunked answers
    fn request(&self, method: &str, path: &str, body: &[u8]) -> Result<Vec<u8>, ClientError> {
        if path.contains(|c: char| c.is_whitespace() || c.is_control()) {
            return Err(ClientError::Refused(format!("{path:?} is not a path")));
        }
        let mut stream = TcpStream::connect((Ipv4Addr::LOCALHOST, self.port))?;
        write!(
            stream,
            "{method} {path} HTTP/1.0\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
            body.len()
        )?;
        stream.write_all(body)?;
        // the time is for the whole answer, not for each part of it
        let end = Instant::now() + self.timeout;
        let mut answer = Vec::new();
        let mut part = vec![0; 1 << 16];
        loop {
            let left = end.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Err(std::io::Error::from(std::io::ErrorKind::TimedOut).into());
            }
            // macOS refuses this once the server has closed its side; then the rest of the
            // answer is here already and reading does not wait
            if let Err(e) = stream.set_read_timeout(Some(left))
                && e.kind() != std::io::ErrorKind::InvalidInput
            {
                return Err(e.into());
            }
            match stream.read(&mut part) {
                Ok(0) => break,
                Ok(n) if answer.len() + n <= LARGEST => answer.extend_from_slice(&part[..n]),
                Ok(_) => return Err(ClientError::Answer),
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e.into()),
            }
        }
        let end = answer.windows(4).position(|w| w == b"\r\n\r\n");
        let body = answer.split_off(end.ok_or(ClientError::Answer)? + 4);
        let head = String::from_utf8_lossy(&answer);
        let status = head.split(' ').nth(1).and_then(|s| s.parse::<u16>().ok());
        match status.ok_or(ClientError::Answer)? {
            200..=299 => Ok(body),
            code => {
                let error = serde_json::from_slice::<Value>(&body).ok();
                let text = error.as_ref().and_then(|e| {
                    // ours, and that of OpenAI's interface
                    e["error"].as_str().or(e["error"]["message"].as_str())
                });
                Err(ClientError::Refused(
                    text.map_or(format!("status {code}"), String::from),
                ))
            }
        }
    }
}
