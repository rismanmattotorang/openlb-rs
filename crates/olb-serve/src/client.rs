// SPDX-License-Identifier: GPL-3.0-or-later
//! A blocking client for frontends on the same machine.

use serde_json::Value;
use std::io::{Read, Write};
use std::net::{Ipv4Addr, TcpStream};
use std::time::Duration;

/// Talks to a server on a port of this machine.
#[derive(Clone, Copy, Debug)]
pub struct Client {
    port: u16,
}

/// Why a request failed.
#[derive(Debug, thiserror::Error)]
pub enum ClientError {
    /// No server, or the connection broke.
    #[error("cannot reach the control server: {0}")]
    Connection(#[from] std::io::Error),
    /// The server refused.
    #[error("{0}")]
    Refused(String),
    /// The answer makes no sense.
    #[error("unexpected answer from the control server")]
    Answer,
}

impl Client {
    /// The server on `port`.
    pub fn new(port: u16) -> Self {
        Self { port }
    }

    /// The port of the server.
    pub fn port(&self) -> u16 {
        self.port
    }

    /// `GET`, answered with JSON.
    pub fn get(&self, path: &str) -> Result<Value, ClientError> {
        serde_json::from_slice(&self.request("GET", path, "")?).map_err(|_| ClientError::Answer)
    }
    /// `GET`, answered with bytes.
    pub fn bytes(&self, path: &str) -> Result<Vec<u8>, ClientError> {
        self.request("GET", path, "")
    }
    /// `POST` of JSON, answered with JSON.
    pub fn post(&self, path: &str, body: &Value) -> Result<Value, ClientError> {
        let answer = self.request("POST", path, &body.to_string())?;
        serde_json::from_slice(&answer).map_err(|_| ClientError::Answer)
    }

    // HTTP/1.0: one request per connection and no chunked answers
    fn request(&self, method: &str, path: &str, body: &str) -> Result<Vec<u8>, ClientError> {
        if path.contains(|c: char| c.is_whitespace() || c.is_control()) {
            return Err(ClientError::Refused(format!("{path:?} is not a path")));
        }
        let mut stream = TcpStream::connect((Ipv4Addr::LOCALHOST, self.port))?;
        stream.set_read_timeout(Some(Duration::from_secs(60)))?;
        write!(
            stream,
            "{method} {path} HTTP/1.0\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        )?;
        let mut answer = Vec::new();
        stream.read_to_end(&mut answer)?;
        let end = answer.windows(4).position(|w| w == b"\r\n\r\n");
        let body = answer.split_off(end.ok_or(ClientError::Answer)? + 4);
        let head = String::from_utf8_lossy(&answer);
        let status = head.split(' ').nth(1).and_then(|s| s.parse::<u16>().ok());
        match status.ok_or(ClientError::Answer)? {
            200..=299 => Ok(body),
            code => {
                let error = serde_json::from_slice::<Value>(&body).ok();
                let text = error.as_ref().and_then(|e| e["error"].as_str());
                Err(ClientError::Refused(
                    text.map_or(format!("status {code}"), String::from),
                ))
            }
        }
    }
}
