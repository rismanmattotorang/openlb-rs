// SPDX-License-Identifier: GPL-3.0-or-later
//! Tools for language-model agents: the Model Context Protocol over the control plane
//! (SPECS.md, section 7.3).
//!
//! An agent can do what a person can do in Studio and nothing else: it names cases and runs,
//! never paths or commands. On top of the limits of the server it has a budget for its whole
//! session, and every call is written to a log.
#![forbid(unsafe_code)]

mod planner;
mod tools;

pub use planner::{Event, PlanError, Planner, SMILEY_PORT};
pub use tools::Budget;

use olb_serve::Client;
use serde_json::{Value, json};
use std::io::{self, BufRead, Write};

/// Revisions of the protocol that this server speaks, newest first. The messages used here
/// are the same in all of them. 2025-03-26 is missing because it demands batches.
const PROTOCOLS: [&str; 3] = ["2025-11-25", "2025-06-18", "2024-11-05"];

/// One session of one agent.
pub struct Agent<L: Write> {
    client: Client,
    budget: Budget,
    log: L,
}

impl<L: Write> Agent<L> {
    /// An agent that uses the server behind `client`. Every tool call becomes one line of
    /// JSON in `log`.
    pub fn new(client: Client, budget: Budget, log: L) -> Self {
        Self {
            client,
            budget,
            log,
        }
    }

    /// Answer requests, one per line, until the input ends.
    pub fn serve(&mut self, input: impl BufRead, mut output: impl Write) -> io::Result<()> {
        for line in input.lines() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            if let Some(answer) = self.answer(&line)? {
                writeln!(output, "{answer}")?;
                output.flush()?;
            }
        }
        Ok(())
    }

    /// Use a tool and write it to the log. The inner error is the refusal, for the model.
    pub fn call(&mut self, name: &str, arguments: &Value) -> io::Result<Result<String, String>> {
        let result = tools::call(&self.client, &mut self.budget, name, arguments);
        let time = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |t| t.as_secs());
        let entry = json!({
            "time": time,
            "tool": name,
            "arguments": arguments,
            "error": result.as_ref().err(),
            "budget": self.budget.json(),
        });
        writeln!(self.log, "{entry}")?;
        self.log.flush()?;
        Ok(result.map(|v| v.to_string()))
    }

    /// Answer one message. Notifications have no answer. An error means that the log could
    /// not be written; an unlogged agent must not go on.
    pub fn answer(&mut self, message: &str) -> io::Result<Option<Value>> {
        let fail = |id: &Value, code: i64, text: &str| json!({ "jsonrpc": "2.0", "id": id, "error": { "code": code, "message": text } });
        let Ok(m) = serde_json::from_str::<Value>(message) else {
            return Ok(Some(fail(&Value::Null, -32700, "not JSON")));
        };
        let Some(method) = m["method"].as_str() else {
            return Ok(Some(fail(&m["id"], -32600, "not a request")));
        };
        let Some(id) = m.get("id") else {
            return Ok(None);
        };
        let params = &m["params"];
        let result = match method {
            "initialize" => {
                let asked = params["protocolVersion"].as_str();
                let version = PROTOCOLS.iter().find(|p| Some(**p) == asked);
                json!({
                    "protocolVersion": version.unwrap_or(&PROTOCOLS[0]),
                    "capabilities": { "tools": {} },
                    "serverInfo": { "name": "openlb-rs", "version": env!("CARGO_PKG_VERSION") },
                    "instructions": tools::INSTRUCTIONS,
                })
            }
            "ping" => json!({}),
            "tools/list" => json!({ "tools": tools::list() }),
            "tools/call" => {
                let name = params["name"].as_str().unwrap_or_default();
                let arguments = &params["arguments"];
                let (text, is_error) = match self.call(name, arguments)? {
                    Ok(text) => (text, false),
                    Err(text) => (text, true),
                };
                json!({ "content": [{ "type": "text", "text": text }], "isError": is_error })
            }
            _ => return Ok(Some(fail(id, -32601, "unknown method"))),
        };
        Ok(Some(
            json!({ "jsonrpc": "2.0", "id": id, "result": result }),
        ))
    }
}
