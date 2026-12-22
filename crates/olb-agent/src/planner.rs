// SPDX-License-Identifier: GPL-3.0-or-later
//! A language model on this machine that plans and judges simulations with the tools.
//!
//! The model is behind the chat interface of Smiley Core or of any server that speaks the
//! same protocol. Servers differ in whether they know tools (Smiley's refuses them), so the
//! tools are part of the text: the model answers with one JSON object, which names a tool or
//! gives the answer. Everything goes through [`Agent`], with its budget and its log.

use crate::{Agent, tools};
use olb_serve::{Client, ClientError};
use serde_json::{Value, json};
use std::io::{self, Write};
use std::time::Duration;

/// The port on which Smiley serves.
pub const SMILEY_PORT: u16 = 8787;

/// Longest result of a tool that the model gets to see, in characters.
const LONGEST: usize = 12_000;
/// Longest conversation that is sent to the model, in characters. Older results of tools are
/// left out first; a small model has room for some 16 000 tokens.
const MEMORY: usize = 48_000;
/// A model that makes the same call this often in a row is stuck.
const STUCK: usize = 4;

/// A language model and how much it may talk.
#[derive(Clone, Debug)]
pub struct Planner {
    /// Its server, always on this machine: cases may describe patients (SPECS.md, 7.5).
    pub server: Client,
    /// Its name; the default of the server if absent.
    pub model: Option<String>,
    /// Largest number of answers in one conversation.
    pub turns: usize,
    /// Largest length of an answer, in tokens.
    pub tokens: usize,
}

/// What happens in a conversation, for a person who watches.
#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    /// The model uses a tool.
    Call {
        /// Name of the tool.
        tool: String,
        /// What it asks for.
        arguments: Value,
    },
    /// The tool refused, or the answer of the model could not be read.
    Refused(String),
}

/// Why there is no answer.
#[derive(Debug, thiserror::Error)]
pub enum PlanError {
    /// The server of the model does not answer or refuses.
    #[error("the language model: {0}")]
    Model(#[from] ClientError),
    /// The log cannot be written; an unlogged agent must not go on.
    #[error(transparent)]
    Log(#[from] io::Error),
    /// The model did not come to an end.
    #[error("no answer: {0}")]
    NoEnd(String),
}

impl Planner {
    /// The model of the server on a port of this machine.
    pub fn new(port: u16) -> Self {
        Self {
            // a model on a CPU may need minutes for a long answer
            server: Client::new(port).with_timeout(Duration::from_secs(1200)),
            model: None,
            turns: 40,
            tokens: 4096,
        }
    }

    /// Work on a task until the model has an answer.
    pub fn work<L: Write>(
        &self,
        agent: &mut Agent<L>,
        task: &str,
        watch: &mut dyn FnMut(&Event),
    ) -> Result<String, PlanError> {
        let mut messages = vec![
            json!({ "role": "system", "content": system() }),
            json!({ "role": "user", "content": task }),
        ];
        let mut last = (String::new(), 0);
        for _ in 0..self.turns {
            let mut body = json!({
                "messages": messages,
                "temperature": 0,
                "max_tokens": self.tokens,
                "stream": false,
            });
            if let Some(m) = &self.model {
                body["model"] = json!(m);
            }
            let answer = self.server.post("/v1/chat/completions", &body)?;
            let text = answer["choices"][0]["message"]["content"].as_str();
            let text = text.ok_or(ClientError::Answer)?.to_string();
            let result = match read(&text) {
                Ok(Step::Answer(a)) => return Ok(a),
                Ok(Step::Call(tool, arguments)) => {
                    let call = format!("{tool} {arguments}");
                    last = if call == last.0 {
                        (call, last.1 + 1)
                    } else {
                        (call, 1)
                    };
                    // waiting for the same run again is no sign of trouble
                    if last.1 >= STUCK && tool != "wait_for_run" {
                        let what = format!("the model repeats the same call of {tool}");
                        return Err(PlanError::NoEnd(what));
                    }
                    let result = agent.call(&tool, &arguments)?;
                    watch(&Event::Call { tool, arguments });
                    result
                }
                Err(e) => Err(e),
            };
            let reply = match result {
                Ok(v) => format!("Result:\n{}", shorten(&v)),
                Err(e) => {
                    let reply = format!("Error: {}", shorten(&e));
                    watch(&Event::Refused(e));
                    reply
                }
            };
            messages.push(json!({ "role": "assistant", "content": text }));
            messages.push(json!({ "role": "user", "content": reply }));
            forget(&mut messages);
        }
        Err(PlanError::NoEnd(format!("{} answers used", self.turns)))
    }
}

/// Drop old texts, but keep the rules, the task and the latest exchange.
fn forget(messages: &mut [Value]) {
    const GONE: &str = "(left out, ask again if needed)";
    let length = |m: &Value| m["content"].as_str().map_or(0, str::len);
    let mut all: usize = messages.iter().map(length).sum();
    let old = messages.len().saturating_sub(2);
    for m in messages.iter_mut().take(old).skip(2) {
        if all <= MEMORY {
            break;
        }
        if length(m) > GONE.len() && m["role"] == "user" {
            all -= length(m) - GONE.len();
            m["content"] = json!(GONE);
        }
    }
}

fn shorten(text: &str) -> String {
    match text.char_indices().nth(LONGEST) {
        Some((end, _)) => format!("{} … (shortened)", &text[..end]),
        None => text.into(),
    }
}

fn system() -> String {
    let mut text = format!(
        "{}\n\nReply with exactly one JSON object and nothing else. To use a tool: \
         {{\"tool\": \"name\", \"arguments\": {{…}}}}. When the task is done or cannot be done: \
         {{\"answer\": \"text for the person\"}}. State numbers only if a tool returned them, \
         and say how accurate they are. After an error, change something before you try again; \
         a run that failed as unstable needs a finer grid or a smaller lattice velocity.\n\nTools:\n",
        tools::INSTRUCTIONS
    );
    for t in tools::list().as_array().into_iter().flatten() {
        let (name, purpose) = (t["name"].as_str(), t["description"].as_str());
        text += &format!(
            "{}: {} Arguments: {}, required: {}\n",
            name.unwrap_or_default(),
            purpose.unwrap_or_default(),
            t["inputSchema"]["properties"],
            t["inputSchema"]["required"],
        );
    }
    text
}

enum Step {
    Call(String, Value),
    Answer(String),
}

/// The first JSON object of an answer. Thoughts before it and marks around it do not matter.
fn read(text: &str) -> Result<Step, String> {
    const FORM: &str =
        "reply with one JSON object: {\"tool\": …, \"arguments\": …} or {\"answer\": …}";
    let text = text.rsplit("</think>").next().unwrap_or(text);
    if text.contains("<think>") {
        // cut off by the limit of tokens: a thought is not a decision
        return Err(format!("{FORM} (the thought did not end; think shorter)"));
    }
    let mut problem = String::from("there is none");
    for (at, _) in text.match_indices('{') {
        let mut values = serde_json::Deserializer::from_str(&text[at..]).into_iter::<Value>();
        match values.next() {
            Some(Ok(v)) => {
                if let Some(tool) = v["tool"].as_str() {
                    let given = v.get("arguments").cloned();
                    return Ok(Step::Call(tool.into(), given.unwrap_or_else(|| json!({}))));
                }
                if let Some(a) = v["answer"].as_str() {
                    return Ok(Step::Answer(a.into()));
                }
                return Err(FORM.into());
            }
            Some(Err(e)) if problem == "there is none" => problem = e.to_string(),
            _ => {}
        }
    }
    Err(format!("{FORM} ({problem})"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn answers_of_models() {
        let call = |t: &str| match read(t) {
            Ok(Step::Call(name, a)) => format!("{name} {a}"),
            Ok(Step::Answer(a)) => format!("= {a}"),
            Err(e) => format!("! {e}"),
        };
        assert_eq!(call(r#"{"tool":"list_cases"}"#), "list_cases {}");
        let fenced = "Sure.\n```json\n{\"tool\": \"run_status\", \"arguments\": {\"run\": 1}}\n```";
        assert_eq!(call(fenced), r#"run_status {"run":1}"#);
        let thought = "<think>{\"tool\":\"no\"}</think>{\"answer\":\"Re is 100\"}";
        assert_eq!(call(thought), "= Re is 100");
        assert_eq!(call("in {braces} {\"answer\":\"x\"}"), "= x");
        assert!(call("<think>maybe {\"tool\":\"submit_run\"} but").starts_with('!'));
        for bad in ["", "hello", "{\"tool\": \"a", "{}", "{\"tool\": 3}"] {
            assert!(call(bad).starts_with("! reply with one"), "{bad}");
        }
        assert!(shorten(&"é".repeat(20_000)).chars().count() < 12_100);
        assert!(system().contains("submit_run"));
    }

    #[test]
    fn a_long_conversation_loses_old_results_first() {
        let say = |role: &str, n: usize| json!({ "role": role, "content": "x".repeat(n) });
        let mut all = vec![say("system", 9_000), say("user", 500)];
        for _ in 0..10 {
            all.extend([say("assistant", 50), say("user", 12_000)]);
            forget(&mut all);
        }
        let length = |m: &Value| m["content"].as_str().unwrap().len();
        assert!(all.iter().map(length).sum::<usize>() <= MEMORY);
        assert_eq!([0, 1, 21].map(|k| length(&all[k])), [9_000, 500, 12_000]);
        assert!(length(&all[3]) < 50);
    }
}
