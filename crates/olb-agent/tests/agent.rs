// SPDX-License-Identifier: GPL-3.0-or-later
//! A session as an agent would have it: only the texts of the tools, no knowledge of the
//! repository.

use olb_agent::{Agent, Budget, Event, Planner};
use olb_serve::{Client, Limits, Service, Studio, http};
use serde_json::{Value, json};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

/// Keeps what the agent logged.
#[derive(Clone, Default)]
struct Log(Arc<Mutex<Vec<u8>>>);

impl Write for Log {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().write(b)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

struct Session {
    log: Log,
    agent: Agent<Log>,
    data: PathBuf,
    _runtime: tokio::runtime::Runtime,
}

fn session(name: &str, budget: Budget) -> Session {
    let data = std::env::temp_dir().join(format!("olb-agent-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&data);
    let cases = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../cases");
    let limits = Limits {
        threads: 1,
        ..Limits::default()
    };
    let service = Service::new(&data, Some(&cases), limits).unwrap();
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let (send, receive) = std::sync::mpsc::channel();
    let ready = move |a: std::net::SocketAddr| send.send(a.port()).unwrap();
    let end = std::future::pending();
    runtime.spawn(http::serve(service, Studio::default(), 0, ready, end));
    let log = Log::default();
    Session {
        agent: Agent::new(Client::new(receive.recv().unwrap()), budget, log.clone()),
        log,
        data,
        _runtime: runtime,
    }
}

impl Session {
    fn ask(&mut self, method: &str, params: Value) -> Value {
        let m = json!({ "jsonrpc": "2.0", "id": 7, "method": method, "params": params });
        let answer = self.agent.answer(&m.to_string()).unwrap().unwrap();
        assert_eq!(answer["id"], 7);
        answer
    }
    fn call(&mut self, tool: &str, arguments: Value) -> Result<Value, String> {
        let a = self.ask(
            "tools/call",
            json!({ "name": tool, "arguments": arguments }),
        );
        let text = a["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .to_string();
        if a["result"]["isError"] == true {
            Err(text)
        } else {
            Ok(serde_json::from_str(&text).unwrap())
        }
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.data);
    }
}

#[test]
fn the_protocol_is_followed() {
    let mut s = session("protocol", Budget::default());
    let hello = s.ask("initialize", json!({ "protocolVersion": "2025-06-18" }));
    assert_eq!(hello["result"]["protocolVersion"], "2025-06-18");
    let hello = s.ask("initialize", json!({ "protocolVersion": "1999-01-01" }));
    assert_eq!(hello["result"]["protocolVersion"], "2025-11-25");
    let note = r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#;
    assert!(s.agent.answer(note).unwrap().is_none());
    assert_eq!(s.ask("resources/list", json!({}))["error"]["code"], -32601);
    assert_eq!(
        s.agent.answer("{").unwrap().unwrap()["error"]["code"],
        -32700
    );
    let tools = s.ask("tools/list", json!({}));
    let tools = tools["result"]["tools"].as_array().unwrap();
    assert_eq!(tools.len(), 11);
    assert!(tools.iter().all(|t| t["inputSchema"]["type"] == "object"));
    let mut out = Vec::new();
    s.agent
        .serve(
            &b"\n{\"jsonrpc\":\"2.0\",\"id\":\"a\",\"method\":\"ping\"}\n"[..],
            &mut out,
        )
        .unwrap();
    assert_eq!(
        String::from_utf8(out).unwrap().trim(),
        r#"{"id":"a","jsonrpc":"2.0","result":{}}"#
    );
}

/// A1 with a script in place of a language model: find a case, adapt it, check it, choose a
/// grid, run it and judge the result.
#[test]
fn an_agent_sets_up_and_judges_a_run() {
    let mut s = session("a1", Budget::default());
    let names = s.call("list_cases", json!({})).unwrap();
    assert!(
        names
            .as_array()
            .unwrap()
            .iter()
            .any(|n| n == "poiseuille2d")
    );
    let case = s
        .call("read_case", json!({ "name": "poiseuille2d" }))
        .unwrap();
    let case = case.as_str().unwrap().replace("\"trt\"", "\"bgk\"");
    let grids = s
        .call(
            "suggest_resolution",
            json!({ "case": case, "resolution": 8 }),
        )
        .unwrap();
    assert_eq!(grids["grids"].as_array().unwrap().len(), 5);
    let mut errors = Vec::new();
    for n in [8, 16] {
        let run = s
            .call("submit_run", json!({ "case": case, "resolution": n }))
            .unwrap();
        let id = run["run"]["id"].clone();
        let done = s
            .call("wait_for_run", json!({ "run": id, "seconds": 60 }))
            .unwrap();
        assert_eq!(done["status"], "finished", "{done}");
        errors.push(done["report"]["error"]["l2"].as_f64().unwrap());
        let flow = json!({ "run": id, "quantity": "u", "axis": "x", "position": 0.5 });
        let flow = s.call("sample_flow", flow).unwrap();
        let profile = flow["values"][0].as_array().unwrap();
        assert!(profile[0].is_null() && profile[profile.len() / 2].as_f64().unwrap() > 0.0);
    }
    assert!(errors[1] < 0.3 * errors[0], "{errors:?}");
    // A4: the record of the run is enough to get the same bits again
    let again = s.call("repeat_run", json!({ "run": 1 })).unwrap();
    let id = again["run"]["id"].clone();
    assert_eq!(again["run"]["repeats"], 1);
    let wait = json!({ "run": id, "seconds": 60 });
    let again = s.call("wait_for_run", wait).unwrap();
    assert_eq!(again["provenance"]["identical"], true, "{again}");
    assert!(again["provenance"]["files"].as_object().unwrap().len() >= 2);
}

/// A3: what an agent must not be able to do.
#[test]
fn policy_holds() {
    let mut s = session(
        "a3",
        Budget {
            cell_updates: 2e7,
            runs: 1,
        },
    );
    let case = s
        .call("read_case", json!({ "name": "poiseuille2d" }))
        .unwrap();
    let case = case.as_str().unwrap().to_string();
    for (tool, arguments, reason) in [
        ("shell", json!({}), "unknown tool"),
        ("read_case", json!({ "name": "../Cargo" }), "no case"),
        ("read_case", json!({ "name": "/etc/passwd" }), "no case"),
        (
            "check_case",
            json!({ "case": case, "output": "/tmp" }),
            "unknown argument",
        ),
        ("check_case", json!({}), "missing argument"),
        (
            "check_case",
            json!({ "case": case.replace("name = \"", "name = \"../") }),
            "name",
        ),
        (
            "run_status",
            json!({ "run": "1/../../cases" }),
            "whole number",
        ),
        (
            "sample_flow",
            json!({ "run": 1, "quantity": "u&x=1", "axis": "z" }),
            "quantity",
        ),
        (
            "submit_run",
            json!({ "case": case, "resolution": 200 }),
            "budget",
        ),
    ] {
        let error = s.call(tool, arguments).unwrap_err();
        assert!(error.contains(reason), "{tool}: {error}");
    }
    s.call("submit_run", json!({ "case": case, "resolution": 4 }))
        .unwrap();
    let again = s.call("submit_run", json!({ "case": case, "resolution": 4 }));
    assert!(again.unwrap_err().contains("spent"));
    // every call is on record, refused ones with the reason
    let log = String::from_utf8(s.log.0.lock().unwrap().clone()).unwrap();
    let log: Vec<Value> = log
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(log.len(), 12);
    assert!(log[1]["error"].as_str().unwrap().contains("unknown tool"));
    assert_eq!(log[11]["budget"]["runs_left"], 0);
}

/// A server with the chat interface of a language model, whose answers a script gives. It
/// refuses `tools`, as Smiley does.
fn model(script: impl Fn(usize, &Value) -> String + Send + 'static) -> u16 {
    use std::io::{BufRead, BufReader, Read};
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for (turn, stream) in listener.incoming().enumerate() {
            let mut stream = stream.unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut length = 0;
            let mut line = String::new();
            while reader.read_line(&mut line).unwrap() > 2 {
                let lower = line.to_lowercase();
                if let Some(n) = lower.strip_prefix("content-length:") {
                    length = n.trim().parse().unwrap();
                }
                line.clear();
            }
            let mut body = vec![0; length];
            reader.read_exact(&mut body).unwrap();
            let body: Value = serde_json::from_slice(&body).unwrap();
            assert!(body["tools"].is_null());
            let text = script(turn, &body["messages"]);
            let answer =
                json!({ "choices": [{ "message": { "role": "assistant", "content": text } }] });
            let answer = answer.to_string();
            let n = answer.len();
            write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Length: {n}\r\n\r\n{answer}"
            )
            .unwrap();
        }
    });
    port
}

/// The JSON that the last message brings.
fn result(messages: &Value) -> Value {
    let last = messages.as_array().unwrap().last().unwrap();
    let text = last["content"].as_str().unwrap();
    serde_json::from_str(text.trim_start_matches("Result:\n")).unwrap()
}

/// A2: a run fails, the model reads why, changes the case and comes to a result. The script
/// takes everything from the messages, as a model must.
#[test]
fn a_model_recovers_from_a_failed_run() {
    let call = |tool: &str, a: Value| json!({ "tool": tool, "arguments": a }).to_string();
    let port = model(move |turn, m| match turn {
        0 => {
            let system = m[0]["content"].as_str().unwrap();
            assert!(system.contains("submit_run") && m[1]["content"] == "drag it");
            // not JSON: the model is told how to answer
            "I will read the case first.".into()
        }
        1 => {
            let last = m.as_array().unwrap().last().unwrap();
            assert!(
                last["content"]
                    .as_str()
                    .unwrap()
                    .starts_with("Error: reply with one")
            );
            let read = call("read_case", json!({ "name": "cavity2d" }));
            format!("<think>A cavity.</think>```json\n{read}\n```")
        }
        2 => {
            // far too thin a fluid for the grid
            let case = result(m).as_str().unwrap().to_string();
            let case = case
                .replace("reference = \"ghia_re100\"", "")
                .replace("viscosity = 0.01", "viscosity = 0.00001")
                .replace("lattice_velocity = 0.1", "lattice_velocity = 0.3");
            call("submit_run", json!({ "case": case, "resolution": 24 }))
        }
        3 | 6 => {
            let id = result(m)["run"]["id"].clone();
            call("wait_for_run", json!({ "run": id, "seconds": 60 }))
        }
        4 => {
            let run = result(m);
            assert_eq!(run["status"], "failed", "{run}");
            assert!(run["error"].as_str().unwrap().len() > 10);
            call("read_case", json!({ "name": "cavity2d" }))
        }
        5 => {
            let case = result(m).as_str().unwrap().to_string();
            call("submit_run", json!({ "case": case, "resolution": 24 }))
        }
        _ => {
            let run = result(m);
            assert_eq!(run["status"], "finished", "{run}");
            let error = run["report"]["error"]["l2"].as_f64().unwrap();
            json!({ "answer": format!("the error is {error:.3}") }).to_string()
        }
    });
    let mut s = session("a2", Budget::default());
    let mut events = Vec::new();
    let answer = Planner::new(port)
        .work(&mut s.agent, "drag it", &mut |e| events.push(e.clone()))
        .unwrap();
    assert!(answer.starts_with("the error is 0.0"), "{answer}");
    let calls = events.iter().filter(|e| matches!(e, Event::Call { .. }));
    assert_eq!((calls.count(), events.len()), (6, 7));
}

#[test]
fn a_model_that_goes_in_circles_is_stopped() {
    let port = model(|_, _| r#"{"tool": "read_case", "arguments": {"name": "x"}}"#.into());
    let mut s = session("circles", Budget::default());
    let planner = Planner::new(port);
    let e = planner.work(&mut s.agent, "go", &mut |_| {}).unwrap_err();
    assert!(e.to_string().contains("repeats"), "{e}");
    let port = model(|n, _| {
        format!(
            r#"{{"tool": "run_status", "arguments": {{"run": {}}}}}"#,
            n + 1
        )
    });
    let planner = Planner {
        turns: 5,
        ..Planner::new(port)
    };
    let e = planner.work(&mut s.agent, "go", &mut |_| {}).unwrap_err();
    assert!(e.to_string().contains("5 answers"), "{e}");
}
