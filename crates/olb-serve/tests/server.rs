// SPDX-License-Identifier: GPL-3.0-or-later
//! The control plane over a real connection.

use olb_case::{Case, Options};
use olb_serve::{Client, Limits, Service, Studio, http};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

struct Server {
    client: Client,
    data: PathBuf,
    end: Option<tokio::sync::oneshot::Sender<()>>,
    ended: std::sync::mpsc::Receiver<()>,
    _runtime: tokio::runtime::Runtime,
}

fn data(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("olb-serve-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

fn start(data: &Path, limits: Limits) -> Server {
    let cases = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../cases");
    let service = Service::new(data, Some(&cases), limits).unwrap();
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let (send, receive) = std::sync::mpsc::channel();
    let (end, asked) = tokio::sync::oneshot::channel();
    let (done, ended) = std::sync::mpsc::channel();
    runtime.spawn(async move {
        let ready = move |a: std::net::SocketAddr| send.send(a.port()).unwrap();
        let end = async {
            let _ = asked.await;
        };
        let result = http::serve(service, Studio::default(), 0, ready, end).await;
        result.unwrap();
        done.send(())
    });
    Server {
        client: Client::new(receive.recv().unwrap()),
        data: data.to_path_buf(),
        end: Some(end),
        ended,
        _runtime: runtime,
    }
}

impl Server {
    /// What Ctrl+C does.
    fn end(mut self) {
        self.end.take().unwrap().send(()).unwrap();
        self.ended.recv_timeout(Duration::from_secs(300)).unwrap();
    }
    fn submit(&self, text: &str, more: Value) -> Result<u64, String> {
        let mut body = json!({ "case": text });
        for (k, v) in more.as_object().unwrap() {
            body[k] = v.clone();
        }
        let run = self.client.post("/api/runs", &body);
        run.map(|r| r["id"].as_u64().unwrap())
            .map_err(|e| e.to_string())
    }
    fn until(&self, id: u64, done: impl Fn(&Value) -> bool) -> Value {
        let start = Instant::now();
        loop {
            let run = self.client.get(&format!("/api/runs/{id}")).unwrap();
            if done(&run) {
                return run;
            }
            assert!(start.elapsed() < Duration::from_secs(300), "{run}");
            std::thread::sleep(Duration::from_millis(20));
        }
    }
    fn finished(&self, id: u64) -> Value {
        self.until(id, |r| {
            !matches!(r["status"].as_str(), Some("queued" | "running"))
        })
    }
    fn file(&self, id: u64, name: &str) -> Vec<u8> {
        self.client
            .bytes(&format!("/api/runs/{id}/files/{name}"))
            .unwrap()
    }
}

/// A run over the network has the bits of `olb run` (packet 3.5).
#[test]
fn a_served_run_equals_a_direct_one() {
    let s = start(
        &data("equal"),
        Limits {
            threads: 1,
            ..Limits::default()
        },
    );
    let text = s.client.bytes("/api/cases/poiseuille2d").unwrap();
    let text = String::from_utf8(text).unwrap();
    let id = s.submit(&text, json!({ "resolution": 8 })).unwrap();
    let run = s.finished(id);
    assert_eq!(run["status"], "finished", "{run}");
    assert_eq!(run["report"]["converged"], true);
    assert_eq!(run["resolution"], 8);

    let direct = s.data.join("direct");
    let options = Options {
        output: Some(direct.clone()),
        ..Options::default()
    };
    let case = Case::from_toml(&text).unwrap().with_resolution(8);
    let report = case.run(&options, &mut |_| {}).unwrap();
    assert_eq!(run["report"]["steps"], report.steps);
    for name in ["poiseuille2d.vti", "poiseuille2d.ckpt"] {
        assert!(
            s.file(id, name) == std::fs::read(direct.join(name)).unwrap(),
            "{name}"
        );
    }
    let history = s.client.get(&format!("/api/runs/{id}/history")).unwrap();
    assert_eq!(
        history.as_array().unwrap().last().unwrap()["step"],
        report.steps
    );

    // the picture of the flow
    let path = format!("/api/runs/{id}/slice?quantity=u&axis=2&index=0");
    let bytes = s.client.bytes(&path).unwrap();
    let word = |k: usize| <[u8; 4]>::try_from(&bytes[4 * k..4 * k + 4]).unwrap();
    let [w, h, planes, step] = [0, 1, 2, 3].map(|k| u32::from_le_bytes(word(k)));
    assert_eq!((planes, u64::from(step)), (1, report.steps));
    assert_eq!(bytes.len() as u32, 24 + 4 * w * h);
    let max = f32::from_le_bytes(word(5));
    let mid = f32::from_le_bytes(word((6 + (h / 2) * w) as usize));
    assert!(max > 0.0 && mid > 0.9 * max, "{mid} {max}");
    assert!(
        f32::from_le_bytes(word(6)).is_nan(),
        "a wall has no velocity"
    );

    // the whole picture has the numbers of the plane
    let whole = s.client.bytes(&format!("/api/runs/{id}/frame")).unwrap();
    assert_eq!(&whole[..4], b"OLBF");
    let points = (w * h) as usize;
    assert_eq!(whole.len(), 68 + 16 * points);
    let real = |at: usize| f32::from_le_bytes(whole[at..at + 4].try_into().unwrap());
    assert!(real(68).is_nan());
    assert_eq!(real(68 + 4 * points + 12 * ((h / 2) * w) as usize), mid);
    assert!(s.client.bytes("/api/runs/99/frame").is_err());
    std::fs::remove_dir_all(&s.data).unwrap();
}

/// A tetrahedron as a binary STL file, in millimetres.
fn tetrahedron() -> Vec<u8> {
    let p = [
        [0.0, 0.0, 0.0],
        [400.0, 0.0, 0.0],
        [0.0, 400.0, 0.0],
        [0.0, 0.0, 400.0f32],
    ];
    let mut out = vec![0; 80];
    out.extend(4u32.to_le_bytes());
    for t in [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]] {
        out.extend([0; 12]);
        for v in t.iter().flat_map(|&k: &usize| p[k]) {
            out.extend(v.to_le_bytes());
        }
        out.extend([0; 2]);
    }
    out
}

/// An uploaded surface can be used by its name only, and the preview shows its cells.
#[test]
fn a_surface_becomes_an_obstacle() {
    let limits = Limits {
        surfaces_gib: 1e-6,
        ..Limits::default()
    };
    let dir = data("surface");
    // a crash left it; it does not count
    std::fs::create_dir_all(dir.join("surfaces")).unwrap();
    std::fs::write(dir.join("surfaces/1-0.part"), [0; 2000]).unwrap();
    let s = start(&dir, limits);
    let stl = tetrahedron();
    let up = |b: &[u8]| s.client.post_bytes("/api/surfaces", b);
    let kept: Value = serde_json::from_slice(&up(&stl).unwrap()).unwrap();
    assert_eq!(kept["triangles"], 4, "{kept}");
    assert_eq!(kept["high"], json!([400.0, 400.0, 400.0]));
    let name = kept["name"].as_str().unwrap().to_string();
    // the same contents are the same file
    let again: Value = serde_json::from_slice(&up(&stl).unwrap()).unwrap();
    assert_eq!(kept, again);
    assert!(up(b"no surface").is_err() && up(&stl[..100]).is_err());
    // another header makes another file, for which there is no space; the limit is 1073 bytes
    let mut other = stl.clone();
    let mut refused = false;
    for k in 0..4 {
        other[0] = k + 1;
        refused |= up(&other).is_err_and(|e| e.to_string().contains("limit"));
    }
    assert!(refused);

    let case = |file: &str| {
        format!(
            r#"
name = "tetrahedron"
lattice = "D3Q19"
[physics]
length = 1.0
velocity = 1.0
viscosity = 0.1
[numerics]
resolution = 10
relaxation_time = 0.6
collision = "bgk"
[domain]
size = [1.0, 1.0, 1.0]
[run]
max_time = 0.02
interval = 0.01
[[obstacle]]
shape = "stl"
file = "{file}"
unit = 0.001
offset = [0.3, 0.3, 0.3]
"#
        )
    };
    let send = |text: &str| {
        let body = json!({ "case": text }).to_string();
        s.client.post_bytes("/api/preview", body.as_bytes())
    };
    let bytes = send(&case(&name)).unwrap();
    assert_eq!(&bytes[..4], b"OLBG");
    let size =
        [8, 12, 16].map(|k| u32::from_le_bytes(bytes[k..k + 4].try_into().unwrap()) as usize);
    let parts = &bytes[52..];
    assert_eq!(parts.len(), size.iter().product::<usize>());
    let solid = |part: u8| parts.iter().filter(|&&p| p == part).count();
    // the walls around the box, and inside it the cells of the tetrahedron
    let inner: usize = size.iter().map(|n| n - 2).product();
    assert!(solid(1) < inner && solid(1) > inner * 9 / 10, "{size:?}");

    // the run and its repetition find the surface again
    let id = s.submit(&case(&name), json!({})).unwrap();
    assert_eq!(s.finished(id)["status"], "finished");
    let again = s.client.post(&format!("/api/runs/{id}/repeat"), &json!({}));
    let again = s.finished(again.unwrap()["id"].as_u64().unwrap());
    assert_eq!(again["provenance"]["identical"], true, "{again}");

    // the same bits as a case that is a file and names a file beside it
    let dir = s.data.join("direct");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("body.stl"), &stl).unwrap();
    std::fs::write(dir.join("case.toml"), case("body.stl")).unwrap();
    let direct = olb_case::Case::from_file(&dir.join("case.toml")).unwrap();
    let options = olb_case::Options {
        output: Some(dir.clone()),
        ..Default::default()
    };
    direct.run(&options, &mut |_| ()).unwrap();
    let served = s
        .client
        .bytes(&format!("/api/runs/{id}/files/tetrahedron.vti"));
    let own = std::fs::read(dir.join("tetrahedron.vti")).unwrap();
    assert!(
        served.unwrap() == own,
        "an uploaded surface gives another flow"
    );

    // no other name leads to a file
    let secret = s.data.join("secret.stl");
    std::fs::write(&secret, &stl).unwrap();
    for bad in [
        "secret.stl",
        "../secret.stl",
        secret.to_str().unwrap(),
        &format!("../surfaces/{name}"),
        &name.to_uppercase(),
    ] {
        let e = send(&case(bad)).unwrap_err().to_string();
        assert!(e.contains("needs the file"), "{bad}: {e}");
    }
    std::fs::remove_dir_all(&s.data).unwrap();
}

/// Stop, continue in a new run, restart the service.
#[test]
fn runs_survive_a_stop_and_a_restart() {
    let limits = || Limits {
        threads: 1,
        ..Limits::default()
    };
    let dir = data("stop");
    let s = start(&dir, limits());
    let text = s.client.bytes("/api/cases/cavity2d").unwrap();
    // without a residual the run lasts until its end time
    let text = String::from_utf8(text)
        .unwrap()
        .replace("residual = 1e-6", "");
    let long = text.replace("max_time = 60.0", "max_time = 60000.0");
    let id = s.submit(&long, json!({ "resolution": 16 })).unwrap();
    s.until(id, |r| r["progress"]["step"].as_u64() > Some(100));
    s.client
        .post(&format!("/api/runs/{id}/stop"), &json!({}))
        .unwrap();
    let run = s.finished(id);
    assert_eq!(run["status"], "stopped", "{run}");
    let steps = run["report"]["steps"].as_u64().unwrap();

    let short = text.replace(
        "max_time = 60.0",
        &format!("max_time = {}", (steps + 500) / 100),
    );
    assert!(
        s.submit(&short, json!({ "resolution": 16, "parent": 99 }))
            .is_err()
    );
    let next = s
        .submit(&long, json!({ "resolution": 16, "parent": id }))
        .unwrap();
    s.until(next, |r| r["progress"]["step"].as_u64() > Some(steps));
    s.client
        .post(&format!("/api/runs/{next}/stop"), &json!({}))
        .unwrap();
    assert!(s.finished(next)["report"]["steps"].as_u64() > Some(steps));
    drop(s);

    let s = start(&dir, limits());
    let runs = s.client.get("/api/runs").unwrap();
    assert_eq!(runs.as_array().unwrap().len(), 2);
    assert_eq!(runs[0]["report"]["steps"], steps);
    assert_eq!(runs[1]["parent"], id);
    let third = s
        .submit(&long, json!({ "resolution": 16, "parent": next }))
        .unwrap();
    assert_eq!(third, 3);
    s.client.post("/api/runs/3/stop", &json!({})).unwrap();
    s.finished(3);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The end of the server costs no work, not even with a listener on the event stream; a
/// waiting run is over as soon as it is stopped.
#[test]
fn the_end_of_the_server_saves_the_runs() {
    use std::io::{Read, Write};
    let limits = || Limits {
        threads: 1,
        ..Limits::default()
    };
    let dir = data("end");
    let s = start(&dir, limits());
    let text = String::from_utf8(s.client.bytes("/api/cases/cavity2d").unwrap()).unwrap();
    let text = text.replace("residual = 1e-6", "");
    let long = text.replace("max_time = 60.0", "max_time = 60000.0");
    let submit = |s: &Server| s.submit(&long, json!({ "resolution": 16 })).unwrap();
    let ids = [submit(&s), submit(&s), submit(&s)];
    s.until(ids[0], |r| r["progress"]["step"].as_u64() > Some(100));
    let stopped = s
        .client
        .post(&format!("/api/runs/{}/stop", ids[1]), &json!({}));
    assert_eq!(stopped.unwrap()["status"], "stopped");

    let mut socket = std::net::TcpStream::connect(("127.0.0.1", s.client.port())).unwrap();
    write!(
        socket,
        "GET /api/events HTTP/1.1\r\nHost: localhost\r\nConnection: Upgrade\r\nUpgrade: websocket\r\n\
         Sec-WebSocket-Version: 13\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n"
    )
    .unwrap();
    let mut head = [0; 12];
    socket.read_exact(&mut head).unwrap();
    assert_eq!(&head, b"HTTP/1.1 101");
    s.end();

    // a foreign directory with a number is no run
    std::fs::create_dir(dir.join("4")).unwrap();
    let s = start(&dir, limits());
    let runs = s.client.get("/api/runs").unwrap();
    assert_eq!(runs.as_array().unwrap().len(), 3);
    assert_eq!(runs[0]["status"], "stopped");
    assert!(runs[0]["report"]["steps"].as_u64() > Some(100));
    assert!(!s.file(ids[0], "cavity2d.ckpt").is_empty());
    assert_eq!(runs[2]["status"], "stopped");

    // two services on one directory do not disturb each other
    let other = start(&dir, limits());
    assert_eq!((submit(&s), submit(&other), submit(&s)), (5, 6, 7));
    s.end();
    other.end();
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn requests_beyond_the_limits_are_refused() {
    let limits = Limits {
        memory_gib: 0.1,
        cell_updates: 1e9,
        queue: 1,
        threads: 1,
        ..Limits::default()
    };
    let s = start(&data("limits"), limits);
    let text = String::from_utf8(s.client.bytes("/api/cases/cavity2d").unwrap()).unwrap();
    let refused = |text: &str, more: Value| s.submit(text, more).unwrap_err();
    // the file cannot raise the limit of the service
    let greedy = text.replace("[run]", "[run]\nmax_memory_gib = 1000.0");
    assert!(refused(&greedy, json!({ "resolution": 100_000 })).contains("GiB"));
    assert!(refused(&text, json!({ "resolution": 400 })).contains("cell updates"));
    assert!(refused("name = 1", json!({})).contains("cannot read"));
    assert!(refused(&text, json!({ "path": "/etc" })).contains("422"));
    let bad = text.replace("name = \"cavity2d\"", "name = \"../../x\"");
    assert!(refused(&bad, json!({})).contains("name"));
    let long_name = text.replace(
        "name = \"cavity2d\"",
        &format!("name = \"{}\"", "x".repeat(300)),
    );
    assert!(refused(&long_name, json!({})).contains("100 characters"));
    let force = text.replace("max_time = 60.0", "max_time = 1e8")
        + "\n[[obstacle]]\nshape = \"sphere\"\ncenter = [0.5, 0.5, 0.0]\nradius = 0.1\n\
           [force]\nobstacle = 0\nvelocity = 1.0\narea = 0.2\n";
    let error = refused(&force, json!({ "resolution": 16 }));
    assert!(error.contains("GiB"), "{error}");

    let slow = text.replace("max_time = 60.0", "max_time = 5000.0");
    let id = s.submit(&slow, json!({ "resolution": 12 })).unwrap();
    assert!(refused(&slow, json!({ "resolution": 12 })).contains("waiting"));
    s.client
        .post(&format!("/api/runs/{id}/stop"), &json!({}))
        .unwrap();
    s.finished(id);
    let again = s.client.post(&format!("/api/runs/{id}/stop"), &json!({}));
    assert!(again.unwrap_err().to_string().contains("over already"));
    for path in [
        "/api/runs/9",
        "/api/cases/..%2FCargo",
        &format!("/api/runs/{id}/files/run.json"),
        &format!("/api/runs/{id}/files/..%2F..%2Fx"),
        &format!("/api/runs/{id}/slice?quantity=speed&axis=2&index=1"),
        "/assets/none.js",
    ] {
        assert!(s.client.bytes(path).is_err(), "{path}");
    }
    std::fs::remove_dir_all(&s.data).unwrap();
}

/// V1: planes of a flow with 256³ cells, over HTTP.
#[test]
#[ignore = "speed"]
fn planes_of_a_large_flow_come_quickly() {
    let s = start(&data("planes"), Limits::default());
    let text = String::from_utf8(s.client.bytes("/api/cases/cavity3d").unwrap()).unwrap();
    // two steps
    let text = text.replace("max_time = 40.0", "max_time = 0.0007");
    let text = text.replace("interval = 0.5", "interval = 0.0003");
    let id = s.submit(&text, json!({ "resolution": 255 })).unwrap();
    let run = s.finished(id);
    assert_eq!(run["status"], "finished", "{run}");
    let rates = [0, 1, 2].map(|axis| {
        let start = Instant::now();
        for index in 0..60 {
            let query = format!("quantity=speed&axis={axis}&index={}", 4 * index);
            let path = format!("/api/runs/{id}/slice?{query}");
            assert_eq!(s.client.bytes(&path).unwrap().len(), 24 + 4 * 256 * 256);
        }
        let rate = 60.0 / start.elapsed().as_secs_f64();
        println!("V1: axis {axis}: {rate:.0} planes per second");
        rate
    });
    assert!(rates.iter().all(|&r| r > 30.0), "{rates:?}");
    std::fs::remove_dir_all(&s.data).unwrap();
}
