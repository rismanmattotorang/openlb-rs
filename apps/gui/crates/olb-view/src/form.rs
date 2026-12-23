// SPDX-License-Identifier: GPL-3.0-or-later
//! The usual values of a case file as a form. The text stays the truth: a change of a value
//! changes only that value, so comments, order and everything unknown to the form survive.

use toml_edit::{Array, ArrayOfTables, DocumentMut, Item, Table, Value, value};

/// What may stand in a field.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Entry {
    /// A real number.
    Real,
    /// A whole number.
    Whole,
    /// Real numbers, separated by commas.
    Reals,
    /// One of these words.
    Word(&'static [&'static str]),
}

/// A value of the case.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Field {
    /// Table in the file.
    pub section: &'static str,
    /// Key in the table.
    pub key: &'static str,
    /// Name for people.
    pub name: &'static str,
    /// Unit, or empty.
    pub unit: &'static str,
    /// What may stand there.
    pub entry: Entry,
    /// May it be absent?
    pub optional: bool,
}

const fn field(
    [section, key, name, unit]: [&'static str; 4],
    entry: Entry,
    optional: bool,
) -> Field {
    Field {
        section,
        key,
        name,
        unit,
        entry,
        optional,
    }
}

const MODELS: &[&str] = &["bgk", "const_rho_bgk", "trt", "rlb", "smagorinsky_bgk"];
const WALLS: &[&str] = &["bounce_back", "interpolated", "local"];

/// All fields in the order of the form.
pub const FIELDS: &[Field] = &[
    field(["physics", "length", "Length", "m"], Entry::Real, false),
    field(
        ["physics", "velocity", "Velocity", "m/s"],
        Entry::Real,
        false,
    ),
    field(
        ["physics", "viscosity", "Viscosity", "m²/s"],
        Entry::Real,
        false,
    ),
    field(
        ["physics", "density", "Density", "kg/m³"],
        Entry::Real,
        true,
    ),
    field(
        ["physics", "acceleration", "Acceleration", "m/s²"],
        Entry::Reals,
        true,
    ),
    field(["domain", "size", "Domain", "m"], Entry::Reals, false),
    field(["domain", "walls", "Walls", ""], Entry::Word(WALLS), true),
    field(
        ["numerics", "resolution", "Resolution", "cells"],
        Entry::Whole,
        false,
    ),
    field(
        ["numerics", "lattice_velocity", "Lattice velocity", ""],
        Entry::Real,
        true,
    ),
    field(
        ["numerics", "relaxation_time", "Relaxation time", ""],
        Entry::Real,
        true,
    ),
    field(
        ["numerics", "collision", "Collision", ""],
        Entry::Word(MODELS),
        false,
    ),
    field(["run", "max_time", "End time", "s"], Entry::Real, false),
    field(["run", "interval", "Interval", "s"], Entry::Real, false),
    field(["run", "start_up", "Start-up time", "s"], Entry::Real, true),
    field(["run", "residual", "Residual", ""], Entry::Real, true),
];

fn parse(text: &str) -> Result<DocumentMut, String> {
    text.parse()
        .map_err(|e: toml_edit::TomlError| e.to_string())
}

/// A number as in TOML; `2` and `2.0` are both numbers.
fn show(v: &Value) -> Option<String> {
    match v {
        Value::String(s) => Some(s.value().clone()),
        Value::Integer(n) => Some(n.value().to_string()),
        // the digits of the file, not those of the binary number
        Value::Float(x) => Some(match x.as_repr().and_then(|r| r.as_raw().as_str()) {
            Some(raw) => raw.to_string(),
            None => format!("{:?}", x.value()),
        }),
        Value::Array(a) => {
            let all: Option<Vec<String>> = a.iter().map(show).collect();
            Some(all?.join(", "))
        }
        _ => None,
    }
}

/// The values of all [`FIELDS`]; `None` where the file has none. An error if the text is no
/// TOML.
pub fn read(text: &str) -> Result<Vec<Option<String>>, String> {
    let doc = parse(text)?;
    let get = |f: &Field| show(doc.get(f.section)?.get(f.key)?.as_value()?);
    Ok(FIELDS.iter().map(get).collect())
}

fn real(text: &str) -> Result<Value, String> {
    let text = text.trim();
    let bad = || format!("{text:?} is not a number");
    let v: f64 = text.parse().map_err(|_| bad())?;
    if !v.is_finite() {
        return Err(bad());
    }
    // keep how it was typed if TOML can: 1e-3 stays 1e-3
    match text.parse::<Value>() {
        Ok(v @ Value::Float(_)) => Ok(v),
        _ => Ok(v.into()),
    }
}

/// The text with another value of a field. An empty value removes an optional field.
pub fn set(text: &str, field: &Field, new: &str) -> Result<String, String> {
    let mut doc = parse(text)?;
    let new = new.trim();
    if new.is_empty() {
        if !field.optional {
            return Err(format!("{} must have a value", field.name));
        }
        if let Some(t) = doc.get_mut(field.section).and_then(Item::as_table_like_mut) {
            t.remove(field.key);
        }
        return Ok(doc.to_string());
    }
    let mut v = match field.entry {
        Entry::Real => real(new)?,
        Entry::Whole => match new.parse::<i64>() {
            Ok(n) if n > 0 => n.into(),
            _ => return Err(format!("{new:?} is not a positive whole number")),
        },
        Entry::Reals => {
            let mut all = Array::new();
            for part in new.split(',') {
                all.push(real(part)?);
            }
            // no spaces from the text of the user
            all.fmt();
            all.into()
        }
        Entry::Word(words) if words.contains(&new) => new.into(),
        Entry::Word(_) => return Err(format!("{new:?} is not possible here")),
    };
    let section = doc
        .entry(field.section)
        .or_insert(Item::Table(Table::new()));
    let Some(table) = section.as_table_like_mut() else {
        return Err(format!("{} is not a table", field.section));
    };
    match table.get_mut(field.key).and_then(Item::as_value_mut) {
        Some(old) => {
            // the comment behind the value stays
            *v.decor_mut() = old.decor().clone();
            *old = v;
        }
        None => {
            table.insert(field.key, value(v));
        }
    }
    Ok(doc.to_string())
}

/// What a surface is in a case.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    /// The flow is around it.
    Obstacle,
    /// The flow is inside it. There is one vessel at most; it replaces an earlier one.
    Vessel,
}

/// The text with a surface that the server keeps under `name`. `unit` is the length of one
/// unit of the file in m.
pub fn add_surface(
    text: &str,
    role: Role,
    name: &str,
    unit: f64,
    offset: [f64; 3],
) -> Result<String, String> {
    let mut doc = parse(text)?;
    let mut t = Table::new();
    t.insert("shape", value("stl"));
    t.insert("file", value(name));
    t.insert("unit", value(unit));
    t.insert("offset", value(offset.into_iter().collect::<Array>()));
    t.insert("curved", value(true));
    match role {
        Role::Vessel => {
            doc.insert("vessel", Item::Table(t));
        }
        Role::Obstacle => {
            let all = doc.entry("obstacle");
            let all = all.or_insert(Item::ArrayOfTables(ArrayOfTables::new()));
            let all = all.as_array_of_tables_mut();
            all.ok_or("obstacle is not a list of tables")?.push(t);
        }
    }
    Ok(doc.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEXT: &str = "# a case\nname = \"x\"\n\n[physics]\nlength = 0.1 # diameter\nvelocity = 1\nviscosity = 1e-3\n\n[numerics]\nresolution = 20\ncollision = \"trt\" # exact walls\n\n[domain]\nsize = [2.2, 0.41]\n\n[run]\nmax_time = 1.0\ninterval = 0.5\n\n[other]\nkey = [1, 2] # unknown here\n";

    fn at(key: &str) -> (usize, &'static Field) {
        let k = FIELDS.iter().position(|f| f.key == key).unwrap();
        (k, &FIELDS[k])
    }

    #[test]
    fn values_are_read_as_written() {
        let all = read(TEXT).unwrap();
        for (key, want) in [
            ("length", Some("0.1")),
            ("velocity", Some("1")),
            ("viscosity", Some("1e-3")),
            ("size", Some("2.2, 0.41")),
            ("collision", Some("trt")),
            ("density", None),
        ] {
            assert_eq!(all[at(key).0].as_deref(), want, "{key}");
        }
        assert!(read("no toml").is_err());
    }

    /// Writing what is there changes nothing, in all cases of the repository.
    #[test]
    fn the_same_values_leave_the_same_text() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../../../cases");
        let mut files = 0;
        for path in std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()) {
            if path.extension().is_none_or(|e| e != "toml") {
                continue;
            }
            files += 1;
            let text = std::fs::read_to_string(&path).unwrap();
            for (f, v) in FIELDS.iter().zip(read(&text).unwrap()) {
                let Some(v) = v else { continue };
                let new = set(&text, f, &v).unwrap();
                let again = read(&new).unwrap();
                assert_eq!(again, read(&text).unwrap(), "{path:?} {}", f.key);
                let comments = |t: &str| t.matches('#').count();
                assert_eq!(comments(&new), comments(&text), "{path:?}");
                if f.entry != Entry::Reals && f.entry != Entry::Real {
                    assert_eq!(new, text, "{path:?} {}", f.key);
                }
            }
        }
        assert!(files >= 10);
    }

    #[test]
    fn a_change_changes_one_line() {
        let new = set(TEXT, at("length").1, "2e-1").unwrap();
        assert_eq!(new, TEXT.replace("0.1 #", "2e-1 #"));
        let new = set(TEXT, at("collision").1, "bgk").unwrap();
        assert_eq!(new, TEXT.replace("\"trt\"", "\"bgk\""));
        // absent, then present, then absent
        let with = set(TEXT, at("density").1, "998").unwrap();
        assert_eq!(
            read(&with).unwrap()[at("density").0].as_deref(),
            Some("998.0")
        );
        assert_eq!(set(&with, at("density").1, " ").unwrap(), TEXT);
        for (key, bad) in [
            ("length", ""),
            ("length", "a"),
            ("length", "nan"),
            ("size", "1, x"),
            ("resolution", "0"),
            ("resolution", "2.5"),
            ("collision", "\"\nx = 1"),
        ] {
            assert!(set(TEXT, at(key).1, bad).is_err(), "{key} {bad}");
        }
    }

    #[test]
    fn surfaces_are_added() {
        let one = add_surface(TEXT, Role::Obstacle, "a.stl", 1e-3, [0.0; 3]).unwrap();
        let two = add_surface(&one, Role::Obstacle, "b.stl", 1.0, [1.0, 0.0, 0.0]).unwrap();
        assert!(two.starts_with(TEXT));
        assert_eq!(two.matches("[[obstacle]]").count(), 2);
        let v = add_surface(&two, Role::Vessel, "c.stl", 1.0, [0.0; 3]).unwrap();
        let v = add_surface(&v, Role::Vessel, "d.stl", 1.0, [0.0; 3]).unwrap();
        assert!(!v.contains("c.stl") && v.contains("d.stl"));
        assert_eq!(v.matches("[vessel]").count(), 1);
        assert!(read(&v).is_ok());
    }
}
