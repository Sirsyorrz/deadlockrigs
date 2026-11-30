//! Reads Deadlock replays (.dem) for the Blender add-on, on Boon's parser (MIT, LICENSE-boon.txt).
//!
//!   dlr_demo info <demo>                      -> JSON on stdout: build, map, ticks, players
//!   dlr_demo heroes <demo> <from> <to> <out> [step]  -> every hero pawn per demo tick in [from, to] (every
//!                                                      step-th tick from `from`)
//!   dlr_demo events <demo>                    -> JSON on stdout: hero kills and ability casts, by entity index
//!   dlr_demo unpack <out>                     -> a zstd replay download from stdin, unpacked to <out> (Valve's
//!                                                replay servers send zstd under a .dem.bz2 name)
//!
//! heroes file: b"DLRD", u32 version, u32 json length, JSON header, then records of HERO_RECORD (little endian):
//! i32 tick, entity, hero_id, team, lifestate, health, f32 x y z (game units), body yaw, eye pitch, eye yaw.

use std::collections::{BTreeMap, HashSet};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::process::ExitCode;

use boon_proto::proto::{CCitadelUserMessageImportantAbilityUsed, CCitadelUserMsgHeroKilled};
use prost::Message;
use serde_json::json;

const VERSION: u32 = 1;
const PAWN: &str = "CCitadelPlayerPawn";
const CONTROLLER: &str = "CCitadelPlayerController";

type Res<T> = Result<T, Box<dyn std::error::Error>>;

fn header(parser: &boon::Parser) -> Res<serde_json::Value> {
    let head = parser.file_header()?;
    let info = parser.file_info()?;
    Ok(json!({
        "build": head.build_num,
        "map": head.map_name,
        "server_start_tick": head.server_start_tick,
        "ticks": info.playback_ticks,
        "seconds": info.playback_time,
    }))
}

// The players as of the middle of the match: everyone has connected and picked a hero by then.
fn players(parser: &boon::Parser, tick: i32) -> Res<Vec<serde_json::Value>> {
    let ctx = parser.parse_to_tick(tick)?;
    let mut out = Vec::new();
    for (_, e) in ctx.entities().iter() {
        if e.class_name.as_ref() != CONTROLLER {
            continue;
        }
        let Some(s) = ctx.serializers().get(&e.class_name) else { continue };
        let pawn = e.get_handle(s.resolve_field_key("m_hHeroPawn")).map(|h| (h & 0x3fff) as i32);
        out.push(json!({
            "name": e.get_string(s.resolve_field_key("m_iszPlayerName")),
            "steam_id": e.get_u64(s.resolve_field_key("m_steamID")),
            "team": e.get_i64(s.resolve_field_key("m_iTeamNum")),
            "hero_id": e.get_i64(s.resolve_field_key("m_PlayerDataGlobal.m_nHeroID")),
            "pawn": pawn,
        }));
    }
    Ok(out)
}

fn info(path: &str) -> Res<()> {
    let parser = boon::Parser::from_file(Path::new(path))?;
    let mut head = header(&parser)?;
    let ticks = head["ticks"].as_i64().unwrap_or(0) as i32;
    head["players"] = players(&parser, (ticks / 2).max(1))?.into();
    println!("{head}");
    Ok(())
}

struct PawnKeys {
    cell: [Option<u64>; 3],
    offset: [Option<u64>; 3],
    rotation: Option<u64>,
    eyes: Option<u64>,
    hero: Option<u64>,
    team: Option<u64>,
    life: Option<u64>,
    health: Option<u64>,
}

impl PawnKeys {
    fn new(s: &boon::Serializer) -> Self {
        let origin = |f: &str| s.resolve_field_key(&format!("CBodyComponent.m_skeletonInstance.m_vecOrigin.{f}"));
        PawnKeys {
            cell: [origin("m_cellX"), origin("m_cellY"), origin("m_cellZ")],
            offset: [origin("m_vecX"), origin("m_vecY"), origin("m_vecZ")],
            rotation: s.resolve_field_key("CBodyComponent.m_skeletonInstance.m_angRotation"),
            eyes: s.resolve_field_key("m_angEyeAngles"),
            hero: s.resolve_field_key("m_CCitadelHeroComponent.m_spawnedHero.m_nHeroID"),
            team: s.resolve_field_key("m_iTeamNum"),
            life: s.resolve_field_key("m_lifeState"),
            health: s.resolve_field_key("m_iHealth"),
        }
    }
}

fn heroes(path: &str, from: i32, to: i32, step: i32, out: &str) -> Res<()> {
    let parser = boon::Parser::from_file(Path::new(path))?;
    let mut head = header(&parser)?;
    head["from"] = from.into();
    head["to"] = to.into();
    head["step"] = step.into();
    head["players"] = players(&parser, from.max(1))?.into();
    head["record"] = json!(["tick", "entity", "hero_id", "team", "lifestate", "health", "x", "y", "z", "yaw",
                            "eye_pitch", "eye_yaw"]);
    let mut file = BufWriter::new(File::create(out)?);
    let text = head.to_string();
    file.write_all(b"DLRD")?;
    file.write_all(&VERSION.to_le_bytes())?;
    file.write_all(&(text.len() as u32).to_le_bytes())?;
    file.write_all(text.as_bytes())?;

    let filter: HashSet<&str> = [PAWN].into_iter().collect();
    let mut keys: Option<PawnKeys> = None;
    let mut error: Option<std::io::Error> = None;
    parser.run_to_end_filtered(&filter, |ctx| {
        let tick = ctx.tick();
        if tick < from || tick > to || (tick - from) % step != 0 || error.is_some() {
            return;
        }
        let Some(s) = ctx.serializers().get(PAWN) else { return };
        let k = keys.get_or_insert_with(|| PawnKeys::new(s));
        let mut rows: BTreeMap<i32, Vec<u8>> = BTreeMap::new();
        for (index, e) in ctx.entities().iter() {
            if !e.active || e.class_name.as_ref() != PAWN {
                continue;
            }
            let [x, y, z] = boon::world_position(e, k.cell, k.offset);
            let rotation = e.get_qangle(k.rotation);
            let eyes = e.get_qangle(k.eyes);
            let mut row = Vec::with_capacity(48);
            for v in [tick, index, e.get_i64(k.hero) as i32, e.get_i64(k.team) as i32, e.get_i64(k.life) as i32,
                      e.get_i64(k.health) as i32] {
                row.extend_from_slice(&v.to_le_bytes());
            }
            for v in [x, y, z, rotation[1], eyes[0], eyes[1]] {
                row.extend_from_slice(&v.to_le_bytes());
            }
            rows.insert(index, row);
        }
        for row in rows.values() {
            if let Err(e) = file.write_all(row) {
                error = Some(e);
                return;
            }
        }
    })?;
    if let Some(e) = error {
        return Err(e.into());
    }
    file.flush()?;
    Ok(())
}

const HERO_KILLED: u32 = 319;
const ABILITY_USED: u32 = 365;

// Entity handles in user messages: the low 14 bits are the entity index.
fn entity(handle: Option<u32>) -> Option<u32> {
    handle.filter(|&h| h != u32::MAX).map(|h| h & 0x3fff)
}

fn events(path: &str) -> Res<()> {
    let parser = boon::Parser::from_file(Path::new(path))?;
    let wanted: HashSet<u32> = [HERO_KILLED, ABILITY_USED].into_iter().collect();
    let mut out = Vec::new();
    for e in parser.events_filtered(None, &wanted)? {
        match e.msg_type {
            HERO_KILLED => {
                let m = CCitadelUserMsgHeroKilled::decode(&e.payload[..])?;
                out.push(json!({"tick": e.tick, "kind": "kill", "victim": m.entindex_victim,
                                "attacker": m.entindex_attacker, "assisters": m.entindex_assisters}));
            }
            ABILITY_USED => {
                let m = CCitadelUserMessageImportantAbilityUsed::decode(&e.payload[..])?;
                out.push(json!({"tick": e.tick, "kind": "cast", "caster": entity(m.caster),
                                "ability": m.ability_name}));
            }
            _ => {}
        }
    }
    println!("{}", serde_json::Value::from(out));
    Ok(())
}

fn unpack(out: &str) -> Res<()> {
    let mut file = BufWriter::new(File::create(out)?);
    zstd::stream::copy_decode(std::io::stdin().lock(), &mut file)?;
    file.flush()?;
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    let result = match args.get(1).map(String::as_str) {
        Some("info") if args.len() == 3 => info(&args[2]),
        Some("events") if args.len() == 3 => events(&args[2]),
        Some("unpack") if args.len() == 3 => unpack(&args[2]),
        Some("heroes") if args.len() == 6 || args.len() == 7 => {
            let step = args.get(6).map_or(Ok(1), |s| s.parse::<i32>());
            match (args[3].parse(), args[4].parse(), step) {
                (Ok(from), Ok(to), Ok(step)) if step > 0 => heroes(&args[2], from, to, step, &args[5]),
                _ => Err("from/to/step must be tick numbers (step above 0)".into()),
            }
        }
        _ => Err("usage: dlr_demo info <demo> | dlr_demo heroes <demo> <from> <to> <out> [step] | dlr_demo events <demo> | dlr_demo unpack <out>".into()),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("dlr_demo: {e}");
            ExitCode::FAILURE
        }
    }
}
