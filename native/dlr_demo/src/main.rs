//! Reads Deadlock replays (.dem) for the Blender add-on, on Boon's parser (MIT, LICENSE-boon.txt).
//!
//!   dlr_demo info <demo>                      -> JSON on stdout: build, map, ticks, players
//!   dlr_demo heroes <demo> <from> <to> <out> [step]  -> every hero pawn per demo tick in [from, to] (every
//!                                                      step-th tick from `from`)
//!   dlr_demo events <demo>                    -> JSON on stdout: hero kills and ability casts, by entity index
//!   dlr_demo unpack <out>                     -> a zstd replay download from stdin, unpacked to <out> (Valve's
//!                                                replay servers send zstd under a .dem.bz2 name)
//!
//!   dlr_demo poses <demo> <from> <to> <out> [heroes npcs radius]
//!                                             -> every animated entity's network pose state per demo tick in
//!                                                [from, to] (heroes and NPCs that run an AnimGraph2), plus the
//!                                                animation string tables. heroes: pawn indices (a,b,..), all or
//!                                                none; npcs: NPC classes, all or none; radius: NPCs only if they
//!                                                come this near (game units) a picked hero, 0 anywhere
//!   dlr_demo dump <demo> <tick> <class> <field>  -> the string tables, and the fields (names containing <field>) of
//!                                                the first entity of each class containing <class>, at a tick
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
            "model": pawn.and_then(|i| ctx.entities().get(i)).and_then(|p| {
                let ps = ctx.serializers().get(&p.class_name)?;
                p.get_u64(ps.resolve_field_key("CBodyComponent.m_skeletonInstance.m_modelState.m_hModel"))
            }),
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

const PARTICLE_MANAGER: u32 = 145;

fn vector(v: &Option<boon_proto::proto::CMsgVector>) -> Option<[f32; 3]> {
    v.as_ref().map(|v| [v.x.unwrap_or(0.0), v.y.unwrap_or(0.0), v.z.unwrap_or(0.0)])
}

// The particle systems the server made in [from, to] (and ones made before `from` still alive then): per system its
// effect hash (MurmurHash64B of the vpcf path, seed 0xEDABCDEF), create/end ticks, what control point 0 is attached
// to, and every later control point change as [tick, kind, ...] (ent: entity, attach type, attachment, fallback
// position, offset; transform: position, quaternion xyzw; fallback / offset: position).
fn effects(path: &str, from: i32, to: i32) -> Res<()> {
    use boon_proto::proto::CUserMsgParticleManager;
    use boon_proto::proto::ParticleMessage as P;
    let parser = boon::Parser::from_file(Path::new(path))?;
    let wanted: HashSet<u32> = [PARTICLE_MANAGER].into_iter().collect();
    let mut live: BTreeMap<u32, serde_json::Value> = BTreeMap::new();
    let mut out = Vec::new();
    let finish = |sys: serde_json::Value, out: &mut Vec<serde_json::Value>| {
        if sys["end"].as_i64().is_none_or(|end| end >= from as i64) {
            out.push(sys);
        }
    };
    for e in parser.events_filtered(Some(to), &wanted)? {
        let m = CUserMsgParticleManager::decode(&e.payload[..])?;
        let Some(index) = m.index else { continue };
        let kind = m.r#type.and_then(|t| P::try_from(t).ok());
        let tick = e.tick;
        match kind {
            Some(P::GameParticleManagerEventCreate) => {
                let Some(c) = m.create_particle else { continue };
                if let Some(old) = live.remove(&index) {
                    finish(old, &mut out);
                }
                live.insert(index, json!({
                    "index": index, "hash": c.particle_name_index.unwrap_or(0).to_string(), "tick": tick,
                    "end": null, "attach": c.attach_type, "entity": entity(c.entity_handle),
                    "modifiers": entity(c.entity_handle_for_modifiers), "endcap": c.endcap_time, "cps": [],
                }));
            }
            Some(P::GameParticleManagerEventDestroyInvolving) | Some(P::GameParticleManagerEventDestroyNamed) => {
                // every system on an entity (of one effect, for Named): ones a buff or a death takes away
                let (target, hash, immediate) = if let Some(d) = m.destroy_particle_involving {
                    (entity(d.entity_handle), None, d.destroy_immediately.unwrap_or(false))
                } else if let Some(d) = m.destroy_particle_named {
                    (entity(d.entity_handle), d.particle_name_index.map(|h| h.to_string()),
                     d.destroy_immediately.unwrap_or(false))
                } else {
                    continue;
                };
                let Some(target) = target else { continue };
                let gone: Vec<u32> = live.iter().filter(|(_, sys)| {
                    hash.as_ref().is_none_or(|h| sys["hash"].as_str() == Some(h.as_str()))
                        && (sys["entity"].as_u64() == Some(target as u64)
                            || sys["cps"].as_array().unwrap().iter()
                                .any(|r| r[1] == "ent" && r[3].as_u64() == Some(target as u64)))
                }).map(|(&i, _)| i).collect();
                for i in gone {
                    let mut sys = live.remove(&i).unwrap();
                    sys["end"] = json!(tick);
                    sys["immediate"] = json!(immediate);
                    sys["released"] = json!(false);
                    finish(sys, &mut out);
                }
            }
            Some(P::GameParticleManagerEventDestroy) | Some(P::GameParticleManagerEventRelease) => {
                let immediate = m.destroy_particle.and_then(|d| d.destroy_immediately).unwrap_or(false);
                if let Some(mut sys) = live.remove(&index) {
                    sys["end"] = json!(tick);
                    sys["immediate"] = json!(immediate);
                    sys["released"] = json!(kind == Some(P::GameParticleManagerEventRelease));
                    finish(sys, &mut out);
                }
            }
            _ => {
                let Some(sys) = live.get_mut(&index) else { continue };
                let row = if let Some(u) = m.update_particle_ent {
                    json!([tick, "ent", u.control_point, entity(u.entity_handle), u.attach_type, u.attachment,
                           vector(&u.fallback_position), vector(&u.offset_position)])
                } else if let Some(u) = m.update_particle_transform {
                    let q = u.orientation.map(|q| [q.x.unwrap_or(0.0), q.y.unwrap_or(0.0), q.z.unwrap_or(0.0),
                                                   q.w.unwrap_or(1.0)]);
                    json!([tick, "transform", u.control_point, vector(&u.position), q])
                } else if let Some(u) = m.update_particle {
                    json!([tick, "position", u.control_point, vector(&u.position)])
                } else if let Some(u) = m.update_particle_fallback {
                    json!([tick, "fallback", u.control_point, vector(&u.position)])
                } else if let Some(u) = m.update_particle_offset {
                    json!([tick, "offset", u.control_point, vector(&u.origin_offset)])
                } else if let Some(u) = m.update_particle_fwd {
                    json!([tick, "forward", u.control_point, vector(&u.forward)])
                } else if let Some(u) = m.update_particle_should_draw {
                    json!([tick, "draw", u.should_draw])
                } else if let Some(u) = m.particle_skip_to_time {
                    json!([tick, "skip", u.skip_to_time])
                } else {
                    json!([tick, format!("{kind:?}")])
                };
                sys["cps"].as_array_mut().unwrap().push(row);
            }
        }
    }
    for sys in live.into_values() {
        finish(sys, &mut out);
    }
    out.retain(|s| s["tick"].as_i64().unwrap_or(0) <= to as i64);
    println!("{}", serde_json::Value::from(out));
    Ok(())
}

const FIRE_BULLETS: u32 = 450;
const BULLET_IMPACT: u32 = 461;
const BULLET_HIT: u32 = 323;

// Shots fired in [from, to] (GE_FireBullets: eye origin, angles, shooter, shot id, range/speed overrides, tracer
// override hashes) and what they hit (BulletHit: shot id, entity; GE_BulletImpact: where).
fn bullets(path: &str, from: i32, to: i32) -> Res<()> {
    use boon_proto::proto::{CCitadelUserMessageBulletHit, CMsgBulletImpact, CMsgFireBullets};
    let parser = boon::Parser::from_file(Path::new(path))?;
    let wanted: HashSet<u32> = [FIRE_BULLETS, BULLET_IMPACT, BULLET_HIT].into_iter().collect();
    let (mut shots, mut hits, mut impacts) = (Vec::new(), Vec::new(), Vec::new());
    for e in parser.events_filtered(Some(to), &wanted)? {
        if e.tick < from {
            continue;
        }
        match e.msg_type {
            FIRE_BULLETS => {
                let m = CMsgFireBullets::decode(&e.payload[..])?;
                let angles = m.angles.as_ref().map(|a| [a.x.unwrap_or(0.0), a.y.unwrap_or(0.0), a.z.unwrap_or(0.0)]);
                let tracers: Vec<String> = m.tracer_replacement.iter().chain(m.tracer_additional.iter())
                    .filter_map(|t| t.tracer_resource_id.map(|h| h.to_string())).collect();
                shots.push(json!({
                    "tick": e.tick, "origin": vector(&m.origin), "angles": angles,
                    "shooter": m.shooter_entity.map(|h| h & 0x3fff), "ability": m.ability.map(|h| h & 0x3fff),
                    "shot": m.shot_id, "speed": m.bullet_speed_override, "range": m.max_range,
                    "target": vector(&m.target_pos), "tracers": tracers, "count": m.bullets_override,
                    "gun": m.fired_from_gun, "muzzle": m.muzzle_number, "weapon": m.weapon_info_id,
                }));
            }
            BULLET_HIT => {
                let m = CCitadelUserMessageBulletHit::decode(&e.payload[..])?;
                hits.push(json!({"tick": e.tick, "shot": m.shotid, "pellet": m.pellet,
                                 "entity": m.hit_entindex.map(|h| h & 0x3fff)}));
            }
            _ => {
                let m = CMsgBulletImpact::decode(&e.payload[..])?;
                impacts.push(json!({"tick": e.tick, "start": vector(&m.trace_start), "at": vector(&m.impact_origin)}));
            }
        }
    }
    println!("{}", json!({"shots": shots, "hits": hits, "impacts": impacts}));
    Ok(())
}

fn unpack(out: &str) -> Res<()> {
    let mut file = BufWriter::new(File::create(out)?);
    zstd::stream::copy_decode(std::io::stdin().lock(), &mut file)?;
    file.flush()?;
    Ok(())
}

fn value_text(v: &boon::FieldValue) -> String {
    match v {
        boon::FieldValue::String(b) => match std::str::from_utf8(b) {
            Ok(t) if t.chars().all(|c| !c.is_control()) => format!("{t:?}"),
            _ => format!("bytes[{}] {}", b.len(), b.iter().map(|x| format!("{x:02x}")).collect::<String>()),
        },
        other => format!("{other:?}"),
    }
}

const DUMP_BYTES: usize = 100000;

const POSES_VERSION: u32 = 1;
const SKEL: &str = "CBodyComponent.m_skeletonInstance.";
const ANIM: &str = "CBodyComponent.m_animationController.";
const RECIPE_SLOTS: usize = 32;
const NO_TOPOLOGY: u16 = u16::MAX;
const GONE: u16 = u16::MAX - 1;

struct PoseKeys {
    cell: [Option<u64>; 3],
    offset: [Option<u64>; 3],
    rotation: Option<u64>,
    scale: Option<u64>,
    model: Option<u64>,
    mesh_groups: Option<u64>,
    hero: Option<u64>,
    team: Option<u64>,
    life: Option<u64>,
    health: Option<u64>,
    graph: Option<u64>,
    graph_iteration: Option<u64>,
    context_iteration: Option<u64>,
    version: Option<u64>,
    slot: Option<u64>,
    topology: Vec<Option<u64>>,
    length: Option<u64>,
    bytes: Vec<Option<u64>>,
}

impl PoseKeys {
    fn new(s: &boon::Serializer) -> Self {
        let skel = |f: &str| s.resolve_field_key(&format!("{SKEL}{f}"));
        let anim = |f: &str| s.resolve_field_key(&format!("{ANIM}{f}"));
        PoseKeys {
            cell: [skel("m_vecOrigin.m_cellX"), skel("m_vecOrigin.m_cellY"), skel("m_vecOrigin.m_cellZ")],
            offset: [skel("m_vecOrigin.m_vecX"), skel("m_vecOrigin.m_vecY"), skel("m_vecOrigin.m_vecZ")],
            rotation: skel("m_angRotation"),
            scale: skel("m_flScale"),
            model: skel("m_modelState.m_hModel"),
            mesh_groups: skel("m_modelState.m_MeshGroupMask"),
            hero: s.resolve_field_key("m_CCitadelHeroComponent.m_spawnedHero.m_nHeroID"),
            team: s.resolve_field_key("m_iTeamNum"),
            life: s.resolve_field_key("m_lifeState"),
            health: s.resolve_field_key("m_iHealth"),
            graph: anim("m_primaryGraphId"),
            graph_iteration: anim("m_nServerGraphInstanceIteration"),
            context_iteration: anim("m_nServerSerializationContextIteration"),
            version: anim("m_nSerializePoseRecipeVersionAG2"),
            slot: anim("m_nSerializePoseRecipeAG2ActiveSlot"),
            topology: (0..RECIPE_SLOTS)
                .map(|i| anim(&format!("m_SerializePoseRecipeAG2Slots.{i}.m_topology")))
                .collect(),
            length: anim("m_SerializePoseRecipeAG2Dynamic"),
            bytes: Vec::new(),
        }
    }

    fn recipe(&mut self, s: &boon::Serializer, e: &boon::Entity) -> Vec<u8> {
        let length = e.get_i64(self.length).max(0) as usize;
        while self.bytes.len() < length {
            let i = self.bytes.len();
            self.bytes.push(s.resolve_field_key(&format!("{ANIM}m_SerializePoseRecipeAG2Dynamic.{i}")));
        }
        self.bytes[..length].iter().map(|k| e.get_i64(*k) as u8).collect()
    }
}

// Writes POSES_VERSION files: b"DLRA", u32 version, u32 json length, JSON header (build, server_start_tick,
// classes, topologies as hex, string table writes), then one record per entity per tick where anything changed:
// i32 tick, entity, u32 serial, u16 class, u16 topology (NO_TOPOLOGY: none), i32 hero_id, team, lifestate, health,
// i32 recipe version, f32 x y z (game units), pitch yaw roll, scale, u64 model, graph, mesh group mask,
// u32 graph iteration, context iteration, u16 recipe length, recipe bytes. A recipe's first 4 bytes are the server
// tick it was made on: server tick = demo tick + server_start_tick, so older ones are held poses.
/// Which entities a poses file holds: heroes by pawn index (None: all), NPC classes (None: all), and NPCs only
/// if they come within `radius` game units of a picked hero at some tick of the range (0: anywhere).
struct Pick {
    heroes: Option<HashSet<i32>>,
    npcs: Option<HashSet<String>>,
    radius: f32,
}

impl Pick {
    fn parse(heroes: &str, npcs: &str, radius: &str) -> Res<Self> {
        let heroes = match heroes {
            "all" => None,
            "" | "none" => Some(HashSet::new()),
            list => Some(list.split(',').map(str::parse).collect::<Result<_, _>>()
                .map_err(|_| "heroes must be pawn indices, all or none")?),
        };
        let npcs = match npcs {
            "all" => None,
            "" | "none" => Some(HashSet::new()),
            list => Some(list.split(',').map(String::from).collect()),
        };
        let radius: f32 = radius.parse().map_err(|_| "radius must be a number (game units)")?;
        Ok(Pick { heroes, npcs, radius })
    }

    fn all() -> Self {
        Pick { heroes: None, npcs: None, radius: 0.0 }
    }
}

fn poses(path: &str, from: i32, to: i32, out: &str, pick: &Pick) -> Res<()> {
    let parser = boon::Parser::from_file(Path::new(path))?;
    let mut head = header(&parser)?;
    head["from"] = from.into();
    head["to"] = to.into();
    let classes: Vec<String> = parser.parse_class_info()?.classes().iter()
        .map(|c| c.network_name.to_string())
        .filter(|n| n == PAWN || (n.starts_with("CNPC_") && pick.npcs.as_ref().is_none_or(|l| l.contains(n))))
        .collect();
    let filter: HashSet<&str> = classes.iter().map(String::as_str).collect();
    let class_index: BTreeMap<&str, u16> = classes.iter().enumerate().map(|(i, n)| (n.as_str(), i as u16)).collect();

    let mut keys: BTreeMap<String, PoseKeys> = BTreeMap::new();
    let mut topologies: Vec<Vec<u8>> = Vec::new();
    let mut topology_index: BTreeMap<Vec<u8>, u16> = BTreeMap::new();
    let mut tables: Vec<serde_json::Value> = Vec::new();
    let mut tables_seen = false;
    let mut last: BTreeMap<i32, Vec<u8>> = BTreeMap::new();
    let mut present: HashSet<i32> = HashSet::new();
    let mut body: Vec<u8> = Vec::new();
    // NPC records wait here until the range ends: whether one came near a picked hero is known only then
    let mut held: BTreeMap<(i32, u32), (Vec<u8>, bool)> = BTreeMap::new();
    let radius_sq = pick.radius * pick.radius;
    let mut error: Option<String> = None;
    let emit = |held: &mut BTreeMap<(i32, u32), (Vec<u8>, bool)>, body: &mut Vec<u8>, tick: i32, index: i32,
                    hero: bool, row: &[u8], near: bool| {
        let serial = u32::from_le_bytes(row[..4].try_into().unwrap());
        let out = if hero || radius_sq == 0.0 {
            body
        } else {
            let entry = held.entry((index, serial)).or_default();
            entry.1 |= near;
            &mut entry.0
        };
        out.extend_from_slice(&tick.to_le_bytes());
        out.extend_from_slice(&index.to_le_bytes());
        out.extend_from_slice(row);
    };
    // From signon: a full packet's string table snapshot leaves out the names of entries added after the
    // match started (141782555 tick 34561: AnimAssetData 46..80 unnamed), and graphs are found by name.
    parser.decode_segment(None, to, &filter, |ctx| {
        let tick = ctx.tick();
        if tick > to || error.is_some() {
            return;
        }
        for t in ctx.string_tables().tables() {
            if !t.name().starts_with("Anim") {
                continue;
            }
            let indices: Vec<usize> = if tables_seen { t.dirty_indices().to_vec() } else { (0..t.entries().len()).collect() };
            for i in indices {
                let Some(e) = t.get(i) else { continue };
                let data = e.user_data.as_deref().unwrap_or(&[]);
                tables.push(json!({"tick": tick, "table": t.name(), "index": i, "name": e.string,
                                   "data": data.iter().map(|x| format!("{x:02x}")).collect::<String>()}));
            }
        }
        tables_seen = true;
        if tick < from {
            return;
        }
        let picked = |index: i32| pick.heroes.as_ref().is_none_or(|h| h.contains(&index));
        let mut heroes_at: Vec<[f32; 3]> = Vec::new();
        for (index, e) in ctx.entities().iter() {
            if e.active && e.class_name.as_ref() == PAWN && picked(index) {
                let Some(s) = ctx.serializers().get(&e.class_name) else { continue };
                let k = keys.entry(e.class_name.to_string()).or_insert_with(|| PoseKeys::new(s));
                heroes_at.push(boon::world_position(e, k.cell, k.offset));
            }
        }
        let mut seen: HashSet<i32> = HashSet::new();
        for (index, e) in ctx.entities().iter() {
            let Some(&class) = class_index.get(e.class_name.as_ref()) else { continue };
            let hero = e.class_name.as_ref() == PAWN;
            if hero && !picked(index) {
                continue;
            }
            let Some(s) = ctx.serializers().get(&e.class_name) else { continue };
            let k = keys.entry(e.class_name.to_string()).or_insert_with(|| PoseKeys::new(s));
            if !e.active || e.get_i64(k.graph) == 0 {
                continue;
            }
            seen.insert(index);
            let slot = e.get_i64(k.slot);
            let topology = usize::try_from(slot).ok()
                .and_then(|i| k.topology.get(i).copied().flatten())
                .and_then(|key| e.get_bytes(Some(key)))
                .map(|b| {
                    let next = topology_index.len() as u16;
                    *topology_index.entry(b.to_vec()).or_insert_with(|| {
                        topologies.push(b.to_vec());
                        next
                    })
                })
                .unwrap_or(NO_TOPOLOGY);
            let recipe = k.recipe(s, e);
            let [x, y, z] = boon::world_position(e, k.cell, k.offset);
            let near = heroes_at.iter()
                .any(|p| (p[0] - x).powi(2) + (p[1] - y).powi(2) + (p[2] - z).powi(2) <= radius_sq);
            let [pitch, yaw, roll] = e.get_qangle(k.rotation);
            let scale = if k.scale.is_some() { e.get_f32(k.scale) } else { 1.0 };
            let mut row = Vec::with_capacity(96 + recipe.len());
            row.extend_from_slice(&e.serial.to_le_bytes());
            row.extend_from_slice(&class.to_le_bytes());
            row.extend_from_slice(&topology.to_le_bytes());
            for v in [e.get_i64(k.hero), e.get_i64(k.team), e.get_i64(k.life), e.get_i64(k.health),
                      e.get_i64(k.version)] {
                row.extend_from_slice(&(v as i32).to_le_bytes());
            }
            for v in [x, y, z, pitch, yaw, roll, scale] {
                row.extend_from_slice(&v.to_le_bytes());
            }
            for v in [e.get_u64(k.model), e.get_u64(k.graph), e.get_u64(k.mesh_groups)] {
                row.extend_from_slice(&v.unwrap_or(0).to_le_bytes());
            }
            for v in [e.get_i64(k.graph_iteration), e.get_i64(k.context_iteration)] {
                row.extend_from_slice(&(v as u32).to_le_bytes());
            }
            if recipe.len() > u16::MAX as usize {
                error = Some(format!("entity {index}: recipe of {} bytes", recipe.len()));
                return;
            }
            row.extend_from_slice(&(recipe.len() as u16).to_le_bytes());
            row.extend_from_slice(&recipe);
            if last.get(&index) == Some(&row) {
                if near && !hero && radius_sq > 0.0 {
                    if let Some(entry) = held.get_mut(&(index, e.serial)) {
                        entry.1 = true;
                    }
                }
                continue;
            }
            emit(&mut held, &mut body, tick, index, hero, &row, near);
            last.insert(index, row);
        }
        for index in present.difference(&seen) {
            if let Some(row) = last.remove(index) {
                let hero = classes[u16::from_le_bytes([row[4], row[5]]) as usize] == PAWN;
                let mut gone = row[..6].to_vec();
                gone.extend_from_slice(&GONE.to_le_bytes());
                gone.extend_from_slice(&row[8..]);
                emit(&mut held, &mut body, tick, *index, hero, &gone, false);
            }
        }
        present = seen;
    })?;
    if let Some(e) = error {
        return Err(e.into());
    }
    for (rows, near) in held.values() {
        if *near {
            body.extend_from_slice(rows);
        }
    }
    head["classes"] = classes.into();
    head["topologies"] = topologies.iter()
        .map(|b| b.iter().map(|x| format!("{x:02x}")).collect::<String>()).collect::<Vec<_>>().into();
    head["tables"] = tables.into();
    let text = head.to_string();
    let mut file = BufWriter::new(File::create(out)?);
    file.write_all(b"DLRA")?;
    file.write_all(&POSES_VERSION.to_le_bytes())?;
    file.write_all(&(text.len() as u32).to_le_bytes())?;
    file.write_all(text.as_bytes())?;
    file.write_all(&body)?;
    file.flush()?;
    Ok(())
}

// Field and string table survey at one tick, for finding what the demo networks.
fn dump(path: &str, tick: i32, class: &str, field: &str) -> Res<()> {
    let parser = boon::Parser::from_file(Path::new(path))?;
    let ctx = parser.parse_to_tick(tick)?;
    println!("tick {}", ctx.tick());
    for t in ctx.string_tables().tables() {
        println!("table {} entries {}", t.name(), t.entries().len());
        if t.name().starts_with("Anim") {
            for (i, e) in t.entries().iter().enumerate() {
                let data = e.user_data.as_deref().unwrap_or(&[]);
                let head: String = data.iter().take(DUMP_BYTES).map(|x| format!("{x:02x}")).collect();
                println!("  {i} {:?} data[{}] {head}", e.string, data.len());
            }
        }
    }
    let mut shown = HashSet::new();
    for (index, e) in ctx.entities().iter() {
        // a number picks that entity, text the first entity of each class containing it
        let wanted = match class.parse::<i32>() {
            Ok(i) => index == i,
            Err(_) => e.class_name.contains(class) && shown.insert(e.class_name.to_string()),
        };
        if !wanted {
            continue;
        }
        let Some(s) = ctx.serializers().get(&e.class_name) else { continue };
        println!("entity {index} {} active {}", e.class_name, e.active);
        let mut rows: Vec<(String, String)> = e.fields.iter()
            .filter_map(|(k, v)| s.field_name_for_key(*k).map(|n| (n, value_text(v))))
            .filter(|(n, _)| n.contains(field))
            .collect();
        rows.sort();
        for (n, v) in rows {
            println!("  {n} = {v}");
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    let result = match args.get(1).map(String::as_str) {
        Some("info") if args.len() == 3 => info(&args[2]),
        Some("events") if args.len() == 3 => events(&args[2]),
        Some("unpack") if args.len() == 3 => unpack(&args[2]),
        Some("bullets") if args.len() == 5 => match (args[3].parse(), args[4].parse()) {
            (Ok(from), Ok(to)) => bullets(&args[2], from, to),
            _ => Err("from/to must be tick numbers".into()),
        },
        Some("effects") if args.len() == 5 => match (args[3].parse(), args[4].parse()) {
            (Ok(from), Ok(to)) => effects(&args[2], from, to),
            _ => Err("from/to must be tick numbers".into()),
        },
        Some("poses") if args.len() == 6 || args.len() == 9 => match (args[3].parse(), args[4].parse()) {
            (Ok(from), Ok(to)) if from <= to => {
                let pick = if args.len() == 9 { Pick::parse(&args[6], &args[7], &args[8]) } else { Ok(Pick::all()) };
                pick.and_then(|p| poses(&args[2], from, to, &args[5], &p))
            }
            _ => Err("from/to must be tick numbers, from <= to".into()),
        },
        Some("dump") if args.len() == 6 => match args[3].parse() {
            Ok(tick) => dump(&args[2], tick, &args[4], &args[5]),
            Err(_) => Err("tick must be a number".into()),
        },
        Some("heroes") if args.len() == 6 || args.len() == 7 => {
            let step = args.get(6).map_or(Ok(1), |s| s.parse::<i32>());
            match (args[3].parse(), args[4].parse(), step) {
                (Ok(from), Ok(to), Ok(step)) if step > 0 => heroes(&args[2], from, to, step, &args[5]),
                _ => Err("from/to/step must be tick numbers (step above 0)".into()),
            }
        }
        _ => Err("usage: dlr_demo info <demo> | heroes <demo> <from> <to> <out> [step] | poses <demo> <from> <to> <out> [heroes npcs radius] | events <demo> | unpack <out> | effects <demo> <from> <to> | bullets <demo> <from> <to> | dump <demo> <tick> <class> <field>".into()),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("dlr_demo: {e}");
            ExitCode::FAILURE
        }
    }
}
