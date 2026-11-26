use crate::models::{resolve_station_alias, PhysicsConfig};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::Path;

pub const EMBEDDED_TERMINATING_PROFILES_JSON: &str = include_str!("terminating_profiles.json");

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DoorKeyRule {
    #[serde(default = "default_door_key")]
    pub key: String,
    #[serde(default)]
    pub recorded_times_sec: Vec<f64>,
    #[serde(default = "default_delay_after_stop")]
    pub delay_after_stop_sec: f64,
    #[serde(default = "default_hold_duration")]
    pub hold_duration_sec: f64,
    #[serde(default = "default_tap_count")]
    pub tap_count: u32,
}

fn default_door_key() -> String {
    "t".to_string()
}
fn default_delay_after_stop() -> f64 {
    0.45
}
fn default_hold_duration() -> f64 {
    0.11
}
fn default_tap_count() -> u32 {
    1
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct KeystrokeStep {
    pub key: String,
    pub t: f64,
    pub dur: f64,
    #[serde(default)]
    pub lever_mph: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TerminatingProfile {
    pub id: u32,
    pub station: String,
    #[serde(default)]
    pub station_aliases: Vec<String>,
    #[serde(default)]
    pub platforms: Vec<String>,
    #[serde(default)]
    pub platform_label: String,
    #[serde(default)]
    pub recorded: bool,
    #[serde(default)]
    pub source_log: String,
    #[serde(default = "default_anchor")]
    pub anchor: String,
    #[serde(default = "default_entry_speed")]
    pub entry_speed_mph: f64,
    #[serde(default)]
    pub first_brake_dist_ft: f64,
    #[serde(default)]
    pub total_stop_dist_ft: f64,
    #[serde(default)]
    pub first_brake_dist_from_zero_ft: f64,
    #[serde(default)]
    pub total_stop_dist_from_zero_ft: f64,
    #[serde(default)]
    pub stop_time_sec: f64,
    #[serde(default)]
    pub door_key_rule: Option<DoorKeyRule>,
    #[serde(default)]
    pub keystrokes: Vec<KeystrokeStep>,
}

fn default_anchor() -> String {
    "unlock".to_string()
}
fn default_entry_speed() -> f64 {
    15.0
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum ProfilesFileFormat {
    List(Vec<TerminatingProfile>),
    Wrapped { profiles: Vec<TerminatingProfile> },
}

pub fn normalize_station_key(name: &str) -> String {
    let mut cleaned = String::with_capacity(name.len());
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() || ch.is_whitespace() || ch == '-' {
            cleaned.push(ch);
        } else {
            cleaned.push(' ');
        }
    }
    let collapsed: String = cleaned
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase();

    if let Some(aliased) = resolve_station_alias(&collapsed) {
        return aliased.to_lowercase();
    }
    collapsed
}

pub fn normalize_platform_token(plat_text: &str) -> String {
    let upper = plat_text.trim().to_uppercase();
    if let Some(rest) = upper.strip_prefix("PLATFORM") {
        rest.trim().to_string()
    } else {
        upper
    }
}

fn index_profiles(profiles: Vec<TerminatingProfile>, index: &mut HashMap<(String, String), TerminatingProfile>) {
    for prof in profiles {
        if !prof.recorded {
            continue;
        }
        let mut names: HashSet<String> = HashSet::new();
        let main_key = normalize_station_key(&prof.station);
        if !main_key.is_empty() {
            names.insert(main_key);
        }
        for alias in &prof.station_aliases {
            let ak = normalize_station_key(alias);
            if !ak.is_empty() {
                names.insert(ak);
            }
        }
        let plats: Vec<String> = prof
            .platforms
            .iter()
            .map(|p| normalize_platform_token(p))
            .filter(|p| !p.is_empty())
            .collect();

        for nm in &names {
            for pl in &plats {
                index.insert((nm.clone(), pl.clone()), prof.clone());
            }
        }
    }
}

pub fn load_terminating_profiles(external_path: &Path) -> HashMap<(String, String), TerminatingProfile> {
    let mut index = HashMap::new();
    match serde_json::from_str::<Vec<TerminatingProfile>>(EMBEDDED_TERMINATING_PROFILES_JSON) {
        Ok(built_in) => index_profiles(built_in, &mut index),
        Err(exc) => eprintln!("[Terminating] Warning: failed to parse built-in profiles: {exc}"),
    }

    if external_path.exists() {
        if let Ok(raw) = std::fs::read_to_string(external_path) {
            if let Ok(parsed) = serde_json::from_str::<ProfilesFileFormat>(&raw) {
                let list = match parsed {
                    ProfilesFileFormat::List(v) => v,
                    ProfilesFileFormat::Wrapped { profiles } => profiles,
                };
                index_profiles(list, &mut index);
            }
        }
    }
    index
}

pub fn scr_decel_mph_per_sec(speed_mph: f64, base: f64, slope: f64) -> f64 {
    (base + slope * speed_mph.max(0.0)).max(1.5)
}

pub fn scr_braking_distance_miles(
    speed_mph: f64,
    base: f64,
    slope: f64,
    ramp_sec: f64,
    comfort_factor: f64,
) -> f64 {
    let v = speed_mph.max(0.0);
    if v <= 0.05 {
        return 0.0;
    }
    let c = (base * comfort_factor).max(1.0);
    let k = (slope * comfort_factor).max(0.0001);
    let a_v = c + k * v;
    let d_ramp = (v * ramp_sec) / 3600.0;
    let v1 = (v - 0.5 * a_v).max(0.0);
    let d_brake = (v1 - (c / k) * (1.0 + (k * v1) / c).ln()) / (3600.0 * k);
    d_ramp + d_brake
}

pub fn compute_braking_curve_speed(
    phys: &PhysicsConfig,
    usable_dist_to_stop_miles: f64,
    current_speed_mph: f64,
    entry_cap: Option<f64>,
    comfort_factor: f64,
    deadzone_miles: f64,
) -> f64 {
    if usable_dist_to_stop_miles <= deadzone_miles {
        return 0.0;
    }
    let base = phys.brake_decel_base_mph_per_sec;
    let slope = phys.brake_decel_slope_per_mph;
    let ramp = phys.brake_ramp_up_sec;

    let mut lo = 0.0_f64;
    let mut hi = 140.0_f64;
    for _ in 0..18 {
        let mid = 0.5 * (lo + hi);
        let needed = scr_braking_distance_miles(mid, base, slope, ramp, comfort_factor);
        if needed <= usable_dist_to_stop_miles {
            lo = mid;
        } else {
            hi = mid;
        }
    }

    let full_brake_dist = scr_braking_distance_miles(current_speed_mph, base, slope, ramp, 1.0);
    if current_speed_mph > 6.0 && usable_dist_to_stop_miles <= full_brake_dist {
        lo = lo.min((current_speed_mph - 12.0).max(0.0));
    }

    match entry_cap {
        Some(cap) => lo.min(cap),
        None => lo,
    }
}

pub fn compute_station_target(
    phys: &PhysicsConfig,
    usable_dist_to_stop_miles: f64,
    current_speed_mph: f64,
    on_platform: bool,
    dist_to_platform_start_miles: f64,
    platform_entry_speed_mph: f64,
) -> f64 {
    let cap = if on_platform || dist_to_platform_start_miles <= 0.020 {
        Some(platform_entry_speed_mph)
    } else {
        None
    };
    compute_braking_curve_speed(
        phys,
        usable_dist_to_stop_miles,
        current_speed_mph,
        cap,
        0.78,
        0.0015,
    )
}