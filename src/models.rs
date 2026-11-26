use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::PathBuf;

pub const STATUS_WINDOW_TITLE: &str = "SCR Driver";

pub const SPEED_OVERRIDE_PRESETS: [u32; 10] = [15, 30, 45, 50, 60, 75, 90, 100, 110, 125];
pub const WAIT_AT_STATION_PRESETS: [u32; 5] = [30, 60, 90, 120, 180];

pub const SCR_STATIONS: &[&str] = &[
    "Airport Central",
    "Airport Parkway",
    "Airport Terminal 1",
    "Airport Terminal 2",
    "Airport Terminal 3",
    "Airport West",
    "Angel Pass",
    "Ashlan Park",
    "Barton",
    "Beaulieu Park",
    "Beechley",
    "Benton",
    "Benton Bridge",
    "Berrily",
    "Bodin",
    "Cambridge Street Parkway",
    "City Hospital",
    "Connolly",
    "Coxly",
    "Coxly Newtown",
    "East Berrily",
    "Eden Quay",
    "Edgemead",
    "Elsemere Junction",
    "Elsemere Pond",
    "Esterfield",
    "Faraday Road",
    "Farleigh",
    "Faymere",
    "Financial Quarter",
    "Four Ways",
    "Greenslade",
    "Hampton Hargate",
    "Hemdon Park",
    "Houghton Rake",
    "James Street",
    "Leighton City",
    "Leighton Stepford Road",
    "Leighton West",
    "Llyn-by-the-Sea",
    "Millcastle",
    "Millcastle Racecourse",
    "Morganstown",
    "Morganstown Docks",
    "New Harrow",
    "Newry",
    "Newry Harbour",
    "Northshore",
    "Port Benton",
    "Rayleigh Bay",
    "Rocket Parade",
    "Rosedale Village",
    "St Helens Bridge",
    "Starry Loch",
    "Stepford Airport Central",
    "Stepford Airport Parkway",
    "Stepford Bay",
    "Stepford Central",
    "Stepford East",
    "Stepford High Street",
    "Stepford UFC",
    "Stepford Victoria",
    "Terminal 1",
    "Terminal 2",
    "Terminal 3",
    "Upper Staploe",
    "Water Newton",
    "West Benton",
    "Westercoast",
    "Westwyvern",
    "Whitefield",
    "Whitefield Lido",
    "Whitney Green",
    "Willowfield",
    "Woodhead Lane",
];

pub fn resolve_station_alias(cleaned_lower: &str) -> Option<&'static str> {
    match cleaned_lower {
        "leighton step rd"
        | "leighton step ra"
        | "leighton step"
        | "leighton stepford rd" => Some("Leighton Stepford Road"),
        "terminal 2" | "terminal2" | "stepford airport terminal 2" => Some("Airport Terminal 2"),
        "terminal 3" | "terminal3" | "stepford airport terminal 3" => Some("Airport Terminal 3"),
        "llyn by the sea"
        | "llyn-by-the-sea"
        | "liyn-by-the-sea"
        | "llyn-by-the"
        | "llyn by the" => Some("Llyn-by-the-Sea"),
        "stepfrod central" => Some("Stepford Central"),
        "conolly" => Some("Connolly"),
        "newry hbr" | "newry harbor" => Some("Newry Harbour"),
        _ => None,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SignalAspect {
    Green,
    ShuntClear,
    DoubleYellow,
    SingleYellow,
    Red,
    Unknown,
}

impl SignalAspect {
    pub fn as_str(&self) -> &'static str {
        match self {
            SignalAspect::Green => "GREEN",
            SignalAspect::ShuntClear => "SHUNT_CLEAR",
            SignalAspect::DoubleYellow => "DOUBLE_YELLOW",
            SignalAspect::SingleYellow => "SINGLE_YELLOW",
            SignalAspect::Red => "RED",
            SignalAspect::Unknown => "UNKNOWN",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DispatchCue {
    None,
    OpenDoors,
    Boarding,
    CloseDoors,
    ReadyDepart,
}

impl DispatchCue {
    pub fn as_str(&self) -> &'static str {
        match self {
            DispatchCue::None => "NONE",
            DispatchCue::OpenDoors => "OPEN_DOORS",
            DispatchCue::Boarding => "BOARDING",
            DispatchCue::CloseDoors => "CLOSE_DOORS",
            DispatchCue::ReadyDepart => "READY_DEPART",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DriveState {
    Paused,
    FocusWait,
    StartingTrain,
    Cruising,
    ApproachingStation,
    Terminating,
    NextLegWait,
    SignalHold,
    StationDwell,
    Departing,
}

impl DriveState {
    pub fn as_str(&self) -> &'static str {
        match self {
            DriveState::Paused => "PAUSED",
            DriveState::FocusWait => "FOCUS_WAIT",
            DriveState::StartingTrain => "STARTING_TRAIN",
            DriveState::Cruising => "CRUISING",
            DriveState::ApproachingStation => "APPROACHING_STATION",
            DriveState::Terminating => "TERMINATING",
            DriveState::NextLegWait => "NEXT_LEG_WAIT",
            DriveState::SignalHold => "SIGNAL_HOLD",
            DriveState::StationDwell => "STATION_DWELL",
            DriveState::Departing => "DEPARTING",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TrackViewMode {
    Line,
    StationRailway,
    RedRailway,
}

#[derive(Debug, Clone)]
pub struct SharedTelemetry {
    // 60 Hz Fast Reflex Thread
    pub aws_active: bool,
    pub signal: SignalAspect,
    pub green_set_mph: Option<f64>,
    pub red_limit_mph: Option<f64>,
    pub blue_needle_mph: Option<f64>,
    pub purple_engine: bool,
    pub purple_pantograph: bool,
    pub purple_battery: bool,
    pub startup_eng_solid_bw: bool,
    pub startup_pan_solid_bw: bool,
    pub startup_bat_solid_bw: bool,
    pub startup_eng_breathing: bool,
    pub startup_pan_breathing: bool,
    pub startup_bat_breathing: bool,
    pub startup_eng_greyed: bool,
    pub startup_pan_greyed: bool,
    pub startup_bat_greyed: bool,
    pub doors_open_glow: bool,
    pub doors_close_blue_glow: bool,
    pub doors_yellow_orange_flash: bool,
    pub doors_icon_glow: bool,
    pub dispatch_bar_visible: bool,
    pub buffer_warning_count: usize,
    pub buffer_stick_scale: Option<f64>,
    pub next_leg_button_pos: Option<(i32, i32)>,
    pub reflex_fps: f64,

    // 10 Hz Background OCR Thread
    pub speed_mph: Option<f64>,
    pub speed_updated_at: f64,
    pub ocr_limit_mph: Option<f64>,
    pub ocr_limit_updated_at: f64,
    pub ocr_limit_disagree_streak: usize,
    pub ignored_low_limit: Option<i32>,
    pub station_distance_miles: Option<f64>,
    pub signal_distance_miles: Option<f64>,
    pub station_name: String,
    pub platform_name: String,
    pub dispatch_cue: DispatchCue,
    pub ocr_fps: f64,

    // Control Loop
    pub roblox_focused: bool,
    pub active_limit_mph: f64,
    pub manual_override_mph: Option<f64>,
    pub detected_max_speed_mph: Option<f64>,
    pub target_speed_mph: f64,
    pub state: DriveState,
    pub reason: String,

    // Advanced station options
    pub skip_station_active: bool,
    pub next_is_terminating: bool,
    pub wait_at_station_sec: u32,
    pub wait_remaining_sec: f64,

    // Visual route strip
    pub track_view_mode: TrackViewMode,
    pub track_progress: f64,
    pub track_red_dot: bool,
    pub prev_station_name: String,
}

impl Default for SharedTelemetry {
    fn default() -> Self {
        Self {
            aws_active: false,
            signal: SignalAspect::Unknown,
            green_set_mph: None,
            red_limit_mph: None,
            blue_needle_mph: None,
            purple_engine: false,
            purple_pantograph: false,
            purple_battery: false,
            startup_eng_solid_bw: false,
            startup_pan_solid_bw: false,
            startup_bat_solid_bw: false,
            startup_eng_breathing: false,
            startup_pan_breathing: false,
            startup_bat_breathing: false,
            startup_eng_greyed: false,
            startup_pan_greyed: false,
            startup_bat_greyed: false,
            doors_open_glow: false,
            doors_close_blue_glow: false,
            doors_yellow_orange_flash: false,
            doors_icon_glow: false,
            dispatch_bar_visible: false,
            buffer_warning_count: 0,
            buffer_stick_scale: None,
            next_leg_button_pos: None,
            reflex_fps: 0.0,

            speed_mph: None,
            speed_updated_at: 0.0,
            ocr_limit_mph: None,
            ocr_limit_updated_at: 0.0,
            ocr_limit_disagree_streak: 0,
            ignored_low_limit: None,
            station_distance_miles: None,
            signal_distance_miles: None,
            station_name: String::new(),
            platform_name: String::new(),
            dispatch_cue: DispatchCue::None,
            ocr_fps: 0.0,

            roblox_focused: true,
            active_limit_mph: 60.0,
            manual_override_mph: None,
            detected_max_speed_mph: None,
            target_speed_mph: 0.0,
            state: DriveState::Paused,
            reason: "Paused — drag top bar to position, press F8 to start".to_string(),

            skip_station_active: false,
            next_is_terminating: false,
            wait_at_station_sec: 0,
            wait_remaining_sec: 0.0,

            track_view_mode: TrackViewMode::Line,
            track_progress: 0.0,
            track_red_dot: false,
            prev_station_name: String::new(),
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct NormalizedBox {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct PhysicsConfig {
    pub uniform_brake_decel_mph_per_sec: f64,
    pub brake_decel_base_mph_per_sec: f64,
    pub brake_decel_slope_per_mph: f64,
    pub brake_ramp_up_sec: f64,
    pub max_fallback_speed_mph: f64,
}

impl Default for PhysicsConfig {
    fn default() -> Self {
        Self {
            uniform_brake_decel_mph_per_sec: 3.5,
            brake_decel_base_mph_per_sec: 3.111,
            brake_decel_slope_per_mph: 0.00834,
            brake_ramp_up_sec: 1.5,
            max_fallback_speed_mph: 125.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct StartupConfig {
    pub auto_detect_purple_icons: bool,
    pub priority_order: Vec<String>,
    pub purple_threshold_pct: f64,
}

impl Default for StartupConfig {
    fn default() -> Self {
        Self {
            auto_detect_purple_icons: true,
            priority_order: vec![
                "engine".to_string(),
                "pantograph".to_string(),
                "battery".to_string(),
            ],
            purple_threshold_pct: 3.5,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct DialControlConfig {
    pub use_green_red_dot_dial: bool,
    pub zero_angle_deg: f64,
    pub deg_per_mph: f64,
    pub dot_mph_tolerance: f64,
    pub ocr_double_check: bool,
}

impl Default for DialControlConfig {
    fn default() -> Self {
        Self {
            use_green_red_dot_dial: true,
            zero_angle_deg: 150.0,
            deg_per_mph: 1.2,
            dot_mph_tolerance: 0.9,
            ocr_double_check: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SpeedRulesConfig {
    pub ignore_limits_mph: Vec<i32>,
    pub speed_limit_buffer_mph: f64,
    pub double_yellow_target_mph: f64,
    pub single_yellow_target_mph: f64,
    pub approach_creep_speed_mph: f64,
    pub approach_creep_distance_miles: f64,
}

impl Default for SpeedRulesConfig {
    fn default() -> Self {
        Self {
            ignore_limits_mph: vec![5, 10],
            speed_limit_buffer_mph: 0.0,
            double_yellow_target_mph: 65.0,
            single_yellow_target_mph: 45.0,
            approach_creep_speed_mph: 12.0,
            approach_creep_distance_miles: 0.04,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SafetyConfig {
    pub auto_aws_ack: bool,
    pub aws_delay_ms: u64,
    pub auto_doors: bool,
    pub use_door_icon_glow: bool,
    pub door_dwell_sec: f64,
    pub read_dispatch_banner: bool,
    pub auto_parse_distance_units: bool,
    pub horn_on_depart: bool,
    pub spad_guard_enabled: bool,
    pub signal_stop_buffer_miles: f64,
    pub platform_roll_in_miles: f64,
    pub platform_entry_speed_mph: f64,
    pub stop_speed_threshold_mph: f64,
}

impl Default for SafetyConfig {
    fn default() -> Self {
        Self {
            auto_aws_ack: true,
            aws_delay_ms: 50,
            auto_doors: true,
            use_door_icon_glow: true,
            door_dwell_sec: 12.0,
            read_dispatch_banner: true,
            auto_parse_distance_units: true,
            horn_on_depart: false,
            spad_guard_enabled: true,
            signal_stop_buffer_miles: 0.02,
            platform_roll_in_miles: 0.055,
            platform_entry_speed_mph: 26.0,
            stop_speed_threshold_mph: 1.5,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct TerminatingConfig {
    pub enabled: bool,
    pub entry_speed_mph: f64,
    pub match_recorded_entry_speed: bool,
    pub auto_buffer_retry: bool,
    pub buffer_nudge_w_sec: f64,
    pub max_buffer_retries: usize,
    pub auto_click_next_leg: bool,
    pub next_leg_wait_sec: f64,
}

impl Default for TerminatingConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            entry_speed_mph: 15.0,
            match_recorded_entry_speed: true,
            auto_buffer_retry: true,
            buffer_nudge_w_sec: 0.7,
            max_buffer_retries: 8,
            auto_click_next_leg: true,
            next_leg_wait_sec: 5.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct DisplayConfig {
    pub monitor_index: usize,
    pub reference_width: u32,
    pub reference_height: u32,
}

impl Default for DisplayConfig {
    fn default() -> Self {
        Self {
            monitor_index: 1,
            reference_width: 2559,
            reference_height: 1599,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct KeybindsConfig {
    pub throttle_up: String,
    pub throttle_down: String,
    pub aws_acknowledge: String,
    pub doors: String,
    pub horn: String,
    pub engine_start: String,
    pub pantograph_start: String,
    pub battery_start: String,
    pub pause_toggle: String,
    pub emergency_stop: String,
}

impl Default for KeybindsConfig {
    fn default() -> Self {
        Self {
            throttle_up: "w".to_string(),
            throttle_down: "s".to_string(),
            aws_acknowledge: "q".to_string(),
            doors: "t".to_string(),
            horn: "h".to_string(),
            engine_start: "e".to_string(),
            pantograph_start: "p".to_string(),
            battery_start: "b".to_string(),
            pause_toggle: "f8".to_string(),
            emergency_stop: "f9".to_string(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct RuntimeConfig {
    pub fast_reflex_hz: u32,
    pub ocr_worker_hz: u32,
    pub overlay_refresh_hz: u32,
    pub smoothing_window: usize,
    pub show_status_window: bool,
    pub window_always_on_top: bool,
    pub lock_window_while_driving: bool,
    pub window_x: f32,
    pub window_y: f32,
    pub window_width: f32,
    pub window_scale: f32,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            fast_reflex_hz: 60,
            ocr_worker_hz: 10,
            overlay_refresh_hz: 120,
            smoothing_window: 3,
            show_status_window: true,
            window_always_on_top: true,
            lock_window_while_driving: true,
            window_x: 24.0,
            window_y: 104.0,
            window_width: 480.0,
            window_scale: 1.0,
        }
    }
}

pub fn default_rois() -> HashMap<String, NormalizedBox> {
    let mut m = HashMap::new();
    m.insert("aws".to_string(), NormalizedBox { x: 0.8788, y: 0.7630, w: 0.1157, h: 0.1851 });
    m.insert("speedDial".to_string(), NormalizedBox { x: 0.8220, y: 0.6580, w: 0.1780, h: 0.2980 });
    m.insert("startupIcons".to_string(), NormalizedBox { x: 0.8060, y: 0.6800, w: 0.0680, h: 0.0950 });
    m.insert("doorsIcon".to_string(), NormalizedBox { x: 0.7220, y: 0.6800, w: 0.0620, h: 0.0480 });
    m.insert("speed".to_string(), NormalizedBox { x: 0.7530, y: 0.8320, w: 0.0420, h: 0.0360 });
    m.insert("speedLimit".to_string(), NormalizedBox { x: 0.7520, y: 0.8760, w: 0.0440, h: 0.0620 });
    m.insert("signal".to_string(), NormalizedBox { x: 0.1560, y: 0.7820, w: 0.0380, h: 0.1120 });
    m.insert("signalDistance".to_string(), NormalizedBox { x: 0.1540, y: 0.9160, w: 0.0460, h: 0.0320 });
    m.insert("stationDistance".to_string(), NormalizedBox { x: 0.1040, y: 0.8920, w: 0.0450, h: 0.0260 });
    m.insert("dispatchStatus".to_string(), NormalizedBox { x: 0.7200, y: 0.6280, w: 0.2300, h: 0.0480 });
    m
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    pub physics: PhysicsConfig,
    pub startup: StartupConfig,
    pub dial_control: DialControlConfig,
    pub speed_rules: SpeedRulesConfig,
    pub safety: SafetyConfig,
    pub terminating: TerminatingConfig,
    pub display: DisplayConfig,
    pub rois_normalized: HashMap<String, NormalizedBox>,
    pub keybinds: KeybindsConfig,
    pub runtime: RuntimeConfig,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            physics: PhysicsConfig::default(),
            startup: StartupConfig::default(),
            dial_control: DialControlConfig::default(),
            speed_rules: SpeedRulesConfig::default(),
            safety: SafetyConfig::default(),
            terminating: TerminatingConfig::default(),
            display: DisplayConfig::default(),
            rois_normalized: default_rois(),
            keybinds: KeybindsConfig::default(),
            runtime: RuntimeConfig::default(),
        }
    }
}

impl AppConfig {
    pub fn config_dir() -> PathBuf {
        std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(|d| d.to_path_buf()))
            .unwrap_or_else(|| PathBuf::from("."))
    }

    pub fn config_path() -> PathBuf {
        Self::config_dir().join("config.json")
    }

    pub fn terminating_profiles_path() -> PathBuf {
        Self::config_dir().join("terminating_profiles.json")
    }

    pub fn logs_dir() -> PathBuf {
        Self::config_dir().join("logs")
    }

    pub fn load_or_default() -> Self {
        let path = Self::config_path();
        if let Ok(raw) = std::fs::read_to_string(&path) {
            if let Ok(mut parsed) = serde_json::from_str::<AppConfig>(&raw) {
                for (k, v) in default_rois() {
                    parsed.rois_normalized.entry(k).or_insert(v);
                }
                return parsed;
            }
        }
        Self::default()
    }

    pub fn save(&self) -> anyhow::Result<()> {
        let path = Self::config_path();
        let json = serde_json::to_string_pretty(self)?;
        std::fs::write(path, json)?;
        Ok(())
    }
}