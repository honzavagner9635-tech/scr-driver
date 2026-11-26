use crate::models::{
    AppConfig, DispatchCue, DriveState, SharedTelemetry, SignalAspect, TrackViewMode, SCR_STATIONS,
};
use crate::physics::{
    compute_braking_curve_speed, compute_station_target, load_terminating_profiles,
    normalize_platform_token, normalize_station_key, scr_braking_distance_miles,
    TerminatingProfile,
};
use crate::platform::{
    focus_roblox_window, get_foreground_window_title, is_roblox_focused, spawn_global_hotkeys,
    InputDriver,
};
use crate::vision::{FastReflexScanner, OcrTelemetryWorker};
use chrono::Local;
use std::collections::{HashMap, VecDeque};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

pub struct DriveLogger {
    log_path: PathBuf,
    trace: Mutex<VecDeque<String>>,
    last_sample_ts: Mutex<f64>,
    last_file_tick_ts: Mutex<f64>,
}

impl DriveLogger {
    pub fn new(log_path: PathBuf) -> Self {
        if let Some(parent) = log_path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        Self {
            log_path,
            trace: Mutex::new(VecDeque::with_capacity(240)),
            last_sample_ts: Mutex::new(0.0),
            last_file_tick_ts: Mutex::new(0.0),
        }
    }

    fn ts() -> String {
        Local::now().format("%Y-%m-%d %H:%M:%S%.3f").to_string()
    }

    fn append_raw(&self, text: &str) {
        if let Some(parent) = self.log_path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        if let Ok(mut fh) = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.log_path)
        {
            let _ = fh.write_all(text.as_bytes());
            let _ = fh.flush();
        }
    }

    pub fn start_new_drive(&self, cfg: &AppConfig) {
        if let Ok(mut tr) = self.trace.lock() {
            tr.clear();
        }
        let header = format!(
            "========================================================================\n\
             SCR DRIVER — LAST DRIVE DEBUG LOG\n\
             Started: {}\n\
             Monitor: {} ({}x{})\n\
             Wheel: zero={} deg, scale={} deg/mph\n\
             Braking: base={}, slope={}, ramp={}s, sig_stop_buf={} mi\n\
             ========================================================================\n",
            Self::ts(),
            cfg.display.monitor_index,
            cfg.display.reference_width,
            cfg.display.reference_height,
            cfg.dial_control.zero_angle_deg,
            cfg.dial_control.deg_per_mph,
            cfg.physics.brake_decel_base_mph_per_sec,
            cfg.physics.brake_decel_slope_per_mph,
            cfg.physics.brake_ramp_up_sec,
            cfg.safety.signal_stop_buffer_miles,
        );
        if let Some(parent) = self.log_path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let _ = fs::write(&self.log_path, header);
    }

    fn fmt_opt(val: Option<f64>, suffix: &str, prec: usize) -> String {
        match val {
            Some(v) => format!("{:.prec$}{}", v, suffix, prec = prec),
            None => "--".to_string(),
        }
    }

    fn format_tel_line(tel: &SharedTelemetry, held_keys: &[String], extra: &str) -> String {
        let stn = if !tel.station_name.is_empty() && !tel.platform_name.is_empty() {
            format!("{} - {}", tel.station_name, tel.platform_name)
        } else if !tel.station_name.is_empty() {
            tel.station_name.clone()
        } else {
            "--".to_string()
        };
        let mut line = format!(
            "[{}] state={} spd={} blue={} green={} red={} lim={:.0} tgt={:.1} tmax={} ovr={} sig={}({}) stn={}({}) doors=[openMag={},closeBlue={},warn={}] keys={:?}",
            Self::ts(),
            tel.state.as_str(),
            Self::fmt_opt(tel.speed_mph, "", 1),
            Self::fmt_opt(tel.blue_needle_mph, "", 1),
            Self::fmt_opt(tel.green_set_mph, "", 1),
            Self::fmt_opt(tel.red_limit_mph, "", 1),
            tel.active_limit_mph,
            tel.target_speed_mph,
            Self::fmt_opt(tel.detected_max_speed_mph, "", 0),
            Self::fmt_opt(tel.manual_override_mph, "", 0),
            tel.signal.as_str(),
            Self::fmt_opt(tel.signal_distance_miles, "mi", 2),
            stn,
            Self::fmt_opt(tel.station_distance_miles, "mi", 2),
            tel.doors_open_glow as u8,
            tel.doors_close_blue_glow as u8,
            tel.doors_yellow_orange_flash as u8,
            held_keys
        );
        if !extra.is_empty() {
            line.push_str(" | ");
            line.push_str(extra);
        }
        line
    }

    pub fn log_event(&self, tag: &str, message: &str) {
        let entry = format!("[{}] [{}] {}", Self::ts(), tag, message);
        if let Ok(mut tr) = self.trace.lock() {
            if tr.len() >= 240 {
                tr.pop_front();
            }
            tr.push_back(entry.clone());
        }
        self.append_raw(&(entry + "\n"));
    }

    pub fn record_telemetry(
        &self,
        tel: &SharedTelemetry,
        held_keys: &[String],
        now_sec: f64,
        extra: &str,
    ) {
        let mut should_sample = false;
        if let Ok(mut last_s) = self.last_sample_ts.lock() {
            if (now_sec - *last_s) >= 0.25 {
                *last_s = now_sec;
                should_sample = true;
            }
        }
        if !should_sample {
            return;
        }
        let line = Self::format_tel_line(tel, held_keys, extra);
        if let Ok(mut tr) = self.trace.lock() {
            if tr.len() >= 240 {
                tr.pop_front();
            }
            tr.push_back(line.clone());
        }
        if let Ok(mut last_f) = self.last_file_tick_ts.lock() {
            if (now_sec - *last_f) >= 1.0 {
                *last_f = now_sec;
                self.append_raw(&(line + "\n"));
            }
        }
    }

    pub fn log_hotkey_dump(
        &self,
        hotkey: &str,
        action: &str,
        tel: &SharedTelemetry,
        held_keys: &[String],
        extra_state: &str,
    ) {
        let stn = if !tel.station_name.is_empty() && !tel.platform_name.is_empty() {
            format!("{} - {}", tel.station_name, tel.platform_name)
        } else if !tel.station_name.is_empty() {
            tel.station_name.clone()
        } else {
            "--".to_string()
        };
        let recent_block = if let Ok(tr) = self.trace.lock() {
            let lines: Vec<String> = tr.iter().rev().take(25).rev().map(|r| format!("  {r}")).collect();
            if lines.is_empty() {
                "  (no recent telemetry samples)".to_string()
            } else {
                lines.join("\n")
            }
        } else {
            "  (unavailable)".to_string()
        };

        let dump = format!(
            "\n------------------------------------------------------------------------\n\
             [{}] HOTKEY {} — {}\n\
               State       : {} | Status: {}\n\
               Speed       : OCR={} | BlueNeedle={} | GreenCap={} | RedDot={}\n\
               Targets     : Limit={:.0} mph | Target={:.1} mph | TrainMax={} | Override={}\n\
               Signal      : {} ({}) | AWS={}\n\
               Next Stop   : {} ({})\n\
               Doors       : openMagenta={} | closeBlue={} | warnFlash={} | cue={}\n\
               Startup     : engine={} | pantograph={} | battery={}\n\
               Runtime     : heldKeys={:?} | reflexFPS={:.1} | ocrFPS={:.1} | {}\n\
               Recent Trace (last 25 samples):\n\
             {}\n\
             ------------------------------------------------------------------------\n",
            Self::ts(),
            hotkey.to_uppercase(),
            action,
            tel.state.as_str(),
            tel.reason,
            Self::fmt_opt(tel.speed_mph, " mph", 1),
            Self::fmt_opt(tel.blue_needle_mph, " mph", 1),
            Self::fmt_opt(tel.green_set_mph, " mph", 1),
            Self::fmt_opt(tel.red_limit_mph, " mph", 1),
            tel.active_limit_mph,
            tel.target_speed_mph,
            Self::fmt_opt(tel.detected_max_speed_mph, " mph", 0),
            Self::fmt_opt(tel.manual_override_mph, " mph", 0),
            tel.signal.as_str(),
            Self::fmt_opt(tel.signal_distance_miles, " mi", 2),
            tel.aws_active,
            stn,
            Self::fmt_opt(tel.station_distance_miles, " mi", 2),
            tel.doors_open_glow,
            tel.doors_close_blue_glow,
            tel.doors_yellow_orange_flash,
            tel.dispatch_cue.as_str(),
            tel.purple_engine,
            tel.purple_pantograph,
            tel.purple_battery,
            held_keys,
            tel.reflex_fps,
            tel.ocr_fps,
            extra_state,
            recent_block
        );
        self.append_raw(&dump);
    }
}

#[derive(Default)]
struct CommandQueue {
    set_override_mph: Option<i32>,
    clear_override: bool,
    toggle_skip: bool,
    set_wait_sec: Option<u32>,
    force_update_limit: bool,
    force_reset_all: bool,
}

pub struct SCRDriverHandle {
    pub cfg: Mutex<AppConfig>,
    pub telemetry: Arc<Mutex<SharedTelemetry>>,
    pub driver: Arc<InputDriver>,
    pub logger: Arc<DriveLogger>,
    pub active: Arc<AtomicBool>,
    pub running: Arc<AtomicBool>,
    scan_buffer_stick: Arc<AtomicBool>,
    clear_distance_flag: Arc<AtomicBool>,
    force_refresh_limit_flag: Arc<AtomicBool>,
    force_refresh_all_flag: Arc<AtomicBool>,
    commands: Mutex<CommandQueue>,
    activated_at_epoch: Mutex<Instant>,
}

impl SCRDriverHandle {
    pub fn new(cfg: AppConfig) -> anyhow::Result<Arc<Self>> {
        let driver = Arc::new(InputDriver::new()?);
        let log_path = AppConfig::logs_dir().join("last_drive.log");
        let logger = Arc::new(DriveLogger::new(log_path));
        logger.start_new_drive(&cfg);

        let handle = Arc::new(Self {
            cfg: Mutex::new(cfg),
            telemetry: Arc::new(Mutex::new(SharedTelemetry::default())),
            driver,
            logger,
            active: Arc::new(AtomicBool::new(false)),
            running: Arc::new(AtomicBool::new(true)),
            scan_buffer_stick: Arc::new(AtomicBool::new(false)),
            clear_distance_flag: Arc::new(AtomicBool::new(false)),
            force_refresh_limit_flag: Arc::new(AtomicBool::new(false)),
            force_refresh_all_flag: Arc::new(AtomicBool::new(false)),
            commands: Mutex::new(CommandQueue::default()),
            activated_at_epoch: Mutex::new(Instant::now()),
        });

        let (pause_key, estop_key) = {
            let c = handle.cfg.lock().unwrap();
            (c.keybinds.pause_toggle.clone(), c.keybinds.emergency_stop.clone())
        };

        let h_pause = Arc::clone(&handle);
        let h_estop = Arc::clone(&handle);
        spawn_global_hotkeys(
            pause_key,
            estop_key,
            move || h_pause.toggle_active(),
            move || h_estop.force_stop(),
        );

        Ok(handle)
    }

    pub fn toggle_active(&self) {
        let pk = self
            .cfg
            .lock()
            .map(|c| c.keybinds.pause_toggle.to_uppercase())
            .unwrap_or_else(|_| "F8".to_string());
        let was_active = self.active.load(Ordering::Acquire);
        let now_active = !was_active;
        self.active.store(now_active, Ordering::Release);

        if !now_active {
            self.dump_debug_snapshot(&pk, "PAUSED — SAVED LAST DRIVE DEBUG LOG");
            self.driver.release_all();
            if let Ok(mut tel) = self.telemetry.lock() {
                tel.state = DriveState::Paused;
                tel.reason = format!("Paused — drag top bar to move ({pk} to start)");
            }
            println!("[SCR Driver] PAUSED — all keys released, debug log updated.");
        } else {
            focus_roblox_window();
            if let Ok(mut act) = self.activated_at_epoch.lock() {
                *act = Instant::now();
            }
            self.dump_debug_snapshot(&pk, "STARTED / ENGAGED");
            println!("[SCR Driver] ENGAGED — status bar locked, focused Roblox.");
        }
    }

    pub fn force_stop(&self) {
        let ek = self
            .cfg
            .lock()
            .map(|c| c.keybinds.emergency_stop.to_uppercase())
            .unwrap_or_else(|_| "F9".to_string());
        let s_key = self
            .cfg
            .lock()
            .map(|c| c.keybinds.throttle_down.clone())
            .unwrap_or_else(|_| "s".to_string());
        self.dump_debug_snapshot(&ek, "FORCE STOP — SAVED LAST DRIVE DEBUG LOG");
        self.active.store(false, Ordering::Release);
        self.running.store(false, Ordering::Release);
        self.driver.release_all();
        self.driver.tap(&s_key, 0.45);
        println!("[SCR Driver] FORCE STOP triggered.");
    }

    pub fn dump_debug_snapshot(&self, trigger_label: &str, action_note: &str) {
        let snap = self
            .telemetry
            .lock()
            .map(|t| t.clone())
            .unwrap_or_default();
        let held = self.driver.held_keys_snapshot();
        self.logger
            .log_hotkey_dump(trigger_label, action_note, &snap, &held, "");
    }

    pub fn set_speed_override(&self, mph: u32) {
        if let Ok(mut cmd) = self.commands.lock() {
            cmd.set_override_mph = Some(mph as i32);
            cmd.clear_override = false;
        }
    }

    pub fn clear_speed_override(&self) {
        if let Ok(mut cmd) = self.commands.lock() {
            cmd.clear_override = true;
            cmd.set_override_mph = None;
        }
    }

    pub fn toggle_skip_station(&self) {
        if let Ok(mut cmd) = self.commands.lock() {
            cmd.toggle_skip = true;
        }
    }

    pub fn set_wait_at_station(&self, sec: u32) {
        if let Ok(mut cmd) = self.commands.lock() {
            cmd.set_wait_sec = Some(sec);
        }
    }

    pub fn force_update_limit(&self) {
        if let Ok(mut cmd) = self.commands.lock() {
            cmd.force_update_limit = true;
        }
    }

    pub fn force_reset_all(&self) {
        if let Ok(mut cmd) = self.commands.lock() {
            cmd.force_reset_all = true;
        }
    }

    pub fn start_worker_threads(self: &Arc<Self>) {
        let cfg_clone = self.cfg.lock().unwrap().clone();

        FastReflexScanner::spawn(
            cfg_clone.clone(),
            Arc::clone(&self.telemetry),
            Arc::clone(&self.driver),
            Arc::clone(&self.running),
            Arc::clone(&self.active),
            Arc::clone(&self.scan_buffer_stick),
        );

        OcrTelemetryWorker::spawn(
            cfg_clone,
            Arc::clone(&self.telemetry),
            Arc::clone(&self.running),
            Arc::clone(&self.clear_distance_flag),
            Arc::clone(&self.force_refresh_limit_flag),
            Arc::clone(&self.force_refresh_all_flag),
        );

        let runner = Arc::clone(self);
        thread::spawn(move || runner.control_loop());
    }

    fn control_loop(self: Arc<Self>) {
        let start_epoch = Instant::now();
        let interval = Duration::from_secs_f64(1.0 / 60.0);
        let cfg = self.cfg.lock().unwrap().clone();

        let terminating_profiles =
            load_terminating_profiles(&AppConfig::terminating_profiles_path());
        println!(
            "[Terminating] Loaded {} recorded terminating platform mappings.",
            terminating_profiles.len()
        );

        let mut last_loop_sec = start_epoch.elapsed().as_secs_f64();

        // Startup state
        let mut holding_startup_key: Option<String> = None;
        let mut startup_watch_quad: Option<&'static str> = None;
        let mut startup_watch_label = "";
        let mut startup_watch_since = 0.0_f64;
        let mut startup_watch_timeout = 18.0_f64;
        let mut startup_solid_since: Option<f64> = None;

        // Door state machine
        let mut dwell_started_at: Option<f64> = None;
        let mut door_stage = "NONE";
        let mut door_stage_since = 0.0_f64;
        let mut door_glow_off_since: Option<f64> = None;
        let mut close_blue_stable_since: Option<f64> = None;
        let mut close_bar_seen = false;
        let mut door_retry_count = 0usize;
        let mut station_cleared_until = 0.0_f64;
        let mut must_leave_station_before_redwell = false;

        // Speed & limits
        let mut last_valid_limit_mph = 60.0_f64;
        let mut red_stable_val: Option<f64> = None;
        let mut red_stable_since = 0.0_f64;
        let mut manual_override_mph: Option<f64> = None;
        let mut override_baseline_limit: Option<f64> = None;

        // Train max speed detector
        let mut detected_train_max_mph: Option<f64> = None;
        let mut push_ceiling_green: Option<f64> = None;
        let mut push_ceiling_since: Option<f64> = None;
        let mut speed_plateau_val: Option<f64> = None;
        let mut speed_plateau_since: Option<f64> = None;

        // Advanced station options
        let mut skip_next_station = false;
        let mut skip_station_key = String::new();
        let mut skip_passed_zero = false;
        let mut skip_last_dist: Option<f64> = None;
        let mut wait_at_station_sec = 0u32;
        let mut wait_open_started_at: Option<f64> = None;

        // While-driving door watch
        let mut drive_open_mag_since: Option<f64> = None;
        let mut drive_close_blue_since: Option<f64> = None;
        let mut last_drive_door_tap = 0.0_f64;

        // Regular station approach
        let mut approached_station = false;
        let mut platform_entered = false;
        let mut platform_signal_locked = false;
        let mut platform_final_brake_latched = false;
        let mut platform_rolled_miles = 0.0_f64;
        let mut sig_dist_anchor: Option<f64> = None;
        let mut sig_dist_smooth: Option<f64> = None;

        // Route visual state
        let mut prev_station_name = String::new();
        let mut leg_station_key = String::new();
        let mut leg_total_miles: Option<f64> = None;
        let mut last_seen_station_dist: Option<f64> = None;
        let mut last_valid_leg_progress = 0.0_f64;
        let mut platform_vis_total_miles: Option<f64> = None;
        let mut red_vis_start_miles: Option<f64> = None;
        let mut vis_dist_anchor: Option<f64> = None;
        let mut vis_dist_smooth: Option<f64> = None;

        // Terminating replay & buffer retry
        let mut term_profile: Option<TerminatingProfile> = None;
        let mut term_phase = "NONE";
        let mut term_phase_since = 0.0_f64;
        let mut term_target_first_ft = 0.0_f64;
        let mut term_target_total_ft = 0.0_f64;
        let mut term_unlock_glow_since: Option<f64> = None;
        let mut term_replay_dist_ft = 0.0_f64;
        let mut term_keys_started_at = 0.0_f64;
        let mut term_keys_plan: Vec<(String, f64, f64)> = Vec::new();
        let mut term_lever_schedule: Vec<(f64, f64)> = Vec::new();
        let mut term_final_zero_t = 0.0_f64;
        let mut term_keys_active: Vec<String> = Vec::new();
        let mut term_stop_settled_since: Option<f64> = None;
        let mut term_buffer_baseline = 0usize;
        let mut term_buffer_retries = 0usize;
        let mut term_open_off_since: Option<f64> = None;
        let mut term_t_retried = false;
        let mut term_new_toast_since: Option<f64> = None;
        let mut term_dwell_active = false;

        // Visual buffer light stick tracker
        let mut buf_stick_hist: VecDeque<(f64, f64)> = VecDeque::with_capacity(5);
        let mut buf_stick_locked = false;
        let mut buf_stick_scale: Option<f64> = None;
        let mut buf_stick_last_seen = 0.0_f64;
        let mut buf_stick_d_stop_ft = 24.0_f64;
        let mut buf_stick_ref_dist_ft: Option<f64> = None;
        let mut buf_stick_ref_scale: Option<f64> = None;
        let mut buf_stick_last_rem_ft = 999.0_f64;

        // Next Leg turnaround
        let mut next_leg_hover_since: Option<f64> = None;
        let mut next_leg_target_pos: Option<(i32, i32)> = None;
        let mut next_leg_missing_since: Option<f64> = None;
        let mut next_leg_clicks = 0usize;
        let mut next_leg_last_click_at = 0.0_f64;
        let mut next_leg_post_turnaround_until = 0.0_f64;

        // Anti-stall & focus watchdogs
        let mut last_green_sample: Option<f64> = None;
        let mut last_green_moved_at = 0.0_f64;
        let mut last_fine_pulse_at = 0.0_f64;
        let mut last_focus_attempt = 0.0_f64;

        while self.running.load(Ordering::Relaxed) {
            let loop_start = Instant::now();
            let t0 = start_epoch.elapsed().as_secs_f64();
            let dt_loop = (t0 - last_loop_sec).clamp(0.0, 0.25);
            last_loop_sec = t0;

            self.scan_buffer_stick.store(
                self.active.load(Ordering::Relaxed) && term_phase != "NONE",
                Ordering::Relaxed,
            );

            // Process UI commands
            if let Ok(mut cmd) = self.commands.lock() {
                if let Some(ovr) = cmd.set_override_mph.take() {
                    let val = (ovr.clamp(15, 125)) as f64;
                    manual_override_mph = Some(val);
                    override_baseline_limit = Some(last_valid_limit_mph);
                    if detected_train_max_mph.map_or(false, |mx| val > mx) {
                        detected_train_max_mph = None;
                    }
                    push_ceiling_green = None;
                    push_ceiling_since = None;
                    speed_plateau_val = None;
                    speed_plateau_since = None;
                }
                if cmd.clear_override {
                    cmd.clear_override = false;
                    manual_override_mph = None;
                    override_baseline_limit = None;
                }
                if cmd.force_update_limit {
                    cmd.force_update_limit = false;
                    manual_override_mph = None;
                    override_baseline_limit = None;
                    self.force_refresh_limit_flag.store(true, Ordering::Release);
                }
                if cmd.toggle_skip {
                    cmd.toggle_skip = false;
                    let is_term = self
                        .telemetry
                        .lock()
                        .map(|t| t.next_is_terminating)
                        .unwrap_or(false);
                    if !is_term && term_phase == "NONE" {
                        skip_next_station = !skip_next_station;
                        if skip_next_station {
                            wait_at_station_sec = 0;
                            wait_open_started_at = None;
                            let cur_name = self
                                .telemetry
                                .lock()
                                .map(|t| t.station_name.clone())
                                .unwrap_or_default();
                            skip_station_key = if !cur_name.is_empty() && dwell_started_at.is_none() {
                                normalize_station_key(&cur_name)
                            } else {
                                String::new()
                            };
                            skip_passed_zero = false;
                            skip_last_dist = None;
                            approached_station = false;
                            platform_entered = false;
                        } else {
                            skip_station_key.clear();
                            skip_passed_zero = false;
                            skip_last_dist = None;
                        }
                    }
                }
                if let Some(w_sec) = cmd.set_wait_sec.take() {
                    wait_at_station_sec = w_sec;
                    if w_sec > 0 {
                        skip_next_station = false;
                        skip_station_key.clear();
                        if dwell_started_at.is_some() && door_stage == "BOARDING" {
                            wait_open_started_at = Some(t0);
                        } else {
                            wait_open_started_at = None;
                        }
                    } else {
                        wait_open_started_at = None;
                    }
                }
                if cmd.force_reset_all {
                    cmd.force_reset_all = false;
                    manual_override_mph = None;
                    override_baseline_limit = None;
                    dwell_started_at = None;
                    door_stage = "NONE";
                    door_glow_off_since = None;
                    close_blue_stable_since = None;
                    close_bar_seen = false;
                    door_retry_count = 0;
                    station_cleared_until = 0.0;
                    must_leave_station_before_redwell = false;
                    skip_next_station = false;
                    skip_station_key.clear();
                    wait_at_station_sec = 0;
                    wait_open_started_at = None;
                    detected_train_max_mph = None;
                    push_ceiling_green = None;
                    push_ceiling_since = None;
                    speed_plateau_val = None;
                    speed_plateau_since = None;
                    approached_station = false;
                    platform_entered = false;
                    platform_signal_locked = false;
                    platform_final_brake_latched = false;
                    platform_rolled_miles = 0.0;
                    term_profile = None;
                    term_phase = "NONE";
                    term_dwell_active = false;
                    next_leg_hover_since = None;
                    if let Some(hk) = holding_startup_key.take() {
                        self.driver.key_up(&hk);
                    }
                    startup_watch_quad = None;
                    startup_solid_since = None;
                    self.driver.release_all();
                    self.force_refresh_all_flag.store(true, Ordering::Release);
                }
            }

            let tel = self.telemetry.lock().unwrap().clone();

            if !self.active.load(Ordering::Relaxed) {
                if let Some(hk) = holding_startup_key.take() {
                    self.driver.key_up(&hk);
                }
                next_leg_hover_since = None;
                self.driver.release_all();
                if let Ok(mut t) = self.telemetry.lock() {
                    t.state = DriveState::Paused;
                    t.reason = format!(
                        "Paused — drag top bar to move ({} to start)",
                        cfg.keybinds.pause_toggle.to_uppercase()
                    );
                }
                thread::sleep(Duration::from_millis(50));
                continue;
            }

            // Ensure Roblox window focus
            let roblox_ok = if is_roblox_focused() {
                true
            } else {
                let title = get_foreground_window_title();
                if title.to_lowercase().contains("scr driver") && (t0 - last_focus_attempt) > 0.35 {
                    last_focus_attempt = t0;
                    focus_roblox_window()
                } else {
                    false
                }
            };
            if let Ok(mut t) = self.telemetry.lock() {
                t.roblox_focused = roblox_ok;
            }
            if !roblox_ok {
                if let Some(hk) = holding_startup_key.take() {
                    self.driver.key_up(&hk);
                }
                self.driver.release_all();
                if let Ok(mut t) = self.telemetry.lock() {
                    t.state = DriveState::FocusWait;
                    t.reason = "Waiting for Roblox window focus".to_string();
                }
                thread::sleep(Duration::from_millis(120));
                continue;
            }

            // 0a. Post-Termination Schedule Summary -> Slide over Next Leg, wait, click!
            let nl_pos = tel.next_leg_button_pos;
            if cfg.terminating.auto_click_next_leg
                && (nl_pos.is_some()
                    || (next_leg_hover_since.is_some()
                        && next_leg_target_pos.is_some()
                        && next_leg_missing_since.map_or(true, |ms| (t0 - ms) < 1.0)))
            {
                if let Some(hk) = holding_startup_key.take() {
                    self.driver.key_up(&hk);
                }
                self.driver.release_all();
                dwell_started_at = None;
                door_stage = "NONE";
                term_dwell_active = false;
                term_profile = None;
                term_phase = "NONE";
                approached_station = false;
                platform_entered = false;

                let (bx, by) = if let Some(pos) = nl_pos {
                    next_leg_target_pos = Some(pos);
                    next_leg_missing_since = None;
                    pos
                } else {
                    if next_leg_missing_since.is_none() {
                        next_leg_missing_since = Some(t0);
                    }
                    next_leg_target_pos.unwrap()
                };

                if next_leg_hover_since.is_none() {
                    next_leg_target_pos = Some((bx, by));
                    self.driver.smooth_move_to(bx, by, 0.45);
                    next_leg_hover_since = Some(t0);
                    next_leg_clicks = 0;
                    self.logger.log_event(
                        "NEXT_LEG",
                        &format!("Schedule Summary detected — hovering Next Leg at ({bx},{by})"),
                    );
                }

                let hovered = t0 - next_leg_hover_since.unwrap_or(t0);
                let remaining = (cfg.terminating.next_leg_wait_sec - hovered).max(0.0);
                let reason_nl = if remaining > 0.0 {
                    format!("Terminated — clicking Next Leg in {:.1}s", remaining)
                } else {
                    if next_leg_clicks == 0
                        || (next_leg_clicks < 6 && (t0 - next_leg_last_click_at) >= 1.4)
                    {
                        let offsets = [(0, 0), (-8, 0), (8, 0), (0, -4), (0, 4), (0, 0)];
                        let (ox, oy) = offsets[next_leg_clicks % offsets.len()];
                        let diag = self
                            .driver
                            .left_click_at(bx + ox, by + oy, next_leg_clicks);
                        next_leg_clicks += 1;
                        next_leg_last_click_at = t0;
                        next_leg_post_turnaround_until = t0 + 2.5;
                        self.logger.log_event(
                            "NEXT_LEG",
                            &format!("Clicked Next Leg (attempt {}, {})", next_leg_clicks, diag),
                        );
                    }
                    "Terminated — starting Next Leg turnaround".to_string()
                };

                if let Ok(mut t) = self.telemetry.lock() {
                    t.state = DriveState::NextLegWait;
                    t.target_speed_mph = 0.0;
                    t.reason = reason_nl;
                }
                thread::sleep(interval);
                continue;
            } else if next_leg_hover_since.is_some() {
                next_leg_hover_since = None;
                next_leg_target_pos = None;
                next_leg_missing_since = None;
                next_leg_clicks = 0;
                next_leg_post_turnaround_until = next_leg_post_turnaround_until.max(t0 + 2.5);
                station_cleared_until = 0.0;
                must_leave_station_before_redwell = false;
                detected_train_max_mph = None;
                self.clear_distance_flag.store(true, Ordering::Release);
                self.force_refresh_all_flag.store(true, Ordering::Release);
                prev_station_name = tel.station_name.clone();
                leg_station_key.clear();
                leg_total_miles = None;
            }

            if t0 < next_leg_post_turnaround_until {
                self.driver.release_all();
                if let Ok(mut t) = self.telemetry.lock() {
                    t.state = DriveState::NextLegWait;
                    t.target_speed_mph = 0.0;
                    t.reason = "Turning train around for Next Leg...".to_string();
                }
                thread::sleep(interval);
                continue;
            }

            // 0b. Auto Magenta Startup + Solid Black & White Power-On Readiness Gate
            if cfg.startup.auto_detect_purple_icons
                && (tel.purple_engine || tel.purple_pantograph || tel.purple_battery)
            {
                dwell_started_at = None;
                door_stage = "NONE";
                must_leave_station_before_redwell = false;
                detected_train_max_mph = None;
                approached_station = false;
                platform_entered = false;
                term_profile = None;
                term_phase = "NONE";

                let (desired_key, label, q_key) = if tel.purple_engine {
                    (&cfg.keybinds.engine_start, "Engine", "engine")
                } else if tel.purple_pantograph {
                    (&cfg.keybinds.pantograph_start, "Pantograph", "pantograph")
                } else {
                    (&cfg.keybinds.battery_start, "Battery", "battery")
                };

                startup_watch_quad = Some(q_key);
                startup_watch_label = label;
                startup_watch_since = t0;
                startup_watch_timeout = 18.0;
                startup_solid_since = None;

                if holding_startup_key.as_deref() != Some(desired_key.as_str()) {
                    if let Some(hk) = holding_startup_key.take() {
                        self.driver.key_up(&hk);
                    }
                    self.driver.release_all();
                    self.driver.key_down(desired_key);
                    holding_startup_key = Some(desired_key.clone());
                }

                if let Ok(mut t) = self.telemetry.lock() {
                    t.state = DriveState::StartingTrain;
                    t.target_speed_mph = 0.0;
                    t.detected_max_speed_mph = None;
                    t.reason = format!(
                        "Starting train — holding {} ({})",
                        desired_key.to_uppercase(),
                        label
                    );
                }
                thread::sleep(interval);
                continue;
            } else if let Some(hk) = holding_startup_key.take() {
                self.driver.key_up(&hk);
                startup_watch_since = t0;
                startup_watch_timeout = 18.0;
                startup_solid_since = None;
            }

            let cur_spd_est = tel
                .blue_needle_mph
                .filter(|&b| b <= 145.0)
                .or(tel.speed_mph)
                .unwrap_or(0.0);

            if cfg.startup.auto_detect_purple_icons
                && startup_watch_quad.is_none()
                && dwell_started_at.is_none()
                && term_phase == "NONE"
                && cur_spd_est <= 0.8
            {
                if tel.startup_eng_breathing {
                    startup_watch_quad = Some("engine");
                    startup_watch_label = "Engine";
                    startup_watch_since = t0;
                    startup_watch_timeout = 18.0;
                    startup_solid_since = None;
                } else if tel.startup_pan_breathing {
                    startup_watch_quad = Some("pantograph");
                    startup_watch_label = "Pantograph";
                    startup_watch_since = t0;
                    startup_watch_timeout = 18.0;
                    startup_solid_since = None;
                } else if tel.startup_bat_breathing {
                    startup_watch_quad = Some("battery");
                    startup_watch_label = "Battery";
                    startup_watch_since = t0;
                    startup_watch_timeout = 18.0;
                    startup_solid_since = None;
                } else {
                    let act_elapsed = self
                        .activated_at_epoch
                        .lock()
                        .map(|a| a.elapsed().as_secs_f64())
                        .unwrap_or(99.0);
                    if act_elapsed <= 2.5
                        && !(tel.startup_eng_solid_bw
                            || tel.startup_pan_solid_bw
                            || tel.startup_bat_solid_bw)
                    {
                        if tel.startup_eng_greyed {
                            startup_watch_quad = Some("engine");
                            startup_watch_label = "Engine";
                        } else if tel.startup_pan_greyed {
                            startup_watch_quad = Some("pantograph");
                            startup_watch_label = "Pantograph";
                        } else if tel.startup_bat_greyed {
                            startup_watch_quad = Some("battery");
                            startup_watch_label = "Battery";
                        }
                        if startup_watch_quad.is_some() {
                            startup_watch_since = t0;
                            startup_watch_timeout = 9.0;
                            startup_solid_since = None;
                        }
                    }
                }
            }

            if cfg.startup.auto_detect_purple_icons {
                if let Some(q_key) = startup_watch_quad {
                    let (q_solid, q_breath) = match q_key {
                        "engine" => (tel.startup_eng_solid_bw, tel.startup_eng_breathing),
                        "pantograph" => (tel.startup_pan_solid_bw, tel.startup_pan_breathing),
                        _ => (tel.startup_bat_solid_bw, tel.startup_bat_breathing),
                    };
                    if q_breath {
                        startup_watch_timeout = startup_watch_timeout.max(18.0);
                    }
                    let watch_elapsed = t0 - startup_watch_since;
                    let mut startup_done = false;
                    if cur_spd_est >= 1.5 {
                        startup_done = true;
                    } else if watch_elapsed >= 1.25 && q_solid && !q_breath {
                        let ss = *startup_solid_since.get_or_insert(t0);
                        if (t0 - ss) >= 0.30 {
                            startup_done = true;
                        }
                    } else {
                        startup_solid_since = None;
                    }
                    if !startup_done && watch_elapsed >= startup_watch_timeout {
                        startup_done = true;
                    }

                    if startup_done {
                        startup_watch_quad = None;
                        startup_watch_label = "";
                        startup_solid_since = None;
                    } else {
                        self.driver.release_all();
                        if let Ok(mut t) = self.telemetry.lock() {
                            t.state = DriveState::StartingTrain;
                            t.target_speed_mph = 0.0;
                            t.reason = format!(
                                "Starting train ({}) — waiting for power on",
                                startup_watch_label
                            );
                        }
                        thread::sleep(interval);
                        continue;
                    }
                }
            }

            // Speed resolution (prefer fresh OCR, fallback to 60 Hz Blue Needle)
            let ocr_spd_fresh = (t0 - tel.speed_updated_at) <= 1.5;
            let speed = if let Some(b) = tel.blue_needle_mph.filter(|&x| x <= 145.0) {
                match tel.speed_mph {
                    Some(s) if ocr_spd_fresh && (s - b).abs() <= 4.5 => s,
                    _ => b,
                }
            } else {
                tel.speed_mph.or(tel.green_set_mph).unwrap_or(0.0)
            };

            // Resolve active speed limit (cross-validating OCR with Red Limit Dot)
            let active_limit = resolve_active_limit(
                &cfg,
                &tel,
                t0,
                &mut last_valid_limit_mph,
                &mut red_stable_val,
                &mut red_stable_since,
                &mut manual_override_mph,
                &mut override_baseline_limit,
            );

            let dist = tel.station_distance_miles;
            let sig_dist = tel.signal_distance_miles;
            let sig_stop_buf = cfg.safety.signal_stop_buffer_miles;
            let roll_in_target = cfg.safety.platform_roll_in_miles;
            let sta_label = if !tel.station_name.is_empty() && !tel.platform_name.is_empty() {
                format!("{} - {}", tel.station_name, tel.platform_name)
            } else if !tel.station_name.is_empty() {
                tel.station_name.clone()
            } else {
                "station".to_string()
            };

            let matched_lookup = if !tel.station_name.is_empty() && !tel.platform_name.is_empty() {
                let sk = normalize_station_key(&tel.station_name);
                let pk = normalize_platform_token(&tel.platform_name);
                terminating_profiles.get(&(sk, pk)).cloned()
            } else {
                None
            };

            let next_is_term =
                cfg.terminating.enabled && (term_phase != "NONE" || matched_lookup.is_some());

            if next_is_term && skip_next_station {
                skip_next_station = false;
                skip_station_key.clear();
                skip_passed_zero = false;
                skip_last_dist = None;
            }

            // Auto-clear Skip Station after passing
            if skip_next_station && dwell_started_at.is_none() {
                let cur_skip_sk = normalize_station_key(&tel.station_name);
                if skip_station_key.is_empty()
                    && !cur_skip_sk.is_empty()
                    && !must_leave_station_before_redwell
                {
                    skip_station_key = cur_skip_sk.clone();
                }
                if !cur_skip_sk.is_empty()
                    && !skip_station_key.is_empty()
                    && cur_skip_sk != skip_station_key
                    && SCR_STATIONS.iter().any(|s| s.to_lowercase() == cur_skip_sk)
                {
                    skip_next_station = false;
                    skip_station_key.clear();
                    skip_passed_zero = false;
                    skip_last_dist = None;
                    approached_station = false;
                    platform_entered = false;
                } else if let Some(d) = dist {
                    if d <= 0.05 {
                        skip_passed_zero = true;
                    } else if (skip_passed_zero && d >= 0.14)
                        || skip_last_dist.map_or(false, |ld| d > ld + 0.18)
                    {
                        skip_next_station = false;
                        skip_station_key.clear();
                        skip_passed_zero = false;
                        skip_last_dist = None;
                        approached_station = false;
                        platform_entered = false;
                    }
                    if skip_next_station {
                        skip_last_dist = Some(d);
                    }
                }
            }

            let skip_active = skip_next_station && !next_is_term;

            if must_leave_station_before_redwell
                && (speed >= 6.0 || dist.map_or(false, |d| d >= 0.08))
            {
                must_leave_station_before_redwell = false;
            }

            // 0c. Active Terminating Platform Replay & Stacked Buffer-Retry State Machine
            if matches!(
                term_phase,
                "REPLAY_ROLL"
                    | "REPLAY_KEYS"
                    | "REPLAY_SETTLE"
                    | "VERIFY_TERMINATE"
                    | "BUFFER_NUDGE_FWD"
                    | "BUFFER_NUDGE_STOP"
            ) {
                let w_key = &cfg.keybinds.throttle_up;
                let s_key = &cfg.keybinds.throttle_down;
                let d_key = &cfg.keybinds.doors;
                let prof = term_profile.as_ref();
                let entry_spd = if cfg.terminating.match_recorded_entry_speed {
                    prof.map(|p| p.entry_speed_mph)
                        .unwrap_or(cfg.terminating.entry_speed_mph)
                } else {
                    cfg.terminating.entry_speed_mph
                };

                let mut reason = format!("Terminating at {sta_label}");
                let mut target_disp = 0.0_f64;

                let term_speed = match tel.blue_needle_mph {
                    Some(b)
                        if (0.0..=45.0).contains(&b)
                            && tel.speed_mph.map_or(true, |s| (b - s).abs() <= 25.0) =>
                    {
                        b
                    }
                    _ => speed,
                };

                let fps = term_speed.max(0.0) * 5280.0 / 3600.0;
                let expected_stop_ft = if term_speed > 0.3 {
                    (fps * fps) / (2.0 * (2.45 * 5280.0 / 3600.0)) + fps * 0.75
                } else {
                    0.0
                };
                let total_dist_ft = if term_target_total_ft > 0.0 {
                    term_target_total_ft
                } else {
                    prof.map(|p| p.total_stop_dist_ft).unwrap_or(0.0)
                };

                // Update visual buffer light stick tracker
                if let Some(rs) = tel.buffer_stick_scale.filter(|&x| (0.12..=2.20).contains(&x)) {
                    if buf_stick_hist.len() >= 5 {
                        buf_stick_hist.pop_front();
                    }
                    buf_stick_hist.push_back((t0, rs));
                    buf_stick_last_seen = t0;
                }
                while let Some(&(ts, _)) = buf_stick_hist.front() {
                    if (t0 - ts) > 0.65 {
                        buf_stick_hist.pop_front();
                    } else {
                        break;
                    }
                }

                let (vis_active, vis_scale, vis_rem_ft) = if buf_stick_hist.len() >= 2 {
                    let mut scales: Vec<f64> = buf_stick_hist.iter().map(|x| x.1).collect();
                    scales.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                    let med = scales[scales.len() / 2];
                    if med >= 0.14 {
                        buf_stick_locked = true;
                        buf_stick_scale = Some(med);
                        if buf_stick_ref_scale.is_none() {
                            buf_stick_ref_scale = Some(med);
                            buf_stick_ref_dist_ft = Some(term_replay_dist_ft);
                        } else if let (Some(rs), Some(rd)) =
                            (buf_stick_ref_scale, buf_stick_ref_dist_ft)
                        {
                            if med >= rs + 0.06 && med <= 0.92 && (term_replay_dist_ft - rd) >= 5.0
                            {
                                let inv_diff = (1.0 / rs) - (1.0 / med);
                                if inv_diff > 0.06 {
                                    let d_est =
                                        ((term_replay_dist_ft - rd) / inv_diff).clamp(10.0, 50.0);
                                    buf_stick_d_stop_ft =
                                        0.55 * buf_stick_d_stop_ft + 0.45 * d_est;
                                    if med >= rs + 0.12 {
                                        buf_stick_ref_scale = Some(med);
                                        buf_stick_ref_dist_ft = Some(term_replay_dist_ft);
                                    }
                                }
                            }
                        }
                        let d_rem =
                            (buf_stick_d_stop_ft * (1.0 / med.max(0.05) - 1.0)).max(0.0);
                        buf_stick_last_rem_ft = d_rem;
                        (true, Some(med), d_rem)
                    } else {
                        (false, None, 999.0)
                    }
                } else if buf_stick_locked && (t0 - buf_stick_last_seen) <= 0.85 {
                    buf_stick_last_rem_ft = (buf_stick_last_rem_ft - fps * dt_loop).max(0.0);
                    let est_s =
                        buf_stick_d_stop_ft / (buf_stick_last_rem_ft + buf_stick_d_stop_ft).max(1.0);
                    (true, Some(est_s), buf_stick_last_rem_ft)
                } else {
                    if buf_stick_locked && (t0 - buf_stick_last_seen) > 0.85 {
                        buf_stick_locked = false;
                        buf_stick_scale = None;
                    }
                    (false, None, 999.0)
                };

                if matches!(term_phase, "REPLAY_ROLL" | "REPLAY_KEYS")
                    && vis_active
                    && vis_scale.is_some()
                {
                    let vs = vis_scale.unwrap();
                    term_replay_dist_ft += fps * dt_loop;
                    if (vis_rem_ft <= expected_stop_ft + 4.5 && term_speed <= 7.8) || vs >= 0.88 {
                        self.driver.release_all();
                        term_keys_active.clear();
                        term_phase = "REPLAY_SETTLE";
                        term_phase_since = t0;
                        term_stop_settled_since = None;
                        reason = format!("Terminating at {sta_label} — stopping at buffer light");
                    } else {
                        let desired_vis = if vis_rem_ft <= expected_stop_ft + 8.0 {
                            0.0
                        } else {
                            let v_curve =
                                (2.0 * 1.00 * (vis_rem_ft - 12.0).max(0.0) / 1.46667).sqrt();
                            v_curve.clamp(4.2, 9.2).min(entry_spd)
                        };
                        target_disp = desired_vis;
                        adjust_green_set_speed(
                            &cfg,
                            &self.driver,
                            desired_vis,
                            term_speed,
                            tel.green_set_mph,
                            t0,
                            false,
                            &mut last_green_sample,
                            &mut last_green_moved_at,
                            &mut last_fine_pulse_at,
                        );
                        reason = format!("Terminating at {sta_label} — aligning to buffer light");
                    }
                } else if term_phase == "REPLAY_ROLL" {
                    term_replay_dist_ft += fps * dt_loop;
                    let first_dist_ft = if term_target_first_ft > 0.0 {
                        term_target_first_ft
                    } else {
                        prof.map(|p| p.first_brake_dist_ft).unwrap_or(0.0)
                    };
                    let ks_list = prof.map(|p| p.keystrokes.as_slice()).unwrap_or(&[]);
                    let first_t = ks_list.first().map(|k| k.t).unwrap_or(0.0);
                    let roll_elapsed = t0 - term_phase_since;
                    let rem_total = if total_dist_ft > 0.0 {
                        (total_dist_ft - term_replay_dist_ft).max(0.0)
                    } else {
                        9999.0
                    };
                    target_disp = entry_spd;

                    if term_replay_dist_ft >= first_dist_ft
                        || (total_dist_ft > 0.0
                            && rem_total <= (expected_stop_ft + 7.5).max(18.0))
                        || (first_t > 0.0 && roll_elapsed >= (first_t * 3.5).max(95.0))
                        || ks_list.is_empty()
                    {
                        self.driver.release_all();
                        term_keys_plan = ks_list
                            .iter()
                            .map(|k| {
                                let kn = if k.key == "w" {
                                    w_key.clone()
                                } else {
                                    s_key.clone()
                                };
                                (
                                    kn,
                                    (k.t - first_t).max(0.0),
                                    (k.t - first_t + k.dur).max(0.0),
                                )
                            })
                            .collect();
                        term_lever_schedule = ks_list
                            .iter()
                            .filter_map(|k| k.lever_mph.map(|lv| ((k.t - first_t).max(0.0), lv)))
                            .collect();
                        let last_pos_idx = term_lever_schedule
                            .iter()
                            .enumerate()
                            .rev()
                            .find(|(_, (_, lv))| *lv > 0.5)
                            .map(|(i, _)| i as isize)
                            .unwrap_or(-1);
                        term_final_zero_t = term_lever_schedule
                            .iter()
                            .skip((last_pos_idx + 1) as usize)
                            .find(|(_, lv)| *lv <= 0.5)
                            .map(|(st, _)| *st)
                            .unwrap_or(0.0);
                        term_keys_active.clear();
                        term_keys_started_at = t0;
                        term_phase = "REPLAY_KEYS";
                        term_phase_since = t0;
                        reason = format!("Terminating at {sta_label} — braking to buffer");
                    } else {
                        adjust_green_set_speed(
                            &cfg,
                            &self.driver,
                            entry_spd,
                            term_speed,
                            tel.green_set_mph,
                            t0,
                            false,
                            &mut last_green_sample,
                            &mut last_green_moved_at,
                            &mut last_fine_pulse_at,
                        );
                        reason = format!("Terminating at {sta_label} — platform roll-in");
                    }
                } else if term_phase == "REPLAY_KEYS" {
                    term_replay_dist_ft += fps * dt_loop;
                    let rel_t = t0 - term_keys_started_at;
                    let max_end = term_keys_plan
                        .iter()
                        .map(|(_, _, u)| *u)
                        .fold(0.0_f64, f64::max);
                    let rem_total = if total_dist_ft > 0.0 {
                        (total_dist_ft - term_replay_dist_ft).max(0.0)
                    } else {
                        0.0
                    };

                    if !term_lever_schedule.is_empty() && tel.green_set_mph.is_some() {
                        let mut sched_lever = term_lever_schedule[0].1;
                        for &(st, lv) in &term_lever_schedule {
                            if rel_t >= st {
                                sched_lever = lv;
                            }
                        }
                        let in_final_stop = rel_t >= term_final_zero_t - 0.02;
                        if !in_final_stop && sched_lever <= 0.5 {
                            let next_pos = term_lever_schedule
                                .iter()
                                .find(|&&(st, lv)| st > rel_t && lv > 0.5)
                                .map(|&(_, lv)| lv)
                                .unwrap_or(5.5);
                            sched_lever = next_pos.clamp(5.0, 6.5);
                        }

                        let mut desired_lever = sched_lever;
                        if total_dist_ft > 0.0 && rem_total <= expected_stop_ft + 6.5 {
                            desired_lever = 0.0;
                        } else if sched_lever <= 0.5
                            && total_dist_ft > 0.0
                            && rem_total > expected_stop_ft + 12.0
                        {
                            desired_lever = term_speed.min(5.2).clamp(4.2, 5.2);
                        }

                        target_disp = desired_lever;
                        adjust_green_set_speed(
                            &cfg,
                            &self.driver,
                            desired_lever,
                            term_speed,
                            tel.green_set_mph,
                            t0,
                            false,
                            &mut last_green_sample,
                            &mut last_green_moved_at,
                            &mut last_fine_pulse_at,
                        );
                        reason = format!("Terminating at {sta_label} — braking to buffer");

                        let dist_ready =
                            total_dist_ft > 0.0 && rem_total <= expected_stop_ft + 7.0;
                        let ready_settle = (desired_lever <= 0.5
                            && (in_final_stop || dist_ready)
                            && (dist_ready
                                || (in_final_stop && rel_t >= max_end + 0.05)
                                || term_speed <= 1.0))
                            || rel_t >= (max_end + 28.0).max(45.0);
                        if ready_settle {
                            self.driver.release_all();
                            term_keys_active.clear();
                            term_phase = "REPLAY_SETTLE";
                            term_phase_since = t0;
                            term_stop_settled_since = None;
                        }
                    } else {
                        let mut desired_held = Vec::new();
                        for (kn, td, tu) in &term_keys_plan {
                            if *td <= rel_t && rel_t < *tu && !desired_held.contains(kn) {
                                desired_held.push(kn.clone());
                            }
                        }
                        term_keys_active.retain(|k| {
                            if !desired_held.contains(k) {
                                self.driver.key_up(k);
                                false
                            } else {
                                true
                            }
                        });
                        for k in desired_held {
                            if !term_keys_active.contains(&k) {
                                self.driver.key_down(&k);
                                term_keys_active.push(k);
                            }
                        }
                        if rel_t >= max_end + 0.05 {
                            for k in term_keys_active.drain(..) {
                                self.driver.key_up(&k);
                            }
                            term_phase = "REPLAY_SETTLE";
                            term_phase_since = t0;
                            term_stop_settled_since = None;
                        }
                    }
                } else if term_phase == "REPLAY_SETTLE" {
                    let (t_delay, t_hold) = prof
                        .and_then(|p| p.door_key_rule.as_ref())
                        .map(|r| {
                            (
                                r.delay_after_stop_sec.clamp(0.35, 0.85),
                                r.hold_duration_sec.clamp(0.12, 0.22),
                            )
                        })
                        .unwrap_or((0.45, 0.12));
                    let settle_elapsed = t0 - term_phase_since;
                    let dead_stopped = (term_speed <= 0.35
                        && tel.speed_mph.map_or(true, |s| s <= 0.5)
                        && tel.green_set_mph.map_or(true, |g| g <= 1.0))
                        || (settle_elapsed >= 4.0 && term_speed <= 1.0);

                    if dead_stopped {
                        self.driver.release_all();
                        let ss = *term_stop_settled_since.get_or_insert(t0);
                        if (t0 - ss) >= t_delay {
                            term_buffer_baseline = tel.buffer_warning_count;
                            self.driver.tap(d_key, t_hold);
                            term_phase = "VERIFY_TERMINATE";
                            term_phase_since = t0;
                            term_open_off_since = None;
                            term_t_retried = false;
                            term_new_toast_since = None;
                        }
                    } else {
                        term_stop_settled_since = None;
                        self.driver.key_up(w_key);
                        self.driver.key_down(s_key);
                    }
                    reason = format!("Terminating at {sta_label} — stopping at buffer");
                } else if term_phase == "VERIFY_TERMINATE" {
                    self.driver.release_all();
                    let vt_elapsed = t0 - term_phase_since;
                    if tel.buffer_warning_count < term_buffer_baseline {
                        term_buffer_baseline = tel.buffer_warning_count;
                    }
                    if vt_elapsed >= 0.40 && tel.buffer_warning_count > term_buffer_baseline {
                        if term_new_toast_since.is_none() {
                            term_new_toast_since = Some(t0);
                        }
                    } else {
                        term_new_toast_since = None;
                    }
                    let new_toast_confirmed =
                        term_new_toast_since.map_or(false, |ts| (t0 - ts) >= 0.15);

                    if !tel.doors_open_glow && vt_elapsed >= 0.45 {
                        let oo = *term_open_off_since.get_or_insert(t0);
                        if (t0 - oo) >= 0.45 {
                            term_profile = None;
                            term_phase = "NONE";
                            approached_station = false;
                            platform_entered = false;
                            dwell_started_at = Some(t0);
                            door_stage = "BOARDING";
                            door_stage_since = t0;
                            door_glow_off_since = Some(t0);
                            close_blue_stable_since = None;
                            door_retry_count = 0;
                            term_dwell_active = true;
                            reason = format!("Passengers unloading at {sta_label}");
                        }
                    } else if !term_t_retried
                        && !new_toast_confirmed
                        && vt_elapsed >= 1.15
                        && tel.doors_open_glow
                    {
                        term_open_off_since = None;
                        term_t_retried = true;
                        term_buffer_baseline = tel.buffer_warning_count;
                        term_new_toast_since = None;
                        self.driver.tap(d_key, 0.13);
                        reason = format!("Trying to open doors at {sta_label}");
                    } else if new_toast_confirmed
                        || (term_t_retried && vt_elapsed >= 2.40 && tel.doors_open_glow)
                    {
                        term_open_off_since = None;
                        term_new_toast_since = None;
                        term_buffer_baseline =
                            term_buffer_baseline.max(tel.buffer_warning_count);
                        if cfg.terminating.auto_buffer_retry
                            && term_buffer_retries < cfg.terminating.max_buffer_retries
                        {
                            term_buffer_retries += 1;
                            term_phase = "BUFFER_NUDGE_FWD";
                            term_phase_since = t0;
                            term_t_retried = false;
                            self.driver.key_up(s_key);
                            self.driver.key_down(w_key);
                            reason = format!(
                                "Moving closer to buffer ({}/{})",
                                term_buffer_retries, cfg.terminating.max_buffer_retries
                            );
                        } else {
                            term_profile = None;
                            term_phase = "NONE";
                            dwell_started_at = Some(t0);
                            door_stage = "WAIT_OPEN";
                            door_stage_since = t0;
                            term_dwell_active = true;
                            reason = format!("Stopped at {sta_label}");
                        }
                    } else {
                        term_open_off_since = None;
                    }
                } else if term_phase == "BUFFER_NUDGE_FWD" {
                    let nudge_elapsed = t0 - term_phase_since;
                    let eff_nudge_w = cfg.terminating.buffer_nudge_w_sec.clamp(0.35, 1.50);
                    let vis_close = nudge_elapsed >= 0.35
                        && vis_active
                        && vis_scale.map_or(false, |s| s >= 0.96);
                    if nudge_elapsed >= eff_nudge_w || term_speed >= 4.0 || vis_close {
                        self.driver.key_up(w_key);
                        self.driver.key_down(s_key);
                        term_phase = "BUFFER_NUDGE_STOP";
                        term_phase_since = t0;
                        term_stop_settled_since = None;
                    } else {
                        self.driver.key_up(s_key);
                        self.driver.key_down(w_key);
                    }
                    reason = format!(
                        "Moving closer to buffer ({}/{})",
                        term_buffer_retries, cfg.terminating.max_buffer_retries
                    );
                } else if term_phase == "BUFFER_NUDGE_STOP" {
                    let stop_elapsed = t0 - term_phase_since;
                    let dead_stopped = (term_speed <= 0.35
                        && tel.speed_mph.map_or(true, |s| s <= 0.5)
                        && tel.green_set_mph.map_or(true, |g| g <= 1.0))
                        || (stop_elapsed >= 4.0 && term_speed <= 1.0);
                    if dead_stopped {
                        self.driver.release_all();
                        let ss = *term_stop_settled_since.get_or_insert(t0);
                        if (t0 - ss) >= 0.65 {
                            term_buffer_baseline = tel.buffer_warning_count;
                            self.driver.tap(d_key, 0.13);
                            term_phase = "VERIFY_TERMINATE";
                            term_phase_since = t0;
                            term_open_off_since = None;
                            term_t_retried = false;
                            term_new_toast_since = None;
                        }
                    } else {
                        term_stop_settled_since = None;
                        self.driver.key_up(w_key);
                        self.driver.key_down(s_key);
                    }
                    reason = format!(
                        "Stopping to open doors ({}/{})",
                        term_buffer_retries, cfg.terminating.max_buffer_retries
                    );
                }

                let term_vis_prog = if matches!(term_phase, "REPLAY_SETTLE" | "VERIFY_TERMINATE") {
                    1.0
                } else if matches!(term_phase, "BUFFER_NUDGE_FWD" | "BUFFER_NUDGE_STOP") {
                    if term_phase == "BUFFER_NUDGE_FWD" {
                        0.96
                    } else {
                        1.0
                    }
                } else if vis_active && vis_rem_ft < 900.0 && total_dist_ft > 1.0 {
                    (1.0 - (vis_rem_ft / total_dist_ft)).clamp(0.0, 1.0)
                } else if total_dist_ft > 1.0 {
                    (term_replay_dist_ft / total_dist_ft).clamp(0.0, 1.0)
                } else {
                    0.5
                };

                if let Ok(mut t) = self.telemetry.lock() {
                    t.active_limit_mph = active_limit;
                    t.manual_override_mph = manual_override_mph;
                    t.detected_max_speed_mph = detected_train_max_mph;
                    t.state = DriveState::Terminating;
                    t.target_speed_mph = target_disp;
                    t.reason = reason;
                    t.track_view_mode = TrackViewMode::StationRailway;
                    t.track_progress = term_vis_prog;
                    t.track_red_dot = false;
                    t.prev_station_name = prev_station_name.clone();
                    t.next_is_terminating = true;
                    t.skip_station_active = false;
                    t.wait_at_station_sec = wait_at_station_sec;
                    t.wait_remaining_sec = 0.0;
                    let held = self.driver.held_keys_snapshot();
                    self.logger.record_telemetry(&t, &held, t0, "");
                }
                thread::sleep(interval);
                continue;
            }

            // 1. Verified Door Cycle State Machine
            if let Some(dwell_t0) = dwell_started_at {
                self.driver.release_all();
                push_ceiling_green = None;
                push_ceiling_since = None;
                speed_plateau_val = None;
                speed_plateau_since = None;
                drive_open_mag_since = None;
                drive_close_blue_since = None;

                let elapsed = t0 - dwell_t0;
                let stage_elapsed = t0 - door_stage_since;
                let mut state = DriveState::StationDwell;
                let mut reason = format!("Stopped at {sta_label}");
                let mut wait_rem = 0.0_f64;

                if !cfg.safety.auto_doors {
                    if elapsed >= 3.0 {
                        door_stage = "DONE";
                    } else {
                        reason = format!("Stopped at {sta_label} ({:.0}s)", 3.0 - elapsed);
                    }
                } else if cfg.safety.use_door_icon_glow {
                    match door_stage {
                        "WAIT_OPEN" => {
                            if tel.doors_open_glow
                                || tel.dispatch_cue == DispatchCue::OpenDoors
                                || stage_elapsed >= 2.2
                            {
                                term_buffer_baseline = tel.buffer_warning_count;
                                self.driver.tap(&cfg.keybinds.doors, 0.085);
                                door_stage = "VERIFY_OPEN";
                                door_stage_since = t0;
                                door_glow_off_since = None;
                                close_blue_stable_since = None;
                                close_bar_seen = false;
                                door_retry_count = 0;
                                reason = format!("Opening doors at {sta_label}");
                            } else {
                                reason = format!("Waiting to open doors at {sta_label}");
                            }
                        }
                        "VERIFY_OPEN" => {
                            if cfg.terminating.auto_buffer_retry
                                && stage_elapsed >= 0.40
                                && tel.buffer_warning_count > term_buffer_baseline
                                && term_buffer_retries < cfg.terminating.max_buffer_retries
                            {
                                term_buffer_baseline = tel.buffer_warning_count;
                                term_buffer_retries += 1;
                                dwell_started_at = None;
                                door_stage = "NONE";
                                term_phase = "BUFFER_NUDGE_FWD";
                                term_phase_since = t0;
                                term_t_retried = false;
                                term_new_toast_since = None;
                                term_open_off_since = None;
                                self.driver.key_up(&cfg.keybinds.throttle_down);
                                self.driver.key_down(&cfg.keybinds.throttle_up);
                                reason = format!(
                                    "Moving closer to buffer ({}/{})",
                                    term_buffer_retries, cfg.terminating.max_buffer_retries
                                );
                            } else if !tel.doors_open_glow {
                                let go = *door_glow_off_since.get_or_insert(t0);
                                if (t0 - go) >= 0.35
                                    || tel.dispatch_cue == DispatchCue::Boarding
                                {
                                    door_stage = "BOARDING";
                                    door_stage_since = t0;
                                    door_glow_off_since = Some(t0);
                                    close_blue_stable_since = None;
                                    if wait_at_station_sec > 0 && !term_dwell_active {
                                        wait_open_started_at = Some(t0);
                                    }
                                }
                            } else {
                                door_glow_off_since = None;
                                if stage_elapsed >= 1.6 * (door_retry_count as f64 + 1.0)
                                    && door_retry_count < 2
                                {
                                    door_retry_count += 1;
                                    self.driver.tap(&cfg.keybinds.doors, 0.09);
                                } else if stage_elapsed >= 5.0 {
                                    door_stage = "BOARDING";
                                    door_stage_since = t0;
                                    door_glow_off_since = None;
                                    close_blue_stable_since = None;
                                    if wait_at_station_sec > 0 && !term_dwell_active {
                                        wait_open_started_at = Some(t0);
                                    }
                                }
                            }
                            reason = format!("Opening doors at {sta_label}");
                        }
                        "BOARDING" => {
                            let mut waiting_open_hold = false;
                            if wait_at_station_sec > 0 && !term_dwell_active {
                                let ws = *wait_open_started_at.get_or_insert(t0);
                                wait_rem =
                                    (wait_at_station_sec as f64 - (t0 - ws)).max(0.0);
                                if wait_rem > 0.0 {
                                    waiting_open_hold = true;
                                    close_blue_stable_since = None;
                                    reason = format!(
                                        "Waiting at {sta_label} — doors open ({}s left)",
                                        wait_rem.ceil() as u32
                                    );
                                } else {
                                    wait_at_station_sec = 0;
                                    wait_open_started_at = None;
                                    wait_rem = 0.0;
                                }
                            }

                            if !waiting_open_hold {
                                if tel.signal == SignalAspect::Red
                                    && cfg.safety.spad_guard_enabled
                                {
                                    close_blue_stable_since = None;
                                    reason = format!(
                                        "Boarding at {sta_label} — waiting for Red signal"
                                    );
                                } else if tel.doors_yellow_orange_flash {
                                    close_blue_stable_since = None;
                                    reason = format!("Passengers boarding at {sta_label}");
                                } else if stage_elapsed >= 1.5 && tel.doors_close_blue_glow {
                                    let cb = *close_blue_stable_since.get_or_insert(t0);
                                    if (t0 - cb) >= 2.0 {
                                        self.driver.tap(&cfg.keybinds.doors, 0.085);
                                        door_stage = "VERIFY_CLOSE";
                                        door_stage_since = t0;
                                        door_glow_off_since = None;
                                        close_blue_stable_since = None;
                                        close_bar_seen = false;
                                        door_retry_count = 0;
                                        reason = format!("Closing doors at {sta_label}");
                                    } else {
                                        reason = format!("Passengers boarding at {sta_label}");
                                    }
                                } else {
                                    close_blue_stable_since = None;
                                    reason = if term_dwell_active {
                                        format!("Passengers unloading at {sta_label}")
                                    } else {
                                        format!("Passengers boarding at {sta_label}")
                                    };
                                }
                            }
                        }
                        "VERIFY_CLOSE" => {
                            let closing_bar_active = tel.dispatch_bar_visible
                                || tel.dispatch_cue == DispatchCue::CloseDoors;
                            if closing_bar_active {
                                close_bar_seen = true;
                            }
                            let icons_cleared = !tel.doors_close_blue_glow
                                && !tel.doors_open_glow
                                && !tel.doors_yellow_orange_flash;
                            if icons_cleared
                                && (!closing_bar_active || stage_elapsed >= 8.5)
                            {
                                let go = *door_glow_off_since.get_or_insert(t0);
                                let settled = t0 - go;
                                if (close_bar_seen && settled >= 0.18)
                                    || (!close_bar_seen
                                        && stage_elapsed >= 2.6
                                        && settled >= 0.45)
                                {
                                    door_stage = "DONE";
                                    close_bar_seen = false;
                                }
                            } else {
                                door_glow_off_since = None;
                                if tel.doors_close_blue_glow
                                    && !closing_bar_active
                                    && !tel.doors_yellow_orange_flash
                                    && tel.signal != SignalAspect::Red
                                    && stage_elapsed >= 2.2 * (door_retry_count as f64 + 1.0)
                                    && door_retry_count < 3
                                {
                                    door_retry_count += 1;
                                    self.driver.tap(&cfg.keybinds.doors, 0.09);
                                }
                            }
                            reason = format!("Closing doors at {sta_label}");
                        }
                        _ => {}
                    }
                } else if elapsed >= cfg.safety.door_dwell_sec {
                    door_stage = "DONE";
                }

                if door_stage == "DONE" {
                    if tel.signal == SignalAspect::Red && cfg.safety.spad_guard_enabled {
                        state = DriveState::SignalHold;
                        reason = "Holding at Red signal".to_string();
                    } else if term_dwell_active {
                        state = DriveState::Terminating;
                        reason = format!(
                            "Terminated at {sta_label} — waiting for Schedule Summary"
                        );
                    } else {
                        if cfg.safety.horn_on_depart {
                            self.driver.tap(&cfg.keybinds.horn, 0.22);
                        }
                        dwell_started_at = None;
                        door_stage = "NONE";
                        door_glow_off_since = None;
                        close_blue_stable_since = None;
                        close_bar_seen = false;
                        door_retry_count = 0;
                        term_dwell_active = false;
                        wait_open_started_at = None;
                        approached_station = false;
                        platform_entered = false;
                        platform_signal_locked = false;
                        platform_final_brake_latched = false;
                        platform_rolled_miles = 0.0;
                        if !tel.station_name.is_empty() {
                            prev_station_name = tel.station_name.clone();
                        }
                        leg_station_key.clear();
                        leg_total_miles = None;
                        last_seen_station_dist = None;
                        last_valid_leg_progress = 0.0;
                        station_cleared_until = t0 + 18.0;
                        must_leave_station_before_redwell = true;
                        self.clear_distance_flag.store(true, Ordering::Release);
                        state = DriveState::Departing;
                        reason = format!("Departing {sta_label}");
                    }
                }

                if let Ok(mut t) = self.telemetry.lock() {
                    t.active_limit_mph = active_limit;
                    t.manual_override_mph = manual_override_mph;
                    t.detected_max_speed_mph = detected_train_max_mph;
                    t.state = state;
                    t.target_speed_mph = 0.0;
                    t.reason = reason;
                    t.track_view_mode = TrackViewMode::StationRailway;
                    t.track_progress = 1.0;
                    t.track_red_dot =
                        tel.signal == SignalAspect::Red && cfg.safety.spad_guard_enabled;
                    t.prev_station_name = prev_station_name.clone();
                    t.next_is_terminating = next_is_term;
                    t.skip_station_active = skip_active;
                    t.wait_at_station_sec = wait_at_station_sec;
                    t.wait_remaining_sec = wait_rem;
                    let held = self.driver.held_keys_snapshot();
                    self.logger.record_telemetry(&t, &held, t0, "");
                }
                thread::sleep(interval);
                continue;
            }

            // 1b. While-Driving Door Icon Safety Watch
            if cfg.safety.auto_doors && cfg.safety.use_door_icon_glow {
                if speed <= 2.5 && (tel.doors_close_blue_glow || tel.doors_yellow_orange_flash) {
                    self.driver.release_all();
                    dwell_started_at = Some(t0);
                    door_stage = "BOARDING";
                    door_stage_since = t0 - 2.0;
                    if wait_at_station_sec > 0 && wait_open_started_at.is_none() {
                        wait_open_started_at = Some(t0);
                    }
                    close_blue_stable_since =
                        if tel.doors_close_blue_glow && wait_at_station_sec == 0 {
                            Some(t0)
                        } else {
                            None
                        };
                    if let Ok(mut t) = self.telemetry.lock() {
                        t.state = DriveState::StationDwell;
                        t.target_speed_mph = 0.0;
                        t.reason = format!("Passengers boarding at {sta_label}");
                    }
                    thread::sleep(interval);
                    continue;
                }

                if !skip_active
                    && speed <= 1.5
                    && tel.doors_open_glow
                    && !tel.doors_yellow_orange_flash
                {
                    let om = *drive_open_mag_since.get_or_insert(t0);
                    if (t0 - om) >= 0.35 && (t0 - last_drive_door_tap) >= 2.5 {
                        self.driver.tap(&cfg.keybinds.doors, 0.085);
                        last_drive_door_tap = t0;
                        drive_open_mag_since = None;
                    }
                } else {
                    drive_open_mag_since = None;
                }

                if wait_at_station_sec == 0
                    && tel.doors_close_blue_glow
                    && !tel.doors_yellow_orange_flash
                    && !(tel.signal == SignalAspect::Red
                        && speed <= 2.0
                        && cfg.safety.spad_guard_enabled)
                {
                    let cb = *drive_close_blue_since.get_or_insert(t0);
                    if (t0 - cb) >= 2.0 && (t0 - last_drive_door_tap) >= 2.5 {
                        self.driver.tap(&cfg.keybinds.doors, 0.085);
                        last_drive_door_tap = t0;
                        drive_close_blue_since = None;
                    }
                } else {
                    drive_close_blue_since = None;
                }
            }

            // 2. Platform-End Signal Detection & Terminating Platform Anchor Detection
            let can_stop_for_station = t0 > station_cleared_until
                && !must_leave_station_before_redwell
                && !skip_active;
            let mut signal_is_platform_end = false;

            if can_stop_for_station {
                if let Some(d) = dist {
                    if d > 0.03 {
                        approached_station = true;
                        if platform_entered && d > 0.14 {
                            platform_entered = false;
                            platform_signal_locked = false;
                            platform_final_brake_latched = false;
                            platform_rolled_miles = 0.0;
                        }
                    } else if !platform_entered
                        && d <= 0.015
                        && (approached_station || speed >= 3.0)
                    {
                        platform_entered = true;
                        platform_rolled_miles = 0.0;
                    }
                }

                if let (Some(d), Some(sd)) = (dist, sig_dist) {
                    if d <= 0.90 && sd >= (d + 0.012) && sd <= (d + 0.26) {
                        signal_is_platform_end = true;
                        if d <= 0.20 {
                            platform_signal_locked = true;
                        }
                    }
                } else if platform_entered && sig_dist.map_or(false, |sd| sd <= 0.22) {
                    signal_is_platform_end = true;
                    platform_signal_locked = true;
                }
            }

            let mut matched_term_profile: Option<TerminatingProfile> = None;
            if cfg.terminating.enabled && can_stop_for_station {
                if let Some(cand) = matched_lookup {
                    if dist.map_or(true, |d| d <= 0.65) {
                        matched_term_profile = Some(cand.clone());
                        term_profile = Some(cand);
                        term_phase = "APPROACH";
                    }
                } else if term_phase == "APPROACH"
                    && term_profile.is_some()
                    && dist.map_or(true, |d| d <= 0.72)
                {
                    let cur_sk = normalize_station_key(&tel.station_name);
                    let prof_sk =
                        normalize_station_key(&term_profile.as_ref().unwrap().station);
                    if !cur_sk.is_empty()
                        && cur_sk != prof_sk
                        && SCR_STATIONS.iter().any(|s| s.to_lowercase() == cur_sk)
                    {
                        term_profile = None;
                        term_phase = "NONE";
                    } else {
                        matched_term_profile = term_profile.clone();
                    }
                } else if term_phase == "APPROACH" {
                    term_profile = None;
                    term_phase = "NONE";
                }

                if let Some(ref prof) = matched_term_profile {
                    signal_is_platform_end = false;
                    let near_plat = dist.map_or(true, |d| d <= 0.055);
                    if prof.anchor == "unlock" && near_plat && tel.doors_open_glow {
                        if term_unlock_glow_since.is_none() {
                            term_unlock_glow_since = Some(t0);
                        }
                    } else {
                        term_unlock_glow_since = None;
                    }

                    let unlock_steady =
                        term_unlock_glow_since.map_or(false, |ug| (t0 - ug) >= 0.06);
                    let unlock_fired = unlock_steady && (approached_station || speed >= 4.0);
                    let stn_zero_fired =
                        dist.map_or(false, |d| d <= 0.005) && (approached_station || speed >= 4.0);
                    let stick_fired = near_plat
                        && tel.buffer_stick_scale.map_or(false, |s| s >= 0.28)
                        && (approached_station || speed >= 4.0);

                    if unlock_fired || stn_zero_fired || stick_fired {
                        if unlock_fired {
                            term_target_first_ft = prof.first_brake_dist_ft;
                            term_target_total_ft = prof.total_stop_dist_ft;
                        } else {
                            term_target_first_ft = if prof.first_brake_dist_from_zero_ft > 0.0 {
                                prof.first_brake_dist_from_zero_ft
                            } else {
                                prof.first_brake_dist_ft
                            };
                            term_target_total_ft = if prof.total_stop_dist_from_zero_ft > 0.0 {
                                prof.total_stop_dist_from_zero_ft
                            } else {
                                prof.total_stop_dist_ft
                            };
                        }
                        term_phase = "REPLAY_ROLL";
                        term_phase_since = t0;
                        term_unlock_glow_since = None;
                        term_replay_dist_ft = 0.0;
                        term_buffer_retries = 0;
                        term_stop_settled_since = None;
                        buf_stick_hist.clear();
                        buf_stick_locked = false;
                        buf_stick_scale = None;
                        buf_stick_d_stop_ft = 24.0;
                        buf_stick_ref_dist_ft = None;
                        buf_stick_ref_scale = None;
                        thread::sleep(interval);
                        continue;
                    }
                }
            } else if term_phase == "APPROACH" {
                term_profile = None;
                term_phase = "NONE";
            }

            // Smooth signal distance interpolation between 0.01 mi HUD ticks
            if let Some(sd) = sig_dist {
                if sig_dist_anchor.map_or(true, |a| sd > a + 0.015) {
                    sig_dist_anchor = Some(sd);
                    sig_dist_smooth = Some(sd);
                } else if sd < sig_dist_anchor.unwrap() - 0.005 {
                    sig_dist_anchor = Some(sd);
                    sig_dist_smooth = Some((sd + 0.0045 - (speed / 3600.0) * 0.16).max(0.0));
                } else if let Some(sm) = sig_dist_smooth {
                    sig_dist_smooth = Some(
                        (sm - (speed / 3600.0) * dt_loop).max((sd - 0.0048).max(0.0)),
                    );
                } else {
                    sig_dist_smooth = Some(sd);
                }
            } else {
                sig_dist_anchor = None;
                sig_dist_smooth = None;
            }
            let eff_sig_dist = sig_dist_smooth.or(sig_dist);

            if platform_entered {
                platform_rolled_miles += (speed / 3600.0) * dt_loop;
            }
            let far_from_platform_signal = signal_is_platform_end
                && sig_dist.map_or(false, |sd| sd > sig_stop_buf + 0.004);
            if speed <= 0.6 && far_from_platform_signal {
                platform_final_brake_latched = false;
            }

            let mut usable_dist_to_stop: Option<f64> = None;
            let mut stop_mode = "none";
            if matched_term_profile.is_some() {
                stop_mode = "terminating_approach";
            } else if signal_is_platform_end && eff_sig_dist.is_some() && can_stop_for_station {
                usable_dist_to_stop = Some((eff_sig_dist.unwrap() - sig_stop_buf).max(0.0));
                stop_mode = "signal_end";
            } else if platform_entered && can_stop_for_station {
                usable_dist_to_stop = Some((roll_in_target - platform_rolled_miles).max(0.0));
                stop_mode = "roll_in";
            } else if dist.is_some() && can_stop_for_station {
                usable_dist_to_stop = Some((dist.unwrap() + roll_in_target - 0.004).max(0.0));
                stop_mode = "approach";
            }

            if matched_term_profile.is_none()
                && can_stop_for_station
                && !far_from_platform_signal
                && (platform_entered || dist.map_or(false, |d| d <= 0.02))
                && (tel.doors_open_glow || tel.dispatch_cue == DispatchCue::OpenDoors)
                && speed <= 10.0
            {
                usable_dist_to_stop = Some(0.0);
                stop_mode = "door_glow";
            }

            // 3. Platform Arrival Detection
            let stopped_cleanly = speed <= cfg.safety.stop_speed_threshold_mph + 0.5
                || (tel.green_set_mph.map_or(false, |g| g <= 1.0) && speed <= 3.0);
            let near_signal_stop = can_stop_for_station
                && !far_from_platform_signal
                && (platform_signal_locked || platform_entered)
                && usable_dist_to_stop.map_or(false, |u| {
                    u <= 0.0055
                        || (signal_is_platform_end
                            && sig_dist.map_or(false, |sd| sd <= sig_stop_buf + 0.004))
                });
            let door_ready_stop = matched_term_profile.is_none()
                && can_stop_for_station
                && !far_from_platform_signal
                && (tel.doors_open_glow || tel.dispatch_cue == DispatchCue::OpenDoors);

            if stopped_cleanly && (near_signal_stop || door_ready_stop) {
                self.driver.release_all();
                dwell_started_at = Some(t0);
                door_stage = "WAIT_OPEN";
                door_stage_since = t0;
                door_glow_off_since = None;
                close_blue_stable_since = None;
                close_bar_seen = false;
                door_retry_count = 0;
                term_dwell_active = false;
                approached_station = false;
                platform_entered = false;
                platform_signal_locked = false;
                platform_final_brake_latched = false;
                platform_rolled_miles = 0.0;

                if let Ok(mut t) = self.telemetry.lock() {
                    t.active_limit_mph = active_limit;
                    t.manual_override_mph = manual_override_mph;
                    t.detected_max_speed_mph = detected_train_max_mph;
                    t.state = DriveState::StationDwell;
                    t.target_speed_mph = 0.0;
                    t.reason = format!("Stopped at {sta_label}");
                    t.track_view_mode = TrackViewMode::StationRailway;
                    t.track_progress = 1.0;
                    t.track_red_dot =
                        tel.signal == SignalAspect::Red && cfg.safety.spad_guard_enabled;
                    t.prev_station_name = prev_station_name.clone();
                    t.next_is_terminating = next_is_term;
                    t.skip_station_active = false;
                    t.wait_at_station_sec = wait_at_station_sec;
                    t.wait_remaining_sec = wait_at_station_sec as f64;
                }
                thread::sleep(interval);
                continue;
            }

            // 4. Compute Target Speed
            let override_active = manual_override_mph.is_some();
            let limit_target = if let Some(ovr) = manual_override_mph {
                ovr
            } else {
                (active_limit - cfg.speed_rules.speed_limit_buffer_mph).max(15.0)
            };
            let mut signal_target = limit_target;
            let mut state = DriveState::Cruising;
            let mut signal_note = String::new();
            let mut braking_for_red = false;

            let red_is_terminating_buffer = matched_term_profile.is_some()
                && dist.is_some()
                && sig_dist.is_some()
                && sig_dist.unwrap() > dist.unwrap() + 0.015;

            if tel.signal == SignalAspect::Red
                && cfg.safety.spad_guard_enabled
                && !red_is_terminating_buffer
            {
                let red_stop_buf = sig_stop_buf.max(0.020);
                let red_sig_d = eff_sig_dist.or(sig_dist);
                if let Some(rsd) = red_sig_d.filter(|&x| x > red_stop_buf + 0.002) {
                    let red_usable = (rsd - red_stop_buf).max(0.0);
                    let red_slew_s = (tel.green_set_mph.unwrap_or(speed) / 40.0).min(0.55);
                    let red_stop_needed = scr_braking_distance_miles(
                        speed,
                        cfg.physics.brake_decel_base_mph_per_sec,
                        cfg.physics.brake_decel_slope_per_mph,
                        (cfg.physics.brake_ramp_up_sec - 0.15).max(1.0) + red_slew_s * 0.50,
                        0.92,
                    );
                    let red_curve = if speed > 1.0 && rsd <= 0.075 && red_usable <= red_stop_needed {
                        0.0
                    } else {
                        compute_braking_curve_speed(
                            &cfg.physics,
                            red_usable,
                            speed,
                            None,
                            0.78,
                            0.002,
                        )
                    };
                    signal_target = limit_target.min(red_curve);
                    if signal_target < limit_target - 0.5 {
                        braking_for_red = true;
                        state = DriveState::SignalHold;
                        signal_note = "Braking for Red signal".to_string();
                    }
                } else {
                    signal_target = 0.0;
                    braking_for_red = true;
                    state = DriveState::SignalHold;
                    signal_note = "Holding at Red signal".to_string();
                }
            } else if tel.signal == SignalAspect::SingleYellow && !override_active {
                signal_target = cfg.speed_rules.single_yellow_target_mph;
                signal_note = format!("Slowing to {:.0} mph (Single Yellow)", signal_target);
            } else if tel.signal == SignalAspect::DoubleYellow && !override_active {
                let dy = cfg.speed_rules.double_yellow_target_mph;
                if dy < limit_target {
                    signal_target = dy;
                    signal_note = format!("Caution {:.0} mph (Double Yellow)", dy);
                }
            }

            let mut station_target = limit_target;
            let mut braking_for_station = false;
            let mut terminating_approach_active = false;
            let mut term_entry_target = cfg.terminating.entry_speed_mph;

            if let Some(ref prof) = matched_term_profile {
                if can_stop_for_station {
                    term_entry_target = if cfg.terminating.match_recorded_entry_speed {
                        prof.entry_speed_mph
                    } else {
                        cfg.terminating.entry_speed_mph
                    };
                    let d_to_entry = (dist.unwrap_or(0.0) - 0.045).max(0.0);
                    station_target = if d_to_entry <= 0.005 {
                        term_entry_target
                    } else {
                        let curve = compute_braking_curve_speed(
                            &cfg.physics,
                            d_to_entry + 0.025,
                            speed,
                            None,
                            0.90,
                            0.002,
                        );
                        term_entry_target.max(curve)
                    };
                    if station_target < limit_target.min(signal_target) - 0.5
                        || dist.map_or(false, |d| d <= 0.12)
                    {
                        braking_for_station = true;
                        terminating_approach_active = true;
                        state = DriveState::Terminating;
                    }
                }
            } else if let Some(usable) = usable_dist_to_stop {
                if can_stop_for_station {
                    let dist_to_start = dist.unwrap_or(0.0);
                    if signal_is_platform_end && eff_sig_dist.is_some() {
                        let esd = eff_sig_dist.unwrap();
                        let st_slew_s = (tel.green_set_mph.unwrap_or(speed) / 40.0).min(0.55);
                        let stop_dist_needed = scr_braking_distance_miles(
                            speed,
                            cfg.physics.brake_decel_base_mph_per_sec,
                            cfg.physics.brake_decel_slope_per_mph,
                            (cfg.physics.brake_ramp_up_sec - 0.15).max(1.0) + st_slew_s * 0.50,
                            0.96,
                        );
                        if platform_final_brake_latched {
                            station_target = 0.0;
                        } else if usable <= 0.0012
                            || (speed > 1.0 && esd <= 0.065 && usable <= stop_dist_needed)
                        {
                            station_target = 0.0;
                            if esd <= sig_stop_buf + 0.0065 {
                                platform_final_brake_latched = true;
                            }
                        } else {
                            station_target = compute_station_target(
                                &cfg.physics,
                                usable,
                                speed,
                                platform_entered || (stop_mode == "signal_end" && dist_to_start <= 0.015),
                                dist_to_start,
                                cfg.safety.platform_entry_speed_mph,
                            );
                            if esd > sig_stop_buf + 0.0055 && usable > stop_dist_needed + 0.0020 {
                                station_target = station_target.max(5.0);
                            }
                        }
                    } else {
                        station_target = compute_station_target(
                            &cfg.physics,
                            usable,
                            speed,
                            platform_entered || (stop_mode == "signal_end" && dist_to_start <= 0.015),
                            dist_to_start,
                            cfg.safety.platform_entry_speed_mph,
                        );
                    }
                    if station_target < limit_target.min(signal_target) - 0.5 || platform_entered {
                        braking_for_station = true;
                        state = DriveState::ApproachingStation;
                    }
                }
            }

            let raw_target_speed = if tel.signal == SignalAspect::SingleYellow && !override_active {
                signal_target.min(station_target).max(0.0)
            } else {
                limit_target.min(signal_target).min(station_target).max(0.0)
            };

            // Detect train top-speed ceiling while cruising
            if state == DriveState::Cruising && !braking_for_station && !braking_for_red {
                update_train_max_speed(
                    &cfg,
                    &self.driver,
                    raw_target_speed,
                    speed,
                    tel.green_set_mph,
                    tel.blue_needle_mph,
                    t0,
                    &mut detected_train_max_mph,
                    &mut push_ceiling_green,
                    &mut push_ceiling_since,
                    &mut speed_plateau_val,
                    &mut speed_plateau_since,
                );
            } else {
                push_ceiling_green = None;
                push_ceiling_since = None;
                speed_plateau_val = None;
                speed_plateau_since = None;
            }

            let capped_by_train_max = detected_train_max_mph.map_or(false, |mx| {
                raw_target_speed > mx && !braking_for_station && !braking_for_red
            });
            let target_speed = if capped_by_train_max {
                raw_target_speed.min(detected_train_max_mph.unwrap())
            } else {
                raw_target_speed
            };

            let reason = if terminating_approach_active {
                format!("Terminating at {sta_label} — matching {:.0} mph", term_entry_target)
            } else if braking_for_station {
                format!("Braking into {sta_label}")
            } else if state == DriveState::SignalHold {
                if signal_note.is_empty() {
                    "Holding at Red signal".to_string()
                } else {
                    signal_note
                }
            } else if !signal_note.is_empty() {
                signal_note
            } else if skip_active {
                format!("Skipping {sta_label} at {:.0} mph", target_speed)
            } else if capped_by_train_max {
                if speed < target_speed - 3.0 {
                    format!("Accelerating to {:.0} mph (train max)", target_speed)
                } else {
                    format!("Cruising at {:.0} mph (train max)", target_speed)
                }
            } else if override_active {
                if speed < target_speed - 3.0 {
                    format!("Override: accelerating to {:.0} mph", target_speed)
                } else if speed > target_speed + 3.0 {
                    format!("Override: slowing to {:.0} mph", target_speed)
                } else {
                    format!("Override: cruising at {:.0} mph", target_speed)
                }
            } else if speed < target_speed - 3.0 {
                format!("Accelerating to {:.0} mph", target_speed)
            } else if speed > target_speed + 3.0 {
                format!("Slowing to {:.0} mph", target_speed)
            } else {
                format!("Cruising at {:.0} mph", target_speed)
            };

            adjust_green_set_speed(
                &cfg,
                &self.driver,
                target_speed,
                speed,
                tel.green_set_mph,
                t0,
                capped_by_train_max,
                &mut last_green_sample,
                &mut last_green_moved_at,
                &mut last_fine_pulse_at,
            );

            // Compute visual route line / top-down railway strip
            let cur_sk = normalize_station_key(&tel.station_name);
            if !cur_sk.is_empty() && !leg_station_key.is_empty() && cur_sk != leg_station_key {
                if prev_station_name.is_empty() {
                    prev_station_name = leg_station_key.clone();
                }
                leg_station_key = cur_sk;
                leg_total_miles = dist.filter(|&d| d > 0.02);
                last_seen_station_dist = dist;
                last_valid_leg_progress = 0.0;
                vis_dist_anchor = dist;
                vis_dist_smooth = dist;
            } else if !cur_sk.is_empty() && leg_station_key.is_empty() {
                leg_station_key = cur_sk;
            }

            let in_station_plat = can_stop_for_station
                && (platform_entered || (dist.map_or(false, |d| d <= 0.015) && approached_station));

            if let Some(d) = dist {
                if last_seen_station_dist.map_or(false, |ld| d > ld + 0.15) && !in_station_plat {
                    leg_total_miles = Some(d);
                    last_valid_leg_progress = 0.0;
                    vis_dist_anchor = Some(d);
                    vis_dist_smooth = Some(d);
                }
                if leg_total_miles.map_or(true, |lt| d > lt) {
                    leg_total_miles = Some(d);
                }
                if vis_dist_anchor.map_or(true, |va| (d - va).abs() >= 0.005) {
                    vis_dist_anchor = Some(d);
                    vis_dist_smooth = Some(d);
                } else if let Some(vs) = vis_dist_smooth {
                    if speed > 0.5 && dt_loop > 0.0 {
                        vis_dist_smooth =
                            Some((vs - (speed / 3600.0) * dt_loop).max((d - 0.011).max(0.0)));
                    }
                }
                last_seen_station_dist = Some(d);
            }

            let smooth_d = vis_dist_smooth.or(dist);
            let leg_prog = if let (Some(lt), Some(sd)) = (leg_total_miles, smooth_d) {
                if lt > 0.02 {
                    let p = (1.0 - (sd / lt)).clamp(0.0, 1.0);
                    last_valid_leg_progress = p;
                    p
                } else {
                    last_valid_leg_progress
                }
            } else {
                last_valid_leg_progress
            };

            let is_red_signal =
                tel.signal == SignalAspect::Red && cfg.safety.spad_guard_enabled;
            let (tv_mode, tv_prog, tv_red) = if in_station_plat {
                if platform_vis_total_miles.is_none() {
                    let span = usable_dist_to_stop
                        .filter(|&u| u > 0.015)
                        .unwrap_or_else(|| roll_in_target.max(0.04))
                        .max(0.03);
                    platform_vis_total_miles = Some(span);
                }
                let rem = usable_dist_to_stop.unwrap_or(0.0);
                let p = (1.0 - (rem / platform_vis_total_miles.unwrap().max(0.02))).clamp(0.0, 1.0);
                (TrackViewMode::StationRailway, p, is_red_signal)
            } else if braking_for_red
                || (is_red_signal
                    && !red_is_terminating_buffer
                    && sig_dist.map_or(true, |sd| sd <= 0.45))
            {
                let p = if let Some(sd) = sig_dist {
                    let ru = (sd - sig_stop_buf.max(0.018)).max(0.0);
                    if red_vis_start_miles.map_or(true, |rs| ru > rs) {
                        red_vis_start_miles = Some(ru.max(0.05));
                    }
                    (1.0 - (ru / red_vis_start_miles.unwrap().max(0.02))).clamp(0.0, 1.0)
                } else {
                    1.0
                };
                (TrackViewMode::RedRailway, p, true)
            } else {
                platform_vis_total_miles = None;
                red_vis_start_miles = None;
                (TrackViewMode::Line, leg_prog, false)
            };

            if let Ok(mut t) = self.telemetry.lock() {
                t.active_limit_mph = active_limit;
                t.manual_override_mph = manual_override_mph;
                t.detected_max_speed_mph = detected_train_max_mph;
                t.target_speed_mph = target_speed;
                t.state = state;
                t.reason = reason;
                t.track_view_mode = tv_mode;
                t.track_progress = tv_prog;
                t.track_red_dot = tv_red;
                t.prev_station_name = prev_station_name.clone();
                t.next_is_terminating = next_is_term;
                t.skip_station_active = skip_active;
                t.wait_at_station_sec = wait_at_station_sec;
                t.wait_remaining_sec = 0.0;
                let held = self.driver.held_keys_snapshot();
                self.logger.record_telemetry(&t, &held, t0, "");
            }

            let elapsed = loop_start.elapsed();
            if elapsed < interval {
                thread::sleep(interval - elapsed);
            }
        }

        if let Some(hk) = holding_startup_key.take() {
            self.driver.key_up(&hk);
        }
        self.driver.release_all();
    }
}

#[allow(clippy::too_many_arguments)]
fn resolve_active_limit(
    cfg: &AppConfig,
    tel: &SharedTelemetry,
    now: f64,
    last_valid_limit_mph: &mut f64,
    red_stable_val: &mut Option<f64>,
    red_stable_since: &mut f64,
    manual_override_mph: &mut Option<f64>,
    override_baseline_limit: &mut Option<f64>,
) -> f64 {
    let ignore_set = &cfg.speed_rules.ignore_limits_mph;
    let ocr_fresh = (now - tel.ocr_limit_updated_at) <= 2.5;
    let ocr_valid = tel.ocr_limit_mph.and_then(|l| {
        let li = l.round() as i32;
        if l > 12.5 && !ignore_set.contains(&li) && (15..=150).contains(&li) {
            Some(li as f64)
        } else {
            None
        }
    });

    let red_valid = tel.red_limit_mph.and_then(|r| {
        if r > 12.5 && r <= 145.0 {
            let snapped = ((r / 5.0).round() as i32) * 5;
            if !ignore_set.contains(&snapped) && (15..=150).contains(&snapped) {
                return Some(snapped as f64);
            }
        }
        None
    });

    if let Some(rv) = red_valid {
        if red_stable_val.map_or(true, |prev| (rv - prev).abs() >= 4.0) {
            *red_stable_val = Some(rv);
            *red_stable_since = now;
        }
    } else {
        *red_stable_val = None;
        *red_stable_since = 0.0;
    }
    let red_steady = red_valid.is_some() && (now - *red_stable_since) >= 0.35;

    if let (Some(ov), Some(rv)) = (ocr_valid, red_valid) {
        if ocr_fresh {
            if (ov - rv).abs() <= 6.0 {
                *last_valid_limit_mph = ov;
            } else if tel.ocr_limit_disagree_streak >= 3 && (ov >= 100.0 || !red_steady) {
                *last_valid_limit_mph = ov;
            } else if red_steady {
                *last_valid_limit_mph = rv;
            }
        } else if red_steady {
            *last_valid_limit_mph = rv;
        }
    } else if let Some(rv) = red_valid {
        if red_steady || ocr_valid.is_none() {
            *last_valid_limit_mph = rv;
        }
    } else if let Some(ov) = ocr_valid {
        *last_valid_limit_mph = ov;
    }

    if let (Some(ovr), Some(base)) = (*manual_override_mph, *override_baseline_limit) {
        if (*last_valid_limit_mph - base).abs() >= 4.0 {
            let _ = ovr;
            *manual_override_mph = None;
            *override_baseline_limit = None;
        }
    }

    *last_valid_limit_mph
}

#[allow(clippy::too_many_arguments)]
fn update_train_max_speed(
    cfg: &AppConfig,
    driver: &InputDriver,
    desired_target_mph: f64,
    actual_speed_mph: f64,
    green_set_mph: Option<f64>,
    blue_needle_mph: Option<f64>,
    now: f64,
    detected_train_max_mph: &mut Option<f64>,
    push_ceiling_green: &mut Option<f64>,
    push_ceiling_since: &mut Option<f64>,
    speed_plateau_val: &mut Option<f64>,
    speed_plateau_since: &mut Option<f64>,
) {
    if detected_train_max_mph.is_some() {
        return;
    }
    let w_key = &cfg.keybinds.throttle_up;
    let w_held = driver.held_keys_snapshot().iter().any(|k| k == w_key);

    if let Some(g) = green_set_mph {
        if desired_target_mph >= g + 4.5 && g >= 35.0 && w_held {
            if push_ceiling_green.map_or(true, |prev| g > prev + 1.8) {
                *push_ceiling_green = Some(g);
                *push_ceiling_since = Some(now);
            } else if let Some(since) = *push_ceiling_since {
                if (now - since) >= 2.5 {
                    let snapped = (((g + 1.0) / 5.0).round() as i32 * 5).clamp(35, 125) as f64;
                    *detected_train_max_mph = Some(snapped);
                    driver.key_up(w_key);
                    *push_ceiling_green = None;
                    *push_ceiling_since = None;
                    return;
                }
            }
        } else {
            *push_ceiling_green = None;
            *push_ceiling_since = None;
        }
    }

    let probe_speed = blue_needle_mph
        .filter(|&b| (0.0..=140.0).contains(&b))
        .unwrap_or(actual_speed_mph);

    if probe_speed >= 40.0
        && desired_target_mph >= probe_speed + 6.0
        && green_set_mph.map_or(true, |g| g >= probe_speed + 6.0)
    {
        if speed_plateau_val.map_or(true, |pv| probe_speed > pv + 0.9) {
            *speed_plateau_val = Some(probe_speed);
            *speed_plateau_since = Some(now);
        } else if (probe_speed - speed_plateau_val.unwrap()).abs() <= 0.9 {
            if let Some(since) = *speed_plateau_since {
                if (now - since) >= 6.0 {
                    let snapped =
                        (((probe_speed + 1.0) / 5.0).round() as i32 * 5).clamp(40, 125) as f64;
                    *detected_train_max_mph = Some(snapped);
                    driver.key_up(w_key);
                    *speed_plateau_val = None;
                    *speed_plateau_since = None;
                }
            }
        } else {
            *speed_plateau_val = Some(probe_speed);
            *speed_plateau_since = Some(now);
        }
    } else {
        *speed_plateau_val = None;
        *speed_plateau_since = None;
    }
}

#[allow(clippy::too_many_arguments)]
fn adjust_green_set_speed(
    cfg: &AppConfig,
    driver: &InputDriver,
    target_speed_mph: f64,
    actual_speed_mph: f64,
    green_set_mph: Option<f64>,
    now: f64,
    forbid_brake_for_max: bool,
    last_green_sample: &mut Option<f64>,
    last_green_moved_at: &mut f64,
    last_fine_pulse_at: &mut f64,
) {
    let w_key = &cfg.keybinds.throttle_up;
    let s_key = &cfg.keybinds.throttle_down;
    let tol_mph = cfg.dial_control.dot_mph_tolerance;

    if let Some(g) = green_set_mph {
        if last_green_sample.map_or(true, |prev| (g - prev).abs() >= 1.0) {
            *last_green_sample = Some(g);
            *last_green_moved_at = now;
        }
    }

    if target_speed_mph <= 0.5 {
        driver.key_up(w_key);
        if green_set_mph.map_or(false, |g| g <= 1.0) && actual_speed_mph <= 1.2 {
            driver.key_up(s_key);
        } else {
            driver.key_down(s_key);
            if driver.hold_duration(s_key) > 1.2 && (now - *last_green_moved_at) > 1.0 {
                driver.recycle_hold(s_key);
                *last_green_moved_at = now;
            }
        }
        return;
    }

    if cfg.dial_control.use_green_red_dot_dial {
        if let Some(g) = green_set_mph {
            let mut desired_green = target_speed_mph;
            if !forbid_brake_for_max
                && cfg.dial_control.ocr_double_check
                && actual_speed_mph > target_speed_mph + 2.0
            {
                let overshoot = actual_speed_mph - target_speed_mph;
                desired_green = (target_speed_mph - (overshoot * 1.4).max(3.0)).max(0.0);
            }
            let err_mph = desired_green - g;

            if forbid_brake_for_max && err_mph <= tol_mph {
                driver.key_up(w_key);
                driver.key_up(s_key);
                return;
            }
            if err_mph.abs() <= tol_mph {
                driver.key_up(w_key);
                driver.key_up(s_key);
                return;
            }
            if err_mph > 6.5 {
                driver.key_up(s_key);
                driver.key_down(w_key);
                if driver.hold_duration(w_key) > 1.1 && (now - *last_green_moved_at) > 1.0 {
                    driver.recycle_hold(w_key);
                    *last_green_moved_at = now;
                }
                return;
            }
            if err_mph < -6.5 {
                driver.key_up(w_key);
                driver.key_down(s_key);
                if driver.hold_duration(s_key) > 1.1 && (now - *last_green_moved_at) > 1.0 {
                    driver.recycle_hold(s_key);
                    *last_green_moved_at = now;
                }
                return;
            }

            driver.key_up(w_key);
            driver.key_up(s_key);
            if err_mph.abs() > 2.5 {
                if (now - *last_fine_pulse_at) >= 0.14 {
                    *last_fine_pulse_at = now;
                    driver.tap(if err_mph > 0.0 { w_key } else { s_key }, 0.080);
                }
            } else if (now - *last_fine_pulse_at) >= 0.16 {
                *last_fine_pulse_at = now;
                driver.tap(if err_mph > 0.0 { w_key } else { s_key }, 0.035);
            }
            return;
        }
    }

    let spd_err = target_speed_mph - actual_speed_mph;
    if (forbid_brake_for_max && spd_err <= 2.0) || spd_err.abs() <= 2.0 {
        driver.key_up(w_key);
        driver.key_up(s_key);
    } else if spd_err > 2.0 {
        driver.key_up(s_key);
        if (now - *last_fine_pulse_at) >= 0.18 {
            *last_fine_pulse_at = now;
            driver.tap(w_key, 0.065);
        }
    } else {
        driver.key_up(w_key);
        if (now - *last_fine_pulse_at) >= 0.18 {
            *last_fine_pulse_at = now;
            driver.tap(s_key, 0.065);
        }
    }
}