use enigo::{Button, Coordinate, Direction, Enigo, Key, Keyboard, Mouse, Settings};
use rdev::{listen, Event, EventType, Key as RdevKey};
use std::collections::{HashMap, HashSet};
use std::sync::Mutex;
use std::thread;
use std::time::{Duration, Instant};

fn is_roblox_game_title(title: &str) -> bool {
    let t = title.trim();
    t == "Roblox" || (t.starts_with("Roblox") && !t.contains("Studio"))
}

pub fn get_foreground_window_title() -> String {
    match active_win_pos_rs::get_active_window() {
        Ok(win) => win.title,
        Err(_) => String::new(),
    }
}

pub fn is_roblox_focused() -> bool {
    is_roblox_game_title(&get_foreground_window_title())
}

/// Returns (vx0, vy0, vx1, vy1) of the Roblox game window in monitor-local pixels.
pub fn get_roblox_client_rect_on_monitor(
    mon_left: i32,
    mon_top: i32,
    mon_width: u32,
    mon_height: u32,
) -> (i32, i32, i32, i32) {
    let mw = mon_width as i32;
    let mh = mon_height as i32;

    if let Ok(windows) = xcap::Window::all() {
        for win in windows {
            let minimized = win.is_minimized().unwrap_or(false);
            let title = win.title().unwrap_or_default();
            if !minimized && is_roblox_game_title(&title) {
                let wx = win.x().unwrap_or(0);
                let wy = win.y().unwrap_or(0);
                let ww = win.width().unwrap_or(mon_width) as i32;
                let wh = win.height().unwrap_or(mon_height) as i32;

                let title_offset = if cfg!(target_os = "macos") { 28 } else { 30 };
                let vx0 = (wx - mon_left).max(0).min(mw - 10);
                let vy0 = (wy + title_offset - mon_top).max(0).min(mh - 10);
                let vx1 = (wx + ww - mon_left).max(vx0 + 200).min(mw);
                let vy1 = (wy + wh - mon_top).max(vy0 + 200).min(mh);
                return (vx0, vy0, vx1, vy1);
            }
        }
    }
    (0, 0, mw, mh)
}

/// Brings the Roblox game window to the foreground on both macOS and Windows.
pub fn focus_roblox_window() -> bool {
    if is_roblox_focused() {
        return true;
    }

    #[cfg(target_os = "macos")]
    {
        let _ = std::process::Command::new("osascript")
            .args(["-e", r#"tell application "Roblox" to activate"#])
            .output();
        thread::sleep(Duration::from_millis(35));
        return is_roblox_focused();
    }

    #[cfg(target_os = "windows")]
    {
        if let Ok(windows) = xcap::Window::all() {
            for win in windows {
                let title = win.title().unwrap_or_default();
                if is_roblox_game_title(&title) {
                    let cx = win.x().unwrap_or(0) + (win.width().unwrap_or(200) as i32 / 2);
                    let cy = win.y().unwrap_or(0) + 12;
                    if let Ok(mut enigo) = Enigo::new(&Settings::default()) {
                        let _ = enigo.move_mouse(cx, cy, Coordinate::Abs);
                        let _ = enigo.button(Button::Left, Direction::Click);
                        thread::sleep(Duration::from_millis(35));
                        return is_roblox_focused();
                    }
                }
            }
        }
        false
    }

    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        true
    }
}

fn string_to_enigo_key(k: &str) -> Option<Key> {
    let lower = k.trim().to_lowercase();
    match lower.as_str() {
        "f1" => Some(Key::F1),
        "f2" => Some(Key::F2),
        "f3" => Some(Key::F3),
        "f4" => Some(Key::F4),
        "f5" => Some(Key::F5),
        "f6" => Some(Key::F6),
        "f7" => Some(Key::F7),
        "f8" => Some(Key::F8),
        "f9" => Some(Key::F9),
        "f10" => Some(Key::F10),
        "f11" => Some(Key::F11),
        "f12" => Some(Key::F12),
        "space" => Some(Key::Space),
        "enter" | "return" => Some(Key::Return),
        "escape" | "esc" => Some(Key::Escape),
        "tab" => Some(Key::Tab),
        "up" => Some(Key::UpArrow),
        "down" => Some(Key::DownArrow),
        "left" => Some(Key::LeftArrow),
        "right" => Some(Key::RightArrow),
        s if s.chars().count() == 1 => s.chars().next().map(Key::Unicode),
        _ => None,
    }
}

struct InputState {
    enigo: Enigo,
    held_keys: HashSet<String>,
    held_since: HashMap<String, Instant>,
    cursor_pos: (i32, i32),
}

// Safe because InputState is strictly protected by a Mutex inside InputDriver.
unsafe impl Send for InputState {}

pub struct InputDriver {
    state: Mutex<InputState>,
}

impl InputDriver {
    pub fn new() -> anyhow::Result<Self> {
        let enigo = Enigo::new(&Settings::default())
            .map_err(|e| anyhow::anyhow!("Failed to initialize Enigo input driver: {e:?}"))?;
        Ok(Self {
            state: Mutex::new(InputState {
                enigo,
                held_keys: HashSet::new(),
                held_since: HashMap::new(),
                cursor_pos: (500, 500),
            }),
        })
    }

    pub fn key_down(&self, key: &str) {
        let norm = key.trim().to_lowercase();
        let Some(ek) = string_to_enigo_key(&norm) else {
            return;
        };
        if let Ok(mut st) = self.state.lock() {
            if st.held_keys.contains(&norm) {
                return;
            }
            if st.enigo.key(ek, Direction::Press).is_ok() {
                st.held_keys.insert(norm.clone());
                st.held_since.insert(norm, Instant::now());
            }
        }
    }

    pub fn key_up(&self, key: &str) {
        let norm = key.trim().to_lowercase();
        let Some(ek) = string_to_enigo_key(&norm) else {
            return;
        };
        if let Ok(mut st) = self.state.lock() {
            if !st.held_keys.contains(&norm) {
                return;
            }
            let _ = st.enigo.key(ek, Direction::Release);
            st.held_keys.remove(&norm);
            st.held_since.remove(&norm);
        }
    }

    pub fn hold_duration(&self, key: &str) -> f64 {
        let norm = key.trim().to_lowercase();
        if let Ok(st) = self.state.lock() {
            if let Some(ts) = st.held_since.get(&norm) {
                return ts.elapsed().as_secs_f64();
            }
        }
        0.0
    }

    pub fn held_keys_snapshot(&self) -> Vec<String> {
        if let Ok(st) = self.state.lock() {
            let mut list: Vec<String> = st.held_keys.iter().cloned().collect();
            list.sort();
            return list;
        }
        Vec::new()
    }

    pub fn recycle_hold(&self, key: &str) {
        let norm = key.trim().to_lowercase();
        let Some(ek) = string_to_enigo_key(&norm) else {
            return;
        };
        if let Ok(mut st) = self.state.lock() {
            let _ = st.enigo.key(ek, Direction::Release);
            thread::sleep(Duration::from_millis(30));
            let _ = st.enigo.key(ek, Direction::Press);
            st.held_keys.insert(norm.clone());
            st.held_since.insert(norm, Instant::now());
        }
    }

    pub fn tap(&self, key: &str, duration_sec: f64) {
        let norm = key.trim().to_lowercase();
        let Some(ek) = string_to_enigo_key(&norm) else {
            return;
        };
        let min_ms = if cfg!(target_os = "macos") { 25 } else { 15 };
        let hold_ms = ((duration_sec * 1000.0).round() as u64).max(min_ms);

        if let Ok(mut st) = self.state.lock() {
            let _ = st.enigo.key(ek, Direction::Press);
            thread::sleep(Duration::from_millis(hold_ms));
            let _ = st.enigo.key(ek, Direction::Release);
        }
    }

    pub fn smooth_move_to(&self, x: i32, y: i32, duration_sec: f64) {
        if let Ok(mut st) = self.state.lock() {
            let (sx, sy) = st.cursor_pos;
            let steps = ((duration_sec / 0.018).round() as i32).max(8);
            let step_sleep = Duration::from_secs_f64((duration_sec / steps as f64).max(0.005));

            for i in 1..=steps {
                let t = i as f64 / steps as f64;
                let ease = 1.0 - (1.0 - t).powi(2);
                let nx = (sx as f64 + (x - sx) as f64 * ease).round() as i32;
                let ny = (sy as f64 + (y - sy) as f64 * ease).round() as i32;
                let _ = st.enigo.move_mouse(nx, ny, Coordinate::Abs);
                thread::sleep(step_sleep);
            }
            let _ = st.enigo.move_mouse(2, 1, Coordinate::Rel);
            thread::sleep(Duration::from_millis(25));
            let _ = st.enigo.move_mouse(-2, -1, Coordinate::Rel);
            st.cursor_pos = (x, y);
        }
    }

    pub fn left_click_at(&self, x: i32, y: i32, attempt: usize) -> String {
        focus_roblox_window();
        thread::sleep(Duration::from_millis(40));

        if let Ok(mut st) = self.state.lock() {
            let offset = if attempt % 2 == 0 { -10 } else { 10 };
            let _ = st.enigo.move_mouse(x + offset, y, Coordinate::Abs);
            thread::sleep(Duration::from_millis(35));
            let _ = st.enigo.move_mouse(x, y, Coordinate::Abs);
            thread::sleep(Duration::from_millis(25));
            let _ = st.enigo.move_mouse(2, 1, Coordinate::Rel);
            thread::sleep(Duration::from_millis(25));
            let _ = st.enigo.move_mouse(-2, -1, Coordinate::Rel);
            thread::sleep(Duration::from_millis(150));

            let _ = st.enigo.button(Button::Left, Direction::Press);
            thread::sleep(Duration::from_millis(140));
            let _ = st.enigo.button(Button::Left, Direction::Release);
            st.cursor_pos = (x, y);
            return format!("enigo_click attempt={} pos=({},{})", attempt, x, y);
        }
        "enigo_lock_failed".to_string()
    }

    pub fn release_all(&self) {
        if let Ok(mut st) = self.state.lock() {
            let keys: Vec<String> = st.held_keys.iter().cloned().collect();
            for k in keys {
                if let Some(ek) = string_to_enigo_key(&k) {
                    let _ = st.enigo.key(ek, Direction::Release);
                }
            }
            st.held_keys.clear();
            st.held_since.clear();
        }
    }
}

fn rdev_key_matches(event_key: RdevKey, target_name: &str) -> bool {
    match target_name.trim().to_lowercase().as_str() {
        "f1" => event_key == RdevKey::F1,
        "f2" => event_key == RdevKey::F2,
        "f3" => event_key == RdevKey::F3,
        "f4" => event_key == RdevKey::F4,
        "f5" => event_key == RdevKey::F5,
        "f6" => event_key == RdevKey::F6,
        "f7" => event_key == RdevKey::F7,
        "f8" => event_key == RdevKey::F8,
        "f9" => event_key == RdevKey::F9,
        "f10" => event_key == RdevKey::F10,
        "f11" => event_key == RdevKey::F11,
        "f12" => event_key == RdevKey::F12,
        "escape" | "esc" => event_key == RdevKey::Escape,
        "space" => event_key == RdevKey::Space,
        "p" => event_key == RdevKey::KeyP,
        "q" => event_key == RdevKey::KeyQ,
        _ => false,
    }
}

pub fn spawn_global_hotkeys<F1, F2>(
    pause_key: String,
    estop_key: String,
    on_pause: F1,
    on_estop: F2,
) where
    F1: Fn() + Send + 'static,
    F2: Fn() + Send + 'static,
{
    thread::spawn(move || {
        let callback = move |event: Event| {
            if let EventType::KeyPress(k) = event.event_type {
                if rdev_key_matches(k, &pause_key) {
                    on_pause();
                } else if rdev_key_matches(k, &estop_key) {
                    on_estop();
                }
            }
        };
        if let Err(err) = listen(callback) {
            eprintln!("[Hotkeys] Global listener error (on macOS grant Accessibility permission): {err:?}");
        }
    });
}
