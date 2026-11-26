use crate::models::{
    resolve_station_alias, AppConfig, DispatchCue, NormalizedBox, SharedTelemetry, SignalAspect,
    SCR_STATIONS,
};
use crate::platform::InputDriver;
use image::{imageops::FilterType, GrayImage, RgbaImage};
use imageproc::contours::{find_contours, BorderType};
use imageproc::region_labelling::{connected_components, Connectivity};
use ocrs::{ImageSource, OcrEngine, OcrEngineParams};
use rten::Model;
use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};
use xcap::Monitor;

/// Converts RGB (0..255) to OpenCV-compatible HSV (H: 0..180, S: 0..255, V: 0..255).
#[inline]
pub fn rgb_to_cv_hsv(r: u8, g: u8, b: u8) -> (u8, u8, u8) {
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let diff = max - min;
    let v = max;
    let s = if max == 0 {
        0
    } else {
        ((diff as u32 * 255) / max as u32) as u8
    };
    let h = if diff == 0 {
        0
    } else if max == r {
        let raw = (60.0 * ((g as f32 - b as f32) / diff as f32)).rem_euclid(360.0);
        (raw * 0.5).round() as u8
    } else if max == g {
        let raw = 60.0 * (((b as f32 - r as f32) / diff as f32) + 2.0);
        (raw * 0.5).round() as u8
    } else {
        let raw = 60.0 * (((r as f32 - g as f32) / diff as f32) + 4.0);
        (raw * 0.5).round() as u8
    };
    (h.min(180), s, v)
}

pub fn crop_rgba(full: &RgbaImage, box_norm: NormalizedBox) -> Option<RgbaImage> {
    let fw = full.width();
    let fh = full.height();
    if fw < 10 || fh < 10 {
        return None;
    }
    let x = ((box_norm.x * fw as f64).round() as u32).min(fw.saturating_sub(4));
    let y = ((box_norm.y * fh as f64).round() as u32).min(fh.saturating_sub(4));
    let w = ((box_norm.w * fw as f64).round() as u32)
        .max(4)
        .min(fw.saturating_sub(x));
    let h = ((box_norm.h * fh as f64).round() as u32)
        .max(4)
        .min(fh.saturating_sub(y));
    Some(image::imageops::crop_imm(full, x, y, w, h).to_image())
}

pub fn capture_monitor_image(monitor_index: usize) -> Option<(RgbaImage, i32, i32)> {
    let monitors = Monitor::all().ok()?;
    if monitors.is_empty() {
        return None;
    }
    let idx = monitor_index.saturating_sub(1).min(monitors.len() - 1);
    let mon = &monitors[idx];
    let img = mon.capture_image().ok()?;
    let mx = mon.x().unwrap_or(0);
    let my = mon.y().unwrap_or(0);
    Some((img, mx, my))
}

fn hsv_in_range(h: u8, s: u8, v: u8, lo: (u8, u8, u8), hi: (u8, u8, u8)) -> bool {
    h >= lo.0 && h <= hi.0 && s >= lo.1 && s <= hi.1 && v >= lo.2 && v <= hi.2
}

pub fn detect_aws_from_crop(crop: &RgbaImage) -> bool {
    let total = (crop.width() * crop.height()).max(1) as f64;
    let mut yellow_px = 0usize;
    for p in crop.pixels() {
        let (h, s, v) = rgb_to_cv_hsv(p[0], p[1], p[2]);
        if hsv_in_range(h, s, v, (16, 125, 125), (38, 255, 255)) {
            yellow_px += 1;
        }
    }
    (yellow_px as f64 / total) > 0.15
}

pub fn classify_signal_from_crop(crop: &RgbaImage) -> SignalAspect {
    let w = crop.width();
    let h = crop.height();
    let total = (w * h).max(1) as f64;
    if total < 4.0 {
        return SignalAspect::Unknown;
    }

    let mut r_px = 0usize;
    let mut y_px = 0usize;
    let mut g_px = 0usize;
    let mut top_y = 0usize;
    let mut bot_y = 0usize;
    let half_h = h / 2;

    for (x, y, p) in crop.enumerate_pixels() {
        let _ = x;
        let (hv, sv, vv) = rgb_to_cv_hsv(p[0], p[1], p[2]);
        if hsv_in_range(hv, sv, vv, (0, 115, 100), (10, 255, 255))
            || hsv_in_range(hv, sv, vv, (165, 115, 100), (180, 255, 255))
        {
            r_px += 1;
        } else if hsv_in_range(hv, sv, vv, (15, 115, 120), (38, 255, 255)) {
            y_px += 1;
            if y < half_h {
                top_y += 1;
            } else {
                bot_y += 1;
            }
        } else if hsv_in_range(hv, sv, vv, (42, 95, 90), (92, 255, 255)) {
            g_px += 1;
        }
    }

    let r_ratio = r_px as f64 / total;
    let y_ratio = y_px as f64 / total;
    let g_ratio = g_px as f64 / total;

    if r_ratio.max(y_ratio).max(g_ratio) >= 0.015 {
        if r_ratio >= y_ratio && r_ratio >= g_ratio {
            return SignalAspect::Red;
        }
        if g_ratio >= y_ratio {
            return SignalAspect::Green;
        }
        if top_y > 10 && bot_y > 10 {
            let ratio = top_y.min(bot_y) as f64 / top_y.max(bot_y) as f64;
            if ratio > 0.30 {
                return SignalAspect::DoubleYellow;
            }
        }
        return SignalAspect::SingleYellow;
    }

    // Depot position-light white shunt signal (2 round white lamps in top 80%)
    let lamp_h = ((h as f64 * 0.80).round() as u32).max(8).min(h);
    let lamp_area = (w * lamp_h).max(1) as f64;
    let min_blob = ((lamp_area * 0.012).round() as usize).max(20);

    let mut white_mask = GrayImage::new(w, lamp_h);
    for y in 0..lamp_h {
        for x in 0..w {
            let p = crop.get_pixel(x, y);
            let (hv, sv, vv) = rgb_to_cv_hsv(p[0], p[1], p[2]);
            if hv <= 180 && sv <= 42 && vv >= 222 {
                white_mask.put_pixel(x, y, image::Luma([255]));
            }
        }
    }

    let contours = find_contours::<i32>(&white_mask);
    let mut white_lamps = 0usize;
    let mut white_lamp_area = 0.0_f64;
    for c in contours {
        if c.border_type != BorderType::Outer || c.points.len() < 4 {
            continue;
        }
        let min_x = c.points.iter().map(|pt| pt.x).min().unwrap_or(0);
        let max_x = c.points.iter().map(|pt| pt.x).max().unwrap_or(0);
        let min_y = c.points.iter().map(|pt| pt.y).min().unwrap_or(0);
        let max_y = c.points.iter().map(|pt| pt.y).max().unwrap_or(0);
        let cw = (max_x - min_x + 1).max(1) as f64;
        let ch = (max_y - min_y + 1).max(1) as f64;
        let bbox_area = cw * ch;
        if bbox_area < min_blob as f64 {
            continue;
        }
        let aspect = cw / ch;
        if (0.55..=1.75).contains(&aspect) {
            white_lamps += 1;
            white_lamp_area += bbox_area * 0.78;
        }
    }

    if white_lamps >= 2 || (white_lamps >= 1 && (white_lamp_area / lamp_area) >= 0.055) {
        return SignalAspect::ShuntClear;
    }

    SignalAspect::Unknown
}

pub fn scan_doors_icon_from_crop(crop: &RgbaImage) -> (bool, bool, bool) {
    let w = crop.width();
    let h = crop.height();
    if h < 8 || w < 12 {
        return (false, false, false);
    }
    let mid = w / 2;
    let left_px = (h * mid).max(1) as f64;
    let right_px = (h * (w - mid)).max(1) as f64;

    let (mut l_mag, mut r_mag) = (0usize, 0usize);
    let (mut l_blue, mut r_blue) = (0usize, 0usize);
    let (mut l_warn, mut r_warn) = (0usize, 0usize);

    for (x, _y, p) in crop.enumerate_pixels() {
        let (hv, sv, vv) = rgb_to_cv_hsv(p[0], p[1], p[2]);
        let is_left = x < mid;
        if hsv_in_range(hv, sv, vv, (100, 145, 150), (126, 255, 255)) {
            if is_left {
                l_blue += 1;
            } else {
                r_blue += 1;
            }
        } else if hsv_in_range(hv, sv, vv, (138, 100, 120), (176, 255, 255)) {
            if is_left {
                l_mag += 1;
            } else {
                r_mag += 1;
            }
        } else if hsv_in_range(hv, sv, vv, (10, 115, 135), (42, 255, 255)) {
            if is_left {
                l_warn += 1;
            } else {
                r_warn += 1;
            }
        }
    }

    let left_mag_pct = 100.0 * l_mag as f64 / left_px;
    let right_mag_pct = 100.0 * r_mag as f64 / right_px;
    let left_blue_pct = 100.0 * l_blue as f64 / left_px;
    let right_blue_pct = 100.0 * r_blue as f64 / right_px;
    let left_warn_pct = 100.0 * l_warn as f64 / left_px;
    let right_warn_pct = 100.0 * r_warn as f64 / right_px;

    let yellow_orange_flash = left_warn_pct >= 2.8 || right_warn_pct >= 2.8;
    let open_magenta_ready = left_mag_pct.max(right_mag_pct) >= 3.2 && !yellow_orange_flash;
    let close_blue_ready = (right_blue_pct >= 3.4 || (left_blue_pct >= 4.6 && left_mag_pct < 1.5))
        && !yellow_orange_flash
        && !open_magenta_ready;

    (open_magenta_ready, close_blue_ready, yellow_orange_flash)
}

pub fn detect_dispatch_bar_from_crop(crop: &RgbaImage) -> bool {
    let w = crop.width();
    let h = crop.height();
    if h < 8 || w < 20 {
        return false;
    }
    let y0 = (h as f64 * 0.20) as u32;
    let y1 = (h as f64 * 0.80) as u32;
    let x0 = (w as f64 * 0.06) as u32;
    let x1 = (w as f64 * 0.94) as u32;
    if y1 <= y0 || x1 <= x0 {
        return false;
    }

    let total = ((x1 - x0) * (y1 - y0)).max(1) as f64;
    let mut sat_px = 0usize;
    let mut strong_sat_px = 0usize;
    let mut white_px = 0usize;

    for y in y0..y1 {
        for x in x0..x1 {
            let p = crop.get_pixel(x, y);
            let (_hv, sv, vv) = rgb_to_cv_hsv(p[0], p[1], p[2]);
            if sv >= 90 && vv >= 75 {
                sat_px += 1;
            }
            if sv >= 128 && vv >= 95 {
                strong_sat_px += 1;
            }
            if sv <= 55 && vv >= 205 {
                white_px += 1;
            }
        }
    }

    let sat_pct = 100.0 * sat_px as f64 / total;
    let strong_pct = 100.0 * strong_sat_px as f64 / total;
    let white_pct = 100.0 * white_px as f64 / total;

    (sat_pct >= 26.0 && (0.6..=42.0).contains(&white_pct)) || strong_pct >= 45.0
}

pub fn inspect_concentric_wheel_from_full(
    full: &RgbaImage,
    dial_box: NormalizedBox,
    aws_box: NormalizedBox,
    zero_deg: f64,
    deg_per_mph: f64,
) -> (Option<f64>, Option<f64>, Option<f64>) {
    let fw = full.width() as f64;
    let fh = full.height() as f64;
    let dx = (dial_box.x * fw).round() as u32;
    let dy = (dial_box.y * fh).round() as u32;
    let dw = ((dial_box.w * fw).round() as u32)
        .max(4)
        .min(full.width().saturating_sub(dx));
    let dh = ((dial_box.h * fh).round() as u32)
        .max(4)
        .min(full.height().saturating_sub(dy));
    if dw < 8 || dh < 8 {
        return (None, None, None);
    }

    let aws_cx = (aws_box.x + aws_box.w * 0.5) * fw - dx as f64;
    let aws_cy = (aws_box.y + aws_box.h * 0.5) * fh - dy as f64;
    let aws_r = (aws_box.w * fw).min(aws_box.h * fh).mul_add(0.5, 0.0).max(8.0);

    let mut green_mask = GrayImage::new(dw, dh);
    let mut red_mask = GrayImage::new(dw, dh);
    let mut blue_mask = GrayImage::new(dw, dh);

    for y in 0..dh {
        let dy_f = y as f64 - aws_cy;
        for x in 0..dw {
            let dx_f = x as f64 - aws_cx;
            let dist = (dx_f * dx_f + dy_f * dy_f).sqrt();

            let in_green = dist >= aws_r * 1.48 && dist <= aws_r * 1.98;
            let in_red = dist >= aws_r * 1.68 && dist <= aws_r * 2.04;
            let in_blue = dist >= aws_r * 1.02 && dist <= aws_r * 1.74;
            if !in_green && !in_red && !in_blue {
                continue;
            }

            let p = full.get_pixel(dx + x, dy + y);
            let (hv, sv, vv) = rgb_to_cv_hsv(p[0], p[1], p[2]);

            if in_green && hsv_in_range(hv, sv, vv, (50, 150, 150), (85, 255, 255)) {
                green_mask.put_pixel(x, y, image::Luma([255]));
            }
            if in_red
                && (hsv_in_range(hv, sv, vv, (0, 145, 135), (11, 255, 255))
                    || hsv_in_range(hv, sv, vv, (169, 145, 135), (180, 255, 255)))
            {
                red_mask.put_pixel(x, y, image::Luma([255]));
            }
            if in_blue && hsv_in_range(hv, sv, vv, (90, 115, 165), (115, 255, 255)) {
                blue_mask.put_pixel(x, y, image::Luma([255]));
            }
        }
    }

    let largest_mph = |mask: &GrayImage, min_area: usize, max_area: usize| -> Option<f64> {
        let cc = connected_components(mask, Connectivity::Eight, image::Luma([0]));
        let mut stats: HashMap<u32, (usize, f64, f64)> = HashMap::new();
        for (x, y, l) in cc.enumerate_pixels() {
            let id = l[0];
            if id == 0 {
                continue;
            }
            let entry = stats.entry(id).or_insert((0, 0.0, 0.0));
            entry.0 += 1;
            entry.1 += x as f64;
            entry.2 += y as f64;
        }
        let mut best: Option<(usize, f64, f64)> = None;
        for (_id, (area, sx, sy)) in stats {
            if area >= min_area && area <= max_area {
                if best.map_or(true, |(ba, _, _)| area > ba) {
                    best = Some((area, sx / area as f64, sy / area as f64));
                }
            }
        }
        let (_area, cx, cy) = best?;
        let ang = (cy - aws_cy).atan2(cx - aws_cx).to_degrees().rem_euclid(360.0);
        let mut cw = (ang - zero_deg).rem_euclid(360.0);
        if cw > 315.0 {
            cw = 0.0;
        }
        Some((cw / deg_per_mph.max(0.5)).clamp(0.0, 160.0))
    };

    let raw_g = largest_mph(&green_mask, 4, 1800);
    let raw_r = largest_mph(&red_mask, 4, 1100);
    let raw_b = largest_mph(&blue_mask, 18, 6000);
    (raw_g, raw_r, raw_b)
}

pub struct FastReflexScanner {
    cfg: AppConfig,
    telemetry: Arc<Mutex<SharedTelemetry>>,
    driver: Arc<InputDriver>,
    running: Arc<AtomicBool>,
    active: Arc<AtomicBool>,
    scan_buffer_stick: Arc<AtomicBool>,
}

impl FastReflexScanner {
    pub fn spawn(
        cfg: AppConfig,
        telemetry: Arc<Mutex<SharedTelemetry>>,
        driver: Arc<InputDriver>,
        running: Arc<AtomicBool>,
        active: Arc<AtomicBool>,
        scan_buffer_stick: Arc<AtomicBool>,
    ) {
        let scanner = Self {
            cfg,
            telemetry,
            driver,
            running,
            active,
            scan_buffer_stick,
        };
        thread::spawn(move || scanner.run());
    }

    fn run(self) {
        let target_hz = self.cfg.runtime.fast_reflex_hz.max(20) as f64;
        let interval = Duration::from_secs_f64(1.0 / target_hz);
        let rois = &self.cfg.rois_normalized;
        let mon_idx = self.cfg.display.monitor_index;
        let aws_key = &self.cfg.keybinds.aws_acknowledge;
        let aws_delay_ms = self.cfg.safety.aws_delay_ms.min(300);
        let auto_aws = self.cfg.safety.auto_aws_ack;
        let zero_deg = self.cfg.dial_control.zero_angle_deg;
        let deg_per_mph = self.cfg.dial_control.deg_per_mph.max(0.5);
        let purple_thresh = self.cfg.startup.purple_threshold_pct;

        let mut last_aws_ack = Instant::now() - Duration::from_secs(10);
        let mut stable_green: Option<f64> = None;
        let mut pending_green: Option<f64> = None;
        let mut stable_blue: Option<f64> = None;
        let mut pending_blue: Option<f64> = None;
        let mut red_hist: VecDeque<f64> = VecDeque::with_capacity(5);
        let mut startup_hist: [VecDeque<(Instant, f64, f64)>; 3] = [
            VecDeque::with_capacity(100),
            VecDeque::with_capacity(100),
            VecDeque::with_capacity(100),
        ];

        let mut tick_idx: u64 = 0;
        let mut cached_buf_count: usize = 0;
        let mut cached_buf_stick: Option<f64> = None;
        let mut cached_next_leg: Option<(i32, i32)> = None;

        while self.running.load(Ordering::Relaxed) {
            let t0 = Instant::now();
            tick_idx += 1;

            if let Some((full_img, mon_left, mon_top)) = capture_monitor_image(mon_idx) {
                let aws_active = rois
                    .get("aws")
                    .and_then(|b| crop_rgba(&full_img, *b))
                    .map(|c| detect_aws_from_crop(&c))
                    .unwrap_or(false);

                let sig = rois
                    .get("signal")
                    .and_then(|b| crop_rgba(&full_img, *b))
                    .map(|c| classify_signal_from_crop(&c))
                    .unwrap_or(SignalAspect::Unknown);

                let (raw_g, raw_r, raw_b) =
                    if let (Some(&dial_b), Some(&aws_b)) = (rois.get("speedDial"), rois.get("aws")) {
                        inspect_concentric_wheel_from_full(
                            &full_img,
                            dial_b,
                            aws_b,
                            zero_deg,
                            deg_per_mph,
                        )
                    } else {
                        (None, None, None)
                    };

                // Glitch filter for green cap
                let g_mph = match raw_g {
                    None => None,
                    Some(rg) => {
                        if stable_green.map_or(true, |sg| (rg - sg).abs() <= 22.0) {
                            stable_green = Some(rg);
                            pending_green = None;
                            Some(rg)
                        } else if pending_green.map_or(false, |pg| (rg - pg).abs() <= 10.0) {
                            stable_green = Some(rg);
                            pending_green = None;
                            Some(rg)
                        } else {
                            pending_green = Some(rg);
                            stable_green
                        }
                    }
                };

                // Glitch filter for blue needle
                let b_mph = match raw_b {
                    Some(rb) if rb <= 145.0 => {
                        if stable_blue.map_or(true, |sb| (rb - sb).abs() <= 20.0) {
                            stable_blue = Some(rb);
                            pending_blue = None;
                            Some(rb)
                        } else if pending_blue.map_or(false, |pb| (rb - pb).abs() <= 10.0) {
                            stable_blue = Some(rb);
                            pending_blue = None;
                            Some(rb)
                        } else {
                            pending_blue = Some(rb);
                            stable_blue
                        }
                    }
                    _ => None,
                };

                if let Some(rr) = raw_r {
                    if rr <= 145.0 {
                        if red_hist.len() >= 5 {
                            red_hist.pop_front();
                        }
                        red_hist.push_back(rr);
                    }
                }
                let r_mph = if red_hist.len() >= 2 {
                    let mut v: Vec<f64> = red_hist.iter().copied().collect();
                    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                    Some(v[v.len() / 2])
                } else {
                    None
                };

                // Startup 3-quadrant icon states
                let startup_states = rois
                    .get("startupIcons")
                    .and_then(|b| crop_rgba(&full_img, *b))
                    .map(|c| scan_startup_quadrants(&c, purple_thresh, t0, &mut startup_hist))
                    .unwrap_or([false; 12]);

                let (door_open_glow, door_close_blue, door_warn_flash) = rois
                    .get("doorsIcon")
                    .and_then(|b| crop_rgba(&full_img, *b))
                    .map(|c| scan_doors_icon_from_crop(&c))
                    .unwrap_or((false, false, false));

                let dispatch_bar_vis = rois
                    .get("dispatchStatus")
                    .and_then(|b| crop_rgba(&full_img, *b))
                    .map(|c| detect_dispatch_bar_from_crop(&c))
                    .unwrap_or(false);

                if tick_idx % 3 == 0 {
                    if self.scan_buffer_stick.load(Ordering::Relaxed) {
                        cached_buf_stick = detect_buffer_light_stick(&full_img);
                    } else {
                        cached_buf_stick = None;
                    }
                }

                if tick_idx % 6 == 0 {
                    cached_buf_count = count_buffer_warning_toasts(&full_img);
                    cached_next_leg = detect_next_leg_button(&full_img, mon_left, mon_top);
                }

                let focused = self
                    .telemetry
                    .lock()
                    .map(|t| t.roblox_focused)
                    .unwrap_or(false);
                if auto_aws
                    && self.active.load(Ordering::Relaxed)
                    && focused
                    && aws_active
                    && last_aws_ack.elapsed() > Duration::from_millis(1800)
                {
                    if aws_delay_ms > 0 {
                        thread::sleep(Duration::from_millis(aws_delay_ms));
                    }
                    self.driver.tap(aws_key, 0.06);
                    last_aws_ack = Instant::now();
                }

                if let Ok(mut tel) = self.telemetry.lock() {
                    tel.aws_active = aws_active;
                    tel.signal = sig;
                    tel.green_set_mph = g_mph;
                    tel.red_limit_mph = r_mph;
                    tel.blue_needle_mph = b_mph;
                    tel.purple_engine = startup_states[0];
                    tel.purple_pantograph = startup_states[1];
                    tel.purple_battery = startup_states[2];
                    tel.startup_eng_solid_bw = startup_states[3];
                    tel.startup_pan_solid_bw = startup_states[4];
                    tel.startup_bat_solid_bw = startup_states[5];
                    tel.startup_eng_breathing = startup_states[6];
                    tel.startup_pan_breathing = startup_states[7];
                    tel.startup_bat_breathing = startup_states[8];
                    tel.startup_eng_greyed = startup_states[9];
                    tel.startup_pan_greyed = startup_states[10];
                    tel.startup_bat_greyed = startup_states[11];
                    tel.doors_open_glow = door_open_glow;
                    tel.doors_close_blue_glow = door_close_blue;
                    tel.doors_yellow_orange_flash = door_warn_flash;
                    tel.doors_icon_glow = door_open_glow || door_close_blue;
                    tel.dispatch_bar_visible = dispatch_bar_vis;
                    tel.buffer_warning_count = cached_buf_count;
                    tel.buffer_stick_scale = cached_buf_stick;
                    tel.next_leg_button_pos = cached_next_leg;
                    let dt = t0.elapsed().as_secs_f64().max(0.001);
                    tel.reflex_fps = (1.0 / dt).min(target_hz);
                }
            }

            let elapsed = t0.elapsed();
            if elapsed < interval {
                thread::sleep(interval - elapsed);
            }
        }
    }
}

fn scan_startup_quadrants(
    crop: &RgbaImage,
    purple_thresh: f64,
    now: Instant,
    hists: &mut [VecDeque<(Instant, f64, f64)>; 3],
) -> [bool; 12] {
    let w = crop.width();
    let h = crop.height();
    if h < 12 || w < 12 {
        return [false; 12];
    }
    let mx = w / 2;
    let my = h / 2;

    // 0: engine (bottom-left), 1: pantograph (top-left), 2: battery (top-right)
    let quads = [
        (0usize, 0, my, mx, h),
        (1usize, 0, 0, mx, my),
        (2usize, mx, 0, w, my),
    ];

    let mut out = [false; 12];
    for (qi, x0, y0, x1, y1) in quads {
        let total = ((x1 - x0) * (y1 - y0)).max(1) as f64;
        let mut purp_px = 0usize;
        for y in y0..y1 {
            for x in x0..x1 {
                let p = crop.get_pixel(x, y);
                let (hv, sv, vv) = rgb_to_cv_hsv(p[0], p[1], p[2]);
                if hsv_in_range(hv, sv, vv, (140, 95, 120), (176, 255, 255)) {
                    purp_px += 1;
                }
            }
        }
        let has_purple = (100.0 * purp_px as f64 / total) >= purple_thresh;
        out[qi] = has_purple;

        let hist = &mut hists[qi];
        if has_purple {
            hist.clear();
            continue;
        }

        let qw = x1 - x0;
        let qh = y1 - y0;
        if qw < 8 || qh < 8 {
            continue;
        }
        let ix0 = x0 + (qw as f64 * 0.14) as u32;
        let ix1 = x0 + (qw as f64 * 0.86) as u32;
        let iy0 = y0 + (qh as f64 * 0.14) as u32;
        let iy1 = y0 + (qh as f64 * 0.86) as u32;
        let inner_px = ((ix1 - ix0) * (iy1 - iy0)).max(1) as f64;

        let mut achrom_vals = Vec::new();
        let mut white_px = 0usize;
        let mut dark_px = 0usize;

        for y in iy0..iy1 {
            for x in ix0..ix1 {
                let p = crop.get_pixel(x, y);
                let (_hv, sv, vv) = rgb_to_cv_hsv(p[0], p[1], p[2]);
                if sv <= 55 {
                    achrom_vals.push(vv as f64);
                    if vv >= 220 {
                        white_px += 1;
                    }
                    if vv <= 90 {
                        dark_px += 1;
                    }
                }
            }
        }

        let achrom_pct = 100.0 * achrom_vals.len() as f64 / inner_px;
        let white_pct = 100.0 * white_px as f64 / inner_px;
        let dark_pct = 100.0 * dark_px as f64 / inner_px;

        let (dark_v, bright_v) = if achrom_vals.len() >= 12 {
            achrom_vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let d = achrom_vals[(achrom_vals.len() as f64 * 0.20) as usize];
            let b = achrom_vals[((achrom_vals.len() as f64 * 0.95) as usize).min(achrom_vals.len() - 1)];
            (d, b)
        } else {
            (255.0, 0.0)
        };

        hist.push_back((now, bright_v, white_pct));
        while let Some(&(ts, _, _)) = hist.front() {
            if now.duration_since(ts).as_secs_f64() > 1.45 {
                hist.pop_front();
            } else {
                break;
            }
        }

        let has_tile = achrom_pct >= 50.0 && dark_pct >= 15.0 && dark_v <= 95.0;
        if has_tile && hist.len() >= 10 {
            let span_t = hist
                .back()
                .unwrap()
                .0
                .duration_since(hist.front().unwrap().0)
                .as_secs_f64();
            if span_t >= 0.95 {
                let bv_min = hist.iter().map(|x| x.1).fold(f64::INFINITY, f64::min);
                let bv_max = hist.iter().map(|x| x.1).fold(f64::NEG_INFINITY, f64::max);
                let wp_min = hist.iter().map(|x| x.2).fold(f64::INFINITY, f64::min);
                let wp_max = hist.iter().map(|x| x.2).fold(f64::NEG_INFINITY, f64::max);
                let bv_span = bv_max - bv_min;
                let wp_span = wp_max - wp_min;

                let is_breathing = bv_span >= 14.0 || (wp_span >= 3.0 && bv_max >= 160.0);
                let is_solid_bw = !is_breathing && bv_min >= 215.0 && wp_min >= 1.0 && bv_span <= 14.0;
                let is_greyed = !is_breathing && !is_solid_bw && (95.0..=212.0).contains(&bv_max);

                out[3 + qi] = is_solid_bw;
                out[6 + qi] = is_breathing;
                out[9 + qi] = is_greyed;
            }
        }
    }
    out
}

fn count_buffer_warning_toasts(full: &RgbaImage) -> usize {
    let mw = full.width();
    let mh = full.height();
    let ry = (mh as f64 * 0.12) as u32;
    let rw = ((mw as f64 * 0.21) as u32).max(40).min(mw);
    let rh = ((mh as f64 * 0.68) as u32).max(40).min(mh.saturating_sub(ry));
    let min_span = ((mw as f64 * 0.075) as usize).max(30);

    let mut active_rows = Vec::new();
    for y in 0..rh {
        let mut count = 0usize;
        for x in 0..rw {
            let p = full.get_pixel(x, ry + y);
            let (hv, sv, vv) = rgb_to_cv_hsv(p[0], p[1], p[2]);
            if hsv_in_range(hv, sv, vv, (9, 135, 165), (25, 255, 255)) {
                count += 1;
            }
        }
        if count >= min_span {
            active_rows.push(y as i32);
        }
    }
    if active_rows.len() < 2 {
        return 0;
    }

    let mut bands = Vec::new();
    let mut start = active_rows[0];
    let mut prev = start;
    for &r in &active_rows[1..] {
        if r > prev + 6 {
            bands.push((start + prev) as f64 * 0.5);
            start = r;
        }
        prev = r;
    }
    bands.push((start + prev) as f64 * 0.5);

    let mut cards = 0usize;
    let x_in0 = (rw as f64 * 0.15) as u32;
    let x_in1 = (rw as f64 * 0.65) as u32;
    for i in 0..bands.len().saturating_sub(1) {
        let dh = bands[i + 1] - bands[i];
        if dh >= 0.040 * mh as f64 && dh <= 0.135 * mh as f64 {
            let y0 = ((bands[i] as u32) + 8).min(rh - 1);
            let y1 = ((bands[i + 1] as u32).saturating_sub(8)).max(y0 + 2).min(rh);
            let mut sum_v = 0u64;
            let mut n = 0u64;
            for y in y0..y1 {
                for x in x_in0..x_in1 {
                    let p = full.get_pixel(x, ry + y);
                    let (_h, _s, v) = rgb_to_cv_hsv(p[0], p[1], p[2]);
                    sum_v += v as u64;
                    n += 1;
                }
            }
            if n > 0 && (sum_v as f64 / n as f64) < 115.0 {
                cards += 1;
            }
        }
    }
    cards
}

fn detect_next_leg_button(full: &RgbaImage, mon_left: i32, mon_top: i32) -> Option<(i32, i32)> {
    let mw = full.width();
    let mh = full.height();
    let rx = (mw as f64 * 0.36) as u32;
    let ry = (mh as f64 * 0.58) as u32;
    let rw = ((mw as f64 * 0.38) as u32).max(80).min(mw.saturating_sub(rx));
    let rh = ((mh as f64 * 0.25) as u32).max(60).min(mh.saturating_sub(ry));

    let mut blue_mask = GrayImage::new(rw, rh);
    let mut teal_mask = GrayImage::new(rw, rh);
    for y in 0..rh {
        for x in 0..rw {
            let p = full.get_pixel(rx + x, ry + y);
            let (hv, sv, vv) = rgb_to_cv_hsv(p[0], p[1], p[2]);
            if hsv_in_range(hv, sv, vv, (94, 110, 120), (122, 255, 255)) {
                blue_mask.put_pixel(x, y, image::Luma([255]));
            } else if hsv_in_range(hv, sv, vv, (72, 120, 125), (96, 255, 255)) {
                teal_mask.put_pixel(x, y, image::Luma([255]));
            }
        }
    }

    let find_pill = |mask: &GrayImage| -> Option<(i32, i32, i32, i32)> {
        let cc = connected_components(mask, Connectivity::Eight, image::Luma([0]));
        let mut boxes: HashMap<u32, (usize, i32, i32, i32, i32)> = HashMap::new();
        for (x, y, l) in cc.enumerate_pixels() {
            let id = l[0];
            if id == 0 {
                continue;
            }
            let xi = x as i32;
            let yi = y as i32;
            let entry = boxes.entry(id).or_insert((0, xi, yi, xi, yi));
            entry.0 += 1;
            entry.1 = entry.1.min(xi);
            entry.2 = entry.2.min(yi);
            entry.3 = entry.3.max(xi);
            entry.4 = entry.4.max(yi);
        }
        let mut best: Option<(usize, i32, i32, i32, i32)> = None;
        for (_id, (area, min_x, min_y, max_x, max_y)) in boxes {
            let bw = (max_x - min_x + 1) as f64;
            let bh = (max_y - min_y + 1) as f64;
            if !(0.065 * mw as f64..=0.19 * mw as f64).contains(&bw)
                || !(0.020 * mh as f64..=0.070 * mh as f64).contains(&bh)
            {
                continue;
            }
            let fill = area as f64 / (bw * bh).max(1.0);
            if fill >= 0.62 && best.map_or(true, |(ba, _, _, _, _)| area > ba) {
                best = Some((area, min_x, min_y, bw as i32, bh as i32));
            }
        }
        best.map(|(_, x, y, w, h)| (x, y, w, h))
    };

    let (bx, by, bw, bh) = find_pill(&blue_mask)?;
    let (tx, ty, tw, th) = find_pill(&teal_mask)?;
    let tol_y = ((0.015 * mh as f64).round() as i32).max(14);
    if tx < bx
        && (ty - by).abs() <= tol_y
        && (th - bh).abs() <= tol_y
        && (bx - (tx + tw)) <= (0.05 * mw as f64) as i32
    {
        return Some((
            mon_left + rx as i32 + bx + bw / 2,
            mon_top + ry as i32 + by + bh / 2,
        ));
    }
    None
}

fn detect_buffer_light_stick(full: &RgbaImage) -> Option<f64> {
    let mw = full.width();
    let mh = full.height();
    let rx = (mw as f64 * 0.24) as u32;
    let ry = (mh as f64 * 0.16) as u32;
    let rw = ((mw as f64 * 0.52) as u32).max(80).min(mw.saturating_sub(rx));
    let rh = ((mh as f64 * 0.47) as u32).max(80).min(mh.saturating_sub(ry));

    let mut bright_mask = GrayImage::new(rw, rh);
    let mut mast_mask = GrayImage::new(rw, rh);

    for y in 0..rh {
        for x in 0..rw {
            let p = full.get_pixel(rx + x, ry + y);
            let r = p[0] as i16;
            let g = p[1] as i16;
            let b = p[2] as i16;
            let (hv, sv, vv) = rgb_to_cv_hsv(p[0], p[1], p[2]);

            if (r - g) >= 70
                && (r - b) >= 70
                && (hsv_in_range(hv, sv, vv, (0, 160, 185), (10, 255, 255))
                    || hsv_in_range(hv, sv, vv, (168, 160, 185), (180, 255, 255)))
            {
                bright_mask.put_pixel(x, y, image::Luma([255]));
            }
            if (r - g) >= 45
                && (r - b) >= 45
                && (hsv_in_range(hv, sv, vv, (0, 120, 100), (12, 255, 255))
                    || hsv_in_range(hv, sv, vv, (166, 120, 100), (180, 255, 255)))
            {
                mast_mask.put_pixel(x, y, image::Luma([255]));
            }
        }
    }

    let cc = connected_components(&bright_mask, Connectivity::Eight, image::Luma([0]));
    let mut boxes: HashMap<u32, (usize, i32, i32, i32, i32)> = HashMap::new();
    for (x, y, l) in cc.enumerate_pixels() {
        let id = l[0];
        if id == 0 {
            continue;
        }
        let xi = x as i32;
        let yi = y as i32;
        let entry = boxes.entry(id).or_insert((0, xi, yi, xi, yi));
        entry.0 += 1;
        entry.1 = entry.1.min(xi);
        entry.2 = entry.2.min(yi);
        entry.3 = entry.3.max(xi);
        entry.4 = entry.4.max(yi);
    }

    let max_bw = ((mw as f64 * 0.045) as i32).max(12);
    let max_bh = ((mh as f64 * 0.065) as i32).max(16);
    let mut blobs = Vec::new();
    for (_id, (area, min_x, min_y, max_x, max_y)) in boxes {
        if area < 4 {
            continue;
        }
        let bw = max_x - min_x + 1;
        let bh = max_y - min_y + 1;
        if bw >= 2 && bw <= max_bw && bh >= 2 && bh <= max_bh {
            let aspect = bw as f64 / bh.max(1) as f64;
            if (0.30..=1.90).contains(&aspect) {
                blobs.push((
                    min_x,
                    min_y,
                    bw,
                    bh,
                    min_x as f64 + bw as f64 * 0.5,
                    min_y as f64 + bh as f64 * 0.5,
                    area as f64,
                ));
            }
        }
    }

    if blobs.len() < 2 {
        return None;
    }

    let mut best_score = -1.0_f64;
    let mut best_scale: Option<f64> = None;

    for i in 0..blobs.len() {
        let (tx, ty, tw, th, tcx, tcy, tarea) = blobs[i];
        for j in 0..blobs.len() {
            if i == j {
                continue;
            }
            let (bx, by, bw, bh, bcx, bcy, barea) = blobs[j];
            if bcy <= tcy {
                continue;
            }
            let avg_w = 0.5 * (tw + bw) as f64;
            let avg_h = 0.5 * (th + bh) as f64;
            if (tcx - bcx).abs() > (0.70 * tw.max(bw) as f64).max(6.0) {
                continue;
            }
            let w_ratio = tw as f64 / bw.max(1) as f64;
            let h_ratio = th as f64 / bh.max(1) as f64;
            if !(0.48..=2.10).contains(&w_ratio) || !(0.48..=2.10).contains(&h_ratio) {
                continue;
            }
            let gap = (by - (ty + th)) as f64;
            if !(0.12 * avg_h..=2.30 * avg_h).contains(&gap) {
                continue;
            }

            let lamp_span_px = ((by + bh) - ty) as f64;
            let center_dy_px = bcy - tcy;
            let cx_mid = (0.5 * (tcx + bcx)).round() as i32;

            let col_half = (0.55 * avg_w).round().max(5.0) as i32;
            let xs = (cx_mid - col_half).max(0) as u32;
            let xe = ((cx_mid + col_half + 1).min(rw as i32)) as u32;
            let mast_y0 = ((by + bh).min(rh as i32 - 1)) as u32;
            let mast_y1 = ((mast_y0 as f64 + 3.2 * lamp_span_px) as u32).min(rh);
            if mast_y1 <= mast_y0 + 4 {
                continue;
            }

            let mut mast_rows = 0usize;
            let mut lowest_rel = 0u32;
            let mut gap_run = 0u32;
            let max_gap_run = ((0.20 * lamp_span_px) as u32).max(5);

            for y in mast_y0..mast_y1 {
                let mut row_red = false;
                for x in xs..xe {
                    if mast_mask.get_pixel(x, y)[0] > 0 {
                        row_red = true;
                        break;
                    }
                }
                if row_red {
                    mast_rows += 1;
                    lowest_rel = y - mast_y0;
                    gap_run = 0;
                } else {
                    gap_run += 1;
                    if gap_run > max_gap_run {
                        break;
                    }
                }
            }

            let mast_len = lowest_rel + 1;
            if mast_len < ((0.50 * lamp_span_px) as u32).max(5) {
                continue;
            }
            if (mast_rows as f64 / mast_len.max(1) as f64) < 0.58 {
                continue;
            }

            let lowest_mast_y = mast_y0 + lowest_rel;
            let stick_h_px = (lowest_mast_y as i32 - ty) as f64;
            let scale_lamps =
                0.5 * ((lamp_span_px / mh as f64) / 0.0534 + (center_dy_px / mh as f64) / 0.0311);
            let scale_stick = (stick_h_px / mh as f64) / 0.1368;
            let visual_scale = if lowest_mast_y < rh.saturating_sub(5) {
                0.65 * scale_lamps + 0.35 * scale_stick
            } else {
                scale_lamps
            };

            if !(0.10..=2.40).contains(&visual_scale) {
                continue;
            }

            let center_bias =
                1.0 - (((rx as f64 + cx_mid as f64) / mw as f64 - 0.50).abs()).min(0.5);
            let score = (tarea + barea + mast_rows as f64 * 4.0) * center_bias;
            if score > best_score {
                best_score = score;
                best_scale = Some(visual_scale);
            }
        }
    }

    best_scale
}

pub struct OcrBackend {
    engine: Option<OcrEngine>,
}

impl OcrBackend {
    pub fn new() -> Self {
        let dir = AppConfig::config_dir();
        let det_path = dir.join("text-detection.rten");
        let rec_path = dir.join("text-recognition.rten");
        if det_path.exists() && rec_path.exists() {
            if let (Ok(det_model), Ok(rec_model)) =
                (Model::load_file(det_path), Model::load_file(rec_path))
            {
                if let Ok(engine) = OcrEngine::new(OcrEngineParams {
                    detection_model: Some(det_model),
                    recognition_model: Some(rec_model),
                    ..Default::default()
                }) {
                    return Self {
                        engine: Some(engine),
                    };
                }
            }
        }
        Self { engine: None }
    }

    pub fn read_crop(&self, crop: &RgbaImage) -> String {
        let Some(ref engine) = self.engine else {
            return String::new();
        };
        let w = (crop.width() * 2).max(16);
        let h = (crop.height() * 2).max(16);
        let scaled = image::imageops::resize(crop, w, h, FilterType::Triangle);
        let rgb = image::DynamicImage::ImageRgba8(scaled).to_rgb8();
        let Ok(img_src) = ImageSource::from_bytes(rgb.as_raw(), rgb.dimensions()) else {
            return String::new();
        };
        let Ok(ocr_input) = engine.prepare_input(img_src) else {
            return String::new();
        };
        engine.get_text(&ocr_input).unwrap_or_default()
    }
}

pub struct OcrTelemetryWorker {
    cfg: AppConfig,
    telemetry: Arc<Mutex<SharedTelemetry>>,
    running: Arc<AtomicBool>,
    clear_distance_flag: Arc<AtomicBool>,
    force_refresh_limit_flag: Arc<AtomicBool>,
    force_refresh_all_flag: Arc<AtomicBool>,
}

impl OcrTelemetryWorker {
    pub fn spawn(
        cfg: AppConfig,
        telemetry: Arc<Mutex<SharedTelemetry>>,
        running: Arc<AtomicBool>,
        clear_distance_flag: Arc<AtomicBool>,
        force_refresh_limit_flag: Arc<AtomicBool>,
        force_refresh_all_flag: Arc<AtomicBool>,
    ) {
        let worker = Self {
            cfg,
            telemetry,
            running,
            clear_distance_flag,
            force_refresh_limit_flag,
            force_refresh_all_flag,
        };
        thread::spawn(move || worker.run());
    }

    fn run(self) {
        let target_hz = self.cfg.runtime.ocr_worker_hz.max(3) as f64;
        let interval = Duration::from_secs_f64(1.0 / target_hz);
        let rois = &self.cfg.rois_normalized;
        let mon_idx = self.cfg.display.monitor_index;
        let window = self.cfg.runtime.smoothing_window.max(1);
        let ignore_limits = &self.cfg.speed_rules.ignore_limits_mph;
        let auto_units = self.cfg.safety.auto_parse_distance_units;

        let ocr = OcrBackend::new();
        let start_time = Instant::now();

        let mut speed_hist: VecDeque<f64> = VecDeque::with_capacity(window);
        let mut limit_hist: VecDeque<f64> = VecDeque::with_capacity(window.max(3));
        let mut dist_hist: VecDeque<f64> = VecDeque::with_capacity(window);
        let mut sig_dist_hist: VecDeque<f64> = VecDeque::with_capacity(window);
        let mut station_hist: VecDeque<String> = VecDeque::with_capacity(4);
        let mut platform_hist: VecDeque<String> = VecDeque::with_capacity(4);

        let mut pending_jump_dist: Option<f64> = None;
        let mut pending_sig_jump_dist: Option<f64> = None;
        let mut last_valid_limit: Option<f64> = None;
        let mut pending_ocr_limit: Option<i32> = None;
        let mut pending_ocr_limit_count: usize = 0;
        let mut disagree_streak: usize = 0;
        let mut frame_idx: u64 = 0;

        while self.running.load(Ordering::Relaxed) {
            let t0 = Instant::now();
            let now_sec = start_time.elapsed().as_secs_f64();
            frame_idx += 1;

            let force_all = self.force_refresh_all_flag.swap(false, Ordering::AcqRel);
            let force_lim = self.force_refresh_limit_flag.swap(false, Ordering::AcqRel);
            let clear_dst = self.clear_distance_flag.swap(false, Ordering::AcqRel);

            if force_all {
                speed_hist.clear();
                limit_hist.clear();
                dist_hist.clear();
                sig_dist_hist.clear();
                station_hist.clear();
                platform_hist.clear();
                pending_jump_dist = None;
                pending_sig_jump_dist = None;
                last_valid_limit = None;
                pending_ocr_limit = None;
                pending_ocr_limit_count = 0;
                disagree_streak = 0;
            } else {
                if force_lim {
                    limit_hist.clear();
                    last_valid_limit = None;
                    pending_ocr_limit = None;
                    pending_ocr_limit_count = 0;
                    disagree_streak = 0;
                }
                if clear_dst {
                    dist_hist.clear();
                    sig_dist_hist.clear();
                    station_hist.clear();
                    platform_hist.clear();
                    pending_jump_dist = None;
                    pending_sig_jump_dist = None;
                }
            }

            if let Some((full_img, _, _)) = capture_monitor_image(mon_idx) {
                let (blue_ref, red_ref) = self
                    .telemetry
                    .lock()
                    .map(|t| (t.blue_needle_mph, t.red_limit_mph))
                    .unwrap_or((None, None));

                // 1. Speed OCR + 1<->7 disambiguation + wheel fallback
                let raw_spd = rois
                    .get("speed")
                    .and_then(|b| crop_rgba(&full_img, *b))
                    .and_then(|c| parse_first_int(&ocr.read_crop(&c)));
                let spd = disambiguate_1_vs_7(raw_spd, blue_ref, 10.5, true);
                let mut spd_updated = false;
                if let Some(s) = spd {
                    if (0.0..=145.0).contains(&s) {
                        if speed_hist.len() >= window {
                            speed_hist.pop_front();
                        }
                        speed_hist.push_back(s);
                        spd_updated = true;
                    }
                }

                // 2. Speed Limit OCR + Red Dot cross-validation
                let raw_lim = rois
                    .get("speedLimit")
                    .and_then(|b| crop_rgba(&full_img, *b))
                    .and_then(|c| parse_first_int(&ocr.read_crop(&c)));
                let lim = disambiguate_1_vs_7(raw_lim, red_ref, 10.5, false);
                let mut ignored_low: Option<i32> = None;
                let mut lim_updated = false;

                if let Some(l) = lim {
                    if (5.0..=150.0).contains(&l) {
                        let lim_int = l.round() as i32;
                        if ignore_limits.contains(&lim_int) {
                            ignored_low = Some(lim_int);
                        } else if lim_int % 5 == 0 {
                            let red_snapped = red_ref
                                .filter(|&r| (12.5..=145.0).contains(&r))
                                .map(|r| ((r / 5.0).round() as i32) * 5);

                            if let Some(rs) = red_snapped {
                                if (lim_int - rs).abs() <= 6 {
                                    pending_ocr_limit = None;
                                    pending_ocr_limit_count = 0;
                                    disagree_streak = 0;
                                    if limit_hist.len() >= window.max(3) {
                                        limit_hist.pop_front();
                                    }
                                    limit_hist.push_back(lim_int as f64);
                                    last_valid_limit = median_of(&limit_hist);
                                    lim_updated = true;
                                } else {
                                    if pending_ocr_limit == Some(lim_int) {
                                        pending_ocr_limit_count += 1;
                                    } else {
                                        pending_ocr_limit = Some(lim_int);
                                        pending_ocr_limit_count = 1;
                                    }
                                    if pending_ocr_limit_count >= 3 {
                                        disagree_streak = pending_ocr_limit_count;
                                        limit_hist.clear();
                                        limit_hist.push_back(lim_int as f64);
                                        last_valid_limit = Some(lim_int as f64);
                                        lim_updated = true;
                                    }
                                }
                            } else {
                                pending_ocr_limit = None;
                                pending_ocr_limit_count = 0;
                                disagree_streak = 0;
                                if limit_hist.len() >= window.max(3) {
                                    limit_hist.pop_front();
                                }
                                limit_hist.push_back(lim_int as f64);
                                last_valid_limit = median_of(&limit_hist);
                                lim_updated = true;
                            }
                        }
                    }
                }

                // 3. Station & Signal Distance OCR
                let dst = rois
                    .get("stationDistance")
                    .and_then(|b| crop_rgba(&full_img, *b))
                    .and_then(|c| parse_distance_miles(&ocr.read_crop(&c), auto_units));
                push_distance(dst, &mut dist_hist, &mut pending_jump_dist, window);

                let sdst = rois
                    .get("signalDistance")
                    .and_then(|b| crop_rgba(&full_img, *b))
                    .and_then(|c| parse_distance_miles(&ocr.read_crop(&c), auto_units));
                push_distance(sdst, &mut sig_dist_hist, &mut pending_sig_jump_dist, window);

                // 4. Dispatch banner OCR
                let cue = if force_all
                    || (frame_idx % 2 == 0 && self.cfg.safety.read_dispatch_banner)
                {
                    rois.get("dispatchStatus")
                        .and_then(|b| crop_rgba(&full_img, *b))
                        .map(|c| parse_dispatch_cue(&ocr.read_crop(&c)))
                        .unwrap_or(DispatchCue::None)
                } else {
                    DispatchCue::None
                };

                // 5. Station Name & Platform OCR
                let mut stn_update: Option<String> = None;
                let mut plat_update: Option<String> = None;
                if force_all || frame_idx <= 3 || frame_idx % 8 == 0 {
                    if let Some(&sd_box) = rois.get("stationDistance") {
                        let (s_name, p_name) = read_station_and_platform(&full_img, sd_box, &ocr);
                        if !s_name.is_empty() {
                            if station_hist.len() >= 4 {
                                station_hist.pop_front();
                            }
                            station_hist.push_back(s_name);
                            stn_update = most_common(&station_hist);
                        } else if force_all {
                            stn_update = Some(String::new());
                        }
                        if !p_name.is_empty() {
                            if platform_hist.len() >= 4 {
                                platform_hist.pop_front();
                            }
                            platform_hist.push_back(p_name);
                            plat_update = most_common(&platform_hist);
                        } else if force_all {
                            plat_update = Some(String::new());
                        }
                    }
                }

                if let Ok(mut tel) = self.telemetry.lock() {
                    if !speed_hist.is_empty() {
                        tel.speed_mph = median_of(&speed_hist);
                        if spd_updated {
                            tel.speed_updated_at = now_sec;
                        }
                    } else if force_all {
                        tel.speed_mph = None;
                        tel.speed_updated_at = 0.0;
                    }

                    if let Some(lvl) = last_valid_limit {
                        tel.ocr_limit_mph = Some(lvl);
                        tel.ocr_limit_disagree_streak = disagree_streak;
                        if lim_updated {
                            tel.ocr_limit_updated_at = now_sec;
                        }
                    } else if force_all || force_lim {
                        tel.ocr_limit_mph = None;
                        tel.ocr_limit_updated_at = 0.0;
                        tel.ocr_limit_disagree_streak = 0;
                    }

                    tel.ignored_low_limit = ignored_low;
                    if !dist_hist.is_empty() {
                        tel.station_distance_miles = median_of(&dist_hist);
                    } else if force_all {
                        tel.station_distance_miles = None;
                    }
                    if !sig_dist_hist.is_empty() {
                        tel.signal_distance_miles = median_of(&sig_dist_hist);
                    } else if force_all {
                        tel.signal_distance_miles = None;
                    }
                    if force_all || frame_idx % 2 == 0 {
                        tel.dispatch_cue = cue;
                    }
                    if let Some(sn) = stn_update {
                        tel.station_name = sn;
                    }
                    if let Some(pn) = plat_update {
                        tel.platform_name = pn;
                    }
                    let dt = t0.elapsed().as_secs_f64().max(0.01);
                    tel.ocr_fps = (1.0 / dt).min(target_hz);
                }
            }

            let elapsed = t0.elapsed();
            if elapsed < interval {
                thread::sleep(interval - elapsed);
            }
        }
    }
}

fn median_of(dq: &VecDeque<f64>) -> Option<f64> {
    if dq.is_empty() {
        return None;
    }
    let mut v: Vec<f64> = dq.iter().copied().collect();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    Some(v[v.len() / 2])
}

fn most_common(dq: &VecDeque<String>) -> Option<String> {
    let mut counts: HashMap<&str, usize> = HashMap::new();
    for s in dq {
        *counts.entry(s.as_str()).or_insert(0) += 1;
    }
    counts
        .into_iter()
        .max_by_key(|&(_, c)| c)
        .map(|(s, _)| s.to_string())
}

fn parse_first_int(raw: &str) -> Option<f64> {
    let digits: String = raw
        .chars()
        .skip_while(|c| !c.is_ascii_digit())
        .take_while(|c| c.is_ascii_digit())
        .collect();
    digits.parse::<f64>().ok()
}

fn disambiguate_1_vs_7(
    ocr_val: Option<f64>,
    wheel_ref: Option<f64>,
    max_dev: f64,
    fallback_to_wheel: bool,
) -> Option<f64> {
    let Some(ov) = ocr_val else {
        return if fallback_to_wheel {
            wheel_ref.map(|w| w.round())
        } else {
            None
        };
    };
    let Some(wref) = wheel_ref else {
        return Some(ov);
    };

    let base_i = ov.round() as i32;
    let s = base_i.to_string();
    let mut cands = vec![base_i];
    if s.contains('1') {
        if let Ok(v) = s.replacen('1', "7", 1).parse::<i32>() {
            cands.push(v);
        }
        if let Ok(v) = s.replace('1', "7").parse::<i32>() {
            cands.push(v);
        }
    }
    if s.contains('7') {
        if let Ok(v) = s.replacen('7', "1", 1).parse::<i32>() {
            cands.push(v);
        }
        if let Ok(v) = s.replace('7', "1").parse::<i32>() {
            cands.push(v);
        }
    }

    let best = cands
        .into_iter()
        .filter(|c| (0..=160).contains(c))
        .min_by(|a, b| {
            (*a as f64 - wref)
                .abs()
                .partial_cmp(&(*b as f64 - wref).abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .unwrap_or(base_i);

    if (best as f64 - wref).abs() <= max_dev {
        Some(best as f64)
    } else if fallback_to_wheel {
        Some(wref.round())
    } else {
        Some(ov)
    }
}

fn parse_distance_miles(raw: &str, auto_units: bool) -> Option<f64> {
    let low = raw.to_lowercase();
    let mut tok = String::new();
    let mut started = false;
    for ch in low.chars() {
        if ch.is_ascii_digit() || (started && ch == '.') {
            tok.push(ch);
            started = true;
        } else if started {
            break;
        }
    }
    if tok.is_empty() {
        return None;
    }

    let val = if !tok.contains('.') && tok.len() == 3 && tok.starts_with('0') && !low.contains("yd") && !low.contains("ch") {
        format!("0.{}", &tok[1..]).parse::<f64>().ok()?
    } else if !tok.contains('.') && tok.len() == 2 && tok.starts_with('0') && !low.contains("yd") && !low.contains("ch") {
        format!("0.0{}", &tok[1..]).parse::<f64>().ok()?
    } else {
        tok.parse::<f64>().ok()?
    };

    if auto_units {
        if low.contains("yd") {
            return Some(val / 1760.0);
        }
        if low.contains("ch") {
            return Some(val / 80.0);
        }
    }
    Some(val)
}

fn push_distance(
    val: Option<f64>,
    hist: &mut VecDeque<f64>,
    pending: &mut Option<f64>,
    window: usize,
) {
    let Some(v) = val else {
        return;
    };
    if !(0.0..=25.0).contains(&v) {
        return;
    }
    if let Some(&last) = hist.back() {
        if v > last + 0.12 || v < last - 0.18 {
            if let Some(p) = *pending {
                if (v - p).abs() <= 0.25 {
                    hist.clear();
                    hist.push_back(v);
                    *pending = None;
                    return;
                }
            }
            *pending = Some(v);
            return;
        }
    }
    *pending = None;
    if hist.len() >= window {
        hist.pop_front();
    }
    hist.push_back(v);
}

fn parse_dispatch_cue(raw: &str) -> DispatchCue {
    let low = raw.to_lowercase();
    if low.contains("unlock door") || low.contains("open door") || low.contains("press t") {
        return DispatchCue::OpenDoors;
    }
    if low.contains("board") || low.contains("load") || low.contains("wait") || low.contains("guard") {
        return DispatchCue::Boarding;
    }
    if low.contains("close") {
        return DispatchCue::CloseDoors;
    }
    if low.contains("ready") || low.contains("depart") || low.contains("proceed") {
        return DispatchCue::ReadyDepart;
    }
    DispatchCue::None
}

fn read_station_and_platform(
    full: &RgbaImage,
    sd: NormalizedBox,
    ocr: &OcrBackend,
) -> (String, String) {
    let cy_dist = sd.y + sd.h * 0.5;

    // 1. Yellow station name above stationDistance
    let nx = (sd.x - sd.w * 2.25).max(0.004);
    let ny = (cy_dist - (sd.h * 1.55).max(0.042)).max(0.0);
    let nw = (sd.w * 3.25).min(1.0 - nx);
    let nh = ((sd.h * 1.45).max(0.038)).min(1.0 - ny);
    let station_name = crop_rgba(full, NormalizedBox { x: nx, y: ny, w: nw, h: nh })
        .map(|c| match_scr_station(&ocr.read_crop(&c)))
        .unwrap_or_default();

    // 2. White platform text below stationDistance
    let px = (sd.x - sd.w * 2.25).max(0.004);
    let py = (cy_dist + (sd.h * 0.38).max(0.011)).min(0.98);
    let pw = (sd.w * 2.20).min(1.0 - px);
    let ph = ((sd.h * 1.35).max(0.036)).min(1.0 - py);
    let platform_name = crop_rgba(full, NormalizedBox { x: px, y: py, w: pw, h: ph })
        .map(|c| parse_platform(&ocr.read_crop(&c)))
        .unwrap_or_default();

    (station_name, platform_name)
}

fn match_scr_station(raw: &str) -> String {
    let cleaned: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c.is_whitespace() || c == '-' || c == '&' || c == '\'' {
                c
            } else {
                ' '
            }
        })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");

    if cleaned.len() < 3 || !cleaned.chars().any(|c| c.is_ascii_alphabetic()) {
        return String::new();
    }
    let low = cleaned.to_lowercase();
    if let Some(aliased) = resolve_station_alias(&low) {
        return aliased.to_string();
    }
    for &st in SCR_STATIONS {
        if st.to_lowercase() == low {
            return st.to_string();
        }
    }
    // Simple Levenshtein fuzzy match against SCR_STATIONS
    let mut best_station = "";
    let mut best_dist = usize::MAX;
    for &st in SCR_STATIONS {
        let d = levenshtein(&low, &st.to_lowercase());
        if d < best_dist {
            best_dist = d;
            best_station = st;
        }
    }
    if best_dist <= 3 && !best_station.is_empty() {
        return best_station.to_string();
    }
    cleaned.chars().take(34).collect()
}

fn parse_platform(raw: &str) -> String {
    let low = raw.to_lowercase();
    let Some(idx) = low.find("plat") else {
        return String::new();
    };
    let after = &raw[idx..];
    let mut parts = after.split_whitespace();
    let _ = parts.next(); // skip "Platform"
    let Some(tok_raw) = parts.next() else {
        return String::new();
    };
    let mut tok: String = tok_raw
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .take(3)
        .collect();
    if tok.is_empty() {
        return String::new();
    }
    tok = tok.replace(['O', 'o', 'D', 'Q'], "0");
    if tok.len() == 1 && (tok == "I" || tok == "l" || tok == "i") {
        tok = "1".to_string();
    }
    format!("Platform {}", tok.to_uppercase())
}

fn levenshtein(a: &str, b: &str) -> usize {
    let b_chars: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b_chars.len()).collect();
    let mut curr = vec![0; b_chars.len() + 1];
    for (i, ac) in a.chars().enumerate() {
        curr[0] = i + 1;
        for (j, &bc) in b_chars.iter().enumerate() {
            let cost = if ac == bc { 0 } else { 1 };
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[b_chars.len()]
}

#[allow(dead_code)]
fn _unused_path_hint() -> PathBuf {
    AppConfig::config_dir()
}
