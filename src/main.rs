use eframe::egui;
use image::RgbaImage;
use imageproc::contours::{find_contours, BorderType};
use scr_driver_rs::controller::SCRDriverHandle;
use scr_driver_rs::models::{
    AppConfig, DriveState, NormalizedBox, SignalAspect, TrackViewMode, SPEED_OVERRIDE_PRESETS,
    STATUS_WINDOW_TITLE, WAIT_AT_STATION_PRESETS,
};
use scr_driver_rs::platform::{focus_roblox_window, get_roblox_client_rect_on_monitor};
use scr_driver_rs::vision::{
    capture_monitor_image, classify_signal_from_crop, detect_aws_from_crop,
    inspect_concentric_wheel_from_full, rgb_to_cv_hsv, scan_doors_icon_from_crop,
};
use std::collections::HashMap;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};
use xcap::Monitor;

const ROI_STEPS: &[(&str, &str, &str, egui::Color32)] = &[
    (
        "aws",
        "1. AWS Hub",
        "Tight square around the dark circular AWS sunflower (150° / 1.20°/MPH pivot).",
        egui::Color32::from_rgb(217, 119, 6),
    ),
    (
        "speedDial",
        "2. Speed Wheel",
        "Bottom-right speedometer wheel covering 0..130+ MPH ticks, Green Cap, and Red Dot.",
        egui::Color32::from_rgb(16, 185, 129),
    ),
    (
        "startupIcons",
        "3. Startup E/P/B",
        "2x2 box around Pantograph (top-left), Battery (top-right), Engine (bottom-left).",
        egui::Color32::from_rgb(217, 70, 239),
    ),
    (
        "doorsIcon",
        "4. Doors Icon",
        "Unlock/Open & Close Doors icon pair at top-left of toolbar.",
        egui::Color32::from_rgb(2, 132, 199),
    ),
    (
        "speed",
        "5. Speed OCR",
        "Current numeric MPH readout above the red speed-limit circle.",
        egui::Color32::from_rgb(37, 99, 235),
    ),
    (
        "speedLimit",
        "6. Limit OCR",
        "Posted speed limit digits inside the red-bordered white circle.",
        egui::Color32::from_rgb(8, 145, 178),
    ),
    (
        "signal",
        "7. Signal Head",
        "4-aspect UK signal light head on the bottom-left panel.",
        egui::Color32::from_rgb(22, 163, 74),
    ),
    (
        "signalDistance",
        "8. Signal Dist",
        "Live distance directly below the signal head.",
        egui::Color32::from_rgb(234, 88, 12),
    ),
    (
        "stationDistance",
        "9. Station Dist",
        "Live distance to platform start (0.00 mi) in the bottom-left next-stop box.",
        egui::Color32::from_rgb(147, 51, 234),
    ),
    (
        "dispatchStatus",
        "10. Doors Banner",
        "Colored prompt banner above toolbar icons.",
        egui::Color32::from_rgb(225, 29, 72),
    ),
];

#[derive(PartialEq, Eq, Clone, Copy)]
enum AppMode {
    Overlay,
    SetupSettings,
    SetupVerifyFullScreen,
}

fn auto_calibrate_scr_hud(
    img: &RgbaImage,
    mon_left: i32,
    mon_top: i32,
) -> (HashMap<String, NormalizedBox>, String) {
    let img_w = img.width() as f64;
    let img_h = img.height() as f64;
    let (vx0_i, vy0_i, vx1_i, vy1_i) =
        get_roblox_client_rect_on_monitor(mon_left, mon_top, img.width(), img.height());
    let vx0 = vx0_i as f64;
    let vy0 = vy0_i as f64;
    let vx1 = vx1_i as f64;
    let vy1 = vy1_i as f64;
    let vw = (vx1 - vx0).max(200.0);
    let vh = (vy1 - vy0).max(200.0);

    let norm_box = |x1: f64, y1: f64, x2: f64, y2: f64| -> NormalizedBox {
        let cx1 = x1.clamp(0.0, (img_w - 4.0).max(0.0));
        let cy1 = y1.clamp(0.0, (img_h - 4.0).max(0.0));
        let cx2 = x2.clamp(cx1 + 6.0, img_w);
        let cy2 = y2.clamp(cy1 + 6.0, img_h);
        NormalizedBox {
            x: (cx1 / img_w * 10000.0).round() / 10000.0,
            y: (cy1 / img_h * 10000.0).round() / 10000.0,
            w: ((cx2 - cx1) / img_w * 10000.0).round() / 10000.0,
            h: ((cy2 - cy1) / img_h * 10000.0).round() / 10000.0,
        }
    };

    let mut notes = Vec::new();

    let sr_x0 = (vx0 + vw * 0.62) as u32;
    let sr_x1 = (vx0 + vw * 0.90).min(img_w) as u32;
    let sr_y0 = (vy0 + vh * 0.76) as u32;
    let sr_y1 = vy1.min(img_h) as u32;

    let mut lim_cx: Option<f64> = None;
    let mut lim_cy: Option<f64> = None;
    let mut lim_r: Option<f64> = None;

    if sr_x1 > sr_x0 + 10 && sr_y1 > sr_y0 + 10 {
        let rw = sr_x1 - sr_x0;
        let rh = sr_y1 - sr_y0;
        let mut red_mask = image::GrayImage::new(rw, rh);
        let mut white_mask = image::GrayImage::new(rw, rh);
        for y in 0..rh {
            for x in 0..rw {
                let p = img.get_pixel(sr_x0 + x, sr_y0 + y);
                let (h, s, v) = rgb_to_cv_hsv(p[0], p[1], p[2]);
                if (h <= 12 || h >= 168) && s >= 125 && v >= 110 {
                    red_mask.put_pixel(x, y, image::Luma([255]));
                }
                if s <= 65 && v >= 185 {
                    white_mask.put_pixel(x, y, image::Luma([255]));
                }
            }
        }
        let contours = find_contours::<i32>(&red_mask);
        let mut best_score = 0.0_f64;
        for c in contours {
            if c.border_type != BorderType::Outer || c.points.len() < 8 {
                continue;
            }
            let min_x = c.points.iter().map(|pt| pt.x).min().unwrap_or(0);
            let max_x = c.points.iter().map(|pt| pt.x).max().unwrap_or(0);
            let min_y = c.points.iter().map(|pt| pt.y).min().unwrap_or(0);
            let max_y = c.points.iter().map(|pt| pt.y).max().unwrap_or(0);
            let bw = (max_x - min_x + 1) as f64;
            let bh = (max_y - min_y + 1) as f64;
            let area = bw * bh;
            if area < 250.0 {
                continue;
            }
            let aspect = bw / bh.max(1.0);
            let rad_est = 0.25 * (bw + bh);
            if !(0.72..=1.38).contains(&aspect) || !(vh * 0.016..=vh * 0.065).contains(&rad_est) {
                continue;
            }
            let pad_x = (bw * 0.22) as i32;
            let pad_y = (bh * 0.22) as i32;
            let ix0 = (min_x + pad_x).max(0) as u32;
            let ix1 = (max_x - pad_x).min(rw as i32 - 1) as u32;
            let iy0 = (min_y + pad_y).max(0) as u32;
            let iy1 = (max_y - pad_y).min(rh as i32 - 1) as u32;
            if ix1 <= ix0 || iy1 <= iy0 {
                continue;
            }
            let mut white_cnt = 0usize;
            let mut total_cnt = 0usize;
            for yy in iy0..=iy1 {
                for xx in ix0..=ix1 {
                    total_cnt += 1;
                    if white_mask.get_pixel(xx, yy)[0] > 0 {
                        white_cnt += 1;
                    }
                }
            }
            let white_ratio = white_cnt as f64 / total_cnt.max(1) as f64;
            if white_ratio >= 0.42 {
                let score = white_ratio * area;
                if score > best_score {
                    best_score = score;
                    lim_cx = Some(sr_x0 as f64 + min_x as f64 + bw * 0.5);
                    lim_cy = Some(sr_y0 as f64 + min_y as f64 + bh * 0.5);
                    lim_r = Some(rad_est);
                }
            }
        }
    }

    let (u, lcx, lcy) = if let (Some(cx), Some(cy), Some(r)) = (lim_cx, lim_cy, lim_r) {
        notes.push(format!("Speed Limit ring detected (r={r:.0}px)"));
        (r, cx, cy)
    } else {
        let u_fb = vh * 0.0308;
        notes.push(format!("Using SCR viewport scale fallback (U={u_fb:.0}px)"));
        (u_fb, vx1 - 12.5 * u_fb, vy1 - 1.70 * u_fb)
    };

    let aws_cx = lcx + 9.02 * u;
    let aws_cy = lcy - 1.78 * u;
    let aws_r = 3.22 * u;
    let sig_cx = vx0 + 9.76 * u;

    let mut rois = HashMap::new();
    rois.insert(
        "aws".to_string(),
        norm_box(aws_cx - aws_r, aws_cy - aws_r, aws_cx + aws_r, aws_cy + aws_r),
    );
    rois.insert(
        "speedDial".to_string(),
        norm_box(
            aws_cx - 6.35 * u,
            aws_cy - 6.15 * u,
            (aws_cx + 3.8 * u).min(img_w),
            (aws_cy + 3.5 * u).min(vy1),
        ),
    );
    rois.insert(
        "startupIcons".to_string(),
        norm_box(lcx + 1.75 * u, lcy - 7.85 * u, lcx + 5.55 * u, lcy - 4.45 * u),
    );
    rois.insert(
        "doorsIcon".to_string(),
        norm_box(lcx - 2.95 * u, lcy - 7.85 * u, lcx + 0.48 * u, lcy - 6.15 * u),
    );
    rois.insert(
        "speed".to_string(),
        norm_box(lcx - 1.15 * u, lcy - 2.60 * u, lcx + 1.15 * u, lcy - 1.35 * u),
    );
    rois.insert(
        "speedLimit".to_string(),
        norm_box(lcx - 1.18 * u, lcy - 1.12 * u, lcx + 1.18 * u, lcy + 1.12 * u),
    );
    rois.insert(
        "signal".to_string(),
        norm_box(sig_cx - 1.05 * u, vy1 - 6.00 * u, sig_cx + 1.05 * u, vy1 - 2.15 * u),
    );
    rois.insert(
        "signalDistance".to_string(),
        norm_box(sig_cx - 1.25 * u, vy1 - 1.38 * u, sig_cx + 1.35 * u, vy1 - 0.28 * u),
    );
    rois.insert(
        "stationDistance".to_string(),
        norm_box(sig_cx - 3.95 * u, vy1 - 2.22 * u, sig_cx - 1.50 * u, vy1 - 1.32 * u),
    );
    rois.insert(
        "dispatchStatus".to_string(),
        norm_box(
            lcx - 3.10 * u,
            lcy - 9.75 * u,
            (lcx + 9.20 * u).min(img_w),
            lcy - 8.00 * u,
        ),
    );

    let summary = format!("Auto-Calibrated: {} — Verify boxes below!", notes.join(" · "));
    (rois, summary)
}

struct UnifiedScrApp {
    handle: Arc<SCRDriverHandle>,
    mode: AppMode,

    // Driving overlay state
    override_open: bool,
    advanced_open: bool,
    wait_menu_open: bool,
    always_on_top: bool,
    lock_while_driving: bool,
    win_w: f32,
    locked_pos: egui::Pos2,
    smooth_track_prog: f32,
    last_track_mode: Option<TrackViewMode>,
    last_frame: Instant,
    refresh_interval: Duration,

    // Setup / Calibration state
    draft_cfg: AppConfig,
    setup_tab: usize,
    monitor_list: Vec<String>,
    setup_status: String,
    captured_img: Option<RgbaImage>,
    captured_tex: Option<egui::TextureHandle>,
    captured_mon: (i32, i32),
    verify_summary: String,
    active_roi_key: String,
    drag_start: Option<egui::Pos2>,
    live_test_out: String,
}

impl UnifiedScrApp {
    fn new(handle: Arc<SCRDriverHandle>, cfg: &AppConfig, first_run: bool) -> Self {
        let hz = cfg.runtime.overlay_refresh_hz.clamp(10, 240) as f64;
        let monitor_list = Monitor::all()
            .unwrap_or_default()
            .iter()
            .enumerate()
            .map(|(i, m)| {
                format!(
                    "Monitor {} ({}x{})",
                    i + 1,
                    m.width().unwrap_or(0),
                    m.height().unwrap_or(0)
                )
            })
            .collect();

        Self {
            handle,
            mode: if first_run {
                AppMode::SetupSettings
            } else {
                AppMode::Overlay
            },
            override_open: false,
            advanced_open: false,
            wait_menu_open: false,
            always_on_top: cfg.runtime.window_always_on_top,
            lock_while_driving: cfg.runtime.lock_window_while_driving,
            win_w: cfg.runtime.window_width.clamp(380.0, 920.0),
            locked_pos: egui::pos2(cfg.runtime.window_x, cfg.runtime.window_y),
            smooth_track_prog: 0.0,
            last_track_mode: None,
            last_frame: Instant::now(),
            refresh_interval: Duration::from_secs_f64(1.0 / hz),
            draft_cfg: cfg.clone(),
            setup_tab: 0,
            monitor_list,
            setup_status: if first_run {
                "First-time setup: Spawn a train in SCR so the HUD is visible, then click Auto-Calibrate.".to_string()
            } else {
                "Adjust HUD calibration, driving rules, or keybinds, then click Save & Back to Driver.".to_string()
            },
            captured_img: None,
            captured_tex: None,
            captured_mon: (0, 0),
            verify_summary: String::new(),
            active_roi_key: "aws".to_string(),
            drag_start: None,
            live_test_out: String::new(),
        }
    }

    fn enter_setup_mode(&mut self, ctx: &egui::Context) {
        if self.handle.active.load(Ordering::Relaxed) {
            self.handle.toggle_active();
        }
        self.draft_cfg = self.handle.cfg.lock().unwrap().clone();
        self.mode = AppMode::SetupSettings;
        ctx.send_viewport_cmd(egui::ViewportCommand::Decorations(true));
        ctx.send_viewport_cmd(egui::ViewportCommand::InnerSize(egui::vec2(820.0, 600.0)));
    }

    fn return_to_overlay(&mut self, ctx: &egui::Context) {
        self.always_on_top = self.draft_cfg.runtime.window_always_on_top;
        self.lock_while_driving = self.draft_cfg.runtime.lock_window_while_driving;
        self.win_w = self.draft_cfg.runtime.window_width.clamp(380.0, 920.0);
        let hz = self.draft_cfg.runtime.overlay_refresh_hz.clamp(10, 240) as f64;
        self.refresh_interval = Duration::from_secs_f64(1.0 / hz);

        if let Ok(mut live_cfg) = self.handle.cfg.lock() {
            *live_cfg = self.draft_cfg.clone();
        }
        self.handle.force_reset_all();
        self.mode = AppMode::Overlay;

        let level = if self.always_on_top {
            egui::WindowLevel::AlwaysOnTop
        } else {
            egui::WindowLevel::Normal
        };
        ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(false));
        ctx.send_viewport_cmd(egui::ViewportCommand::Decorations(false));
        ctx.send_viewport_cmd(egui::ViewportCommand::WindowLevel(level));
        ctx.send_viewport_cmd(egui::ViewportCommand::OuterPosition(self.locked_pos));
        ctx.send_viewport_cmd(egui::ViewportCommand::InnerSize(egui::vec2(self.win_w, 360.0)));
    }

    fn persist_geometry(&self) {
        if let Ok(mut cfg) = self.handle.cfg.lock() {
            cfg.runtime.window_x = self.locked_pos.x;
            cfg.runtime.window_y = self.locked_pos.y;
            cfg.runtime.window_width = self.win_w;
            cfg.runtime.window_always_on_top = self.always_on_top;
            let _ = cfg.save();
        }
    }

    fn start_capture(&mut self, ctx: &egui::Context, auto_detect: bool) {
        ctx.send_viewport_cmd(egui::ViewportCommand::Minimized(true));
        thread::sleep(Duration::from_millis(2500));
        ctx.send_viewport_cmd(egui::ViewportCommand::Minimized(false));

        let Some((img, ml, mt)) = capture_monitor_image(self.draft_cfg.display.monitor_index) else {
            self.setup_status =
                "Screen capture failed. Check Screen Recording permissions.".to_string();
            return;
        };

        if auto_detect {
            let (rois, summary) = auto_calibrate_scr_hud(&img, ml, mt);
            self.draft_cfg.rois_normalized = rois;
            self.verify_summary = summary;
        } else {
            self.verify_summary =
                "Loaded saved calibration — select any box and drag on screen to adjust.".to_string();
        }

        self.draft_cfg.display.reference_width = img.width();
        self.draft_cfg.display.reference_height = img.height();

        let color_img = egui::ColorImage::from_rgba_unmultiplied(
            [img.width() as usize, img.height() as usize],
            img.as_raw(),
        );
        self.captured_tex =
            Some(ctx.load_texture("scr_hud", color_img, egui::TextureOptions::LINEAR));
        self.captured_img = Some(img);
        self.captured_mon = (ml, mt);
        self.mode = AppMode::SetupVerifyFullScreen;
        self.run_live_preview();
        ctx.send_viewport_cmd(egui::ViewportCommand::Decorations(false));
        ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(true));
    }

    fn run_live_preview(&mut self) {
        let Some(ref img) = self.captured_img else {
            return;
        };
        let Some(&box_n) = self.draft_cfg.rois_normalized.get(&self.active_roi_key) else {
            return;
        };
        self.live_test_out = match self.active_roi_key.as_str() {
            "speedDial" => {
                let aws_b = *self.draft_cfg.rois_normalized.get("aws").unwrap_or(&box_n);
                let (g, r, b) = inspect_concentric_wheel_from_full(
                    img,
                    box_n,
                    aws_b,
                    self.draft_cfg.dial_control.zero_angle_deg,
                    self.draft_cfg.dial_control.deg_per_mph,
                );
                format!("Wheel Test -> Green Cap: {g:?} | Red Dot: {r:?} | Blue Needle: {b:?}")
            }
            "aws" => {
                let hit = scr_driver_rs::vision::crop_rgba(img, box_n)
                    .map(|c| detect_aws_from_crop(&c))
                    .unwrap_or(false);
                format!("AWS Hub Test -> Yellow Sunflower Active: {hit}")
            }
            "signal" => {
                let sig = scr_driver_rs::vision::crop_rgba(img, box_n)
                    .map(|c| classify_signal_from_crop(&c).as_str())
                    .unwrap_or("UNKNOWN");
                format!("Signal Lamp Test -> {sig}")
            }
            "doorsIcon" => {
                let (o, c, w) = scr_driver_rs::vision::crop_rgba(img, box_n)
                    .map(|cr| scan_doors_icon_from_crop(&cr))
                    .unwrap_or((false, false, false));
                format!("Doors Icon Test -> OpenMagenta={o} | CloseBlue={c} | WarnFlash={w}")
            }
            k => format!("Selected [{k}] — drag across the HUD element on screen to adjust box."),
        };
    }

    fn render_verify_fullscreen(&mut self, ctx: &egui::Context) {
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE)
            .show(ctx, |ui| {
                let screen_rect = ui.max_rect();
                if let Some(ref tex) = self.captured_tex {
                    ui.painter().image(
                        tex.id(),
                        screen_rect,
                        egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                        egui::Color32::WHITE,
                    );
                }

                for &(key, _title, _desc, color) in ROI_STEPS {
                    if let Some(b) = self.draft_cfg.rois_normalized.get(key) {
                        let x1 = screen_rect.left() + b.x as f32 * screen_rect.width();
                        let y1 = screen_rect.top() + b.y as f32 * screen_rect.height();
                        let x2 = screen_rect.left() + (b.x + b.w) as f32 * screen_rect.width();
                        let y2 = screen_rect.top() + (b.y + b.h) as f32 * screen_rect.height();
                        let r = egui::Rect::from_min_max(egui::pos2(x1, y1), egui::pos2(x2, y2));
                        let active = key == self.active_roi_key;
                        ui.painter().rect_stroke(
                            r,
                            0.0,
                            egui::Stroke::new(if active { 3.0 } else { 1.8 }, color),
                            egui::StrokeKind::Outside,
                        );
                        ui.painter().text(
                            egui::pos2(x1 + 3.0, (y1 - 14.0).max(2.0)),
                            egui::Align2::LEFT_TOP,
                            key,
                            egui::FontId::monospace(11.0),
                            color,
                        );
                    }
                }

                let resp = ui.interact(screen_rect, ui.id().with("roi_drag"), egui::Sense::drag());
                if resp.drag_started() {
                    self.drag_start = resp.interact_pointer_pos();
                }
                if let (Some(p0), Some(p1)) = (self.drag_start, resp.interact_pointer_pos()) {
                    let x1 = p0.x.min(p1.x);
                    let y1 = p0.y.min(p1.y);
                    let x2 = p0.x.max(p1.x);
                    let y2 = p0.y.max(p1.y);
                    if (x2 - x1) >= 8.0 && (y2 - y1) >= 8.0 {
                        self.draft_cfg.rois_normalized.insert(
                            self.active_roi_key.clone(),
                            NormalizedBox {
                                x: ((x1 - screen_rect.left()) / screen_rect.width()) as f64,
                                y: ((y1 - screen_rect.top()) / screen_rect.height()) as f64,
                                w: ((x2 - x1) / screen_rect.width()) as f64,
                                h: ((y2 - y1) / screen_rect.height()) as f64,
                            },
                        );
                    }
                    if resp.drag_stopped() {
                        self.drag_start = None;
                        self.run_live_preview();
                    }
                }

                egui::Window::new("Auto-Calibration Verification")
                    .anchor(egui::Align2::CENTER_TOP, [0.0, 12.0])
                    .collapsible(false)
                    .resizable(false)
                    .show(ctx, |ui| {
                        ui.label(
                            egui::RichText::new(&self.verify_summary)
                                .color(egui::Color32::from_rgb(52, 211, 153))
                                .strong(),
                        );
                        egui::Grid::new("roi_selector")
                            .num_columns(5)
                            .spacing([6.0, 4.0])
                            .show(ui, |ui| {
                                for (i, &(key, title, _desc, color)) in
                                    ROI_STEPS.iter().enumerate()
                                {
                                    let selected = key == self.active_roi_key;
                                    let btn = egui::Button::new(
                                        egui::RichText::new(title)
                                            .color(egui::Color32::WHITE)
                                            .strong(),
                                    )
                                    .fill(if selected {
                                        color
                                    } else {
                                        egui::Color32::from_rgb(30, 41, 59)
                                    });
                                    if ui.add(btn).clicked() {
                                        self.active_roi_key = key.to_string();
                                        self.run_live_preview();
                                    }
                                    if i % 5 == 4 {
                                        ui.end_row();
                                    }
                                }
                            });
                        ui.label(
                            egui::RichText::new(&self.live_test_out)
                                .monospace()
                                .color(egui::Color32::from_rgb(56, 189, 248)),
                        );
                        ui.horizontal(|ui| {
                            if ui.button("Re-Run Auto-Calibrate").clicked() {
                                if let Some(ref img) = self.captured_img {
                                    let (rois, sum) = auto_calibrate_scr_hud(
                                        img,
                                        self.captured_mon.0,
                                        self.captured_mon.1,
                                    );
                                    self.draft_cfg.rois_normalized = rois;
                                    self.verify_summary = sum;
                                    self.run_live_preview();
                                }
                            }
                            if ui
                                .add(
                                    egui::Button::new(
                                        egui::RichText::new("Confirm & Start Driver")
                                            .color(egui::Color32::WHITE)
                                            .strong(),
                                    )
                                    .fill(egui::Color32::from_rgb(22, 163, 74)),
                                )
                                .clicked()
                            {
                                let _ = self.draft_cfg.save();
                                self.return_to_overlay(ctx);
                            }
                            if ui.button("Back to Settings").clicked() {
                                self.mode = AppMode::SetupSettings;
                                ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(false));
                                ctx.send_viewport_cmd(egui::ViewportCommand::Decorations(true));
                                ctx.send_viewport_cmd(egui::ViewportCommand::InnerSize(
                                    egui::vec2(820.0, 600.0),
                                ));
                            }
                        });
                    });
            });
    }

    fn render_setup_settings(&mut self, ctx: &egui::Context) {
        let mut visuals = egui::Visuals::dark();
        visuals.panel_fill = egui::Color32::from_rgb(15, 23, 42);
        ctx.set_visuals(visuals);

        egui::CentralPanel::default().show(ctx, |ui| {
            ui.heading("SCR Driver — HUD Calibration & Settings");
            ui.label("Calibrate your screen once, then drive with a single click.");
            ui.separator();

            ui.horizontal(|ui| {
                ui.selectable_value(&mut self.setup_tab, 0, "1. Auto HUD Calibration");
                ui.selectable_value(&mut self.setup_tab, 1, "2. Driving & Signal Rules");
                ui.selectable_value(&mut self.setup_tab, 2, "3. Keybindings");
            });
            ui.separator();

            match self.setup_tab {
                0 => {
                    ui.horizontal(|ui| {
                        ui.label("Roblox Monitor Index:");
                        ui.add(
                            egui::DragValue::new(&mut self.draft_cfg.display.monitor_index)
                                .range(1..=self.monitor_list.len().max(1)),
                        );
                        ui.label(self.monitor_list.join(", "));
                    });
                    ui.add_space(8.0);
                    ui.horizontal(|ui| {
                        if ui
                            .add(
                                egui::Button::new(
                                    egui::RichText::new("Auto-Calibrate Live Screen (2.5s Delay)")
                                        .color(egui::Color32::WHITE)
                                        .strong(),
                                )
                                .fill(egui::Color32::from_rgb(29, 78, 216)),
                            )
                            .clicked()
                        {
                            self.start_capture(ctx, true);
                        }
                        if ui.button("Review / Edit Current Boxes on Screen").clicked() {
                            self.start_capture(ctx, false);
                        }
                    });
                    ui.add_space(10.0);
                    for &(key, title, _, _) in ROI_STEPS {
                        if let Some(b) = self.draft_cfg.rois_normalized.get(key) {
                            ui.label(
                                egui::RichText::new(format!(
                                    "{title:<18} x={:.4}  y={:.4}  w={:.4}  h={:.4}",
                                    b.x, b.y, b.w, b.h
                                ))
                                .monospace(),
                            );
                        }
                    }
                }
                1 => {
                    egui::ScrollArea::vertical().max_height(360.0).show(ui, |ui| {
                        ui.checkbox(
                            &mut self.draft_cfg.dial_control.use_green_red_dot_dial,
                            "Exact Concentric Speed Wheel (150.0° start, 1.20°/MPH)",
                        );
                        ui.checkbox(
                            &mut self.draft_cfg.startup.auto_detect_purple_icons,
                            "Auto Magenta Startup Icons (E > P > B)",
                        );
                        ui.checkbox(
                            &mut self.draft_cfg.safety.use_door_icon_glow,
                            "Auto Door Icon Glow (Magenta Open / Blue Close)",
                        );
                        ui.checkbox(
                            &mut self.draft_cfg.safety.auto_aws_ack,
                            "60 Hz Fast AWS Reflex (Q)",
                        );
                        ui.checkbox(
                            &mut self.draft_cfg.runtime.lock_window_while_driving,
                            "Lock Status Bar in place while driving",
                        );
                        ui.checkbox(
                            &mut self.draft_cfg.terminating.enabled,
                            "Auto Terminating Platform Replay (48 SCR groups + Buffer Retry)",
                        );
                        ui.checkbox(
                            &mut self.draft_cfg.terminating.auto_click_next_leg,
                            "Auto-Slide & Click 'Next Leg' on Schedule Summary",
                        );
                        ui.separator();
                        egui::Grid::new("rules_grid")
                            .num_columns(2)
                            .spacing([12.0, 6.0])
                            .show(ui, |ui| {
                                ui.label("Overlay Refresh Rate (Hz):");
                                ui.add(
                                    egui::DragValue::new(
                                        &mut self.draft_cfg.runtime.overlay_refresh_hz,
                                    )
                                    .range(10..=240),
                                );
                                ui.end_row();

                                ui.label("Signal Stop Buffer (mi):");
                                ui.add(
                                    egui::DragValue::new(
                                        &mut self.draft_cfg.safety.signal_stop_buffer_miles,
                                    )
                                    .speed(0.005),
                                );
                                ui.end_row();

                                ui.label("Single Yellow Target (MPH):");
                                ui.add(egui::DragValue::new(
                                    &mut self.draft_cfg.speed_rules.single_yellow_target_mph,
                                ));
                                ui.end_row();

                                ui.label("Double Yellow Target (MPH):");
                                ui.add(egui::DragValue::new(
                                    &mut self.draft_cfg.speed_rules.double_yellow_target_mph,
                                ));
                                ui.end_row();

                                ui.label("Next Leg Hover Wait (sec):");
                                ui.add(
                                    egui::DragValue::new(
                                        &mut self.draft_cfg.terminating.next_leg_wait_sec,
                                    )
                                    .speed(0.5),
                                );
                                ui.end_row();
                            });
                    });
                }
                _ => {
                    egui::Grid::new("keys_grid")
                        .num_columns(2)
                        .spacing([12.0, 6.0])
                        .show(ui, |ui| {
                            ui.label("Throttle Up (Green Cap +):");
                            ui.text_edit_singleline(&mut self.draft_cfg.keybinds.throttle_up);
                            ui.end_row();

                            ui.label("Throttle Down / Brake:");
                            ui.text_edit_singleline(&mut self.draft_cfg.keybinds.throttle_down);
                            ui.end_row();

                            ui.label("AWS Acknowledge:");
                            ui.text_edit_singleline(&mut self.draft_cfg.keybinds.aws_acknowledge);
                            ui.end_row();

                            ui.label("Open / Close Doors:");
                            ui.text_edit_singleline(&mut self.draft_cfg.keybinds.doors);
                            ui.end_row();

                            ui.label("Pause / Resume Hotkey:");
                            ui.text_edit_singleline(&mut self.draft_cfg.keybinds.pause_toggle);
                            ui.end_row();

                            ui.label("Emergency Stop Hotkey:");
                            ui.text_edit_singleline(&mut self.draft_cfg.keybinds.emergency_stop);
                            ui.end_row();
                        });
                }
            }

            ui.separator();
            ui.horizontal(|ui| {
                ui.label(&self.setup_status);
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .add(
                            egui::Button::new(
                                egui::RichText::new("Save & Back to Driver")
                                    .color(egui::Color32::WHITE)
                                    .strong(),
                            )
                            .fill(egui::Color32::from_rgb(22, 163, 74)),
                        )
                        .clicked()
                    {
                        match self.draft_cfg.save() {
                            Ok(()) => self.return_to_overlay(ctx),
                            Err(e) => self.setup_status = format!("Save error: {e}"),
                        }
                    }
                    if AppConfig::config_path().exists()
                        && ui.button("Cancel").clicked()
                    {
                        self.return_to_overlay(ctx);
                    }
                });
            });
        });
    }

    fn render_overlay(&mut self, ctx: &egui::Context) {
        let now = Instant::now();
        let dt = now
            .duration_since(self.last_frame)
            .as_secs_f32()
            .clamp(0.001, 0.10);
        self.last_frame = now;

        let s = self.handle.telemetry.lock().unwrap().clone();
        let is_active = self.handle.active.load(Ordering::Relaxed);
        let locked = self.lock_while_driving && is_active;
        let (pk, ek) = {
            let c = self.handle.cfg.lock().unwrap();
            (
                c.keybinds.pause_toggle.to_uppercase(),
                c.keybinds.emergency_stop.to_uppercase(),
            )
        };

        if let Some(outer) = ctx.input(|i| i.viewport().outer_rect) {
            if locked {
                if (outer.min.x - self.locked_pos.x).abs() > 2.0
                    || (outer.min.y - self.locked_pos.y).abs() > 2.0
                {
                    ctx.send_viewport_cmd(egui::ViewportCommand::OuterPosition(self.locked_pos));
                }
            } else {
                self.locked_pos = outer.min;
            }
        }

        let mut visuals = egui::Visuals::dark();
        visuals.panel_fill = egui::Color32::from_rgb(15, 23, 42);
        ctx.set_visuals(visuals);

        egui::CentralPanel::default()
            .frame(
                egui::Frame::NONE
                    .fill(egui::Color32::from_rgb(15, 23, 42))
                    .stroke(egui::Stroke::new(1.0, egui::Color32::from_rgb(51, 65, 85))),
            )
            .show(ctx, |ui| {
                // ── Top Drag / Lock Header + Setup Button ─────────────────────
                let hdr_bg = if locked {
                    egui::Color32::from_rgb(15, 41, 30)
                } else {
                    egui::Color32::from_rgb(30, 41, 59)
                };
                let hdr_resp = egui::Frame::NONE
                    .fill(hdr_bg)
                    .inner_margin(egui::Margin::symmetric(10, 6))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            let (title_txt, title_col) = if locked {
                                (
                                    format!("SCR DRIVER · DRIVING ({pk})"),
                                    egui::Color32::from_rgb(52, 211, 153),
                                )
                            } else {
                                (
                                    "SCR DRIVER · PAUSED (DRAG)".to_string(),
                                    egui::Color32::from_rgb(226, 232, 240),
                                )
                            };
                            ui.label(
                                egui::RichText::new(title_txt)
                                    .size(11.0)
                                    .strong()
                                    .color(title_col),
                            );

                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if ui.small_button("Setup").clicked() {
                                    self.enter_setup_mode(ctx);
                                }
                                if ui.checkbox(&mut self.always_on_top, "Pin").changed() {
                                    let level = if self.always_on_top {
                                        egui::WindowLevel::AlwaysOnTop
                                    } else {
                                        egui::WindowLevel::Normal
                                    };
                                    ctx.send_viewport_cmd(egui::ViewportCommand::WindowLevel(level));
                                    self.persist_geometry();
                                    if is_active {
                                        focus_roblox_window();
                                    }
                                }
                                if ui.small_button("+").clicked() {
                                    self.win_w = (self.win_w + 60.0).min(920.0);
                                    self.persist_geometry();
                                }
                                if ui.small_button("-").clicked() {
                                    self.win_w = (self.win_w - 60.0).max(380.0);
                                    self.persist_geometry();
                                }
                            });
                        });
                    })
                    .response;

                if !locked && hdr_resp.interact(egui::Sense::drag()).dragged() {
                    ctx.send_viewport_cmd(egui::ViewportCommand::StartDrag);
                }

                // ── Telemetry Body ────────────────────────────────────────────
                egui::Frame::NONE
                    .inner_margin(egui::Margin::symmetric(12, 10))
                    .show(ui, |ui| {
                        let label_col = egui::Color32::from_rgb(148, 163, 184);
                        let val_col = egui::Color32::from_rgb(248, 250, 252);

                        ui.horizontal(|ui| {
                            ui.allocate_ui_with_layout(
                                egui::vec2(84.0, 20.0),
                                egui::Layout::left_to_right(egui::Align::Center),
                                |ui| {
                                    ui.label(
                                        egui::RichText::new("Speed").color(label_col).size(12.5),
                                    );
                                },
                            );
                            let disp_spd = s.speed_mph.or(s.blue_needle_mph);
                            let spd_txt = disp_spd
                                .map(|v| format!("{v:.0} mph"))
                                .unwrap_or_else(|| "-- mph".to_string());
                            ui.label(
                                egui::RichText::new(spd_txt)
                                    .color(val_col)
                                    .size(15.0)
                                    .strong(),
                            );

                            let (tgt_txt, tgt_col) = if s.manual_override_mph.is_some() {
                                (
                                    format!("({:.0} OVR)", s.target_speed_mph),
                                    egui::Color32::from_rgb(245, 158, 11),
                                )
                            } else if s
                                .detected_max_speed_mph
                                .map_or(false, |mx| s.active_limit_mph > mx)
                            {
                                (
                                    format!("({:.0} max)", s.target_speed_mph),
                                    egui::Color32::from_rgb(52, 211, 153),
                                )
                            } else {
                                (
                                    format!("({:.0})", s.target_speed_mph),
                                    egui::Color32::from_rgb(56, 189, 248),
                                )
                            };
                            ui.label(
                                egui::RichText::new(tgt_txt)
                                    .color(tgt_col)
                                    .size(13.5)
                                    .strong(),
                            );

                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                let arrow = if self.override_open { "▴" } else { "▾" };
                                let ovr_lbl = match s.manual_override_mph {
                                    Some(v) => format!("{v:.0} {arrow}"),
                                    None => format!("Override {arrow}"),
                                };
                                if ui.button(ovr_lbl).clicked() {
                                    self.override_open = !self.override_open;
                                    if is_active {
                                        focus_roblox_window();
                                    }
                                }
                            });
                        });

                        if self.override_open {
                            egui::Frame::NONE
                                .fill(egui::Color32::from_rgb(30, 41, 59))
                                .inner_margin(egui::Margin::same(6))
                                .corner_radius(4.0)
                                .show(ui, |ui| {
                                    egui::Grid::new("ovr_grid")
                                        .num_columns(5)
                                        .spacing([4.0, 4.0])
                                        .show(ui, |ui| {
                                            for (i, &preset) in
                                                SPEED_OVERRIDE_PRESETS.iter().enumerate()
                                            {
                                                let selected = s.manual_override_mph.map_or(
                                                    false,
                                                    |v| (v.round() as u32) == preset,
                                                );
                                                let btn = egui::Button::new(
                                                    egui::RichText::new(preset.to_string()).strong(),
                                                )
                                                .fill(if selected {
                                                    egui::Color32::from_rgb(37, 99, 235)
                                                } else {
                                                    egui::Color32::from_rgb(15, 23, 42)
                                                });
                                                if ui.add_sized([54.0, 24.0], btn).clicked() {
                                                    self.handle.set_speed_override(preset);
                                                    self.override_open = false;
                                                    if is_active {
                                                        focus_roblox_window();
                                                    }
                                                }
                                                if i % 5 == 4 {
                                                    ui.end_row();
                                                }
                                            }
                                        });
                                    if ui.button("Clear Override (Follow Speed Limit)").clicked() {
                                        self.handle.clear_speed_override();
                                        self.override_open = false;
                                        if is_active {
                                            focus_roblox_window();
                                        }
                                    }
                                });
                        }

                        ui.separator();

                        ui.horizontal(|ui| {
                            ui.allocate_ui_with_layout(
                                egui::vec2(84.0, 20.0),
                                egui::Layout::left_to_right(egui::Align::Center),
                                |ui| {
                                    ui.label(
                                        egui::RichText::new("Speed Limit")
                                            .color(label_col)
                                            .size(12.5),
                                    );
                                },
                            );
                            ui.label(
                                egui::RichText::new(format!("{:.0} mph", s.active_limit_mph))
                                    .color(val_col)
                                    .size(14.0)
                                    .strong(),
                            );
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if ui.button("Force Update").clicked() {
                                    self.handle.force_update_limit();
                                    if is_active {
                                        focus_roblox_window();
                                    }
                                }
                            });
                        });

                        ui.horizontal(|ui| {
                            ui.allocate_ui_with_layout(
                                egui::vec2(84.0, 20.0),
                                egui::Layout::left_to_right(egui::Align::Center),
                                |ui| {
                                    ui.label(
                                        egui::RichText::new("Signal").color(label_col).size(12.5),
                                    );
                                },
                            );
                            let (sig_txt, sig_col) = match s.signal {
                                SignalAspect::Green => {
                                    ("Green", egui::Color32::from_rgb(34, 197, 94))
                                }
                                SignalAspect::ShuntClear => {
                                    ("White (Go)", egui::Color32::from_rgb(248, 250, 252))
                                }
                                SignalAspect::DoubleYellow => {
                                    ("Double Yellow", egui::Color32::from_rgb(245, 158, 11))
                                }
                                SignalAspect::SingleYellow => {
                                    ("Single Yellow", egui::Color32::from_rgb(245, 158, 11))
                                }
                                SignalAspect::Red => {
                                    ("Red", egui::Color32::from_rgb(239, 68, 68))
                                }
                                SignalAspect::Unknown => {
                                    ("Unknown", egui::Color32::from_rgb(100, 116, 139))
                                }
                            };
                            ui.label(egui::RichText::new("●").color(sig_col).size(14.0));
                            ui.label(
                                egui::RichText::new(sig_txt)
                                    .color(sig_col)
                                    .size(13.5)
                                    .strong(),
                            );
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if let Some(sd) = s.signal_distance_miles {
                                    ui.label(
                                        egui::RichText::new(format!("{sd:.2} mi"))
                                            .color(egui::Color32::from_rgb(100, 116, 139))
                                            .monospace()
                                            .size(11.5),
                                    );
                                }
                            });
                        });

                        ui.horizontal(|ui| {
                            ui.allocate_ui_with_layout(
                                egui::vec2(84.0, 20.0),
                                egui::Layout::left_to_right(egui::Align::Center),
                                |ui| {
                                    ui.label(
                                        egui::RichText::new("Next Stop")
                                            .color(label_col)
                                            .size(12.5),
                                    );
                                },
                            );
                            let stn_txt = if s.station_name.is_empty() {
                                "--"
                            } else {
                                &s.station_name
                            };
                            ui.label(
                                egui::RichText::new(stn_txt)
                                    .color(egui::Color32::from_rgb(250, 204, 21))
                                    .size(13.5)
                                    .strong(),
                            );
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if !s.platform_name.is_empty() {
                                    egui::Frame::NONE
                                        .fill(egui::Color32::from_rgb(30, 41, 59))
                                        .inner_margin(egui::Margin::symmetric(6, 2))
                                        .corner_radius(3.0)
                                        .show(ui, |ui| {
                                            ui.label(
                                                egui::RichText::new(&s.platform_name)
                                                    .color(egui::Color32::from_rgb(226, 232, 240))
                                                    .size(11.5)
                                                    .strong(),
                                            );
                                        });
                                }
                            });
                        });

                        ui.horizontal(|ui| {
                            ui.allocate_ui_with_layout(
                                egui::vec2(84.0, 20.0),
                                egui::Layout::left_to_right(egui::Align::Center),
                                |ui| {
                                    ui.label(
                                        egui::RichText::new("Station Dist")
                                            .color(label_col)
                                            .size(12.5),
                                    );
                                },
                            );
                            let dst_txt = s
                                .station_distance_miles
                                .map(|d| format!("{d:.2} mi"))
                                .unwrap_or_else(|| "-- mi".to_string());
                            ui.label(
                                egui::RichText::new(dst_txt)
                                    .color(val_col)
                                    .size(13.5)
                                    .strong(),
                            );
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                let arrow = if self.advanced_open { "▴" } else { "▾" };
                                let adv_lbl = if s.skip_station_active {
                                    format!("Skip ON {arrow}")
                                } else if s.wait_at_station_sec > 0 {
                                    let r = if s.wait_remaining_sec > 0.5 {
                                        s.wait_remaining_sec.ceil() as u32
                                    } else {
                                        s.wait_at_station_sec
                                    };
                                    format!("Wait {r}s {arrow}")
                                } else {
                                    format!("Advanced {arrow}")
                                };
                                if ui.button(adv_lbl).clicked() {
                                    self.advanced_open = !self.advanced_open;
                                    if !self.advanced_open {
                                        self.wait_menu_open = false;
                                    }
                                    if is_active {
                                        focus_roblox_window();
                                    }
                                }
                            });
                        });

                        if self.advanced_open {
                            egui::Frame::NONE
                                .fill(egui::Color32::from_rgb(30, 41, 59))
                                .inner_margin(egui::Margin::same(6))
                                .corner_radius(4.0)
                                .show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        let skip_lbl = if s.next_is_terminating {
                                            "Skip Station (Terminus)"
                                        } else if s.skip_station_active {
                                            "Skip Station: ON"
                                        } else {
                                            "Skip Station"
                                        };
                                        if ui
                                            .add_enabled(
                                                !s.next_is_terminating,
                                                egui::Button::new(skip_lbl),
                                            )
                                            .clicked()
                                        {
                                            self.handle.toggle_skip_station();
                                            self.advanced_open = false;
                                            if is_active {
                                                focus_roblox_window();
                                            }
                                        }
                                        let w_arrow = if self.wait_menu_open { "▾" } else { "▸" };
                                        if ui
                                            .button(format!("Wait at Station {w_arrow}"))
                                            .clicked()
                                        {
                                            self.wait_menu_open = !self.wait_menu_open;
                                        }
                                    });
                                    if self.wait_menu_open {
                                        ui.add_space(4.0);
                                        ui.label(
                                            egui::RichText::new("AFK with OPEN doors at station:")
                                                .color(label_col)
                                                .size(11.5),
                                        );
                                        ui.horizontal(|ui| {
                                            for &sec in &WAIT_AT_STATION_PRESETS {
                                                if ui.button(format!("{sec}s")).clicked() {
                                                    self.handle.set_wait_at_station(sec);
                                                    self.wait_menu_open = false;
                                                    self.advanced_open = false;
                                                    if is_active {
                                                        focus_roblox_window();
                                                    }
                                                }
                                            }
                                            if ui.button("Clear").clicked() {
                                                self.handle.set_wait_at_station(0);
                                                self.wait_menu_open = false;
                                                self.advanced_open = false;
                                                if is_active {
                                                    focus_roblox_window();
                                                }
                                            }
                                        });
                                    }
                                });
                        }

                        ui.add_space(6.0);
                        if ui
                            .add_sized(
                                [ui.available_width(), 26.0],
                                egui::Button::new("Force Update & Reset All"),
                            )
                            .clicked()
                        {
                            self.handle.force_reset_all();
                            if is_active {
                                focus_roblox_window();
                            }
                        }

                        ui.add_space(6.0);

                        let reason_col = match s.state {
                            DriveState::Paused => egui::Color32::from_rgb(148, 163, 184),
                            DriveState::FocusWait => egui::Color32::from_rgb(245, 158, 11),
                            DriveState::StartingTrain => egui::Color32::from_rgb(232, 121, 249),
                            DriveState::Cruising => egui::Color32::from_rgb(226, 232, 240),
                            DriveState::ApproachingStation => egui::Color32::from_rgb(56, 189, 248),
                            DriveState::Terminating => egui::Color32::from_rgb(192, 132, 252),
                            DriveState::NextLegWait => egui::Color32::from_rgb(96, 165, 250),
                            DriveState::SignalHold => egui::Color32::from_rgb(252, 165, 165),
                            DriveState::StationDwell => egui::Color32::from_rgb(252, 211, 77),
                            DriveState::Departing => egui::Color32::from_rgb(134, 239, 172),
                        };
                        egui::Frame::NONE
                            .fill(egui::Color32::from_rgb(30, 41, 59))
                            .inner_margin(egui::Margin::symmetric(8, 6))
                            .corner_radius(4.0)
                            .show(ui, |ui| {
                                ui.set_width(ui.available_width());
                                ui.label(
                                    egui::RichText::new(&s.reason).color(reason_col).size(12.5),
                                );
                            });

                        ui.add_space(6.0);

                        let target_prog = (s.track_progress as f32).clamp(0.0, 1.0);
                        if self.last_track_mode != Some(s.track_view_mode)
                            || (target_prog - self.smooth_track_prog).abs() > 0.35
                        {
                            self.smooth_track_prog = target_prog;
                            self.last_track_mode = Some(s.track_view_mode);
                        } else {
                            let alpha = (dt * 16.0).min(1.0);
                            self.smooth_track_prog +=
                                (target_prog - self.smooth_track_prog) * alpha;
                        }
                        let prog = self.smooth_track_prog.clamp(0.0, 1.0);
                        let show_red =
                            s.track_red_dot || s.track_view_mode == TrackViewMode::RedRailway;

                        let (rect, _) = ui.allocate_exact_size(
                            egui::vec2(ui.available_width(), 44.0),
                            egui::Sense::hover(),
                        );
                        let p = ui.painter();
                        p.rect_filled(rect, 3.0, egui::Color32::from_rgb(11, 18, 32));
                        p.rect_stroke(
                            rect,
                            3.0,
                            egui::Stroke::new(1.0, egui::Color32::from_rgb(30, 41, 59)),
                            egui::StrokeKind::Inside,
                        );

                        let cy = rect.center().y;
                        if s.track_view_mode == TrackViewMode::Line {
                            let x0 = rect.left() + 22.0;
                            let x1 = (rect.right() - 22.0).max(x0 + 40.0);
                            let dot_r = 5.0;
                            p.line_segment(
                                [egui::pos2(x0 + dot_r, cy), egui::pos2(x1 - dot_r, cy)],
                                egui::Stroke::new(2.0, egui::Color32::from_rgb(71, 85, 105)),
                            );
                            let train_cx = x0 + prog * (x1 - x0);
                            if train_cx > x0 + dot_r {
                                p.line_segment(
                                    [
                                        egui::pos2(x0 + dot_r, cy),
                                        egui::pos2(train_cx.min(x1 - dot_r), cy),
                                    ],
                                    egui::Stroke::new(
                                        2.0,
                                        egui::Color32::from_rgb(148, 163, 184),
                                    ),
                                );
                            }
                            p.circle_filled(
                                egui::pos2(x0, cy),
                                dot_r,
                                egui::Color32::from_rgb(203, 213, 225),
                            );
                            p.circle_stroke(
                                egui::pos2(x1, cy),
                                dot_r,
                                egui::Stroke::new(2.0, egui::Color32::from_rgb(226, 232, 240)),
                            );
                            let train_rect = egui::Rect::from_center_size(
                                egui::pos2(train_cx, cy),
                                egui::vec2(18.0, 8.0),
                            );
                            p.rect_filled(train_rect, 1.5, egui::Color32::from_rgb(250, 204, 21));
                        } else {
                            let rail_x0 = rect.left() + 14.0;
                            let rail_x1 = (rect.right() - if show_red { 36.0 } else { 14.0 })
                                .max(rail_x0 + 80.0);
                            let y_top = cy - 7.0;
                            let y_bot = cy + 7.0;
                            let mut sx = rail_x0 + 5.0;
                            while sx <= rail_x1 - 4.0 {
                                p.line_segment(
                                    [egui::pos2(sx, y_top), egui::pos2(sx, y_bot)],
                                    egui::Stroke::new(1.0, egui::Color32::from_rgb(71, 85, 105)),
                                );
                                sx += 12.0;
                            }
                            p.line_segment(
                                [egui::pos2(rail_x0, y_top), egui::pos2(rail_x1, y_top)],
                                egui::Stroke::new(2.0, egui::Color32::from_rgb(148, 163, 184)),
                            );
                            p.line_segment(
                                [egui::pos2(rail_x0, y_bot), egui::pos2(rail_x1, y_bot)],
                                egui::Stroke::new(2.0, egui::Color32::from_rgb(148, 163, 184)),
                            );
                            let stop_x = rail_x1 - 12.0;
                            p.line_segment(
                                [egui::pos2(stop_x, y_top - 6.0), egui::pos2(stop_x, y_bot + 6.0)],
                                egui::Stroke::new(3.0, egui::Color32::from_rgb(250, 204, 21)),
                            );
                            let train_w = 28.0;
                            let min_front = rail_x0 + train_w;
                            let max_front = (stop_x - 2.0).max(min_front);
                            let front_x = min_front + prog * (max_front - min_front);
                            let train_rect = egui::Rect::from_min_max(
                                egui::pos2(front_x - train_w, cy - 5.0),
                                egui::pos2(front_x, cy + 5.0),
                            );
                            p.rect_filled(train_rect, 1.5, egui::Color32::from_rgb(56, 189, 248));
                            if show_red {
                                p.circle_filled(
                                    egui::pos2(rail_x1 + 16.0, cy),
                                    6.0,
                                    egui::Color32::from_rgb(239, 68, 68),
                                );
                            }
                        }
                    });

                // ── Bottom Action Bar ─────────────────────────────────────────
                egui::Frame::NONE
                    .fill(egui::Color32::from_rgb(30, 41, 59))
                    .inner_margin(egui::Margin::symmetric(12, 8))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            let (btn_txt, btn_col) = if is_active {
                                (format!("Pause ({pk})"), egui::Color32::from_rgb(71, 85, 105))
                            } else {
                                (format!("Start ({pk})"), egui::Color32::from_rgb(37, 99, 235))
                            };
                            if ui
                                .add(
                                    egui::Button::new(
                                        egui::RichText::new(btn_txt)
                                            .color(egui::Color32::WHITE)
                                            .strong(),
                                    )
                                    .fill(btn_col),
                                )
                                .clicked()
                            {
                                self.handle.toggle_active();
                                if self.handle.active.load(Ordering::Relaxed) {
                                    focus_roblox_window();
                                }
                            }

                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if ui
                                    .add(
                                        egui::Button::new(
                                            egui::RichText::new(format!("Force Stop ({ek})"))
                                                .color(egui::Color32::WHITE)
                                                .strong(),
                                        )
                                        .fill(egui::Color32::from_rgb(185, 28, 28)),
                                    )
                                    .clicked()
                                {
                                    self.handle.force_stop();
                                    ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                                }
                            });
                        });
                    });

                let used_h = ui.min_rect().height().max(320.0);
                ctx.send_viewport_cmd(egui::ViewportCommand::InnerSize(egui::vec2(
                    self.win_w, used_h,
                )));
            });

        ctx.request_repaint_after(self.refresh_interval);
    }
}

impl eframe::App for UnifiedScrApp {
    fn clear_color(&self, _visuals: &egui::Visuals) -> [f32; 4] {
        egui::Color32::from_rgb(15, 23, 42).to_normalized_gamma_f32()
    }

    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        if !self.handle.running.load(Ordering::Relaxed) {
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            return;
        }

        match self.mode {
            AppMode::Overlay => self.render_overlay(ctx),
            AppMode::SetupSettings => self.render_setup_settings(ctx),
            AppMode::SetupVerifyFullScreen => self.render_verify_fullscreen(ctx),
        }
    }
}

fn main() -> eframe::Result<()> {
    println!("\n© Developed and maintained by TheJohn434");
    println!("Unauthorised distribution is NOT allowed.\n");

    let first_run = !AppConfig::config_path().exists();
    let cfg = AppConfig::load_or_default();
    let handle = SCRDriverHandle::new(cfg.clone()).expect("Failed to initialize SCR Driver");
    handle.start_worker_threads();

    let viewport = if first_run {
        egui::ViewportBuilder::default()
            .with_title("SCR Driver — First-Time HUD Setup")
            .with_decorations(true)
            .with_inner_size([820.0, 600.0])
    } else {
        let level = if cfg.runtime.window_always_on_top {
            egui::WindowLevel::AlwaysOnTop
        } else {
            egui::WindowLevel::Normal
        };
        egui::ViewportBuilder::default()
            .with_title(STATUS_WINDOW_TITLE)
            .with_decorations(false)
            .with_always_on_top()
            .with_window_level(level)
            .with_position([cfg.runtime.window_x, cfg.runtime.window_y])
            .with_inner_size([cfg.runtime.window_width, 360.0])
    };

    let options = eframe::NativeOptions {
        viewport,
        ..Default::default()
    };

    eframe::run_native(
        STATUS_WINDOW_TITLE,
        options,
        Box::new(move |_cc| Ok(Box::new(UnifiedScrApp::new(handle, &cfg, first_run)))),
    )
}
