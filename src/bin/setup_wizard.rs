use eframe::egui;
use image::RgbaImage;
use imageproc::contours::{find_contours, BorderType};
use scr_driver_rs::models::{AppConfig, NormalizedBox};
use scr_driver_rs::platform::get_roblox_client_rect_on_monitor;
use scr_driver_rs::vision::{
    capture_monitor_image, classify_signal_from_crop, detect_aws_from_crop,
    inspect_concentric_wheel_from_full, rgb_to_cv_hsv, scan_doors_icon_from_crop,
};
use std::collections::HashMap;
use std::thread;
use std::time::Duration;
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

    // Anchor 1: Red-Ring Speed Limit Circle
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

struct WizardApp {
    cfg: AppConfig,
    tab: usize,
    monitor_list: Vec<String>,
    status_msg: String,

    // Interactive full-screen verification editor state
    verifying: bool,
    captured_img: Option<RgbaImage>,
    captured_tex: Option<egui::TextureHandle>,
    captured_mon: (i32, i32),
    verify_summary: String,
    active_roi_key: String,
    drag_start: Option<egui::Pos2>,
    live_test_out: String,
}

impl WizardApp {
    fn new() -> Self {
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
            cfg: AppConfig::load_or_default(),
            tab: 0,
            monitor_list,
            status_msg: "Ready. Spawn a train in SCR so the HUD is visible, then click Auto-Calibrate.".to_string(),
            verifying: false,
            captured_img: None,
            captured_tex: None,
            captured_mon: (0, 0),
            verify_summary: String::new(),
            active_roi_key: "aws".to_string(),
            drag_start: None,
            live_test_out: String::new(),
        }
    }

    fn start_capture(&mut self, ctx: &egui::Context, auto_detect: bool) {
        ctx.send_viewport_cmd(egui::ViewportCommand::Minimized(true));
        thread::sleep(Duration::from_millis(2500));
        ctx.send_viewport_cmd(egui::ViewportCommand::Minimized(false));

        let Some((img, ml, mt)) = capture_monitor_image(self.cfg.display.monitor_index) else {
            self.status_msg = "Screen capture failed. Check Screen Recording permissions.".to_string();
            return;
        };

        if auto_detect {
            let (rois, summary) = auto_calibrate_scr_hud(&img, ml, mt);
            self.cfg.rois_normalized = rois;
            self.verify_summary = summary;
        } else {
            self.verify_summary =
                "Loaded saved calibration — select any box and drag on screen to adjust.".to_string();
        }

        self.cfg.display.reference_width = img.width();
        self.cfg.display.reference_height = img.height();

        let color_img = egui::ColorImage::from_rgba_unmultiplied(
            [img.width() as usize, img.height() as usize],
            img.as_raw(),
        );
        self.captured_tex = Some(ctx.load_texture("scr_hud", color_img, egui::TextureOptions::LINEAR));
        self.captured_img = Some(img);
        self.captured_mon = (ml, mt);
        self.verifying = true;
        self.run_live_preview();
        ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(true));
    }

    fn run_live_preview(&mut self) {
        let Some(ref img) = self.captured_img else {
            return;
        };
        let Some(&box_n) = self.cfg.rois_normalized.get(&self.active_roi_key) else {
            return;
        };
        self.live_test_out = match self.active_roi_key.as_str() {
            "speedDial" => {
                let aws_b = *self.cfg.rois_normalized.get("aws").unwrap_or(&box_n);
                let (g, r, b) = inspect_concentric_wheel_from_full(
                    img,
                    box_n,
                    aws_b,
                    self.cfg.dial_control.zero_angle_deg,
                    self.cfg.dial_control.deg_per_mph,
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
}

impl eframe::App for WizardApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        if self.verifying {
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

                    // Draw all 10 ROI boxes
                    for &(key, _title, _desc, color) in ROI_STEPS {
                        if let Some(b) = self.cfg.rois_normalized.get(key) {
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

                    // Handle drag-to-redraw active box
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
                            self.cfg.rois_normalized.insert(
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

                    // Floating top control bar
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
                            egui::Grid::new("roi_selector").num_columns(5).spacing([6.0, 4.0]).show(ui, |ui| {
                                for (i, &(key, title, _desc, color)) in ROI_STEPS.iter().enumerate() {
                                    let selected = key == self.active_roi_key;
                                    let btn = egui::Button::new(
                                        egui::RichText::new(title).color(egui::Color32::WHITE).strong(),
                                    )
                                    .fill(if selected {
                                        color
                                    } else {
                                        egui::Color32::from_rgb(30, 41, 59)
                                    });
                                    if ui.button(title).clicked() || ui.add(btn).clicked() {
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
                                        self.cfg.rois_normalized = rois;
                                        self.verify_summary = sum;
                                        self.run_live_preview();
                                    }
                                }
                                if ui
                                    .add(
                                        egui::Button::new(
                                            egui::RichText::new("Confirm & Save Calibration")
                                                .color(egui::Color32::WHITE)
                                                .strong(),
                                        )
                                        .fill(egui::Color32::from_rgb(22, 163, 74)),
                                    )
                                    .clicked()
                                {
                                    let _ = self.cfg.save();
                                    self.verifying = false;
                                    self.status_msg =
                                        format!("Saved calibration to {:?}", AppConfig::config_path());
                                    ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(false));
                                }
                                if ui.button("Cancel").clicked() {
                                    self.verifying = false;
                                    ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(false));
                                }
                            });
                        });
                });
            return;
        }

        egui::CentralPanel::default().show(ctx, |ui| {
            ui.heading("SCR Driver — Cross-Platform Setup Wizard");
            ui.label("1-Click Auto HUD Calibration · Mac & Windows Universal · 120 Hz Overlay");
            ui.separator();

            ui.horizontal(|ui| {
                ui.selectable_value(&mut self.tab, 0, "1. Auto HUD Calibration");
                ui.selectable_value(&mut self.tab, 1, "2. Driving & Signal Rules");
                ui.selectable_value(&mut self.tab, 2, "3. Keybindings");
            });
            ui.separator();

            match self.tab {
                0 => {
                    ui.horizontal(|ui| {
                        ui.label("Roblox Monitor Index:");
                        ui.add(
                            egui::DragValue::new(&mut self.cfg.display.monitor_index)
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
                        if let Some(b) = self.cfg.rois_normalized.get(key) {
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
                            &mut self.cfg.dial_control.use_green_red_dot_dial,
                            "Exact Concentric Speed Wheel (150.0° start, 1.20°/MPH)",
                        );
                        ui.checkbox(
                            &mut self.cfg.startup.auto_detect_purple_icons,
                            "Auto Magenta Startup Icons (E > P > B)",
                        );
                        ui.checkbox(
                            &mut self.cfg.safety.use_door_icon_glow,
                            "Auto Door Icon Glow (Magenta Open / Blue Close)",
                        );
                        ui.checkbox(&mut self.cfg.safety.auto_aws_ack, "60 Hz Fast AWS Reflex (Q)");
                        ui.checkbox(
                            &mut self.cfg.runtime.lock_window_while_driving,
                            "Lock Status Bar in place while driving",
                        );
                        ui.checkbox(
                            &mut self.cfg.terminating.enabled,
                            "Auto Terminating Platform Replay (48 SCR groups + Buffer Retry)",
                        );
                        ui.checkbox(
                            &mut self.cfg.terminating.auto_click_next_leg,
                            "Auto-Slide & Click 'Next Leg' on Schedule Summary",
                        );
                        ui.separator();
                        egui::Grid::new("rules_grid").num_columns(2).spacing([12.0, 6.0]).show(ui, |ui| {
                            ui.label("Overlay Refresh Rate (Hz):");
                            ui.add(egui::DragValue::new(&mut self.cfg.runtime.overlay_refresh_hz).range(10..=240));
                            ui.end_row();

                            ui.label("Signal Stop Buffer (mi):");
                            ui.add(egui::DragValue::new(&mut self.cfg.safety.signal_stop_buffer_miles).speed(0.005));
                            ui.end_row();

                            ui.label("Single Yellow Target (MPH):");
                            ui.add(egui::DragValue::new(&mut self.cfg.speed_rules.single_yellow_target_mph));
                            ui.end_row();

                            ui.label("Double Yellow Target (MPH):");
                            ui.add(egui::DragValue::new(&mut self.cfg.speed_rules.double_yellow_target_mph));
                            ui.end_row();

                            ui.label("Next Leg Hover Wait (sec):");
                            ui.add(egui::DragValue::new(&mut self.cfg.terminating.next_leg_wait_sec).speed(0.5));
                            ui.end_row();
                        });
                    });
                }
                _ => {
                    egui::Grid::new("keys_grid").num_columns(2).spacing([12.0, 6.0]).show(ui, |ui| {
                        ui.label("Throttle Up (Green Cap +):");
                        ui.text_edit_singleline(&mut self.cfg.keybinds.throttle_up);
                        ui.end_row();

                        ui.label("Throttle Down / Brake:");
                        ui.text_edit_singleline(&mut self.cfg.keybinds.throttle_down);
                        ui.end_row();

                        ui.label("AWS Acknowledge:");
                        ui.text_edit_singleline(&mut self.cfg.keybinds.aws_acknowledge);
                        ui.end_row();

                        ui.label("Open / Close Doors:");
                        ui.text_edit_singleline(&mut self.cfg.keybinds.doors);
                        ui.end_row();

                        ui.label("Pause / Resume Hotkey:");
                        ui.text_edit_singleline(&mut self.cfg.keybinds.pause_toggle);
                        ui.end_row();

                        ui.label("Emergency Stop Hotkey:");
                        ui.text_edit_singleline(&mut self.cfg.keybinds.emergency_stop);
                        ui.end_row();
                    });
                }
            }

            ui.separator();
            ui.horizontal(|ui| {
                ui.label(&self.status_msg);
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .add(
                            egui::Button::new(
                                egui::RichText::new("Save config.json")
                                    .color(egui::Color32::WHITE)
                                    .strong(),
                            )
                            .fill(egui::Color32::from_rgb(22, 163, 74)),
                        )
                        .clicked()
                    {
                        match self.cfg.save() {
                            Ok(()) => {
                                self.status_msg =
                                    format!("Saved config.json to {:?}", AppConfig::config_path())
                            }
                            Err(e) => self.status_msg = format!("Save error: {e}"),
                        }
                    }
                });
            });
        });
    }
}

fn main() -> eframe::Result<()> {
    println!("\n© Developed and maintained by TheJohn434");
    println!("Unauthorised distribution is NOT allowed.\n");

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("SCR Driver — Auto-Calibrating Setup Wizard")
            .with_inner_size([840.0, 620.0]),
        ..Default::default()
    };
    eframe::run_native(
        "SCR Driver — Setup Wizard",
        options,
        Box::new(|_cc| Ok(Box::new(WizardApp::new()))),
    )
}
