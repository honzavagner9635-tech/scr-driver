use eframe::egui;
use scr_driver_rs::controller::SCRDriverHandle;
use scr_driver_rs::models::{
    AppConfig, DriveState, SignalAspect, TrackViewMode, SPEED_OVERRIDE_PRESETS,
    STATUS_WINDOW_TITLE, WAIT_AT_STATION_PRESETS,
};
use scr_driver_rs::platform::focus_roblox_window;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};

struct StatusOverlayApp {
    handle: Arc<SCRDriverHandle>,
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
}

impl StatusOverlayApp {
    fn new(handle: Arc<SCRDriverHandle>, cfg: &AppConfig) -> Self {
        let hz = cfg.runtime.overlay_refresh_hz.clamp(10, 240) as f64;
        Self {
            handle,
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
        }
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
}

impl eframe::App for StatusOverlayApp {
    fn clear_color(&self, _visuals: &egui::Visuals) -> [f32; 4] {
        egui::Color32::from_rgb(15, 23, 42).to_normalized_gamma_f32()
    }

    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        if !self.handle.running.load(Ordering::Relaxed) {
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            return;
        }

        let now = Instant::now();
        let dt = now.duration_since(self.last_frame).as_secs_f32().clamp(0.001, 0.10);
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
                // ── Top Drag / Lock Header ────────────────────────────────────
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
                                    format!("SCR DRIVER  ·  DRIVING ({pk} to Pause)"),
                                    egui::Color32::from_rgb(52, 211, 153),
                                )
                            } else {
                                (
                                    "SCR DRIVER  ·  PAUSED (DRAG TO MOVE)".to_string(),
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

                        // Row 1: Current Speed + Target + Override
                        ui.horizontal(|ui| {
                            ui.allocate_ui_with_layout(
                                egui::vec2(84.0, 20.0),
                                egui::Layout::left_to_right(egui::Align::Center),
                                |ui| {
                                    ui.label(egui::RichText::new("Speed").color(label_col).size(12.5));
                                },
                            );
                            let disp_spd = s.speed_mph.or(s.blue_needle_mph);
                            let spd_txt = disp_spd
                                .map(|v| format!("{v:.0} mph"))
                                .unwrap_or_else(|| "-- mph".to_string());
                            ui.label(egui::RichText::new(spd_txt).color(val_col).size(15.0).strong());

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
                            ui.label(egui::RichText::new(tgt_txt).color(tgt_col).size(13.5).strong());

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
                                    egui::Grid::new("ovr_grid").num_columns(5).spacing([4.0, 4.0]).show(ui, |ui| {
                                        for (i, &preset) in SPEED_OVERRIDE_PRESETS.iter().enumerate() {
                                            let selected = s
                                                .manual_override_mph
                                                .map_or(false, |v| (v.round() as u32) == preset);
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

                        // Row 2: Speed Limit
                        ui.horizontal(|ui| {
                            ui.allocate_ui_with_layout(
                                egui::vec2(84.0, 20.0),
                                egui::Layout::left_to_right(egui::Align::Center),
                                |ui| {
                                    ui.label(egui::RichText::new("Speed Limit").color(label_col).size(12.5));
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

                        // Row 3: Signal
                        ui.horizontal(|ui| {
                            ui.allocate_ui_with_layout(
                                egui::vec2(84.0, 20.0),
                                egui::Layout::left_to_right(egui::Align::Center),
                                |ui| {
                                    ui.label(egui::RichText::new("Signal").color(label_col).size(12.5));
                                },
                            );
                            let (sig_txt, sig_col) = match s.signal {
                                SignalAspect::Green => ("Green", egui::Color32::from_rgb(34, 197, 94)),
                                SignalAspect::ShuntClear => ("White (Go)", egui::Color32::from_rgb(248, 250, 252)),
                                SignalAspect::DoubleYellow => ("Double Yellow", egui::Color32::from_rgb(245, 158, 11)),
                                SignalAspect::SingleYellow => ("Single Yellow", egui::Color32::from_rgb(245, 158, 11)),
                                SignalAspect::Red => ("Red", egui::Color32::from_rgb(239, 68, 68)),
                                SignalAspect::Unknown => ("Unknown", egui::Color32::from_rgb(100, 116, 139)),
                            };
                            ui.label(egui::RichText::new("●").color(sig_col).size(14.0));
                            ui.label(egui::RichText::new(sig_txt).color(sig_col).size(13.5).strong());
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

                        // Row 4: Next Stop & Platform
                        ui.horizontal(|ui| {
                            ui.allocate_ui_with_layout(
                                egui::vec2(84.0, 20.0),
                                egui::Layout::left_to_right(egui::Align::Center),
                                |ui| {
                                    ui.label(egui::RichText::new("Next Stop").color(label_col).size(12.5));
                                },
                            );
                            let stn_txt = if s.station_name.is_empty() { "--" } else { &s.station_name };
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

                        // Row 5: Station Distance + Advanced
                        ui.horizontal(|ui| {
                            ui.allocate_ui_with_layout(
                                egui::vec2(84.0, 20.0),
                                egui::Layout::left_to_right(egui::Align::Center),
                                |ui| {
                                    ui.label(egui::RichText::new("Station Dist").color(label_col).size(12.5));
                                },
                            );
                            let dst_txt = s
                                .station_distance_miles
                                .map(|d| format!("{d:.2} mi"))
                                .unwrap_or_else(|| "-- mi".to_string());
                            ui.label(egui::RichText::new(dst_txt).color(val_col).size(13.5).strong());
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
                                            .add_enabled(!s.next_is_terminating, egui::Button::new(skip_lbl))
                                            .clicked()
                                        {
                                            self.handle.toggle_skip_station();
                                            self.advanced_open = false;
                                            if is_active {
                                                focus_roblox_window();
                                            }
                                        }
                                        let w_arrow = if self.wait_menu_open { "▾" } else { "▸" };
                                        if ui.button(format!("Wait at Station {w_arrow}")).clicked() {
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
                            .add_sized([ui.available_width(), 26.0], egui::Button::new("Force Update & Reset All"))
                            .clicked()
                        {
                            self.handle.force_reset_all();
                            if is_active {
                                focus_roblox_window();
                            }
                        }

                        ui.add_space(6.0);

                        // Row 7: Clean single-line action status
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
                                ui.label(egui::RichText::new(&s.reason).color(reason_col).size(12.5));
                            });

                        ui.add_space(6.0);

                        // Row 8: Live Route Line / Top-Down Railway Canvas
                        let target_prog = (s.track_progress as f32).clamp(0.0, 1.0);
                        if self.last_track_mode != Some(s.track_view_mode)
                            || (target_prog - self.smooth_track_prog).abs() > 0.35
                        {
                            self.smooth_track_prog = target_prog;
                            self.last_track_mode = Some(s.track_view_mode);
                        } else {
                            let alpha = (dt * 16.0).min(1.0);
                            self.smooth_track_prog += (target_prog - self.smooth_track_prog) * alpha;
                        }
                        let prog = self.smooth_track_prog.clamp(0.0, 1.0);
                        let show_red = s.track_red_dot || s.track_view_mode == TrackViewMode::RedRailway;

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
                                    egui::Stroke::new(2.0, egui::Color32::from_rgb(148, 163, 184)),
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
                ctx.send_viewport_cmd(egui::ViewportCommand::InnerSize(egui::vec2(self.win_w, used_h)));
            });

        ctx.request_repaint_after(self.refresh_interval);
    }
}

fn main() -> eframe::Result<()> {
    println!("\n© Developed and maintained by TheJohn434");
    println!("Unauthorised distribution is NOT allowed.\n");

    let cfg = AppConfig::load_or_default();
    let handle = SCRDriverHandle::new(cfg.clone()).expect("Failed to initialize SCR Driver");
    handle.start_worker_threads();

    let level = if cfg.runtime.window_always_on_top {
        egui::WindowLevel::AlwaysOnTop
    } else {
        egui::WindowLevel::Normal
    };

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title(STATUS_WINDOW_TITLE)
            .with_decorations(false)
            .with_always_on_top()
            .with_window_level(level)
            .with_position([cfg.runtime.window_x, cfg.runtime.window_y])
            .with_inner_size([cfg.runtime.window_width, 360.0]),
        ..Default::default()
    };

    eframe::run_native(
        STATUS_WINDOW_TITLE,
        options,
        Box::new(move |_cc| Ok(Box::new(StatusOverlayApp::new(handle, &cfg)))),
    )
}