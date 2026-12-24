//! In-game stereo VR eye-tracking calibration wizard and live calibrated gaze preview dot.
//!
//! Drawn into both eyes on ImGui's background draw list (matching `overlay_fbt_helpers.rs`), using
//! `eye_gaze::project_gaze_to_eye_uv` at `K_DEFAULT_CONVERGENCE_M` (2.0 m vergence) so target dots and
//! the live calibrated gaze dot map identically to the foveated rendering frustum in each eye.

use core::ffi::{c_void, CStr};
use core::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::ffi::CString;
use std::sync::Mutex;

use cvr_camera::eye_gaze_cal::{
    self, AdvanceMode, SolveError, SolveResult, Stage, Wizard, WizardEvent, NUM_TARGETS, TARGET_LABELS,
};
use cvr_camera::fbt_helpers::{whiter, with_alpha};
use cvr_settings::live_controls_ui_state::LiveControlsUiState;
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{GetAsyncKeyState, VK_ESCAPE};

use crate::eye_gaze::{self, XrGazeSnapshot, K_DEFAULT_CONVERGENCE_M};
use crate::imgui::{background_draw_list_handle, DrawList, Font, Io, Vec2};

unsafe extern "C" {
    /// The game's typeface for calibration overlays, or ImGui's default (src/Fbt/Game/Helpers.cpp).
    safe fn cvr_cpp_fbt_font() -> *mut c_void;
}

const fn col32(r: u32, g: u32, b: u32, a: u32) -> u32 {
    (a << 24) | (b << 16) | (g << 8) | r
}

const NEON_CYAN: u32 = col32(90, 225, 255, 240);
const NEON_GREEN: u32 = col32(60, 235, 100, 240);
const NEON_YELLOW: u32 = col32(255, 220, 60, 240);
const NEON_RED: u32 = col32(255, 80, 70, 240);
const PLATE_BG: u32 = col32(10, 12, 16, 205);
const PLATE_ROUNDING: f32 = 8.0;
const TRIGGER_PRESS: f32 = 0.75;

static ACTIVE: AtomicBool = AtomicBool::new(false);
static PREVIEW_DOT: AtomicBool = AtomicBool::new(false);

struct CalRuntime {
    wizard: Wizard,
    last_now_us: u64,
    last_solve: Option<SolveResult>,
    last_error: Option<SolveError>,
}

static RUNTIME: Mutex<CalRuntime> = Mutex::new(CalRuntime {
    wizard: Wizard::new(),
    last_now_us: 0,
    last_solve: None,
    last_error: None,
});

fn lock_rt() -> std::sync::MutexGuard<'static, CalRuntime> {
    RUNTIME.lock().unwrap_or_else(|p| p.into_inner())
}

fn qpc_now_us() -> u64 {
    use windows_sys::Win32::System::Performance::{QueryPerformanceCounter, QueryPerformanceFrequency};
    let (mut t, mut f) = (0i64, 0i64);
    // SAFETY: plain out-parameters.
    unsafe {
        QueryPerformanceFrequency(&mut f);
        QueryPerformanceCounter(&mut t);
    }
    if f <= 0 || t <= 0 {
        return 0;
    }
    let whole = (t / f) as u64;
    let rem = (t % f) as u64;
    whole
        .saturating_mul(1_000_000)
        .saturating_add(rem.saturating_mul(1_000_000) / f as u64)
}

fn persist_vrport_ini() {
    // SAFETY: zeroed snapshot filled by `cvr_make_live_controls_ui_state` before persisting the full INI.
    unsafe {
        let mut st: LiveControlsUiState = core::mem::zeroed();
        crate::live_controls_ui::cvr_make_live_controls_ui_state(&mut st);
        let _ = crate::live_controls_ui::cvr_persist_live_controls_ui_state(&st);
    }
}

const FOVEATED_PAGE: i32 = 6;

/// Starts the 9-point in-VR eye-tracking calibration wizard.
pub fn start() {
    let now = qpc_now_us();
    let mode = AdvanceMode::from_manual(eye_gaze::manual_advance());
    let mut rt = lock_rt();
    rt.wizard.start(now, mode);
    rt.last_now_us = now;
    rt.last_error = None;
    ACTIVE.store(true, Relaxed);
    drop(rt);
    crate::ui_rec::cvr_uirec_request(FOVEATED_PAGE);
    let mode_label = match mode {
        AdvanceMode::Auto => "auto-timer",
        AdvanceMode::ManualTrigger => "manual-trigger",
    };
    cvr_host::log!("[eye-gaze-cal] started 9-point VR eye-tracking calibration ({mode_label})\n");
}

/// Cancels the active calibration wizard.
pub fn cancel() {
    let mut rt = lock_rt();
    let was_active = rt.wizard.is_active();
    rt.wizard.cancel();
    ACTIVE.store(false, Relaxed);
    drop(rt);
    if was_active {
        crate::ui_rec::cvr_uirec_request(FOVEATED_PAGE);
        cvr_host::log!("[eye-gaze-cal] calibration cancelled\n");
    }
}

/// True while the in-VR eye-tracking calibration wizard is running.
pub fn is_active() -> bool {
    ACTIVE.load(Relaxed)
}

/// C-ABI query used by `cvr-rig`'s `vr_menu.rs` to suppress game button/trigger actions during calibration.
#[no_mangle]
pub extern "C" fn cvr_eye_gaze_calibrating() -> bool {
    is_active()
}

/// Returns whether the live calibrated gaze preview dot is enabled.
pub fn preview_dot_enabled() -> bool {
    PREVIEW_DOT.load(Relaxed)
}

/// Toggles the live calibrated gaze preview dot.
pub fn set_preview_dot(enabled: bool) {
    PREVIEW_DOT.store(enabled, Relaxed);
}

/// True when either the calibration wizard or the live preview dot requires OpenXR gaze polling.
pub fn wants_gaze() -> bool {
    is_active() || preview_dot_enabled()
}

/// Returns the most recent successful 5-point solve summary (for VR Settings display).
pub fn last_solve() -> Option<SolveResult> {
    lock_rt().last_solve
}

/// Returns the most recent solve failure reason, if any.
pub fn last_error() -> Option<SolveError> {
    lock_rt().last_error
}

/// Advances the calibration wizard on each Present with the raw (uncalibrated) OpenXR gaze snapshot.
pub(crate) fn tick_from_gaze(now_us: u64, xr_snap: &XrGazeSnapshot) {
    if !is_active() {
        return;
    }

    // SAFETY: plain Win32 key-state poll for desktop Esc cancel.
    if unsafe { GetAsyncKeyState(VK_ESCAPE as i32) } < 0 {
        cancel();
        return;
    }

    let l_trig = crate::fbt_calibration::trigger_value(0);
    let r_trig = crate::fbt_calibration::trigger_value(1);
    let both_triggers = l_trig >= TRIGGER_PRESS && r_trig >= TRIGGER_PRESS;
    let any_trigger = l_trig >= TRIGGER_PRESS || r_trig >= TRIGGER_PRESS;

    let sample_valid = xr_snap.sample_valid && now_us.saturating_sub(xr_snap.sample_us) <= 150_000;

    let event = {
        let mut rt = lock_rt();
        rt.last_now_us = now_us;
        let ev = rt
            .wizard
            .tick(now_us, sample_valid, xr_snap.dir, both_triggers, any_trigger);
        match ev {
            WizardEvent::Solved(res) => {
                rt.last_solve = Some(res);
                rt.last_error = None;
            }
            WizardEvent::Failed(err) => {
                rt.last_error = Some(err);
            }
            WizardEvent::Finished | WizardEvent::Cancelled => {
                ACTIVE.store(false, Relaxed);
            }
            WizardEvent::None => {}
        }
        ev
    };

    match event {
        WizardEvent::Solved(res) => {
            eye_gaze::set_calibration(res.calibration);
            persist_vrport_ini();
            crate::ui_rec::cvr_uirec_request(FOVEATED_PAGE);
            cvr_host::log!(
                "[eye-gaze-cal] solved: yaw={:+.2} deg pitch={:+.2} deg scale=({:.3}, {:.3}) rms={:.2} deg max={:.2} deg\n",
                res.calibration.yaw_offset_deg,
                res.calibration.pitch_offset_deg,
                res.calibration.scale_x,
                res.calibration.scale_y,
                res.rms_error_deg,
                res.max_error_deg
            );
        }
        WizardEvent::Failed(err) => {
            crate::ui_rec::cvr_uirec_request(FOVEATED_PAGE);
            cvr_host::log!("[eye-gaze-cal] {}\n", err.message());
        }
        WizardEvent::Cancelled => {
            crate::ui_rec::cvr_uirec_request(FOVEATED_PAGE);
            cvr_host::log!("[eye-gaze-cal] calibration cancelled\n");
        }
        WizardEvent::Finished => {
            crate::ui_rec::cvr_uirec_request(FOVEATED_PAGE);
            cvr_host::log!("[eye-gaze-cal] calibration finished\n");
        }
        WizardEvent::None => {}
    }
}

fn draw_neon_ring(dl: DrawList, center: Vec2, radius: f32, color: u32, core: f32) {
    dl.circle_segments(center, radius, with_alpha(color, 0.14), 40, core + 10.0);
    dl.circle_segments(center, radius, with_alpha(color, 0.28), 40, core + 5.0);
    dl.circle_segments(center, radius, color, 40, core);
    dl.circle_segments(center, radius, whiter(color, 0.65), 40, (core * 0.4).max(1.0));
}

fn draw_progress_arc(dl: DrawList, center: Vec2, radius: f32, progress: f32, color: u32, thickness: f32) {
    let p = progress.clamp(0.0, 1.0);
    if p <= 0.01 {
        return;
    }
    const MAX_SEGS: usize = 36;
    let segs = ((p * MAX_SEGS as f32).ceil() as usize).clamp(2, MAX_SEGS);
    let mut pts = [[0.0f32; 2]; MAX_SEGS + 1];
    let start = -core::f32::consts::FRAC_PI_2;
    let span = p * core::f32::consts::TAU;
    for (i, pt) in pts.iter_mut().take(segs + 1).enumerate() {
        let a = start + span * (i as f32 / segs as f32);
        *pt = [center[0] + radius * a.cos(), center[1] + radius * a.sin()];
    }
    dl.polyline(&pts[..=segs], with_alpha(color, 0.25), 0, thickness + 6.0);
    dl.polyline(&pts[..=segs], color, 0, thickness);
    dl.polyline(&pts[..=segs], whiter(color, 0.7), 0, (thickness * 0.4).max(1.0));
}

fn draw_target_dot(dl: DrawList, center: Vec2, radius: f32, color: u32, progress: f32) {
    // Dark backing disc for high contrast against bright Night City scenes
    dl.circle_filled_segments(center, radius * 1.45, col32(6, 8, 12, 185), 36);
    draw_neon_ring(dl, center, radius * 1.25, with_alpha(color, 0.55), 2.0);
    if progress > 0.01 {
        draw_progress_arc(dl, center, radius * 1.65, progress, NEON_GREEN, 4.0);
    }
    // Crisp fixation center dot + hairline cross
    dl.circle_filled_segments(center, (radius * 0.30).max(3.5), color, 20);
    dl.circle_filled_segments(center, (radius * 0.14).max(2.0), whiter(color, 0.85), 16);
    let tick = radius * 0.85;
    let gap = radius * 0.42;
    dl.line([center[0] - tick, center[1]], [center[0] - gap, center[1]], with_alpha(color, 0.8), 1.5);
    dl.line([center[0] + gap, center[1]], [center[0] + tick, center[1]], with_alpha(color, 0.8), 1.5);
    dl.line([center[0], center[1] - tick], [center[0], center[1] - gap], with_alpha(color, 0.8), 1.5);
    dl.line([center[0], center[1] + gap], [center[0], center[1] + tick], with_alpha(color, 0.8), 1.5);
}

fn draw_gaze_dot(dl: DrawList, center: Vec2, radius: f32, color: u32) {
    dl.circle_filled_segments(center, radius * 1.8, with_alpha(color, 0.16), 28);
    dl.circle_segments(center, radius, color, 28, 2.2);
    dl.circle_filled_segments(center, (radius * 0.38).max(2.5), whiter(color, 0.8), 16);
}

fn draw_plate_text(dl: DrawList, font: Font, eye_left: f32, eye_size: Vec2, text: &CStr, color: u32) {
    if text.is_empty() {
        return;
    }
    let size = (eye_size[1] * 0.026).max(20.0);
    let wrap = eye_size[0] * 0.70;
    let extent = font.calc_text_size_a(size, f32::MAX, wrap, text);
    let pad_x = 16.0;
    let pad_y = 10.0;
    let cx = eye_left + eye_size[0] * 0.5;
    let cy = eye_size[1] * 0.78;
    let p = [cx - extent[0] * 0.5, cy - extent[1] * 0.5];
    let min = [p[0] - pad_x, p[1] - pad_y];
    let max = [p[0] + extent[0] + pad_x, p[1] + extent[1] + pad_y];
    dl.rect_filled_rounded(min, max, PLATE_BG, PLATE_ROUNDING, 0);
    dl.rect(min, max, with_alpha(color, 0.35), PLATE_ROUNDING, 0, 4.0);
    dl.rect(min, max, color, PLATE_ROUNDING, 0, 1.5);
    dl.text(font, size, p, color, text.as_ptr(), core::ptr::null(), wrap);
}

/// Draws the 5-point calibration targets / verify overlay and/or the live calibrated gaze preview dot.
#[no_mangle]
pub extern "C" fn cvr_overlay_eye_cal() {
    if !wants_gaze() {
        return;
    }
    let engine_stereo = crate::engine_stereo::cvr_engine_stereo_enabled();
    let one_picture = engine_stereo
        && (!crate::engine_stereo::cvr_engine_stereo_rendering()
            || crate::engine_stereo::cvr_engine_stereo_loading_shown());
    if one_picture {
        return;
    }
    let backbuffer = Io::get().display_size();
    let eye_size = [
        if engine_stereo { backbuffer[0] * 0.5 } else { backbuffer[0] },
        backbuffer[1],
    ];
    if eye_size[0] <= 1.0 || eye_size[1] <= 1.0 {
        return;
    }
    let Some(windows) = eye_gaze::current_eye_windows() else {
        return;
    };
    let Some(dl) = background_draw_list_handle() else {
        return;
    };
    let ipd = cvr_xr::runtime_info::RUNTIME.ipd.load();
    let font = Font::from_raw(cvr_cpp_fbt_font());

    let (stage, mode, progress, settling, waiting_for_trigger, tracking_lost, solve_res, solve_err) = {
        let rt = lock_rt();
        (
            rt.wizard.stage(),
            rt.wizard.mode(),
            rt.wizard.progress(),
            rt.wizard.is_settling(rt.last_now_us),
            rt.wizard.is_waiting_for_trigger(),
            rt.wizard.tracking_lost(),
            rt.last_solve,
            rt.last_error,
        )
    };
    let preview_on = preview_dot_enabled();
    let cal_ray = eye_gaze::calibrated_gaze_ray();

    let project_px = |eye: usize, origin: [f32; 3], dir: [f32; 3]| -> Option<Vec2> {
        let uv = eye_gaze::project_gaze_to_eye_uv(
            origin,
            dir,
            eye,
            ipd,
            K_DEFAULT_CONVERGENCE_M,
            windows[eye],
        )?;
        let left = eye as f32 * eye_size[0];
        Some([left + uv[0] * eye_size[0], uv[1] * eye_size[1]])
    };

    let target_r = (eye_size[1] * 0.018).clamp(14.0, 32.0);
    let gaze_r = (eye_size[1] * 0.010).clamp(8.0, 18.0);

    let caption: Option<(CString, u32)> = match stage {
        Stage::Collecting { target_index } => {
            let label = TARGET_LABELS[target_index.min(NUM_TARGETS - 1)];
            if tracking_lost {
                CString::new(std::format!(
                    "Eye Calibration ({}/{}): Look at {} — waiting for OpenXR eye gaze (both triggers / Esc to cancel)",
                    target_index + 1,
                    NUM_TARGETS,
                    label
                ))
                .ok()
                .map(|s| (s, NEON_YELLOW))
            } else if mode == AdvanceMode::ManualTrigger {
                if waiting_for_trigger {
                    CString::new(std::format!(
                        "Eye Calibration ({}/{}): Look at {} and hold either trigger to capture (both triggers / Esc to cancel)",
                        target_index + 1,
                        NUM_TARGETS,
                        label
                    ))
                    .ok()
                    .map(|s| (s, NEON_YELLOW))
                } else {
                    CString::new(std::format!(
                        "Eye Calibration ({}/{}): Keep holding trigger on {}...",
                        target_index + 1,
                        NUM_TARGETS,
                        label
                    ))
                    .ok()
                    .map(|s| (s, NEON_CYAN))
                }
            } else {
                CString::new(std::format!(
                    "Eye Calibration ({}/{}): Hold gaze on the {} target (both triggers / Esc to cancel)",
                    target_index + 1,
                    NUM_TARGETS,
                    label
                ))
                .ok()
                .map(|s| (s, NEON_CYAN))
            }
        }
        Stage::Verify => {
            let rms = solve_res.map(|r| r.rms_error_deg).unwrap_or(0.0);
            CString::new(std::format!(
                "Eye Calibration Complete! Avg error: {:.2} deg — look at the rings to verify (pull trigger to finish)",
                rms
            ))
            .ok()
            .map(|s| (s, NEON_GREEN))
        }
        Stage::Failed => {
            let msg = solve_err
                .map(|e| e.message())
                .unwrap_or("Eye calibration failed");
            CString::new(std::format!("{msg} (pull trigger to close)"))
                .ok()
                .map(|s| (s, NEON_RED))
        }
        Stage::Idle => None,
    };

    let eye_count = if engine_stereo { 2 } else { 1 };
    for eye in 0..eye_count {
        let left = eye as f32 * eye_size[0];
        dl.push_clip_rect([left, 0.0], [left + eye_size[0], eye_size[1]], true);

        match stage {
            Stage::Collecting { target_index } => {
                // Draw faint reference rings for the other targets so the 9-point grid layout is clear
                for i in 0..NUM_TARGETS {
                    if i == target_index {
                        continue;
                    }
                    if let Some(p) = project_px(eye, [0.0; 3], eye_gaze_cal::target_dir(i)) {
                        let color = if i < target_index {
                            with_alpha(NEON_GREEN, 0.35)
                        } else {
                            with_alpha(NEON_CYAN, 0.22)
                        };
                        dl.circle_segments(p, target_r * 0.7, color, 28, 1.5);
                    }
                }
                if let Some(p) = project_px(eye, [0.0; 3], eye_gaze_cal::target_dir(target_index)) {
                    let color = if tracking_lost {
                        NEON_RED
                    } else if settling || waiting_for_trigger {
                        NEON_YELLOW
                    } else {
                        NEON_CYAN
                    };
                    draw_target_dot(dl, p, target_r, color, progress);
                }
            }
            Stage::Verify => {
                for i in 0..NUM_TARGETS {
                    if let Some(p) = project_px(eye, [0.0; 3], eye_gaze_cal::target_dir(i)) {
                        draw_neon_ring(dl, p, target_r * 0.9, with_alpha(NEON_CYAN, 0.55), 1.8);
                    }
                }
                if let Some((origin, dir)) = cal_ray {
                    if let Some(p) = project_px(eye, origin, dir) {
                        draw_gaze_dot(dl, p, gaze_r, NEON_GREEN);
                    }
                }
            }
            Stage::Failed => {}
            Stage::Idle => {
                if preview_on {
                    if let Some((origin, dir)) = cal_ray {
                        if let Some(p) = project_px(eye, origin, dir) {
                            draw_gaze_dot(dl, p, gaze_r, NEON_CYAN);
                        }
                    }
                }
            }
        }

        if let Some((ref text, color)) = caption {
            draw_plate_text(dl, font, left, eye_size, text, color);
        }

        dl.pop_clip_rect();
    }
}
