//! Process-wide eye-tracked Kiroshi scanner targeting runtime bridge (`cvr-rig`).
//!
//! All pure math, hybrid entity/world-ray target locking (`ScannerLockState`), and configurable
//! button input logic (`ScannerLockInput`) live in [`cvr_input::scanner_gaze`]. This module holds
//! the global runtime state and reads the scanner's isolated live eye-gaze ray from `cvr-render`
//! via `cvr_cpp_scanner_eye_gaze` / `cvr_cpp_scanner_lock_button`, never touching foveated
//! rendering's eye-gaze state.

pub use cvr_input::scanner_gaze::{
    camera_basis_from_quat, head_gaze_to_world_dir, normalize_lock_button, ScannerLockInput, ScannerLockState,
    ScannerLockStep, DEFAULT_LOCK_BUTTON, LOCK_BTN_A, LOCK_BTN_B, LOCK_BTN_DISABLED, LOCK_BTN_LEFT_GRIP, LOCK_BTN_LT,
    LOCK_BTN_R3, LOCK_BTN_RIGHT_GRIP, LOCK_BTN_RT,
};

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;

extern "C" {
    /// Isolated live scanner eye-gaze unit ray `[x, y, z]` in OpenXR `VIEW` space (`+X` right, `+Y` up, `-Z` forward).
    fn cvr_cpp_scanner_eye_gaze(out_dir: *mut f32) -> bool;
    /// Configured scanner target-lock button (`xr_eye_scanner_lock_button`, `0..=7`).
    fn cvr_cpp_scanner_lock_button() -> i32;
}

static STATE: Mutex<ScannerLockState> = Mutex::new(ScannerLockState::new());
static LOCKED_ATOMIC: AtomicBool = AtomicBool::new(false);
static LOCKED_ENTITY_ATOMIC: AtomicU64 = AtomicU64::new(0);
static HAS_LIVE_RAY_ATOMIC: AtomicBool = AtomicBool::new(false);

fn sync_atomics(s: &ScannerLockState) {
    let locked = s.is_locked();
    LOCKED_ATOMIC.store(locked, Ordering::Release);
    LOCKED_ENTITY_ATOMIC.store(s.locked_entity_id(), Ordering::Release);
    HAS_LIVE_RAY_ATOMIC.store(s.has_live_ray(), Ordering::Release);
    cvr_input::scanner_gaze::publish_locked(locked);
    cvr_input::scanner_gaze::publish_locked_head_gaze(s.locked_head_gaze());
    let tracked_dist = s.locked_target_distance();
    if tracked_dist > 0.25 {
        cvr_input::scanner_gaze::publish_target_distance(tracked_dist);
    } else if !locked && !s.has_live_ray() {
        cvr_input::scanner_gaze::publish_target_distance(0.0);
    }
}

fn with_state<T>(f: impl FnOnce(&mut ScannerLockState) -> T) -> T {
    let mut g = STATE.lock().unwrap_or_else(|p| p.into_inner());
    let out = f(&mut g);
    sync_atomics(&g);
    out
}

/// Reads the user's configured scanner target-lock button (`0..=7`, default `0 = A / Cross`).
pub fn lock_button() -> i32 {
    // SAFETY: lock-free atomic getter in cvr-render.
    normalize_lock_button(unsafe { cvr_cpp_scanner_lock_button() })
}

/// Reads the scanner's live OpenXR head-space gaze direction without touching foveated rendering.
pub fn live_head_gaze() -> Option<[f32; 3]> {
    let mut dir = [0.0f32; 3];
    // SAFETY: `dir` is a valid 3-float buffer.
    if unsafe { cvr_cpp_scanner_eye_gaze(dir.as_mut_ptr()) }
        && dir.iter().all(|v| v.is_finite())
        && dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2] > 1e-10
    {
        Some(dir)
    } else {
        None
    }
}

/// Returns `true` when eye-tracked scanner targeting is currently driving OR a scanner target is locked.
/// Used by `xinput.rs` so the lock button only takes over normal actions while eye-tracked scanning is live.
pub fn is_eye_gaze_active_or_locked() -> bool {
    if LOCKED_ATOMIC.load(Ordering::Acquire) {
        return true;
    }
    // SAFETY: null pointer queries availability only.
    unsafe { cvr_cpp_scanner_eye_gaze(core::ptr::null_mut()) }
}

/// Lock-free check of whether the scanner target is currently locked.
pub fn is_locked() -> bool {
    LOCKED_ATOMIC.load(Ordering::Acquire)
}

/// Lock-free read of the currently locked `EntityID` (0 if unlocked or locked on a bare ray).
pub fn locked_entity_id() -> u64 {
    LOCKED_ENTITY_ATOMIC.load(Ordering::Acquire)
}

/// Called from `Hooked_WaTargetingUpdate` while `scanner_active` is true.
pub fn resolve_targeting_dir(cam_pos: [f32; 3], cam_quat: [f32; 4]) -> Option<[f32; 3]> {
    cvr_input::scanner_gaze::publish_scanner_gaze_active(true);
    let gaze = live_head_gaze();
    with_state(|s| s.resolve_world_dir(cam_pos, cam_quat, gaze))
}

/// Side-effect-free read of the active scanner targeting ray for `TargetingUser_UpdateLookAtRay`
/// (`story_attention.rs`), keeping REDengine's direct look-at ray (`GetLookAtObject`) aligned with
/// `Hooked_WaTargetingUpdate` so sweeping headset center across NPCs or vehicles never hijacks lock.
pub fn resolve_look_at_dir(cam_pos: [f32; 3], cam_quat: [f32; 4]) -> Option<[f32; 3]> {
    let gaze = live_head_gaze();
    let g = STATE.lock().unwrap_or_else(|p| p.into_inner());
    g.peek_world_dir(cam_pos, cam_quat, gaze)
}

/// Called from `xinput.rs` when the configured lock button fires while eye-tracked scanner targeting is active.
/// Returns `Some(true)` on lock, `Some(false)` on unlock, or `None` if no live gaze ray has been sampled yet.
pub fn toggle_lock() -> Option<bool> {
    with_state(|s| s.toggle_lock())
}

/// Unlocks if `aim_targeting_along` reported `AIM_OPPOSITE` so the scanner never stalls.
pub fn unlock_if_opposite() {
    with_state(|s| s.unlock());
}

/// Clears scanner target lock when the scanner closes or a menu/popup/braindance interrupts it.
pub fn on_scanner_inactive() {
    cvr_input::scanner_gaze::publish_scanner_gaze_active(false);
    if !LOCKED_ATOMIC.load(Ordering::Acquire) && !HAS_LIVE_RAY_ATOMIC.load(Ordering::Acquire) {
        cvr_input::scanner_gaze::publish_locked_head_gaze(None);
        cvr_input::scanner_gaze::publish_target_distance(0.0);
        return;
    }
    with_state(|s| s.on_scanner_inactive());
}

/// Publishes the currently scanned `EntityID` from `scannerDetailsGameController.OnScannedObjectChanged`.
pub fn note_scanned_entity(entity_id: u64) {
    with_state(|s| s.note_scanned_entity(entity_id));
}

/// Updates the locked entity's live world position from `scanner_hud::tick`.
pub fn update_locked_entity_position(entity_id: u64, pos: Option<[f32; 3]>, dt: f64) -> bool {
    if !LOCKED_ATOMIC.load(Ordering::Acquire) {
        return false;
    }
    with_state(|s| s.update_entity_world_pos(entity_id, pos, dt))
}

/// Publishes the game's live `UI_Scanner.Distance` readout (metres) as the target-depth source while scanning
/// (used immediately at lock time and for non-entity scans; once locked onto a tracked entity, exact world
/// entity distance from `resolve_targeting_dir` takes precedence).
pub fn note_scanner_distance(dist_m: f32) {
    let locked = LOCKED_ATOMIC.load(Ordering::Acquire);
    if locked {
        let g = STATE.lock().unwrap_or_else(|p| p.into_inner());
        if g.locked_target_distance() > 0.25 {
            return;
        }
        if dist_m.is_finite() && dist_m > 0.25 {
            cvr_input::scanner_gaze::publish_target_distance(dist_m);
        }
    } else {
        cvr_input::scanner_gaze::publish_target_distance(dist_m);
    }
}
