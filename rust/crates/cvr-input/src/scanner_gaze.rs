//! Pure-Rust eye-tracked Kiroshi scanner targeting math, target-lock state machine,
//! configurable lock-button input state machine, and settings conflict detection.
//!
//! Shared between `cvr-render` (VR Settings UI, INI persistence, conflict warnings) and
//! `cvr-rig` (`Hooked_WaTargetingUpdate` targeting ray and `xinput.rs` button handling)
//! so both crates use one canonical definition and all domain logic runs in unit tests.

use core::ffi::CStr;
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};

/// Lock-free seqlock slot for an optional unit head-space gaze ray `[x, y, z]` (`+X` right, `+Y` up, `-Z` forward).
struct GazeDirPub {
    seq: AtomicU32,
    valid: AtomicBool,
    x: AtomicU32,
    y: AtomicU32,
    z: AtomicU32,
}

impl GazeDirPub {
    const fn new() -> Self {
        Self {
            seq: AtomicU32::new(0),
            valid: AtomicBool::new(false),
            x: AtomicU32::new(0),
            y: AtomicU32::new(0),
            z: AtomicU32::new(0),
        }
    }

    #[inline]
    fn store(&self, dir: Option<[f32; 3]>) {
        let s = self.seq.load(Ordering::Relaxed);
        self.seq.store(s.wrapping_add(1), Ordering::Release);
        match dir.and_then(normalize3) {
            Some(d) => {
                self.x.store(d[0].to_bits(), Ordering::Relaxed);
                self.y.store(d[1].to_bits(), Ordering::Relaxed);
                self.z.store(d[2].to_bits(), Ordering::Relaxed);
                self.valid.store(true, Ordering::Relaxed);
            }
            None => {
                self.valid.store(false, Ordering::Relaxed);
            }
        }
        self.seq.store(s.wrapping_add(2), Ordering::Release);
    }

    #[inline]
    fn load(&self) -> Option<[f32; 3]> {
        if !self.valid.load(Ordering::Acquire) {
            return None;
        }
        for _ in 0..3 {
            let s1 = self.seq.load(Ordering::Acquire);
            if (s1 & 1) != 0 {
                continue;
            }
            let valid = self.valid.load(Ordering::Relaxed);
            let d = [
                f32::from_bits(self.x.load(Ordering::Relaxed)),
                f32::from_bits(self.y.load(Ordering::Relaxed)),
                f32::from_bits(self.z.load(Ordering::Relaxed)),
            ];
            core::sync::atomic::fence(Ordering::Acquire);
            if self.seq.load(Ordering::Relaxed) == s1 {
                return if valid { normalize3(d) } else { None };
            }
        }
        None
    }
}

/// Process-wide lock-free mirror of whether the eye-tracked Kiroshi scanner currently holds a locked target.
/// Written by `cvr-rig::vrik::scanner_gaze` and read by `cvr-render::hud_frame` to anchor `SURVEILLANCE` in 3D space.
static PUBLISHED_LOCKED: AtomicBool = AtomicBool::new(false);
/// True while Kiroshi scanner vision is active on foot (not inside a surveillance camera takeover).
static PUBLISHED_SCANNER_ACTIVE: AtomicBool = AtomicBool::new(false);
/// Process-wide lock-free mirror of the scanner target's distance in game metres (`f32::to_bits`, `0.0` = unknown),
/// fed by tracked entity distance when locked or `UI_Scanner.Distance` from REDengine's scanner blackboard.
static PUBLISHED_TARGET_DIST_BITS: AtomicU32 = AtomicU32::new(0);
/// Exact OpenXR head-space gaze direction latched when the user locked the current target.
static PUBLISHED_LOCKED_HEAD_GAZE: GazeDirPub = GazeDirPub::new();
/// Smoothed OpenXR head-space direction currently aimed at by the `SURVEILLANCE` HUD panel.
static PUBLISHED_PANEL_GAZE: GazeDirPub = GazeDirPub::new();

/// Publishes the current scanner lock state for lock-free cross-crate consumers (`hud_frame`).
#[inline]
pub fn publish_locked(locked: bool) {
    PUBLISHED_LOCKED.store(locked, Ordering::Release);
}

/// Lock-free check of whether the scanner target is currently locked.
#[inline]
pub fn is_published_locked() -> bool {
    PUBLISHED_LOCKED.load(Ordering::Acquire)
}

/// Publishes whether the on-foot Kiroshi scanner (not a remote camera takeover) is currently active.
#[inline]
pub fn publish_scanner_gaze_active(active: bool) {
    PUBLISHED_SCANNER_ACTIVE.store(active, Ordering::Release);
}

/// Lock-free check of whether the on-foot Kiroshi scanner is currently active.
#[inline]
pub fn is_scanner_gaze_active() -> bool {
    PUBLISHED_SCANNER_ACTIVE.load(Ordering::Acquire)
}

/// Publishes the exact OpenXR head-space gaze direction captured when locking a target.
#[inline]
pub fn publish_locked_head_gaze(dir: Option<[f32; 3]>) {
    PUBLISHED_LOCKED_HEAD_GAZE.store(dir);
}

/// Lock-free read of the locked target's OpenXR head-space gaze direction at lock time.
#[inline]
pub fn published_locked_head_gaze() -> Option<[f32; 3]> {
    PUBLISHED_LOCKED_HEAD_GAZE.load()
}

/// Publishes the smoothed OpenXR head-space direction currently aimed at by the `SURVEILLANCE` HUD panel.
#[inline]
pub fn publish_panel_gaze(dir: Option<[f32; 3]>) {
    PUBLISHED_PANEL_GAZE.store(dir);
}

/// Lock-free read of the smoothed OpenXR head-space direction currently aimed at by the `SURVEILLANCE` HUD panel.
#[inline]
pub fn published_panel_gaze() -> Option<[f32; 3]> {
    PUBLISHED_PANEL_GAZE.load()
}

/// Publishes the active/locked scanner target distance in game metres (`0.0` clears/unknown).
#[inline]
pub fn publish_target_distance(dist_m: f32) {
    let clean = if dist_m.is_finite() && dist_m > 0.25 && dist_m < 250.0 { dist_m } else { 0.0 };
    PUBLISHED_TARGET_DIST_BITS.store(clean.to_bits(), Ordering::Release);
}

/// Lock-free read of the scanner target distance in game metres (`0.0` if unavailable).
#[inline]
pub fn published_target_distance() -> f32 {
    let d = f32::from_bits(PUBLISHED_TARGET_DIST_BITS.load(Ordering::Acquire));
    if d.is_finite() && d > 0.25 && d < 250.0 { d } else { 0.0 }
}

/// Configurable button choices for `xr_eye_scanner_lock_button`.
pub const LOCK_BTN_A: i32 = 0;
pub const LOCK_BTN_B: i32 = 1;
pub const LOCK_BTN_LT: i32 = 2;
pub const LOCK_BTN_RT: i32 = 3;
pub const LOCK_BTN_R3: i32 = 4;
pub const LOCK_BTN_RIGHT_GRIP: i32 = 5;
pub const LOCK_BTN_LEFT_GRIP: i32 = 6;
pub const LOCK_BTN_DISABLED: i32 = 7;
pub const LOCK_BTN_MAX: i32 = LOCK_BTN_DISABLED;
pub const DEFAULT_LOCK_BUTTON: i32 = LOCK_BTN_A;

/// Maximum hold duration (ms) for an LT tap-lock so holding LT + Right Stick Y to zoom never toggles lock.
pub const LT_TAP_MAX_MS: u64 = 280;
/// Analog press/release hysteresis thresholds for LT, RT, and Grip lock bindings.
pub const ANALOG_PRESS: f32 = 0.65;
pub const ANALOG_RELEASE: f32 = 0.35;

/// Maximum entity-relative aim offset (metres) stored when locking onto a scanned entity, accommodating
/// large vehicles (vans, trucks, SUVs) while rejecting degenerate offsets far from the visual mesh.
const MAX_ENTITY_AIM_OFFSET_M: f32 = 4.0;
/// Min/max distance along the lock ray used to anchor an entity's aim offset.
const MIN_LOCK_RAY_DIST_M: f32 = 0.5;
const MAX_LOCK_RAY_DIST_M: f32 = 120.0;
/// Seconds a locked entity may be missing from `FindEntityByID` before auto-unlocking.
const ENTITY_MISSING_UNLOCK_SECS: f64 = 0.35;
/// Dot threshold matching `weapon_aim::AIM_OPPOSITE` (`-0.95`, ~161.8 deg): unlock if locked target
/// ends up nearly directly behind the camera.
const OPPOSITE_DOT_LIMIT: f32 = -0.95;

/// Pure `no_std` IEEE-754 `f32` square root (4 Newton-Raphson iterations from bit seed, accurate to <= 1 ULP).
#[inline]
fn sqrt_f32(x: f32) -> f32 {
    if !x.is_finite() || x <= 0.0 {
        return if x == 0.0 { 0.0 } else { f32::NAN };
    }
    let mut y = f32::from_bits(0x1fbd_1df5 + (x.to_bits() >> 1));
    y = 0.5 * (y + x / y);
    y = 0.5 * (y + x / y);
    y = 0.5 * (y + x / y);
    y = 0.5 * (y + x / y);
    y
}

/// Pure `no_std` `tan(fov_deg / 2)` for `fov_deg` clamped to `[30, 120]` degrees (full `f32` accuracy).
#[inline]
fn tan_half_fov_deg(fov_deg: f32) -> f32 {
    let clamped = if fov_deg.is_finite() { fov_deg.clamp(30.0, 120.0) } else { 65.4 };
    let x = clamped * (0.5 * core::f32::consts::PI / 180.0);
    let x2 = x * x;
    let sin_x = x * (1.0 + x2 * (-1.0 / 6.0 + x2 * (1.0 / 120.0 + x2 * (-1.0 / 5040.0 + x2 * (1.0 / 362_880.0)))));
    let cos_x = 1.0 + x2 * (-0.5 + x2 * (1.0 / 24.0 + x2 * (-1.0 / 720.0 + x2 * (1.0 / 40_320.0 - x2 * (1.0 / 3_628_800.0)))));
    sin_x / cos_x
}

#[inline]
fn normalize3(v: [f32; 3]) -> Option<[f32; 3]> {
    if !v[0].is_finite() || !v[1].is_finite() || !v[2].is_finite() {
        return None;
    }
    let len_sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if !len_sq.is_finite() || len_sq <= 1e-10 {
        return None;
    }
    let inv = 1.0 / sqrt_f32(len_sq);
    Some([v[0] * inv, v[1] * inv, v[2] * inv])
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Projects an OpenXR `VIEW`-space eye-gaze ray (`+X` right, `+Y` up, `-Z` forward) onto the
/// `SURVEILLANCE` scanner HUD panel and returns the local `SetTranslation(tx, ty)` offset for
/// `scanner_overlay/crosshair` in widget design units, clamped cleanly inside `max_local_offset`.
///
/// The `SURVEILLANCE` panel stands at distance `d` with centre `(0, d * gaze_y, -d)` and physical
/// height `2 * d * tan(panel_fov_deg / 2)` mapping onto `2 * half_h_design` canvas design units,
/// so `d` cancels identically on both axes. Dividing by `ancestor_scale` compensates for
/// `scanner_overlay`'s `0.75` scale and any scanner layout slot scale on `root(0)`.
pub fn gaze_to_reticle_translation(
    head_gaze: [f32; 3],
    gaze_y: f32,
    panel_fov_deg: f32,
    half_h_design: f32,
    ancestor_scale: [f32; 2],
    max_local_offset: [f32; 2],
) -> Option<[f32; 2]> {
    let g = normalize3(head_gaze)?;
    if g[2] >= -0.15
        || !gaze_y.is_finite()
        || !half_h_design.is_finite()
        || half_h_design <= 1.0
        || !ancestor_scale[0].is_finite()
        || !ancestor_scale[1].is_finite()
        || ancestor_scale[0].abs() < 0.05
        || ancestor_scale[1].abs() < 0.05
    {
        return None;
    }
    let tan_half = tan_half_fov_deg(panel_fov_deg);
    if !tan_half.is_finite() || tan_half <= 1e-4 {
        return None;
    }
    let fwd = -g[2];
    let dx_design = ((g[0] / fwd) / tan_half) * half_h_design;
    // Ink UI +Y points downward, whereas OpenXR VIEW +Y points upward.
    let dy_design = -(((g[1] / fwd) - gaze_y) / tan_half) * half_h_design;
    let tx = (dx_design / ancestor_scale[0]).clamp(-max_local_offset[0].abs(), max_local_offset[0].abs());
    let ty = (dy_design / ancestor_scale[1]).clamp(-max_local_offset[1].abs(), max_local_offset[1].abs());
    if tx.is_finite() && ty.is_finite() { Some([tx, ty]) } else { None }
}

#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Projects `live_gaze` (OpenXR `VIEW` space) onto a `SURVEILLANCE` HUD panel currently aimed along
/// `panel_dir` (OpenXR `VIEW` space), returning the residual `SetTranslation(tx, ty)` for
/// `scanner_overlay/crosshair`.
///
/// When `live_gaze == panel_dir` (the user's gaze rests on the target surrounded by the scanner UI),
/// the returned offset is `(0, 0)` so the red reticle sits dead center inside the RAM bar, quickhack
/// list, quickhack name, and target data panel. While the surrounding UI glides smoothly after a
/// saccade, the reticle tracks live eye gaze immediately with zero lag.
pub fn gaze_relative_to_panel_translation(
    live_gaze: [f32; 3],
    panel_dir: [f32; 3],
    panel_fov_deg: f32,
    half_h_design: f32,
    ancestor_scale: [f32; 2],
    max_local_offset: [f32; 2],
) -> Option<[f32; 2]> {
    let g = normalize3(live_gaze)?;
    let p_fwd = normalize3(panel_dir)?;
    if p_fwd[2] >= -0.15
        || !half_h_design.is_finite()
        || half_h_design <= 1.0
        || !ancestor_scale[0].is_finite()
        || !ancestor_scale[1].is_finite()
        || ancestor_scale[0].abs() < 0.05
        || ancestor_scale[1].abs() < 0.05
    {
        return None;
    }
    let up_ref = if p_fwd[1].abs() < 0.98 { [0.0, 1.0, 0.0] } else { [0.0, 0.0, 1.0] };
    // OpenXR VIEW: forward = (0,0,-1), up = (0,1,0), right = cross(fwd, up) = (1,0,0).
    let p_right = normalize3(cross3(p_fwd, up_ref))?;
    let p_up = normalize3(cross3(p_right, p_fwd))?;
    let lz = dot3(g, p_fwd);
    if lz <= 0.15 {
        return None;
    }
    let lx = dot3(g, p_right);
    let ly = dot3(g, p_up);
    let tan_half = tan_half_fov_deg(panel_fov_deg);
    if !tan_half.is_finite() || tan_half <= 1e-4 {
        return None;
    }
    let dx_design = ((lx / lz) / tan_half) * half_h_design;
    // Ink UI +Y points downward, whereas OpenXR VIEW +Y points upward.
    let dy_design = -((ly / lz) / tan_half) * half_h_design;
    let tx = (dx_design / ancestor_scale[0]).clamp(-max_local_offset[0].abs(), max_local_offset[0].abs());
    let ty = (dy_design / ancestor_scale[1]).clamp(-max_local_offset[1].abs(), max_local_offset[1].abs());
    if tx.is_finite() && ty.is_finite() { Some([tx, ty]) } else { None }
}

/// Clamps `xr_eye_scanner_lock_button` to a valid choice (`0..=7`), defaulting to `LOCK_BTN_A`.
#[inline]
pub fn normalize_lock_button(button: i32) -> i32 {
    if (0..=LOCK_BTN_MAX).contains(&button) {
        button
    } else {
        DEFAULT_LOCK_BUTTON
    }
}

/// Returns a conflict or caveat warning for the selected scanner target-lock button given current VR settings,
/// or `None` when the selection has no active conflicts.
pub fn lock_button_conflict_warning(
    button: i32,
    weapon_grip_hold: bool,
    scanner_trigger_tag: bool,
    scanner_stick_tab: bool,
    scanner_zoom: bool,
) -> Option<&'static CStr> {
    match normalize_lock_button(button) {
        LOCK_BTN_A | LOCK_BTN_B | LOCK_BTN_DISABLED => None,
        LOCK_BTN_LT => Some(if scanner_zoom {
            c"Caution: LT + Right Stick Y controls Scanner Zoom (quick LT tap locks;\nhold LT + stick still zooms). LT also aims/blocks with a weapon drawn."
        } else {
            c"Caution: LT also triggers weapon ADS / block\nwhen a weapon is drawn."
        }),
        LOCK_BTN_RT => Some(if scanner_trigger_tag {
            c"Conflict: RT is bound to Tag Target (xr_scanner_trigger_tag=1).\nTarget lock overrides RT tagging while eye-tracked scanning is active."
        } else {
            c"Caution: RT is suppressed from firing weapons while eye-tracked\nscanning is active so clicking lock never discharges your gun."
        }),
        LOCK_BTN_R3 => Some(if scanner_trigger_tag {
            if scanner_stick_tab {
                c"Conflict: R3 is bound to Switch Scanner Tab in trigger-tag mode.\nTab switching on R3 is overridden while eye-tracked scanning is active."
            } else {
                c"Caution: R3 overrides native right-stick click\nwhile eye-tracked scanning is active."
            }
        } else {
            c"Conflict: R3 is bound to Scanner Tag Target.\nTagging on R3 is overridden while eye-tracked scanning is active."
        }),
        LOCK_BTN_RIGHT_GRIP => Some(if weapon_grip_hold {
            c"Conflict: 'Hold the gun by the grip' is ON -- squeezing or\nreleasing Right Grip to lock may drop a held weapon."
        } else {
            c"Caution: Right Grip is also used by holsters and Monowire;\nlocking near a holster may grab or holster an item."
        }),
        LOCK_BTN_LEFT_GRIP => Some(
            c"Caution: Left Grip is also used for two-handed weapon support,\nholsters, and Monowire while scanning.",
        ),
        _ => None,
    }
}

/// Extracts Cyberpunk world-space camera basis `(right, forward, up)` from `TargetingCameraTransform`'s
/// quaternion `[x, y, z, w]` (Cyberpunk convention: `+X` right, `+Y` forward, `+Z` up).
pub fn camera_basis_from_quat(q: [f32; 4]) -> Option<([f32; 3], [f32; 3], [f32; 3])> {
    if q.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let n = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if !(0.5..=1.5).contains(&n) {
        return None;
    }
    let inv = 1.0 / sqrt_f32(n);
    let (x, y, z, w) = (q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv);
    let right = [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + z * w), 2.0 * (x * z - y * w)];
    let forward = [2.0 * (x * y - z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + x * w)];
    let up = [2.0 * (x * z + y * w), 2.0 * (y * z - x * w), 1.0 - 2.0 * (x * x + y * y)];
    Some((right, forward, up))
}

/// Converts an OpenXR `VIEW`-space gaze ray (`+X` right, `+Y` up, `-Z` forward) into a unit
/// Cyberpunk world-space direction using `TargetingCameraTransform`'s quaternion `[x, y, z, w]`.
pub fn head_gaze_to_world_dir(cam_quat: [f32; 4], head_gaze: [f32; 3]) -> Option<[f32; 3]> {
    let g = normalize3(head_gaze)?;
    if g[2] >= -0.1 {
        return None;
    }
    let (right, forward, up) = camera_basis_from_quat(cam_quat)?;
    let fwd_comp = -g[2];
    let world = [
        g[0] * right[0] + fwd_comp * forward[0] + g[1] * up[0],
        g[0] * right[1] + fwd_comp * forward[1] + g[1] * up[1],
        g[0] * right[2] + fwd_comp * forward[2] + g[1] * up[2],
    ];
    normalize3(world)
}

/// Result of one poll of `ScannerLockInput`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ScannerLockStep {
    /// Fire a target lock/unlock toggle on this poll.
    pub toggle: bool,
    /// Suppress the underlying button's normal gameplay action (e.g. Jump on A, firing on RT, tag on R3).
    pub suppress_button: bool,
}

/// Edge-triggered, mid-air-safe input state machine for the configurable scanner target-lock button.
#[derive(Clone, Copy, Debug, Default)]
pub struct ScannerLockInput {
    last_btn: i32,
    was_down: bool,
    primed: bool,
    suppress_until_release: bool,
    analog_held: bool,
    lt_pressed_at: u64,
    lt_used_zoom: bool,
}

impl ScannerLockInput {
    pub fn reset(&mut self) {
        self.was_down = false;
        self.primed = false;
        self.suppress_until_release = false;
        self.analog_held = false;
        self.lt_pressed_at = 0;
        self.lt_used_zoom = false;
    }

    /// Evaluates analog press/release hysteresis for trigger/grip bindings.
    pub fn analog_down(&mut self, value: f32) -> bool {
        if !value.is_finite() {
            self.analog_held = false;
            return false;
        }
        self.analog_held = if self.analog_held { value > ANALOG_RELEASE } else { value >= ANALOG_PRESS };
        self.analog_held
    }

    /// Steps the lock button state machine for one XInput poll.
    pub fn step(&mut self, active: bool, btn: i32, down: bool, lt_zoom_moved: bool, now_ms: u64) -> ScannerLockStep {
        let btn = normalize_lock_button(btn);
        if btn != self.last_btn {
            self.last_btn = btn;
            self.reset();
        }
        if btn == LOCK_BTN_DISABLED {
            self.reset();
            return ScannerLockStep::default();
        }

        if btn == LOCK_BTN_LT {
            let mut toggle = false;
            if active {
                if !down {
                    if self.was_down
                        && self.primed
                        && !self.lt_used_zoom
                        && now_ms.wrapping_sub(self.lt_pressed_at) <= LT_TAP_MAX_MS
                    {
                        toggle = true;
                    }
                    self.primed = true;
                    self.lt_used_zoom = false;
                } else {
                    if !self.was_down {
                        self.lt_pressed_at = now_ms;
                        self.lt_used_zoom = false;
                    }
                    if lt_zoom_moved {
                        self.lt_used_zoom = true;
                    }
                }
                self.was_down = down;
            } else {
                self.primed = !down;
                self.was_down = down;
                self.lt_used_zoom = false;
            }
            return ScannerLockStep { toggle, suppress_button: false };
        }

        if active {
            let mut toggle = false;
            if !down {
                self.primed = true;
            } else if !self.was_down && self.primed {
                toggle = true;
                self.suppress_until_release = true;
            }
            self.was_down = down;
            ScannerLockStep { toggle, suppress_button: true }
        } else {
            self.primed = !down;
            self.was_down = down;
            if !down {
                self.suppress_until_release = false;
            }
            ScannerLockStep { toggle: false, suppress_button: self.suppress_until_release && down }
        }
    }
}

/// Pure state machine for eye-tracked scanner targeting and hybrid entity + world-ray target lock.
#[derive(Clone, Debug)]
pub struct ScannerLockState {
    locked: bool,
    locked_entity_id: u64,
    locked_world_dir: [f32; 3],
    locked_head_gaze: Option<[f32; 3]>,
    locked_cam_pos: [f32; 3],
    entity_aim_offset: Option<[f32; 3]>,
    tracked_world_point: Option<[f32; 3]>,
    last_locked_dist_m: f32,
    entity_missing_secs: f64,
    last_live_cam_pos: [f32; 3],
    last_live_world_dir: [f32; 3],
    last_live_head_gaze: Option<[f32; 3]>,
    has_live_ray: bool,
    current_scanned_entity: u64,
    lock_transitions: u64,
}

impl Default for ScannerLockState {
    fn default() -> Self {
        Self::new()
    }
}

impl ScannerLockState {
    pub const fn new() -> Self {
        Self {
            locked: false,
            locked_entity_id: 0,
            locked_world_dir: [0.0, 1.0, 0.0],
            locked_head_gaze: None,
            locked_cam_pos: [0.0; 3],
            entity_aim_offset: None,
            tracked_world_point: None,
            last_locked_dist_m: 0.0,
            entity_missing_secs: 0.0,
            last_live_cam_pos: [0.0; 3],
            last_live_world_dir: [0.0, 1.0, 0.0],
            last_live_head_gaze: None,
            has_live_ray: false,
            current_scanned_entity: 0,
            lock_transitions: 0,
        }
    }

    pub fn is_locked(&self) -> bool {
        self.locked
    }

    pub fn has_live_ray(&self) -> bool {
        self.has_live_ray
    }

    pub fn locked_entity_id(&self) -> u64 {
        if self.locked { self.locked_entity_id } else { 0 }
    }

    /// Exact OpenXR head-space gaze direction latched when locking the current target (`None` if unlocked).
    pub fn locked_head_gaze(&self) -> Option<[f32; 3]> {
        if self.locked { self.locked_head_gaze } else { None }
    }

    /// Distance in game metres from the camera to the currently tracked locked entity point (`0.0` if unavailable).
    pub fn locked_target_distance(&self) -> f32 {
        if self.locked && self.last_locked_dist_m.is_finite() && self.last_locked_dist_m > 0.25 {
            self.last_locked_dist_m
        } else {
            0.0
        }
    }

    pub fn lock_transitions(&self) -> u64 {
        self.lock_transitions
    }

    /// Records the latest scanned `EntityID` from `scannerDetailsGameController.OnScannedObjectChanged`.
    /// If locked on a bare ray (clicked just before scan acquisition fired), adopts the newly acquired entity.
    pub fn note_scanned_entity(&mut self, entity_id: u64) {
        self.current_scanned_entity = entity_id;
        if self.locked && self.locked_entity_id == 0 && entity_id != 0 {
            self.locked_entity_id = entity_id;
            self.entity_aim_offset = None;
            self.tracked_world_point = None;
            self.last_locked_dist_m = 0.0;
            self.entity_missing_secs = 0.0;
        }
    }

    /// Toggles target lock on user click.
    /// Returns `Some(true)` on lock, `Some(false)` on unlock, or `None` if no live gaze ray is available to lock.
    pub fn toggle_lock(&mut self) -> Option<bool> {
        if self.locked {
            self.unlock();
            return Some(false);
        }
        if !self.has_live_ray {
            return None;
        }
        self.locked = true;
        self.locked_entity_id = self.current_scanned_entity;
        self.locked_world_dir = self.last_live_world_dir;
        self.locked_head_gaze = self.last_live_head_gaze;
        self.locked_cam_pos = self.last_live_cam_pos;
        self.entity_aim_offset = None;
        self.tracked_world_point = None;
        self.last_locked_dist_m = 0.0;
        self.entity_missing_secs = 0.0;
        self.lock_transitions = self.lock_transitions.wrapping_add(1);
        Some(true)
    }

    /// Clears target lock and returns to live eye-gaze mode.
    pub fn unlock(&mut self) {
        if self.locked {
            self.locked = false;
            self.lock_transitions = self.lock_transitions.wrapping_add(1);
        }
        self.locked_entity_id = 0;
        self.locked_head_gaze = None;
        self.entity_aim_offset = None;
        self.tracked_world_point = None;
        self.last_locked_dist_m = 0.0;
        self.entity_missing_secs = 0.0;
    }

    /// Called whenever the scanner closes or a blocking UI/menu opens.
    pub fn on_scanner_inactive(&mut self) {
        self.unlock();
        self.has_live_ray = false;
        self.last_live_head_gaze = None;
        self.current_scanned_entity = 0;
    }

    /// Updates the locked entity's live world position so walking NPCs or moving vehicles stay locked
    /// while the player looks away to read scan info. Returns `true` if still locked, `false` if auto-unlocked.
    pub fn update_entity_world_pos(&mut self, entity_id: u64, pos: Option<[f32; 3]>, dt: f64) -> bool {
        if !self.locked || self.locked_entity_id == 0 || self.locked_entity_id != entity_id {
            return self.locked;
        }
        if let Some(p) = pos.filter(|v| v.iter().all(|c| c.is_finite())) {
            self.entity_missing_secs = 0.0;
            let offset = *self.entity_aim_offset.get_or_insert_with(|| {
                let rel = [
                    p[0] - self.locked_cam_pos[0],
                    p[1] - self.locked_cam_pos[1],
                    p[2] - self.locked_cam_pos[2],
                ];
                let t = dot3(rel, self.locked_world_dir).clamp(MIN_LOCK_RAY_DIST_M, MAX_LOCK_RAY_DIST_M);
                let closest = [
                    self.locked_cam_pos[0] + t * self.locked_world_dir[0],
                    self.locked_cam_pos[1] + t * self.locked_world_dir[1],
                    self.locked_cam_pos[2] + t * self.locked_world_dir[2],
                ];
                let mut off = [closest[0] - p[0], closest[1] - p[1], closest[2] - p[2]];
                let len = sqrt_f32(dot3(off, off));
                if len.is_finite() && len > MAX_ENTITY_AIM_OFFSET_M {
                    let s = MAX_ENTITY_AIM_OFFSET_M / len;
                    off[0] *= s;
                    off[1] *= s;
                    off[2] *= s;
                } else if !len.is_finite() {
                    off = [0.0; 3];
                }
                off
            });
            self.tracked_world_point = Some([p[0] + offset[0], p[1] + offset[1], p[2] + offset[2]]);
            true
        } else {
            let step = if dt.is_finite() && dt > 0.0 { dt.min(0.25) } else { 0.0 };
            self.entity_missing_secs += step;
            if self.entity_missing_secs >= ENTITY_MISSING_UNLOCK_SECS {
                self.unlock();
                return false;
            }
            true
        }
    }

    /// Side-effect-free read of the active scanner targeting ray for secondary engine consumers
    /// (`TargetingUser_UpdateLookAtRay` / `GetLookAtObject`), keeping direct look-at raycasts
    /// aligned with `Hooked_WaTargetingUpdate` regardless of per-frame hook call order.
    pub fn peek_world_dir(
        &self,
        cam_pos: [f32; 3],
        cam_quat: [f32; 4],
        live_head_gaze: Option<[f32; 3]>,
    ) -> Option<[f32; 3]> {
        if !cam_pos.iter().all(|v| v.is_finite()) {
            return None;
        }
        let (_, cam_fwd, _) = camera_basis_from_quat(cam_quat)?;

        if self.locked {
            let locked_dir = self
                .tracked_world_point
                .and_then(|pt| {
                    let diff = [pt[0] - cam_pos[0], pt[1] - cam_pos[1], pt[2] - cam_pos[2]];
                    if dot3(diff, diff) > 0.0025 {
                        normalize3(diff)
                    } else {
                        None
                    }
                })
                .unwrap_or(self.locked_world_dir);
            if dot3(cam_fwd, locked_dir) >= OPPOSITE_DOT_LIMIT {
                return Some(locked_dir);
            }
        }

        let head_gaze = live_head_gaze?;
        head_gaze_to_world_dir(cam_quat, head_gaze)
    }

    /// Computes the world-space targeting ray for this frame while the scanner is active.
    ///
    /// - When locked: aims at the tracked entity's live world point (or the frozen lock ray fallback).
    ///   Auto-unlocks cleanly if the locked target falls directly behind the camera.
    /// - When unlocked: aims along `live_head_gaze` converted to world space, or returns `None` so
    ///   the caller falls back to standard head-tracked targeting (`center_head_gaze`).
    pub fn resolve_world_dir(
        &mut self,
        cam_pos: [f32; 3],
        cam_quat: [f32; 4],
        live_head_gaze: Option<[f32; 3]>,
    ) -> Option<[f32; 3]> {
        if !cam_pos.iter().all(|v| v.is_finite()) {
            return None;
        }
        let (_, cam_fwd, _) = camera_basis_from_quat(cam_quat)?;

        if self.locked {
            let mut dist_m = 0.0f32;
            let locked_dir = self
                .tracked_world_point
                .and_then(|pt| {
                    let diff = [pt[0] - cam_pos[0], pt[1] - cam_pos[1], pt[2] - cam_pos[2]];
                    let d2 = dot3(diff, diff);
                    if d2 > 0.0025 {
                        dist_m = sqrt_f32(d2);
                        normalize3(diff)
                    } else {
                        None
                    }
                })
                .unwrap_or(self.locked_world_dir);
            if dist_m > 0.25 {
                self.last_locked_dist_m = dist_m;
            }

            if dot3(cam_fwd, locked_dir) < OPPOSITE_DOT_LIMIT {
                self.unlock();
            } else {
                return Some(locked_dir);
            }
        }

        let head_gaze = live_head_gaze?;
        let world_dir = head_gaze_to_world_dir(cam_quat, head_gaze)?;
        self.last_live_cam_pos = cam_pos;
        self.last_live_world_dir = world_dir;
        self.last_live_head_gaze = normalize3(head_gaze);
        self.has_live_ray = true;
        Some(world_dir)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ID_Q: [f32; 4] = [0.0, 0.0, 0.0, 1.0];

    fn approx(a: f32, b: f32, eps: f32) {
        assert!((a - b).abs() <= eps, "expected {a} ~= {b} (eps={eps})");
    }

    #[test]
    fn head_gaze_maps_view_axes_to_cyberpunk_world() {
        let fwd = head_gaze_to_world_dir(ID_Q, [0.0, 0.0, -1.0]).unwrap();
        approx(fwd[0], 0.0, 1e-5);
        approx(fwd[1], 1.0, 1e-5);
        approx(fwd[2], 0.0, 1e-5);

        // 30 deg right (+X in OpenXR) -> (+0.5, +0.866, 0) in Cyberpunk
        let rad = 30.0_f32.to_radians();
        let right = head_gaze_to_world_dir(ID_Q, [rad.sin(), 0.0, -rad.cos()]).unwrap();
        approx(right[0], 0.5, 1e-5);
        approx(right[1], rad.cos(), 1e-5);
        approx(right[2], 0.0, 1e-5);

        // 30 deg up (+Y in OpenXR) -> (0, +0.866, +0.5) in Cyberpunk
        let up = head_gaze_to_world_dir(ID_Q, [0.0, rad.sin(), -rad.cos()]).unwrap();
        approx(up[0], 0.0, 1e-5);
        approx(up[1], rad.cos(), 1e-5);
        approx(up[2], 0.5, 1e-5);

        assert!(head_gaze_to_world_dir(ID_Q, [0.0, 0.0, 0.0]).is_none());
        assert!(head_gaze_to_world_dir(ID_Q, [0.0, 0.0, 0.5]).is_none());
        assert!(head_gaze_to_world_dir(ID_Q, [f32::NAN, 0.0, -1.0]).is_none());
    }

    #[test]
    fn head_gaze_respects_camera_yaw_rotation() {
        // Yaw +90 deg about +Z: forward (+Y) -> -X, right (+X) -> +Y.
        let half = 45.0_f32.to_radians();
        let yaw90 = [0.0, 0.0, half.sin(), half.cos()];
        let straight = head_gaze_to_world_dir(yaw90, [0.0, 0.0, -1.0]).unwrap();
        approx(straight[0], -1.0, 1e-5);
        approx(straight[1], 0.0, 1e-5);
        approx(straight[2], 0.0, 1e-5);

        let diag = head_gaze_to_world_dir(yaw90, [half.sin(), 0.0, -half.cos()]).unwrap();
        approx(diag[0], -half.cos(), 1e-5);
        approx(diag[1], half.sin(), 1e-5);
        approx(diag[2], 0.0, 1e-5);
    }

    #[test]
    fn lock_holds_world_ray_when_eyes_look_away_and_unlock_reengages_live_gaze() {
        let mut st = ScannerLockState::new();
        let cam = [0.0, 0.0, 1.7];
        let target_gaze = [0.2, 0.05, -0.9785];
        let live1 = st.resolve_world_dir(cam, ID_Q, Some(target_gaze)).unwrap();

        assert_eq!(st.toggle_lock(), Some(true));
        assert!(st.is_locked());

        // Eyes look far left to read the scanner data window
        let panel_gaze = [-0.6, 0.2, -0.7746];
        let while_locked = st.resolve_world_dir(cam, ID_Q, Some(panel_gaze)).unwrap();
        approx(while_locked[0], live1[0], 1e-5);
        approx(while_locked[1], live1[1], 1e-5);
        approx(while_locked[2], live1[2], 1e-5);

        // Unlock -> immediately re-engages live eye gaze
        assert_eq!(st.toggle_lock(), Some(false));
        assert!(!st.is_locked());
        let after_unlock = st.resolve_world_dir(cam, ID_Q, Some(panel_gaze)).unwrap();
        assert!(after_unlock[0] < -0.5, "expected live left gaze after unlock, got {after_unlock:?}");
    }

    #[test]
    fn entity_tracked_lock_follows_moving_npc_and_preserves_torso_offset() {
        let mut st = ScannerLockState::new();
        let cam = [0.0, 0.0, 1.7];
        let raw_dir = [0.0, 10.0, -0.4];
        let len = (100.0_f32 + 0.16).sqrt();
        let gaze = [raw_dir[0] / len, raw_dir[2] / len, -raw_dir[1] / len];

        st.note_scanned_entity(0xCAFE_BABE);
        let _ = st.resolve_world_dir(cam, ID_Q, Some(gaze)).unwrap();
        assert_eq!(st.toggle_lock(), Some(true));
        assert_eq!(st.locked_entity_id(), 0xCAFE_BABE);

        // First entity pos anchors torso offset (+1.3m above feet at z=0)
        assert!(st.update_entity_world_pos(0xCAFE_BABE, Some([0.0, 10.0, 0.0]), 0.016));

        // NPC walks 4m right while player looks far left to read scan details
        assert!(st.update_entity_world_pos(0xCAFE_BABE, Some([4.0, 10.0, 0.0]), 0.016));
        let tracked = st.resolve_world_dir(cam, ID_Q, Some([-0.5, 0.1, -0.86])).unwrap();
        let expected = normalize3([4.0, 10.0, 1.3 - 1.7]).unwrap();
        approx(tracked[0], expected[0], 0.02);
        approx(tracked[1], expected[1], 0.02);
        approx(tracked[2], expected[2], 0.02);

        // Entity missing > 0.35s -> auto-unlock
        assert!(st.update_entity_world_pos(0xCAFE_BABE, None, 0.20));
        assert!(st.is_locked());
        assert!(!st.update_entity_world_pos(0xCAFE_BABE, None, 0.20));
        assert!(!st.is_locked());
    }

    #[test]
    fn lock_adopts_entity_acquired_shortly_after_click_and_clears_on_scanner_close() {
        let mut st = ScannerLockState::new();
        let cam = [0.0, 0.0, 1.7];
        let _ = st.resolve_world_dir(cam, ID_Q, Some([0.0, 0.0, -1.0])).unwrap();
        assert_eq!(st.toggle_lock(), Some(true));
        assert_eq!(st.locked_entity_id(), 0);

        st.note_scanned_entity(0x1234);
        assert_eq!(st.locked_entity_id(), 0x1234);

        st.on_scanner_inactive();
        assert!(!st.is_locked());
        assert_eq!(st.locked_entity_id(), 0);
        assert_eq!(st.toggle_lock(), None);
    }

    #[test]
    fn locked_target_behind_camera_auto_unlocks_and_falls_back() {
        let mut st = ScannerLockState::new();
        let cam = [0.0, 0.0, 1.7];
        let _ = st.resolve_world_dir(cam, ID_Q, Some([0.0, 0.0, -1.0])).unwrap();
        assert_eq!(st.toggle_lock(), Some(true));

        let yaw180 = [0.0, 0.0, 1.0, 0.0];
        let resolved = st.resolve_world_dir(cam, yaw180, Some([0.0, 0.0, -1.0])).unwrap();
        assert!(!st.is_locked());
        approx(resolved[1], -1.0, 1e-5);
    }

    #[test]
    fn unavailable_eye_gaze_returns_none_for_head_tracking_fallback() {
        let mut st = ScannerLockState::new();
        assert!(st.resolve_world_dir([0.0, 0.0, 1.7], ID_Q, None).is_none());
        assert_eq!(st.toggle_lock(), None);
    }

    #[test]
    fn lock_input_a_button_preserves_mid_air_jump_and_suppresses_post_exit_release() {
        let mut inp = ScannerLockInput::default();
        assert_eq!(inp.step(false, LOCK_BTN_A, true, false, 100), ScannerLockStep { toggle: false, suppress_button: false });
        assert_eq!(inp.step(true, LOCK_BTN_A, true, false, 110), ScannerLockStep { toggle: false, suppress_button: true });
        assert_eq!(inp.step(true, LOCK_BTN_A, false, false, 150), ScannerLockStep { toggle: false, suppress_button: true });
        assert_eq!(inp.step(true, LOCK_BTN_A, true, false, 200), ScannerLockStep { toggle: true, suppress_button: true });
        assert_eq!(inp.step(false, LOCK_BTN_A, true, false, 220), ScannerLockStep { toggle: false, suppress_button: true });
        assert_eq!(inp.step(false, LOCK_BTN_A, false, false, 260), ScannerLockStep { toggle: false, suppress_button: false });
        assert_eq!(inp.step(false, LOCK_BTN_A, true, false, 300), ScannerLockStep { toggle: false, suppress_button: false });
    }

    #[test]
    fn lock_input_lt_tap_locks_while_lt_zoom_hold_does_not() {
        let mut inp = ScannerLockInput::default();
        assert_eq!(inp.step(true, LOCK_BTN_LT, false, false, 100), ScannerLockStep { toggle: false, suppress_button: false });
        assert_eq!(inp.step(true, LOCK_BTN_LT, true, false, 200), ScannerLockStep { toggle: false, suppress_button: false });
        assert_eq!(inp.step(true, LOCK_BTN_LT, false, false, 350), ScannerLockStep { toggle: true, suppress_button: false });
        // Hold LT + zoom stick moved -> no lock toggle on release
        assert_eq!(inp.step(true, LOCK_BTN_LT, true, false, 500), ScannerLockStep { toggle: false, suppress_button: false });
        assert_eq!(inp.step(true, LOCK_BTN_LT, true, true, 560), ScannerLockStep { toggle: false, suppress_button: false });
        assert_eq!(inp.step(true, LOCK_BTN_LT, false, false, 620), ScannerLockStep { toggle: false, suppress_button: false });
        // Long hold (> 280 ms) -> no lock toggle on release
        assert_eq!(inp.step(true, LOCK_BTN_LT, true, false, 1000), ScannerLockStep { toggle: false, suppress_button: false });
        assert_eq!(inp.step(true, LOCK_BTN_LT, false, false, 1400), ScannerLockStep { toggle: false, suppress_button: false });
    }

    #[test]
    fn lock_input_disabled_and_conflict_warnings_cover_all_options() {
        let mut inp = ScannerLockInput::default();
        assert_eq!(inp.step(true, LOCK_BTN_DISABLED, true, false, 100), ScannerLockStep { toggle: false, suppress_button: false });
        assert_eq!(inp.step(true, LOCK_BTN_DISABLED, false, false, 120), ScannerLockStep { toggle: false, suppress_button: false });

        assert_eq!(normalize_lock_button(99), DEFAULT_LOCK_BUTTON);
        assert_eq!(normalize_lock_button(-1), DEFAULT_LOCK_BUTTON);
        assert!(lock_button_conflict_warning(LOCK_BTN_A, true, false, true, true).is_none());
        assert!(lock_button_conflict_warning(LOCK_BTN_B, true, false, true, true).is_none());
        assert!(lock_button_conflict_warning(LOCK_BTN_DISABLED, true, false, true, true).is_none());
        assert!(lock_button_conflict_warning(LOCK_BTN_R3, false, false, true, true).unwrap().to_str().unwrap().contains("Tag Target"));
        assert!(lock_button_conflict_warning(LOCK_BTN_R3, false, true, true, true).unwrap().to_str().unwrap().contains("Switch Scanner Tab"));
        assert!(lock_button_conflict_warning(LOCK_BTN_RIGHT_GRIP, true, false, true, true).unwrap().to_str().unwrap().contains("Hold the gun by the grip"));
        assert!(lock_button_conflict_warning(LOCK_BTN_LT, false, false, true, true).unwrap().to_str().unwrap().contains("Scanner Zoom"));
        assert!(lock_button_conflict_warning(LOCK_BTN_RT, false, false, true, true).unwrap().to_str().unwrap().contains("firing weapons"));
    }

    #[test]
    fn peek_world_dir_holds_locked_target_when_head_sweeps_across_other_targets() {
        let mut st = ScannerLockState::new();
        let cam = [0.0, 0.0, 1.7];
        // Live gaze aimed 20 deg right onto target NPC/vehicle at (3.64, 10.0, 1.7)
        let rad = 20.0_f32.to_radians();
        let live = st.resolve_world_dir(cam, ID_Q, Some([rad.sin(), 0.0, -rad.cos()])).unwrap();
        st.note_scanned_entity(0xCAFE);
        assert_eq!(st.toggle_lock(), Some(true));
        // Vehicle world origin sits 3.2 m away from the hood point we looked at (within 4.0 m limit)
        assert!(st.update_entity_world_pos(0xCAFE, Some([0.44, 10.0, 1.7]), 0.016));

        // Turn head 45 deg left over another NPC/vehicle; peek_world_dir (used by TargetingUser_UpdateLookAtRay)
        // must still return the locked target direction and must NOT mutate or drop lock.
        let half_left = 22.5_f32.to_radians();
        let yaw_left45 = [0.0, 0.0, half_left.sin(), half_left.cos()];
        let peeked = st.peek_world_dir(cam, yaw_left45, Some([0.0, 0.0, -1.0])).unwrap();
        approx(peeked[0], live[0], 1e-3);
        approx(peeked[1], live[1], 1e-3);
        approx(peeked[2], live[2], 1e-3);
        assert!(st.is_locked());
    }

    #[test]
    fn gaze_to_reticle_translation_projects_angles_scale_and_clamps() {
        // Straight ahead with gaze_y = 0 -> reticle at (0, 0)
        let center = gaze_to_reticle_translation([0.0, 0.0, -1.0], 0.0, 65.4, 2076.5, [0.75, 0.75], [1500.0, 840.0]).unwrap();
        approx(center[0], 0.0, 1e-3);
        approx(center[1], 0.0, 1e-3);

        // 15 deg right, horizontal, gaze_y = 0, panel_fov = 65.4 deg, half_h = 2076.5, overlay scale = 0.75
        let rad15 = 15.0_f32.to_radians();
        let expected_tx = (rad15.tan() / (32.7_f32.to_radians().tan())) * 2076.5 / 0.75;
        let right = gaze_to_reticle_translation([rad15.sin(), 0.0, -rad15.cos()], 0.0, 65.4, 2076.5, [0.75, 0.75], [1500.0, 840.0]).unwrap();
        approx(right[0], expected_tx, 0.25);
        approx(right[1], 0.0, 1e-3);

        // Looking straight horizontal when panel centre is pitched down by gaze_y = -0.1 -> reticle shifts UP (-Y in ink)
        let expected_ty = -((0.0 - (-0.1)) / (32.7_f32.to_radians().tan())) * 2076.5 / 0.75;
        let up = gaze_to_reticle_translation([0.0, 0.0, -1.0], -0.1, 65.4, 2076.5, [0.75, 0.75], [1500.0, 840.0]).unwrap();
        approx(up[0], 0.0, 1e-3);
        approx(up[1], expected_ty, 0.25);
        assert!(up[1] < 0.0);

        // Extreme gaze clamps cleanly inside overlay bounds
        let extreme = gaze_to_reticle_translation([0.85, -0.5, -0.2], 0.0, 65.4, 2076.5, [0.75, 0.75], [1500.0, 840.0]).unwrap();
        approx(extreme[0], 1500.0, 1e-3);
        approx(extreme[1], 840.0, 1e-3);

        // Invalid / behind gaze returns None
        assert!(gaze_to_reticle_translation([0.0, 0.0, 0.5], 0.0, 65.4, 2076.5, [0.75, 0.75], [1500.0, 840.0]).is_none());
        assert!(gaze_to_reticle_translation([f32::NAN, 0.0, -1.0], 0.0, 65.4, 2076.5, [0.75, 0.75], [1500.0, 840.0]).is_none());
    }

    #[test]
    fn published_locked_flag_round_trips() {
        publish_locked(false);
        assert!(!is_published_locked());
        publish_locked(true);
        assert!(is_published_locked());
        publish_locked(false);
        assert!(!is_published_locked());
    }

    #[test]
    fn target_distance_tracks_locked_entity_and_publishes_cleanly() {
        publish_target_distance(0.0);
        assert_eq!(published_target_distance(), 0.0);
        publish_target_distance(14.5);
        approx(published_target_distance(), 14.5, 1e-4);
        publish_target_distance(f32::NAN);
        assert_eq!(published_target_distance(), 0.0);

        let mut st = ScannerLockState::new();
        let cam = [0.0, 0.0, 1.7];
        let _ = st.resolve_world_dir(cam, ID_Q, Some([0.0, 0.0, -1.0])).unwrap();
        st.note_scanned_entity(0xBEEF);
        assert_eq!(st.toggle_lock(), Some(true));
        assert_eq!(st.locked_target_distance(), 0.0);
        assert!(st.update_entity_world_pos(0xBEEF, Some([0.0, 12.0, 0.7]), 0.016));
        let _ = st.resolve_world_dir(cam, ID_Q, Some([0.0, 0.0, -1.0])).unwrap();
        approx(st.locked_target_distance(), 12.0, 0.05);
        st.unlock();
        assert_eq!(st.locked_target_distance(), 0.0);
    }

    #[test]
    fn gaze_dir_publishers_and_active_flag_round_trip() {
        publish_scanner_gaze_active(false);
        assert!(!is_scanner_gaze_active());
        publish_scanner_gaze_active(true);
        assert!(is_scanner_gaze_active());
        publish_scanner_gaze_active(false);

        publish_locked_head_gaze(None);
        assert!(published_locked_head_gaze().is_none());
        let side = [0.4, 0.1, -0.911];
        publish_locked_head_gaze(Some(side));
        let got = published_locked_head_gaze().unwrap();
        let expected = normalize3(side).unwrap();
        approx(got[0], expected[0], 1e-5);
        approx(got[1], expected[1], 1e-5);
        approx(got[2], expected[2], 1e-5);
        publish_locked_head_gaze(Some([f32::NAN, 0.0, -1.0]));
        assert!(published_locked_head_gaze().is_none());

        publish_panel_gaze(Some([-0.3, 0.05, -0.952]));
        let pg = published_panel_gaze().unwrap();
        let pg_exp = normalize3([-0.3, 0.05, -0.952]).unwrap();
        approx(pg[0], pg_exp[0], 1e-5);
        approx(pg[1], pg_exp[1], 1e-5);
        approx(pg[2], pg_exp[2], 1e-5);
        publish_panel_gaze(None);
        assert!(published_panel_gaze().is_none());
    }

    #[test]
    fn locked_head_gaze_captures_at_lock_holds_on_look_away_and_clears_on_unlock() {
        let mut st = ScannerLockState::new();
        let cam = [0.0, 0.0, 1.7];
        let sidewalk_gaze = [0.45, -0.05, -0.8916];
        let expected = normalize3(sidewalk_gaze).unwrap();
        let _ = st.resolve_world_dir(cam, ID_Q, Some(sidewalk_gaze)).unwrap();
        assert!(st.locked_head_gaze().is_none());

        assert_eq!(st.toggle_lock(), Some(true));
        let latched = st.locked_head_gaze().unwrap();
        approx(latched[0], expected[0], 1e-5);
        approx(latched[1], expected[1], 1e-5);
        approx(latched[2], expected[2], 1e-5);

        // Looking elsewhere while locked must not alter latched locked_head_gaze
        let _ = st.resolve_world_dir(cam, ID_Q, Some([-0.5, 0.2, -0.84])).unwrap();
        let still = st.locked_head_gaze().unwrap();
        approx(still[0], expected[0], 1e-5);
        approx(still[1], expected[1], 1e-5);
        approx(still[2], expected[2], 1e-5);

        assert_eq!(st.toggle_lock(), Some(false));
        assert!(st.locked_head_gaze().is_none());
    }

    #[test]
    fn gaze_relative_to_panel_centers_when_aligned_and_projects_residual() {
        let panel_dir = [0.42, -0.05, -0.906];
        // Live gaze aligned with off-center sidewalk panel -> reticle dead center (0, 0)
        let aligned =
            gaze_relative_to_panel_translation(panel_dir, panel_dir, 65.4, 2076.5, [0.75, 0.75], [1500.0, 840.0])
                .unwrap();
        approx(aligned[0], 0.0, 1e-3);
        approx(aligned[1], 0.0, 1e-3);

        // Live gaze leads panel to the right -> positive tx residual
        let further_right = [0.55, -0.05, -0.834];
        let lead = gaze_relative_to_panel_translation(
            further_right,
            panel_dir,
            65.4,
            2076.5,
            [0.75, 0.75],
            [1500.0, 840.0],
        )
        .unwrap();
        assert!(lead[0] > 50.0, "expected positive right residual, got {lead:?}");
        approx(lead[1], 0.0, 15.0);

        // Invalid / behind panel dir -> None
        assert!(gaze_relative_to_panel_translation(
            [0.0, 0.0, -1.0],
            [0.0, 0.0, 0.5],
            65.4,
            2076.5,
            [0.75, 0.75],
            [1500.0, 840.0],
        )
        .is_none());
    }
}
