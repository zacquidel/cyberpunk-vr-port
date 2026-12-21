//! Pure-Rust eye-tracked Kiroshi scanner targeting math, target-lock state machine,
//! configurable lock-button input state machine, and settings conflict detection.
//!
//! Shared between `cvr-render` (VR Settings UI, INI persistence, conflict warnings) and
//! `cvr-rig` (`Hooked_WaTargetingUpdate` targeting ray and `xinput.rs` button handling)
//! so both crates use one canonical definition and all domain logic runs in unit tests.

use core::ffi::CStr;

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

/// Maximum entity-relative aim offset (metres) stored when locking onto a scanned entity, preventing
/// degenerate offsets if an entity's world origin sits far from its visual mesh.
const MAX_ENTITY_AIM_OFFSET_M: f32 = 2.5;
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
    locked_cam_pos: [f32; 3],
    entity_aim_offset: Option<[f32; 3]>,
    tracked_world_point: Option<[f32; 3]>,
    entity_missing_secs: f64,
    last_live_cam_pos: [f32; 3],
    last_live_world_dir: [f32; 3],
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
            locked_cam_pos: [0.0; 3],
            entity_aim_offset: None,
            tracked_world_point: None,
            entity_missing_secs: 0.0,
            last_live_cam_pos: [0.0; 3],
            last_live_world_dir: [0.0, 1.0, 0.0],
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
        self.locked_cam_pos = self.last_live_cam_pos;
        self.entity_aim_offset = None;
        self.tracked_world_point = None;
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
        self.entity_aim_offset = None;
        self.tracked_world_point = None;
        self.entity_missing_secs = 0.0;
    }

    /// Called whenever the scanner closes or a blocking UI/menu opens.
    pub fn on_scanner_inactive(&mut self) {
        self.unlock();
        self.has_live_ray = false;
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
}
