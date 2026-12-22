//! Pure math, 5-point least-squares solver, and wizard state machine for in-game VR eye-tracking calibration.
//!
//! OpenXR `XR_EXT_eye_gaze_interaction` publishes a head-space (`VIEW`) unit gaze ray `[x, y, z]` (`+X` right,
//! `+Y` up, `-Z` forward). Per-headset fit, nose bridge position, and runtime drivers (e.g. PSVR2Toolkit) can
//! introduce systematic pitch/yaw bias and gain error. Calibrating in spherical `(yaw, pitch)` degrees with
//! independent offset + scale (`cal = raw * scale + offset`) is well-conditioned on a 5-point cross, directly
//! tunable with manual sliders, and guaranteed to output a forward-facing unit vector.

/// Maximum allowed manual or solved angular offset (degrees) on each axis.
pub const OFFSET_MAX_DEG: f32 = 25.0;
/// Allowed angular gain range on each axis.
pub const SCALE_MIN: f32 = 0.50;
pub const SCALE_MAX: f32 = 1.80;
/// Maximum calibrated output angle (degrees) to keep gaze rays strictly forward-facing (`dz < -0.06`).
pub const MAX_OUTPUT_ANGLE_DEG: f32 = 75.0;

/// Number of calibration targets in the 5-point cross wizard.
pub const NUM_TARGETS: usize = 5;

/// Head-space calibration target angles `[yaw_deg, pitch_deg]` (`+yaw` right, `+pitch` up):
/// Center, Up, Down, Left, Right — comfortable angles well inside the clear optical sweet spot.
pub const TARGETS_DEG: [[f32; 2]; NUM_TARGETS] = [
    [0.0, 0.0],
    [0.0, 12.0],
    [0.0, -12.0],
    [-15.0, 0.0],
    [15.0, 0.0],
];

/// Human-readable target labels matching `TARGETS_DEG`.
pub const TARGET_LABELS: [&str; NUM_TARGETS] = ["Center", "Up", "Down", "Left", "Right"];

/// Grace period after presenting a target before recording samples (allows eye saccade to settle).
pub const SETTLE_US: u64 = 400_000;
/// Valid gaze accumulation duration per target.
pub const COLLECT_US: u64 = 1_100_000;
/// Minimum valid samples required per target before advancing.
pub const MIN_SAMPLES_PER_POINT: usize = 12;
/// Maximum stored samples per target (trimmed mean uses middle 60%).
pub const MAX_SAMPLES_PER_POINT: usize = 120;
/// Duration of the post-solve live verification phase before auto-closing.
pub const VERIFY_US: u64 = 4_000_000;
/// Maximum time without advancing a step before auto-cancelling.
pub const IDLE_TIMEOUT_US: u64 = 60_000_000;

/// Persisted eye-gaze calibration parameters (`vrport.ini`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Calibration {
    pub enabled: bool,
    pub yaw_offset_deg: f32,
    pub pitch_offset_deg: f32,
    pub scale_x: f32,
    pub scale_y: f32,
}

impl Calibration {
    pub const IDENTITY: Self = Self {
        enabled: true,
        yaw_offset_deg: 0.0,
        pitch_offset_deg: 0.0,
        scale_x: 1.0,
        scale_y: 1.0,
    };

    /// Clamps every field into its valid finite range.
    pub fn normalized(mut self) -> Self {
        self.yaw_offset_deg = if self.yaw_offset_deg.is_finite() {
            self.yaw_offset_deg.clamp(-OFFSET_MAX_DEG, OFFSET_MAX_DEG)
        } else {
            0.0
        };
        self.pitch_offset_deg = if self.pitch_offset_deg.is_finite() {
            self.pitch_offset_deg.clamp(-OFFSET_MAX_DEG, OFFSET_MAX_DEG)
        } else {
            0.0
        };
        self.scale_x = if self.scale_x.is_finite() {
            self.scale_x.clamp(SCALE_MIN, SCALE_MAX)
        } else {
            1.0
        };
        self.scale_y = if self.scale_y.is_finite() {
            self.scale_y.clamp(SCALE_MIN, SCALE_MAX)
        } else {
            1.0
        };
        self
    }

    /// True when calibration is disabled or effectively the identity transform (no-op fast path).
    pub fn is_identity(self) -> bool {
        !self.enabled
            || (self.yaw_offset_deg.abs() < 1e-4
                && self.pitch_offset_deg.abs() < 1e-4
                && (self.scale_x - 1.0).abs() < 1e-4
                && (self.scale_y - 1.0).abs() < 1e-4)
    }

    /// True when any non-identity offset or scale is stored (even if temporarily toggled off).
    pub fn has_custom_values(self) -> bool {
        self.yaw_offset_deg.abs() >= 1e-3
            || self.pitch_offset_deg.abs() >= 1e-3
            || (self.scale_x - 1.0).abs() >= 1e-3
            || (self.scale_y - 1.0).abs() >= 1e-3
    }

    /// Applies calibration to spherical `[yaw_deg, pitch_deg]`.
    pub fn apply_angles_deg(self, raw: [f32; 2]) -> [f32; 2] {
        let c = self.normalized();
        if c.is_identity() {
            return raw;
        }
        let yaw = (raw[0] * c.scale_x + c.yaw_offset_deg).clamp(-MAX_OUTPUT_ANGLE_DEG, MAX_OUTPUT_ANGLE_DEG);
        let pitch = (raw[1] * c.scale_y + c.pitch_offset_deg).clamp(-MAX_OUTPUT_ANGLE_DEG, MAX_OUTPUT_ANGLE_DEG);
        [yaw, pitch]
    }

    /// Applies calibration to a head-space (`VIEW`) gaze direction vector `[x, y, z]`.
    /// Returns `raw_dir` unchanged when calibration is identity or when `raw_dir` is degenerate.
    pub fn apply_dir(self, raw_dir: [f32; 3]) -> [f32; 3] {
        let c = self.normalized();
        if c.is_identity() {
            return raw_dir;
        }
        let Some(raw_ang) = dir_to_angles_deg(raw_dir) else {
            return raw_dir;
        };
        let cal_ang = c.apply_angles_deg(raw_ang);
        angles_deg_to_dir(cal_ang[0], cal_ang[1])
    }
}

impl Default for Calibration {
    fn default() -> Self {
        Self::IDENTITY
    }
}

/// Converts a head-space gaze direction `[x, y, z]` (`dz < -0.1`) to `[yaw_deg, pitch_deg]`.
pub fn dir_to_angles_deg(dir: [f32; 3]) -> Option<[f32; 2]> {
    if !dir[0].is_finite() || !dir[1].is_finite() || !dir[2].is_finite() {
        return None;
    }
    let len_sq = dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2];
    if !len_sq.is_finite() || len_sq <= 1e-10 {
        return None;
    }
    let inv = 1.0 / len_sq.sqrt();
    let (x, y, z) = (dir[0] * inv, dir[1] * inv, dir[2] * inv);
    if z >= -0.1 {
        return None;
    }
    let yaw = x.atan2(-z).to_degrees();
    let pitch = y.atan2(x.hypot(-z)).to_degrees();
    (yaw.is_finite() && pitch.is_finite()).then_some([yaw, pitch])
}

/// Converts `[yaw_deg, pitch_deg]` (`+yaw` right, `+pitch` up) to a head-space unit vector `[x, y, z]`.
pub fn angles_deg_to_dir(yaw_deg: f32, pitch_deg: f32) -> [f32; 3] {
    let yaw = yaw_deg.to_radians();
    let pitch = pitch_deg.to_radians();
    let cp = pitch.cos();
    [cp * yaw.sin(), pitch.sin(), -cp * yaw.cos()]
}

/// Returns the head-space unit direction for calibration target `index` (`0..NUM_TARGETS`).
pub fn target_dir(index: usize) -> [f32; 3] {
    let [yaw, pitch] = TARGETS_DEG[index.min(NUM_TARGETS - 1)];
    angles_deg_to_dir(yaw, pitch)
}

/// Computes a robust 20%-trimmed mean (discarding the lowest 20% and highest 20% of finite values).
pub fn trimmed_mean(values: &[f32]) -> Option<f32> {
    let mut buf: Vec<f32> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if buf.is_empty() {
        return None;
    }
    buf.sort_by(|a, b| a.total_cmp(b));
    let trim = buf.len() / 5;
    let slice = &buf[trim..buf.len() - trim];
    if slice.is_empty() {
        return Some(buf[buf.len() / 2]);
    }
    let sum: f32 = slice.iter().sum();
    Some(sum / slice.len() as f32)
}

/// Result of a successful 5-point calibration solve.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SolveResult {
    pub calibration: Calibration,
    pub rms_error_deg: f32,
    pub max_error_deg: f32,
}

/// Reason a 5-point solve was rejected instead of overwriting calibration with bad data.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SolveError {
    NonFiniteInput,
    DegenerateSpread,
    InvertedAxis,
}

impl SolveError {
    pub fn message(self) -> &'static str {
        match self {
            SolveError::NonFiniteInput => "Calibration failed: invalid gaze samples",
            SolveError::DegenerateSpread => "Calibration failed: gaze did not move across targets",
            SolveError::InvertedAxis => "Calibration failed: gaze moved opposite to targets",
        }
    }
}

fn solve_axis(raw: &[f32; NUM_TARGETS], target: &[f32; NUM_TARGETS]) -> Result<(f32, f32), SolveError> {
    let n = NUM_TARGETS as f32;
    let mut sum_r = 0.0f32;
    let mut sum_t = 0.0f32;
    for i in 0..NUM_TARGETS {
        if !raw[i].is_finite() || !target[i].is_finite() {
            return Err(SolveError::NonFiniteInput);
        }
        sum_r += raw[i];
        sum_t += target[i];
    }
    let mean_r = sum_r / n;
    let mean_t = sum_t / n;

    let mut var_r = 0.0f32;
    let mut cov = 0.0f32;
    for i in 0..NUM_TARGETS {
        let dr = raw[i] - mean_r;
        let dt = target[i] - mean_t;
        var_r += dr * dr;
        cov += dr * dt;
    }

    // With ±15 deg horizontal and ±12 deg vertical targets, true gaze variance is >= 288 deg^2.
    // Reject if variance is tiny (user stared straight ahead or tracker was frozen).
    if var_r < 8.0 {
        return Err(SolveError::DegenerateSpread);
    }
    if cov <= 0.0 {
        return Err(SolveError::InvertedAxis);
    }

    let scale = (cov / var_r).clamp(SCALE_MIN, SCALE_MAX);
    let offset = (mean_t - scale * mean_r).clamp(-OFFSET_MAX_DEG, OFFSET_MAX_DEG);
    Ok((offset, scale))
}

/// Solves independent `(offset, scale)` on yaw and pitch from the 5 aggregated raw `[yaw_deg, pitch_deg]` points.
pub fn solve_five_point(raw_angles_deg: &[[f32; 2]; NUM_TARGETS]) -> Result<SolveResult, SolveError> {
    let raw_x = [
        raw_angles_deg[0][0],
        raw_angles_deg[1][0],
        raw_angles_deg[2][0],
        raw_angles_deg[3][0],
        raw_angles_deg[4][0],
    ];
    let raw_y = [
        raw_angles_deg[0][1],
        raw_angles_deg[1][1],
        raw_angles_deg[2][1],
        raw_angles_deg[3][1],
        raw_angles_deg[4][1],
    ];
    let tgt_x = [
        TARGETS_DEG[0][0],
        TARGETS_DEG[1][0],
        TARGETS_DEG[2][0],
        TARGETS_DEG[3][0],
        TARGETS_DEG[4][0],
    ];
    let tgt_y = [
        TARGETS_DEG[0][1],
        TARGETS_DEG[1][1],
        TARGETS_DEG[2][1],
        TARGETS_DEG[3][1],
        TARGETS_DEG[4][1],
    ];

    let (yaw_offset_deg, scale_x) = solve_axis(&raw_x, &tgt_x)?;
    let (pitch_offset_deg, scale_y) = solve_axis(&raw_y, &tgt_y)?;

    let cal = Calibration {
        enabled: true,
        yaw_offset_deg,
        pitch_offset_deg,
        scale_x,
        scale_y,
    }
    .normalized();

    let mut sq_err_sum = 0.0f32;
    let mut max_err = 0.0f32;
    for i in 0..NUM_TARGETS {
        let pred = cal.apply_angles_deg(raw_angles_deg[i]);
        let ex = pred[0] - TARGETS_DEG[i][0];
        let ey = pred[1] - TARGETS_DEG[i][1];
        let e = ex.hypot(ey);
        sq_err_sum += e * e;
        if e > max_err {
            max_err = e;
        }
    }
    let rms_error_deg = (sq_err_sum / NUM_TARGETS as f32).sqrt();

    Ok(SolveResult {
        calibration: cal,
        rms_error_deg,
        max_error_deg: max_err,
    })
}

/// Wizard lifecycle stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Idle,
    Collecting { target_index: usize },
    Verify,
    Failed,
}

/// Event emitted by `Wizard::tick`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum WizardEvent {
    None,
    Solved(SolveResult),
    Finished,
    Cancelled,
    Failed(SolveError),
}

/// Pure state machine driving the 5-point in-VR eye-tracking calibration wizard.
#[derive(Clone, Debug)]
pub struct Wizard {
    stage: Stage,
    stage_start_us: u64,
    last_progress_us: u64,
    last_tick_us: u64,
    accum_valid_us: u64,
    tracking_lost: bool,
    trigger_armed: bool,
    samples_yaw: Vec<f32>,
    samples_pitch: Vec<f32>,
    captured: [[f32; 2]; NUM_TARGETS],
    last_result: Option<SolveResult>,
    last_error: Option<SolveError>,
}

impl Default for Wizard {
    fn default() -> Self {
        Self::new()
    }
}

impl Wizard {
    pub const fn new() -> Self {
        Self {
            stage: Stage::Idle,
            stage_start_us: 0,
            last_progress_us: 0,
            last_tick_us: 0,
            accum_valid_us: 0,
            tracking_lost: false,
            trigger_armed: false,
            samples_yaw: Vec::new(),
            samples_pitch: Vec::new(),
            captured: [[0.0; 2]; NUM_TARGETS],
            last_result: None,
            last_error: None,
        }
    }

    pub fn is_active(&self) -> bool {
        !matches!(self.stage, Stage::Idle)
    }

    pub fn stage(&self) -> Stage {
        self.stage
    }

    pub fn tracking_lost(&self) -> bool {
        self.tracking_lost
    }

    pub fn last_result(&self) -> Option<SolveResult> {
        self.last_result
    }

    pub fn last_error(&self) -> Option<SolveError> {
        self.last_error
    }

    /// True during the initial settle grace window for the current target.
    pub fn is_settling(&self, now_us: u64) -> bool {
        matches!(self.stage, Stage::Collecting { .. })
            && now_us.saturating_sub(self.stage_start_us) < SETTLE_US
    }

    /// Collection progress in `0.0..=1.0` for the current target.
    pub fn progress(&self) -> f32 {
        match self.stage {
            Stage::Collecting { .. } => {
                let time_p = (self.accum_valid_us as f32 / COLLECT_US as f32).clamp(0.0, 1.0);
                let count_p = (self.samples_yaw.len() as f32 / MIN_SAMPLES_PER_POINT as f32).clamp(0.0, 1.0);
                time_p.min(count_p)
            }
            Stage::Verify => 1.0,
            _ => 0.0,
        }
    }

    /// Starts (or restarts) the 5-point wizard from Target 0 (Center).
    pub fn start(&mut self, now_us: u64) {
        self.stage = Stage::Collecting { target_index: 0 };
        self.stage_start_us = now_us;
        self.last_progress_us = now_us;
        self.last_tick_us = now_us;
        self.accum_valid_us = 0;
        self.tracking_lost = false;
        self.trigger_armed = false;
        self.samples_yaw.clear();
        self.samples_pitch.clear();
        self.captured = [[0.0; 2]; NUM_TARGETS];
        self.last_error = None;
    }

    /// Cancels an active wizard immediately.
    pub fn cancel(&mut self) {
        self.stage = Stage::Idle;
        self.samples_yaw.clear();
        self.samples_pitch.clear();
        self.accum_valid_us = 0;
        self.tracking_lost = false;
    }

    /// Advances the wizard by one frame.
    ///
    /// - `raw_dir`: raw (uncalibrated) OpenXR head-space gaze direction.
    /// - `both_triggers`: true when both controller triggers are pulled (cancels during collection, or finishes early during Verify).
    /// - `any_trigger`: true when either trigger is pulled (finishes Verify early).
    pub fn tick(
        &mut self,
        now_us: u64,
        sample_valid: bool,
        raw_dir: [f32; 3],
        both_triggers: bool,
        any_trigger: bool,
    ) -> WizardEvent {
        if !self.is_active() {
            return WizardEvent::None;
        }

        let dt_us = if self.last_tick_us > 0 && now_us > self.last_tick_us {
            (now_us - self.last_tick_us).min(100_000)
        } else {
            0
        };
        self.last_tick_us = self.last_tick_us.max(now_us);

        // Require trigger release before accepting a trigger press (prevents the menu click from immediately cancelling).
        if !self.trigger_armed {
            if !any_trigger {
                self.trigger_armed = true;
            }
        } else {
            match self.stage {
                Stage::Collecting { .. } if both_triggers => {
                    self.cancel();
                    return WizardEvent::Cancelled;
                }
                Stage::Verify | Stage::Failed if any_trigger => {
                    self.cancel();
                    return WizardEvent::Finished;
                }
                _ => {}
            }
        }

        // Timeout guard so a stalled wizard never traps inputs indefinitely.
        if now_us.saturating_sub(self.last_progress_us) > IDLE_TIMEOUT_US {
            self.cancel();
            return WizardEvent::Cancelled;
        }

        match self.stage {
            Stage::Idle => WizardEvent::None,
            Stage::Verify => {
                if now_us.saturating_sub(self.stage_start_us) >= VERIFY_US {
                    self.cancel();
                    WizardEvent::Finished
                } else {
                    WizardEvent::None
                }
            }
            Stage::Failed => {
                if now_us.saturating_sub(self.stage_start_us) >= 3_000_000 {
                    self.cancel();
                    WizardEvent::Finished
                } else {
                    WizardEvent::None
                }
            }
            Stage::Collecting { target_index } => {
                if now_us.saturating_sub(self.stage_start_us) < SETTLE_US {
                    self.tracking_lost = !sample_valid;
                    return WizardEvent::None;
                }

                let raw_ang = if sample_valid { dir_to_angles_deg(raw_dir) } else { None };
                let Some([yaw, pitch]) = raw_ang else {
                    self.tracking_lost = true;
                    return WizardEvent::None;
                };
                self.tracking_lost = false;
                self.accum_valid_us = self.accum_valid_us.saturating_add(dt_us);
                if self.samples_yaw.len() < MAX_SAMPLES_PER_POINT {
                    self.samples_yaw.push(yaw);
                    self.samples_pitch.push(pitch);
                }

                if self.accum_valid_us < COLLECT_US || self.samples_yaw.len() < MIN_SAMPLES_PER_POINT {
                    return WizardEvent::None;
                }

                let mean_yaw = trimmed_mean(&self.samples_yaw).unwrap_or(0.0);
                let mean_pitch = trimmed_mean(&self.samples_pitch).unwrap_or(0.0);
                self.captured[target_index] = [mean_yaw, mean_pitch];
                self.samples_yaw.clear();
                self.samples_pitch.clear();
                self.accum_valid_us = 0;
                self.last_progress_us = now_us;

                let next = target_index + 1;
                if next < NUM_TARGETS {
                    self.stage = Stage::Collecting { target_index: next };
                    self.stage_start_us = now_us;
                    WizardEvent::None
                } else {
                    match solve_five_point(&self.captured) {
                        Ok(result) => {
                            self.last_result = Some(result);
                            self.last_error = None;
                            self.stage = Stage::Verify;
                            self.stage_start_us = now_us;
                            self.trigger_armed = false;
                            WizardEvent::Solved(result)
                        }
                        Err(err) => {
                            self.last_error = Some(err);
                            self.stage = Stage::Failed;
                            self.stage_start_us = now_us;
                            self.trigger_armed = false;
                            WizardEvent::Failed(err)
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_is_exact_passthrough() {
        let cal = Calibration::IDENTITY;
        assert!(cal.is_identity());
        assert!(!cal.has_custom_values());
        let raw = [0.1234, -0.2345, -0.9642];
        assert_eq!(cal.apply_dir(raw), raw);

        let disabled = Calibration {
            enabled: false,
            yaw_offset_deg: 5.0,
            pitch_offset_deg: -7.0,
            scale_x: 1.2,
            scale_y: 0.9,
        };
        assert!(disabled.is_identity());
        assert!(disabled.has_custom_values());
        assert_eq!(disabled.apply_dir(raw), raw);
    }

    #[test]
    fn angles_round_trip_with_dir() {
        for &[yaw, pitch] in &TARGETS_DEG {
            let dir = angles_deg_to_dir(yaw, pitch);
            let len = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
            assert!((len - 1.0).abs() < 1e-6);
            let back = dir_to_angles_deg(dir).unwrap();
            assert!((back[0] - yaw).abs() < 1e-4, "yaw mismatch: {} vs {}", back[0], yaw);
            assert!((back[1] - pitch).abs() < 1e-4, "pitch mismatch: {} vs {}", back[1], pitch);
        }
    }

    #[test]
    fn solve_recovers_psvr2_upward_bias_and_gain() {
        // Simulate PSVR2Toolkit raw gaze with +6.5 deg upward elevation bias, -1.5 deg yaw bias,
        // 0.92x vertical gain, and 1.05x horizontal gain:
        // raw_x = (tgt_x - true_off_x) / true_sx, raw_y = (tgt_y - true_off_y) / true_sy
        let true_off_x = 1.5_f32;
        let true_off_y = -6.5_f32;
        let true_sx = 1.05_f32;
        let true_sy = 0.92_f32;

        let mut raw = [[0.0f32; 2]; NUM_TARGETS];
        for i in 0..NUM_TARGETS {
            raw[i][0] = (TARGETS_DEG[i][0] - true_off_x) / true_sx;
            raw[i][1] = (TARGETS_DEG[i][1] - true_off_y) / true_sy;
        }

        let res = solve_five_point(&raw).expect("solve should succeed");
        assert!((res.calibration.yaw_offset_deg - true_off_x).abs() < 1e-3);
        assert!((res.calibration.pitch_offset_deg - true_off_y).abs() < 1e-3);
        assert!((res.calibration.scale_x - true_sx).abs() < 1e-3);
        assert!((res.calibration.scale_y - true_sy).abs() < 1e-3);
        assert!(res.rms_error_deg < 1e-3);

        // Verify applying calibration to a raw center gaze recovers straight ahead [0, 0, -1]
        let raw_center_dir = angles_deg_to_dir(raw[0][0], raw[0][1]);
        let cal_center_dir = res.calibration.apply_dir(raw_center_dir);
        assert!(cal_center_dir[0].abs() < 1e-4);
        assert!(cal_center_dir[1].abs() < 1e-4);
        assert!((cal_center_dir[2] + 1.0).abs() < 1e-4);
    }

    #[test]
    fn solve_rejects_frozen_or_inverted_gaze() {
        let frozen = [[2.0, 5.0]; NUM_TARGETS];
        assert_eq!(solve_five_point(&frozen), Err(SolveError::DegenerateSpread));

        let mut inverted = TARGETS_DEG;
        for p in &mut inverted {
            p[1] = -p[1];
        }
        assert_eq!(solve_five_point(&inverted), Err(SolveError::InvertedAxis));
    }

    #[test]
    fn trimmed_mean_rejects_blink_and_saccade_outliers() {
        let mut samples = vec![5.0; 20];
        samples[0] = -40.0; // outlier
        samples[1] = 35.0;  // outlier
        samples[2] = 45.0;  // outlier
        let m = trimmed_mean(&samples).unwrap();
        assert!((m - 5.0).abs() < 1e-5, "outliers leaked into trimmed mean: {m}");
    }

    #[test]
    fn wizard_completes_five_targets_and_verifies() {
        let mut w = Wizard::new();
        let mut t = 1_000_000u64;
        w.start(t);
        assert_eq!(w.stage(), Stage::Collecting { target_index: 0 });

        let bias_pitch = 5.5_f32; // raw reads 5.5 deg too high
        let mut solved = None;

        for idx in 0..NUM_TARGETS {
            assert_eq!(w.stage(), Stage::Collecting { target_index: idx });
            let [tx, ty] = TARGETS_DEG[idx];
            let raw_dir = angles_deg_to_dir(tx, ty + bias_pitch);

            // Settle + collect ~1.6s at 50 Hz (20 ms steps)
            for _ in 0..90 {
                t += 20_000;
                match w.tick(t, true, raw_dir, false, false) {
                    WizardEvent::Solved(res) => {
                        solved = Some(res);
                        break;
                    }
                    WizardEvent::None => {
                        if w.stage() != (Stage::Collecting { target_index: idx }) {
                            break;
                        }
                    }
                    other => panic!("unexpected event at target {idx}: {other:?}"),
                }
            }
        }

        let res = solved.expect("wizard should solve after 5th target");
        assert_eq!(w.stage(), Stage::Verify);
        assert!((res.calibration.pitch_offset_deg + bias_pitch).abs() < 0.05);
        assert!(res.calibration.yaw_offset_deg.abs() < 0.05);
        assert!(res.rms_error_deg < 0.05);

        // Verify phase auto-finishes after VERIFY_US
        t += VERIFY_US + 10_000;
        assert_eq!(w.tick(t, true, [0.0, 0.0, -1.0], false, false), WizardEvent::Finished);
        assert!(!w.is_active());
    }

    #[test]
    fn wizard_both_triggers_cancels_after_release() {
        let mut w = Wizard::new();
        w.start(100_000);
        // Trigger still held from menu button click -> ignored
        assert_eq!(w.tick(120_000, true, [0.0, 0.0, -1.0], true, true), WizardEvent::None);
        assert!(w.is_active());
        // Released -> armed
        assert_eq!(w.tick(140_000, true, [0.0, 0.0, -1.0], false, false), WizardEvent::None);
        // Both triggers pulled -> cancelled
        assert_eq!(w.tick(160_000, true, [0.0, 0.0, -1.0], true, true), WizardEvent::Cancelled);
        assert!(!w.is_active());
    }
}
