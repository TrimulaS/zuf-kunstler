use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum ColorSpaceMode {
    Oklab,
    Rgb,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum SpawnMode {
    Origin,
    RandomBounds,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum FractalAnchorMode {
    End,
    Start,
    Midpoint,
    AlongPath,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum FractalOpKind {
    SpiralRotate,
    LinearShift,
    PathTangentShift,
    GlideMirror,
}

fn default_true() -> bool {
    true
}
fn default_warp_scale() -> f64 {
    600.0
}
fn default_jump_mult() -> f64 {
    12.0
}
fn default_drift_rate() -> f64 {
    0.20
}
fn default_keyframe_count() -> usize {
    4
}
fn default_loop_cycles() -> usize {
    1
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FractalOperator {
    #[serde(default = "default_true")]
    pub enabled: bool,
    pub kind: FractalOpKind,
    pub replica_count: usize,
    pub scale_decay: f64,
    pub rotation_deg: f64,
    pub angle_accel: f64,
    pub shift_x: f64,
    pub shift_y: f64,
    pub tangent_shift: f64,
    pub normal_shift: f64,
    pub shear_x: f64,
    pub mirror_alternate: bool,
    pub hue_shift_deg: f64,
    pub opacity_decay: f64,
}

impl Default for FractalOperator {
    fn default() -> Self {
        Self {
            enabled: true,
            kind: FractalOpKind::SpiralRotate,
            replica_count: 3,
            scale_decay: 0.65,
            rotation_deg: 120.0,
            angle_accel: 1.0,
            shift_x: 40.0,
            shift_y: 40.0,
            tangent_shift: 28.0,
            normal_shift: 14.0,
            shear_x: 0.25,
            mirror_alternate: true,
            hue_shift_deg: 18.0,
            opacity_decay: 0.85,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FractalConfig {
    pub enabled: bool,
    pub subpath_length: usize,
    pub anchor_mode: FractalAnchorMode,
    pub operators: Vec<FractalOperator>,
}

impl Default for FractalConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            subpath_length: 18,
            anchor_mode: FractalAnchorMode::End,
            operators: vec![
                FractalOperator::default(),
                FractalOperator {
                    enabled: true,
                    kind: FractalOpKind::PathTangentShift,
                    replica_count: 2,
                    scale_decay: 0.72,
                    rotation_deg: 25.0,
                    angle_accel: 1.0,
                    shift_x: 20.0,
                    shift_y: -20.0,
                    tangent_shift: 35.0,
                    normal_shift: 12.0,
                    shear_x: 0.0,
                    mirror_alternate: false,
                    hue_shift_deg: 24.0,
                    opacity_decay: 0.82,
                },
            ],
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum MorphEasing {
    Linear,
    Smoothstep,
    HoldSnap,
}

impl Default for MorphEasing {
    fn default() -> Self {
        Self::Smoothstep
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum DriftWaveform {
    RandomWalk,
    SineWave,
    ChaoticPulse,
}

impl Default for DriftWaveform {
    fn default() -> Self {
        Self::RandomWalk
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LiveDriftConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default = "default_keyframe_count")]
    pub keyframe_count: usize, // 2..=32 distinct parameter sets generated & morphed across the run
    #[serde(default = "default_loop_cycles")]
    pub loop_cycles: usize, // How many times to cycle through the keyframe sequence
    #[serde(default)]
    pub easing: MorphEasing,
    #[serde(default = "default_drift_rate")]
    pub rate: f64, // Micro-jitter intensity layered on top of keyframe morphing (0.0 = pure keyframe morph)
    #[serde(default)]
    pub waveform: DriftWaveform,
    #[serde(default)]
    pub targets: Vec<String>,
}

impl Default for LiveDriftConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            keyframe_count: 4,
            loop_cycles: 1,
            easing: MorphEasing::Smoothstep,
            rate: 0.15,
            waveform: DriftWaveform::RandomWalk,
            targets: vec![
                "segment_length".into(),
                "direction_continuity".into(),
                "angular_curl_deg".into(),
                "opacity".into(),
            ],
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RectBounds {
    pub min_x: f64,
    pub min_y: f64,
    pub max_x: f64,
    pub max_y: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RadiusVectorParams {
    pub total_iterations: u64,
    pub emitter_count: usize,
    pub spawn_mode: SpawnMode,
    pub spawn_bounds: RectBounds,

    pub segment_length: f64,
    pub length_determinism: f64,
    pub direction_continuity: f64,
    pub angular_curl_deg: f64,

    #[serde(default)]
    pub domain_warp_strength: f64,
    #[serde(default = "default_warp_scale")]
    pub domain_warp_scale: f64,
    #[serde(default)]
    pub jump_probability: f64,
    #[serde(default = "default_jump_mult")]
    pub jump_multiplier: f64,

    pub color_transition_pixels: f64,
    pub color_space: ColorSpaceMode,
    pub hue_range_deg: (f64, f64),

    pub stroke_width: f64,
    pub opacity: f64,
    pub background_rgba: [u8; 4],

    pub reflection_enabled: bool,
    pub reflection_bounds: RectBounds,

    pub fractal: FractalConfig,

    #[serde(default)]
    pub live_drift: LiveDriftConfig,

    pub seed: Option<u64>,
    #[serde(default = "default_true")]
    pub auto_advance_seed: bool,
    pub steps_per_frame_limit: u64,
    pub batch_count: usize,
    #[serde(default = "default_true")]
    pub clear_canvas: bool,
}

impl Default for RadiusVectorParams {
    fn default() -> Self {
        Self {
            total_iterations: 250_000,
            emitter_count: 8,
            spawn_mode: SpawnMode::Origin,
            spawn_bounds: RectBounds {
                min_x: -400.0,
                min_y: -400.0,
                max_x: 400.0,
                max_y: 400.0,
            },
            segment_length: 14.0,
            length_determinism: 0.65,
            direction_continuity: 0.88,
            angular_curl_deg: 1.5,
            domain_warp_strength: 12.0,
            domain_warp_scale: 650.0,
            jump_probability: 0.002,
            jump_multiplier: 14.0,
            color_transition_pixels: 350.0,
            color_space: ColorSpaceMode::Oklab,
            hue_range_deg: (0.0, 360.0),
            stroke_width: 1.5,
            opacity: 0.65,
            background_rgba: [10, 12, 18, 255],
            reflection_enabled: false,
            reflection_bounds: RectBounds {
                min_x: -800.0,
                min_y: -600.0,
                max_x: 800.0,
                max_y: 600.0,
            },
            fractal: FractalConfig::default(),
            live_drift: LiveDriftConfig::default(),
            seed: None,
            auto_advance_seed: true,
            steps_per_frame_limit: 0,
            batch_count: 1,
            clear_canvas: true,
        }
    }
}

impl FractalConfig {
    pub fn randomized_chain_with_rng(rng: &mut ChaCha8Rng) -> Self {
        let anchors = [
            FractalAnchorMode::End,
            FractalAnchorMode::Start,
            FractalAnchorMode::Midpoint,
            FractalAnchorMode::AlongPath,
        ];
        let kinds = [
            FractalOpKind::SpiralRotate,
            FractalOpKind::LinearShift,
            FractalOpKind::PathTangentShift,
            FractalOpKind::GlideMirror,
        ];

        let stage_count = rng.gen_range(1..=3);
        let mut operators = Vec::with_capacity(stage_count);

        for stage in 0..stage_count {
            let kind = kinds[rng.gen_range(0..kinds.len())];
            let max_rep = if stage == 0 { 5 } else { 3 };
            let replica_count = rng.gen_range(2..=max_rep);
            let rot_deg = if rng.gen_bool(0.6) {
                360.0 / (replica_count as f64)
            } else {
                rng.gen_range(-160.0..160.0)
            };

            operators.push(FractalOperator {
                enabled: true,
                kind,
                replica_count,
                scale_decay: rng.gen_range(0.45..0.88),
                rotation_deg: rot_deg,
                angle_accel: if rng.gen_bool(0.35) {
                    rng.gen_range(0.75..1.35)
                } else {
                    1.0
                },
                shift_x: rng.gen_range(-90.0..90.0),
                shift_y: rng.gen_range(-90.0..90.0),
                tangent_shift: rng.gen_range(12.0..85.0),
                normal_shift: rng.gen_range(-45.0..45.0),
                shear_x: rng.gen_range(-0.45..0.45),
                mirror_alternate: rng.gen_bool(0.55),
                hue_shift_deg: rng.gen_range(-45.0..45.0),
                opacity_decay: rng.gen_range(0.72..0.96),
            });
        }

        Self {
            enabled: true,
            subpath_length: rng.gen_range(8..=36),
            anchor_mode: anchors[rng.gen_range(0..anchors.len())],
            operators,
        }
    }

    pub fn randomized_chain() -> Self {
        let mut rng = ChaCha8Rng::from_entropy();
        Self::randomized_chain_with_rng(&mut rng)
    }
}

impl RadiusVectorParams {
    pub fn randomized_with_rng(
        rng: &mut ChaCha8Rng,
        keep_iterations_and_batch: Option<(u64, usize)>,
        keep_drift: Option<LiveDriftConfig>,
    ) -> Self {
        let new_seed: u64 = rng.gen();
        let hue_start = rng.gen_range(0.0..360.0);
        let hue_span = rng.gen_range(45.0..360.0);
        let (total_iterations, batch_count) =
            keep_iterations_and_batch.unwrap_or((250_000, 1));

        Self {
            total_iterations,
            emitter_count: rng.gen_range(2..=12),
            spawn_mode: if rng.gen_bool(0.5) {
                SpawnMode::Origin
            } else {
                SpawnMode::RandomBounds
            },
            spawn_bounds: RectBounds {
                min_x: -600.0,
                min_y: -600.0,
                max_x: 600.0,
                max_y: 600.0,
            },
            segment_length: rng.gen_range(4.0..34.0),
            length_determinism: rng.gen_range(0.1..0.98),
            direction_continuity: rng.gen_range(0.45..0.985),
            angular_curl_deg: if rng.gen_bool(0.65) {
                rng.gen_range(-8.0..8.0)
            } else {
                0.0
            },
            domain_warp_strength: if rng.gen_bool(0.75) {
                rng.gen_range(4.0..32.0)
            } else {
                0.0
            },
            domain_warp_scale: rng.gen_range(250.0..1400.0),
            jump_probability: if rng.gen_bool(0.65) {
                rng.gen_range(0.0005..0.006)
            } else {
                0.0
            },
            jump_multiplier: rng.gen_range(6.0..25.0),
            color_transition_pixels: rng.gen_range(80.0..1500.0),
            color_space: if rng.gen_bool(0.8) {
                ColorSpaceMode::Oklab
            } else {
                ColorSpaceMode::Rgb
            },
            hue_range_deg: (hue_start, (hue_start + hue_span).min(360.0)),
            stroke_width: rng.gen_range(1.0..3.5),
            opacity: rng.gen_range(0.15..0.85),
            background_rgba: if rng.gen_bool(0.85) {
                [10, 12, 18, 255]
            } else {
                [245, 245, 242, 255]
            },
            reflection_enabled: rng.gen_bool(0.3),
            reflection_bounds: RectBounds {
                min_x: -900.0,
                min_y: -700.0,
                max_x: 900.0,
                max_y: 700.0,
            },
            fractal: FractalConfig::randomized_chain_with_rng(rng),
            live_drift: keep_drift.unwrap_or_default(),
            seed: Some(new_seed),
            auto_advance_seed: true,
            steps_per_frame_limit: 0,
            batch_count,
            clear_canvas: true,
        }
    }

    pub fn randomized(
        keep_iterations_and_batch: Option<(u64, usize)>,
        keep_drift: Option<LiveDriftConfig>,
    ) -> Self {
        let mut rng = ChaCha8Rng::from_entropy();
        Self::randomized_with_rng(&mut rng, keep_iterations_and_batch, keep_drift)
    }

    /// Generates K parameter keyframes for mid-generation morphing, varying ONLY checked target parameters
    pub fn build_morph_keyframes(&self, seed: u64) -> Vec<RadiusVectorParams> {
        let count = self.live_drift.keyframe_count.clamp(2, 32);
        let mut keyframes = Vec::with_capacity(count);
        keyframes.push(self.clone()); // Keyframe #0 is always the user's starting setup

        if !self.live_drift.enabled || self.live_drift.targets.is_empty() {
            return keyframes;
        }

        let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0xA5A5_5A5A_1234_5678);

        for _ in 1..count {
            let rnd_full = Self::randomized_with_rng(
                &mut rng,
                Some((self.total_iterations, self.batch_count)),
                None,
            );
            let mut kf = self.clone();

            for target in &self.live_drift.targets {
                match target.as_str() {
                    "segment_length" => kf.segment_length = rnd_full.segment_length,
                    "length_determinism" => kf.length_determinism = rnd_full.length_determinism,
                    "direction_continuity" => {
                        kf.direction_continuity = rnd_full.direction_continuity
                    }
                    "angular_curl_deg" => kf.angular_curl_deg = rnd_full.angular_curl_deg,
                    "domain_warp_strength" => {
                        kf.domain_warp_strength = rnd_full.domain_warp_strength
                    }
                    "domain_warp_scale" => kf.domain_warp_scale = rnd_full.domain_warp_scale,
                    "jump_probability" => kf.jump_probability = rnd_full.jump_probability,
                    "jump_multiplier" => kf.jump_multiplier = rnd_full.jump_multiplier,
                    "color_transition_pixels" => {
                        kf.color_transition_pixels = rnd_full.color_transition_pixels
                    }
                    "hue_range" => kf.hue_range_deg = rnd_full.hue_range_deg,
                    "stroke_width" => kf.stroke_width = rnd_full.stroke_width,
                    "opacity" => kf.opacity = rnd_full.opacity,
                    "fractal_subpath" => {
                        kf.fractal.subpath_length = rnd_full.fractal.subpath_length
                    }
                    "fractal_scale" => {
                        if let (Some(dst), Some(src)) = (
                            kf.fractal.operators.first_mut(),
                            rnd_full.fractal.operators.first(),
                        ) {
                            dst.scale_decay = src.scale_decay;
                        }
                    }
                    "fractal_rotation" => {
                        if let (Some(dst), Some(src)) = (
                            kf.fractal.operators.first_mut(),
                            rnd_full.fractal.operators.first(),
                        ) {
                            dst.rotation_deg = src.rotation_deg;
                            dst.angle_accel = src.angle_accel;
                        }
                    }
                    "fractal_shift" => {
                        if let (Some(dst), Some(src)) = (
                            kf.fractal.operators.first_mut(),
                            rnd_full.fractal.operators.first(),
                        ) {
                            dst.shift_x = src.shift_x;
                            dst.shift_y = src.shift_y;
                            dst.tangent_shift = src.tangent_shift;
                            dst.normal_shift = src.normal_shift;
                        }
                    }
                    "fractal_shear" => {
                        if let (Some(dst), Some(src)) = (
                            kf.fractal.operators.first_mut(),
                            rnd_full.fractal.operators.first(),
                        ) {
                            dst.shear_x = src.shear_x;
                        }
                    }
                    "fractal_hue" => {
                        if let (Some(dst), Some(src)) = (
                            kf.fractal.operators.first_mut(),
                            rnd_full.fractal.operators.first(),
                        ) {
                            dst.hue_shift_deg = src.hue_shift_deg;
                        }
                    }
                    _ => {}
                }
            }

            keyframes.push(kf);
        }

        keyframes
    }
}

pub fn save_preset(dir: &Path, name: &str, params: &RadiusVectorParams) -> std::io::Result<()> {
    fs::create_dir_all(dir)?;
    let safe_name: String = name
        .chars()
        .filter(|c| c.is_alphanumeric() || *c == '-' || *c == '_')
        .collect();
    let filename = if safe_name.is_empty() {
        "preset".to_string()
    } else {
        safe_name
    };
    let path = dir.join(format!("{}.json", filename));
    let json = serde_json::to_string_pretty(params)?;
    fs::write(path, json)
}

pub fn list_presets(dir: &Path) -> Vec<String> {
    let mut names = Vec::new();
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.extension().and_then(|s| s.to_str()) == Some("json") {
                if let Some(stem) = p.file_stem().and_then(|s| s.to_str()) {
                    names.push(stem.to_string());
                }
            }
        }
    }
    names.sort();
    names
}

pub fn load_preset(dir: &Path, name: &str) -> std::io::Result<RadiusVectorParams> {
    let path = dir.join(format!("{}.json", name));
    let data = fs::read_to_string(path)?;
    let params = serde_json::from_str(&data)?;
    Ok(params)
}
