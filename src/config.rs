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

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RectBounds {
    pub min_x: f64,
    pub min_y: f64,
    pub max_x: f64,
    pub max_y: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FractalConfig {
    pub enabled: bool,
    pub subpath_length: usize,
    pub replica_count: usize,
    pub recursion_depth: usize,
    pub scale_decay: f64,
    pub rotation_offset_deg: f64,
    pub mirror_alternate: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RadiusVectorParams {
    pub total_iterations: u64,
    pub emitter_count: usize,
    pub spawn_mode: SpawnMode,
    pub spawn_bounds: RectBounds,

    // Segment length: n pixels, determinism c in 0.0..=1.0
    pub segment_length: f64,
    pub length_determinism: f64,

    // Direction continuity in 0.0..=1.0 + angular curl (deg/step)
    pub direction_continuity: f64,
    pub angular_curl_deg: f64,

    // Color interpolation every n1 pixels
    pub color_transition_pixels: f64,
    pub color_space: ColorSpaceMode,
    pub hue_range_deg: (f64, f64),

    // Stroke & Opacity (1.0 = solid overwrite, 0.0 = transparent)
    pub stroke_width: f64,
    pub opacity: f64,
    pub background_rgba: [u8; 4],

    // Boundary reflection
    pub reflection_enabled: bool,
    pub reflection_bounds: RectBounds,

    // Fractal / Replication
    pub fractal: FractalConfig,

    // Execution & Preview
    pub seed: Option<u64>,
    pub steps_per_frame_limit: u64, // 0 = uncapped max speed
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
            fractal: FractalConfig {
                enabled: true,
                subpath_length: 18,
                replica_count: 3,
                recursion_depth: 2,
                scale_decay: 0.62,
                rotation_offset_deg: 120.0,
                mirror_alternate: true,
            },
            seed: None,
            steps_per_frame_limit: 0,
            batch_count: 1,
            clear_canvas: true,
        }
    }
}

impl RadiusVectorParams {
    /// Generates an aesthetically balanced randomized configuration + fresh seed
    pub fn randomized(keep_iterations_and_batch: Option<(u64, usize)>) -> Self {
        let mut rng = ChaCha8Rng::from_entropy();
        let new_seed: u64 = rng.gen();

        let hue_start = rng.gen_range(0.0..360.0);
        let hue_span = rng.gen_range(45.0..360.0);

        let symmetry_n = rng.gen_range(2..=6);
        let rot_deg = if rng.gen_bool(0.7) {
            360.0 / (symmetry_n as f64)
        } else {
            rng.gen_range(-180.0..180.0)
        };

        let reflection_enabled = rng.gen_bool(0.35);
        let spawn_mode = if rng.gen_bool(0.5) {
            SpawnMode::Origin
        } else {
            SpawnMode::RandomBounds
        };

        let (total_iterations, batch_count) =
            keep_iterations_and_batch.unwrap_or((250_000, 1));

        Self {
            total_iterations,
            emitter_count: rng.gen_range(2..=12),
            spawn_mode,
            spawn_bounds: RectBounds {
                min_x: -500.0,
                min_y: -500.0,
                max_x: 500.0,
                max_y: 500.0,
            },
            segment_length: rng.gen_range(4.0..32.0),
            length_determinism: rng.gen_range(0.1..0.98),
            direction_continuity: rng.gen_range(0.45..0.985),
            angular_curl_deg: if rng.gen_bool(0.65) {
                rng.gen_range(-6.0..6.0)
            } else {
                0.0
            },
            color_transition_pixels: rng.gen_range(80.0..1200.0),
            color_space: if rng.gen_bool(0.8) {
                ColorSpaceMode::Oklab
            } else {
                ColorSpaceMode::Rgb
            },
            hue_range_deg: (hue_start, (hue_start + hue_span).min(360.0)),
            stroke_width: rng.gen_range(1.0..3.5),
            opacity: rng.gen_range(0.12..0.85),
            background_rgba: if rng.gen_bool(0.85) {
                [10, 12, 18, 255]
            } else {
                [245, 245, 242, 255]
            },
            reflection_enabled,
            reflection_bounds: RectBounds {
                min_x: -900.0,
                min_y: -700.0,
                max_x: 900.0,
                max_y: 700.0,
            },
            fractal: FractalConfig {
                enabled: rng.gen_bool(0.75),
                subpath_length: rng.gen_range(8..=35),
                replica_count: symmetry_n,
                recursion_depth: rng.gen_range(1..=2),
                scale_decay: rng.gen_range(0.45..0.78),
                rotation_offset_deg: rot_deg,
                mirror_alternate: rng.gen_bool(0.5),
            },
            seed: Some(new_seed),
            steps_per_frame_limit: 0,
            batch_count,
            clear_canvas: true,
        }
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

fn default_true() -> bool { true }
