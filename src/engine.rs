use crate::canvas::SparseCanvas;
use crate::config::{
    ColorSpaceMode, DriftWaveform, FractalAnchorMode, FractalOpKind, MorphEasing,
    RadiusVectorParams, RectBounds, SpawnMode,
};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::f64::consts::PI;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug)]
struct SegmentRecord {
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    rgba: [u8; 4],
}

#[derive(Clone, Copy, Debug)]
struct ColorState {
    c0: [f32; 3],
    c1: [f32; 3],
    dist_accum: f64,
}

fn hsl_to_srgb(h_deg: f64, s: f64, l: f64) -> [f32; 3] {
    let c = (1.0 - (2.0 * l - 1.0).abs()) * s;
    let h = (h_deg.rem_euclid(360.0)) / 60.0;
    let x = c * (1.0 - (h % 2.0 - 1.0).abs());
    let (r1, g1, b1) = match h as u32 {
        0 => (c, x, 0.0),
        1 => (x, c, 0.0),
        2 => (0.0, c, x),
        3 => (0.0, x, c),
        4 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };
    let m = l - c * 0.5;
    [(r1 + m) as f32, (g1 + m) as f32, (b1 + m) as f32]
}

fn srgb_to_oklab(rgb: [f32; 3]) -> [f32; 3] {
    let r = rgb[0];
    let g = rgb[1];
    let b = rgb[2];

    let l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b;
    let m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b;
    let s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b;

    let l_ = l.max(0.0).cbrt();
    let m_ = m.max(0.0).cbrt();
    let s_ = s.max(0.0).cbrt();

    [
        0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
        1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
        0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_,
    ]
}

fn oklab_to_srgb(lab: [f32; 3]) -> [u8; 4] {
    let l_ = lab[0] + 0.3963377774 * lab[1] + 0.2158037573 * lab[2];
    let m_ = lab[0] - 0.1055613458 * lab[1] - 0.0638541728 * lab[2];
    let s_ = lab[0] - 0.0894841775 * lab[1] - 1.2914855480 * lab[2];

    let l = l_ * l_ * l_;
    let m = m_ * m_ * m_;
    let s = s_ * s_ * s_;

    let r = (4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s).clamp(0.0, 1.0);
    let g = (-1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s).clamp(0.0, 1.0);
    let b = (-0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s).clamp(0.0, 1.0);

    [(r * 255.0) as u8, (g * 255.0) as u8, (b * 255.0) as u8, 255]
}

#[inline]
fn shift_hue_fast(rgba: [u8; 4], shift_deg: f64) -> [u8; 4] {
    if shift_deg.abs() < 0.5 {
        return rgba;
    }
    let rad = shift_deg.to_radians();
    let cos_a = rad.cos();
    let sin_a = rad.sin();
    let r = rgba[0] as f64;
    let g = rgba[1] as f64;
    let b = rgba[2] as f64;

    let nr = (0.299 + 0.701 * cos_a + 0.168 * sin_a) * r
        + (0.587 - 0.587 * cos_a + 0.330 * sin_a) * g
        + (0.114 - 0.114 * cos_a - 0.497 * sin_a) * b;
    let ng = (0.299 - 0.299 * cos_a - 0.328 * sin_a) * r
        + (0.587 + 0.413 * cos_a + 0.035 * sin_a) * g
        + (0.114 - 0.114 * cos_a + 0.292 * sin_a) * b;
    let nb = (0.299 - 0.300 * cos_a + 1.250 * sin_a) * r
        + (0.587 - 0.588 * cos_a - 1.050 * sin_a) * g
        + (0.114 + 0.886 * cos_a - 0.203 * sin_a) * b;

    [
        nr.clamp(0.0, 255.0) as u8,
        ng.clamp(0.0, 255.0) as u8,
        nb.clamp(0.0, 255.0) as u8,
        255,
    ]
}

fn random_color_vec(rng: &mut ChaCha8Rng, params: &RadiusVectorParams) -> [f32; 3] {
    let (h0, h1) = params.hue_range_deg;
    let hue = if (h1 - h0).abs() < 0.01 {
        h0
    } else {
        rng.gen_range(h0.min(h1)..=h0.max(h1))
    };
    let sat = rng.gen_range(0.72..1.0);
    let lit = rng.gen_range(0.48..0.72);
    let srgb = hsl_to_srgb(hue, sat, lit);
    match params.color_space {
        ColorSpaceMode::Oklab => srgb_to_oklab(srgb),
        ColorSpaceMode::Rgb => srgb,
    }
}

fn current_rgba(state: &ColorState, params: &RadiusVectorParams) -> [u8; 4] {
    let period = params.color_transition_pixels.max(1.0);
    let t = (state.dist_accum / period).clamp(0.0, 1.0) as f32;
    let interp = [
        state.c0[0] + (state.c1[0] - state.c0[0]) * t,
        state.c0[1] + (state.c1[1] - state.c0[1]) * t,
        state.c0[2] + (state.c1[2] - state.c0[2]) * t,
    ];
    match params.color_space {
        ColorSpaceMode::Oklab => oklab_to_srgb(interp),
        ColorSpaceMode::Rgb => [
            (interp[0].clamp(0.0, 1.0) * 255.0) as u8,
            (interp[1].clamp(0.0, 1.0) * 255.0) as u8,
            (interp[2].clamp(0.0, 1.0) * 255.0) as u8,
            255,
        ],
    }
}

#[inline]
fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}

/// Interpolates across the K generated parameter keyframes over [0..1] progress + optional micro-jitter
fn update_morphed_params(
    params: &mut RadiusVectorParams,
    keyframes: &[RadiusVectorParams],
    rng: &mut ChaCha8Rng,
    step_idx: u64,
    total_steps: u64,
    emitter_id: usize,
) {
    if !params.live_drift.enabled || params.live_drift.targets.is_empty() {
        return;
    }

    // 1. Keyframe Timeline Interpolation across K sets
    if keyframes.len() >= 2 && total_steps > 1 {
        let cycles = (params.live_drift.loop_cycles.max(1)) as f64;
        let raw_u = ((step_idx as f64) / (total_steps as f64)) * cycles;
        let u = if cycles > 1.0 {
            raw_u.fract()
        } else {
            raw_u.clamp(0.0, 0.999_999)
        };

        let segments = (keyframes.len() - 1) as f64;
        let scaled = u * segments;
        let seg_idx = (scaled.floor() as usize).min(keyframes.len() - 2);
        let local_t = (scaled - (seg_idx as f64)).clamp(0.0, 1.0);

        let t = match params.live_drift.easing {
            MorphEasing::Linear => local_t,
            MorphEasing::Smoothstep => local_t * local_t * (3.0 - 2.0 * local_t),
            MorphEasing::HoldSnap => {
                if local_t < 0.7 {
                    0.0
                } else {
                    let s = (local_t - 0.7) / 0.3;
                    s * s * (3.0 - 2.0 * s)
                }
            }
        };

        let a = &keyframes[seg_idx];
        let b = &keyframes[seg_idx + 1];

        for target in &params.live_drift.targets {
            match target.as_str() {
                "segment_length" => params.segment_length = lerp(a.segment_length, b.segment_length, t),
                "length_determinism" => {
                    params.length_determinism = lerp(a.length_determinism, b.length_determinism, t)
                }
                "direction_continuity" => {
                    params.direction_continuity =
                        lerp(a.direction_continuity, b.direction_continuity, t)
                }
                "angular_curl_deg" => {
                    params.angular_curl_deg = lerp(a.angular_curl_deg, b.angular_curl_deg, t)
                }
                "domain_warp_strength" => {
                    params.domain_warp_strength =
                        lerp(a.domain_warp_strength, b.domain_warp_strength, t)
                }
                "domain_warp_scale" => {
                    params.domain_warp_scale = lerp(a.domain_warp_scale, b.domain_warp_scale, t)
                }
                "jump_probability" => {
                    params.jump_probability = lerp(a.jump_probability, b.jump_probability, t)
                }
                "jump_multiplier" => {
                    params.jump_multiplier = lerp(a.jump_multiplier, b.jump_multiplier, t)
                }
                "color_transition_pixels" => {
                    params.color_transition_pixels =
                        lerp(a.color_transition_pixels, b.color_transition_pixels, t)
                }
                "hue_range" => {
                    params.hue_range_deg.0 = lerp(a.hue_range_deg.0, b.hue_range_deg.0, t);
                    params.hue_range_deg.1 = lerp(a.hue_range_deg.1, b.hue_range_deg.1, t);
                }
                "stroke_width" => params.stroke_width = lerp(a.stroke_width, b.stroke_width, t),
                "opacity" => params.opacity = lerp(a.opacity, b.opacity, t),
                "fractal_subpath" => {
                    params.fractal.subpath_length = lerp(
                        a.fractal.subpath_length as f64,
                        b.fractal.subpath_length as f64,
                        t,
                    )
                    .round()
                    .max(2.0) as usize;
                }
                "fractal_scale" => {
                    if let (Some(dst), Some(oa), Some(ob)) = (
                        params.fractal.operators.first_mut(),
                        a.fractal.operators.first(),
                        b.fractal.operators.first(),
                    ) {
                        dst.scale_decay = lerp(oa.scale_decay, ob.scale_decay, t);
                    }
                }
                "fractal_rotation" => {
                    if let (Some(dst), Some(oa), Some(ob)) = (
                        params.fractal.operators.first_mut(),
                        a.fractal.operators.first(),
                        b.fractal.operators.first(),
                    ) {
                        dst.rotation_deg = lerp(oa.rotation_deg, ob.rotation_deg, t);
                        dst.angle_accel = lerp(oa.angle_accel, ob.angle_accel, t);
                    }
                }
                "fractal_shift" => {
                    if let (Some(dst), Some(oa), Some(ob)) = (
                        params.fractal.operators.first_mut(),
                        a.fractal.operators.first(),
                        b.fractal.operators.first(),
                    ) {
                        dst.shift_x = lerp(oa.shift_x, ob.shift_x, t);
                        dst.shift_y = lerp(oa.shift_y, ob.shift_y, t);
                        dst.tangent_shift = lerp(oa.tangent_shift, ob.tangent_shift, t);
                        dst.normal_shift = lerp(oa.normal_shift, ob.normal_shift, t);
                    }
                }
                "fractal_shear" => {
                    if let (Some(dst), Some(oa), Some(ob)) = (
                        params.fractal.operators.first_mut(),
                        a.fractal.operators.first(),
                        b.fractal.operators.first(),
                    ) {
                        dst.shear_x = lerp(oa.shear_x, ob.shear_x, t);
                    }
                }
                "fractal_hue" => {
                    if let (Some(dst), Some(oa), Some(ob)) = (
                        params.fractal.operators.first_mut(),
                        a.fractal.operators.first(),
                        b.fractal.operators.first(),
                    ) {
                        dst.hue_shift_deg = lerp(oa.hue_shift_deg, ob.hue_shift_deg, t);
                    }
                }
                _ => {}
            }
        }
    }

    // 2. Optional micro-jitter layered on top if rate > 0
    let rate = params.live_drift.rate.clamp(0.0, 5.0);
    if rate <= 0.0001 {
        return;
    }

    let phase = (step_idx as f64) * 0.0008 * rate + (emitter_id as f64) * 1.17;
    let mut jitter = |rng: &mut ChaCha8Rng, scale: f64| -> f64 {
        match params.live_drift.waveform {
            DriftWaveform::RandomWalk => rng.gen_range(-1.0..1.0) * scale * 0.12 * rate,
            DriftWaveform::SineWave => phase.sin() * scale * 0.08 * rate,
            DriftWaveform::ChaoticPulse => {
                if rng.gen_bool(0.08) {
                    rng.gen_range(-1.0..1.0) * scale * 0.40 * rate
                } else {
                    rng.gen_range(-1.0..1.0) * scale * 0.03 * rate
                }
            }
        }
    };

    for target in &params.live_drift.targets {
        match target.as_str() {
            "segment_length" => {
                params.segment_length = (params.segment_length + jitter(rng, 6.0)).clamp(1.0, 500.0);
            }
            "length_determinism" => {
                params.length_determinism =
                    (params.length_determinism + jitter(rng, 0.2)).clamp(0.0, 1.0);
            }
            "direction_continuity" => {
                params.direction_continuity =
                    (params.direction_continuity + jitter(rng, 0.2)).clamp(0.02, 0.995);
            }
            "angular_curl_deg" => {
                params.angular_curl_deg =
                    (params.angular_curl_deg + jitter(rng, 8.0)).clamp(-90.0, 90.0);
            }
            "domain_warp_strength" => {
                params.domain_warp_strength =
                    (params.domain_warp_strength + jitter(rng, 12.0)).clamp(-120.0, 120.0);
            }
            "stroke_width" => {
                params.stroke_width = (params.stroke_width + jitter(rng, 1.2)).clamp(0.4, 24.0);
            }
            "opacity" => {
                params.opacity = (params.opacity + jitter(rng, 0.2)).clamp(0.03, 1.0);
            }
            _ => {}
        }
    }
}

fn step_with_reflection(
    mut x: f64,
    mut y: f64,
    mut angle: f64,
    mut remaining_dist: f64,
    bounds: &RectBounds,
) -> (f64, f64, f64, Vec<(f64, f64, f64, f64)>) {
    let mut sub_segments = Vec::with_capacity(2);
    let mut bounces = 0;

    while remaining_dist > 1e-6 && bounces < 32 {
        let vx = angle.cos();
        let vy = angle.sin();

        let tx = if vx > 1e-12 {
            (bounds.max_x - x) / vx
        } else if vx < -1e-12 {
            (bounds.min_x - x) / vx
        } else {
            f64::INFINITY
        };

        let ty = if vy > 1e-12 {
            (bounds.max_y - y) / vy
        } else if vy < -1e-12 {
            (bounds.min_y - y) / vy
        } else {
            f64::INFINITY
        };

        let t_hit = tx.min(ty);

        if t_hit >= remaining_dist || t_hit < 0.0 {
            let nx = x + vx * remaining_dist;
            let ny = y + vy * remaining_dist;
            sub_segments.push((x, y, nx, ny));
            x = nx;
            y = ny;
            break;
        } else {
            let nx = (x + vx * t_hit).clamp(bounds.min_x, bounds.max_x);
            let ny = (y + vy * t_hit).clamp(bounds.min_y, bounds.max_y);
            sub_segments.push((x, y, nx, ny));
            remaining_dist -= t_hit;
            x = nx;
            y = ny;

            if (tx - ty).abs() < 1e-9 {
                angle = (-vy).atan2(-vx);
            } else if tx < ty {
                angle = vy.atan2(-vx);
            } else {
                angle = (-vy).atan2(vx);
            }
            bounces += 1;
        }
    }

    (x, y, angle, sub_segments)
}

#[allow(clippy::too_many_arguments)]
fn render_fractal_pipeline(
    canvas: &SparseCanvas,
    cancel: &AtomicBool,
    subpath: &[SegmentRecord],
    params: &RadiusVectorParams,
    enabled_ops: &[&crate::config::FractalOperator],
    stage_idx: usize,
    cur_scale: f64,
    cur_opacity: f64,
    cur_hue_offset: f64,
) {
    if cancel.load(Ordering::Relaxed)
        || subpath.is_empty()
        || stage_idx >= enabled_ops.len()
        || stage_idx >= 4
    {
        return;
    }

    let op = enabled_ops[stage_idx];
    let rep_count = op.replica_count.clamp(1, 16);
    let first = subpath.first().unwrap();
    let last = subpath.last().unwrap();

    let path_dx = last.x1 - first.x0;
    let path_dy = last.y1 - first.y0;
    let path_len = (path_dx * path_dx + path_dy * path_dy).sqrt().max(1e-6);
    let tang_x = path_dx / path_len;
    let tang_y = path_dy / path_len;
    let norm_x = -tang_y;
    let norm_y = tang_x;

    let (base_anchor_x, base_anchor_y) = match params.fractal.anchor_mode {
        FractalAnchorMode::Start => (first.x0, first.y0),
        FractalAnchorMode::End | FractalAnchorMode::AlongPath => (last.x1, last.y1),
        FractalAnchorMode::Midpoint => {
            let mid = &subpath[subpath.len() / 2];
            (mid.x0, mid.y0)
        }
    };

    let scale = (cur_scale * op.scale_decay).clamp(0.02, 4.0);
    let opacity = (cur_opacity * op.opacity_decay).clamp(0.01, 1.0);
    let stroke_w = (params.stroke_width * scale).max(0.6);

    for r in 1..=rep_count {
        if cancel.load(Ordering::Relaxed) {
            return;
        }

        let rf = r as f64;
        let accel_factor = rf.powf(op.angle_accel.clamp(0.2, 2.5));
        let theta = (op.rotation_deg * accel_factor).to_radians();
        let cos_t = theta.cos();
        let sin_t = theta.sin();

        let mirror_y = if op.mirror_alternate && r % 2 == 1 {
            -1.0
        } else {
            1.0
        };

        let (anchor_x, anchor_y) = if params.fractal.anchor_mode == FractalAnchorMode::AlongPath {
            let frac = (rf / ((rep_count + 1) as f64)).clamp(0.0, 1.0);
            let idx = ((frac * (subpath.len() as f64)) as usize).min(subpath.len() - 1);
            (subpath[idx].x0, subpath[idx].y0)
        } else {
            (base_anchor_x, base_anchor_y)
        };

        let (off_x, off_y) = match op.kind {
            FractalOpKind::SpiralRotate => (0.0, 0.0),
            FractalOpKind::LinearShift => (op.shift_x * rf * scale, op.shift_y * rf * scale),
            FractalOpKind::PathTangentShift => (
                (tang_x * op.tangent_shift + norm_x * op.normal_shift) * rf * scale,
                (tang_y * op.tangent_shift + norm_y * op.normal_shift) * rf * scale,
            ),
            FractalOpKind::GlideMirror => (
                tang_x * op.tangent_shift * rf * scale,
                tang_y * op.tangent_shift * rf * scale,
            ),
        };

        let shear = if op.kind == FractalOpKind::GlideMirror {
            op.shear_x * if r % 2 == 1 { 1.0 } else { -1.0 }
        } else {
            op.shear_x
        };

        let hue_off = cur_hue_offset + op.hue_shift_deg * rf;

        let transform = |px: f64, py: f64| -> (f64, f64) {
            let mut dx = (px - first.x0) * scale;
            let dy = (py - first.y0) * scale * mirror_y;
            dx += shear * dy;
            (
                anchor_x + off_x + dx * cos_t - dy * sin_t,
                anchor_y + off_y + dx * sin_t + dy * cos_t,
            )
        };

        let mut transformed_subpath = Vec::with_capacity(subpath.len());

        for seg in subpath {
            let (tx0, ty0) = transform(seg.x0, seg.y0);
            let (tx1, ty1) = transform(seg.x1, seg.y1);
            let shifted_rgba = shift_hue_fast(seg.rgba, hue_off);

            canvas.draw_segment(tx0, ty0, tx1, ty1, shifted_rgba, stroke_w, opacity);

            if stage_idx + 1 < enabled_ops.len() {
                transformed_subpath.push(SegmentRecord {
                    x0: tx0,
                    y0: ty0,
                    x1: tx1,
                    y1: ty1,
                    rgba: shifted_rgba,
                });
            }
        }

        if stage_idx + 1 < enabled_ops.len() {
            render_fractal_pipeline(
                canvas,
                cancel,
                &transformed_subpath,
                params,
                enabled_ops,
                stage_idx + 1,
                scale,
                opacity,
                hue_off,
            );
        }
    }
}

pub struct RunTelemetry {
    pub completed_iterations: AtomicU64,
    pub active_heads: Vec<(AtomicI64, AtomicI64)>,
}

pub fn execute_generation_run(
    canvas: Arc<SparseCanvas>,
    params: RadiusVectorParams,
    keyframes: Arc<Vec<RadiusVectorParams>>,
    cancel_flag: Arc<AtomicBool>,
    telemetry: Arc<RunTelemetry>,
) {
    let emitters = params.emitter_count.max(1);
    let base_seed = params.seed.unwrap_or_else(|| rand::thread_rng().gen());
    let total_iters = params.total_iterations;

    let mut handles = Vec::with_capacity(emitters);

    for emitter_id in 0..emitters {
        let canvas_cl = Arc::clone(&canvas);
        let mut params_cl = params.clone();
        let kf_cl = Arc::clone(&keyframes);
        let cancel_cl = Arc::clone(&cancel_flag);
        let telem_cl = Arc::clone(&telemetry);

        let per_thread_iters = total_iters / (emitters as u64)
            + if (emitter_id as u64) < (total_iters % (emitters as u64)) {
                1
            } else {
                0
            };

        let handle = thread::spawn(move || {
            let mut rng = ChaCha8Rng::seed_from_u64(
                base_seed.wrapping_add((emitter_id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
            );

            let (mut x, mut y) = match params_cl.spawn_mode {
                SpawnMode::Origin => (0.0, 0.0),
                SpawnMode::RandomBounds => {
                    let b = &params_cl.spawn_bounds;
                    (
                        rng.gen_range(b.min_x.min(b.max_x)..=b.min_x.max(b.max_x)),
                        rng.gen_range(b.min_y.min(b.max_y)..=b.min_y.max(b.max_y)),
                    )
                }
            };

            if params_cl.reflection_enabled {
                let rb = &params_cl.reflection_bounds;
                x = x.clamp(rb.min_x, rb.max_x);
                y = y.clamp(rb.min_y, rb.max_y);
            }

            let mut angle: f64 = rng.gen_range(0.0..(2.0 * PI));
            let mut color_state = ColorState {
                c0: random_color_vec(&mut rng, &params_cl),
                c1: random_color_vec(&mut rng, &params_cl),
                dist_accum: 0.0,
            };

            let mut subpath_buf: Vec<SegmentRecord> =
                Vec::with_capacity(params_cl.fractal.subpath_length.max(1));

            let mut batch_counter: u64 = 0;
            let mut frame_timer = Instant::now();
            let mut frame_steps: u64 = 0;

            for step_i in 0..per_thread_iters {
                if cancel_cl.load(Ordering::Relaxed) {
                    break;
                }

                // Smoothly morph across K generated parameter keyframes + micro-jitter every 128 steps
                if params_cl.live_drift.enabled && (step_i & 0x7F == 0) {
                    update_morphed_params(
                        &mut params_cl,
                        &kf_cl,
                        &mut rng,
                        step_i,
                        per_thread_iters,
                        emitter_id,
                    );
                }

                let curl_rad = params_cl.angular_curl_deg.to_radians();
                let warp_rad = params_cl.domain_warp_strength.to_radians();
                let warp_freq = (2.0 * PI) / params_cl.domain_warp_scale.max(10.0);

                if params_cl.jump_probability > 0.0 && rng.gen::<f64>() < params_cl.jump_probability {
                    let jump_angle = rng.gen_range(0.0..(2.0 * PI));
                    let jump_dist = params_cl.segment_length
                        * params_cl.jump_multiplier
                        * rng.gen_range(0.5..1.5);
                    x += jump_angle.cos() * jump_dist;
                    y += jump_angle.sin() * jump_dist;
                    if params_cl.reflection_enabled {
                        let rb = &params_cl.reflection_bounds;
                        x = x.clamp(rb.min_x, rb.max_x);
                        y = y.clamp(rb.min_y, rb.max_y);
                    }
                    subpath_buf.clear();
                }

                let c = params_cl.length_determinism.clamp(0.0, 1.0);
                let len = params_cl.segment_length * (c + (1.0 - c) * rng.gen::<f64>());

                let k_dir = params_cl.direction_continuity.clamp(0.0, 1.0);
                let warp_delta = if warp_rad.abs() > 1e-6 {
                    warp_rad * ((x * warp_freq).sin() * (y * warp_freq).cos())
                } else {
                    0.0
                };
                let delta_angle = (1.0 - k_dir) * rng.gen_range(-PI..PI) + curl_rad + warp_delta;
                angle = (angle + delta_angle).rem_euclid(2.0 * PI);

                let rgba = current_rgba(&color_state, &params_cl);
                color_state.dist_accum += len;
                let period = params_cl.color_transition_pixels.max(1.0);
                if color_state.dist_accum >= period {
                    color_state.dist_accum %= period;
                    color_state.c0 = color_state.c1;
                    color_state.c1 = random_color_vec(&mut rng, &params_cl);
                }

                if params_cl.reflection_enabled {
                    let (nx, ny, new_angle, pieces) = step_with_reflection(
                        x,
                        y,
                        angle,
                        len,
                        &params_cl.reflection_bounds,
                    );
                    for (sx0, sy0, sx1, sy1) in pieces {
                        canvas_cl.draw_segment(
                            sx0,
                            sy0,
                            sx1,
                            sy1,
                            rgba,
                            params_cl.stroke_width,
                            params_cl.opacity,
                        );
                        if params_cl.fractal.enabled {
                            subpath_buf.push(SegmentRecord {
                                x0: sx0,
                                y0: sy0,
                                x1: sx1,
                                y1: sy1,
                                rgba,
                            });
                        }
                    }
                    x = nx;
                    y = ny;
                    angle = new_angle;
                } else {
                    let nx = x + angle.cos() * len;
                    let ny = y + angle.sin() * len;
                    canvas_cl.draw_segment(
                        x,
                        y,
                        nx,
                        ny,
                        rgba,
                        params_cl.stroke_width,
                        params_cl.opacity,
                    );
                    if params_cl.fractal.enabled {
                        subpath_buf.push(SegmentRecord {
                            x0: x,
                            y0: y,
                            x1: nx,
                            y1: ny,
                            rgba,
                        });
                    }
                    x = nx;
                    y = ny;
                }

                let subpath_cap = params_cl.fractal.subpath_length.max(1);
                if params_cl.fractal.enabled && subpath_buf.len() >= subpath_cap {
                    let enabled_ops: Vec<&crate::config::FractalOperator> = params_cl
                        .fractal
                        .operators
                        .iter()
                        .filter(|op| op.enabled)
                        .collect();
                    if !enabled_ops.is_empty() {
                        render_fractal_pipeline(
                            &canvas_cl,
                            &cancel_cl,
                            &subpath_buf,
                            &params_cl,
                            &enabled_ops,
                            0,
                            1.0,
                            params_cl.opacity,
                            0.0,
                        );
                    }
                    subpath_buf.clear();
                }

                batch_counter += 1;
                if batch_counter >= 64 {
                    telem_cl
                        .completed_iterations
                        .fetch_add(batch_counter, Ordering::Relaxed);
                    if let Some((hx, hy)) = telem_cl.active_heads.get(emitter_id) {
                        hx.store(x as i64, Ordering::Relaxed);
                        hy.store(y as i64, Ordering::Relaxed);
                    }
                    batch_counter = 0;
                }

                if params_cl.steps_per_frame_limit > 0 {
                    let per_thread_cap =
                        (params_cl.steps_per_frame_limit / (emitters as u64)).max(1);
                    frame_steps += 1;
                    if frame_steps >= per_thread_cap {
                        let elapsed = frame_timer.elapsed();
                        let target = Duration::from_millis(16);
                        if elapsed < target {
                            thread::sleep(target - elapsed);
                        }
                        frame_timer = Instant::now();
                        frame_steps = 0;
                    }
                }
            }

            if batch_counter > 0 {
                telem_cl
                    .completed_iterations
                    .fetch_add(batch_counter, Ordering::Relaxed);
            }
        });

        handles.push(handle);
    }

    for h in handles {
        let _ = h.join();
    }
}
