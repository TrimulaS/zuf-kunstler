use crate::canvas::SparseCanvas;
use crate::config::{ColorSpaceMode, RadiusVectorParams, RectBounds, SpawnMode};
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
    c0: [f32; 3], // Either Oklab [L, a, b] or linear [R, G, B]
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

/// Ray-marches a step inside a bounding rectangle with exact angle-of-incidence = angle-of-reflection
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
                // Corner hit
                angle = (-vy).atan2(-vx);
            } else if tx < ty {
                // Vertical wall reflection
                angle = vy.atan2(-vx);
            } else {
                // Horizontal wall reflection
                angle = (-vy).atan2(vx);
            }
            bounces += 1;
        }
    }

    (x, y, angle, sub_segments)
}

/// Recursively renders scaled, rotated, and optionally mirrored replicas of a recorded sub-path
fn render_fractal_replicas(
    canvas: &SparseCanvas,
    cancel: &AtomicBool,
    subpath: &[SegmentRecord],
    params: &RadiusVectorParams,
    depth: usize,
    parent_scale: f64,
    parent_angle: f64,
    anchor_x: f64,
    anchor_y: f64,
) {
    if depth == 0 || subpath.is_empty() || cancel.load(Ordering::Relaxed) {
        return;
    }

    let origin_x = subpath[0].x0;
    let origin_y = subpath[0].y0;
    let base_rot = params.fractal.rotation_offset_deg.to_radians();
    let scale = parent_scale * params.fractal.scale_decay;
    let stroke_w = (params.stroke_width * scale).max(0.75);
    let opacity = (params.opacity * 0.85).clamp(0.02, 1.0);

    for r in 1..=params.fractal.replica_count {
        let theta = parent_angle + base_rot * (r as f64);
        let cos_t = theta.cos();
        let sin_t = theta.sin();
        let mirror_y = if params.fractal.mirror_alternate && r % 2 == 1 {
            -1.0
        } else {
            1.0
        };

        let transform = |px: f64, py: f64| -> (f64, f64) {
            let dx = (px - origin_x) * scale;
            let dy = (py - origin_y) * scale * mirror_y;
            (
                anchor_x + dx * cos_t - dy * sin_t,
                anchor_y + dx * sin_t + dy * cos_t,
            )
        };

        for seg in subpath {
            let (tx0, ty0) = transform(seg.x0, seg.y0);
            let (tx1, ty1) = transform(seg.x1, seg.y1);
            canvas.draw_segment(tx0, ty0, tx1, ty1, seg.rgba, stroke_w, opacity);
        }

        if depth > 1 {
            let last = subpath.last().unwrap();
            let (next_anchor_x, next_anchor_y) = transform(last.x1, last.y1);
            render_fractal_replicas(
                canvas,
                cancel,
                subpath,
                params,
                depth - 1,
                scale,
                theta,
                next_anchor_x,
                next_anchor_y,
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
    cancel_flag: Arc<AtomicBool>,
    telemetry: Arc<RunTelemetry>,
) {
    let emitters = params.emitter_count.max(1);
    let base_seed = params.seed.unwrap_or_else(|| rand::thread_rng().gen());
    let total_iters = params.total_iterations;

    let mut handles = Vec::with_capacity(emitters);

    for emitter_id in 0..emitters {
        let canvas_cl = Arc::clone(&canvas);
        let params_cl = params.clone();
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
            let curl_rad = params_cl.angular_curl_deg.to_radians();

            let mut color_state = ColorState {
                c0: random_color_vec(&mut rng, &params_cl),
                c1: random_color_vec(&mut rng, &params_cl),
                dist_accum: 0.0,
            };

            let subpath_cap = params_cl.fractal.subpath_length.max(1);
            let mut subpath_buf: Vec<SegmentRecord> = Vec::with_capacity(subpath_cap);

            let mut batch_counter: u64 = 0;
            let mut frame_timer = Instant::now();
            let mut frame_steps: u64 = 0;

            for _ in 0..per_thread_iters {
                if cancel_cl.load(Ordering::Relaxed) {
                    break;
                }

                // 1. Segment Length: L = n * (c + (1 - c) * rand(0..1))
                let c = params_cl.length_determinism.clamp(0.0, 1.0);
                let len = params_cl.segment_length * (c + (1.0 - c) * rng.gen::<f64>());

                // 2. Direction / Angle Continuity
                let k_dir = params_cl.direction_continuity.clamp(0.0, 1.0);
                let delta_angle = (1.0 - k_dir) * rng.gen_range(-PI..PI) + curl_rad;
                angle = (angle + delta_angle).rem_euclid(2.0 * PI);

                // 3. Color interpolation along traveled distance
                let rgba = current_rgba(&color_state, &params_cl);
                color_state.dist_accum += len;
                let period = params_cl.color_transition_pixels.max(1.0);
                if color_state.dist_accum >= period {
                    color_state.dist_accum %= period;
                    color_state.c0 = color_state.c1;
                    color_state.c1 = random_color_vec(&mut rng, &params_cl);
                }

                // 4. Step with optional Boundary Reflection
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

                // 5. Fractal Replication trigger when subpath buffer completes
                if params_cl.fractal.enabled && subpath_buf.len() >= subpath_cap {
                    let anchor = subpath_buf.last().unwrap();
                    render_fractal_replicas(
                        &canvas_cl,
                        &cancel_cl,
                        &subpath_buf,
                        &params_cl,
                        params_cl.fractal.recursion_depth.min(4),
                        1.0,
                        0.0,
                        anchor.x1,
                        anchor.y1,
                    );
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

                // Optional speed throttle so user can watch growth in slow-motion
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
