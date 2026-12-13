use dashmap::DashMap;
use parking_lot::Mutex;
use std::fs::File;
use std::io::BufWriter;
use std::path::Path;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};

pub const TILE_SIZE: i64 = 256;
pub const TILE_PIXELS: usize = (TILE_SIZE * TILE_SIZE) as usize;
pub const TILE_BYTES: usize = TILE_PIXELS * 4;

pub struct Tile {
    pub data: Mutex<Box<[u8; TILE_BYTES]>>,
    pub version: AtomicU64,
    
}

impl Tile {
    pub fn new(bg: [u8; 4]) -> Self {
        let mut buf = vec![0u8; TILE_BYTES].into_boxed_slice();
        for px in buf.chunks_exact_mut(4) {
            px.copy_from_slice(&bg);
        }
        let arr: Box<[u8; TILE_BYTES]> = buf.try_into().unwrap();
        Self {
            data: Mutex::new(arr),
            version: AtomicU64::new(1),
            
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct CanvasBounds {
    pub min_x: i64,
    pub min_y: i64,
    pub max_x: i64,
    pub max_y: i64,
    pub has_content: bool,
}

pub struct SparseCanvas {
    pub tiles: DashMap<(i32, i32), Tile>,
    pub bg: [u8; 4],
    min_x: AtomicI64,
    min_y: AtomicI64,
    max_x: AtomicI64,
    max_y: AtomicI64,
}

impl SparseCanvas {
    pub fn new(bg: [u8; 4]) -> Self {
        Self {
            tiles: DashMap::new(),
            bg,
            min_x: AtomicI64::new(i64::MAX),
            min_y: AtomicI64::new(i64::MAX),
            max_x: AtomicI64::new(i64::MIN),
            max_y: AtomicI64::new(i64::MIN),
        }
    }

    pub fn bounds(&self) -> CanvasBounds {
        let min_x = self.min_x.load(Ordering::Relaxed);
        if min_x == i64::MAX {
            CanvasBounds {
                min_x: -256,
                min_y: -256,
                max_x: 256,
                max_y: 256,
                has_content: false,
            }
        } else {
            CanvasBounds {
                min_x,
                min_y: self.min_y.load(Ordering::Relaxed),
                max_x: self.max_x.load(Ordering::Relaxed),
                max_y: self.max_y.load(Ordering::Relaxed),
                has_content: true,
            }
        }
    }

    pub fn tile_count(&self) -> usize {
        self.tiles.len()
    }

    pub fn estimated_ram_bytes(&self) -> usize {
        self.tiles.len() * TILE_BYTES
    }

    #[inline]
    fn expand_bounds(&self, x0: i64, y0: i64, x1: i64, y1: i64) {
        self.min_x.fetch_min(x0, Ordering::Relaxed);
        self.min_y.fetch_min(y0, Ordering::Relaxed);
        self.max_x.fetch_max(x1, Ordering::Relaxed);
        self.max_y.fetch_max(y1, Ordering::Relaxed);
    }

    /// Zero-allocation tile-by-tile capsule rasterizer
    #[allow(clippy::too_many_arguments)]
    pub fn draw_segment(
        &self,
        x0: f64,
        y0: f64,
        x1: f64,
        y1: f64,
        rgba: [u8; 4],
        width: f64,
        opacity: f64,
    ) {
        if opacity <= 0.0001 {
            return;
        }

        let radius = (width * 0.5).max(0.5);
        let outer_r = radius + 0.5;
        let inner_r = (radius - 0.5).max(0.0);
        let outer_r_sq = outer_r * outer_r;
        let inner_r_sq = inner_r * inner_r;
        let aa_pad = radius + 1.0;

        let bx0 = (x0.min(x1) - aa_pad).floor() as i64;
        let by0 = (y0.min(y1) - aa_pad).floor() as i64;
        let bx1 = (x0.max(x1) + aa_pad).ceil() as i64;
        let by1 = (y0.max(y1) + aa_pad).ceil() as i64;

        self.expand_bounds(bx0, by0, bx1, by1);

        let dx = x1 - x0;
        let dy = y1 - y0;
        let len_sq = dx * dx + dy * dy;
        let inv_len_sq = if len_sq > 1e-9 { 1.0 / len_sq } else { 0.0 };

        let tx0 = bx0.div_euclid(TILE_SIZE) as i32;
        let tx1 = bx1.div_euclid(TILE_SIZE) as i32;
        let ty0 = by0.div_euclid(TILE_SIZE) as i32;
        let ty1 = by1.div_euclid(TILE_SIZE) as i32;

        let sr = rgba[0] as f32;
        let sg = rgba[1] as f32;
        let sb = rgba[2] as f32;
        let op_f32 = opacity as f32;

        // Iterate directly over the intersected tiles (no HashMap heap allocation)
        for ty in ty0..=ty1 {
            let tile_y_min = (ty as i64) * TILE_SIZE;
            let py_start = by0.max(tile_y_min);
            let py_end = by1.min(tile_y_min + TILE_SIZE - 1);

            for tx in tx0..=tx1 {
                let tile_x_min = (tx as i64) * TILE_SIZE;
                let px_start = bx0.max(tile_x_min);
                let px_end = bx1.min(tile_x_min + TILE_SIZE - 1);

                let tile_ref = self
                    .tiles
                    .entry((tx, ty))
                    .or_insert_with(|| Tile::new(self.bg));
                let mut data = tile_ref.data.lock();
                let mut modified = false;

                for py in py_start..=py_end {
                    let pcf_y = py as f64 + 0.5;
                    let ly = (py - tile_y_min) as usize;
                    let row_base = ly * (TILE_SIZE as usize);

                    for px in px_start..=px_end {
                        let pcf_x = px as f64 + 0.5;
                        let t = if inv_len_sq > 0.0 {
                            (((pcf_x - x0) * dx + (pcf_y - y0) * dy) * inv_len_sq)
                                .clamp(0.0, 1.0)
                        } else {
                            0.0
                        };
                        let cx = x0 + t * dx;
                        let cy = y0 + t * dy;
                        let dist_sq = (pcf_x - cx).powi(2) + (pcf_y - cy).powi(2);

                        if dist_sq >= outer_r_sq {
                            continue;
                        }

                        let coverage = if dist_sq <= inner_r_sq {
                            1.0
                        } else {
                            (outer_r - dist_sq.sqrt()).clamp(0.0, 1.0)
                        };

                        let a = (coverage as f32) * op_f32;
                        if a <= 0.0001 {
                            continue;
                        }

                        let lx = (px - tile_x_min) as usize;
                        let idx = (row_base + lx) * 4;

                        if a >= 0.999 {
                            data[idx] = rgba[0];
                            data[idx + 1] = rgba[1];
                            data[idx + 2] = rgba[2];
                            data[idx + 3] = 255;
                        } else {
                            let inv = 1.0 - a;
                            data[idx] = (sr * a + (data[idx] as f32) * inv) as u8;
                            data[idx + 1] = (sg * a + (data[idx + 1] as f32) * inv) as u8;
                            data[idx + 2] = (sb * a + (data[idx + 2] as f32) * inv) as u8;
                            data[idx + 3] = 255;
                        }
                        modified = true;
                    }
                }

                if modified {
                    tile_ref.version.fetch_add(1, Ordering::Relaxed);
                    
                }
            }
        }
    }

    pub fn export_png_streaming(&self, path: &Path) -> Result<(u32, u32), String> {
        let bounds = self.bounds();
        if !bounds.has_content {
            return Err("Canvas is empty; nothing to save.".to_string());
        }

        let width = (bounds.max_x - bounds.min_x + 1).max(1) as u32;
        let height = (bounds.max_y - bounds.min_y + 1).max(1) as u32;

        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }

        let file = File::create(path).map_err(|e| e.to_string())?;
        let w = BufWriter::with_capacity(1024 * 1024, file);

        let mut encoder = png::Encoder::new(w, width, height);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.set_compression(png::Compression::Fast);

        let mut writer = encoder.write_header().map_err(|e| e.to_string())?;
        let mut stream_writer = writer
            .stream_writer_with_size((width as usize) * 4)
            .map_err(|e| e.to_string())?;

        let row_bytes = (width as usize) * 4;
        let mut row_buf = vec![0u8; row_bytes];

        let tx_start = bounds.min_x.div_euclid(TILE_SIZE) as i32;
        let tx_end = bounds.max_x.div_euclid(TILE_SIZE) as i32;

        for y in bounds.min_y..=bounds.max_y {
            let ty = y.div_euclid(TILE_SIZE) as i32;
            let ly = y.rem_euclid(TILE_SIZE) as usize;

            for px in row_buf.chunks_exact_mut(4) {
                px.copy_from_slice(&self.bg);
            }

            for tx in tx_start..=tx_end {
                if let Some(tile) = self.tiles.get(&(tx, ty)) {
                    let data = tile.data.lock();
                    let tile_world_x0 = (tx as i64) * TILE_SIZE;
                    let x_from = bounds.min_x.max(tile_world_x0);
                    let x_to = bounds.max_x.min(tile_world_x0 + TILE_SIZE - 1);

                    if x_from <= x_to {
                        let count = (x_to - x_from + 1) as usize;
                        let src_lx = (x_from - tile_world_x0) as usize;
                        let dst_x = (x_from - bounds.min_x) as usize;

                        let src_off = (ly * (TILE_SIZE as usize) + src_lx) * 4;
                        let dst_off = dst_x * 4;
                        row_buf[dst_off..dst_off + count * 4]
                            .copy_from_slice(&data[src_off..src_off + count * 4]);
                    }
                }
            }

            use std::io::Write;
            stream_writer
                .write_all(&row_buf)
                .map_err(|e| e.to_string())?;
        }

        stream_writer.finish().map_err(|e| e.to_string())?;
        Ok((width, height))
    }

    /// Exports an exact PNG crop of a given world-space viewport rectangle
    pub fn export_viewport_png(
        &self,
        path: &Path,
        min_x: i64,
        min_y: i64,
        max_x: i64,
        max_y: i64,
    ) -> Result<(u32, u32), String> {
        let x0 = min_x.min(max_x);
        let y0 = min_y.min(max_y);
        let x1 = min_x.max(max_x);
        let y1 = min_y.max(max_y);

        let width = (x1 - x0 + 1).clamp(1, 32_768) as u32;
        let height = (y1 - y0 + 1).clamp(1, 32_768) as u32;
        let clamped_x1 = x0 + (width as i64) - 1;
        let clamped_y1 = y0 + (height as i64) - 1;

        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }

        let file = File::create(path).map_err(|e| e.to_string())?;
        let w = BufWriter::with_capacity(512 * 1024, file);

        let mut encoder = png::Encoder::new(w, width, height);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.set_compression(png::Compression::Fast);

        let mut writer = encoder.write_header().map_err(|e| e.to_string())?;
        let mut stream_writer = writer
            .stream_writer_with_size((width as usize) * 4)
            .map_err(|e| e.to_string())?;

        let mut row_buf = vec![0u8; (width as usize) * 4];
        let tx_start = x0.div_euclid(TILE_SIZE) as i32;
        let tx_end = clamped_x1.div_euclid(TILE_SIZE) as i32;

        for y in y0..=clamped_y1 {
            let ty = y.div_euclid(TILE_SIZE) as i32;
            let ly = y.rem_euclid(TILE_SIZE) as usize;

            for px in row_buf.chunks_exact_mut(4) {
                px.copy_from_slice(&self.bg);
            }

            for tx in tx_start..=tx_end {
                if let Some(tile) = self.tiles.get(&(tx, ty)) {
                    let data = tile.data.lock();
                    let tile_world_x0 = (tx as i64) * TILE_SIZE;
                    let rx_from = x0.max(tile_world_x0);
                    let rx_to = clamped_x1.min(tile_world_x0 + TILE_SIZE - 1);

                    if rx_from <= rx_to {
                        let count = (rx_to - rx_from + 1) as usize;
                        let src_lx = (rx_from - tile_world_x0) as usize;
                        let dst_x = (rx_from - x0) as usize;

                        let src_off = (ly * (TILE_SIZE as usize) + src_lx) * 4;
                        let dst_off = dst_x * 4;
                        row_buf[dst_off..dst_off + count * 4]
                            .copy_from_slice(&data[src_off..src_off + count * 4]);
                    }
                }
            }

            use std::io::Write;
            stream_writer
                .write_all(&row_buf)
                .map_err(|e| e.to_string())?;
        }

        stream_writer.finish().map_err(|e| e.to_string())?;
        Ok((width, height))
    }

}
