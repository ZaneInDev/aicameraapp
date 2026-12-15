use image::{ImageBuffer, Rgba};
use jni::objects::{JByteArray, JClass};
use jni::sys::{jboolean, jbyteArray, jint};
use jni::JNIEnv;
use ort::environment::Environment;
use ort::session::Session;
use ort::value::Tensor;
use std::io::Cursor;
use std::sync::{Mutex, OnceLock};

static ORT_ENV: OnceLock<Result<Environment, String>> = OnceLock::new();
static MODEL_SESSION: Mutex<Option<Session>> = Mutex::new(None);

fn get_or_init_env() -> Result<&'static Environment, String> {
    let res = ORT_ENV.get_or_init(|| {
        ort::init()
            .with_name("aicam")
            .build()
            .map_err(|e| e.to_string())
    });
    match res {
        Ok(env) => Ok(env),
        Err(msg) => Err(msg.clone()),
    }
}

fn build_session_from_bytes(bytes: &[u8]) -> ort::Result<Session> {
    let env = get_or_init_env().map_err(|msg| ort::Error::new(msg))?;
    let mut builder = Session::builder(env)?;
    builder = builder.with_intra_threads(4)?;
    builder.commit_from_memory(bytes)
}

#[no_mangle]
pub extern "system" fn Java_com_example_aicam_RustCameraBridge_initModel(
    env: JNIEnv,
    _class: JClass,
    onnx_bytes: JByteArray,
) -> jboolean {
    if onnx_bytes.is_null() {
        return 0;
    }

    let bytes = match env.convert_byte_array(&onnx_bytes) {
        Ok(b) if !b.is_empty() => b,
        _ => return 0,
    };

    match build_session_from_bytes(&bytes) {
        Ok(session) => {
            if let Ok(mut guard) = MODEL_SESSION.lock() {
                *guard = Some(session);
                return 1;
            }
            0
        }
        Err(_) => 0,
    }
}

#[no_mangle]
pub extern "system" fn Java_com_example_aicam_RustCameraBridge_upscaleAndEncodePng(
    env: JNIEnv,
    _class: JClass,
    rgba_bytes: JByteArray,
    width: jint,
    height: jint,
    scale_factor: jint,
    tile_size: jint,
    tile_overlap: jint,
) -> jbyteArray {
    if width <= 0 || height <= 0 || scale_factor <= 0 {
        return std::ptr::null_mut();
    }

    let w = width as usize;
    let h = height as usize;
    let scale = scale_factor as usize;
    let t_size = if tile_size > 32 { tile_size as usize } else { 128 };
    let overlap = if tile_overlap >= 0 { tile_overlap as usize } else { 16 };

    let src_rgba = match env.convert_byte_array(&rgba_bytes) {
        Ok(buf) if buf.len() == w * h * 4 => buf,
        _ => return std::ptr::null_mut(),
    };

    let out_w = w.saturating_mul(scale);
    let out_h = h.saturating_mul(scale);
    let mut dst_rgba = vec![255u8; out_w * out_h * 4];

    let mut session_guard = match MODEL_SESSION.lock() {
        Ok(g) => g,
        Err(_) => return std::ptr::null_mut(),
    };

    let step = t_size.saturating_sub(overlap).max(1);
    let mut y0 = 0usize;
    while y0 < h {
        let y1 = (y0 + t_size).min(h);
        let tile_h = y1 - y0;

        let mut x0 = 0usize;
        while x0 < w {
            let x1 = (x0 + t_size).min(w);
            let tile_w = x1 - x0;

            let tile_out = match session_guard.as_mut() {
                Some(session) => run_onnx_tile(session, &src_rgba, w, h, x0, y0, tile_w, tile_h, scale),
                None => bilinear_tile(&src_rgba, w, h, x0, y0, tile_w, tile_h, scale),
            };

            let crop_left = if x0 > 0 { (overlap / 2).min(tile_w / 2) } else { 0 };
            let crop_top = if y0 > 0 { (overlap / 2).min(tile_h / 2) } else { 0 };
            let crop_right = if x1 < w { (overlap / 2).min(tile_w / 2) } else { 0 };
            let crop_bottom = if y1 < h { (overlap / 2).min(tile_h / 2) } else { 0 };

            let valid_src_x0 = x0 + crop_left;
            let valid_src_y0 = y0 + crop_top;
            let valid_src_x1 = x1.saturating_sub(crop_right).max(valid_src_x0 + 1);
            let valid_src_y1 = y1.saturating_sub(crop_bottom).max(valid_src_y0 + 1);

            for sy in valid_src_y0..valid_src_y1 {
                let local_sy = sy - y0;
                for dy_s in 0..scale {
                    let out_y = sy * scale + dy_s;
                    let tile_out_y = local_sy * scale + dy_s;
                    for sx in valid_src_x0..valid_src_x1 {
                        let local_sx = sx - x0;
                        for dx_s in 0..scale {
                            let out_x = sx * scale + dx_s;
                            let tile_out_x = local_sx * scale + dx_s;

                            let t_idx = (tile_out_y * (tile_w * scale) + tile_out_x) * 4;
                            let d_idx = (out_y * out_w + out_x) * 4;
                            dst_rgba[d_idx..d_idx + 4].copy_from_slice(&tile_out[t_idx..t_idx + 4]);
                        }
                    }
                }
            }

            if x1 >= w {
                break;
            }
            x0 += step;
        }

        if y1 >= h {
            break;
        }
        y0 += step;
    }

    drop(session_guard);

    let img_buf: ImageBuffer<Rgba<u8>, Vec<u8>> =
        match ImageBuffer::from_raw(out_w as u32, out_h as u32, dst_rgba) {
            Some(buf) => buf,
            None => return std::ptr::null_mut(),
        };

    let mut png_bytes: Vec<u8> = Vec::new();
    if image::DynamicImage::ImageRgba8(img_buf)
        .write_to(&mut Cursor::new(&mut png_bytes), image::ImageFormat::Png)
        .is_err()
    {
        return std::ptr::null_mut();
    }

    match env.byte_array_from_slice(&png_bytes) {
        Ok(arr) => arr.into_raw(),
        Err(_) => std::ptr::null_mut(),
    }
}

fn run_onnx_tile(
    session: &mut Session,
    src_rgba: &[u8],
    src_w: usize,
    src_h: usize,
    x0: usize,
    y0: usize,
    tile_w: usize,
    tile_h: usize,
    scale: usize,
) -> Vec<u8> {
    let plane_len = tile_w * tile_h;
    let mut nchw = vec![0.0f32; 3 * plane_len];

    for ty in 0..tile_h {
        let sy = y0 + ty;
        for tx in 0..tile_w {
            let sx = x0 + tx;
            let idx = (sy * src_w + sx) * 4;
            let p_idx = ty * tile_w + tx;
            nchw[p_idx] = (src_rgba[idx] as f32) / 255.0;
            nchw[plane_len + p_idx] = (src_rgba[idx + 1] as f32) / 255.0;
            nchw[2 * plane_len + p_idx] = (src_rgba[idx + 2] as f32) / 255.0;
        }
    }

    let tensor = match Tensor::from_array(([1usize, 3, tile_h, tile_w], nchw)) {
        Ok(t) => t,
        Err(_) => return bilinear_tile(src_rgba, src_w, src_h, x0, y0, tile_w, tile_h, scale),
    };

    let outputs = match session.run(ort::inputs![tensor]) {
        Ok(out) => out,
        Err(_) => return bilinear_tile(src_rgba, src_w, src_h, x0, y0, tile_w, tile_h, scale),
    };

    let (shape, data) = match outputs[0].try_extract_tensor::<f32>() {
        Ok(pair) => pair,
        Err(_) => return bilinear_tile(src_rgba, src_w, src_h, x0, y0, tile_w, tile_h, scale),
    };

    let dims: &[i64] = shape.as_ref();
    if dims.len() != 4 {
        return bilinear_tile(src_rgba, src_w, src_h, x0, y0, tile_w, tile_h, scale);
    }

    let out_h = dims[2] as usize;
    let out_w = dims[3] as usize;
    let out_plane = out_w * out_h;
    if data.len() < 3 * out_plane {
        return bilinear_tile(src_rgba, src_w, src_h, x0, y0, tile_w, tile_h, scale);
    }

    let mut out_rgba = vec![255u8; out_w * out_h * 4];
    for oy in 0..out_h {
        for ox in 0..out_w {
            let p_idx = oy * out_w + ox;
            let r = (data[p_idx].clamp(0.0, 1.0) * 255.0).round() as u8;
            let g = (data[out_plane + p_idx].clamp(0.0, 1.0) * 255.0).round() as u8;
            let b = (data[2 * out_plane + p_idx].clamp(0.0, 1.0) * 255.0).round() as u8;
            let idx = p_idx * 4;
            out_rgba[idx] = r;
            out_rgba[idx + 1] = g;
            out_rgba[idx + 2] = b;
            out_rgba[idx + 3] = 255;
        }
    }

    out_rgba
}

fn bilinear_tile(
    src_rgba: &[u8],
    src_w: usize,
    src_h: usize,
    x0: usize,
    y0: usize,
    tile_w: usize,
    tile_h: usize,
    scale: usize,
) -> Vec<u8> {
    let dst_w = tile_w * scale;
    let dst_h = tile_h * scale;
    let mut dst = vec![255u8; dst_w * dst_h * 4];

    for ty in 0..dst_h {
        let sy_f = (y0 as f32) + ((ty as f32 + 0.5) / (scale as f32)) - 0.5;
        let sy0 = sy_f.floor().clamp(0.0, (src_h.saturating_sub(1)) as f32) as usize;
        let sy1 = (sy0 + 1).min(src_h.saturating_sub(1));
        let wy = (sy_f - (sy0 as f32)).clamp(0.0, 1.0);

        for tx in 0..dst_w {
            let sx_f = (x0 as f32) + ((tx as f32 + 0.5) / (scale as f32)) - 0.5;
            let sx0 = sx_f.floor().clamp(0.0, (src_w.saturating_sub(1)) as f32) as usize;
            let sx1 = (sx0 + 1).min(src_w.saturating_sub(1));
            let wx = (sx_f - (sx0 as f32)).clamp(0.0, 1.0);

            for c in 0..4 {
                let p00 = src_rgba[(sy0 * src_w + sx0) * 4 + c] as f32;
                let p10 = src_rgba[(sy0 * src_w + sx1) * 4 + c] as f32;
                let p01 = src_rgba[(sy1 * src_w + sx0) * 4 + c] as f32;
                let p11 = src_rgba[(sy1 * src_w + sx1) * 4 + c] as f32;

                let top = p00 * (1.0 - wx) + p10 * wx;
                let bot = p01 * (1.0 - wx) + p11 * wx;
                let val = (top * (1.0 - wy) + bot * wy).round().clamp(0.0, 255.0) as u8;
                dst[(ty * dst_w + tx) * 4 + c] = val;
            }
        }
    }

    dst
}
