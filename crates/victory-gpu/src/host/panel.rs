//! Diagnostics: the run's numbers on the picture (`VICTORY_PANEL=1`; off by
//! default; F3 shows and hides it while our window has the focus): a sleek
//! translucent dark HUD in the chosen corner (drawn with alpha blending,
//! [`BOX_OPACITY`]; text and bars keep a solid outline) with large coloured
//! FPS, live frame-time graph, GPU/VRAM/RAM stats and per-core CPU bars, so
//! that a screenshot carries them. Made again four times a second from the
//! counters of the frame-rate line, memory and textures; a frame itself blends
//! the box out of a buffer in the card's memory onto the swap chain's buffer
//! (falling back to a copy if the target is not a render target).

use std::collections::VecDeque;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{GetAsyncKeyState, VK_F3};
use windows_sys::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, GetWindowThreadProcessId};

use super::{Host, HostList, transition};

/// How often the overlay redraws its buffer.
const EVERY: Duration = Duration::from_millis(250);

/// Base 5x7 glyph bitmap size.
const GLYPH: (u32, u32) = (5, 7);

/// Logical canvas dimensions (1x at <=1600p, 2x at 4K).
const BASE_W: u32 = 570;
const BASE_H: u32 = 120;

/// Logical dimensions of the automatic shader-compilation banner.
const BANNER_W: u32 = 480;
const BANNER_H: u32 = 56;

/// How many recent frames the live frame-time graph keeps.
const HISTORY: usize = 172;

/// The texts are put into one of these in turn: the card reads the others,
/// at most a second old.
const UPLOADS: usize = 4;

/// How much of the picture behind the HUD box hides (of 255): the scene and
/// title interface show through the rest. Text and a 1-pixel halo around it
/// stay solid for readability.
const BOX_OPACITY: u8 = 140;

/// The HUD box drawn with alpha blending: pixels as R8G8B8A8 words in the
/// card's buffer, each carrying its opacity, read by a pixel shader.
const BLEND_SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=4, b0), DescriptorTable(SRV(t0))"
cbuffer C : register(b0) { uint pitch_words; uint origin_x; uint origin_y; uint linearize; };
ByteAddressBuffer picture : register(t0);
[RootSignature(RS)]
float4 vs(uint id : SV_VertexID) : SV_Position {
    float2 uv = float2((id << 1) & 2, id & 2);
    return float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
}
[RootSignature(RS)]
float4 ps(float4 at : SV_Position) : SV_Target {
    uint2 q = uint2(at.xy) - uint2(origin_x, origin_y);
    uint v = picture.Load((q.y * pitch_words + q.x) * 4);
    float4 c = float4(v & 255, (v >> 8) & 255, (v >> 16) & 255, v >> 24) / 255.0;
    if (linearize != 0) c.rgb *= c.rgb;
    return c;
}
"#;

/// The blending pass's root signature and shaders, made once.
struct BlendCode {
    root: ID3D12RootSignature,
    vs: Vec<u8>,
    ps: Vec<u8>,
}
// SAFETY: D3D12 objects are free-threaded; the code is only read.
unsafe impl Send for BlendCode {}
// SAFETY: as above.
unsafe impl Sync for BlendCode {}

fn blend_code(host: &Host) -> Option<&'static BlendCode> {
    static CODE: OnceLock<Option<BlendCode>> = OnceLock::new();
    CODE.get_or_init(|| {
        use windows::core::s;
        let made = || -> windows::core::Result<BlendCode> {
            let vs = super::compile(BLEND_SOURCE, s!("vs"), s!("vs_5_1"))?;
            let ps = super::compile(BLEND_SOURCE, s!("ps"), s!("ps_5_1"))?;
            // SAFETY: the root signature is inside the shader.
            let root = unsafe { host.device.CreateRootSignature(0, &vs)? };
            Ok(BlendCode { root, vs, ps })
        };
        made().inspect_err(|e| tracing::warn!(error = %e, "the panel is copied, not blended")).ok()
    })
    .as_ref()
}

/// The blending pass for the format `format` of what it is drawn on.
fn blend_pipeline(host: &Host, code: &BlendCode, format: DXGI_FORMAT) -> Option<ID3D12PipelineState> {
    let bytecode = |b: &[u8]| D3D12_SHADER_BYTECODE { pShaderBytecode: b.as_ptr().cast(), BytecodeLength: b.len() };
    let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        // SAFETY: a borrowed pointer, valid through the call.
        pRootSignature: unsafe { std::mem::transmute_copy(&code.root) },
        VS: bytecode(&code.vs),
        PS: bytecode(&code.ps),
        SampleMask: u32::MAX,
        RasterizerState: D3D12_RASTERIZER_DESC {
            FillMode: D3D12_FILL_MODE_SOLID,
            CullMode: D3D12_CULL_MODE_NONE,
            ..Default::default()
        },
        PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
        NumRenderTargets: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        ..Default::default()
    };
    desc.RTVFormats[0] = format;
    // Standard Porter-Duff Source-Over premultiplied alpha: keeps opaque back
    // buffers at alpha=1 and writes valid premultiplied (rgb*a, a) onto a
    // transparent UI plane for downstream premultiplied composition.
    desc.BlendState.RenderTarget[0] = D3D12_RENDER_TARGET_BLEND_DESC {
        BlendEnable: true.into(),
        SrcBlend: D3D12_BLEND_SRC_ALPHA,
        DestBlend: D3D12_BLEND_INV_SRC_ALPHA,
        BlendOp: D3D12_BLEND_OP_ADD,
        SrcBlendAlpha: D3D12_BLEND_ONE,
        DestBlendAlpha: D3D12_BLEND_INV_SRC_ALPHA,
        BlendOpAlpha: D3D12_BLEND_OP_ADD,
        RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
        ..Default::default()
    };
    // SAFETY: a complete description.
    unsafe { host.device.CreateGraphicsPipelineState(&desc) }
        .inspect_err(|e| tracing::warn!(error = %e, ?format, "the panel is copied, not blended"))
        .ok()
}

// Palette (sRGB 0..255).
const BG: [u8; 3] = [14, 14, 16];
/// Monitoring-overlay text colours: names, values, FPS label.
const CYAN: [u8; 3] = [120, 220, 230];
const ORANGE_T: [u8; 3] = [245, 140, 50];
const PINK: [u8; 3] = [240, 90, 160];
const BAR_BG: [u8; 3] = [38, 38, 42];
const WHITE: [u8; 3] = [236, 236, 238];
const MUTED: [u8; 3] = [150, 150, 156];
/// AMD red marks the good state (was green); slower frames darker red, spikes gray.
const YELLOW: [u8; 3] = [196, 62, 66];
const ORANGE: [u8; 3] = [140, 46, 50];

fn asked() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_PANEL"))
}

/// Whether it is shown now.
fn shown() -> &'static AtomicBool {
    static SHOWN: OnceLock<AtomicBool> = OnceLock::new();
    SHOWN.get_or_init(|| AtomicBool::new(asked()))
}

/// F3 was pressed since the last call, with one of our windows in front.
fn pressed() -> bool {
    static DOWN: AtomicBool = AtomicBool::new(false);
    // SAFETY: a plain query.
    let down = unsafe { GetAsyncKeyState(i32::from(VK_F3)) } < 0;
    if DOWN.swap(down, Ordering::Relaxed) || !down {
        return false;
    }
    let mut process = 0;
    // SAFETY: plain queries; room for the answer.
    unsafe { GetWindowThreadProcessId(GetForegroundWindow(), &mut process) };
    process == std::process::id()
}

/// Seven rows of five dots, the leftmost the highest bit.
#[rustfmt::skip]
const fn glyph(c: u8) -> [u8; 7] {
    match c {
        b'0' => [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
        b'1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        b'2' => [0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111],
        b'3' => [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110],
        b'4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        b'5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
        b'6' => [0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110],
        b'7' => [0b11111, 0b00001, 0b00010, 0b00010, 0b00100, 0b00100, 0b00100],
        b'8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
        b'9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100],
        b'A' => [0b00100, 0b01010, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001],
        b'B' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110],
        b'C' => [0b01111, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b01111],
        b'D' => [0b11110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11110],
        b'E' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111],
        b'F' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000],
        b'G' => [0b01111, 0b10000, 0b10000, 0b10011, 0b10001, 0b10001, 0b01111],
        b'H' => [0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        b'I' => [0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        b'J' => [0b00111, 0b00010, 0b00010, 0b00010, 0b00010, 0b10010, 0b01100],
        b'K' => [0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001],
        b'L' => [0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111],
        b'M' => [0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001],
        b'N' => [0b10001, 0b11001, 0b11001, 0b10101, 0b10011, 0b10011, 0b10001],
        b'O' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        b'P' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000],
        b'Q' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101],
        b'R' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001],
        b'S' => [0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110],
        b'T' => [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        b'U' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        b'V' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100],
        b'W' => [0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001],
        b'X' => [0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001],
        b'Y' => [0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100],
        b'Z' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111],
        b'.' => [0, 0, 0, 0, 0, 0b01100, 0b01100],
        b'/' => [0b00001, 0b00010, 0b00010, 0b00100, 0b01000, 0b01000, 0b10000],
        b'-' => [0, 0, 0, 0b11111, 0, 0, 0],
        b'>' => [0b10000, 0b01000, 0b00100, 0b00010, 0b00100, 0b01000, 0b10000],
        b'|' => [0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        b'%' => [0b11001, 0b11010, 0b00010, 0b00100, 0b01000, 0b01011, 0b10011],
        b':' => [0, 0b00100, 0b00100, 0, 0b00100, 0b00100, 0],
        b' ' => [0; 7],
        _ => [0b11111, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11111],
    }
}

/// Corner where the HUD box is copied (`VICTORY_PANEL_POS=top-right|top-left|bottom-right|bottom-left`).
/// Defaults to `top-right` so the overlay never obscures top-left quest objectives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Corner {
    TopRight,
    TopLeft,
    BottomRight,
    BottomLeft,
}

fn corner() -> Corner {
    static CORNER: OnceLock<Corner> = OnceLock::new();
    *CORNER.get_or_init(|| {
        let v = std::env::var("VICTORY_PANEL_POS").unwrap_or_default();
        match v.trim().to_ascii_lowercase().as_str() {
            "top-right" | "tr" | "right" => Corner::TopRight,
            "bottom-right" | "br" => Corner::BottomRight,
            "bottom-left" | "bl" => Corner::BottomLeft,
            _ => Corner::TopLeft,
        }
    })
}

fn panel_origin(corner: Corner, screen: (u32, u32), box_size: (u32, u32)) -> (u32, u32) {
    let w = box_size.0.min(screen.0);
    let h = box_size.1.min(screen.1);
    match corner {
        Corner::TopLeft => (0, 0),
        Corner::TopRight => (screen.0.saturating_sub(w), 0),
        Corner::BottomLeft => (0, screen.1.saturating_sub(h)),
        Corner::BottomRight => (screen.0.saturating_sub(w), screen.1.saturating_sub(h)),
    }
}

/// The box's size in pixels.
const fn size(scale: u32) -> (u32, u32) {
    (BASE_W * scale, BASE_H * scale)
}

/// Integer scale for the swap-chain height: 1x up to 1440p, 2x at 4K.
fn scale(height: u32) -> u32 {
    if height >= 1800 { 2 } else { 1 }
}

/// Bytes per pixel for a supported swap-chain format.
fn bpp(format: DXGI_FORMAT) -> Option<usize> {
    match format {
        DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_B8G8R8A8_UNORM | DXGI_FORMAT_R10G10B10A2_UNORM => Some(4),
        DXGI_FORMAT_R16G16B16A16_FLOAT => Some(8),
        _ => None,
    }
}

/// IEEE 754 binary16 encoding for a non-negative float in `[0, 1]`.
fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let exp = ((bits >> 23) & 0xff) as i32 - 127;
    let mant = bits & 0x7f_ffff;
    if exp < -14 {
        return 0;
    }
    let h_exp = ((exp + 15).clamp(0, 31) as u16) << 10;
    let h_mant = (mant >> 13) as u16;
    h_exp | h_mant
}

/// Encodes an RGB colour into `dst` (length == `bpp(format)`).
fn encode(format: DXGI_FORMAT, [r, g, b]: [u8; 3], dst: &mut [u8]) {
    match format {
        DXGI_FORMAT_R8G8B8A8_UNORM => dst[..4].copy_from_slice(&[r, g, b, 0xFF]),
        DXGI_FORMAT_B8G8R8A8_UNORM => dst[..4].copy_from_slice(&[b, g, r, 0xFF]),
        DXGI_FORMAT_R10G10B10A2_UNORM => {
            let r10 = (u32::from(r) * 1023 / 255) & 0x3FF;
            let g10 = (u32::from(g) * 1023 / 255) & 0x3FF;
            let b10 = (u32::from(b) * 1023 / 255) & 0x3FF;
            let word = r10 | (g10 << 10) | (b10 << 20) | (0x3 << 30);
            dst[..4].copy_from_slice(&word.to_le_bytes());
        }
        DXGI_FORMAT_R16G16B16A16_FLOAT => {
            let to_h = |c: u8| {
                let s = f32::from(c) / 255.0;
                // Linearize roughly for HDR/scRGB swap chains.
                f32_to_f16(s * s)
            };
            dst[0..2].copy_from_slice(&to_h(r).to_le_bytes());
            dst[2..4].copy_from_slice(&to_h(g).to_le_bytes());
            dst[4..6].copy_from_slice(&to_h(b).to_le_bytes());
            dst[6..8].copy_from_slice(&0x3C00u16.to_le_bytes());
        }
        _ => {}
    }
}

/// Simple RGB software canvas in logical coordinates (`BASE_W x BASE_H`).
struct Canvas {
    w: usize,
    h: usize,
    rgb: Vec<[u8; 3]>,
}

impl Canvas {
    fn new(w: u32, h: u32, fill: [u8; 3]) -> Canvas {
        Canvas { w: w as usize, h: h as usize, rgb: vec![fill; (w * h) as usize] }
    }

    fn rect(&mut self, x: u32, y: u32, w: u32, h: u32, color: [u8; 3]) {
        let x1 = (x + w).min(self.w as u32) as usize;
        let y1 = (y + h).min(self.h as u32) as usize;
        for yy in (y as usize).min(y1)..y1 {
            self.rgb[yy * self.w + (x as usize).min(x1)..yy * self.w + x1].fill(color);
        }
    }

    fn border(&mut self, x: u32, y: u32, w: u32, h: u32, color: [u8; 3]) {
        if w == 0 || h == 0 {
            return;
        }
        self.rect(x, y, w, 1, color);
        self.rect(x, y + h - 1, w, 1, color);
        self.rect(x, y, 1, h, color);
        self.rect(x + w - 1, y, 1, h, color);
    }

    /// Draws `text` at `(x, y)` with integer glyph pixel size `px` (`2` => 10x14).
    /// Returns the ending `x` coordinate.
    fn text(&mut self, mut x: u32, y: u32, px: u32, color: [u8; 3], text: &str) -> u32 {
        let step = (GLYPH.0 + 1) * px;
        for ch in text.bytes() {
            let bits = glyph(ch.to_ascii_uppercase());
            for (row, &mask) in bits.iter().enumerate() {
                if mask == 0 {
                    continue;
                }
                for col in 0..GLYPH.0 {
                    if (mask >> (GLYPH.0 - 1 - col)) & 1 != 0 {
                        self.rect(x + col * px, y + row as u32 * px, px, px, color);
                    }
                }
            }
            x += step;
        }
        x
    }

    /// Packs the logical canvas scaled by `scale` into swap-chain bytes.
    fn pack(&self, scale: u32, format: DXGI_FORMAT, pitch: usize) -> Vec<u8> {
        let bytes = bpp(format).unwrap_or(4);
        let s = scale as usize;
        let out_h = self.h * s;
        let mut out = vec![0u8; pitch * out_h];
        let mut enc = [0u8; 8];
        for y in 0..self.h {
            let top = (y * s) * pitch;
            for x in 0..self.w {
                encode(format, self.rgb[y * self.w + x], &mut enc[..bytes]);
                for i in 0..s {
                    let at = top + (x * s + i) * bytes;
                    out[at..at + bytes].copy_from_slice(&enc[..bytes]);
                }
            }
            for i in 1..s {
                out.copy_within(top..top + pitch, top + i * pitch);
            }
        }
        out
    }

    /// Packs the logical canvas scaled by `scale` as R8G8B8A8 words with alpha
    /// opacity for the blending pass: ink pixels and their 8-neighbours stay
    /// solid (255), while pure background pixels get [`BOX_OPACITY`].
    fn pack_blend(&self, scale: u32, pitch: usize) -> Vec<u8> {
        let s = scale as usize;
        let out_h = self.h * s;
        let mut out = vec![0u8; pitch * out_h];
        let ink = |x: isize, y: isize| {
            x >= 0
                && y >= 0
                && (x as usize) < self.w
                && (y as usize) < self.h
                && self.rgb[y as usize * self.w + x as usize] != BG
        };
        for y in 0..self.h {
            let top = (y * s) * pitch;
            for x in 0..self.w {
                let rgb = self.rgb[y * self.w + x];
                let (xi, yi) = (x as isize, y as isize);
                let solid = rgb != BG || (-1..=1).any(|dy| (-1..=1).any(|dx| ink(xi + dx, yi + dy)));
                let rgba = [rgb[0], rgb[1], rgb[2], if solid { 255 } else { BOX_OPACITY }];
                for i in 0..s {
                    let at = top + (x * s + i) * 4;
                    out[at..at + 4].copy_from_slice(&rgba);
                }
            }
            for i in 1..s {
                out.copy_within(top..top + pitch, top + i * pitch);
            }
        }
        out
    }
}

/// Private committed bytes of the current process.
fn process_private_bytes() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    c.PagefileUsage as u64
}

/// CPU brand name from CPUID (`0x80000002..=0x80000004`), trimmed.
fn cpu_name() -> &'static str {
    static NAME: OnceLock<String> = OnceLock::new();
    NAME.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            let mut raw = [0u8; 48];
            for (i, leaf) in (0x8000_0002u32..=0x8000_0004).enumerate() {
                let r = std::arch::x86_64::__cpuid(leaf);
                raw[i * 16..i * 16 + 4].copy_from_slice(&r.eax.to_le_bytes());
                raw[i * 16 + 4..i * 16 + 8].copy_from_slice(&r.ebx.to_le_bytes());
                raw[i * 16 + 8..i * 16 + 12].copy_from_slice(&r.ecx.to_le_bytes());
                raw[i * 16 + 12..i * 16 + 16].copy_from_slice(&r.edx.to_le_bytes());
            }
            let s = String::from_utf8_lossy(&raw);
            let clean = s
                .trim_matches(|c: char| c == '\0' || c.is_whitespace())
                .replace("8-Core Processor", "")
                .replace("16-Core Processor", "")
                .replace("12-Core Processor", "")
                .replace("6-Core Processor", "")
                .replace("Processor", "");
            clean.split_whitespace().collect::<Vec<_>>().join(" ")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            "CPU".to_owned()
        }
    })
}

/// Name and dedicated capacity of the adapter used for this sample.
fn gpu_info(host: &Host) -> (String, Option<u64>) {
    let Some(adapter) = host.adapter.as_ref() else {
        return ("GPU".to_owned(), None);
    };
    // SAFETY: plain DXGI descriptor query.
    let Ok(desc) = (unsafe { adapter.GetDesc1() }) else {
        return ("GPU".to_owned(), None);
    };
    let end = desc.Description.iter().position(|&c| c == 0).unwrap_or(desc.Description.len());
    let name = String::from_utf16_lossy(&desc.Description[..end]).trim().to_owned();
    (if name.is_empty() { "GPU".to_owned() } else { name }, Some(desc.DedicatedVideoMemory as u64))
}

/// System RAM: `(used_phys, total_phys, used_commit, total_commit)` in bytes.
fn system_memory() -> (u64, u64, u64, u64) {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: plain sized query.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
    if unsafe { GlobalMemoryStatusEx(&mut m) } == 0 {
        return (0, 0, 0, 0);
    }
    (
        m.ullTotalPhys.saturating_sub(m.ullAvailPhys),
        m.ullTotalPhys,
        m.ullTotalPageFile.saturating_sub(m.ullAvailPageFile),
        m.ullTotalPageFile,
    )
}

/// The PC's memory as `32GB DDR5-6000`: installed size, the modules' type and
/// the speed they run at, as Task Manager shows it (SMBIOS memory devices: the
/// configured speed, else the rated one). What is not known is left out.
fn ram_name() -> &'static str {
    use windows_sys::Win32::System::SystemInformation::{GetPhysicallyInstalledSystemMemory, GetSystemFirmwareTable};
    static NAME: OnceLock<String> = OnceLock::new();
    NAME.get_or_init(|| {
        let mut kb = 0u64;
        // SAFETY: a plain query into our variable.
        let gb = if unsafe { GetPhysicallyInstalledSystemMemory(&mut kb) } != 0 { (kb as f64 / 1_048_576.0).round() as u64 } else { 0 };
        const RSMB: u32 = 0x5253_4D42;
        // SAFETY: a size query, then the table into a buffer of that size.
        let size = unsafe { GetSystemFirmwareTable(RSMB, 0, std::ptr::null_mut(), 0) };
        let mut raw = vec![0u8; size as usize];
        let got = if size > 8 { unsafe { GetSystemFirmwareTable(RSMB, 0, raw.as_mut_ptr(), size) } } else { 0 };
        // The table follows an 8-byte header (`RawSMBIOSData`).
        let (kind, speed) = if got > 8 { memory_from_smbios(&raw[8..got.min(size) as usize]) } else { (None, 0) };
        let size = if gb > 0 { format!("{gb}GB") } else { String::new() };
        let text = match (kind, speed) {
            (Some(k), 1..) => format!("{size} {k}-{speed}"),
            (Some(k), 0) => format!("{size} {k}"),
            (None, 1..) => format!("{size} RAM {speed}MT/S"),
            (None, 0) => format!("{size} RAM"),
        };
        text.trim().to_owned()
    })
}

/// The memory devices (SMBIOS type 17) of a raw SMBIOS table: their type's
/// name and the highest speed in MT/s (configured where given, else rated).
fn memory_from_smbios(table: &[u8]) -> (Option<&'static str>, u32) {
    let (mut kind, mut speed) = (None, 0u32);
    let mut at = 0usize;
    while at + 4 <= table.len() {
        let (ty, len) = (table[at], usize::from(table[at + 1]));
        if len < 4 || at + len > table.len() {
            break;
        }
        let f = &table[at..at + len];
        let word = |o: usize| f.get(o..o + 2).map(|b| u16::from_le_bytes([b[0], b[1]]));
        let dword = |o: usize| f.get(o..o + 4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
        // Speed fields: 0 unknown, 0xFFFF the extended dword instead.
        let mts = |o: usize, ext: usize| match word(o) {
            Some(0xFFFF) => dword(ext).unwrap_or(0),
            Some(v) => u32::from(v),
            None => 0,
        };
        if ty == 17 && word(0x0C).is_some_and(|size| size != 0) {
            kind = kind.or(match f.get(0x12) {
                Some(0x18) => Some("DDR3"),
                Some(0x1A) => Some("DDR4"),
                Some(0x1D) => Some("LPDDR3"),
                Some(0x1E) => Some("LPDDR4"),
                Some(0x22) => Some("DDR5"),
                Some(0x23) => Some("LPDDR5"),
                _ => None,
            });
            let configured = mts(0x20, 0x58);
            speed = speed.max(if configured > 0 { configured } else { mts(0x15, 0x54) });
        }
        if ty == 127 {
            break;
        }
        // The structure's strings follow it, ended by two zero bytes.
        let mut end = at + len;
        while end + 1 < table.len() && (table[end], table[end + 1]) != (0, 0) {
            end += 1;
        }
        at = end + 2;
    }
    (kind, speed)
}

/// Per-logical-CPU utilization tracker via `NtQuerySystemInformation(8)`.
#[derive(Default)]
struct CpuMeter {
    prev: Vec<(i64, i64)>,
    total_pct: f32,
    cores_pct: Vec<f32>,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct SysProcPerfInfo {
    idle: i64,
    kernel: i64,
    user: i64,
    dpc: i64,
    interrupt: i64,
    interrupt_count: u32,
    _pad: u32,
}

impl CpuMeter {
    fn sample(&mut self) {
        use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
        type NtQuery = unsafe extern "system" fn(u32, *mut u8, u32, *mut u32) -> i32;
        static FN: OnceLock<Option<NtQuery>> = OnceLock::new();
        let query = *FN.get_or_init(|| {
            // SAFETY: querying ntdll export by name.
            unsafe {
                let ntdll = GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
                if ntdll.is_null() {
                    return None;
                }
                let p = GetProcAddress(ntdll, c"NtQuerySystemInformation".as_ptr().cast())?;
                Some(std::mem::transmute::<unsafe extern "system" fn() -> isize, NtQuery>(p))
            }
        });
        let Some(query) = query else { return };
        let n = std::thread::available_parallelism().map_or(8, |n| n.get()).min(64);
        let mut buf = vec![SysProcPerfInfo::default(); n];
        let mut ret = 0u32;
        // SystemProcessorPerformanceInformation = 8.
        // SAFETY: querying SystemProcessorPerformanceInformation into sized buffer.
        let status = unsafe {
            query(8, buf.as_mut_ptr().cast(), (buf.len() * size_of::<SysProcPerfInfo>()) as u32, &mut ret)
        };
        if status < 0 {
            return;
        }
        let count = (ret as usize / size_of::<SysProcPerfInfo>()).min(buf.len());
        if count == 0 {
            return;
        }
        let now: Vec<(i64, i64)> = buf[..count].iter().map(|p| (p.idle, p.kernel + p.user)).collect();
        if self.prev.len() == count {
            self.cores_pct.clear();
            let mut sum = 0.0f32;
            for (&(pi, pt), &(ni, nt)) in self.prev.iter().zip(&now) {
                let busy = busy_pct((pi, pt), (ni, nt));
                self.cores_pct.push(busy);
                sum += busy;
            }
            self.total_pct = sum / count as f32;
        }
        self.prev = now;
    }
}

/// The counters read for it. They grow, and go back to 0 with the frame-rate
/// line (right behind a look of ours).
#[derive(Clone, Copy, Default)]
struct Counters([u64; COUNTERS]);

const COUNTERS: usize = 11;

impl Counters {
    fn now() -> Counters {
        use super::{CARD_CLOCK_US, COPY_BACK, PREPARING};
        let get = |a: &std::sync::atomic::AtomicU64| a.load(Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        let record_ns = crate::copystat::peek(crate::copystat::C::RecordNs);
        #[cfg(not(feature = "diagnostics"))]
        let record_ns = 0;
        Counters([
            super::worked(),
            get(&CARD_CLOCK_US[0]),
            get(&CARD_CLOCK_US[1]),
            get(&CARD_CLOCK_US[2]),
            get(&PREPARING[3]),
            get(&COPY_BACK[0]),
            get(&COPY_BACK[1]),
            get(&crate::shadow::CARD_STATS[0]),
            crate::draw::dropped_now(),
            record_ns,
            crate::draw::drawn(),
        ])
    }

    /// What came since `before`, per frame.
    fn since(self, before: Counters, frames: f64) -> [f64; COUNTERS] {
        let mut out = [0.0; COUNTERS];
        for (i, out) in out.iter_mut().enumerate() {
            let (was, is) = (before.0[i], self.0[i]);
            *out = if is >= was { is - was } else { is } as f64 / frames;
        }
        out
    }
}

/// Snapshot of data rendered onto the HUD canvas.
// Not every field is drawn (the snapshot is the overlay's data, the paint picks).
#[allow(dead_code)]
struct Snapshot {
    fps: f64,
    fg_mode: u8,
    fg_enabled: bool,
    fg_out_fps: Option<f64>,
    /// Displayed 1% low FPS across actual `gen`+`real` flips when Direct FG is active.
    fg_low1_fps: Option<f64>,
    /// Frame generation loaded (3, 4 ML), 0 none.
    fg_loaded: u8,
    /// The PC upscaler (FSR major version, 0 none) and its last upscale.
    fsr_version: u8,
    render_size: [u32; 2],
    output_size: [u32; 2],
    frame_ms: f64,
    gpu_ms: f64,
    gpu_pct: u32,
    submit_ms: f64,
    low1_fps: f64,
    max_ms: f64,
    draws: u64,
    dropped: u64,
    width: u32,
    height: u32,
    gpu_name: String,
    // Byte counts. A failed query is distinct from a measured zero.
    vram_local: Option<(u64, u64)>, // process usage, OS budget
    vram_dedicated: Option<u64>,    // adapter capacity
    vram_shared: Option<u64>,       // process non-local usage
    vram_rt_gb: f64,
    vram_tex_gb: f64,
    vram_buf_gb: f64,
    vram_bvh_gb: f64,
    vram_other: Option<u64>,
    cpu_name: String,
    ram_name: String,
    cpu_pct: f32,
    cores_pct: Vec<f32>,
    proc_ram_gb: f64,
    sys_ram_used_gb: f64,
    sys_ram_total_gb: f64,
    sys_commit_gb: f64,
    history_ms: Vec<f32>,
}

fn gib(bytes: u64) -> f64 {
    bytes as f64 / (1u64 << 30) as f64
}

fn display_gib(bytes: Option<u64>) -> String {
    bytes.map_or_else(|| "N/A".to_owned(), |n| format!("{:.1}", gib(n)))
}





fn trunc(s: &str, max: usize) -> String {
    if s.len() <= max { s.to_owned() } else { s[..max].to_owned() }
}

/// A processor's or card's full model name without the decorations that only
/// take room: `(R)`, `(TM)`, `CPU @ 2.90GHz`, `8-Core Processor`, `w/ Radeon
/// Graphics`, extra spaces. `AMD Ryzen 7 9800X3D 8-Core Processor` ->
/// `AMD RYZEN 7 9800X3D`; `Intel(R) Core(TM) i5-10400F CPU @ 2.90GHz` ->
/// `INTEL CORE I5-10400F`.
fn short_name(name: &str) -> String {
    let mut n = name.replace("(R)", "").replace("(r)", "").replace("(TM)", "").replace("(tm)", "");
    for cut in [" CPU @", " @ ", " with Radeon", " w/ Radeon", " Processor"] {
        if let Some(i) = n.find(cut) {
            n.truncate(i);
        }
    }
    let words: Vec<&str> = n.split_whitespace().filter(|w| !(w.ends_with("-Core") || w.ends_with("-core"))).collect();
    words.join(" ").to_ascii_uppercase()
}

/// Frame generation for the overlay: `FG4 ML 60FPS` while it doubles frames,
/// `FG3 WAITING` when loaded but not running yet, `FG OFF` otherwise.
fn fg_label(s: &Snapshot) -> (String, [u8; 3]) {
    match (s.fg_mode, s.fg_loaded, s.fg_out_fps) {
        (mode @ 1.., _, Some(out)) => (format!("FG{mode}{} {:.0}FPS", if mode >= 4 { " ML" } else { "" }, out.round()), PINK),
        (_, loaded @ 1.., _) => (format!("FG{loaded} WAITING"), MUTED),
        _ => ("FG OFF".to_owned(), MUTED),
    }
}

/// Resolution and upscaler for the overlay: `1920X1080>3840X2160` and
/// `FSR4 PERF`, or the output size alone and `NATIVE`.
fn upscale_labels(s: &Snapshot) -> (String, String) {
    let (version, render, output) = (s.fsr_version, s.render_size, s.output_size);
    if version == 0 || render[0] == 0 || output[0] == 0 {
        return (format!("{}X{}", s.width, s.height), "NATIVE".to_owned());
    }
    let ratio = f64::from(output[0]) / f64::from(render[0].max(1));
    let mode = match ratio {
        r if r >= 2.9 => "ULTRA PERF",
        r if r >= 1.95 => "PERF",
        r if r >= 1.65 => "BALANCED",
        r if r >= 1.45 => "QUALITY",
        r if r >= 1.05 => "CUSTOM",
        _ => "NATIVE AA",
    };
    (format!("{}X{}>{}X{}", render[0], render[1], output[0], output[1]), format!("FSR{version} {mode}"))
}

/// Computes 1% low FPS from a ring of frame/flip intervals in milliseconds.
fn low1_from_history(history: &VecDeque<f32>, fallback: f64) -> f64 {
    if history.is_empty() {
        return fallback;
    }
    let mut sorted: Vec<f32> = history.iter().copied().collect();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let idx = (sorted.len() * 99 / 100).min(sorted.len() - 1);
    1e3 / f64::from(sorted[idx]).max(0.001)
}

/// Row 4 FPS & 1% low display tuple: `(shown_fps, shown_low1, low1_unit, native_note)`.
/// Direct FG pairs 2x displayed FPS with displayed `gen`+`real` 1% low and appends `NAT avg/1%`;
/// proxy FG (whose internal generated flip timestamps are opaque) tags the 1% unit as `N1%`.
fn row4_pacing(s: &Snapshot) -> (f64, f64, &'static str, Option<String>) {
    if let Some(out) = s.fg_out_fps {
        let note = format!("NAT {:.0}/{:.0}", s.fps.round(), s.low1_fps.round());
        match s.fg_low1_fps {
            Some(fg_low1) => (out, fg_low1, "1%", Some(note)),
            None => (out, s.low1_fps, "N1%", Some(note)),
        }
    } else {
        (s.fps, s.low1_fps, "1%", None)
    }
}

/// Paints the HUD in the style of a compact monitoring overlay (rows of
/// value + small unit, an FPS row, a frame-time line), on a dark strip.
fn paint_hud(s: &Snapshot) -> Canvas {
    let mut c = Canvas::new(BASE_W, BASE_H, BG);
    // Big value then its small unit; returns the next x.
    let val = |c: &mut Canvas, x: u32, y: u32, color: [u8; 3], v: &str, unit: &str| -> u32 {
        let x = c.text(x, y, 2, color, v);
        c.text(x + 2, y + 7, 1, color, unit) + 4
    };
    let (col1, col2, col3, col4) = (8u32, 296u32, 376u32, 476u32);

    // Row 1: CPU name | CPU load | process RAM | frame (ms).
    c.text(col1, 4, 2, CYAN, &trunc(&short_name(&s.cpu_name), 23));
    val(&mut c, col2, 4, ORANGE_T, &format!("{:.0}", s.cpu_pct), "%");
    val(&mut c, col3, 4, ORANGE_T, &format!("{:.1}", s.proc_ram_gb), "GB");
    val(&mut c, col4, 4, ORANGE_T, &format!("{:.1}", s.frame_ms), "MS");

    // Row 2: system RAM | used / total.
    c.text(col1, 22, 2, CYAN, &trunc(&s.ram_name, 23));
    val(&mut c, col2, 22, ORANGE_T, &format!("{:.0}", (s.sys_ram_used_gb / s.sys_ram_total_gb.max(1.0) * 100.0).round()), "%");
    val(&mut c, col3, 22, ORANGE_T, &format!("{:.1}", s.sys_ram_used_gb), "GB");
    val(&mut c, col4, 22, ORANGE_T, &format!("{:.1}", s.sys_commit_gb), "CMT");

    // Row 3: GPU name | GPU load | VRAM | shared.
    c.text(col1, 40, 2, CYAN, &trunc(&short_name(&s.gpu_name), 23));
    val(&mut c, col2, 40, ORANGE_T, &format!("{}", s.gpu_pct), "%");
    val(&mut c, col3, 40, ORANGE_T, &display_gib(s.vram_local.map(|v| v.0)), "GB");
    val(&mut c, col4, 40, ORANGE_T, &display_gib(s.vram_shared), "SH");

    // Row 4: FPS | 1% low | GPU ms | frame time.
    c.text(col1, 62, 2, PINK, "FPS");
    let (shown_fps, shown_low1, low1_unit, native_note) = row4_pacing(s);
    let x = val(&mut c, 70, 58, WHITE, &format!("{:.0}", shown_fps.round()), "FPS");
    if let Some(note) = native_note {
        c.text(x + 8, 65, 1, MUTED, &note);
    }
    val(&mut c, col2 + 4, 58, WHITE, &format!("{:.0}", shown_low1.round()), low1_unit);
    val(&mut c, col3, 58, WHITE, &format!("{:.1}", s.gpu_ms), "GPU");
    val(&mut c, col4, 58, WHITE, &format!("{:.1}", s.frame_ms), "MS");

    // Row 5: draws and frame generation | resolution | upscaler.
    let x = val(&mut c, col1, 80, WHITE, &format!("{}", s.draws), "DRAWS");
    let (fg_text, fg_color) = fg_label(s);
    c.text(x + 10, 84, 1, fg_color, &fg_text);
    let (res_text, up_text) = upscale_labels(s);
    c.text(col2, 84, 1, CYAN, &res_text);
    c.text(col4, 84, 1, ORANGE_T, &up_text);

    // Row 6: the frame-time label right against its line (newest on the
    // right, 33 ms at mid-height).
    let label_w = 9 * (GLYPH.0 + 1);
    c.text(col1, 104, 1, PINK, "FRAMETIME");
    let gx = col1 + label_w + 4;
    let (gy, gh) = (98u32, 18u32);
    let gw = BASE_W - 8 - gx;
    // The whole history stretched over the line's width, from the label on.
    let n = s.history_ms.len();
    let mut last: Option<u32> = None;
    for x in 0..gw {
        let Some(&ms) = (n > 0).then(|| &s.history_ms[(x as usize * n / gw.max(1) as usize).min(n - 1)]) else { break };
        let frac = (ms / 66.7).clamp(0.0, 1.0);
        let y = gy + gh - 1 - (frac * (gh - 1) as f32) as u32;
        let (top, bottom) = last.map_or((y, y), |l| (l.min(y), l.max(y)));
        c.rect(gx + x, top, 1, bottom - top + 1, WHITE);
        last = Some(y);
    }
    c
}

/// Paints the automatic shader-compilation status banner shown while pipelines
/// are actively being compiled in the background (`crate::pipeline::making() > 0`).
fn paint_compile_banner(remaining: u64, peak: u64) -> Canvas {
    let mut c = Canvas::new(BANNER_W, BANNER_H, BG);
    c.border(0, 0, BANNER_W, BANNER_H, ORANGE);
    let title = format!("COMPILING SHADERS: {remaining} LEFT");
    c.text(14, 8, 2, YELLOW, &trunc(&title, 37));
    c.text(14, 27, 1, MUTED, "PLEASE WAIT - FPS AND LIGHTING SETTLE ONCE DONE");
    let (bx, by, bw, bh) = (14u32, 40u32, BANNER_W - 28, 8u32);
    c.rect(bx, by, bw, bh, BAR_BG);
    let total = peak.max(remaining).max(1);
    let done = total.saturating_sub(remaining);
    let fill = ((done as f64 / total as f64) * bw as f64).round() as u32;
    let fill = fill.clamp(8, bw);
    c.rect(bx, by, fill, bh, YELLOW);
    c
}

/// Top-center origin for the shader-compilation banner, shifting to bottom-center
/// if the F3 HUD is visible and would intersect it on a narrow screen.
fn banner_origin(
    screen: (u32, u32),
    banner: (u32, u32),
    scale: u32,
    hud_box: Option<(u32, u32, u32, u32)>,
) -> (u32, u32) {
    let bw = banner.0.min(screen.0);
    let bh = banner.1.min(screen.1);
    let pad = 12 * scale;
    let x = screen.0.saturating_sub(bw) / 2;
    let top_y = pad.min(screen.1.saturating_sub(bh));
    if let Some((hx, hy, hw, hh)) = hud_box {
        let overlaps = x < hx + hw && x + bw > hx && top_y < hy + hh && top_y + bh > hy;
        if overlaps {
            let bot_y = screen.1.saturating_sub(bh + pad);
            return (x, bot_y);
        }
    }
    (x, top_y)
}

/// The buffers of a box that size and format.
struct Buffers {
    format: DXGI_FORMAT,
    scale: u32,
    can_blend: bool,
    width: u32,
    height: u32,
    pitch: u32,
    uploads: Vec<(ID3D12Resource, *mut u8)>,
    card: ID3D12Resource,
    /// The upload written last.
    turn: usize,
    /// It is not in the card's buffer yet.
    fresh: bool,
    /// `card` has already been copied into once and now sits in `COPY_SOURCE`.
    uploaded: bool,
    /// Blended HUD pass: a shader-visible SRV of `card` and the format's PSO
    /// (`None`: copied opaquely as `format`).
    blend: Option<(ID3D12DescriptorHeap, ID3D12PipelineState)>,
}

// SAFETY: free-threaded resources, and memory only written under the presenter's lock.
unsafe impl Send for Buffers {}

impl Buffers {
    fn new(
        host: &Host,
        format: DXGI_FORMAT,
        scale: u32,
        logical_w: u32,
        logical_h: u32,
        can_blend: bool,
    ) -> Option<Buffers> {
        let width = logical_w * scale;
        let height = logical_h * scale;
        let blend = can_blend
            .then(|| blend_code(host))
            .flatten()
            .and_then(|code| blend_pipeline(host, code, format))
            .and_then(|pso| {
                // SAFETY: plain shader-visible heap creation.
                let heap: ID3D12DescriptorHeap = unsafe {
                    host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        NumDescriptors: 1,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
                }
                .ok()?;
                Some((heap, pso))
            });
        // (Blended, the words are R8G8B8A8 whatever the target format.)
        let bytes_per = if blend.is_some() { 4 } else { bpp(format)? as u32 };
        let pitch = (width * bytes_per).next_multiple_of(256);
        let bytes = u64::from(pitch) * u64::from(height);
        let uploads = (0..UPLOADS).map(|_| host.upload_buffer(bytes)).collect::<Option<Vec<_>>>()?;
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut card: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a buffer.
        unsafe {
            host.device
                .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut card)
                .ok()?;
        }
        let card = card?;
        if let Some((srv_heap, _)) = &blend {
            // SAFETY: a raw SRV of a live buffer in a live descriptor heap.
            unsafe {
                host.device.CreateShaderResourceView(
                    Some(&card),
                    Some(&D3D12_SHADER_RESOURCE_VIEW_DESC {
                        Format: DXGI_FORMAT_R32_TYPELESS,
                        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                            Buffer: D3D12_BUFFER_SRV {
                                FirstElement: 0,
                                NumElements: (bytes / 4) as u32,
                                StructureByteStride: 0,
                                Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                            },
                        },
                    }),
                    srv_heap.GetCPUDescriptorHandleForHeapStart(),
                );
            }
        }
        Some(Buffers {
            format,
            scale,
            can_blend,
            width,
            height,
            pitch,
            uploads,
            card,
            turn: 0,
            fresh: false,
            uploaded: false,
            blend,
        })
    }

    fn write_canvas(&mut self, canvas: &Canvas) {
        let picture = if self.blend.is_some() {
            canvas.pack_blend(self.scale, self.pitch as usize)
        } else {
            canvas.pack(self.scale, self.format, self.pitch as usize)
        };
        self.turn = (self.turn + 1) % UPLOADS;
        // SAFETY: a mapped upload buffer of the picture's size, which the card read a second or more ago.
        unsafe { std::ptr::copy_nonoverlapping(picture.as_ptr(), self.uploads[self.turn].1, picture.len()) };
        self.fresh = true;
    }

    fn draw_to(
        &mut self,
        host: &Host,
        list: &ID3D12GraphicsCommandList,
        back: &ID3D12Resource,
        (screen_w, screen_h): (u32, u32),
        (dst_x, dst_y): (u32, u32),
    ) {
        // SAFETY: an open list and live resources; the box lies within both.
        unsafe {
            if std::mem::take(&mut self.fresh) {
                if self.uploaded {
                    list.ResourceBarrier(&[transition(
                        &self.card,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                    )]);
                }
                list.CopyResource(&self.card, &self.uploads[self.turn].0);
                list.ResourceBarrier(&[transition(
                    &self.card,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                self.uploaded = true;
            }
            if let Some((heap, pso)) = &self.blend {
                let right = dst_x.saturating_add(self.width).min(screen_w);
                let bottom = dst_y.saturating_add(self.height).min(screen_h);
                if right <= dst_x || bottom <= dst_y {
                    return;
                }
                let Some(rtv) = host.rtv(
                    Some(back),
                    Some(&D3D12_RENDER_TARGET_VIEW_DESC {
                        Format: self.format,
                        ViewDimension: D3D12_RTV_DIMENSION_TEXTURE2D,
                        ..Default::default()
                    }),
                ) else {
                    return;
                };
                let Some(code) = blend_code(host) else {
                    return;
                };
                let shader = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
                list.ResourceBarrier(&[
                    transition(back, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_RENDER_TARGET),
                    transition(&self.card, D3D12_RESOURCE_STATE_COPY_SOURCE, shader),
                ]);
                list.OMSetRenderTargets(1, Some(&rtv.handle), false, None);
                list.SetDescriptorHeaps(&[Some(heap.clone())]);
                list.SetGraphicsRootSignature(&code.root);
                list.SetPipelineState(pso);
                let constants = [
                    self.pitch / 4,
                    dst_x,
                    dst_y,
                    u32::from(self.format == DXGI_FORMAT_R16G16B16A16_FLOAT),
                ];
                list.SetGraphicsRoot32BitConstants(0, 4, constants.as_ptr().cast(), 0);
                list.SetGraphicsRootDescriptorTable(1, heap.GetGPUDescriptorHandleForHeapStart());
                list.IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                list.RSSetViewports(&[D3D12_VIEWPORT {
                    TopLeftX: dst_x as f32,
                    TopLeftY: dst_y as f32,
                    Width: self.width as f32,
                    Height: self.height as f32,
                    MinDepth: 0.0,
                    MaxDepth: 1.0,
                }]);
                list.RSSetScissorRects(&[windows::Win32::Foundation::RECT {
                    left: dst_x as i32,
                    top: dst_y as i32,
                    right: right as i32,
                    bottom: bottom as i32,
                }]);
                list.DrawInstanced(3, 1, 0, 0);
                list.ResourceBarrier(&[
                    transition(back, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_DEST),
                    transition(&self.card, shader, D3D12_RESOURCE_STATE_COPY_SOURCE),
                ]);
                return;
            }
            let from = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&self.card),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: self.format,
                            Width: self.width,
                            Height: self.height,
                            Depth: 1,
                            RowPitch: self.pitch,
                        },
                    },
                },
            };
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(back),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            let part = D3D12_BOX {
                left: 0,
                top: 0,
                front: 0,
                right: self.width.min(screen_w.saturating_sub(dst_x)),
                bottom: self.height.min(screen_h.saturating_sub(dst_y)),
                back: 1,
            };
            list.CopyTextureRegion(&to, dst_x, dst_y, 0, &from, Some(&part));
        }
    }
}

/// The panel of a presenter.
pub(super) struct Panel {
    since: Instant,
    frames: u32,
    last: Instant,
    worst: f64,
    /// What this took since the last text.
    cost: Duration,
    before: Counters,
    last_fg_generated: u64,
    history: VecDeque<f32>,
    fg_display_last: Option<Instant>,
    fg_display_history: VecDeque<f32>,
    fg_display_gen_seen: bool,
    cpu: CpuMeter,
    last_size: (u32, u32),
    snap: Option<Snapshot>,
    changed: bool,
    buffers: Option<Buffers>,
    failed: bool,
    /// Live shader-compilation banner state (shown automatically whenever `pipeline::making() > 0`).
    compile_making: u64,
    compile_peak: u64,
    compile_since: Instant,
    compile_zero_since: Option<Instant>,
    compile_changed: bool,
    banner: Option<Buffers>,
    banner_failed: bool,
}

impl Panel {
    pub(super) fn new() -> Panel {
        let now = Instant::now();
        Panel {
            since: now,
            frames: 0,
            last: now,
            worst: 0.0,
            cost: Duration::ZERO,
            before: Counters::default(),
            last_fg_generated: 0,
            history: VecDeque::with_capacity(HISTORY),
            fg_display_last: None,
            fg_display_history: VecDeque::with_capacity(HISTORY * 2),
            fg_display_gen_seen: false,
            cpu: CpuMeter::default(),
            last_size: (0, 0),
            snap: None,
            changed: false,
            buffers: None,
            failed: false,
            compile_making: 0,
            compile_peak: 0,
            compile_since: now,
            compile_zero_since: None,
            compile_changed: false,
            banner: None,
            banner_failed: false,
        }
    }

    /// Records an actual Direct FG swap-chain flip (`gen` or `real`) for displayed 1% low pacing.
    pub(super) fn present_flip(&mut self, generated: bool) {
        if !shown().load(Ordering::Relaxed) {
            self.clear_fg_display_pacing();
            return;
        }
        self.record_fg_flip_at(Instant::now(), generated);
    }

    fn clear_fg_display_pacing(&mut self) {
        self.fg_display_last = None;
        self.fg_display_history.clear();
        self.fg_display_gen_seen = false;
    }

    fn record_fg_flip_at(&mut self, now: Instant, generated: bool) {
        if generated {
            self.fg_display_gen_seen = true;
        }
        if let Some(prev) = self.fg_display_last.replace(now) {
            let gap = now.saturating_duration_since(prev);
            if self.fg_display_history.is_empty() && gap > 2 * EVERY {
                return;
            }
            if self.fg_display_history.len() == HISTORY * 2 {
                self.fg_display_history.pop_front();
            }
            self.fg_display_history.push_back((gap.as_secs_f64() * 1e3) as f32);
        }
    }

    /// A frame was presented; `line`: the counters go back to 0 right behind
    /// this call. (Not shown it asks for the key's state and shader queue.)
    pub(super) fn frame(&mut self, line: bool) {
        if pressed() {
            shown().fetch_xor(true, Ordering::Relaxed);
        }
        let now = Instant::now();
        let making = crate::pipeline::making();
        if making > 0 {
            self.compile_zero_since = None;
            if making > self.compile_peak {
                self.compile_peak = making;
            }
            if self.compile_making == 0
                || (self.compile_making != making && now.duration_since(self.compile_since) >= EVERY)
            {
                self.compile_making = making;
                self.compile_since = now;
                self.compile_changed = true;
            }
        } else if self.compile_making != 0 {
            self.compile_making = 0;
            self.compile_zero_since = Some(now);
        } else if let Some(since) = self.compile_zero_since
            && now.duration_since(since) >= Duration::from_secs(2)
        {
            self.compile_peak = 0;
            self.compile_zero_since = None;
        }
        if !shown().load(Ordering::Relaxed) {
            self.frames = 0;
            self.clear_fg_display_pacing();
            return;
        }
        let dt_ms = (now - self.last).as_secs_f64() * 1e3;
        if self.frames == 0 && now - self.last > 2 * EVERY {
            (self.since, self.last, self.worst, self.before) = (now, now, 0.0, Counters::now());
            self.frames = 0;
            self.cpu.sample();
        } else {
            if self.history.len() == HISTORY {
                self.history.pop_front();
            }
            self.history.push_back(dt_ms as f32);
            self.worst = self.worst.max(dt_ms);
            self.last = now;
        }
        self.frames += 1;
        let elapsed = now - self.since;
        if elapsed < EVERY && !(line && elapsed * 2 >= EVERY) {
            return;
        }
        let Some(host) = super::host() else { return };
        self.cpu.sample();
        let frames = f64::from(self.frames);
        let counters = Counters::now();
        let c = counters.since(self.before, frames);
        self.before = counters;

        let ms = elapsed.as_secs_f64() * 1e3 / frames;
        let fps = 1e3 / ms.max(0.001);
        let idle = (c[1] / 1e3).min(ms);
        let gpu_ms = (ms - idle).max(0.0);
        let gpu_pct = ((gpu_ms / ms.max(0.001)) * 100.0).clamp(0.0, 100.0).round() as u32;
        let submit_ms = c[0] / 1e3;

        // 1% low FPS from recent native history.
        let low1_fps = low1_from_history(&self.history, fps);

        let private = process_private_bytes();
        let [local, shared] = host.sample_video_memory();
        let all_tex = crate::resource::HOST_TEXTURES[1].load(Ordering::Relaxed);
        let filled_tex = crate::resource::KINDS[1].load(Ordering::Relaxed);
        let rt_bytes = all_tex.saturating_sub(filled_tex);
        let pool_bytes = crate::pool::memory()[0] << 20;
        let tex_bytes = filled_tex.max(pool_bytes) + crate::tiles::given_total();
        let [buf_bytes, bvh_bytes] = crate::shadow::vram_breakdown();
        let known = rt_bytes + tex_bytes + buf_bytes + bvh_bytes;
        let other = local.map(|s| s.CurrentUsage.saturating_sub(known));
        let (sys_used, sys_total, sys_commit, _) = system_memory();
        let (gpu_name, dedicated) = gpu_info(host);
        let (fg_mode, fg_total) = crate::framegen::hud_status();
        let upscaler = crate::external::upscaler_status();
        let fg_delta = fg_total.saturating_sub(self.last_fg_generated);
        self.last_fg_generated = fg_total;
        let fg_out_fps = (fg_mode != 0 && fg_delta > 0)
            .then(|| (frames + fg_delta as f64) / elapsed.as_secs_f64().max(0.001));
        let fg_low1_fps = if let Some(out) = fg_out_fps {
            (self.fg_display_gen_seen && !self.fg_display_history.is_empty())
                .then(|| low1_from_history(&self.fg_display_history, out))
        } else {
            self.clear_fg_display_pacing();
            None
        };

        self.snap = Some(Snapshot {
            fps,
            fg_mode,
            fg_enabled: crate::framegen::enabled(),
            fg_out_fps,
            fg_low1_fps,
            fg_loaded: crate::framegen::loaded_version(),
            fsr_version: upscaler.0,
            render_size: upscaler.1,
            output_size: upscaler.2,
            frame_ms: ms,
            gpu_ms,
            gpu_pct,
            submit_ms,
            low1_fps,
            max_ms: self.worst,
            draws: c[10].round() as u64,
            dropped: c[8].round() as u64,
            width: self.last_size.0,
            height: self.last_size.1,
            gpu_name,
            vram_local: local.map(|s| (s.CurrentUsage, s.Budget)),
            vram_dedicated: dedicated,
            vram_shared: shared.map(|s| s.CurrentUsage),
            vram_rt_gb: gib(rt_bytes),
            vram_tex_gb: gib(tex_bytes),
            vram_buf_gb: gib(buf_bytes),
            vram_bvh_gb: gib(bvh_bytes),
            vram_other: other,
            cpu_name: cpu_name().to_owned(),
            ram_name: ram_name().to_owned(),
            cpu_pct: self.cpu.total_pct,
            cores_pct: self.cpu.cores_pct.clone(),
            proc_ram_gb: gib(private),
            sys_ram_used_gb: gib(sys_used),
            sys_ram_total_gb: gib(sys_total),
            sys_commit_gb: gib(sys_commit),
            history_ms: self.history.iter().copied().collect(),
        });
        self.changed = true;
        (self.since, self.frames, self.worst) = (now, 0, 0.0);
        self.cost = now.elapsed();
    }

    /// Records the copy of the HUD box and/or shader-compilation banner onto
    /// `back`, a buffer of the swap chain of that size and format in the state
    /// to be copied into.
    pub(super) fn draw(
        &mut self,
        host: &Host,
        list: &HostList,
        back: &ID3D12Resource,
        (width, height): (u32, u32),
        format: DXGI_FORMAT,
    ) {
        self.last_size = (width, height);
        let draw_hud = shown().load(Ordering::Relaxed) && !self.failed && self.snap.is_some();
        let draw_banner = self.compile_making > 0 && !self.banner_failed;
        if !draw_hud && !draw_banner {
            return;
        }
        let began = Instant::now();
        // Not the title's: the frame recorder leaves it out.
        #[cfg(feature = "diagnostics")]
        let _ours = crate::replay::record::unrecorded();
        let scale = scale(height);
        // SAFETY: a plain descriptor query on a live swap-chain resource.
        let can_blend = (unsafe { back.GetDesc() }.Flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET)
            == D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
        let mut hud_box = None;

        if draw_hud && let Some(snap) = self.snap.as_ref() {
            if self.buffers.as_ref().is_none_or(|b| (b.format, b.scale, b.can_blend) != (format, scale, can_blend)) {
                // (What the card may still read stays: a picture's size changes once or twice in a run.)
                std::mem::forget(self.buffers.take());
                self.buffers = Buffers::new(host, format, scale, BASE_W, BASE_H, can_blend);
                self.failed = self.buffers.is_none();
                self.changed = true;
            }
            if let Some(buffers) = &mut self.buffers {
                if std::mem::take(&mut self.changed) {
                    buffers.write_canvas(&paint_hud(snap));
                }
                let (w, h) = size(scale);
                let (dst_x, dst_y) = panel_origin(corner(), (width, height), (w, h));
                buffers.draw_to(host, &list.list, back, (width, height), (dst_x, dst_y));
                hud_box = Some((dst_x, dst_y, w.min(width), h.min(height)));
            }
        }

        if draw_banner {
            if self.banner.as_ref().is_none_or(|b| (b.format, b.scale, b.can_blend) != (format, scale, can_blend)) {
                std::mem::forget(self.banner.take());
                self.banner = Buffers::new(host, format, scale, BANNER_W, BANNER_H, can_blend);
                self.banner_failed = self.banner.is_none();
                self.compile_changed = true;
            }
            if let Some(banner) = &mut self.banner {
                if std::mem::take(&mut self.compile_changed) {
                    banner.write_canvas(&paint_compile_banner(self.compile_making, self.compile_peak));
                }
                let bsize = (BANNER_W * scale, BANNER_H * scale);
                let origin = banner_origin((width, height), bsize, scale, hud_box);
                banner.draw_to(host, &list.list, back, (width, height), origin);
            }
        }

        self.cost += began.elapsed();
    }
}

/// How busy a core was between two reads of its (idle, kernel + user)
/// counters, in percent. A core's counters can step back between two
/// reads (seen on a Ryzen 7 7700): that reads as idle rather than making
/// `clamp(0, negative)` panic on the submitting thread.
fn busy_pct((pi, pt): (i64, i64), (ni, nt): (i64, i64)) -> f32 {
    let span = nt - pt;
    if span <= 0 {
        return 0.0;
    }
    let di = (ni - pi).clamp(0, span) as f32;
    ((1.0 - di / span as f32) * 100.0).clamp(0.0, 100.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every character the HUD uses has its own picture, and no two look alike.
    #[test]
    fn characters_differ() {
        let used: Vec<u8> = (b'0'..=b'9').chain(b'A'..=b'Z').chain(*b"./-|%: ").collect();
        for (i, a) in used.iter().enumerate() {
            assert_ne!(glyph(*a), glyph(b'#'), "{} has a picture", *a as char);
            assert!(glyph(*a).iter().all(|row| row >> GLYPH.0 == 0));
            for b in &used[i + 1..] {
                assert_ne!(glyph(*a), glyph(*b), "{} {}", *a as char, *b as char);
            }
        }
    }


    fn test_snapshot() -> Snapshot {
        Snapshot {
        fps: 32.0,
        fg_mode: 4,
        fg_enabled: true,
        fg_out_fps: Some(64.0),
        fg_low1_fps: Some(48.0),
        fg_loaded: 4,
        fsr_version: 4,
        render_size: [1920, 1080],
        output_size: [3840, 2160],
        frame_ms: 31.2,
        gpu_ms: 28.7,
        gpu_pct: 92,
        submit_ms: 19.8,
        low1_fps: 14.0,
        max_ms: 95.0,
        draws: 8903,
        dropped: 0,
        width: 2560,
        height: 1440,
        gpu_name: "AMD RADEON RX 9070 XT".into(),
        vram_local: Some((11 << 30, 13 << 30)),
        vram_dedicated: Some(16 << 30),
        vram_shared: Some(4 << 30),
        vram_rt_gb: 2.8,
        vram_tex_gb: 3.5,
        vram_buf_gb: 1.2,
        vram_bvh_gb: 0.8,
        vram_other: Some(3 << 30),
        cpu_name: "AMD RYZEN 7 9800X3D".into(),
        ram_name: "32GB DDR5-6000".into(),
        cpu_pct: 34.0,
        cores_pct: vec![60.0, 40.0, 90.0, 20.0],
        proc_ram_gb: 32.4,
        sys_ram_used_gb: 41.2,
        sys_ram_total_gb: 61.4,
        sys_commit_gb: 48.0,
        history_ms: vec![28.0, 31.0, 85.0, 32.0],
    }
    }

    #[test]
    fn a_box_is_painted() {
        let snap = test_snapshot();
        let canvas = paint_hud(&snap);
        for scale in [1u32, 2] {
            let (width, height) = size(scale);
            let pitch = (width * 4).next_multiple_of(256) as usize;
            let packed = canvas.pack(scale, DXGI_FORMAT_R10G10B10A2_UNORM, pitch);
            assert_eq!(packed.len(), pitch * height as usize);
            let mut border = [0u8; 4];
            encode(DXGI_FORMAT_R10G10B10A2_UNORM, BG, &mut border);
            assert_eq!(&packed[0..4], &border);
        }
    }

    #[test]
    fn memory_type_and_speed_come_from_smbios() {
        // A DDR5 module rated 4800 MT/s running at 6000, an empty slot, the end.
        let mut module = vec![0u8; 0x28];
        module[..4].copy_from_slice(&[17, 0x28, 0x11, 0]);
        module[0x0C..0x0E].copy_from_slice(&16384u16.to_le_bytes());
        module[0x12] = 0x22;
        module[0x15..0x17].copy_from_slice(&4800u16.to_le_bytes());
        module[0x20..0x22].copy_from_slice(&6000u16.to_le_bytes());
        let mut empty = vec![0u8; 0x28];
        empty[..4].copy_from_slice(&[17, 0x28, 0x12, 0]);
        let mut table = Vec::new();
        for s in [&module, &empty] {
            table.extend_from_slice(s);
            table.extend_from_slice(b"DIMM 0\0\0");
        }
        table.extend_from_slice(&[127, 4, 0xFF, 0xFF, 0, 0]);
        assert_eq!(memory_from_smbios(&table), (Some("DDR5"), 6000));
        // No configured speed: the rated one.
        module[0x20..0x22].copy_from_slice(&0u16.to_le_bytes());
        let mut table = module.clone();
        table.extend_from_slice(&[0, 0, 127, 4, 0, 0, 0, 0]);
        assert_eq!(memory_from_smbios(&table), (Some("DDR5"), 4800));
        assert_eq!(memory_from_smbios(&[]), (None, 0));
    }

    #[test]
    fn upscaler_and_frame_generation_labels() {
        let mut s = test_snapshot();
        assert_eq!(upscale_labels(&s), ("1920X1080>3840X2160".to_owned(), "FSR4 PERF".to_owned()));
        assert_eq!(fg_label(&s).0, "FG4 ML 64FPS");
        (s.render_size, s.fsr_version) = ([2560, 1440], 3);
        assert_eq!(upscale_labels(&s).1, "FSR3 QUALITY");
        s.fsr_version = 0;
        assert_eq!(upscale_labels(&s), ("2560X1440".to_owned(), "NATIVE".to_owned()));
        (s.fg_mode, s.fg_out_fps) = (0, None);
        assert_eq!(fg_label(&s).0, "FG4 WAITING");
        s.fg_loaded = 0;
        assert_eq!(fg_label(&s).0, "FG OFF");
    }

    #[test]
    fn row4_pacing_aligns_fg_display_low1_and_marks_proxy_native_low1() {
        let mut s = test_snapshot();
        // Direct FG: displayed FPS paired with displayed gen+real 1% low + native note.
        assert_eq!(
            row4_pacing(&s),
            (64.0, 48.0, "1%", Some("NAT 32/14".to_owned()))
        );
        // Proxy FG (no per-flip display 1% low): mark native 1% low explicitly as N1%.
        s.fg_low1_fps = None;
        assert_eq!(
            row4_pacing(&s),
            (64.0, 14.0, "N1%", Some("NAT 32/14".to_owned()))
        );
        // FG OFF: unchanged native display without NAT note.
        s.fg_out_fps = None;
        assert_eq!(row4_pacing(&s), (32.0, 14.0, "1%", None));
    }

    #[test]
    fn fg_display_flip_history_computes_display_low1() {
        let mut panel = Panel::new();
        let t0 = Instant::now();
        let mut at = t0;
        panel.record_fg_flip_at(at, true);
        for i in 1..=99u64 {
            at += Duration::from_millis(25);
            panel.record_fg_flip_at(at, i % 2 == 0);
        }
        at += Duration::from_millis(50);
        panel.record_fg_flip_at(at, false);
        assert!(panel.fg_display_gen_seen);
        assert_eq!(panel.fg_display_history.len(), 100);
        let low1 = low1_from_history(&panel.fg_display_history, 0.0);
        assert!((low1 - 20.0).abs() < 0.1, "expected 20 FPS display 1% low, got {low1}");
    }

    #[test]
    fn names_are_full_models_without_decorations() {
        assert_eq!(short_name("AMD Ryzen 7 9800X3D 8-Core Processor"), "AMD RYZEN 7 9800X3D");
        assert_eq!(short_name("Intel(R) Core(TM) i5-10400F CPU @ 2.90GHz"), "INTEL CORE I5-10400F");
        assert_eq!(short_name("AMD Radeon RX 9070 XT"), "AMD RADEON RX 9070 XT");
        assert_eq!(short_name("Intel(R) Arc(TM) A770 Graphics"), "INTEL ARC A770 GRAPHICS");
    }

    #[test]
    fn counters_that_went_back_to_nothing_count_from_there() {
        let (mut a, mut b) = (Counters::default(), Counters::default());
        (a.0[0], b.0[0]) = (10, 30);
        (a.0[1], b.0[1]) = (50, 20);
        let c = b.since(a, 10.0);
        assert_eq!((c[0], c[1]), (2.0, 2.0));
    }

    #[test]
    fn panel_origin_places_in_requested_corner() {
        assert_eq!(panel_origin(Corner::TopLeft, (1920, 1080), (540, 354)), (0, 0));
        assert_eq!(panel_origin(Corner::TopRight, (1920, 1080), (540, 354)), (1380, 0));
        assert_eq!(panel_origin(Corner::BottomLeft, (1920, 1080), (540, 354)), (0, 726));
        assert_eq!(panel_origin(Corner::BottomRight, (1920, 1080), (540, 354)), (1380, 726));
        assert_eq!(panel_origin(Corner::TopRight, (300, 200), (540, 354)), (0, 0));
    }

    #[test]
    fn shader_compile_banner_paints_and_avoids_hud_overlap() {
        let canvas = paint_compile_banner(120, 400);
        let pitch = (BANNER_W * 4).next_multiple_of(256) as usize;
        let packed = canvas.pack(1, DXGI_FORMAT_R8G8B8A8_UNORM, pitch);
        assert_eq!(packed.len(), pitch * BANNER_H as usize);
        // On 1080p with top-right HUD (1380..1920), top-center (720..1200) does not overlap.
        assert_eq!(
            banner_origin((1920, 1080), (BANNER_W, BANNER_H), 1, Some((1380, 0, 540, 354))),
            (720, 12),
        );
        // On 720p with top-right HUD (740..1280), top-center (400..880) overlaps -> moves to bottom.
        assert_eq!(
            banner_origin((1280, 720), (BANNER_W, BANNER_H), 1, Some((740, 0, 540, 354))),
            (400, 720 - BANNER_H - 12),
        );
    }

    #[test]
    fn blend_canvas_gives_translucent_background_and_solid_text_outline() {
        let mut c = Canvas::new(8, 8, BG);
        c.rect(4, 4, 1, 1, WHITE);
        for scale in [1u32, 2] {
            let pitch = (8 * scale * 4).next_multiple_of(256) as usize;
            let packed = c.pack_blend(scale, pitch);
            assert_eq!(packed.len(), pitch * (8 * scale) as usize);
            let px = |x: u32, y: u32| -> [u8; 4] {
                let at = (y * scale) as usize * pitch + (x * scale) as usize * 4;
                packed[at..at + 4].try_into().unwrap()
            };
            // Far background pixel is translucent.
            assert_eq!(px(0, 0), [BG[0], BG[1], BG[2], BOX_OPACITY]);
            // Ink pixel is solid white.
            assert_eq!(px(4, 4), [WHITE[0], WHITE[1], WHITE[2], 255]);
            // 8-neighbour halo around ink is solid background for outline contrast.
            assert_eq!(px(3, 3), [BG[0], BG[1], BG[2], 255]);
            assert_eq!(px(5, 5), [BG[0], BG[1], BG[2], 255]);
            // Pixel 2 steps away stays translucent.
            assert_eq!(px(2, 4), [BG[0], BG[1], BG[2], BOX_OPACITY]);
        }
    }

    #[test]
    fn blend_pipeline_builds_for_swapchain_formats() {
        let Some(host) = super::super::host() else {
            return;
        };
        let code = blend_code(host).expect("blend root signature and shaders");
        for format in [
            DXGI_FORMAT_R8G8B8A8_UNORM,
            DXGI_FORMAT_B8G8R8A8_UNORM,
            DXGI_FORMAT_R10G10B10A2_UNORM,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
        ] {
            assert!(blend_pipeline(host, code, format).is_some(), "PSO for {format:?}");
        }
        // SAFETY: plain device query.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
    }
}

#[cfg(test)]
mod busy_tests {
    use super::busy_pct;

    #[test]
    fn busy_is_the_share_of_time_not_idle() {
        assert_eq!(busy_pct((0, 0), (25, 100)), 75.0);
        assert_eq!(busy_pct((0, 0), (100, 100)), 0.0);
    }

    #[test]
    fn counters_that_step_back_do_not_panic() {
        assert_eq!(busy_pct((10, 156_250), (10, 0)), 0.0);
        assert_eq!(busy_pct((500, 1_000), (400, 900)), 0.0);
        assert_eq!(busy_pct((500, 1_000), (400, 1_100)), 100.0);
    }
}
