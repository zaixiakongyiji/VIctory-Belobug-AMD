//! Heaps, committed and placed resources, and resource sizes.
//!
//! Heaps and resources are host memory and a resource's GPU address is its
//! CPU address, as on the console; textures also get a host copy, and
//! buffers a host copy when a draw reads them (`shadow`).
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::ffi::c_void;
use std::ptr::NonNull;

use victory_formats::texture;

use crate::object::{
    self, E_INVALIDARG, E_OUTOFMEMORY, HEAP, HRESULT, Iid, Object, RESOURCE, S_OK, Table, This,
    guid,
};

/// The interfaces every device child also answers for.
pub(crate) const PAGEABLE_IIDS: [Iid; 3] = [
    guid(
        0x63ee58fb,
        0x1268,
        0x4835,
        [0x86, 0xda, 0xf0, 0x08, 0xce, 0x62, 0xf0, 0xd6],
    ),
    guid(
        0x905db94b,
        0xa00c,
        0x4140,
        [0x9d, 0xf5, 0x2b, 0x64, 0xca, 0x9e, 0xa3, 0x57],
    ),
    guid(
        0xc4fec28f,
        0x7966,
        0x4e95,
        [0x9f, 0x94, 0xf4, 0x31, 0xcb, 0x56, 0xc3, 0xb8],
    ),
];
const HEAP_IIDS: [Iid; 4] = [
    guid(
        0x6b3b2502,
        0x6e51,
        0x45b3,
        [0x90, 0xee, 0x98, 0x84, 0x26, 0x5e, 0x8d, 0xf3],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];
const RESOURCE_IIDS: [Iid; 4] = [
    guid(
        0x696442be,
        0xa72e,
        0x4059,
        [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

const KIB_64: u64 = 64 << 10;
const MIB_4: u64 = 4 << 20;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapProperties {
    kind: u32,
    cpu_pages: u32,
    pool: u32,
    creation_nodes: u32,
    visible_nodes: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapDesc {
    size: u64,
    properties: HeapProperties,
    alignment: u64,
    flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct ResourceDesc {
    dimension: u32,
    alignment: u64,
    width: u64,
    height: u32,
    depth_or_array_size: u16,
    mip_levels: u16,
    format: u32,
    sample_count: u32,
    sample_quality: u32,
    layout: u32,
    flags: u32,
}

#[cfg(windows)]
impl ResourceDesc {
    /// Width, height, format and levels (`crate::texstore`).
    pub(crate) fn shape(&self) -> [u32; 4] {
        [self.width as u32, self.height, self.format, u32::from(self.mip_levels)]
    }

    /// The texture of this one's levels from `base` on.
    #[allow(clippy::wrong_self_convention)]
    fn from_level(&self, base: u32) -> ResourceDesc {
        let mut d = *self;
        if base > 0 {
            d.width = (d.width >> base).max(1);
            d.height = (d.height >> base).max(1);
            d.mip_levels -= base as u16;
        }
        d
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AllocationInfo {
    size: u64,
    alignment: u64,
}

const _: () = assert!(size_of::<HeapProperties>() == 20);
const _: () = assert!(size_of::<HeapDesc>() == 48);
const _: () = assert!(size_of::<ResourceDesc>() == 56);

const BUFFER: u32 = 1;
const TEXTURE_3D: u32 = 4;

/// Bytes per element and the element's width in texels (4 for block
/// compression), by DXGI format number. `None` for 1-bit and video
/// formats. The console adds 116/117 (10-bit float color), 118-120 (16-bit
/// depth with 8-bit stencil, two planes: 3 bytes per texel), 189 (signed
/// 10-bit color), 190 (two 4-bit channels) and 191 (24/8 color).
pub(crate) fn element(format: u32) -> Option<(u64, u64)> {
    Some(match format {
        1..=4 => (16, 1),
        5..=8 => (12, 1),
        9..=22 => (8, 1),
        23..=47 | 67 | 87..=93 | 116 | 117 | 189 | 191 => (4, 1),
        118..=120 => (3, 1),
        48..=59 | 68 | 69 | 85 | 86 | 115 => (2, 1),
        60..=65 | 190 => (1, 1),
        70..=72 | 79..=81 => (8, 4),
        73..=78 | 82..=84 | 94..=99 => (16, 4),
        _ => return None,
    })
}

const TEXTURE_1D: u32 = 2;

/// The swizzle mode of a texture's layout in console memory.
fn swizzle(desc: &ResourceDesc) -> Option<texture::Swizzle> {
    use texture::Swizzle;
    const RENDER_TARGET: u32 = 1;
    const DEPTH: u32 = 2;
    Some(match desc.layout {
        0 if desc.dimension == TEXTURE_1D => Swizzle::LINEAR,
        0 if desc.flags & DEPTH != 0 => Swizzle::SW_64KB_Z_X,
        0 if desc.flags & RENDER_TARGET != 0 => Swizzle::SW_64KB_R_X,
        0 => Swizzle::SW_4KB_S,
        1 => Swizzle::LINEAR,
        // D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE (verified via Scarlett xg_xs.dll: 0x10a)
        2 => Swizzle::SW_64KB_D,
        // D3D12_TEXTURE_LAYOUT_64KB_STANDARD_SWIZZLE
        3 => Swizzle::SW_64KB_S,
        l if l & !0xff == 0x100 => Swizzle(l & 0xff),
        _ => return None,
    })
}

/// Whether texels cannot be put in a texture's layout in console memory:
/// the XOR modes, whose addresses need the console's pipes and banks, and
/// more than one sample.
#[cfg(windows)]
fn unaddressable(desc: &ResourceDesc) -> bool {
    const FIRST_XOR: u32 = 16;
    desc.sample_count > 1 || swizzle(desc).is_some_and(|s| s.0 >= FIRST_XOR)
}

/// A texture's layout in console memory, as the console's layout library
/// gives it (`victory-hle`'s `xg` serves the same): the description's
/// layout field is `0x100 | swizzle mode`, 1 linear, 0 the library's pick.
pub(crate) fn texture_layout(desc: &ResourceDesc) -> Option<texture::Texture> {
    use texture::{Dimension, TextureDesc};
    const TEXTURE_2D: u32 = 3;
    let dimension = match desc.dimension {
        TEXTURE_1D => Dimension::Tex1d,
        TEXTURE_2D => Dimension::Tex2d,
        TEXTURE_3D => Dimension::Tex3d,
        _ => return None,
    };
    let swizzle = swizzle(desc)?;
    texture::Texture::new(&TextureDesc {
        dimension,
        width: u32::try_from(desc.width).ok()?,
        height: desc.height,
        depth_or_array: u32::from(desc.depth_or_array_size),
        mips: u32::from(desc.mip_levels),
        format: desc.format,
        samples: desc.sample_count.max(1),
        swizzle,
    })
    .ok()
}

/// Bytes and alignment a resource takes: buffers their width (64 KiB
/// aligned), textures their console layout (formats it does not know:
/// every mip of every array slice and sample, packed, 64 KiB aligned),
/// rounded up to the alignment.
fn footprint(desc: &ResourceDesc) -> Option<AllocationInfo> {
    if desc.dimension != BUFFER
        && let Some(t) = texture_layout(desc)
    {
        // As the console: the layout's own alignment unless more is asked
        // (4 KiB for 4 KiB modes, where PC says 64 KiB).
        // The title keeps these sizes in its texture tables, and its streaming
        // asserts when they disagree with the streamed layout.
        let alignment = desc.alignment.max(t.alignment);
        if !alignment.is_power_of_two() {
            return None;
        }
        return Some(AllocationInfo {
            size: t.size.checked_next_multiple_of(alignment)?,
            alignment,
        });
    }
    let bytes = if desc.dimension == BUFFER {
        desc.width
    } else {
        let (element, block) = element(desc.format)?;
        let (depth, slices) = if desc.dimension == TEXTURE_3D {
            (u64::from(desc.depth_or_array_size), 1)
        } else {
            (1, u64::from(desc.depth_or_array_size))
        };
        let height = u64::from(desc.height);
        let mips = mip_count(desc);
        let mut chain = 0u64;
        for mip in 0..mips.min(64) {
            let w = (desc.width >> mip).max(1).div_ceil(block);
            let h = (height >> mip).max(1).div_ceil(block);
            let d = (depth >> mip).max(1);
            chain = chain.checked_add(w.checked_mul(h)?.checked_mul(d)?.checked_mul(element)?)?;
        }
        chain
            .checked_mul(slices)?
            .checked_mul(u64::from(desc.sample_count.max(1)))?
    };
    if bytes == 0 {
        return None;
    }
    let minimum = if desc.sample_count > 1 { MIB_4 } else { KIB_64 };
    let alignment = desc.alignment.max(minimum);
    if !alignment.is_power_of_two() {
        return None;
    }
    Some(AllocationInfo {
        size: bytes.checked_next_multiple_of(KIB_64)?,
        alignment,
    })
}

/// A format as the host has it. The console's 16-bit depth with stencil
/// (and its typeless views) has no PC format: the 24-bit ones stand in.
pub(crate) fn pc_format(format: u32) -> u32 {
    match format {
        118 => 45,
        119 => 46,
        120 => 47,
        other => other,
    }
}

/// The format of a texture the host GPU renders to or writes as unordered
/// access, for the title's `format`. The console's GPU does both with the
/// 16-bit colour formats B5G5R5A1 (86) and B4G4R4A4 (115), and
/// the title has full-screen targets in both; a host that refuses either use
/// (NVIDIA) refused the whole texture, so every pass that wrote it drew
/// nothing. There 8-bit RGBA stands in: the same channels in the same
/// order, every 4-bit level exact and every 5-bit level within 1/510.
/// The title also renders to R9G9B9E5 (67), which no PC GPU does: 16-bit
/// float RGBA stands in, with at least R9G9B9E5's precision and range.
/// The title's pipelines and views of such targets name the stand-in too
/// ([`view_format`], the host view checks).
/// shortcut: copies between such a target and a texture the title fills
/// itself in the 16-bit format are skipped ([`stands_in`]); convert them
/// if a pass turns out to need one.
pub(crate) fn target_format(format: u32) -> u32 {
    const STAND_INS: [(u32, u32); 3] = [(86, 28), (115, 28), (67, 10)];
    let Some(i) = STAND_INS.iter().position(|&(f, _)| f == format) else {
        return format;
    };
    #[cfg(windows)]
    {
        use windows::Win32::Graphics::Direct3D12::*;
        static REFUSED: std::sync::OnceLock<[bool; 3]> = std::sync::OnceLock::new();
        let refused = REFUSED.get_or_init(|| {
            STAND_INS.map(|(f, to)| {
                let Some(host) = crate::host::host() else {
                    return false;
                };
                let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
                    Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(f as i32),
                    ..Default::default()
                };
                // SAFETY: a plain query into our own structure.
                let asked = unsafe {
                    host.device.CheckFeatureSupport(
                        D3D12_FEATURE_FORMAT_SUPPORT,
                        (&raw mut support).cast(),
                        size_of_val(&support) as u32,
                    )
                };
                let both = D3D12_FORMAT_SUPPORT1_RENDER_TARGET.0
                    | D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0;
                let refused = asked.is_err() || support.Support1.0 & both != both;
                if refused {
                    tracing::info!(format = f, stand_in = to, "the host does not render to this format: a stand-in is used");
                }
                refused
            })
        });
        if refused[i] {
            return STAND_INS[i].1;
        }
    }
    format
}

/// Whether the host copy of the title texture `this` is in a stand-in
/// format ([`target_format`]): its texels are not laid out as the title's.
#[cfg(windows)]
pub(crate) fn stands_in(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    let own = pc_format(resource(this).desc.format);
    target_format(own) != own
        && host_resource(this)
            // SAFETY: a live resource.
            .is_some_and(|host| unsafe { host.GetDesc() }.Format.0 as u32 == target_format(own))
}

/// Depth textures the title also asks unordered access for (the console
/// allows both; the host copy loses the unordered access): how many were
/// made, and how often such a texture was bound as the depth target,
/// cleared as depth, and asked for an unordered access view the host could
/// not give. Measured to decide what such textures need (a colour twin, or
/// to be colour textures altogether).
pub(crate) static DEPTH_UNORDERED: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Whether the title resource `this` is a depth texture. Views of one are
/// compared, not sampled as colour, so they take no neutral stand-in.
pub(crate) fn is_depth(this: This) -> bool {
    !this.is_null() && resource(this).desc.flags & 2 != 0
}

/// Whether the title asked for both depth and unordered access for `this`.
#[cfg(windows)]
pub(crate) fn depth_and_unordered(this: This) -> bool {
    !this.is_null() && resource(this).desc.flags & 6 == 6
}

/// The colour twin of a depth texture the title also writes as unordered
/// access. The console allows both on one texture; the host gives a depth
/// texture no unordered access, so shaders write a colour texture of the
/// same size and format family instead, and one is copied into the other
/// when a side is used after the other was written
/// (`HostList::twin_use`).
/// shortcut: whole textures are copied, not the mips and slices written.
/// A depth texture with a stencil plane gets a twin for each plane (
/// the title's tiled lighting writes each pixel's material class into
/// the depth plane and masks into the stencil plane, then draws each class
/// with the depth test "equal"): the stencil plane's is copied through a
/// buffer, the depth plane's is drawn into the plane by a pass of ours
/// (`HostList::pass_plane`). Unordered access views of a multisampled
/// texture stay null.
#[cfg(windows)]
pub(crate) struct Twin {
    /// The colour texture and the state it is in, as a host copy's.
    pub(crate) colour: std::sync::Arc<HostTexture>,
    /// Which side lacks what the other was written last, after the lists
    /// submitted so far: bit 0 the depth texture, bit 1 the twin.
    pub(crate) behind: std::sync::atomic::AtomicU32,
    /// For a depth texture with a stencil plane, `colour` is the twin of
    /// that plane (8 bits a texel) and this the buffer the two are copied
    /// through: no colour format shares a family with a depth-stencil
    /// format, but the host copies between a buffer and one plane.
    pub(crate) through: Option<windows::Win32::Graphics::Direct3D12::ID3D12Resource>,
    /// For a depth texture with a stencil plane: the twin of its depth
    /// plane, 16 bits a texel for the console's 16-bit depth-stencil
    /// formats and a 32-bit float otherwise. No host colour format holds
    /// the bits of a 24-bit depth plane, so the two are not copied: a pass
    /// draws the twin into the plane.
    pub(crate) plane: Option<std::sync::Arc<HostTexture>>,
}

#[cfg(windows)]
impl Drop for Twin {
    fn drop(&mut self) {
        TWINS[0].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Colour twins alive, depth textures with unordered access left without
/// one, and the copies recorded into depth textures and into twins since
/// the last frame-rate line.
#[cfg(windows)]
pub(crate) static TWINS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Depth planes drawn from their twins by the pass since the last
/// frame-rate line; and since the start, how often a depth plane's twin
/// lacked what was written to the plane (not given to it), and how often a
/// depth plane was used in the list that had written its twin, before the
/// pass (which runs when the list closes).
#[cfg(windows)]
pub(crate) static PLANES: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// The twin's texture, for the unordered access views of `this`.
#[cfg(windows)]
pub(crate) fn twin_resource<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    let (_, twin) = hosted(this, true)?;
    // SAFETY: as in `host_resource`: the twin lives as long as the host
    // copy, which a depth texture keeps until the title releases it.
    twin.map(|t| unsafe { &*std::ptr::from_ref(&t.colour.texture) })
}

/// The texture of the twin of the depth plane of `this`, a depth texture
/// with a stencil plane, for the unordered access views of that plane.
#[cfg(windows)]
pub(crate) fn twin_plane_resource<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    let (_, twin) = hosted(this, true)?;
    let twin = twin?;
    // SAFETY: as in `twin_resource`.
    twin.plane
        .as_ref()
        .map(|p| unsafe { &*std::ptr::from_ref(&p.texture) })
}

/// Shared scratch buffers for depth-stencil twin copies, one per power-of-two
/// size class (upstream #2162): avoids allocating a dedicated VRAM copy buffer
/// for each of the 35+ depth twins. Safe because every twin copy starts in
/// `COMMON` and returns the buffer to `COMMON` on the single direct queue.
#[cfg(windows)]
fn shared_twin_scratch(
    host: &crate::host::Host,
    size: u64,
) -> Option<windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    use windows::Win32::Graphics::Direct3D12::ID3D12Resource;
    struct Pool(Vec<(u64, ID3D12Resource)>);
    // SAFETY: D3D12 resources are free-threaded.
    unsafe impl Send for Pool {}
    static SCRATCH: std::sync::Mutex<Pool> = std::sync::Mutex::new(Pool(Vec::new()));
    let class = size.max(1 << 16).next_power_of_two();
    let mut pool = SCRATCH.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, buffer)) = pool.0.iter().find(|(c, _)| *c == class) {
        return Some(buffer.clone());
    }
    let buffer = host.uav_buffer(class)?;
    crate::host::name(&buffer, || format!("depth twin shared scratch {class:#x}"));
    pool.0.push((class, buffer.clone()));
    Some(buffer)
}

/// The colour twin for a texture described by `desc` whose host copy is
/// `depth`, if the title asks for depth and unordered access both and the
/// host can copy between the two: the same size, mips and slices in the
/// depth format's typeless family (R16 for 16-bit depth, R32 for 32-bit),
/// or R8 for the stencil plane of a format that has one, with unordered
/// access only. A format with a stencil plane gets a twin for its depth
/// plane too, R16 for the console's 16-bit depth-stencil formats and R32
/// otherwise. `VICTORY_DEPTH_TWINS=0` makes none (such views stay null),
/// `VICTORY_DEPTH_TWINS=stencil` only those of formats with a stencil
/// plane, `VICTORY_DEPTH_TWINS=nodepth` none for the depth planes of such
/// formats.
#[cfg(windows)]
fn twin_texture(
    desc: &ResourceDesc,
    depth: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
) -> Option<std::sync::Arc<Twin>> {
    use std::sync::atomic::Ordering::Relaxed;
    use windows::Win32::Graphics::Direct3D12::*;
    const DEPTH_AND_UNORDERED: u32 = 6;
    const UNORDERED: u32 = 4;
    const UNORDERED_ACCESS: u32 = 0x8;
    // R32 and R16 typeless: the families of the depth formats of one plane.
    const ONE_PLANE: [u32; 2] = [39, 53];
    if desc.dimension == BUFFER || desc.flags & DEPTH_AND_UNORDERED != DEPTH_AND_UNORDERED {
        return None;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_DEPTH_TWINS").is_none_or(|v| v != "0")) {
        return None;
    }
    // R32G8X24 and R24G8 typeless: depth with a stencil plane, whose twin
    // is R8 typeless.
    const WITH_STENCIL: [u32; 2] = [19, 44];
    const R8_TYPELESS: u32 = 60;
    let typeless = family(pc_format(desc.format));
    let stencil = WITH_STENCIL.contains(&typeless);
    static STENCIL_ONLY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let stencil_only = *STENCIL_ONLY
        .get_or_init(|| std::env::var_os("VICTORY_DEPTH_TWINS").is_some_and(|v| v == "stencil"));
    if !stencil && stencil_only {
        return None;
    }
    if !(stencil || ONE_PLANE.contains(&typeless)) || desc.sample_count > 1 {
        TWINS[1].fetch_add(1, Relaxed);
        return None;
    }
    let host = crate::host::host()?;
    let mut d = *desc;
    d.layout = 0;
    d.alignment = 0;
    d.flags = UNORDERED;
    d.format = if stencil { R8_TYPELESS } else { typeless };
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let mut texture: Option<ID3D12Resource> = None;
    // SAFETY: the description has the host layout, as in `host_texture`;
    // the out pointer is ours.
    let made = unsafe {
        host.device.CreateCommittedResource(
            &heap,
            crate::host::not_resident(),
            (&raw const d).cast(),
            D3D12_RESOURCE_STATES(UNORDERED_ACCESS as i32),
            None,
            &mut texture,
        )
    };
    if let Err(e) = made {
        tracing::warn!(error = %e, desc = ?d, "no colour twin for a depth texture");
    }
    let Some(texture) = texture else {
        TWINS[1].fetch_add(1, Relaxed);
        return None;
    };
    let _ = crate::host::resident(&host.device, &texture);
    crate::host::name(&texture, || {
        format!("depth twin {}x{} f{}", d.width, d.height, d.format)
    });
    // The buffer a stencil plane and its twin are copied through: as big
    // as the plane's mips and slices laid out for a copy (they follow the
    // depth plane's in the texture's subresources).
    let through = if stencil {
        // SAFETY: a live texture.
        let of = unsafe { depth.GetDesc() };
        let planes = u32::from(of.MipLevels) * u32::from(of.DepthOrArraySize);
        let mut bytes = 0;
        // SAFETY: a plain query; the out pointer is ours.
        unsafe {
            host.device.GetCopyableFootprints(
                &of,
                planes,
                planes,
                0,
                None,
                None,
                None,
                Some(&mut bytes),
            );
        }
        let Some(buffer) = shared_twin_scratch(host, bytes) else {
            TWINS[1].fetch_add(1, Relaxed);
            return None;
        };
        Some(buffer)
    } else {
        None
    };
    // The twin of the depth plane of a format with a stencil plane: R16
    // typeless (53) for the console's 16-bit depth-stencil formats (118 to
    // 120), whose shaders write 16-bit steps, R32 typeless (39) otherwise.
    static NO_PLANE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let no_plane = *NO_PLANE
        .get_or_init(|| std::env::var_os("VICTORY_DEPTH_TWINS").is_some_and(|v| v == "nodepth"));
    let plane = if stencil && !no_plane {
        d.format = if (118..=120).contains(&desc.format) {
            53
        } else {
            39
        };
        let mut texture: Option<ID3D12Resource> = None;
        // SAFETY: as for the first twin.
        let made = unsafe {
            host.device.CreateCommittedResource(
                &heap,
                crate::host::not_resident(),
                (&raw const d).cast(),
                D3D12_RESOURCE_STATES(UNORDERED_ACCESS as i32),
                None,
                &mut texture,
            )
        };
        if let Err(e) = made {
            tracing::warn!(error = %e, desc = ?d, "no twin for a depth plane");
        }
        texture.map(|texture| {
            let _ = crate::host::resident(&host.device, &texture);
            crate::host::name(&texture, || {
                format!("depth plane twin {}x{} f{}", d.width, d.height, d.format)
            });
            std::sync::Arc::new(HostTexture::new(texture, UNORDERED_ACCESS, HostTexture::UPLOAD_READY))
        })
    } else {
        None
    };
    TWINS[0].fetch_add(1, Relaxed);
    Some(std::sync::Arc::new(Twin {
        colour: std::sync::Arc::new(HostTexture::new(texture, UNORDERED_ACCESS, HostTexture::UPLOAD_READY)),
        behind: std::sync::atomic::AtomicU32::new(0),
        through,
        plane,
    }))
}

/// The typeless format of a format's family (itself if it has none).
pub(crate) fn family(format: u32) -> u32 {
    const FAMILIES: [(u32, u32); 22] = [
        (1, 4),
        (5, 8),
        (9, 14),
        (15, 18),
        (19, 22),
        (23, 25),
        (27, 32),
        (33, 38),
        (39, 43),
        (44, 47),
        (48, 52),
        (53, 59),
        (60, 64),
        (70, 72),
        (73, 75),
        (76, 78),
        (79, 81),
        (82, 84),
        (90, 91),
        (92, 93),
        (94, 96),
        (97, 99),
    ];
    match format {
        87 => 90,
        88 => 92,
        f => FAMILIES
            .iter()
            .find(|&&(first, last)| (first..=last).contains(&f))
            .map_or(f, |&(first, _)| first),
    }
}

/// sRGB formats and their linear twins.
pub(crate) const SRGB: [(u32, u32); 3] = [(29, 28), (91, 87), (93, 88)];

/// The format a view of a title texture must name when its host copy is
/// typeless (see [`DEPTH_FORMATS`], [`SRGB`]): the title's own; `None` if
/// the host copy is typed.
pub(crate) fn view_format(this: This) -> Option<u32> {
    // First: a view of no resource (a typed null view) has none.
    let host = host_resource(this)?;
    let own = pc_format(resource(this).desc.format);
    // SAFETY: a live resource.
    let format = unsafe { host.GetDesc() }.Format.0 as u32;
    // A stand-in target is typed.
    (format != own && format != target_format(own)).then_some(own)
}

/// Depth formats with their typeless family: depth textures that shaders
/// read are made typeless on the host, which only allows views of
/// typeless depth resources.
pub(crate) const DEPTH_FORMATS: [(u32, u32); 4] = [(20, 19), (40, 39), (45, 44), (55, 53)];

/// Mip levels, the full chain for 0.
fn mip_count(desc: &ResourceDesc) -> u32 {
    let depth = if desc.dimension == TEXTURE_3D {
        u64::from(desc.depth_or_array_size)
    } else {
        1
    };
    match desc.mip_levels {
        0 => {
            64 - desc
                .width
                .max(u64::from(desc.height))
                .max(depth)
                .max(1)
                .leading_zeros()
        }
        n => u32::from(n),
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PlacedFootprint {
    pub(crate) offset: u64,
    format: u32,
    width: u32,
    height: u32,
    depth: u32,
    row_pitch: u32,
}

impl PlacedFootprint {
    /// The bytes it spans in a buffer: every row pitched but the last.
    pub(crate) fn bytes(&self) -> Option<u64> {
        let (element, block) = element(self.format)?;
        let lines = u64::from(self.height).div_ceil(block) * u64::from(self.depth);
        let last = u64::from(self.width).div_ceil(block) * element;
        Some(u64::from(self.row_pitch) * lines.saturating_sub(1) + last)
    }

    /// For a read back through a host buffer: this footprint at offset 0
    /// with its rows pitched as the host wants them (multiples of 256
    /// bytes), then the bytes that buffer needs, the bytes of a row, the
    /// rows, and the title's own pitch.
    pub(crate) fn host_rows(&self) -> Option<(PlacedFootprint, [u64; 4])> {
        let (element, block) = element(self.format)?;
        let lines = (u64::from(self.height).div_ceil(block) * u64::from(self.depth)).max(1);
        let row = u64::from(self.width).div_ceil(block) * element;
        let pitch = row.max(1).next_multiple_of(256);
        let host = PlacedFootprint {
            offset: 0,
            row_pitch: u32::try_from(pitch).ok()?,
            ..*self
        };
        Some((host, [pitch * lines, row, lines, u64::from(self.row_pitch)]))
    }
}
const _: () = assert!(size_of::<PlacedFootprint>() == 32);

const NO_FOOTPRINT: PlacedFootprint = PlacedFootprint {
    offset: u64::MAX,
    format: 0,
    width: 0,
    height: 0,
    depth: 0,
    row_pitch: 0,
};

/// One subresource's upload footprint (offset 0), row count and unpadded row size.
fn subresource(desc: &ResourceDesc, index: u32) -> Option<(PlacedFootprint, u32, u64)> {
    const PITCH: u64 = 256;
    if desc.dimension == BUFFER {
        let footprint = PlacedFootprint {
            offset: 0,
            format: 0,
            width: u32::try_from(desc.width).ok()?,
            height: 1,
            depth: 1,
            row_pitch: u32::try_from(desc.width.next_multiple_of(PITCH)).ok()?,
        };
        return (index == 0).then_some((footprint, 1, desc.width));
    }
    let mips = mip_count(desc);
    let slices = if desc.dimension == TEXTURE_3D {
        1
    } else {
        u32::from(desc.depth_or_array_size).max(1)
    };
    let mip = index % mips;
    let plane = index / mips / slices;
    let depth_stencil = matches!(desc.format, 19..=22 | 44..=47);
    // Each plane contains all the mip levels and array slices. Depth and
    // stencil copies use separate formats and 512-byte row alignment.
    let (format, pitch_alignment) = match (depth_stencil, plane) {
        (true, 0) => (39, 512), // DXGI_FORMAT_R32_TYPELESS
        (true, 1) => (60, 512), // DXGI_FORMAT_R8_TYPELESS
        (false, 0) => (desc.format, PITCH),
        _ => return None,
    };
    let (element, block) = element(format)?;
    let width = (desc.width >> mip).max(1).next_multiple_of(block);
    let height = (u64::from(desc.height) >> mip)
        .max(1)
        .next_multiple_of(block);
    let depth = if desc.dimension == TEXTURE_3D {
        (u32::from(desc.depth_or_array_size) >> mip).max(1)
    } else {
        1
    };
    let row_size = width / block * element;
    let footprint = PlacedFootprint {
        offset: 0,
        format,
        width: u32::try_from(width).ok()?,
        height: u32::try_from(height).ok()?,
        depth,
        row_pitch: u32::try_from(row_size.next_multiple_of(pitch_alignment)).ok()?,
    };
    Some((footprint, u32::try_from(height / block).ok()?, row_size))
}

/// Places subresources at 512-byte boundaries in an upload buffer.
/// Row pitch is aligned to 512 bytes for depth/stencil planes and 256 bytes
/// otherwise. Unknown sizes give the documented all-ones values.
pub(crate) extern "system" fn copyable_footprints(
    _: This,
    desc: *const ResourceDesc,
    first: u32,
    count: u32,
    base: u64,
    layouts: *mut PlacedFootprint,
    rows: *mut u32,
    row_sizes: *mut u64,
    total: *mut u64,
) {
    const PLACEMENT: u64 = 512;
    // SAFETY: the title passes a description (null is tolerated).
    let desc = unsafe { desc.as_ref() };
    let mut end = base;
    let mut known = desc.is_some();
    for i in 0..count {
        let one = desc.and_then(|d| subresource(d, first + i));
        let (layout, row_count, row_size) = match one {
            Some((mut footprint, row_count, row_size)) => {
                footprint.offset = end.next_multiple_of(PLACEMENT);
                let pitch = u64::from(footprint.row_pitch);
                let lines = u64::from(row_count) * u64::from(footprint.depth);
                end = footprint.offset + pitch * lines.saturating_sub(1) + row_size;
                (footprint, row_count, row_size)
            }
            None => {
                known = false;
                (NO_FOOTPRINT, u32::MAX, u64::MAX)
            }
        };
        let i = i as usize;
        // SAFETY: each output is null or holds `count` entries.
        unsafe {
            if !layouts.is_null() {
                layouts.add(i).write(layout);
            }
            if !rows.is_null() {
                rows.add(i).write(row_count);
            }
            if !row_sizes.is_null() {
                row_sizes.add(i).write(row_size);
            }
        }
    }
    if !known {
        tracing::warn!(?desc, "no footprint for this resource");
    }
    if !total.is_null() {
        // SAFETY: checked non-null.
        unsafe { total.write(if known { end - base } else { u64::MAX }) };
    }
}

/// Device method: the footprint of resources placed one after another.
/// Returns a 16-byte value, through a hidden first argument. Invalid input
/// gives the documented size `u64::MAX`.
pub(crate) extern "system" fn allocation_info(
    out: *mut AllocationInfo,
    _: This,
    _visible: u32,
    count: u32,
    descs: *const ResourceDesc,
) -> *mut AllocationInfo {
    let descs = if descs.is_null() {
        &[][..]
    } else {
        // SAFETY: the title passes `count` descriptions.
        unsafe { std::slice::from_raw_parts(descs, count as usize) }
    };
    // SAFETY: the caller passes room for the value.
    unsafe { out.write(place(descs.iter(), |_, _| ())) };
    out
}

/// The newer description: the plain one, then a sampler feedback mip
/// region (width, height, depth).
#[repr(C)]
pub(crate) struct ResourceDesc1 {
    desc: ResourceDesc,
    mip_region: [u32; 3],
}
const _: () = assert!(size_of::<ResourceDesc1>() == 72);

/// Where one resource goes in [`allocation_info2`]'s placement.
#[repr(C)]
pub(crate) struct AllocationInfo1 {
    offset: u64,
    alignment: u64,
    size: u64,
}

/// Device method 0x360 (`ID3D12Device8`): [`allocation_info`] for newer
/// descriptions, also telling where each resource goes.
pub(crate) extern "system" fn allocation_info2(
    out: *mut AllocationInfo,
    _: This,
    _visible: u32,
    count: u32,
    descs: *const ResourceDesc1,
    each: *mut AllocationInfo1,
) -> *mut AllocationInfo {
    let descs = if descs.is_null() {
        &[][..]
    } else {
        // SAFETY: the title passes `count` descriptions.
        unsafe { std::slice::from_raw_parts(descs, count as usize) }
    };
    let total = place(descs.iter().map(|d| &d.desc), |i, info| {
        if !each.is_null() {
            // SAFETY: the title passes room for `count` entries.
            unsafe { each.add(i).write(info) };
        }
    });
    // SAFETY: the caller passes room for the value.
    unsafe { out.write(total) };
    out
}

/// Resources placed one after another: the whole footprint, telling `each`
/// where every resource goes. Unknown sizes give the documented `u64::MAX`.
fn place<'a>(
    descs: impl Iterator<Item = &'a ResourceDesc>,
    mut each: impl FnMut(usize, AllocationInfo1),
) -> AllocationInfo {
    let mut total = AllocationInfo {
        size: 0,
        alignment: KIB_64,
    };
    for (i, desc) in descs.enumerate() {
        let Some(one) = footprint(desc) else {
            tracing::warn!(?desc, "no size for this resource");
            each(
                i,
                AllocationInfo1 {
                    offset: u64::MAX,
                    alignment: 0,
                    size: u64::MAX,
                },
            );
            return AllocationInfo {
                size: u64::MAX,
                alignment: 0,
            };
        };
        tracing::debug!(?desc, ?one, "allocation info");
        let offset = total.size.next_multiple_of(one.alignment);
        each(
            i,
            AllocationInfo1 {
                offset,
                alignment: one.alignment,
                size: one.size,
            },
        );
        total.size = offset + one.size;
        total.alignment = total.alignment.max(one.alignment);
    }
    total
}

/// Zeroed host memory standing in for GPU memory.
pub(crate) struct Memory {
    ptr: NonNull<u8>,
    layout: Layout,
    /// Set when the memory came from the title's allocator, with these
    /// allocation attributes (it goes back there).
    attributes: Option<u64>,
}

pub type AllocRoutine = extern "system" fn(usize, u64) -> *mut c_void;
pub type FreeRoutine = extern "system" fn(*mut c_void, u64);
static ALLOCATOR: std::sync::OnceLock<(AllocRoutine, FreeRoutine)> = std::sync::OnceLock::new();

/// Committed resources get their memory from the title's general
/// allocator, as on the console, where titles hook it to place graphics
/// memory themselves (the title places its back buffers in a
/// block of its own and checks they fill it). The runtime names it before
/// the device exists.
pub fn use_allocator(alloc: AllocRoutine, free: FreeRoutine) {
    let _ = ALLOCATOR.set((alloc, free));
}

/// Maps the physical pages behind one range of title memory at another,
/// `(to, from, len)` (`from` 0 unmaps); false on failure.
pub type PageMapper = fn(u64, u64, u64) -> bool;
static PAGE_MAPPER: std::sync::OnceLock<PageMapper> = std::sync::OnceLock::new();

/// The runtime's page mapper, for the queues' page-mapping copies (memory
/// is the runtime's, as on the console).
pub fn use_page_mapper(mapper: PageMapper) {
    let _ = PAGE_MAPPER.set(mapper);
}

/// As a [`PageMapper`], many at once: `(to, from, len)` each, in order.
pub type ManyPageMapper = fn(&[(u64, u64, u64)]) -> bool;

static MANY_PAGE_MAPPER: std::sync::OnceLock<ManyPageMapper> = std::sync::OnceLock::new();

/// The runtime's mapper of many pages at once.
pub fn use_many_page_mapper(mapper: ManyPageMapper) {
    let _ = MANY_PAGE_MAPPER.set(mapper);
}

pub(crate) fn many_page_mapper() -> Option<ManyPageMapper> {
    MANY_PAGE_MAPPER.get().copied()
}

pub(crate) fn page_mapper() -> Option<PageMapper> {
    PAGE_MAPPER.get().copied()
}

/// Allocation attributes for resource memory: allocator id, page size
/// (bits 14-15: 2 MiB pages from 2 MiB up, else 64 KiB), alignment as log2
/// (bits 24-28) and memory type (bits 29-32: write-combined for GPU-only
/// heaps, cacheable for the CPU-visible ones).
/// shortcut: the console runtime's own choice of page size and memory type
/// is not known; this is the plausible one.
fn resource_attributes(info: AllocationInfo, heap_kind: u32) -> u64 {
    const GRAPHICS_ALLOCATOR: u64 = 128 << 16;
    const DEFAULT_HEAP: u32 = 1;
    let pages: u64 = if info.size >= 2 << 20 { 2 } else { 1 };
    let memory: u64 = if heap_kind == DEFAULT_HEAP { 1 } else { 3 };
    let alignment = u64::from(info.alignment.max(1).trailing_zeros());
    GRAPHICS_ALLOCATOR | pages << 14 | alignment << 24 | memory << 29
}

impl Memory {
    /// A committed resource's memory: from the title's allocator if the
    /// runtime named one, else our own; zeroed either way.
    fn for_resource(info: AllocationInfo, heap_kind: u32) -> Result<Memory, HRESULT> {
        let Some(&(alloc, _)) = ALLOCATOR.get() else {
            return Memory::new(info);
        };
        let layout = Layout::from_size_align(info.size as usize, info.alignment as usize)
            .map_err(|_| E_INVALIDARG)?;
        let attributes = resource_attributes(info, heap_kind);
        let ptr =
            NonNull::new(alloc(layout.size(), attributes).cast::<u8>()).ok_or(E_OUTOFMEMORY)?;
        // SAFETY: the allocator handed out `size` bytes.
        unsafe { ptr.as_ptr().write_bytes(0, layout.size()) };
        Ok(Memory {
            ptr,
            layout,
            attributes: Some(attributes),
        })
    }

    /// `size` zeroed bytes aligned to `alignment` (a power of two).
    pub(crate) fn zeroed(size: u64, alignment: u64) -> Result<Memory, HRESULT> {
        Memory::new(AllocationInfo { size, alignment })
    }

    pub(crate) fn address(&self) -> u64 {
        self.ptr.as_ptr() as u64
    }

    fn new(info: AllocationInfo) -> Result<Memory, HRESULT> {
        let layout = usize::try_from(info.size)
            .ok()
            .zip(usize::try_from(info.alignment).ok())
            .filter(|&(size, _)| size > 0)
            .and_then(|(size, align)| Layout::from_size_align(size, align).ok())
            .ok_or(E_INVALIDARG)?;
        // SAFETY: the size is non-zero.
        let ptr = NonNull::new(unsafe { alloc_zeroed(layout) }).ok_or(E_OUTOFMEMORY)?;
        // The big ones are named in the log: the memory line counts our own
        // allocations by size, and these are the title's memory given out
        // of ours (a heap it made through the device, a descriptor heap).
        if info.size >= 32 << 20 {
            tracing::info!(mb = info.size >> 20, at = ?ptr, "memory for the title from our allocator (a heap or a descriptor heap)");
        }
        Ok(Memory {
            ptr,
            layout,
            attributes: None,
        })
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        match (self.attributes, ALLOCATOR.get()) {
            (Some(attributes), Some(&(_, free))) => free(self.ptr.as_ptr().cast(), attributes),
            // SAFETY: allocated in `new` with this layout.
            _ => unsafe { dealloc(self.ptr.as_ptr(), self.layout) },
        }
    }
}

#[repr(C)]
struct Heap {
    object: Object,
    desc: HeapDesc,
    memory: Memory,
}

pub(crate) extern "system" fn create_heap(
    _: This,
    desc: *const HeapDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(
        size = desc.size,
        kind = desc.properties.kind,
        flags = format_args!("{:#x}", desc.flags),
        "heap"
    );
    if desc.alignment != 0 && !desc.alignment.is_power_of_two() {
        return E_INVALIDARG;
    }
    let info = AllocationInfo {
        size: desc.size,
        alignment: desc.alignment.max(KIB_64),
    };
    let memory = match Memory::new(info) {
        Ok(memory) => memory,
        Err(hr) => return hr,
    };
    let heap = Box::new(Heap {
        object: Object::new(&HEAP_FUNCTIONS),
        desc,
        memory,
    });
    object::hand_out(HEAP, heap, iid, &HEAP_IIDS, out)
}

extern "system" fn heap_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(HEAP, iid, object::is(iid, &HEAP_IIDS).then_some(this), out)
}
extern "system" fn heap_release(this: This) -> u32 {
    object::release_boxed::<Heap>(this)
}
extern "system" fn heap_desc(this: This, out: *mut HeapDesc) {
    if !out.is_null() {
        // SAFETY: `this` is a heap; the title passes room for a description.
        unsafe { out.write((*this.cast::<Heap>()).desc) };
    }
}

/// A resource's memory: its own, or a range of a heap it holds a reference
/// to.
enum Backing {
    Committed(Memory),
    Placed {
        heap: This,
        offset: u64,
    },
    /// Memory the title mapped itself, at this address.
    Address(*mut u8),
}

impl Drop for Backing {
    fn drop(&mut self) {
        if let Backing::Placed { heap, .. } = *self {
            heap_release(heap);
        }
    }
}

#[repr(C)]
struct Resource {
    object: Object,
    desc: ResourceDesc,
    heap: HeapProperties,
    heap_flags: u32,
    backing: Backing,
    /// Textures also live on the host GPU (decision 0007); buffers do not
    /// yet. With, for a depth texture the title also writes as unordered
    /// access, the colour texture shaders write instead ([`Twin`]).
    #[cfg(windows)]
    host: Hosted,
}

/// A title texture's host copy and the state it is in. The title's barriers
/// name console states (looser than the host's), so we transition from this
/// one. Lists that use the texture hold it until they are reset: the title
/// may release a resource whose commands it recorded but not yet submitted
/// (console memory outlives the object; a host texture must outlive the
/// lists that name it).
#[cfg(windows)]
pub(crate) struct HostTexture {
    pub(crate) texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    pub(crate) state: std::sync::atomic::AtomicU32,
    /// The bytes the host gives it.
    bytes: u64,
    /// Whether its contents come from title memory ([`fills`]): counted in
    /// [`KINDS`] while it lives.
    filled: bool,
    /// Made without memory of its own (`crate::tiles`): the tiles its
    /// levels have been given. Its `bytes` are 0: what it holds of the card
    /// is counted there.
    pub(crate) tiled: Option<crate::tiles::Tiled>,
    /// The title's level its level 0 is ([`held_only`]): larger levels have
    /// no place in it.
    pub(crate) base: u32,
    /// Tells host copies apart that one texture had one after the other.
    pub(crate) serial: u64,
    /// Made in place of one with fewer levels: the slots that show that one
    /// are made again once this one was filled whole.
    pub(crate) grown: std::sync::atomic::AtomicBool,
    /// What the last submitted upload put in it.
    pub(crate) holds: std::sync::Arc<Holds>,
    /// Who makes its first upload (`crate::texture::ahead`).
    pub(crate) ahead: std::sync::atomic::AtomicU8,
    /// Made whole from the store (`crate::texstore`): its levels below the
    /// first one title memory holds, until a list copies them; then how
    /// many levels the copy put in (its views show them).
    pub(crate) prefill: std::sync::Mutex<Option<(u32, std::sync::Arc<Vec<u8>>)>>,
    pub(crate) prefilled: std::sync::atomic::AtomicU32,
    /// The texture's flags (asked once: the runtime takes 100 ns to say, and
    /// every texture of every draw is asked about).
    flags: u32,
    /// 提交期 GPU 写卡与已初始化子资源掩码（内嵌于宿主副本，随副本析构 O(1) 释放）。
    pub(crate) card: crate::texture::CardState,
    /// 从纹理池（64 MiB 大池或 16 MiB 小池）分配时的编码块号（[`crate::pool::encode_pool_block`]），独立提交为 `None`。
    pool_block: Option<u32>,
    /// 确定性首传完成状态（替代 `pool::fresh` 1000 ms 墙钟猜期）：
    /// `UPLOAD_READY (0)` 表示立即可用（RTV/DSV/UAV/孪生/GPU 已写/`ahead` 拷贝围栏已落地）；
    /// `UPLOAD_PENDING (u64::MAX)` 表示尚未完成首次有效像素填充；
    /// `1..u64::MAX` 表示已在直连队列提交号 `sub` 录制首传，待 `submissions().1 >= sub` 后对外可见。
    uploaded_at: std::sync::atomic::AtomicU64,
}

/// What a host copy was filled with last: the first level of it and the
/// hash of the title memory it was read from.
#[cfg(windows)]
pub(crate) type Holds = std::sync::Mutex<Option<(u32, crate::texture::Digest)>>;

/// [`HostTexture::serial`] of the last one made.
#[cfg(windows)]
static SERIAL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// What a title texture has on the host: its host copy and, for a depth
/// texture shaders also write, the colour twin.
#[cfg(windows)]
type Made = (std::sync::Arc<HostTexture>, Option<std::sync::Arc<Twin>>);

/// A title texture's host side. The host copy is made when something first
/// uses the texture, not when the title creates it: the title
/// had created 3,871 textures (9.2 GB on the host) before its world's first
/// frame, of which a frame's lists name some hundreds (run 23), on a card
/// with 12 GB. A title texture is memory the title has either way; its host
/// copy is the card's.
#[cfg(windows)]
struct Hosted {
    /// The host copy (and twin) once made. Taken out again only by
    /// [`let_go_idle`] and when the title releases the resource.
    made: std::sync::Mutex<Option<Made>>,
    /// 是否已挂载活 `HostTexture` 副本（在持有 `made` 锁修改时以 Release 更新，
    /// 供释放 `made` 锁后在 `LIVE_TEXTURES` 锁内以 Acquire 同步成员关系）。
    has_host: std::sync::atomic::AtomicBool,
    /// The state and clear value the title created the texture with.
    state: u32,
    clear: Option<[u32; 5]>,
    /// When the host copy was last asked for (`crate::host::moment`),
    /// written under `made`'s lock.
    used: std::sync::atomic::AtomicU64,
    /// The host refused to make it: not tried again.
    refused: std::sync::atomic::AtomicBool,
    /// Its host copy was let go as idle once.
    gone: std::sync::atomic::AtomicBool,
    /// A texture of [`PLACED_TEXTURES`].
    placed: std::sync::atomic::AtomicBool,
    /// The lowest level a view asked for since it had no host copy
    /// ([`want_level`]; `u32::MAX`: none said).
    wanted: std::sync::atomic::AtomicU32,
    /// The next host copy takes the place of one with fewer levels.
    grown: std::sync::atomic::AtomicBool,
    /// How many largest levels its host copy is made without, for want of
    /// room ([`reduce_levels`]; 0: all of them).
    reduced: std::sync::atomic::AtomicU32,
    /// 最近一次在 `TARGETS_AT` 锁内确认无兼容别名时对应分桶的世代（`0` 表示尚未缓存）。
    no_alias_seen: std::sync::atomic::AtomicU64,
    /// 宿主 GPU 是否已通过 copy/resolve 写入该纹理（零锁原子标记，替代全局 `HOST_WRITTEN` 互斥集合）。
    host_written: std::sync::atomic::AtomicBool,
    /// 当前活跃宿主副本所在的纹理池编码块号（大池/小池由最高位区分，无副本或非池化时为 `u32::MAX`），供 `let_go_idle` 无锁读取。
    pool_block: std::sync::atomic::AtomicU32,
    /// 是否正登记于 `REDUCED_QUEUE` 待显存恢复后自动升清（析构快速跳过锁检查）。
    in_reduced_queue: std::sync::atomic::AtomicBool,
    /// 若巡检发现该纹理仅因外部仍持有 Arc/COM 引用（如 `HostHeap::kept`）而不可驱逐，
    /// 记录短跳过冷却截止时间（`now_ms + PINNED_SWEEP_COOLDOWN_MS`），冷却期内阶段一零锁跳过；
    /// `emergency` 紧急压力或宿主副本创建/释放时立即绕过或清零。
    pin_skip_until_ms: std::sync::atomic::AtomicU64,
    /// 标题纹理未托管时的估算字节（构造时一次性写入，供零锁普查镜像精确加减）。
    #[cfg(feature = "diagnostics")]
    unhosted_bytes: u64,
    /// 零锁普查状态（在 `made` 锁内维护）：低 2 位 `0`=无副本、`1`=目标(`!filled`)、`2`=填充(`filled`)，bit 2 (`4`)=已计入 `placed`。
    #[cfg(feature = "diagnostics")]
    census_state: std::sync::atomic::AtomicU8,
    /// 宿主副本与孪生总字节（在 `made` 锁内同步维护，供零锁普查与无锁深扫描读取）。
    #[cfg(feature = "diagnostics")]
    census_host_bytes: std::sync::atomic::AtomicU64,
    /// 宿主孪生字节（在 `made` 锁内同步维护）。
    #[cfg(feature = "diagnostics")]
    census_twin_bytes: std::sync::atomic::AtomicU64,
}

/// Whether a texture the title places in memory is read, kept and uploaded
/// from the first level its views show on (`VICTORY_HELD_LEVELS=0`: whole,
/// as before). Such a title describes every level of a texture and views it
/// from the first one it holds; the memory of the larger ones is the next
/// texture's, or nothing. Of two recorded world frames the levels some slot
/// shows are 1.2 and 1.6 GB of the 6.3 and 6.7 GB of such host copies, and
/// most of what was found "changed" and uploaded again was other textures'
/// bytes.
#[cfg(windows)]
pub(crate) fn held_only() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_HELD_LEVELS").is_none_or(|v| v != "0") && !crate::tiles::wanted()
    })
}

/// The first level a placed texture's view shows: of views of one 2D
/// texture (the others show whole textures). After victory-amd 4436f8f1.
pub(crate) fn first_mip(view: &[u32]) -> u32 {
    const TEXTURE_2D_VIEW: u32 = 4;
    match *view {
        [_, TEXTURE_2D_VIEW, _, _, first, ..] => first.min(15),
        _ => 0,
    }
}

/// The level from which on a texture of layout `layout` is read for a view
/// that starts at `first`: the smallest levels share a block and are read
/// together; 0 where the larger ones lie between the smaller ones.
pub(crate) fn read_from(layout: &victory_formats::texture::Layout, first: u32) -> u32 {
    if layout.slices != 1 || layout.mips.is_empty() {
        return 0;
    }
    let first = first.min(layout.first_tail_mip).min(layout.mips.len() as u32 - 1);
    if layout.bytes_from(first) < layout.size { first } else { 0 }
}

/// The share of the card's local VRAM budget in use, in percent (cached for
/// a tenth of a second via [`crate::host::now_ms`]).
#[cfg(windows)]
fn video_memory_percent() -> u64 {
    use std::sync::atomic::Ordering::Relaxed;
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let tenth = crate::host::now_ms() / 100 + 1;
    let last = LAST.load(Relaxed);
    if last >> 8 == tenth {
        return last & 0xff;
    }
    let pct = crate::host::host()
        .and_then(|h| h.video_memory())
        .and_then(|[budget, used, ..]| (budget > 0).then(|| ((u128::from(used) * 100) / u128::from(budget)).min(255) as u64))
        .unwrap_or(0);
    LAST.store((tenth << 8) | pct, Relaxed);
    pct
}

/// How many of a streamed placed 2D texture's largest mips to skip so no side
/// passes `VICTORY_TEXTURE_MAX` (0: uncapped; unset: 1024, then 512 from 95 %
/// of the VRAM budget and 256 from 98 %, after `VIctory-vitesse` 7ada43b6).
/// Keeps cards from overshooting 100 % VRAM without downscaling textures in
/// the 90-94 % operating range.
#[cfg(windows)]
fn over_cap(desc: &ResourceDesc) -> u32 {
    static SET: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    let set = *SET.get_or_init(|| {
        std::env::var("VICTORY_TEXTURE_MAX")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
    });
    if set == Some(0) {
        return 0;
    }
    let max = set.unwrap_or_else(|| match video_memory_percent() {
        0..95 => 1024,
        95..98 => 512,
        _ => 256,
    });
    let mut skip = 0u32;
    while (desc.width >> skip) > max || (u64::from(desc.height) >> skip) > max {
        if skip + 1 >= u32::from(desc.mip_levels) {
            break;
        }
        skip += 1;
    }
    skip
}

/// The level a host copy begins at for views that start at `first`: one the
/// host can have as a texture's level 0 ([`read_from`], [`over_cap`];
/// block-compressed formats in whole blocks).
#[cfg(windows)]
fn base_level(desc: &ResourceDesc, first: u32) -> u32 {
    const TEXTURE_2D: u32 = 3;
    let first = first.max(over_cap(desc));
    if first == 0
        || !fills(desc)
        || desc.dimension != TEXTURE_2D
        || desc.depth_or_array_size != 1
        || desc.mip_levels <= 1
        || desc.sample_count > 1
    {
        return 0;
    }
    let Some(t) = texture_layout(desc).filter(|t| t.planes.len() == 1) else {
        return 0;
    };
    let layout = &t.planes[0].layout;
    if layout.desc.swizzle.xor() {
        return 0;
    }
    let block = u64::from(layout.desc.block.max(1));
    let mut base = read_from(layout, first).min(u32::from(desc.mip_levels) - 1);
    let whole = |side: u64| side != 0 && side.is_multiple_of(block);
    while base > 0 && !(whole(desc.width >> base) && whole(u64::from(desc.height) >> base)) {
        base -= 1;
    }
    base
}

#[cfg(windows)]
thread_local! {
    /// [`placed_bytes_from`]'s answers, by description without its filler
    /// and first level. Never trimmed: bounded by the distinct descriptions
    /// without filler a thread asks about (a title has a few thousand), times
    /// the first levels its callers pass (`first_mip`: at most 16).
    static PLACED_SIZES: std::cell::RefCell<std::collections::HashMap<([u32; 14], u32), Option<u64>>> =
        std::cell::RefCell::default();
}

/// The bytes of title memory a placed texture with the resource description
/// `desc` is read from for a view that starts at level `first`; `None` as
/// [`placed_bytes`]. Remembered: asked for every slot that is looked at.
#[cfg(windows)]
pub(crate) fn placed_bytes_from(desc: &[u32; 14], first: u32) -> Option<u64> {
    // The size is a function of the description's fields alone, never of
    // its filler words, so they are left out of the key.
    let desc = &without_filler(desc);
    let first = if held_only() { first } else { 0 };
    PLACED_SIZES.with(|known| {
        *known.borrow_mut().entry((*desc, first)).or_insert_with(|| {
            let whole = placed_bytes(desc)?;
            if first == 0 {
                return Some(whole);
            }
            // SAFETY: 56 bytes in the description's layout.
            let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
            let Some(t) = texture_layout(&d).filter(|t| t.planes.len() == 1) else {
                return Some(whole);
            };
            let layout = &t.planes[0].layout;
            Some(layout.bytes_from(read_from(layout, first)).min(whole))
        })
    })
}

/// Host copies replaced by ones with more levels, for as long as a thread
/// that asked for one may still be about to record its use
/// ([`host_resource`]): when, and the copy.
#[cfg(windows)]
static REPLACED: std::sync::Mutex<Vec<(u64, Made)>> = std::sync::Mutex::new(Vec::new());

/// The larger levels of placed texture `r`, first viewed from level
/// `first`, if the store has them (`crate::texstore`): the level the title's
/// memory is read from, and the levels below it as the host lays them out.
#[cfg(windows)]
fn stored_levels(r: &Resource, first: u32) -> Option<(u32, std::sync::Arc<Vec<u8>>)> {
    if !crate::texstore::on() || r.desc.depth_or_array_size != 1 || r.desc.sample_count > 1 {
        return None;
    }
    let t = texture_layout(&r.desc).filter(|t| t.planes.len() == 1)?;
    let layout = &t.planes[0].layout;
    if layout.desc.swizzle.xor() {
        return None;
    }
    let level = read_from(layout, first);
    let len = crate::texstore::key_levels(layout, u32::from(r.desc.mip_levels))
        .into_iter()
        .find(|&(k, _)| k == level)?
        .1 as usize;
    let mut smaller = vec![0u8; len];
    if crate::host::read_there(r.data().cast_const(), &mut smaller) != len {
        return None;
    }
    crate::texstore::find(r.desc.shape(), level, &smaller).map(|bytes| (level, bytes))
}

/// Since the start: host copies made with a first level other than the
/// title's, and their bytes; host copies replaced by one with more levels;
/// bytes of title memory such copies' textures take whole.
#[cfg(windows)]
pub(crate) static HELD: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// A view of the placed texture `this` that starts at level `first` is made
/// or brought up to date: a host copy without that level is replaced by one
/// with it (made and filled at the next use; the slots that show the old
/// one go on showing it until that is done).
#[cfg(windows)]
pub(crate) fn want_level(this: This, first: u32) {
    use std::sync::atomic::Ordering::Relaxed;
    if this.is_null() || !held_only() {
        return;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER || !r.host.placed.load(Relaxed) {
        return;
    }
    if r.desc.mip_levels > 1 {
        crate::texlate::viewed(this as usize, first);
    }
    let took = {
        let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
        let Some((host, _)) = made.as_ref() else {
            r.host.wanted.fetch_min(first, Relaxed);
            return;
        };
        if host.base == 0 || host.base <= base_level(&r.desc, first) {
            return;
        }
        // A copy made without its largest levels for want of room
        // ([`reduce_levels`]) gets them back only once the card has room: until
        // then it stays blurry rather than going back to waiting (black).
        if r.host.reduced.load(Relaxed) > 0 {
            if !LAST_ROOM.load(Relaxed) {
                REDUCED_COUNTS[2].fetch_add(1, Relaxed);
                return;
            }
            r.host.reduced.store(0, Relaxed);
            REDUCED_COUNTS[1].fetch_add(1, Relaxed);
        }
        r.host.wanted.store(first, Relaxed);
        // Under the lock, as in `let_go_idle`.
        crate::texture::unstage(this);
        r.host.grown.store(true, Relaxed);
        HELD[2].fetch_add(1, Relaxed);
        if let Some(old) = made.take() {
            #[cfg(feature = "diagnostics")]
            census_note_unhosted(r);
            r.host.used.store(0, Relaxed);
            r.host.pool_block.store(u32::MAX, Relaxed);
            r.host.pin_skip_until_ms.store(0, Relaxed);
            r.host.has_host.store(false, std::sync::atomic::Ordering::Release);
            bump_tex_desc_epoch(this as usize);
            REPLACED.lock().unwrap_or_else(|e| e.into_inner()).push((crate::host::moment(), old));
            true
        } else {
            false
        }
    };
    if took {
        // 先释放 `r.host.made` 再同步 `LIVE_TEXTURES`，保证两把锁之间不存在 AB-BA 死锁环。
        sync_live_texture(this as usize, r);
    }
}

/// 64 分片纹理描述符失效代计数（缓存行对齐，消除伪共享）：
/// 纹理宿主副本创建、扩容替换、驱逐、销毁、瓦片首显层变更或预填充变更时递增，
/// 供帧级 `ListViews` 在不解引用原始 `Resource` 指针的前提下零锁校验纹理视图是否失效。
#[cfg(windows)]
#[repr(align(64))]
struct AlignedTexEpoch(std::sync::atomic::AtomicU64);

#[cfg(windows)]
static TEX_DESC_EPOCH: [AlignedTexEpoch; 64] =
    [const { AlignedTexEpoch(std::sync::atomic::AtomicU64::new(1)) }; 64];

#[cfg(windows)]
#[inline]
fn tex_desc_bucket(resource: usize) -> usize {
    ((resource >> 6) ^ (resource >> 12)) & 63
}

#[cfg(windows)]
#[inline]
pub(crate) fn tex_desc_epoch(resource: usize) -> u64 {
    TEX_DESC_EPOCH[tex_desc_bucket(resource)]
        .0
        .load(std::sync::atomic::Ordering::Acquire)
}

#[cfg(windows)]
#[inline]
pub(crate) fn bump_tex_desc_epoch(resource: usize) {
    TEX_DESC_EPOCH[tex_desc_bucket(resource)]
        .0
        .fetch_add(1, std::sync::atomic::Ordering::Release);
}

/// Counts for the memory line: host copies of textures the title fills
/// alive and their bytes; such copies let go as idle since the start and
/// their bytes; made again after that and their bytes; and host copies made
/// since the start.
#[cfg(windows)]
pub(crate) static KINDS: [std::sync::atomic::AtomicU64; 7] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 7];

/// Every title texture alive (not buffers), by address: for the sweep and
/// the memory line. A texture leaves the table before it is freed.
#[cfg(windows)]
static TEXTURES: std::sync::Mutex<std::collections::BTreeSet<usize>> =
    std::sync::Mutex::new(std::collections::BTreeSet::new());

#[cfg(windows)]
fn textures() -> std::sync::MutexGuard<'static, std::collections::BTreeSet<usize>> {
    TEXTURES.lock().unwrap_or_else(|e| e.into_inner())
}

/// 仅记录当前挂载活 `HostTexture` 副本的标题纹理地址索引（`TEXTURES` 的子集），
/// 专供 [`let_go_idle`] 扫描，避免大量 `made.is_none()` 死壳占用滑动窗口与 4 ms 持锁预算，
/// 且不改动 `TEXTURES` 及诊断统计的既有语义。
///
/// 严格锁序协议（无环 DAG）：
/// - `LIVE_TEXTURES` 与 `TEXTURES` 绝不同时持有；
/// - `hosted` / `want_level` 在 `r.host.made` 锁内更新 `has_host`（Release），先释放 `r.host.made`
///   再单独获取 `LIVE_TEXTURES` 按 `has_host`（Acquire）同步成员关系（零嵌套锁）；
/// - `Drop for Resource` 先将 `has_host` 置 `false`，再依次独立移除 `TEXTURES` 与 `LIVE_TEXTURES`，
///   早于 `self.host.made.get_mut()` 与对象释放，确保 `let_go_idle` 持锁解引用绝不悬垂；
/// - `let_go_idle` 持有 `LIVE_TEXTURES` 期间仅对 `r.host.made` 使用非阻塞 `try_lock()`，
///   且仅调用叶锁 `HOST_WRITTEN` / `STAGING`，`HostTexture::retire` 一律延后至释锁后执行。
#[cfg(windows)]
static LIVE_TEXTURES: std::sync::Mutex<std::collections::BTreeSet<usize>> =
    std::sync::Mutex::new(std::collections::BTreeSet::new());

#[cfg(windows)]
fn live_textures() -> std::sync::MutexGuard<'static, std::collections::BTreeSet<usize>> {
    LIVE_TEXTURES.lock().unwrap_or_else(|e| e.into_inner())
}

/// 在持有 `live` 锁内按 `has_host` 最新原子状态同步 `at` 的成员关系，
/// 对并发 `hosted`/`want_level` 乱序到达保持最终一致（既不漏插也不残存死壳）。
#[cfg(windows)]
fn sync_live_texture_in(
    live: &mut std::collections::BTreeSet<usize>,
    at: usize,
    has_host: &std::sync::atomic::AtomicBool,
) {
    if has_host.load(std::sync::atomic::Ordering::Acquire) {
        live.insert(at);
    } else {
        live.remove(&at);
    }
}

#[cfg(windows)]
fn sync_live_texture(at: usize, r: &Resource) {
    let mut live = live_textures();
    sync_live_texture_in(&mut live, at, &r.host.has_host);
}

/// The title textures the host renders to or writes (targets, depth,
/// unordered access), by the address of their memory: what a view the
/// title places in that memory in another format shows ([`alias_of`]). A
/// texture leaves the table before it is freed.
#[cfg(windows)]
static TARGETS_AT: std::sync::Mutex<std::collections::BTreeMap<u64, usize>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// `TARGETS_AT_CHANGES` 分桶数。
#[cfg(windows)]
const TARGETS_AT_BUCKETS: usize = 1024;

/// 按页地址哈希分桶的目标贴图变更世代计数表（初值为 `1`，`0` 专用于 `no_alias_seen` 未缓存态）。
/// 所有递增均在持有 `TARGETS_AT` 锁内执行，与 `TARGETS_AT` 的增删覆盖保持严格全序。
#[cfg(windows)]
static TARGETS_AT_CHANGES: [std::sync::atomic::AtomicU64; TARGETS_AT_BUCKETS] =
    [const { std::sync::atomic::AtomicU64::new(1) }; TARGETS_AT_BUCKETS];

/// 将客体内存地址映射到 `TARGETS_AT_CHANGES` 桶索引 `[0, 1024)`。
/// 先右移 12 位消除 4 KiB / 64 KiB 页对齐低位，再用 64 位斐波那契乘法哈希取高 10 位打散。
#[cfg(windows)]
#[inline]
fn targets_at_bucket(addr: u64) -> usize {
    ((addr >> 12).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 54) as usize
}

/// 在持有 `TARGETS_AT` 锁内登记或覆盖目标贴图，并递增对应分桶世代。
#[cfg(windows)]
fn register_target(addr: u64, resource_ptr: usize) {
    let mut targets = TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner());
    targets.insert(addr, resource_ptr);
    TARGETS_AT_CHANGES[targets_at_bucket(addr)]
        .fetch_add(1, std::sync::atomic::Ordering::Release);
}

/// 在持有 `TARGETS_AT` 锁内移除仍指向 `resource_ptr` 的目标贴图，实际移除时递增对应分桶世代。
#[cfg(windows)]
fn unregister_target(addr: u64, resource_ptr: usize) {
    let mut targets = TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner());
    if targets.get(&addr) == Some(&resource_ptr) {
        targets.remove(&addr);
        TARGETS_AT_CHANGES[targets_at_bucket(addr)]
            .fetch_add(1, std::sync::atomic::Ordering::Release);
    }
}

/// For `this`, a texture made for a view the title placed in memory
/// ([`texture_at`]): the title texture the host writes that lies in the
/// same memory, if there is one of the same size, levels and layers with
/// texels of the same width. The console reads such a texture through the
/// view as it is
/// (the title packs light as R9G9B9E5 into R32_UINT textures
/// with compute shaders, which cannot write R9G9B9E5, and samples them
/// through R9G9B9E5 views placed at the textures' addresses: the sky, the
/// sky and light probes, the bounced light the lighting pass adds). On the
/// host the two are two textures and what the shaders wrote exists in one
/// of them only: the other was filled from title memory, which nothing
/// writes, so everything read through such a view was black.
/// Textures of several levels or layers count too (the screen probes'
/// light atlas has four levels, the camera's sky light cache six layers,
/// the cloud and sky tables are volumes): only textures of one level and
/// one layer were found at first, and the programs behind the others read
/// the title's unwritten memory - the sky light cache's second stage wrote
/// all zeros from a first stage that held light (run 88).
/// `VICTORY_ALIAS_COPY=0`: none is found, as before; `=1`: only textures
/// of one level and one layer, as at first.
#[cfg(windows)]
pub(crate) fn alias_of(this: This) -> Option<This> {
    use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if this.is_null()
        || !*ON.get_or_init(|| std::env::var_os("VICTORY_ALIAS_COPY").is_none_or(|v| v != "0"))
    {
        return None;
    }
    static WHOLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let whole =
        *WHOLE.get_or_init(|| std::env::var_os("VICTORY_ALIAS_COPY").is_none_or(|v| v != "1"));
    let r = resource(this);
    // A level count of 0 asks for a full chain: not counted here.
    let one = |d: &ResourceDesc| {
        d.dimension != BUFFER
            && d.mip_levels >= 1
            && d.depth_or_array_size >= 1
            && (whole || (d.mip_levels == 1 && d.depth_or_array_size == 1))
            && d.sample_count <= 1
    };
    if !r.host.placed.load(Relaxed) || !fills(&r.desc) || !one(&r.desc) {
        return None;
    }
    // `Resource::data()` 在整个生命周期内不可变；命中当前桶世代的负向缓存时直接无锁返回 `None`，
    // 全程不触碰任何其他 `Resource` 指针。
    let addr = r.data() as u64;
    let bucket = &TARGETS_AT_CHANGES[targets_at_bucket(addr)];
    let seen = r.host.no_alias_seen.load(Acquire);
    if seen != 0 && seen == bucket.load(Acquire) {
        return None;
    }
    // Under the table's lock: a texture leaves it before it is freed.
    let targets = TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner());
    // 所有 `TARGETS_AT_CHANGES` 递增均在 `TARGETS_AT` 锁内完成，锁内 `Relaxed` 读即为精确世代。
    let cur = bucket.load(Relaxed);
    let Some(&other) = targets.get(&addr) else {
        r.host.no_alias_seen.store(cur, Release);
        return None;
    };
    let other = other as This;
    let o = resource(other);
    const DEPTH: u32 = 0x2;
    let same = one(&o.desc)
        && o.desc.dimension == r.desc.dimension
        && o.desc.width == r.desc.width
        && o.desc.height == r.desc.height
        && o.desc.mip_levels == r.desc.mip_levels
        && o.desc.depth_or_array_size == r.desc.depth_or_array_size
        && o.desc.flags & DEPTH == 0
        && target_format(o.desc.format) == o.desc.format
        && element(o.desc.format).is_some_and(|e| e.1 == 1 && Some(e) == element(r.desc.format));
    if !same {
        if r.desc.sample_count <= 1 {
            // What shaders wrote there is on the card in the other texture; this
            // one is filled from title memory, which they never reached. Each
            // kind of pair is said once.
            static SAID: std::sync::Mutex<std::collections::BTreeSet<[u32; 6]>> =
                std::sync::Mutex::new(std::collections::BTreeSet::new());
            let pair = [
                r.desc.width as u32,
                r.desc.height,
                r.desc.format,
                o.desc.width as u32,
                o.desc.height,
                o.desc.format,
            ];
            let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
            if said.len() < 64 && said.insert(pair) {
                tracing::warn!(
                    view = ?this,
                    texture = ?other,
                    "a placed texture lies where a texture the host writes does, and is not like it (width, height, format of each): {pair:?}, levels {} and {}, layers {} and {}",
                    r.desc.mip_levels, o.desc.mip_levels, r.desc.depth_or_array_size, o.desc.depth_or_array_size
                );
            }
        }
        // 在 `TARGETS_AT` 锁内写入当前世代，后续同世代查询走无锁负向快径；
        // 若该地址目标贴图被替换或移除，对应桶世代递增会立即使其失效重查。
        r.host.no_alias_seen.store(cur, Release);
        return None;
    }
    Some(other)
}

/// Whether host copies are made on first use. On by default;
/// `VICTORY_LAZY_TEXTURES=0` makes each when the title creates its texture,
/// as before.
#[cfg(windows)]
fn lazy() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LAZY_TEXTURES").is_none_or(|v| v != "0"))
}

/// Whether a texture described by `desc` takes its contents from title
/// memory: one the host neither renders to nor writes (no target, depth or
/// unordered access flag). Its host copy can be made again from that
/// memory; any other texture's contents exist on the host alone.
#[cfg(windows)]
fn fills(desc: &ResourceDesc) -> bool {
    const TARGET_DEPTH_UNORDERED: u32 = 0x7;
    desc.dimension != BUFFER && desc.flags & TARGET_DEPTH_UNORDERED == 0
}

/// Whether the title fills texture `this` itself ([`fills`]).
#[cfg(windows)]
pub(crate) fn title_fills(this: This) -> bool {
    !this.is_null() && fills(&resource(this).desc)
}

/// Whether a texture described by `desc` gets its host copy when a view of
/// it is written into a view heap, instead of on its first use: one the
/// host writes through unordered access alone (no target or depth flag)
/// whose texels take `most` bytes or fewer.
///
/// A host copy is made when a list names its texture. A target or a depth
/// texture is always named, by the list that binds it. A texture written
/// through unordered access may never be: the title's programs can take
/// both the view they write and the view they read from the view heap by an
/// index they read from a buffer, and then no list names it. The terrain's
/// virtual texture does: its page table (256x256 R16_UINT, six levels) is
/// written by `terrain_indirection_texture:CS_UpdateIndirection` and read
/// by the tessellated terrain's `PS_TexturedDeferred` that way. Its slot
/// waited for a whole run and read as nothing, so every lookup gave page 0:
/// one tile of the atlas repeated over the ground next to water, and
/// changed as the title drew that page again.
///
/// The size keeps this to tables. Of the 39 such textures nothing else had
/// made after 4,200 frames at a beach, 33 were under 1 MiB (1.9 MiB
/// together, the page table among them); the other six took 91 MiB.
#[cfg(windows)]
fn made_with_view(desc: &ResourceDesc, most: u64) -> bool {
    const TARGET_DEPTH_UNORDERED: u32 = 0x7;
    const UNORDERED: u32 = 0x4;
    if desc.dimension == BUFFER || desc.flags & TARGET_DEPTH_UNORDERED != UNORDERED {
        return false;
    }
    let Some((bytes, block)) = element(desc.format) else {
        return false;
    };
    let first = desc.width.div_ceil(block)
        * u64::from(desc.height).div_ceil(block)
        * bytes
        * u64::from(desc.depth_or_array_size.max(1))
        * u64::from(desc.sample_count.max(1));
    // (All levels are a third more than the first.)
    let all = if desc.mip_levels == 1 {
        first
    } else {
        first + first / 3
    };
    all <= most
}

/// Whether texture `this` gets its host copy when a view of it is written
/// into a view heap ([`made_with_view`]). `VICTORY_UNORDERED_NOW_KB` is the
/// most its texels take, 1024 by default; 0: none does, as before.
#[cfg(windows)]
pub(crate) fn made_with_its_view(this: This) -> bool {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let most = *MOST.get_or_init(|| {
        std::env::var("VICTORY_UNORDERED_NOW_KB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(1024)
            << 10
    });
    !this.is_null() && most > 0 && made_with_view(&resource(this).desc, most)
}

/// Whether `this` is a texture whose host copy is not made yet (and may
/// still be): a descriptor slot written with a view of it waits
/// (`crate::descriptor::make_waiting`).
#[cfg(windows)]
pub(crate) fn host_waits(this: This) -> bool {
    if this.is_null() || !lazy() {
        return false;
    }
    let r = resource(this);
    r.desc.dimension != BUFFER
        && !r.host.refused.load(std::sync::atomic::Ordering::Relaxed)
        && r.host.made.lock().unwrap_or_else(|e| e.into_inner()).is_none()
}

/// 内部宿主副本获取结果：区分已创建/命中、显存高压池暂缓（`Deferred`）与不可创建（`None`）。
#[cfg(windows)]
enum HostedOutcome {
    Made(Made),
    Deferred,
    None,
}

/// The host side of title texture `this`: made now if it is not there and
/// `make` says so. `None` for buffers and for textures the host refuses.
#[cfg(windows)]
fn hosted(this: This, make: bool) -> Option<Made> {
    match hosted_outcome(this, make) {
        HostedOutcome::Made(made) => Some(made),
        HostedOutcome::Deferred | HostedOutcome::None => None,
    }
}

/// 完整结果版本的 [`hosted`]，显式透传显存高压暂缓态 `Deferred`，避免上层队列误将其当成永久失败丢弃。
#[cfg(windows)]
fn hosted_outcome(this: This, make: bool) -> HostedOutcome {
    use std::sync::atomic::Ordering::Relaxed;
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return HostedOutcome::None;
    }
    let (result, created) = {
        let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
        let mut created = false;
        if made.is_none() {
            if !make || r.host.refused.load(Relaxed) {
                return HostedOutcome::None;
            }
            let clear = r
                .host
                .clear
                .as_ref()
                .map_or(std::ptr::null(), |c| std::ptr::from_ref(c).cast::<c_void>());
            // Levels on demand (`crate::tiles`): a texture the title places in
            // memory and fills, of a megabyte or more, that does not hold all
            // its levels now, is made without memory and given it level by
            // level. It does not hold them all if its memory is not all
            // mapped, if the next texture starts inside its span, or if a
            // view of it starts below level 0. Every other texture, and this
            // one if the card will not have it so, is made as before.
            const TEXTURE_2D: u32 = 3;
            let mut tiled = None;
            let mut texture = None;
            let shape_fits = fills(&r.desc)
                && r.desc.dimension == TEXTURE_2D
                && r.desc.depth_or_array_size == 1
                && r.desc.mip_levels > 1
                && r.desc.sample_count <= 1;
            if shape_fits && r.host.placed.load(Relaxed) && crate::tiles::wanted() {
                let bytes = footprint(&r.desc).map_or(0, |f| f.size);
                let start = r.data() as u64;
                // What the upload can read: a console layout, no XOR mode
                // (`crate::texture` `staging`).
                let readable = texture_layout(&r.desc).is_some_and(|t| !t.planes[0].layout.desc.swizzle.xor());
                let partly = readable
                    && bytes >= crate::tiles::floor()
                    && (!crate::texture::committed(r.data().cast_const(), bytes as usize)
                        || crate::descriptor::host::next_start(start, start.saturating_add(bytes)).is_some()
                        || crate::descriptor::host::first_viewed(start).is_some_and(|first| first > 0));
                let reserved = if partly { host_texture_as(&r.desc, r.host.state, clear, true) } else { None };
                let cut = reserved
                    .as_ref()
                    .zip(crate::host::host())
                    .and_then(|(t, host)| crate::tiles::Tiled::make(&host.device, t, u32::from(r.desc.mip_levels)));
                // (Both or neither: a reserved texture the card will not cut
                // into tiles is dropped here, and the old kind is made below.)
                if cut.is_some() {
                    tiled = cut;
                    texture = reserved;
                }
            }
            // The levels views show ([`held_only`]), those of the slots shaders
            // pick by index among them.
            let mut base = 0;
            let mut prefill = None;
            if texture.is_none() && shape_fits && r.host.placed.load(Relaxed) && held_only() && alias_of(this).is_none() {
                let wanted = r.host.wanted.load(Relaxed);
                let viewed = crate::descriptor::host::first_viewed(r.data() as u64).unwrap_or(u32::MAX);
                let first = wanted.min(viewed);
                let first = if first == u32::MAX { 0 } else { first };
                base = base_level(&r.desc, first.saturating_add(r.host.reduced.load(Relaxed)));
                // The store has its larger levels: made whole at once.
                if over_cap(&r.desc) == 0
                    && base > 0
                    && tiled.is_none()
                    && let Some(found) = stored_levels(r, first)
                {
                    base = 0;
                    prefill = Some(found);
                }
            }
            let outcome = match texture {
                Some(texture) => HostTextureOutcome::Made(texture, None),
                None => host_texture_as_outcome(&r.desc.from_level(base), r.host.state, clear, false),
            };
            let (texture, pool_block) = match outcome {
                HostTextureOutcome::Made(texture, pool_block) => (texture, pool_block),
                HostTextureOutcome::Deferred => return HostedOutcome::Deferred,
                HostTextureOutcome::Refused => {
                    // Only permanently mark `refused` when the GPU genuinely rejected
                    // the format/description under healthy VRAM/commit headroom; never
                    // permanently kill a texture on a transient memory/OOM dip.
                    let transient = crate::residency::upload_refused()
                        || crate::host::emergency_pressure()
                        || !room_lately();
                    if !transient {
                        r.host.refused.store(true, Relaxed);
                    }
                    return HostedOutcome::None;
                }
            };
            let twin = twin_texture(&r.desc, &texture);
            // One line per depth texture with unordered access: its address is
            // the one target dumps and the captured frame's list of commands
            // name.
            if r.desc.flags & 6 == 6 {
                tracing::info!(
                    resource = ?this,
                    desc = ?r.desc,
                    twin = twin.is_some(),
                    "depth texture with unordered access"
                );
            }
            let state = crate::host::legal_state(&texture, crate::host::texture_state(r.host.state));
            let filled = fills(&r.desc);
            let cpu_uploadable =
                texture_layout(&r.desc).is_some_and(|t| !t.planes[0].layout.desc.swizzle.xor());
            let uploaded_at = initial_upload_state(
                filled,
                r.desc.sample_count,
                cpu_uploadable,
                r.host.host_written.load(std::sync::atomic::Ordering::Acquire),
            );
            let mut host = match tiled {
                Some(tiled) => HostTexture::new_tiled(texture, state, tiled, uploaded_at),
                None => HostTexture::new(texture, state, uploaded_at),
            };
            host.base = base;
            host.pool_block = pool_block;
            *host.prefill.get_mut().unwrap_or_else(|e| e.into_inner()) = prefill;
            host.grown.store(r.host.grown.swap(false, Relaxed), Relaxed);
            if base > 0 {
                HELD[0].fetch_add(1, Relaxed);
                HELD[1].fetch_add(host.bytes, Relaxed);
                HELD[3].fetch_add(footprint(&r.desc).map_or(0, |f| f.size), Relaxed);
            }
            host.filled = filled;
            if host.filled {
                KINDS[0].fetch_add(1, Relaxed);
                KINDS[1].fetch_add(host.bytes, Relaxed);
            }
            if r.host.gone.load(Relaxed) {
                KINDS[4].fetch_add(1, Relaxed);
                KINDS[5].fetch_add(host.bytes, Relaxed);
            }
            KINDS[6].fetch_add(1, Relaxed);
            let block_u32 = host.pool_block.unwrap_or(u32::MAX);
            #[cfg(feature = "diagnostics")]
            census_note_hosted(r, host.filled, host.bytes, twin.as_ref().map_or(0, |t| t.colour.bytes));
            *made = Some((std::sync::Arc::new(host), twin));
            r.host.pool_block.store(block_u32, Relaxed);
            r.host.pin_skip_until_ms.store(0, Relaxed);
            r.host.has_host.store(true, std::sync::atomic::Ordering::Release);
            bump_tex_desc_epoch(this as usize);
            created = true;
            // Slots the title wrote with views of it while it had no host copy
            // are made before the next submission runs.
            crate::descriptor::texture_made(this as usize);
        }
        let now = crate::host::moment();
        if r.host.used.load(Relaxed) != now {
            r.host.used.store(now, Relaxed);
        }
        (made.clone(), created)
    };
    if created {
        // 先释放 `r.host.made` 再同步 `LIVE_TEXTURES`，热路径（已有副本）零额外加锁。
        sync_live_texture(this as usize, r);
    }
    match result {
        Some(made) => HostedOutcome::Made(made),
        None => HostedOutcome::None,
    }
}

/// The host copy of title texture `this` if it is made, without making it
/// (for diagnostics, which must not count as a use).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn host_made<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    let (host, _) = hosted(this, false)?;
    // SAFETY: as in `host_resource`.
    Some(unsafe { &*std::ptr::from_ref(&host.texture) })
}

/// Unconditional host-texture floor for a given local VRAM budget (`None` when
/// the adapter does not report one): up to 2 GiB, capped at a quarter of the
/// reported budget so 4Ã¢â‚¬â€œ6 GiB cards do not bypass the budget check early.
#[cfg(any(windows, test))]
fn texture_floor_bytes(vram_budget: Option<u64>) -> u64 {
    const MAX_FLOOR: u64 = 2 << 30;
    match vram_budget {
        Some(budget) => MAX_FLOOR.min(budget / 4),
        None => MAX_FLOOR,
    }
}

/// Default budget share (percent) up to which [`room`] admits new
/// filled-texture host copies and [`room_lately`] keeps old descriptor views
/// alive in legacy VRAM mode. Matched to [`crate::host::VRAM_EVICT_SOFT_PCT`]
/// (85 %) so 5 s eviction toward 80 % begins at the exact line where [`room`]
/// stops admitting, leaving neither an 85..90 % admit/evict overlap nor a dead
/// band where waiting textures sit below the 5 s eviction threshold.
#[cfg(windows)]
const DEFAULT_TEXTURE_ROOM_PCT: u64 = crate::host::VRAM_EVICT_SOFT_PCT;
/// 零 WDDM 增量池内空洞复用的原始物理显存紧急红线（% of budget）：
/// 与 88% 新堆/卡上缓冲红线拆开，避免物理显存刚越过 88% 就一刀切拦死既有非空块内的现成空洞复用。
#[cfg(windows)]
const RAW_HOLE_REUSE_REDLINE_PCT: u64 = crate::residency::VRAM_RAW_HOLE_REUSE_REDLINE_PCT;
/// Hard cap on how much fragmented free space inside non-empty texture-pool
/// blocks (plus free tile-pool bytes) may be credited against local VRAM usage
/// under normal pressure.
#[cfg(windows)]
const MAX_FRAGMENTED_CREDIT_BYTES: u64 = 256 << 20;

/// Snapshot of raw physical VRAM usage, bounded-fragmentation effective usage,
/// and texture-pool admission gates.
#[cfg(windows)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct VramPressureSnapshot {
    budget_bytes: u64,
    raw_used_bytes: u64,
    effective_used_bytes: u64,
    raw_high_pressure: bool,
    allow_new_texture_heap: bool,
}

/// Evaluates the next raw physical VRAM high-pressure flag from `(budget, raw_used)`
/// and the prior latched flag `was_high`, sharing the exact threshold pair with
/// `residency::apply_raw_local_guardrail`.
#[cfg(all(windows, test))]
pub(crate) fn raw_vram_high_for(budget: u64, raw_used: u64, was_high: bool) -> bool {
    crate::residency::raw_vram_high_for(budget, raw_used, was_high)
}

/// Computes how much non-empty fragmented pool room (including free tile-pool
/// bytes) may be credited against local VRAM usage:
/// - `0` under raw high pressure (fragmented holes cannot return physical VRAM
///   to WDDM for standalone buffer or render-target allocations);
/// - under normal pressure, one quarter of non-whole free bytes capped at
///   `min(budget / 32, MAX_FRAGMENTED_CREDIT_BYTES)`.
#[cfg(windows)]
fn fragmented_pool_credit(budget: u64, non_whole_free_bytes: u64, raw_high: bool) -> u64 {
    if raw_high || budget == 0 {
        return 0;
    }
    let cap = (budget / 32).min(MAX_FRAGMENTED_CREDIT_BYTES);
    (non_whole_free_bytes / 4).min(cap)
}

/// 按显式原始显存边界 `(enter, exit)` 纯计算有效显存占用与新堆准入门控。
#[cfg(windows)]
#[allow(clippy::too_many_arguments)]
fn compute_vram_pressure_with_bounds(
    budget: u64,
    raw_used: u64,
    whole_free_bytes: u64,
    fragmented_free_bytes: u64,
    tile_free_bytes: u64,
    buffer_reserve_bytes: u64,
    target_reserve_bytes: u64,
    was_high: bool,
    raw_bounds: (u64, u64),
) -> VramPressureSnapshot {
    let raw_high = crate::residency::raw_vram_high_with_bounds(budget, raw_used, was_high, raw_bounds);
    let non_whole_free = fragmented_free_bytes.saturating_add(tile_free_bytes);
    let frag_credit = fragmented_pool_credit(budget, non_whole_free, raw_high);
    let deductible = whole_free_bytes.saturating_add(frag_credit);
    let mut effective = raw_used
        .saturating_sub(deductible)
        .saturating_add(buffer_reserve_bytes)
        .saturating_add(target_reserve_bytes);
    // Under raw physical high pressure, fragmented holes or depleted reserves
    // must not pull effective usage back below the soft eviction watermark.
    if raw_high && budget > 0 {
        let post_whole_raw = raw_used.saturating_sub(whole_free_bytes);
        let soft_line = budget / 100 * crate::host::VRAM_EVICT_SOFT_PCT;
        let enter_raw = raw_bounds.0;
        if post_whole_raw >= soft_line {
            effective = effective.max(post_whole_raw);
        } else if raw_used >= enter_raw && whole_free_bytes == 0 {
            effective = effective.max(soft_line);
        }
    }
    VramPressureSnapshot {
        budget_bytes: budget,
        raw_used_bytes: raw_used,
        effective_used_bytes: effective,
        raw_high_pressure: raw_high,
        allow_new_texture_heap: !raw_high,
    }
}

/// Pure calculation of effective VRAM usage and raw physical pressure gates
/// (shared between runtime checks and unit tests).
#[cfg(windows)]
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn compute_vram_pressure(
    budget: u64,
    raw_used: u64,
    whole_free_bytes: u64,
    fragmented_free_bytes: u64,
    tile_free_bytes: u64,
    buffer_reserve_bytes: u64,
    target_reserve_bytes: u64,
    was_high: bool,
) -> VramPressureSnapshot {
    compute_vram_pressure_with_bounds(
        budget,
        raw_used,
        whole_free_bytes,
        fragmented_free_bytes,
        tile_free_bytes,
        buffer_reserve_bytes,
        target_reserve_bytes,
        was_high,
        crate::residency::raw_vram_bounds(budget),
    )
}

/// 100 ms 缓存的 `allow_new_texture_heap` 状态，并在 `vram_pressure_snapshot_with` 采样时同步刷新，
/// 避免刚进入原始高压回差态时 `pool::texture` 仍读到旧缓存 `true` 而误开新 64 MiB 堆。
#[cfg(windows)]
static LAST_ALLOW_NEW_HEAP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[cfg(windows)]
#[inline]
fn note_allow_new_texture_heap(allow: bool) {
    let tenth = crate::host::now_ms() / 100 + 1;
    LAST_ALLOW_NEW_HEAP.store(
        (tenth << 1) | u64::from(allow),
        std::sync::atomic::Ordering::Relaxed,
    );
}

/// Samples local VRAM pressure and texture-pool fragmentation, updating the
/// shared latched raw physical VRAM hysteresis state in `residency`.
#[cfg(windows)]
fn vram_pressure_snapshot_with(
    memory: Option<[u64; 4]>,
    nonblocking_pool: bool,
) -> VramPressureSnapshot {
    use std::sync::atomic::Ordering::Relaxed;
    let Some([budget, raw_used, ..]) = memory else {
        return VramPressureSnapshot {
            allow_new_texture_heap: true,
            ..Default::default()
        };
    };
    let (whole_free_bytes, fragmented_free_bytes) = if nonblocking_pool {
        crate::pool::try_spare_and_fragmented_room()
    } else {
        crate::pool::spare_and_fragmented_room()
    };
    let tile_free_bytes = crate::tiles::STATS[3]
        .load(Relaxed)
        .saturating_sub(crate::tiles::given_total());
    let buffer_reserve = crate::shadow::card_room_kept_for(Some(budget));
    let target_reserve = targets_room_kept();
    let raw_bounds = crate::residency::active_raw_vram_bounds(budget);
    // 与 `residency::apply_latched_raw_local_guardrail_with_raw` 共用唯一锁存态与档位边界，消除跨周期采样漂移。
    let raw_high = crate::residency::update_raw_vram_pressure(budget, raw_used);
    let snap = compute_vram_pressure_with_bounds(
        budget,
        raw_used,
        whole_free_bytes,
        fragmented_free_bytes,
        tile_free_bytes,
        buffer_reserve,
        target_reserve,
        raw_high,
        raw_bounds,
    );
    note_allow_new_texture_heap(snap.allow_new_texture_heap);
    snap
}

/// Samples local VRAM pressure and texture-pool fragmentation, updating the
/// shared latched raw physical VRAM hysteresis state in `residency`.
#[cfg(windows)]
fn vram_pressure_snapshot(memory: Option<[u64; 4]>) -> VramPressureSnapshot {
    vram_pressure_snapshot_with(memory, false)
}

/// Returns `(budget, raw_used, raw_high_pressure)` for cross-module coordination
/// (e.g. dropping texture-pool spare retention to zero during hysteresis).
#[cfg(windows)]
pub(crate) fn raw_vram_pressure(memory: Option<[u64; 4]>) -> Option<(u64, u64, bool)> {
    let snap = vram_pressure_snapshot(memory);
    (snap.budget_bytes > 0).then_some((
        snap.budget_bytes,
        snap.raw_used_bytes,
        snap.raw_high_pressure,
    ))
}

/// Returns whether creating a brand-new 64 MiB WDDM texture heap (or standalone
/// committed filled texture) is currently permitted.
#[cfg(windows)]
fn allow_new_texture_heap(memory: Option<[u64; 4]>) -> bool {
    vram_pressure_snapshot(memory).allow_new_texture_heap
}

/// 100 ms cached version of [`allow_new_texture_heap`] so hot texture creation
/// paths do not query DXGI on every allocation.
#[cfg(windows)]
pub(crate) fn allow_new_texture_heap_lately() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let tenth = crate::host::now_ms() / 100 + 1;
    let last = LAST_ALLOW_NEW_HEAP.load(Relaxed);
    if last >> 1 == tenth {
        return last & 1 != 0;
    }
    let allow = allow_new_texture_heap(crate::host::host().and_then(|h| h.video_memory()));
    LAST_ALLOW_NEW_HEAP.store((tenth << 1) | u64::from(allow), Relaxed);
    allow
}

/// 供 `let_go_idle` 使用的非阻塞有效显存占用采样：避免被 `pool::TEXTURES` 持锁建堆阻塞。
#[cfg(windows)]
fn effective_vram_usage(memory: Option<[u64; 4]>) -> u64 {
    vram_pressure_snapshot_with(memory, true).effective_used_bytes
}

/// 高压空洞复用态下出现空洞耗尽的纹理池侧，用于在 `let_go_idle` 定向优先驱逐并触发富余侧整空块释放。
#[cfg(windows)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StarvedPool {
    None,
    Large,
    Small,
}

#[cfg(windows)]
static STARVED_POOL: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
#[cfg(windows)]
static LAST_SURPLUS_RELEASE_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// 大小双纹理池独立空洞探针尺寸：大池设为 `2 MiB`（消除紧显存下仅剩 `~1.5 MiB` 碎片空洞时
/// 误报有洞导致的 `TEX_HEALTH.deferred` 空转），小池保持 `64 KiB` 对齐粒度。
#[cfg(windows)]
pub(crate) const LARGE_HOLE_PROBE_BYTES: u64 = 2 << 20;
#[cfg(windows)]
pub(crate) const SMALL_HOLE_PROBE_BYTES: u64 = 64 << 10;

#[cfg(windows)]
fn note_starved_pool(starved: StarvedPool) {
    let code = match starved {
        StarvedPool::None => 0,
        StarvedPool::Large => 1,
        StarvedPool::Small => 2,
    };
    STARVED_POOL.store(code, std::sync::atomic::Ordering::Relaxed);
}

#[cfg(windows)]
fn current_starved_pool() -> StarvedPool {
    match STARVED_POOL.load(std::sync::atomic::Ordering::Relaxed) {
        1 => StarvedPool::Large,
        2 => StarvedPool::Small,
        _ => StarvedPool::None,
    }
}

#[cfg(windows)]
fn maybe_release_surplus_empty_blocks(release_small: bool) {
    use std::sync::atomic::Ordering::Relaxed;
    if allow_new_texture_heap_lately() {
        return;
    }
    let now = crate::host::now_ms();
    let prev = LAST_SURPLUS_RELEASE_MS.load(Relaxed);
    if prev != 0 && now.saturating_sub(prev) < 100 {
        return;
    }
    if LAST_SURPLUS_RELEASE_MS
        .compare_exchange(prev, now.max(1), Relaxed, Relaxed)
        .is_ok()
    {
        let _ = crate::pool::try_release_empty_blocks_from(release_small);
    }
}

/// 高压空洞复用态下本侧纹理池未命中既有非空块空洞时调用（调用方已释放本侧池锁）：
/// 登记饥饿侧并按 100 ms 节流尝试把富余侧已排空的整块堆归还 WDDM。
#[cfg(windows)]
pub(crate) fn note_pool_hole_miss(is_small: bool) {
    note_starved_pool(if is_small {
        StarvedPool::Small
    } else {
        StarvedPool::Large
    });
    maybe_release_surplus_empty_blocks(!is_small);
}

/// 按纹理池侧独立判断是否存在可推进上传的显存/空洞空间：
/// - 常规压力下：有效显存占用必须低于 `room_pct`；
/// - 原始物理显存高压回差态下：新 WDDM 堆已被 `allow_new_texture_heap_lately` 严格禁止，
///   仅当物理显存低于紧急空洞复用上限（95%）且**对应目标池**既有非空块内存在现成空洞时放行，
///   避免 16 MiB 小池富余空洞误报掩盖 64 MiB 大池空洞枯竭（或反之）。
#[cfg(windows)]
fn pool_hole_allows_tier(
    snap: VramPressureSnapshot,
    room_pct: u64,
    holes: crate::pool::DualPoolHoles,
    is_small: bool,
) -> bool {
    if snap.budget_bytes == 0 {
        return true;
    }
    if !snap.raw_high_pressure {
        return snap.effective_used_bytes < snap.budget_bytes / 100 * room_pct;
    }
    let tier_hole = if is_small { holes.small } else { holes.large };
    snap.raw_used_bytes < snap.budget_bytes / 100 * RAW_HOLE_REUSE_REDLINE_PCT && tier_hole
}

/// 上传队列主准入判定（`room_now`）：高压回差态下以大池空洞（`holes.large`）为门槛，
/// 防止 16 MiB 小池富余遮蔽 64 MiB 大池枯竭而令绑定队列在 `deferred` 路径持续空转。
#[cfg(windows)]
fn room_allows_with_dual_holes(
    snap: VramPressureSnapshot,
    room_pct: u64,
    holes: crate::pool::DualPoolHoles,
) -> bool {
    pool_hole_allows_tier(snap, room_pct, holes, false)
}

/// 判断纹理上传队列是否可继续推进（历史单布尔接口，保留供既有单测调用）。
#[cfg(all(windows, test))]
fn room_allows_with_pool_hole(
    snap: VramPressureSnapshot,
    room_pct: u64,
    has_pool_hole: bool,
) -> bool {
    if snap.budget_bytes == 0 {
        return true;
    }
    if !snap.raw_high_pressure {
        return snap.effective_used_bytes < snap.budget_bytes / 100 * room_pct;
    }
    snap.raw_used_bytes < snap.budget_bytes / 100 * RAW_HOLE_REUSE_REDLINE_PCT && has_pool_hole
}

/// Whether more host copies of textures the title fills may be made for
/// shaders that pick textures by index (`draw.rs` `heap_textures`): always
/// up to [`texture_floor_bytes`] bytes of them, beyond that while the card's
/// memory in use by this process is under [`room_percent`] of the budget the
/// system gives it (`VICTORY_TEXTURE_BUDGET_MB` sets a limit on those copies'
/// bytes instead). Past the budget the system moves the card's memory into the
/// PC's, which ended runs 20 and 24.
#[cfg(windows)]
pub(crate) fn room(memory: Option<[u64; 4]>) -> bool {
    let room = room_now(memory);
    // (For copies made without their largest levels: `want_level`.)
    LAST_ROOM.store(room, std::sync::atomic::Ordering::Relaxed);
    room
}

/// How many of a texture's largest levels a first upload may leave out when
/// the card has no room for it whole (`VICTORY_PRESSURE_LEVELS`, 2 by
/// default, 0 to 4; 0: none, waits black as before). Blurry instead of
/// black; the levels come back once the card has room ([`want_level`]).
/// (Ported from VIctory-NVIDIA 873d00c, PR #1759.)
#[cfg(windows)]
pub(crate) fn pressure_levels() -> u32 {
    static LEVELS: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *LEVELS.get_or_init(|| {
        std::env::var("VICTORY_PRESSURE_LEVELS").ok().and_then(|v| v.trim().parse::<u32>().ok()).unwrap_or(2).min(4)
    })
}

/// Whether the card had room for new textures when last asked.
#[cfg(windows)]
static LAST_ROOM: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Since start: first uploads made without their largest levels, copies
/// given their levels back with room, asks for levels while still no room.
#[cfg(windows)]
pub(crate) static REDUCED_COUNTS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// 因显存压力被 [`reduce_levels`] 砍掉最大 mip 层的纹理去重恢复队列。
///
/// 锁序协议（无环 DAG）：`REDUCED_QUEUE` 为最外层锁，严禁在持有 `r.host.made` / `LIVE_TEXTURES`
/// 期间获取；`Drop for Resource` 在释放内存前若 `in_reduced_queue == true` 必先获取本锁摘除自身，
/// 因此 `recover_reduced_step` 持本锁期间解引用队列中 `Resource` 指针绝不悬垂。
#[cfg(windows)]
struct ReducedQueue {
    order: std::collections::VecDeque<usize>,
    set: std::collections::HashSet<usize>,
}

#[cfg(windows)]
impl ReducedQueue {
    fn new() -> Self {
        Self {
            order: std::collections::VecDeque::new(),
            set: std::collections::HashSet::new(),
        }
    }

    fn push(&mut self, addr: usize) -> bool {
        if self.set.insert(addr) {
            self.order.push_back(addr);
            true
        } else {
            false
        }
    }

    fn push_front(&mut self, addr: usize) {
        if self.set.insert(addr) {
            self.order.push_front(addr);
        }
    }

    fn pop(&mut self) -> Option<usize> {
        while let Some(addr) = self.order.pop_front() {
            if self.set.remove(&addr) {
                return Some(addr);
            }
        }
        None
    }

    fn remove(&mut self, addr: usize) -> bool {
        self.set.remove(&addr)
    }

    fn len(&self) -> usize {
        self.set.len()
    }
}

#[cfg(windows)]
static REDUCED_QUEUE: std::sync::LazyLock<std::sync::Mutex<ReducedQueue>> =
    std::sync::LazyLock::new(|| std::sync::Mutex::new(ReducedQueue::new()));

/// `REDUCED_QUEUE` 当前待恢复纹理数量的无锁快检镜像（稳态无降级纹理时零加锁跳过）。
#[cfg(windows)]
static REDUCED_QUEUED_LEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// 返回 `REDUCED_QUEUE` 当前待自动升清的降级纹理实时深度，供周期遥测日志输出。
#[cfg(windows)]
#[allow(dead_code)]
pub(crate) fn reduced_queued_len() -> usize {
    REDUCED_QUEUED_LEN.load(std::sync::atomic::Ordering::Relaxed)
}

/// The texture placed at `address` with description `desc` is to be made
/// without its `levels` largest levels (the card has no room for it whole).
#[cfg(windows)]
pub(crate) fn reduce_levels(address: u64, desc: &[u32; 14], levels: u32) {
    use std::sync::atomic::Ordering::{Relaxed, Release};
    let Some(this) = texture_at(address, desc) else { return };
    let r = resource(this);
    r.host.reduced.store(levels, Relaxed);
    REDUCED_COUNTS[0].fetch_add(1, Relaxed);
    if levels > 0 {
        let mut q = REDUCED_QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        if q.push(this as usize) {
            r.host.in_reduced_queue.store(true, Release);
            REDUCED_QUEUED_LEN.store(q.len(), Relaxed);
        }
    }
}

/// 当显存恢复充裕（`LAST_ROOM && allow_new_texture_heap_lately() && !emergency`）时，
/// 每次限速自动恢复最多 `max_per_call` 张因 `VICTORY_PRESSURE_LEVELS` 降级的低 mip 纹理，
/// 清除 `reduced`、重建全分辨率 `mip0` 副本并通过 `read_short` 重新入队静态 bindless 槽位。
#[cfg(windows)]
pub(crate) fn recover_reduced_step(max_per_call: usize) -> usize {
    use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
    if max_per_call == 0
        || REDUCED_QUEUED_LEN.load(Relaxed) == 0
        || !held_only()
        || crate::host::emergency_pressure()
        || !LAST_ROOM.load(Relaxed)
        || !allow_new_texture_heap_lately()
    {
        return 0;
    }
    let mut recovered = 0usize;
    let mut requeue_starts: Vec<u64> = Vec::new();
    for _ in 0..max_per_call {
        if !LAST_ROOM.load(Relaxed) || !allow_new_texture_heap_lately() {
            break;
        }
        let mut q = REDUCED_QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        let Some(at) = q.pop() else {
            REDUCED_QUEUED_LEN.store(0, Relaxed);
            break;
        };
        // SAFETY: `at` 处于 `REDUCED_QUEUE` 登记态且 `in_reduced_queue == true`，
        // `Drop for Resource` 释放内存前必先等待获取 `REDUCED_QUEUE` 锁，因此此处解引用必存活。
        let r = unsafe { &*(at as *const Resource) };
        let reduced = r.host.reduced.load(Relaxed);
        let mut keep_queued = false;
        if reduced > 0 {
            if !r.host.has_host.load(Acquire) {
                // 尚未建副本或副本已被驱逐：直接清除降级标记，下次建副本即全分辨率 `mip0`。
                if r.host.reduced.swap(0, Relaxed) > 0 {
                    r.host.wanted.store(0, Relaxed);
                    REDUCED_COUNTS[1].fetch_add(1, Relaxed);
                    requeue_starts.push(r.data() as u64);
                    recovered += 1;
                }
            } else {
                want_level(at as This, 0);
                if r.host.reduced.load(Relaxed) > 0 {
                    if !LAST_ROOM.load(Relaxed) {
                        // 恢复中途显存空间消失：放回队首等待下一轮再试。
                        q.push_front(at);
                        keep_queued = true;
                    } else {
                        // 例如小纹理降级后 `base_level` 仍为 0：`want_level` 早退时直接清标记。
                        r.host.reduced.store(0, Relaxed);
                    }
                } else {
                    requeue_starts.push(r.data() as u64);
                    recovered += 1;
                }
            }
        }
        if !keep_queued {
            r.host.in_reduced_queue.store(false, Release);
        }
        REDUCED_QUEUED_LEN.store(q.len(), Relaxed);
        drop(q);
        if keep_queued {
            break;
        }
    }
    for start in requeue_starts {
        crate::descriptor::host::read_short(start);
    }
    recovered
}

#[cfg(windows)]
fn room_now(memory: Option<[u64; 4]>) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    const WITHOUT_BUDGET: u64 = 4 << 30;
    static LIMIT: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    let limit = *LIMIT.get_or_init(|| {
        let mb = std::env::var("VICTORY_TEXTURE_BUDGET_MB").ok()?;
        mb.trim().parse::<u64>().ok().map(|mb| mb << 20)
    });
    // (With the tiles of the copies made level by level, whose own bytes
    // count as none: `crate::tiles`.)
    let filled = KINDS[1].load(Relaxed) + crate::tiles::given_total();
    if let Some(limit) = limit {
        return filled < limit;
    }
    let floor = texture_floor_bytes(memory.map(|[budget, ..]| budget));
    if filled < floor {
        return true;
    }
    match memory {
        // What is kept for card copies of title buffers not made yet
        // (`crate::shadow::card_room_kept`) and for the render targets a
        // world makes in its first frame ([`targets_room_kept`]) counts as
        // used.
        Some(_) => {
            // While the PC's memory is short, windows of title memory come
            // first: textures stop three points earlier, so the card keeps
            // room for them (`crate::shadow::ram_tight`).
            let percent = if crate::shadow::ram_tight() { room_percent().saturating_sub(3) } else { room_percent() };
            let snap = vram_pressure_snapshot(memory);
            let holes = if snap.raw_high_pressure
                && snap.raw_used_bytes < snap.budget_bytes / 100 * RAW_HOLE_REUSE_REDLINE_PCT
            {
                crate::pool::dual_pool_holes(LARGE_HOLE_PROBE_BYTES, SMALL_HOLE_PROBE_BYTES, 64 * 1024)
            } else {
                crate::pool::DualPoolHoles { large: false, small: false }
            };
            if !snap.raw_high_pressure || snap.allow_new_texture_heap || (holes.large && holes.small) {
                note_starved_pool(StarvedPool::None);
            } else if !holes.large && holes.small {
                note_starved_pool(StarvedPool::Large);
                maybe_release_surplus_empty_blocks(true);
            } else if holes.large && !holes.small {
                note_starved_pool(StarvedPool::Small);
                maybe_release_surplus_empty_blocks(false);
            }
            room_allows_with_dual_holes(snap, percent, holes)
        }
        None => filled < WITHOUT_BUDGET,
    }
}

/// The bytes of the card's memory the texture queue leaves free for
/// render targets and other host copies the host itself writes that are
/// not made yet: `VICTORY_CARD_ROOM_FOR_TARGETS_MB` (3,072; 0: none, as
/// before) less what such copies hold now.
///
/// Measured (runs 193, 197, 198): 652 MB of them before the world, 2,255
/// to 2,352 MB right after its first frame, 2,800 to 3,100 MB two minutes
/// on, none of them idle (run 198's census). They are made with no room
/// test, in the same frame as the card copies of title buffers (762 MB),
/// after the texture queue has filled the card to its line with textures
/// written while the world loaded (7.3 GB of them at the first world frame
/// of run 193, of which 2.3 GB were let go again within 13 seconds). The
/// card then stood at 99 to 100.5 % of its budget, buffer copies were
/// turned down for good (31 of 95 made: the frame 355 ms where 95 give
/// 238), and the queue was refused from the first world frame on. With
/// their room kept, the queue stops that much earlier while the world
/// loads and gets it back as the targets are made.
#[cfg(windows)]
pub(crate) fn targets_room_kept() -> u64 {
    use std::sync::atomic::Ordering::Relaxed;
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let most = *MOST.get_or_init(|| {
        crate::residency::env_override_u64("VICTORY_CARD_ROOM_FOR_TARGETS_MB")
            .unwrap_or_else(|| crate::residency::vram_policy().targets_room_mb)
            .min(8192)
            << 20
    });
    // Every host texture's bytes less those of the copies the title fills.
    let targets = HOST_TEXTURES[1].load(Relaxed).saturating_sub(KINDS[1].load(Relaxed));
    most.saturating_sub(targets)
}

/// [`room`] as it was at most a tenth of a second ago, for a question
/// asked of many textures a frame ([`room`] asks the system each time).
#[cfg(windows)]
pub(crate) fn room_lately() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    // The tenth of a second of the last asking, counted from 1, and its
    // answer in the lowest bit.
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let tenth = crate::host::now_ms() / 100 + 1;
    let last = LAST.load(Relaxed);
    if last >> 1 == tenth {
        return last & 1 != 0;
    }
    let room = room(crate::host::host().and_then(|h| h.video_memory()));
    LAST.store((tenth << 1) | u64::from(room), Relaxed);
    room
}

#[cfg(windows)]
fn parse_room_percent_with_default(raw: Option<&str>, default_pct: u64) -> u64 {
    crate::residency::parse_env_auto_u64(raw).map_or(default_pct, |percent| percent.clamp(50, 97))
}

#[cfg(all(windows, test))]
fn parse_room_percent(raw: Option<&str>) -> u64 {
    parse_room_percent_with_default(raw, DEFAULT_TEXTURE_ROOM_PCT)
}

/// The share of the card's budget, in percent, up to which host copies of
/// textures picked by index are made ([`room`]): [`DEFAULT_TEXTURE_ROOM_PCT`]
/// (85, aligned with [`crate::host::vram_keep`]'s soft eviction start) under
/// `VICTORY_VRAM_MODE=legacy`, or [`crate::residency::vram_policy`]'s
/// `texture_room_percent` in auto mode, unless `VICTORY_TEXTURE_ROOM_PERCENT`
/// says another (50 to 97).
#[cfg(windows)]
fn room_percent() -> u64 {
    static PERCENT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *PERCENT.get_or_init(|| {
        let default_pct = if crate::residency::legacy_vram_mode() {
            DEFAULT_TEXTURE_ROOM_PCT
        } else {
            crate::residency::vram_policy().texture_room_percent
        };
        parse_room_percent_with_default(std::env::var("VICTORY_TEXTURE_ROOM_PERCENT").ok().as_deref(), default_pct)
    })
}

/// For the card accounting line ([`card_accounting`]): the title texture
/// made for a view of memory at `address` with the resource description
/// `desc`, if there is one ([`texture_at`] makes it; this does not).
#[cfg(windows)]
pub(crate) fn placed_known(address: u64, desc: &[u32; 14]) -> Option<This> {
    // Without the filler words and with them: whichever `texture_at` keeps.
    let mut key = *desc;
    key[1] = 0;
    key[13] = 0;
    let map = placed_shard(address).read().unwrap_or_else(|e| e.into_inner());
    map.get(&(address, key)).or_else(|| map.get(&(address, *desc))).map(|&r| r as This)
}

/// For the card accounting line: whether title texture `this` has a host
/// copy now (2), had one that was let go and not made again (1), or never
/// had one (0); the bytes (its host copy's on the card, or without one
/// what its console layout takes in title memory); and where its title
/// memory is. `None` for buffers. Not a use of the texture.
#[cfg(windows)]
pub(crate) fn copy_state(this: This) -> Option<(u8, u64, u64)> {
    use std::sync::atomic::Ordering::Relaxed;
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return None;
    }
    let memory = r.data() as u64;
    let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    Some(match made.as_ref() {
        Some((host, _)) => (2, host.bytes, memory),
        None => (u8::from(r.host.gone.load(Relaxed)), footprint(&r.desc).map_or(0, |f| f.size), memory),
    })
}

/// One line of where the card's memory is and what the queue of textures
/// picked by index would need (`VICTORY_CARD_ACCOUNTING=1`; `draw.rs`
/// `card_accounting` says when, and hands over the queue's side: `room`
/// as the pass found it, `due` its counts, `never` and `gone` the memory
/// of the due textures without a host copy). The line holds
/// - the host copies of textures the title fills that are alive: how
///   many, their bytes, and the bytes of the levels whose title memory is
///   not mapped (a host copy is made with every level of the description;
///   a texture streaming in has its small levels only). A copy's bytes
///   are shared out to its levels by their texels, so that part is an
///   estimate;
/// - the due slots: how many, and their textures by what they have on
///   the card (a host copy alive: no card memory needed; never one; one
///   that was let go), with the bytes the last two would need and how
///   much of their memory is mapped now;
/// - the host copies let go, made again and made since the line before.
///
/// The textures are noted under the table's lock (their memory, their
/// description, their copy's bytes: about a millisecond for 18,000) and
/// the kernel is asked about their memory on a thread of its own, after
/// the lock is given back: one question for a texture that is all there
/// (up to 256 pages each; 18,000 textures of 5.5 GB are 1.4 million
/// pages, some 20,000 questions), one per level and array slice more for
/// one that is not. Not measured: a tenth to half a second is expected,
/// and the line says what it took. No line is begun while one is walking.
#[cfg(windows)]
pub(crate) fn card_accounting(room: bool, due: [u64; 5], never: Vec<(u64, u64)>, gone: Vec<(u64, u64)>) {
    use std::sync::atomic::Ordering::Relaxed;
    static WALKING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    // Host copies let go and their bytes, made again and their bytes, and
    // made in all, at the line before.
    static BEFORE: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];
    if WALKING.swap(true, Relaxed) {
        return;
    }
    let began = std::time::Instant::now();
    // (The last: made level by level, its bytes are those of its tiles.)
    let mut copies: Vec<(usize, ResourceDesc, u64, bool)> = Vec::new();
    // Textures the title fills without a host copy: never one, one let go.
    let mut without = [0u64; 2];
    {
        let all = textures();
        for &at in all.iter() {
            // SAFETY: as in `let_go_idle`.
            let r = unsafe { &*(at as *const Resource) };
            if !fills(&r.desc) {
                continue;
            }
            let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
            match made.as_ref() {
                Some((host, _)) => copies.push(match &host.tiled {
                    Some(tiled) => (r.data() as usize, r.desc, tiled.given_bytes(), true),
                    None => (r.data() as usize, r.desc, host.bytes, false),
                }),
                None => without[usize::from(r.host.gone.load(Relaxed))] += 1,
            }
        }
    }
    let kinds = KINDS.each_ref().map(|k| k.load(Relaxed));
    let mut since = [0u64; 5];
    for ((slot, now), before) in since.iter_mut().zip([kinds[2], kinds[3], kinds[4], kinds[5], kinds[6]]).zip(&BEFORE) {
        *slot = now.saturating_sub(before.swap(now, Relaxed));
    }
    let video = crate::host::host().and_then(|h| h.video_memory());
    let noted_us = began.elapsed().as_micros() as u64;
    let walk = move || {
        fn texels(m: &texture::Mip) -> u64 {
            u64::from(m.width) * u64::from(m.height) * u64::from(m.depth)
        }
        let began = std::time::Instant::now();
        // Copies; their bytes; the bytes of levels not mapped; copies with
        // a level not mapped; with the largest level not mapped; with no
        // level mapped; copies without a console layout (not asked).
        let mut c = [0u64; 7];
        // Of the copies: made level by level, and the bytes of their tiles.
        let mut on_demand = [0u64; 2];
        for &(memory, desc, bytes, by_level) in &copies {
            c[0] += 1;
            c[1] += bytes;
            if by_level {
                on_demand[0] += 1;
                on_demand[1] += bytes;
                continue;
            }
            let Some(layout) = texture_layout(&desc).map(|t| t.planes[0].layout.clone()) else {
                c[6] += 1;
                continue;
            };
            if layout.size == 0 || crate::texture::committed(memory as *const u8, layout.size as usize) {
                continue;
            }
            c[3] += 1;
            // Every slice holds the whole chain: the levels of the tail in
            // its first block, the others after it from the smallest up
            // (`victory_formats::texture::Layout`).
            let mips = &layout.mips;
            let tail = (layout.first_tail_mip as usize).min(mips.len());
            let there = |from: u64, to: u64| {
                (0..u64::from(layout.slices)).all(|slice| {
                    let at = memory as u64 + slice * layout.slice_size + from;
                    crate::texture::committed(at as *const u8, (to - from) as usize)
                })
            };
            let all: u64 = mips.iter().map(texels).sum::<u64>().max(1);
            let (mut missing, mut any) = (0u64, false);
            for (level, m) in mips.iter().enumerate().take(tail) {
                let end = if level == 0 { layout.slice_size } else { mips[level - 1].offset };
                if end <= m.offset {
                    continue;
                }
                if there(m.offset, end) {
                    any = true;
                } else {
                    missing += texels(m);
                    c[4] += u64::from(level == 0);
                }
            }
            if tail < mips.len() {
                if there(0, layout.alignment.min(layout.slice_size).max(1)) {
                    any = true;
                } else {
                    missing += mips[tail..].iter().map(texels).sum::<u64>();
                }
            }
            c[2] += (u128::from(bytes) * u128::from(missing) / u128::from(all)) as u64;
            c[5] += u64::from(!any);
        }
        // Of the due textures without a host copy: how many; the bytes of
        // their memory; with all of it mapped, and those bytes; with part
        // of it mapped, and the bytes that are; with none of it mapped.
        let mapped = |list: &[(u64, u64)]| {
            let mut n = [0u64; 7];
            for &(at, len) in list {
                n[0] += 1;
                n[1] += len;
                let there = crate::texture::mapped_bytes(at as *const u8, len as usize);
                if len > 0 && there >= len {
                    n[2] += 1;
                    n[3] += len;
                } else if there > 0 {
                    n[4] += 1;
                    n[5] += there;
                } else {
                    n[6] += 1;
                }
            }
            n
        };
        let (never, gone) = (mapped(&never), mapped(&gone));
        let [budget_mb, used_mb] = video.map_or([0, 0], |v| [v[0] >> 20, v[1] >> 20]);
        let [copies_n, copies_mb, unmapped_mb, partly, largest, nothing, unknown] =
            [c[0], c[1] >> 20, c[2] >> 20, c[3], c[4], c[5], c[6]];
        let [without_never, without_gone] = without;
        let [due_slots, due_uploaded, due_other, alive_n, alive_mb] = [due[0], due[1], due[2], due[3], due[4] >> 20];
        let [never_n, never_mb, never_whole, never_whole_mb, never_part, never_part_mb, never_none] =
            [never[0], never[1] >> 20, never[2], never[3] >> 20, never[4], never[5] >> 20, never[6]];
        let [gone_n, gone_mb, gone_whole, gone_whole_mb, gone_part, gone_part_mb, gone_none] =
            [gone[0], gone[1] >> 20, gone[2], gone[3] >> 20, gone[4], gone[5] >> 20, gone[6]];
        let [let_go, let_go_mb, again, again_mb, made] = [since[0], since[1] >> 20, since[2], since[3] >> 20, since[4]];
        let walk_ms = began.elapsed().as_millis() as u64;
        let [by_level_n, by_level_mb] = [on_demand[0], on_demand[1] >> 20];
        tracing::info!(
            "card accounting: room {room}, the card {used_mb} MB in use of a budget of {budget_mb} MB; host copies of textures the title \
             fills: {copies_n} alive {copies_mb} MB, of which {unmapped_mb} MB are levels whose title memory is not mapped ({partly} copies \
             with such a level, {largest} of them the largest level, {nothing} with no level mapped; {unknown} without a console layout, not \
             asked); title textures without a host copy: {without_never} never had one, {without_gone} had one let go; due slots: \
             {due_slots} ({due_uploaded} uploaded before, {due_other} of nothing the title fills), their textures: {alive_n} with a host \
             copy alive ({alive_mb} MB, no card memory needed); {never_n} that never had one ({never_mb} MB of title memory: {never_whole} \
             all mapped {never_whole_mb} MB, {never_part} in part {never_part_mb} MB mapped, {never_none} not mapped); {gone_n} whose host \
             copy was let go ({gone_mb} MB: {gone_whole} all mapped {gone_whole_mb} MB, {gone_part} in part {gone_part_mb} MB mapped, \
             {gone_none} not mapped); since the line before: {let_go} host copies let go {let_go_mb} MB, {again} made again {again_mb} MB, \
             {made} made in all; noting took {noted_us} us on the frame's thread, the walk {walk_ms} ms on its own; of the host \
             copies {by_level_n} are made level by level and hold {by_level_mb} MB of tiles (in the MB alive, not in the levels not mapped)"
        );
        WALKING.store(false, Relaxed);
    };
    if std::thread::Builder::new().name("card accounting".into()).spawn(walk).is_err() {
        WALKING.store(false, Relaxed);
    }
}

/// Lets go of the host copies of textures the title fills that nothing
/// names any more: placed textures were never released (one host texture
/// per address and description ever viewed: 18,639 of them, 2.5 GB, after
/// nine minutes of run 24), nor those of texture objects before the title
/// released them. A host copy goes when
/// - the title fills the texture ([`fills`]) and the host never copied
///   into it: its contents are in title memory;
/// - only the resource holds it: no list not yet reset names it (a list
///   holds the copies of the textures it uses, `HostList::transition`);
/// - only the host copy holds the host texture: no descriptor slot views
///   it (a slot keeps what it views, `HostHeap::kept`), so no shader can
///   read it through a slot made earlier, by a table or by an index;
/// - nothing asked for it for `IDLE_MS` and `IDLE_FRAMES` frames.
///
/// The next use makes the host copy anew and uploads the title's memory
/// again (its staging state goes with it). The title resource stays: its
/// address is what views and lists name.
/// shortcut: [`host_resource`] hands out the host texture without holding
/// it; a thread that asked for it and has not yet recorded its use (which
/// makes the list or the slot hold it) is protected by that idle time alone.
/// Every caller uses it at once, within the title's call.
/// Called before a submission starts, by the thread that submits.
/// `VICTORY_TEXTURE_SWEEP=0` lets nothing go.
#[cfg(windows)]
/// For the card census: host copies of textures the title fills, bytes in
/// all, and bytes not used in 10 and 60 s.
pub(crate) fn idle_census() -> [u64; 3] {
    use std::sync::atomic::Ordering::Relaxed;
    let mut out = [0u64; 3];
    for &at in textures().iter() {
        // SAFETY: as in `let_go_idle`.
        let r = unsafe { &*(at as *const Resource) };
        let used = r.host.used.load(Relaxed);
        let Ok(made) = r.host.made.try_lock() else { continue };
        let Some((host, _)) = made.as_ref() else { continue };
        if !host.filled {
            continue;
        }
        out[0] += host.bytes;
        if used == 0 || crate::host::long_ago(used, 10_000, 300) {
            out[1] += host.bytes;
        }
        if used == 0 || crate::host::long_ago(used, 60_000, 1800) {
            out[2] += host.bytes;
        }
    }
    out
}

/// How long a placed texture whose title memory is gone is kept unused.
const STALE_MS: u64 = 5_000;
/// 单次 `let_go_idle` 持 `LIVE_TEXTURES` 锁期间最多执行的失活页查询次数（收敛 `VirtualQuery`/`K32QueryWorkingSetEx` 尖峰）。
const STALE_CHECKS: usize = 128;
/// 单次高压 `let_go_idle` 阶段一（候选扫描）的独立软时间预算（微秒），避免扫描阶段吞光阶段二驱逐预算。
#[cfg(windows)]
const SWEEP_SCAN_BUDGET_US: u64 = 1_500;
/// 单次 `let_go_idle` 阶段二（真正执行驱逐 / 非压力清扫）的独立软时间预算（微秒），避免低优扫描线程长时间持锁。
#[cfg(windows)]
const SWEEP_LOCK_BUDGET_US: u64 = 2_000;

/// 判断单阶段扫描或驱逐是否已用尽软时间预算（紧急显存压力下绝不因软预算提前截断）。
#[cfg(windows)]
#[inline]
fn sweep_phase_budget_exceeded(elapsed_us: u64, budget_us: u64, emergency: bool) -> bool {
    !emergency && elapsed_us >= budget_us
}

/// 从 `cursor` 起按地址升序环形遍历 `set`（到达尾部自动回绕到头部），最多返回 `limit.min(set.len())` 个互不重复的地址。
#[cfg(windows)]
fn sweep_window(
    set: &std::collections::BTreeSet<usize>,
    cursor: usize,
    limit: usize,
) -> impl Iterator<Item = usize> + '_ {
    let take = limit.min(set.len());
    set.range(cursor..).chain(set.iter()).take(take).copied()
}

/// 计算环形窗口扫查结束后的下一轮起始游标：
/// - 集合为空或已扫满整表（`scanned >= full_len`）时归零；
/// - 因预算或配额在元素 `broke_at` 处理前提前中断时，下次从 `broke_at` 续扫；
/// - 否则推进到 `last_at.wrapping_add(1)`（`usize::MAX` 自动回绕至 `0`）。
#[cfg(windows)]
fn next_sweep_cursor(
    full_len: usize,
    scanned: usize,
    last_at: Option<usize>,
    broke_at: Option<usize>,
) -> usize {
    if full_len == 0 {
        return 0;
    }
    if let Some(at) = broke_at {
        return at;
    }
    if scanned >= full_len {
        return 0;
    }
    match last_at {
        Some(at) => at.wrapping_add(1),
        None => 0,
    }
}
/// Since the start: placed textures let go because their title memory went,
/// and their bytes.
pub(crate) static STALE_GONE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Cooldown (ms) after a full-table pressured sweep yields less than
/// [`MIN_PRESSURE_SWEEP_PROGRESS_BYTES`], preventing repeated scans of 100k+
/// resident bound-slot textures on the submit thread.
#[cfg(windows)]
const EMPTY_PRESSURE_SWEEP_COOLDOWN_MS: u64 = 2_000;
/// Legacy full-table window constant retained for pressure-sweep streak unit tests.
#[cfg(all(windows, test))]
const PRESSURE_SWEEP_WINDOW: usize = 16_384;
/// 面向 100% 全活 `LIVE_TEXTURES` 的单轮高压候选扫查窗口（密度较旧 `TEXTURES` 高 ~10×，
/// 4,096 项活副本即覆盖相当于旧表 ~4 万项，同时控制候选排序与持锁时间在 1.5 ms 内）。
#[cfg(windows)]
const LIVE_PRESSURE_SWEEP_WINDOW: usize = 4_096;
/// Maximum number of per-texture `made` mutex checks per pressured
/// [`let_go_idle`] call, preventing lock storms over bound-slot textures.
#[cfg(windows)]
const PRESSURE_MAX_LOCK_CHECKS: usize = 2_048;
/// Minimum bytes freed in a pressured [`let_go_idle`] call to count as
/// meaningful progress and reset the full-table cooldown streak.
#[cfg(windows)]
const MIN_PRESSURE_SWEEP_PROGRESS_BYTES: u64 = 4 << 20;

/// Returns `true` when the last full-table low-yield pressure sweep is still
/// inside its cooldown window and pressure has not escalated to a shorter
/// `idle_ms` tier (e.g. soft 5,000 ms -> hard 3,000 ms).
#[cfg(windows)]
fn skip_empty_pressure_sweep(
    now: u64,
    last_empty_at: u64,
    last_idle_ms: u64,
    idle_ms: u64,
    most: u64,
) -> bool {
    if most == u64::MAX || last_empty_at == 0 || idle_ms < last_idle_ms {
        return false;
    }
    now < last_empty_at.saturating_add(EMPTY_PRESSURE_SWEEP_COOLDOWN_MS)
}

/// 推进低产出高压清扫累计计数（带 `evict_cut` 标记）：
/// - 释放字节达到 `most` 或至少 [`MIN_PRESSURE_SWEEP_PROGRESS_BYTES`] 时立即清零；
/// - 若阶段二因软时间预算或锁检查上限提前截断（仍有未评估候选），不计入空扫冷却，避免误触发 2 秒停摆；
/// - 仅在完整扫过 `full_len` 且确实无足够可淘汰纹理时进入冷却。
#[cfg(windows)]
fn advance_pressure_sweep_streak_with_cut(
    full_len: usize,
    scanned: usize,
    freed_bytes: u64,
    most: u64,
    prev_streak: usize,
    evict_cut: bool,
) -> (usize, bool) {
    if most == u64::MAX || freed_bytes >= most || freed_bytes >= MIN_PRESSURE_SWEEP_PROGRESS_BYTES {
        return (0, false);
    }
    if evict_cut {
        return (prev_streak, false);
    }
    if full_len == 0 {
        return (0, true);
    }
    let next = prev_streak.saturating_add(scanned.max(1));
    if next >= full_len {
        (0, true)
    } else {
        (next, false)
    }
}

/// Advances the rolling low-yield pressure-sweep streak:
/// - Resets immediately if `most` is reached or at least
///   [`MIN_PRESSURE_SWEEP_PROGRESS_BYTES`] was freed.
/// - Enters cooldown once the cumulative scanned entries cover `full_len`.
#[cfg(all(windows, test))]
fn advance_pressure_sweep_streak(
    full_len: usize,
    scanned: usize,
    freed_bytes: u64,
    most: u64,
    prev_streak: usize,
) -> (usize, bool) {
    advance_pressure_sweep_streak_with_cut(full_len, scanned, freed_bytes, most, prev_streak, false)
}

/// Strict eviction eligibility guardrail: never evict render targets,
/// depth/stencil, UAVs, host-written textures, recently used textures, or
/// textures with any live Arc or COM reference outside `r.host.made`.
#[cfg(windows)]
fn can_evict_host_copy(
    desc: &ResourceDesc,
    host_filled: bool,
    host_wrote: bool,
    idle_long_enough: bool,
    arc_strong: usize,
    com_refs: u32,
) -> bool {
    fills(desc)
        && host_filled
        && !host_wrote
        && idle_long_enough
        && arc_strong == 1
        && com_refs == 1
}

/// 外部钉住纹理（仅因 `Arc::strong_count > 1 || com_refs > 1` 不可驱逐）的跳过冷却窗口（ms）。
/// 避免每拍重复对外部仍钉住的纹理执行 `try_lock(made)` 与 COM `AddRef`/`Release` 探测，
/// 同时保证外部解钉后冷却届满即可重新纳入驱逐。
#[cfg(windows)]
const PINNED_SWEEP_COOLDOWN_MS: u64 = 30_000;

/// 判断纹理是否已过外部钉住跳过冷却期（返回 `true` 表示本拍允许参与巡检）。
/// 紧急压力（`emergency == true`）下始终绕过冷却。
#[cfg(windows)]
#[inline]
fn pinned_sweep_cooled_down(now_ms: u64, skip_until_ms: u64, emergency: bool) -> bool {
    emergency || skip_until_ms == 0 || now_ms >= skip_until_ms
}

/// 大小双池已钉死块（含外部长期持有 bindless/COM 引用的纹理）的无锁冷却表槽位数。
#[cfg(windows)]
const PINNED_BLOCK_COOLDOWN_SLOTS: usize = 512;
/// 64 MiB 大纹理池各块命中外部钉住纹理后的降权冷却截止时间（ms，0 表示无冷却）。
#[cfg(windows)]
static PINNED_LARGE_BLOCK_UNTIL_MS: [std::sync::atomic::AtomicU64; PINNED_BLOCK_COOLDOWN_SLOTS] =
    [const { std::sync::atomic::AtomicU64::new(0) }; PINNED_BLOCK_COOLDOWN_SLOTS];
/// 16 MiB 小纹理池各块命中外部钉住纹理后的降权冷却截止时间（ms，0 表示无冷却）。
#[cfg(windows)]
static PINNED_SMALL_BLOCK_UNTIL_MS: [std::sync::atomic::AtomicU64; PINNED_BLOCK_COOLDOWN_SLOTS] =
    [const { std::sync::atomic::AtomicU64::new(0) }; PINNED_BLOCK_COOLDOWN_SLOTS];

/// 记录指定纹理池块在阶段二命中了不可驱逐的外部钉住纹理：
/// 冷却窗内（`PINNED_SWEEP_COOLDOWN_MS = 30 s`）将该块从尾块优先层降权，避免 `let_go_idle`
/// 反复空转高空闲但不可排空的钉死块而挤占其他可整块排空块的锁预算。
#[cfg(windows)]
#[inline]
fn note_pinned_pool_block(encoded_block: u32, now_ms: u64) {
    let Some((is_small, idx)) = crate::pool::decode_pool_block(encoded_block) else {
        return;
    };
    if idx >= PINNED_BLOCK_COOLDOWN_SLOTS {
        return;
    }
    let table = if is_small {
        &PINNED_SMALL_BLOCK_UNTIL_MS
    } else {
        &PINNED_LARGE_BLOCK_UNTIL_MS
    };
    table[idx].store(
        now_ms.saturating_add(PINNED_SWEEP_COOLDOWN_MS),
        std::sync::atomic::Ordering::Relaxed,
    );
}

/// 查询指定纹理池块当前是否处于钉死降权冷却期内（紧急压力下始终绕过降权）。
#[cfg(windows)]
#[inline]
fn is_pool_block_pinned_cooldown(encoded_block: u32, now_ms: u64, emergency: bool) -> bool {
    if emergency {
        return false;
    }
    let Some((is_small, idx)) = crate::pool::decode_pool_block(encoded_block) else {
        return false;
    };
    if idx >= PINNED_BLOCK_COOLDOWN_SLOTS {
        return false;
    }
    let table = if is_small {
        &PINNED_SMALL_BLOCK_UNTIL_MS
    } else {
        &PINNED_LARGE_BLOCK_UNTIL_MS
    };
    let until = table[idx].load(std::sync::atomic::Ordering::Relaxed);
    until != 0 && now_ms < until
}

/// 对处于钉死冷却期内的尾块（Tier 0/1）执行降权：将其下放至 `(2, u64::MAX, used)`，
/// 严格排在所有可排空尾块（Tier 0/1）与未降权 Tier 2 块之后、非饥饿满载 Tier 3 块之前。
#[cfg(windows)]
#[inline]
fn demote_pinned_block_sort_key(key: (u8, u64, u32), block_pinned: bool) -> (u8, u64, u32) {
    if block_pinned && key.0 < 2 {
        (2, u64::MAX, key.2)
    } else {
        key
    }
}

/// 计算大小双池驱逐阶段一的排序键 `(尾块优先级, 反转空闲指标, 最久未用时间戳)`：
/// - `StarvedPool::None`：与既有聚块规则一致（`LARGE >= 32 MiB` 尾块 > `LARGE >= 16 MiB` / `SMALL >= 8 MiB` > 高密/非池化 LRU）；
/// - `StarvedPool::Large`：高压大池枯竭时除大池尾块外，亦将高密/满载 `LARGE` 块（Tier 2）排在高密 `SMALL` 与非池化（Tier 3）之前，
///   同时保持富余侧 `SMALL >= 8 MiB` 尾块在 Tier 1 以加速排空归还 WDDM；
/// - `StarvedPool::Small`：高压小池枯竭时优先排空 `SMALL` 尾块（Tier 0/1）及满载 `SMALL` 块（Tier 2），
///   同时保持富余侧 `LARGE >= 32 MiB` 尾块在 Tier 1。
#[cfg(windows)]
#[inline]
fn eviction_sort_key_for_pool_directed(
    encoded_block: u32,
    block_free: &crate::pool::BlockFreeSnapshot,
    used_low32: u32,
    starved: StarvedPool,
) -> (u8, u64, u32) {
    const LARGE_HALF_EMPTY: u64 = 32 << 20;
    const LARGE_QUARTER_EMPTY: u64 = 16 << 20;
    const SMALL_HALF_EMPTY: u64 = crate::pool::BLOCK_SMALL / 2;
    const SMALL_QUARTER_EMPTY: u64 = crate::pool::BLOCK_SMALL / 4;

    let Some((is_small, _)) = crate::pool::decode_pool_block(encoded_block) else {
        let tail_tier = if starved == StarvedPool::None { 2 } else { 3 };
        return (tail_tier, 0, used_low32);
    };
    let free_bytes = block_free.free_for(encoded_block).map_or(0, |(_, f)| f);
    match starved {
        StarvedPool::None => {
            if !is_small {
                if free_bytes >= LARGE_HALF_EMPTY {
                    (0, u64::MAX - (free_bytes >> 20), used_low32)
                } else if free_bytes >= LARGE_QUARTER_EMPTY {
                    let pct = free_bytes.saturating_mul(100) / (64 << 20);
                    (1, u64::MAX - pct, used_low32)
                } else {
                    (2, 0, used_low32)
                }
            } else if free_bytes >= SMALL_HALF_EMPTY {
                let pct = free_bytes.saturating_mul(100) / crate::pool::BLOCK_SMALL;
                (1, u64::MAX - pct, used_low32)
            } else {
                (2, 0, used_low32)
            }
        }
        StarvedPool::Large => {
            if !is_small {
                if free_bytes >= LARGE_HALF_EMPTY {
                    (0, u64::MAX - (free_bytes >> 20), used_low32)
                } else if free_bytes >= LARGE_QUARTER_EMPTY {
                    let pct = free_bytes.saturating_mul(100) / (64 << 20);
                    (1, u64::MAX - pct, used_low32)
                } else {
                    (2, u64::MAX - (free_bytes >> 20), used_low32)
                }
            } else if free_bytes >= SMALL_HALF_EMPTY {
                let pct = free_bytes.saturating_mul(100) / crate::pool::BLOCK_SMALL;
                (1, u64::MAX - pct, used_low32)
            } else {
                (3, 0, used_low32)
            }
        }
        StarvedPool::Small => {
            if is_small {
                if free_bytes >= SMALL_HALF_EMPTY {
                    let pct = free_bytes.saturating_mul(100) / crate::pool::BLOCK_SMALL;
                    (0, u64::MAX - pct, used_low32)
                } else if free_bytes >= SMALL_QUARTER_EMPTY {
                    let pct = free_bytes.saturating_mul(100) / crate::pool::BLOCK_SMALL;
                    (1, u64::MAX - pct, used_low32)
                } else {
                    (2, u64::MAX - (free_bytes >> 16), used_low32)
                }
            } else if free_bytes >= LARGE_HALF_EMPTY {
                let pct = free_bytes.saturating_mul(100) / (64 << 20);
                (1, u64::MAX - pct, used_low32)
            } else {
                (3, 0, used_low32)
            }
        }
    }
}

#[cfg(all(windows, test))]
#[inline]
fn eviction_sort_key_for_pool(
    encoded_block: u32,
    block_free: &crate::pool::BlockFreeSnapshot,
    used_low32: u32,
) -> (u8, u64, u32) {
    eviction_sort_key_for_pool_directed(encoded_block, block_free, used_low32, StarvedPool::None)
}

#[cfg(all(windows, test))]
#[inline]
fn eviction_sort_key(block_free_bytes: u64, used_low32: u32) -> (u8, u64, u32) {
    let snap = crate::pool::BlockFreeSnapshot {
        large: vec![block_free_bytes],
        small: Vec::new(),
    };
    let blk = if block_free_bytes > 0 {
        crate::pool::encode_pool_block(0, false)
    } else {
        u32::MAX
    };
    eviction_sort_key_for_pool(blk, &snap, used_low32)
}

pub(crate) fn let_go_idle() {
    use std::sync::atomic::Ordering::Relaxed;
    const IDLE_FRAMES: u64 = 4;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_SWEEP").is_none_or(|v| v != "0")) {
        return;
    }
    // Copies replaced by ones with more levels, as any let go.
    {
        let mut replaced = REPLACED.lock().unwrap_or_else(|e| e.into_inner());
        let (gone, keep): (Vec<_>, Vec<_>) =
            replaced.drain(..).partition(|(at, _)| crate::host::long_ago(*at, 1000, IDLE_FRAMES));
        *replaced = keep;
        drop(replaced);
        for (_, made) in gone {
            crate::host::retire(made);
        }
    }
    let began = std::time::Instant::now();
    let memory = crate::host::host().and_then(|h| h.video_memory());
    static KEEP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let keep = *KEEP
        .get_or_init(|| !matches!(std::env::var("VICTORY_TEXTURE_KEEP").as_deref(), Ok("0") | Ok("1")));
    let emergency = crate::host::emergency_pressure();
    let (idle_ms, most) = if emergency {
        (250, 1 << 30)
    } else {
        match memory {
            Some([budget, raw_used, ..]) if keep => {
                let used = effective_vram_usage(memory);
                crate::residency::vram_keep_with_raw_sample(budget, used, Some(raw_used))
            }
            _ => (crate::host::vram_idle_ms(memory), u64::MAX),
        }
    };
    static EMPTY_AT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    static EMPTY_IDLE_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);
    static EMPTY_STREAK: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    static PRESSURE_FROM: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let now = crate::host::now_ms();
    let prev_idle_ms = EMPTY_IDLE_MS.load(Relaxed);
    if skip_empty_pressure_sweep(now, EMPTY_AT.load(Relaxed), prev_idle_ms, idle_ms, most) {
        let elapsed_us = began.elapsed().as_micros() as u64;
        SWEPT_US[0].fetch_add(1, Relaxed);
        SWEPT_US[1].fetch_add(elapsed_us, Relaxed);
        SWEPT_US[2].fetch_max(elapsed_us, Relaxed);
        return;
    }
    if idle_ms < prev_idle_ms {
        EMPTY_STREAK.store(0, Relaxed);
    }

    // For the trail (`crate::host::trail`): how many went, their bytes,
    // and the first one.
    let (mut went, mut bytes, mut first) = (0u64, 0u64, None);
    // 在获取 `LIVE_TEXTURES` 之前非阻塞采样大小双纹理池各块空闲字节（高压与非压力态均按块聚拢排空），严禁形成锁序环。
    let block_free = crate::pool::try_block_free_bytes();
    let starved = if allow_new_texture_heap_lately() {
        StarvedPool::None
    } else {
        current_starved_pool()
    };
    // 仅遍历活副本索引 `LIVE_TEXTURES`（避开 90%+ `made.is_none()` 死壳与诊断 `TEXTURES` 长锁）；
    // 紧急或高压态阻塞获取（`LIVE_TEXTURES` 仅由 ~100 ns 的插入/移除持有，绝不被 `census` 占用），
    // 防止高压清扫被并发创建短暂碰撞而白白跳过一整拍；常规非压力态仍用 `try_lock`。
    let mut live = if emergency || most != u64::MAX {
        live_textures()
    } else {
        match LIVE_TEXTURES.try_lock() {
            Ok(guard) => guard,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => {
                let elapsed_us = began.elapsed().as_micros() as u64;
                SWEPT_US[0].fetch_add(1, Relaxed);
                SWEPT_US[1].fetch_add(elapsed_us, Relaxed);
                SWEPT_US[2].fetch_max(elapsed_us, Relaxed);
                return;
            }
        }
    };
    let full_len = live.len();
    let mut pressure_scanned = 0usize;
    // 收集本轮驱逐或发现已变 `None` 的惰性残留，待迭代结束后在释放 `LIVE_TEXTURES` 前统一移除。
    let mut to_remove: Vec<usize> = Vec::new();
    // Without one, while textures are kept for minutes, a part of them at
    // each look, the next one at the next (`VICTORY_TEXTURE_SWEEP=whole`: all each time).
    const PART: usize = 8192;
    static FROM: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    static WHOLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let whole = *WHOLE.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_SWEEP").is_some_and(|v| v == "whole"));
    let unpressured = most == u64::MAX;
    let mut stale_checks = 0usize;
    // 阶段一：在独立 `SWEEP_SCAN_BUDGET_US`（1.5 ms）预算内扫查有界活副本窗口，
    // 收集已满足淘汰条件的候选并按双池稀疏尾块优先（64 MiB 大尾块 > 16 MiB 小尾块 > 高密 LRU）排序；
    // 高压与非压力态共用同一聚块排序，使离开区域后的稀疏 64 MiB 大块可真正整块排空归还 WDDM。
    let mut candidates: Vec<((u8, u64, u32), usize, bool)> = Vec::new();
    if full_len > 0 {
        let scan_began = std::time::Instant::now();
        let (start_from, scan_limit) = if !unpressured {
            (PRESSURE_FROM.load(Relaxed), LIVE_PRESSURE_SWEEP_WINDOW)
        } else {
            let part = if whole || idle_ms < 60_000 { full_len } else { PART };
            (FROM.load(Relaxed), part)
        };
        let mut scanned = 0usize;
        let mut last_at = None;
        let mut broke_at = None;
        for at in sweep_window(&live, start_from, scan_limit) {
            if scanned > 0
                && (scanned & 63) == 0
                && sweep_phase_budget_exceeded(
                    scan_began.elapsed().as_micros() as u64,
                    SWEEP_SCAN_BUDGET_US,
                    emergency,
                )
            {
                broke_at = Some(at);
                break;
            }
            scanned += 1;
            last_at = Some(at);
            // SAFETY: 资源在 `Drop for Resource` 释放内存前必先获取 `LIVE_TEXTURES` 锁移除自身。
            let r = unsafe { &*(at as *const Resource) };
            if !r.host.has_host.load(std::sync::atomic::Ordering::Acquire) {
                to_remove.push(at);
                continue;
            }
            let used = r.host.used.load(Relaxed);
            if used == 0 || !fills(&r.desc) || crate::texture::host_wrote(at) {
                continue;
            }
            if !pinned_sweep_cooled_down(now, r.host.pin_skip_until_ms.load(Relaxed), emergency) {
                continue;
            }
            let long_idle = crate::host::long_ago(used, idle_ms, IDLE_FRAMES);
            let stale = !long_idle
                && idle_ms > STALE_MS
                && stale_checks < STALE_CHECKS
                && r.host.placed.load(Relaxed)
                && crate::host::long_ago(used, STALE_MS, IDLE_FRAMES)
                && {
                    stale_checks += 1;
                    !crate::texture::committed(r.data().cast_const(), 1)
                };
            if long_idle || stale {
                let blk = r.host.pool_block.load(Relaxed);
                let base_key = eviction_sort_key_for_pool_directed(
                    blk,
                    &block_free,
                    (used & 0xffff_ffff) as u32,
                    starved,
                );
                let key = demote_pinned_block_sort_key(
                    base_key,
                    is_pool_block_pinned_cooldown(blk, now, emergency),
                );
                candidates.push((key, at, stale));
            }
        }
        let next_from = next_sweep_cursor(full_len, scanned, last_at, broke_at);
        if !unpressured {
            pressure_scanned = scanned;
            PRESSURE_FROM.store(next_from, Relaxed);
        } else {
            FROM.store(next_from, Relaxed);
        }
        candidates.sort_unstable_by_key(|&(key, _, _)| key);
    } else if !unpressured {
        PRESSURE_FROM.store(0, Relaxed);
    } else {
        FROM.store(0, Relaxed);
    }
    let mut lock_checks = 0usize;
    // 阶段二独立计时：确保即使阶段一扫描与排序耗尽其预算，真正执行驱逐的循环仍完整享有 `SWEEP_LOCK_BUDGET_US`。
    let evict_began = std::time::Instant::now();
    let mut evict_cut = false;
    // 先收集待淘汰宿主纹理，待释放全局 `LIVE_TEXTURES` 锁后再统一 `retire`，避免持锁同步 Drop 争抢 D3D12/池锁。
    let mut to_retire: Vec<std::sync::Arc<HostTexture>> = Vec::new();
    for (looked, &(_, at, stale)) in candidates.iter().enumerate() {
        if bytes >= most {
            break;
        }
        if !unpressured && lock_checks >= PRESSURE_MAX_LOCK_CHECKS {
            evict_cut = true;
            break;
        }
        if looked > 0
            && (looked & 15) == 0
            && sweep_phase_budget_exceeded(
                evict_began.elapsed().as_micros() as u64,
                SWEEP_LOCK_BUDGET_US,
                emergency,
            )
        {
            if !unpressured {
                evict_cut = true;
            }
            break;
        }
        // SAFETY: 资源在释放内存前必先在 `Drop for Resource` 中获取 `LIVE_TEXTURES` 锁移除自身，
        // 本循环全程持有 `LIVE_TEXTURES` 锁，因此表内地址指向的 `Resource` 必存活。
        let r = unsafe { &*(at as *const Resource) };
        if !r.host.has_host.load(std::sync::atomic::Ordering::Acquire) {
            to_remove.push(at);
            continue;
        }
        let idle_here = if stale { STALE_MS } else { idle_ms };
        let used = r.host.used.load(Relaxed);
        if used == 0
            || !fills(&r.desc)
            || crate::texture::host_wrote(at)
            || !crate::host::long_ago(used, idle_here, IDLE_FRAMES)
        {
            continue;
        }
        lock_checks += 1;
        let gone = {
            // 非阻塞 `try_lock`：若其他线程正持有 `r.host.made` 创建/访问该纹理，则必然处于活跃态不可淘汰，
            // 直接跳过避免在全局 `LIVE_TEXTURES` 锁内阻塞引发长尾尖峰。
            let Ok(mut made) = r.host.made.try_lock() else {
                continue;
            };
            if made.is_none() {
                // 清理惰性残留：清空过期 `used` 时间戳并登记从 `LIVE_TEXTURES` 顺手移除。
                r.host.used.store(0, Relaxed);
                r.host.pin_skip_until_ms.store(0, Relaxed);
                r.host.has_host.store(false, std::sync::atomic::Ordering::Release);
                to_remove.push(at);
                None
            } else {
                let (idle, pinned) = made.as_ref().map_or((false, false), |(host, _)| {
                    let long_enough = crate::host::long_ago(r.host.used.load(Relaxed), idle_here, IDLE_FRAMES);
                    let host_wrote = crate::texture::host_wrote(at);
                    let arc_strong = std::sync::Arc::strong_count(host);
                    let com_refs = if arc_strong == 1 {
                        crate::host::references(&host.texture)
                    } else {
                        // `arc_strong > 1` 已确定存在外部引用，免去一次多余的 COM AddRef/Release。
                        2
                    };
                    let can_evict =
                        can_evict_host_copy(&r.desc, host.filled, host_wrote, long_enough, arc_strong, com_refs);
                    let is_pinned = !can_evict
                        && fills(&r.desc)
                        && host.filled
                        && !host_wrote
                        && long_enough
                        && (arc_strong > 1 || com_refs > 1);
                    (can_evict, is_pinned)
                });
                if idle {
                    // Under the lock: the next use must not find the staging
                    // state of the texture let go (it says "uploaded").
                    crate::texture::unstage(at as This);
                    r.host.wanted.store(u32::MAX, Relaxed);
                    r.host.used.store(0, Relaxed);
                    r.host.pool_block.store(u32::MAX, Relaxed);
                    r.host.pin_skip_until_ms.store(0, Relaxed);
                    r.host.has_host.store(false, std::sync::atomic::Ordering::Release);
                    bump_tex_desc_epoch(at);
                    to_remove.push(at);
                    let taken = made.take();
                    #[cfg(feature = "diagnostics")]
                    if taken.is_some() {
                        census_note_unhosted(r);
                    }
                    taken
                } else {
                    if pinned && !emergency {
                        r.host
                            .pin_skip_until_ms
                            .store(now.saturating_add(PINNED_SWEEP_COOLDOWN_MS), Relaxed);
                        note_pinned_pool_block(r.host.pool_block.load(Relaxed), now);
                    } else {
                        r.host.pin_skip_until_ms.store(0, Relaxed);
                    }
                    None
                }
            }
        };
        if let Some((host, _)) = gone {
            if stale {
                STALE_GONE[0].fetch_add(1, Relaxed);
                STALE_GONE[1].fetch_add(host.bytes, Relaxed);
            }
            r.host.gone.store(true, Relaxed);
            KINDS[2].fetch_add(1, Relaxed);
            KINDS[3].fetch_add(host.bytes, Relaxed);
            went += 1;
            bytes += host.bytes;
            if first.is_none() {
                first = Some(at);
            }
            to_retire.push(host);
        }
    }
    for at in to_remove {
        // SAFETY: `at` 仍位于 `live` 内且本线程全程持有 `LIVE_TEXTURES` 锁，`Drop for Resource` 尚未释放它。
        let r = unsafe { &*(at as *const Resource) };
        if !r.host.has_host.load(std::sync::atomic::Ordering::Acquire) {
            live.remove(&at);
        }
    }
    drop(live);
    // 整批推入一次 `retire`，避免数百张纹理逐个加锁与装箱放大扫表尾延迟。
    if !to_retire.is_empty() {
        crate::host::retire(to_retire);
    }
    // 高压失衡态下在锁外尝试将富余侧已排空成熟的整块堆即时归还 WDDM（严格受 `!allow_new_texture_heap_lately()` 门控）。
    if starved != StarvedPool::None && !allow_new_texture_heap_lately() {
        let _ = crate::pool::try_release_empty_blocks_from(starved == StarvedPool::Large);
    }
    if most != u64::MAX {
        let (next_streak, enter_cooldown) = advance_pressure_sweep_streak_with_cut(
            full_len,
            pressure_scanned,
            bytes,
            most,
            EMPTY_STREAK.load(Relaxed),
            evict_cut,
        );
        EMPTY_STREAK.store(next_streak, Relaxed);
        EMPTY_IDLE_MS.store(idle_ms, Relaxed);
        if enter_cooldown {
            EMPTY_AT.store(now.max(1), Relaxed);
        } else {
            EMPTY_AT.store(0, Relaxed);
        }
    } else {
        EMPTY_STREAK.store(0, Relaxed);
        EMPTY_AT.store(0, Relaxed);
        EMPTY_IDLE_MS.store(u64::MAX, Relaxed);
    }
    let elapsed_us = began.elapsed().as_micros() as u64;
    SWEPT_US[0].fetch_add(1, Relaxed);
    SWEPT_US[1].fetch_add(elapsed_us, Relaxed);
    SWEPT_US[2].fetch_max(elapsed_us, Relaxed);
    // 显存恢复充裕且无驱逐压力时，限速自动恢复此前因 `VICTORY_PRESSURE_LEVELS` 降级的低 mip 纹理。
    if !emergency && most == u64::MAX {
        let _ = recover_reduced_step(32);
    }
    if went > 0 {
        crate::host::trail(|| {
            format!(
                "sweep: {went} host copies of textures the title fills let go ({} KiB), each held by its title texture alone (no list, no slot); the first: title texture {:#x}",
                bytes >> 10,
                first.unwrap_or(0)
            )
        });
    }
}

/// Since the start: looks of [`let_go_idle`], their microseconds, and the
/// longest one's.
#[cfg(windows)]
pub(crate) static SWEPT_US: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// For the memory line: the host copies the sweep never lets go
/// ([`let_go_idle`] takes only copies of textures the title fills that the
/// host never copied into), by what would say they are dead weight. A
/// count and the bytes (twins included) of: the copies the host renders to
/// or writes; of them, those whose title memory is not mapped now (its
/// first page); those nothing has used for 30 seconds and 60 frames and
/// that no list and no slot holds; those that are both; the copies of
/// 零锁普查镜像计数（仅在纹理创建/托管/驱逐/释放/放置登记时原子增量维护，5s 统计读取 100% O(1) 零锁）：
/// `[0..2]` 目标计数/字节、`[2..4]` 未托管计数/字节、`[4..6]` 填充计数/字节、
/// `[6]` 已放置且有宿主副本计数、`[7]` 孪生字节、`[8..10]` 已放置目标计数/字节。
#[cfg(all(windows, feature = "diagnostics"))]
static CENSUS_MIRROR: [std::sync::atomic::AtomicU64; 10] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 10];

/// `PLACED_TEXTURES` 累计已登记放置纹理总数（零锁读取，替代遍历 64 个 RwLock 分片）。
#[cfg(all(windows, feature = "diagnostics"))]
static PLACED_COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// 是否启用带 `VirtualQuery` 的深扫描普查（`VICTORY_DEEP_CENSUS=1` 开启，默认关闭以彻底消除 5s 周期卡顿）。
#[cfg(all(windows, feature = "diagnostics"))]
fn deep_census_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_DEEP_CENSUS").is_some_and(|v| v == "1"))
}

#[cfg(all(windows, feature = "diagnostics"))]
#[inline]
fn census_sub(slot: &std::sync::atomic::AtomicU64, n: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    if n == 0 {
        return;
    }
    let _ = slot.fetch_update(Relaxed, Relaxed, |v| Some(v.saturating_sub(n)));
}

#[cfg(all(windows, feature = "diagnostics"))]
fn census_note_created(r: &Resource) {
    use std::sync::atomic::Ordering::Relaxed;
    CENSUS_MIRROR[2].fetch_add(1, Relaxed);
    CENSUS_MIRROR[3].fetch_add(r.host.unhosted_bytes, Relaxed);
}

#[cfg(all(windows, feature = "diagnostics"))]
fn census_note_hosted(r: &Resource, filled: bool, host_bytes: u64, twin_bytes: u64) {
    use std::sync::atomic::Ordering::{Acquire, Relaxed};
    let total = host_bytes.saturating_add(twin_bytes);
    // 与 `mark_placed_locked` 同在 `r.host.made` 锁内互斥执行，Acquire 读取确保绝不漏计并发 `placed` 标记。
    let placed = r.host.placed.load(Acquire);
    let state = (if filled { 2u8 } else { 1u8 }) | if placed { 4u8 } else { 0u8 };
    r.host.census_host_bytes.store(total, Relaxed);
    r.host.census_twin_bytes.store(twin_bytes, Relaxed);
    let prev = r.host.census_state.swap(state, Relaxed);
    if (prev & 3) == 0 {
        census_sub(&CENSUS_MIRROR[2], 1);
        census_sub(&CENSUS_MIRROR[3], r.host.unhosted_bytes);
    }
    if filled {
        CENSUS_MIRROR[4].fetch_add(1, Relaxed);
        CENSUS_MIRROR[5].fetch_add(total, Relaxed);
    } else {
        CENSUS_MIRROR[0].fetch_add(1, Relaxed);
        CENSUS_MIRROR[1].fetch_add(total, Relaxed);
    }
    CENSUS_MIRROR[7].fetch_add(twin_bytes, Relaxed);
    if placed {
        CENSUS_MIRROR[6].fetch_add(1, Relaxed);
        if !filled {
            CENSUS_MIRROR[8].fetch_add(1, Relaxed);
            CENSUS_MIRROR[9].fetch_add(total, Relaxed);
        }
    }
}

#[cfg(all(windows, feature = "diagnostics"))]
fn census_note_unhosted(r: &Resource) {
    use std::sync::atomic::Ordering::Relaxed;
    let st = r.host.census_state.swap(0, Relaxed);
    let total = r.host.census_host_bytes.swap(0, Relaxed);
    let twin = r.host.census_twin_bytes.swap(0, Relaxed);
    let kind = st & 3;
    if kind == 0 {
        return;
    }
    if kind == 1 {
        census_sub(&CENSUS_MIRROR[0], 1);
        census_sub(&CENSUS_MIRROR[1], total);
    } else if kind == 2 {
        census_sub(&CENSUS_MIRROR[4], 1);
        census_sub(&CENSUS_MIRROR[5], total);
    }
    census_sub(&CENSUS_MIRROR[7], twin);
    if (st & 4) != 0 {
        census_sub(&CENSUS_MIRROR[6], 1);
        if kind == 1 {
            census_sub(&CENSUS_MIRROR[8], 1);
            census_sub(&CENSUS_MIRROR[9], total);
        }
    }
    CENSUS_MIRROR[2].fetch_add(1, Relaxed);
    CENSUS_MIRROR[3].fetch_add(r.host.unhosted_bytes, Relaxed);
}

/// 在 `r.host.made` 锁内原子写入 `placed = true` 并同步更新零锁普查镜像，
/// 与 `hosted()` 中的 `census_note_hosted()` 严格互斥，杜绝并发托管与置位竞态导致的永久计数漂移。
#[cfg(windows)]
fn mark_placed_locked(r: &Resource) {
    use std::sync::atomic::Ordering::Release;
    let _made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    r.host.placed.store(true, Release);
    #[cfg(feature = "diagnostics")]
    {
        use std::sync::atomic::Ordering::Relaxed;
        let st = r.host.census_state.load(Relaxed);
        if (st & 3) != 0 && (st & 4) == 0 {
            r.host.census_state.store(st | 4, Relaxed);
            CENSUS_MIRROR[6].fetch_add(1, Relaxed);
            if (st & 3) == 1 {
                let total = r.host.census_host_bytes.load(Relaxed);
                CENSUS_MIRROR[8].fetch_add(1, Relaxed);
                CENSUS_MIRROR[9].fetch_add(total, Relaxed);
            }
        }
    }
}

#[cfg(all(windows, feature = "diagnostics"))]
fn census_note_dropped(r: &Resource) {
    use std::sync::atomic::Ordering::Relaxed;
    let st = r.host.census_state.swap(0, Relaxed);
    let total = r.host.census_host_bytes.swap(0, Relaxed);
    let twin = r.host.census_twin_bytes.swap(0, Relaxed);
    let kind = st & 3;
    if kind == 0 {
        census_sub(&CENSUS_MIRROR[2], 1);
        census_sub(&CENSUS_MIRROR[3], r.host.unhosted_bytes);
        return;
    }
    if kind == 1 {
        census_sub(&CENSUS_MIRROR[0], 1);
        census_sub(&CENSUS_MIRROR[1], total);
    } else if kind == 2 {
        census_sub(&CENSUS_MIRROR[4], 1);
        census_sub(&CENSUS_MIRROR[5], total);
    }
    census_sub(&CENSUS_MIRROR[7], twin);
    if (st & 4) != 0 {
        census_sub(&CENSUS_MIRROR[6], 1);
        if kind == 1 {
            census_sub(&CENSUS_MIRROR[8], 1);
            census_sub(&CENSUS_MIRROR[9], total);
        }
    }
}

/// textures the title fills that the host copied into; and, of the first,
/// the placed ones. 默认 100% O(1) 零锁读取原子镜像；仅 `VICTORY_DEEP_CENSUS=1` 时
/// 在 `TEXTURES.try_lock()` 内仅快照轻量元组并立即放锁，所有 `VirtualQuery` / `host_wrote` 查询均在锁外执行。
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn targets_census() -> [u64; 12] {
    use std::sync::atomic::Ordering::Relaxed;
    let mut c = [0u64; 12];
    c[0] = CENSUS_MIRROR[0].load(Relaxed);
    c[1] = CENSUS_MIRROR[1].load(Relaxed);
    c[10] = CENSUS_MIRROR[8].load(Relaxed);
    c[11] = CENSUS_MIRROR[9].load(Relaxed);
    if !deep_census_on() {
        return c;
    }
    // 锁内仅做 O(1) 原子统计并快照需 `VirtualQuery` 的纯地址元组（零 `r.host.made` 锁、零 `VirtualQuery`、零锁外解引用）。
    let targets: Vec<(usize, u64, bool, u64)> = {
        let Ok(all) = TEXTURES.try_lock() else {
            return c;
        };
        let mut items = Vec::with_capacity(all.len() / 4);
        for &at in all.iter() {
            // SAFETY: `TEXTURES` 持锁期间元素未释放，仅读取原子字段与只读指针。
            let r = unsafe { &*(at as *const Resource) };
            let st = r.host.census_state.load(Relaxed);
            let kind = st & 3;
            if kind == 0 {
                continue;
            }
            let bytes = r.host.census_host_bytes.load(Relaxed);
            if kind == 2 {
                if r.host.host_written.load(std::sync::atomic::Ordering::Acquire) {
                    c[8] += 1;
                    c[9] += bytes;
                }
            } else {
                items.push((
                    r.data() as usize,
                    bytes,
                    (st & 4) != 0 || r.host.placed.load(Relaxed),
                    r.host.used.load(Relaxed),
                ));
            }
        }
        items
    };
    for (data_addr, bytes, placed, used) in targets {
        // `VirtualQuery` 仅查询虚拟地址元数据，绝不解引用 `Resource`。
        let unmapped = placed && !crate::texture::committed(data_addr as *const u8, 1);
        let idle = crate::host::long_ago(used, 30_000, 60);
        if unmapped {
            c[2] += 1;
            c[3] += bytes;
        }
        if idle {
            c[4] += 1;
            c[5] += bytes;
        }
        if unmapped && idle {
            c[6] += 1;
            c[7] += bytes;
        }
    }
    c
}

/// 5 秒内存统计行普查数据：常规计数与字节 100% O(1) 零锁读取原子镜像；
/// 仅 `VICTORY_DEEP_CENSUS=1` 时在 `TEXTURES.try_lock()` 内仅采样 `(data_addr, host_only)` 后立即放锁，
/// `VirtualQuery` 严格在锁外执行（绝不锁 `r.host.made`）。
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn census() -> [u64; 10] {
    use std::sync::atomic::Ordering::Relaxed;
    const EVERY: u64 = 16;
    let mut count = [0u64; 10];
    for (slot, mirror) in count.iter_mut().take(8).zip(CENSUS_MIRROR.iter()) {
        *slot = mirror.load(Relaxed);
    }
    if !deep_census_on() {
        return count;
    }
    let sampled: Vec<(usize, u64)> = {
        let Ok(all) = TEXTURES.try_lock() else {
            return count;
        };
        let mut placed_filled = 0u64;
        let mut out = Vec::new();
        for &at in all.iter() {
            // SAFETY: `TEXTURES` 持锁期间元素存活，仅读取原子镜像与只读指针，绝不锁 `r.host.made`。
            let r = unsafe { &*(at as *const Resource) };
            let st = r.host.census_state.load(Relaxed);
            if (st & 3) == 2 && ((st & 4) != 0 || r.host.placed.load(Relaxed)) {
                placed_filled += 1;
                if placed_filled.is_multiple_of(EVERY) {
                    let host_only = r
                        .host
                        .census_host_bytes
                        .load(Relaxed)
                        .saturating_sub(r.host.census_twin_bytes.load(Relaxed));
                    out.push((r.data() as usize, host_only));
                }
            }
        }
        out
    };
    for (data_addr, host_only) in sampled {
        if !crate::texture::committed(data_addr as *const u8, 1) {
            count[8] += host_only * EVERY;
        }
    }
    count
}

/// Host textures alive (the title's and the twins) and the bytes the host
/// gives them, for the memory line.
#[cfg(windows)]
pub(crate) static HOST_TEXTURES: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The bytes the host allocates for `texture`.
#[cfg(windows)]
pub(crate) fn host_bytes(texture: &windows::Win32::Graphics::Direct3D12::ID3D12Resource) -> u64 {
    let Some(host) = crate::host::host() else {
        return 0;
    };
    // SAFETY: plain queries on a live resource and device.
    unsafe {
        let desc = texture.GetDesc();
        host.device.GetResourceAllocationInfo(0, &[desc]).SizeInBytes
    }
}

/// 计算新建宿主纹理的首传就绪初始状态：
/// - RTV/DSV/UAV（`!filled`）、MSAA、不支持 CPU 解平铺布局/XOR，或已由 GPU 写入（`host_written`）
///   创建即就绪（`UPLOAD_READY`），绝不误拦渲染/计算/拷贝目标；
/// - 其余可由 CPU 上传的客体流式纹理初始为未上传（`UPLOAD_PENDING`），须完成首次有效像素填充后才放行。
#[cfg(windows)]
#[inline]
pub(crate) const fn initial_upload_state(
    filled: bool,
    sample_count: u32,
    cpu_uploadable_layout: bool,
    host_written: bool,
) -> u64 {
    if !filled || sample_count > 1 || !cpu_uploadable_layout || host_written {
        HostTexture::UPLOAD_READY
    } else {
        HostTexture::UPLOAD_PENDING
    }
}

/// 根据 `uploaded_at` 与已完成直连提交号 `finished_submission` 判定纹理首传是否已在 GPU 落地可见。
#[cfg(windows)]
#[inline]
pub(crate) const fn upload_state_gpu_ready(uploaded_at: u64, finished_submission: u64) -> bool {
    uploaded_at != HostTexture::UPLOAD_PENDING && finished_submission >= uploaded_at
}

/// 零分配只读判定：若为 `this` 构造宿主副本，其是否必须先完成 CPU 首传方可放行至 SRV
///（与 `hosted_outcome` 中的 `initial_upload_state` 保持 100% 同口径）。
#[cfg(windows)]
pub(crate) fn needs_initial_upload(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    let r = resource(this);
    let filled = fills(&r.desc);
    let cpu_uploadable =
        texture_layout(&r.desc).is_some_and(|t| !t.planes[0].layout.desc.swizzle.xor());
    initial_upload_state(
        filled,
        r.desc.sample_count,
        cpu_uploadable,
        r.host.host_written.load(std::sync::atomic::Ordering::Acquire),
    ) == HostTexture::UPLOAD_PENDING
}

/// 只读判定标题纹理 `this` 当前是否已在 GPU 侧完成首传可见（绝不触发新的宿主副本分配）：
/// - 已有活跃 `HostTexture` 时直接查 `copy.is_uploaded_on_gpu()`；
/// - 尚无或已被淘汰（`made_copy == None`）时按 `needs_initial_upload(this)` 判定，
///   严防 `texture_slots_flip` 在副本被淘汰后绕过首传守卫并由 `make()` 现分配脏显存块。
#[cfg(windows)]
pub(crate) fn is_texture_uploaded_on_gpu(this: This) -> bool {
    if this.is_null() {
        return true;
    }
    match made_copy(this) {
        Some(copy) => copy.is_uploaded_on_gpu(),
        None => !needs_initial_upload(this),
    }
}

#[cfg(windows)]
impl HostTexture {
    pub(crate) const UPLOAD_READY: u64 = 0;
    pub(crate) const UPLOAD_PENDING: u64 = u64::MAX;

    pub(crate) fn flags(&self) -> u32 {
        self.flags
    }

    /// 该宿主副本是否已完成首传/GPU 写入并已在 GPU 侧落地可见（可安全直接绑定至共享标题堆 SRV）。
    #[inline]
    pub(crate) fn is_uploaded_on_gpu(&self) -> bool {
        let at = self.uploaded_at.load(std::sync::atomic::Ordering::Acquire);
        if at == Self::UPLOAD_READY {
            return true;
        }
        if at == Self::UPLOAD_PENDING {
            return false;
        }
        upload_state_gpu_ready(at, crate::host::submissions().1)
    }

    /// 该宿主副本是否尚未录制或完成首次有效像素填充（即使等待超过 1000 ms 仍保持 `true`）。
    #[inline]
    pub(crate) fn is_never_uploaded(&self) -> bool {
        self.uploaded_at.load(std::sync::atomic::Ordering::Acquire) == Self::UPLOAD_PENDING
    }

    /// 标记首次像素填充已在 GPU 侧彻底落地（`ahead` 拷贝队列围栏完成、GPU 目标直写等）。
    #[inline]
    pub(crate) fn mark_uploaded_ready(&self) {
        self.uploaded_at
            .store(Self::UPLOAD_READY, std::sync::atomic::Ordering::Release);
    }

    /// 标记首次像素填充已在直连队列提交号 `sub` 录制，待该提交落地后对所有列表可见（单调收缩，绝不倒退）。
    #[inline]
    pub(crate) fn mark_uploaded_in_submission(&self, sub: u64) {
        self.uploaded_at
            .fetch_min(sub, std::sync::atomic::Ordering::Release);
    }

    fn new(
        texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource,
        state: u32,
        uploaded_at: u64,
    ) -> HostTexture {
        use std::sync::atomic::Ordering::Relaxed;
        let bytes = host_bytes(&texture);
        // SAFETY: a live texture.
        let flags = unsafe { texture.GetDesc() }.Flags.0 as u32;
        HOST_TEXTURES[0].fetch_add(1, Relaxed);
        HOST_TEXTURES[1].fetch_add(bytes, Relaxed);
        HostTexture {
            texture,
            state: std::sync::atomic::AtomicU32::new(state),
            bytes,
            filled: false,
            tiled: None,
            base: 0,
            serial: SERIAL.fetch_add(1, Relaxed) + 1,
            grown: Default::default(),
            holds: Default::default(),
            ahead: crate::texture::ahead::fresh(),
            prefill: Default::default(),
            prefilled: Default::default(),
            flags,
            card: crate::texture::CardState::default(),
            pool_block: None,
            uploaded_at: std::sync::atomic::AtomicU64::new(uploaded_at),
        }
    }

    /// A texture made without memory of its own (`crate::tiles`): counted
    /// as a host texture of no bytes.
    fn new_tiled(
        texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource,
        state: u32,
        tiled: crate::tiles::Tiled,
        uploaded_at: u64,
    ) -> HostTexture {
        HOST_TEXTURES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // SAFETY: a live texture.
        let flags = unsafe { texture.GetDesc() }.Flags.0 as u32;
        HostTexture {
            texture,
            state: std::sync::atomic::AtomicU32::new(state),
            bytes: 0,
            filled: false,
            tiled: Some(tiled),
            base: 0,
            serial: SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1,
            grown: Default::default(),
            holds: Default::default(),
            ahead: crate::texture::ahead::fresh(),
            prefill: Default::default(),
            prefilled: Default::default(),
            flags,
            card: crate::texture::CardState::default(),
            pool_block: None,
            uploaded_at: std::sync::atomic::AtomicU64::new(uploaded_at),
        }
    }
}

#[cfg(windows)]
impl Drop for HostTexture {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering::Relaxed;
        HOST_TEXTURES[0].fetch_sub(1, Relaxed);
        HOST_TEXTURES[1].fetch_sub(self.bytes, Relaxed);
        if self.filled {
            KINDS[0].fetch_sub(1, Relaxed);
            KINDS[1].fetch_sub(self.bytes, Relaxed);
        }
    }
}

/// How many textures placed in title memory have a resource of ours
/// (never released), for the memory line（O(1) 零锁原子镜像）。
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn placed_textures() -> u64 {
    PLACED_COUNT.load(std::sync::atomic::Ordering::Relaxed)
}

/// Moves the host texture to `wanted` (a host texture state); the host
/// resource and the state it leaves, if that is a change.
#[cfg(windows)]
pub(crate) fn host_transition(this: This, wanted: u32) -> Option<(*mut c_void, u32)> {
    use windows::core::Interface;
    let (host, _) = hosted(this, true)?;
    let before = host
        .state
        .swap(wanted, std::sync::atomic::Ordering::Relaxed);
    (before != wanted).then(|| (host.texture.as_raw(), before))
}

/// 面向 `draw::heap_textures` 等调用方的宿主纹理获取结果，
/// 显式区分已就绪资源、显存高压暂缓（`Deferred`，必须重试而不得标记完成丢弃）与真正无资源（`None`）。
#[cfg(windows)]
pub(crate) enum HostResourceOutcome {
    Made(std::sync::Arc<HostTexture>),
    Deferred,
    None,
}

/// 完整结果版本的 [`host_copy`]，供上层在显存高压缺连续空洞时安全暂挂重试而非静默丢槽，
/// 同时免二次 `r.host.made` 加锁即可直接读取 [`HostTexture`] 首传状态。
#[cfg(windows)]
pub(crate) fn host_resource_outcome(this: This) -> HostResourceOutcome {
    if this.is_null() {
        return HostResourceOutcome::None;
    }
    match hosted_outcome(this, true) {
        HostedOutcome::Made((host, _)) => HostResourceOutcome::Made(host),
        HostedOutcome::Deferred => HostResourceOutcome::Deferred,
        HostedOutcome::None => HostResourceOutcome::None,
    }
}

/// The host GPU's copy of a title resource, if it has one: made now if
/// this is the texture's first use ([`Hosted`]). Asking is a use; what must
/// not count as one asks `host_made`.
#[cfg(windows)]
pub(crate) fn host_resource<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    let (host, _) = hosted(this, true)?;
    // SAFETY: the resource holds the host copy until the title releases it
    // (lists and slots that name the texture hold it past that), or until
    // `let_go_idle` takes it: only from a texture the title fills, that no
    // list and no slot holds and that nothing asked for in seconds (the
    // asking just made is noted under the same lock).
    Some(unsafe { &*std::ptr::from_ref(&host.texture) })
}

/// Whether `this` is a valid title resource created by this runtime.
#[cfg(windows)]
pub(crate) fn is_resource(this: This) -> bool {
    let mut table = [0; size_of::<usize>()];
    crate::host::read_into(this.cast(), &mut table)
        && usize::from_ne_bytes(table) == RESOURCE_FUNCTIONS.0.as_ptr() as usize
}

/// A title texture's host copy, shared, for a list to hold.
#[cfg(windows)]
pub(crate) fn host_copy(this: This) -> Option<std::sync::Arc<HostTexture>> {
    if this.is_null() {
        return None;
    }
    hosted(this, true).map(|made| made.0)
}

/// 一次加锁同时取回标题纹理的宿主副本与颜色孪生（供 `readable` 热路径消除 4~5 次重复 `r.host.made` 锁）。
#[cfg(windows)]
pub(crate) fn host_copy_and_twin(this: This) -> Option<Made> {
    if this.is_null() {
        return None;
    }
    hosted(this, true)
}

/// A title texture's host copy if it is made; not made here.
#[cfg(windows)]
pub(crate) fn made_copy(this: This) -> Option<std::sync::Arc<HostTexture>> {
    if this.is_null() {
        return None;
    }
    hosted(this, false).map(|made| made.0)
}

/// Outcome of creating a host texture copy: separates a created resource
/// (with optional 64 MiB pool block index), a temporary deferral under raw
/// VRAM pressure (must not set `refused`), and a permanent creation refusal.
#[cfg(windows)]
enum HostTextureOutcome {
    Made(windows::Win32::Graphics::Direct3D12::ID3D12Resource, Option<u32>),
    Deferred,
    Refused,
}

/// A host texture like the title's: same description, in GPU memory, without
/// the console's layout and flags; `reserved`: without memory of its own, to
/// be given tiles level by level (`crate::tiles`).
#[cfg(windows)]
fn host_texture_as(
    desc: &ResourceDesc,
    state: u32,
    clear: *const c_void,
    reserved: bool,
) -> Option<windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    match host_texture_as_outcome(desc, state, clear, reserved) {
        HostTextureOutcome::Made(t, _) => Some(t),
        HostTextureOutcome::Deferred | HostTextureOutcome::Refused => None,
    }
}

/// Full outcome version of [`host_texture_as`]: when raw physical VRAM high
/// pressure blocks new WDDM heaps (`!allow_new_texture_heap_lately()`), any
/// title-filled non-reserved texture that did not fit an existing pool hole
/// returns `Deferred` instead of falling through to `CreateCommittedResource`
/// or permanently setting `refused`.
#[cfg(windows)]
fn host_texture_as_outcome(
    desc: &ResourceDesc,
    state: u32,
    clear: *const c_void,
    reserved: bool,
) -> HostTextureOutcome {
    use windows::Win32::Graphics::Direct3D12::*;
    const PC_FLAGS: u32 = 0xf; // render target, depth, UAV, no shader access
    if desc.dimension == BUFFER {
        return HostTextureOutcome::Refused;
    }
    let Some(host) = crate::host::host() else {
        return HostTextureOutcome::Refused;
    };
    let mut d = *desc;
    d.layout = 0;
    d.alignment = 0;
    d.flags &= PC_FLAGS;
    // PC refuses depth targets that are also unordered-access (the console
    // allows both; the title's shadow maps ask for it).
    // The host copy loses the unordered access: shaders write a colour
    // twin instead ([`Twin`]).
    const DEPTH: u32 = 2;
    const UNORDERED: u32 = 4;
    if d.flags & DEPTH != 0 {
        if d.flags & UNORDERED != 0 {
            DEPTH_UNORDERED[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        d.flags &= !UNORDERED;
    }
    d.format = pc_format(d.format);
    const TARGET: u32 = 1;
    if d.flags & (TARGET | UNORDERED) != 0 {
        d.format = target_format(d.format);
    }
    const DENY_SHADER_RESOURCE: u32 = 8;
    if d.flags & DENY_SHADER_RESOURCE == 0
        && let Some(&(_, typeless)) = DEPTH_FORMATS.iter().find(|&&(f, _)| f == d.format)
    {
        d.format = typeless;
    }
    // The host has no sRGB unordered access: such textures are typeless,
    // their unordered access views plain UNORM.
    if d.flags & UNORDERED != 0 && SRGB.iter().any(|&(srgb, _)| srgb == d.format) {
        d.format = family(d.format);
    }
    // The clear value names the format too: format, then color or depth
    // and stencil (5 words).
    let clear_value = (!clear.is_null()).then(|| {
        // SAFETY: the title passes a whole clear value.
        let mut value = unsafe { clear.cast::<[u32; 5]>().read_unaligned() };
        value[0] = pc_format(value[0]);
        if d.flags & (TARGET | UNORDERED) != 0 {
            value[0] = target_format(value[0]);
        }
        value
    });
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    // A texture the title fills, whose every subresource is uploaded before
    // anything reads it: cut from a block (what the piece held before shows
    // in no texel).
    let title_filled = fills(desc);
    if title_filled
        && d.sample_count <= 1
        && clear_value.is_none()
        && texture_layout(desc).is_some_and(|t| !t.planes[0].layout.desc.swizzle.xor())
        // SAFETY: the description has the host layout, as below.
        && let Some((t, block)) = unsafe {
            crate::pool::texture_in_block(
                &host.device,
                (&raw const d).cast(),
                D3D12_RESOURCE_STATES(crate::host::legal_for(d.flags, crate::host::texture_state(state)) as i32),
            )
        }
    {
        crate::host::name(&t, || {
            format!("texture {}x{} f{} flags {:#x} (in a block)", d.width, d.height, d.format, d.flags)
        });
        return HostTextureOutcome::Made(t, Some(block));
    }
    // Under raw physical VRAM high pressure, do not commit new standalone
    // filled textures directly to WDDM (only zero-WDDM pool-hole reuse above
    // or reserved tiled textures may proceed).
    if title_filled && !reserved && !allow_new_texture_heap_lately() {
        return HostTextureOutcome::Deferred;
    }
    let mut texture: Option<ID3D12Resource> = None;
    let made = if reserved {
        // The card's own layout of 64 KiB tiles, which a reserved texture
        // must have.
        d.layout = D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE.0 as u32;
        // SAFETY: as below; a texture the title fills has no clear value.
        unsafe {
            host.device.CreateReservedResource(
                (&raw const d).cast(),
                D3D12_RESOURCE_STATES(
                    crate::host::legal_for(d.flags, crate::host::texture_state(state)) as i32,
                ),
                None,
                &mut texture,
            )
        }
    } else {
        // SAFETY: the description has the host layout (checked size, same
        // fields); the out pointer is ours.
        unsafe {
            host.device.CreateCommittedResource(
                &heap,
                crate::host::not_resident(),
                (&raw const d).cast(),
                D3D12_RESOURCE_STATES(
                    crate::host::legal_for(d.flags, crate::host::texture_state(state)) as i32,
                ),
                // The same layout: format, then color or depth and stencil.
                clear_value.as_ref().map(|v| std::ptr::from_ref(v).cast()),
                &mut texture,
            )
        }
    };
    if let Err(e) = &made {
        crate::residency::allocation_error(e);
        tracing::warn!(error = %e, desc = ?d, reserved, "no host texture");
    }
    if !reserved
        && made.is_ok()
        && let Some(t) = &texture
        && let Err(e) = crate::host::resident(&host.device, t).and_then(|()| crate::host::mapped(&host.device))
    {
        tracing::warn!(error = %e, desc = ?d, "a host texture is not resident");
        texture = None;
    }
    if let Some(t) = &texture {
        crate::host::name(t, || {
            format!("texture {}x{} f{} flags {:#x}", d.width, d.height, d.format, d.flags)
        });
    }
    match texture {
        Some(t) => HostTextureOutcome::Made(t, None),
        None => HostTextureOutcome::Refused,
    }
}

/// The host copy of title texture `this` if it is made and was made
/// without memory of its own (`crate::tiles`); it is not made here.
#[cfg(windows)]
pub(crate) fn host_tiled(this: This) -> Option<OnDemand> {
    if this.is_null() || !crate::tiles::wanted() {
        return None;
    }
    hosted(this, false)
        .map(|(host, _)| host)
        .filter(|host| host.tiled.is_some())
        .map(|host| OnDemand { host, resource: this as usize })
}

/// The first level a view of title texture `this` may show, if its host
/// copy is made level by level and some level is held and has memory
/// (`crate::tiles::Tiled::first_shown`).
#[cfg(windows)]
pub(crate) fn first_shown(this: This) -> Option<u32> {
    host_tiled(this)?.tiled()?.first_shown()
}

/// A host copy made without memory of its own (`crate::tiles`), as a
/// submission-time step of a list holds it.
#[cfg(windows)]
#[derive(Clone)]
pub(crate) struct OnDemand {
    host: std::sync::Arc<HostTexture>,
    resource: usize,
}

// SAFETY: the host texture is named only in queue calls, which any thread
// may make; what it has been given is behind a lock of its own.
#[cfg(windows)]
unsafe impl Send for OnDemand {}
// SAFETY: as above.
#[cfg(windows)]
unsafe impl Sync for OnDemand {}

#[cfg(windows)]
impl OnDemand {
    pub(crate) fn tiled(&self) -> Option<&crate::tiles::Tiled> {
        self.host.tiled.as_ref()
    }

    /// [`crate::tiles::Tiled::uploaded`]; `memory`: where the texture's
    /// title memory starts (its slots are made again if the first level
    /// they may show changed).
    /// Held levels get tiles only while the card has room ([`room`]).
    /// Returns whether a level is still without its tiles: the caller
    /// records the upload again later.
    pub(crate) fn uploaded(&self, held: u32, memory: u64) -> bool {
        let Some(tiled) = &self.host.tiled else {
            return false;
        };
        // 原始显存高压态下仅允许池内空洞复用，不允许 `tiles` 经 `CreateHeap` 新开 WDDM 瓦片堆；
        // 同一提交批次内复用单次 `video_memory()` 采样，避免逐纹理重复 DXGI 内核查询。
        let memory_info = submission_video_memory();
        let can_grow = room(memory_info) && allow_new_texture_heap_lately();
        let (changed, waiting) = tiled.uploaded(&self.host.texture, held, can_grow);
        if changed {
            bump_tex_desc_epoch(self.resource);
            crate::descriptor::host::levels_changed(memory);
        }
        if waiting {
            crate::tiles::STATS[9].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        waiting
    }

    /// [`crate::tiles::Tiled::card_wrote`]; `memory` as above.
    pub(crate) fn card_wrote(&self, levels: u32, memory: u64) {
        if let Some(tiled) = &self.host.tiled
            && tiled.card_wrote(&self.host.texture, levels)
        {
            bump_tex_desc_epoch(self.resource);
            crate::descriptor::host::levels_changed(memory);
        }
    }
}

/// 按提交编号复用本线程的 `video_memory()` 采样，避免单次提交中多个 `OnDemand::uploaded` 重复发起 DXGI 查询。
#[cfg(windows)]
fn submission_video_memory() -> Option<[u64; 4]> {
    let sub = crate::host::submissions().0;
    thread_local! {
        static CACHE: std::cell::Cell<(u64, Option<[u64; 4]>)> =
            const { std::cell::Cell::new((u64::MAX, None)) };
    }
    if sub != 0 {
        let (cached_sub, cached_mem) = CACHE.get();
        if cached_sub == sub {
            return cached_mem;
        }
    }
    let mem = crate::host::host().and_then(|h| h.video_memory());
    if sub != 0 {
        CACHE.set((sub, mem));
    }
    mem
}

/// 查询标题资源是否已被宿主 GPU copy/resolve 写入（零锁原子读）。
#[cfg(windows)]
pub(crate) fn host_written_flag(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    resource(this)
        .host
        .host_written
        .load(std::sync::atomic::Ordering::Acquire)
}

/// 标记标题资源已被宿主 GPU copy/resolve 写入；返回本次是否为首次置位。
/// 若已存在活跃宿主副本，同时标记首传就绪以免被流式纹理守卫误拦。
#[cfg(windows)]
pub(crate) fn mark_host_written(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    let first = !resource(this)
        .host
        .host_written
        .swap(true, std::sync::atomic::Ordering::AcqRel);
    if let Some(copy) = made_copy(this) {
        copy.mark_uploaded_ready();
    }
    first
}

/// A texture's console memory and description; `None` for buffers.
pub(crate) fn texture_memory(this: This) -> Option<(*const u8, ResourceDesc)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    (r.desc.dimension != BUFFER).then(|| (r.data().cast_const(), r.desc))
}

/// A buffer's host memory and size; `None` for textures.
pub(crate) fn buffer_bytes(this: This) -> Option<(*mut u8, u64)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    (r.desc.dimension == BUFFER).then(|| (r.data(), r.desc.width))
}

impl Resource {
    fn data(&self) -> *mut u8 {
        match self.backing {
            Backing::Committed(ref memory) => memory.ptr.as_ptr(),
            // SAFETY: placement checked the range lies inside the heap.
            Backing::Placed { heap, offset } => unsafe {
                (*heap.cast::<Heap>())
                    .memory
                    .ptr
                    .as_ptr()
                    .add(offset as usize)
            },
            Backing::Address(at) => at,
        }
    }
}

fn resource<'a>(this: This) -> &'a Resource {
    // SAFETY: called from resource methods only.
    unsafe { &*this.cast::<Resource>() }
}

// The creation methods' own arguments, passed on.
#[allow(clippy::too_many_arguments)]
fn hand_out_resource(
    desc: ResourceDesc,
    heap: HeapProperties,
    heap_flags: u32,
    backing: Backing,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    #[cfg(not(windows))]
    let _ = (state, clear);
    let resource = Box::new(Resource {
        object: Object::new(&RESOURCE_FUNCTIONS),
        desc,
        heap,
        heap_flags,
        backing,
        #[cfg(windows)]
        host: Hosted {
            made: std::sync::Mutex::new(None),
            has_host: std::sync::atomic::AtomicBool::new(false),
            state,
            // SAFETY: the title passes a whole clear value (the format,
            // then color or depth and stencil: 5 words) or null.
            clear: (!clear.is_null()).then(|| unsafe { clear.cast::<[u32; 5]>().read_unaligned() }),
            used: std::sync::atomic::AtomicU64::new(0),
            refused: std::sync::atomic::AtomicBool::new(false),
            gone: std::sync::atomic::AtomicBool::new(false),
            placed: std::sync::atomic::AtomicBool::new(false),
            wanted: std::sync::atomic::AtomicU32::new(u32::MAX),
            grown: std::sync::atomic::AtomicBool::new(false),
            reduced: std::sync::atomic::AtomicU32::new(0),
            no_alias_seen: std::sync::atomic::AtomicU64::new(0),
            host_written: std::sync::atomic::AtomicBool::new(false),
            pool_block: std::sync::atomic::AtomicU32::new(u32::MAX),
            in_reduced_queue: std::sync::atomic::AtomicBool::new(false),
            pin_skip_until_ms: std::sync::atomic::AtomicU64::new(0),
            #[cfg(feature = "diagnostics")]
            unhosted_bytes: if desc.dimension != BUFFER {
                footprint(&desc).map_or(0, |f| f.size)
            } else {
                0
            },
            #[cfg(feature = "diagnostics")]
            census_state: std::sync::atomic::AtomicU8::new(0),
            #[cfg(feature = "diagnostics")]
            census_host_bytes: std::sync::atomic::AtomicU64::new(0),
            #[cfg(feature = "diagnostics")]
            census_twin_bytes: std::sync::atomic::AtomicU64::new(0),
        },
    });
    // The host copy waits for the texture's first use ([`Hosted`]).
    #[cfg(windows)]
    if desc.dimension != BUFFER {
        let at = std::ptr::from_ref::<Resource>(&resource) as usize;
        #[cfg(feature = "diagnostics")]
        census_note_created(&resource);
        textures().insert(at);
        crate::texback::replaced(resource.data() as usize);
        if !fills(&desc) {
            register_target(resource.data() as u64, at);
        }
        if !lazy() {
            let _ = hosted(at as This, true);
        }
    }
    #[cfg(windows)]
    if desc.dimension == BUFFER {
        let at = std::ptr::from_ref::<Resource>(&resource) as usize;
        crate::shadow::register(at, resource.data() as u64, desc.width);
    }
    object::hand_out(RESOURCE, resource, iid, &RESOURCE_IIDS, out)
}

#[cfg(windows)]
impl Drop for Resource {
    fn drop(&mut self) {
        // Out of the tables of textures first: the sweep and censuses look at
        // the ones in them, each under its own lock (never held simultaneously).
        if self.desc.dimension != BUFFER {
            let address = std::ptr::from_ref::<Resource>(self) as usize;
            if self
                .host
                .in_reduced_queue
                .load(std::sync::atomic::Ordering::Acquire)
            {
                let mut q = REDUCED_QUEUE.lock().unwrap_or_else(|e| e.into_inner());
                q.remove(address);
                REDUCED_QUEUED_LEN.store(q.len(), std::sync::atomic::Ordering::Relaxed);
                self.host
                    .in_reduced_queue
                    .store(false, std::sync::atomic::Ordering::Release);
            }
            crate::texback::released(address);
            crate::texlate::gone(address);
            self.host
                .has_host
                .store(false, std::sync::atomic::Ordering::Release);
            bump_tex_desc_epoch(address);
            textures().remove(&address);
            live_textures().remove(&address);
            if !fills(&self.desc) {
                unregister_target(self.data() as u64, address);
            }
            #[cfg(feature = "diagnostics")]
            census_note_dropped(self);
        }
        let made = self
            .host
            .made
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        #[cfg(feature = "diagnostics")]
        if made
            .as_ref()
            .is_some_and(|(h, _)| std::sync::Arc::strong_count(h) > 1)
        {
            // Before lists held their textures, this freed a texture that
            // lists not yet run still named (a GPU page fault).
            static OUTLIVED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = OUTLIVED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if n.is_power_of_two() {
                tracing::info!(
                    n,
                    desc = ?self.desc,
                    "a title texture was released while a list not yet reset names its host copy"
                );
            }
        }
        // A running submission may still read the host copy (and a depth
        // texture's colour twin).
        if let Some((host, twin)) = made {
            crate::host::retire(host);
            if let Some(twin) = twin {
                crate::host::retire(twin);
            }
        }
        if self.desc.dimension != BUFFER {
            let address = std::ptr::from_ref::<Resource>(self) as usize;
            let was_host_written = self
                .host
                .host_written
                .load(std::sync::atomic::Ordering::Acquire);
            crate::texture::forget(address, was_host_written);
        }
        crate::descriptor::forget(std::ptr::from_ref::<Resource>(self) as usize);
        if self.desc.dimension == BUFFER {
            crate::shadow::unregister(
                std::ptr::from_ref::<Resource>(self) as usize,
                self.data() as u64,
            );
        }
    }
}

pub(crate) extern "system" fn create_committed(
    _: This,
    heap: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes both descriptions (null is tolerated).
    let (Some(&heap), Some(&desc)) = (unsafe { (heap.as_ref(), desc.as_ref()) }) else {
        return E_INVALIDARG;
    };
    let Some(info) = footprint(&desc) else {
        tracing::warn!(?desc, "no size for this resource");
        return E_INVALIDARG;
    };
    tracing::debug!(
        dimension = desc.dimension,
        size = info.size,
        heap = heap.kind,
        "committed resource"
    );
    let memory = match Memory::for_resource(info, heap.kind) {
        Ok(memory) => memory,
        Err(hr) => return hr,
    };
    hand_out_resource(
        desc,
        heap,
        heap_flags,
        Backing::Committed(memory),
        state,
        clear,
        iid,
        out,
    )
}

/// Device method 0x3f8, inferred from the title's calls
/// (title+0x193e1b4: its back buffers, heap flag "allow display"): the
/// committed resource creation of the enhanced-barrier interfaces,
/// `(heap, heap flags, desc1, initial layout, clear value, protected
/// session, castable format count, castable formats, iid, out)`. The host
/// copy starts in the common state, as layouts are not tracked.
#[allow(clippy::too_many_arguments)] // the method's own arguments
pub(crate) extern "system" fn create_committed3(
    this: This,
    heap: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc,
    _layout: u32,
    clear: *const c_void,
    _protected: This,
    _castable_count: u32,
    _castable: *const u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    const COMMON: u32 = 0;
    create_committed(this, heap, heap_flags, desc, COMMON, clear, iid, out)
}

/// Registered page pools (64 KiB pages the title maps into tiled
/// resources by page index): first address and page count; a handle is an
/// index plus one, a removed pool leaves `None`.
static PAGE_POOLS: std::sync::Mutex<Vec<Option<(u64, u32)>>> = std::sync::Mutex::new(Vec::new());

fn page_pools() -> std::sync::MutexGuard<'static, Vec<Option<(u64, u32)>>> {
    PAGE_POOLS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Device method 0x250: `(address, page count, handle out)`.
pub(crate) extern "system" fn register_page_pool(
    _: This,
    address: u64,
    pages: u32,
    out: *mut usize,
) -> HRESULT {
    if out.is_null() || pages == 0 || !address.is_multiple_of(KIB_64) {
        return E_INVALIDARG;
    }
    tracing::debug!(address = format_args!("{address:#x}"), pages, "page pool");
    let mut pools = page_pools();
    pools.push(Some((address, pages)));
    // SAFETY: checked non-null; the title passes room for a handle.
    unsafe { out.write(pools.len()) };
    S_OK
}

/// Device method 0x258.
pub(crate) extern "system" fn unregister_page_pool(_: This, handle: usize) -> HRESULT {
    match page_pools().get_mut(handle.wrapping_sub(1)) {
        Some(pool @ Some(_)) => {
            *pool = None;
            S_OK
        }
        _ => E_INVALIDARG,
    }
}

/// Device method 0x428, one of the `ID3D12Device9` to `ID3D12Device11`
/// additions. From the title's call: a resource at a virtual
/// address the title mapped itself, `(address, desc1, initial barrier
/// layout, clear value, iid, out)`, as `CreatePlacedResourceX` with
/// enhanced barriers. GPU addresses are CPU addresses, so the resource is
/// a view of that memory. `D3D12_RESOURCE_DESC1` starts like the plain
/// description; its sampler feedback region is not needed.
pub(crate) extern "system" fn create_at_address(
    _: This,
    address: u64,
    desc: *const ResourceDesc,
    layout: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if address == 0 {
        return E_INVALIDARG;
    }
    tracing::debug!(
        address = format_args!("{address:#x}"),
        dimension = desc.dimension,
        width = desc.width,
        layout,
        "resource at an address"
    );
    const COMMON: u32 = 0;
    const DEFAULT: HeapProperties = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 1,
        visible_nodes: 1,
    };
    hand_out_resource(
        desc,
        DEFAULT,
        0,
        Backing::Address(address as *mut u8),
        COMMON,
        clear,
        iid,
        out,
    )
}

/// Textures the title placed in its own memory and views without a
/// resource object (device 0x230, the title's streamed and
/// interface textures), by address and description: a resource at that
/// address, made the first time a draw reads one.
/// The resource is kept for the run (views and lists name its address);
/// its host texture is let go when nothing names it any more
/// ([`let_go_idle`]) and made again on the next use.
#[cfg(windows)]
const PLACED_SHARDS: usize = 64;

#[cfg(windows)]
fn placed_shards() -> &'static [std::sync::RwLock<std::collections::HashMap<(u64, [u32; 14]), usize>>; PLACED_SHARDS] {
    static SHARDS: std::sync::OnceLock<
        [std::sync::RwLock<std::collections::HashMap<(u64, [u32; 14]), usize>>; PLACED_SHARDS],
    > = std::sync::OnceLock::new();
    SHARDS.get_or_init(|| std::array::from_fn(|_| std::sync::RwLock::new(std::collections::HashMap::new())))
}

#[cfg(windows)]
#[inline]
fn placed_shard(address: u64) -> &'static std::sync::RwLock<std::collections::HashMap<(u64, [u32; 14]), usize>> {
    let idx = ((address >> 12) ^ (address >> 24)) as usize & (PLACED_SHARDS - 1);
    &placed_shards()[idx]
}

/// The placed textures asked for with filler words set, as asked
/// (address and description): for [`PLACED_TWINS`]. At most
/// [`twin_room`] entries: past that, new twins go uncounted.
#[cfg(all(windows, feature = "diagnostics"))]
static PLACED_RAW: std::sync::Mutex<std::collections::BTreeSet<(u64, [u32; 14])>> =
    std::sync::Mutex::new(std::collections::BTreeSet::new());

/// Placed textures asked for a second time with other filler words in
/// their description: each was a second resource and host copy before the
/// filler was left out of the key ([`texture_at`]).
#[cfg(all(windows, feature = "diagnostics"))]
static PLACED_TWINS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// See [`PLACED_TWINS`].
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn placed_filler_twins() -> u64 {
    PLACED_TWINS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether [`PLACED_RAW`] holding `len` entries takes one more.
#[cfg(all(windows, feature = "diagnostics"))]
fn twin_room(len: usize) -> bool {
    len < 65_536
}

/// Counts in [`PLACED_TWINS`] a placed texture at `address` asked for with
/// the filler words `raw` when another set of them was seen for `key`.
#[cfg(all(windows, feature = "diagnostics"))]
fn count_twin(address: u64, raw: &[u32; 14], key: &[u32; 14]) {
    if raw == key {
        return;
    }
    let mut seen = PLACED_RAW.lock().unwrap_or_else(|e| e.into_inner());
    if !twin_room(seen.len()) || !seen.insert((address, *raw)) {
        return;
    }
    let others = seen
        .range((address, [0; 14])..=(address, [u32::MAX; 14]))
        .filter(|(_, r)| without_filler(r) == *key);
    if others.count() > 1 {
        PLACED_TWINS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// `desc` with words 1 and 13, the filler of its layout, zeroed: what the
/// title leaves there is not part of what a texture is ([`texture_at`]).
/// The padding of [`ResourceDesc`] after `dimension` and after `flags`.
#[cfg(windows)]
pub(crate) fn without_filler(desc: &[u32; 14]) -> [u32; 14] {
    let mut d = *desc;
    d[1] = 0;
    d[13] = 0;
    d
}

/// Width, height and format of texture `this` (`None` for a buffer), for
/// `crate::texback`'s kinds.
#[cfg(windows)]
pub(crate) fn texture_kind(this: This) -> Option<(u64, u32, u32)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    const TEXTURE_2D: u32 = 3;
    (r.desc.dimension == TEXTURE_2D && r.desc.sample_count <= 1)
        .then_some((r.desc.width, r.desc.height, r.desc.format))
}

/// `[width, height, format, layout, flags]` of texture `this` when its console
/// layout is one texels cannot be put in, for `crate::texback`.
#[cfg(windows)]
pub(crate) fn untileable(this: This) -> Option<[u32; 5]> {
    let r = resource(this);
    let d = &r.desc;
    (unaddressable(d) && render_xor(d, r.data() as usize).is_none())
        .then_some([d.width as u32, d.height, d.format, d.layout, d.flags])
}

/// The console's pipes, for a texture whose layout is the one with pipe XOR
/// whose addresses are known (`Layout::configure_render_xor`: the ocean's
/// height map, which the title's CPU code samples for what floats on it) and
/// which begins on a block's address `at`: its own block XOR is nothing then.
/// `VICTORY_RENDER_XOR=0`: none, as before. After readmet3xt-lab/foxhound
/// 7e776fd6.
#[cfg(windows)]
fn render_xor(
    desc: &ResourceDesc,
    at: usize,
) -> Option<victory_formats::texture::RenderPipeConfig> {
    use victory_formats::texture::RenderPipeConfig;
    const R32_FLOAT: u32 = 41;
    const TEXTURE_2D: u32 = 3;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_RENDER_XOR").is_none_or(|v| v != "0"))
        || desc.dimension != TEXTURE_2D
        || desc.format != R32_FLOAT
        || (
            desc.width,
            desc.height,
            desc.depth_or_array_size,
            desc.mip_levels,
        ) != (256, 256, 1, 1)
        || desc.sample_count > 1
        || swizzle(desc) != Some(texture::Swizzle::SW_64KB_R_X)
        || !at.is_multiple_of(65536)
    {
        return None;
    }
    Some(match crate::console::current() {
        crate::console::Console::SeriesS => RenderPipeConfig::Pipes8Packers4,
        crate::console::Console::SeriesX => RenderPipeConfig::Pipes32Packers8,
    })
}

/// Texture `this`'s console layout (one plane), where it lies in title
/// memory and the bytes that layout takes, for `crate::texback`; `None` for
/// buffers, multi-plane textures, and layouts we cannot address.
#[cfg(windows)]
pub(crate) fn title_texture(
    this: This,
) -> Option<(victory_formats::texture::Layout, usize, usize)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return None;
    }
    let t = texture_layout(&r.desc)?;
    let [mut plane]: [_; 1] = t.planes.try_into().ok()?;
    let at = r.data() as usize;
    if let Some(pipes) = render_xor(&r.desc, at) {
        plane.layout.configure_render_xor(pipes);
    }
    if !plane.layout.addressable() {
        return None;
    }
    Some((plane.layout, at, t.size as usize))
}

/// The bytes of title memory a texture with the resource description
/// `desc` (as words) takes where the title placed it; `None` for a buffer
/// and for a description without a size.
#[cfg(windows)]
pub(crate) fn placed_bytes(desc: &[u32; 14]) -> Option<u64> {
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if d.dimension == BUFFER {
        return None;
    }
    footprint(&d).map(|f| f.size)
}

/// The resource [`texture_at`] made for a texture placed at `address` with
/// the description `desc`, if it has made one: never made here (for the
/// frame listing, which must not count as a use).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn texture_at_made(address: u64, desc: &[u32; 14]) -> Option<This> {
    let mut key = *desc;
    key[1] = 0;
    key[13] = 0;
    let map = placed_shard(address).read().unwrap_or_else(|e| e.into_inner());
    let found = map.get(&(address, key)).or_else(|| map.get(&(address, *desc)))?;
    Some(*found as This)
}

/// From which level on the title texture's host copy was filled, and from
/// which bytes (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn texture_held(resource: This) -> Option<(u32, crate::texture::Digest)> {
    *made_copy(resource)?.holds.lock().unwrap_or_else(|e| e.into_inner())
}

/// The resource for a texture placed at `address` with the resource
/// description `desc` (as words), made on first use.
#[cfg(windows)]
pub(crate) fn texture_at(address: u64, desc: &[u32; 14]) -> Option<This> {
    if address == 0 {
        return None;
    }
    // The registry owns one permanent title object per placed allocation.
    // Cache that identity only. Host copies, residency and view mip ranges
    // are still checked at use. Comparing the raw words also preserves the
    // filler diagnostics for each new description.
    type Entry = (u64, [u32; 14], usize);
    thread_local! {
        static RECENT: [std::cell::Cell<Entry>; 256] =
            const { [const { std::cell::Cell::new((0, [0; 14], 0)) }; 256] };
    }
    let slot = ((address >> 8) ^ (address >> 16) ^ (address >> 24)) as usize & 255;
    let (old_address, old_desc, object) = RECENT.with(|cache| cache[slot].get());
    if address == old_address && *desc == old_desc {
        return Some(object as This);
    }
    let object = lookup_placed_texture(address, desc)?;
    RECENT.with(|cache| cache[slot].set((address, *desc, object as usize)));
    Some(object)
}

#[cfg(windows)]
fn lookup_placed_texture(address: u64, desc: &[u32; 14]) -> Option<This> {
    // Words 1 and 13 of the description are the filler of its layout
    // (after the dimension, and at the end): the title leaves there what
    // its stack held, and two views of one texture that differed only in
    // them each got a resource and a host copy of their own, on a card
    // that fills at world entry. They are not part of what a texture is.
    // `VICTORY_PLACED_FILLER=1`: kept in the key, as before.
    static KEPT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let mut key = *desc;
    if !*KEPT.get_or_init(|| std::env::var_os("VICTORY_PLACED_FILLER").is_some_and(|v| v == "1")) {
        key[1] = 0;
        key[13] = 0;
    }
    // How many resources the filler alone would have added (a count for
    // the log: `placed_filler_twins`).
    #[cfg(feature = "diagnostics")]
    count_twin(address, desc, &key);
    let desc = &key;
    let shard = placed_shard(address);
    if let Some(&r) = shard.read().unwrap_or_else(|e| e.into_inner()).get(&(address, *desc)) {
        return Some(r as This);
    }
    let mut map = shard.write().unwrap_or_else(|e| e.into_inner());
    if let Some(&r) = map.get(&(address, *desc)) {
        return Some(r as This);
    }
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if d.dimension == BUFFER {
        return None;
    }
    let mut out = std::ptr::null();
    let made = create_at_address(
        std::ptr::null(),
        address,
        &d,
        0,
        std::ptr::null(),
        &RESOURCE_IIDS[0],
        &mut out,
    );
    if made != S_OK {
        return None;
    }
    // 必须在向 `PLACED_TEXTURES` 发布 `out` 之前完成 `placed_in_host_written` 与 `mark_placed_locked`，
    // 确保任何并发读者经分片查得 `out` 时均立刻观测到 `placed == true`（不破坏 `held_only` / `tiles` 判定）。
    crate::texture::placed_in_host_written(address, desc);
    mark_placed_locked(resource(out));
    map.insert((address, *desc), out as usize);
    #[cfg(feature = "diagnostics")]
    PLACED_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    Some(out)
}

pub(crate) extern "system" fn create_placed(
    _: This,
    heap: This,
    offset: u64,
    desc: *const ResourceDesc,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if heap.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title passes one of our heaps.
    let h = unsafe { &*heap.cast::<Heap>() };
    let fits = footprint(&desc).is_some_and(|info| {
        offset.is_multiple_of(info.alignment)
            && offset
                .checked_add(info.size)
                .is_some_and(|end| end <= h.desc.size)
    });
    if !fits {
        tracing::warn!(
            ?desc,
            offset,
            heap = h.desc.size,
            "placed resource does not fit"
        );
        return E_INVALIDARG;
    }
    object::add_ref(heap);
    let backing = Backing::Placed { heap, offset };
    hand_out_resource(
        desc,
        h.desc.properties,
        h.desc.flags,
        backing,
        state,
        clear,
        iid,
        out,
    )
}

extern "system" fn resource_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        RESOURCE,
        iid,
        object::is(iid, &RESOURCE_IIDS).then_some(this),
        out,
    )
}
extern "system" fn resource_release(this: This) -> u32 {
    object::release_boxed::<Resource>(this)
}
/// Memory is always mapped (subresources are not told apart yet); a null
/// `out` only asks for residency.
extern "system" fn map(this: This, _sub: u32, _read: *const c_void, out: *mut *mut u8) -> HRESULT {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a pointer.
        unsafe { out.write(resource(this).data()) };
    }
    S_OK
}
extern "system" fn unmap(_: This, _sub: u32, _written: *const c_void) {}
extern "system" fn resource_desc(this: This, out: *mut ResourceDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(resource(this).desc) };
    }
}
/// Device method `GetCustomHeapProperties`, returning its struct through a
/// hidden first argument: what a standard heap type is as a custom heap.
/// Memory is unified and cache-coherent (as the architecture query says),
/// so every type is in pool L0, default heaps are not CPU-visible and the
/// others are write-back.
pub(crate) extern "system" fn custom_heap_properties(
    out: *mut HeapProperties,
    _: This,
    nodes: u32,
    kind: u32,
) -> *mut HeapProperties {
    const CUSTOM: u32 = 4;
    const NOT_AVAILABLE: u32 = 1;
    const WRITE_BACK: u32 = 3;
    const L0: u32 = 1;
    let nodes = nodes.max(1);
    let cpu_pages = match kind {
        1 => NOT_AVAILABLE,
        2 | 3 => WRITE_BACK,
        _ => 0,
    };
    let properties = HeapProperties {
        kind: CUSTOM,
        cpu_pages,
        pool: if cpu_pages == 0 { 0 } else { L0 },
        creation_nodes: nodes,
        visible_nodes: nodes,
    };
    // SAFETY: the title passes room for the result (null is tolerated).
    if let Some(out) = unsafe { out.as_mut() } {
        *out = properties;
    }
    out
}

extern "system" fn gpu_address(this: This) -> u64 {
    let r = resource(this);
    let at = r.data() as u64;
    // The console's GPU addresses fit in 40 bits; its ray-tracing builder
    // refuses others (diagnostics: which memory breaks that).
    #[cfg(feature = "diagnostics")]
    if at >> 40 != 0 {
        static ONCE: [std::sync::Once; 2] = [std::sync::Once::new(), std::sync::Once::new()];
        let backing = match r.backing {
            Backing::Committed(ref m) => format!("committed, attributes {:?}", m.attributes),
            Backing::Placed { offset, .. } => format!("placed in a heap at {offset:#x}"),
            Backing::Address(_) => "at a title address".into(),
        };
        ONCE[usize::from(r.desc.dimension == BUFFER)].call_once(|| {
            tracing::warn!(address = format_args!("{at:#x}"), backing, desc = ?r.desc, "a GPU address above 40 bits")
        });
    }
    at
}
extern "system" fn heap_properties(
    this: This,
    properties: *mut HeapProperties,
    flags: *mut u32,
) -> HRESULT {
    let r = resource(this);
    // SAFETY: either pointer may be null; otherwise the title passes room.
    unsafe {
        if let Some(p) = properties.as_mut() {
            *p = r.heap;
        }
        if let Some(f) = flags.as_mut() {
            *f = r.heap_flags;
        }
    }
    S_OK
}

/// IUnknown 3, object 4, device child 1, heap 1.
static HEAP_FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<HEAP, 24>());
    f[0] = heap_query as *const ();
    f[2] = heap_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = heap_desc as *const (); // 0x40
    Table(f)
};

/// IUnknown 3, object 4, device child 1, resource 10 (7 as on PC, then 3
/// console ones).
static RESOURCE_FUNCTIONS: Table<32> = {
    let mut f = object::d3d12_object(object::missing_table::<RESOURCE, 32>());
    f[0] = resource_query as *const ();
    f[2] = resource_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = map as *const (); // 0x40
    f[9] = unmap as *const (); // 0x48
    f[10] = resource_desc as *const (); // 0x50
    f[11] = gpu_address as *const (); // 0x58
    f[14] = heap_properties as *const (); // 0x70
    Table(f)
};

#[cfg(test)]
fn test_resource(desc: &ResourceDesc) -> This {
    let heap = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 0,
        visible_nodes: 0,
    };
    let mut out = std::ptr::null();
    let hr = create_committed(
        std::ptr::null(),
        &heap,
        0,
        desc,
        0,
        std::ptr::null(),
        &RESOURCE_IIDS[0],
        &mut out,
    );
    assert_eq!(hr, S_OK);
    out
}

#[cfg(test)]
pub(crate) fn test_buffer(width: u64) -> This {
    test_resource(&ResourceDesc {
        dimension: BUFFER,
        alignment: 0,
        width,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 0,
        sample_count: 1,
        sample_quality: 0,
        layout: 1,
        flags: 0,
    })
}

/// A 2D texture of the title's, for unit tests.
#[cfg(all(test, windows))]
pub(crate) fn test_texture(width: u64, height: u32, format: u32, layout: u32, flags: u32) -> This {
    test_resource(&ResourceDesc {
        dimension: 3,
        alignment: 0,
        width,
        height,
        depth_or_array_size: 1,
        mip_levels: 1,
        format,
        sample_count: 1,
        sample_quality: 0,
        layout,
        flags,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::slot;

    #[cfg(windows)]
    #[test]
    fn unaddressable_layouts_are_told_from_the_description() {
        let mut seen = [0; 2];
        for (w, h, f) in [(256, 256, 41), (256, 256, 16), (64, 64, 16), (128, 128, 36)] {
            for layout in [0, 1, 2, 3].into_iter().chain((0..32).map(|s| 0x100 | s)) {
                // (1 render target, 2 depth, 4 unordered access.)
                for (flags, samples, mips) in [
                    (4, 1, 1),
                    (5, 1, 1),
                    (6, 1, 1),
                    (4, 1, 4),
                    (0, 4, 1),
                    (1, 4, 1),
                ] {
                    let d = ResourceDesc {
                        layout,
                        flags,
                        sample_count: samples,
                        ..texture(w, h, f, mips)
                    };
                    let Some(t) = texture_layout(&d) else { continue };
                    assert_eq!(unaddressable(&d), !t.planes[0].layout.addressable(), "{d:?}");
                    seen[usize::from(unaddressable(&d))] += 1;
                }
            }
            assert!(!unaddressable(&ResourceDesc {
                layout: 1,
                flags: 5,
                ..texture(w, h, f, 1)
            }));
            assert!(!unaddressable(&ResourceDesc {
                flags: 4,
                ..texture(w, h, f, 1)
            }));
            assert!(unaddressable(&ResourceDesc {
                flags: 5,
                ..texture(w, h, f, 1)
            }));
        }
        assert!(seen[0] > 0 && seen[1] > 0);
    }

    /// The terrain's page table (unordered access alone, 175 KiB with its
    /// levels) is made with its view; a target, a depth texture, a texture
    /// the title fills, a buffer and a big unordered-access texture wait
    /// for their first use, and a limit of 0 leaves all to wait.
    #[cfg(windows)]
    #[test]
    fn small_unordered_textures_are_made_with_their_views() {
        const MIB: u64 = 1 << 20;
        let with = |d: ResourceDesc, flags: u32| ResourceDesc { flags, ..d };
        let page_table = with(texture(256, 256, 57, 6), 0x4);
        assert!(made_with_view(&page_table, MIB));
        assert!(!made_with_view(&page_table, 0));
        // 256 x 256 x 2 bytes and a third: over 170 KiB, under 175.
        assert!(!made_with_view(&page_table, 170 << 10));
        assert!(made_with_view(&page_table, 175 << 10));
        // Named by the lists that bind them: target, depth, target with unordered access.
        for flags in [0x1, 0x2, 0x5] {
            assert!(
                !made_with_view(&with(texture(256, 256, 57, 6), flags), MIB),
                "flags {flags:#x}"
            );
        }
        // Filled by the title: the texture pass makes it.
        assert!(!made_with_view(&texture(256, 256, 57, 6), MIB));
        assert!(!made_with_view(&with(buffer(4096), 0x4), MIB));
        // A full-screen half-float texture (28.8 MiB at 2560x1440) waits.
        assert!(!made_with_view(&with(texture(2560, 1440, 10, 1), 0x4), MIB));
        // Block-compressed: by blocks (1024x1024 BC1 is 512 KiB).
        assert!(made_with_view(&with(texture(1024, 1024, 71, 1), 0x4), 512 << 10));
        assert!(!made_with_view(
            &with(texture(1024, 1024, 71, 1), 0x4),
            (512 << 10) - 1
        ));
    }

    #[test]
    #[cfg(windows)]
    fn water_readback_requires_an_addressable_console_plane() {
        for (swizzle, bias, supported) in [
            (0x105, 0, true),
            (0x11b, 0, true),
            (0x11b, 256, false),
            (0x119, 0, false),
        ] {
            let desc = ResourceDesc {
                layout: swizzle,
                flags: 4,
                ..texture(256, 256, 41, 1)
            };
            let bytes = footprint(&desc).unwrap().size as usize;
            let memory = vec![0u8; bytes + 65536 + bias];
            let at = (memory.as_ptr() as usize).next_multiple_of(65536) + bias;
            let mut r = std::ptr::null();
            assert_eq!(
                create_at_address(
                    std::ptr::null(),
                    at as u64,
                    &desc,
                    0,
                    std::ptr::null(),
                    &PAGEABLE_IIDS[0],
                    &mut r
                ),
                object::S_OK
            );
            let destination = title_texture(r).map(|(_, base, extent)| (base, extent));
            assert_eq!(destination, supported.then_some((at, bytes)));
            assert_eq!(
                untileable(r).is_none(),
                supported,
                "asked for what can be landed"
            );
            assert_eq!(resource_release(r), 0);
        }
    }

    #[test]
    fn a8_unorm_is_not_in_the_r8_typeless_family() {
        // DXGI_FORMAT values: 60 R8_TYPELESS, 61 R8_UNORM, 62 R8_UINT,
        // 63 R8_SNORM, 64 R8_SINT, 65 A8_UNORM. The R8 typeless family is
        // 60..=64; A8_UNORM has no typeless family and cannot be cast to R8,
        // so it must stand alone rather than fold into R8_TYPELESS.
        assert_eq!(family(60), 60);
        for f in 61..=64 {
            assert_eq!(family(f), 60);
        }
        assert_eq!(family(65), 65);
        // Boundaries: 59 belongs to the preceding family, 66 is unmapped.
        assert_eq!(family(59), 53);
        assert_eq!(family(66), 66);
    }

    type Release = extern "system" fn(This) -> u32;
    type Map = extern "system" fn(This, u32, *const c_void, *mut *mut u8) -> HRESULT;
    type Address = extern "system" fn(This) -> u64;

    const PROPERTIES: HeapProperties = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 0,
        visible_nodes: 0,
    };

    fn buffer(width: u64) -> ResourceDesc {
        ResourceDesc {
            dimension: BUFFER,
            alignment: 0,
            width,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 0,
            sample_count: 1,
            sample_quality: 0,
            layout: 1,
            flags: 0,
        }
    }

    fn texture(width: u64, height: u32, format: u32, mips: u16) -> ResourceDesc {
        ResourceDesc {
            dimension: 3,
            width,
            height,
            format,
            mip_levels: mips,
            layout: 0,
            ..buffer(0)
        }
    }

    fn heap(size: u64) -> This {
        let desc = HeapDesc {
            size,
            properties: PROPERTIES,
            alignment: 0,
            flags: 0,
        };
        let mut heap = std::ptr::null();
        assert_eq!(
            create_heap(std::ptr::null(), &desc, &HEAP_IIDS[0], &mut heap),
            S_OK
        );
        heap
    }

    #[test]
    fn heaps_are_zeroed_aligned_memory() {
        let heap = heap(1 << 20);
        // SAFETY: a heap we just made.
        let memory = unsafe { &(*heap.cast::<Heap>()).memory };
        assert_eq!(memory.ptr.as_ptr() as u64 % KIB_64, 0);
        let mut back = std::mem::MaybeUninit::<HeapDesc>::uninit();
        slot::<extern "system" fn(This, *mut HeapDesc)>(heap, 0x40)(heap, back.as_mut_ptr());
        // SAFETY: written above.
        assert_eq!(unsafe { back.assume_init() }.size, 1 << 20);
        assert_eq!(slot::<Release>(heap, 0x10)(heap), 0);

        let bad = HeapDesc {
            size: 1 << 20,
            properties: PROPERTIES,
            alignment: 3,
            flags: 0,
        };
        let mut out = std::ptr::null();
        assert_eq!(
            create_heap(std::ptr::null(), &bad, &HEAP_IIDS[0], &mut out),
            E_INVALIDARG
        );
    }

    #[test]
    fn device_setup_heap_properties_and_resources_at_addresses() {
        let device = crate::device::device();
        // GetCustomHeapProperties (0xd0): the struct comes back through the
        // hidden first argument, which is also returned.
        type Custom =
            extern "system" fn(*mut HeapProperties, This, u32, u32) -> *mut HeapProperties;
        let mut p = PROPERTIES;
        let back = slot::<Custom>(device, 0xd0)(&mut p, device, 1, 2);
        assert_eq!(back, &raw mut p);
        assert_eq!(
            (
                p.kind,
                p.cpu_pages,
                p.pool,
                p.creation_nodes,
                p.visible_nodes
            ),
            (4, 3, 1, 1, 1),
            "upload: custom, write-back, L0"
        );
        slot::<Custom>(device, 0xd0)(&mut p, device, 1, 1);
        assert_eq!(p.cpu_pages, 1, "default: not CPU-visible");

        // 0x428: a buffer over memory the title owns, as the title asks.
        type At = extern "system" fn(
            This,
            u64,
            *const ResourceDesc,
            u32,
            *const c_void,
            *const Iid,
            *mut This,
        ) -> HRESULT;
        let memory = vec![0u8; 0x1_0000];
        let address = memory.as_ptr() as u64;
        let mut r = std::ptr::null();
        let create = slot::<At>(device, 0x428);
        let desc = buffer(0x1_0000);
        let null = std::ptr::null();
        assert_eq!(
            create(
                device,
                address,
                &desc,
                u32::MAX,
                null,
                &RESOURCE_IIDS[0],
                &mut r
            ),
            0
        );
        assert_eq!(slot::<Address>(r, 0x58)(r), address);
        assert_eq!(slot::<Release>(r, 0x10)(r), 0);
        // The title's memory is still there after the release.
        assert_eq!(memory[0xffff], 0);
        assert_ne!(
            create(device, 0, &desc, u32::MAX, null, &RESOURCE_IIDS[0], &mut r),
            0
        );
    }

    #[test]
    fn sizes_cover_every_mip() {
        let size = |d: &ResourceDesc| footprint(d).map(|i| i.size);
        assert_eq!(size(&buffer(256)), Some(KIB_64));
        // Textures take their console layout and its alignment (4 KiB
        // standard swizzle when the description leaves it to the library):
        // 512x512 BC7 with 10 mips is 0x56000 bytes, 4 KiB aligned, as on
        // the console.
        let layout = |d: &ResourceDesc| texture_layout(d).unwrap().size;
        let rgba = texture(256, 256, 28, 0);
        assert_eq!(size(&rgba), Some(layout(&rgba).next_multiple_of(4096)));
        let bc7 = footprint(&texture(512, 512, 98, 10));
        let console = AllocationInfo {
            size: 0x56000,
            alignment: 0x1000,
        };
        assert_eq!(bc7, Some(console));
        assert!(layout(&rgba) >= 4 * (256 * 256 * 4) / 3, "every mip");
        // BC1 is 8 bytes per 4x4 block: 1024x1024, one mip = 512 KiB.
        assert_eq!(size(&texture(1024, 1024, 71, 1)), Some(512 << 10));
        assert_eq!(size(&texture(16, 16, 66, 1)), None, "1-bit format");
        // Linear layout (1) and an explicit mode (64 KiB display, 0x10a).
        let linear = ResourceDesc {
            layout: 1,
            ..texture(100, 60, 28, 1)
        };
        assert_eq!(
            texture_layout(&linear).unwrap().planes[0]
                .layout
                .desc
                .swizzle
                .0,
            0
        );
        let display = ResourceDesc {
            layout: 0x10a,
            ..texture(100, 60, 28, 1)
        };
        assert_eq!(
            texture_layout(&display).unwrap().planes[0]
                .layout
                .desc
                .swizzle
                .0,
            10
        );

        let mut info = AllocationInfo {
            size: 0,
            alignment: 0,
        };
        let descs = [buffer(100), texture(256, 256, 28, 0)];
        allocation_info(&mut info, std::ptr::null(), 0, 2, descs.as_ptr());
        assert_eq!(
            info,
            AllocationInfo {
                size: KIB_64 + size(&descs[1]).unwrap(),
                alignment: KIB_64
            }
        );
        allocation_info(&mut info, std::ptr::null(), 0, 1, &texture(1, 1, 999, 1));
        assert_eq!(info.size, u64::MAX);
    }

    #[test]
    fn upload_footprints_follow_the_pc_rules() {
        let null = std::ptr::null();
        let mut layouts = [NO_FOOTPRINT; 2];
        let (mut rows, mut sizes, mut total) = ([0; 2], [0; 2], 0);
        let mut footprints = |desc: &ResourceDesc, first, count| {
            let (l, r, s) = (layouts.as_mut_ptr(), rows.as_mut_ptr(), sizes.as_mut_ptr());
            copyable_footprints(null, desc, first, count, 0, l, r, s, &mut total);
            (layouts, rows, sizes, total)
        };
        // 100x60 RGBA8, 2 mips: 400-byte rows pitched to 512.
        let (l, r, s, t) = footprints(&texture(100, 60, 28, 2), 0, 2);
        assert_eq!((l[0].row_pitch, r[0], s[0]), (512, 60, 400));
        // Mip 1 (50x30, 200-byte rows) starts after 59 pitched rows and one
        // packed row, rounded up to 512.
        assert_eq!(l[1].offset, (512 * 59 + 400u64).next_multiple_of(512));
        assert_eq!((l[1].width, l[1].height, r[1]), (50, 30, 30));
        assert_eq!(t, l[1].offset + 256 * 29 + 200);
        // BC1: rows of 4x4 blocks, 8 bytes each.
        let (_, r, s, _) = footprints(&texture(64, 64, 71, 1), 0, 1);
        assert_eq!((r[0], s[0]), (16, 128));
        let (_, _, _, t) = footprints(&texture(64, 64, 71, 1), 1, 1);
        assert_eq!(t, u64::MAX, "no second subresource");
    }

    #[test]
    fn depth_stencil_footprints_follow_the_pc_plane_order() {
        // Native D3D12 reports the same layout for both depth/stencil families
        // and their view formats. Mips vary fastest, then array slices, then planes.
        let expected = [
            (512, 39, 16, 8),
            (4_608, 39, 8, 4),
            (6_656, 39, 16, 8),
            (10_752, 39, 8, 4),
            (12_800, 60, 16, 8),
            (16_896, 60, 8, 4),
            (18_944, 60, 16, 8),
            (23_040, 60, 8, 4),
        ];
        for format in (19..=22).chain(44..=47) {
            let desc = ResourceDesc {
                depth_or_array_size: 2,
                ..texture(16, 8, format, 2)
            };
            let mut layouts = [NO_FOOTPRINT; 8];
            let (mut rows, mut sizes, mut total) = ([0; 8], [0; 8], 0);
            copyable_footprints(
                std::ptr::null(),
                &desc,
                0,
                8,
                512,
                layouts.as_mut_ptr(),
                rows.as_mut_ptr(),
                sizes.as_mut_ptr(),
                &mut total,
            );

            assert_eq!(
                layouts.map(|l| (l.offset, l.format, l.width, l.height)),
                expected,
                "format {format}"
            );
            assert!(
                layouts.iter().all(|l| l.depth == 1 && l.row_pitch == 512),
                "format {format}"
            );
            assert_eq!(rows, [8, 4, 8, 4, 8, 4, 8, 4], "format {format}");
            assert_eq!(sizes, [64, 32, 64, 32, 16, 8, 16, 8], "format {format}");
            assert_eq!(total, 24_072, "format {format}");
            assert!(subresource(&desc, 8).is_none(), "format {format}");
        }
    }

    /// A 4x4 texture filled from a title buffer through our list and queue,
    /// then read back from the host GPU.
    #[cfg(windows)]
    #[test]
    fn buffer_data_reaches_the_host_texture() {
        use windows::Win32::Graphics::Direct3D12::*;
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let null = std::ptr::null();
        let iid = &RESOURCE_IIDS[0];
        const COPY_DEST: u32 = 0x400;
        let (mut image, mut source) = (null, null);
        let rgba = texture(4, 4, 28, 1);
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &rgba,
                COPY_DEST,
                null.cast(),
                iid,
                &mut image
            ),
            S_OK
        );
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &buffer(1024),
                0,
                null.cast(),
                iid,
                &mut source
            ),
            S_OK
        );
        let (data, _) = buffer_bytes(source).unwrap();
        // SAFETY: the buffer holds 1024 bytes.
        let bytes = unsafe { std::slice::from_raw_parts_mut(data, 1024) };
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = (i % 251) as u8;
        }

        let queue_iid = guid(
            0x0ec870a6,
            0x5d7e,
            0x4c22,
            [0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16, 0xed],
        );
        let allocator_iid = guid(
            0x6102dee4,
            0xaf59,
            0x4b09,
            [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24],
        );
        let list_iid = guid(
            0x5b160d0f,
            0xac1b,
            0x4185,
            [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55],
        );
        let (mut queue, mut allocator, mut list) = (null, null, null);
        let queue_desc = [0u32; 4];
        assert_eq!(
            crate::queue::create(null, queue_desc.as_ptr().cast(), &queue_iid, &mut queue),
            S_OK
        );
        assert_eq!(
            crate::list::create_allocator(null, 0, &allocator_iid, &mut allocator),
            S_OK
        );
        assert_eq!(
            crate::list::create_list(null, 0, 0, allocator, null, &list_iid, &mut list),
            S_OK
        );

        #[repr(C)]
        struct Location {
            resource: This,
            kind: u32,
            footprint: PlacedFootprint,
        }
        let rows = PlacedFootprint {
            offset: 0,
            format: 28,
            width: 4,
            height: 4,
            depth: 1,
            row_pitch: 256,
        };
        let to = Location {
            resource: image,
            kind: 0,
            footprint: PlacedFootprint { offset: 0, ..rows },
        };
        let from = Location {
            resource: source,
            kind: 1,
            footprint: rows,
        };
        type Copy =
            extern "system" fn(This, *const Location, u32, u32, u32, *const Location, *const u8);
        slot::<Copy>(list, 0x80)(list, &to, 0, 0, 0, &from, null.cast());
        slot::<extern "system" fn(This) -> HRESULT>(list, 0x48)(list);
        slot::<extern "system" fn(This, u32, *const This)>(queue, 0x50)(queue, 1, &list);

        // Read the host texture back into a readback buffer.
        let readback_heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let readback_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 1024,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut readback: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a readback buffer.
        unsafe {
            host.device
                .CreateCommittedResource(
                    &readback_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &readback_desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut readback,
                )
                .unwrap();
        }
        let readback = readback.unwrap();
        let host_image = host_resource(image).unwrap();
        let back = host.new_list().unwrap();
        let (_, before) = host_transition(image, 0x800).unwrap();
        // The upload list holds the texture until it is reset.
        assert!(std::sync::Arc::strong_count(&host_copy(image).unwrap()) > 2);
        use windows::core::Interface;
        let out_to = Location {
            resource: readback.as_raw().cast_const().cast(),
            kind: 1,
            footprint: rows,
        };
        let out_from = Location {
            resource: host_image.as_raw().cast_const().cast(),
            kind: 0,
            footprint: to.footprint,
        };
        // SAFETY: an open list, live resources, locations in the host layout.
        unsafe {
            back.list.ResourceBarrier(&[crate::host::transition(
                host_image,
                D3D12_RESOURCE_STATES(before as i32),
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            back.list.CopyTextureRegion(
                (&raw const out_to).cast(),
                0,
                0,
                0,
                (&raw const out_from).cast(),
                None,
            );
        }
        back.close();
        host.execute(&[&back]);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the copy finished (execute waits); the buffer is 1024 bytes.
        let read = unsafe {
            readback
                .Map(
                    0,
                    Some(&D3D12_RANGE {
                        Begin: 0,
                        End: 1024,
                    }),
                    Some(&mut mapped),
                )
                .unwrap();
            std::slice::from_raw_parts(mapped.cast::<u8>(), 1024)
        };
        for row in 0..4 {
            let at = row * 256;
            assert_eq!(read[at..at + 16], bytes[at..at + 16], "row {row}");
        }
    }

    /// A 16-bit depth texture the title also asks unordered access for gets
    /// a colour twin, and the host copies one into the other, both ways: a
    /// pattern put into the twin is copied to the depth texture, the twin
    /// is overwritten with zeros, and the pattern comes back from the depth
    /// texture. A copy the host does not allow ends the test (with the
    /// debug layer's message under `VICTORY_D3D12_DEBUG=1` in a diagnostics
    /// build).
    #[cfg(windows)]
    #[test]
    fn a_depth_texture_and_its_twin_copy_into_each_other() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let null = std::ptr::null();
        const DEPTH_WRITE: u32 = 0x10;
        let desc = ResourceDesc {
            flags: 6,
            ..texture(4, 4, 55, 1)
        };
        let mut depth = null;
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &desc,
                DEPTH_WRITE,
                null.cast(),
                &RESOURCE_IIDS[0],
                &mut depth
            ),
            S_OK
        );
        let host_depth = host_resource(depth).unwrap();
        let Some(twin) = twin_resource(depth) else {
            return; // twins are turned off
        };
        // SAFETY: live resources.
        let (d, t) = unsafe { (host_depth.GetDesc(), twin.GetDesc()) };
        // Both R16 typeless: one a depth texture, one with unordered access.
        assert_eq!((d.Format.0, d.Flags.0), (53, 2));
        assert_eq!((t.Format.0, t.Flags.0), (53, 4));

        // Four rows of four 16-bit texels, 256 bytes apart as copies place
        // them: the pattern, then as many zeros.
        let mut pattern = vec![0u8; 1024];
        for row in 0..4 {
            for b in 0..8 {
                pattern[row * 256 + b] = (1 + row * 8 + b) as u8;
            }
        }
        let (upload, data) = host.upload_buffer(2048).unwrap();
        // SAFETY: the buffer's mapping, 2048 bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(pattern.as_ptr(), data, 1024);
            std::ptr::write_bytes(data.add(1024), 0, 1024);
        }
        let readback_heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let readback_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 1024,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut readback: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a readback buffer.
        unsafe {
            host.device
                .CreateCommittedResource(
                    &readback_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &readback_desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut readback,
                )
                .unwrap();
        }
        let readback = readback.unwrap();

        // A texture's one subresource; the four rows of a buffer at `offset`.
        let whole = |texture: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: 0,
            },
        };
        let rows = |buffer: &ID3D12Resource, offset: u64| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: offset,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: DXGI_FORMAT(53),
                        Width: 4,
                        Height: 4,
                        Depth: 1,
                        RowPitch: 256,
                    },
                },
            },
        };
        let (written, tested, source, dest) = (
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let moved = crate::host::transition;
        let list = host.new_list().unwrap();
        // SAFETY: an open list and live resources; the two textures are one
        // size in one format family.
        unsafe {
            let l = &list.list;
            // The pattern into the twin, the twin into the depth texture.
            l.ResourceBarrier(&[moved(twin, written, dest), moved(host_depth, tested, dest)]);
            l.CopyTextureRegion(&whole(twin), 0, 0, 0, &rows(&upload, 0), None);
            l.ResourceBarrier(&[moved(twin, dest, source)]);
            l.CopyResource(host_depth, twin);
            // Zeros over the twin, then the depth texture back into it.
            l.ResourceBarrier(&[moved(twin, source, dest)]);
            l.CopyTextureRegion(&whole(twin), 0, 0, 0, &rows(&upload, 1024), None);
            l.ResourceBarrier(&[moved(host_depth, dest, source)]);
            l.CopyResource(twin, host_depth);
            // The twin read back; both textures to the states they had.
            l.ResourceBarrier(&[moved(twin, dest, source)]);
            l.CopyTextureRegion(&rows(&readback, 0), 0, 0, 0, &whole(twin), None);
            l.ResourceBarrier(&[
                moved(twin, source, written),
                moved(host_depth, source, tested),
            ]);
        }
        list.close();
        host.execute(&[&list]);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the copies finished (execute waits); the buffer is 1024 bytes.
        let read = unsafe {
            readback
                .Map(
                    0,
                    Some(&D3D12_RANGE {
                        Begin: 0,
                        End: 1024,
                    }),
                    Some(&mut mapped),
                )
                .unwrap();
            std::slice::from_raw_parts(mapped.cast::<u8>(), 1024)
        };
        for row in 0..4 {
            let at = row * 256;
            assert_eq!(read[at..at + 8], pattern[at..at + 8], "row {row}");
        }
    }

    /// A depth texture with a stencil plane that the title also asks
    /// unordered access for gets a twin of the stencil plane, and what
    /// shaders write there is in the stencil plane once the list is closed:
    /// a pattern put into the twin is read back from the plane.
    #[cfg(windows)]
    #[test]
    fn a_stencil_planes_twin_reaches_the_plane() {
        use std::sync::atomic::Ordering::Relaxed;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let null = std::ptr::null();
        const DEPTH_WRITE: u32 = 0x10;
        let desc = ResourceDesc {
            flags: 6,
            ..texture(4, 4, 45, 1)
        };
        let mut depth = null;
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &desc,
                DEPTH_WRITE,
                null.cast(),
                &RESOURCE_IIDS[0],
                &mut depth
            ),
            S_OK
        );
        let host_depth = host_resource(depth).unwrap();
        let Some(twin) = twin_resource(depth) else {
            return; // twins are turned off
        };
        // SAFETY: live resources.
        let (d, t) = unsafe { (host_depth.GetDesc(), twin.GetDesc()) };
        // R24G8 typeless with depth, R8 typeless with unordered access.
        assert_eq!((d.Format.0, d.Flags.0), (44, 2));
        assert_eq!((t.Format.0, t.Flags.0), (60, 4));

        // Four rows of four texels, 256 bytes apart as copies place them.
        let mut pattern = vec![0u8; 1024];
        for row in 0..4 {
            for b in 0..4 {
                pattern[row * 256 + b] = (1 + row * 4 + b) as u8;
            }
        }
        let (upload, data) = host.upload_buffer(1024).unwrap();
        // SAFETY: the buffer's mapping, 1024 bytes.
        unsafe { std::ptr::copy_nonoverlapping(pattern.as_ptr(), data, 1024) };
        let readback_heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let readback_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            // Room for the rows as the host places them (512 bytes apart
            // for the stencil plane on NVIDIA, not 256).
            Width: 4096,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut readback: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a readback buffer.
        unsafe {
            host.device
                .CreateCommittedResource(
                    &readback_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &readback_desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut readback,
                )
                .unwrap();
        }
        let readback = readback.unwrap();
        // How the host lays the stencil plane (subresource 1) out in a buffer.
        let mut plane = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        // SAFETY: a plain query writing one footprint.
        unsafe {
            host.device
                .GetCopyableFootprints(&d, 1, 1, 0, Some(&mut plane), None, None, None);
        }
        let pattern_rows = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: 0,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: DXGI_FORMAT(60),
                Width: 4,
                Height: 4,
                Depth: 1,
                RowPitch: 256,
            },
        };

        // A subresource of a texture; rows of a buffer.
        let whole = |texture: &ID3D12Resource, index: u32| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: index,
            },
        };
        let rows = |buffer: &ID3D12Resource, placed: D3D12_PLACED_SUBRESOURCE_FOOTPRINT| {
            D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above.
                pResource: unsafe { std::mem::transmute_copy(buffer) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: placed,
                },
            }
        };
        let (written, source, dest) = (
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let moved = crate::host::transition;

        // The pattern into the twin, where a shader would write it.
        let fill = host.new_list().unwrap();
        // SAFETY: an open list and live resources.
        unsafe {
            let l = &fill.list;
            l.ResourceBarrier(&[moved(twin, written, dest)]);
            l.CopyTextureRegion(&whole(twin, 0), 0, 0, 0, &rows(&upload, pattern_rows), None);
            l.ResourceBarrier(&[moved(twin, dest, written)]);
        }
        fill.close();
        host.execute(&[&fill]);

        // A list in which a shader writes the twin: closing it copies the
        // twin into the stencil plane.
        let list = host.new_list().unwrap();
        assert!(list.twin_use(depth, true, true));
        list.twins_written();
        list.close();
        host.execute(&[&list]);

        // The stencil plane read back from the state the list left it in.
        let state = host_copy(depth).unwrap().state.load(Relaxed);
        let state = D3D12_RESOURCE_STATES(state as i32);
        let back = host.new_list().unwrap();
        // SAFETY: an open list and live resources; a whole subresource.
        unsafe {
            let l = &back.list;
            l.ResourceBarrier(&[moved(host_depth, state, source)]);
            let (to, from) = (rows(&readback, plane), whole(host_depth, 1));
            l.CopyTextureRegion(&to, 0, 0, 0, &from, None);
            l.ResourceBarrier(&[moved(host_depth, source, state)]);
        }
        back.close();
        host.execute(&[&back]);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the copies finished (execute waits); the buffer is 4096 bytes.
        let read = unsafe {
            readback
                .Map(
                    0,
                    Some(&D3D12_RANGE {
                        Begin: 0,
                        End: 4096,
                    }),
                    Some(&mut mapped),
                )
                .unwrap();
            std::slice::from_raw_parts(mapped.cast::<u8>(), 4096)
        };
        let pitch = plane.Footprint.RowPitch as usize;
        for row in 0..4 {
            let (at, from) = (row * pitch, row * 256);
            assert_eq!(read[at..at + 4], pattern[from..from + 4], "row {row}");
        }
    }

    /// The depth plane of a depth-stencil texture is drawn from the plane's
    /// twin when the list that wrote the twin closes: class numbers are put
    /// into the twin of a texture in the console's 16-bit depth-stencil
    /// format, and draws with the depth test "equal" at the depth the
    /// title's lighting computes for a class (the number times the float
    /// nearest 1/65535) then cover the texels of that class and no other.
    #[cfg(windows)]
    #[test]
    fn a_depth_planes_twin_is_drawn_into_the_plane() {
        use std::sync::atomic::Ordering::Relaxed;
        use windows::Win32::Foundation::RECT;
        use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
        use windows::core::s;
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let null = std::ptr::null();
        const DEPTH_WRITE: u32 = 0x10;
        let desc = ResourceDesc {
            flags: 6,
            ..texture(4, 4, 118, 1)
        };
        let mut depth = null;
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &desc,
                DEPTH_WRITE,
                null.cast(),
                &RESOURCE_IIDS[0],
                &mut depth
            ),
            S_OK
        );
        let host_depth = host_resource(depth).unwrap();
        let Some(plane) = twin_plane_resource(depth) else {
            return; // these twins are turned off
        };
        // SAFETY: live resources.
        let (d, t) = unsafe { (host_depth.GetDesc(), plane.GetDesc()) };
        // R24G8 typeless with depth, R16 typeless with unordered access.
        assert_eq!((d.Format.0, d.Flags.0), (44, 2));
        assert_eq!((t.Format.0, t.Flags.0), (53, 4));

        // Four rows of four class numbers (16 bits each), 256 bytes apart
        // as copies place them. 128 and 129 are the classes whose 24-bit
        // depth lies nearest a half step.
        const CLASSES: [u16; 16] = [
            8, 65, 128, 129, 65, 8, 129, 128, 0, 255, 65, 64, 129, 130, 8, 65,
        ];
        let mut pattern = vec![0u8; 1024];
        for (i, class) in CLASSES.into_iter().enumerate() {
            let at = i / 4 * 256 + i % 4 * 2;
            pattern[at..at + 2].copy_from_slice(&class.to_le_bytes());
        }
        let (upload, data) = host.upload_buffer(1024).unwrap();
        // SAFETY: the buffer's mapping, 1024 bytes.
        unsafe { std::ptr::copy_nonoverlapping(pattern.as_ptr(), data, 1024) };
        let buffer = |kind: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES| {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: kind,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 1024,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let mut made: Option<ID3D12Resource> = None;
            // SAFETY: plain creation of a buffer.
            unsafe {
                host.device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        state,
                        None,
                        &mut made,
                    )
                    .unwrap();
            }
            made.unwrap()
        };
        let readback = buffer(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        // The colour target the draws cover: 4x4, 8 bits a texel.
        let target = {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 4,
                Height: 4,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT(61),
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                ..Default::default()
            };
            let mut made: Option<ID3D12Resource> = None;
            // SAFETY: plain creation of a texture.
            unsafe {
                host.device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        D3D12_RESOURCE_STATE_RENDER_TARGET,
                        None,
                        &mut made,
                    )
                    .unwrap();
            }
            made.unwrap()
        };
        let rows_of = |format: i32| D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: 0,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: DXGI_FORMAT(format),
                Width: 4,
                Height: 4,
                Depth: 1,
                RowPitch: 256,
            },
        };
        // A texture's one subresource; rows of a buffer.
        let whole = |texture: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: 0,
            },
        };
        let rows = |buffer: &ID3D12Resource, placed: D3D12_PLACED_SUBRESOURCE_FOOTPRINT| {
            D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above.
                pResource: unsafe { std::mem::transmute_copy(buffer) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: placed,
                },
            }
        };
        let (written, source, dest, tested, drawn) = (
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        );
        let moved = crate::host::transition;

        // The class numbers into the twin, where a shader would write them.
        let fill = host.new_list().unwrap();
        // SAFETY: an open list and live resources.
        unsafe {
            let l = &fill.list;
            l.ResourceBarrier(&[moved(plane, written, dest)]);
            l.CopyTextureRegion(&whole(plane), 0, 0, 0, &rows(&upload, rows_of(53)), None);
            l.ResourceBarrier(&[moved(plane, dest, written)]);
        }
        fill.close();
        host.execute(&[&fill]);

        // A list in which a shader writes the twins: closing it draws the
        // depth plane's twin into the plane.
        let list = host.new_list().unwrap();
        assert!(list.twin_use(depth, true, true));
        list.twins_written();
        list.close();
        host.execute(&[&list]);

        // The draws: a triangle over the target at the depth of a class,
        // as the title's lighting places its rectangles.
        const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants = 1, b0)"
cbuffer Drawn : register(b0) { uint number; };
[RootSignature(RS)]
float4 corner(uint i : SV_VertexID) : SV_Position {
    float z = float(number) * asfloat(0x37800080);
    return float4(float(i & 1) * 4.0 - 1.0, float(i >> 1) * 4.0 - 1.0, z, 1.0);
}
float4 lit() : SV_Target { return 1.0; }
"#;
        let vs = crate::host::compile(SOURCE, s!("corner"), s!("vs_5_1")).unwrap();
        let ps = crate::host::compile(SOURCE, s!("lit"), s!("ps_5_1")).unwrap();
        let code = |bytes: &[u8]| D3D12_SHADER_BYTECODE {
            pShaderBytecode: bytes.as_ptr().cast(),
            BytecodeLength: bytes.len(),
        };
        let mut blend = D3D12_BLEND_DESC::default();
        blend.RenderTarget[0].RenderTargetWriteMask = 0xf;
        let mut formats = [DXGI_FORMAT(0); 8];
        formats[0] = DXGI_FORMAT(61);
        // SAFETY: plain creation; the description points at live data.
        let (signature, pipeline) = unsafe {
            let signature: ID3D12RootSignature =
                host.device.CreateRootSignature(0, &vs[..]).unwrap();
            let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&signature),
                VS: code(&vs[..]),
                PS: code(&ps[..]),
                BlendState: blend,
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
                // As the title's lighting: test "equal", nothing written.
                DepthStencilState: D3D12_DEPTH_STENCIL_DESC {
                    DepthEnable: true.into(),
                    DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ZERO,
                    DepthFunc: D3D12_COMPARISON_FUNC_EQUAL,
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 1,
                RTVFormats: formats,
                DSVFormat: DXGI_FORMAT(45),
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                ..Default::default()
            };
            let pipeline: ID3D12PipelineState =
                host.device.CreateGraphicsPipelineState(&desc).unwrap();
            (signature, pipeline)
        };
        let state = host_copy(depth).unwrap().state.load(Relaxed);
        let state = D3D12_RESOURCE_STATES(state as i32);
        let colour = host.rtv(Some(&target), None).unwrap();
        let depth_view = host
            .dsv(
                host_depth,
                Some(&D3D12_DEPTH_STENCIL_VIEW_DESC {
                    Format: DXGI_FORMAT(45),
                    ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D,
                    ..Default::default()
                }),
            )
            .unwrap();
        let back = host.new_list().unwrap();
        // SAFETY: an open list and live resources and views.
        unsafe {
            let l = &back.list;
            if state != tested {
                l.ResourceBarrier(&[moved(host_depth, state, tested)]);
            }
            l.ClearRenderTargetView(colour.handle, &[0.0; 4], None);
            l.SetGraphicsRootSignature(&signature);
            l.SetPipelineState(&pipeline);
            l.OMSetRenderTargets(1, Some(&colour.handle), false, Some(&depth_view.handle));
            l.RSSetViewports(&[D3D12_VIEWPORT {
                TopLeftX: 0.0,
                TopLeftY: 0.0,
                Width: 4.0,
                Height: 4.0,
                MinDepth: 0.0,
                MaxDepth: 1.0,
            }]);
            l.RSSetScissorRects(&[RECT {
                left: 0,
                top: 0,
                right: 4,
                bottom: 4,
            }]);
            l.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(4));
            // Classes 65 and 129 are drawn; the others are not.
            for class in [65u32, 129] {
                l.SetGraphicsRoot32BitConstant(0, class, 0);
                l.DrawInstanced(3, 1, 0, 0);
            }
            l.ResourceBarrier(&[moved(&target, drawn, source)]);
            let (to, from) = (rows(&readback, rows_of(61)), whole(&target));
            l.CopyTextureRegion(&to, 0, 0, 0, &from, None);
        }
        back.close();
        host.execute(&[&back]);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the copy finished (execute waits); the buffer is 1024 bytes.
        let read = unsafe {
            readback
                .Map(
                    0,
                    Some(&D3D12_RANGE {
                        Begin: 0,
                        End: 1024,
                    }),
                    Some(&mut mapped),
                )
                .unwrap();
            std::slice::from_raw_parts(mapped.cast::<u8>(), 1024)
        };
        for (i, class) in CLASSES.into_iter().enumerate() {
            let covered = read[i / 4 * 256 + i % 4] != 0;
            let drawn = matches!(class, 65 | 129);
            assert_eq!(covered, drawn, "texel {i}, class {class}");
        }
    }

    #[test]
    fn committed_and_placed_resources_map_at_their_gpu_address() {
        let null = std::ptr::null();
        let mut committed = null;
        let hr = create_committed(
            null,
            &PROPERTIES,
            0,
            &buffer(256),
            0,
            null.cast(),
            &RESOURCE_IIDS[0],
            &mut committed,
        );
        assert_eq!(hr, S_OK);
        let mut data = std::ptr::null_mut();
        assert_eq!(
            slot::<Map>(committed, 0x40)(committed, 0, null.cast(), &mut data),
            S_OK
        );
        assert_eq!(slot::<Address>(committed, 0x58)(committed), data as u64);
        // SAFETY: the buffer is at least 256 zeroed bytes.
        assert_eq!(unsafe { *data.add(255) }, 0);
        assert_eq!(slot::<Release>(committed, 0x10)(committed), 0);

        let heap = heap(4 * KIB_64);
        let place = |offset, desc: &ResourceDesc, out: &mut This| {
            create_placed(
                null,
                heap,
                offset,
                desc,
                0,
                null.cast(),
                &RESOURCE_IIDS[0],
                out,
            )
        };
        let mut placed = null;
        assert_eq!(place(KIB_64, &buffer(KIB_64), &mut placed), S_OK);
        // SAFETY: a heap we made.
        let base = unsafe { (*heap.cast::<Heap>()).memory.ptr.as_ptr() } as u64;
        assert_eq!(slot::<Address>(placed, 0x58)(placed), base + KIB_64);
        let mut other = null;
        assert_eq!(
            place(4 * KIB_64, &buffer(1), &mut other),
            E_INVALIDARG,
            "past the end"
        );
        assert_eq!(
            place(100, &buffer(1), &mut other),
            E_INVALIDARG,
            "misaligned"
        );
        // The resource keeps the heap alive.
        assert_eq!(slot::<Release>(heap, 0x10)(heap), 1);
        assert_eq!(slot::<Release>(placed, 0x10)(placed), 0);
    }

    #[test]
    fn texture_floor_scales_with_vram_budget() {
        const GIB: u64 = 1 << 30;
        assert_eq!(texture_floor_bytes(None), 2 * GIB);
        assert_eq!(texture_floor_bytes(Some(4 * GIB)), GIB);
        assert_eq!(texture_floor_bytes(Some(6 * GIB)), 6 * GIB / 4);
        assert_eq!(texture_floor_bytes(Some(8 * GIB)), 2 * GIB);
        assert_eq!(texture_floor_bytes(Some(12 * GIB)), 2 * GIB);
        assert_eq!(texture_floor_bytes(Some(24 * GIB)), 2 * GIB);
        assert_eq!(texture_floor_bytes(Some(32 * GIB)), 2 * GIB);
    }

    #[cfg(windows)]
    #[test]
    fn placed_lookup_checks_the_description_on_cached_address_hits() {
        let backing = Box::leak(Box::new([0u8; 4096]));
        let address = backing.as_ptr() as u64;
        let mut desc = [3, 0, 0, 0, 16, 0, 16, 0x1_0001, 42, 1, 0, 0, 4, 0];
        let first = texture_at(address, &desc).unwrap();
        assert_eq!(texture_at(address, &desc), Some(first));
        desc[4] = 8;
        assert_ne!(texture_at(address, &desc).unwrap(), first);
        desc[4] = 16;
        assert_eq!(texture_at(address, &desc), Some(first));
        assert!(texture_at(0, &desc).is_none());
    }

    /// A placed texture viewed from a later level has a host copy of that
    /// and the smaller levels; a view from an earlier one gets another.
    #[cfg(windows)]
    #[test]
    fn a_placed_texture_is_kept_from_the_level_viewed() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        if crate::host::host().is_none() || !held_only() {
            return;
        }
        // 256x256 BC7, nine levels, 4 KiB blocks.
        let desc = [3u32, 0, 0, 0, 256, 0, 256, 0x9_0001, 98, 1, 0, 0x105, 0, 0];
        let whole = placed_bytes(&desc).unwrap();
        let part = placed_bytes_from(&desc, 2).unwrap();
        assert!(part * 8 < whole, "{part} of {whole}");
        assert_eq!(placed_bytes_from(&desc, 0), Some(whole));
        // SAFETY: memory of our own that stays.
        let at = unsafe { VirtualAlloc(std::ptr::null(), whole as usize, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        let texture = texture_at(at as u64, &desc).unwrap();
        want_level(texture, 2);
        let copy = host_copy(texture).unwrap();
        // SAFETY: a live texture.
        let d = unsafe { copy.texture.GetDesc() };
        assert_eq!((copy.base, d.Width, d.Height, d.MipLevels), (2, 64, 64, 7));
        want_level(texture, 5);
        assert_eq!(host_copy(texture).unwrap().serial, copy.serial);
        want_level(texture, 0);
        let more = host_copy(texture).unwrap();
        // SAFETY: as above.
        let d = unsafe { more.texture.GetDesc() };
        assert_eq!((more.base, d.Width, d.MipLevels), (0, 256, 9));
        assert!(more.serial != copy.serial && more.grown.load(std::sync::atomic::Ordering::Relaxed));
    }

    /// The filler words of a placed texture's description change neither
    /// its size nor what is remembered of it.
    #[cfg(windows)]
    #[test]
    fn placed_sizes_leave_out_the_filler() {
        let desc = [3u32, 0, 0, 0, 256, 0, 256, 0x9_0001, 98, 1, 0, 0x105, 0, 0];
        let mut junk = desc;
        junk[1] = 0xdead_beef;
        junk[13] = 0x1234_5678;
        assert_eq!(without_filler(&junk), desc);
        assert_eq!(placed_bytes_from(&desc, 0), placed_bytes(&desc));
        for first in [0, 2] {
            assert_eq!(placed_bytes_from(&junk, first), placed_bytes_from(&desc, first));
        }
        let known = PLACED_SIZES.with(|k| k.borrow().len());
        for first in [0, 2] {
            assert!(placed_bytes_from(&junk, first).is_some());
        }
        assert_eq!(PLACED_SIZES.with(|k| k.borrow().len()), known);
    }

    #[cfg(all(windows, feature = "diagnostics"))]
    #[test]
    fn placed_twins_stop_at_the_cap() {
        assert!(twin_room(0));
        assert!(twin_room(65_535));
        assert!(!twin_room(65_536));
    }

    #[cfg(windows)]
    #[test]
    fn texture_room_aligns_with_soft_eviction_and_parses_overrides() {
        const MIB: u64 = 1 << 20;
        assert_eq!(DEFAULT_TEXTURE_ROOM_PCT, crate::host::VRAM_EVICT_SOFT_PCT);
        const { assert!(DEFAULT_TEXTURE_ROOM_PCT == crate::host::VRAM_EVICT_SOFT_PCT) };
        // Verify zero dead band between `room` stopping admission and `vram_keep`
        // starting 5 s eviction toward 80 % on a realistic 10 GiB budget.
        let budget = 10_000 * MIB;
        let below = 8_400 * MIB;
        let at_line = 8_500 * MIB;
        let snap_below = compute_vram_pressure(budget, below, 0, 0, 0, 0, 0, false);
        let snap_at = compute_vram_pressure(budget, at_line, 0, 0, 0, 0, 0, false);
        assert!(room_allows_with_pool_hole(
            snap_below,
            DEFAULT_TEXTURE_ROOM_PCT,
            false
        ));
        assert_eq!(crate::host::vram_keep(budget, below), (600_000, u64::MAX));
        assert!(!room_allows_with_pool_hole(
            snap_at,
            DEFAULT_TEXTURE_ROOM_PCT,
            false
        ));
        assert_eq!(crate::host::vram_keep(budget, at_line), (5_000, 500 * MIB));
        assert_eq!(parse_room_percent(None), DEFAULT_TEXTURE_ROOM_PCT);
        assert_eq!(parse_room_percent(Some(" 94 ")), 94);
        assert_eq!(parse_room_percent(Some("10")), 50);
        assert_eq!(parse_room_percent(Some("99")), 97);
        assert_eq!(parse_room_percent(Some("auto")), DEFAULT_TEXTURE_ROOM_PCT);
        assert_eq!(parse_room_percent_with_default(Some("auto"), 94), 94);
        assert_eq!(parse_room_percent_with_default(Some("72"), 94), 72);
    }

    #[cfg(windows)]
    #[test]
    fn fragmented_pool_holes_cannot_mask_raw_vram_overload_and_hysteresis() {
        const MIB: u64 = 1 << 20;
        // Reproduces the 74-minute fragmentation scenario: LOCAL.used = 12,322 MiB
        // of a 13,579 MiB budget with 1,635 MiB of non-empty pool holes and zero
        // whole-empty 64 MiB blocks.
        let budget = 13_579 * MIB;
        let raw_used = 12_322 * MIB;
        let fragmented = 1_635 * MIB;
        let buf_reserve = 238 * MIB;

        let snap = compute_vram_pressure(budget, raw_used, 0, fragmented, 0, buf_reserve, 0, false);
        assert!(
            snap.raw_high_pressure,
            "12,322 / 13,579 MiB must trigger raw high pressure"
        );
        assert!(
            !snap.allow_new_texture_heap,
            "new 64 MiB WDDM heaps must be blocked under raw high pressure"
        );
        assert_eq!(
            fragmented_pool_credit(budget, fragmented, snap.raw_high_pressure),
            0,
            "fragmented non-empty hole credit must drop to zero under raw high pressure"
        );
        let soft_line = budget / 100 * crate::host::VRAM_EVICT_SOFT_PCT;
        assert!(
            snap.effective_used_bytes >= soft_line,
            "effective usage {} MiB must cross soft eviction line {} MiB",
            snap.effective_used_bytes >> 20,
            soft_line >> 20
        );
        let (idle_ms, evict_budget) = crate::host::vram_keep(budget, snap.effective_used_bytes);
        assert!(
            idle_ms <= 5_000 && evict_budget < u64::MAX,
            "eviction must wake up rather than sleep 600s"
        );

        // Even with zero reserves, 85.5% raw usage + 1,635 MiB of non-empty holes
        // must cross the soft eviction line.
        let used_855 = budget * 855 / 1000;
        let snap_no_res = compute_vram_pressure(budget, used_855, 0, fragmented, 0, 0, 0, false);
        assert!(snap_no_res.raw_high_pressure);
        assert!(!snap_no_res.allow_new_texture_heap);
        assert!(snap_no_res.effective_used_bytes >= soft_line);

        // 86% -> 82% hysteresis (with used + margin <= 85%): 82.5% stays in raw high
        // pressure while 81.3% exits cleanly without stranding the texture queue.
        let used_825 = budget * 825 / 1000;
        let snap_hold = compute_vram_pressure(budget, used_825, 0, fragmented, 0, 0, 0, true);
        assert!(
            snap_hold.raw_high_pressure,
            "82.5% inside hysteresis band must stay high"
        );
        assert!(!snap_hold.allow_new_texture_heap);
        let used_813 = budget * 813 / 1000;
        let snap_exit = compute_vram_pressure(budget, used_813, 0, fragmented, 0, 0, 0, true);
        assert!(
            !snap_exit.raw_high_pressure,
            "81.3% below 82% exit and used+margin<=85% must exit"
        );
        assert!(snap_exit.allow_new_texture_heap);

        // `room_allows_with_pool_hole`: 原始高压态下只要低于紧急空洞复用红线（95%），
        // 有现成空洞即放行零 WDDM 增量复用（含 90.7%），无空洞或达到 95% 紧急红线则拒绝。
        assert!(
            room_allows_with_pool_hole(snap_hold, DEFAULT_TEXTURE_ROOM_PCT, true),
            "raw high pressure below hole redline with a reusable hole should allow zero-WDDM reuse"
        );
        assert!(
            !room_allows_with_pool_hole(snap_hold, DEFAULT_TEXTURE_ROOM_PCT, false),
            "raw high pressure without a reusable hole must refuse admission"
        );
        assert!(
            room_allows_with_pool_hole(snap, DEFAULT_TEXTURE_ROOM_PCT, true),
            "90.7% raw usage below 95% hole redline with a reusable hole should allow zero-WDDM reuse"
        );
        assert!(
            !room_allows_with_pool_hole(snap, DEFAULT_TEXTURE_ROOM_PCT, false),
            "90.7% raw usage without a reusable hole must refuse admission"
        );
        let used_95 = budget / 100 * RAW_HOLE_REUSE_REDLINE_PCT;
        let snap_emergency = compute_vram_pressure(budget, used_95, 0, fragmented, 0, buf_reserve, 0, true);
        assert!(snap_emergency.raw_high_pressure);
        assert!(!snap_emergency.allow_new_texture_heap);
        assert!(
            !room_allows_with_pool_hole(snap_emergency, DEFAULT_TEXTURE_ROOM_PCT, true),
            "raw usage at or above 95% emergency hole redline must refuse even when a pool hole exists"
        );

        // Under normal usage (72%), whole-empty blocks receive full credit while
        // fragmented + tile free bytes are capped at MAX_FRAGMENTED_CREDIT_BYTES.
        let used_72 = budget * 72 / 100;
        let snap_normal = compute_vram_pressure(
            budget,
            used_72,
            256 * MIB,
            fragmented,
            128 * MIB,
            256 * MIB,
            0,
            false,
        );
        assert!(!snap_normal.raw_high_pressure);
        assert!(snap_normal.allow_new_texture_heap);
        assert!(room_allows_with_pool_hole(
            snap_normal,
            DEFAULT_TEXTURE_ROOM_PCT,
            false
        ));
        assert_eq!(
            fragmented_pool_credit(budget, fragmented + 128 * MIB, false),
            MAX_FRAGMENTED_CREDIT_BYTES
        );
        assert_eq!(
            snap_normal.effective_used_bytes,
            used_72 - 256 * MIB - MAX_FRAGMENTED_CREDIT_BYTES + 256 * MIB
        );
    }

    #[cfg(windows)]
    #[test]
    fn eviction_guardrail_protects_targets_host_written_and_inflight_textures() {
        let filled_tex = texture(128, 128, 28, 1);
        let rt_tex = ResourceDesc {
            flags: 0x1,
            ..filled_tex
        };
        let depth_tex = ResourceDesc {
            flags: 0x2,
            ..filled_tex
        };
        let uav_tex = ResourceDesc {
            flags: 0x4,
            ..filled_tex
        };
        let buf_desc = buffer(4096);

        // Eligible only when title-filled, never host-written, idle, and unreferenced.
        assert!(can_evict_host_copy(&filled_tex, true, false, true, 1, 1));

        // Render targets, depth, UAV, buffers, unfilled, and host-written textures stay.
        assert!(!can_evict_host_copy(&rt_tex, true, false, true, 1, 1));
        assert!(!can_evict_host_copy(&depth_tex, true, false, true, 1, 1));
        assert!(!can_evict_host_copy(&uav_tex, true, false, true, 1, 1));
        assert!(!can_evict_host_copy(&buf_desc, true, false, true, 1, 1));
        assert!(!can_evict_host_copy(&filled_tex, false, false, true, 1, 1));
        assert!(!can_evict_host_copy(&filled_tex, true, true, true, 1, 1));

        // Not idle enough or still referenced by a command list or descriptor slot.
        assert!(!can_evict_host_copy(&filled_tex, true, false, false, 1, 1));
        assert!(!can_evict_host_copy(&filled_tex, true, false, true, 2, 1));
        assert!(!can_evict_host_copy(&filled_tex, true, false, true, 1, 2));
    }

    #[cfg(windows)]
    #[test]
    fn pressure_sweep_streak_enters_cooldown_only_after_full_table_low_yield() {
        let full_len = 40_000usize;
        let most = 256 << 20;

        // First two 16,384-entry windows free tiny textures (< 4 MiB): accumulate
        // scan coverage without entering cooldown prematurely.
        let (s1, c1) =
            advance_pressure_sweep_streak(full_len, PRESSURE_SWEEP_WINDOW, 64 << 10, most, 0);
        assert_eq!((s1, c1), (PRESSURE_SWEEP_WINDOW, false));
        let (s2, c2) = advance_pressure_sweep_streak(full_len, PRESSURE_SWEEP_WINDOW, 0, most, s1);
        assert_eq!((s2, c2), (PRESSURE_SWEEP_WINDOW * 2, false));

        // Third window completes full-table coverage (49,152 >= 40,000) still under
        // 4 MiB: enter 2,000 ms cooldown even if a few KiB were freed.
        let (s3, c3) =
            advance_pressure_sweep_streak(full_len, PRESSURE_SWEEP_WINDOW, 16 << 10, most, s2);
        assert_eq!((s3, c3), (0, true));
        assert!(skip_empty_pressure_sweep(
            10_500, 10_000, 5_000, 5_000, most
        ));
        // Escalating pressure (5,000 ms -> 3,000 ms) bypasses cooldown immediately.
        assert!(!skip_empty_pressure_sweep(
            10_500, 10_000, 5_000, 3_000, most
        ));
        // Expired cooldown resumes scanning.
        assert!(!skip_empty_pressure_sweep(
            12_000, 10_000, 5_000, 5_000, most
        ));

        // Freeing at least 4 MiB resets the streak and skips cooldown.
        let (s_prog, c_prog) = advance_pressure_sweep_streak(
            full_len,
            PRESSURE_SWEEP_WINDOW,
            MIN_PRESSURE_SWEEP_PROGRESS_BYTES,
            most,
            s2,
        );
        assert_eq!((s_prog, c_prog), (0, false));
    }

    #[cfg(windows)]
    #[test]
    fn alias_of_bucket_hash_distributes_page_aligned_addresses() {
        for &(base, stride, label) in &[
            (0x0000_0100_0000_0000u64, 4u64 << 10, "4 KiB aligned"),
            (0x0000_0100_0000_0000u64, 64u64 << 10, "64 KiB aligned"),
            (0x0000_7FF0_0000_0000u64, 2u64 << 20, "2 MiB aligned"),
        ] {
            let mut counts = [0usize; TARGETS_AT_BUCKETS];
            const SAMPLES: u64 = 4096;
            for i in 0..SAMPLES {
                let b = targets_at_bucket(base + i * stride);
                assert!(b < TARGETS_AT_BUCKETS);
                counts[b] += 1;
            }
            let used = counts.iter().filter(|&&c| c > 0).count();
            let max_load = counts.iter().copied().max().unwrap_or(0);
            assert!(
                used > TARGETS_AT_BUCKETS * 9 / 10,
                "{label}: expected uniform bucket spread, only {used}/{TARGETS_AT_BUCKETS} buckets hit"
            );
            assert!(
                counts[0] < 32 && max_load < 32,
                "{label}: bucket 0 ({}) or max load ({max_load}) degraded",
                counts[0]
            );
        }
    }

    #[cfg(windows)]
    #[test]
    fn alias_of_negative_cache_fast_path_invalidation_and_drop() {
        use std::sync::atomic::Ordering::{Acquire, Relaxed};
        use std::sync::mpsc;
        use std::time::Duration;

        // 申请独立 64 KiB 对齐内存，确保测试地址在并行单测中唯一。
        let backing = Memory::zeroed(KIB_64, KIB_64).unwrap();
        let addr = backing.address();
        let bucket = &TARGETS_AT_CHANGES[targets_at_bucket(addr)];

        let make_at = |desc: &ResourceDesc| -> This {
            let mut out = std::ptr::null();
            let hr = create_at_address(
                std::ptr::null(),
                addr,
                desc,
                0,
                std::ptr::null(),
                &RESOURCE_IIDS[0],
                &mut out,
            );
            assert_eq!(hr, S_OK);
            out
        };
        let release_res = |r: This| {
            assert_eq!(slot::<Release>(r, 0x10)(r), 0);
        };
        // 在持有 `TARGETS_AT` 锁的情况下从另一线程验证 `alias_of` 走无锁负向快径立即返回 `None`。
        let assert_lock_free_none = |placed: This| {
            let hold = loop {
                assert_eq!(alias_of(placed), None);
                let guard = TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner());
                let seen = resource(placed).host.no_alias_seen.load(Acquire);
                let cur = bucket.load(Acquire);
                if seen != 0 && seen == cur {
                    break guard;
                }
            };
            let placed_raw = placed as usize;
            let (tx, rx) = mpsc::channel();
            let handle = std::thread::spawn(move || {
                let res = alias_of(placed_raw as This).map(|p| p as usize);
                let _ = tx.send(res);
            });
            let result = rx.recv_timeout(Duration::from_secs(2));
            drop(hold);
            handle.join().unwrap();
            assert_eq!(
                result.expect("alias_of blocked on TARGETS_AT lock instead of taking lock-free fast path"),
                None
            );
        };

        // R9G9B9E5 (67) 放置 SRV 贴图（flags=0，由 title 填充）。
        let placed_desc = texture(64, 64, 67, 1);
        let placed = make_at(&placed_desc);
        resource(placed).host.placed.store(true, Relaxed);
        assert_eq!(resource(placed).host.no_alias_seen.load(Acquire), 0);

        // 首次查询走慢径并写入当前桶世代，后续在持锁状态下仍可命中无锁负向快径返回 `None`。
        assert_eq!(alias_of(placed), None);
        let gen_empty = resource(placed).host.no_alias_seen.load(Acquire);
        assert_ne!(gen_empty, 0);
        assert_lock_free_none(placed);

        // 同地址注册不兼容目标贴图（尺寸不同）：桶世代推进 -> 慢径校验 `!same` 返回 `None` 并缓存新世代。
        let incompat_desc = ResourceDesc {
            flags: 0x4, // ALLOW_UNORDERED_ACCESS
            ..texture(32, 32, 42, 1)
        };
        let gen_before_incompat = bucket.load(Acquire);
        let incompat = make_at(&incompat_desc);
        let gen_after_incompat = bucket.load(Acquire);
        assert!(gen_after_incompat > gen_before_incompat);
        assert_eq!(alias_of(placed), None);
        let gen_incompat_seen = resource(placed).host.no_alias_seen.load(Acquire);
        assert!(gen_incompat_seen >= gen_after_incompat);
        assert_lock_free_none(placed);

        // 同地址注册兼容目标贴图（64x64 R32_UINT=42 UAV）：世代递增，`alias_of` 立即失效重查并返回 `Some(target)`。
        let compat_desc = ResourceDesc {
            flags: 0x4, // ALLOW_UNORDERED_ACCESS
            ..texture(64, 64, 42, 1)
        };
        let gen_before_compat = bucket.load(Acquire);
        let target = make_at(&compat_desc);
        let gen_after_compat = bucket.load(Acquire);
        assert!(gen_after_compat > gen_before_compat);
        assert_eq!(alias_of(placed), Some(target));
        // 命中正向时不得写入当前世代到 `no_alias_seen`，避免误缓存为负向。
        assert_ne!(resource(placed).host.no_alias_seen.load(Acquire), gen_after_compat);
        assert_eq!(alias_of(placed), Some(target));

        // 释放已被覆盖的旧不兼容贴图：`TARGETS_AT` 当前指向 `target`，不应误移也不应破坏命中。
        release_res(incompat);
        assert_eq!(alias_of(placed), Some(target));

        // 销毁兼容目标贴图（Drop 移除）：世代再次递增，`alias_of` 安全返回 `None` 绝不解引用已释放对象，并重建新世代负向缓存。
        let gen_before_drop = bucket.load(Acquire);
        release_res(target);
        let gen_after_drop = bucket.load(Acquire);
        assert!(gen_after_drop > gen_before_drop);
        assert_eq!(alias_of(placed), None);
        let gen_post_drop_seen = resource(placed).host.no_alias_seen.load(Acquire);
        assert!(gen_post_drop_seen >= gen_after_drop);
        assert_lock_free_none(placed);

        release_res(placed);
        drop(backing);
    }

    #[cfg(windows)]
    #[test]
    fn alias_of_concurrent_stress_register_drop_and_lookup() {
        use std::sync::atomic::{AtomicBool, Ordering};

        let backing_main = Memory::zeroed(KIB_64, KIB_64).unwrap();
        let backing_noise = Memory::zeroed(KIB_64, KIB_64).unwrap();
        let addr = backing_main.address();
        let noise_addr = backing_noise.address();

        let placed_desc = texture(64, 64, 67, 1);
        let mut placed = std::ptr::null();
        assert_eq!(
            create_at_address(
                std::ptr::null(),
                addr,
                &placed_desc,
                0,
                std::ptr::null(),
                &RESOURCE_IIDS[0],
                &mut placed,
            ),
            S_OK
        );
        resource(placed).host.placed.store(true, Ordering::Relaxed);
        let placed_raw = placed as usize;

        let compat_desc = ResourceDesc {
            flags: 0x4,
            ..texture(64, 64, 42, 1)
        };
        let incompat_desc = ResourceDesc {
            flags: 0x4,
            ..texture(16, 16, 42, 1)
        };

        let done = AtomicBool::new(false);
        std::thread::scope(|s| {
            // 4 个并发高频查询线程持续调用 `alias_of`。
            for _ in 0..4 {
                s.spawn(|| {
                    let mut iters = 0u64;
                    while !done.load(Ordering::Acquire) || iters < 2_000 {
                        if let Some(found) = alias_of(placed_raw as This) {
                            assert!(!found.is_null());
                            assert_ne!(found as usize, placed_raw);
                        }
                        iters += 1;
                    }
                });
            }

            // 并发噪声线程：在无关地址频繁增删目标贴图，制造 `TARGETS_AT` 并发写压力。
            s.spawn(|| {
                while !done.load(Ordering::Acquire) {
                    let mut noise = std::ptr::null();
                    assert_eq!(
                        create_at_address(
                            std::ptr::null(),
                            noise_addr,
                            &compat_desc,
                            0,
                            std::ptr::null(),
                            &RESOURCE_IIDS[0],
                            &mut noise,
                        ),
                        S_OK
                    );
                    assert_eq!(slot::<Release>(noise, 0x10)(noise), 0);
                }
            });

            // 主写线程：在目标地址交替创建兼容/不兼容目标贴图、覆盖替换并销毁。
            for round in 0..600u32 {
                let desc = if round.is_multiple_of(3) {
                    &incompat_desc
                } else {
                    &compat_desc
                };
                let mut target = std::ptr::null();
                assert_eq!(
                    create_at_address(
                        std::ptr::null(),
                        addr,
                        desc,
                        0,
                        std::ptr::null(),
                        &RESOURCE_IIDS[0],
                        &mut target,
                    ),
                    S_OK
                );
                if round.is_multiple_of(5) {
                    // 覆盖同一地址后再依次释放，覆盖 `unregister_target` 命中与跳过两条分支。
                    let mut replacement = std::ptr::null();
                    assert_eq!(
                        create_at_address(
                            std::ptr::null(),
                            addr,
                            &compat_desc,
                            0,
                            std::ptr::null(),
                            &RESOURCE_IIDS[0],
                            &mut replacement,
                        ),
                        S_OK
                    );
                    assert_eq!(slot::<Release>(target, 0x10)(target), 0);
                    assert_eq!(slot::<Release>(replacement, 0x10)(replacement), 0);
                } else {
                    assert_eq!(slot::<Release>(target, 0x10)(target), 0);
                }
            }
            done.store(true, Ordering::Release);
        });

        // 全部目标贴图销毁后，`alias_of` 必须稳定返回 `None` 且重新缓存新世代。
        assert_eq!(alias_of(placed), None);
        assert_ne!(resource(placed).host.no_alias_seen.load(Ordering::Acquire), 0);
        assert_eq!(slot::<Release>(placed, 0x10)(placed), 0);
        drop(backing_noise);
        drop(backing_main);
    }

    #[cfg(windows)]
    #[test]
    fn raw_vram_high_and_eviction_guardrail_have_zero_deadlock_band() {
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        for budget in [
            7_400 * MIB,
            11_200 * MIB,
            12_700 * MIB,
            13_579 * MIB,
            15_450 * MIB,
            23_200 * MIB,
        ] {
            let (enter, exit) = crate::residency::raw_vram_bounds(budget);
            assert!(exit < enter, "budget={budget}: exit={exit} must be < enter={enter}");
            let eff_low = budget / 100 * 75;
            // 遍历 75%..=92% 每 0.25% 步长及精确边界点，验证准入与驱逐在两种前态下完全同频无死锁带。
            let mut samples = vec![
                exit.saturating_sub(1),
                exit,
                exit.saturating_add(1),
                enter.saturating_sub(1),
                enter,
                enter.saturating_add(1),
            ];
            for step in 300..=368 {
                samples.push(budget * step / 400);
            }
            for &raw in &samples {
                for was_high in [false, true] {
                    let res_high = raw_vram_high_for(budget, raw, was_high);
                    let ((idle_ms, evict), evict_active) = crate::residency::vram_keep_for_with_raw(
                        budget,
                        eff_low,
                        91,
                        Some(8 * GIB),
                        Some(raw),
                        was_high,
                    );
                    assert_eq!(
                        res_high, evict_active,
                        "deadlock mismatch at budget={} MiB raw={} MiB was_high={was_high}",
                        budget >> 20,
                        raw >> 20
                    );
                    if res_high {
                        assert!(idle_ms <= 5_000, "idle_ms={idle_ms} must wake eviction");
                        let after = raw.saturating_sub(evict);
                        assert!(
                            !raw_vram_high_for(budget, after, true),
                            "evicting {evict} from {raw} leaves {after}, which still fails to unlock RAW_VRAM_HIGH (exit={exit})"
                        );
                    }
                }
            }
        }
    }

    #[cfg(windows)]
    #[test]
    fn raw_vram_hole_reuse_above_88_allows_holes_without_new_heaps_or_disabling_eviction() {
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        const {
            assert!(crate::residency::VRAM_RAW_BUFFER_REDLINE_PCT == 88);
            assert!(RAW_HOLE_REUSE_REDLINE_PCT > crate::residency::VRAM_RAW_BUFFER_REDLINE_PCT);
            assert!(RAW_HOLE_REUSE_REDLINE_PCT < 100);
        }

        // 复现实测 16 GB 显卡场景：预算 13,413 MiB，88% = 11,803 MiB，池内存在 1,934 MiB 碎片空洞且无整块空闲堆。
        let budget = 13_413 * MIB;
        let fragmented = 1_934 * MIB;
        let buf_reserve = 256 * MIB;
        let (_, raw_exit) = crate::residency::raw_vram_bounds(budget);
        let hole_redline = budget / 100 * RAW_HOLE_REUSE_REDLINE_PCT;
        let raw_88_1 = 11_813 * MIB; // 88.07%，刚好踩过 88% 缓冲红线
        let raw_just_below_hole_redline = hole_redline - 1;
        let raw_at_hole_redline = hole_redline;
        let raw_above_hole_redline = budget / 100 * 96;

        // 88% <= raw_used < 95%：有洞允许、无洞拒绝、绝不新开 64 MiB 堆、驱逐护栏保持激活。
        for raw in [raw_88_1, raw_just_below_hole_redline] {
            let snap = compute_vram_pressure(budget, raw, 0, fragmented, 0, buf_reserve, 0, false);
            assert!(snap.raw_high_pressure);
            assert!(
                !snap.allow_new_texture_heap,
                "raw={} MiB must still forbid new 64 MiB WDDM heaps",
                raw >> 20
            );
            for room_pct in [DEFAULT_TEXTURE_ROOM_PCT, 91, 94, 95] {
                assert!(
                    room_allows_with_pool_hole(snap, room_pct, true),
                    "raw={} MiB room_pct={room_pct} with hole should allow zero-WDDM reuse",
                    raw >> 20
                );
                assert!(
                    !room_allows_with_pool_hole(snap, room_pct, false),
                    "raw={} MiB room_pct={room_pct} without hole must refuse",
                    raw >> 20
                );
            }
            let ((idle_ms, evict), evict_active) = crate::residency::vram_keep_for_with_raw(
                budget,
                budget / 100 * 75,
                91,
                Some(8 * GIB),
                Some(raw),
                false,
            );
            assert!(evict_active, "eviction guardrail must stay active at raw={} MiB", raw >> 20);
            assert_eq!(idle_ms, 5_000);
            assert_eq!(evict, raw - raw_exit);
        }

        // raw_used >= 95% 紧急红线：即使有空洞也必须拒绝准入，且新堆保持禁止、驱逐保持激活。
        for raw in [raw_at_hole_redline, raw_above_hole_redline] {
            let snap = compute_vram_pressure(budget, raw, 0, fragmented, 0, buf_reserve, 0, true);
            assert!(snap.raw_high_pressure);
            assert!(!snap.allow_new_texture_heap);
            for room_pct in [DEFAULT_TEXTURE_ROOM_PCT, 91, 94, 95] {
                assert!(
                    !room_allows_with_pool_hole(snap, room_pct, true),
                    "raw={} MiB >= 95% must refuse even with a pool hole",
                    raw >> 20
                );
                assert!(!room_allows_with_pool_hole(snap, room_pct, false));
            }
            let ((idle_ms, evict), evict_active) = crate::residency::vram_keep_for_with_raw(
                budget,
                budget / 100 * 75,
                91,
                Some(8 * GIB),
                Some(raw),
                true,
            );
            assert!(evict_active);
            assert_eq!(idle_ms, 5_000);
            assert_eq!(evict, raw - raw_exit);
        }
    }

    /// 确定性验证 `Drop for Resource` 在堆块归还全局分配器前就已将地址移出 `TEXTURES` 与 `LIVE_TEXTURES`：
    /// 用 `Box<ManuallyDrop<Resource>>` 接管原堆分配，先 `ManuallyDrop::drop` 触发 `Drop for Resource`，
    /// 在堆块仍被本测试独占（进程内并行测试绝不可能复用地址 `at`）期间断言两表均已移除 `at`，随后释回堆块。
    #[cfg(windows)]
    fn drop_resource_and_verify_removed(r: This) {
        let at = r as usize;
        // SAFETY: `r` 由本测试通过 `create_at_address` 独占创建（`Box::into_raw(Box<Resource>)`，无外部引用）；
        // `ManuallyDrop<Resource>` 为 `#[repr(transparent)]`，布局与 `Resource` 完全一致。
        let mut boxed =
            unsafe { Box::from_raw(r.cast_mut().cast::<std::mem::ManuallyDrop<Resource>>()) };
        // SAFETY: 仅在此处精确调用一次 `Drop for Resource`，`boxed` 释回堆块时不会二次析构。
        unsafe { std::mem::ManuallyDrop::drop(&mut boxed) };
        assert!(
            !textures().contains(&at),
            "Drop 必须在内存归还分配器前将地址移出 TEXTURES"
        );
        assert!(
            !live_textures().contains(&at),
            "Drop 必须在内存归还分配器前将地址移出 LIVE_TEXTURES"
        );
        drop(boxed);
    }

    #[cfg(windows)]
    #[test]
    fn live_textures_skips_dead_shells_and_preserves_textures_registry() {
        use std::sync::atomic::Ordering::{Acquire, Release as AtomicRelease};

        let backing = Memory::zeroed(KIB_64, KIB_64).unwrap();
        let addr = backing.address();
        let desc = texture(64, 64, 28, 1);

        let mut resources = Vec::with_capacity(128);
        for _ in 0..128 {
            let mut out = std::ptr::null();
            let hr = create_at_address(
                std::ptr::null(),
                addr,
                &desc,
                0,
                std::ptr::null(),
                &RESOURCE_IIDS[0],
                &mut out,
            );
            assert_eq!(hr, S_OK);
            resources.push(out);
        }

        // 所有无 `HostTexture` 的死壳都在 `TEXTURES` 中，但绝不污染 `LIVE_TEXTURES`。
        {
            let all = textures();
            for &r in &resources {
                let at = r as usize;
                assert!(all.contains(&at), "TEXTURES 必须保留既有登记语义");
            }
        }
        {
            let live = live_textures();
            for &r in &resources {
                let at = r as usize;
                assert!(
                    !live.contains(&at),
                    "无 HostTexture 死壳不得进入 LIVE_TEXTURES"
                );
                assert!(!resource(r).host.has_host.load(Acquire));
            }
        }

        // 仅为其中 8 个挂接活副本后，`LIVE_TEXTURES` 中只出现这 8 项，其余 120 个死壳完全被跳过。
        for &r in &resources[..8] {
            resource(r).host.has_host.store(true, AtomicRelease);
            sync_live_texture(r as usize, resource(r));
        }
        {
            let live = live_textures();
            for &r in &resources[..8] {
                assert!(live.contains(&(r as usize)));
            }
            for &r in &resources[8..] {
                assert!(!live.contains(&(r as usize)));
            }
        }

        // 前 64 个（含全部 8 个活副本 + 56 个死壳）在归还堆块前确定性断言两表均已移除；
        // 其余 64 个走真实 COM `Release` 路径验证正常销毁无崩溃/无泄漏。
        for r in resources.drain(..64) {
            drop_resource_and_verify_removed(r);
        }
        for r in resources {
            assert_eq!(slot::<Release>(r, 0x10)(r), 0);
        }
        drop(backing);
    }

    #[cfg(windows)]
    #[test]
    fn live_textures_lifecycle_insert_replace_evict_and_out_of_order_sync() {
        use std::collections::BTreeSet;
        use std::sync::atomic::{AtomicBool, Ordering::{Acquire, Release as AtomicRelease}};

        // 1. 隔离集合验证插入 / 替换（want_level）/ 重建 / 驱逐 / 并发乱序 sync 的最终一致性。
        let mut live = BTreeSet::new();
        let has_host = AtomicBool::new(false);
        let at = 0x1000_2000usize;

        // 首次挂载 -> 插入。
        has_host.store(true, AtomicRelease);
        sync_live_texture_in(&mut live, at, &has_host);
        assert!(live.contains(&at));

        // 替换/驱逐（made = None）-> 移除。
        has_host.store(false, AtomicRelease);
        sync_live_texture_in(&mut live, at, &has_host);
        assert!(!live.contains(&at));

        // 竞态场景 A：`want_level` 先置 false 尚未 sync；`hosted` 紧接着置 true 并先完成 sync；
        // 随后晚到的 `want_level` 再次执行 sync，由于 `has_host` 为 true，绝不能误删刚建好的活副本。
        has_host.store(false, AtomicRelease);
        has_host.store(true, AtomicRelease);
        sync_live_texture_in(&mut live, at, &has_host);
        assert!(live.contains(&at));
        sync_live_texture_in(&mut live, at, &has_host);
        assert!(live.contains(&at));

        // 竞态场景 B：`hosted` 先置 true 尚未 sync；`want_level`/驱逐紧接着置 false 并先完成 sync；
        // 随后晚到的 `hosted` 执行 sync，由于 `has_host` 为 false，不得把已释放副本插回集合。
        has_host.store(true, AtomicRelease);
        has_host.store(false, AtomicRelease);
        sync_live_texture_in(&mut live, at, &has_host);
        assert!(!live.contains(&at));
        sync_live_texture_in(&mut live, at, &has_host);
        assert!(!live.contains(&at));

        // 2. 真实 `Resource` 对象验证：惰性残留（在 `LIVE_TEXTURES` 中但 `has_host == false`）
        //    能被扫描安全清理，而活副本留存；最终 `Drop` 先于内存归还移除两表。
        let backing = Memory::zeroed(KIB_64, KIB_64).unwrap();
        let addr = backing.address();
        let desc = texture(32, 32, 28, 1);
        let make_tex = || -> This {
            let mut out = std::ptr::null();
            assert_eq!(
                create_at_address(
                    std::ptr::null(),
                    addr,
                    &desc,
                    0,
                    std::ptr::null(),
                    &RESOURCE_IIDS[0],
                    &mut out,
                ),
                S_OK
            );
            out
        };
        let stale_res = make_tex();
        let alive_res = make_tex();
        let stale_at = stale_res as usize;
        let alive_at = alive_res as usize;

        // 模拟 `stale_res` 刚置 `has_host = false` 尚未移除的惰性残留，以及 `alive_res` 正常存活。
        resource(alive_res).host.has_host.store(true, AtomicRelease);
        sync_live_texture(alive_at, resource(alive_res));
        {
            let mut global_live = live_textures();
            global_live.insert(stale_at);
            assert!(global_live.contains(&stale_at));
            assert!(global_live.contains(&alive_at));
            // 复刻 `let_go_idle` 的惰性残留顺手移除路径。
            let mut to_remove = Vec::new();
            for at in [stale_at, alive_at] {
                // SAFETY: 持 `LIVE_TEXTURES` 锁期间两对象均存活。
                let r = unsafe { &*(at as *const Resource) };
                if !r.host.has_host.load(Acquire) {
                    to_remove.push(at);
                }
            }
            for at in to_remove {
                // SAFETY: 同上。
                let r = unsafe { &*(at as *const Resource) };
                if !r.host.has_host.load(Acquire) {
                    global_live.remove(&at);
                }
            }
            assert!(!global_live.contains(&stale_at));
            assert!(global_live.contains(&alive_at));
        }

        // `stale_res` 走真实 COM `Release`；`alive_res` 在归还堆块前确定性断言 `Drop` 已移出两表。
        assert_eq!(slot::<Release>(stale_res, 0x10)(stale_res), 0);
        drop_resource_and_verify_removed(alive_res);
        drop(backing);

        // 3. 若当前测试环境具备可用宿主 D3D12 设备，端到端实测真实 `hosted` -> `want_level` -> `hosted` -> `Drop`。
        if crate::host::host().is_some() && held_only() {
            let bc7_words = [3u32, 0, 0, 0, 256, 0, 256, 0x9_0001, 98, 1, 0, 0x105, 0, 0];
            // SAFETY: 56 字节与 `ResourceDesc` 布局一致。
            let bc7_desc = unsafe { bc7_words.as_ptr().cast::<ResourceDesc>().read_unaligned() };
            let whole = placed_bytes(&bc7_words).unwrap();
            let bc7_backing = Memory::zeroed(whole, KIB_64).unwrap();
            let mut tex = std::ptr::null();
            assert_eq!(
                create_at_address(
                    std::ptr::null(),
                    bc7_backing.address(),
                    &bc7_desc,
                    0,
                    std::ptr::null(),
                    &RESOURCE_IIDS[0],
                    &mut tex,
                ),
                S_OK
            );
            let tex_at = tex as usize;
            resource(tex)
                .host
                .placed
                .store(true, std::sync::atomic::Ordering::Relaxed);
            // 尚未创建宿主副本：在 `TEXTURES` 中但不在 `LIVE_TEXTURES` 中。
            assert!(textures().contains(&tex_at));
            assert!(!live_textures().contains(&tex_at));

            // 首次按 mip 2 创建真实 `HostTexture` -> 自动进入 `LIVE_TEXTURES`。
            want_level(tex, 2);
            let copy1 = host_copy(tex).unwrap();
            assert_eq!(copy1.base, 2);
            assert!(resource(tex).host.has_host.load(Acquire));
            assert!(live_textures().contains(&tex_at));
            drop(copy1);

            // `want_level(0)` 清空低分辨率副本等待重建 -> 自动移出 `LIVE_TEXTURES`。
            want_level(tex, 0);
            assert!(!resource(tex).host.has_host.load(Acquire));
            assert!(!live_textures().contains(&tex_at));

            // 再次 `host_copy` 重建全分辨率副本 -> 自动重新进入 `LIVE_TEXTURES`。
            let copy2 = host_copy(tex).unwrap();
            assert_eq!(copy2.base, 0);
            assert!(resource(tex).host.has_host.load(Acquire));
            assert!(live_textures().contains(&tex_at));
            drop(copy2);

            // 在归还堆块前确定性断言 `Drop for Resource` 已从 `TEXTURES` 与 `LIVE_TEXTURES` 移除。
            drop_resource_and_verify_removed(tex);
            drop(bc7_backing);
        }
    }

    #[cfg(windows)]
    #[test]
    fn sweep_window_and_cursor_handle_wrap_around_shrink_budget_and_max_addr() {
        use std::collections::BTreeSet;

        // 1. 空表与单元素边界。
        let empty = BTreeSet::new();
        assert!(sweep_window(&empty, 0, 8).collect::<Vec<_>>().is_empty());
        assert_eq!(next_sweep_cursor(0, 0, None, None), 0);

        let single: BTreeSet<usize> = [0x1000].into_iter().collect();
        for cursor in [0, 0x1000, 0x2000] {
            let items: Vec<usize> = sweep_window(&single, cursor, 8).collect();
            assert_eq!(items, vec![0x1000]);
            assert_eq!(next_sweep_cursor(single.len(), items.len(), items.last().copied(), None), 0);
        }

        // 2. 多轮固定窗口环形推进与尾部回绕（绝不重复、绝不漏扫）。
        let set: BTreeSet<usize> = [10, 20, 30, 40, 50].into_iter().collect();
        let mut cursor = 0usize;
        let p1: Vec<usize> = sweep_window(&set, cursor, 2).collect();
        assert_eq!(p1, vec![10, 20]);
        cursor = next_sweep_cursor(set.len(), p1.len(), p1.last().copied(), None);
        assert_eq!(cursor, 21);

        let p2: Vec<usize> = sweep_window(&set, cursor, 2).collect();
        assert_eq!(p2, vec![30, 40]);
        cursor = next_sweep_cursor(set.len(), p2.len(), p2.last().copied(), None);
        assert_eq!(cursor, 41);

        let p3: Vec<usize> = sweep_window(&set, cursor, 2).collect();
        assert_eq!(p3, vec![50, 10]);
        cursor = next_sweep_cursor(set.len(), p3.len(), p3.last().copied(), None);
        assert_eq!(cursor, 11);

        let p4: Vec<usize> = sweep_window(&set, cursor, 2).collect();
        assert_eq!(p4, vec![20, 30]);
        cursor = next_sweep_cursor(set.len(), p4.len(), p4.last().copied(), None);
        assert_eq!(cursor, 31);

        // 3. 尾部收缩导致游标大于当前最大地址：立刻回绕到表头，不会卡死在尾部。
        let shrunk: BTreeSet<usize> = [10, 20, 30].into_iter().collect();
        let p_shrunk: Vec<usize> = sweep_window(&shrunk, 999, 2).collect();
        assert_eq!(p_shrunk, vec![10, 20]);
        assert_eq!(next_sweep_cursor(shrunk.len(), p_shrunk.len(), p_shrunk.last().copied(), None), 21);

        // 4. 4 ms 预算提前中断：游标精准停在未处理的 `broke_at`，下轮不跳过该项。
        let resume = next_sweep_cursor(set.len(), 1, Some(20), Some(30));
        assert_eq!(resume, 30);
        assert_eq!(sweep_window(&set, resume, 2).collect::<Vec<_>>(), vec![30, 40]);

        // 5. `usize::MAX` 地址边界：`wrapping_add(1)` 回绕至 `0`，避免下轮死循环重复命中 `usize::MAX`。
        let edge: BTreeSet<usize> = [10, usize::MAX].into_iter().collect();
        let e1: Vec<usize> = sweep_window(&edge, 20, 1).collect();
        assert_eq!(e1, vec![usize::MAX]);
        let next_after_max = next_sweep_cursor(edge.len(), e1.len(), e1.last().copied(), None);
        assert_eq!(next_after_max, 0);
        assert_eq!(sweep_window(&edge, next_after_max, 1).collect::<Vec<_>>(), vec![10]);

        // 6. `limit > set.len()` 时不产生重复元素，且扫满整表后游标归零。
        let full: Vec<usize> = sweep_window(&set, 35, 100).collect();
        assert_eq!(full, vec![40, 50, 10, 20, 30]);
        assert_eq!(next_sweep_cursor(set.len(), full.len(), full.last().copied(), None), 0);
    }

    #[cfg(windows)]
    #[test]
    fn live_textures_concurrent_stress_sync_drop_and_sweep() {
        use std::sync::atomic::{AtomicBool, Ordering::{Acquire, Release as AtomicRelease}};

        // RAII 守卫：确保即便任意写线程 panic 导致提前 unwind，也必在 `thread::scope` join 读线程前置 `done = true`。
        struct SetTrueOnDrop<'a>(&'a AtomicBool);
        impl Drop for SetTrueOnDrop<'_> {
            fn drop(&mut self) {
                self.0.store(true, AtomicRelease);
            }
        }

        let backing = Memory::zeroed(KIB_64, KIB_64).unwrap();
        let addr = backing.address();
        let desc = texture(64, 64, 28, 1);
        let done = AtomicBool::new(false);

        std::thread::scope(|s| {
            let done_ref = &done;
            let _stop_readers = SetTrueOnDrop(done_ref);
            // 2 个并发扫表线程：交替使用 `try_lock` 与 `lock` 持 `LIVE_TEXTURES` 解引用验证无悬垂、无死锁。
            for use_try in [true, false] {
                s.spawn(move || {
                    let mut cursor = 0usize;
                    while !done_ref.load(Acquire) {
                        let guard = if use_try {
                            match LIVE_TEXTURES.try_lock() {
                                Ok(g) => g,
                                Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
                                Err(std::sync::TryLockError::WouldBlock) => {
                                    std::thread::yield_now();
                                    continue;
                                }
                            }
                        } else {
                            live_textures()
                        };
                        let full_len = guard.len();
                        let mut scanned = 0usize;
                        let mut last_at = None;
                        for at in sweep_window(&guard, cursor, 64) {
                            scanned += 1;
                            last_at = Some(at);
                            // SAFETY: 持 `LIVE_TEXTURES` 锁期间资源绝不会被 `Drop for Resource` 释放。
                            let r = unsafe { &*(at as *const Resource) };
                            assert_ne!(r.desc.dimension, BUFFER);
                            let _ = r.host.has_host.load(Acquire);
                            if let Ok(made) = r.host.made.try_lock() {
                                let _ = made.is_some();
                            }
                        }
                        cursor = next_sweep_cursor(full_len, scanned, last_at, None);
                        drop(guard);
                    }
                });
            }

            // 2 个并发写线程：高频创建纹理、交替挂载/清空 `has_host` + `sync_live_texture` 并 `Drop`。
            let writers: Vec<_> = (0..2)
                .map(|_| {
                    s.spawn(|| {
                        for i in 0..250u32 {
                            let mut out = std::ptr::null();
                            assert_eq!(
                                create_at_address(
                                    std::ptr::null(),
                                    addr,
                                    &desc,
                                    0,
                                    std::ptr::null(),
                                    &RESOURCE_IIDS[0],
                                    &mut out,
                                ),
                                S_OK
                            );
                            let at = out as usize;
                            // 交替制造活副本与替换/释放路径，并在释放前结束对 `Resource` 的借用。
                            {
                                let r = resource(out);
                                r.host.has_host.store(true, AtomicRelease);
                                sync_live_texture(at, r);
                                if i.is_multiple_of(2) {
                                    r.host.has_host.store(false, AtomicRelease);
                                    sync_live_texture(at, r);
                                    if i.is_multiple_of(4) {
                                        r.host.has_host.store(true, AtomicRelease);
                                        sync_live_texture(at, r);
                                    }
                                }
                            }
                            // 偶轮在归还堆块前确定性断言两表移除（对并发地址复用免疫）；
                            // 奇轮走真实 COM `Release` 路径压测分配器复用的高并发场景。
                            if i.is_multiple_of(2) {
                                drop_resource_and_verify_removed(out);
                            } else {
                                assert_eq!(slot::<Release>(out, 0x10)(out), 0);
                            }
                        }
                    })
                })
                .collect();

            for writer in writers {
                writer.join().unwrap();
            }
        });
        drop(backing);
    }

    #[cfg(windows)]
    #[test]
    fn sweep_phase_budgets_keep_eviction_independent_and_respect_emergency() {
        // 阶段一扫描预算必须严格小于阶段二驱逐预算，且活副本窗口不应过大。
        assert!(SWEEP_SCAN_BUDGET_US < SWEEP_LOCK_BUDGET_US);
        assert!(LIVE_PRESSURE_SWEEP_WINDOW <= PRESSURE_SWEEP_WINDOW);
        assert!(LIVE_PRESSURE_SWEEP_WINDOW >= 2_048);

        // 常规态：独立计时各按各自预算触发截断。
        assert!(!sweep_phase_budget_exceeded(SWEEP_SCAN_BUDGET_US - 1, SWEEP_SCAN_BUDGET_US, false));
        assert!(sweep_phase_budget_exceeded(SWEEP_SCAN_BUDGET_US, SWEEP_SCAN_BUDGET_US, false));
        // 即使阶段一用满 1.5 ms，阶段二独立计时从 0 起步仍有完整 4 ms 驱逐预算。
        assert!(!sweep_phase_budget_exceeded(0, SWEEP_LOCK_BUDGET_US, false));
        assert!(!sweep_phase_budget_exceeded(SWEEP_LOCK_BUDGET_US - 1, SWEEP_LOCK_BUDGET_US, false));
        assert!(sweep_phase_budget_exceeded(SWEEP_LOCK_BUDGET_US, SWEEP_LOCK_BUDGET_US, false));

        // 紧急显存压力态：两阶段均不得被软时间预算提前截断。
        assert!(!sweep_phase_budget_exceeded(SWEEP_SCAN_BUDGET_US * 10, SWEEP_SCAN_BUDGET_US, true));
        assert!(!sweep_phase_budget_exceeded(SWEEP_LOCK_BUDGET_US * 10, SWEEP_LOCK_BUDGET_US, true));
    }

    #[cfg(windows)]
    #[test]
    fn pressure_sweep_streak_skips_cooldown_when_eviction_was_budget_cut() {
        let full_len = 8_000usize;
        let most = 256 << 20;

        // 阶段二因软时间预算或锁检查上限提前截断（仍有未评估候选）时，即使当轮释放 < 4 MiB
        // 且 scanned >= full_len，也绝不可误触发 2 秒空扫冷却导致显存池饿死。
        let (s_cut, cool_cut) = advance_pressure_sweep_streak_with_cut(
            full_len,
            full_len,
            0,
            most,
            4_000,
            true,
        );
        assert_eq!((s_cut, cool_cut), (4_000, false));

        // 阶段二完整评估完所有候选且依然释放不足 4 MiB 时，才允许进入冷却。
        let (s_done, cool_done) = advance_pressure_sweep_streak_with_cut(
            full_len,
            LIVE_PRESSURE_SWEEP_WINDOW,
            0,
            most,
            s_cut,
            false,
        );
        assert_eq!((s_done, cool_done), (0, true));

        // 若阶段二在被截断前已释放 >= 4 MiB，则立即重置连续空扫计数。
        let (s_ok, cool_ok) = advance_pressure_sweep_streak_with_cut(
            full_len,
            LIVE_PRESSURE_SWEEP_WINDOW,
            MIN_PRESSURE_SWEEP_PROGRESS_BYTES,
            most,
            4_000,
            true,
        );
        assert_eq!((s_ok, cool_ok), (0, false));
    }

    #[cfg(windows)]
    #[test]
    fn eviction_sort_key_prioritizes_sparsest_tail_blocks_before_dense_lru() {
        const MIB: u64 = 1 << 20;
        // 56 MiB 空闲的尾块（仅剩 8 MiB 活纹理）应排在 40 MiB 尾块前，即使后者时间戳更旧。
        let tail_56_new = eviction_sort_key(56 * MIB, 500);
        let tail_40_old = eviction_sort_key(40 * MIB, 10);
        // 24 MiB 空闲的中空块排在半空以上尾块之后、高密块之前。
        let mid_24 = eviction_sort_key(24 * MIB, 1);
        // 高密块（<16 MiB 空闲）与非池化纹理（0）回归纯 LRU 排序。
        let dense_old = eviction_sort_key(4 * MIB, 20);
        let standalone_new = eviction_sort_key(0, 100);
        assert!(tail_56_new < tail_40_old);
        assert!(tail_40_old < mid_24);
        assert!(mid_24 < dense_old);
        assert!(dense_old < standalone_new);

        // 双池聚块优先级：64 MiB 大稀疏尾块（Tier 0）> 16 MiB 小稀疏尾块与 64 MiB 中空块（Tier 1）> 高密/非池化（Tier 2）。
        let snap = crate::pool::BlockFreeSnapshot {
            large: vec![48 * MIB, 24 * MIB, 8 * MIB],
            small: vec![12 * MIB, 4 * MIB],
        };
        let large_tail = eviction_sort_key_for_pool(crate::pool::encode_pool_block(0, false), &snap, 999);
        let small_tail = eviction_sort_key_for_pool(crate::pool::encode_pool_block(0, true), &snap, 500);
        let large_mid = eviction_sort_key_for_pool(crate::pool::encode_pool_block(1, false), &snap, 10);
        let small_dense = eviction_sort_key_for_pool(crate::pool::encode_pool_block(1, true), &snap, 5);
        let large_dense = eviction_sort_key_for_pool(crate::pool::encode_pool_block(2, false), &snap, 20);
        assert!(large_tail < small_tail);
        assert!(small_tail < large_mid);
        assert!(large_mid < small_dense);
        assert!(small_dense < large_dense);
    }

    #[cfg(windows)]
    #[test]
    fn reduced_queue_deduplicates_removes_and_requeues_in_fifo_order() {
        let mut q = ReducedQueue::new();
        assert!(q.push(0x1000));
        assert!(!q.push(0x1000)); // 去重
        assert!(q.push(0x2000));
        assert!(q.push(0x3000));
        assert_eq!(q.len(), 3);
        // 模拟 `Drop for Resource` 提前摘除中途释放的纹理。
        assert!(q.remove(0x2000));
        assert!(!q.remove(0x2000));
        assert_eq!(q.len(), 2);
        assert_eq!(q.pop(), Some(0x1000));
        // 中途显存再次吃紧时放回队首。
        q.push_front(0x1000);
        assert_eq!(q.pop(), Some(0x1000));
        assert_eq!(q.pop(), Some(0x3000));
        assert_eq!(q.pop(), None);
        assert_eq!(q.len(), 0);
        // 验证公开接口 `host_resource_outcome` 在空指针输入上返回 `None`。
        assert!(matches!(host_resource_outcome(std::ptr::null_mut()), HostResourceOutcome::None));
    }

    #[cfg(windows)]
    #[test]
    fn reduced_queue_auto_recovers_placed_texture_when_room_returns() {
        use std::sync::atomic::Ordering::Relaxed;
        // 复用独立构造的 256x256 BC7 纹理，验证 `reduce_levels -> recover_reduced_step` 自动升清。
        let Some(_host) = crate::host::host() else { return };
        let desc = [3u32, 0, 0, 0, 256, 0, 256, 0x9_0001, 98, 1, 0, 0x105, 0, 0];
        let bytes = placed_bytes(&desc).unwrap() as usize;
        let backing = vec![0x5au8; bytes];
        let tex = texture_at(backing.as_ptr() as u64, &desc).unwrap();
        let before_restored = REDUCED_COUNTS[1].load(Relaxed);

        reduce_levels(backing.as_ptr() as u64, &desc, 2);
        let r = resource(tex);
        assert_eq!(r.host.reduced.load(Relaxed), 2);
        assert!(r.host.in_reduced_queue.load(Relaxed));
        // 先创建降级低 mip 副本，确保 `base > 0`。
        let copy = host_copy(tex).unwrap();
        assert!(copy.base >= 2);
        drop(copy);

        // 模拟显存空间恢复且无高压锁存 -> 自动恢复并清空降级标记。
        LAST_ROOM.store(true, Relaxed);
        note_allow_new_texture_heap(true);
        let n = recover_reduced_step(64);
        assert!(n >= 1);
        assert_eq!(r.host.reduced.load(Relaxed), 0);
        assert!(!r.host.in_reduced_queue.load(Relaxed));
        assert!(REDUCED_COUNTS[1].load(Relaxed) > before_restored);
        assert!(made_copy(tex).is_none());
        drop(backing);
    }

    #[cfg(windows)]
    #[test]
    fn bump_tex_desc_epoch_isolates_single_shard() {
        use std::sync::atomic::Ordering::Acquire;

        let res_a = 0x1000_0040usize;
        let res_b = 0x1000_0080usize;
        let bucket_a = tex_desc_bucket(res_a);
        let bucket_b = tex_desc_bucket(res_b);
        assert_ne!(bucket_a, bucket_b);

        let before: [u64; 64] = std::array::from_fn(|i| TEX_DESC_EPOCH[i].0.load(Acquire));
        const BUMPS: u64 = 16;
        for _ in 0..BUMPS {
            bump_tex_desc_epoch(res_a);
        }
        let after: [u64; 64] = std::array::from_fn(|i| TEX_DESC_EPOCH[i].0.load(Acquire));

        assert!(
            after[bucket_a] >= before[bucket_a] + BUMPS,
            "target texture shard must advance by at least {BUMPS}"
        );
        // 其余 63 个分片不得跟随全表递增（容忍并发单测偶发触发个别分片 1~2 次）。
        let mut unaffected = 0usize;
        for (i, (&b, &a)) in before.iter().zip(after.iter()).enumerate() {
            if i == bucket_a {
                continue;
            }
            assert!(
                a < b + BUMPS,
                "unrelated shard {i} advanced by {} (global bump regression)",
                a - b
            );
            if a == b {
                unaffected += 1;
            }
        }
        assert!(unaffected >= 58, "expected isolated single-shard bump, only {unaffected}/63 untouched");
    }

    #[cfg(windows)]
    #[test]
    fn dual_pool_hole_admission_never_masks_large_starvation_with_small_holes() {
        const MIB: u64 = 1 << 20;
        const KIB: u64 = 1 << 10;
        assert_eq!(LARGE_HOLE_PROBE_BYTES, 2 * MIB);
        assert_eq!(SMALL_HOLE_PROBE_BYTES, 64 * KIB);

        let budget = 15_000 * MIB;
        let used_90 = budget * 90 / 100;
        let snap_high = compute_vram_pressure(budget, used_90, 0, 900 * MIB, 0, 0, 0, false);
        assert!(snap_high.raw_high_pressure);
        assert!(!snap_high.allow_new_texture_heap);

        let small_only = crate::pool::DualPoolHoles { large: false, small: true };
        let large_only = crate::pool::DualPoolHoles { large: true, small: false };
        let both = crate::pool::DualPoolHoles { large: true, small: true };
        let none = crate::pool::DualPoolHoles { large: false, small: false };

        // 16 MiB 小池存在数百 MiB 空洞（或大池仅剩 <2 MiB 碎片空洞使 `holes.large == false`）时，绝不能误放行。
        assert!(!room_allows_with_dual_holes(snap_high, DEFAULT_TEXTURE_ROOM_PCT, small_only));
        assert!(pool_hole_allows_tier(snap_high, DEFAULT_TEXTURE_ROOM_PCT, small_only, true));
        assert!(!pool_hole_allows_tier(snap_high, DEFAULT_TEXTURE_ROOM_PCT, large_only, true));
        assert!(room_allows_with_dual_holes(snap_high, DEFAULT_TEXTURE_ROOM_PCT, large_only));
        assert!(room_allows_with_dual_holes(snap_high, DEFAULT_TEXTURE_ROOM_PCT, both));
        assert!(!room_allows_with_dual_holes(snap_high, DEFAULT_TEXTURE_ROOM_PCT, none));

        // 95% 紧急空洞红线以上即便双池均有空洞也必须严格拒绝。
        let used_95 = budget / 100 * RAW_HOLE_REUSE_REDLINE_PCT;
        let snap_95 = compute_vram_pressure(budget, used_95, 0, 900 * MIB, 0, 0, 0, true);
        assert!(!room_allows_with_dual_holes(snap_95, DEFAULT_TEXTURE_ROOM_PCT, both));
        assert!(!pool_hole_allows_tier(snap_95, DEFAULT_TEXTURE_ROOM_PCT, both, true));
    }

    #[cfg(windows)]
    #[test]
    fn directed_eviction_sort_key_prioritizes_starved_pool_including_full_blocks() {
        const MIB: u64 = 1 << 20;
        let snap = crate::pool::BlockFreeSnapshot {
            large: vec![40 * MIB, 20 * MIB, 0],
            small: vec![12 * MIB, 6 * MIB, 0],
        };
        let l_tail = crate::pool::encode_pool_block(0, false);
        let l_mid = crate::pool::encode_pool_block(1, false);
        let l_full = crate::pool::encode_pool_block(2, false);
        let s_tail = crate::pool::encode_pool_block(0, true);
        let s_mid = crate::pool::encode_pool_block(1, true);
        let s_full = crate::pool::encode_pool_block(2, true);
        let standalone = u32::MAX;

        // 大池饥饿：大池尾块（Tier 0）< 富余小池尾块/中空大块（Tier 1）< 满载大块（Tier 2）< 满载小块与非池化（Tier 3）。
        let k_l_tail = eviction_sort_key_for_pool_directed(l_tail, &snap, 999, StarvedPool::Large);
        let k_s_tail = eviction_sort_key_for_pool_directed(s_tail, &snap, 900, StarvedPool::Large);
        let k_l_mid = eviction_sort_key_for_pool_directed(l_mid, &snap, 800, StarvedPool::Large);
        let k_l_full = eviction_sort_key_for_pool_directed(l_full, &snap, 500, StarvedPool::Large);
        let k_s_full = eviction_sort_key_for_pool_directed(s_full, &snap, 1, StarvedPool::Large);
        let k_alone = eviction_sort_key_for_pool_directed(standalone, &snap, 2, StarvedPool::Large);
        assert!(k_l_tail < k_s_tail);
        assert!(k_s_tail < k_l_mid);
        assert!(k_l_mid < k_l_full);
        assert!(k_l_full < k_s_full);
        assert!(k_l_full < k_alone);

        // 小池饥饿：小池尾块（Tier 0）< 富余大池尾块/中空小块（Tier 1）< 满载小块（Tier 2）< 满载大块与非池化（Tier 3）。
        let ks_s_tail = eviction_sort_key_for_pool_directed(s_tail, &snap, 999, StarvedPool::Small);
        let ks_l_tail = eviction_sort_key_for_pool_directed(l_tail, &snap, 900, StarvedPool::Small);
        let ks_s_mid = eviction_sort_key_for_pool_directed(s_mid, &snap, 800, StarvedPool::Small);
        let ks_s_full = eviction_sort_key_for_pool_directed(s_full, &snap, 500, StarvedPool::Small);
        let ks_l_full = eviction_sort_key_for_pool_directed(l_full, &snap, 1, StarvedPool::Small);
        let ks_alone = eviction_sort_key_for_pool_directed(standalone, &snap, 2, StarvedPool::Small);
        assert!(ks_s_tail < ks_l_tail);
        assert!(ks_l_tail < ks_s_mid);
        assert!(ks_s_mid < ks_s_full);
        assert!(ks_s_full < ks_l_full);
        assert!(ks_s_full < ks_alone);

        // 无失衡时与原有默认聚块排序完全等价。
        for blk in [l_tail, l_mid, l_full, s_tail, s_mid, s_full, standalone] {
            assert_eq!(
                eviction_sort_key_for_pool_directed(blk, &snap, 42, StarvedPool::None),
                eviction_sort_key_for_pool(blk, &snap, 42)
            );
        }
    }

    #[cfg(windows)]
    #[test]
    fn pinned_sweep_cooldown_skips_until_expiry_and_bypasses_on_emergency() {
        let now = 100_000u64;
        // 未打标记（0）直接允许巡检。
        assert!(pinned_sweep_cooled_down(now, 0, false));
        // 标记冷却期内常规巡检跳过，紧急压力立即绕过。
        let skip_until = now.saturating_add(PINNED_SWEEP_COOLDOWN_MS);
        assert!(!pinned_sweep_cooled_down(now, skip_until, false));
        assert!(!pinned_sweep_cooled_down(skip_until - 1, skip_until, false));
        assert!(pinned_sweep_cooled_down(now, skip_until, true));
        assert!(pinned_sweep_cooled_down(skip_until - 1, skip_until, true));
        // 冷却期届满后立即重新放行，保证外部解钉后可及时回收。
        assert!(pinned_sweep_cooled_down(skip_until, skip_until, false));
        assert!(pinned_sweep_cooled_down(skip_until + 1, skip_until, false));
    }

    #[cfg(windows)]
    #[test]
    fn pinned_block_cooldown_demotes_tail_block_for_30s_and_bypasses_on_emergency() {
        const MIB: u64 = 1 << 20;
        assert!(!sweep_phase_budget_exceeded(1_999, SWEEP_LOCK_BUDGET_US, false));
        assert!(sweep_phase_budget_exceeded(2_000, SWEEP_LOCK_BUDGET_US, false));
        assert!(!sweep_phase_budget_exceeded(2_000, SWEEP_LOCK_BUDGET_US, true));

        // 使用高索引槽位避免干扰其他并发单测，并在末尾归零。
        const SLOT_PINNED: usize = 500;
        const SLOT_EMPTYABLE: usize = 501;
        let s_pinned = crate::pool::encode_pool_block(SLOT_PINNED, true);
        let s_emptyable = crate::pool::encode_pool_block(SLOT_EMPTYABLE, true);
        let s_dense = crate::pool::encode_pool_block(2, true);
        let l_dense = crate::pool::encode_pool_block(2, false);

        let mut small_free = vec![0u64; SLOT_EMPTYABLE + 1];
        small_free[2] = 2 * MIB; // 未降权饥饿稠密小块（< 25% 空闲 -> Tier 2）
        small_free[SLOT_PINNED] = 14 * MIB; // 90% 空闲但含钉死 bindless 纹理
        small_free[SLOT_EMPTYABLE] = 10 * MIB; // 可整块排空的小池尾块
        let snap = crate::pool::BlockFreeSnapshot {
            large: vec![0, 0, 0],
            small: small_free,
        };

        let now = 500_000u64;
        assert_eq!(now.saturating_add(PINNED_SWEEP_COOLDOWN_MS), now + 30_000);
        PINNED_SMALL_BLOCK_UNTIL_MS[SLOT_PINNED].store(0, std::sync::atomic::Ordering::Relaxed);
        PINNED_SMALL_BLOCK_UNTIL_MS[SLOT_EMPTYABLE].store(0, std::sync::atomic::Ordering::Relaxed);
        assert!(!is_pool_block_pinned_cooldown(s_pinned, now, false));

        // 命中钉住纹理前，90% 空闲块排在 62.5% 空闲块之前。
        let raw_pinned = eviction_sort_key_for_pool_directed(s_pinned, &snap, 100, StarvedPool::Small);
        let raw_emptyable = eviction_sort_key_for_pool_directed(s_emptyable, &snap, 900, StarvedPool::Small);
        let raw_s_dense = eviction_sort_key_for_pool_directed(s_dense, &snap, 500, StarvedPool::Small);
        let raw_l_dense = eviction_sort_key_for_pool_directed(l_dense, &snap, 1, StarvedPool::Small);
        assert!(raw_pinned < raw_emptyable);

        // 记录块级 30s 钉死冷却后：非紧急态下 `s_pinned` 降权至 `(2, u64::MAX, used)`，
        // 排在可排空尾块 `s_emptyable` 与未降权饥饿稠密小块之后、非饥饿大块（Tier 3）之前。
        note_pinned_pool_block(s_pinned, now);
        assert!(is_pool_block_pinned_cooldown(s_pinned, now, false));
        assert!(is_pool_block_pinned_cooldown(s_pinned, now + PINNED_SWEEP_COOLDOWN_MS - 1, false));
        assert!(!is_pool_block_pinned_cooldown(s_pinned, now + PINNED_SWEEP_COOLDOWN_MS, false));
        // 紧急压力立即绕过降权。
        assert!(!is_pool_block_pinned_cooldown(s_pinned, now, true));

        let demoted = demote_pinned_block_sort_key(
            raw_pinned,
            is_pool_block_pinned_cooldown(s_pinned, now, false),
        );
        assert_eq!(demoted, (2, u64::MAX, 100));
        assert!(raw_emptyable < demoted);
        assert!(raw_s_dense < demoted);
        assert!(demoted < raw_l_dense);

        // 无失衡场景下，降权尾块亦严格排在普通未降权稠密块 `(2, 0, used)` 之后。
        let raw_none_pinned = eviction_sort_key_for_pool_directed(s_pinned, &snap, 100, StarvedPool::None);
        let raw_none_dense = eviction_sort_key_for_pool_directed(s_dense, &snap, 500, StarvedPool::None);
        let demoted_none = demote_pinned_block_sort_key(
            raw_none_pinned,
            is_pool_block_pinned_cooldown(s_pinned, now, false),
        );
        assert_eq!(demoted_none, (2, u64::MAX, 100));
        assert!(raw_none_dense < demoted_none);

        // 紧急压力与冷却届满后均恢复原 Tier 0 排序键。
        assert_eq!(
            demote_pinned_block_sort_key(raw_pinned, is_pool_block_pinned_cooldown(s_pinned, now, true)),
            raw_pinned
        );
        assert_eq!(
            demote_pinned_block_sort_key(
                raw_pinned,
                is_pool_block_pinned_cooldown(s_pinned, now + PINNED_SWEEP_COOLDOWN_MS, false)
            ),
            raw_pinned
        );

        PINNED_SMALL_BLOCK_UNTIL_MS[SLOT_PINNED].store(0, std::sync::atomic::Ordering::Relaxed);
        PINNED_SMALL_BLOCK_UNTIL_MS[SLOT_EMPTYABLE].store(0, std::sync::atomic::Ordering::Relaxed);
    }

    #[cfg(windows)]
    #[test]
    fn host_texture_upload_state_is_deterministic_and_never_blocks_gpu_targets() {
        // 1. RTV / DSV / UAV（`!filled`）、MSAA、不可 CPU 解平铺/XOR、以及已由 GPU 写入的目标均创建即就绪。
        assert_eq!(initial_upload_state(false, 1, true, false), HostTexture::UPLOAD_READY);
        assert_eq!(initial_upload_state(true, 4, true, false), HostTexture::UPLOAD_READY);
        assert_eq!(initial_upload_state(true, 1, false, false), HostTexture::UPLOAD_READY);
        assert_eq!(initial_upload_state(true, 1, true, true), HostTexture::UPLOAD_READY);
        // 常规可上传客体流式纹理初始严格为 `UPLOAD_PENDING`。
        assert_eq!(initial_upload_state(true, 1, true, false), HostTexture::UPLOAD_PENDING);

        // 2. 确定性提交号就绪判定：未上传状态永不因墙钟或提交号推进而误放行。
        assert!(!upload_state_gpu_ready(HostTexture::UPLOAD_PENDING, 0));
        assert!(!upload_state_gpu_ready(HostTexture::UPLOAD_PENDING, u64::MAX));
        assert!(upload_state_gpu_ready(HostTexture::UPLOAD_READY, 0));
        assert!(!upload_state_gpu_ready(10, 9));
        assert!(upload_state_gpu_ready(10, 10));
        assert!(upload_state_gpu_ready(10, 100));

        // 3. 实机 D3D12 宿主副本验证：新建流式纹理即使无墙钟超时也保持未上传；首传后立即放行；
        //    RTV/UAV 目标纹理创建即就绪；`mark_host_written` 立即放行 GPU 拷贝目标。
        let Some(_host) = crate::host::host() else { return };
        let stream_desc = [3u32, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0];
        let stream_bytes = placed_bytes(&stream_desc).unwrap() as usize;
        let stream_buf = Box::leak(vec![0x33u8; stream_bytes].into_boxed_slice());
        let stream_tex = texture_at(stream_buf.as_ptr() as u64, &stream_desc).unwrap();
        // 尚未创建宿主副本（`made_copy == None`）时，只读判定必须识别流式纹理仍未完成首传且不触发分配。
        assert!(made_copy(stream_tex).is_none());
        assert!(needs_initial_upload(stream_tex));
        assert!(!is_texture_uploaded_on_gpu(stream_tex));
        assert!(made_copy(stream_tex).is_none());
        let stream_copy = host_copy(stream_tex).unwrap();
        assert!(stream_copy.is_never_uploaded());
        assert!(!stream_copy.is_uploaded_on_gpu());
        // 模拟提交号尚未落地时不可直绑标题堆，落地后立即放行。
        let future_sub = crate::host::submissions().1.saturating_add(50);
        stream_copy.mark_uploaded_in_submission(future_sub);
        assert!(!stream_copy.is_never_uploaded());
        assert!(!stream_copy.is_uploaded_on_gpu());
        stream_copy.mark_uploaded_ready();
        assert!(stream_copy.is_uploaded_on_gpu());

        // GPU 拷贝目标经 `mark_host_written` 立即就绪。
        let copy_dst_buf = Box::leak(vec![0u8; stream_bytes].into_boxed_slice());
        let copy_dst = texture_at(copy_dst_buf.as_ptr() as u64, &stream_desc).unwrap();
        let copy_dst_host = host_copy(copy_dst).unwrap();
        assert!(copy_dst_host.is_never_uploaded());
        assert!(mark_host_written(copy_dst));
        assert!(!copy_dst_host.is_never_uploaded());
        assert!(copy_dst_host.is_uploaded_on_gpu());

        // RTV / DSV / UAV（flags bit 0..2）创建即就绪，绝不被误拦。
        for flags in [1u32, 2u32, 4u32] {
            let mut rt_desc = [3u32, 0, 0, 0, 64, 0, 64, 0x1_0001, 28, 1, 0, 0, flags, 0];
            if flags == 2 {
                rt_desc[8] = 40; // DXGI_FORMAT_D32_FLOAT
            }
            let rt_buf = Box::leak(vec![0u8; 64 * 64 * 4].into_boxed_slice());
            let rt_tex = texture_at(rt_buf.as_ptr() as u64, &rt_desc).unwrap();
            let rt_copy = host_copy(rt_tex).unwrap();
            assert!(!rt_copy.is_never_uploaded(), "flags={flags} 目标纹理创建即就绪");
            assert!(rt_copy.is_uploaded_on_gpu(), "flags={flags} 目标纹理绝不被首传守卫拦截");
        }
    }
}
