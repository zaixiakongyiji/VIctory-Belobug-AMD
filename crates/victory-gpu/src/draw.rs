//! Draws on the host GPU (decision 0007, step 3). A list keeps the state
//! the title sets for its draws (pipeline, descriptor heaps, root
//! arguments, vertex and index buffers, targets); each draw then brings the
//! host list up to date: the host pipeline and our root signature, the
//! user data the translated shaders read, the host copies of the buffers
//! and descriptors they read, and the states of the textures involved.
//! State the host keeps across draws (viewports, scissors, blend factor,
//! stencil reference, topology, targets) is set on the host list as the
//! title sets it.

use std::sync::atomic::{AtomicU64, Ordering};

use victory_shader::resource::RootIndexedView;
use victory_shader::{ResourceType, RootType, UsedResource};

use crate::descriptor::View;
use crate::descriptor::host::TextureRecheck;
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::Interface;

use crate::host::HostList;
use crate::object::This;
use crate::pipeline::host::HostPipeline;

/// 256 槽紧凑位图（覆盖 `k < 256`，涵盖 `k = 86` 全局大表 0 的静态 SRV/纹理/物化槽位）。
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
struct SlotMask([u64; 4]);

impl SlotMask {
    const CAP: u32 = 256;

    #[inline]
    const fn empty() -> Self {
        Self([0; 4])
    }

    #[inline]
    fn from_range(n: u32) -> Self {
        let mut out = Self::empty();
        let capped = n.min(Self::CAP);
        let full_words = (capped >> 6) as usize;
        for w in &mut out.0[..full_words] {
            *w = u64::MAX;
        }
        let rem = capped & 63;
        if rem != 0 && full_words < 4 {
            out.0[full_words] = (1u64 << rem) - 1;
        }
        out
    }

    #[inline]
    fn is_empty(self) -> bool {
        (self.0[0] | self.0[1] | self.0[2] | self.0[3]) == 0
    }

    #[inline]
    fn set(&mut self, k: u32) {
        debug_assert!(k < Self::CAP);
        self.0[(k >> 6) as usize] |= 1u64 << (k & 63);
    }

    #[inline]
    fn contains(self, k: u32) -> bool {
        k < Self::CAP && (self.0[(k >> 6) as usize] & (1u64 << (k & 63))) != 0
    }

    #[inline]
    fn or_assign(&mut self, rhs: Self) {
        self.0[0] |= rhs.0[0];
        self.0[1] |= rhs.0[1];
        self.0[2] |= rhs.0[2];
        self.0[3] |= rhs.0[3];
    }

    #[inline]
    fn intersect(self, rhs: Self) -> Self {
        Self([
            self.0[0] & rhs.0[0],
            self.0[1] & rhs.0[1],
            self.0[2] & rhs.0[2],
            self.0[3] & rhs.0[3],
        ])
    }

    #[inline]
    fn and_not(self, rhs: Self) -> Self {
        Self([
            self.0[0] & !rhs.0[0],
            self.0[1] & !rhs.0[1],
            self.0[2] & !rhs.0[2],
            self.0[3] & !rhs.0[3],
        ])
    }

    #[inline]
    fn is_subset_of(self, superset: Self) -> bool {
        self.and_not(superset).is_empty()
    }

    #[inline]
    fn intersects(self, rhs: Self) -> bool {
        !self.intersect(rhs).is_empty()
    }

    #[inline]
    fn for_each(self, mut f: impl FnMut(u32)) {
        for (wi, &word) in self.0.iter().enumerate() {
            let mut m = word;
            let base = (wi as u32) << 6;
            while m != 0 {
                let b = m.trailing_zeros();
                m &= m - 1;
                f(base + b);
            }
        }
    }

    /// 将位图内连续置位区间合并为 `(run_start, run_len)`（含跨 64 位字边界），供 `slots_tabled` 批调。
    #[inline]
    fn for_each_run(self, mut f: impl FnMut(u32, u32)) {
        let mut cur_start: Option<u32> = None;
        let mut cur_end: u32 = 0;
        for (wi, &word) in self.0.iter().enumerate() {
            let mut m = word;
            let base = (wi as u32) << 6;
            while m != 0 {
                let tz = m.trailing_zeros();
                let run_len = (m >> tz).trailing_ones();
                let start = base + tz;
                let end = start + run_len;
                if let Some(cs) = cur_start {
                    if start == cur_end {
                        cur_end = end;
                    } else {
                        f(cs, cur_end - cs);
                        cur_start = Some(start);
                        cur_end = end;
                    }
                } else {
                    cur_start = Some(start);
                    cur_end = end;
                }
                let advance = tz + run_len;
                if advance >= 64 {
                    break;
                }
                m &= !((1u64 << advance) - 1);
            }
        }
        if let Some(cs) = cur_start {
            f(cs, cur_end - cs);
        }
    }
}

/// Shader interface metadata shared by every pipeline variant and draw.
pub(crate) struct TablePlan {
    groups: Vec<TableGroup>,
    // Direct entries can interleave slots. Preserve their declaration order
    // when recording resource reads, writes, and transitions.
    direct: Vec<(usize, usize)>,
}

struct TableGroup {
    slot: u8,
    has_cbv: bool,
    has_uav: bool,
    /// 本组所有静态声明是否均为纯 SRV（供 `TBL_DIRECT` 连续表级快跳环安全判定）。
    all_srv: bool,
    has_high_srv: bool,
    srv_mask: SlotMask,
    /// 本组静态声明（CBV/SRV/UAV）覆盖的 `k < 256` 槽位掩码，供 `FreshTable::populated_mask` 按需物化。
    used_mask: SlotMask,
    /// 是否存在 `k >= 256` 或非 8-dword 对齐的静态声明（此时退回 `0..n` 全量物化）。
    has_high_used: bool,
    max_dword: u32,
    entries: Vec<UsedResource>,
    indexed: Vec<RootIndexedView>,
    // Descriptor number -> first declaration, matching the bind-time search.
    by_descriptor: Vec<(u32, usize)>,
}

impl TablePlan {
    pub(crate) fn new(used: &[UsedResource], indexed: &[RootIndexedView]) -> Self {
        let mut slots: Vec<_> = used
            .iter()
            .filter(|u| u.root == RootType::Table)
            .map(|u| u.slot)
            .collect();
        slots.sort_unstable();
        slots.dedup();
        let mut groups: Vec<_> = slots
            .iter()
            .map(|&slot| TableGroup {
                slot,
                has_cbv: false,
                has_uav: false,
                all_srv: true,
                has_high_srv: false,
                srv_mask: SlotMask::empty(),
                used_mask: SlotMask::empty(),
                has_high_used: false,
                max_dword: 0,
                entries: Vec::new(),
                by_descriptor: Vec::new(),
                indexed: indexed.iter().filter(|v| v.table_slot == slot).copied().collect(),
            })
            .collect();
        let mut direct = Vec::new();
        for &u in used.iter().filter(|u| u.root == RootType::Table) {
            let i = slots
                .binary_search(&u.slot)
                .expect("table slot collected from these declarations");
            let group = &mut groups[i];
            let k = u.table_offset_dwords / 8;
            let aligned_in_mask = k < SlotMask::CAP && u.table_offset_dwords.is_multiple_of(8);
            if aligned_in_mask {
                group.used_mask.set(k);
            } else {
                group.has_high_used = true;
            }
            match u.kind {
                ResourceType::Cbv => {
                    group.has_cbv = true;
                    group.all_srv = false;
                }
                ResourceType::Uav => {
                    group.has_uav = true;
                    group.all_srv = false;
                }
                ResourceType::Srv => {
                    if aligned_in_mask {
                        group.srv_mask.set(k);
                    } else {
                        group.has_high_srv = true;
                    }
                }
                _ => {
                    group.has_high_srv = true;
                    group.all_srv = false;
                }
            }
            group.max_dword = group.max_dword.max(u.table_offset_dwords);
            direct.push((i, group.entries.len()));
            group
                .by_descriptor
                .push((u.table_offset_dwords / 8, group.entries.len()));
            group.entries.push(u);
        }
        for group in &mut groups {
            group.by_descriptor.sort_unstable();
            group.by_descriptor.dedup_by_key(|item| item.0);
        }
        Self { groups, direct }
    }

    /// 合并同一管线多阶段（如 VS + PS）的 `TablePlan`，消除共享根表重复哈希/查表与 `n_vs < n_ps` 伪未命中；
    /// 若各阶段 `stores` 不一致、直读表可能膨胀 CBV 动态表长度、或同偏移资源类型冲突，则返回 `None` 退回逐阶段绑定。
    pub(crate) fn merge_stages(stages: &[crate::pipeline::host::Stage]) -> Option<Self> {
        if stages.len() < 2 {
            return None;
        }
        let first_stores = stages[0].translated().stores;
        if stages.iter().any(|s| s.translated().stores != first_stores) {
            return None;
        }
        let plans: Vec<&TablePlan> = stages.iter().map(|s| &s.translated().tables).collect();
        Self::merge_plans(&plans)
    }

    fn merge_plans(plans: &[&TablePlan]) -> Option<Self> {
        if plans.len() < 2 {
            return None;
        }
        // `(slot, any_cbv, max_cbv_dword, any_direct, max_direct_dword, direct_has_indexed)`
        let mut slot_info: Vec<(u8, bool, u32, bool, u32, bool)> = Vec::new();
        for plan in plans {
            for g in &plan.groups {
                if let Some(info) = slot_info.iter_mut().find(|x| x.0 == g.slot) {
                    if g.has_cbv {
                        info.1 = true;
                        info.2 = info.2.max(g.max_dword);
                    } else {
                        info.3 = true;
                        info.4 = info.4.max(g.max_dword);
                        info.5 |= !g.indexed.is_empty();
                    }
                } else if g.has_cbv {
                    slot_info.push((g.slot, true, g.max_dword, false, 0, false));
                } else {
                    slot_info.push((g.slot, false, 0, true, g.max_dword, !g.indexed.is_empty()));
                }
            }
        }
        for &(_, any_cbv, max_cbv_dword, any_direct, max_direct_dword, direct_has_indexed) in &slot_info {
            if any_cbv && any_direct && (max_direct_dword > max_cbv_dword || direct_has_indexed) {
                return None;
            }
        }
        let mut merged_used: Vec<UsedResource> = Vec::new();
        let mut merged_indexed: Vec<RootIndexedView> = Vec::new();
        for plan in plans {
            for &(gi, ei) in &plan.direct {
                let u = plan.groups[gi].entries[ei];
                if let Some(existing) = merged_used.iter().find(|e| {
                    e.root == u.root
                        && e.slot == u.slot
                        && e.table_offset_dwords == u.table_offset_dwords
                }) {
                    if existing.kind != u.kind {
                        return None;
                    }
                    continue;
                }
                merged_used.push(u);
            }
            for g in &plan.groups {
                for &idx in &g.indexed {
                    if !merged_indexed.contains(&idx) {
                        merged_indexed.push(idx);
                    }
                }
            }
        }
        Some(Self::new(&merged_used, &merged_indexed))
    }
}

impl TableGroup {
    fn entry(&self, descriptor: u32) -> Option<&UsedResource> {
        let i = self
            .by_descriptor
            .binary_search_by_key(&descriptor, |item| item.0)
            .ok()?;
        Some(&self.entries[self.by_descriptor[i].1])
    }

    fn needs_snapshot(&self, heap: &crate::descriptor::Heap, host_count: u32, table: u64) -> bool {
        let index_at = |dword: u32| {
            table
                .checked_add(u64::from(dword) * 4)
                .and_then(|end| heap.index(end))
        };
        match index_at(self.max_dword) {
            Some(i) => i >= host_count,
            None => self
                .entries
                .iter()
                .any(|u| index_at(u.table_offset_dwords).is_some_and(|i| i >= host_count)),
        }
    }
}

/// A root argument as the title set it.
#[derive(Debug, Clone, Default)]
enum Root {
    #[default]
    None,
    /// A descriptor table's first descriptor (an address in a heap).
    Table(u64),
    Constants(Vec<u32>),
    /// A root view's GPU address.
    View(u64),
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct VertexView {
    address: u64,
    size: u32,
    stride: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct IndexView {
    address: u64,
    size: u32,
    format: u32,
}

/// Host states of a depth target, and of a texture shaders read.
const DEPTH_WRITE: u32 = 0x10;
const DEPTH_READ: u32 = 0x20;
const SHADER_RESOURCE: u32 = 0x40 | 0x80;

thread_local! {
    /// Title ranges the command being prepared declared its shaders write
    /// (`Shadow::gpu_writes`), since its `State::bind`; `None` once more
    /// than [`EXACT_MOST`] (unknown: what ends a batch, [`exact`]).
    static PENDING_WRITES: std::cell::RefCell<Option<Vec<(u64, u64)>>> = const { std::cell::RefCell::new(Some(Vec::new())) };
    /// While a draw is prepared (`State::bind`, then its targets' states):
    /// the depth target the draw only tests (0: none, or one it writes),
    /// and whether a view its shaders read is of that same texture.
    static TESTED_DEPTH: std::cell::Cell<(usize, bool)> =
        const { std::cell::Cell::new((0, false)) };
    /// While a stage's tables are walked (`State::tables`): whether that
    /// stage's shader can store to buffers (`Translated::stores`).
    static STORES: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    /// While `State::early_textures` runs the texture pass: the
    /// milliseconds and the bytes that run may take, in place of the
    /// pass's own per frame.
    static PASS_BUDGET: std::cell::Cell<Option<(u64, u64, bool)>> = const { std::cell::Cell::new(None) };
    /// Incremented whenever this thread records a `Shadow::gpu_writes` step,
    /// invalidating per-list CBV page refresh deduplication in `State`.
    static GPU_WRITE_GEN: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// The milliseconds of every frame the pass that uploads textures picked
/// by index takes before a shader that picks by index has asked for it
/// (`VICTORY_EARLY_TEXTURES_MS`, 12; 0: never, as before), and the
/// milliseconds it may take just before a draw of the title's decoration
/// bake (`VICTORY_BAKE_TEXTURES_MS`, 1500; 0: nothing special).
///
/// The pass ran only from the first world frame on, where it met some
/// 24,000 slots at once and needed 60-80 frames for them. The title bakes
/// its characters' skin and decorations into textures of its own while it
/// loads, 159-1,165 frames before that (runs 156-174), with a pixel shader
/// that picks its sources by index: whatever was not on the card then was
/// baked as nothing, once, for the run. On the console a texture is there
/// when its bytes are.
fn early_budgets() -> (u64, u64) {
    static MS: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        let ms = |name: &str, default: u64| {
            std::env::var(name).ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(default)
        };
        (ms("VICTORY_EARLY_TEXTURES_MS", 12), ms("VICTORY_BAKE_TEXTURES_MS", 1500))
    })
}

/// Whether a draw of the title's bake finds the textures it picks by index
/// as title memory has them at that moment (`VICTORY_BAKE_EXACT=0`: as the
/// pass leaves them, as before). The pass looks at a slot whose memory was
/// written or mapped a frame or two later, by when the rest of it has
/// landed, and at one uploaded whole a few frames later again, for a title
/// that fills memory unnoticed: a bake in between took the bytes from before
/// (another texture's), and what it bakes stays: coloured specks all over
/// the waitress's face for the whole diner scene (run n01), none in other
/// runs. So the pass ahead of a bake takes those slots too, and its uploads
/// wait for title memory that is being remapped (`crate::texture` `BAKING`).
fn bake_exact() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BAKE_EXACT").is_none_or(|v| v != "0"))
}

/// Whether a texture found changed with nothing to tell of it is looked at
/// again in the next frame (`VICTORY_RECHECK_SOON=0`: after four, as
/// before).
fn recheck_soon() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RECHECK_SOON").is_none_or(|v| v != "0"))
}

/// Frames ahead the pass before a bake takes slots from that are due only
/// then ([`bake_exact`]): those of notices (1 and 2), and the first looks
/// again ([`RECHECK_FRAMES`]), these at the frame's first bake alone (a
/// look reads 48 KiB, and a frame bakes up to sixteen times).
const BAKE_AHEAD: [u64; 2] = [12, 2];

/// What [`crate::descriptor::host::HostHeap::texture_news`] said when the
/// pass before a bake last served all there was, plus one (0: it did not):
/// until something is new, the next bakes of the frame need no pass.
static BAKE_SERVED: AtomicU64 = AtomicU64::new(0);

/// The pixel shaders of the title's decoration bake (the title:
/// `PS_BakeDecorations_*`), by the first 16 hex digits of their hash as the
/// frame listings print it. They draw into a 256x256 corner of 2048x2048
/// targets and name no texture in a table.
const BAKE_PIXEL_SHADERS: [&str; 4] =
    ["c0a7fe77b1862e10", "0d1575a396dfe513", "b7cfd8dda91ebb6b", "280967ad158cee0b"];

/// 判断着色器哈希是否属于装饰烘焙像素着色器（供 `HostPipeline::new` 构建期预计算）。
#[inline]
pub(crate) fn is_bake_shader(hash: &str) -> bool {
    BAKE_PIXEL_SHADERS.contains(&hash)
}

/// Since the start: early runs of the texture pass, and those of them
/// made for a bake draw.
pub(crate) static EARLY_TEXTURE_PASSES: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// Whether a buffer range a shader names through an unordered access view
/// is given to shaders as written (snapshot before the submission, compare
/// and write back after) only if that shader's code can store to buffers.
/// The title binds buffers its shaders only read through such views, and
/// every range declared costs a snapshot and a compare of its bytes: 3.97
/// GB a frame in 31 submissions, 0.49 s of snapshots and 0.28 s of
/// comparing (run 28). On by default; `VICTORY_WRITE_SKIP=0` declares
/// every such range, as before.
fn write_skip() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WRITE_SKIP").is_none_or(|v| v != "0"))
}

/// `VICTORY_BATCH_EXACT` (on unless `0`): an indirect batch ([`batches`]) is
/// not ended by a command whose shaders store to buffers when that command
/// declared what it writes and none of it holds the arguments a later
/// execution of the batch reads; that execution opens a new batch instead.
/// Ended as before when the writes are not known (none declared, more than
/// [`EXACT_MOST`]). Run of 2026-11-28: 1,657 batches a frame, each our clamp
/// between two full waits (~37 ms of the frame's card time in indirect work).
fn exact() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BATCH_EXACT").is_none_or(|v| v != "0"))
}

/// `VICTORY_CLAMP_FENCED` (on unless `0`): a batch's clamp opened with
/// nothing that may write buffers recorded since the title's last barrier
/// group leaves out its own wait for every earlier shader write (the title's
/// was just made); its scratch buffer's move stays.
fn clamp_fenced() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CLAMP_FENCED").is_none_or(|v| v != "0"))
}

/// `VICTORY_BATCH_TRUST` (on unless `0`): a command whose shaders declared no
/// buffer writes ends no indirect batch. Run diag-ends3/4: ~890 batches a
/// frame were ended by compute passes binding only texture views (their
/// `stores` set by typed-buffer or undecoded code); the emulator copies back
/// only declared writes as well. Runs send1m(-trust): 24.9 -> 25.8 fps, p10
/// 20.8 -> 24.0. Shared memory grew with the submissions this lets into the
/// air until list scratch chunks went 4 -> 1 MiB: then 26.2 -> 29.6 fps
/// (runs chunk1m-notrust / chunk1m-trust1,2).
fn trust() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BATCH_TRUST").is_none_or(|v| v != "0"))
}

/// Written ranges a batch remembers before it is ended anyway.
const EXACT_MOST: usize = 64;

/// The command being prepared declared that its shaders write `len` bytes at
/// title address `at`.
pub(crate) fn note_write(at: u64, len: u64) {
    PENDING_WRITES.with_borrow_mut(|w| {
        if let Some(v) = w {
            if v.len() < EXACT_MOST {
                v.push((at, len));
            } else {
                *w = None;
            }
        }
    });
}

/// 清空本线程待消耗的缓冲写区间记录并复用已有 `Vec` 容量，消除每绘制一次堆分配/释放。
#[inline]
fn clear_writes() {
    PENDING_WRITES.with_borrow_mut(|w| match w {
        Some(v) => v.clear(),
        None => *w = Some(Vec::new()),
    });
}

/// A run of indirect records clamped in one pass ([`windows`]): the host
/// copy they came from (its number), their kind and stride, the offset of
/// the first in that copy, how many, and the list's scratch buffer that
/// holds them clamped, record `i` at `i * step`.
#[derive(Clone)]
struct Window {
    copy: u64,
    kind: u32,
    stride: u32,
    /// How far apart the records are in the copy, and in the scratch
    /// buffer: what the title walks them by ([`windows`]).
    step: u32,
    base: u64,
    records: u32,
    scratch: ID3D12Resource,
}

/// The most records clamped in one pass ([`windows`]).
const WINDOW_MOST: u64 = 64;

/// Whether indirect draws that read record after record of one argument
/// buffer are clamped a window at a time (`VICTORY_INDIRECT_WINDOW=1`; off
/// by default).
///
/// The title issues its mesh draws one record per call, each from the next
/// slot of the same argument buffer: 3,460 a frame in gameplay, and before
/// each our clamp ran as a compute dispatch of its own between two waits,
/// so the card went from drawing to compute and back for every record. In
/// the timing run of the lit scene (run 79) a shadow draw of next to
/// nothing cost 14-16 microseconds, 4,126 records a frame.
///
/// With the switch, when a draw asks for a record a short step after the
/// one drawn before, the clamp takes that record and the ones that step
/// apart after it (16, then twice as many each time, [`WINDOW_MOST`] at
/// most, never past the buffer) into
/// the list's scratch buffer in one pass, and the draws that follow read
/// their record there with no pass of ours and no barrier (the scratch
/// buffer stays readable as arguments until the next clamp), until one of
/// these: a compute
/// dispatch, a direct draw, an indirect call with a count buffer or more
/// than one record, a draw whose shaders can store to buffers, a record
/// outside the window, another host list.
///
/// The step is the one the title is seen to take, not the stride its
/// command signature names: it draws one record a call, for which the
/// stride means nothing, and the title names 12 bytes (the three
/// words of a mesh dispatch) for records it keeps 32 bytes apart (2,173 of
/// a frame's 3,349 mesh records in run 87's listed frame; 283 are 16
/// apart, which ends a window). Walked by the named stride the window
/// never opened: run 87, with the switch, still clamped 5,068 records a
/// frame one at a time.
///
/// What it costs the guard against garbage records: nothing against a
/// hang (every record is bounded as before and charged to the list's
/// budget as before), but the budget is charged when a window is clamped,
/// so also for records of the window's tail that are never drawn. Those
/// hold garbage in this title (slots of all ones: run 93 spent lists'
/// budgets on them and emptied the draws after), so in a window a record
/// that asks for more than can run is left empty and charges nothing
/// (`crate::indirect::bound_ahead`); a tail record that looks real is
/// charged what it asks, a few thousand of 2^27. And arguments the title's CPU side changes are seen as
/// before, at the next submission.
fn windows() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_INDIRECT_WINDOW").is_some_and(|v| v == "1"))
}

/// Whether indirect executions of one record are clamped in batches
/// (`crate::indirect::batch`; `VICTORY_INDIRECT_BATCH=0`: each on its own,
/// or in windows ([`windows`])).
///
/// A frame of gameplay has 4,809 indirect executions (a capture: 3,523 mesh
/// draws, 948 dispatches, 338 draws), and with the windows still 2,355
/// clamps: each a dispatch between two full waits, with the scratch buffer
/// moved twice. The replayed frame's 84.6 ms are 75.3 ms with the clamps in
/// 133 passes, and 77.7 ms in the 980 of this.
///
/// A batch is opened by the first execution after a point where arguments
/// may have changed, and all executions up to the next such point read
/// theirs from it, each exactly the record it asks for (windows guess which
/// are next, and clamp what they do not know). Arguments in buffers change
/// by dispatches and by draws whose shaders store to buffers; those end the
/// batch, so the record an execution reads is clamped after all that was
/// recorded before it, and the pass waits for all of it, exactly as the
/// clamp of its own did. Between two executions of a batch is no wait of
/// ours: there is nothing between them to wait for but draws that store to
/// no buffer.
///
/// `VICTORY_INDIRECT_BATCH=2`: a dispatch does not end the batch before the
/// title waits for it (a barrier, or a pipeline sync) or draws: what a
/// dispatch writes is not there for a later command without a wait, and
/// dispatches the title runs side by side (its tile classes, up to 92 at a
/// time) are not held up by waits of ours. Off: whether the title has ways
/// to wait that do not pass through its lists' methods is not known.
fn batches() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_INDIRECT_BATCH").as_deref() {
        Ok("0") => 0,
        Ok("2") => 2,
        _ => 1,
    })
}

/// The records clamped by the pass opened last ([`batches`]).
struct Batch {
    table: crate::indirect::batch::Table,
    scratch: ID3D12Resource,
    /// Dispatches since, which may have written arguments
    /// (`VICTORY_INDIRECT_BATCH=2`).
    wrote: bool,
    /// Title ranges written since the batch was clamped ([`exact`]).
    written: Vec<(u64, u64)>,
}

/// The host copies arguments were read from last: what a batch opens with,
/// as the executions after the first may read theirs from another one.
static ARGUMENT_COPIES: std::sync::Mutex<Vec<std::sync::Weak<crate::shadow::Shadow>>> = std::sync::Mutex::new(Vec::new());

/// [`ARGUMENT_COPIES`] that live, and `first` put in front of them.
fn argument_copies(first: &std::sync::Arc<crate::shadow::Shadow>) -> Vec<(u64, ID3D12Resource)> {
    let mut copies = ARGUMENT_COPIES.lock().unwrap_or_else(|e| e.into_inner());
    let live: Vec<_> = copies.iter().filter_map(std::sync::Weak::upgrade).filter(|s| s.id() != first.id()).collect();
    *copies = std::iter::once(first)
        .chain(&live)
        .take(crate::indirect::batch::SOURCES)
        .map(std::sync::Arc::downgrade)
        .collect();
    live.iter().map(|s| (s.id(), s.buffer.clone())).collect()
}

/// 单调递增的 `State` 复位世代号（从 1 起步，确保零初始化的缓存条目 `state_gen == 0` 绝不误命中）。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct ResetGen(u64);

impl Default for ResetGen {
    #[inline]
    fn default() -> Self {
        Self(1)
    }
}

/// Direct-mapped cache entry for an SRV direct-table slot already mirrored,
/// marked readable, and tabled at `epoch` (`buf_epoch` for buffers, `write_epoch` for textures)
/// in this list.
#[derive(Clone, Copy, Default)]
struct DirectSrvEntry {
    state_gen: u64,
    handle: u64,
    words: [u32; 3],
    tested_depth: usize,
    epoch: u64,
    is_buffer: bool,
    is_depth: bool,
    depth_hit: bool,
}

/// Direct-mapped cache entry for an SRV record `words` already marked readable
/// at `epoch` (`buf_epoch` for buffers, `write_epoch` for textures) in this list.
#[derive(Clone, Copy, Default)]
struct SrvReadableEntry {
    state_gen: u64,
    words: [u32; 3],
    tested_depth: usize,
    epoch: u64,
    is_buffer: bool,
    is_depth: bool,
    depth_hit: bool,
}

/// 提交后由 `list::Detached` 持有的动态描述符槽位批句柄（与 `State` 解耦，
/// 令 `State` 及其缓存与容器永久驻留 `List` 复用容量，不再整坨移入 `retire`）。
/// `kept` 保活本列表动态槽绑定的去重 COM 资源：`release()` 仅归还动态槽位号，
/// `kept` 留待 `list::Detached` 走完 `bury_lag` 后随 `Drop` 由异步 reaper 释放，严防 GPU UAF。
#[derive(Default)]
pub(crate) struct DetachedTables {
    dynamic: Vec<(usize, u32, u32)>,
    #[allow(dead_code)]
    kept: Vec<ID3D12Resource>,
}

impl DetachedTables {
    /// 列表在 GPU 落地后立即归还动态描述符槽位（不提前清空 `kept`，保持完整 `bury_lag` 护栏）。
    pub(crate) fn release(&mut self) {
        if !self.dynamic.is_empty() {
            crate::descriptor::release_dynamic_batch(&self.dynamic);
            self.dynamic.clear();
        }
    }
}

impl Drop for DetachedTables {
    fn drop(&mut self) {
        self.release();
    }
}

/// `TBL_DIRECT` 连续绘制表级快跳键：与 128-bit 客体描述符字指纹联合校验。
#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct DirectTableKey {
    state_gen: u64,
    rec_id: u64,
    plan_ptr: usize,
    table_addr: u64,
    buf_epoch: u64,
    write_epoch: u64,
    tested_depth: usize,
    table_gen: u64,
    gpu_write_gen: u64,
    slot: u8,
    compute: bool,
}

/// `TBL_DIRECT` 连续绘制表级快跳环条目（16 槽）：
/// 命中前除比对 `key` 外，还必须逐槽重读 `table_addr` 客体描述符字并校验 `VIEW_TAG`、
/// `host.is_quick_made`、`is_view_live` 及整组 128-bit `words_hash` 完全一致，严防原地覆写或宿主槽失活漏检。
#[derive(Clone, Copy, Default)]
struct DirectTableReady {
    key: DirectTableKey,
    words_hash: (u64, u64),
    depth_hit: bool,
}

/// 校验 `TBL_DIRECT` 纯 SRV 组在 `table_addr` 处的当前描述符字是否仍有效、已快速镜像且未被覆写，
/// 返回整组 128-bit `RecordHash` 指纹；任意槽位越界、非 `VIEW_TAG` 或宿主槽/视图失活即返回 `None`。
#[inline]
fn direct_group_fingerprint_with(
    group: &TableGroup,
    table_addr: u64,
    index_of: impl Fn(u64) -> Option<u32>,
    is_live_made: impl Fn(u32, [u32; 3]) -> bool,
) -> Option<(u64, u64)> {
    let mut h = RecordHash::default();
    for u in &group.entries {
        let handle = table_addr.checked_add(u64::from(u.table_offset_dwords) * 4)?;
        let index = index_of(handle)?;
        // SAFETY: `index_of(handle)` 已校验 `handle` 落在活动描述符表内存范围内。
        let words = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        if words[0] != crate::descriptor::VIEW_TAG || !is_live_made(index, words) {
            return None;
        }
        h.add(words);
    }
    Some((h.0, h.1))
}

/// 列表内单槽根 CBV/SRV/只读 UAV 绑定缓存（Graphics/Compute 各 16 槽）。
#[derive(Clone, Copy, Default)]
struct RootSlotBindCache {
    rec_id: u64,
    buf_epoch: u64,
    gpu_write_gen: u64,
    heap_ptr: usize,
    address: u64,
    bound_val: u64,
    slot: u8,
    biased: bool,
    /// `0` = 无效，`1` = Root CBV，`2` = Direct Root SRV，`3` = Direct Root UAV(只读)，`4` = Tabled Root SRV，`5` = Tabled Root UAV(只读)。
    kind: u8,
}

/// 每阶段 `stage.user_data` 脏位与动态表偏移快跳缓存。
#[derive(Clone, Copy, Default)]
struct StageUserDataCache {
    stage_ptr: usize,
    param: u32,
    dirty: u64,
    made_len: u8,
    made_snap: [(u8, u32); 16],
    valid: bool,
}

/// 按 `HostHeap` 64 槽块版本号缓存的 `FreshTable` 地址级快跳条目：
/// 同列表内覆盖块版本号与 epoch 未变时直接复用 `FreshTableKey`，跳过 `0..n` 跨行读与 128 位哈希。
#[derive(Clone, Copy, Default)]
struct FreshAddrEntry {
    state_gen: u64,
    rec_id: u64,
    buf_epoch: u64,
    write_epoch: u64,
    table_gen: u64,
    heap_ptr: usize,
    table: u64,
    n: u32,
    first_block: u32,
    block_count: u8,
    block_vers: [u64; 5],
    key: FreshTableKey,
}

/// 按全局唯一单调 `Shadow::id()` 缓存 `ALLOW_UNORDERED_ACCESS` 标志，免除 `root_uav` 每次 `GetDesc()` COM 调用。
struct UavAllowCache([(u64, bool); 64]);

impl Default for UavAllowCache {
    fn default() -> Self {
        Self([(0, false); 64])
    }
}

/// `FreshTable` 哈希键：按 `(heap_ptr, n, h0, h1)` 跨 PSO 共享同一客体表，配合 `populated_mask` 惰性补槽。
type FreshTableKey = (usize, u32, u64, u64);

/// What one title list has set, and what its host list was last given.
#[derive(Default)]
pub(crate) struct State {
    direct_srv: Option<Box<[DirectSrvEntry]>>,
    srv_readable: Option<Box<[SrvReadableEntry]>>,
    reset_gen: ResetGen,
    pipeline: usize,
    /// View heap, sampler heap.
    heaps: [usize; 2],
    /// 已解析的静态堆引用缓存，随 `set_heaps`/借堆同步更新，避免每次 `heap_of`/`heap_buffers` 锁全局 `HEAPS`。
    heaps_cached: [Option<&'static crate::descriptor::Heap>; 2],
    /// 同录制列表 + 同视图堆的 `heap_buffers` 快速命中缓存 `(recording_id, heaps[0], strides_gpu)`，免重复锁 `list.deferred`。
    heap_buffers_ready: (u64, usize, u64),
    /// `State` 级 `Step::Refresh` 无锁去重表（512 槽），按 `(recording_id, buf_epoch, shadow_ptr, address, clamped_len)` 精确对齐 `Deferred::refreshed`。
    refreshed_seen: Option<Box<[(u64, u64, usize, u64, u64)]>>,
    /// `prepare_for` 渲染目标与深度资源态跳检缓存 `(recording_id, write_epoch, depth_mode)`（`depth_mode == 0` 表示脏）。
    targets_clean_gen: (u64, u64, u8),
    /// `TBL_DIRECT` 连续绘制表级快跳环（16 槽）。
    direct_ready_ring: [DirectTableReady; 16],
    direct_ready_next: u8,
    /// 在堆切换/屏障/拷贝/外部计算后递增，使 `direct_ready_ring` 安全失效。
    direct_table_gen: u64,
    /// Graphics/Compute 根参数槽脏位掩码（`slot < 64`）。
    root_arg_dirty: [u64; 2],
    /// Graphics/Compute 各阶段 `stage.user_data` 脏位跳算缓存（覆盖 4 阶段 × 16 动态表）。
    stage_ud_cache: [[StageUserDataCache; 4]; 2],
    /// `FreshTable` 地址 + 64 槽块版本号快跳缓存（16 槽环，按 `reset_gen` O(1) 复位）。
    fresh_addr_cache: [FreshAddrEntry; 16],
    fresh_addr_next: u8,
    /// 按裸 `ID3D12GraphicsCommandList` 指针缓存 `ID3D12GraphicsCommandList6`，免每笔 `DispatchMesh` 重复 `cast()`。
    cached_list6: (usize, Option<ID3D12GraphicsCommandList6>),
    /// 列表当前是否处于干净初始/已复位态（零修改、零动态槽）：满足时 `reset()`/`take_dynamic()` O(1) 短路。
    recycled_clean: bool,
    /// Graphics/Compute 单槽根 CBV/SRV/只读 UAV 列表内绑定缓存。
    root_bind_cache: [[RootSlotBindCache; 16]; 2],
    /// `Shadow::id() -> ALLOW_UNORDERED_ACCESS` 直接映射缓存（跨列表常驻，免 `GetDesc()`）。
    uav_allow_cache: UavAllowCache,
    graphics: Vec<Root>,
    compute: Vec<Root>,
    vertex: [VertexView; 32],
    index: IndexView,
    /// Bound render target and depth resources, for their host states.
    targets: Vec<usize>,
    depth: usize,
    /// The host state the bound depth view needs ([`depth_state`]).
    depth_state: u32,
    /// The title's primitive topology (the host's may differ).
    topology: u32,
    /// What the title set that goes straight onto the host list, kept for
    /// the host list that continues this one after a cut ([`State::replay`]):
    /// whether a topology was set, the render target and depth handles, the
    /// viewports, the scissors, the blend factor and the stencil reference.
    topology_set: bool,
    target_handles: Vec<u64>,
    depth_handle: u64,
    targets_set: bool,
    incompatible_depth_target: bool,
    /// The render target views and the depth view the host list has, once
    /// it has any ([`State::set_targets`]): per view the host texture (0:
    /// a null view) and what its descriptor says.
    host_targets: Option<(Vec<TargetKey>, Option<TargetKey>)>,
    viewports: Vec<D3D12_VIEWPORT>,
    scissors: Vec<RECT>,
    blend: Option<[f32; 4]>,
    stencil: Option<u32>,
    depth_bounds: Option<[f32; 2]>,
    /// The indirect records clamped last, if later draws may still read
    /// them ([`windows`]).
    window: Option<Window>,
    /// The records clamped in a batch, if later executions may still read
    /// them ([`batches`]).
    batch: Option<Batch>,
    /// Nothing that may write buffers was recorded since the title's last
    /// barrier group (a wait for every earlier shader write): a batch's clamp
    /// opened now needs no full wait of its own (`VICTORY_CLAMP_FENCED`).
    fenced: bool,
    /// The user data bound last, of the last stage that has some (for the
    /// report of a removed device, `crate::host::indirects`).
    #[cfg(feature = "diagnostics")]
    user: Vec<u32>,
    /// The tables the last bind made afresh for a program the stand-in for
    /// the indirect light follows (`crate::ambient`): root parameter, bytes
    /// into the view heap.
    ambient_tables: Vec<(u8, u32)>,
    /// What the host list has: pipeline, root signature, heaps.
    host_pipeline: usize,
    /// Graphics, compute.
    host_roots: [usize; 2],
    /// Cached host root arguments per (compute: 0..2, param: 0..16): (kind, value)
    /// where kind: 0=unset, 1=CBV, 2=SRV, 3=UAV, 4=Table.
    host_root_val: [[(u8, u64); 16]; 2],
    /// Cached host root 32-bit constants per (compute: 0..2, param: 0..4) for <=32 dwords.
    host_root_consts: [[(u8, [u32; 32]); 4]; 2],
    /// Cached vertex/index buffer state to avoid redundant `IASet*` and shadow lookups.
    vb_dirty: bool,
    ib_dirty: bool,
    host_vb_mask: u32,
    host_vb_epoch: u64,
    host_ib_epoch: u64,
    host_ib_valid: bool,
    host_heaps: [usize; 2],
    host_heaps_set: bool,
    /// Tables made afresh in this list: `(heap_ptr, slot_count, hash_lo, hash_hi)` → dynamic table cache.
    fresh_tables: std::collections::HashMap<FreshTableKey, FreshTable, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    /// Per-list 4 KiB page dedup for direct shadow CBV refreshes (`port_cbv`).
    cbv_refresh_epoch: (u64, u64),
    cbv_pages: std::collections::HashSet<(usize, u64), std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    /// The dynamic slots the list holds: title heap, first, count; given
    /// back when the list has run, is reset or released.
    dynamic: Vec<(usize, u32, u32)>,
    /// 本列表动态描述符槽绑定的去重 COM 资源保活，随 `take_dynamic()` 原地移入 `DetachedTables`。
    dynamic_kept: Vec<ID3D12Resource>,
    /// `dynamic_kept` 懒分配去重过滤表（`512 × 16 B = 8 KiB`），以 `reset_gen` O(1) 复位。
    dynamic_kept_seen: Option<Box<[(u64, usize)]>>,
    /// Per-list bump slab of dynamic descriptor slots `(heap_ptr, next_slot, remaining)`
    /// carved from `HostHeap::dynamic` in 128-slot chunks to avoid taking the
    /// global `HostHeap::next` mutex on every table (~9.5k/frame -> ~500/frame).
    dynamic_slab: Option<(usize, u32, u32)>,
    /// Root SRVs bound as one-view tables in this list: (title heap, title
    /// address; 0 for none) → dynamic slot, host copy, and last `write_epoch` refreshed.
    root_srv_slots: std::collections::HashMap<(usize, u64), RootSrvSlot, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    /// Root UAVs bound as one-view tables in this list, likewise.
    root_uav_slots: std::collections::HashMap<(usize, u64), RootSlot, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    /// The list ran and its dynamic slots were given back.
    tables_gone: bool,
    /// Cached `(raw ID3D12Resource ptr, GPU VA base)` for scratch buffers so
    /// `constant_at_known` avoids 13k+ `GetGPUVirtualAddress()` COM calls/frame.
    scratch_base: (usize, u64),
}

impl Drop for State {
    fn drop(&mut self) {
        self.cached_list6 = (0, None);
        crate::indirect::batch::clear_list7_cache();
        self.dynamic_slab = None;
        if !self.dynamic.is_empty() {
            crate::descriptor::release_dynamic_batch(&self.dynamic);
        }
        if !self.dynamic_kept.is_empty() {
            for res in self.dynamic_kept.drain(..) {
                crate::host::retire_resource(res);
            }
            crate::host::flush_retired_tls();
        }
    }
}

impl State {
    const DYNAMIC_SLAB: u32 = 128;
    const DYNAMIC_KEPT_SEEN_SLOTS: usize = 512;
    const REFRESHED_SEEN_SLOTS: usize = 512;

    /// 构造带初始管线的干净 `State`：空管线时置 `recycled_clean = true`，首次空 `Reset` 零开销短路。
    pub(crate) fn new_for_pipeline(pipeline: This) -> Self {
        let mut st = Self::default();
        st.clear_host_roots(None);
        st.pipeline = pipeline as usize;
        st.recycled_clean = pipeline.is_null();
        st
    }

    /// 兼容 `list.rs` 刷新钩子：`refresh_shadow` 已直出 `Step::Refresh`，此处零开销空操作。
    #[inline(always)]
    pub(crate) fn flush_pending_refreshes(&mut self, _list: &HostList) {}

    /// 兼容 `list.rs` 重置钩子：`refresh_shadow` 无待刷出缓冲队列，此处零开销空操作。
    #[inline(always)]
    pub(crate) fn discard_pending_refreshes(&mut self) {}

    /// 使 `prepare_for` 的渲染目标与深度资源态跳检缓存失效。
    #[inline]
    pub(crate) fn invalidate_targets_clean(&mut self) {
        self.targets_clean_gen = (0, 0, 0);
    }

    #[inline]
    fn shadow_allows_uav(&mut self, s: &crate::shadow::Shadow) -> bool {
        const UNORDERED: i32 = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0;
        let id = s.id();
        let idx = (id as usize) & 63;
        let slot = &mut self.uav_allow_cache.0[idx];
        if slot.0 == id {
            return slot.1;
        }
        // SAFETY: `s` 持有有效 D3D12 缓冲资源且其 `ALLOW_UNORDERED_ACCESS` 标志终身不可变。
        let allow = (unsafe { s.buffer.GetDesc() }.Flags.0 & UNORDERED) != 0;
        *slot = (id, allow);
        allow
    }

    /// 列表级 `Step::Refresh` 无锁去重：按 `(recording_id, buf_epoch, shadow_ptr, address, clamped_len)`
    /// 过滤重复调用并即时写入 `list.defer_refresh`（消除二次缓冲扫描/克隆及 `LockedState::drop` 刷出开销），
    /// 100% 保留首次 `Step::Refresh`（含 `in_place` 副本，确保 `card_steps::copied_read` 行为不变）。
    #[inline]
    fn refresh_shadow(
        &mut self,
        list: &HostList,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: u64,
        len: u64,
    ) {
        let (s_start, s_len) = shadow.span();
        let clamped = len.min((s_start + s_len).saturating_sub(address));
        if clamped == 0 {
            return;
        }
        let rec_id = list.recording_id();
        let buf_ep = list.buf_epoch();
        let ptr = std::sync::Arc::as_ptr(shadow) as usize;
        let seen = self
            .refreshed_seen
            .get_or_insert_with(|| vec![(0u64, 0u64, 0usize, 0u64, 0u64); Self::REFRESHED_SEEN_SLOTS].into_boxed_slice());
        let h = ((ptr as u64) ^ address.rotate_left(13) ^ clamped.rotate_left(29))
            .wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let slot = ((h >> 55) as usize) & (Self::REFRESHED_SEEN_SLOTS - 1);
        let entry = &mut seen[slot];
        if *entry == (rec_id, buf_ep, ptr, address, clamped) {
            return;
        }
        *entry = (rec_id, buf_ep, ptr, address, clamped);
        shadow.refresh(list, address, clamped);
    }

    /// 列表级动态槽 COM 资源去重保活：每列表首次出现的底层 COM 指针克隆一次存入 `dynamic_kept`，
    /// 其余重复引用零锁、零 `AddRef` 跳过。
    #[inline]
    fn keep_dynamic_resource(&mut self, resource: &ID3D12Resource) {
        let raw = resource.as_raw() as usize;
        if raw == 0 {
            return;
        }
        let state_gen = self.reset_gen.0;
        let seen = self
            .dynamic_kept_seen
            .get_or_insert_with(|| vec![(0u64, 0usize); Self::DYNAMIC_KEPT_SEEN_SLOTS].into_boxed_slice());
        let h = (raw as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let slot = ((h >> 55) as usize) & (Self::DYNAMIC_KEPT_SEEN_SLOTS - 1);
        let entry = &mut seen[slot];
        if entry.0 == state_gen && entry.1 == raw {
            return;
        }
        *entry = (state_gen, raw);
        self.dynamic_kept.push(resource.clone());
    }

    fn alloc_dynamic(
        &mut self,
        heap_ptr: usize,
        host: &crate::descriptor::host::HostHeap,
        n: u32,
    ) -> Option<u32> {
        thread_local! {
            static LAST_SLAB: std::cell::Cell<(usize, u32)> = const { std::cell::Cell::new((0, 0)) };
        }
        if let Some((slab_heap, next, rem)) = &mut self.dynamic_slab
            && *slab_heap == heap_ptr
            && *rem >= n
        {
            let first = *next;
            *next += n;
            *rem -= n;
            return Some(first);
        }
        let pref = LAST_SLAB.with(|c| {
            let (h, base) = c.get();
            (h == heap_ptr && base != 0).then_some(base)
        });
        if n <= Self::DYNAMIC_SLAB
            && let Some(base) = host.dynamic_prefer(Self::DYNAMIC_SLAB, pref)
        {
            LAST_SLAB.with(|c| c.set((heap_ptr, base)));
            self.dynamic.push((heap_ptr, base, Self::DYNAMIC_SLAB));
            self.dynamic_slab = Some((heap_ptr, base + n, Self::DYNAMIC_SLAB - n));
            return Some(base);
        }
        let first = host.dynamic(n)?;
        self.dynamic.push((heap_ptr, first, n));
        Some(first)
    }

    /// 推进单调复位世代号使 `direct_srv`/`srv_readable`/`dynamic_kept_seen` O(1) 逻辑失效；极罕见回绕至 0 时清零数组兜底。
    #[inline]
    fn advance_reset_gen(&mut self) {
        let next = self.reset_gen.0.wrapping_add(1);
        if next == 0 {
            self.reset_gen = ResetGen(1);
            if let Some(cache) = &mut self.direct_srv {
                cache.fill(DirectSrvEntry::default());
            }
            if let Some(cache) = &mut self.srv_readable {
                cache.fill(SrvReadableEntry::default());
            }
            if let Some(seen) = &mut self.dynamic_kept_seen {
                seen.fill((0, 0));
            }
            self.direct_ready_ring.fill(DirectTableReady::default());
            self.fresh_addr_cache.fill(FreshAddrEntry::default());
        } else {
            self.reset_gen = ResetGen(next);
        }
    }

    /// 仅摘取动态描述符槽位与去重保活资源交给 `list::Detached` 保活至 GPU 落地与 `bury_lag`，
    /// 原位清空本轮录制的临时引用并保留 `State` 全部堆缓存与容器容量。
    pub(crate) fn take_dynamic(&mut self) -> DetachedTables {
        if self.recycled_clean && self.dynamic.is_empty() && self.dynamic_kept.is_empty() {
            self.cached_list6 = (0, None);
            crate::indirect::batch::clear_list7_cache();
            return DetachedTables::default();
        }
        self.recycled_clean = false;
        self.cached_list6 = (0, None);
        crate::indirect::batch::clear_list7_cache();
        self.dynamic_slab = None;
        let dynamic = std::mem::take(&mut self.dynamic);
        let kept = std::mem::take(&mut self.dynamic_kept);
        self.fresh_tables.clear();
        self.cbv_pages.clear();
        self.cbv_refresh_epoch = (0, 0);
        self.targets_clean_gen = (0, 0, 0);
        for side in &mut self.root_bind_cache {
            for entry in side {
                entry.kind = 0;
            }
        }
        for side in &mut self.stage_ud_cache {
            for ud in side {
                ud.valid = false;
                ud.dirty = u64::MAX;
            }
        }
        self.root_arg_dirty = [u64::MAX; 2];
        self.scratch_base = (0, 0);
        self.heap_buffers_ready = (0, 0, 0);
        self.root_srv_slots.clear();
        self.root_uav_slots.clear();
        self.window = None;
        self.batch = None;
        self.advance_reset_gen();
        self.tables_gone = true;
        DetachedTables { dynamic, kept }
    }

    /// The list's submission has run (submissions are waited for): the
    /// dynamic slots its tables were made in are given back, not kept
    /// until the title resets the list. A frame of the opening cutscene
    /// asks for 12,500 tables; held until the resets they ran the 131,072
    /// slots out, and up to 4,900 draws a frame went without their tables.
    /// shortcut: a list the title runs a second time without a reset then
    /// reads slots others may have taken (logged once).
    pub(crate) fn tables_done(&mut self) {
        if (self.tables_gone || self.recycled_clean) && self.dynamic.is_empty() && self.dynamic_kept.is_empty() {
            self.cached_list6 = (0, None);
            crate::indirect::batch::clear_list7_cache();
            return;
        }
        self.recycled_clean = false;
        self.cached_list6 = (0, None);
        crate::indirect::batch::clear_list7_cache();
        if self.tables_gone {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("a list ran again after its descriptor tables were given back"));
        }
        self.dynamic_slab = None;
        if !self.dynamic.is_empty() {
            crate::descriptor::release_dynamic_batch(&self.dynamic);
            self.dynamic.clear();
        }
        if !self.dynamic_kept.is_empty() {
            for res in self.dynamic_kept.drain(..) {
                crate::host::retire_resource(res);
            }
            crate::host::flush_retired_tls();
        }
        self.fresh_tables.clear();
        self.cbv_pages.clear();
        self.cbv_refresh_epoch = (0, 0);
        self.targets_clean_gen = (0, 0, 0);
        for side in &mut self.root_bind_cache {
            for entry in side {
                entry.kind = 0;
            }
        }
        for side in &mut self.stage_ud_cache {
            for ud in side {
                ud.valid = false;
                ud.dirty = u64::MAX;
            }
        }
        self.root_arg_dirty = [u64::MAX; 2];
        self.scratch_base = (0, 0);
        self.heap_buffers_ready = (0, 0, 0);
        self.root_srv_slots.clear();
        self.root_uav_slots.clear();
        self.advance_reset_gen();
        self.tables_gone = true;
    }
}

/// An experiment on the title's scissor rectangles (`VICTORY_SCISSOR_TEST=full`):
/// they are all widened to the whole target. The title's room at
/// the start of the prologue lost its walls in five runs of seven, and in
/// those runs the player's body and the world outside were cut by one
/// rectangle around the window (run 85, frame 2046): one run with this on
/// says whether the walls are drawn and cut away by such a rectangle, or
/// not drawn at all. Off by default: a rectangle the title sets is part of
/// its picture.
fn scissor_test() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_SCISSOR_TEST").as_deref() == Ok("full"))
}

/// An experiment on mesh draws (`VICTORY_MESH_TEST`): 1 for `skip` (none
/// is issued), 2 for `scissor` (each runs its shaders but rasterises one
/// pixel), 0 otherwise. It tells a card hung by a mesh shader from one hung
/// by what the shader's triangles cover.
fn mesh_test() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_MESH_TEST").as_deref() {
        Ok("skip") => 1,
        Ok("scissor") => 2,
        _ => 0,
    })
}

/// `VICTORY_MESH_TEST=keep:<hex digits>[:<hex digits>]`: only the mesh
/// draws whose mesh shader's hash ends in one of the first digits (and
/// whose digit before it is one of the second, if given) are issued: a
/// search for the shaders that stop the card.
fn mesh_kept(pipeline: usize) -> bool {
    static KEEP: std::sync::OnceLock<Option<(String, String)>> = std::sync::OnceLock::new();
    let Some((last, before)) = KEEP.get_or_init(|| {
        let value = std::env::var("VICTORY_MESH_TEST").ok()?;
        let mut parts = value.strip_prefix("keep:")?.split(':');
        Some((parts.next()?.to_owned(), parts.next().unwrap_or("").to_owned()))
    }) else {
        return true;
    };
    let Some(p) = crate::pipeline::host_pipeline(pipeline as This) else {
        return true;
    };
    let Some(at) = p.name.find("mesh ") else {
        return true;
    };
    let hash = p.name[at + 5..].as_bytes();
    if hash.len() < 16 {
        return true;
    }
    last.as_bytes().contains(&hash[15]) && (before.is_empty() || before.as_bytes().contains(&hash[14]))
}

/// Draws recorded on the host GPU since the last frame line.
static DRAWN: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// 线程局部绘制结果计数批缓冲 `(active, drawn, dispatched, dropped)`（配合 `list::CountBatchGuard` 块末归并）。
    static DRAW_COUNT_BATCH: std::cell::Cell<(bool, u64, u64, u64)> =
        const { std::cell::Cell::new((false, 0, 0, 0)) };
}

#[inline]
pub(crate) fn count_batch_enter() -> bool {
    DRAW_COUNT_BATCH.with(|c| {
        let (active, dr, di, dp) = c.get();
        if active {
            true
        } else {
            c.set((true, dr, di, dp));
            false
        }
    })
}

#[inline]
pub(crate) fn count_batch_leave(nested: bool) {
    if nested {
        return;
    }
    let (dr, di, dp) = DRAW_COUNT_BATCH.with(|c| {
        let (_, dr, di, dp) = c.get();
        c.set((false, 0, 0, 0));
        (dr, di, dp)
    });
    if dr != 0 {
        DRAWN.fetch_add(dr, Ordering::Relaxed);
    }
    if di != 0 {
        DISPATCHED.fetch_add(di, Ordering::Relaxed);
    }
    if dp != 0 {
        DROPPED.fetch_add(dp, Ordering::Relaxed);
    }
}

#[inline]
fn inc_drawn() {
    let batched = DRAW_COUNT_BATCH.with(|c| {
        let (active, dr, di, dp) = c.get();
        if active {
            c.set((true, dr + 1, di, dp));
            true
        } else {
            false
        }
    });
    if !batched {
        DRAWN.fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
fn inc_dispatched() {
    let batched = DRAW_COUNT_BATCH.with(|c| {
        let (active, dr, di, dp) = c.get();
        if active {
            c.set((true, dr, di + 1, dp));
            true
        } else {
            false
        }
    });
    if !batched {
        DISPATCHED.fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
fn inc_dropped() {
    let batched = DRAW_COUNT_BATCH.with(|c| {
        let (active, dr, di, dp) = c.get();
        if active {
            c.set((true, dr, di, dp + 1));
            true
        } else {
            false
        }
    });
    if !batched {
        DROPPED.fetch_add(1, Ordering::Relaxed);
    }
}

/// Draws run on the host so far.
pub(crate) fn drawn() -> u64 {
    DRAWN.load(Ordering::Relaxed)
}

/// The draws traced since the last present (diagnostics builds, with
/// debug logging for this module): logged when the frame comes out black.
#[cfg(feature = "diagnostics")]
static FRAME: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

/// The draws traced since the last call.
#[cfg(feature = "diagnostics")]
pub(crate) fn take_frame() -> Vec<String> {
    std::mem::take(&mut *FRAME.lock().unwrap_or_else(|e| e.into_inner()))
}

/// The draws dropped since [`take_dropped`].
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn dropped_now() -> u64 {
    DROPPED.load(Ordering::Relaxed)
}

/// Draws, mesh dispatches and dispatches recorded but not run on the host
/// (no host pipeline) since the last call.
pub(crate) fn take_dropped() -> u64 {
    DROPPED.swap(0, Ordering::Relaxed)
}
/// A root SRV's dynamic slot in a list, and the host copy it shows.
type RootSlot = (u32, Option<std::sync::Arc<crate::shadow::Shadow>>);

struct RootSrvSlot {
    index: u32,
    shadow: Option<std::sync::Arc<crate::shadow::Shadow>>,
    refreshed_epoch: u64,
}

/// Buffer views of the heap whose slot showed another host buffer than
/// the copy the pass brought up to date for them, since the start
/// (diagnostics; for the memory line). It stays 0 while the pass and the
/// slots agree; with `VICTORY_VIEW_EXTENT=0` it counts the views that were
/// read stale.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_VIEWS_ELSEWHERE: AtomicU64 = AtomicU64::new(0);
/// Passes over the view heap's buffer views for shaders that pick them by
/// index ([`State::heap_buffers`]), and the microseconds they took.
pub(crate) static HEAP_BUFFER_PASSES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_BUFFER_MICROS: AtomicU64 = AtomicU64::new(0);
/// Of the passes, nanoseconds since the last frame line: looking at slots,
/// the spans and refreshes of their copies, the texture side.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_SPLIT: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Passes after which every buffer slot of the heap was looked at again.
const HEAP_ROUND: u64 = 32;

/// Whether the slots looked at again for no write are a part of them at
/// every pass, each slot at every sixteenth (`VICTORY_HEAP_SPREAD=0`: all of
/// them at every sixteenth pass, as before).
///
/// All at once was some 115 ms on a thread that records the frame, every
/// sixteenth frame (72,000 slots; run record-1: 11 ms a pass in the lines
/// without such a pass, 22 in those of ten frames with one). A slot is
/// looked at as often as before.
fn heap_spread() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_SPREAD").is_none_or(|v| v != "0"))
}

/// Maximum gap between adjacent buffer views of the same host copy that are
/// coalesced into one refresh sub-interval (256 KiB). Larger gaps are kept
/// disjoint so sparse endpoint views on huge buffers (e.g. a 174 MiB buffer
/// with two small endpoint views) never flatten into one envelope across
/// unmapped holes.
const MERGE_GAP_BYTES: u64 = 256 * 1024;

/// Maximum number of disjoint sub-intervals kept per host copy. When exceeded,
/// the two adjacent intervals separated by the smallest gap are merged first so
/// the widest holes always stay excluded.
const MAX_INTERVALS_PER_COPY: usize = 16;

/// Coalesces an ascending sequence of half-open `[from, to)` intervals whose
/// gaps are within `gap_threshold`, capping the output to `max_intervals` by
/// merging the smallest adjacent gaps first.
fn coalesce_intervals(
    sorted: impl Iterator<Item = (u64, u64)>,
    gap_threshold: u64,
    max_intervals: usize,
) -> Vec<(u64, u64)> {
    let mut out: Vec<(u64, u64)> = Vec::new();
    for (from, to) in sorted {
        if from >= to {
            continue;
        }
        if let Some(last) = out.last_mut()
            && from <= last.1.saturating_add(gap_threshold)
        {
            last.1 = last.1.max(to);
            continue;
        }
        out.push((from, to));
    }
    let cap = max_intervals.max(1);
    while out.len() > cap {
        let mut best_i = 0usize;
        let mut best_gap = u64::MAX;
        for i in 0..out.len() - 1 {
            let gap = out[i + 1].0.saturating_sub(out[i].1);
            if gap < best_gap {
                best_gap = gap;
                best_i = i;
            }
        }
        let next_to = out[best_i + 1].1;
        out[best_i].1 = out[best_i].1.max(next_to);
        out.remove(best_i + 1);
    }
    out
}

/// Active slot contributions and cached disjoint sub-intervals for a single
/// host copy.
struct ShadowIntervals<C> {
    copy: C,
    /// Reference-counted exact `(from, to)` ranges contributed by active slots.
    exact: std::collections::BTreeMap<(u64, u64), u32>,
    /// Slot indices currently referencing this copy so evicting a dead copy
    /// removes only its `k` slots in O(k) instead of scanning the entire heap.
    slots: std::collections::HashSet<u32, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    /// Coalesced disjoint `[from, to)` sub-intervals.
    coalesced: Vec<(u64, u64)>,
    /// Bytes excluded as holes relative to this copy's single `(min, max)` span.
    hole_bytes: u64,
    dirty: bool,
}

impl<C> ShadowIntervals<C> {
    fn new(copy: C) -> Self {
        Self {
            copy,
            exact: std::collections::BTreeMap::new(),
            slots: Default::default(),
            coalesced: Vec::new(),
            hole_bytes: 0,
            dirty: false,
        }
    }

    #[inline]
    fn covers(&self, from: u64, to: u64) -> bool {
        self.coalesced.iter().any(|&(a, b)| a <= from && to <= b)
    }

    /// Records `slot`'s contribution `[from, to)` and returns whether this copy
    /// newly became dirty.
    #[inline]
    fn add_slot(&mut self, slot: u32, from: u64, to: u64) -> bool {
        self.slots.insert(slot);
        let cnt = self.exact.entry((from, to)).or_insert(0);
        let inserted_new_range = *cnt == 0;
        *cnt += 1;
        if inserted_new_range && !self.dirty && !self.covers(from, to) {
            self.dirty = true;
            return true;
        }
        false
    }

    /// Removes `slot`'s previous contribution `[old_from, old_to)`.
    /// Returns `(now_empty, became_dirty)`.
    #[inline]
    fn remove_slot(&mut self, slot: u32, old_from: u64, old_to: u64) -> (bool, bool) {
        if !self.slots.remove(&slot) {
            return (self.slots.is_empty(), false);
        }
        let mut became_dirty = false;
        if let Some(cnt) = self.exact.get_mut(&(old_from, old_to)) {
            *cnt -= 1;
            if *cnt == 0 {
                self.exact.remove(&(old_from, old_to));
                if !self.dirty && !self.slots.is_empty() {
                    self.dirty = true;
                    became_dirty = true;
                }
            }
        }
        if self.slots.is_empty() {
            self.exact.clear();
            self.coalesced.clear();
            self.hole_bytes = 0;
            self.dirty = false;
            return (true, false);
        }
        (false, became_dirty)
    }

    fn recompute(&mut self, gap_threshold: u64, max_intervals: usize) {
        self.coalesced =
            coalesce_intervals(self.exact.keys().copied(), gap_threshold, max_intervals);
        let covered: u64 = self.coalesced.iter().map(|&(a, b)| b - a).sum();
        let envelope = match (self.coalesced.first(), self.coalesced.last()) {
            (Some(&(lo, _)), Some(&(_, hi))) => hi.saturating_sub(lo),
            _ => 0,
        };
        self.hole_bytes = envelope.saturating_sub(covered);
        self.dirty = false;
    }
}

/// Whether the heap buffer pass runs once a frame for each view heap a list
/// binds, not once for all of them, and a list holds each heap's table of
/// strides by its own key (`VICTORY_SWEEP_PER_HEAP=1`, from codec-d/cool_fox
/// c64fc9b4; off by default).
fn sweep_per_heap() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SWEEP_PER_HEAP").is_some_and(|v| v == "1"))
}

/// What the heap buffer pass keeps of a view heap, on the heap
/// ([`crate::descriptor::host::HostHeap`]), so that a heap made where one was
/// let go starts afresh (codec-d/cool_fox c64fc9b4).
#[derive(Default)]
pub(crate) struct BufferSweep {
    passes: u64,
    /// Per-slot lightweight record `(copy_key, from, to)` (no per-slot `Arc` clone/drop).
    slot_info: Vec<Option<(usize, u64, u64)>>,
    /// Per-slot last mirrored descriptor record key and whether it was a UAV.
    slot_meta: Vec<(u64, bool)>,
    /// Active copies and their incrementally maintained disjoint sub-intervals.
    copies: crate::host::ByCopy<ShadowIntervals<std::sync::Arc<crate::shadow::Shadow>>>,
    /// Copy keys whose coalesced sub-intervals need recomputing on `flush_dirty`.
    dirty_copies: Vec<usize>,
    /// Total active buffer-view slots tracked.
    active_views: u32,
    /// Last refresh frame and covered sub-intervals for throttled, unwatched copies.
    unwatched: std::collections::HashMap<u64, (u64, Vec<(u64, u64)>)>,
    /// 上一轮完成时的 `(frame, buffer_changes_seq, part)` 签名，用于同帧无变更跳过与免空扫 `changed`。
    last_pass_key: (u64, u64, u32),
    /// 上一轮 `victory-aside` 尾段异步 `evict_dead_copies()` 产出的待重扫死槽。
    pending_dead_slots: Vec<u32>,
}

impl BufferSweep {
    fn clear_all(&mut self) {
        self.slot_info.clear();
        self.slot_meta.clear();
        self.copies.clear();
        self.dirty_copies.clear();
        self.active_views = 0;
        self.pending_dead_slots.clear();
    }

    #[inline]
    fn has_slot(&self, slot: u32) -> bool {
        self.slot_info.get(slot as usize).is_some_and(Option::is_some)
    }

    #[inline]
    fn meta(&self, slot: u32) -> (u64, bool) {
        self.slot_meta.get(slot as usize).copied().unwrap_or((0, false))
    }

    #[inline]
    fn cached_range(&self, slot: u32) -> Option<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)> {
        let (key, from, to) = self.slot_info.get(slot as usize).copied().flatten()?;
        let entry = self.copies.get(&key)?;
        Some((entry.copy.clone(), from, to))
    }

    /// Evicts any copies for which `dead` returns true in O(copies + dead_slots)
    /// without scanning `slot_info`, clearing their slot metadata so those slots
    /// are rescanned.
    fn evict_copies_matching(
        &mut self,
        mut dead: impl FnMut(&std::sync::Arc<crate::shadow::Shadow>) -> bool,
    ) -> Vec<u32> {
        let mut dead_keys = Vec::new();
        let mut dead_slots = Vec::new();
        for (&key, entry) in &self.copies {
            if dead(&entry.copy) {
                dead_keys.push(key);
                dead_slots.extend(entry.slots.iter().copied());
            }
        }
        for key in dead_keys {
            self.copies.remove(&key);
        }
        for &slot in &dead_slots {
            let idx = slot as usize;
            if let Some(slot_entry) = self.slot_info.get_mut(idx)
                && slot_entry.take().is_some()
            {
                self.active_views = self.active_views.saturating_sub(1);
            }
            if let Some(m) = self.slot_meta.get_mut(idx) {
                *m = (0, false);
            }
        }
        dead_slots
    }

    /// Evicts any copies already removed from the global shadow tables
    /// (`Arc::strong_count == 1`) in O(copies + dead_slots) without scanning
    /// `slot_info`, clearing their slot metadata so those slots are rescanned.
    fn evict_dead_copies(&mut self) -> Vec<u32> {
        self.evict_copies_matching(|shadow| std::sync::Arc::strong_count(shadow) == 1)
    }

    /// 单遍融合分片过期清理与待镜像槽位筛选：
    /// - 利用 `tabled_fast` 32 槽位图整块跳过表内槽，免逐槽读 4 MB `self.tabled`；
    /// - 将分片清理与 `slots.retain` 锁步归并为单遍扫描，零 `already_valid` 临时分配；
    /// - 静态未变 UAV 槽位同步续报 `unordered`（`picked::shown`），防止 32 帧周期内从动态写集合丢失。
    #[allow(clippy::too_many_arguments)]
    fn prune_and_retain_slots_with(
        &mut self,
        part: Option<u32>,
        picked_on: bool,
        slots: &mut Vec<u32>,
        unordered: &mut Vec<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)>,
        mut fast_tabled_mask: impl FnMut(usize) -> u32,
        mut is_tabled: impl FnMut(u32) -> bool,
        mut still_matches: impl FnMut(u32, u64) -> bool,
    ) -> u64 {
        let mut cached_word = usize::MAX;
        let mut cached_mask = 0u32;
        let mut check_tabled = |slot: u32| -> bool {
            let w = (slot >> 5) as usize;
            if w != cached_word {
                cached_word = w;
                cached_mask = fast_tabled_mask(w);
            }
            (cached_mask & (1u32 << (slot & 31))) != 0 || is_tabled(slot)
        };
        let step = HEAP_ROUND as usize;
        let mut prune_idx = part.map_or(usize::MAX, |p| p as usize);
        fn prune_part_slot(
            sweep: &mut BufferSweep,
            idx: usize,
            picked_on: bool,
            unordered: &mut Vec<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)>,
            check_tabled: &mut dyn FnMut(u32) -> bool,
            still_matches: &mut dyn FnMut(u32, u64) -> bool,
        ) {
            let Some((old_key, old_from, old_to)) = sweep.slot_info[idx] else {
                return;
            };
            let slot = idx as u32;
            let (expected, was_uav) = sweep.slot_meta.get(idx).copied().unwrap_or((0, false));
            let still_valid = !check_tabled(slot) && expected != 0 && still_matches(slot, expected);
            if still_valid {
                if was_uav
                    && picked_on
                    && let Some(entry) = sweep.copies.get(&old_key)
                {
                    unordered.push((entry.copy.clone(), old_from, old_to));
                }
            } else {
                sweep.slot_info[idx] = None;
                if let Some(m) = sweep.slot_meta.get_mut(idx) {
                    *m = (0, false);
                }
                sweep.active_views = sweep.active_views.saturating_sub(1);
                if let Some(entry) = sweep.copies.get_mut(&old_key) {
                    let (empty, became_dirty) = entry.remove_slot(slot, old_from, old_to);
                    if empty {
                        sweep.copies.remove(&old_key);
                    } else if became_dirty {
                        sweep.dirty_copies.push(old_key);
                    }
                }
            }
        }

        let mut skipped = 0u64;
        let mut write = 0usize;
        for read in 0..slots.len() {
            let index = slots[read];
            let target = index as usize;
            while prune_idx < target && prune_idx < self.slot_info.len() {
                prune_part_slot(self, prune_idx, picked_on, unordered, &mut check_tabled, &mut still_matches);
                prune_idx += step;
            }
            if prune_idx == target {
                prune_idx += step;
            }
            if check_tabled(index) {
                if self.has_slot(index) {
                    self.set(index, None, 0, false);
                }
                skipped += 1;
                continue;
            }
            let (expected_key, was_uav) = self.meta(index);
            if expected_key != 0 && still_matches(index, expected_key) {
                if was_uav
                    && picked_on
                    && let Some(r) = self.cached_range(index)
                {
                    unordered.push(r);
                }
                skipped += 1;
                continue;
            }
            slots[write] = index;
            write += 1;
        }
        slots.truncate(write);
        while prune_idx < self.slot_info.len() {
            prune_part_slot(self, prune_idx, picked_on, unordered, &mut check_tabled, &mut still_matches);
            prune_idx += step;
        }
        skipped
    }

    #[cfg(test)]
    fn prune_stale_in_part_with(
        &mut self,
        part: u32,
        picked_on: bool,
        unordered: &mut Vec<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)>,
        mut is_tabled: impl FnMut(u32) -> bool,
        mut still_matches: impl FnMut(u32, u64) -> bool,
    ) -> Vec<u32> {
        let step = HEAP_ROUND as usize;
        let mut idx = part as usize;
        let mut already_valid = Vec::new();
        while idx < self.slot_info.len() {
            if let Some((old_key, old_from, old_to)) = self.slot_info[idx] {
                let slot = idx as u32;
                let (expected, was_uav) = self.slot_meta.get(idx).copied().unwrap_or((0, false));
                let still_valid =
                    !is_tabled(slot) && expected != 0 && still_matches(slot, expected);
                if still_valid {
                    already_valid.push(slot);
                    if was_uav
                        && picked_on
                        && let Some(entry) = self.copies.get(&old_key)
                    {
                        unordered.push((entry.copy.clone(), old_from, old_to));
                    }
                } else {
                    self.slot_info[idx] = None;
                    if let Some(m) = self.slot_meta.get_mut(idx) {
                        *m = (0, false);
                    }
                    self.active_views = self.active_views.saturating_sub(1);
                    if let Some(entry) = self.copies.get_mut(&old_key) {
                        let (empty, became_dirty) = entry.remove_slot(slot, old_from, old_to);
                        if empty {
                            self.copies.remove(&old_key);
                        } else if became_dirty {
                            self.dirty_copies.push(old_key);
                        }
                    }
                }
            }
            idx += step;
        }
        already_valid
    }

    fn set(
        &mut self,
        slot: u32,
        range: Option<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)>,
        record_key: u64,
        is_uav: bool,
    ) {
        crate::phase2_prof::inc(crate::phase2_prof::c::SWEEP_SET_CALLS);
        let range = range.filter(|&(_, from, to)| from < to);
        let sidx = slot as usize;
        if range.is_some() && sidx >= self.slot_meta.len() {
            self.slot_meta.resize(sidx + 1, (0, false));
        }
        if let Some(m) = self.slot_meta.get_mut(sidx) {
            *m = if range.is_some() { (record_key, is_uav) } else { (0, false) };
        }
        let old = self.slot_info.get(sidx).copied().flatten();
        match (old, range) {
            (None, None) => {
                crate::phase2_prof::inc(crate::phase2_prof::c::SWEEP_SET_NOOP);
            }
            (Some((ok, of, ot)), Some((ns, nf, nt)))
                if ok == std::sync::Arc::as_ptr(&ns) as usize && of == nf && ot == nt =>
            {
                crate::phase2_prof::inc(crate::phase2_prof::c::SWEEP_SET_NOOP);
            }
            (old_opt, new_opt) => {
                if new_opt.is_some() && sidx >= self.slot_info.len() {
                    self.slot_info.resize(sidx + 1, None);
                }
                let new_key_opt = new_opt.as_ref().map(|(ns, _, _)| std::sync::Arc::as_ptr(ns) as usize);
                if let Some((ok, of, ot)) = old_opt
                    && let Some(entry) = self.copies.get_mut(&ok)
                {
                    let (empty, became_dirty) = entry.remove_slot(slot, of, ot);
                    if empty && new_key_opt != Some(ok) {
                        self.copies.remove(&ok);
                    } else if became_dirty {
                        self.dirty_copies.push(ok);
                    }
                }
                match (old_opt, new_opt) {
                    (None, Some((ns, nf, nt))) => {
                        let nk = std::sync::Arc::as_ptr(&ns) as usize;
                        self.slot_info[sidx] = Some((nk, nf, nt));
                        self.active_views += 1;
                        let entry = self.copies.entry(nk).or_insert_with(|| ShadowIntervals::new(ns));
                        if entry.add_slot(slot, nf, nt) {
                            self.dirty_copies.push(nk);
                        }
                    }
                    (Some(_), Some((ns, nf, nt))) => {
                        let nk = std::sync::Arc::as_ptr(&ns) as usize;
                        self.slot_info[sidx] = Some((nk, nf, nt));
                        let entry = self.copies.entry(nk).or_insert_with(|| ShadowIntervals::new(ns));
                        if entry.add_slot(slot, nf, nt) {
                            self.dirty_copies.push(nk);
                        }
                    }
                    (Some(_), None) => {
                        self.slot_info[sidx] = None;
                        self.active_views = self.active_views.saturating_sub(1);
                    }
                    (None, None) => {}
                }
            }
        }
    }

    fn flush_dirty(&mut self) -> u32 {
        let mut recomp = 0u64;
        for key in self.dirty_copies.drain(..) {
            if let Some(entry) = self.copies.get_mut(&key)
                && entry.dirty
            {
                entry.recompute(MERGE_GAP_BYTES, MAX_INTERVALS_PER_COPY);
                recomp += 1;
            }
        }
        crate::phase2_prof::inc_by(crate::phase2_prof::c::SWEEP_DIRTY_RECOMP, recomp);
        self.active_views
    }
}

/// One heap slot's exact range contribution to a host copy.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SlotContribution {
    copy_id: u64,
    from: u64,
    to: u64,
}

/// The host copies and gap-aware disjoint sub-intervals the buffer views of a
/// heap's slots read ([`State::heap_buffers`]), tracked incrementally per slot
/// and per copy.
#[cfg(test)]
struct HeapRanges<C> {
    slots: Vec<Option<SlotContribution>>,
    copies: std::collections::HashMap<
        u64,
        ShadowIntervals<C>,
        std::hash::BuildHasherDefault<crate::host::AddressHash>,
    >,
    dirty_copies: Vec<u64>,
    active_views: u32,
    gap_threshold: u64,
    max_intervals: usize,
}

#[cfg(test)]
impl<C> Default for HeapRanges<C> {
    fn default() -> Self {
        Self::with_limits(MERGE_GAP_BYTES, MAX_INTERVALS_PER_COPY)
    }
}

#[cfg(test)]
impl<C> HeapRanges<C> {
    fn with_limits(gap_threshold: u64, max_intervals: usize) -> Self {
        Self {
            slots: Vec::new(),
            copies: Default::default(),
            dirty_copies: Vec::new(),
            active_views: 0,
            gap_threshold,
            max_intervals: max_intervals.max(1),
        }
    }

    fn active_views(&self) -> u32 {
        self.active_views
    }

    fn copy_count(&self) -> usize {
        self.copies.len()
    }

    /// Updates `slot`'s contribution, marking only affected copies dirty and
    /// dropping a copy entry as soon as its last slot is removed.
    fn set(&mut self, slot: u32, next: Option<(u64, C, u64, u64)>) {
        let next = next.filter(|&(_, _, from, to)| from < to);
        let idx = slot as usize;
        if next.is_none() && idx >= self.slots.len() {
            return;
        }
        if idx >= self.slots.len() {
            self.slots.resize(idx + 1, None);
        }
        let prev = self.slots[idx];
        if let (Some(old), Some((copy_id, _, from, to))) = (prev, &next)
            && old.copy_id == *copy_id
            && old.from == *from
            && old.to == *to
        {
            return;
        }

        if let Some(old) = prev {
            self.active_views = self.active_views.saturating_sub(1);
            if let Some(entry) = self.copies.get_mut(&old.copy_id) {
                let (empty, became_dirty) = entry.remove_slot(slot, old.from, old.to);
                if empty {
                    self.copies.remove(&old.copy_id);
                } else if became_dirty {
                    self.dirty_copies.push(old.copy_id);
                }
            }
        }

        match next {
            Some((copy_id, copy, from, to)) => {
                self.slots[idx] = Some(SlotContribution { copy_id, from, to });
                self.active_views += 1;
                let entry = self
                    .copies
                    .entry(copy_id)
                    .or_insert_with(|| ShadowIntervals::new(copy));
                if entry.add_slot(slot, from, to) {
                    self.dirty_copies.push(copy_id);
                }
            }
            None => {
                self.slots[idx] = None;
            }
        }
    }

    fn flush_dirty(&mut self) {
        if self.dirty_copies.is_empty() {
            return;
        }
        let gap = self.gap_threshold;
        let max = self.max_intervals;
        for copy_id in self.dirty_copies.drain(..) {
            if let Some(entry) = self.copies.get_mut(&copy_id)
                && entry.dirty
            {
                entry.recompute(gap, max);
            }
        }
    }

    /// Forgets the slots of one of `parts` parts (`HostHeap::buffer_slots_of`),
    /// shrinking affected copy intervals incrementally.
    fn forget_part(&mut self, part: u32, parts: u32) {
        if parts == 0 {
            return;
        }
        let mut slot = part as usize;
        while slot < self.slots.len() {
            if self.slots[slot].is_some() {
                self.set(slot as u32, None);
            }
            slot += parts as usize;
        }
    }

    /// Collects all slot indices referencing copies for which `dead` returns
    /// true, in O(copies + dead_slots) without scanning `self.slots`.
    fn slots_matching_copies(&self, mut dead: impl FnMut(u64, &C) -> bool) -> Vec<u32> {
        let mut out = Vec::new();
        for (&id, entry) in &self.copies {
            if dead(id, &entry.copy) {
                out.extend(entry.slots.iter().copied());
            }
        }
        out
    }

    /// Yields `(copy_id, copy, disjoint_intervals, hole_bytes)` per active copy,
    /// recomputing any dirty copies first.
    fn iter_copies(&mut self) -> impl Iterator<Item = (u64, &C, &[(u64, u64)], u64)> {
        self.flush_dirty();
        self.copies.iter().map(|(&id, entry)| {
            (
                id,
                &entry.copy,
                entry.coalesced.as_slice(),
                entry.hole_bytes,
            )
        })
    }
}

#[cfg(test)]
mod heap_range_tests {
    use super::{
        BufferSweep, HEAP_ROUND, HeapRanges, MAX_INTERVALS_PER_COPY, MERGE_GAP_BYTES,
        coalesce_intervals,
    };

    /// Round by round every slot is looked at again once, whatever was
    /// written between, and what a slot holds is what was found last.
    #[test]
    fn every_slot_is_looked_at_again_in_a_round() {
        const SLOTS: u32 = 1000;
        let mut ranges = HeapRanges::default();
        ranges.set(7, None);
        assert_eq!(ranges.active_views(), 0);
        for slot in (0..SLOTS).step_by(3) {
            ranges.set(slot, Some((1, (), 0, 1)));
        }
        let parts = HEAP_ROUND as u32;
        for pass in 1..=HEAP_ROUND {
            let part = (pass % HEAP_ROUND) as u32;
            ranges.forget_part(part, parts);
            for slot in (0..SLOTS).step_by(3).filter(|slot| slot % parts == part) {
                assert!(
                    ranges.slots[slot as usize].is_none(),
                    "slot {slot} not forgotten"
                );
                ranges.set(slot, Some((1, (), pass, pass + 1)));
            }
            assert_eq!(ranges.active_views(), SLOTS.div_ceil(3));
        }
        assert!(
            ranges.slots.iter().flatten().all(|c| c.from != 0),
            "a slot not looked at in a round"
        );
        ranges.set(3, None);
        assert_eq!(ranges.active_views(), SLOTS.div_ceil(3) - 1);
    }

    #[test]
    fn copy_spans_incremental_merge_and_clear() {
        let mut active = 0u32;
        let mut parts = [(u64::MAX, 0u64); HEAP_ROUND as usize];
        let mut merged = (u64::MAX, 0u64);
        let expand = |active: &mut u32, parts: &mut [(u64, u64); HEAP_ROUND as usize], merged: &mut (u64, u64), p: usize, f: u64, t: u64| {
            let bit = 1u32 << p;
            if *active & bit == 0 {
                *active |= bit;
                parts[p] = (f, t);
            } else {
                parts[p].0 = parts[p].0.min(f);
                parts[p].1 = parts[p].1.max(t);
            }
            merged.0 = merged.0.min(f);
            merged.1 = merged.1.max(t);
        };
        expand(&mut active, &mut parts, &mut merged, 2, 100, 300);
        expand(&mut active, &mut parts, &mut merged, 5, 50, 200);
        expand(&mut active, &mut parts, &mut merged, 2, 120, 450);
        assert_eq!(merged, (50, 450));
        // Clear part 5 -> merged should tighten to part 2's (100, 450).
        active &= !(1u32 << 5);
        parts[5] = (u64::MAX, 0);
        let (mut lo, mut hi, mut m) = (u64::MAX, 0u64, active);
        while m != 0 {
            let p = m.trailing_zeros() as usize;
            m &= m - 1;
            lo = lo.min(parts[p].0);
            hi = hi.max(parts[p].1);
        }
        assert_eq!((lo, hi), (100, 450));
    }

    /// A 174 MiB buffer with two small endpoint views keeps its ~174 MiB hole
    /// excluded instead of flattening to one `(min, max)` envelope, merges
    /// views within `MERGE_GAP_BYTES`, and keeps the widest holes when capped.
    #[test]
    fn disjoint_intervals_skip_174mb_hole_and_respect_gap_boundary() {
        const BASE: u64 = 0x277b_0000;
        const SIZE: u64 = 0x0ae0_0000; // 174 MiB
        let mut ranges = HeapRanges::default();

        // Two small views at the start (gap 28 KiB <= 256 KiB -> merged) and one
        // at the tail (~174 MiB away -> kept disjoint).
        ranges.set(1, Some((42, "buf174", BASE, BASE + 4096)));
        ranges.set(2, Some((42, "buf174", BASE + 32 * 1024, BASE + 36 * 1024)));
        ranges.set(3, Some((42, "buf174", BASE + SIZE - 4096, BASE + SIZE)));

        let copies: Vec<_> = ranges
            .iter_copies()
            .map(|(id, &name, spans, holes)| (id, name, spans.to_vec(), holes))
            .collect();
        assert_eq!(copies.len(), 1);
        let (id, name, spans, holes) = &copies[0];
        assert_eq!((*id, *name), (42, "buf174"));
        assert_eq!(
            spans,
            &vec![(BASE, BASE + 36 * 1024), (BASE + SIZE - 4096, BASE + SIZE)]
        );
        assert_eq!(*holes, SIZE - 40 * 1024);

        // Removing the tail slot shrinks the copy back to only the head span.
        ranges.set(3, None);
        let spans_after: Vec<_> = ranges
            .iter_copies()
            .flat_map(|(_, _, spans, _)| spans.iter().copied())
            .collect();
        assert_eq!(spans_after, vec![(BASE, BASE + 36 * 1024)]);

        // Exact threshold boundary: `MERGE_GAP_BYTES` merges, `MERGE_GAP_BYTES + 1` splits.
        let at_limit = coalesce_intervals(
            [(0, 4096), (4096 + MERGE_GAP_BYTES, 8192 + MERGE_GAP_BYTES)].into_iter(),
            MERGE_GAP_BYTES,
            MAX_INTERVALS_PER_COPY,
        );
        assert_eq!(at_limit, vec![(0, 8192 + MERGE_GAP_BYTES)]);

        let over_limit = coalesce_intervals(
            [
                (0, 4096),
                (4096 + MERGE_GAP_BYTES + 1, 8192 + MERGE_GAP_BYTES + 1),
            ]
            .into_iter(),
            MERGE_GAP_BYTES,
            MAX_INTERVALS_PER_COPY,
        );
        assert_eq!(
            over_limit,
            vec![
                (0, 4096),
                (4096 + MERGE_GAP_BYTES + 1, 8192 + MERGE_GAP_BYTES + 1)
            ]
        );

        // When capped to 2 intervals, the smallest adjacent gap is merged while
        // the giant 100 MiB hole stays excluded.
        let capped = coalesce_intervals(
            [
                (0, 4096),
                (1 << 20, (1 << 20) + 4096),
                (101 << 20, (101 << 20) + 4096),
            ]
            .into_iter(),
            MERGE_GAP_BYTES,
            2,
        );
        assert_eq!(
            capped,
            vec![(0, (1 << 20) + 4096), (101 << 20, (101 << 20) + 4096)]
        );
    }

    /// Evicting a dead copy locates only its `k` associated slots directly from
    /// `ShadowIntervals::slots` and tracks slot reassignments without stale entries.
    #[test]
    fn dead_copy_eviction_targets_only_associated_slots() {
        use std::sync::Arc;

        let mut ranges: HeapRanges<Arc<u64>> = HeapRanges::default();
        let live = Arc::new(1u64);
        let dead = Arc::new(2u64);

        // Place slots across a wide sparse index space.
        ranges.set(10, Some((1, live.clone(), 0x1000, 0x2000)));
        ranges.set(500_000, Some((2, dead.clone(), 0x3000, 0x4000)));
        ranges.set(900_000, Some((2, dead.clone(), 0x5000, 0x6000)));

        // Reassign slot 900_000 from `dead` to `live`: `dead` must keep only slot 500_000.
        ranges.set(900_000, Some((1, live.clone(), 0x7000, 0x8000)));
        drop(dead);

        // Only `HeapRanges` holds the sole remaining `Arc` for copy 2.
        let mut stale = ranges.slots_matching_copies(|_, shadow| Arc::strong_count(shadow) == 1);
        stale.sort_unstable();
        assert_eq!(stale, vec![500_000]);

        for slot in stale {
            ranges.set(slot, None);
        }
        assert_eq!(ranges.copy_count(), 1);
        assert_eq!(ranges.active_views(), 2);

        let mut live_slots = ranges.slots_matching_copies(|id, _| id == 1);
        live_slots.sort_unstable();
        assert_eq!(live_slots, vec![10, 900_000]);
    }

    /// Production `BufferSweep` keeps disjoint 256 KiB sub-intervals per copy
    /// and evicts dead copies (`strong_count == 1`) with their `slot_meta` cleared.
    #[test]
    fn buffer_sweep_preserves_disjoint_spans_and_evicts_dead_copies() {
        const BASE: u64 = 0x277b_0000;
        const SIZE: u64 = 0x0ae0_0000;
        let mut backing_live = vec![0u8; 4096];
        let mut backing_dead = vec![0u8; 4096];
        let live = crate::shadow::Shadow::unbacked(BASE, backing_live.as_mut_ptr(), SIZE, false);
        let dead = crate::shadow::Shadow::unbacked(
            BASE + 0x1000_0000,
            backing_dead.as_mut_ptr(),
            0x10_0000,
            false,
        );
        let live_key = std::sync::Arc::as_ptr(&live) as usize;

        let mut sweep = BufferSweep::default();
        sweep.set(1, Some((live.clone(), BASE, BASE + 4096)), 11, false);
        sweep.set(2, Some((live.clone(), BASE + 32 * 1024, BASE + 36 * 1024)), 12, false);
        sweep.set(3, Some((live.clone(), BASE + SIZE - 4096, BASE + SIZE)), 13, false);
        sweep.set(500, Some((dead.clone(), BASE + 0x1000_0000, BASE + 0x1000_1000)), 99, true);
        assert_eq!(sweep.flush_dirty(), 4);

        let live_entry = sweep.copies.get(&live_key).expect("live copy tracked");
        assert_eq!(
            live_entry.coalesced,
            vec![(BASE, BASE + 36 * 1024), (BASE + SIZE - 4096, BASE + SIZE)]
        );
        assert_eq!(live_entry.hole_bytes, SIZE - 40 * 1024);

        // `Shadow::unbacked` intentionally leaks one `Arc` so its dummy COM
        // handle is never dropped; test `BufferSweep`'s O(copies + k) eviction
        // path directly via `evict_copies_matching`.
        let evicted = sweep.evict_copies_matching(|s| std::sync::Arc::ptr_eq(s, &dead));
        assert_eq!(evicted, vec![500]);
        assert!(!sweep.has_slot(500));
        assert_eq!(sweep.meta(500), (0, false));
        assert_eq!(sweep.active_views, 3);
        assert_eq!(sweep.copies.len(), 1);
    }

    /// 验证 `BufferSweep::prune_stale_in_part_with` 与单遍融合 `prune_and_retain_slots_with` 完成
    /// 1/32 分片有效槽确认、静态 UAV 续报、`tabled_fast` 位图快跳与过期槽清理，且不触碰其他分片。
    #[test]
    fn buffer_sweep_prune_part_deduplicates_static_checks_and_renews_uav() {
        const BASE: u64 = 0x3000_0000;
        let mut backing = vec![0u8; 4096];
        let shadow = crate::shadow::Shadow::unbacked(BASE, backing.as_mut_ptr(), 0x10_0000, false);

        let step = HEAP_ROUND as u32;
        let s0 = 3u32;
        let s1 = s0 + step;
        let s2 = s0 + step * 2;
        let s3 = s0 + step * 3;
        let mut sweep = BufferSweep::default();
        // part = 3: s0 (静态 SRV), s1 (静态 UAV), s2 (被绘制表接管), s3 (记录已变/过期)
        // part = 4: 槽 4 (其他分片，不得触碰)
        sweep.set(s0, Some((shadow.clone(), BASE, BASE + 0x1000)), 103, false);
        sweep.set(s1, Some((shadow.clone(), BASE + 0x2000, BASE + 0x3000)), 119, true);
        sweep.set(s2, Some((shadow.clone(), BASE + 0x4000, BASE + 0x5000)), 135, true);
        sweep.set(s3, Some((shadow.clone(), BASE + 0x6000, BASE + 0x7000)), 151, false);
        sweep.set(4, Some((shadow.clone(), BASE + 0x8000, BASE + 0x9000)), 104, false);
        assert_eq!(sweep.flush_dirty(), 5);

        let mut unordered = Vec::new();
        let mut match_calls = Vec::new();
        let already_valid = sweep.prune_stale_in_part_with(
            3,
            true,
            &mut unordered,
            |slot| slot == s2,
            |slot, expected| {
                match_calls.push((slot, expected));
                slot == s0 || slot == s1
            },
        );

        assert_eq!(already_valid, vec![s0, s1]);
        // 槽 s2 被绘制表接管后应短路，不应触发 `still_matches` 读客体内存。
        assert_eq!(match_calls, vec![(s0, 103), (s1, 119), (s3, 151)]);
        // 仅静态 UAV 槽 s1 续报 `picked::shown`。
        assert_eq!(unordered.len(), 1);
        assert_eq!((unordered[0].1, unordered[0].2), (BASE + 0x2000, BASE + 0x3000));
        // 槽 s2、s3 已摘除；槽 s0、s1、4 保留。
        assert!(sweep.has_slot(s0));
        assert!(sweep.has_slot(s1));
        assert!(!sweep.has_slot(s2));
        assert!(!sweep.has_slot(s3));
        assert!(sweep.has_slot(4));
        assert_eq!(sweep.meta(s2), (0, false));
        assert_eq!(sweep.meta(s3), (0, false));
        assert_eq!(sweep.active_views, 3);

        // 再验单遍融合 `prune_and_retain_slots_with`：位图命中的表内槽应跳过逐槽 `is_tabled`。
        sweep.set(s2, Some((shadow.clone(), BASE + 0x4000, BASE + 0x5000)), 135, false);
        sweep.set(s3, Some((shadow.clone(), BASE + 0x6000, BASE + 0x7000)), 151, false);
        let mut slots = vec![s0, s2, s3 + 1];
        let mut unordered2 = Vec::new();
        let mut fallback_tabled_calls = 0usize;
        let skipped = sweep.prune_and_retain_slots_with(
            Some(3),
            true,
            &mut slots,
            &mut unordered2,
            |w| if w == (s2 >> 5) as usize { 1u32 << (s2 & 31) } else { 0 },
            |_| {
                fallback_tabled_calls += 1;
                false
            },
            |slot, _| slot == s0 || slot == s1,
        );
        assert_eq!(skipped, 2); // s0 未变跳过 + s2 位图命中表内跳过
        assert_eq!(slots, vec![s3 + 1]);
        assert!(!sweep.has_slot(s2)); // s2 被表内位图摘除
        assert!(!sweep.has_slot(s3)); // 不在 `slots` 内的过期分片槽 s3 在锁步扫描中被同步清掉
        assert_eq!(unordered2.len(), 1); // 不在 `slots` 内的静态 UAV s1 续报
        assert_eq!(fallback_tabled_calls, 4); // s0, s1, s3, s3+1 走回退，s2 命中 `fast_tabled_mask` 免调用
    }

    /// The spans of 4,400 copies from the ranges of 72,000 slots, as a pass
    /// makes them, incrementally vs from a flat table. Run with
    /// `--ignored --nocapture`.
    #[test]
    #[ignore]
    fn spans_of_a_pass() {
        use std::collections::HashMap;
        use std::sync::Arc;
        let copies: Vec<Arc<u64>> = (0..4400).map(Arc::new).collect();
        let (mut table, mut slots) = (HashMap::new(), HeapRanges::default());
        for slot in 0..72_000u32 {
            let copy_idx = slot as usize * 7919 % 4400;
            let copy = &copies[copy_idx];
            let (from, to) = (u64::from(slot), u64::from(slot) + 64);
            table.insert(slot, (copy.clone(), from, to));
            slots.set(slot, Some((copy_idx as u64, copy.clone(), from, to)));
        }
        fn join<S: std::hash::BuildHasher + Default>(
            ranges: &mut dyn Iterator<Item = &(Arc<u64>, u64, u64)>,
        ) -> usize {
            let mut spans: HashMap<usize, (Arc<u64>, u64, u64), S> = HashMap::default();
            for (copy, from, to) in ranges {
                let span = spans
                    .entry(Arc::as_ptr(copy) as usize)
                    .or_insert_with(|| (copy.clone(), *from, *to));
                span.1 = span.1.min(*from);
                span.2 = span.2.max(*to);
            }
            spans.len()
        }
        let best = |f: &mut dyn FnMut() -> usize| {
            (0..30)
                .map(|_| {
                    let t = std::time::Instant::now();
                    assert_eq!(f(), 4400);
                    t.elapsed().as_secs_f64() * 1e3
                })
                .fold(f64::MAX, f64::min)
        };
        println!(
            "{:.2} ms from the table, {:.2} ms incrementally",
            best(&mut || join::<std::hash::RandomState>(&mut table.values())),
            best(&mut || slots.iter_copies().count()),
        );
    }
}

/// Textures brought up to date for shaders that pick them by index
/// ([`State::heap_textures`]), the bytes of their memory, and the slots
/// still waiting.
pub(crate) static HEAP_TEXTURES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_TEXTURE_BYTES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_TEXTURES_WAITING: AtomicU64 = AtomicU64::new(0);
/// Passes that made no texture because the card had no room
/// (`crate::resource::room`), for the memory line.
pub(crate) static HEAP_TEXTURES_FULL: AtomicU64 = AtomicU64::new(0);

/// Frames after a whole upload of a texture picked by index at which its
/// memory is looked at again, each counted from the look before.
const RECHECK_FRAMES: [u64; 5] = [4, 12, 40, 120, 400];

fn next_texture_recheck(unchanged_looks: u8, changed_in_place: bool) -> Option<(u8, u64)> {
    let next = usize::from(unchanged_looks) + 1;
    if let Some(&wait) = RECHECK_FRAMES.get(next) {
        Some((next as u8, wait))
    } else {
        changed_in_place.then_some((unchanged_looks, RECHECK_FRAMES[RECHECK_FRAMES.len() - 1]))
    }
}

/// 复查确认内容未变后计算下一次复查排期：
/// 沿 `RECHECK_FRAMES` 递进；到达末档且曾标记 `changed_in_place` 时，
/// 仅当物理页仍存在跨虚拟地址别名（`still_aliased()`）才保留 400 帧周期，
/// 避免已解除别名的旧槽位永久滞留 `TextureQueue`。
fn next_recheck_after_unchanged(
    unchanged_looks: u8,
    changed_in_place: bool,
    still_aliased: impl FnOnce() -> bool,
) -> Option<(u8, u64)> {
    let next = usize::from(unchanged_looks) + 1;
    if RECHECK_FRAMES.get(next).is_some() {
        next_texture_recheck(unchanged_looks, changed_in_place)
    } else if changed_in_place && still_aliased() {
        next_texture_recheck(unchanged_looks, true)
    } else {
        None
    }
}

/// 计算纹理在 `same` 或实际上传后的复查排期：
/// 返回 `(起始 unchanged_looks, 等待帧数, 是否标记 changed_in_place)`。
/// 对已绑定且字节未变、非别名、未发生静默改写且非烘焙的槽位（多由跨块映射顺带唤醒），
/// 仅安排 1 次末档 `+RECHECK_FRAMES[0]` 确认复查，既能兜住仍在进行的异步写入，
/// 确认无变后即移出队列，防止 `same` 槽被放大为 5 轮 576 帧长期滞留。
fn recheck_schedule_plan(
    already_shown_same: bool,
    aliased: bool,
    changed_in_place: bool,
    baking: bool,
    again_in: u64,
) -> (u8, u64, bool) {
    if already_shown_same && !aliased && !changed_in_place && !baking {
        ((RECHECK_FRAMES.len() - 1) as u8, RECHECK_FRAMES[0], false)
    } else {
        let wait = if aliased { RECHECK_FRAMES[0].min(4) } else { again_in };
        (0, wait, changed_in_place || aliased)
    }
}

/// 单次 `heap_textures` 扫查内的局部缓存：
/// 去重同轮内多个 bindless 槽位对同一内存范围的指纹读取、映射字节查询、
/// 别名判定与正命中 `unchanged` 摘要，并在实际触发上传时即时失效/刷新。
#[derive(Default)]
struct HeapTexturePassCache {
    fingerprints: std::collections::HashMap<
        (u64, u64),
        u64,
        std::hash::BuildHasherDefault<crate::host::AddressHash>,
    >,
    mapped: std::collections::HashMap<
        (u64, u64),
        u64,
        std::hash::BuildHasherDefault<crate::host::AddressHash>,
    >,
    aliased: std::collections::HashMap<
        (usize, usize),
        bool,
        std::hash::BuildHasherDefault<crate::host::AddressHash>,
    >,
    unchanged_ok: std::collections::HashSet<
        (usize, u32),
        std::hash::BuildHasherDefault<crate::host::AddressHash>,
    >,
}

impl HeapTexturePassCache {
    /// 读取或复用本轮 `(at, len)` 的内容指纹。
    fn fingerprint(&mut self, at: u64, len: u64, compute: impl FnOnce(u64, u64) -> u64) -> u64 {
        *self.fingerprints.entry((at, len)).or_insert_with(|| compute(at, len))
    }

    /// 实际上传后重算并覆盖本轮 `(at, len)` 的内容指纹。
    fn refresh_fingerprint(&mut self, at: u64, len: u64, compute: impl FnOnce(u64, u64) -> u64) -> u64 {
        let fp = compute(at, len);
        self.fingerprints.insert((at, len), fp);
        fp
    }

    /// 查询或复用本轮 `(address, len)` 的已映射字节数。
    fn mapped_bytes(&mut self, address: u64, len: u64, query: impl FnOnce(u64, u64) -> u64) -> u64 {
        *self.mapped.entry((address, len)).or_insert_with(|| query(address, len))
    }

    /// 查询或复用本轮 64 KiB 对齐范围内是否存在跨虚拟地址别名。
    fn is_aliased(&mut self, at: u64, len: u64, query: impl FnOnce(usize, usize) -> bool) -> bool {
        let start = at as usize & !0xffff;
        let end = at.saturating_add(len) as usize;
        *self.aliased.entry((start, end)).or_insert_with(|| query(start, end))
    }

    /// 复用本轮 `(resource, first)` 的正命中 `unchanged` 结果；不缓存 `false`。
    fn unchanged_hit(&mut self, resource: usize, first: u32, check: impl FnOnce() -> bool) -> bool {
        if self.unchanged_ok.contains(&(resource, first)) {
            return true;
        }
        let ok = check();
        if ok {
            self.unchanged_ok.insert((resource, first));
        }
        ok
    }

    /// 某资源实际进入上传路径或检测到原地改写后，清除其所有 mip 级别在本轮的 `unchanged` 正命中缓存。
    fn invalidate_unchanged(&mut self, resource: usize) {
        self.unchanged_ok.retain(|&(r, _)| r != resource);
    }

    /// 检测到原地改写后清除该地址范围在本轮缓存的映射字节数与别名判定，避免后续步骤读到旧状态。
    fn invalidate_range(&mut self, at: u64, len: u64) {
        self.mapped.remove(&(at, len));
        let start = at as usize & !0xffff;
        let end = at.saturating_add(len) as usize;
        self.aliased.remove(&(start, end));
    }

    /// 按安全策略检查 `(resource, first)` 是否未变：
    /// - `changed_in_place` 时先失效同资源全部正命中缓存并旁路缓存直接重验；
    /// - `baking` 或 `partly`（不会写入配对指纹）时同样旁路缓存，防止旧正命中与新指纹错配吞掉并发写入。
    fn check_unchanged(
        &mut self,
        resource: usize,
        first: u32,
        baking: bool,
        changed_in_place: bool,
        partly: bool,
        check: impl FnOnce() -> bool,
    ) -> bool {
        if changed_in_place {
            self.invalidate_unchanged(resource);
        }
        if baking || changed_in_place || partly {
            check()
        } else {
            self.unchanged_hit(resource, first, check)
        }
    }
}

/// 一轮 `heap_textures` 结束时的收尾状态，用于判断是否可免去同帧重复扫查。
#[derive(Clone, Copy, Debug)]
struct CleanPassOutcome {
    frame: u64,
    host_id: usize,
    baking: bool,
    served: bool,
    refused: usize,
    room: bool,
    census_due: u64,
    due_count: usize,
    writes_before_due: u64,
    writes_after: u64,
    noted_after: bool,
    dirty_gen_before: u64,
}

/// 记录同帧同堆最近一次已完全排空的普通 `heap_textures` 扫查，
/// 避免 `early_textures` 与 `heap_buffers` 在无新写入/重映射时同帧重复扫描 `TextureQueue`。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct CleanTexturePassTracker {
    entry: Option<(u64, usize, u64)>,
    /// 每次非干净结束或挂起槽位时单调递增，防止多线程乱序 `finish()` 用旧快照覆盖后发的脏状态。
    dirty_gen: u64,
}

impl CleanTexturePassTracker {
    const fn new() -> Self {
        Self { entry: None, dirty_gen: 0 }
    }

    /// 采样当前脏代数（须在 `texture_slots_room` 之前调用）。
    fn dirty_gen(&self) -> u64 {
        self.dirty_gen
    }

    /// 递增脏代数并清除同帧同堆的干净缓存。
    fn mark_dirty(&mut self, frame: u64, host_id: usize) {
        self.dirty_gen = self.dirty_gen.wrapping_add(1);
        if self.entry.is_some_and(|(f, h, _)| f == frame && h == host_id) {
            self.entry = None;
        }
    }

    /// 仅当非烘焙、无待处理内存通知且同帧同堆写序号未变时允许跳过重复扫查。
    fn can_skip(&self, frame: u64, host_id: usize, writes: u64, noted: bool, baking: bool) -> bool {
        !baking && !noted && self.entry == Some((frame, host_id, writes))
    }

    /// 本轮完全排空且期间无并发脏事件（`dirty_gen` 未变）时登记干净状态；否则递增 `dirty_gen` 并清除旧记录。
    fn finish(&mut self, outcome: CleanPassOutcome) {
        let clean = !outcome.baking
            && outcome.served
            && outcome.refused == 0
            && outcome.room
            && outcome.census_due <= outcome.due_count as u64
            && !outcome.noted_after
            && outcome.writes_after == outcome.writes_before_due;
        if clean {
            if self.dirty_gen == outcome.dirty_gen_before {
                self.entry = Some((outcome.frame, outcome.host_id, outcome.writes_before_due));
            }
        } else {
            self.mark_dirty(outcome.frame, outcome.host_id);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NonBakeGateState {
    /// 同帧同堆已完成非烘焙扫描（或已消耗续跑额度），后续同帧非烘焙直接跳过。
    Done,
    /// `early_textures` 因预算提前截断且仍有真实 `fresh`/`partly` 积压时，
    /// 授予 `heap_buffers` 单次有界续跑的剩余毫秒预算。
    Remaining(u64),
}

struct HeapTexGateState {
    running: bool,
    /// 同帧同堆的非烘焙扫描门控状态：`(frame, host_id, state)`。
    non_bake_frame: Option<(u64, usize, NonBakeGateState)>,
}

/// 非阻塞并发门控与同帧非烘焙去重器：
/// - 正常排空或无 `fresh`/`partly` 积压时记为 `Done`，同帧后续非烘焙立即跳过（零双扫）；
/// - 若 `early_textures` 触达预算且仍有真实 `fresh`/`partly` 积压，可移交单次 `Remaining(rem_ms)` 续跑，
///   续跑进入后在释放时无条件转为 `Done`，保证单帧至多续跑一次且总耗时受单帧上限严格约束；
/// - 烘焙态（`baking == true`）100% 串行等待并忽略非烘焙去重，零画质妥协。
struct HeapTexGate {
    state: std::sync::Mutex<HeapTexGateState>,
    done: std::sync::Condvar,
    /// 若当前帧存在待 `heap_buffers` 承接的单次 `Remaining` 续跑，记录该帧号供无锁快判；否则 `u64::MAX`。
    remaining_frame: AtomicU64,
}

struct HeapTexGuard<'a> {
    gate: &'a HeapTexGate,
    remaining_ms: Option<u64>,
    mark_non_bake: Option<(u64, usize, NonBakeGateState)>,
}

impl HeapTexGate {
    const fn new() -> Self {
        Self {
            state: std::sync::Mutex::new(HeapTexGateState {
                running: false,
                non_bake_frame: None,
            }),
            done: std::sync::Condvar::new(),
            remaining_frame: AtomicU64::new(u64::MAX),
        }
    }

    #[inline]
    fn has_remaining_for(&self, frame: u64) -> bool {
        self.remaining_frame.load(Ordering::Acquire) == frame
    }

    fn enter(&self, frame: u64, host_id: usize, baking: bool) -> Option<HeapTexGuard<'_>> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if baking {
            while st.running {
                st = self.done.wait(st).unwrap_or_else(|e| e.into_inner());
            }
            st.running = true;
            return Some(HeapTexGuard { gate: self, remaining_ms: None, mark_non_bake: None });
        }
        if st.running {
            return None;
        }
        match st.non_bake_frame {
            Some((f, h, NonBakeGateState::Done)) if f == frame && h == host_id => None,
            Some((f, h, NonBakeGateState::Remaining(rem))) if f == frame && h == host_id => {
                st.running = true;
                self.remaining_frame.store(u64::MAX, Ordering::Release);
                // 续跑通道释放时无条件锁定为 `Done`，确保单帧至多一次有界续跑。
                Some(HeapTexGuard {
                    gate: self,
                    remaining_ms: Some(rem),
                    mark_non_bake: Some((frame, host_id, NonBakeGateState::Done)),
                })
            }
            _ => {
                st.running = true;
                Some(HeapTexGuard { gate: self, remaining_ms: None, mark_non_bake: None })
            }
        }
    }
}

impl HeapTexGuard<'_> {
    #[inline]
    fn remaining_ms(&self) -> Option<u64> {
        self.remaining_ms
    }

    #[inline]
    fn mark_non_bake_scanned(&mut self, frame: u64, host_id: usize) {
        self.mark_non_bake = Some((frame, host_id, NonBakeGateState::Done));
    }

    #[inline]
    fn mark_non_bake_remaining(&mut self, frame: u64, host_id: usize, rem_ms: u64) {
        let state = if rem_ms > 0 && self.remaining_ms.is_none() {
            NonBakeGateState::Remaining(rem_ms)
        } else {
            NonBakeGateState::Done
        };
        self.mark_non_bake = Some((frame, host_id, state));
    }
}

impl Drop for HeapTexGuard<'_> {
    fn drop(&mut self) {
        let mut st = self.gate.state.lock().unwrap_or_else(|e| e.into_inner());
        st.running = false;
        if let Some(k) = self.mark_non_bake {
            st.non_bake_frame = Some(k);
            match k.2 {
                NonBakeGateState::Remaining(_) => {
                    self.gate.remaining_frame.store(k.0, Ordering::Release);
                }
                NonBakeGateState::Done => {
                    self.gate.remaining_frame.store(u64::MAX, Ordering::Release);
                }
            }
        }
        self.gate.done.notify_all();
    }
}

static HEAP_TEX_GATE: HeapTexGate = HeapTexGate::new();

/// 非 `VICTORY_SWEEP_PER_HEAP` 模式下全堆共享的 `heap_buffer_pass` 帧认领槽；
/// `early_textures` 提前预热与 `heap_buffers` 共享同一单调原子槽（存 `frame.saturating_add(1)`，0 表示未认领），
/// 确保乱序线程绝不回退帧号或同帧双派发。
static HEAP_BUFFERS_FRAME: AtomicU64 = AtomicU64::new(0);
/// 非 `VICTORY_SWEEP_PER_HEAP` 模式下全堆共享的原子认领槽（先抢占再进 `WHOLE_PASS`）。
static HEAP_BUFFERS_CLAIMED: AtomicU64 = AtomicU64::new(0);
/// 最近出现 `SLOT_STRIDES` 着色器请求的帧号，防止纯菜单/2D 帧提前触发无谓 `hbp_work`。
static LAST_STRIDES_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);

/// 串行化 `heap_buffer_pass` 胜者入队/同步的互斥锁：
/// 兄弟录制线程先经 `claimed.fetch_max` 无阻塞直返，仅当前帧唯一胜者进入临界区。
static WHOLE_PASS: std::sync::Mutex<()> = std::sync::Mutex::new(());

struct HeapPass<'a> {
    claimed: &'a AtomicU64,
    done: &'a AtomicU64,
    prev_claimed: u64,
    token: u64,
    finished: bool,
    _guard: std::sync::MutexGuard<'a, ()>,
}

impl<'a> HeapPass<'a> {
    #[inline]
    fn is_done(done: &AtomicU64, frame: u64) -> bool {
        done.load(Ordering::Acquire) >= frame.saturating_add(1)
    }

    #[inline]
    fn is_claimed(claimed: &AtomicU64, frame: u64) -> bool {
        claimed.load(Ordering::Acquire) >= frame.saturating_add(1)
    }

    /// 尝试原子认领 `frame` 的 `heap_buffer_pass`：
    /// 先以 `claimed.fetch_max(token)` 抢占，兄弟线程零锁直返不陪等 `WHOLE_PASS`；
    /// 仅抢占胜者获取 `WHOLE_PASS`，异常未调用 `finish()` 时 `Drop` 自动回滚 `claimed` 允许重试。
    fn begin(claimed: &'a AtomicU64, done: &'a AtomicU64, frame: u64) -> Option<Self> {
        let token = frame.saturating_add(1);
        if done.load(Ordering::Acquire) >= token || claimed.load(Ordering::Acquire) >= token {
            return None;
        }
        let prev = claimed.fetch_max(token, Ordering::AcqRel);
        if prev >= token {
            return None;
        }
        let guard = WHOLE_PASS.lock().unwrap_or_else(|e| e.into_inner());
        if done.load(Ordering::Acquire) >= token {
            let _ = claimed.compare_exchange(token, prev, Ordering::Release, Ordering::Relaxed);
            return None;
        }
        Some(Self {
            claimed,
            done,
            prev_claimed: prev,
            token,
            finished: false,
            _guard: guard,
        })
    }

    /// 在刷新记录（同步）或 `aside` 入队（异步）完成后以 `Release` 语义发布帧完成戳并释放锁。
    #[inline]
    fn finish(mut self) {
        self.done.fetch_max(self.token, Ordering::Release);
        self.finished = true;
    }
}

impl Drop for HeapPass<'_> {
    fn drop(&mut self) {
        if !self.finished {
            let _ = self.claimed.compare_exchange(
                self.token,
                self.prev_claimed,
                Ordering::Release,
                Ordering::Relaxed,
            );
        }
    }
}

/// 判定是否应在 `early_textures` 入口提前异步发起 `hbp_work`：
/// 仅当 `aside` 开启、最近 2 帧内存在 `SLOT_STRIDES` 活跃使用且本帧/本堆尚未被认领时返回 `true`。
#[inline]
fn should_prekick_heap_buffers(
    aside_on: bool,
    frame: u64,
    last_strides_frame: u64,
    already_claimed: bool,
) -> bool {
    aside_on
        && !already_claimed
        && last_strides_frame != u64::MAX
        && frame.saturating_sub(last_strides_frame) <= 2
}

/// `HT_BOOKKEEP`（`bk`）偶发逼近/超出单帧时间预算时，对存在真实 `fresh`/`partly` 积压的非烘焙帧保留的
/// 最小上传保底，同时以 `MAX_FRESH_FLOOR_SCANNED` 封顶超时扫描槽数防止全未映射/`same` 队列拖尾。
const MIN_FRESH_UPLOAD_FLOOR: usize = 4;
const MAX_FRESH_FLOOR_SCANNED: usize = 16;

#[inline]
fn heap_tex_loop_budget_exceeded(
    spent_bytes: u64,
    bytes_at_most: u64,
    elapsed: std::time::Duration,
    span: std::time::Duration,
    fresh_due: usize,
    uploaded_in_pass: usize,
    scanned_over_budget: usize,
) -> bool {
    if spent_bytes >= bytes_at_most {
        return true;
    }
    if elapsed <= span {
        return false;
    }
    fresh_due == 0
        || uploaded_in_pass >= MIN_FRESH_UPLOAD_FLOOR
        || scanned_over_budget >= MAX_FRESH_FLOOR_SCANNED
}

/// 非烘焙态同步 `heap_textures` 默认单轮上传时间预算（毫秒，仅计上传循环，不含前置 `bk` 账本整理）。
const DEFAULT_TEXTURE_STAGE_MS: u64 = 16;
/// 非烘焙态在真实待传积压下的温和追赶时间预算（毫秒），仅由队列积压触发，绝不按慢帧反向抬升。
const BACKLOG_TEXTURE_STAGE_MS: u64 = 22;
/// 触发非烘焙态温和追赶的 `on_time` 到期队列积压门槛（排回千级水位后自动回落至常规 16 ms / 1× 预算）。
const NON_BAKE_BACKLOG_DUE_THRESHOLD: usize = 2048;
/// 非烘焙态废除低帧率反向抬升负反馈，无积压慢帧恒守 `DEFAULT_TEXTURE_STAGE_MS`。
#[cfg(test)]
const LOW_FPS_TEXTURE_STAGE_MS: u64 = DEFAULT_TEXTURE_STAGE_MS;
/// 历史低帧率帧耗门槛常量（仅单测校验非烘焙不再按慢帧反向抬升）。
#[cfg(test)]
const LOW_FPS_FRAME_MS_THRESHOLD: u64 = 60;
/// 触发 `baking` 与非烘焙追赶放大的真实 `partly + fresh` 积压门槛。
const EARLY_CATCHUP_FRESH_THRESHOLD: usize = 256;
/// 烘焙态（`baking == true`）默认单轮时间预算（毫秒），完整保留加载与角色面部烘焙精确同步门控。
const BAKE_TEXTURE_STAGE_MS: u64 = 250;
/// 触发 `baking` 追赶放大的到期槽位阈值。
const TEXTURE_CATCHUP_THRESHOLD: usize = 1024;
/// `texture::ahead` 路径延迟同步 `fingerprint()` 的突发 `fresh_due` 门槛。
const AHEAD_DEFER_FP_FRESH_THRESHOLD: usize = 512;
/// 延迟指纹复查的非零偶数哨兵值：真实 `texture::fingerprint()` 恒设 bit 0（奇数），`0` 表示无复查，
/// 因此 `2` 在数学上绝不与有效指纹或无复查碰撞。
const DEFERRED_RECHECK_FINGERPRINT: u64 = 2;

/// 计算非烘焙态常规单帧同步纹理时间上限：废除 `frame_time_ms >= 60` 慢帧负反馈，恒定 `16 ms`。
#[inline]
fn adaptive_non_bake_stage_ms(_frame_time_ms: u64, _limited_host_ram: bool) -> u64 {
    DEFAULT_TEXTURE_STAGE_MS
}

/// 判定非烘焙态当前是否存在真实待传纹理积压（仅看真实 `fresh_due` 与高水位 `on_time`，绝不看帧耗）。
#[inline]
const fn is_non_bake_backlog(catchup: bool, on_time: usize, fresh_due: usize) -> bool {
    catchup && (fresh_due >= EARLY_CATCHUP_FRESH_THRESHOLD || on_time >= NON_BAKE_BACKLOG_DUE_THRESHOLD)
}

/// 判定 `texture::ahead` 突发上传是否可将 `48 KiB` 同步 `fingerprint()` 延迟至下次安全复查窗口：
/// 仅对非烘焙、非就地变更、非跨虚拟地址别名、启用 `unchanged()` 校验且 `fresh_due >= 512` 的 `ahead` 生效。
#[inline]
fn should_defer_ahead_fingerprint(
    is_ahead: bool,
    fresh_due: usize,
    baking: bool,
    changed_in_place: bool,
    aliased: bool,
    same_check_on: bool,
) -> bool {
    is_ahead
        && same_check_on
        && !baking
        && !changed_in_place
        && !aliased
        && fresh_due >= AHEAD_DEFER_FP_FRESH_THRESHOLD
}

/// 与 `texture::unchanged` 保持一致的 `VICTORY_TEXTURE_SAME` 开关读取。
#[inline]
fn texture_same_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_SAME").is_none_or(|v| v != "0"))
}

/// `heap_textures` 单轮时间与字节预算的计算输入。
#[derive(Clone, Copy, Debug)]
struct HeapTextureBudgetInput {
    per_frame_bytes: u64,
    explicit_span_ms: Option<u64>,
    catchup: bool,
    on_time: usize,
    fresh_due: usize,
    frame_time_ms: u64,
    limited_host_ram: bool,
    baking: bool,
    pass_budget: Option<(u64, u64, bool)>,
    spent_bytes: u64,
    remaining_ms: Option<u64>,
}

/// 计算单轮 `heap_textures` 的 `(时间上限, 字节上限)`：
/// - `baking == true` 及烘焙 `pass_budget` 100% 保持原样（250 / 750 / 1500 ms + 3× 字节），严守角色面部精确烘焙；
/// - 非烘焙常规帧：`early_textures` 默认 12 ms / 64 MiB，常规 `heap_textures` 16 ms / 1× 字节，绝不按慢帧反向抬升；
/// - 仅当存在真实待传积压（`fresh_due >= 256` 或 `on_time >= 2048` 且开启 `catchup`）时，将非烘焙上传预算温和放宽至
///   `22 ms` 与 `2× per_frame_bytes` 以快速排空积压；同时完整尊重显式 `VICTORY_TEXTURE_STAGE_MS` 与 `remaining_ms` 钳位。
fn heap_texture_pass_budget(input: HeapTextureBudgetInput) -> (std::time::Duration, u64) {
    let non_bake_backlog = is_non_bake_backlog(input.catchup, input.on_time, input.fresh_due);
    if let Some((ms, bytes, is_bake)) = input.pass_budget {
        if !is_bake && non_bake_backlog {
            let cap_ms = input
                .explicit_span_ms
                .map_or(BACKLOG_TEXTURE_STAGE_MS, |e| e.min(BACKLOG_TEXTURE_STAGE_MS));
            let upgraded_ms = ms.max(cap_ms);
            let upgraded_bytes = input
                .spent_bytes
                .saturating_add(bytes)
                .max(input.per_frame_bytes.saturating_mul(2));
            return (std::time::Duration::from_millis(upgraded_ms), upgraded_bytes);
        }
        return (
            std::time::Duration::from_millis(ms),
            input.spent_bytes.saturating_add(bytes),
        );
    }
    if input.baking {
        let catchup_on = input.catchup
            && (input.on_time >= TEXTURE_CATCHUP_THRESHOLD
                || input.fresh_due >= EARLY_CATCHUP_FRESH_THRESHOLD);
        let base_ms = input.explicit_span_ms.unwrap_or(BAKE_TEXTURE_STAGE_MS);
        let (bytes, span_ms) = if catchup_on {
            (input.per_frame_bytes.saturating_mul(3), base_ms.saturating_mul(3))
        } else {
            (input.per_frame_bytes, base_ms)
        };
        return (std::time::Duration::from_millis(span_ms), bytes);
    }
    let default_ms = if non_bake_backlog {
        BACKLOG_TEXTURE_STAGE_MS
    } else {
        adaptive_non_bake_stage_ms(input.frame_time_ms, input.limited_host_ram)
    };
    let mut span_ms = input.explicit_span_ms.unwrap_or(default_ms);
    if let Some(rem) = input.remaining_ms {
        span_ms = span_ms.min(rem);
    }
    let bytes = if non_bake_backlog {
        input.per_frame_bytes.saturating_mul(2)
    } else {
        input.per_frame_bytes
    };
    (std::time::Duration::from_millis(span_ms), bytes)
}

/// 同帧同堆 `heap_textures` 干净排空记录。
static TEXTURES_CLEAN_PASS: std::sync::Mutex<CleanTexturePassTracker> =
    std::sync::Mutex::new(CleanTexturePassTracker::new());

/// Looks at uploaded textures picked by index that found the memory as it
/// was, and that found it changed (uploaded again), since the start.
pub(crate) static HEAP_TEXTURES_RECHECKED: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// Uploads of textures already on the card made while it had no room for
/// new ones, since the start.
pub(crate) static HEAP_TEXTURES_REUPLOADED_FULL: AtomicU64 = AtomicU64::new(0);
/// 显存高压缺连续空洞返回 `HostResourceOutcome::Deferred` 后安全暂挂重试的槽位次数（绝不静默丢弃）。
static HEAP_TEXTURES_DEFERRED: AtomicU64 = AtomicU64::new(0);

/// 返回显存高压缺连续空洞暂挂重试的累计槽位次数，供周期 `TEX_HEALTH` 遥测输出。
#[inline]
pub(crate) fn heap_textures_deferred() -> u64 {
    HEAP_TEXTURES_DEFERRED.load(Ordering::Relaxed)
}

/// `!room && !baking` 临界显存满载态的单轮 `due` 扫描批量上限（兼顾 `texture_slot_gone` 释放与避免 4,096 槽空扫风暴）。
const NO_ROOM_DUE_LIMIT: usize = 256;
/// `!room && !baking` 临界态单轮拒传中断上限，与 `NO_ROOM_DUE_LIMIT` 对齐。
const NO_ROOM_REFUSED_LIMIT: usize = 256;
/// `!room` 拒传槽位最小冷却帧数（显存恢复后仍由 `host.texture_slots_room(frame)` 立即全量唤醒）。
const NO_ROOM_HOLD_MIN_FRAMES: u64 = 16;
/// `!room && !baking` 无显式覆写时的轻扫时间硬上限（毫秒）。
const NO_ROOM_STAGE_MS: u64 = 4;

/// 计算单轮 `heap_textures` 向 `TextureQueue` 拉取的 `due` 槽位上限。
#[inline]
fn heap_textures_due_limit(baking: bool, room: bool) -> usize {
    if baking {
        1 << 16
    } else if room {
        4096
    } else {
        NO_ROOM_DUE_LIMIT
    }
}

/// 计算单轮 `!room` 拒传中断上限：烘焙态保留 1024，非烘焙态收敛至 `NO_ROOM_REFUSED_LIMIT`。
#[inline]
fn no_room_refused_limit(baking: bool) -> usize {
    if baking { 1024 } else { NO_ROOM_REFUSED_LIMIT }
}

/// `!room` 拒传槽位的挂起冷却变更：写入 `Held`（由 `host.texture_slots_room(frame)` 立即唤醒，绝不走 `Later` 变僵尸休眠）。
#[inline]
fn no_room_held_op(index: u32, write: u64, frame: u64, most: u64) -> crate::descriptor::host::TextureQueueOp {
    crate::descriptor::host::TextureQueueOp::Held {
        index,
        write,
        due: frame.saturating_add(most.max(NO_ROOM_HOLD_MIN_FRAMES)),
    }
}

/// `!room && !baking` 且未显式配置 `VICTORY_TEXTURE_STAGE_MS` 时将单轮时间预算钳位至 `NO_ROOM_STAGE_MS`。
#[inline]
fn effective_pass_span(
    span: std::time::Duration,
    baking: bool,
    room: bool,
    explicit_span_ms: Option<u64>,
) -> std::time::Duration {
    if !baking && !room && explicit_span_ms.is_none() {
        span.min(std::time::Duration::from_millis(NO_ROOM_STAGE_MS))
    } else {
        span
    }
}

/// 判定本轮结束时是否应标记同帧非烘焙门控：非烘焙只要有 `on_time > 0` 或处于 `!room` 即登记同帧去重。
#[inline]
fn should_mark_non_bake_gate(baking: bool, on_time: usize, room: bool) -> bool {
    !baking && (on_time > 0 || !room)
}

/// 判定 `early_textures` 是否应授予 `heap_buffers` 同帧单次续跑：`!room` 时严禁同帧二次空扫。
#[inline]
#[allow(clippy::too_many_arguments)]
fn should_grant_non_bake_remaining(
    room: bool,
    is_early_pass: bool,
    served: bool,
    budget_truncated: bool,
    fresh_due: usize,
    remaining_ms: Option<u64>,
    spent_bytes: u64,
    full_bytes_cap: u64,
) -> bool {
    room && is_early_pass
        && !served
        && budget_truncated
        && fresh_due > 0
        && remaining_ms.is_none()
        && spent_bytes < full_bytes_cap
}

/// `HostResourceOutcome::Deferred` 对应的暂挂队列变更：保留待重试，绝不提交 `Done { again: None }`。
#[inline]
fn deferred_queue_op(index: u32, write: u64, frame: u64, most: u64) -> crate::descriptor::host::TextureQueueOp {
    crate::descriptor::host::TextureQueueOp::Held {
        index,
        write,
        due: frame.saturating_add(most),
    }
}

/// Whether a pass over the textures picked by index on a full card holds
/// back the slots that need a new host copy (`VICTORY_FULL_CARD_PASS=0`:
/// no, as before: they stay due, each pass looks at the same ones again
/// and stops at the 257th). Held back, such a slot is looked at again
/// after about four seconds or as soon as the card has room, and the pass
/// goes on to the slots behind it: the ones whose host copy exists and
/// only wants bringing up to date, and the ones whose memory went (letting
/// their host copies go is what makes room). What is uploaded while the
/// card has room is the same either way.
fn full_card_pass() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_FULL_CARD_PASS").is_none_or(|v| v != "0"))
}

/// Whether a texture that has its host copy is still brought up to date
/// while the card has no room for new ones (`VICTORY_REUPLOAD_WHEN_FULL=0`:
/// no).
fn reupload_when_full() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REUPLOAD_WHEN_FULL").is_none_or(|v| v != "0"))
}

/// Whether, with the card full, a texture whose slot shows another one no
/// smaller is made anyway, to take its place
/// (`crate::descriptor::host::HostHeap::texture_slot_swaps`;
/// `VICTORY_SWAP_WHEN_FULL=0`: no).
fn swap_when_full() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SWAP_WHEN_FULL").is_none_or(|v| v != "0"))
}

/// Whether textures picked by index are looked at again after their upload
/// (`VICTORY_HEAP_RECHECK=0`: no).
fn heap_recheck() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_RECHECK").is_none_or(|v| v != "0"))
}
/// Times a placed texture's slot was passed over because its memory is not
/// mapped.
pub(crate) static HEAP_TEXTURES_SAME: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_TEXTURES_AWAY: AtomicU64 = AtomicU64::new(0);
/// Slots the pass found up to date already: their texture is uploaded by
/// the draws that read it through a table (it has a staging buffer).
pub(crate) static HEAP_TEXTURES_TABLED: AtomicU64 = AtomicU64::new(0);
/// The queue of textures picked by index at the last pass
/// (`TextureQueue::census`): slots in it, due, waiting for their memory,
/// uploaded in part, and the frames the oldest due one has waited.
pub(crate) static HEAP_TEXTURES_QUEUE: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// Since the start: looks at a slot uploaded in part that found no more of
/// its memory mapped; uploads of textures not all mapped; and of those,
/// the ones whose first page was not there (asked by the first page alone,
/// as before, they counted as not there at all).
pub(crate) static HEAP_TEXTURES_PARTLY: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static DROPPED: AtomicU64 = AtomicU64::new(0);

/// Marks the last traced draw as not run on the host.
#[cfg(feature = "diagnostics")]
fn dropped(pipeline: usize) {
    crate::pipeline::note_drop(pipeline as This);
    if let Some(last) = FRAME.lock().unwrap_or_else(|e| e.into_inner()).last_mut() {
        last.push_str(" DROPPED");
    }
}

/// Dispatches run on the host so far.
static DISPATCHED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn dispatched() -> u64 {
    DISPATCHED.load(Ordering::Relaxed)
}

/// What a render target or depth view of the host is made from: the host
/// texture, and [`crate::descriptor::RtvRecord::key`].
type TargetKey = (usize, (usize, [u32; 7]));

// `root_view` 已移入 `State::root_view` 以复用列表级 `Step::Refresh` 合并缓存。

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

fn set(roots: &mut Vec<Root>, slot: u32, root: Root) {
    let slot = slot as usize;
    if roots.len() <= slot {
        roots.resize(slot + 1, Root::None);
    }
    roots[slot] = root;
}

/// The pass over the buffer views of `heap` that shaders pick by index
/// ([`State::heap_buffers`]): their host slots are made, and the host copies
/// they show are to be refreshed.
fn heap_buffer_pass(heap: &crate::descriptor::Heap, host: &crate::descriptor::host::HostHeap, frame: u64) -> Vec<crate::host::aside::Refresh> {
    let _p2_hbp = crate::phase2_prof::span(crate::phase2_prof::t::HBP_TOTAL);
    let started = std::time::Instant::now();
    // Per host heap: the host copy and range each slot's buffer view
    // reads, kept from pass to pass. Only the slots written since the
    // last pass are looked at again (83,000 slots a pass otherwise, 0.1 s
    // at best); all of them every 16 passes, because a view of a
    // released resource goes stale without a write, and a slot written
    // before its memory had a host copy is only made then.
    let mut kept = host.buffer_sweep.lock().unwrap_or_else(|e| e.into_inner());
    let seq_before = host.buffer_changes_seq();
    let all = kept.passes == 0 || (kept.passes.is_multiple_of(HEAP_ROUND) && !heap_spread());
    let spread = !all && heap_spread();
    let part = if all {
        u32::MAX
    } else if spread {
        (kept.passes % HEAP_ROUND) as u32
    } else {
        u32::MAX - 1
    };
    let same_frame_unchanged =
        kept.passes > 0 && kept.last_pass_key == (frame, seq_before, part) && kept.pending_dead_slots.is_empty();
    let slots = if same_frame_unchanged {
        Vec::new()
    } else {
        let changed = if kept.passes == 0 || seq_before != kept.last_pass_key.1 {
            let _p2_chg = crate::phase2_prof::span(crate::phase2_prof::t::HBP_CHANGES);
            host.buffer_changes()
        } else {
            Vec::new()
        };
        crate::phase2_prof::inc(if all {
            crate::phase2_prof::c::HBP_PASS_ALL
        } else if spread {
            crate::phase2_prof::c::HBP_PASS_SPREAD
        } else {
            crate::phase2_prof::c::HBP_PASS_CHANGED
        });
        let mut unordered = Vec::new();
        let picked_on = crate::picked::on();
        let slots = {
            let _p2_sl = crate::phase2_prof::span(crate::phase2_prof::t::HBP_SLOTS);
            let mut slots = if all {
                kept.clear_all();
                host.buffer_slots()
            } else {
                // 消费上一轮 `victory-aside` 尾段异步 `evict_dead_copies()` 收集的死槽，免阻塞关键路径。
                let dead_slots = std::mem::take(&mut kept.pending_dead_slots);
                let has_dead = !dead_slots.is_empty();
                let has_changed = !changed.is_empty();
                let mut slots = if spread {
                    let mut slots = host.buffer_slots_of::<{ HEAP_ROUND as u32 }>(part);
                    if has_changed {
                        slots.extend(changed);
                    }
                    slots
                } else {
                    changed
                };
                if has_dead {
                    slots.extend(dead_slots);
                }
                if (spread && has_changed) || has_dead {
                    slots.sort_unstable();
                    slots.dedup();
                }
                slots
            };
            // 单遍融合分片清理 + `tabled_fast` 32 槽位图整块跳过表内槽 + 未变槽过滤（零 `already_valid` 分配）。
            let skipped = kept.prune_and_retain_slots_with(
                spread.then_some(part),
                picked_on,
                &mut slots,
                &mut unordered,
                |w| host.tabled_fast_mask(w, frame),
                |index| host.copied_tabled(index, frame),
                |index, expected_key| {
                    heap.handle(index)
                        .is_some_and(|h| host.quick_record_matches(index, h, expected_key))
                },
            );
            if skipped > 0 {
                crate::phase2_prof::inc_by(crate::phase2_prof::c::HBP_SLOTS_SKIP_TABLED, skipped);
            }
            slots
        };
        crate::phase2_prof::inc_by(crate::phase2_prof::c::HBP_SLOTS_SCANNED, slots.len() as u64);
        kept.passes += 1;
        kept.last_pass_key = (frame, seq_before, part);
        // Whether the device was there before the pass: a view that removes
        // it is named below.
        static GONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        let alive = !GONE.load(Ordering::Relaxed) && crate::descriptor::host::device_removed().is_none();
        /// The title's heap, for the threads that look.
        struct Shared<'a>(&'a crate::descriptor::Heap);
        // SAFETY: a heap is free-threaded (its methods are called by any thread of
        // the title's), and it lives until all of them have looked.
        unsafe impl Sync for Shared<'_> {}
        impl Shared<'_> {
            fn handle(&self, index: u32) -> Option<u64> {
                self.0.handle(index)
            }
        }
        let heap_shared = Shared(heap);
        // 细粒度动态微批（64 槽）派发至 `victory-views`，每块内通过 `mirror_buffer_batch` 单批 `CopyDescriptors` 刷出并直返缓冲解析结果。
        const AT_A_TIME: usize = 64;
        let parts: Vec<&[u32]> = slots.chunks(AT_A_TIME).collect();
        let found_chunks: Vec<std::sync::OnceLock<Vec<_>>> = parts.iter().map(|_| Default::default()).collect();
        if !parts.is_empty() {
            let _p2_sl = crate::phase2_prof::span(crate::phase2_prof::t::HBP_SLOTS);
            crate::land::each_view(false, parts.len(), &|n| {
                let looked = host.mirror_buffer_batch(heap_shared.0, parts[n], frame, picked_on);
                #[cfg(feature = "diagnostics")]
                for &(index, ref shows) in &looked {
                    if let Some(((shadow, _, _), _, _)) = shows
                        && host.shows(index, &shadow.buffer) == Some(false)
                    {
                        HEAP_VIEWS_ELSEWHERE.fetch_add(1, Ordering::Relaxed);
                    }
                }
                // (After each piece while the device lives: a cheap query.)
                if alive
                    && let Some(why) = crate::descriptor::host::device_removed()
                    && !GONE.swap(true, Ordering::Relaxed)
                {
                    let last: Vec<String> = parts[n]
                        .iter()
                        .filter_map(|&i| crate::descriptor::view(heap_shared.handle(i)?).map(|v| format!("{i}: {v:?}")))
                        .map(|s| s.chars().take(200).collect())
                        .collect();
                    tracing::error!(why, "the host device went while buffer views of the heap were made; perhaps one of: {last:#?}");
                    crate::host::log_removal_context();
                }
                let _ = found_chunks[n].set(looked);
            });
        }
        for chunk in found_chunks {
            let Some(looked) = chunk.into_inner() else {
                continue;
            };
            for (index, shows) in looked {
                match shows {
                    Some((range, rkey, written)) => {
                        if written {
                            unordered.push(range.clone());
                        }
                        kept.set(index, Some(range), rkey, written);
                    }
                    None => {
                        kept.set(index, None, 0, false);
                    }
                }
            }
        }
        if picked_on {
            crate::picked::shown(unordered, all);
        }
        slots
    };
    #[cfg(feature = "diagnostics")]
    let looked = std::time::Instant::now();
    // Per host copy, the span its picked views cover (incrementally maintained
    // per copy without rescanning all slots or rebuilding HashMaps every frame).
    let views = {
        let _p2_sp = crate::phase2_prof::span(crate::phase2_prof::t::HBP_SPANS);
        kept.flush_dirty()
    };
    let active_copies = kept.copies.len();
    crate::phase2_prof::inc_by(crate::phase2_prof::c::HBP_SPANS_BUILT, active_copies as u64);
    // Memory that is not write-watched is copied whole by every refresh.
    static EVERY: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let every = *EVERY.get_or_init(|| {
        std::env::var("VICTORY_UNWATCHED_FRAMES").ok().and_then(|v| v.parse().ok()).unwrap_or(1)
    });
    let mut found = Vec::with_capacity(active_copies);
    let mut bytes = 0u64;
    let mut hole_bytes = 0u64;
    let mut next_unwatched = (every > 1).then(std::collections::HashMap::new);
    for entry in kept.copies.values() {
        let shadow = &entry.copy;
        // 已从全局 shadow 表摘除的死亡副本不再产出刷新，交由 `victory-aside` 尾段 `evict_dead_copies` 异步清理。
        if std::sync::Arc::strong_count(shadow) == 1 {
            continue;
        }
        hole_bytes = hole_bytes.saturating_add(entry.hole_bytes);
        let intervals = entry.coalesced.as_slice();
        if intervals.is_empty() {
            continue;
        }
        if let Some(next) = next_unwatched.as_mut()
            && shadow.unwatched()
        {
            let id = shadow.id();
            if let Some((last, prev)) = kept.unwatched.get(&id)
                && frame >= *last
                && frame - *last < every
                && intervals
                    .iter()
                    .all(|&(from, to)| prev.iter().any(|&(a, b)| a <= from && to <= b))
            {
                next.insert(id, (*last, prev.clone()));
                continue;
            }
            next.insert(id, (frame, intervals.to_vec()));
        }
        for &(from, to) in intervals {
            let clamped = to.min(from.saturating_add(shadow.left(from)));
            if from < clamped {
                bytes = bytes.saturating_add(clamped - from);
                found.push((shadow.clone(), from, clamped));
            }
        }
    }
    if let Some(next) = next_unwatched {
        kept.unwatched = next;
    } else if !kept.unwatched.is_empty() {
        kept.unwatched.clear();
    }
    drop(kept);
    #[cfg(feature = "diagnostics")]
    let refreshed = std::time::Instant::now();
    // 将 `evict_dead_copies()` 与 `watch::look_at_holes()` 移出 `Coming` 阻塞边界，
    // 在发布结果唤醒 `HostList::close` 之后再由 `victory-aside` 尾段空闲期异步执行。
    let heap_at = std::ptr::from_ref(heap) as usize;
    let strides_gpu = host.strides_gpu();
    crate::host::aside::defer_after_publish(move || {
        crate::descriptor::with_heap(heap_at, |h| {
            if let Some(host) = h.host().filter(|h| h.strides_gpu() == strides_gpu) {
                let mut sweep = host.buffer_sweep.lock().unwrap_or_else(|e| e.into_inner());
                let dead = sweep.evict_dead_copies();
                if !dead.is_empty() {
                    sweep.pending_dead_slots.extend(dead);
                }
            }
        });
        let _p2_ho = crate::phase2_prof::span(crate::phase2_prof::t::HBP_HOLES);
        crate::watch::look_at_holes();
        crate::phase2_prof::flush_tls();
    });
    crate::phase2_prof::flush_tls();
    #[cfg(feature = "diagnostics")]
    for (sum, time) in HEAP_SPLIT.iter().zip([looked - started, refreshed - looked]) {
        sum.fetch_add(time.as_nanos() as u64, Ordering::Relaxed);
    }
    static LOGGED: AtomicU64 = AtomicU64::new(0);
    // The first pass and every growth of the set by half.
    let seen = LOGGED.load(Ordering::Relaxed);
    if u64::from(views) > seen + seen / 2 {
        LOGGED.store(u64::from(views), Ordering::Relaxed);
        tracing::info!(
            slots = slots.len(),
            views,
            copies = active_copies,
            spans = found.len(),
            mb = bytes >> 20,
            holes_mb = hole_bytes >> 20,
            ms = started.elapsed().as_millis(),
            "buffer views of the heap made ready for shaders that pick them by index"
        );
    }
    found
}

impl State {
    /// 零分配 O(1) 原地复位：以 `reset_gen` 世代戳令 `direct_srv`/`srv_readable` 逻辑失效，
    /// 保留全部堆缓存与容器容量，并通过无通配符字段解构由编译器保证所有录制态字段彻底清零、零跨帧串态。
    pub(crate) fn reset(&mut self, pipeline: This) {
        if self.recycled_clean && !self.tables_gone {
            self.pipeline = pipeline as usize;
            if !pipeline.is_null() {
                self.recycled_clean = false;
            }
            return;
        }
        self.advance_reset_gen();
        self.clear_host_roots(None);
        let Self {
            direct_srv: _,
            srv_readable: _,
            reset_gen: _,
            pipeline: state_pipeline,
            heaps,
            heaps_cached,
            heap_buffers_ready,
            refreshed_seen: _,
            targets_clean_gen,
            direct_ready_ring: _,
            direct_ready_next,
            direct_table_gen,
            root_arg_dirty: _,
            stage_ud_cache: _,
            fresh_addr_cache: _,
            fresh_addr_next,
            cached_list6,
            recycled_clean,
            root_bind_cache: _,
            uav_allow_cache: _,
            graphics,
            compute,
            vertex,
            index,
            targets,
            depth,
            depth_state,
            topology,
            topology_set,
            target_handles,
            depth_handle,
            targets_set,
            incompatible_depth_target,
            host_targets,
            viewports,
            scissors,
            blend,
            stencil,
            depth_bounds,
            window,
            batch,
            fenced,
            #[cfg(feature = "diagnostics")]
            user,
            ambient_tables,
            host_pipeline,
            host_roots: _,
            host_root_val: _,
            host_root_consts: _,
            vb_dirty,
            ib_dirty,
            host_vb_mask,
            host_vb_epoch,
            host_ib_epoch,
            host_ib_valid,
            host_heaps,
            host_heaps_set,
            fresh_tables,
            cbv_refresh_epoch,
            cbv_pages,
            dynamic,
            dynamic_kept,
            dynamic_kept_seen: _,
            dynamic_slab,
            root_srv_slots,
            root_uav_slots,
            tables_gone,
            scratch_base,
        } = self;
        *state_pipeline = pipeline as usize;
        *heaps = [0; 2];
        *heaps_cached = [None; 2];
        *heap_buffers_ready = (0, 0, 0);
        *targets_clean_gen = (0, 0, 0);
        *direct_ready_next = 0;
        *direct_table_gen = direct_table_gen.wrapping_add(1);
        *fresh_addr_next = 0;
        *cached_list6 = (0, None);
        crate::indirect::batch::clear_list7_cache();
        *recycled_clean = pipeline.is_null();
        graphics.clear();
        compute.clear();
        *vertex = [VertexView::default(); 32];
        *index = IndexView::default();
        targets.clear();
        *depth = 0;
        *depth_state = 0;
        *topology = 0;
        *topology_set = false;
        target_handles.clear();
        *depth_handle = 0;
        *targets_set = false;
        *incompatible_depth_target = false;
        *host_targets = None;
        viewports.clear();
        scissors.clear();
        *blend = None;
        *stencil = None;
        *depth_bounds = None;
        *window = None;
        *batch = None;
        *fenced = false;
        #[cfg(feature = "diagnostics")]
        user.clear();
        ambient_tables.clear();
        *host_pipeline = 0;
        *vb_dirty = false;
        *ib_dirty = false;
        *host_vb_mask = 0;
        *host_vb_epoch = 0;
        *host_ib_epoch = 0;
        *host_ib_valid = false;
        *host_heaps = [0; 2];
        *host_heaps_set = false;
        fresh_tables.clear();
        *cbv_refresh_epoch = (0, 0);
        cbv_pages.clear();
        *dynamic_slab = None;
        if !dynamic.is_empty() {
            crate::descriptor::release_dynamic_batch(dynamic);
            dynamic.clear();
        }
        if !dynamic_kept.is_empty() {
            for res in dynamic_kept.drain(..) {
                crate::host::retire_resource(res);
            }
            crate::host::flush_retired_tls();
        }
        root_srv_slots.clear();
        root_uav_slots.clear();
        *tables_gone = false;
        *scratch_base = (0, 0);
    }

    /// The title's topology; console-only ones become host lists (see
    /// [`crate::primitive`]).
    pub(crate) fn set_topology(&mut self, list: &HostList, topology: u32) {
        self.recycled_clean = false;
        self.topology = topology;
        self.topology_set = true;
        let host = match topology {
            RECTANGLES => 4,
            TRIANGLE_FAN | LINE_LOOP | QUADS | QUAD_STRIP => {
                once!(topology, "console topology drawn as a triangle list");
                4
            }
            t => t,
        };
        // SAFETY: an open list.
        unsafe {
            list.list
                .IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(host as i32))
        };
    }

    pub(crate) fn set_pipeline(&mut self, pipeline: This) {
        let p = pipeline as usize;
        if p != 0 || self.pipeline != 0 {
            self.recycled_clean = false;
        }
        self.pipeline = p;
    }

    #[inline]
    fn clear_host_roots(&mut self, which: Option<usize>) {
        match which {
            Some(c) => {
                self.host_roots[c] = 0;
                self.host_root_val[c] = [(0, 0); 16];
                for entry in &mut self.host_root_consts[c] {
                    entry.0 = 0;
                }
                self.root_arg_dirty[c] = u64::MAX;
                for ud in &mut self.stage_ud_cache[c] {
                    ud.valid = false;
                    ud.dirty = u64::MAX;
                }
                for entry in &mut self.root_bind_cache[c] {
                    entry.kind = 0;
                }
            }
            None => {
                self.host_roots = [0; 2];
                self.host_root_val = [[(0, 0); 16]; 2];
                for side in &mut self.host_root_consts {
                    for entry in side {
                        entry.0 = 0;
                    }
                }
                self.root_arg_dirty = [u64::MAX; 2];
                for side in &mut self.stage_ud_cache {
                    for ud in side {
                        ud.valid = false;
                        ud.dirty = u64::MAX;
                    }
                }
                for side in &mut self.root_bind_cache {
                    for entry in side {
                        entry.kind = 0;
                    }
                }
            }
        }
    }

    #[inline]
    fn root_val_hit(&mut self, compute: bool, param: u32, kind: u8, val: u64) -> bool {
        let p = param as usize;
        if p < 16 {
            let slot = &mut self.host_root_val[usize::from(compute)][p];
            if *slot == (kind, val) {
                return true;
            }
            *slot = (kind, val);
            if p < 4 {
                self.host_root_consts[usize::from(compute)][p].0 = 0;
            }
        }
        false
    }

    #[inline]
    fn root_consts_hit(&mut self, compute: bool, param: u32, values: &[u32]) -> bool {
        let p = param as usize;
        let len = values.len();
        if p < 4 && len <= 32 {
            let c = usize::from(compute);
            let slot = &mut self.host_root_consts[c][p];
            if usize::from(slot.0) == len && slot.1[..len] == *values {
                return true;
            }
            slot.0 = len as u8;
            slot.1[..len].copy_from_slice(values);
            self.host_root_val[c][p] = (0, 0);
        } else if p < 16 {
            self.host_root_val[usize::from(compute)][p] = (0, 0);
        }
        false
    }

    /// Coalesces direct-shadow CBV refreshes at 4 KiB page granularity per
    /// `(shadow, list.epoch(), GPU_WRITE_GEN)` so thousands of CBVs in the same
    /// constant ring push only one `Step::Refresh` per touched page run.
    fn refresh_cbv_pages(
        &mut self,
        list: &HostList,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: u64,
        size: u32,
    ) {
        let (s_start, s_len) = shadow.span();
        let s_end = s_start + s_len;
        let req_end = address.saturating_add(u64::from(size).min(64 << 10)).min(s_end);
        if req_end <= address {
            return;
        }
        let key_epoch = (list.buf_epoch(), GPU_WRITE_GEN.get());
        if self.cbv_refresh_epoch != key_epoch {
            self.cbv_refresh_epoch = key_epoch;
            self.cbv_pages.clear();
        }
        let shadow_key = std::sync::Arc::as_ptr(shadow) as usize;
        let p0 = address >> 12;
        let p1 = (req_end - 1) >> 12;
        let mut run_start: Option<u64> = None;
        for p in p0..=p1 {
            if self.cbv_pages.insert((shadow_key, p)) {
                if run_start.is_none() {
                    run_start = Some(p);
                }
            } else if let Some(rs) = run_start.take() {
                let lo = (rs << 12).max(s_start);
                let hi = (p << 12).min(s_end);
                if hi > lo {
                    self.refresh_shadow(list, shadow, lo, hi - lo);
                }
            }
        }
        if let Some(rs) = run_start {
            let lo = (rs << 12).max(s_start);
            let hi = ((p1 + 1) << 12).min(s_end);
            if hi > lo {
                self.refresh_shadow(list, shadow, lo, hi - lo);
            }
        }
    }

    /// A host compute library bound its own pipeline, root signature and heaps.
    pub(crate) fn external_compute(&mut self) {
        self.recycled_clean = false;
        self.host_pipeline = 0;
        self.clear_host_roots(None);
        self.host_heaps = [usize::MAX; 2];
        self.host_heaps_set = false;
        self.targets_clean_gen = (0, 0, 0);
        self.direct_table_gen = self.direct_table_gen.wrapping_add(1);
    }

    #[inline]
    fn mark_root_arg_dirty(&mut self, compute: bool, slot: u32) {
        if slot < 64 {
            let c = usize::from(compute);
            let bit = 1u64 << slot;
            self.root_arg_dirty[c] |= bit;
            for ud in &mut self.stage_ud_cache[c] {
                ud.dirty |= bit;
            }
        }
    }

    pub(crate) fn set_heaps(&mut self, heaps: &[This]) {
        self.recycled_clean = false;
        self.heaps = [0; 2];
        self.heaps_cached = [None; 2];
        self.heap_buffers_ready = (0, 0, 0);
        self.direct_table_gen = self.direct_table_gen.wrapping_add(1);
        self.root_arg_dirty = [u64::MAX; 2];
        for side in &mut self.stage_ud_cache {
            for ud in side {
                ud.valid = false;
                ud.dirty = u64::MAX;
            }
        }
        for &h in heaps {
            if !h.is_null() {
                let heap = crate::descriptor::heap(h);
                let idx = usize::from(heap.samplers());
                self.heaps[idx] = h as usize;
                self.heaps_cached[idx] = Some(heap);
            }
        }
    }

    fn roots(&mut self, compute: bool) -> &mut Vec<Root> {
        if compute {
            &mut self.compute
        } else {
            &mut self.graphics
        }
    }

    pub(crate) fn set_table(&mut self, compute: bool, slot: u32, handle: u64) {
        if matches!(
            self.roots_ref(compute).get(slot as usize),
            Some(&Root::Table(prev)) if prev == handle
        ) {
            return;
        }
        self.recycled_clean = false;
        set(self.roots(compute), slot, Root::Table(handle));
        self.mark_root_arg_dirty(compute, slot);
    }

    pub(crate) fn set_view(&mut self, compute: bool, slot: u32, address: u64) {
        if matches!(
            self.roots_ref(compute).get(slot as usize),
            Some(&Root::View(prev)) if prev == address
        ) {
            return;
        }
        self.recycled_clean = false;
        set(self.roots(compute), slot, Root::View(address));
        self.mark_root_arg_dirty(compute, slot);
    }

    pub(crate) fn set_constants(&mut self, compute: bool, slot: u32, values: &[u32], offset: u32) {
        let s = slot as usize;
        let off = offset as usize;
        let end = off + values.len();
        if let Some(Root::Constants(c)) = self.roots_ref(compute).get(s)
            && c.len() >= end
            && c[off..end] == *values
        {
            return;
        }
        self.recycled_clean = false;
        let roots = self.roots(compute);
        if !matches!(roots.get(s), Some(Root::Constants(_))) {
            set(roots, slot, Root::Constants(Vec::new()));
        }
        if let Root::Constants(c) = &mut roots[s] {
            if c.len() < end {
                c.resize(end, 0);
            }
            c[off..end].copy_from_slice(values);
        }
        self.mark_root_arg_dirty(compute, slot);
    }

    pub(crate) fn set_vertex_buffers(&mut self, start: u32, views: &[VertexView]) {
        self.recycled_clean = false;
        for (i, v) in views.iter().enumerate() {
            if let Some(slot) = self.vertex.get_mut(start as usize + i) {
                *slot = *v;
            }
        }
        self.vb_dirty = true;
    }

    pub(crate) fn clear_vertex_buffers(&mut self, start: u32, count: u32) {
        self.recycled_clean = false;
        for slot in self.vertex.iter_mut().skip(start as usize).take(count as usize) {
            *slot = VertexView::default();
        }
        self.vb_dirty = true;
    }

    pub(crate) fn set_index_buffer(&mut self, view: Option<&IndexView>) {
        self.recycled_clean = false;
        self.index = view.copied().unwrap_or_default();
        self.ib_dirty = true;
    }

    /// Render targets and depth, set on the host list at once, unless it has
    /// the same ones already: the title sets the same targets again and
    /// again, each time a host view per target and a call of the driver
    /// (25,662 times in a frame of another fork). `VICTORY_BIND_CACHE=0`
    /// sets them every time.
    pub(crate) fn set_targets(&mut self, list: &HostList, handles: &[u64], depth: u64) {
        self.recycled_clean = false;
        let Some(host) = crate::host::host() else {
            return;
        };
        self.target_handles.clear();
        self.target_handles.extend_from_slice(handles);
        self.depth_handle = depth;
        self.targets_set = true;
        let prev_depth = self.depth;
        let prev_depth_state = self.depth_state;
        self.targets.clear();
        let mut views: Few<(Option<&ID3D12Resource>, Option<D3D12_RENDER_TARGET_VIEW_DESC>), 8> =
            Few::default();
        let mut keys: Few<TargetKey, 8> = Few::default();
        for &h in handles {
            let Some(record) = crate::descriptor::rtv_record(h) else {
                once!(
                    handle = format_args!("{h:#x}"),
                    "render target without a recorded view"
                );
                continue;
            };
            let Some(texture) = crate::resource::host_resource(record.resource) else {
                // A typed null view (or a target without a host copy) still
                // takes its slot: left out, the next live target would move
                // into it and the pixel shader's outputs reach the wrong
                // targets.
                // shortcut: a view without a description or a format has no
                // null view to stand for it and is left out, as before.
                let null = record
                    .desc()
                    .filter(|d| d.Format.0 != 0 && d.ViewDimension.0 != 0);
                if let Some(desc) = null {
                    views.push((None, Some(desc)));
                    keys.push((0, record.key()));
                }
                continue;
            };
            self.targets.push(record.resource as usize);
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(record.resource);
            views.push((Some(texture), record.desc()));
            keys.push((texture.as_raw() as usize, record.key()));
        }
        self.depth = 0;
        self.depth_state = DEPTH_WRITE;
        let dsv = crate::descriptor::dsv_record(depth).and_then(|record| {
            let texture = crate::resource::host_resource(record.resource)?;
            self.depth = record.resource as usize;
            self.depth_state = depth_state(texture, record.depth_desc().as_ref());
            if crate::resource::depth_and_unordered(record.resource) {
                crate::resource::DEPTH_UNORDERED[1].fetch_add(1, Ordering::Relaxed);
            }
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(record.resource);
            Some((texture, record))
        });
        self.incompatible_depth_target = dsv.as_ref().is_some_and(|(depth, record)| {
            let Some(depth_size) = depth_target_size(depth, record.depth_desc().as_ref()) else {
                return false;
            };
            views.iter().any(|(color, desc)| {
                color
                    .and_then(|color| color_target_size(color, desc.as_ref()))
                    .is_some_and(|size| size.0 > depth_size.0 || size.1 > depth_size.1)
            })
        });
        let dsv = if self.incompatible_depth_target {
            once!("ignoring a depth target smaller than the color target; depth-dependent draws are skipped");
            self.depth = 0;
            None
        } else {
            dsv
        };
        let dsv_key = dsv.as_ref().map(|(texture, record)| (texture.as_raw() as usize, record.key()));
        static CACHE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *CACHE.get_or_init(|| std::env::var("VICTORY_BIND_CACHE").map_or(true, |v| v != "0"))
            && self
                .host_targets
                .as_ref()
                .is_some_and(|(prev_keys, prev_dsv)| prev_keys.as_slice() == &*keys && *prev_dsv == dsv_key)
        {
            if prev_depth != self.depth || prev_depth_state != self.depth_state {
                self.targets_clean_gen = (0, 0, 0);
            }
            return;
        }
        self.targets_clean_gen = (0, 0, 0);
        self.host_targets = Some((keys.to_vec(), dsv_key));
        const MAX_TARGETS: usize = D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT as usize;
        let mut rtv_views = [const { None }; MAX_TARGETS];
        let mut rtvs = [D3D12_CPU_DESCRIPTOR_HANDLE::default(); MAX_TARGETS];
        let mut count = 0;
        for &(texture, ref desc) in views.iter().take(MAX_TARGETS) {
            let Some(view) = host.rtv(texture, desc.as_ref()) else {
                continue;
            };
            rtvs[count] = view.handle;
            rtv_views[count] = Some(view);
            count += 1;
        }
        let dsv = dsv.and_then(|(texture, record)| host.dsv(texture, record.depth_desc().as_ref()));
        // SAFETY: an open list; the views were just made and stay held across the call.
        unsafe {
            list.list.OMSetRenderTargets(
                count as u32,
                (count != 0).then_some(rtvs.as_ptr()),
                false,
                dsv.as_ref().map(|view| &raw const view.handle),
            )
        };
        drop(rtv_views);
        drop(dsv);
    }

    /// Viewports, scissors, the blend factor and the stencil reference: set
    /// on the host list at once, and kept for [`State::replay`].
    pub(crate) fn set_viewports(&mut self, list: &HostList, viewports: &[D3D12_VIEWPORT]) {
        self.recycled_clean = false;
        #[cfg(feature = "diagnostics")]
        if let Some(v) = viewports.first() {
            crate::host::spans::viewport(v.Width as u32, v.Height as u32);
        }
        self.viewports.clear();
        self.viewports.extend_from_slice(viewports);
        crate::draw::viewports(list, viewports);
    }

    pub(crate) fn set_scissors(&mut self, list: &HostList, rects: &[RECT]) {
        self.recycled_clean = false;
        self.scissors.clear();
        self.scissors.extend_from_slice(rects);
        if scissor_test() {
            // The experiment: every rectangle the title sets is widened to
            // the largest target there is, so nothing is cut by one. What
            // the listing shows (`op_text`) stays the title's own.
            let full = RECT {
                left: 0,
                top: 0,
                right: 16384,
                bottom: 16384,
            };
            crate::draw::scissors(list, &vec![full; rects.len()]);
            return;
        }
        crate::draw::scissors(list, rects);
    }

    pub(crate) fn set_blend_factor(&mut self, list: &HostList, factor: Option<&[f32; 4]>) {
        self.recycled_clean = false;
        self.blend = factor.copied();
        crate::draw::blend_factor(list, factor);
    }

    pub(crate) fn set_stencil_ref(&mut self, list: &HostList, reference: u32) {
        self.recycled_clean = false;
        self.stencil = Some(reference);
        crate::draw::stencil_ref(list, reference);
    }

    pub(crate) fn set_depth_bounds(&mut self, list: &HostList, min: f32, max: f32) {
        self.recycled_clean = false;
        self.depth_bounds = Some([min, max]);
        crate::draw::depth_bounds(list, min, max);
    }

    /// `list` is a new host list that continues the title's list (it was
    /// cut at a wait for a memory value, `crate::list::cut`): a new host
    /// list has nothing set, so what the title set so far is set again.
    /// The pipeline, the root signatures and the heaps are set by the next
    /// draw or dispatch (`bind`, which is told here that the host list has
    /// none); root arguments, vertex and index buffers are set by every
    /// draw anyway. The dynamic descriptor slots and the tables made in
    /// them stay: the parts before the cut have not run yet, and they are
    /// given back when the title's list is reset.
    /// shortcut: the render target views are made again from the handles'
    /// descriptors as they are now, not as they were when the title set
    /// the targets (a descriptor rewritten in between names another view).
    pub(crate) fn replay(&mut self, list: &HostList) {
        self.recycled_clean = false;
        self.cached_list6 = (0, None);
        crate::indirect::batch::clear_list7_cache();
        self.host_pipeline = 0;
        self.clear_host_roots(None);
        self.targets_clean_gen = (0, 0, 0);
        self.direct_table_gen = self.direct_table_gen.wrapping_add(1);
        self.vb_dirty = true;
        self.ib_dirty = true;
        self.host_vb_mask = 0;
        self.host_ib_valid = false;
        self.host_heaps = [0; 2];
        self.host_heaps_set = false;
        if self.topology_set {
            self.set_topology(list, self.topology);
        }
        self.host_targets = None;
        if self.targets_set {
            let handles = std::mem::take(&mut self.target_handles);
            self.set_targets(list, &handles, self.depth_handle);
        }
        if !self.viewports.is_empty() {
            crate::draw::viewports(list, &self.viewports);
        }
        if !self.scissors.is_empty() {
            let rects = std::mem::take(&mut self.scissors);
            self.set_scissors(list, &rects);
        }
        if let Some(factor) = self.blend {
            crate::draw::blend_factor(list, Some(&factor));
        }
        if let Some(reference) = self.stencil {
            crate::draw::stencil_ref(list, reference);
        }
        if let Some([min, max]) = self.depth_bounds {
            crate::draw::depth_bounds(list, min, max);
        }
    }

    /// Restores only the command-list state that a mid-list `pass_plane`
    /// (`record_plane_pass`) clobbers: descriptor heaps, root signatures,
    /// pipeline, topology, render targets, viewports and scissors. Vertex/index
    /// buffers, blend factor, stencil ref and depth bounds are untouched.
    fn restore_after_plane_pass(&mut self, list: &HostList) {
        self.host_pipeline = 0;
        self.clear_host_roots(None);
        self.targets_clean_gen = (0, 0, 0);
        self.direct_table_gen = self.direct_table_gen.wrapping_add(1);
        self.host_heaps = [0; 2];
        self.host_heaps_set = false;
        if self.topology_set {
            self.set_topology(list, self.topology);
        }
        self.host_targets = None;
        if self.targets_set {
            let handles = std::mem::take(&mut self.target_handles);
            self.set_targets(list, &handles, self.depth_handle);
        }
        if !self.viewports.is_empty() {
            crate::draw::viewports(list, &self.viewports);
        }
        if !self.scissors.is_empty() {
            let rects = std::mem::take(&mut self.scissors);
            self.set_scissors(list, &rects);
        }
    }

    /// The user-data value of a root argument, as translated shaders read
    /// it: a table's byte offset in its heap, a constant's value.
    fn user_value(&self, compute: bool, slot: u8, root: RootType, dword: u32) -> u32 {
        match (self.roots_ref(compute).get(usize::from(slot)), root) {
            (Some(Root::Table(handle)), RootType::Table) => match self.heap_of(*handle) {
                Some(heap) => (handle - heap.start) as u32,
                None => {
                    once!(
                        handle = format_args!("{handle:#x}"),
                        "descriptor table outside the bound heaps"
                    );
                    0
                }
            },
            (Some(Root::Constants(c)), RootType::Constants) => {
                c.get(dword as usize).copied().unwrap_or(0)
            }
            // The host's own ([`Self::host_word`]): no root argument.
            (_, RootType::Other(_)) => 0,
            _ => {
                once!(
                    slot,
                    ?root,
                    "a shader reads a root argument the title did not set"
                );
                0
            }
        }
    }

    /// A user-data dword the host computes for a translated shader
    /// (`victory_shader::emit::USER_MEMORY_BASE`, `USER_VIEW_ADDRESS`).
    fn host_word(
        &self,
        compute: bool,
        kind: u32,
        slot: u8,
        dword: u32,
        memory: Option<&crate::memory::Ready>,
    ) -> u32 {
        use victory_shader::emit::{USER_MEMORY_BASE, USER_ROOT_ADDRESS, USER_VIEW_ADDRESS, USER_VIEW_BIAS};
        if kind == USER_MEMORY_BASE {
            return memory.map_or(0, |m| m.base);
        }
        // All of every group, unless the dispatch says otherwise.
        if kind == victory_shader::emit::USER_DISPATCH_THREADS_X {
            return 0;
        }
        if kind == USER_ROOT_ADDRESS || kind == USER_ROOT_ADDRESS + 1 {
            return match self.roots_ref(compute).get(usize::from(slot)) {
                Some(&Root::View(address)) if kind == USER_ROOT_ADDRESS => address as u32,
                Some(&Root::View(address)) => (address >> 32) as u32,
                _ => 0,
            };
        }
        if kind == USER_VIEW_BIAS {
            // The view begins on 16 bytes of the copy the address finds
            // (`root_uav`, `root_srv_table`).
            // shortcut: found again here, not taken from the list's slot.
            return match self.roots_ref(compute).get(usize::from(slot)) {
                Some(&Root::View(address)) => {
                    crate::shadow::find(address, 1).map_or(0, |s| (s.offset(address) & 15) as u32)
                }
                _ => 0,
            };
        }
        if kind != USER_VIEW_ADDRESS && kind != USER_VIEW_ADDRESS + 1 {
            once!(kind, "a shader reads a host value this build does not know");
            return 0;
        }
        let address = self.view_address(compute, slot, dword);
        if address == 0 {
            // The first few say what lies there instead.
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Ordering::Relaxed) < 8 {
                let view = match self.roots_ref(compute).get(usize::from(slot)) {
                    Some(&Root::Table(table)) => crate::descriptor::view(table + u64::from(dword) * 4),
                    _ => None,
                };
                tracing::warn!(slot, dword, ?view, "a shader takes the address of a buffer view that is not there: it reads 0");
            }
        }
        if kind == USER_VIEW_ADDRESS {
            address as u32
        } else {
            (address >> 32) as u32
        }
    }

    /// The title address the view at dword `dword` of the table in root
    /// slot `slot` starts at, 0 without one.
    fn view_address(&self, compute: bool, slot: u8, dword: u32) -> u64 {
        match self.roots_ref(compute).get(usize::from(slot)) {
            Some(&Root::Table(table)) => crate::descriptor::view(table + u64::from(dword) * 4)
                .and_then(|view| crate::descriptor::host::view_address(&view))
                .unwrap_or(0),
            _ => 0,
        }
    }

    /// For a shader that reads title memory by address
    /// ([`crate::memory`]): its directory, fault notes and view slots,
    /// with the pages made ready of the root views the list has set and of
    /// the views whose addresses it takes (`t`: the ray-tracing structures
    /// it walks).
    fn memory_ready(
        &self,
        list: &HostList,
        t: &crate::pipeline::Translated,
        compute: bool,
        use_: crate::memory::Use,
    ) -> Option<crate::memory::Ready> {
        let heap = match self.heaps[0] {
            0 => None,
            h => crate::descriptor::heap(h as This).host(),
        }?;
        let (mut addresses, mut constants) = (Vec::new(), Vec::new());
        // (What it may write: its root views of unordered access.)
        let written: Vec<u64> = t
            .used
            .iter()
            .filter(|u| u.kind == ResourceType::Uav && u.root == RootType::Descriptor)
            .filter_map(|u| match self.roots_ref(compute).get(usize::from(u.slot)) {
                Some(&Root::View(address)) => Some(address),
                _ => None,
            })
            .collect();
        for root in self.roots_ref(compute) {
            match root {
                // (Of a program that only walks structures, the structures'
                // views below: its root views are constants and tables.)
                Root::View(address) if use_ != crate::memory::Use::Reads => addresses.push(*address),
                Root::Constants(values) => constants.extend_from_slice(values),
                _ => {}
            }
        }
        for u in &t.host.user_data {
            if u.root == RootType::Other(victory_shader::emit::USER_VIEW_ADDRESS) {
                addresses.push(self.view_address(compute, u.slot, u.dword));
            }
        }
        crate::memory::ready(list, heap, &addresses, &written, &constants, use_, t.threads)
    }

    #[inline]
    fn view_heap(&self) -> Option<&'static crate::descriptor::Heap> {
        self.heaps_cached[0]
            .or_else(|| (self.heaps[0] != 0).then(|| crate::descriptor::heap(self.heaps[0] as This)))
    }

    /// The bound heap holding `handle`（优先比对高频 `heaps_cached[0]` 视图堆，再检查采样堆与回退查询）。
    #[inline]
    fn heap_of(&self, handle: u64) -> Option<&'static crate::descriptor::Heap> {
        if let Some(h) = self.heaps_cached[0]
            && h.index(handle).is_some()
        {
            return Some(h);
        }
        if let Some(h) = self.heaps_cached[1]
            && h.index(handle).is_some()
        {
            return Some(h);
        }
        for i in 0..2 {
            if self.heaps_cached[i].is_none() && self.heaps[i] != 0 {
                let h = crate::descriptor::heap(self.heaps[i] as This);
                if h.index(handle).is_some() {
                    return Some(h);
                }
            }
        }
        None
    }

    /// The host address of a root view: its buffer's host copy, or for a
    /// constant buffer not 256-byte aligned there (the console needs 16) a
    /// copy in upload memory.
    fn root_view(&mut self, list: &HostList, address: u64, srv: bool) -> Option<u64> {
        static LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let limit = *LIMIT.get_or_init(|| {
            std::env::var("VICTORY_ROOT_VIEW_MB")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .map_or(u64::MAX, |mb| mb << 20)
        });
        let shadow = crate::shadow::find(address, 1)?;
        let len = shadow
            .left(address)
            .min(if srv { limit } else { 1 << 16 });
        let gpu = shadow.gpu(address);
        if srv || gpu % 256 == 0 {
            self.refresh_shadow(list, &shadow, address, len);
            #[cfg(feature = "diagnostics")]
            crate::book::root(gpu, len);
            return Some(gpu);
        }
        list.fill_scratch(address as *const u8, len)
    }

    /// Brings the host list up to date for a draw; `None` if the draw cannot
    /// run on the host.
    fn prepare(&mut self, list: &HostList, indexed: bool) -> Option<&'static HostPipeline> {
        self.prepare_for(list, indexed, false)
    }

    /// As [`State::prepare`], for draws (`mesh` false) or mesh dispatches.
    fn prepare_for(&mut self, list: &HostList, indexed: bool, mesh: bool) -> Option<&'static HostPipeline> {
        if crate::pipeline::is_skipped(self.pipeline as This) {
            return None;
        }
        let p = crate::pipeline::host_pipeline(self.pipeline as This)?;
        if p.compute || p.mesh != mesh {
            once!(mesh, "a draw or mesh dispatch with another kind of pipeline");
            return None;
        }
        if p.rects && self.topology != RECTANGLES {
            // Its geometry stage would turn each triangle into a rectangle.
            once!("a rectangle pipeline drawn with another topology");
        }
        let rec_id = list.recording_id();
        if self.depth != 0
            && (self.targets_clean_gen.2 == 0
                || self.targets_clean_gen.0 != rec_id
                || self.targets_clean_gen.1 != list.write_epoch())
        {
            // Flush any pending depth-plane twin copy before `bind` sets host
            // heaps/root/PSO so a mid-list `pass_plane` never clobbers them.
            list.twin_use(self.depth as This, false, false);
        }
        if !self.bind(list, p, false) {
            return None;
        }
        let l = &list.list;
        let epoch = list.epoch();
        // Vertex buffers the input layout reads (mesh/fullscreen draws have `p.slots == 0`).
        if p.slots != 0 {
            let need_vb = self.vb_dirty
                || self.host_vb_epoch != epoch
                || (p.slots & self.host_vb_mask) != p.slots;
            if need_vb {
                let mut views = [D3D12_VERTEX_BUFFER_VIEW::default(); 32];
                let mut count = 0;
                let mut mask = p.slots;
                while mask != 0 {
                    let slot = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    count = slot + 1;
                    let v = self.vertex[slot];
                    if v.address == 0 || v.size == 0 {
                        continue;
                    }
                    let Some(shadow) = crate::shadow::find_any(v.address, u64::from(v.size)) else {
                        continue;
                    };
                    self.refresh_shadow(list, &shadow, v.address, u64::from(v.size));
                    views[slot] = D3D12_VERTEX_BUFFER_VIEW {
                        BufferLocation: shadow.gpu(v.address),
                        SizeInBytes: v.size.min(u32::try_from(shadow.left(v.address)).unwrap_or(u32::MAX)),
                        StrideInBytes: v.stride,
                    };
                }
                // SAFETY: an open list; the views name live host buffers.
                unsafe {
                    if count > 0 {
                        l.IASetVertexBuffers(0, Some(&views[..count]));
                    }
                }
                self.vb_dirty = false;
                self.host_vb_epoch = epoch;
                self.host_vb_mask = p.slots;
            }
        }
        if indexed {
            let need_ib = self.ib_dirty || self.host_ib_epoch != epoch || !self.host_ib_valid;
            if need_ib {
                let v = self.index;
                let Some(shadow) = crate::shadow::find_any(v.address, u64::from(v.size)) else {
                    self.host_ib_valid = false;
                    return None;
                };
                self.refresh_shadow(list, &shadow, v.address, u64::from(v.size));
                let view = D3D12_INDEX_BUFFER_VIEW {
                    BufferLocation: shadow.gpu(v.address),
                    SizeInBytes: v.size.min(u32::try_from(shadow.left(v.address)).unwrap_or(u32::MAX)),
                    Format: DXGI_FORMAT(v.format as i32),
                };
                // SAFETY: an open list; the view names a live host buffer.
                unsafe { l.IASetIndexBuffer(Some(&view)) };
                self.ib_dirty = false;
                self.host_ib_epoch = epoch;
                self.host_ib_valid = true;
            }
        }
        // 脏纪元跳检：若渲染目标与深度未切换、`write_epoch` 未变且深度只读态 `tested_depth` 未翻转，
        // 直接跳过逐 RT/DSV 的 `ensure_state`（省去重复 `r.host.made` 与 `HostList::states` 双锁）。
        let depth_mode: u8 = if self.depth == 0 {
            1
        } else if self.depth_state == DEPTH_READ {
            let (tested, read) = TESTED_DEPTH.get();
            if read && tested == self.depth { 3 } else { 2 }
        } else {
            4
        };
        let cur_wep = list.write_epoch();
        if self.targets_clean_gen != (rec_id, cur_wep, depth_mode) {
            const RENDER_TARGET: u32 = 0x4;
            for &t in &self.targets {
                crate::list::ensure_state(list, t as This, RENDER_TARGET);
            }
            if self.depth != 0 {
                // A depth texture shaders also write: what they wrote, first.
                list.twin_use(self.depth as This, false, true);
                let state = match depth_mode {
                    3 => DEPTH_READ | SHADER_RESOURCE,
                    2 => DEPTH_READ,
                    _ => DEPTH_WRITE,
                };
                crate::list::ensure_state(list, self.depth as This, state);
            }
            self.targets_clean_gen = (rec_id, list.write_epoch(), depth_mode);
        }
        Some(p)
    }

    /// A descriptor a shader reads through a table: its host slot made if
    /// it changed, constant data copied, textures made readable.
    /// What draws and dispatches share: heaps, our root signature, the
    /// pipeline, and per stage the user data, root views and the
    /// descriptors its tables hold.
    /// False if the draw or dispatch must not run: a root SRV it reads
    /// could not be given a view.
    pub(crate) fn bind(&mut self, list: &HostList, p: &HostPipeline, compute: bool) -> bool {
        self.recycled_clean = false;
        let _p2_bind = crate::phase2_prof::span(crate::phase2_prof::t::DRAW_BIND_TOTAL);
        clear_writes();
        if !compute && self.incompatible_depth_target && p.requires_depth_target {
            return false;
        }
        let l = &list.list;
        // Textures picked by index, before anything asks for them.
        {
            let _p2_et = crate::phase2_prof::span(crate::phase2_prof::t::DRAW_EARLY_TEX);
            self.early_textures(list, p, compute);
        }
        if crate::host::walls_trace() {
            self.walls_census(p, compute);
        }
        // A list without a view heap: one of the title's for the views the
        // host itself puts into heap slots.
        if self.heaps[0] == 0
            && p.stages.iter().any(|s| !s.root_uavs.is_empty() || !s.root_srvs.is_empty())
            && let Some(heap) = crate::descriptor::lent_heap()
        {
            once!("a dispatch without a view heap that needs one gets the title's");
            self.heaps[0] = heap;
            self.heaps_cached[0] = Some(crate::descriptor::heap(heap as This));
            self.heap_buffers_ready = (0, 0, 0);
            self.direct_table_gen = self.direct_table_gen.wrapping_add(1);
            self.root_arg_dirty = [u64::MAX; 2];
            for side in &mut self.stage_ud_cache {
                for ud in side {
                    ud.valid = false;
                    ud.dirty = u64::MAX;
                }
            }
        }
        // The depth target a draw only tests, for the views of it that the
        // draw's shaders read (`readable`). Set before `tables` so depth-read
        // transitions and mid-list `pass_plane` flushes complete BEFORE we bind
        // host descriptor heaps, root signatures, pipeline state and root args.
        let tested = if !compute && self.depth_state == DEPTH_READ {
            self.depth
        } else {
            0
        };
        TESTED_DEPTH.set((tested, false));
        let mut merged_made: Option<Few<(u8, u32), 16>> = None;
        let mut stage_tables_inline: [Option<Few<(u8, u32), 16>>; 6] = [const { None }; 6];
        let mut stage_tables_overflow: Vec<Few<(u8, u32), 16>> = Vec::new();
        if let Some(merged) = p.merged_tables.as_ref() {
            for stage in &p.stages {
                let t = stage.translated();
                if t.stores && crate::picked::on() && crate::picked::picks(&stage.shader, &t.picks) {
                    crate::picked::runs_in(list);
                }
            }
            STORES.set(p.stages[0].translated().stores);
            let made = self.tables(list, merged, compute);
            STORES.set(true);
            if made.iter().any(|m| m.1 == u32::MAX) {
                once!("a draw whose descriptor table found no free slots is dropped");
                return false;
            }
            if p.stages
                .iter()
                .any(|s| s.shader.ambient.is_some() || s.shader.probe.is_some())
            {
                self.ambient_tables.clear();
                self.ambient_tables.extend(made.iter().copied());
            }
            merged_made = Some(made);
        } else {
            for (idx, stage) in p.stages.iter().enumerate() {
                let t = stage.translated();
                STORES.set(t.stores);
                if t.stores && crate::picked::on() && crate::picked::picks(&stage.shader, &t.picks) {
                    crate::picked::runs_in(list);
                }
                let made = self.tables(list, &t.tables, compute);
                STORES.set(true);
                if made.iter().any(|m| m.1 == u32::MAX) {
                    once!("a draw whose descriptor table found no free slots is dropped");
                    return false;
                }
                if stage.shader.ambient.is_some() || stage.shader.probe.is_some() {
                    self.ambient_tables.clear();
                    self.ambient_tables.extend(made.iter().copied());
                }
                if let Some(slot) = stage_tables_inline.get_mut(idx) {
                    *slot = Some(made);
                } else {
                    stage_tables_overflow.push(made);
                }
            }
        }
        if list.take_plane_clobbered() {
            self.restore_after_plane_pass(list);
        }
        // Heaps first: a root signature with directly indexed heaps must be
        // set after them, with both a view heap and a sampler heap bound.
        // (`VICTORY_FALLBACK_HEAPS=1`, codec-d/cool_fox 641835a4: a host
        // heap of one slot for one the title did not set; else only those it
        // set, as before.)
        let fallback = crate::host::fallback_heaps();
        if (fallback && !self.host_heaps_set) || self.host_heaps != self.heaps {
            let mut view_heap: Option<ID3D12DescriptorHeap> = None;
            let mut sampler_heap: Option<ID3D12DescriptorHeap> = None;
            for &h in &self.heaps {
                if h == 0 {
                    continue;
                }
                let title_heap = crate::descriptor::heap(h as This);
                if let Some(host_heap) = title_heap.host() {
                    if title_heap.samplers() {
                        sampler_heap = Some(host_heap.heap.clone());
                    } else {
                        view_heap = Some(host_heap.heap.clone());
                    }
                }
            }
            if fallback && view_heap.is_none() {
                view_heap = crate::host::host().and_then(|h| h.fallback_view_heap().cloned());
            }
            if fallback && sampler_heap.is_none() {
                sampler_heap = crate::host::host().and_then(|h| h.fallback_sampler_heap().cloned());
            }
            let mut heaps: [Option<ID3D12DescriptorHeap>; 2] = [None, None];
            let mut n_heaps = 0;
            if let Some(h) = view_heap {
                list.keep(&h);
                heaps[n_heaps] = Some(h);
                n_heaps += 1;
            }
            if let Some(h) = sampler_heap {
                list.keep(&h);
                heaps[n_heaps] = Some(h);
                n_heaps += 1;
            }
            if n_heaps > 0 {
                // SAFETY: an open list and shader-visible heaps.
                unsafe { l.SetDescriptorHeaps(&heaps[..n_heaps]) };
            }
            self.host_heaps = self.heaps;
            self.host_heaps_set = true;
            self.clear_host_roots(None);
        }
        let root = p.root.as_raw() as usize;
        if self.host_roots[usize::from(compute)] != root {
            // SAFETY: an open list and a live root signature.
            unsafe {
                if compute {
                    l.SetComputeRootSignature(&p.root);
                } else {
                    l.SetGraphicsRootSignature(&p.root);
                }
            }
            self.clear_host_roots(Some(usize::from(compute)));
            self.host_roots[usize::from(compute)] = root;
        }
        // By host object: a title pipeline released and another made at its
        // address is another host pipeline (the list keeps the old one).
        if self.host_pipeline != p.pso.as_raw() as usize {
            // SAFETY: an open list and a live pipeline.
            unsafe { l.SetPipelineState(&p.pso) };
            self.host_pipeline = p.pso.as_raw() as usize;
            // The title may release the pipeline before it submits the list.
            list.bind_pipeline(&p.name, &p.pso, &p.root);
        }
        let side_idx = usize::from(compute);
        #[cfg(feature = "diagnostics")]
        let mut diag_user_clobbered = false;
        for (idx, stage) in p.stages.iter().enumerate() {
            let made = if let Some(m) = merged_made.as_ref() {
                m
            } else if idx < stage_tables_inline.len() {
                stage_tables_inline[idx].as_ref().unwrap()
            } else {
                &stage_tables_overflow[idx - stage_tables_inline.len()]
            };
            let t = stage.translated();
            // What the shader stores through root views and raw addresses is
            // copied back into title memory afterwards.
            let writes = (t.stores || !write_skip())
                && !crate::pipeline::builder_quarantined(self.pipeline as This);
            // Title memory by address: what the shader finds it by.
            let memory = if t.host.root_srvs.contains(&victory_shader::emit::SLOT_MEMORY) {
                // Only through a store by address: what it stores through
                // views is declared with them.
                let use_ = if crate::pipeline::is_builder(self.pipeline as This) || writes && t.stores_by_address {
                    crate::memory::Use::Builds { back: writes }
                } else {
                    crate::memory::Use::Reads
                };
                let Some(ready) = self.memory_ready(list, t, compute, use_) else {
                    once!("a shader that reads title memory by address without a view heap to hold its views: the draw is dropped");
                    return false;
                };
                Some(ready)
            } else {
                None
            };
            if let Some((param, dwords)) = stage.user_data {
                let stage_ptr = std::ptr::from_ref(stage) as usize;
                let can_skip_ud = !stage.user_data_dynamic
                    && idx < 4
                    && made.len() <= 16
                    && {
                        #[cfg(feature = "diagnostics")]
                        let diag_ok = !diag_user_clobbered;
                        #[cfg(not(feature = "diagnostics"))]
                        let diag_ok = true;
                        let cache = &self.stage_ud_cache[side_idx][idx];
                        diag_ok
                            && cache.valid
                            && cache.stage_ptr == stage_ptr
                            && cache.param == param
                            && (cache.dirty & stage.user_data_slot_mask) == 0
                            && usize::from(cache.made_len) == made.len()
                            && cache.made_snap[..made.len()] == made[..]
                    };
                if !can_skip_ud {
                    // (A root signature holds 64 dwords.)
                    let mut room = [0u32; 64];
                    let mut more = Vec::new();
                    let values: &mut [u32] = match room.get_mut(..dwords as usize) {
                        Some(values) => values,
                        None => {
                            more.resize(dwords as usize, 0);
                            &mut more
                        }
                    };
                    for u in &t.host.user_data {
                        if let RootType::Other(kind) = u.root {
                            values[u.index as usize] =
                                self.host_word(compute, kind, u.slot, u.dword, memory.as_ref());
                            continue;
                        }
                        let fresh = made
                            .iter()
                            .find(|m| m.0 == u.slot && u.root == RootType::Table);
                        values[u.index as usize] = match fresh {
                            Some(&(_, offset)) => offset,
                            None => self.user_value(compute, u.slot, u.root, u.dword),
                        };
                    }
                    #[cfg(feature = "diagnostics")]
                    {
                        self.user.clear();
                        self.user.extend_from_slice(values);
                        diag_user_clobbered = true;
                    }
                    // SAFETY: an open list; `values` covers the parameter.
                    if !self.root_consts_hit(compute, param, values) {
                        unsafe {
                            if compute {
                                l.SetComputeRoot32BitConstants(param, dwords, values.as_ptr().cast(), 0);
                            } else {
                                l.SetGraphicsRoot32BitConstants(param, dwords, values.as_ptr().cast(), 0);
                            }
                        }
                    }
                    if idx < 4 {
                        let cache = &mut self.stage_ud_cache[side_idx][idx];
                        if !stage.user_data_dynamic && made.len() <= 16 {
                            cache.stage_ptr = stage_ptr;
                            cache.param = param;
                            cache.dirty &= !stage.user_data_slot_mask;
                            cache.made_len = made.len() as u8;
                            cache.made_snap[..made.len()].copy_from_slice(&made[..]);
                            cache.valid = true;
                        } else {
                            cache.valid = false;
                        }
                    }
                }
            }
            let bind_rec_id = list.recording_id();
            for (views, srv) in [(&stage.root_cbvs, false), (&stage.root_srvs, true)] {
                for &(slot, param) in views {
                    if srv && slot == victory_shader::emit::SLOT_MEMORY {
                        // Ours: the directory of title memory by address.
                        if let Some(m) = &memory {
                            // SAFETY: an open list; the directory lives as
                            // long as the process and the list holds it.
                            if !self.root_val_hit(compute, param, 2, m.directory) {
                                unsafe {
                                    if compute {
                                        l.SetComputeRootShaderResourceView(param, m.directory);
                                    } else {
                                        l.SetGraphicsRootShaderResourceView(param, m.directory);
                                    }
                                }
                            }
                        }
                        continue;
                    }
                    if srv && slot == victory_shader::emit::SLOT_STRIDES {
                        // Ours, not the title's: the shader picks buffers
                        // from the view heap by an index it computes.
                        match self.heap_buffers(list) {
                            // SAFETY: an open list; the table lives as long
                            // as the heap the list holds.
                            Some(gpu) => {
                                if !self.root_val_hit(compute, param, 2, gpu) {
                                    unsafe {
                                        if compute {
                                            l.SetComputeRootShaderResourceView(param, gpu);
                                        } else {
                                            l.SetGraphicsRootShaderResourceView(param, gpu);
                                        }
                                    }
                                }
                            }
                            None => once!("a shader picks buffers from a view heap that is not set"),
                        }
                        continue;
                    }
                    let tabled = srv && crate::pipeline::host::bounded_root_srvs();
                    let p_idx = param as usize;
                    let Some(&Root::View(address)) = self.roots_ref(compute).get(usize::from(slot))
                    else {
                        once!(slot, "a shader reads a root view the title did not set");
                        // A table left unset is undefined: a null view.
                        if tabled {
                            if p_idx < 16 {
                                self.root_bind_cache[side_idx][p_idx].kind = 0;
                            }
                            if self.root_srv_table(list, None, param, compute, false).is_none() {
                                return false;
                            }
                        }
                        continue;
                    };
                    // The shader adds the bytes a raw view begins early by.
                    let biased = srv && stage.is_biased_srv(slot);
                    let want_kind = if tabled { 4u8 } else if srv { 2u8 } else { 1u8 };
                    let heap_ptr = if tabled { self.heaps[0] } else { 0 };
                    let cur_buf_ep = list.buf_epoch();
                    let cur_wgen = GPU_WRITE_GEN.get();
                    if p_idx < 16 {
                        let cached = self.root_bind_cache[side_idx][p_idx];
                        if cached.kind == want_kind
                            && cached.rec_id == bind_rec_id
                            && cached.buf_epoch == cur_buf_ep
                            && cached.gpu_write_gen == cur_wgen
                            && cached.heap_ptr == heap_ptr
                            && cached.slot == slot
                            && cached.address == address
                            && cached.biased == biased
                            && self.host_root_val[side_idx][p_idx] == (want_kind, cached.bound_val)
                        {
                            continue;
                        }
                    }
                    if tabled {
                        let Some(bound_val) =
                            self.root_srv_table(list, Some(address), param, compute, biased)
                        else {
                            return false;
                        };
                        if p_idx < 16 {
                            self.root_bind_cache[side_idx][p_idx] = RootSlotBindCache {
                                rec_id: bind_rec_id,
                                buf_epoch: list.buf_epoch(),
                                gpu_write_gen: GPU_WRITE_GEN.get(),
                                heap_ptr,
                                address,
                                bound_val,
                                slot,
                                biased,
                                kind: 4,
                            };
                        }
                        continue;
                    }
                    let Some(mut gpu) = self.root_view(list, address, srv) else {
                        continue;
                    };
                    if biased {
                        gpu -= u64::from(self.host_word(
                            compute,
                            victory_shader::emit::USER_VIEW_BIAS,
                            slot,
                            0,
                            None,
                        ));
                    }
                    // SAFETY: an open list; the address is in live memory.
                    if !self.root_val_hit(compute, param, want_kind, gpu) {
                        unsafe {
                            match (compute, srv) {
                                (false, false) => l.SetGraphicsRootConstantBufferView(param, gpu),
                                (false, true) => l.SetGraphicsRootShaderResourceView(param, gpu),
                                (true, false) => l.SetComputeRootConstantBufferView(param, gpu),
                                (true, true) => l.SetComputeRootShaderResourceView(param, gpu),
                            }
                        }
                    }
                    if p_idx < 16 {
                        self.root_bind_cache[side_idx][p_idx] = RootSlotBindCache {
                            rec_id: bind_rec_id,
                            buf_epoch: list.buf_epoch(),
                            gpu_write_gen: GPU_WRITE_GEN.get(),
                            heap_ptr: 0,
                            address,
                            bound_val: gpu,
                            slot,
                            biased,
                            kind: want_kind,
                        };
                    }
                }
            }
            for &(slot, param) in &stage.root_uavs {
                if slot == victory_shader::emit::SLOT_FAULTS {
                    // Ours: where shaders note the pages they found empty.
                    if let Some(m) = &memory {
                        // SAFETY: an open list; the buffer lives as long as
                        // the process and the list holds it.
                        if !self.root_val_hit(compute, param, 3, m.faults) {
                            unsafe {
                                if compute {
                                    l.SetComputeRootUnorderedAccessView(param, m.faults);
                                } else {
                                    l.SetGraphicsRootUnorderedAccessView(param, m.faults);
                                }
                            }
                        }
                    }
                    continue;
                }
                let address = match self.roots_ref(compute).get(usize::from(slot)) {
                    Some(&Root::View(address)) => Some(address),
                    _ => {
                        once!(slot, "a shader writes through a root view the title did not set");
                        None
                    }
                };
                if !self.root_uav(list, address, slot, param, compute, writes) {
                    return false;
                }
            }
        }
        // Depth textures it writes through unordered access: their colour
        // twins hold what they lack from here on.
        list.twins_written();
        true
    }

    /// Binds a root UAV: a raw unordered access view of the title buffer's
    /// host copy from `address` on, as a one-view table (a null view
    /// without an address, without a host copy shaders can write, or at an
    /// address not on 16 bytes), or as a root descriptor with
    /// `VICTORY_ROOT_SRV_DIRECT=1` (the dispatch is dropped then if there
    /// is nothing to bind). With `writes`, what the shader stored is copied
    /// back into title memory when the list has run. False if the draw
    /// must be dropped.
    /// shortcut: a root view has no size: the view, the refresh and the
    /// copy back cover all that is left of the title's buffer
    /// (`VICTORY_ROOT_UAV_MB` sets a limit for all three).
    fn root_uav(
        &mut self,
        list: &HostList,
        address: Option<u64>,
        slot: u8,
        param: u32,
        compute: bool,
        writes: bool,
    ) -> bool {
        static LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let limit = *LIMIT.get_or_init(|| {
            std::env::var("VICTORY_ROOT_UAV_MB")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .map_or(u64::MAX, |mb| mb << 20)
        });
        let tabled = crate::pipeline::host::bounded_root_srvs();
        let side_idx = usize::from(compute);
        let p_idx = param as usize;
        let rec_id = list.recording_id();
        let buf_ep = list.buf_epoch();
        let cur_wgen = GPU_WRITE_GEN.get();
        // 只读根 UAV（`!writes`）同 `(rec_id, buf_epoch, gpu_write_gen, heap_ptr, slot, address)` 时整槽快跳；
        // `writes == true` 必须保留 `gpu_writes` / `note_write` / `GPU_WRITE_GEN` 写声明语义绝不跳过！
        if writes {
            if p_idx < 16 {
                self.root_bind_cache[side_idx][p_idx].kind = 0;
            }
        } else if p_idx < 16
            && let Some(addr) = address
        {
            let want_kind = if tabled { 5u8 } else { 3u8 };
            let val_kind = if tabled { 4u8 } else { 3u8 };
            let heap_ptr = if tabled { self.heaps[0] } else { 0 };
            let cached = self.root_bind_cache[side_idx][p_idx];
            if cached.kind == want_kind
                && cached.rec_id == rec_id
                && cached.buf_epoch == buf_ep
                && cached.gpu_write_gen == cur_wgen
                && cached.heap_ptr == heap_ptr
                && cached.slot == slot
                && cached.address == addr
                && self.host_root_val[side_idx][p_idx] == (val_kind, cached.bound_val)
            {
                return true;
            }
        }
        let find = |this: &mut Self, a: u64| {
            let s = crate::shadow::find(a, 1)?;
            if !this.shadow_allows_uav(&s) {
                once!("a root UAV of a buffer whose host copy shaders cannot write");
                return None;
            }
            Some(s)
        };
        // Copied out so the closure does not borrow `self` across `alloc_dynamic`
        // (the diagnostics build otherwise rejects that pair of borrows).
        #[cfg(feature = "diagnostics")]
        let pipeline_id = self.pipeline;
        let ready = |this: &mut Self, a: u64, s: &std::sync::Arc<crate::shadow::Shadow>| {
            let len = s.left(a).min(limit);
            this.refresh_shadow(list, s, a, len);
            if writes {
                #[cfg(feature = "diagnostics")]
                crate::host::wide_write(a, len, pipeline_id);
                s.gpu_writes(list, a, len);
                note_write(a, len);
                crate::port_cbv::mark_gpu_written(s.id());
                GPU_WRITE_GEN.set(GPU_WRITE_GEN.get().wrapping_add(1));
            }
        };
        if !tabled {
            let Some((a, s)) = address.and_then(|a| Some((a, find(self, a)?))) else {
                once!("a root UAV with nothing to bind: the draw is dropped");
                return false;
            };
            ready(self, a, &s);
            // From the 16 bytes below: the shader adds the rest.
            let gpu = s.gpu(a) - (s.offset(a) & 15);
            // SAFETY: an open list; the address is in a live buffer.
            if !self.root_val_hit(compute, param, 3, gpu) {
                unsafe {
                    if compute {
                        list.list.SetComputeRootUnorderedAccessView(param, gpu);
                    } else {
                        list.list.SetGraphicsRootUnorderedAccessView(param, gpu);
                    }
                }
            }
            if !writes && p_idx < 16 {
                self.root_bind_cache[side_idx][p_idx] = RootSlotBindCache {
                    rec_id,
                    buf_epoch: list.buf_epoch(),
                    gpu_write_gen: GPU_WRITE_GEN.get(),
                    heap_ptr: 0,
                    address: a,
                    bound_val: gpu,
                    slot,
                    biased: false,
                    kind: 3,
                };
            }
            return true;
        }
        let Some((heap, host)) = self.view_heap().and_then(|h| Some((h, h.host()?))) else {
            once!("a root UAV without a bound view heap: the draw is dropped");
            return false;
        };
        let key = (std::ptr::from_ref(heap) as usize, address.unwrap_or(0));
        let (index, shadow) = match self.root_uav_slots.get(&key) {
            Some((index, shadow)) => (*index, address.zip(shadow.clone())),
            None => {
                let shadow = address.and_then(|a| find(self, a).map(|s| (a, s)));
                let Some(index) = self.alloc_dynamic(key.0, host, 1) else {
                    return false;
                };
                if let Some((a, s)) = &shadow {
                    let offset = s.offset(*a);
                    // Raw views start on 16 bytes: from the 16 bytes
                    // below, and the shader adds the rest to its offsets
                    // (`victory_shader::emit::USER_VIEW_BIAS`). (An address
                    // not on 16 bytes got a null view at first: the
                    // builder's counters are at such addresses.)
                    let bias = offset & 15;
                    host.raw_uav_at_dynamic(
                        index,
                        &s.buffer,
                        offset - bias,
                        s.left(*a).min(limit) + bias,
                        |res| self.keep_dynamic_resource(res),
                    );
                }
                if shadow.is_none() {
                    host.null_raw_uav_at(index);
                }
                self.root_uav_slots
                    .insert(key, (index, shadow.as_ref().map(|(_, s)| s.clone())));
                (index, shadow)
            }
        };
        if let Some((a, s)) = &shadow {
            ready(self, *a, s);
        }
        let handle = host.gpu_handle(index);
        // SAFETY: an open list; the slot is in the bound view heap.
        if !self.root_val_hit(compute, param, 4, handle.ptr) {
            unsafe {
                if compute {
                    list.list.SetComputeRootDescriptorTable(param, handle);
                } else {
                    list.list.SetGraphicsRootDescriptorTable(param, handle);
                }
            }
        }
        if !writes
            && p_idx < 16
            && let Some(addr) = address
        {
            self.root_bind_cache[side_idx][p_idx] = RootSlotBindCache {
                rec_id,
                buf_epoch: list.buf_epoch(),
                gpu_write_gen: GPU_WRITE_GEN.get(),
                heap_ptr: self.heaps[0],
                address: addr,
                bound_val: handle.ptr,
                slot,
                biased: false,
                kind: 5,
            };
        }
        true
    }

    /// Binds a root SRV as a one-view table
    /// ([`crate::pipeline::host::bounded_root_srvs`]): a raw view of the
    /// title buffer's host copy from `address` to the copy's end, or a null
    /// view (no address, no host copy, or an address not on 16 bytes). One
    /// dynamic slot per address per list, given back with the list's
    /// others. `None` if no slot could be had or no view heap is bound.
    fn root_srv_table(
        &mut self,
        list: &HostList,
        address: Option<u64>,
        param: u32,
        compute: bool,
        biased: bool,
    ) -> Option<u64> {
        let Some((heap, host)) = self.view_heap().and_then(|h| Some((h, h.host()?))) else {
            once!("a root SRV without a bound view heap: the draw is dropped");
            return None;
        };
        // A view that begins early is another view than one that does not
        // (title addresses stay below bit 63).
        let key = (
            std::ptr::from_ref(heap) as usize,
            address.unwrap_or(0) | u64::from(biased) << 63,
        );
        let existing = if let Some(entry) = self.root_srv_slots.get_mut(&key) {
            let need = if let (Some(a), Some(s)) = (address, &entry.shadow) {
                let ep = list.buf_epoch();
                if entry.refreshed_epoch != ep {
                    entry.refreshed_epoch = ep;
                    Some((a, s.clone()))
                } else {
                    None
                }
            } else {
                None
            };
            Some((entry.index, need))
        } else {
            None
        };
        let index = match existing {
            Some((idx, need)) => {
                if let Some((a, s)) = need {
                    let left = s.left(a);
                    self.refresh_shadow(list, &s, a, left);
                }
                idx
            }
            None => {
                let shadow = address.and_then(|a| crate::shadow::find(a, 1).map(|s| (a, s)));
                let index = self.alloc_dynamic(key.0, host, 1)?;
                match &shadow {
                    Some((a, s)) => {
                        let offset = s.offset(*a);
                        if biased {
                            // From the 16 bytes below; the shader adds the
                            // rest (`victory_shader::emit::USER_VIEW_BIAS`).
                            let bias = offset & 15;
                            host.raw_at_dynamic(
                                index,
                                &s.buffer,
                                offset - bias,
                                s.left(*a) + bias,
                                |res| self.keep_dynamic_resource(res),
                            );
                        } else if offset.is_multiple_of(16) {
                            host.raw_at_dynamic(index, &s.buffer, offset, s.left(*a), |res| {
                                self.keep_dynamic_resource(res)
                            });
                        } else {
                            // Raw views start on 16 bytes; one from the
                            // aligned start would shift every read.
                            once!(
                                address = format_args!("{a:#x}"),
                                "a root SRV not on 16 bytes reads zeros"
                            );
                            host.null_raw_at(index);
                        }
                        // As for root descriptors (`root_view`): all that is left of the
                        // buffer is brought up to date. The first 1 MiB only left what lay
                        // past it stale (most mesh vertex streams reach further).
                        let left = s.left(*a);
                        self.refresh_shadow(list, s, *a, left);
                    }
                    None => host.null_raw_at(index),
                }
                let ep = list.buf_epoch();
                self.root_srv_slots.insert(
                    key,
                    RootSrvSlot {
                        index,
                        shadow: shadow.map(|(_, s)| s),
                        refreshed_epoch: ep,
                    },
                );
                index
            }
        };
        let handle = host.gpu_handle(index);
        // SAFETY: an open list; the slot is in the bound view heap.
        if !self.root_val_hit(compute, param, 4, handle.ptr) {
            unsafe {
                if compute {
                    list.list.SetComputeRootDescriptorTable(param, handle);
                } else {
                    list.list.SetGraphicsRootDescriptorTable(param, handle);
                }
            }
        }
        Some(handle.ptr)
    }

    /// For a shader that picks buffers from the view heap by an index it
    /// computes (SM 6.6 dynamic resources): the GPU address of the heap's
    /// table of element strides, with every buffer view of the heap given
    /// its host slot and its memory brought up to date when `list` is
    /// submitted. Tables tell us which views a draw reads; nothing tells
    /// us which of the heap's a computed index names, so all of them are
    /// made ready, once per list.
    /// shortcut: the buffers are read, not written: what such a shader
    /// writes through a picked unordered access view stays in the host
    /// copy. A list refreshes them where it first runs such a shader;
    /// title writes recorded later in the same list are not seen.
    /// 向 `victory-aside` 异步发起本帧 `heap_buffer_pass` 并绑定至 `list`；
    /// 由 `early_textures`（提前与纹理上传及前段绘制重叠隐藏 `aside_wt`）与 `heap_buffers` 共享。
    fn kick_heap_buffers_aside(
        list: &HostList,
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
        gpu: u64,
        frame: u64,
        per_heap: bool,
    ) {
        if let Some(buffer) = host.strides_buffer() {
            list.keep(buffer);
        }
        let _p2_ab = crate::phase2_prof::span(crate::phase2_prof::t::HB_ASIDE_BEGIN);
        let at = std::ptr::from_ref(heap) as usize;
        list.refreshes_coming(move || {
            crate::descriptor::with_heap(at, |heap| {
                // The list retains the original stride buffer. A newly
                // allocated heap at the same CPU address has another one.
                heap.host()
                    .filter(|h| !per_heap || h.strides_gpu() == Some(gpu))
                    .map(|h| heap_buffer_pass(heap, h, frame))
            })
            .flatten()
            .unwrap_or_default()
        });
    }

    fn heap_buffers(&mut self, list: &HostList) -> Option<u64> {
        let _p2_hb = crate::phase2_prof::span(crate::phase2_prof::t::HB_STATE_TOTAL);
        let rec_id = list.recording_id();
        let view_heap_raw = self.heaps[0];
        if view_heap_raw != 0
            && self.heap_buffers_ready.0 == rec_id
            && self.heap_buffers_ready.1 == view_heap_raw
            && self.heap_buffers_ready.2 != 0
        {
            crate::phase2_prof::inc(crate::phase2_prof::c::HB_EARLY_RET);
            return Some(self.heap_buffers_ready.2);
        }
        let heap = self.view_heap().filter(|h| !h.samplers())?;
        let host = heap.host()?;
        let gpu = host.strides_gpu()?;
        // One key per list, as textures have: no title resource is there.
        // (`VICTORY_SWEEP_PER_HEAP=1`, codec-d/cool_fox c64fc9b4: one per
        // heap's table of strides, whose GPU address is aligned; tagged so it
        // is not a title resource's.)
        const ONCE: usize = usize::MAX - 0x5e;
        let per_heap = sweep_per_heap();
        if !list.first_use(if per_heap { gpu as usize | 1 } else { ONCE }) {
            self.heap_buffers_ready = (rec_id, view_heap_raw, gpu);
            crate::phase2_prof::inc(crate::phase2_prof::c::HB_EARLY_RET);
            return Some(gpu);
        }
        // The list may outlive the title's heap object, which owns the table.
        if let Some(buffer) = host.strides_buffer() {
            list.keep(buffer);
        }
        // The pass itself once per frame: per list it ran up to 51 times a
        // frame over 81,000 views and 4,100 host copies, 18 s of every
        // frame (2026-11-24, run 11).
        // shortcut: what the title writes into such buffers between lists
        // of one frame is seen a frame late.
        let frame = crate::frame::current();
        if LAST_STRIDES_FRAME.load(Ordering::Relaxed) != frame {
            LAST_STRIDES_FRAME.store(frame, Ordering::Relaxed);
        }
        let (claimed, done) = if per_heap {
            (&host.buffer_claimed, &host.buffer_frame)
        } else {
            (&HEAP_BUFFERS_CLAIMED, &HEAP_BUFFERS_FRAME)
        };
        let Some(pass) = HeapPass::begin(claimed, done, frame) else {
            if HEAP_TEX_GATE.has_remaining_for(frame) {
                let _p2_ht = crate::phase2_prof::span(crate::phase2_prof::t::HB_TEXTURES);
                self.heap_textures(list, heap, host);
            } else {
                crate::phase2_prof::inc(crate::phase2_prof::c::HB_EARLY_RET);
            }
            self.heap_buffers_ready = (rec_id, view_heap_raw, gpu);
            return Some(gpu);
        };
        let started = std::time::Instant::now();
        let mut stage = crate::timeline::span("the heap pass: begun, or done here");
        if crate::host::aside::on() {
            Self::kick_heap_buffers_aside(list, heap, host, gpu, frame, per_heap);
        } else {
            for (shadow, from, to) in heap_buffer_pass(heap, host, frame) {
                shadow.refresh(list, from, to - from);
            }
        }
        // 在刷新记录（同步）或 `aside` 入队（异步）完成后再发布完成戳并释放 `WHOLE_PASS`（`#5504`）。
        pass.finish();
        #[cfg(feature = "diagnostics")]
        let refreshed = std::time::Instant::now();
        stage.next("the heap pass: textures");
        {
            let _p2_ht = crate::phase2_prof::span(crate::phase2_prof::t::HB_TEXTURES);
            self.heap_textures(list, heap, host);
        }
        stage.end();
        #[cfg(feature = "diagnostics")]
        HEAP_SPLIT[2].fetch_add(refreshed.elapsed().as_nanos() as u64, Ordering::Relaxed);
        HEAP_BUFFER_PASSES.fetch_add(1, Ordering::Relaxed);
        HEAP_BUFFER_MICROS.fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        self.heap_buffers_ready = (rec_id, view_heap_raw, gpu);
        Some(gpu)
    }

    /// Runs the pass that uploads textures picked by index
    /// ([`State::heap_textures`]) where nothing has asked for it yet
    /// ([`early_budgets`]): once a frame for a few milliseconds, at the
    /// frame's first draw with a view heap set, and with a larger budget
    /// of its own before every draw whose pixel shader is one of the
    /// title's bake programs. The uploads are recorded into `list` ahead
    /// of the draw being bound, as the world's pass records them.
    fn early_textures(&mut self, list: &HostList, p: &HostPipeline, compute: bool) {
        let (early_ms, bake_ms) = early_budgets();
        if compute || (early_ms == 0 && bake_ms == 0) {
            return;
        }
        let bake = bake_ms > 0 && p.is_bake;
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        // The milliseconds this frame's bake draws have taken so far: a
        // frame has several, and together they get `bake_ms`.
        static BAKED_MS: AtomicU64 = AtomicU64::new(0);
        let frame = crate::frame::current();
        // Looked at before it is swapped: every draw asks, on many threads,
        // and only the first of a frame needs to write the shared line.
        let first =
            FRAME.load(Ordering::Relaxed) != frame && FRAME.swap(frame, Ordering::Relaxed) != frame;
        if first {
            BAKED_MS.store(0, Ordering::Relaxed);
        }
        let left = bake_ms.saturating_sub(BAKED_MS.load(Ordering::Relaxed));
        let budget = if bake && left > 0 {
            // What a bake may read must be there now: up to 2 GiB.
            (left, 2 << 30)
        } else if first && early_ms > 0 {
            (early_ms, 64 << 20)
        } else {
            return;
        };
        let Some(heap) = self.view_heap().filter(|h| !h.samplers()) else {
            return;
        };
        let Some(host) = heap.host() else {
            return;
        };
        let bake = bake && left > 0;
        if bake && !first && bake_exact() {
            let (writes, noted) = host.texture_news();
            if !noted && BAKE_SERVED.load(Ordering::Relaxed) == writes + 1 {
                return;
            }
        }
        let n = EARLY_TEXTURE_PASSES[usize::from(bake)].fetch_add(1, Ordering::Relaxed) + 1;
        if bake && n.is_power_of_two() {
            let [slots, due, ..] = HEAP_TEXTURES_QUEUE.each_ref().map(|c| c.load(Ordering::Relaxed));
            tracing::info!(
                frame,
                bakes = n,
                queued_at_the_last_pass = slots,
                due_at_the_last_pass = due,
                uploaded_so_far = HEAP_TEXTURES.load(Ordering::Relaxed),
                "a draw of the title's decoration bake: textures picked by index are uploaded first (VICTORY_BAKE_TEXTURES_MS=0: not)"
            );
        }
        // 在首绘制已绑定可见描述符堆且近期活跃使用 `SLOT_STRIDES` 时，于 `heap_textures` 之前提前向
        // `victory-aside` 发起本帧唯一一次 `hbp_work`，令其与 `early_textures` 及前段绘制充分重叠以压低 `aside_wt`。
        if first
            && let Some(gpu) = host.strides_gpu()
        {
            let per_heap = sweep_per_heap();
            let (claimed, done) = if per_heap {
                (&host.buffer_claimed, &host.buffer_frame)
            } else {
                (&HEAP_BUFFERS_CLAIMED, &HEAP_BUFFERS_FRAME)
            };
            if should_prekick_heap_buffers(
                crate::host::aside::on(),
                frame,
                LAST_STRIDES_FRAME.load(Ordering::Relaxed),
                HeapPass::is_claimed(claimed, frame) || HeapPass::is_done(done, frame),
            ) && let Some(pass) = HeapPass::begin(claimed, done, frame)
            {
                let kick_started = std::time::Instant::now();
                Self::kick_heap_buffers_aside(list, heap, host, gpu, frame, per_heap);
                pass.finish();
                HEAP_BUFFER_PASSES.fetch_add(1, Ordering::Relaxed);
                HEAP_BUFFER_MICROS.fetch_add(kick_started.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
        }
        let began = std::time::Instant::now();
        PASS_BUDGET.set(Some((budget.0, budget.1, bake)));
        crate::texture::BAKING.set(bake && bake_exact());
        self.heap_textures(list, heap, host);
        crate::texture::BAKING.set(false);
        PASS_BUDGET.set(None);
        if bake {
            BAKED_MS.fetch_add(began.elapsed().as_millis() as u64, Ordering::Relaxed);
        }
    }

    /// The queue's side of the card accounting line
    /// (`crate::resource::card_accounting`, which says what the line
    /// holds): the slots that are due, by what their texture has on the
    /// card. Off unless `VICTORY_CARD_ACCOUNTING=1`; then at the first pass
    /// that finds the card without room, and every five seconds after it.
    /// Nothing is made, uploaded or counted as used here. For 18,000 due
    /// slots: 18,000 looks at a title slot and at the texture it views, a
    /// lock each, some milliseconds of the thread that records the frame.
    fn card_accounting(
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
        frame: u64,
        room: bool,
    ) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VICTORY_CARD_ACCOUNTING").is_some_and(|v| v == "1")) {
            return;
        }
        // When the next line is due (0: none yet, the card has had room).
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let now = crate::host::now_ms().max(1);
        let next = NEXT.load(Ordering::Relaxed);
        // (With levels on demand the card may never be without room: the
        // lines then start with the first texture made that way.)
        let by_level = crate::tiles::STATS[4].load(Ordering::Relaxed) > 0;
        let due_now = if next == 0 { !room || by_level } else { now >= next };
        if !due_now || NEXT.compare_exchange(next, now + 5000, Ordering::Relaxed, Ordering::Relaxed).is_err() {
            return;
        }
        // Due slots; of them uploaded before; of them viewing nothing the
        // title fills; and the textures (each once) whose host copy is
        // alive, with their bytes on the card.
        let mut due = [0u64; 5];
        // Textures (each once) that never had a host copy, and ones whose
        // host copy was let go: where their memory is, and its bytes.
        let (mut never, mut gone) = (Vec::new(), Vec::new());
        let mut seen = std::collections::BTreeSet::new();
        for (index, uploaded) in host.texture_slots_all_due(frame) {
            due[0] += 1;
            due[1] += u64::from(uploaded);
            let state = match heap.handle(index).and_then(crate::descriptor::view) {
                Some(View::Placed(false, resource, desc)) if resource[0] != 1 => {
                    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                    match crate::resource::placed_known(address, &resource) {
                        Some(texture) => crate::resource::copy_state(texture),
                        // No title texture was made for it: the pass never
                        // got as far as making one.
                        None => Some((0, crate::resource::placed_bytes(&resource).unwrap_or(0), address)),
                    }
                }
                Some(View::Shader(object, _)) if crate::resource::title_fills(object as This) => {
                    crate::resource::copy_state(object as This)
                }
                _ => None,
            };
            let Some((state, bytes, memory)) = state else {
                due[2] += 1;
                continue;
            };
            if !seen.insert(memory) {
                continue;
            }
            match state {
                2 => {
                    due[3] += 1;
                    due[4] += bytes;
                }
                1 => gone.push((memory, bytes)),
                _ => never.push((memory, bytes)),
            }
        }
        crate::resource::card_accounting(room, due, never, gone);
    }

    /// The texture side of [`State::heap_buffers`]: textures the title fills
    /// itself (streamed pages, layout-library copies) whose views sit in the
    /// view heap are created (placed textures have no host texture until
    /// something reads them) and uploaded, as a table read would do, for
    /// shaders that pick them by a computed index. Within a budget of bytes
    /// per frame and in all; the rest waits for later lists and frames.
    /// The most recently written slots first (`TextureQueue::due`); slots
    /// draws read through tables are not in the queue.
    /// shortcut: uploaded once, and again only when the title rewrites the
    /// slot. A placed texture not all mapped yet is uploaded with what is
    /// there and looked at again (1, 2, 4, ... frames later, at most about
    /// a second): uploaded again when more of it is mapped. Pages mapped
    /// in place of others, and contents changed with no descriptor write,
    /// are missed (hook the page-mapping events for those).
    /// `VICTORY_HEAP_TEXTURES=0` turns it off.
    fn heap_textures(
        &mut self,
        list: &HostList,
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
    ) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_TEXTURES").is_none_or(|v| v != "0")) {
            return;
        }
        let _p2_ht_bk = crate::phase2_prof::span(crate::phase2_prof::t::HT_BOOKKEEP);
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        static SPENT: AtomicU64 = AtomicU64::new(0);
        let frame = crate::frame::current();
        if FRAME.swap(frame, Ordering::Relaxed) != frame {
            SPENT.store(0, Ordering::Relaxed);
        }
        let host_id = std::ptr::from_ref(host) as usize;
        let baking = crate::texture::BAKING.get();
        // 非阻塞并发门控 + 同帧非烘焙去重：阻止 `early_textures` 与 `heap_buffers` 并发/双跑重扫同一批 `due` 槽；
        // 烘焙态（`baking == true`）串行等待并完整放行，零画质妥协。
        let Some(mut tex_gate) = HEAP_TEX_GATE.enter(frame, host_id, baking) else {
            host.texture_views_remade();
            host.texture_slots_flip();
            return;
        };
        // 同帧同堆若已完整排空且无新写入或重映射/改写通知，跳过重复全表扫查，仅执行就绪翻转。
        if !baking {
            let (writes, noted) = host.texture_news();
            let skip = TEXTURES_CLEAN_PASS
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .can_skip(frame, host_id, writes, noted, false);
            if skip {
                host.texture_views_remade();
                host.texture_slots_flip();
                return;
            }
        }
        let memory = crate::host::host().and_then(|h| h.video_memory());
        // `VICTORY_TEXTURE_STAGE_MB` sets it: a backlog of tens of thousands of
        // textures (a scene's first minutes) then drains in fewer frames.
        static PER_FRAME_MB: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
        let asked = *PER_FRAME_MB.get_or_init(|| {
            std::env::var("VICTORY_TEXTURE_STAGE_MB").ok().and_then(|v| v.trim().parse::<u64>().ok())
        });
        let per_frame = match asked {
            Some(mb) => mb << 20,
            None => {
                let base = staging_budget_per_frame(memory.map(|[budget, ..]| budget));
                // (`VICTORY_RESIDENCY=1` with 32 GiB of RAM or less: 128 MiB.)
                if crate::residency::limited_host_ram() { base.min(128 << 20) } else { base }
            }
        };
        // No more of them are made while the card has no room
        // (`resource::room`): by what is alive now, not by what was ever
        // staged (4 GB in all, after which later textures stayed empty for
        // the run). The ones nothing names any more are let go, which
        // makes room again: so the slots are still looked at (the pass
        // returned here, and a slot whose texture had been streamed out
        // kept its host copy for as long as the card was full).
        let mut room = crate::resource::room(memory);
        // Bytes uploaded by this pass since the card was last asked
        // whether it has room: asked again every 32 MiB (a pass may upload
        // 192 MB and more, and one asking a pass let the queue run some
        // 400 MB past its line while the world loaded: run 193).
        let mut since_asked = 0u64;
        if !room {
            HEAP_TEXTURES_FULL.fetch_add(1, Ordering::Relaxed);
            once!("textures picked by index: the card has no room for more; they wait");
        }
        let mut refused = 0;
        // 在 `texture_slots_room` 之前采样脏代数，确保期间任何并发拒绝/挂起都会阻止本轮误标干净。
        let dirty_gen_before = TEXTURES_CLEAN_PASS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .dirty_gen();
        let mut marked_dirty = false;
        if !room {
            TEXTURES_CLEAN_PASS
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .mark_dirty(frame, host_id);
            marked_dirty = true;
        }
        // Room again: the slots held back while the card was full are due
        // now (`full_card_pass`), and reduced-mip textures recover in rate-limited batches.
        if room {
            host.texture_slots_room(frame);
            crate::resource::recover_reduced_step(16);
        }
        // Slots whose texture's memory the runtime mapped, unmapped or
        // wrote since the last pass are due again.
        host.texture_slots_remapped(frame);
        host.texture_slots_short(frame);
        // The slots of textures whose first level with memory (levels on
        // demand), or whose host copy for one with more levels, changed since
        // the last pass are made again from it; those whose new view's upload
        // has run are made from that.
        host.texture_views_remade();
        host.texture_slots_flip();
        // And with room, the textures whose upload left a held level
        // without the card's memory are uploaded again.
        if room {
            host.texture_slots_waiting(frame);
        }
        // 在拉取 `due` 之前采样写序号，用于本轮结束时判定期间是否发生并发写入。
        let writes_before_due = host.texture_news().0;
        let (mut due, census, fresh_due) = host.texture_slots_due(frame, heap_textures_due_limit(baking, room));
        // (Those that are due later after all that are due.)
        let on_time = due.len();
        if baking {
            let known: std::collections::HashSet<u32> = due.iter().map(|d| d.index).collect();
            static AHEAD: AtomicU64 = AtomicU64::new(u64::MAX);
            let again = AHEAD.swap(frame, Ordering::Relaxed) == frame;
            let (ahead, _, _) = host.texture_slots_due(frame + BAKE_AHEAD[usize::from(again)], 1 << 16);
            due.extend(ahead.into_iter().filter(|d| !known.contains(&d.index)));
        }
        HEAP_TEXTURES_WAITING.store(census[0], Ordering::Relaxed);
        for (count, now) in HEAP_TEXTURES_QUEUE.iter().zip(census) {
            count.store(now, Ordering::Relaxed);
        }
        // Where the card's memory is, and what the due slots would need
        // (`VICTORY_CARD_ACCOUNTING=1`; a line when the card first has no
        // room, and every five seconds after it).
        Self::card_accounting(heap, host, frame, room);
        // The frames in about four seconds, between 16 and 256: how long a
        // slot with nothing to upload waits at most for its next look. In
        // frames alone it was 120: four minutes at the opening cutscene's
        // half a frame per second, while the title streams by the clock.
        // (About a second before the runtime told of the memory it maps:
        // the looks are now only for what that does not tell.)
        static PASSED: AtomicU64 = AtomicU64::new(0);
        let now = crate::host::now_ms();
        let took = now.saturating_sub(PASSED.swap(now, Ordering::Relaxed)).max(1);
        let current_frame_ms = frame_ms(frame, now);
        // (`took` is since the last pass, of any heap and list: several a
        // frame, so this was often 256 frames, 13-18 s at 14-20 frames a
        // second; `VICTORY_TEXTURE_LOOK_MS` counts by the frame's time.)
        let most = match look_ms() {
            Some(ms) => (ms / current_frame_ms).clamp(1, 256),
            None => (4000 / took).clamp(16, 256),
        };
        let zombie_most = crate::descriptor::host::zombie_look_cap(current_frame_ms);
        // What a table entry of a texture a shader samples says.
        let sampled = UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 0,
            slot: 0,
        };
        // 同步扫描受单轮时间预算约束：非烘焙态默认收敛至 24 ms（低帧率非受限内存可自适应放宽至 32 ms），
        // 显式设置 `VICTORY_TEXTURE_STAGE_MS` 时尊重该值；存在真实 `fresh`/`partly` 积压时允许追赶升级
        // 或单次有界续跑，不再把非烘焙同步时间暴乘至 750 ms。
        static SPAN_MS: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
        let explicit_span_ms = *SPAN_MS.get_or_init(|| {
            std::env::var("VICTORY_TEXTURE_STAGE_MS")
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
        });
        static CATCHUP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let catchup = *CATCHUP.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_CATCHUP").is_none_or(|v| v != "0"));
        let limited_ram = crate::residency::limited_host_ram();
        let pass_budget = PASS_BUDGET.get();
        let is_early_pass = pass_budget.is_some_and(|(_, _, bake)| !bake);
        let remaining_ms = tex_gate.remaining_ms();
        let (span, bytes_at_most) = heap_texture_pass_budget(HeapTextureBudgetInput {
            per_frame_bytes: per_frame,
            explicit_span_ms,
            catchup,
            on_time,
            fresh_due,
            frame_time_ms: current_frame_ms,
            limited_host_ram: limited_ram,
            baking,
            pass_budget,
            spent_bytes: SPENT.load(Ordering::Relaxed),
            remaining_ms,
        });
        let span = effective_pass_span(span, baking, room, explicit_span_ms);
        // (`VICTORY_RESIDENCY=1`, codec-d/cool_fox: the frame's ceiling while
        // the system is short of memory, after the catch-up and early budgets;
        // not for a bake, which samples its textures at once.)
        let required = pass_budget.is_some_and(|(_, _, bake)| bake);
        let bytes_at_most = if required || asked.is_some() {
            bytes_at_most
        } else {
            crate::residency::prefetch_limit(
                bytes_at_most,
                crate::residency::pressured(),
                crate::residency::critical_commit(),
                limited_ram,
                crate::texture::live_staging_bytes(),
            )
        };
        drop(_p2_ht_bk);
        crate::phase2_prof::inc_by(crate::phase2_prof::c::HT_SLOTS_SCANNED, due.len() as u64);
        let _p2_ht_up = crate::phase2_prof::span(crate::phase2_prof::t::HT_LOOP_UPLOAD);
        // 预算计时仅覆盖上传循环，与前置 `HT_BOOKKEEP` 账本整理严格分离，防止账本耗时把第 0 步直接判超时。
        let began = std::time::Instant::now();
        BAKE_SERVED.store(0, Ordering::Relaxed);
        let mut served = true;
        let mut budget_truncated = false;
        let mut uploaded_in_pass = 0usize;
        let mut scanned_over_budget = 0usize;
        let same_check_on = texture_same_enabled();
        let mut pass_cache = HeapTexturePassCache::default();
        let mut queue_ops: Vec<crate::descriptor::host::TextureQueueOp> = Vec::with_capacity(due.len().min(512));
        for item in due {
            let (index, write, initial_checked, initial_mapped, item_since) =
                (item.index, item.write, item.checked, item.mapped, item.since);
            let elapsed = began.elapsed();
            if heap_tex_loop_budget_exceeded(
                SPENT.load(Ordering::Relaxed),
                bytes_at_most,
                elapsed,
                span,
                if baking || !room { 0 } else { fresh_due },
                uploaded_in_pass,
                scanned_over_budget,
            ) {
                served = false;
                budget_truncated = true;
                break;
            }
            if elapsed > span {
                scanned_over_budget += 1;
            }
            let mut again_in = RECHECK_FRAMES[0];
            let mut changed_in_place = false;
            let mut deferred_recheck = false;
            if let Some(mut checked) = initial_checked {
                if checked.fingerprint == DEFERRED_RECHECK_FINGERPRINT {
                    // `texture::ahead` 突发期延迟了同步指纹采集：转入下方 `unchanged()` 核对 `copy.holds`，
                    // 确认未变后再采实指纹并开启完整复查链；若期间就地变更则自动触发重传，零漏检、零误报。
                    deferred_recheck = true;
                } else {
                    let TextureRecheck { address: at, bytes: len, fingerprint, unchanged_looks, uploaded, .. } =
                        checked;
                    if pass_cache.fingerprint(at, len, crate::texture::fingerprint) == fingerprint {
                        HEAP_TEXTURES_RECHECKED[0].fetch_add(1, Ordering::Relaxed);
                        match next_recheck_after_unchanged(unchanged_looks, checked.changed_in_place, || {
                            pass_cache.is_aliased(at, len, |start, end| {
                                !crate::inplace::shown_elsewhere(start, end).is_empty()
                            })
                        }) {
                            Some((looks, wait)) => {
                                checked.unchanged_looks = looks;
                                queue_ops.push(crate::descriptor::host::TextureQueueOp::Recheck {
                                    index,
                                    write,
                                    due: frame + wait,
                                    checked,
                                });
                            }
                            None => queue_ops.push(crate::descriptor::host::TextureQueueOp::Done {
                                index,
                                write,
                                again: None,
                            }),
                        }
                        continue;
                    }
                    changed_in_place = true;
                    pass_cache.invalidate_range(at, len);
                    if recheck_soon() {
                        again_in = 1;
                    }
                    let n = HEAP_TEXTURES_RECHECKED[1].fetch_add(1, Ordering::Relaxed);
                    if n < 200 || n.is_multiple_of(1000) {
                        // Whether its pages are the title's at other addresses
                        // too: what is written there is told of there alone.
                        let elsewhere = crate::inplace::shown_elsewhere(at as usize & !0xffff, (at + len) as usize);
                        let first = heap.handle(index).and_then(crate::descriptor::view).map_or(0, |view| match view {
                            View::Placed(false, _, desc) => crate::resource::first_mip(&desc),
                            _ => 0,
                        });
                        tracing::warn!(
                            first_level = first,
                            blocks_shown_elsewhere = elsewhere.len(),
                            slot = index,
                            address = format_args!("{at:#x}"),
                            bytes = len,
                            frames_after_upload = frame.saturating_sub(uploaded),
                            looks = unchanged_looks,
                            changed = n + 1,
                            "a texture picked by index changed after its upload with nothing to tell of it: uploaded again"
                        );
                    }
                }
            }
            let schedule_recheck = |pass_cache: &mut HeapTexturePassCache,
                                    ops: &mut Vec<crate::descriptor::host::TextureQueueOp>,
                                    address: u64,
                                    bytes: u64,
                                    already_shown_same: bool,
                                    refresh_fp: bool,
                                    is_ahead: bool| {
                // 物理页存在跨虚拟地址别名时前置标记 `changed_in_place`，确保 4 帧内复查。
                let aliased = !changed_in_place
                    && pass_cache.is_aliased(address, bytes, |start, end| {
                        !crate::inplace::shown_elsewhere(start, end).is_empty()
                    });
                let (unchanged_looks, wait, mark_changed) =
                    recheck_schedule_plan(already_shown_same, aliased, changed_in_place, baking, again_in);
                let fingerprint = if should_defer_ahead_fingerprint(
                    is_ahead,
                    fresh_due,
                    baking,
                    changed_in_place,
                    aliased,
                    same_check_on,
                ) {
                    DEFERRED_RECHECK_FINGERPRINT
                } else if refresh_fp {
                    pass_cache.refresh_fingerprint(address, bytes, crate::texture::fingerprint)
                } else {
                    pass_cache.fingerprint(address, bytes, crate::texture::fingerprint)
                };
                ops.push(crate::descriptor::host::TextureQueueOp::Recheck {
                    index,
                    write,
                    due: frame + wait,
                    checked: TextureRecheck {
                        address,
                        bytes,
                        fingerprint,
                        unchanged_looks,
                        uploaded: frame,
                        changed_in_place: mark_changed,
                    },
                });
            };
            // 每个待处理槽位只解析一次描述符视图，后续各分支复用，避免重复读取与锁竞争。
            let handle = heap.handle(index);
            let initial_view = handle.and_then(crate::descriptor::view);
            let mut partly = None;
            let mut there = None;
            if let Some(View::Placed(false, resource, desc)) = &initial_view {
                let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                let first = crate::resource::first_mip(desc);
                let len = crate::resource::placed_bytes_from(resource, first).unwrap_or(1);
                let mapped = pass_cache.mapped_bytes(address, len, |a, l| {
                    crate::texture::mapped_bytes(a as *const u8, l as usize)
                });
                if mapped == 0 {
                    HEAP_TEXTURES_AWAY.fetch_add(1, Ordering::Relaxed);
                    // Streamed out: what the slot showed is let go.
                    host.texture_slot_gone(index);
                    queue_ops.push(crate::descriptor::host::TextureQueueOp::Later {
                        index,
                        write,
                        frame,
                        most,
                        zombie_most,
                    });
                    continue;
                }
                host.texture_slot_here(index);
                there = Some(mapped);
                if mapped < len {
                    if mapped <= initial_mapped {
                        HEAP_TEXTURES_PARTLY[0].fetch_add(1, Ordering::Relaxed);
                        queue_ops.push(crate::descriptor::host::TextureQueueOp::Later {
                            index,
                            write,
                            frame,
                            most,
                            zombie_most,
                        });
                        continue;
                    }
                    if !crate::texture::committed(address as *const u8, 1) {
                        HEAP_TEXTURES_PARTLY[2].fetch_add(1, Ordering::Relaxed);
                    }
                    partly = Some(mapped);
                }
            }
            // A texture object the host renders to or writes holds the
            // host's own contents: nothing to bring up to date, and this
            // pass is no use of it (its host copy is made when something
            // uses it, and its slots then: `descriptor::make_waiting`).
            if let Some(View::Shader(object, _)) = &initial_view
                && crate::resource::buffer_bytes(*object as This).is_none()
                && !crate::resource::title_fills(*object as This)
            {
                queue_ops.push(crate::descriptor::host::TextureQueueOp::Done {
                    index,
                    write,
                    again: None,
                });
                continue;
            }
            let mut made_from_cached: Option<bool> = None;
            let mut is_made_from = || {
                *made_from_cached
                    .get_or_insert_with(|| handle.is_some_and(|h| host.texture_slot_made_from(index, h)))
            };
            if !room {
                let has_its_texture = reupload_when_full() && is_made_from();
                let swaps = !has_its_texture && swap_when_full() && {
                    static SWAPPED: std::sync::Mutex<(u64, u64)> = std::sync::Mutex::new((u64::MAX, 0));
                    let bytes = there.unwrap_or(0).max(1);
                    let mut s = SWAPPED.lock().unwrap_or_else(|e| e.into_inner());
                    if s.0 != frame {
                        *s = (frame, 0);
                    }
                    let ok = s.1 + bytes <= 32 << 20 && host.texture_slot_swaps(index, bytes);
                    if ok {
                        s.1 += bytes;
                    }
                    ok
                };
                let reduced = !has_its_texture && !swaps && {
                    const TEXTURE_2D_VIEW: u32 = 4;
                    let levels = crate::resource::pressure_levels();
                    match &initial_view {
                        Some(View::Placed(false, resource, desc))
                            if levels > 0 && resource[0] != 1 && desc[1] == TEXTURE_2D_VIEW && crate::resource::held_only() =>
                        {
                            static REDUCED: std::sync::Mutex<(u64, u64)> = std::sync::Mutex::new((u64::MAX, 0));
                            let bytes = (there.unwrap_or(0) >> (2 * levels)).max(1);
                            let mut s = REDUCED.lock().unwrap_or_else(|e| e.into_inner());
                            if s.0 != frame {
                                *s = (frame, 0);
                            }
                            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                            let ok = s.1 + bytes <= 48 << 20
                                && crate::resource::texture_at(address, resource)
                                    .is_some_and(|t| crate::resource::made_copy(t).is_none());
                            if ok {
                                s.1 += bytes;
                                crate::resource::reduce_levels(address, resource, levels);
                            }
                            ok
                        }
                        _ => false,
                    }
                };
                if !has_its_texture && !swaps && !reduced {
                    refused += 1;
                    crate::descriptor::host::TEX_HEALTH[4].fetch_add(1, Ordering::Relaxed);
                    // 挂起槽位不递增 `TextureQueue.writes`，本轮首次拒传推进脏代数即可，避免逐槽锁竞争。
                    if !marked_dirty {
                        TEXTURES_CLEAN_PASS
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .mark_dirty(frame, host_id);
                        marked_dirty = true;
                    }
                    let refused_cap = no_room_refused_limit(baking);
                    if full_card_pass() {
                        queue_ops.push(no_room_held_op(index, write, frame, most));
                        if refused >= refused_cap {
                            break;
                        }
                    } else if refused >= refused_cap {
                        break;
                    }
                    continue;
                }
                let n = HEAP_TEXTURES_REUPLOADED_FULL.fetch_add(1, Ordering::Relaxed) + 1;
                if n == 1 || n.is_multiple_of(500) {
                    tracing::info!(
                        so_far = n,
                        slot = index,
                        "a texture already on the card is brought up to date although the card has no room for new ones"
                    );
                }
            }
            if !crate::residency::admit_texture_pass(required) {
                served = false;
                break;
            }
            let shows_other = !baking
                && crate::resource::held_only()
                && handle.is_some_and(|h| host.texture_slot_shows_other(index, h));
            let was_made_from = !shows_other && !baking && is_made_from();
            let late = !shows_other
                && !baking
                && crate::descriptor::host::show_after()
                && handle.is_some()
                && !was_made_from;
            let view = if shows_other || late || (was_made_from && initial_view.is_some()) {
                initial_view
            } else {
                handle.and_then(|h| host.mirror(index, h, true))
            };
            let at_once = || {
                if late && let Some(h) = handle {
                    let _ = host.mirror(index, h, true);
                }
            };
            let placed = view.as_ref().and_then(crate::descriptor::host::placed_texture);
            let resource = match placed.as_ref().or(view.as_ref()) {
                Some(&View::Shader(resource, _)) => resource as This,
                _ => {
                    at_once();
                    queue_ops.push(crate::descriptor::host::TextureQueueOp::Done {
                        index,
                        write,
                        again: None,
                    });
                    continue;
                }
            };
            let copy = match crate::resource::host_resource_outcome(resource) {
                crate::resource::HostResourceOutcome::Made(copy) => copy,
                crate::resource::HostResourceOutcome::Deferred => {
                    HEAP_TEXTURES_DEFERRED.fetch_add(1, Ordering::Relaxed);
                    refused += 1;
                    queue_ops.push(deferred_queue_op(index, write, frame, most));
                    // `Deferred` 暂挂不递增 `TextureQueue.writes`，本轮首次暂挂推进脏代数避免并发线程误标干净。
                    if !marked_dirty {
                        TEXTURES_CLEAN_PASS
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .mark_dirty(frame, host_id);
                        marked_dirty = true;
                    }
                    if full_card_pass() && refused >= no_room_refused_limit(baking) {
                        break;
                    }
                    continue;
                }
                crate::resource::HostResourceOutcome::None => {
                    at_once();
                    queue_ops.push(crate::descriptor::host::TextureQueueOp::Done {
                        index,
                        write,
                        again: None,
                    });
                    continue;
                }
            };
            if copy.flags() & 0x7 != 0 {
                at_once();
                queue_ops.push(crate::descriptor::host::TextureQueueOp::Done {
                    index,
                    write,
                    again: None,
                });
                continue;
            }
            // 若本槽系突发期延迟指纹的 `texture::ahead` 复查，且后台拷贝仍在途中（`ahead == PENDING`），
            // 直接续排下次复查，避免重复挂接 `ahead::take` 或丢失复查链。
            if deferred_recheck && !crate::texture::ahead::there(resource) {
                let st = copy.ahead.load(Ordering::Acquire);
                if st != crate::texture::ahead::NONE && st != crate::texture::ahead::LISTED {
                    if let Some(checked) = initial_checked {
                        queue_ops.push(crate::descriptor::host::TextureQueueOp::Recheck {
                            index,
                            write,
                            due: frame + RECHECK_FRAMES[0],
                            checked,
                        });
                    }
                    continue;
                }
            }
            let tabled = crate::texture::is_staged(resource);
            let first = match (&placed, &view) {
                (Some(_), Some(View::Placed(_, _, desc))) => crate::resource::first_mip(desc),
                _ => 0,
            };
            let same = !tabled
                && pass_cache.check_unchanged(
                    resource as usize,
                    first,
                    baking,
                    changed_in_place,
                    partly.is_some(),
                    || crate::texture::unchanged(resource, first),
                );
            if same {
                HEAP_TEXTURES_SAME.fetch_add(1, Ordering::Relaxed);
                if shows_other && let Some(h) = handle {
                    if !copy.is_uploaded_on_gpu() && !crate::texture::ahead::there(resource) {
                        host.texture_slot_flip(list, index, h);
                    } else {
                        let _ = host.mirror(index, h, true);
                    }
                }
                if late && !copy.is_uploaded_on_gpu() && !crate::texture::ahead::there(resource) {
                    if let Some(h) = handle {
                        host.texture_slot_show_after(list, index, h);
                    }
                } else {
                    at_once();
                }
                let again = partly.map(|mapped| (frame + 1, mapped));
                let memory = if again.is_none() && heap_recheck() { crate::texture::title_span(resource, first) } else { None };
                let already_shown_same = !baking && !changed_in_place && !deferred_recheck && !shows_other && !late && was_made_from;
                match memory {
                    Some((at, len)) => schedule_recheck(&mut pass_cache, &mut queue_ops, at, len, already_shown_same, false, false),
                    None => queue_ops.push(crate::descriptor::host::TextureQueueOp::Done {
                        index,
                        write,
                        again,
                    }),
                }
                continue;
            }
            pass_cache.invalidate_unchanged(resource as usize);
            let ahead = if late && !tabled && copy.is_never_uploaded() {
                crate::texture::ahead::take(resource, first, there.filter(|_| partly.is_none()).unwrap_or(u64::MAX))
            } else {
                None
            };
            if let Some(ahead) = &ahead {
                use crate::texture::ahead::Taken;
                let (Taken::New(job) | Taken::Known(job)) = ahead;
                if let Some(h) = handle {
                    host.texture_slot_show_ahead(job, index, h);
                }
                if let Taken::New(job) = ahead {
                    crate::texture::ahead::send(job);
                }
            }
            let late = late && ahead.is_none();
            if let Some(view) = &view
                && ahead.is_none()
            {
                crate::texture::PICKING.set(Some(there.filter(|_| partly.is_none()).unwrap_or(u64::MAX)));
                let _ = crate::residency::take_staging_deferred();
                let _ = self.readable(list, sampled.kind, view);
                crate::texture::PICKING.set(None);
            }
            if ahead.is_none()
                && (crate::residency::take_staging_deferred() || crate::residency::upload_refused())
            {
                served = false;
                break;
            }
            {
                let (since, waited, away) = item_since;
                use crate::texlate::{Kind, note};
                note(if waited { Kind::Waited } else { Kind::Ready }, since);
                note(Kind::Noticed, away);
            }
            if shows_other && let Some(h) = handle {
                host.texture_slot_flip(list, index, h);
            }
            if late && let Some(h) = handle {
                host.texture_slot_show_after(list, index, h);
            }
            #[cfg(feature = "diagnostics")]
            if crate::book::on() && !copy.is_uploaded_on_gpu() {
                use windows::core::Interface;
                let raw = copy.texture.as_raw() as usize;
                let asked = crate::host::submissions();
                list.defer_host(move || {
                    let (started, finished) = crate::host::submissions();
                    crate::book::note(raw, || {
                        format!(
                            "; upload for slot {index} recorded at submissions {asked:?}, sent as submission {started} (finished {finished}) at {:.3} s",
                            crate::host::now_ms() as f64 / 1e3
                        )
                    });
                });
            }
            static GONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !GONE.load(Ordering::Relaxed)
                && let Some(why) = crate::descriptor::host::device_removed()
            {
                GONE.store(true, Ordering::Relaxed);
                let text: String = format!("{view:?}").chars().take(300).collect();
                tracing::error!(why, slot = index, "the host device went while textures picked by index were made ready; last: {text}");
                crate::host::log_removal_context();
                host.commit_texture_queue_ops(&queue_ops);
                TEXTURES_CLEAN_PASS
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .mark_dirty(frame, host_id);
                if !baking && on_time > 0 {
                    tex_gate.mark_non_bake_scanned(frame, host_id);
                }
                return;
            }
            let (bytes, whole, raw_memory) = if tabled {
                let (b, w) = crate::texture::staged(resource, there.is_none()).unwrap_or((0, true));
                (b, w, None)
            } else {
                crate::texture::take_staged_info(resource, there.is_none(), partly.is_none() && heap_recheck())
                    .unwrap_or((0, true, None))
            };
            let again = match partly {
                Some(mapped) => Some((frame + 1, mapped)),
                None => (!whole).then_some((frame + 120, 0)),
            };
            if again.is_some() {
                HEAP_TEXTURES_PARTLY[1].fetch_add(1, Ordering::Relaxed);
            }
            if tabled {
                HEAP_TEXTURES_TABLED.fetch_add(1, Ordering::Relaxed);
                queue_ops.push(crate::descriptor::host::TextureQueueOp::Done {
                    index,
                    write,
                    again,
                });
                continue;
            }
            let memory = if again.is_none() { raw_memory } else { None };
            SPENT.fetch_add(bytes, Ordering::Relaxed);
            since_asked += bytes;
            if room && since_asked >= 32 << 20 {
                since_asked = 0;
                room = crate::resource::room(crate::host::host().and_then(|h| h.video_memory()));
            }
            HEAP_TEXTURE_BYTES.fetch_add(bytes, Ordering::Relaxed);
            HEAP_TEXTURES.fetch_add(1, Ordering::Relaxed);
            uploaded_in_pass += 1;
            crate::phase2_prof::inc(crate::phase2_prof::c::HT_UPLOADED);
            match memory {
                Some((at, len)) => {
                    schedule_recheck(&mut pass_cache, &mut queue_ops, at, len, false, true, ahead.is_some())
                }
                None => queue_ops.push(crate::descriptor::host::TextureQueueOp::Done {
                    index,
                    write,
                    again,
                }),
            }
        }
        host.commit_texture_queue_ops(&queue_ops);
        if should_mark_non_bake_gate(baking, on_time, room) {
            let non_bake_backlog = is_non_bake_backlog(catchup, on_time, fresh_due);
            let full_bytes_cap = if non_bake_backlog {
                per_frame.saturating_mul(2)
            } else {
                per_frame
            };
            if should_grant_non_bake_remaining(
                room,
                is_early_pass,
                served,
                budget_truncated,
                fresh_due,
                remaining_ms,
                SPENT.load(Ordering::Relaxed),
                full_bytes_cap,
            ) {
                let frame_cap_ms = explicit_span_ms.unwrap_or(if non_bake_backlog {
                    BACKLOG_TEXTURE_STAGE_MS
                } else {
                    adaptive_non_bake_stage_ms(current_frame_ms, limited_ram)
                });
                let used_ms = began.elapsed().as_millis() as u64;
                let rem_ms = frame_cap_ms.saturating_sub(used_ms);
                tex_gate.mark_non_bake_remaining(frame, host_id, rem_ms);
            } else {
                tex_gate.mark_non_bake_scanned(frame, host_id);
            }
        }
        let (writes_after, noted_after) = host.texture_news();
        if baking && served {
            BAKE_SERVED.store(writes_after + 1, Ordering::Relaxed);
        }
        TEXTURES_CLEAN_PASS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .finish(CleanPassOutcome {
                frame,
                host_id,
                baking,
                served,
                refused,
                room,
                census_due: census[1],
                due_count: on_time,
                writes_before_due,
                writes_after,
                noted_after,
                dirty_gen_before,
            });
    }

    /// For the frame listing, after a dropped dispatch's line: its group
    /// counts and the compute root arguments it was recorded with (root
    /// constants as hex dwords, root views with the title buffer they
    /// point into). A program that does not translate has no bindings to
    /// list; these say which memory it would have read and written (the
    /// ray-tracing structure builder passes its buffers this way).
    #[cfg(feature = "diagnostics")]
    fn list_dropped_roots(&self, groups: [u32; 3]) {
        crate::capture::op(0, || {
            use std::fmt::Write;
            let [x, y, z] = groups;
            let mut text = format!("  its roots ({x}x{y}x{z}):");
            for (slot, root) in self.compute.iter().enumerate() {
                match root {
                    Root::None => {}
                    Root::Table(a) => {
                        let _ = write!(text, " {slot}=table {a:#x}");
                    }
                    Root::Constants(v) => {
                        let _ = write!(text, " {slot}=constants {:x?}", &v[..v.len().min(48)]);
                    }
                    Root::View(a) => {
                        let _ = write!(text, " {slot}=view {a:#x}");
                        match crate::shadow::extent(*a) {
                            Some((start, len)) => {
                                let _ = write!(text, " in buffer {start:#x}+{len:#x}");
                            }
                            None => text.push_str(" in no buffer"),
                        }
                    }
                }
            }
            text
        });
    }

    /// Runs a dispatch on the host.
    pub(crate) fn dispatch(&mut self, list: &HostList, x: u32, y: u32, z: u32, flags: u32) {
        self.recycled_clean = false;
        // It may write the arguments a window holds clamped.
        self.window = None;
        if crate::pipeline::is_skipped(self.pipeline as This) {
            inc_dropped();
            crate::pipeline::note_drop(self.pipeline as This);
            return;
        }
        // The ray-tracing structure builder's stages run all or none.
        if crate::pipeline::is_builder(self.pipeline as This) && !crate::pipeline::builder_runs() {
            inc_dropped();
            if crate::pipeline::drop_log_on() {
                crate::pipeline::note_why("a stage of the ray-tracing structure builder, which is off".to_owned());
            }
            #[cfg(feature = "diagnostics")]
            self.list_dropped_roots([x, y, z]);
            return;
        }
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            once!(
                pipeline = format_args!("{:#x}", self.pipeline),
                "a dispatch without a host pipeline dropped"
            );
            inc_dropped();
            crate::pipeline::note_drop(self.pipeline as This);
            #[cfg(feature = "diagnostics")]
            self.list_dropped_roots([x, y, z]);
            return;
        };
        if !p.compute {
            once!("a dispatch with a graphics pipeline");
            return;
        }
        if !self.bind(list, p, true) {
            inc_dropped();
            // A stage of the structure builder that cannot be bound is a
            // dropped stage: the others stop too.
            if crate::pipeline::is_builder(self.pipeline as This) {
                crate::pipeline::builder_rests("one of its dispatches could not be bound");
            }
            return;
        }
        #[cfg(feature = "diagnostics")]
        list.note_op(|| self.op_text(format!("dispatch {x}x{y}x{z}"), true));
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_builder(self.pipeline as This) {
            crate::capture::op(list as *const _ as usize, || format!("builder {}", p.name));
            self.list_dropped_roots([x, y, z]);
        }
        // Counted in threads: whole groups of them, and the program is told
        // how many of the last one run, where it asks (its `bind` set that to
        // all of them).
        let size = (flags & THREAD_DIMENSIONS != 0 && thread_dimensions())
            .then(|| p.stages.first().and_then(|s| s.translated().threads))
            .flatten();
        let threads = [x, y, z];
        let [x, y, z] = size.map_or(threads, |size| dispatch_groups(threads, size));
        if size.is_some() {
            if !crate::pipeline::is_builder(self.pipeline as This) {
                once!(pipeline = p.name, "a dispatch counted in threads that is not the structure builder's");
            }
            if let Some((param, word)) = compute_word(p, victory_shader::emit::USER_DISPATCH_THREADS_X) {
                if (param as usize) < 4 {
                    self.host_root_consts[1][param as usize].0 = 0;
                }
                self.root_arg_dirty[1] = u64::MAX;
                for ud in &mut self.stage_ud_cache[1] {
                    ud.valid = false;
                    ud.dirty = u64::MAX;
                }
                // SAFETY: an open list; the root signature has the word.
                unsafe { list.list.SetComputeRoot32BitConstant(param, threads[0], word) };
            }
        }
        // SAFETY: an open list with everything set.
        crate::phase2_prof::inc(crate::phase2_prof::c::COM_DISPATCH);
        unsafe { list.list.Dispatch(x, y, z) };
        self.buffers_written();
        inc_dispatched();
        if let Some(role) = p.stages.first().and_then(|s| s.shader.ambient)
            && crate::ambient::on()
            && self.ambient(list, p, role)
        {
            self.host_pipeline = 0;
            self.clear_host_roots(Some(1));
        }
        if p.stages.first().is_some_and(|s| s.shader.probe.is_some()) {
            self.light_probe(list, p, true);
        }
    }

    /// The stand-in for the indirect light after a dispatch of `p`
    /// (`crate::ambient`). Whether it recorded anything.
    fn ambient(&self, list: &HostList, p: &HostPipeline, role: crate::ambient::Role) -> bool {
        use crate::ambient::{AIR, ALPHA, DEPTH, LIGHT, RADIANCE, REFLECT, Role, Views};
        let Some(t) = p.stages.first().map(|s| s.translated()) else {
            return false;
        };
        let entry = |kind: ResourceType, at: (u8, u32)| self.table_view(t, true, kind, at);
        let at = match role {
            Role::Resolve => LIGHT,
            Role::Radiance => RADIANCE,
            Role::Air => AIR,
            Role::Alpha => ALPHA,
            Role::Reflect => REFLECT,
        };
        let Some((of, image)) = entry(ResourceType::Uav, at) else {
            once!(?role, "no stand-in for the indirect light: no output UAV");
            return false;
        };
        let depth = if role == Role::Resolve {
            // Only a view of the depth plane: another slot's view (the
            // stencil's) read as depth places every point wrong.
            let format = self.table_view_format(t, DEPTH);
            if format.is_some_and(|f| !crate::ambient::DEPTH_FORMATS.contains(&f)) {
                once!(?format, "no stand-in for the indirect light: the depth slot holds another view");
                return false;
            }
            let Some((seen, depth)) = entry(ResourceType::Srv, DEPTH) else {
                once!("no stand-in for the indirect light: no depth SRV");
                return false;
            };
            if (seen.Width, seen.Height) != (of.Width, of.Height) {
                once!("no stand-in for the indirect light: depth and output sizes differ");
                return false;
            }
            Some(depth)
        } else {
            // Radiance, Air and Reflect use only the output UAV. Binding it in
            // the unused depth parameter violates the root signature's SRV type.
            None
        };
        if role == Role::Reflect {
            // (Float RGB: R32G32B32A32, R16G16B16A16, R11G11B10.)
            let float = matches!(of.Format.0, 2 | 10 | 26);
            once!(format = of.Format.0, width = of.Width, height = of.Height, float, "missed reflection rays' image");
            if !float || of.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D {
                return false;
            }
            return crate::ambient::after(list, role, &Views {
                image,
                depth,
                size: [of.Width as u32, of.Height],
                slices: 1,
            });
        }
        // (R32_UINT holding R9G9B9E5; R11G11B10_FLOAT.)
        let format = if role == Role::Resolve { 42 } else { 26 };
        let volume = of.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        if of.Format.0 != format || volume != matches!(role, Role::Air | Role::Alpha) {
            once!(?role, format = of.Format.0, "no stand-in for the indirect light: another image");
            return false;
        }
        crate::ambient::after(list, role, &Views {
            image,
            depth,
            size: [of.Width as u32, of.Height],
            slices: u32::from(of.DepthOrArraySize),
        })
    }

    /// The format of the shader-resource view at `slot` of the current
    /// table, if it has a description of its own.
    fn table_view_format(&self, t: &crate::pipeline::Translated, (slot, offset): (u8, u32)) -> Option<u32> {
        t.used.iter().find(|u| {
            u.kind == ResourceType::Srv && u.root == RootType::Table && (u.slot, u.table_offset_dwords) == (slot, offset)
        })?;
        let Some(Root::Table(table)) = self.roots_ref(true).get(usize::from(slot)) else {
            return None;
        };
        match crate::descriptor::view(table + u64::from(offset) * 4)? {
            View::Shader(_, Some(desc)) => Some(desc[0]),
            _ => None,
        }
    }

    /// The view a shader of the bound pipeline reads through a table, at
    /// (root parameter, dwords into the table): its texture's or buffer's
    /// description and its place in the bound view heap. Tables made afresh
    /// for the draw are found where they were made (`ambient_tables`).
    fn table_view(
        &self,
        t: &crate::pipeline::Translated,
        compute: bool,
        kind: ResourceType,
        (slot, offset): (u8, u32),
    ) -> Option<(D3D12_RESOURCE_DESC, D3D12_GPU_DESCRIPTOR_HANDLE)> {
        let heap = (self.heaps[0] != 0).then(|| crate::descriptor::heap(self.heaps[0] as This).host()).flatten()?;
        t.used.iter().find(|u| {
            u.kind == kind && u.root == RootType::Table && (u.slot, u.table_offset_dwords) == (slot, offset)
        })?;
        let Some(Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
            return None;
        };
        let resource = match crate::descriptor::view(table + u64::from(offset) * 4)? {
            View::Shader(r, _) if kind == ResourceType::Srv => r,
            View::Unordered(r, ..) if kind == ResourceType::Uav => r,
            _ => return None,
        };
        let start = match self.ambient_tables.iter().find(|m| m.0 == slot) {
            Some(m) => m.1,
            None => self.user_value(compute, slot, RootType::Table, 0),
        };
        let host = crate::resource::host_resource(resource as This)?;
        // SAFETY: a live resource.
        let desc = unsafe { host.GetDesc() };
        Some((desc, heap.gpu_handle((start + offset * 4) / 32)))
    }

    /// The place in the bound view heap of the view a shader of the bound
    /// pipeline reads through a table at (root parameter, dwords into the
    /// table), whatever it views (buffers too).
    fn table_handle(
        &self,
        t: &crate::pipeline::Translated,
        compute: bool,
        kind: ResourceType,
        (slot, offset): (u8, u32),
    ) -> Option<D3D12_GPU_DESCRIPTOR_HANDLE> {
        let heap = (self.heaps[0] != 0).then(|| crate::descriptor::heap(self.heaps[0] as This).host()).flatten()?;
        t.used.iter().find(|u| {
            u.kind == kind && u.root == RootType::Table && (u.slot, u.table_offset_dwords) == (slot, offset)
        })?;
        let start = match self.ambient_tables.iter().find(|m| m.0 == slot) {
            Some(m) => m.1,
            None => self.user_value(compute, slot, RootType::Table, 0),
        };
        Some(heap.gpu_handle((start + offset * 4) / 32))
    }

    /// The light probe after a draw or dispatch (`crate::lightprobe`).
    fn light_probe(&mut self, list: &HostList, p: &HostPipeline, compute: bool) {
        use crate::lightprobe::{AVERAGE, BEFORE, LUX_IN, LUX_OUT, Role};
        let Some(stage) = p.stages.iter().find(|s| s.shader.probe.is_some()) else {
            return;
        };
        let t = stage.translated();
        let done = match (stage.shader.probe, compute) {
            (Some(Role::Exposure), false) => match (
                self.table_handle(t, false, ResourceType::Srv, AVERAGE),
                self.table_handle(t, false, ResourceType::Srv, BEFORE),
            ) {
                (Some(a), Some(b)) => crate::lightprobe::after_exposure(list, a, b),
                _ => {
                    once!("light probe: the exposure program's inputs are not where they were");
                    false
                }
            },
            (Some(Role::Lux), true) => match (
                self.table_handle(t, true, ResourceType::Srv, LUX_IN),
                self.table_handle(t, true, ResourceType::Uav, LUX_OUT),
            ) {
                (Some(a), Some(b)) => crate::lightprobe::after_lux(list, a, b),
                _ => {
                    once!("light probe: the lux program's views are not where they were");
                    false
                }
            },
            _ => false,
        };
        if done {
            self.host_pipeline = 0;
            self.clear_host_roots(Some(1));
        }
    }

    /// What a draw or dispatch runs, for the device-removed report
    /// (diagnostics): the pipeline, then per stage the user data it gets
    /// (with the view at that heap index, if one is), the host addresses
    /// of its root views and the views its tables name.
    #[cfg(feature = "diagnostics")]
    fn op_text(&self, kind: String, compute: bool) -> String {
        use std::fmt::Write;
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return kind;
        };
        let mut text = format!("{kind} {}", p.name);
        // What it draws into (a dispatch writes through its views below).
        if !compute {
            let described = |t: usize| {
                crate::resource::host_made(t as This).map(|r| {
                    // SAFETY: a live resource.
                    let d = unsafe { r.GetDesc() };
                    format!("{t:#x} {}x{} f{}", d.Width, d.Height, d.Format.0)
                })
            };
            let targets: Vec<String> = self.targets.iter().filter_map(|&t| described(t)).collect();
            let _ = write!(text, " targets {targets:?} depth {:?} state [{}]", described(self.depth), p.state);
            // The title's scissor and viewport at this draw (the first of
            // each): the title draws what it sees through a
            // portal (a window, from inside a room) under the portal's
            // rectangle, and the listing did not say which draws those are.
            if let Some(r) = self.scissors.first() {
                let _ = write!(text, " scissor [{} {} {} {}]", r.left, r.top, r.right, r.bottom);
            }
            if let Some(v) = self.viewports.first() {
                let _ = write!(
                    text,
                    " viewport [{} {} {} {} depth {}..{}]",
                    v.TopLeftX, v.TopLeftY, v.Width, v.Height, v.MinDepth, v.MaxDepth
                );
            }
        }
        let views = (self.heaps[0] != 0)
            .then(|| crate::descriptor::heap(self.heaps[0] as This).host())
            .flatten();
        for stage in &p.stages {
            let t = stage.translated();
            let _ = write!(text, " | {}:", stage.shader.hash);
            for u in &t.host.user_data {
                let v = match u.root {
                    RootType::Other(kind) => self.host_word(compute, kind, u.slot, u.dword, None),
                    _ => self.user_value(compute, u.slot, u.root, u.dword),
                };
                let _ = write!(text, " u{}={v:#x}", u.index);
                let index = if u.root == RootType::Table { v / 32 } else { v };
                if let Some(slot) = views.and_then(|h| h.describe_slot(index)) {
                    let _ = write!(text, " [heap {index}: {slot}]");
                }
            }
            for &(slot, _) in stage.root_cbvs.iter().chain(&stage.root_srvs).chain(&stage.root_uavs) {
                if let Some(Root::View(address)) = self.roots_ref(compute).get(usize::from(slot)) {
                    let host = crate::shadow::find(*address, 1)
                        .map(|s| (s.gpu(*address), s.left(*address)));
                    let _ = write!(text, " root{slot}={address:#x} host {host:#x?}");
                }
            }
        }
        let _ = write!(text, " tables {:?}", self.reads(compute));
        if !compute && !list_slots().is_empty() {
            text.push_str(&self.slots_text());
        }
        text
    }

    /// For the frame listing, after a draw whose shader `VICTORY_LIST_SLOTS`
    /// names: the heap slots it will pick textures from by index, and what
    /// the title and the host hold there (one `~slot` line each), with the
    /// words they were read from (`~raw` lines, to decode offline what is
    /// not decoded here).
    ///
    /// Where the slots are, for the title's character shaders
    /// (`PS_DeferredPedTexturedNC`, from their native code): in the small
    /// buffers and constants of the draw's own table (every word of those
    /// that names a texture view gets a line); in the material record, at
    /// the byte offset the draw's constants (table 1, dword 56) hold at
    /// 0x1c, of the buffer at table 0, dword 160; and in the record at the
    /// byte offset the second root constant holds of the buffer at table 0,
    /// dword 688. A word that is a small number by chance and names a
    /// texture gets a line too.
    #[cfg(feature = "diagnostics")]
    fn slots_text(&self) -> String {
        use std::fmt::Write;
        const MATERIALS: u32 = 160;
        const GLOBAL: u32 = 688;
        const DRAW_CONSTANTS: u32 = 56;
        let wanted = list_slots();
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return String::new();
        };
        let Some(stage) = p.stages.iter().find(|s| wanted.iter().any(|w| s.shader.hash.starts_with(w.as_str())))
        else {
            return String::new();
        };
        let Some(heap) = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())
        else {
            return String::new();
        };
        let t = stage.translated();
        let mut text = String::new();
        let entry = |slot: u8, dwords: u32| -> Option<View> {
            let Some(Root::Table(table)) = self.roots_ref(false).get(usize::from(slot)) else {
                return None;
            };
            crate::descriptor::view(table + u64::from(dwords) * 4)
        };
        let mut material = None;
        for u in t.used.iter().filter(|u| u.root == RootType::Table && u.kind != ResourceType::Sampler) {
            let label = format!("s{}+{}", u.slot, u.table_offset_dwords);
            let Some(view) = entry(u.slot, u.table_offset_dwords) else {
                let _ = write!(text, "\n    ~table {label} no view");
                continue;
            };
            let range = match &view {
                View::Constant(address, size) => Some((*address, u64::from(*size))),
                other => crate::descriptor::host::buffer_range(other),
            };
            match range {
                // A small buffer or constants: its words.
                Some((address, len)) if len <= 2048 => {
                    Self::slot_words(&mut text, heap, &label, address, len as usize);
                    if u.slot == 1 && u.table_offset_dwords == DRAW_CONSTANTS && len >= 0x20 {
                        let mut word = [0u8; 4];
                        if crate::host::read_into((address + 0x1c) as *const u8, &mut word) {
                            material = Some(u32::from_le_bytes(word));
                        }
                    }
                }
                Some(_) => {}
                // A texture read through the table: the title slot it sits in.
                None => {
                    let Some(Root::Table(table)) = self.roots_ref(false).get(usize::from(u.slot)) else {
                        continue;
                    };
                    match heap.index(table + u64::from(u.table_offset_dwords) * 4) {
                        Some(index) => text.push_str(&Self::slot_line(heap, &format!("table:{label}"), 0, index)),
                        None => {
                            let _ = write!(text, "\n    ~table {label} title=[{}]", view_state(Some(&view)));
                        }
                    }
                }
            }
        }
        let uses = |slot: u8, dwords: u32| {
            t.used.iter().any(|u| u.root == RootType::Table && u.slot == slot && u.table_offset_dwords == dwords)
        };
        if let Some(at) = material
            && uses(0, MATERIALS)
            && let Some((base, len)) = entry(0, MATERIALS).as_ref().and_then(crate::descriptor::host::buffer_range)
        {
            let at = u64::from(at);
            let _ = write!(text, "\n    ~material record at {at:#x} of the buffer at {base:#x} bytes {len}");
            if at + 64 <= len {
                Self::slot_words(&mut text, heap, "M", base + at, 64);
            }
            if at + 1936 + 512 <= len {
                Self::slot_words(&mut text, heap, "M+1936", base + at + 1936, 512);
            }
        }
        if uses(0, GLOBAL)
            && let Some(slot) = t.used.iter().find(|u| u.root == RootType::Constants).map(|u| u.slot)
            && let Some(Root::Constants(words)) = self.roots_ref(false).get(usize::from(slot))
            && let Some(&at) = words.get(1)
            && let Some((base, len)) = entry(0, GLOBAL).as_ref().and_then(crate::descriptor::host::buffer_range)
        {
            let at = u64::from(at);
            let _ = write!(text, "\n    ~root constants {words:08x?}: record at {at:#x} of the buffer at {base:#x} bytes {len}");
            if at + 64 <= len {
                Self::slot_words(&mut text, heap, "G", base + at, 64);
            }
        }
        text
    }

    /// Up to 512 bytes of title memory at `address` as hex words (a `~raw`
    /// line), and a `~slot` line for every word of them that names a
    /// texture view in `heap`.
    #[cfg(feature = "diagnostics")]
    fn slot_words(text: &mut String, heap: &crate::descriptor::Heap, label: &str, address: u64, len: usize) {
        use std::fmt::Write;
        let mut bytes = vec![0u8; len.min(512) & !3];
        if bytes.is_empty() || !crate::host::read_into(address as *const u8, &mut bytes) {
            let _ = write!(text, "\n    ~raw {label} at {address:#x} bytes {len}: unreadable");
            return;
        }
        let words: Vec<u32> =
            bytes.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect();
        let _ = write!(text, "\n    ~raw {label} at {address:#x} bytes {len}:");
        for w in &words {
            let _ = write!(text, " {w:08x}");
        }
        for (i, &index) in words.iter().enumerate() {
            let names = index != 0
                && heap
                    .handle(index)
                    .and_then(crate::descriptor::view)
                    .as_ref()
                    .is_some_and(crate::descriptor::host::is_texture_view);
            if names {
                text.push_str(&Self::slot_line(heap, label, i * 4, index));
            }
        }
    }

    /// One `~slot` line: where the slot number was read (`from`, byte
    /// `at`), what the title's heap holds in slot `index` with the state
    /// of that texture ([`view_state`]), what the host slot was made from,
    /// and what the queue of textures picked by index knows of it.
    #[cfg(feature = "diagnostics")]
    fn slot_line(heap: &crate::descriptor::Heap, from: &str, at: usize, index: u32) -> String {
        let title = heap.handle(index).and_then(crate::descriptor::view);
        let host: String = heap
            .host()
            .and_then(|h| h.describe_slot(index))
            .unwrap_or_else(|| "none".into())
            .chars()
            .take(90)
            .collect();
        let queue = match heap.host() {
            Some(h) => h.texture_slot_state(index, crate::frame::current()),
            None => "no host heap".into(),
        };
        format!(
            "\n    ~slot from={from}+{at:#x} slot={index} title=[{}] host=[{host}] queue=[{queue}]",
            view_state(title.as_ref())
        )
    }

    /// A mesh draw under `VICTORY_MESH_TEST=scissor` rasterises one pixel:
    /// the scissors before it (`on`), the title's after it.
    fn mesh_scissor(&self, list: &HostList, on: bool) {
        if mesh_test() != 2 {
            return;
        }
        if on {
            let one = RECT { left: 0, top: 0, right: 1, bottom: 1 };
            crate::draw::scissors(list, &vec![one; self.scissors.len().max(1)]);
        } else if !self.scissors.is_empty() {
            crate::draw::scissors(list, &self.scissors);
        }
    }

    /// Runs a mesh dispatch of `x` groups on the host (the title's mesh
    /// programs are one-dimensional).
    pub(crate) fn dispatch_mesh(&mut self, list: &HostList, x: u32) {
        self.recycled_clean = false;
        self.window = None;
        #[cfg(feature = "diagnostics")]
        self.trace("mesh", x, 0);
        let prepared = if mesh_test() != 1 && mesh_kept(self.pipeline) {
            self.prepare_for(list, false, true)
        } else {
            None
        };
        let ran = if let Some(p) = prepared {
            let raw_list = list.list.as_raw() as usize;
            if self.cached_list6.0 != raw_list {
                self.cached_list6 = (raw_list, list.list.cast::<ID3D12GraphicsCommandList6>().ok());
            }
            if self.cached_list6.1.is_some() {
                #[cfg(feature = "diagnostics")]
                list.note_op(|| self.op_text(format!("mesh {x}"), false));
                self.mesh_scissor(list, true);
                #[cfg(feature = "diagnostics")]
                list.ran_indirect(p.pso.as_raw() as usize, &p.name, crate::host::indirects::DIRECT, x, &self.user);
                // (The host takes 65,535 groups in a dimension: more is
                // undefined there.)
                if x > 65_535 {
                    once!(x, "a mesh dispatch of more groups than the host takes: cut");
                }
                if let Some(l6) = self.cached_list6.1.as_ref() {
                    // SAFETY: an open list with everything set.
                    unsafe { l6.DispatchMesh(x.min(65_535), 1, 1) };
                }
                self.drew(list, Some(p));
                self.mesh_scissor(list, false);
                inc_drawn();
                true
            } else {
                false
            }
        } else {
            false
        };
        if !ran {
            inc_dropped();
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
            #[cfg(not(feature = "diagnostics"))]
            crate::pipeline::note_drop(self.pipeline as This);
        }
    }

    /// The walls trace (`crate::host::walls_trace`): one log line per
    /// frame with the draws of its main pass (four or more colour targets)
    /// by scissor rectangle, and how often each of the title's culling
    /// programs was dispatched. The title clips what it draws
    /// through a window or door to that opening's rectangle while it holds
    /// the camera to be in a room (run 182, frame 1529: 1,386 draws under
    /// `531 0 1789 1337`); in a launch without the room's walls the same
    /// shot has no such rectangle (run 187, frame 1414). The line shows
    /// the frame in which that changes.
    fn walls_census(&self, p: &HostPipeline, compute: bool) {
        const CULL: [(&str, &str); 9] = [
            ("55679a0547649d0b", "tree"),
            ("89d08e561897d4e5", "tree_imposter"),
            ("9209777e8face9dd", "grass"),
            ("17af15c4015cb4b6", "prop"),
            ("fdd56d97a806bcca", "prop_nocull"),
            ("42f717f1b4d18e94", "simple"),
            ("1c4b3c0547e3e6fa", "slod"),
            ("9146291b38ea9ce1", "meshlet_args"),
            ("42683eebec081520", "depth_pyramid_cpu_occlusion"),
        ];
        type Census = (u64, std::collections::BTreeMap<[i32; 4], u32>, [u32; 9]);
        static CENSUS: std::sync::Mutex<Census> =
            std::sync::Mutex::new((u64::MAX, std::collections::BTreeMap::new(), [0; 9]));
        let frame = crate::frame::current();
        let mut census = CENSUS.lock().unwrap_or_else(|e| e.into_inner());
        if census.0 != frame {
            let draws: u32 = census.1.values().sum();
            if draws > 0 {
                let mut rects: Vec<([i32; 4], u32)> = census.1.iter().map(|(r, n)| (*r, *n)).collect();
                rects.sort_unstable_by_key(|r| std::cmp::Reverse(r.1));
                let scissors: Vec<String> = rects
                    .iter()
                    .take(5)
                    .map(|(r, n)| format!("{} {} {} {} x{n}", r[0], r[1], r[2], r[3]))
                    .collect();
                let counts = census.2;
                let culling: Vec<String> = CULL
                    .iter()
                    .zip(counts)
                    .filter(|(_, n)| *n > 0)
                    .map(|(c, n)| format!("{}={n}", c.1))
                    .collect();
                tracing::info!(
                    frame = census.0,
                    main_pass_draws = draws,
                    rectangles = rects.len(),
                    scissors = ?scissors,
                    culling = ?culling,
                    "walls trace: the frame's main pass by scissor rectangle, and its culling dispatches"
                );
            }
            census.0 = frame;
            census.1.clear();
            census.2 = [0; 9];
        }
        if compute {
            for (i, c) in CULL.iter().enumerate() {
                if p.stages.iter().any(|s| s.shader.hash.as_str() == c.0) {
                    census.2[i] += 1;
                }
            }
        } else if self.targets.iter().filter(|&&t| t != 0).count() >= 4 {
            let r = self.scissors.first().map_or([0; 4], |r| [r.left, r.top, r.right, r.bottom]);
            *census.1.entry(r).or_insert(0) += 1;
        }
    }

    fn roots_ref(&self, compute: bool) -> &Vec<Root> {
        if compute {
            &self.compute
        } else {
            &self.graphics
        }
    }

    #[inline]
    fn srv_readable_hit(
        &self,
        words: [u32; 3],
        tested_depth: usize,
        buf_epoch: u64,
        tex_epoch: u64,
    ) -> Option<(bool, bool, bool)> {
        let cache = self.srv_readable.as_ref()?;
        let slot = ((words[1] ^ words[2].wrapping_mul(0x9E37_79B1)) as usize) & 1023;
        let e = &cache[slot];
        if e.state_gen == self.reset_gen.0 && e.words == words {
            let ep_ok = if e.is_buffer {
                e.epoch == buf_epoch
            } else {
                e.epoch == tex_epoch && (!e.is_depth || e.tested_depth == tested_depth)
            };
            if ep_ok && crate::descriptor::is_view_live(words[1], words[2]) {
                return Some((e.depth_hit, e.is_buffer, e.is_depth));
            }
        }
        None
    }

    #[inline]
    fn note_srv_readable(
        &mut self,
        words: [u32; 3],
        tested_depth: usize,
        epoch: u64,
        is_buffer: bool,
        is_depth: bool,
        depth_hit: bool,
    ) {
        let state_gen = self.reset_gen.0;
        let cache = self
            .srv_readable
            .get_or_insert_with(|| vec![SrvReadableEntry::default(); 1024].into_boxed_slice());
        let slot = ((words[1] ^ words[2].wrapping_mul(0x9E37_79B1)) as usize) & 1023;
        let stored_depth = if is_depth { tested_depth } else { 0 };
        cache[slot] = SrvReadableEntry {
            state_gen,
            words,
            tested_depth: stored_depth,
            epoch,
            is_buffer,
            is_depth,
            depth_hit,
        };
    }

    #[inline]
    fn defer_scratch_cbv(
        &mut self,
        list: &HostList,
        heap_ptr: usize,
        host: &crate::descriptor::host::HostHeap,
        index: u32,
        address: u64,
        size: u32,
    ) {
        let _p2_cbv = crate::phase2_prof::span(crate::phase2_prof::t::DRAW_CBV_DEFER);
        crate::phase2_prof::inc(crate::phase2_prof::c::CBV_OK_COPY);
        crate::phase2_prof::inc_by(crate::phase2_prof::c::CBV_OK_COPY_BYTES, u64::from(size));
        let Some((buffer, gpu, to)) = list.scratch_held(u64::from(size)) else {
            host.make_null(index);
            return;
        };
        let slot = (heap_ptr, index);
        list.defer_constants(to, address as *const u8, size as usize, slot);
        let raw_ptr = buffer.as_raw() as usize;
        let base = if self.scratch_base.0 == raw_ptr {
            self.scratch_base.1
        } else {
            // SAFETY: live scratch upload buffer.
            let b = unsafe { buffer.GetGPUVirtualAddress() };
            self.scratch_base = (raw_ptr, b);
            b
        };
        host.constant_at_known_dynamic(
            index,
            &buffer,
            gpu,
            gpu.saturating_sub(base),
            size,
            |res| self.keep_dynamic_resource(res),
        );
    }

    /// 检查 `direct_ready_ring` 是否存在与 `want_key` 匹配的纯 SRV 表组，并逐槽重读客体描述符字与宿主槽活跃态：
    /// 指纹一致返回 `Some(depth_hit)` 放行整组快跳；标量键命中但字内容/活跃态失配时立即作废该环槽并返回 `None`。
    #[inline]
    fn try_hit_direct_ready(
        &mut self,
        group: &TableGroup,
        want_key: &DirectTableKey,
        index_of: impl Fn(u64) -> Option<u32>,
        is_live_made: impl Fn(u32, [u32; 3]) -> bool,
    ) -> Option<bool> {
        let hit_idx = self
            .direct_ready_ring
            .iter()
            .position(|e| e.key == *want_key)?;
        let hit = self.direct_ready_ring[hit_idx];
        if direct_group_fingerprint_with(group, want_key.table_addr, index_of, is_live_made)
            == Some(hit.words_hash)
        {
            return Some(hit.depth_hit);
        }
        // 原地覆写或宿主槽并发失活：立即作废该环槽，强制回退逐槽 `table_entry_resolved`。
        self.direct_ready_ring[hit_idx].key.state_gen = 0;
        None
    }

    fn table_entry_resolved(
        &mut self,
        list: &HostList,
        u: &UsedResource,
        compute: bool,
        pre: Option<(u64, &'static crate::descriptor::Heap, &'static crate::descriptor::host::HostHeap)>,
    ) -> (bool, Option<[u32; 3]>) {
        let (table, heap, host) = match pre {
            Some(resolved) => resolved,
            None => {
                let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
                    return (false, None);
                };
                let Some(heap) = self.heap_of(table) else {
                    return (false, None);
                };
                let Some(host) = heap.host() else {
                    return (false, None);
                };
                (table, heap, host)
            }
        };
        let handle = table + u64::from(u.table_offset_dwords) * 4;
        let Some(index) = heap.index(handle) else {
            return (false, None);
        };
        if u.kind == ResourceType::Srv {
            // SAFETY: `handle` lies inside the title's live descriptor heap.
            let words = unsafe { (handle as *const [u32; 3]).read_unaligned() };
            let tested = TESTED_DEPTH.get();
            let buf_ep = list.buf_epoch();
            let tex_ep = list.write_epoch();
            if words[0] == crate::descriptor::VIEW_TAG {
                let slot = (((handle >> 5)
                    ^ u64::from(words[1])
                    ^ u64::from(words[2]).wrapping_mul(0x9E37_79B1)) as usize)
                    & 1023;
                if let Some(cache) = self.direct_srv.as_ref() {
                    let e = &cache[slot];
                    if e.state_gen == self.reset_gen.0
                        && e.handle == handle
                        && e.words == words
                        && (if e.is_buffer {
                            e.epoch == buf_ep
                        } else {
                            e.epoch == tex_ep && (!e.is_depth || e.tested_depth == tested.0)
                        })
                        && host.is_quick_made(index, words)
                        && crate::descriptor::is_view_live(words[1], words[2])
                    {
                        if e.depth_hit {
                            TESTED_DEPTH.set((tested.0, true));
                        }
                        return (true, Some(words));
                    }
                }
                let Some(view) = crate::descriptor::view_words(words) else {
                    let _ = host.mirror(index, handle, true);
                    return (false, None);
                };
                let (depth, is_buffer, is_depth, tex_safe) = if let Some((hit, is_buf, is_dep)) =
                    self.srv_readable_hit(words, tested.0, buf_ep, tex_ep)
                {
                    if hit {
                        TESTED_DEPTH.set((tested.0, true));
                    }
                    (hit, is_buf, is_dep, true)
                } else {
                    TESTED_DEPTH.set((tested.0, false));
                    let (is_buf, is_dep, tex_safe) = self.readable(list, u.kind, &view);
                    let depth = TESTED_DEPTH.get().1;
                    TESTED_DEPTH.set((tested.0, tested.1 || depth));
                    if tex_safe {
                        let ep_side = if is_buf { list.buf_epoch() } else { list.write_epoch() };
                        self.note_srv_readable(words, tested.0, ep_side, is_buf, is_dep, depth);
                    }
                    (depth, is_buf, is_dep, tex_safe)
                };
                if !tex_safe {
                    // 未首传流式纹理且本次未能排入上传：严禁先 `host.mirror` 写入脏 SRV，
                    // 直接改走 `texture_slot_show_after` 维持/回退 `neutral` 并入队重试。
                    host.texture_slot_show_after(list, index, handle);
                    return (true, None);
                }
                if let Some(mirrored) = host.mirror(index, handle, true) {
                    // Up to date by this draw: not the texture pass's to make.
                    if crate::descriptor::host::is_texture_view(&mirrored) {
                        host.texture_slot_tabled(index, true);
                    } else {
                        host.slot_tabled(index);
                    }
                    let state_gen = self.reset_gen.0;
                    let cache = self
                        .direct_srv
                        .get_or_insert_with(|| vec![DirectSrvEntry::default(); 1024].into_boxed_slice());
                    let ep_stored = if is_buffer { list.buf_epoch() } else { list.write_epoch() };
                    cache[slot] = DirectSrvEntry {
                        state_gen,
                        handle,
                        words,
                        tested_depth: if is_depth { tested.0 } else { 0 },
                        epoch: ep_stored,
                        is_buffer,
                        is_depth,
                        depth_hit: depth,
                    };
                    // 确认 `host.mirror` 实际镜像的正是本轮 `words` 且视图仍存活，防并发覆写污染 `DirectTableReady` 指纹。
                    let verified = (host.is_quick_made(index, words)
                        && crate::descriptor::is_view_live(words[1], words[2]))
                    .then_some(words);
                    return (true, verified);
                }
                return (false, None);
            }
        }
        if let Some(view) = host.mirror(index, handle, true) {
            let _ = self.readable(list, u.kind, &view);
            // Up to date by this draw: not the texture pass's to make.
            if crate::descriptor::host::is_texture_view(&view) {
                host.texture_slot_tabled(index, true);
            } else {
                host.slot_tabled(index);
            }
            return (true, None);
        }
        (false, None)
    }

    /// 物化 `FreshTable` 的指定槽位子集（`populate_mask = Some(mask)`）或全量 `0..n`（`None`）：
    /// 供 `FreshTable` miss 与跨 PSO 惰性补槽共享，统一走 `ListViews`/`cbv_ring`/`CopyBatch` 与
    /// `mirror_listed_after_batch` 批量镜像。
    /// `prep_uav == false`（HIT 惰性补槽）时仅物化描述符、处理 CBV/静态 SRV 与纹理镜像，
    /// 将 UAV 与 `selected` 的 `readable` 留给紧随其后的 HIT 路径单次执行。
    #[allow(clippy::too_many_arguments)]
    fn populate_fresh_slots(
        &mut self,
        list: &HostList,
        host: &crate::descriptor::host::HostHeap,
        heap_ptr: usize,
        table: u64,
        title_first: Option<u32>,
        cur_frame: u64,
        first: u32,
        n: u32,
        group: &TableGroup,
        selected: &[u32],
        populate_mask: Option<SlotMask>,
        read_cached: &dyn Fn(u32, u64) -> [u32; 3],
        buf_ep_before: u64,
        tex_ep_before: u64,
        prep_uav: bool,
    ) -> PopulateAcc {
        let list_views = crate::descriptor::host::list_views();
        let mut copy_batch = crate::descriptor::host::CopyBatch::new();
        let port_cbv_on = crate::port_cbv::on();
        let recording_id = list.recording_id();
        let depth_before = TESTED_DEPTH.get();
        TESTED_DEPTH.set((depth_before.0, false));
        let mut acc = PopulateAcc { uavs_ok: true, ..PopulateAcc::default() };
        let mut neutral_overrides: Few<(u32, [u32; 3]), 4> = Few::default();

        let run_fallback = |this: &mut Self,
                            k: u32,
                            index: u32,
                            words: [u32; 3],
                            used_kind: Option<ResourceType>,
                            is_selected: bool,
                            acc: &mut PopulateAcc| {
            match crate::descriptor::view_from_words(words) {
                Some(View::Constant(address, size)) => {
                    crate::phase2_prof::inc(crate::phase2_prof::c::CBV_SEEN_FALLBACK);
                    if !crate::port_cbv::on() {
                        crate::phase2_prof::inc(crate::phase2_prof::c::CBV_FAIL_PORT_OFF);
                    } else if !crate::port_cbv::in_place_on() {
                        crate::phase2_prof::inc(crate::phase2_prof::c::CBV_FAIL_PLACE_OFF);
                    }
                    if crate::port_cbv::in_place_on() {
                        let smode = crate::port_cbv::shadow_mode();
                        let matched = match crate::shadow::find(address, u64::from(size)) {
                            None => {
                                crate::phase2_prof::inc(crate::phase2_prof::c::CBV_FAIL_FIND_NONE);
                                None
                            }
                            Some(s) => {
                                let ok = if s.in_place() {
                                    true
                                } else if smode == 0 {
                                    crate::phase2_prof::inc(crate::phase2_prof::c::CBV_FAIL_NOT_INPLACE_SM0);
                                    false
                                } else if !s.carded() {
                                    crate::phase2_prof::inc(crate::phase2_prof::c::CBV_FAIL_NOT_CARDED);
                                    false
                                } else if smode == 1 {
                                    true
                                } else if s.is_gpu_written_in(address, u64::from(size)) {
                                    crate::phase2_prof::inc(crate::phase2_prof::c::CBV_FAIL_GPU_WRITTEN);
                                    false
                                } else {
                                    true
                                };
                                ok.then_some(s)
                            }
                        };
                        match matched {
                            Some(shadow) => {
                                let gpu = shadow.gpu(address);
                                let offset = shadow.offset(address);
                                let width = shadow.width();
                                if host.constant_raw_at_known_dynamic(
                                    index,
                                    &shadow.buffer,
                                    gpu,
                                    offset,
                                    width,
                                    size,
                                    |res| this.keep_dynamic_resource(res),
                                ) {
                                    if shadow.in_place() {
                                        crate::phase2_prof::inc(crate::phase2_prof::c::CBV_OK_PLACE);
                                        crate::port_cbv::in_place(size);
                                    } else {
                                        crate::phase2_prof::inc(crate::phase2_prof::c::CBV_OK_SHADOW);
                                        crate::phase2_prof::inc_by(
                                            crate::phase2_prof::c::CBV_OK_SHADOW_BYTES,
                                            u64::from(size),
                                        );
                                        this.refresh_cbv_pages(list, &shadow, address, size);
                                        crate::port_cbv::shadow_direct(size);
                                    }
                                    return;
                                }
                                crate::phase2_prof::inc(crate::phase2_prof::c::CBV_FAIL_UNALIGNED);
                                crate::port_cbv::copied(false);
                            }
                            None => crate::port_cbv::copied(true),
                        }
                    }
                    this.defer_scratch_cbv(list, heap_ptr, host, index, address, size);
                }
                Some(view) => {
                    {
                        let _p2_mk = crate::phase2_prof::span(crate::phase2_prof::t::TBL_MAKE_AT);
                        host.make_at_dynamic(index, &view, |res| this.keep_dynamic_resource(res));
                    }
                    let eff_kind = if prep_uav {
                        if let Some(k) = used_kind {
                            Some(k)
                        } else if is_selected {
                            view_kind(&view)
                        } else {
                            None
                        }
                    } else if used_kind == Some(ResourceType::Srv) {
                        Some(ResourceType::Srv)
                    } else {
                        None
                    };
                    if let Some(kind) = eff_kind {
                        let prev = TESTED_DEPTH.get().1;
                        TESTED_DEPTH.set((depth_before.0, false));
                        let out = this.readable_and_cache(list, kind, [0; 3], &view);
                        let hit = TESTED_DEPTH.get().1;
                        TESTED_DEPTH.set((depth_before.0, prev || hit));
                        if !out.tex_safe {
                            host.make_neutral_dynamic(index, &view, |res| this.keep_dynamic_resource(res));
                            acc.has_unuploaded_tex = true;
                        }
                        if hit && used_kind.is_some() {
                            acc.static_depth_hit = true;
                        }
                        if out.tex_safe && used_kind == Some(ResourceType::Srv) && group.srv_mask.contains(k) {
                            if out.is_buffer {
                                acc.buf_srv_ready_mask.set(k);
                            } else {
                                if out.is_depth {
                                    acc.has_depth_tex = true;
                                }
                                acc.tex_srv_ready_mask.set(k);
                                if hit {
                                    acc.tex_srv_depth_mask.set(k);
                                }
                            }
                        }
                        if kind == ResourceType::Uav {
                            if used_kind.is_some() {
                                if let Some(a) = out.uav {
                                    acc.collected_uavs.push(a);
                                } else {
                                    acc.uavs_ok = false;
                                }
                            } else if is_selected {
                                acc.selected_uav_ran = true;
                            }
                        }
                    }
                    let is_tex = crate::descriptor::host::is_texture_view(&view);
                    if is_tex {
                        if k < SlotMask::CAP {
                            acc.tex_mask.set(k);
                        } else {
                            acc.tex_high.push(k);
                        }
                    }
                    let used_for_tex = used_kind.is_some() || is_selected;
                    if let Some(title) = title_first
                        && is_tex
                    {
                        host.texture_slot_tabled_in(title + k, used_for_tex, cur_frame);
                        if used_for_tex {
                            host.mirror_after(list, title + k, table + u64::from(k) * 32);
                        }
                    }
                }
                None => {
                    {
                        let _p2_mk = crate::phase2_prof::span(crate::phase2_prof::t::TBL_MAKE_AT);
                        host.make_null(index);
                    }
                    if let Some(uk) = used_kind {
                        once!(group.slot, "a table entry without a view");
                        if uk == ResourceType::Uav {
                            acc.uavs_ok = false;
                        } else if uk == ResourceType::Srv && group.srv_mask.contains(k) {
                            acc.buf_srv_ready_mask.set(k);
                        }
                    }
                }
            }
        };

        // 整表循环外单次借用跨帧 `LIST_VIEWS`，分两遍执行：
        // Pass 1 单次表级 `DRAW_LISTED` span 集中入批；Pass 2 按精确槽序处理后置准备与批量纹理镜像。
        crate::descriptor::host::with_list_views(list_views, |views| {
            if let Some(v) = views {
                let can_fast_epoch = !prep_uav || (!group.has_uav && selected.is_empty());
                let pass1_buf_epoch = if can_fast_epoch { buf_ep_before } else { u64::MAX };
                let pass1_tex_epoch = if can_fast_epoch { tex_ep_before } else { u64::MAX };
                let wgen = GPU_WRITE_GEN.get() as usize;
                LISTED_POST.with_borrow_mut(|post| {
                    post.clear();
                    {
                        let _p2_li = crate::phase2_prof::span(crate::phase2_prof::t::DRAW_LISTED);
                        let mut handle_slot = |k: u32| {
                            let index = first + k;
                            let words = read_cached(k, u64::from(k) * 32);
                            if !port_cbv_on
                                && let Some((address, size)) = crate::descriptor::inline_constant(words)
                            {
                                post.push(SlotPost::InlineConstant { index, address, size });
                                return;
                            }
                            let used_kind = group.entry(k).map(|u| u.kind);
                            let is_selected = used_kind.is_none() && selected.binary_search(&k).is_ok();
                            let p1_kind = if prep_uav {
                                used_kind
                            } else if used_kind == Some(ResourceType::Srv) {
                                Some(ResourceType::Srv)
                            } else {
                                None
                            };
                            let p1_selected = prep_uav && is_selected;
                            if words[0] == crate::descriptor::VIEW_TAG {
                                match host.make_listed_slot(
                                    v,
                                    words,
                                    index,
                                    recording_id,
                                    pass1_buf_epoch,
                                    pass1_tex_epoch,
                                    depth_before.0,
                                    wgen,
                                    p1_kind,
                                    p1_selected,
                                    &mut copy_batch,
                                    |res| self.keep_dynamic_resource(res),
                                ) {
                                    crate::descriptor::host::ListedOutcome::Hit {
                                        slot_idx,
                                        listed,
                                        resolved,
                                    } => {
                                        if listed.cbv_direct == 1 {
                                            crate::phase2_prof::inc(crate::phase2_prof::c::CBV_SEEN_IN_PLACE);
                                            crate::phase2_prof::inc(crate::phase2_prof::c::CBV_OK_PLACE);
                                            crate::port_cbv::in_place(listed.cbv_size);
                                            return;
                                        }
                                        if listed.texture {
                                            if k < SlotMask::CAP {
                                                acc.tex_mask.set(k);
                                            } else {
                                                acc.tex_high.push(k);
                                            }
                                        }
                                        if listed.cbv_direct == 0
                                            && can_fast_epoch
                                            && listed.kind != Some(victory_shader::native::ResourceType::Cbv)
                                        {
                                            let eff_kind = if p1_kind.is_some() {
                                                p1_kind
                                            } else if p1_selected {
                                                listed.kind
                                            } else {
                                                None
                                            };
                                            let srv_ready_hit = eff_kind == Some(ResourceType::Srv)
                                                && listed.ready.0 == recording_id
                                                && if listed.is_buffer {
                                                    listed.ready.1 == pass1_buf_epoch
                                                } else {
                                                    let want_d = if listed.is_depth { depth_before.0 } else { 0 };
                                                    listed.ready.1 == pass1_tex_epoch
                                                        && listed.ready.2 == want_d
                                                };
                                            let tex_used = used_kind.is_some() || is_selected;
                                            // Pass-1 纹理无锁快路径：绕过 `listed.tabled` 单地址环抖动，
                                            // 直接核验 `host.is_tabled_read` + `host.is_quick_made`。
                                            let tabled_ok = !listed.texture
                                                || title_first.is_none_or(|tf| {
                                                    if tex_used {
                                                        (listed.tabled == Some((cur_frame, heap_ptr, tf + k, true))
                                                            || host.is_tabled_read(tf + k, cur_frame))
                                                            && host.is_quick_made(tf + k, words)
                                                    } else {
                                                        listed.tabled == Some((cur_frame, heap_ptr, tf + k, false))
                                                            || host.is_tabled_marked(tf + k, cur_frame)
                                                    }
                                                });
                                            if pass1_can_skip_post(
                                                listed.cbv_direct,
                                                can_fast_epoch,
                                                listed.kind,
                                                eff_kind,
                                                srv_ready_hit,
                                                tabled_ok,
                                            ) {
                                                if srv_ready_hit {
                                                    if listed.ready.3 {
                                                        TESTED_DEPTH.set((depth_before.0, true));
                                                        if used_kind.is_some() {
                                                            acc.static_depth_hit = true;
                                                        }
                                                    }
                                                    if used_kind == Some(ResourceType::Srv)
                                                        && group.srv_mask.contains(k)
                                                    {
                                                        if listed.is_buffer {
                                                            acc.buf_srv_ready_mask.set(k);
                                                        } else {
                                                            if listed.is_depth {
                                                                acc.has_depth_tex = true;
                                                            }
                                                            acc.tex_srv_ready_mask.set(k);
                                                            if listed.ready.3 {
                                                                acc.tex_srv_depth_mask.set(k);
                                                            }
                                                        }
                                                    }
                                                }
                                                return;
                                            }
                                        }
                                        post.push(SlotPost::ListedHit {
                                            k,
                                            slot_idx,
                                            words,
                                            listed,
                                            resolved,
                                            used_kind,
                                            is_selected,
                                        });
                                    }
                                    crate::descriptor::host::ListedOutcome::ConstantCopy {
                                        address,
                                        size,
                                        shadow_absent,
                                    } => {
                                        post.push(SlotPost::ConstantCopy {
                                            index,
                                            address,
                                            size,
                                            shadow_absent,
                                        });
                                    }
                                    crate::descriptor::host::ListedOutcome::Fallback => {
                                        post.push(SlotPost::Fallback {
                                            k,
                                            index,
                                            words,
                                            used_kind,
                                            is_selected,
                                        });
                                    }
                                }
                            } else {
                                post.push(SlotPost::Fallback {
                                    k,
                                    index,
                                    words,
                                    used_kind,
                                    is_selected,
                                });
                            }
                        };
                        match populate_mask {
                            Some(mask) => mask.for_each(&mut handle_slot),
                            None => {
                                for k in 0..n {
                                    handle_slot(k);
                                }
                            }
                        }
                    }

                    let mut mirror_batch: Few<crate::descriptor::host::MirrorListedItem, 16> =
                        Few::default();
                    for item in post.drain(..) {
                        match item {
                            SlotPost::ListedHit {
                                k,
                                slot_idx,
                                words,
                                mut listed,
                                resolved,
                                used_kind,
                                is_selected,
                            } => {
                                if listed.cbv_direct == 2 {
                                    crate::phase2_prof::inc(crate::phase2_prof::c::CBV_SEEN_SHADOW_DIRECT);
                                    crate::phase2_prof::inc(crate::phase2_prof::c::CBV_OK_SHADOW);
                                    crate::phase2_prof::inc_by(
                                        crate::phase2_prof::c::CBV_OK_SHADOW_BYTES,
                                        u64::from(listed.cbv_size),
                                    );
                                    let buf_ep = list.buf_epoch();
                                    let wgen_now = GPU_WRITE_GEN.get() as usize;
                                    if listed.ready.0 != recording_id
                                        || listed.ready.1 != buf_ep
                                        || listed.ready.2 != wgen_now
                                    {
                                        let resolved_buf =
                                            resolved.or_else(|| v.upgrade_resolved_at(slot_idx, words));
                                        let refreshed = if let Some(crate::descriptor::host::ResolvedUse::Buffer {
                                            shadow: sh,
                                            address,
                                            len,
                                        }) = resolved_buf
                                        {
                                            self.refresh_cbv_pages(list, &sh, address, len as u32);
                                            true
                                        } else if let Some(view) = crate::descriptor::view_words(words)
                                            && let Some((sh, address, len)) =
                                                crate::descriptor::host::buffer_copy(&view)
                                        {
                                            self.refresh_cbv_pages(list, &sh, address, len as u32);
                                            true
                                        } else {
                                            false
                                        };
                                        if refreshed {
                                            listed.ready = (recording_id, buf_ep, wgen_now, false);
                                            v.update_listed_at(slot_idx, words, listed);
                                        }
                                    }
                                    crate::port_cbv::shadow_direct(listed.cbv_size);
                                    continue;
                                }
                                if listed.kind == Some(victory_shader::native::ResourceType::Cbv) {
                                    crate::phase2_prof::inc(crate::phase2_prof::c::CBV_SEEN_LISTED_COPY);
                                }
                                let kind = if prep_uav {
                                    if used_kind.is_some() {
                                        used_kind
                                    } else if is_selected {
                                        listed.kind
                                    } else {
                                        None
                                    }
                                } else if used_kind == Some(ResourceType::Srv) {
                                    Some(ResourceType::Srv)
                                } else {
                                    None
                                };
                                let was = (listed.ready, listed.tabled);
                                if let Some(kind) = kind {
                                    if kind == ResourceType::Srv {
                                        let cur_buf_ep = list.buf_epoch();
                                        let cur_tex_ep = list.write_epoch();
                                        let want_depth = if listed.is_depth { depth_before.0 } else { 0 };
                                        let cur_ep = if listed.is_buffer { cur_buf_ep } else { cur_tex_ep };
                                        let srv_hit = if listed.ready.0 == recording_id
                                            && listed.ready.1 == cur_ep
                                            && listed.ready.2 == want_depth
                                        {
                                            if listed.ready.3 {
                                                TESTED_DEPTH.set((depth_before.0, true));
                                                if used_kind.is_some() {
                                                    acc.static_depth_hit = true;
                                                }
                                            }
                                            Some(listed.ready.3)
                                        } else if let Some((hit, _, _)) = self.srv_readable_hit(
                                            words,
                                            depth_before.0,
                                            cur_buf_ep,
                                            cur_tex_ep,
                                        ) {
                                            if hit {
                                                TESTED_DEPTH.set((depth_before.0, true));
                                                if used_kind.is_some() {
                                                    acc.static_depth_hit = true;
                                                }
                                            }
                                            listed.ready = (recording_id, cur_ep, want_depth, hit);
                                            Some(hit)
                                        } else if let Some(target) = resolved.as_ref() {
                                            let prev = TESTED_DEPTH.get().1;
                                            TESTED_DEPTH.set((depth_before.0, false));
                                            let (_, tex_safe) = self.readable_resolved_use(list, kind, target);
                                            let hit = TESTED_DEPTH.get().1;
                                            TESTED_DEPTH.set((depth_before.0, prev || hit));
                                            if hit && used_kind.is_some() {
                                                acc.static_depth_hit = true;
                                            }
                                            if tex_safe {
                                                let ep_after = if listed.is_buffer {
                                                    list.buf_epoch()
                                                } else {
                                                    list.write_epoch()
                                                };
                                                listed.ready = (recording_id, ep_after, want_depth, hit);
                                                self.note_srv_readable(
                                                    words,
                                                    depth_before.0,
                                                    ep_after,
                                                    listed.is_buffer,
                                                    listed.is_depth,
                                                    hit,
                                                );
                                                Some(hit)
                                            } else {
                                                neutral_overrides.push((first + k, words));
                                                acc.has_unuploaded_tex = true;
                                                None
                                            }
                                        } else if let Some(target) = v.upgrade_resolved_at(slot_idx, words) {
                                            let prev = TESTED_DEPTH.get().1;
                                            TESTED_DEPTH.set((depth_before.0, false));
                                            let (_, tex_safe) = self.readable_resolved_use(list, kind, &target);
                                            let hit = TESTED_DEPTH.get().1;
                                            TESTED_DEPTH.set((depth_before.0, prev || hit));
                                            if hit && used_kind.is_some() {
                                                acc.static_depth_hit = true;
                                            }
                                            if tex_safe {
                                                let ep_after = if listed.is_buffer {
                                                    list.buf_epoch()
                                                } else {
                                                    list.write_epoch()
                                                };
                                                listed.ready = (recording_id, ep_after, want_depth, hit);
                                                self.note_srv_readable(
                                                    words,
                                                    depth_before.0,
                                                    ep_after,
                                                    listed.is_buffer,
                                                    listed.is_depth,
                                                    hit,
                                                );
                                                Some(hit)
                                            } else {
                                                neutral_overrides.push((first + k, words));
                                                acc.has_unuploaded_tex = true;
                                                None
                                            }
                                        } else if let Some(view) = crate::descriptor::view_words(words) {
                                            let prev = TESTED_DEPTH.get().1;
                                            TESTED_DEPTH.set((depth_before.0, false));
                                            let (is_buf, is_dep, tex_safe) = self.readable(list, kind, &view);
                                            let hit = TESTED_DEPTH.get().1;
                                            TESTED_DEPTH.set((depth_before.0, prev || hit));
                                            if hit && used_kind.is_some() {
                                                acc.static_depth_hit = true;
                                            }
                                            if tex_safe {
                                                let ep_after = if is_buf {
                                                    list.buf_epoch()
                                                } else {
                                                    list.write_epoch()
                                                };
                                                let wd = if is_dep { depth_before.0 } else { 0 };
                                                listed.ready = (recording_id, ep_after, wd, hit);
                                                self.note_srv_readable(
                                                    words,
                                                    depth_before.0,
                                                    ep_after,
                                                    is_buf,
                                                    is_dep,
                                                    hit,
                                                );
                                                Some(hit)
                                            } else {
                                                neutral_overrides.push((first + k, words));
                                                acc.has_unuploaded_tex = true;
                                                None
                                            }
                                        } else {
                                            None
                                        };
                                        if let Some(hit) = srv_hit
                                            && used_kind == Some(ResourceType::Srv)
                                            && group.srv_mask.contains(k)
                                        {
                                            if listed.is_buffer {
                                                acc.buf_srv_ready_mask.set(k);
                                            } else {
                                                if listed.is_depth {
                                                    acc.has_depth_tex = true;
                                                }
                                                acc.tex_srv_ready_mask.set(k);
                                                if hit {
                                                    acc.tex_srv_depth_mask.set(k);
                                                }
                                            }
                                        }
                                    } else if let Some(target) = resolved.as_ref() {
                                        if let (Some(act), _) = self.readable_resolved_use(list, kind, target) {
                                            if kind == ResourceType::Uav {
                                                if used_kind.is_some() {
                                                    acc.collected_uavs.push(act);
                                                } else if is_selected {
                                                    acc.selected_uav_ran = true;
                                                }
                                            }
                                        } else if kind == ResourceType::Uav {
                                            if used_kind.is_some() {
                                                acc.uavs_ok = false;
                                            } else if is_selected {
                                                acc.selected_uav_ran = true;
                                            }
                                        }
                                    } else if kind == ResourceType::Uav {
                                        if used_kind.is_some() {
                                            acc.uavs_ok = false;
                                        } else if is_selected {
                                            acc.selected_uav_ran = true;
                                        }
                                    }
                                }
                                let tex_used = used_kind.is_some() || is_selected;
                                if let Some(title) = title_first
                                    && listed.texture
                                {
                                    let tabled_key = (cur_frame, heap_ptr, title + k, tex_used);
                                    let already_tabled = if tex_used {
                                        (listed.tabled == Some(tabled_key)
                                            || host.is_tabled_read(title + k, cur_frame))
                                            && host.is_quick_made(title + k, words)
                                    } else {
                                        listed.tabled == Some(tabled_key)
                                            || host.is_tabled_marked(title + k, cur_frame)
                                    };
                                    if !already_tabled {
                                        listed.tabled = Some(tabled_key);
                                        host.texture_slot_tabled_in(title + k, tex_used, cur_frame);
                                        if tex_used && !host.is_quick_made(title + k, words) {
                                            mirror_batch.push(
                                                crate::descriptor::host::MirrorListedItem {
                                                    index: title + k,
                                                    handle: table + u64::from(k) * 32,
                                                    words,
                                                    slot_idx: Some(slot_idx),
                                                },
                                            );
                                        }
                                    }
                                }
                                if was != (listed.ready, listed.tabled) {
                                    v.update_listed_at(slot_idx, words, listed);
                                }
                            }
                            SlotPost::InlineConstant { index, address, size } => {
                                crate::phase2_prof::inc(crate::phase2_prof::c::CBV_SEEN_FALLBACK);
                                crate::phase2_prof::inc(crate::phase2_prof::c::CBV_FAIL_PORT_OFF);
                                self.defer_scratch_cbv(list, heap_ptr, host, index, address, size);
                            }
                            SlotPost::ConstantCopy { index, address, size, shadow_absent } => {
                                crate::phase2_prof::inc(crate::phase2_prof::c::CBV_SEEN_FALLBACK);
                                if crate::port_cbv::in_place_on() {
                                    crate::port_cbv::copied(shadow_absent);
                                }
                                self.defer_scratch_cbv(list, heap_ptr, host, index, address, size);
                            }
                            SlotPost::Fallback { k, index, words, used_kind, is_selected } => {
                                run_fallback(self, k, index, words, used_kind, is_selected, &mut acc);
                            }
                        }
                    }
                    if !mirror_batch.is_empty() {
                        let _p2_ma = crate::phase2_prof::span(crate::phase2_prof::t::TBL_MIR_AFTER);
                        host.mirror_listed_after_batch(list, v, &mirror_batch);
                    }
                });
            } else {
                let mut run_one = |k: u32| {
                    let index = first + k;
                    let words = read_cached(k, u64::from(k) * 32);
                    if !port_cbv_on
                        && let Some((address, size)) = crate::descriptor::inline_constant(words)
                    {
                        crate::phase2_prof::inc(crate::phase2_prof::c::CBV_SEEN_FALLBACK);
                        crate::phase2_prof::inc(crate::phase2_prof::c::CBV_FAIL_PORT_OFF);
                        self.defer_scratch_cbv(list, heap_ptr, host, index, address, size);
                        return;
                    }
                    let used_kind = group.entry(k).map(|u| u.kind);
                    let is_selected = used_kind.is_none() && selected.binary_search(&k).is_ok();
                    run_fallback(self, k, index, words, used_kind, is_selected, &mut acc);
                };
                match populate_mask {
                    Some(mask) => mask.for_each(&mut run_one),
                    None => {
                        for k in 0..n {
                            run_one(k);
                        }
                    }
                }
            }
        });
        {
            let _p2_fl = crate::phase2_prof::span(crate::phase2_prof::t::TBL_FLUSH);
            host.flush_copy_batch(&mut copy_batch);
        }
        // 对未完成首传且本次 `upload_from` 未能排入上传的动态纹理槽位，在批拷贝落槽后覆写安全 `neutral`，
        // 绝不污染 `ListViews` 长期缓存，同时严防脏回收显存暴露给着色器。
        for &(slot_index, words) in neutral_overrides.iter() {
            host.make_neutral_dynamic_words(slot_index, words, |res| {
                self.keep_dynamic_resource(res);
            });
        }
        let table_depth = TESTED_DEPTH.get().1;
        TESTED_DEPTH.set((depth_before.0, depth_before.1 || table_depth));
        acc
    }

    /// The descriptors a shader reads through tables. Tables holding a
    /// constant buffer are made afresh for the draw in dynamic slots, with
    /// the constant data copied to upload memory when the list is
    /// submitted: the host wants constant buffers 256-byte aligned, the
    /// console only 16. Returns those tables' new byte offsets by root
    /// parameter; the other tables' slots are made from the title's.
    ///
    /// Within a list, the same table holding the same descriptors is made
    /// once: its constant data is copied at submission either way, and the
    /// big tables the world binds would otherwise take hundreds of slots per
    /// draw, wrapping the dynamic slots onto lists not yet submitted.
    /// 放置式描述符堆允许标题直接 CPU 字节写入而绕过描述符 API，禁止启用按块版本号跳哈希的 `fresh_addr_cache`。
    #[inline]
    const fn can_use_fresh_addr_cache(is_placed: bool) -> bool {
        !is_placed
    }

    /// 写入/更新 `fresh_addr_cache` 环形缓存条目（`block_snap` 须在哈希扫描之前采样，零 TOCTOU）。
    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn record_fresh_addr(
        &mut self,
        state_gen: u64,
        rec_id: u64,
        buf_epoch: u64,
        write_epoch: u64,
        table_gen: u64,
        heap_ptr: usize,
        table: u64,
        n: u32,
        block_snap: (u32, u8, [u64; 5]),
        key: FreshTableKey,
    ) {
        let entry = FreshAddrEntry {
            state_gen,
            rec_id,
            buf_epoch,
            write_epoch,
            table_gen,
            heap_ptr,
            table,
            n,
            first_block: block_snap.0,
            block_count: block_snap.1,
            block_vers: block_snap.2,
            key,
        };
        let idx = self
            .fresh_addr_cache
            .iter()
            .position(|e| {
                e.state_gen == state_gen
                    && e.rec_id == rec_id
                    && e.heap_ptr == heap_ptr
                    && e.table == table
                    && e.n == n
            })
            .unwrap_or_else(|| {
                let i = (self.fresh_addr_next as usize) & 15;
                self.fresh_addr_next = self.fresh_addr_next.wrapping_add(1);
                i
            });
        self.fresh_addr_cache[idx] = entry;
    }

    /// 查找与当前 `(state_gen, rec_id, buf_epoch, write_epoch, table_gen, heap_ptr, table, n)` 及
    /// 64 槽块版本号完全一致且 `fresh_tables` 已完备的快跳条目，命中时直接跳过 `0..n` 读与 128 位哈希。
    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn lookup_fresh_addr(
        &self,
        state_gen: u64,
        rec_id: u64,
        buf_epoch: u64,
        write_epoch: u64,
        table_gen: u64,
        heap_ptr: usize,
        table: u64,
        n: u32,
        block_snap: (u32, u8, [u64; 5]),
        lazy_eligible: bool,
        want_mask: SlotMask,
    ) -> Option<FreshTableKey> {
        let (b0, bcnt, bvers) = block_snap;
        let len = usize::from(bcnt);
        for e in &self.fresh_addr_cache {
            if e.state_gen == state_gen
                && e.rec_id == rec_id
                && e.buf_epoch == buf_epoch
                && e.write_epoch == write_epoch
                && e.table_gen == table_gen
                && e.heap_ptr == heap_ptr
                && e.table == table
                && e.n == n
                && e.first_block == b0
                && e.block_count == bcnt
                && e.block_vers[..len] == bvers[..len]
            {
                if let Some(known) = self.fresh_tables.get(&e.key)
                    && known.seen_table(table)
                    && (known.populated_all
                        || (lazy_eligible && want_mask.and_not(known.populated_mask).is_empty()))
                {
                    return Some(e.key);
                }
                return None;
            }
        }
        None
    }

    pub(crate) fn tables(
        &mut self,
        list: &HostList,
        plan: &TablePlan,
        compute: bool,
    ) -> Few<(u8, u32), 16> {
        self.recycled_clean = false;
        let _p2_tbl = crate::phase2_prof::span(crate::phase2_prof::t::DRAW_TABLES_TOTAL);
        let mut fresh = [0u64; 4];
        let mut resolved_groups: [Option<(
            u64,
            &'static crate::descriptor::Heap,
            &'static crate::descriptor::host::HostHeap,
        )>; 16] = [None; 16];
        let selected_slot = |mask: &[u64; 4], slot: u8| mask[usize::from(slot / 64)] & (1u64 << (slot % 64)) != 0;
        for (gi, group) in plan.groups.iter().enumerate() {
            let slot = group.slot;
            let needs_snapshot = if group.has_cbv {
                true
            } else if let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot))
                && let Some(heap) = self.heap_of(table)
                && let Some(host) = heap.host()
            {
                // 同步缓存直读与快照组的 `(table, heap, host)`，把 `heap_of` 彻底外提到 `plan.direct` 循环之外。
                if gi < resolved_groups.len() {
                    resolved_groups[gi] = Some((table, heap, host));
                }
                group.needs_snapshot(heap, host.count(), table)
            } else {
                false
            };
            if needs_snapshot {
                fresh[usize::from(slot / 64)] |= 1u64 << (slot % 64);
            }
        }
        if !plan.direct.is_empty() {
            let _p2_tdir = crate::phase2_prof::span(crate::phase2_prof::t::TBL_DIRECT);
            let plan_ptr = std::ptr::from_ref(plan) as usize;
            let rec_id = list.recording_id();
            let state_gen = self.reset_gen.0;
            let tested_depth = TESTED_DEPTH.get().0;
            let buf_ep_before = list.buf_epoch();
            let tex_ep_before = list.write_epoch();
            let table_gen = self.direct_table_gen;
            let wgen_before = GPU_WRITE_GEN.get();
            let can_ring = ready_once();
            let mut group_skipped = 0u32;
            let mut group_need_run = 0u32;
            let mut plan_had_direct_uav = false;
            let mut group_all_ok = [true; 16];
            let mut group_depth_hit = [false; 16];
            let mut any_run = false;

            for (gi, group) in plan.groups.iter().enumerate() {
                if selected_slot(&fresh, group.slot) {
                    continue;
                }
                if !group.all_srv {
                    plan_had_direct_uav = true;
                }
                if gi < 16 {
                    if can_ring
                        && group.all_srv
                        && !group.entries.is_empty()
                        && let Some((table_addr, heap, host)) = resolved_groups[gi]
                    {
                        let want_key = DirectTableKey {
                            state_gen,
                            rec_id,
                            plan_ptr,
                            table_addr,
                            buf_epoch: buf_ep_before,
                            write_epoch: tex_ep_before,
                            tested_depth,
                            table_gen,
                            gpu_write_gen: wgen_before,
                            slot: group.slot,
                            compute,
                        };
                        if let Some(depth_hit) = self.try_hit_direct_ready(
                            group,
                            &want_key,
                            |handle| heap.index(handle),
                            |index, words| {
                                host.is_quick_made(index, words)
                                    && crate::descriptor::is_view_live(words[1], words[2])
                            },
                        ) {
                            if depth_hit {
                                TESTED_DEPTH.set((tested_depth, true));
                            }
                            group_skipped |= 1u32 << gi;
                            continue;
                        }
                    }
                    group_need_run |= 1u32 << gi;
                }
                any_run = true;
            }

            if any_run {
                let mut group_hashes = [RecordHash::default(); 16];
                let mut group_hash_ok = [true; 16];
                for &(g, e) in &plan.direct {
                    if g < 16 && (group_skipped & (1u32 << g)) != 0 {
                        continue;
                    }
                    let group = &plan.groups[g];
                    if selected_slot(&fresh, group.slot) {
                        continue;
                    }
                    let prev_depth = TESTED_DEPTH.get().1;
                    TESTED_DEPTH.set((tested_depth, false));
                    let pre = resolved_groups.get(g).copied().flatten();
                    let (ok, verified_words) =
                        self.table_entry_resolved(list, &group.entries[e], compute, pre);
                    let entry_hit = TESTED_DEPTH.get().1;
                    TESTED_DEPTH.set((tested_depth, prev_depth || entry_hit));
                    if g < 16 {
                        if !ok {
                            group_all_ok[g] = false;
                        }
                        if let Some(w) = verified_words {
                            group_hashes[g].add(w);
                        } else {
                            group_hash_ok[g] = false;
                        }
                        if entry_hit {
                            group_depth_hit[g] = true;
                        }
                    }
                }
                if can_ring
                    && !plan_had_direct_uav
                    && list.buf_epoch() == buf_ep_before
                    && GPU_WRITE_GEN.get() == wgen_before
                {
                    let final_tex_ep = list.write_epoch();
                    let mut m = group_need_run;
                    while m != 0 {
                        let gi = m.trailing_zeros() as usize;
                        m &= m - 1;
                        let group = &plan.groups[gi];
                        if group.all_srv
                            && !group.entries.is_empty()
                            && group_all_ok[gi]
                            && group_hash_ok[gi]
                            && let Some((table_addr, _, _)) = resolved_groups[gi]
                        {
                            let key = DirectTableKey {
                                state_gen,
                                rec_id,
                                plan_ptr,
                                table_addr,
                                buf_epoch: buf_ep_before,
                                write_epoch: final_tex_ep,
                                tested_depth,
                                table_gen,
                                gpu_write_gen: wgen_before,
                                slot: group.slot,
                                compute,
                            };
                            let idx = self
                                .direct_ready_ring
                                .iter()
                                .position(|e| {
                                    e.key.state_gen == state_gen
                                        && e.key.rec_id == rec_id
                                        && e.key.compute == compute
                                        && e.key.plan_ptr == plan_ptr
                                        && e.key.slot == group.slot
                                        && e.key.table_addr == table_addr
                                })
                                .unwrap_or_else(|| {
                                    let i = (self.direct_ready_next as usize) & 15;
                                    self.direct_ready_next = self.direct_ready_next.wrapping_add(1);
                                    i
                                });
                            self.direct_ready_ring[idx] = DirectTableReady {
                                key,
                                words_hash: (group_hashes[gi].0, group_hashes[gi].1),
                                depth_hit: group_depth_hit[gi],
                            };
                        }
                    }
                }
            }
        }
        let mut made = Few::default();
        for (gi, group) in plan.groups.iter().enumerate() {
            let slot = group.slot;
            if !selected_slot(&fresh, slot) {
                continue;
            }
            let (table, heap, host) = if let Some(cached) = resolved_groups.get(gi).copied().flatten() {
                if cached.1.samplers() || !(cached.0 - cached.1.start).is_multiple_of(32) {
                    continue;
                }
                cached
            } else {
                let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
                    continue;
                };
                let Some(heap) = self.heap_of(table) else {
                    continue;
                };
                if heap.samplers() || !(table - heap.start).is_multiple_of(32) {
                    continue;
                }
                let Some(host) = heap.host() else {
                    continue;
                };
                (table, heap, host)
            };
            let entries = &group.entries;
            let mut selected: Few<u32, 16> = Few::default();
            for index in &group.indexed {
                let constant = self.user_value(
                    compute,
                    index.constant_slot,
                    RootType::Constants,
                    index.constant_dword,
                );
                // The shader adds i32 byte offsets and shifts by 5.
                let slot_idx = index.byte_offset.wrapping_add(constant << index.shift) / 32;
                if !selected.contains(&slot_idx) {
                    selected.push(slot_idx);
                }
            }
            if selected.len() > 1 {
                selected.sort_unstable();
            }
            let n = (group.max_dword / 8).max(selected.last().copied().unwrap_or(0)) + 1;
            let last = table.checked_add(u64::from(n - 1) * 32);
            if n > crate::descriptor::host::DYNAMIC
                || last.and_then(|handle| heap.index(handle)).is_none()
            {
                once!(slot, n, "fresh descriptor table exceeds the available span");
                continue;
            }
            // 按内容 128 位指纹 `(heap_ptr, n, h0, h1)` 跨 PSO 共享同一客体表；128 槽栈缓存覆盖全局大表 0（`n = 87`）。
            // 若 64 槽分块版本号与 epoch 未变且 `fresh_tables` 已完备，则直接跳过 `0..n` 跨行读与 128 位哈希。
            let heap_ptr = std::ptr::from_ref(heap) as usize;
            let lazy_eligible = n <= SlotMask::CAP
                && !group.has_high_used
                && selected.iter().all(|&k| k < SlotMask::CAP);
            let mut want_mask = group.used_mask;
            if lazy_eligible {
                for &k in selected.iter() {
                    want_mask.set(k);
                }
            }
            let title_first_snap = heap.index(table).filter(|tf| tf + n <= host.count());
            // 仅对非放置式描述符堆启用 `fresh_addr_cache`；放置式堆允许标题 CPU 字节直写绕过描述符 API，
            // 须走原本 `0..n` 读槽与 128 位内容哈希，防止同列表跨 draw 陈旧命中。
            let block_snap = if Self::can_use_fresh_addr_cache(heap.is_placed()) {
                title_first_snap.and_then(|tf| host.read_slot_block_vers(tf, n))
            } else {
                None
            };
            let addr_state_gen = self.reset_gen.0;
            let addr_rec_id = list.recording_id();
            let addr_buf_ep = list.buf_epoch();
            let addr_tex_ep = list.write_epoch();
            let addr_table_gen = self.direct_table_gen;
            let fast_addr_key = block_snap.and_then(|bs| {
                self.lookup_fresh_addr(
                    addr_state_gen,
                    addr_rec_id,
                    addr_buf_ep,
                    addr_tex_ep,
                    addr_table_gen,
                    heap_ptr,
                    table,
                    n,
                    bs,
                    lazy_eligible,
                    want_mask,
                )
            });
            const CACHED_CAP: usize = 128;
            let mut cached_words = [const { std::mem::MaybeUninit::<[u32; 3]>::uninit() }; CACHED_CAP];
            let (key, cached_len): (FreshTableKey, usize) = if let Some(hit_key) = fast_addr_key {
                (hit_key, 0)
            } else {
                let _p2_thash = crate::phase2_prof::span(crate::phase2_prof::t::TBL_HASH);
                let mut h = RecordHash::default();
                for k in 0..n {
                    let at = table + u64::from(k) * 32;
                    // SAFETY: a descriptor slot in title memory.
                    let w = unsafe { (at as *const [u32; 3]).read_unaligned() };
                    if (k as usize) < CACHED_CAP {
                        cached_words[k as usize].write(w);
                    }
                    h.add(w);
                }
                ((heap_ptr, n, h.0, h.1), (n as usize).min(CACHED_CAP))
            };
            let read_cached = |k: u32, byte_off: u64| -> [u32; 3] {
                if (k as usize) < cached_len && byte_off == u64::from(k) * 32 {
                    // SAFETY: 上方哈希循环已完整初始化 `0..cached_len` 的每个槽位。
                    unsafe { cached_words[k as usize].assume_init() }
                } else {
                    // SAFETY: a descriptor slot in title memory.
                    unsafe { ((table + byte_off) as *const [u32; 3]).read_unaligned() }
                }
            };
            let plan_ptr = std::ptr::from_ref(plan) as usize;
            let plan_slot = (plan_ptr, slot);
            let reader = (plan_ptr, slot, plan.direct.len(), TESTED_DEPTH.get().0);

            // 若命中 `fresh_tables`，先检查是否需为新 PSO 惰性补齐尚未物化的槽位（`want_mask & !populated_mask`）。
            let lazy_fill_req = if let Some(known) = self.fresh_tables.get(&key) {
                if known.populated_all {
                    Some((known.first, None))
                } else if lazy_eligible {
                    let missing = want_mask.and_not(known.populated_mask);
                    Some((known.first, (!missing.is_empty()).then_some((missing, false))))
                } else {
                    let missing = SlotMask::from_range(n).and_not(known.populated_mask);
                    Some((known.first, (!missing.is_empty()).then_some((missing, true))))
                }
            } else {
                None
            };
            if let Some((first, need_fill)) = lazy_fill_req {
                let _p2_fhit = crate::phase2_prof::span(crate::phase2_prof::t::TBL_FRESH_HIT);
                crate::phase2_prof::inc(crate::phase2_prof::c::CBV_FRESH_HIT);
                let mut drop_fresh_entry = false;
                if let Some((missing, promote_all)) = need_fill {
                    let title_first = heap.index(table).filter(|tf| tf + n <= host.count());
                    let cur_frame = crate::frame::current();
                    if let Some(title) = title_first {
                        missing.for_each_run(|run_start, run_len| {
                            host.slots_tabled(title + run_start, run_len, cur_frame);
                        });
                    }
                    let buf_ep_before = list.buf_epoch();
                    let tex_ep_before = list.write_epoch();
                    let fill_depth = TESTED_DEPTH.get().0;
                    let fill_acc = self.populate_fresh_slots(
                        list,
                        host,
                        heap_ptr,
                        table,
                        title_first,
                        cur_frame,
                        first,
                        n,
                        group,
                        &selected,
                        Some(missing),
                        &read_cached,
                        buf_ep_before,
                        tex_ep_before,
                        false,
                    );
                    if fill_acc.has_unuploaded_tex {
                        drop_fresh_entry = true;
                    }
                    if let Some(known) = self.fresh_tables.get_mut(&key) {
                        known.populated_mask.or_assign(missing);
                        if promote_all {
                            known.populated_all = true;
                        }
                        known.tex_mask.or_assign(fill_acc.tex_mask);
                        if !fill_acc.tex_high.is_empty() {
                            let cold = known.cold_mut();
                            for k in fill_acc.tex_high {
                                if !cold.tex_high.contains(&k) {
                                    cold.tex_high.push(k);
                                }
                            }
                        }
                        if ready_once() {
                            let buf_ep_after = list.buf_epoch();
                            let tex_ep_after = list.write_epoch();
                            known.commit_buf_srv(
                                buf_ep_before,
                                buf_ep_after,
                                fill_acc.selected_uav_ran,
                                fill_acc.buf_srv_ready_mask,
                            );
                            known.commit_tex_srv(
                                tex_ep_before,
                                tex_ep_after,
                                fill_depth,
                                fill_acc.selected_uav_ran,
                                fill_acc.tex_srv_ready_mask,
                                fill_acc.tex_srv_depth_mask,
                                fill_acc.has_depth_tex,
                            );
                        }
                    }
                }
                let known = self.fresh_tables.get_mut(&key).expect("fresh_tables hit exists");
                // 内容命中新标题表址时，同步标记新标题槽位为 tabled 并批量镜像纹理槽。
                if !known.seen_table(table) {
                    if let Some(title) = heap.index(table).filter(|tf| tf + n <= host.count()) {
                        let frame = crate::frame::current();
                        if n <= 64 {
                            host.slots_tabled(title, n, frame);
                        } else if lazy_eligible {
                            want_mask.for_each_run(|run_start, run_len| {
                                host.slots_tabled(title + run_start, run_len, frame);
                            });
                        } else if !group.has_high_used {
                            group.used_mask.for_each_run(|run_start, run_len| {
                                host.slots_tabled(title + run_start, run_len, frame);
                            });
                            for &k in selected.iter() {
                                host.slots_tabled(title + k, 1, frame);
                            }
                        } else {
                            for u in entries {
                                host.slots_tabled(title + u.table_offset_dwords / 8, 1, frame);
                            }
                        }
                        let mut need_mirror: Few<crate::descriptor::host::MirrorListedItem, 16> =
                            Few::default();
                        let mut collect_tex = |k: u32| {
                            let used_tex = group.entry(k).is_some() || selected.binary_search(&k).is_ok();
                            host.texture_slot_tabled_in(title + k, used_tex, frame);
                            if used_tex {
                                let w = read_cached(k, u64::from(k) * 32);
                                if fresh_table_needs_mirror_after(
                                    true,
                                    host.is_quick_texture_ready(title + k, w),
                                ) {
                                    need_mirror.push(crate::descriptor::host::MirrorListedItem {
                                        index: title + k,
                                        handle: table + u64::from(k) * 32,
                                        words: w,
                                        slot_idx: None,
                                    });
                                }
                            }
                        };
                        known.tex_mask.for_each(&mut collect_tex);
                        if let Some(cold) = known.cold.as_deref() {
                            for &k in &cold.tex_high {
                                collect_tex(k);
                            }
                        }
                        if !need_mirror.is_empty() {
                            let list_views = crate::descriptor::host::list_views();
                            crate::descriptor::host::with_list_views(list_views, |views| {
                                if let Some(v) = views.as_deref() {
                                    let mut listed_items: Few<crate::descriptor::host::MirrorListedItem, 16> =
                                        Few::default();
                                    for it in need_mirror.iter() {
                                        if it.words[0] == crate::descriptor::VIEW_TAG {
                                            listed_items.push(crate::descriptor::host::MirrorListedItem {
                                                index: it.index,
                                                handle: it.handle,
                                                words: it.words,
                                                slot_idx: None,
                                            });
                                        } else {
                                            host.mirror_after(list, it.index, it.handle);
                                        }
                                    }
                                    if !listed_items.is_empty() {
                                        host.mirror_listed_after_batch(list, v, &listed_items);
                                    }
                                } else {
                                    for it in need_mirror.iter() {
                                        host.mirror_after(list, it.index, it.handle);
                                    }
                                }
                            });
                        }
                    }
                    known.note_table(table);
                }
                let cur_buf_ep = list.buf_epoch();
                let cur_tex_ep = list.write_epoch();
                let depth_before = TESTED_DEPTH.get();
                // 256 槽分离代数快速路径：
                // - 缓冲 SRV 仅校验 `buf_epoch`（免纹理状态变更/深度翻转误失效）；
                // - 非深度纹理 SRV 仅校验 `write_epoch`（免深度翻转误失效）；
                // - 深度纹理 SRV 同时校验 `(write_epoch, tested_depth)`。
                let fast_uav_ok = !group.has_uav
                    || known
                        .cold
                        .as_deref()
                        .is_some_and(|c| c.uav_plan == plan_slot && c.uavs.is_some());
                let (eff_ready, eff_depth) =
                    known.effective_srv_ready(cur_buf_ep, cur_tex_ep, depth_before.0);
                let static_srv_fast = if !group.has_high_srv {
                    known.srv_mask_ready(cur_buf_ep, cur_tex_ep, depth_before.0, group.srv_mask, false)
                } else {
                    known.high_srv_ready(cur_buf_ep, cur_tex_ep, reader)
                };
                let mut static_fast_done = false;
                if ready_once()
                    && fast_uav_ok
                    && let Some(depth) = static_srv_fast
                {
                    let mut uav_ok = true;
                    if group.has_uav
                        && let Some(uavs) = known.cold.as_deref().and_then(|c| c.uavs.as_deref())
                    {
                        for act in uavs {
                            match act {
                                UavAction::Buffer { shadow, address, len } => {
                                    if let Some(sh) = shadow.upgrade()
                                        && !sh.is_invalidated()
                                    {
                                        replay_buffer_uav(list, &sh, *address, *len);
                                    } else {
                                        uav_ok = false;
                                        break;
                                    }
                                }
                                UavAction::Texture(res) => replay_texture_uav(list, *res),
                            }
                        }
                    }
                    if uav_ok {
                        if depth {
                            TESTED_DEPTH.set((depth_before.0, true));
                        }
                        static_fast_done = true;
                    }
                }
                let has_cached_plan = known
                    .cold
                    .as_deref()
                    .is_some_and(|c| c.has_static_plan(plan_slot));
                let delta_srv = if !static_fast_done
                    && ready_once()
                    && !group.has_uav
                    && !group.has_high_srv
                    && (!eff_ready.is_empty() || !has_cached_plan)
                {
                    let delta = group.srv_mask.and_not(eff_ready);
                    let prev_depth_hit = group.srv_mask.intersect(eff_ready).intersects(eff_depth);
                    Some((delta, prev_depth_hit))
                } else {
                    None
                };
                let was_ep_stale =
                    known.buf_srv_epoch != cur_buf_ep || known.tex_srv_epoch != cur_tex_ep;
                let mut cached_static = if !static_fast_done && delta_srv.is_none() {
                    known.take_static_plan(plan_slot)
                } else {
                    None
                };
                if static_fast_done {
                    if !selected.is_empty() {
                        for &k in selected.iter() {
                            if group.entry(k).is_some() {
                                continue;
                            }
                            if !group.has_uav
                                && eff_ready.contains(k)
                                && list.buf_epoch() == cur_buf_ep
                                && list.write_epoch() == cur_tex_ep
                            {
                                if eff_depth.contains(k) {
                                    TESTED_DEPTH.set((depth_before.0, true));
                                }
                                continue;
                            }
                            let w = read_cached(k, u64::from(k) * 32);
                            if w[0] == crate::descriptor::VIEW_TAG
                                && let Some((hit, _, _)) = self.srv_readable_hit(
                                    w,
                                    depth_before.0,
                                    list.buf_epoch(),
                                    list.write_epoch(),
                                )
                            {
                                if hit {
                                    TESTED_DEPTH.set((depth_before.0, true));
                                }
                                continue;
                            }
                            if let Some(view) = crate::descriptor::view_words(w)
                                && let Some(kind) = view_kind(&view)
                            {
                                if kind == ResourceType::Srv && w[0] == crate::descriptor::VIEW_TAG {
                                    let prev = TESTED_DEPTH.get().1;
                                    TESTED_DEPTH.set((depth_before.0, false));
                                    let (is_buf, is_dep, tex_safe) = self.readable(list, kind, &view);
                                    let hit = TESTED_DEPTH.get().1;
                                    TESTED_DEPTH.set((depth_before.0, prev || hit));
                                    if tex_safe {
                                        let ep_side = if is_buf { list.buf_epoch() } else { list.write_epoch() };
                                        self.note_srv_readable(w, depth_before.0, ep_side, is_buf, is_dep, hit);
                                    } else {
                                        host.make_neutral_dynamic(first + k, &view, |res| {
                                            self.keep_dynamic_resource(res);
                                        });
                                        drop_fresh_entry = true;
                                    }
                                } else {
                                    let (_, _, tex_safe) = self.readable(list, kind, &view);
                                    if !tex_safe {
                                        host.make_neutral_dynamic(first + k, &view, |res| {
                                            self.keep_dynamic_resource(res);
                                        });
                                        drop_fresh_entry = true;
                                    }
                                }
                            }
                        }
                    }
                    if drop_fresh_entry {
                        self.fresh_tables.remove(&key);
                    } else if fast_addr_key.is_none()
                        && let Some(bs) = block_snap
                    {
                        self.record_fresh_addr(
                            addr_state_gen,
                            addr_rec_id,
                            list.buf_epoch(),
                            list.write_epoch(),
                            self.direct_table_gen,
                            heap_ptr,
                            table,
                            n,
                            bs,
                            key,
                        );
                    }
                    made.push((slot, first * 32));
                    continue;
                }
                if let Some((delta_mask, prev_depth_hit)) = delta_srv {
                    let mut delta_depth_hit = prev_depth_hit;
                    let mut add_buf_ready = SlotMask::empty();
                    let mut add_tex_ready = SlotMask::empty();
                    let mut add_tex_depth = SlotMask::empty();
                    let mut add_has_depth_tex = false;
                    let mut buf_ep_ok = true;
                    let mut tex_ep_ok = true;
                    delta_mask.for_each(|k| {
                        let w = read_cached(k, u64::from(k) * 32);
                        let buf_now = list.buf_epoch();
                        let tex_now = list.write_epoch();
                        if w[0] == crate::descriptor::VIEW_TAG
                            && let Some((hit, is_buf, is_dep)) =
                                self.srv_readable_hit(w, depth_before.0, buf_now, tex_now)
                        {
                            if hit {
                                delta_depth_hit = true;
                            }
                            if is_buf {
                                if buf_now == cur_buf_ep {
                                    add_buf_ready.set(k);
                                } else {
                                    buf_ep_ok = false;
                                }
                            } else if tex_now == cur_tex_ep {
                                if is_dep {
                                    add_has_depth_tex = true;
                                }
                                add_tex_ready.set(k);
                                if hit {
                                    add_tex_depth.set(k);
                                }
                            } else {
                                tex_ep_ok = false;
                            }
                            return;
                        }
                        // 优先窥视线程局部 `ListViews` 预解析目标免二次 `view_words`/`placed_texture`/`buffer_copy`。
                        let peeked = (w[0] == crate::descriptor::VIEW_TAG)
                            .then(|| crate::descriptor::host::peek_list_view_resolved(w))
                            .flatten();
                        let ran_peeked = if let Some((tgt, ep, mip_def)) = peeked
                            && !mip_def
                            && cached_entry_from_listed(ResourceType::Srv, w, tgt, ep, false)
                                .is_some_and(|ce| {
                                    if let Some((is_buf, is_dep, _)) = self.replay_cached_static_entry_info(
                                        list,
                                        &ce,
                                        depth_before.0,
                                        &mut delta_depth_hit,
                                        &mut add_buf_ready,
                                        &mut add_tex_ready,
                                        &mut add_tex_depth,
                                        &mut add_has_depth_tex,
                                        k,
                                        cur_buf_ep,
                                        cur_tex_ep,
                                        &mut buf_ep_ok,
                                        &mut tex_ep_ok,
                                    ) {
                                        let _ = (is_buf, is_dep);
                                        true
                                    } else {
                                        false
                                    }
                                })
                        {
                            true
                        } else {
                            false
                        };
                        if ran_peeked {
                            return;
                        }
                        if let Some(view) = crate::descriptor::view_words(w) {
                            let prev = TESTED_DEPTH.get().1;
                            TESTED_DEPTH.set((depth_before.0, false));
                            let (is_buf, is_dep, tex_safe) = self.readable(list, ResourceType::Srv, &view);
                            let hit = TESTED_DEPTH.get().1;
                            TESTED_DEPTH.set((depth_before.0, prev || hit));
                            if !tex_safe {
                                host.make_neutral_dynamic(first + k, &view, |res| {
                                    self.keep_dynamic_resource(res);
                                });
                                drop_fresh_entry = true;
                                if hit {
                                    delta_depth_hit = true;
                                }
                                return;
                            }
                            let buf_after = list.buf_epoch();
                            let tex_after = list.write_epoch();
                            let ep_side = if is_buf { buf_after } else { tex_after };
                            if w[0] == crate::descriptor::VIEW_TAG {
                                self.note_srv_readable(w, depth_before.0, ep_side, is_buf, is_dep, hit);
                            }
                            if hit {
                                delta_depth_hit = true;
                            }
                            if is_buf {
                                if buf_after == cur_buf_ep {
                                    add_buf_ready.set(k);
                                } else {
                                    buf_ep_ok = false;
                                }
                            } else if tex_after == cur_tex_ep {
                                if is_dep {
                                    add_has_depth_tex = true;
                                }
                                add_tex_ready.set(k);
                                if hit {
                                    add_tex_depth.set(k);
                                }
                            } else {
                                tex_ep_ok = false;
                            }
                        } else if buf_now == cur_buf_ep {
                            add_buf_ready.set(k);
                        } else {
                            buf_ep_ok = false;
                        }
                    });
                    if delta_depth_hit {
                        TESTED_DEPTH.set((depth_before.0, true));
                    }
                    let buf_ep_after = list.buf_epoch();
                    let tex_ep_after = list.write_epoch();
                    let mut post_ready = eff_ready;
                    let mut post_depth = eff_depth;
                    if let Some(known) = self.fresh_tables.get_mut(&key) {
                        if buf_ep_ok && buf_ep_after == cur_buf_ep {
                            known.commit_buf_srv(cur_buf_ep, buf_ep_after, false, add_buf_ready);
                            post_ready.or_assign(add_buf_ready);
                        } else if buf_ep_after != cur_buf_ep {
                            known.reset_buf_srv_state(buf_ep_after);
                            post_ready = SlotMask::empty();
                        }
                        if tex_ep_ok && tex_ep_after == cur_tex_ep {
                            known.commit_tex_srv(
                                cur_tex_ep,
                                tex_ep_after,
                                depth_before.0,
                                false,
                                add_tex_ready,
                                add_tex_depth,
                                add_has_depth_tex,
                            );
                            post_ready.or_assign(add_tex_ready);
                            post_depth.or_assign(add_tex_depth);
                        } else if tex_ep_after != cur_tex_ep {
                            known.reset_tex_srv_state(tex_ep_after, depth_before.0);
                            post_ready = SlotMask::empty();
                            post_depth = SlotMask::empty();
                        }
                    }
                    if !selected.is_empty() {
                        for &k in selected.iter() {
                            if group.entry(k).is_some() {
                                continue;
                            }
                            if post_ready.contains(k)
                                && list.buf_epoch() == cur_buf_ep
                                && list.write_epoch() == cur_tex_ep
                            {
                                if post_depth.contains(k) {
                                    TESTED_DEPTH.set((depth_before.0, true));
                                }
                                continue;
                            }
                            let w = read_cached(k, u64::from(k) * 32);
                            if w[0] == crate::descriptor::VIEW_TAG
                                && let Some((hit, _, _)) = self.srv_readable_hit(
                                    w,
                                    depth_before.0,
                                    list.buf_epoch(),
                                    list.write_epoch(),
                                )
                            {
                                if hit {
                                    TESTED_DEPTH.set((depth_before.0, true));
                                }
                                continue;
                            }
                            if let Some(view) = crate::descriptor::view_words(w)
                                && let Some(kind) = view_kind(&view)
                            {
                                if kind == ResourceType::Srv && w[0] == crate::descriptor::VIEW_TAG {
                                    let prev = TESTED_DEPTH.get().1;
                                    TESTED_DEPTH.set((depth_before.0, false));
                                    let (is_buf, is_dep, tex_safe) = self.readable(list, kind, &view);
                                    let hit = TESTED_DEPTH.get().1;
                                    TESTED_DEPTH.set((depth_before.0, prev || hit));
                                    if tex_safe {
                                        let ep_side = if is_buf { list.buf_epoch() } else { list.write_epoch() };
                                        self.note_srv_readable(w, depth_before.0, ep_side, is_buf, is_dep, hit);
                                    } else {
                                        host.make_neutral_dynamic(first + k, &view, |res| {
                                            self.keep_dynamic_resource(res);
                                        });
                                        drop_fresh_entry = true;
                                    }
                                } else {
                                    let (_, _, tex_safe) = self.readable(list, kind, &view);
                                    if !tex_safe {
                                        host.make_neutral_dynamic(first + k, &view, |res| {
                                            self.keep_dynamic_resource(res);
                                        });
                                        drop_fresh_entry = true;
                                    }
                                }
                            }
                        }
                    }
                    if drop_fresh_entry {
                        self.fresh_tables.remove(&key);
                    } else if fast_addr_key.is_none()
                        && let Some(bs) = block_snap
                    {
                        self.record_fresh_addr(
                            addr_state_gen,
                            addr_rec_id,
                            list.buf_epoch(),
                            list.write_epoch(),
                            self.direct_table_gen,
                            heap_ptr,
                            table,
                            n,
                            bs,
                            key,
                        );
                    }
                    made.push((slot, first * 32));
                    continue;
                }
                TESTED_DEPTH.set((depth_before.0, false));
                let mut collected_uavs: Vec<UavAction> = Vec::new();
                let mut uavs_ok = true;
                let mut static_cache_valid = cached_static.is_some();
                let mut built_static: Vec<CachedStaticEntry> = Vec::new();
                let mut built_static_ok =
                    cached_static.is_none() && (was_ep_stale || group.has_uav || group.has_high_srv);
                let mut slow_buf_ready = SlotMask::empty();
                let mut slow_tex_ready = SlotMask::empty();
                let mut slow_tex_depth = SlotMask::empty();
                let mut slow_has_depth_tex = false;
                if let Some(cached) = cached_static.as_mut() {
                    let mut ci = 0usize;
                    for u in entries {
                        if u.kind == ResourceType::Cbv {
                            continue;
                        }
                        let Some(entry) = cached.get_mut(ci) else {
                            break;
                        };
                        ci += 1;
                        if entry.kind == ResourceType::Srv {
                            let k = u.table_offset_dwords / 8;
                            let track_bit =
                                k < SlotMask::CAP && u.table_offset_dwords.is_multiple_of(8);
                            if let Some((hit, is_buf, is_dep)) = self.srv_readable_hit(
                                entry.words,
                                depth_before.0,
                                list.buf_epoch(),
                                list.write_epoch(),
                            ) {
                                if hit {
                                    TESTED_DEPTH.set((depth_before.0, true));
                                }
                                if track_bit {
                                    if is_buf {
                                        slow_buf_ready.set(k);
                                    } else {
                                        if is_dep {
                                            slow_has_depth_tex = true;
                                        }
                                        slow_tex_ready.set(k);
                                        if hit {
                                            slow_tex_depth.set(k);
                                        }
                                    }
                                }
                                continue;
                            }
                            let prev = TESTED_DEPTH.get().1;
                            TESTED_DEPTH.set((depth_before.0, false));
                            let (is_buf, is_dep, tex_safe) = if let Some((_, b, d)) =
                                self.replay_cached_static_entry(list, entry)
                            {
                                (b, d, true)
                            } else if let Some(view) = crate::descriptor::view_words(entry.words) {
                                let out = self.readable_and_cache(list, entry.kind, entry.words, &view);
                                if !out.tex_safe {
                                    host.make_neutral_dynamic(first + k, &view, |res| {
                                        self.keep_dynamic_resource(res);
                                    });
                                    drop_fresh_entry = true;
                                    static_cache_valid = false;
                                } else if let Some(new_entry) = out.cached {
                                    *entry = new_entry;
                                } else {
                                    static_cache_valid = false;
                                }
                                (out.is_buffer, out.is_depth, out.tex_safe)
                            } else {
                                static_cache_valid = false;
                                (true, false, true)
                            };
                            let hit = TESTED_DEPTH.get().1;
                            TESTED_DEPTH.set((depth_before.0, prev || hit));
                            if tex_safe {
                                let ep_side = if is_buf { list.buf_epoch() } else { list.write_epoch() };
                                self.note_srv_readable(entry.words, depth_before.0, ep_side, is_buf, is_dep, hit);
                                if track_bit {
                                    if is_buf {
                                        slow_buf_ready.set(k);
                                    } else {
                                        if is_dep {
                                            slow_has_depth_tex = true;
                                        }
                                        slow_tex_ready.set(k);
                                        if hit {
                                            slow_tex_depth.set(k);
                                        }
                                    }
                                }
                            }
                        } else {
                            let act = match self.replay_cached_static_entry(list, entry) {
                                Some((act, _, _)) => act,
                                None => {
                                    if let Some(view) = crate::descriptor::view_words(entry.words) {
                                        let out = self.readable_and_cache(list, entry.kind, entry.words, &view);
                                        if let Some(new_entry) = out.cached {
                                            *entry = new_entry;
                                        } else {
                                            static_cache_valid = false;
                                        }
                                        out.uav
                                    } else {
                                        static_cache_valid = false;
                                        None
                                    }
                                }
                            };
                            if let Some(act) = act {
                                collected_uavs.push(act);
                            } else if entry.kind == ResourceType::Uav {
                                uavs_ok = false;
                            }
                        }
                    }
                } else {
                    for u in entries {
                        if u.kind == ResourceType::Cbv {
                            continue;
                        }
                        let k = u.table_offset_dwords / 8;
                        let track_bit = u.kind == ResourceType::Srv
                            && k < SlotMask::CAP
                            && u.table_offset_dwords.is_multiple_of(8);
                        let w = read_cached(k, u64::from(u.table_offset_dwords) * 4);
                        if u.kind == ResourceType::Srv && w[0] == crate::descriptor::VIEW_TAG {
                            if let Some((hit, is_buf, is_dep)) = self.srv_readable_hit(
                                w,
                                depth_before.0,
                                list.buf_epoch(),
                                list.write_epoch(),
                            ) {
                                if hit {
                                    TESTED_DEPTH.set((depth_before.0, true));
                                }
                                if track_bit {
                                    if is_buf {
                                        slow_buf_ready.set(k);
                                    } else {
                                        if is_dep {
                                            slow_has_depth_tex = true;
                                        }
                                        slow_tex_ready.set(k);
                                        if hit {
                                            slow_tex_depth.set(k);
                                        }
                                    }
                                }
                                if built_static_ok {
                                    if let Some((tgt, ep, mip_def)) =
                                        crate::descriptor::host::peek_list_view_resolved(w)
                                        && let Some(ce) = cached_entry_from_listed(u.kind, w, tgt, ep, mip_def)
                                    {
                                        built_static.push(ce);
                                    } else {
                                        built_static_ok = false;
                                    }
                                }
                                continue;
                            }
                            if let Some(view) = crate::descriptor::view_words(w) {
                                let prev = TESTED_DEPTH.get().1;
                                TESTED_DEPTH.set((depth_before.0, false));
                                let out = self.readable_and_cache(list, u.kind, w, &view);
                                let hit = TESTED_DEPTH.get().1;
                                TESTED_DEPTH.set((depth_before.0, prev || hit));
                                if !out.tex_safe {
                                    host.make_neutral_dynamic(first + k, &view, |res| {
                                        self.keep_dynamic_resource(res);
                                    });
                                    drop_fresh_entry = true;
                                    built_static_ok = false;
                                    continue;
                                }
                                let ep_side = if out.is_buffer {
                                    list.buf_epoch()
                                } else {
                                    list.write_epoch()
                                };
                                self.note_srv_readable(
                                    w,
                                    depth_before.0,
                                    ep_side,
                                    out.is_buffer,
                                    out.is_depth,
                                    hit,
                                );
                                if track_bit {
                                    if out.is_buffer {
                                        slow_buf_ready.set(k);
                                    } else {
                                        if out.is_depth {
                                            slow_has_depth_tex = true;
                                        }
                                        slow_tex_ready.set(k);
                                        if hit {
                                            slow_tex_depth.set(k);
                                        }
                                    }
                                }
                                if built_static_ok {
                                    if let Some(ce) = out.cached {
                                        built_static.push(ce);
                                    } else {
                                        built_static_ok = false;
                                    }
                                }
                            } else {
                                if track_bit {
                                    slow_buf_ready.set(k);
                                }
                                built_static_ok = false;
                            }
                            continue;
                        }
                        if let Some(view) = crate::descriptor::view_words(w) {
                            let prev = if track_bit {
                                let p = TESTED_DEPTH.get().1;
                                TESTED_DEPTH.set((depth_before.0, false));
                                p
                            } else {
                                false
                            };
                            let out = self.readable_and_cache(list, u.kind, w, &view);
                            if !out.tex_safe {
                                host.make_neutral_dynamic(first + k, &view, |res| {
                                    self.keep_dynamic_resource(res);
                                });
                                drop_fresh_entry = true;
                                built_static_ok = false;
                            }
                            if track_bit {
                                let hit = TESTED_DEPTH.get().1;
                                TESTED_DEPTH.set((depth_before.0, prev || hit));
                                if out.tex_safe {
                                    if out.is_buffer {
                                        slow_buf_ready.set(k);
                                    } else {
                                        if out.is_depth {
                                            slow_has_depth_tex = true;
                                        }
                                        slow_tex_ready.set(k);
                                        if hit {
                                            slow_tex_depth.set(k);
                                        }
                                    }
                                }
                            }
                            if let Some(act) = out.uav {
                                collected_uavs.push(act);
                            } else if u.kind == ResourceType::Uav {
                                uavs_ok = false;
                            }
                            if built_static_ok {
                                if let Some(ce) = out.cached {
                                    built_static.push(ce);
                                } else {
                                    built_static_ok = false;
                                }
                            }
                        } else {
                            if track_bit {
                                slow_buf_ready.set(k);
                            }
                            if u.kind == ResourceType::Uav {
                                uavs_ok = false;
                            }
                            built_static_ok = false;
                        }
                    }
                }
                let static_depth = TESTED_DEPTH.get().1;
                for &k in selected.iter() {
                    if group.entry(k).is_some() {
                        continue;
                    }
                    let w = read_cached(k, u64::from(k) * 32);
                    if w[0] == crate::descriptor::VIEW_TAG
                        && let Some((hit, _, _)) = self.srv_readable_hit(
                            w,
                            depth_before.0,
                            list.buf_epoch(),
                            list.write_epoch(),
                        )
                    {
                        if hit {
                            TESTED_DEPTH.set((depth_before.0, true));
                        }
                        continue;
                    }
                    if let Some(view) = crate::descriptor::view_words(w)
                        && let Some(kind) = view_kind(&view)
                    {
                        if kind == ResourceType::Srv && w[0] == crate::descriptor::VIEW_TAG {
                            let prev = TESTED_DEPTH.get().1;
                            TESTED_DEPTH.set((depth_before.0, false));
                            let (is_buf, is_dep, tex_safe) = self.readable(list, kind, &view);
                            let hit = TESTED_DEPTH.get().1;
                            TESTED_DEPTH.set((depth_before.0, prev || hit));
                            if tex_safe {
                                let ep_side = if is_buf { list.buf_epoch() } else { list.write_epoch() };
                                self.note_srv_readable(w, depth_before.0, ep_side, is_buf, is_dep, hit);
                            } else {
                                host.make_neutral_dynamic(first + k, &view, |res| {
                                    self.keep_dynamic_resource(res);
                                });
                                drop_fresh_entry = true;
                            }
                        } else {
                            let (_, _, tex_safe) = self.readable(list, kind, &view);
                            if !tex_safe {
                                host.make_neutral_dynamic(first + k, &view, |res| {
                                    self.keep_dynamic_resource(res);
                                });
                                drop_fresh_entry = true;
                            }
                        }
                    }
                }
                let depth = TESTED_DEPTH.get().1;
                TESTED_DEPTH.set((depth_before.0, depth_before.1 || depth));
                if drop_fresh_entry {
                    self.fresh_tables.remove(&key);
                } else {
                    if ready_once() && let Some(known) = self.fresh_tables.get_mut(&key) {
                        let buf_ep = list.buf_epoch();
                        let tex_ep = list.write_epoch();
                        known.commit_buf_srv(cur_buf_ep, buf_ep, false, slow_buf_ready);
                        known.commit_tex_srv(
                            cur_tex_ep,
                            tex_ep,
                            depth_before.0,
                            false,
                            slow_tex_ready,
                            slow_tex_depth,
                            slow_has_depth_tex,
                        );
                        if group.has_high_srv
                            && fresh_table_can_commit_srv_mask(cur_buf_ep, buf_ep, false)
                            && fresh_table_can_commit_srv_mask(cur_tex_ep, tex_ep, false)
                        {
                            known.note_high_srv(buf_ep, tex_ep, reader, static_depth);
                        }
                        if uavs_ok && group.has_uav {
                            let cold = known.cold_mut();
                            cold.uav_plan = plan_slot;
                            cold.uavs = Some(collected_uavs);
                        }
                        if static_cache_valid && let Some(cached) = cached_static {
                            known.put_static_plan(plan_slot, cached);
                        } else if built_static_ok
                            && !built_static.is_empty()
                            && built_static.len() == entries.iter().filter(|u| u.kind != ResourceType::Cbv).count()
                        {
                            known.put_static_plan(plan_slot, built_static);
                        }
                    }
                    if fast_addr_key.is_none()
                        && let Some(bs) = block_snap
                    {
                        self.record_fresh_addr(
                            addr_state_gen,
                            addr_rec_id,
                            list.buf_epoch(),
                            list.write_epoch(),
                            self.direct_table_gen,
                            heap_ptr,
                            table,
                            n,
                            bs,
                            key,
                        );
                    }
                }
                made.push((slot, first * 32));
                continue;
            }
            crate::phase2_prof::inc(crate::phase2_prof::c::CBV_FRESH_MISS);
            let first = {
                let _p2_dyn = crate::phase2_prof::span(crate::phase2_prof::t::TBL_DYN);
                let Some(first) = self.alloc_dynamic(heap_ptr, host, n) else {
                    // No room: the draw must not run with the title's own
                    // offsets (slots never made for it); `bind` drops it.
                    made.push((slot, u32::MAX));
                    continue;
                };
                first
            };
            let mut fresh_entry = FreshTable::new_on_miss(first, table);
            let title_first = heap.index(table).filter(|tf| tf + n <= host.count());
            let cur_frame = crate::frame::current();
            if let Some(title) = title_first {
                let _p2_dyn = crate::phase2_prof::span(crate::phase2_prof::t::TBL_DYN);
                if n <= 64 {
                    host.slots_tabled(title, n, cur_frame);
                } else if lazy_eligible {
                    want_mask.for_each_run(|run_start, run_len| {
                        host.slots_tabled(title + run_start, run_len, cur_frame);
                    });
                } else if !group.has_high_used {
                    group.used_mask.for_each_run(|run_start, run_len| {
                        host.slots_tabled(title + run_start, run_len, cur_frame);
                    });
                    for &k in selected.iter() {
                        host.slots_tabled(title + k, 1, cur_frame);
                    }
                } else {
                    for u in entries {
                        host.slots_tabled(title + u.table_offset_dwords / 8, 1, cur_frame);
                    }
                }
            }
            let buf_ep_before = list.buf_epoch();
            let tex_ep_before = list.write_epoch();
            let depth_before_val = TESTED_DEPTH.get().0;
            let populate_mask = lazy_eligible.then_some(want_mask);
            let acc = self.populate_fresh_slots(
                list,
                host,
                heap_ptr,
                table,
                title_first,
                cur_frame,
                first,
                n,
                group,
                &selected,
                populate_mask,
                &read_cached,
                buf_ep_before,
                tex_ep_before,
                true,
            );
            if let Some(mask) = populate_mask {
                fresh_entry.populated_mask = mask;
                fresh_entry.populated_all = false;
            } else {
                fresh_entry.populated_mask = SlotMask::from_range(n);
                fresh_entry.populated_all = true;
            }
            fresh_entry.tex_mask = acc.tex_mask;
            if !acc.tex_high.is_empty() {
                fresh_entry.cold_mut().tex_high = acc.tex_high;
            }
            if ready_once() {
                let buf_ep_after = list.buf_epoch();
                let tex_ep_after = list.write_epoch();
                fresh_entry.commit_buf_srv(
                    buf_ep_before,
                    buf_ep_after,
                    acc.selected_uav_ran,
                    acc.buf_srv_ready_mask,
                );
                fresh_entry.commit_tex_srv(
                    tex_ep_before,
                    tex_ep_after,
                    depth_before_val,
                    acc.selected_uav_ran,
                    acc.tex_srv_ready_mask,
                    acc.tex_srv_depth_mask,
                    acc.has_depth_tex,
                );
                if group.has_high_srv
                    && fresh_table_can_commit_srv_mask(buf_ep_before, buf_ep_after, acc.selected_uav_ran)
                    && fresh_table_can_commit_srv_mask(tex_ep_before, tex_ep_after, acc.selected_uav_ran)
                {
                    fresh_entry.note_high_srv(buf_ep_after, tex_ep_after, reader, acc.static_depth_hit);
                }
                if acc.uavs_ok && group.has_uav {
                    let cold = fresh_entry.cold_mut();
                    cold.uav_plan = plan_slot;
                    cold.uavs = Some(acc.collected_uavs);
                }
            }
            if !acc.has_unuploaded_tex {
                self.fresh_tables.insert(key, fresh_entry);
                if let Some(bs) = block_snap {
                    self.record_fresh_addr(
                        addr_state_gen,
                        addr_rec_id,
                        list.buf_epoch(),
                        list.write_epoch(),
                        self.direct_table_gen,
                        heap_ptr,
                        table,
                        n,
                        bs,
                        key,
                    );
                }
            }
            made.push((slot, first * 32));
        }
        crate::host::flush_retired_tls();
        made
    }

    #[allow(clippy::too_many_arguments)]
    fn replay_cached_static_entry_info(
        &mut self,
        list: &HostList,
        entry: &CachedStaticEntry,
        tested_depth: usize,
        delta_depth_hit: &mut bool,
        add_buf_ready: &mut SlotMask,
        add_tex_ready: &mut SlotMask,
        add_tex_depth: &mut SlotMask,
        add_has_depth_tex: &mut bool,
        k: u32,
        cur_buf_ep: u64,
        cur_tex_ep: u64,
        buf_ep_ok: &mut bool,
        tex_ep_ok: &mut bool,
    ) -> Option<(bool, bool, bool)> {
        let prev = TESTED_DEPTH.get().1;
        TESTED_DEPTH.set((tested_depth, false));
        let Some((_, is_buf, is_dep)) = self.replay_cached_static_entry(list, entry) else {
            TESTED_DEPTH.set((tested_depth, prev));
            return None;
        };
        let hit = TESTED_DEPTH.get().1;
        TESTED_DEPTH.set((tested_depth, prev || hit));
        let buf_after = list.buf_epoch();
        let tex_after = list.write_epoch();
        let ep_side = if is_buf { buf_after } else { tex_after };
        self.note_srv_readable(entry.words, tested_depth, ep_side, is_buf, is_dep, hit);
        if hit {
            *delta_depth_hit = true;
        }
        if is_buf {
            if buf_after == cur_buf_ep {
                add_buf_ready.set(k);
            } else {
                *buf_ep_ok = false;
            }
        } else if tex_after == cur_tex_ep {
            if is_dep {
                *add_has_depth_tex = true;
            }
            add_tex_ready.set(k);
            if hit {
                add_tex_depth.set(k);
            }
        } else {
            *tex_ep_ok = false;
        }
        Some((is_buf, is_dep, hit))
    }

    /// 重放 `FreshTable` 缓存的静态 SRV/UAV 条目；任一校验失效返回 `None` 走回退重解析。
    /// 返回 `Some((uav_action, is_buffer, is_depth))`。
    fn replay_cached_static_entry(
        &mut self,
        list: &HostList,
        entry: &CachedStaticEntry,
    ) -> Option<(Option<UavAction>, bool, bool)> {
        match validate_cached_static_target(entry)? {
            ValidCachedTarget::Buffer { shadow: sh, address, len } => {
                let _p2_rd = crate::phase2_prof::span(crate::phase2_prof::t::DRAW_READABLE);
                self.refresh_shadow(list, &sh, address, len);
                if entry.kind == ResourceType::Uav {
                    replay_buffer_uav(list, &sh, address, len);
                    Some((
                        Some(UavAction::Buffer {
                            shadow: std::sync::Arc::downgrade(&sh),
                            address,
                            len,
                        }),
                        true,
                        false,
                    ))
                } else {
                    Some((None, true, false))
                }
            }
            ValidCachedTarget::Texture { resource, first_mip, unordered, is_depth } => {
                let _p2_rd = crate::phase2_prof::span(crate::phase2_prof::t::DRAW_READABLE);
                if !unordered && entry.kind == ResourceType::Srv {
                    if !readable_texture_srv(list, resource, first_mip) {
                        return None;
                    }
                    Some((None, false, is_depth))
                } else if unordered && entry.kind == ResourceType::Uav {
                    replay_texture_uav(list, resource);
                    Some((Some(UavAction::Texture(resource)), false, is_depth))
                } else {
                    None
                }
            }
        }
    }

    /// 利用 `ListViews` Pass 1 单次升级后的瞬态目标执行读取/写入准备（零二次 `Weak::upgrade()`）。
    /// 返回 `(uav_action, tex_safe)`：`tex_safe == false` 表示流式纹理尚未首传且本次未能排入有效上传。
    fn readable_resolved_use(
        &mut self,
        list: &HostList,
        kind: ResourceType,
        target: &crate::descriptor::host::ResolvedUse,
    ) -> (Option<UavAction>, bool) {
        let _p2_rd = crate::phase2_prof::span(crate::phase2_prof::t::DRAW_READABLE);
        match target {
            crate::descriptor::host::ResolvedUse::Buffer { shadow, address, len } => {
                self.refresh_shadow(list, shadow, *address, *len);
                if kind == ResourceType::Uav {
                    replay_buffer_uav(list, shadow, *address, *len);
                    return (
                        Some(UavAction::Buffer {
                            shadow: std::sync::Arc::downgrade(shadow),
                            address: *address,
                            len: *len,
                        }),
                        true,
                    );
                }
                (None, true)
            }
            crate::descriptor::host::ResolvedUse::Texture { resource, first_mip, unordered } => {
                if !*unordered && kind == ResourceType::Srv {
                    (None, readable_texture_srv(list, *resource, *first_mip))
                } else if *unordered && kind == ResourceType::Uav {
                    replay_texture_uav(list, *resource);
                    (Some(UavAction::Texture(*resource)), true)
                } else {
                    (None, true)
                }
            }
            crate::descriptor::host::ResolvedUse::None => (None, true),
        }
    }

    /// 执行完整 `readable` 准备，返回 `(is_buffer, is_depth, tex_safe)`。
    fn readable(&mut self, list: &HostList, kind: ResourceType, view: &View) -> (bool, bool, bool) {
        let out = self.readable_and_cache(list, kind, [0; 3], view);
        (out.is_buffer, out.is_depth, out.tex_safe)
    }

    /// 执行完整 `readable` 准备，并顺带返回可供 `FreshTable` 复用的 [`CachedStaticEntry`] 及 `(is_buffer, is_depth)`。
    fn readable_and_cache(
        &mut self,
        list: &HostList,
        kind: ResourceType,
        words: [u32; 3],
        view: &View,
    ) -> ReadableOutcome {
        let _p2_rd = crate::phase2_prof::span(crate::phase2_prof::t::DRAW_READABLE);
        let placed = crate::descriptor::host::placed_texture(view);
        let view = placed.as_ref().unwrap_or(view);
        let want_cache = words[0] == crate::descriptor::VIEW_TAG;
        let buf_epoch_before = if want_cache {
            crate::descriptor::host::buffer_lookup_addr(view)
                .map(|addr| (addr, crate::shadow::buffer_epochs(addr)))
        } else {
            None
        };
        let mut uav_action = None;
        let mut cached_target = None;
        let mut is_buffer = false;
        let mut is_depth = false;
        let mut tex_safe = true;
        if let Some((shadow, address, len)) = crate::descriptor::host::buffer_copy(view) {
            is_buffer = true;
            self.refresh_shadow(list, &shadow, address, len);
            if kind == ResourceType::Uav {
                replay_buffer_uav(list, &shadow, address, len);
                uav_action = Some(UavAction::Buffer {
                    shadow: std::sync::Arc::downgrade(&shadow),
                    address,
                    len,
                });
            }
            if let Some((lookup_addr, epochs)) = buf_epoch_before {
                cached_target = Some(CachedStaticTarget::Buffer {
                    shadow: std::sync::Arc::downgrade(&shadow),
                    address,
                    len,
                    lookup_addr,
                    epochs,
                });
            }
        }
        match (view, kind) {
            (View::Shader(resource, _), ResourceType::Srv) if !is_buffer => {
                let first = match (&placed, view) {
                    (Some(_), View::Shader(_, Some(desc))) => crate::resource::first_mip(desc),
                    _ => 0,
                };
                is_depth = crate::resource::is_depth(*resource as This);
                tex_safe = readable_texture_srv(list, *resource, first);
                if tex_safe && want_cache && cached_target.is_none() {
                    let mip_deferred = placed.is_some()
                        && crate::resource::made_copy(*resource as This).is_some_and(|c| c.base > first);
                    if !mip_deferred {
                        cached_target = Some(CachedStaticTarget::Texture {
                            resource: *resource,
                            first_mip: first,
                            unordered: false,
                            is_depth,
                            epoch: crate::resource::tex_desc_epoch(*resource),
                        });
                    }
                }
            }
            (View::Unordered(resource, _, _), ResourceType::Uav) if !is_buffer => {
                is_depth = crate::resource::is_depth(*resource as This);
                replay_texture_uav(list, *resource);
                if uav_action.is_none() {
                    uav_action = Some(UavAction::Texture(*resource));
                }
                if want_cache && cached_target.is_none() {
                    cached_target = Some(CachedStaticTarget::Texture {
                        resource: *resource,
                        first_mip: 0,
                        unordered: true,
                        is_depth,
                        epoch: crate::resource::tex_desc_epoch(*resource),
                    });
                }
            }
            _ => {}
        }
        let cached = cached_target.map(|target| CachedStaticEntry { kind, words, target });
        ReadableOutcome {
            uav: uav_action,
            cached,
            is_buffer,
            is_depth,
            tex_safe,
        }
    }

    /// The first draws, at debug level: what they bind and read
    /// (diagnostics builds).
    #[cfg(feature = "diagnostics")]
    fn trace(&self, kind: &str, count: u32, first: u32) {
        static TRACED: AtomicU64 = AtomicU64::new(0);
        if !tracing::enabled!(tracing::Level::DEBUG) {
            return;
        }
        let listed = crate::capture::listed(crate::queue::presented() + 1);
        let logged = listed || TRACED.fetch_add(1, Ordering::Relaxed) < 64;
        let targets: Vec<String> = self
            .targets
            .iter()
            .filter_map(|&t| crate::resource::host_made(t as This))
            .map(|t| {
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                format!("{}x{} f{}", d.Width, d.Height, d.Format.0)
            })
            .collect();
        let v = self.vertex[0];
        let line = format!(
            "{kind} {count} from {first} topology {} pipeline {:#x} targets {targets:?} vb {:#x}+{} stride {} reads {:?}",
            self.topology,
            self.pipeline,
            v.address,
            v.size,
            v.stride,
            self.reads(false)
        );
        if logged {
            tracing::debug!("draw {line}");
        }
        let mut frame = FRAME.lock().unwrap_or_else(|e| e.into_inner());
        if frame.len() < 256 {
            frame.push(line);
        }
    }

    /// What a draw's shaders read, one line per used resource (diagnostics
    /// builds).
    #[cfg(feature = "diagnostics")]
    fn reads(&self, compute: bool) -> Vec<String> {
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return vec!["no host pipeline".into()];
        };
        let mut out = Vec::new();
        for stage in &p.stages {
            let t = stage.translated();
            for u in &t.used {
                let what = match (u.root, self.roots_ref(compute).get(usize::from(u.slot))) {
                    (RootType::Table, Some(Root::Table(table))) => {
                        let handle = table + u64::from(u.table_offset_dwords) * 4;
                        describe(crate::descriptor::view(handle).as_ref())
                    }
                    (root, _) => format!("{root:?}"),
                };
                out.push(format!(
                    "{} {:?} s{}+{}: {what}",
                    stage.shader.hash, u.kind, u.slot, u.table_offset_dwords
                ));
            }
        }
        out
    }

    fn record_framegen_camera(&self, list: &HostList, pipeline: &HostPipeline) {
        if !crate::framegen::ml_enabled() {
            return;
        }
        // The confirmed 1.0.2.1 velocity pass, identified by both shaders.
        if !pipeline.stages.iter().any(|s| s.shader.hash == "4adcfeaa24ae6450")
            || !pipeline.stages.iter().any(|s| s.shader.hash == "9ab96b7a002d6ac8")
        {
            return;
        }
        let Some(Root::Table(table)) = self.roots_ref(false).get(1) else { return };
        let Some(handle) = table.checked_add(8 * 4) else { return };
        let Some(View::Constant(address, size)) = crate::descriptor::view(handle) else { return };
        let Some(viewport) = self.viewports.first() else { return };
        crate::framegen::camera::record(list, address, size, [viewport.Width, viewport.Height]);
    }

    pub(crate) fn draw(
        &mut self,
        list: &HostList,
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    ) {
        self.recycled_clean = false;
        self.window = None;
        #[cfg(feature = "diagnostics")]
        self.trace("draw", vertices, first);
        let ready = self.prepare(list, false);
        // A pipeline with the rectangle geometry stage draws the title's
        // vertices as they are; any other gets its rectangles expanded.
        let rects = self.topology == RECTANGLES && ready.is_some_and(|p| !p.rects);
        let ran = ready.is_some() && (!rects || self.rectangles(list, ready.unwrap(), vertices, first));
        if ran {
            let p = ready.unwrap();
            // Rectangles were expanded into their own vertex buffers.
            let (count, from) = if rects {
                (vertices / 3 * 6, 0)
            } else {
                (vertices, first)
            };
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("draw {count}x{instances}"), false));
            if count == 3 && instances == 1 {
                self.record_framegen_camera(list, p);
            }
            // SAFETY: an open list with everything set.
            crate::phase2_prof::inc(crate::phase2_prof::c::COM_DRAW);
            unsafe {
                list.list
                    .DrawInstanced(count, instances, from, first_instance)
            };
            self.drew(list, Some(p));
            inc_drawn();
        }
        if !ran {
            inc_dropped();
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
            #[cfg(not(feature = "diagnostics"))]
            crate::pipeline::note_drop(self.pipeline as This);
        }
    }

    /// Whether the bound pipeline completes rectangles itself, in the
    /// geometry stage rectangle pipelines get (`HostPipeline::rects`).
    fn completes_rects(&self) -> bool {
        crate::pipeline::host_pipeline(self.pipeline as This).is_some_and(|p| p.rects)
    }

    /// Binds vertex buffers holding the rectangles of vertices `first..first
    /// + count` as triangles, made when the list is submitted.
    fn rectangles(&mut self, list: &HostList, p: &HostPipeline, count: u32, first: u32) -> bool {
        self.vb_dirty = true;
        let rects = u64::from(count / 3);
        for (slot_idx, &(start, end)) in p.rect_input_ranges.iter().enumerate() {
            if start >= end {
                continue;
            }
            let slot = slot_idx as u32;
            let v = self.vertex[slot_idx];
            let stride = u64::from(v.stride);
            let from = v.address + u64::from(first) * stride;
            if v.address == 0
                || stride == 0
                || u64::from(first + count) * stride > u64::from(v.size)
                || crate::shadow::find(from, rects * 3 * stride).is_none()
            {
                once!(slot, "rectangle vertices outside their buffer");
                return false;
            }
            let Some((gpu, to)) = list.scratch(rects * 6 * stride) else {
                return false;
            };
            let (from, to, stride) = (from as usize, to as usize, stride as usize);
            let n = rects as usize;
            let inputs = p.rect_inputs.clone();
            let (lo, hi) = (start as usize, end as usize);
            list.defer_host_read(from, n * 3 * stride, move || {
                // The vertices are read through the kernel, at submission; in
                // place only if that fails, with no change of mapping under
                // the read (see `crate::watch::title_memory_reading`): while
                // the world streams a change is under way most of the time,
                // and this is the thread that submits.
                let mut read = vec![0u8; n * 3 * stride];
                let held = (!crate::host::read_into(from as *const u8, &mut read)).then(crate::watch::title_memory_reading);
                // SAFETY: the vertices lie in a title buffer (checked when
                // recorded) and the scratch memory is the list's.
                let (src, dst) = unsafe {
                    (
                        if held.is_some() { std::slice::from_raw_parts(from as *const u8, n * 3 * stride) } else { &read[..] },
                        std::slice::from_raw_parts_mut(to as *mut u8, n * 6 * stride),
                    )
                };
                crate::primitive::expand_rects(src, dst, stride, &inputs[lo..hi]);
            });
            let view = D3D12_VERTEX_BUFFER_VIEW {
                BufferLocation: gpu,
                SizeInBytes: (rects * 6 * stride as u64) as u32,
                StrideInBytes: v.stride,
            };
            // SAFETY: an open list; the view names live scratch memory.
            unsafe { list.list.IASetVertexBuffers(slot, Some(&[view])) };
        }
        true
    }

    pub(crate) fn draw_indexed(
        &mut self,
        list: &HostList,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) {
        self.recycled_clean = false;
        self.window = None;
        #[cfg(feature = "diagnostics")]
        self.trace("indexed", indices, first);
        // Indexed rectangles are drawn by the rectangle geometry stage
        // alone (nothing expands them on the CPU).
        let lost = self.topology == RECTANGLES && !self.completes_rects();
        if lost {
            once!("indexed rectangles not drawn");
        }
        let prepared = if lost { None } else { self.prepare(list, true) };
        if let Some(p) = prepared {
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("indexed {indices}x{instances}"), false));
            // SAFETY: an open list with everything set.
            unsafe {
                list.list
                    .DrawIndexedInstanced(indices, instances, first, base, first_instance)
            };
            self.drew(list, Some(p));
            inc_drawn();
        } else {
            inc_dropped();
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }
}

impl State {
    /// Shaders that can write buffers were recorded: arguments may be others
    /// from here on.
    fn buffers_written(&mut self) {
        self.fenced = false;
        PENDING_WRITES.with_borrow_mut(|w| {
            let empty = w.as_ref().is_some_and(Vec::is_empty);
            // A command that declared no buffer writes ends no batch ([`trust`]).
            if trust() && exact() && empty {
                return;
            }
            match &mut self.batch {
                Some(batch) if batches() == 2 => {
                    batch.wrote = true;
                    match w {
                        Some(v) => v.clear(),
                        None => *w = Some(Vec::new()),
                    }
                }
                Some(batch)
                    if exact()
                        && w.as_ref()
                            .is_some_and(|v| !v.is_empty() && batch.written.len() + v.len() <= EXACT_MOST) =>
                {
                    if let Some(v) = w.as_mut() {
                        batch.written.append(v);
                    }
                }
                batch => {
                    *batch = None;
                    match w {
                        Some(v) => v.clear(),
                        None => *w = Some(Vec::new()),
                    }
                }
            }
        });
    }

    /// A draw with the pipeline `p` was recorded (as [`State::buffers_written`]
    /// if its shaders can store to buffers).
    fn drew(&mut self, list: &HostList, p: Option<&HostPipeline>) {
        if p.is_none_or(|p| p.stages.iter().any(|stage| stage.translated().stores)) {
            if exact() && batches() == 1 {
                self.buffers_written();
            } else {
                clear_writes();
                self.fenced = false;
                self.batch = None;
            }
        } else {
            clear_writes();
        }
        if let Some(p) = p
            && p.stages.iter().any(|s| s.shader.probe.is_some())
        {
            self.light_probe(list, p, false);
        }
    }

    /// A buffer was copied to: what was clamped of it ahead is clamped anew.
    pub(crate) fn copied(&mut self) {
        self.recycled_clean = false;
        self.window = None;
        self.fenced = false;
        self.batch = None;
        self.direct_table_gen = self.direct_table_gen.wrapping_add(1);
    }

    /// The title waited for every earlier shader write (a barrier group).
    pub(crate) fn fence(&mut self) {
        self.synced();
        self.fenced = true;
    }

    /// The title waits for earlier work (a barrier or a pipeline sync).
    pub(crate) fn synced(&mut self) {
        self.recycled_clean = false;
        if self.batch.as_ref().is_some_and(|b| b.wrote) {
            self.batch = None;
        }
        self.targets_clean_gen = (0, 0, 0);
        self.direct_table_gen = self.direct_table_gen.wrapping_add(1);
    }

    /// Where the clamped record of `kind` at `arguments` of the copy `args`
    /// is, from the open batch or a new one ([`batches`]). `None` if it
    /// cannot be clamped in one.
    fn batched(
        &mut self,
        list: &HostList,
        args: &std::sync::Arc<crate::shadow::Shadow>,
        arguments: u64,
        kind: u32,
    ) -> Option<(ID3D12Resource, u64)> {
        const BATCH_USE: usize = usize::MAX - 0x78;
        const DISPATCH: u32 = 2;
        // Another host list, or this one after its reset ([`windows`]).
        if list.first_use(BATCH_USE) {
            self.batch = None;
            self.fenced = false;
        }
        // 仅当当前批存在未同步 GPU 写入（`b.wrote == true`）时，非 dispatch 间接绘制才需要执行 `synced()`；
        // 复用干净批槽位时绝不误清 `targets_clean_gen` 与 `direct_table_gen`，保全连续间接绘制表缓存。
        if kind != DISPATCH && self.batch.as_ref().is_some_and(|b| b.wrote) {
            self.synced();
        }
        let (id, offset) = (args.id(), args.offset(arguments));
        if self.batch.as_ref().is_some_and(|b| b.written.iter().any(|&(at, len)| at < arguments + 64 && arguments < at + len)) {
            self.batch = None;
        }
        if let Some(b) = &mut self.batch
            && let Some(at) = b.table.place(id, offset, kind)
        {
            return Some((b.scratch.clone(), at));
        }
        self.batch = None;
        let (mut table, scratch) = crate::indirect::open_batch(list, (id, &args.buffer), &argument_copies(args), !(self.fenced && clamp_fenced()))?;
        self.host_pipeline = 0;
        self.clear_host_roots(Some(1));
        let at = table.place(id, offset, kind)?;
        self.batch = Some(Batch { table, scratch: scratch.clone(), wrote: false, written: Vec::new() });
        Some((scratch, at))
    }

    /// Indirect execution of a one-argument signature of `kind` (PC
    /// numbering: 0 draw, 1 indexed draw, 2 dispatch, 10 mesh dispatch) with
    /// records `stride` bytes apart at title address `arguments`, and the
    /// record count at `count` if the title gives one: the GPU reads them
    /// from the buffer's host copy, where earlier dispatches may have
    /// written them. False if it cannot run on the host.
    pub(crate) fn execute_indirect(
        &mut self,
        list: &HostList,
        (kind, stride, max): (u32, u32, u32),
        arguments: u64,
        count: Option<u64>,
    ) -> bool {
        self.recycled_clean = false;
        // Skip before the argument clamp can mutate the indirect buffer.
        if crate::pipeline::is_skipped(self.pipeline as This) {
            crate::pipeline::note_drop(self.pipeline as This);
            return false;
        }
        if crate::pipeline::is_builder(self.pipeline as This) && !crate::pipeline::builder_runs() {
            return false;
        }
        const DRAW: u32 = 0;
        const INDEXED: u32 = 1;
        const DISPATCH: u32 = 2;
        const MESH: u32 = 10;
        let why = |what: &str| {
            if crate::pipeline::drop_log_on() {
                crate::pipeline::note_why(format!("indirect kind {kind}: {what}"));
            }
        };
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            crate::pipeline::note_drop(self.pipeline as This);
            return false;
        };
        // Indirect rectangles (the title's tiled lighting, 256
        // indirect draws a frame, makes their corners from the vertex
        // number) are completed by the pipeline's geometry stage: the
        // arguments stay the title's, three vertices a rectangle. They
        // cannot be expanded on the CPU, which does not know their count.
        // shortcut: in a pipeline without that stage, a rectangle with no
        // per-vertex inputs is drawn as its first triangle (three vertices,
        // half of it), and one with vertex buffers is not drawn.
        let made_rects = !p.rects
            && kind == DRAW
            && self.topology == RECTANGLES
            && p.rect_inputs.is_empty();
        if made_rects {
            once!("indirect rectangles without vertex inputs drawn as their first triangle");
        }
        let matches_kind = match kind {
            DRAW | INDEXED => {
                (self.topology != RECTANGLES || made_rects || p.rects) && !p.compute && !p.mesh
            }
            MESH => !p.compute && p.mesh,
            DISPATCH => p.compute,
            _ => false,
        };
        if !matches_kind {
            why(&format!(
                "pipeline mismatch (compute {}, mesh {}, topology {})",
                p.compute, p.mesh, self.topology
            ));
            return false;
        }
        let len = u64::from(stride) * u64::from(max.max(1));
        let Some(args) = crate::shadow::find_any(arguments, len) else {
            why("arguments outside title buffers");
            return false;
        };
        let counter = match count {
            Some(at) => match crate::shadow::find_any(at, 4) {
                Some(s) => Some((s, at)),
                None => {
                    why("count outside title buffers");
                    return false;
                }
            },
            None => None,
        };
        let Some(signature) = matches!(kind, DRAW | INDEXED | DISPATCH | MESH)
            .then(|| host_signature(kind, stride))
            .flatten()
        else {
            why("no host signature");
            return false;
        };
        if kind == MESH && (mesh_test() == 1 || !mesh_kept(self.pipeline)) {
            why("mesh draws are switched off (VICTORY_MESH_TEST=skip)");
            return false;
        }
        // One record without a count: clamped in a batch (`batches`).
        let batch = if batches() > 0 && max == 1 && count.is_none() {
            args.refresh(list, arguments, len);
            self.batched(list, &args, arguments, kind)
        } else {
            None
        };
        if batch.is_some() {
            self.window = None;
        }
        // A window of records clamped in one pass (`windows`): for single
        // records without a count buffer, drawn by shaders that store to no
        // buffer. Anything else ends the window: it uses the scratch buffer
        // or may write the arguments.
        const WINDOW_USE: usize = usize::MAX - 0x77;
        let offset = args.offset(arguments);
        let windowed = windows()
            && kind != DISPATCH
            && max == 1
            && count.is_none()
            && !p.stages.iter().any(|stage| stage.translated().stores);
        // Another host list (a new one after a cut, or this one after its
        // reset) has another scratch buffer, or this one's with old bytes.
        if !windowed || list.first_use(WINDOW_USE) {
            self.window = None;
        }
        let same = |w: &Window| w.copy == args.id() && w.kind == kind && w.stride == stride;
        let hit = self
            .window
            .as_ref()
            .filter(|w| same(w) && offset >= w.base)
            .filter(|w| (offset - w.base) % u64::from(w.step) == 0 && (offset - w.base) / u64::from(w.step) < u64::from(w.records))
            .map(|w| (w.scratch.clone(), offset - w.base));
        let (bounded, at) = match batch.or(hit) {
            Some(hit) => hit,
            None => {
                // A record a short step after the last window's last one
                // (the same step as that window's, if it had one): the
                // title walks the buffer, so the ones that step apart
                // after it are clamped with it.
                let (step, records) = match &self.window {
                    Some(w) if windowed && same(w) => {
                        let last = w.base + u64::from(w.records - 1) * u64::from(w.step);
                        let step = offset.saturating_sub(last);
                        let walks = step >= u64::from(stride)
                            && step <= 256
                            && step % 4 == 0
                            && (w.records == 1 || step == u64::from(w.step));
                        if walks {
                            let fit = (args.left(arguments) / step).min(WINDOW_MOST) as u32;
                            (step as u32, (if w.records == 1 { 16 } else { w.records * 2 }).min(fit).max(1))
                        } else {
                            (stride, max)
                        }
                    }
                    _ => (stride, max),
                };
                args.refresh(list, arguments, len.max(u64::from(step) * u64::from(records)));
                if let Some((s, at)) = &counter {
                    s.refresh(list, *at, 4);
                }
                // Bounded first: the clamp binds a compute pipeline of its
                // own and copies clamped active records into a scratch
                // buffer at offset 0.
                let count_arg = counter.as_ref().map(|(s, at)| (&s.buffer, s.offset(*at)));
                // More than the record asked for: a window clamped ahead,
                // whose unfilled slots must not spend the list's budget.
                let bounded = if windowed && records > 1 {
                    crate::indirect::bound_ahead(list, (&args.buffer, offset), (kind, step, records))
                } else {
                    crate::indirect::bound(list, (&args.buffer, offset), count_arg, (kind, step, records))
                };
                let Some(bounded) = bounded else {
                    self.window = None;
                    why("not bounded (no clamp, or arguments not 4-byte aligned)");
                    return false;
                };
                self.host_pipeline = 0;
                self.clear_host_roots(Some(1));
                self.window = windowed.then(|| Window {
                    copy: args.id(),
                    kind,
                    stride,
                    step,
                    base: offset,
                    records,
                    scratch: bounded.clone(),
                });
                (bounded, 0)
            }
        };
        let ran = match kind {
            DRAW | INDEXED => self.prepare(list, kind == INDEXED).is_some(),
            MESH => self.prepare_for(list, false, true).is_some(),
            DISPATCH => self.bind(list, p, true),
            _ => false,
        };
        if !ran {
            why("prepare failed");
            return false;
        }
        #[cfg(feature = "diagnostics")]
        list.note_op(|| {
            self.op_text(format!("indirect kind {kind} max {max} at {arguments:#x}"), kind == DISPATCH)
        });
        #[cfg(feature = "diagnostics")]
        list.ran_indirect(p.pso.as_raw() as usize, &p.name, kind, max, &self.user);
        if kind == MESH {
            self.mesh_scissor(list, true);
        }
        // SAFETY: an open list with everything set; the scratch buffer and
        // host copies are kept alive by the list, and the signature is cached.
        unsafe {
            list.list.ExecuteIndirect(
                &signature,
                max,
                &bounded,
                at,
                counter.as_ref().map(|(s, _)| &s.buffer),
                counter.as_ref().map_or(0, |(s, at)| s.offset(*at)),
            )
        };
        if kind == MESH {
            self.mesh_scissor(list, false);
        }
        if kind == DISPATCH {
            self.buffers_written();
        } else {
            self.drew(list, Some(p));
        }
        // The scratch buffer stays readable as arguments: the next draw of
        // the window reads it with no barrier, and the next clamp moves it
        // back (`crate::indirect`).
        if kind == DISPATCH {
            inc_dispatched();
            // The missed reflection rays' program runs only indirectly (its
            // count comes from the ray binning), so its stand-in follows here;
            // the other roles keep to the direct dispatches they were made at.
            if let Some(role @ crate::ambient::Role::Reflect) = p.stages.first().and_then(|s| s.shader.ambient)
                && crate::ambient::on()
                && self.ambient(list, p, role)
            {
                self.host_pipeline = 0;
                self.clear_host_roots(Some(1));
            }
        } else {
            inc_drawn();
        }
        true
    }
}

/// `DispatchX`: the counts are threads (the console's dispatch initiator bit
/// "use thread dimensions"; DexNom/VIctory bc3cd4b0). Taken for groups, a
/// rehydration stage of the structure builder ran up to 64 times its threads
/// and stored over the structures after its own (runs light-1 to light-9).
const THREAD_DIMENSIONS: u32 = 0x20;

/// `VICTORY_THREAD_DIMENSIONS=0`: such counts are taken for groups, as before.
fn thread_dimensions() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_THREAD_DIMENSIONS").is_none_or(|v| v != "0"))
}

/// The groups of `size` threads that hold `threads`.
fn dispatch_groups(threads: [u32; 3], size: [u32; 3]) -> [u32; 3] {
    std::array::from_fn(|i| threads[i].div_ceil(size[i]))
}

/// Where a compute pipeline's user data has a word the host computes: the
/// root parameter and the dword in it.
fn compute_word(p: &HostPipeline, kind: u32) -> Option<(u32, u32)> {
    let stage = p.stages.first().filter(|_| p.compute)?;
    let (param, _) = stage.user_data?;
    let word = stage.translated().host.user_data.iter().find(|u| u.root == RootType::Other(kind))?;
    Some((param, word.index))
}

#[cfg(test)]
mod thread_tests {
    use super::*;

    #[test]
    fn threads_are_counted_in_the_programs_groups() {
        assert_eq!(dispatch_groups([8847, 1, 1], [64, 1, 1]), [139, 1, 1]);
        assert_eq!(dispatch_groups([74, 1, 1], [64, 1, 1]), [2, 1, 1]);
        assert_eq!(dispatch_groups([32, 1, 1], [32, 1, 1]), [1, 1, 1]);
        assert_eq!(dispatch_groups([0, 12, 9], [64, 4, 4]), [0, 3, 3]);
    }
}

/// The host command signature for one argument of `kind` with records
/// `stride` bytes apart (no root arguments, so no root signature), made
/// once.
fn make_command_signature(kind: u32, stride: u32) -> Option<ID3D12CommandSignature> {
    let argument = D3D12_INDIRECT_ARGUMENT_DESC {
        Type: D3D12_INDIRECT_ARGUMENT_TYPE(kind as i32),
        ..Default::default()
    };
    let desc = D3D12_COMMAND_SIGNATURE_DESC {
        ByteStride: stride,
        NumArgumentDescs: 1,
        pArgumentDescs: &argument,
        NodeMask: 0,
    };
    let mut signature: Option<ID3D12CommandSignature> = None;
    // SAFETY: a description of one argument; no root arguments.
    let result = unsafe {
        crate::host::host()?.device.CreateCommandSignature(
            &desc,
            None::<&ID3D12RootSignature>,
            &mut signature,
        )
    };
    if let Err(e) = result {
        once!(error = %e, kind, stride, "host command signature refused");
        return None;
    }
    signature
}

fn host_signature(kind: u32, stride: u32) -> Option<ID3D12CommandSignature> {
    static CANONICAL: [std::sync::OnceLock<Option<ID3D12CommandSignature>>; 4] = [
        std::sync::OnceLock::new(),
        std::sync::OnceLock::new(),
        std::sync::OnceLock::new(),
        std::sync::OnceLock::new(),
    ];
    let slot = match (kind, stride) {
        (0, 16) => Some(0),
        (1, 20) => Some(1),
        (2, 12) => Some(2),
        (10, 12) => Some(3),
        _ => None,
    };
    if let Some(i) = slot {
        return CANONICAL[i].get_or_init(|| make_command_signature(kind, stride)).clone();
    }
    static MADE: std::sync::RwLock<Vec<((u32, u32), ID3D12CommandSignature)>> =
        std::sync::RwLock::new(Vec::new());
    if let Some((_, s)) = MADE.read().unwrap_or_else(|e| e.into_inner()).iter().find(|(k, _)| *k == (kind, stride)) {
        return Some(s.clone());
    }
    let signature = make_command_signature(kind, stride)?;
    let mut made = MADE.write().unwrap_or_else(|e| e.into_inner());
    if let Some((_, s)) = made.iter().find(|(k, _)| *k == (kind, stride)) {
        return Some(s.clone());
    }
    made.push(((kind, stride), signature.clone()));
    Some(signature)
}

/// Gets what a shader reads or writes through a view ready: buffer data
/// copied, textures moved to the state they need.
pub(crate) fn view_kind(view: &View) -> Option<ResourceType> {
    match view {
        View::Shader(..) | View::Placed(false, ..) => Some(ResourceType::Srv),
        View::Unordered(..) | View::Placed(true, ..) => Some(ResourceType::Uav),
        _ => None,
    }
}

/// Effective dimensions of the plain 2D color views used by the main pass.
fn color_target_size(
    texture: &ID3D12Resource,
    view: Option<&D3D12_RENDER_TARGET_VIEW_DESC>,
) -> Option<(u64, u32)> {
    let mip = match view {
        None => 0,
        // SAFETY: the view dimension selects the active union member.
        Some(view) if view.ViewDimension == D3D12_RTV_DIMENSION_TEXTURE2D => unsafe {
            view.Anonymous.Texture2D.MipSlice
        },
        _ => return None,
    };
    target_size(texture, mip)
}

/// Effective dimensions of the plain 2D depth views used by the main pass.
fn depth_target_size(
    texture: &ID3D12Resource,
    view: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>,
) -> Option<(u64, u32)> {
    let mip = match view {
        None => 0,
        // SAFETY: the view dimension selects the active union member.
        Some(view) if view.ViewDimension == D3D12_DSV_DIMENSION_TEXTURE2D => unsafe {
            view.Anonymous.Texture2D.MipSlice
        },
        _ => return None,
    };
    target_size(texture, mip)
}

fn target_size(texture: &ID3D12Resource, mip: u32) -> Option<(u64, u32)> {
    // SAFETY: the caller holds a live resource.
    let resource = unsafe { texture.GetDesc() };
    if resource.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || resource.DepthOrArraySize != 1
        || resource.SampleDesc.Count != 1
    {
        return None;
    }
    Some((resource.Width.checked_shr(mip).unwrap_or(0).max(1), resource.Height.checked_shr(mip).unwrap_or(0).max(1)))
}

/// The host state a depth view needs of its texture: the read state if the
/// view writes no plane the format has (the title's read-only flags), else
/// the write state.
/// shortcut: whole textures have one state, so a view that writes one of
/// two planes counts as writing.
fn depth_state(texture: &ID3D12Resource, desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>) -> u32 {
    // D16_UNORM and D32_FLOAT: depth formats without a stencil plane.
    const ONE_PLANE: [i32; 2] = [55, 40];
    let Some(desc) = desc else {
        return DEPTH_WRITE;
    };
    let format = if desc.Format.0 == 0 {
        // SAFETY: a live texture; a view without a format has its own.
        unsafe { texture.GetDesc() }.Format.0
    } else {
        desc.Format.0
    };
    let mut needed = D3D12_DSV_FLAG_READ_ONLY_DEPTH.0;
    if !ONE_PLANE.contains(&format) {
        needed |= D3D12_DSV_FLAG_READ_ONLY_STENCIL.0;
    }
    if desc.Flags.0 & needed == needed {
        DEPTH_READ
    } else {
        DEPTH_WRITE
    }
}

/// A few things, up to `N` of them without memory of the heap: what a draw's
/// tables are gone through with, some six lists a stage.
pub(crate) struct Few<T, const N: usize> {
    few: [T; N],
    len: usize,
    /// All of them, if they are more.
    many: Vec<T>,
}

impl<T: Copy + Default, const N: usize> Default for Few<T, N> {
    fn default() -> Self {
        Few { few: [T::default(); N], len: 0, many: Vec::new() }
    }
}

impl<T: Copy, const N: usize> Few<T, N> {
    pub(crate) fn new_with(fill: T) -> Self {
        Few { few: [fill; N], len: 0, many: Vec::new() }
    }
    pub(crate) fn push(&mut self, what: T) {
        if self.many.is_empty() && self.len < N {
            self.few[self.len] = what;
            self.len += 1;
        } else {
            if self.many.is_empty() {
                self.many.extend_from_slice(&self.few);
            }
            self.many.push(what);
        }
    }
}

impl<T, const N: usize> std::ops::Deref for Few<T, N> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        if self.many.is_empty() { &self.few[..self.len] } else { &self.many }
    }
}

impl<T, const N: usize> std::ops::DerefMut for Few<T, N> {
    fn deref_mut(&mut self) -> &mut [T] {
        if self.many.is_empty() { &mut self.few[..self.len] } else { &mut self.many }
    }
}

#[derive(Default)]
struct PopulateAcc {
    static_depth_hit: bool,
    has_depth_tex: bool,
    collected_uavs: Vec<UavAction>,
    uavs_ok: bool,
    tex_mask: SlotMask,
    tex_high: Vec<u32>,
    buf_srv_ready_mask: SlotMask,
    tex_srv_ready_mask: SlotMask,
    tex_srv_depth_mask: SlotMask,
    selected_uav_ran: bool,
    has_unuploaded_tex: bool,
}

struct ReadableOutcome {
    uav: Option<UavAction>,
    cached: Option<CachedStaticEntry>,
    is_buffer: bool,
    is_depth: bool,
    tex_safe: bool,
}

/// `FreshTable` 中预解析的静态 UAV 重放动作（命中时仅重放 UAV，跳过全部静态 SRV）。
#[derive(Clone)]
enum UavAction {
    Buffer {
        shadow: std::sync::Weak<crate::shadow::Shadow>,
        address: u64,
        len: u64,
    },
    Texture(usize),
}

/// `FreshTable` 静态回退缓存的预解析目标与零锁失效凭证（跨代回退时直接复用，跳过 `view_words`/`placed_texture`/`buffer_copy`）。
#[derive(Clone)]
enum CachedStaticTarget {
    Buffer {
        shadow: std::sync::Weak<crate::shadow::Shadow>,
        address: u64,
        len: u64,
        lookup_addr: u64,
        epochs: (u64, u64, u64),
    },
    Texture {
        resource: usize,
        first_mip: u32,
        unordered: bool,
        is_depth: bool,
        epoch: u64,
    },
}

#[derive(Clone)]
struct CachedStaticEntry {
    kind: ResourceType,
    words: [u32; 3],
    target: CachedStaticTarget,
}

/// 从 `ListViews` 的预解析结果构造 `FreshTable` 静态回退缓存条目；
/// 若存在 `mip_deferred`（低 Mip 延迟升清）则不缓存，确保后续绘制仍能补触发 `want_level`。
fn cached_entry_from_listed(
    kind: ResourceType,
    words: [u32; 3],
    target: crate::descriptor::host::ResolvedTarget,
    epoch: crate::descriptor::host::ListViewEpoch,
    mip_deferred: bool,
) -> Option<CachedStaticEntry> {
    if words[0] != crate::descriptor::VIEW_TAG || mip_deferred {
        return None;
    }
    let cached = match (target, epoch) {
        (
            crate::descriptor::host::ResolvedTarget::Buffer { shadow, address, len },
            crate::descriptor::host::ListViewEpoch::Buffer { address: lookup_addr, epochs },
        ) => CachedStaticTarget::Buffer { shadow, address, len, lookup_addr, epochs },
        (
            crate::descriptor::host::ResolvedTarget::Texture {
                resource,
                first_mip,
                unordered,
                is_depth,
            },
            crate::descriptor::host::ListViewEpoch::Texture { resource: ep_res, epoch },
        ) if resource == ep_res
            && ((kind == ResourceType::Srv && !unordered) || (kind == ResourceType::Uav && unordered)) =>
        {
            CachedStaticTarget::Texture { resource, first_mip, unordered, is_depth, epoch }
        }
        _ => return None,
    };
    Some(CachedStaticEntry { kind, words, target: cached })
}

/// `validate_cached_static_target` 返回的已校验存活目标：缓冲分支直接携带单次 `Weak::upgrade()` 得到的
/// `Arc<Shadow>`，供 `replay_cached_static_entry` 原地复用，彻底消除校验与重放两次重复 `upgrade + drop`。
enum ValidCachedTarget {
    Buffer {
        shadow: std::sync::Arc<crate::shadow::Shadow>,
        address: u64,
        len: u64,
    },
    Texture {
        resource: usize,
        first_mip: u32,
        unordered: bool,
        is_depth: bool,
    },
}

/// 校验缓存的静态解析条目是否仍与当前记录/缓冲分片代/纹理分片代及 `!sh.is_invalidated()` 一致（无锁单次升级）。
#[inline]
fn validate_cached_static_target(entry: &CachedStaticEntry) -> Option<ValidCachedTarget> {
    if entry.words[0] != crate::descriptor::VIEW_TAG
        || !crate::descriptor::is_view_live(entry.words[1], entry.words[2])
    {
        return None;
    }
    match &entry.target {
        CachedStaticTarget::Buffer { shadow, address, len, lookup_addr, epochs } => {
            if crate::shadow::buffer_epochs(*lookup_addr) != *epochs {
                return None;
            }
            let sh = shadow.upgrade()?;
            if sh.is_invalidated() {
                return None;
            }
            Some(ValidCachedTarget::Buffer {
                shadow: sh,
                address: *address,
                len: *len,
            })
        }
        CachedStaticTarget::Texture { resource, first_mip, unordered, is_depth, epoch } => {
            if crate::resource::tex_desc_epoch(*resource) != *epoch {
                return None;
            }
            Some(ValidCachedTarget::Texture {
                resource: *resource,
                first_mip: *first_mip,
                unordered: *unordered,
                is_depth: *is_depth,
            })
        }
    }
}

/// 校验缓存的静态解析条目是否仍有效（单测辅助，复用 `validate_cached_static_target` 单次升级口径）。
#[cfg(test)]
fn cached_static_target_valid(entry: &CachedStaticEntry) -> bool {
    validate_cached_static_target(entry).is_some()
}

/// 判定 `FreshTable` miss 的 Pass 1 是否可直接快跳 Pass 2（零 `ResolvedUse` 构建、零 `SlotPost` 入队）。
#[inline]
fn pass1_can_skip_post(
    cbv_direct: u8,
    can_fast_epoch: bool,
    listed_kind: Option<ResourceType>,
    eff_kind: Option<ResourceType>,
    srv_ready_hit: bool,
    tabled_ok: bool,
) -> bool {
    cbv_direct == 0
        && can_fast_epoch
        && listed_kind != Some(ResourceType::Cbv)
        && tabled_ok
        && (eff_kind.is_none() || srv_ready_hit)
}

/// 判定 `FreshTable` 内容去重命中新标题表址时是否仍需对某纹理槽调用 `host.mirror_after`：
/// 仅当该纹理槽被本绘制使用且宿主槽尚未满足 `is_quick_texture_ready`（`quick == key && kept_raw != 0`）时才需调用。
#[inline]
fn fresh_table_needs_mirror_after(used_tex: bool, quick_tex_ready: bool) -> bool {
    used_tex && !quick_tex_ready
}

/// 判定本表准备前后是否未发生代数推进（含同表静态 UAV 或 `selected` 动态 UAV 改代）：
/// 仅在 `!selected_uav_ran && ep_after == ep_before` 时允许提交对应侧 SRV 掩码跨 PSO 复用。
#[inline]
fn fresh_table_can_commit_srv_mask(ep_before: u64, ep_after: u64, selected_uav_ran: bool) -> bool {
    !selected_uav_ran && ep_after == ep_before
}

/// `tables()` Pass 1（集中描述符入批）向 Pass 2（`readable`/`mirror_after`/回退）传递的槽级后置任务。
enum SlotPost {
    ListedHit {
        k: u32,
        slot_idx: u32,
        words: [u32; 3],
        listed: crate::descriptor::host::Listed,
        resolved: Option<crate::descriptor::host::ResolvedUse>,
        used_kind: Option<ResourceType>,
        is_selected: bool,
    },
    InlineConstant {
        index: u32,
        address: u64,
        size: u32,
    },
    ConstantCopy {
        index: u32,
        address: u64,
        size: u32,
        shadow_absent: bool,
    },
    Fallback {
        k: u32,
        index: u32,
        words: [u32; 3],
        used_kind: Option<ResourceType>,
        is_selected: bool,
    },
}

thread_local! {
    /// 线程局部复用的 `SlotPost` 缓冲，避免每张 `FreshTable` miss 表分配一次堆 `Vec`。
    static LISTED_POST: std::cell::RefCell<Vec<SlotPost>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// `FreshTable` 罕见冷字段（仅当存在 `k >= 256` 高位槽、静态 UAV 或跨代静态缓存时按需装箱分配）。
#[derive(Default)]
struct FreshTableCold {
    tex_high: Vec<u32>,
    srv_ready_high_buf_ep: u64,
    srv_ready_high_tex_ep: u64,
    srv_ready_high: Vec<((usize, u8, usize, usize), bool)>,
    uav_plan: (usize, u8),
    uavs: Option<Vec<UavAction>>,
    static_plans: Vec<((usize, u8), Vec<CachedStaticEntry>)>,
}

impl FreshTableCold {
    #[inline]
    fn has_static_plan(&self, plan_slot: (usize, u8)) -> bool {
        self.static_plans.iter().any(|(p, _)| *p == plan_slot)
    }
}

/// A table made afresh in dynamic slots, in a list ([`State::tables`]).
struct FreshTable {
    first: u32,
    /// 最近登记过 `slots_tabled`/`texture_slot_tabled` 的至多 4 个标题表地址（零堆分配）。
    last_tables: [u64; 4],
    last_table_next: u8,
    /// 是否已完成 `0..n` 全量物化（`n > 256` 或 `has_high_used` 时为 `true`）。
    populated_all: bool,
    /// `tex_srv_ready_mask` 中是否包含深度纹理（`false` 时 `tested_depth` 翻转不失效纹理 SRV 掩码）。
    has_depth_tex: bool,
    /// 动态槽中已物化的 `k < 256` 槽位掩码（惰性按需补齐）。
    populated_mask: SlotMask,
    /// 表内偏移 `k < 256` 的纹理槽位掩码（零堆分配）。
    tex_mask: SlotMask,
    /// 缓冲 SRV 就绪掩码对应的 `list.buf_epoch()`。
    buf_srv_epoch: u64,
    /// 在 `buf_srv_epoch` 下已就绪的 `k < 256` 缓冲 SRV 掩码（跨 PSO 共享，不受纹理/深度切换影响）。
    buf_srv_ready_mask: SlotMask,
    /// 纹理 SRV 就绪掩码对应的 `list.write_epoch()`。
    tex_srv_epoch: u64,
    /// `tex_srv_ready_mask` / `tex_srv_depth_hit_mask` 对应的 `TESTED_DEPTH.0`（仅 `has_depth_tex` 为真时生效）。
    tex_srv_ready_depth: usize,
    /// 在 `tex_srv_epoch`（及 `has_depth_tex` 时的 `tex_srv_ready_depth`）下已就绪的 `k < 256` 纹理 SRV 掩码。
    tex_srv_ready_mask: SlotMask,
    /// `tex_srv_ready_mask` 中命中 `tex_srv_ready_depth` 的深度纹理掩码。
    tex_srv_depth_hit_mask: SlotMask,
    /// 按需装箱的冷字段（无 UAV 且 `n <= 256` 的普通表保持 `None` 零堆分配）。
    cold: Option<Box<FreshTableCold>>,
}

impl FreshTable {
    const MAX_STATIC_PLANS: usize = 4;

    /// `FreshTable` miss 构造器：全内联零堆分配（`cold == None`）。
    fn new_on_miss(first: u32, last_table: u64) -> Self {
        Self {
            first,
            last_tables: [last_table, 0, 0, 0],
            last_table_next: 1,
            populated_all: false,
            has_depth_tex: false,
            populated_mask: SlotMask::empty(),
            tex_mask: SlotMask::empty(),
            buf_srv_epoch: 0,
            buf_srv_ready_mask: SlotMask::empty(),
            tex_srv_epoch: 0,
            tex_srv_ready_depth: 0,
            tex_srv_ready_mask: SlotMask::empty(),
            tex_srv_depth_hit_mask: SlotMask::empty(),
            cold: None,
        }
    }

    #[inline]
    fn cold_mut(&mut self) -> &mut FreshTableCold {
        self.cold.get_or_insert_with(|| Box::new(FreshTableCold::default()))
    }

    #[inline]
    fn seen_table(&self, table: u64) -> bool {
        table != 0 && self.last_tables.contains(&table)
    }

    #[inline]
    fn note_table(&mut self, table: u64) {
        if table == 0 || self.last_tables.contains(&table) {
            return;
        }
        let idx = usize::from(self.last_table_next & 3);
        self.last_tables[idx] = table;
        self.last_table_next = self.last_table_next.wrapping_add(1);
    }

    #[inline]
    fn reset_buf_srv_state(&mut self, buf_epoch: u64) {
        self.buf_srv_epoch = buf_epoch;
        self.buf_srv_ready_mask = SlotMask::empty();
        if let Some(cold) = self.cold.as_deref_mut() {
            cold.srv_ready_high.clear();
            cold.srv_ready_high_buf_ep = buf_epoch;
        }
    }

    #[inline]
    fn reset_tex_srv_state(&mut self, tex_epoch: u64, depth: usize) {
        self.tex_srv_epoch = tex_epoch;
        self.tex_srv_ready_depth = depth;
        self.tex_srv_ready_mask = SlotMask::empty();
        self.tex_srv_depth_hit_mask = SlotMask::empty();
        self.has_depth_tex = false;
        if let Some(cold) = self.cold.as_deref_mut() {
            cold.srv_ready_high.clear();
            cold.srv_ready_high_tex_ep = tex_epoch;
        }
    }

    #[inline]
    fn commit_buf_srv(
        &mut self,
        buf_ep_before: u64,
        buf_ep_after: u64,
        selected_uav_ran: bool,
        add_buf_mask: SlotMask,
    ) {
        if self.buf_srv_epoch != buf_ep_after {
            self.reset_buf_srv_state(buf_ep_after);
        }
        if fresh_table_can_commit_srv_mask(buf_ep_before, buf_ep_after, selected_uav_ran) {
            self.buf_srv_ready_mask.or_assign(add_buf_mask);
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn commit_tex_srv(
        &mut self,
        tex_ep_before: u64,
        tex_ep_after: u64,
        depth: usize,
        selected_uav_ran: bool,
        add_tex_mask: SlotMask,
        add_depth_mask: SlotMask,
        add_has_depth_tex: bool,
    ) {
        if self.tex_srv_epoch != tex_ep_after || (self.has_depth_tex && self.tex_srv_ready_depth != depth) {
            self.reset_tex_srv_state(tex_ep_after, depth);
        }
        if fresh_table_can_commit_srv_mask(tex_ep_before, tex_ep_after, selected_uav_ran)
            && !add_tex_mask.is_empty()
        {
            if add_has_depth_tex {
                if !self.has_depth_tex {
                    self.tex_srv_ready_depth = depth;
                }
                self.has_depth_tex = true;
            }
            self.tex_srv_ready_mask.or_assign(add_tex_mask);
            self.tex_srv_depth_hit_mask.or_assign(add_depth_mask.intersect(add_tex_mask));
        }
    }

    /// 计算在 `(buf_ep, tex_ep, depth)` 下当前仍然有效的联合 SRV 就绪位图与深度命中位图。
    #[inline]
    fn effective_srv_ready(&self, buf_ep: u64, tex_ep: u64, depth: usize) -> (SlotMask, SlotMask) {
        let buf_ok = self.buf_srv_epoch == buf_ep;
        let tex_ok = self.tex_srv_epoch == tex_ep
            && (!self.has_depth_tex || self.tex_srv_ready_depth == depth);
        let mut ready = SlotMask::empty();
        let mut depth_hits = SlotMask::empty();
        if buf_ok {
            ready.or_assign(self.buf_srv_ready_mask);
        }
        if tex_ok {
            ready.or_assign(self.tex_srv_ready_mask);
            if self.has_depth_tex {
                depth_hits = self.tex_srv_depth_hit_mask;
            }
        }
        (ready, depth_hits)
    }

    /// 检查 `want_mask` 全部 `k < 256` 静态 SRV 在 `(buf_ep, tex_ep, depth)` 下是否已由任意 PSO 就绪。
    #[inline]
    fn srv_mask_ready(
        &self,
        buf_ep: u64,
        tex_ep: u64,
        depth: usize,
        want_mask: SlotMask,
        has_high: bool,
    ) -> Option<bool> {
        if has_high {
            return None;
        }
        if want_mask.is_empty() {
            return Some(false);
        }
        let (ready, depth_hits) = self.effective_srv_ready(buf_ep, tex_ep, depth);
        if want_mask.is_subset_of(ready) {
            Some(want_mask.intersects(depth_hits))
        } else {
            None
        }
    }

    #[inline]
    fn high_srv_ready(
        &self,
        buf_ep: u64,
        tex_ep: u64,
        reader: (usize, u8, usize, usize),
    ) -> Option<bool> {
        let cold = self.cold.as_deref()?;
        if cold.srv_ready_high_buf_ep == buf_ep && cold.srv_ready_high_tex_ep == tex_ep {
            cold.srv_ready_high.iter().find(|(r, _)| *r == reader).map(|&(_, d)| d)
        } else {
            None
        }
    }

    fn note_high_srv(
        &mut self,
        buf_ep: u64,
        tex_ep: u64,
        reader: (usize, u8, usize, usize),
        depth_hit: bool,
    ) {
        let cold = self.cold_mut();
        if cold.srv_ready_high_buf_ep != buf_ep || cold.srv_ready_high_tex_ep != tex_ep {
            cold.srv_ready_high.clear();
            cold.srv_ready_high_buf_ep = buf_ep;
            cold.srv_ready_high_tex_ep = tex_ep;
        }
        if cold.srv_ready_high.len() < 16 && !cold.srv_ready_high.iter().any(|(r, _)| *r == reader) {
            cold.srv_ready_high.push((reader, depth_hit));
        }
    }

    fn take_static_plan(&mut self, plan_slot: (usize, u8)) -> Option<Vec<CachedStaticEntry>> {
        let cold = self.cold.as_deref_mut()?;
        let pos = cold.static_plans.iter().position(|(p, _)| *p == plan_slot)?;
        Some(cold.static_plans.swap_remove(pos).1)
    }

    fn put_static_plan(&mut self, plan_slot: (usize, u8), entries: Vec<CachedStaticEntry>) {
        let cold = self.cold_mut();
        if let Some((_, existing)) = cold.static_plans.iter_mut().find(|(p, _)| *p == plan_slot) {
            *existing = entries;
            return;
        }
        if cold.static_plans.len() >= Self::MAX_STATIC_PLANS {
            cold.static_plans.remove(0);
        }
        cold.static_plans.push((plan_slot, entries));
    }
}

/// Whether a table a list reads again, with nothing changed in the list
/// since, is left as it is (`VICTORY_READY_ONCE=0`: every entry is gone
/// through again at every draw).
fn ready_once() -> bool {
    crate::toggled!("VICTORY_READY_ONCE")
}

/// 128 位描述符表内容指纹：双路独立无依赖 64 位 `u128` 乘法折叠，两路并行发射且碰撞概率 < 2^-128。
#[derive(Clone, Copy, Default)]
struct RecordHash(u64, u64);

impl RecordHash {
    #[inline]
    fn add(&mut self, [a, b, c]: [u32; 3]) {
        #[inline(always)]
        fn fold(x: u64, y: u64) -> u64 {
            let p = u128::from(x) * u128::from(y);
            p as u64 ^ (p >> 64) as u64
        }
        let words = u64::from(a) << 32 | u64::from(b);
        let c64 = u64::from(c);
        self.0 = fold(
            self.0.rotate_left(23) ^ words ^ 0x2d35_8dcc_aa6c_78a5,
            0x8bb8_4b93_962e_acc9 ^ c64,
        );
        self.1 = fold(
            self.1.rotate_left(29) ^ c64 ^ 0x9e37_79b9_7f4a_7c15,
            0xbf58_476d_1ce4_e5b9 ^ words,
        );
    }
}

#[inline]
fn replay_buffer_uav(list: &HostList, shadow: &std::sync::Arc<crate::shadow::Shadow>, address: u64, len: u64) {
    if STORES.get() || !write_skip() {
        #[cfg(feature = "diagnostics")]
        crate::host::wide_write(address, len, 0);
        shadow.gpu_writes(list, address, len);
        note_write(address, len);
        crate::port_cbv::mark_gpu_written(shadow.id());
        GPU_WRITE_GEN.set(GPU_WRITE_GEN.get().wrapping_add(1));
    } else {
        #[cfg(feature = "diagnostics")]
        {
            crate::copystat::add(crate::copystat::C::GpuWritesLeftOut, 1);
            crate::copystat::add(crate::copystat::C::GpuWritesLeftOutBytes, len);
        }
    }
}

/// 执行纹理 SRV 读取准备（别名拷贝、`upload_from_with`、`twin_use_with` 与状态切换）。
/// 返回 `true` 表示目标纹理对本列表着色器可读且绝非未初始化回收显存；返回 `false` 表示从未首传且本次未能排入有效上传。
#[inline]
fn readable_texture_srv(list: &HostList, resource: usize, first_mip: u32) -> bool {
    let this = resource as This;
    let aliased = crate::resource::alias_of(this)
        .is_some_and(|source| crate::texture::alias(list, this, source));
    let Some((copy, twin)) = crate::resource::host_copy_and_twin(this) else {
        let (tested, _) = TESTED_DEPTH.get();
        if tested != 0 && tested == resource {
            TESTED_DEPTH.set((tested, true));
        }
        return true;
    };
    let tex_safe = if !aliased && copy.flags() & 0x7 == 0 {
        crate::texture::upload_from_with(list, this, &copy, first_mip)
    } else {
        true
    };
    list.twin_use_with(&copy, twin.as_ref(), false, false);
    let (tested, _) = TESTED_DEPTH.get();
    let state = if tested != 0 && tested == resource {
        TESTED_DEPTH.set((tested, true));
        DEPTH_READ | SHADER_RESOURCE
    } else {
        SHADER_RESOURCE
    };
    #[cfg(feature = "diagnostics")]
    if tracing::enabled!(tracing::Level::DEBUG) {
        // SAFETY: a live resource.
        let d = unsafe { copy.texture.GetDesc() };
        if d.Flags.0 & 7 == 0 {
            tracing::debug!(
                resource = format_args!("{resource:#x}"),
                ?d,
                "a shader reads a texture the title fills"
            );
        }
    }
    crate::list::ensure_state_with(list, copy, state);
    tex_safe
}

#[inline]
fn replay_texture_uav(list: &HostList, resource: usize) {
    const UNORDERED_ACCESS: u32 = 0x8;
    let this = resource as This;
    #[cfg(feature = "diagnostics")]
    crate::capture::note_target(this);
    list.texture_written(this);
    if let Some((copy, twin)) = crate::resource::host_copy_and_twin(this)
        && !list.twin_use_with(&copy, twin.as_ref(), true, true)
    {
        crate::list::ensure_state_with(list, copy, UNORDERED_ACCESS);
    }
}


/// The pixel shaders whose draws get their slots listed
/// ([`State::slots_text`]): `VICTORY_LIST_SLOTS`, hash prefixes separated
/// by commas. None by default.
#[cfg(feature = "diagnostics")]
fn list_slots() -> &'static [String] {
    static LIST: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    LIST.get_or_init(|| {
        std::env::var("VICTORY_LIST_SLOTS")
            .unwrap_or_default()
            .split(',')
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .collect()
    })
}

/// A fingerprint of the 4 KiB of title memory at `at` (FNV-1a, 64 bits; of
/// 4 KiB of zeros it is always the same value, which `slots.py` knows), or
/// "unreadable".
#[cfg(feature = "diagnostics")]
fn print_4k(at: u64) -> String {
    let mut bytes = [0u8; 4096];
    if at == 0 || !crate::host::read_into(at as *const u8, &mut bytes) {
        return "unreadable".into();
    }
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for b in bytes {
        hash = (hash ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}")
}

/// The `bytes` of title memory at `at`: how many are mapped, and the
/// fingerprints of the first and the last 4 KiB (a texture's smallest
/// levels lie first, its largest last).
#[cfg(feature = "diagnostics")]
fn memory_state(at: u64, bytes: u64) -> String {
    let mapped = crate::texture::mapped_bytes(at as *const u8, bytes as usize);
    let last = at + bytes.saturating_sub(4096);
    format!("memory={at:#x} mapped={mapped}/{bytes} first4k={} last4k={}", print_4k(at), print_4k(last))
}

/// Title texture `this` for the frame listing: its size, whether it has a
/// host copy (not made here), its staging buffer's state, whether the host
/// copied into it, and its memory ([`memory_state`]).
#[cfg(feature = "diagnostics")]
fn texture_state(this: This) -> String {
    let Some((at, desc)) = crate::resource::texture_memory(this) else {
        return "not a texture".into();
    };
    // SAFETY: 56 bytes in the description's layout.
    let words = unsafe { std::ptr::from_ref(&desc).cast::<[u32; 14]>().read_unaligned() };
    let bytes = crate::resource::placed_bytes(&words).unwrap_or(0);
    let staged = match crate::texture::staged_state(this) {
        Some((uploaded, dirty)) => format!("staged=yes uploaded={uploaded} dirty={dirty}"),
        None => "staged=no".into(),
    };
    format!(
        "{}x{} f{} levels={} host_copy={} {staged} host_written={} title_fills={} {}",
        u64::from(words[4]) | u64::from(words[5]) << 32,
        words[6],
        words[8],
        words[7] >> 16,
        crate::resource::host_made(this).is_some(),
        crate::texture::host_wrote(this as usize),
        crate::resource::title_fills(this),
        memory_state(at as u64, bytes)
    )
}

/// A view of the title's heap for the frame listing: a texture with its
/// state ([`texture_state`]; a placed one that has no resource yet with
/// its memory alone), anything else in a few words.
#[cfg(feature = "diagnostics")]
fn view_state(view: Option<&View>) -> String {
    match view {
        None => "no view".into(),
        Some(View::Placed(false, r, d)) if r[0] != 1 => {
            let address = u64::from(d[10]) | u64::from(d[11]) << 32;
            let state = match crate::resource::texture_at_made(address, r) {
                Some(this) => texture_state(this),
                None => format!(
                    "{}x{} f{} levels={} resource=none {}",
                    u64::from(r[4]) | u64::from(r[5]) << 32,
                    r[6],
                    r[8],
                    r[7] >> 16,
                    memory_state(address, crate::resource::placed_bytes(r).unwrap_or(0))
                ),
            };
            // (Last, so that readers of the older lines still find
            // theirs: the level the view starts at, and how many it shows.)
            format!("placed texture view_format={} {state} view_levels={}+{}", d[0], d[4], d[5] as i32)
        }
        Some(View::Shader(r, d)) if crate::resource::texture_memory(*r as This).is_some() => {
            format!(
                "texture object {r:#x} view_format={} {} view_levels={}",
                d.as_ref().map_or(0, |d| d[0]),
                texture_state(*r as This),
                d.as_ref().map_or("all".to_owned(), |d| format!("{}+{}", d[4], d[5] as i32))
            )
        }
        Some(v) => format!("{v:?}").chars().take(80).collect(),
    }
}

/// A view in a few words (diagnostics builds).
#[cfg(feature = "diagnostics")]
fn describe(view: Option<&View>) -> String {
    let texture = |r: This| {
        crate::resource::host_made(r).map(|t| {
            // SAFETY: a live resource.
            let d = unsafe { t.GetDesc() };
            format!("{}x{} f{} flags {:#x} of {r:?}", d.Width, d.Height, d.Format.0, d.Flags.0)
        })
    };
    match view {
        None => "no view".into(),
        Some(v @ View::Shader(r, _)) => texture(*r as This)
            .unwrap_or_else(|| format!("buffer {:?}", crate::descriptor::host::buffer_range(v))),
        Some(v @ View::Unordered(r, ..)) => match texture(*r as This) {
            Some(t) => format!("uav texture {t}"),
            None => format!(
                "uav resource {r:#x} buffer {:?}",
                crate::descriptor::host::buffer_range(v)
            ),
        },
        Some(View::Placed(u, r, d)) => format!(
            "placed uav={u} dim {} {}x{} f{} layout {:#x} at {:#x}",
            r[0],
            u64::from(r[4]) | u64::from(r[5]) << 32,
            r[6],
            r[8],
            r[11],
            u64::from(d[10]) | u64::from(d[11]) << 32
        ),
        // The first four values, as a colour rectangle's constants are.
        Some(View::Constant(address, size))
            if *size >= 16 && crate::texture::committed(*address as *const u8, 16) =>
        {
            // SAFETY: 16 committed bytes of title memory.
            let v = unsafe { (*address as *const [f32; 4]).read_unaligned() };
            format!("Constant({address:#x}, {size}) {v:?}")
        }
        Some(v) => format!("{v:?}").chars().take(60).collect(),
    }
}

/// The console's own primitive topologies.
const TRIANGLE_FAN: u32 = 6;
const RECTANGLES: u32 = 17;
const LINE_LOOP: u32 = 18;
const QUADS: u32 = 19;
const QUAD_STRIP: u32 = 20;

/// Fixed-function state, straight onto the host list.
pub(crate) fn viewports(list: &HostList, viewports: &[D3D12_VIEWPORT]) {
    // SAFETY: an open list.
    unsafe { list.list.RSSetViewports(viewports) };
}

pub(crate) fn scissors(list: &HostList, rects: &[RECT]) {
    // SAFETY: an open list.
    unsafe { list.list.RSSetScissorRects(rects) };
}

pub(crate) fn blend_factor(list: &HostList, factor: Option<&[f32; 4]>) {
    // SAFETY: an open list.
    unsafe { list.list.OMSetBlendFactor(factor) };
}

pub(crate) fn stencil_ref(list: &HostList, reference: u32) {
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || format!("STENCIL REF {reference:#x}"));
    // SAFETY: an open list.
    unsafe { list.list.OMSetStencilRef(reference) };
}

pub(crate) fn depth_bounds(list: &HostList, min: f32, max: f32) {
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || {
        format!("DEPTH BOUNDS {min}..{max}")
    });
    if crate::host::host().is_some_and(|h| h.depth_bounds())
        && let Ok(l1) = list.list.cast::<ID3D12GraphicsCommandList1>()
    {
        // SAFETY: an open list on a device that supports depth bounds.
        unsafe { l1.OMSetDepthBounds(min, max) };
    }
}

/// The longest wait, in milliseconds, between two looks at a texture slot
/// whose memory is not there yet (`VICTORY_TEXTURE_LOOK_MS`; unset: 350 ms;
/// `0`: legacy pass-based `4000 / took` which often saturated to 256 frames /
/// 15-32 s and left streamed cutscene & open-world textures missing or gray).
fn look_ms() -> Option<u64> {
    static MS: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        let ms = match std::env::var("VICTORY_TEXTURE_LOOK_MS") {
            Ok(v) => match v.trim().parse::<u64>() {
                Ok(0) => return None,
                Ok(ms) => ms,
                Err(_) => 350,
            },
            Err(_) => 350,
        };
        tracing::info!(ms, "texture slots waiting for their memory are looked at at least this often (VICTORY_TEXTURE_LOOK_MS)");
        Some(ms)
    })
}

/// The milliseconds of a frame lately (a mean over the last frames), from
/// the pass's frame number and clock.
fn frame_ms(frame: u64, now: u64) -> u64 {
    use std::sync::Mutex;
    static LAST: Mutex<(u64, u64, f64)> = Mutex::new((0, 0, 50.0));
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let (was_frame, was_ms, mean) = *last;
    if frame > was_frame {
        if was_frame != 0 {
            let each = now.saturating_sub(was_ms) as f64 / (frame - was_frame) as f64;
            last.2 = mean * 0.9 + each.clamp(1.0, 2000.0) * 0.1;
        }
        last.0 = frame;
        last.1 = now;
    }
    (last.2 as u64).max(1)
}

/// Per-frame texture staging byte budget scaled from the adapter's local VRAM
/// budget (`None` keeps the 192 MiB 12 GiB baseline).
fn staging_budget_per_frame(vram_budget: Option<u64>) -> u64 {
    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;
    match vram_budget {
        Some(budget) if budget <= 6 * GIB => 96 * MIB,
        Some(budget) if budget >= 20 * GIB => 384 * MIB,
        Some(budget) if budget > 12 * GIB => 256 * MIB,
        _ => 192 * MIB,
    }
}

#[cfg(test)]
mod tests {
    use super::{
        AHEAD_DEFER_FP_FRESH_THRESHOLD, BACKLOG_TEXTURE_STAGE_MS, BAKE_TEXTURE_STAGE_MS,
        CleanPassOutcome, CleanTexturePassTracker, DEFAULT_TEXTURE_STAGE_MS,
        DEFERRED_RECHECK_FINGERPRINT, EARLY_CATCHUP_FRESH_THRESHOLD, HeapTextureBudgetInput,
        HeapTexturePassCache, LOW_FPS_FRAME_MS_THRESHOLD, LOW_FPS_TEXTURE_STAGE_MS,
        NON_BAKE_BACKLOG_DUE_THRESHOLD, TEXTURE_CATCHUP_THRESHOLD, heap_texture_pass_budget,
        next_recheck_after_unchanged, next_texture_recheck, recheck_schedule_plan,
        should_defer_ahead_fingerprint, staging_budget_per_frame,
    };

    #[test]
    fn only_previously_changed_textures_keep_the_final_recheck_interval() {
        for changed in [false, true] {
            assert_eq!(next_texture_recheck(0, changed), Some((1, 12)));
            assert_eq!(next_texture_recheck(1, changed), Some((2, 40)));
            assert_eq!(next_texture_recheck(2, changed), Some((3, 120)));
            assert_eq!(next_texture_recheck(3, changed), Some((4, 400)));
        }
        assert_eq!(next_texture_recheck(4, false), None);
        let (looks, wait) = next_texture_recheck(4, true).unwrap();
        assert_eq!((looks, wait), (4, 400));
        assert_eq!(next_texture_recheck(looks, true), Some((4, 400)));
    }

    #[test]
    fn unaliased_changed_in_place_slots_retire_at_final_stage() {
        // 前 4 个阶段推进时不应触发昂贵的别名查询。
        for looks in 0..4u8 {
            for changed in [false, true] {
                let mut queried = false;
                let next = next_recheck_after_unchanged(looks, changed, || {
                    queried = true;
                    false
                });
                assert!(next.is_some());
                assert!(!queried);
            }
        }
        // 非 changed_in_place 到达末档直接退休，也不必查别名。
        let mut queried = false;
        assert_eq!(
            next_recheck_after_unchanged(4, false, || {
                queried = true;
                true
            }),
            None
        );
        assert!(!queried);
        // 别名已解除的旧 changed_in_place 槽位在末档退休，停止 400 帧永久循环。
        let mut queried = false;
        assert_eq!(
            next_recheck_after_unchanged(4, true, || {
                queried = true;
                false
            }),
            None
        );
        assert!(queried);
        // 仍存在跨地址别名的槽位继续保留 400 帧复查。
        assert_eq!(next_recheck_after_unchanged(4, true, || true), Some((4, 400)));
    }

    #[test]
    fn already_shown_same_uses_single_confirmation_recheck_and_exits() {
        // 已绑定且字节未变的非别名槽位只排 1 次 +4 帧确认复查，未变后立刻退出队列。
        let (start_looks, wait, mark_changed) = recheck_schedule_plan(true, false, false, false, 4);
        assert_eq!((start_looks, wait, mark_changed), (4, 4, false));
        assert_eq!(next_recheck_after_unchanged(start_looks, mark_changed, || true), None);

        // 别名、新绑定、曾静默改写或烘焙场景仍走完整 5 轮排期。
        assert_eq!(recheck_schedule_plan(true, true, false, false, 4), (0, 4, true));
        assert_eq!(recheck_schedule_plan(false, false, false, false, 4), (0, 4, false));
        assert_eq!(recheck_schedule_plan(true, false, true, false, 1), (0, 1, true));
        assert_eq!(recheck_schedule_plan(true, false, false, true, 4), (0, 4, false));
    }

    #[test]
    fn pass_cache_deduplicates_reads_and_invalidates_on_upload() {
        let mut cache = HeapTexturePassCache::default();

        // 1. 指纹缓存命中与上传后强制刷新。
        let mut fp_calls = 0;
        assert_eq!(
            cache.fingerprint(0x1000_0000, 0x4000, |_, _| {
                fp_calls += 1;
                0x1111
            }),
            0x1111
        );
        assert_eq!(
            cache.fingerprint(0x1000_0000, 0x4000, |_, _| {
                fp_calls += 1;
                0x2222
            }),
            0x1111
        );
        assert_eq!(fp_calls, 1);
        assert_eq!(
            cache.refresh_fingerprint(0x1000_0000, 0x4000, |_, _| {
                fp_calls += 1;
                0x3333
            }),
            0x3333
        );
        assert_eq!(
            cache.fingerprint(0x1000_0000, 0x4000, |_, _| {
                fp_calls += 1;
                0x4444
            }),
            0x3333
        );
        assert_eq!(fp_calls, 2);

        // 2. mapped_bytes 与 64 KiB 对齐的别名查询去重。
        let mut map_calls = 0;
        assert_eq!(
            cache.mapped_bytes(0x2000_0000, 0x8000, |_, _| {
                map_calls += 1;
                0x8000
            }),
            0x8000
        );
        assert_eq!(
            cache.mapped_bytes(0x2000_0000, 0x8000, |_, _| {
                map_calls += 1;
                0
            }),
            0x8000
        );
        assert_eq!(map_calls, 1);

        let mut alias_calls = 0;
        assert!(cache.is_aliased(0x3000_1200, 0x2000, |s, e| {
            alias_calls += 1;
            assert_eq!((s, e), (0x3000_0000, 0x3000_3200));
            true
        }));
        // 同一对齐起点与终点应命中缓存。
        assert!(cache.is_aliased(0x3000_1200, 0x2000, |_, _| {
            alias_calls += 1;
            false
        }));
        assert_eq!(alias_calls, 1);

        // 3. unchanged 仅缓存正命中，false 不缓存，且上传失效同资源所有 mip。
        let mut unchanged_calls = 0;
        assert!(!cache.unchanged_hit(0xabc0, 0, || {
            unchanged_calls += 1;
            false
        }));
        assert!(cache.unchanged_hit(0xabc0, 0, || {
            unchanged_calls += 1;
            true
        }));
        assert!(cache.unchanged_hit(0xabc0, 0, || {
            unchanged_calls += 1;
            false
        }));
        assert!(cache.unchanged_hit(0xabc0, 2, || {
            unchanged_calls += 1;
            true
        }));
        assert!(cache.unchanged_hit(0xdef0, 0, || {
            unchanged_calls += 1;
            true
        }));
        assert_eq!(unchanged_calls, 4);

        cache.invalidate_unchanged(0xabc0);
        // 0xabc0 的 mip 0 和 mip 2 均已失效，0xdef0 保持命中。
        assert!(!cache.unchanged_hit(0xabc0, 0, || {
            unchanged_calls += 1;
            false
        }));
        assert!(!cache.unchanged_hit(0xabc0, 2, || {
            unchanged_calls += 1;
            false
        }));
        assert!(cache.unchanged_hit(0xdef0, 0, || {
            unchanged_calls += 1;
            false
        }));
        assert_eq!(unchanged_calls, 6);
    }

    #[test]
    fn pass_cache_bypasses_and_invalidates_unchanged_for_partly_and_changed_in_place() {
        let mut cache = HeapTexturePassCache::default();

        // 1. S1 为 partly 槽位时返回 true 也不得写入 unchanged_ok，避免并发改写后 S2 命中过期正命中。
        let mut calls = 0;
        assert!(cache.check_unchanged(0xabc0, 0, false, false, true, || {
            calls += 1;
            true
        }));
        assert!(!cache.check_unchanged(0xabc0, 0, false, false, false, || {
            calls += 1;
            false
        }));
        assert_eq!(calls, 2);

        // 2. S1 普通槽位写入正命中缓存后，并发写入触发 S2 changed_in_place：
        //    S2 必须失效同资源全部正命中并旁路缓存重验，且后续普通槽位 S3 也不得读到过期正命中。
        assert!(cache.check_unchanged(0xabc0, 0, false, false, false, || {
            calls += 1;
            true
        }));
        assert!(cache.check_unchanged(0xabc0, 2, false, false, false, || {
            calls += 1;
            true
        }));
        assert!(cache.check_unchanged(0xdef0, 0, false, false, false, || {
            calls += 1;
            true
        }));
        assert_eq!(calls, 5);

        assert!(!cache.check_unchanged(0xabc0, 0, false, true, false, || {
            calls += 1;
            false
        }));
        assert!(!cache.check_unchanged(0xabc0, 0, false, false, false, || {
            calls += 1;
            false
        }));
        assert!(!cache.check_unchanged(0xabc0, 2, false, false, false, || {
            calls += 1;
            false
        }));
        // 另一资源 0xdef0 保持命中。
        assert!(cache.check_unchanged(0xdef0, 0, false, false, false, || {
            calls += 1;
            false
        }));
        assert_eq!(calls, 8);

        // 3. baking 路径始终旁路缓存，不读也不写 unchanged_ok。
        assert!(cache.check_unchanged(0xabc0, 0, true, false, false, || {
            calls += 1;
            true
        }));
        assert!(!cache.check_unchanged(0xabc0, 0, false, false, false, || {
            calls += 1;
            false
        }));
        assert_eq!(calls, 10);

        // 4. invalidate_range 清除指定范围的 mapped 与 aliased 缓存。
        let mut map_calls = 0;
        let mut alias_calls = 0;
        assert_eq!(
            cache.mapped_bytes(0x4000_0000, 0x8000, |_, _| {
                map_calls += 1;
                0x8000
            }),
            0x8000
        );
        assert!(cache.is_aliased(0x4000_0000, 0x8000, |_, _| {
            alias_calls += 1;
            true
        }));
        cache.invalidate_range(0x4000_0000, 0x8000);
        assert_eq!(
            cache.mapped_bytes(0x4000_0000, 0x8000, |_, _| {
                map_calls += 1;
                0
            }),
            0
        );
        assert!(!cache.is_aliased(0x4000_0000, 0x8000, |_, _| {
            alias_calls += 1;
            false
        }));
        assert_eq!((map_calls, alias_calls), (2, 2));
    }

    #[test]
    fn clean_texture_pass_tracker_skips_only_identical_unmodified_frame() {
        let mut tracker = CleanTexturePassTracker::new();
        let make_base = |dirty_gen_before| CleanPassOutcome {
            frame: 42,
            host_id: 0x1000,
            baking: false,
            served: true,
            refused: 0,
            room: true,
            census_due: 120,
            due_count: 120,
            writes_before_due: 77,
            writes_after: 77,
            noted_after: false,
            dirty_gen_before,
        };

        assert!(!tracker.can_skip(42, 0x1000, 77, false, false));
        let gen0 = tracker.dirty_gen();
        tracker.finish(make_base(gen0));

        // 同帧同堆、写序号未变且无内存通知：允许跳过重复全表扫查。
        assert!(tracker.can_skip(42, 0x1000, 77, false, false));
        // 帧号推进、换堆、写序号变化、出现内存通知或烘焙扫查：一律不跳过。
        assert!(!tracker.can_skip(43, 0x1000, 77, false, false));
        assert!(!tracker.can_skip(42, 0x2000, 77, false, false));
        assert!(!tracker.can_skip(42, 0x1000, 78, false, false));
        assert!(!tracker.can_skip(42, 0x1000, 77, true, false));
        assert!(!tracker.can_skip(42, 0x1000, 77, false, true));

        // 任何非干净结束条件都应清除同帧同堆记录并递增脏代数。
        let g = tracker.dirty_gen();
        let base = make_base(g);
        let dirty_cases = [
            CleanPassOutcome { baking: true, ..base },
            CleanPassOutcome { served: false, ..base },
            CleanPassOutcome { refused: 1, ..base },
            CleanPassOutcome { room: false, ..base },
            CleanPassOutcome { census_due: 5000, due_count: 4096, ..base },
            CleanPassOutcome { writes_after: 78, ..base },
            CleanPassOutcome { noted_after: true, ..base },
        ];
        for dirty in dirty_cases {
            let gen_clean = tracker.dirty_gen();
            tracker.finish(make_base(gen_clean));
            assert!(tracker.can_skip(42, 0x1000, 77, false, false));
            tracker.finish(dirty);
            assert!(!tracker.can_skip(42, 0x1000, 77, false, false));
            assert_ne!(tracker.dirty_gen(), gen_clean);
        }
    }

    #[test]
    fn clean_texture_pass_tracker_rejects_stale_clean_after_concurrent_dirty() {
        let mut tracker = CleanTexturePassTracker::new();
        let outcome = |dirty_gen_before, room, refused| CleanPassOutcome {
            frame: 99,
            host_id: 0x2000,
            baking: false,
            served: true,
            refused,
            room,
            census_due: 0,
            due_count: 0,
            writes_before_due: 15,
            writes_after: 15,
            noted_after: false,
            dirty_gen_before,
        };

        // 场景 A：线程 B 先采样 dirty_gen_before；线程 A 在 !room 下挂起槽位并先脏结束；
        // 随后线程 B 晚一步以 clean 结束，必须拒绝用旧快照标干净。
        let b_gen = tracker.dirty_gen();
        tracker.mark_dirty(99, 0x2000);
        tracker.finish(outcome(b_gen, false, 1));
        assert!(!tracker.can_skip(99, 0x2000, 15, false, false));

        tracker.finish(outcome(b_gen, true, 0));
        assert!(!tracker.can_skip(99, 0x2000, 15, false, false));

        // 场景 B：后续新一轮采样最新脏代数且完整排空后，可恢复正常标干净。
        let next_gen = tracker.dirty_gen();
        tracker.finish(outcome(next_gen, true, 0));
        assert!(tracker.can_skip(99, 0x2000, 15, false, false));

        // 场景 C：线程 B 先标干净后，并发线程 A 刚执行 texture_slot_held 调 mark_dirty，立即失效缓存。
        tracker.mark_dirty(99, 0x2000);
        assert!(!tracker.can_skip(99, 0x2000, 15, false, false));
    }

    #[test]
    fn staging_budget_scales_with_vram_budget() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;
        assert_eq!(staging_budget_per_frame(None), 192 * MIB);
        assert_eq!(staging_budget_per_frame(Some(4 * GIB)), 96 * MIB);
        assert_eq!(staging_budget_per_frame(Some(6 * GIB)), 96 * MIB);
        assert_eq!(staging_budget_per_frame(Some(8 * GIB)), 192 * MIB);
        assert_eq!(staging_budget_per_frame(Some(12 * GIB)), 192 * MIB);
        assert_eq!(staging_budget_per_frame(Some(13 * GIB)), 256 * MIB);
        assert_eq!(staging_budget_per_frame(Some(14 * GIB)), 256 * MIB);
        assert_eq!(staging_budget_per_frame(Some(16 * GIB)), 256 * MIB);
        assert_eq!(staging_budget_per_frame(Some(20 * GIB)), 384 * MIB);
        assert_eq!(staging_budget_per_frame(Some(24 * GIB)), 384 * MIB);
        assert_eq!(staging_budget_per_frame(Some(32 * GIB)), 384 * MIB);
    }

    #[test]
    fn heap_texture_pass_budget_caps_non_baking_and_preserves_baking_and_override() {
        use std::time::Duration;
        const MIB: u64 = 1 << 20;
        let per_frame = 256 * MIB;

        // 1. 非烘焙默认态（无积压）：同步上传时间预算为 16 ms + 1× 字节，彻底斩断 32 ms 慢帧负反馈。
        let normal = heap_texture_pass_budget(HeapTextureBudgetInput {
            per_frame_bytes: per_frame,
            explicit_span_ms: None,
            catchup: true,
            on_time: TEXTURE_CATCHUP_THRESHOLD - 1,
            fresh_due: 0,
            frame_time_ms: 16,
            limited_host_ram: false,
            baking: false,
            pass_budget: None,
            spent_bytes: 0,
            remaining_ms: None,
        });
        assert_eq!(normal, (Duration::from_millis(DEFAULT_TEXTURE_STAGE_MS), per_frame));
        assert_eq!(normal.0, Duration::from_millis(16));

        // 1b. 非烘焙慢帧（>= 60 ms）但无真实积压：绝不反向抬升，仍守 16 ms + 1× 字节。
        let slow_no_backlog = heap_texture_pass_budget(HeapTextureBudgetInput {
            per_frame_bytes: per_frame,
            explicit_span_ms: None,
            catchup: true,
            on_time: NON_BAKE_BACKLOG_DUE_THRESHOLD - 1,
            fresh_due: EARLY_CATCHUP_FRESH_THRESHOLD - 1,
            frame_time_ms: LOW_FPS_FRAME_MS_THRESHOLD,
            limited_host_ram: false,
            baking: false,
            pass_budget: None,
            spent_bytes: 0,
            remaining_ms: None,
        });
        assert_eq!(slow_no_backlog, (Duration::from_millis(LOW_FPS_TEXTURE_STAGE_MS), per_frame));
        assert_eq!(slow_no_backlog.0, Duration::from_millis(16));

        // 2. 非烘焙真实积压态（fresh_due >= 256 或 on_time >= 2048）：温和放宽至 22 ms + 2× 字节快速排空积压。
        let non_bake_due_backlog = heap_texture_pass_budget(HeapTextureBudgetInput {
            per_frame_bytes: per_frame,
            explicit_span_ms: None,
            catchup: true,
            on_time: NON_BAKE_BACKLOG_DUE_THRESHOLD,
            fresh_due: 0,
            frame_time_ms: 16,
            limited_host_ram: false,
            baking: false,
            pass_budget: None,
            spent_bytes: 0,
            remaining_ms: None,
        });
        assert_eq!(
            non_bake_due_backlog,
            (Duration::from_millis(BACKLOG_TEXTURE_STAGE_MS), per_frame * 2)
        );
        assert_eq!(non_bake_due_backlog.0, Duration::from_millis(22));

        let non_bake_fresh_backlog = heap_texture_pass_budget(HeapTextureBudgetInput {
            per_frame_bytes: per_frame,
            explicit_span_ms: None,
            catchup: true,
            on_time: 600,
            fresh_due: EARLY_CATCHUP_FRESH_THRESHOLD,
            frame_time_ms: 120,
            limited_host_ram: false,
            baking: false,
            pass_budget: None,
            spent_bytes: 0,
            remaining_ms: None,
        });
        assert_eq!(
            non_bake_fresh_backlog,
            (Duration::from_millis(BACKLOG_TEXTURE_STAGE_MS), per_frame * 2)
        );

        // catchup 显式关闭时同样恒定 16 ms + 1× 字节。
        let catchup_off = heap_texture_pass_budget(HeapTextureBudgetInput {
            per_frame_bytes: per_frame,
            explicit_span_ms: None,
            catchup: false,
            on_time: 4096,
            fresh_due: 1024,
            frame_time_ms: 100,
            limited_host_ram: false,
            baking: false,
            pass_budget: None,
            spent_bytes: 0,
            remaining_ms: None,
        });
        assert_eq!(catchup_off, (Duration::from_millis(DEFAULT_TEXTURE_STAGE_MS), per_frame));

        // 3. 显式 VICTORY_TEXTURE_STAGE_MS 覆盖语义：非烘焙态原样尊重时间覆盖（无积压 1×，真实积压 2× 字节）。
        for explicit in [0u64, 16, 40, 120] {
            let plain = heap_texture_pass_budget(HeapTextureBudgetInput {
                per_frame_bytes: per_frame,
                explicit_span_ms: Some(explicit),
                catchup: true,
                on_time: 512,
                fresh_due: 0,
                frame_time_ms: 16,
                limited_host_ram: false,
                baking: false,
                pass_budget: None,
                spent_bytes: 0,
                remaining_ms: None,
            });
            assert_eq!(plain, (Duration::from_millis(explicit), per_frame));

            let burst = heap_texture_pass_budget(HeapTextureBudgetInput {
                per_frame_bytes: per_frame,
                explicit_span_ms: Some(explicit),
                catchup: true,
                on_time: NON_BAKE_BACKLOG_DUE_THRESHOLD,
                fresh_due: 0,
                frame_time_ms: 16,
                limited_host_ram: false,
                baking: false,
                pass_budget: None,
                spent_bytes: 0,
                remaining_ms: None,
            });
            assert_eq!(burst, (Duration::from_millis(explicit), per_frame * 2));
        }

        // 4. 烘焙态（baking == true）：完整保留原有 250 ms / catchup 750 ms 与 3× 字节高吞吐语义，零损伤角色面部烘焙。
        let bake_plain = heap_texture_pass_budget(HeapTextureBudgetInput {
            per_frame_bytes: per_frame,
            explicit_span_ms: None,
            catchup: true,
            on_time: 512,
            fresh_due: 0,
            frame_time_ms: 16,
            limited_host_ram: false,
            baking: true,
            pass_budget: None,
            spent_bytes: 0,
            remaining_ms: None,
        });
        assert_eq!(bake_plain, (Duration::from_millis(BAKE_TEXTURE_STAGE_MS), per_frame));

        let bake_catchup = heap_texture_pass_budget(HeapTextureBudgetInput {
            per_frame_bytes: per_frame,
            explicit_span_ms: None,
            catchup: true,
            on_time: 2048,
            fresh_due: 0,
            frame_time_ms: 16,
            limited_host_ram: false,
            baking: true,
            pass_budget: None,
            spent_bytes: 0,
            remaining_ms: None,
        });
        assert_eq!(
            bake_catchup,
            (Duration::from_millis(BAKE_TEXTURE_STAGE_MS * 3), per_frame * 3)
        );

        let bake_explicit = heap_texture_pass_budget(HeapTextureBudgetInput {
            per_frame_bytes: per_frame,
            explicit_span_ms: Some(100),
            catchup: true,
            on_time: 2048,
            fresh_due: 0,
            frame_time_ms: 16,
            limited_host_ram: false,
            baking: true,
            pass_budget: None,
            spent_bytes: 0,
            remaining_ms: None,
        });
        assert_eq!(bake_explicit, (Duration::from_millis(300), per_frame * 3));

        // 5. early_textures 显式 pass_budget：烘焙原样保留；非烘焙常规帧尊重 12 ms / 64 MiB，真实积压温和放宽至 22 ms / 2×。
        let early_bake = heap_texture_pass_budget(HeapTextureBudgetInput {
            per_frame_bytes: per_frame,
            explicit_span_ms: Some(16),
            catchup: true,
            on_time: 4096,
            fresh_due: 1024,
            frame_time_ms: 100,
            limited_host_ram: false,
            baking: true,
            pass_budget: Some((1500, 2 << 30, true)),
            spent_bytes: 32 * MIB,
            remaining_ms: None,
        });
        assert_eq!(early_bake, (Duration::from_millis(1500), (2 << 30) + 32 * MIB));

        let early_normal = heap_texture_pass_budget(HeapTextureBudgetInput {
            per_frame_bytes: per_frame,
            explicit_span_ms: Some(100),
            catchup: true,
            on_time: 1024,
            fresh_due: 0,
            frame_time_ms: 100,
            limited_host_ram: false,
            baking: false,
            pass_budget: Some((12, 64 * MIB, false)),
            spent_bytes: 10 * MIB,
            remaining_ms: None,
        });
        assert_eq!(early_normal, (Duration::from_millis(12), 74 * MIB));

        // 5b. 真实 fresh_due >= 256 积压下，early_textures 温和放宽至 22 ms / 2× 字节（绝不涨至 32 ms / 3×）。
        let early_surge = heap_texture_pass_budget(HeapTextureBudgetInput {
            per_frame_bytes: per_frame,
            explicit_span_ms: None,
            catchup: true,
            on_time: 600,
            fresh_due: EARLY_CATCHUP_FRESH_THRESHOLD,
            frame_time_ms: LOW_FPS_FRAME_MS_THRESHOLD,
            limited_host_ram: false,
            baking: false,
            pass_budget: Some((12, 64 * MIB, false)),
            spent_bytes: 0,
            remaining_ms: None,
        });
        assert_eq!(early_surge, (Duration::from_millis(BACKLOG_TEXTURE_STAGE_MS), per_frame * 2));

        // 5c. 续跑通道 `remaining_ms` 严格钳位 `heap_buffers` 耗时，防止超额。
        let continued = heap_texture_pass_budget(HeapTextureBudgetInput {
            per_frame_bytes: per_frame,
            explicit_span_ms: None,
            catchup: true,
            on_time: 600,
            fresh_due: EARLY_CATCHUP_FRESH_THRESHOLD,
            frame_time_ms: 100,
            limited_host_ram: false,
            baking: false,
            pass_budget: None,
            spent_bytes: 32 * MIB,
            remaining_ms: Some(3),
        });
        assert_eq!(continued, (Duration::from_millis(3), per_frame * 2));

        // 6. 极端大值使用饱和乘法不溢出。
        let saturated = heap_texture_pass_budget(HeapTextureBudgetInput {
            per_frame_bytes: u64::MAX,
            explicit_span_ms: Some(u64::MAX),
            catchup: true,
            on_time: 2048,
            fresh_due: 2048,
            frame_time_ms: 100,
            limited_host_ram: false,
            baking: true,
            pass_budget: None,
            spent_bytes: 0,
            remaining_ms: None,
        });
        assert_eq!(saturated, (Duration::from_millis(u64::MAX), u64::MAX));
    }

    #[test]
    fn deferred_host_resource_holds_slot_and_marks_clean_pass_dirty() {
        use super::{CleanPassOutcome, CleanTexturePassTracker, deferred_queue_op};
        use crate::descriptor::host::TextureQueueOp;

        // 1. `Deferred` 必须生成 `Held { due: frame + most }`，绝不得提交 `Done { again: None }` 永久丢槽。
        let op = deferred_queue_op(42, 7, 1000, 64);
        match op {
            TextureQueueOp::Held { index, write, due } => {
                assert_eq!((index, write, due), (42, 7, 1064));
            }
            _ => panic!("Deferred must produce TextureQueueOp::Held, never Done"),
        }
        // 边界大帧号下饱和加法不溢出。
        match deferred_queue_op(1, 2, u64::MAX - 5, 64) {
            TextureQueueOp::Held { due, .. } => assert_eq!(due, u64::MAX),
            _ => panic!("expected Held"),
        }

        // 2. 触发 `Deferred` 后立刻 `mark_dirty` 且 `refused > 0`，同帧干净跳过跟踪器绝不误标干净。
        let mut tracker = CleanTexturePassTracker::new();
        let dirty_before = tracker.dirty_gen();
        tracker.mark_dirty(1000, 1);
        assert_ne!(tracker.dirty_gen(), dirty_before);
        tracker.finish(CleanPassOutcome {
            frame: 1000,
            host_id: 1,
            baking: false,
            served: true,
            refused: 1,
            room: true,
            census_due: 1,
            due_count: 1,
            writes_before_due: 10,
            writes_after: 10,
            noted_after: false,
            dirty_gen_before: dirty_before,
        });
        assert!(!tracker.can_skip(1000, 1, 10, false, false));
    }

    #[test]
    fn no_room_cooldown_narrows_batch_dedups_same_frame_and_holds_for_room_wakeup() {
        use super::{
            HeapTexGate, NO_ROOM_DUE_LIMIT, NO_ROOM_HOLD_MIN_FRAMES, NO_ROOM_REFUSED_LIMIT,
            NO_ROOM_STAGE_MS, effective_pass_span, heap_textures_due_limit, no_room_held_op,
            no_room_refused_limit, should_grant_non_bake_remaining, should_mark_non_bake_gate,
        };
        use crate::descriptor::host::TextureQueueOp;
        use std::time::Duration;

        // 1. `!room && !baking` 收窄批量至 256、拒传上限至 256、无显式覆写时时间预算压至 4 ms；烘焙与有余量态不受影响。
        assert_eq!(heap_textures_due_limit(false, true), 4096);
        assert_eq!(heap_textures_due_limit(false, false), NO_ROOM_DUE_LIMIT);
        assert_eq!(heap_textures_due_limit(true, false), 1 << 16);
        assert_eq!(no_room_refused_limit(false), NO_ROOM_REFUSED_LIMIT);
        assert_eq!(no_room_refused_limit(true), 1024);
        assert_eq!(
            effective_pass_span(Duration::from_millis(24), false, false, None),
            Duration::from_millis(NO_ROOM_STAGE_MS)
        );
        assert_eq!(
            effective_pass_span(Duration::from_millis(24), false, true, None),
            Duration::from_millis(24)
        );
        assert_eq!(
            effective_pass_span(Duration::from_millis(250), true, false, None),
            Duration::from_millis(250)
        );
        assert_eq!(
            effective_pass_span(Duration::from_millis(12), false, false, Some(12)),
            Duration::from_millis(12)
        );

        // 2. `!room` 拒传槽位必须以 `Held` 冷却（至少 `NO_ROOM_HOLD_MIN_FRAMES` 帧），以便 `texture_slots_room` 即刻全量唤醒。
        match no_room_held_op(7, 99, 500, 4) {
            TextureQueueOp::Held { index, write, due } => {
                assert_eq!((index, write, due), (7, 99, 500 + NO_ROOM_HOLD_MIN_FRAMES));
            }
            _ => panic!("!room refusal must emit Held for texture_slots_room wakeup"),
        }
        match no_room_held_op(7, 99, 500, 64) {
            TextureQueueOp::Held { due, .. } => assert_eq!(due, 564),
            _ => panic!("expected Held"),
        }

        // 3. `!room` 时即使 `on_time == 0` 也必须标记同帧非烘焙门控，且绝不向 `heap_buffers` 颁发同帧续跑。
        assert!(should_mark_non_bake_gate(false, 0, false));
        assert!(!should_mark_non_bake_gate(false, 0, true));
        assert!(should_mark_non_bake_gate(false, 1, true));
        assert!(!should_mark_non_bake_gate(true, 10, false));
        assert!(!should_grant_non_bake_remaining(false, true, false, true, 512, None, 0, 256 << 20));
        assert!(should_grant_non_bake_remaining(true, true, false, true, 512, None, 0, 256 << 20));

        // 4. `HeapTexGate` 验证：同帧首轮 `!room` 标记 `Done` 后同帧后续非烘焙立即跳过；次帧与烘焙态正常放行。
        let gate = HeapTexGate::new();
        {
            let mut g1 = gate.enter(100, 0x10, false).expect("first !room pass enters");
            g1.mark_non_bake_scanned(100, 0x10);
        }
        assert!(gate.enter(100, 0x10, false).is_none(), "same-frame !room re-entry must skip");
        assert!(gate.enter(100, 0x10, true).is_some(), "baking pass always enters");
        assert!(gate.enter(101, 0x10, false).is_some(), "next frame resumes scan / room wakeup");
    }

    #[test]
    fn fresh_table_static_cache_validates_liveness_and_epochs() {
        use super::{cached_entry_from_listed, cached_static_target_valid};
        use crate::descriptor::host::{ListViewEpoch, ResolvedTarget};
        use victory_shader::native::ResourceType;

        let placed_words = [crate::descriptor::VIEW_TAG, 1, 2u32 << 30];
        let fake_res = 0x1234_0000usize;
        let ep = crate::resource::tex_desc_epoch(fake_res);

        // 1. `mip_deferred == true` 必须拒绝缓存，防止 `FreshTable` 回退路径绕过 `want_level` 升级。
        assert!(
            cached_entry_from_listed(
                ResourceType::Srv,
                placed_words,
                ResolvedTarget::Texture { resource: fake_res, first_mip: 0, unordered: false, is_depth: false },
                ListViewEpoch::Texture { resource: fake_res, epoch: ep },
                true,
            )
            .is_none()
        );

        // 2. 非延迟纹理条目缓存后在同代下有效，一旦 `bump_tex_desc_epoch` 推进即刻失效触发安全回退。
        let entry = cached_entry_from_listed(
            ResourceType::Srv,
            placed_words,
            ResolvedTarget::Texture { resource: fake_res, first_mip: 0, unordered: false, is_depth: false },
            ListViewEpoch::Texture { resource: fake_res, epoch: ep },
            false,
        )
        .expect("non-deferred texture SRV should cache");
        assert!(cached_static_target_valid(&entry));
        crate::resource::bump_tex_desc_epoch(fake_res);
        assert!(!cached_static_target_valid(&entry));

        // 3. 缓冲 `Weak` 失效（已回收）必须判定无效，不得解引用或跳过重查。
        let dead_buf = cached_entry_from_listed(
            ResourceType::Srv,
            placed_words,
            ResolvedTarget::Buffer {
                shadow: std::sync::Weak::new(),
                address: 0x2000_0000,
                len: 256,
            },
            ListViewEpoch::Buffer {
                address: 0x2000_0000,
                epochs: crate::shadow::buffer_epochs(0x2000_0000),
            },
            false,
        )
        .expect("buffer SRV should construct");
        assert!(!cached_static_target_valid(&dead_buf));

        // 4. 单次 `Weak::upgrade()` 返回存活 `Arc<Shadow>` 且 `Shadow::invalidate()` 立即精准失效。
        let live_addr = 0x7B20_0000_0000u64;
        let sh = crate::shadow::Shadow::unbacked(live_addr, std::ptr::null_mut(), 0x1_0000, false);
        let live_buf = cached_entry_from_listed(
            ResourceType::Srv,
            placed_words,
            ResolvedTarget::Buffer {
                shadow: std::sync::Arc::downgrade(&sh),
                address: live_addr + 128,
                len: 512,
            },
            ListViewEpoch::Buffer {
                address: live_addr,
                epochs: crate::shadow::buffer_epochs(live_addr),
            },
            false,
        )
        .expect("live buffer SRV should construct");
        let base_refs = std::sync::Arc::strong_count(&sh);
        match super::validate_cached_static_target(&live_buf) {
            Some(super::ValidCachedTarget::Buffer { shadow, address, len }) => {
                assert!(std::sync::Arc::ptr_eq(&shadow, &sh));
                assert_eq!(std::sync::Arc::strong_count(&sh), base_refs + 1);
                assert_eq!(address, live_addr + 128);
                assert_eq!(len, 512);
            }
            _ => panic!("expected live ValidCachedTarget::Buffer from single upgrade"),
        }
        assert_eq!(std::sync::Arc::strong_count(&sh), base_refs);
        sh.invalidate();
        assert!(super::validate_cached_static_target(&live_buf).is_none());
    }

    #[test]
    fn heap_tex_gate_dedups_non_baking_and_serializes_baking() {
        let gate = super::HeapTexGate::new();

        // 1. 非烘焙态并发冲突：首线程持有门控期间，次线程立即非阻塞跳过。
        let mut g1 = gate.enter(10, 0x100, false).expect("first non-bake enters");
        assert!(gate.enter(10, 0x100, false).is_none());
        // 未标 `mark_non_bake_scanned`（如 `on_time == 0` 空扫）释放后，同帧后续非烘焙仍可进入。
        drop(g1);

        // 2. 实质扫描后标定 `mark_non_bake_scanned`：同帧同堆非烘焙跳过，新帧或他堆放行。
        g1 = gate.enter(10, 0x100, false).expect("re-enter after empty pass");
        g1.mark_non_bake_scanned(10, 0x100);
        drop(g1);
        assert!(gate.enter(10, 0x100, false).is_none());
        assert!(gate.enter(10, 0x200, false).is_some());
        assert!(gate.enter(11, 0x100, false).is_some());

        // 3. 烘焙态完全不受同帧非烘焙去重拦截，且会在非烘焙结束后串行进入。
        let mut g2 = gate.enter(20, 0x100, false).expect("frame 20 non-bake");
        g2.mark_non_bake_scanned(20, 0x100);
        drop(g2);
        assert!(gate.enter(20, 0x100, false).is_none());
        let gb = gate.enter(20, 0x100, true).expect("baking always enters");
        drop(gb);
    }

    #[test]
    fn heap_tex_gate_allows_single_bounded_continuation_and_prevents_double_scan() {
        let gate = super::HeapTexGate::new();

        // 1. early_textures 截断且存在剩余毫秒预算：移交 `Remaining(12)` 给同帧 `heap_buffers`。
        assert!(!gate.has_remaining_for(30));
        let mut early = gate.enter(30, 0x100, false).expect("early enters");
        assert_eq!(early.remaining_ms(), None);
        early.mark_non_bake_remaining(30, 0x100, 12);
        drop(early);
        assert!(gate.has_remaining_for(30));
        assert!(!gate.has_remaining_for(31));

        // 2. 同帧 `heap_buffers` 获批单次续跑并拿到 `Some(12)`；即便中途提前释放不显式标记，
        //    析构也无条件转为 `Done`，阻止第 3 次重扫。
        let cont = gate.enter(30, 0x100, false).expect("bounded continuation enters");
        assert_eq!(cont.remaining_ms(), Some(12));
        assert!(!gate.has_remaining_for(30));
        // 续跑执行期间并发线程仍被非阻塞拦截。
        assert!(gate.enter(30, 0x100, false).is_none());
        drop(cont);
        assert!(!gate.has_remaining_for(30));
        assert!(gate.enter(30, 0x100, false).is_none(), "third non-bake scan in same frame must be blocked");

        // 3. 若 `rem_ms == 0`，直接转为 `Done`，零双扫。
        let mut g0 = gate.enter(31, 0x100, false).expect("frame 31 enters");
        g0.mark_non_bake_remaining(31, 0x100, 0);
        drop(g0);
        assert!(gate.enter(31, 0x100, false).is_none());

        // 4. 续跑内再次调用 `mark_non_bake_remaining` 仍强制落为 `Done`，杜绝链式无限续跑。
        let mut g1 = gate.enter(32, 0x100, false).expect("frame 32 early");
        g1.mark_non_bake_remaining(32, 0x100, 10);
        drop(g1);
        let mut g2 = gate.enter(32, 0x100, false).expect("frame 32 continuation");
        assert_eq!(g2.remaining_ms(), Some(10));
        g2.mark_non_bake_remaining(32, 0x100, 5);
        drop(g2);
        assert!(gate.enter(32, 0x100, false).is_none());
    }

    #[test]
    fn deferred_ahead_fingerprint_policy_and_sentinel_invariants() {
        // 哨兵值必须为非零偶数，绝不与 `0`（无复查）或真实奇数 `texture::fingerprint()` 碰撞。
        assert_ne!(DEFERRED_RECHECK_FINGERPRINT, 0);
        assert_eq!(DEFERRED_RECHECK_FINGERPRINT & 1, 0);

        // 仅在 `ahead && same_check_on && !baking && !changed_in_place && !aliased && fresh_due >= 512` 时延迟。
        assert!(should_defer_ahead_fingerprint(
            true,
            AHEAD_DEFER_FP_FRESH_THRESHOLD,
            false,
            false,
            false,
            true,
        ));
        assert!(!should_defer_ahead_fingerprint(
            true,
            AHEAD_DEFER_FP_FRESH_THRESHOLD - 1,
            false,
            false,
            false,
            true,
        ));
        assert!(!should_defer_ahead_fingerprint(true, 1024, false, false, false, false));
        assert!(!should_defer_ahead_fingerprint(false, 1024, false, false, false, true));
        assert!(!should_defer_ahead_fingerprint(true, 1024, true, false, false, true));
        assert!(!should_defer_ahead_fingerprint(true, 1024, false, true, false, true));
        assert!(!should_defer_ahead_fingerprint(true, 1024, false, false, true, true));
    }

    #[test]
    fn fresh_table_caches_up_to_four_static_plans_without_thrashing() {
        use super::{CachedStaticEntry, CachedStaticTarget, FreshTable};
        use victory_shader::native::ResourceType;
        let mut ft = FreshTable::new_on_miss(0, 0);
        let mk_entry = |id: u32| CachedStaticEntry {
            kind: ResourceType::Srv,
            words: [crate::descriptor::VIEW_TAG, id, 1],
            target: CachedStaticTarget::Texture {
                resource: id as usize,
                first_mip: 0,
                unordered: false,
                is_depth: false,
                epoch: 1,
            },
        };
        for p in 1..=4usize {
            ft.put_static_plan((p, 0), vec![mk_entry(p as u32)]);
        }
        assert_eq!(ft.cold.as_ref().unwrap().static_plans.len(), 4);
        // 4 个不同 PSO 交替取出并归还均零抖动命中。
        for p in 1..=4usize {
            let entries = ft.take_static_plan((p, 0)).expect("cached plan must hit");
            assert_eq!(entries[0].words[1], p as u32);
            ft.put_static_plan((p, 0), entries);
        }
        // 第 5 个 PSO 淘汰最早条目，总长严守上限 4。
        ft.put_static_plan((5, 0), vec![mk_entry(5)]);
        assert_eq!(ft.cold.as_ref().unwrap().static_plans.len(), FreshTable::MAX_STATIC_PLANS);
        assert!(ft.take_static_plan((5, 0)).is_some());
    }

    #[test]
    fn clear_writes_reuses_pending_writes_capacity() {
        use super::{PENDING_WRITES, clear_writes, note_write};
        clear_writes();
        note_write(0x1000, 64);
        note_write(0x2000, 128);
        let cap_before = PENDING_WRITES.with_borrow(|w| w.as_ref().map_or(0, Vec::capacity));
        assert!(cap_before >= 2);
        clear_writes();
        let (len_after, cap_after) =
            PENDING_WRITES.with_borrow(|w| w.as_ref().map_or((usize::MAX, 0), |v| (v.len(), v.capacity())));
        assert_eq!(len_after, 0);
        assert!(cap_after >= cap_before);
    }

    #[test]
    fn state_reset_reuses_capacity_and_invalidates_caches_via_reset_gen() {
        use super::{
            DirectSrvEntry, FreshTable, ResetGen, Root, State, cached_static_target_valid,
            fresh_table_needs_mirror_after, CachedStaticEntry, CachedStaticTarget,
        };
        use victory_shader::native::ResourceType;

        // 1. 保留 `FreshTable` 新表址 `mirror_after` 跳检与 `!sh.is_invalidated()` 校验。
        assert!(!fresh_table_needs_mirror_after(false, false));
        assert!(!fresh_table_needs_mirror_after(false, true));
        assert!(!fresh_table_needs_mirror_after(true, true));
        assert!(fresh_table_needs_mirror_after(true, false));

        // Inline constant record (`kind = 1` in top 2 bits of generation) 恒满足 `is_view_live`。
        let live_words = [crate::descriptor::VIEW_TAG, 0x100, (1u32 << 30) | 7];
        assert!(crate::descriptor::is_view_live(live_words[1], live_words[2]));

        let addr_buf = 0x7B10_0000_0000u64;
        let sh = crate::shadow::Shadow::unbacked(addr_buf, std::ptr::null_mut(), 0x1_0000, false);
        let static_entry = CachedStaticEntry {
            kind: ResourceType::Uav,
            words: live_words,
            target: CachedStaticTarget::Buffer {
                shadow: std::sync::Arc::downgrade(&sh),
                address: addr_buf + 64,
                len: 256,
                lookup_addr: addr_buf,
                epochs: crate::shadow::buffer_epochs(addr_buf),
            },
        };
        assert!(cached_static_target_valid(&static_entry));
        sh.invalidate();
        assert!(!cached_static_target_valid(&static_entry));

        // 2. 初始 `reset_gen == 1`：零初始化缓存槽（`state_gen == 0`）绝不误命中。
        let mut state = State::default();
        assert_eq!(state.reset_gen, ResetGen(1));
        assert!(state.srv_readable_hit(live_words, 0x2000, 11, 11).is_none());

        state.note_srv_readable(live_words, 0x2000, 11, false, true, true);
        assert_eq!(state.srv_readable_hit(live_words, 0x2000, 11, 11), Some((true, false, true)));
        let srv_rd_ptr = state.srv_readable.as_ref().unwrap().as_ptr();

        let direct_cache = state
            .direct_srv
            .get_or_insert_with(|| vec![DirectSrvEntry::default(); 1024].into_boxed_slice());
        direct_cache[5] = DirectSrvEntry {
            state_gen: state.reset_gen.0,
            handle: 0x5000_0020,
            words: live_words,
            tested_depth: 0x2000,
            epoch: 11,
            is_buffer: false,
            is_depth: true,
            depth_hit: true,
        };
        let direct_srv_ptr = state.direct_srv.as_ref().unwrap().as_ptr();

        // 填充各类容器与标量状态以验证零重分配复用与全字段清零。
        state.heaps = [0x1111, 0x2222];
        state.heap_buffers_ready = (9, 0x1111, 0x5000);
        state.graphics.push(Root::Table(0x3333));
        state.compute.push(Root::View(0x4444));
        state.targets.push(0x5555);
        state.target_handles.push(0x6666);
        state.ambient_tables.push((1, 32));
        state.cbv_pages.insert((0x7777, 3));
        let mut ft = FreshTable::new_on_miss(8, 0x9999);
        ft.tex_mask.set(0);
        ft.tex_srv_epoch = 5;
        state.fresh_tables.insert((0x8888, 4, 1, 2), ft);
        state.fenced = true;
        state.vb_dirty = true;
        state.ib_dirty = true;
        state.host_pipeline = 0xaaaa;
        state.host_heaps_set = true;
        state.host_root_val[0][0] = (1, 0xbbbb);
        state.host_root_consts[0][0].0 = 4;
        state.targets_clean_gen = (5, 6, 1);
        state.tables_gone = true;
        state.scratch_base = (0xcccc, 0xdddd);

        let cap_fresh = state.fresh_tables.capacity();
        let cap_cbv = state.cbv_pages.capacity();
        let cap_gfx = state.graphics.capacity();
        let cap_cmp = state.compute.capacity();
        let cap_tgt = state.targets.capacity();

        // 3. `State::reset` 必须保留底层堆指针与容器容量，同时令世代戳失效并复位全部录制状态。
        let next_pso = 0x1234usize as crate::object::This;
        state.reset(next_pso);
        assert_eq!(state.reset_gen, ResetGen(2));
        assert_eq!(state.pipeline, 0x1234);
        assert_eq!(state.srv_readable.as_ref().unwrap().as_ptr(), srv_rd_ptr);
        assert_eq!(state.direct_srv.as_ref().unwrap().as_ptr(), direct_srv_ptr);
        assert!(state.srv_readable_hit(live_words, 0x2000, 11, 11).is_none());
        assert_ne!(state.direct_srv.as_ref().unwrap()[5].state_gen, state.reset_gen.0);

        assert!(state.fresh_tables.is_empty() && state.fresh_tables.capacity() >= cap_fresh);
        assert!(state.cbv_pages.is_empty() && state.cbv_pages.capacity() >= cap_cbv);
        assert!(state.graphics.is_empty() && state.graphics.capacity() >= cap_gfx);
        assert!(state.compute.is_empty() && state.compute.capacity() >= cap_cmp);
        assert!(state.targets.is_empty() && state.targets.capacity() >= cap_tgt);
        assert!(state.target_handles.is_empty() && state.ambient_tables.is_empty());
        assert_eq!(state.heaps, [0; 2]);
        assert!(state.heaps_cached[0].is_none() && state.heaps_cached[1].is_none());
        assert_eq!(state.heap_buffers_ready, (0, 0, 0));
        assert!(!state.fenced && !state.vb_dirty && !state.ib_dirty && !state.host_heaps_set && !state.tables_gone);
        assert_eq!(state.host_pipeline, 0);
        assert_eq!(state.host_root_val[0][0], (0, 0));
        assert_eq!(state.host_root_consts[0][0].0, 0);
        assert_eq!(state.targets_clean_gen, (0, 0, 0));
        assert_eq!(state.scratch_base, (0, 0));

        // 4. `reset_gen` 回绕保护（`u64::MAX -> 1`）必须清零缓存避免陈旧世代重新碰撞。
        state.reset_gen = ResetGen(u64::MAX);
        state.note_srv_readable(live_words, 0x2000, 11, false, true, true);
        state.direct_srv.as_mut().unwrap()[5].state_gen = 1;
        state.reset(std::ptr::null());
        assert_eq!(state.reset_gen, ResetGen(1));
        assert!(state.srv_readable_hit(live_words, 0x2000, 11, 11).is_none());
        assert_eq!(state.direct_srv.as_ref().unwrap()[5].state_gen, 0);
    }

    #[test]
    fn take_dynamic_detaches_only_slots_and_preserves_state_capacity() {
        use super::{DirectSrvEntry, FreshTable, State};

        let live_words = [crate::descriptor::VIEW_TAG, 0x101, (1u32 << 30) | 9];
        let mut state = State::default();
        state.note_srv_readable(live_words, 0, 7, true, false, false);
        state
            .direct_srv
            .get_or_insert_with(|| vec![DirectSrvEntry::default(); 1024].into_boxed_slice());
        let mut ft = FreshTable::new_on_miss(0, 0x2000);
        ft.tex_srv_epoch = 7;
        state.fresh_tables.insert((0x1000, 2, 3, 4), ft);
        // 未注册测试堆址在 `release_dynamic_batch` 中被安全过滤，不解引用。
        state.dynamic.push((0xDEAD_BEEF, 0, 128));
        state.dynamic_slab = Some((0xDEAD_BEEF, 16, 112));

        let srv_rd_ptr = state.srv_readable.as_ref().unwrap().as_ptr();
        let direct_srv_ptr = state.direct_srv.as_ref().unwrap().as_ptr();
        let cap_fresh = state.fresh_tables.capacity();

        let mut detached = state.take_dynamic();
        assert_eq!(detached.dynamic, vec![(0xDEAD_BEEF, 0, 128)]);
        assert!(state.dynamic.is_empty());
        assert!(state.dynamic_slab.is_none());
        assert!(state.tables_gone);
        assert!(state.fresh_tables.is_empty() && state.fresh_tables.capacity() >= cap_fresh);
        assert_eq!(state.srv_readable.as_ref().unwrap().as_ptr(), srv_rd_ptr);
        assert_eq!(state.direct_srv.as_ref().unwrap().as_ptr(), direct_srv_ptr);
        assert!(state.srv_readable_hit(live_words, 0, 7, 7).is_none());

        // `DetachedTables::release()` 释放动态槽但不触碰也不销毁驻留于 `List` 的 `State`。
        detached.release();
        assert!(detached.dynamic.is_empty());
        assert_eq!(state.srv_readable.as_ref().unwrap().as_ptr(), srv_rd_ptr);
        assert_eq!(state.direct_srv.as_ref().unwrap().as_ptr(), direct_srv_ptr);
    }

    #[test]
    fn heap_tex_bk_budget_and_fresh_floor_prevent_overrun_and_starvation() {
        use super::{
            MAX_FRESH_FLOOR_SCANNED, MIN_FRESH_UPLOAD_FLOOR, heap_tex_loop_budget_exceeded,
        };
        use std::time::Duration;

        let span = Duration::from_millis(24);
        let cap_bytes = 64 << 20;

        // 1. 预算内永不截断；字节触顶立即截断（即便是 `fresh_due > 0` 也不突破显存/staging 上限）。
        assert!(!heap_tex_loop_budget_exceeded(0, cap_bytes, Duration::from_millis(24), span, 0, 0, 0));
        assert!(heap_tex_loop_budget_exceeded(cap_bytes, cap_bytes, Duration::from_millis(1), span, 100, 0, 0));

        // 2. `bk` 导致 `elapsed > span` 且无 `fresh_due`：立即截断，零超支。
        assert!(heap_tex_loop_budget_exceeded(0, cap_bytes, Duration::from_millis(25), span, 0, 0, 0));

        // 3. `bk` 导致 `elapsed > span` 但存在 `fresh_due > 0`：放行至 `MIN_FRESH_UPLOAD_FLOOR` 保底，绝不彻底饿死。
        assert!(!heap_tex_loop_budget_exceeded(
            0,
            cap_bytes,
            Duration::from_millis(25),
            span,
            64,
            MIN_FRESH_UPLOAD_FLOOR - 1,
            MIN_FRESH_UPLOAD_FLOOR - 1,
        ));
        assert!(heap_tex_loop_budget_exceeded(
            0,
            cap_bytes,
            Duration::from_millis(25),
            span,
            64,
            MIN_FRESH_UPLOAD_FLOOR,
            MIN_FRESH_UPLOAD_FLOOR,
        ));

        // 4. 若前置全是未映射/`same` 槽未产生实际上传，达 `MAX_FRESH_FLOOR_SCANNED` 立即封顶防拖尾。
        assert!(!heap_tex_loop_budget_exceeded(
            0,
            cap_bytes,
            Duration::from_millis(25),
            span,
            64,
            0,
            MAX_FRESH_FLOOR_SCANNED - 1,
        ));
        assert!(heap_tex_loop_budget_exceeded(
            0,
            cap_bytes,
            Duration::from_millis(25),
            span,
            64,
            0,
            MAX_FRESH_FLOOR_SCANNED,
        ));
    }

    #[test]
    fn early_heap_buffers_prekick_claims_once_per_frame_and_skips_inactive_frames() {
        use super::{HeapPass, should_prekick_heap_buffers};
        use std::sync::atomic::AtomicU64;

        // 1. 仅 `aside_on && !already_claimed && 最近 2 帧存在 SLOT_STRIDES` 时允许提前派发。
        assert!(!should_prekick_heap_buffers(false, 100, 99, false));
        assert!(!should_prekick_heap_buffers(true, 100, u64::MAX, false));
        assert!(!should_prekick_heap_buffers(true, 100, 97, false));
        assert!(!should_prekick_heap_buffers(true, 100, 99, true));
        assert!(should_prekick_heap_buffers(true, 100, 99, false));
        assert!(should_prekick_heap_buffers(true, 100, 98, false));

        // 2. `HeapPass` 先原子抢占 `claimed` 再进 `WHOLE_PASS`：
        //    持有期间同帧兄弟调用立即零阻塞返回 `None`，未 `finish()` 即 drop 时自动回滚 `claimed` 允许重试。
        let claimed = AtomicU64::new(0);
        let done = AtomicU64::new(0);
        assert!(!HeapPass::is_done(&done, 0));
        let p0 = HeapPass::begin(&claimed, &done, 0).expect("frame 0 must claim");
        assert!(HeapPass::is_claimed(&claimed, 0));
        assert!(!HeapPass::is_done(&done, 0), "stamp must not publish before finish()");
        // 持锁期间兄弟调用无需等待锁即返回 None。
        assert!(HeapPass::begin(&claimed, &done, 0).is_none());
        p0.finish();
        assert!(HeapPass::is_done(&done, 0));
        assert!(HeapPass::begin(&claimed, &done, 0).is_none());

        let p100 = HeapPass::begin(&claimed, &done, 100).expect("frame 100 must claim");
        assert!(!HeapPass::is_done(&done, 100));
        assert!(HeapPass::begin(&claimed, &done, 100).is_none());
        p100.finish();
        assert!(HeapPass::is_done(&done, 100));
        assert!(HeapPass::begin(&claimed, &done, 100).is_none());
        // 乱序迟到的旧帧 99 必须被拒绝且不得回退槽值导致帧 100 再次派发。
        assert!(HeapPass::begin(&claimed, &done, 99).is_none());
        assert!(HeapPass::begin(&claimed, &done, 100).is_none());

        // 若未调用 `finish()` 即 drop（异常退出），自动回滚 `claimed` 且不污染 `done`。
        {
            let _aborted = HeapPass::begin(&claimed, &done, 101).expect("frame 101 must claim");
            assert!(HeapPass::begin(&claimed, &done, 101).is_none());
        }
        assert!(!HeapPass::is_done(&done, 101));
        assert!(!HeapPass::is_claimed(&claimed, 101));
        HeapPass::begin(&claimed, &done, 101).expect("frame 101 retry after drop").finish();
        assert!(HeapPass::is_done(&done, 101));

        HeapPass::begin(&claimed, &done, u64::MAX).expect("u64::MAX must claim").finish();
        assert!(HeapPass::begin(&claimed, &done, u64::MAX).is_none());
    }

    #[test]
    fn state_recycled_clean_and_fresh_addr_cache_invariants() {
        use super::{FreshTable, SlotMask, State};

        // 1. 干净初始化与重复空复位走 `recycled_clean` 快径，且一旦有任何状态写入即标脏触发完整复位。
        let mut st = State::new_for_pipeline(std::ptr::null());
        assert!(st.recycled_clean);
        let gen0 = st.reset_gen.0;
        let tgen0 = st.direct_table_gen;
        st.reset(std::ptr::null());
        assert!(st.recycled_clean);
        assert_eq!(st.reset_gen.0, gen0, "干净列表空复位不得重复推世代做整表清零");
        assert_eq!(st.direct_table_gen, tgen0);

        let empty_tables = st.take_dynamic();
        assert!(empty_tables.dynamic.is_empty());
        assert!(st.recycled_clean, "空列表 take_dynamic 保持干净态");

        st.set_table(false, 1, 0x2000);
        assert!(!st.recycled_clean);
        st.reset(std::ptr::null());
        assert!(st.recycled_clean);
        assert_ne!(st.reset_gen.0, gen0, "脏列表复位必须执行完整复位并推进 reset_gen");
        assert!(st.graphics.is_empty());

        // 2. `fresh_addr_cache` 仅在覆盖块版本号与 epoch 全匹配且 `fresh_tables` 已完备时命中，块版本变更即失效。
        let key = (0xABCDusize, 87u32, 0x1111u64, 0x2222u64);
        let mut ft = FreshTable::new_on_miss(64, 0x4000);
        ft.populated_all = true;
        st.fresh_tables.insert(key, ft);
        let snap = (10u32, 2u8, [3u64, 5, 0, 0, 0]);
        st.record_fresh_addr(st.reset_gen.0, 7, 1, 2, st.direct_table_gen, 0xABCD, 0x4000, 87, snap, key);
        assert_eq!(
            st.lookup_fresh_addr(st.reset_gen.0, 7, 1, 2, st.direct_table_gen, 0xABCD, 0x4000, 87, snap, true, SlotMask::empty()),
            Some(key)
        );
        // 任意覆盖块版本号变化 -> 立即失效。
        let bumped = (10u32, 2u8, [3u64, 6, 0, 0, 0]);
        assert_eq!(
            st.lookup_fresh_addr(st.reset_gen.0, 7, 1, 2, st.direct_table_gen, 0xABCD, 0x4000, 87, bumped, true, SlotMask::empty()),
            None
        );
        // `direct_table_gen` 递增（如 `synced()`）-> 立即失效。
        st.synced();
        assert_eq!(
            st.lookup_fresh_addr(st.reset_gen.0, 7, 1, 2, st.direct_table_gen, 0xABCD, 0x4000, 87, snap, true, SlotMask::empty()),
            None
        );
        // 3. 放置式描述符堆允许标题 CPU 字节直写绕过 API，必须禁用 `fresh_addr_cache`。
        assert!(!State::can_use_fresh_addr_cache(true));
        assert!(State::can_use_fresh_addr_cache(false));
    }

    #[test]
    fn slot_mask_for_each_run_merges_contiguous_and_cross_word_runs() {
        use super::SlotMask;

        let collect_runs = |mask: SlotMask| {
            let mut out = Vec::new();
            mask.for_each_run(|start, len| out.push((start, len)));
            out
        };

        assert_eq!(collect_runs(SlotMask::empty()), vec![]);
        assert_eq!(collect_runs(SlotMask::from_range(256)), vec![(0, 256)]);

        let mut sparse = SlotMask::empty();
        for k in [1u32, 2, 3, 7, 63, 64, 65, 127, 128, 254, 255] {
            sparse.set(k);
        }
        assert_eq!(
            collect_runs(sparse),
            vec![(1, 3), (7, 1), (63, 3), (127, 2), (254, 2)]
        );
    }

    #[test]
    fn refresh_shadow_dedups_directly_and_cbv_pages_coalesce_4k_runs() {
        use super::State;

        let Some(host) = crate::host::host() else {
            return; // 无宿主 GPU 时跳过
        };
        let Ok(list) = host.new_list() else {
            return;
        };
        let addr_base = 0x7B40_0000_0000u64;
        let sh = crate::shadow::Shadow::unbacked(addr_base, std::ptr::null_mut(), 0x1_0000, false);
        let mut st = State::default();

        // 零长度与越界请求直接返回，不分配 `refreshed_seen`。
        st.refresh_shadow(&list, &sh, addr_base, 0);
        st.refresh_shadow(&list, &sh, addr_base + 0x1_0000, 0x1000);
        assert!(st.refreshed_seen.is_none());

        // 同 `(rec_id, buf_epoch, ptr, address, clamped)` 直出并登记无锁去重表；`buf_epoch` 推进后重新放行。
        st.refresh_shadow(&list, &sh, addr_base, 0x1000);
        st.refresh_shadow(&list, &sh, addr_base, 0x1000);
        let rec_id = list.recording_id();
        let ep0 = list.buf_epoch();
        let ptr = std::sync::Arc::as_ptr(&sh) as usize;
        assert!(st.refreshed_seen.as_ref().unwrap().contains(&(rec_id, ep0, ptr, addr_base, 0x1000)));
        list.changed_something();
        let ep1 = list.buf_epoch();
        assert_ne!(ep0, ep1);
        st.refresh_shadow(&list, &sh, addr_base, 0x1000);
        assert!(st.refreshed_seen.as_ref().unwrap().contains(&(rec_id, ep1, ptr, addr_base, 0x1000)));

        // `refresh_cbv_pages` 按 4 KiB 页去重并在同一 epoch 内覆盖相邻页。
        st.refresh_cbv_pages(&list, &sh, addr_base + 0x2000, 0x1800);
        st.refresh_cbv_pages(&list, &sh, addr_base + 0x2800, 0x1000);
        assert_eq!(st.cbv_pages.len(), 2);
        assert!(st.cbv_pages.contains(&(ptr, (addr_base + 0x2000) >> 12)));
        assert!(st.cbv_pages.contains(&(ptr, (addr_base + 0x3000) >> 12)));
        st.flush_pending_refreshes(&list);
        st.discard_pending_refreshes();
    }

    #[test]
    fn root_arg_dirty_and_targets_clean_gen_invalidation_invariants() {
        use super::{State, count_batch_enter, count_batch_leave, drawn, inc_drawn};

        let mut st = State::default();
        st.root_arg_dirty = [0, 0];
        st.stage_ud_cache[0][0].dirty = 0;
        st.stage_ud_cache[0][1].dirty = 0;

        // 首次写入槽 3 标脏，相同值重复写入不额外标脏。
        st.set_table(false, 3, 0x4000);
        assert_eq!(st.root_arg_dirty[0], 1 << 3);
        assert_eq!(st.stage_ud_cache[0][0].dirty, 1 << 3);
        assert_eq!(st.stage_ud_cache[0][1].dirty, 1 << 3);

        st.root_arg_dirty[0] = 0;
        st.stage_ud_cache[0][0].dirty = 0;
        st.set_table(false, 3, 0x4000);
        assert_eq!(st.root_arg_dirty[0], 0);
        assert_eq!(st.stage_ud_cache[0][0].dirty, 0);

        // `set_constants` 相同数据不标脏，变动后标脏。
        st.set_constants(false, 2, &[11, 22], 0);
        assert_eq!(st.root_arg_dirty[0], 1 << 2);
        st.root_arg_dirty[0] = 0;
        st.set_constants(false, 2, &[11, 22], 0);
        assert_eq!(st.root_arg_dirty[0], 0);
        st.set_constants(false, 2, &[11, 99], 0);
        assert_eq!(st.root_arg_dirty[0], 1 << 2);

        // `synced` 与 `external_compute` 必须同时清零 `targets_clean_gen` 并递增 `direct_table_gen`。
        st.targets_clean_gen = (10, 20, 2);
        let g0 = st.direct_table_gen;
        st.synced();
        assert_eq!(st.targets_clean_gen, (0, 0, 0));
        assert_ne!(st.direct_table_gen, g0);

        st.targets_clean_gen = (10, 21, 3);
        let g1 = st.direct_table_gen;
        st.external_compute();
        assert_eq!(st.targets_clean_gen, (0, 0, 0));
        assert_ne!(st.direct_table_gen, g1);
        assert_eq!(st.root_arg_dirty, [u64::MAX; 2]);

        // 验证 `DRAW_COUNT_BATCH` 批累加刷出。
        let before = drawn();
        let nested = count_batch_enter();
        inc_drawn();
        inc_drawn();
        count_batch_leave(nested);
        assert!(drawn() >= before + 2);
    }

    #[test]
    fn fresh_table_key_shares_across_psos_with_lazy_slot_refill() {
        use super::{FreshTable, FreshTableKey, RecordHash, SlotMask, State};

        let mut words = [[0u32; 3]; 8];
        words[0] = [1, 10, 100];
        words[2] = [2, 20, 200];
        words[5] = [5, 50, 500];

        let hash_full = |heap_ptr: usize, table: &[[u32; 3]]| -> FreshTableKey {
            let mut h = RecordHash::default();
            for &w in table {
                h.add(w);
            }
            (heap_ptr, table.len() as u32, h.0, h.1)
        };

        let mut m_a = SlotMask::empty();
        m_a.set(0);
        m_a.set(2);
        let mut m_b = m_a;
        m_b.set(5);
        let mut m_c = SlotMask::empty();
        m_c.set(2);
        m_c.set(5);

        // 不同 `want_mask` 的多个 PSO 访问同一张客体表（`0..n` 相同）必须命中同一个 `FreshTable` 条目，
        // 并通过 `populated_mask` 与 `want_mask.and_not(populated_mask)` 仅补齐新增槽位。
        let key_pso_a = hash_full(0x1000, &words);
        let key_pso_b = hash_full(0x1000, &words);
        assert_eq!(key_pso_a, key_pso_b);

        let mut st = State::default();
        let mut entry = FreshTable::new_on_miss(16, 0x2000);
        entry.populated_mask = m_a;
        entry.populated_all = false;
        st.fresh_tables.insert(key_pso_a, entry);

        let hit_b = st.fresh_tables.get_mut(&key_pso_b).expect("PSO B must share PSO A FreshTable");
        let missing_b = m_b.and_not(hit_b.populated_mask);
        let mut only_5 = SlotMask::empty();
        only_5.set(5);
        assert_eq!(missing_b, only_5);
        hit_b.populated_mask.or_assign(missing_b);
        assert!(m_b.is_subset_of(hit_b.populated_mask));

        // 后续 PSO C 所需槽位 `{2, 5}` 已全部物化：直接零补槽命中。
        let hit_c = st.fresh_tables.get(&key_pso_a).expect("PSO C must hit shared FreshTable");
        assert!(m_c.and_not(hit_c.populated_mask).is_empty());

        // `0..n` 中任意槽位原地改动、表长变化或堆指针变化都必须产生不同键，防串表或读脏。
        words[5] = [6, 60, 600];
        let key_mutated = hash_full(0x1000, &words);
        assert_ne!(key_pso_a, key_mutated);
        assert!(!st.fresh_tables.contains_key(&key_mutated));
        assert_ne!(key_mutated, hash_full(0x1000, &words[..6]));
        assert_ne!(key_mutated, hash_full(0x2000, &words));
    }

    #[test]
    fn direct_table_ready_invalidates_on_inplace_word_overwrite_and_slot_reclaim() {
        use super::{
            DirectTableKey, DirectTableReady, State, TablePlan, direct_group_fingerprint_with,
        };
        use victory_shader::native::{ResourceType, RootType, UsedResource};

        let mk_srv = |slot: u8, k: u32| UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: k * 8,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 0,
            slot,
        };
        let plan = TablePlan::new(&[mk_srv(2, 0), mk_srv(2, 2)], &[]);
        let group = &plan.groups[0];
        assert!(group.all_srv);

        // 模拟 4 槽活动描述符表（每槽 8 dwords = 32 B），槽 0 与槽 2 写入有效 `VIEW_TAG` 描述符字。
        use std::sync::atomic::{AtomicU32, Ordering};
        let backing: [AtomicU32; 32] = std::array::from_fn(|_| AtomicU32::new(0));
        let write_slot = |slot_idx: usize, words: [u32; 3]| {
            let base = slot_idx * 8;
            for (i, w) in words.into_iter().enumerate() {
                backing[base + i].store(w, Ordering::Relaxed);
            }
        };
        let tag = crate::descriptor::VIEW_TAG;
        write_slot(0, [tag, 0x100, (1u32 << 30) | 1]);
        write_slot(2, [tag, 0x200, (1u32 << 30) | 2]);
        let table_addr = backing.as_ptr() as u64;
        let index_of = |handle: u64| -> Option<u32> {
            let off = handle.checked_sub(table_addr)?;
            let idx = off / 32;
            (idx < 4).then_some(idx as u32)
        };

        let key = DirectTableKey {
            state_gen: 7,
            rec_id: 42,
            plan_ptr: std::ptr::from_ref(&plan) as usize,
            table_addr,
            buf_epoch: 10,
            write_epoch: 20,
            tested_depth: 0xD000,
            table_gen: 3,
            gpu_write_gen: 5,
            slot: 2,
            compute: false,
        };
        let fp0 = direct_group_fingerprint_with(group, table_addr, index_of, |_, _| true)
            .expect("valid VIEW_TAG slots must produce fingerprint");

        let mut st = State::default();
        st.direct_ready_ring[0] = DirectTableReady {
            key,
            words_hash: fp0,
            depth_hit: true,
        };

        // 1. 客体描述符字与宿主槽活跃态均未变化：放行整组快跳并还原 `depth_hit`。
        assert_eq!(
            st.try_hit_direct_ready(group, &key, index_of, |_, _| true),
            Some(true)
        );

        // 2. 标题 CPU 在同列表两绘制间原地覆写槽 2 描述符字（所有 epoch 均不变，即使后台已镜像 `is_live_made == true`）：
        //    必须判定指纹失配拒绝快跳并立即作废环槽。
        write_slot(2, [tag, 0x201, (1u32 << 30) | 2]);
        assert_eq!(
            st.try_hit_direct_ready(group, &key, index_of, |_, _| true),
            None
        );
        assert_eq!(st.direct_ready_ring[0].key.state_gen, 0);

        // 3. 重新按新字登记环槽后可再次命中；若后台回收/置空宿主槽 0（`is_live_made` 返回 `false`）必须拒绝快跳并作废环槽。
        let fp1 = direct_group_fingerprint_with(group, table_addr, index_of, |_, _| true)
            .expect("updated VIEW_TAG slots must produce fingerprint");
        assert_ne!(fp0, fp1);
        st.direct_ready_ring[0] = DirectTableReady {
            key,
            words_hash: fp1,
            depth_hit: false,
        };
        assert_eq!(
            st.try_hit_direct_ready(group, &key, index_of, |_, _| true),
            Some(false)
        );
        assert_eq!(
            st.try_hit_direct_ready(group, &key, index_of, |idx, _| idx != 0),
            None
        );
        assert_eq!(st.direct_ready_ring[0].key.state_gen, 0);

        // 4. 槽 0 被原地清零（非 `VIEW_TAG`）时必须返回 `None`。
        st.direct_ready_ring[0] = DirectTableReady {
            key,
            words_hash: fp1,
            depth_hit: false,
        };
        backing[0].store(0, Ordering::Relaxed);
        assert_eq!(
            st.try_hit_direct_ready(group, &key, index_of, |_, _| true),
            None
        );
        assert_eq!(st.direct_ready_ring[0].key.state_gen, 0);
    }

    #[test]
    fn fresh_table_lazy_static_plans_skip_eager_miss_alloc_and_populate_on_cross_epoch_hit() {
        use super::{
            CachedStaticEntry, CachedStaticTarget, FreshTable, ValidCachedTarget,
            pass1_can_skip_post, validate_cached_static_target,
        };
        use victory_shader::native::ResourceType;

        // 1. 表 miss 不急切分配 `cold`（零堆分配），且 Pass-1 对已就绪静态 SRV 直接快跳 Pass 2。
        let mut ft = FreshTable::new_on_miss(64, 0x1_0000);
        assert!(ft.cold.is_none());
        assert!(pass1_can_skip_post(0, true, Some(ResourceType::Srv), Some(ResourceType::Srv), true, true));
        assert!(pass1_can_skip_post(0, true, Some(ResourceType::Srv), None, false, true));
        // 未就绪 SRV、未 `tabled_ok`、含 UAV/selected（`!can_fast_epoch`）或 CBV 仍须进入 Pass 2。
        assert!(!pass1_can_skip_post(0, true, Some(ResourceType::Srv), Some(ResourceType::Srv), false, true));
        assert!(!pass1_can_skip_post(0, true, Some(ResourceType::Srv), Some(ResourceType::Srv), true, false));
        assert!(!pass1_can_skip_post(0, false, Some(ResourceType::Srv), Some(ResourceType::Srv), true, true));
        assert!(!pass1_can_skip_post(0, true, Some(ResourceType::Cbv), Some(ResourceType::Cbv), true, true));
        assert!(!pass1_can_skip_post(2, true, Some(ResourceType::Cbv), Some(ResourceType::Cbv), true, true));

        // 2. 首次跨 `write_epoch` 命中：`take_static_plan` 返回 `None` -> 按需构建并写入缓存；二次跨代命中复用缓存。
        let plan_slot = (0x5000usize, 2u8);
        assert!(ft.take_static_plan(plan_slot).is_none());
        let addr_buf = 0x7B30_0000_0000u64;
        let sh = crate::shadow::Shadow::unbacked(addr_buf, std::ptr::null_mut(), 0x1_0000, false);
        let live_words = [crate::descriptor::VIEW_TAG, 0x200, (1u32 << 30) | 9];
        let entry = CachedStaticEntry {
            kind: ResourceType::Srv,
            words: live_words,
            target: CachedStaticTarget::Buffer {
                shadow: std::sync::Arc::downgrade(&sh),
                address: addr_buf + 64,
                len: 256,
                lookup_addr: addr_buf,
                epochs: crate::shadow::buffer_epochs(addr_buf),
            },
        };
        ft.put_static_plan(plan_slot, vec![entry]);
        let cached = ft.take_static_plan(plan_slot).expect("second cross-epoch hit must reuse lazy plan");
        assert_eq!(cached.len(), 1);
        match validate_cached_static_target(&cached[0]) {
            Some(ValidCachedTarget::Buffer { shadow, address, len }) => {
                assert!(std::sync::Arc::ptr_eq(&shadow, &sh));
                assert_eq!(address, addr_buf + 64);
                assert_eq!(len, 256);
            }
            _ => panic!("expected live buffer target on cached replay"),
        }

        // 3. `Shadow::invalidate()` 与释放均使缓存精准失效，迫使回退重解析。
        sh.invalidate();
        assert!(validate_cached_static_target(&cached[0]).is_none());
        ft.put_static_plan(plan_slot, cached);
        drop(sh);
        let after_drop = ft.take_static_plan(plan_slot).expect("entry still stored until replay");
        assert!(validate_cached_static_target(&after_drop[0]).is_none());
    }

    #[test]
    fn detached_tables_keeps_deduped_resources_past_release_and_reset_gen_wraps() {
        use super::{ResetGen, State};

        // 1. 去重过滤表总内存严格 <= 16 KiB（当前 512 × 16 B = 8 KiB），且惰性分配。
        assert_eq!(State::DYNAMIC_KEPT_SEEN_SLOTS * std::mem::size_of::<(u64, usize)>(), 8192);
        assert!(State::DYNAMIC_KEPT_SEEN_SLOTS * std::mem::size_of::<(u64, usize)>() <= 16 * 1024);

        let mut state = State::default();
        assert!(state.dynamic_kept_seen.is_none());
        assert!(state.dynamic_kept.is_empty());

        // 2. 验证 `reset_gen` 回绕（`u64::MAX -> 1`）必定清零 `dynamic_kept_seen` 避免陈旧世代碰撞。
        state.dynamic_kept_seen = Some(vec![(1u64, 0x1234usize); State::DYNAMIC_KEPT_SEEN_SLOTS].into_boxed_slice());
        let seen_ptr = state.dynamic_kept_seen.as_ref().unwrap().as_ptr();
        state.reset_gen = ResetGen(u64::MAX);
        state.reset(std::ptr::null());
        assert_eq!(state.reset_gen, ResetGen(1));
        assert_eq!(state.dynamic_kept_seen.as_ref().unwrap().as_ptr(), seen_ptr);
        assert!(state.dynamic_kept_seen.as_ref().unwrap().iter().all(|&e| e == (0, 0)));

        // 3. 若本机 D3D12 设备可用，使用真实 `ID3D12Resource` 端到端检验去重、`take_dynamic` 与 `release()` 保活。
        let Some(host) = crate::host::host() else {
            return;
        };
        let Some((res_a, _)) = host.shared_buffer(4096) else {
            return;
        };
        let Some((res_b, _)) = host.shared_buffer(4096) else {
            return;
        };
        state.keep_dynamic_resource(&res_a);
        state.keep_dynamic_resource(&res_a);
        state.keep_dynamic_resource(&res_b);
        state.keep_dynamic_resource(&res_a);
        state.keep_dynamic_resource(&res_b);
        assert_eq!(state.dynamic_kept.len(), 2, "duplicate COM pointers in one list must deduplicate");

        state.dynamic.push((0xDEAD_BEEF, 0, 64));
        let mut detached = state.take_dynamic();
        assert!(state.dynamic.is_empty());
        assert!(state.dynamic_kept.is_empty());
        assert_eq!(detached.dynamic.len(), 1);
        assert_eq!(detached.kept.len(), 2);

        // `DetachedTables::release()` 只归还动态槽位号，严禁提前清空 `kept`（须等 `bury_lag` 后 `Drop`）。
        detached.release();
        assert!(detached.dynamic.is_empty());
        assert_eq!(detached.kept.len(), 2, "kept COM resources must survive release() until Drop");

        // `take_dynamic` 推进 `reset_gen` 后，下轮录制对同一资源可重新登记而不被旧表项误挡。
        state.keep_dynamic_resource(&res_a);
        assert_eq!(state.dynamic_kept.len(), 1);
        drop(detached);
    }

    #[test]
    fn fresh_table_cross_pso_srv_mask_hit_and_epoch_depth_invalidation() {
        use super::{FreshTable, SlotMask, State, TablePlan, fresh_table_can_commit_srv_mask};
        use victory_shader::native::{ResourceType, RootType, UsedResource};

        let mk_used = |slot: u8, kind: ResourceType, dword: u32| UsedResource {
            kind,
            root: RootType::Table,
            table_offset_dwords: dword,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 0,
            slot,
        };
        let mask_of = |bits: &[u32]| {
            let mut m = SlotMask::empty();
            for &b in bits {
                m.set(b);
            }
            m
        };

        // 1. 256 槽 `TablePlan::new` 覆盖 `k = 86`（全局大表 0）与 `k = 255` 边界，`k = 256` 才置 `has_high_srv`。
        let plan_low = TablePlan::new(
            &[
                mk_used(1, ResourceType::Cbv, 8),
                mk_used(1, ResourceType::Srv, 0),
                mk_used(1, ResourceType::Srv, 16),
                mk_used(1, ResourceType::Srv, 86 * 8),
                mk_used(1, ResourceType::Srv, 255 * 8),
                mk_used(1, ResourceType::Uav, 24),
            ],
            &[],
        );
        let g = &plan_low.groups[0];
        assert!(g.has_cbv && g.has_uav && !g.has_high_srv && !g.has_high_used);
        assert_eq!(g.srv_mask, mask_of(&[0, 2, 86, 255]));
        assert_eq!(g.used_mask, mask_of(&[0, 1, 2, 3, 86, 255]));

        let plan_high = TablePlan::new(&[mk_used(2, ResourceType::Srv, 256 * 8)], &[]);
        assert!(plan_high.groups[0].has_high_srv && plan_high.groups[0].has_high_used);
        assert!(plan_high.groups[0].srv_mask.is_empty());

        let plan_unaligned = TablePlan::new(&[mk_used(2, ResourceType::Srv, 4)], &[]);
        assert!(plan_unaligned.groups[0].has_high_srv && plan_unaligned.groups[0].has_high_used);
        assert!(plan_unaligned.groups[0].srv_mask.is_empty());

        let plan_other = TablePlan::new(&[mk_used(2, ResourceType::Other(7), 0)], &[]);
        assert!(plan_other.groups[0].has_high_srv);
        assert!(plan_other.groups[0].srv_mask.is_empty());

        // 2. `last_tables` 4 槽环形表址记录：去重且 4 表交替零淘汰，第 5 表淘汰最早槽。
        let mut ft = FreshTable::new_on_miss(32, 0x1000);
        assert!(ft.seen_table(0x1000));
        assert!(!ft.seen_table(0));
        ft.note_table(0x1000);
        ft.note_table(0x2000);
        ft.note_table(0x3000);
        ft.note_table(0x4000);
        for t in [0x1000, 0x2000, 0x3000, 0x4000] {
            assert!(ft.seen_table(t));
        }
        ft.note_table(0x5000);
        assert!(!ft.seen_table(0x1000));
        for t in [0x2000, 0x3000, 0x4000, 0x5000] {
            assert!(ft.seen_table(t));
        }

        // 3. 分离 `buf_epoch` / `tex_write_epoch` + `has_depth_tex` 精确过滤 + `k = 86` 跨 PSO O(1) 命中。
        ft.commit_buf_srv(10, 10, false, mask_of(&[0, 86]));
        ft.commit_tex_srv(20, 20, 0, false, mask_of(&[2]), SlotMask::empty(), false);
        assert!(!ft.has_depth_tex);

        // 非深度纹理 + 缓冲 SRV：切换 `tested_depth`（0 -> 0xD000）全量保持 O(1) 命中！
        assert_eq!(ft.srv_mask_ready(10, 20, 0xD000, mask_of(&[0, 2, 86]), false), Some(false));
        // 纹理状态推进 `tex_ep`（20 -> 21）：纯缓冲 SRV `{0, 86}` 仍 O(1) 命中，含纹理 `{0, 2, 86}` 返回 None（delta 仅 `{2}`）。
        assert_eq!(ft.srv_mask_ready(10, 21, 0xD000, mask_of(&[0, 86]), false), Some(false));
        assert_eq!(ft.srv_mask_ready(10, 21, 0xD000, mask_of(&[0, 2, 86]), false), None);
        // 缓冲写推进 `buf_ep`（10 -> 11）：纯纹理 `{2}` 在旧 `tex_ep=20` 下仍可独立存活，缓冲 `{0}` 立即失效。
        assert_eq!(ft.srv_mask_ready(11, 20, 0xD000, mask_of(&[2]), false), Some(false));
        assert_eq!(ft.srv_mask_ready(11, 20, 0xD000, mask_of(&[0]), false), None);

        // 加入深度纹理 `k = 5`（在 `depth = 0xD000` 命中）后，仅 `depth` 变化失效纹理掩码，缓冲掩码不受影响。
        ft.commit_tex_srv(20, 20, 0xD000, false, mask_of(&[5]), mask_of(&[5]), true);
        assert!(ft.has_depth_tex);
        assert_eq!(ft.tex_srv_ready_depth, 0xD000);
        assert_eq!(ft.srv_mask_ready(10, 20, 0xD000, mask_of(&[0, 2, 5, 86]), false), Some(true));
        assert_eq!(ft.srv_mask_ready(10, 20, 0xD000, mask_of(&[0, 2, 86]), false), Some(false));
        assert_eq!(ft.srv_mask_ready(10, 20, 0xE000, mask_of(&[5]), false), None);
        assert_eq!(ft.srv_mask_ready(10, 20, 0xE000, mask_of(&[0, 86]), false), Some(false));
        assert_eq!(ft.srv_mask_ready(10, 20, 0xE000, SlotMask::empty(), false), Some(false));
        assert_eq!(ft.srv_mask_ready(10, 20, 0xD000, mask_of(&[0, 5]), true), None);

        // 4. `State::srv_readable_hit` 缓冲/非深度纹理/深度纹理三路隔离校验。
        let mut st = State::default();
        let w_buf = [crate::descriptor::VIEW_TAG, 10, (1u32 << 30) | 1];
        let w_tex = [crate::descriptor::VIEW_TAG, 11, (1u32 << 30) | 1];
        let w_dep = [crate::descriptor::VIEW_TAG, 12, (1u32 << 30) | 1];
        st.note_srv_readable(w_buf, 0xD000, 10, true, false, false);
        st.note_srv_readable(w_tex, 0xD000, 20, false, false, false);
        st.note_srv_readable(w_dep, 0xD000, 20, false, true, true);
        // 缓冲忽略 `tex_epoch` 变更与 `tested_depth` 切换；非深度纹理忽略 `tested_depth` 切换；深度纹理严检 `tested_depth`。
        assert_eq!(st.srv_readable_hit(w_buf, 0, 10, 99), Some((false, true, false)));
        assert_eq!(st.srv_readable_hit(w_buf, 0, 11, 99), None);
        assert_eq!(st.srv_readable_hit(w_tex, 0, 99, 20), Some((false, false, false)));
        assert_eq!(st.srv_readable_hit(w_tex, 0, 99, 21), None);
        assert_eq!(st.srv_readable_hit(w_dep, 0xD000, 99, 20), Some((true, false, true)));
        assert_eq!(st.srv_readable_hit(w_dep, 0, 99, 20), None);

        // 5. 同表 UAV 推进代数时严禁把旧代 SRV 位图提交到新代，防漏 UAV->SRV 屏障。
        assert!(fresh_table_can_commit_srv_mask(10, 10, false));
        assert!(!fresh_table_can_commit_srv_mask(10, 11, false));
        assert!(!fresh_table_can_commit_srv_mask(10, 10, true));
        assert!(!fresh_table_can_commit_srv_mask(10, 11, true));

        let mut uav_tbl = FreshTable::new_on_miss(64, 0x6000);
        uav_tbl.commit_tex_srv(20, 21, 0xD000, false, mask_of(&[0, 1]), SlotMask::empty(), false);
        assert!(uav_tbl.tex_srv_ready_mask.is_empty());
        assert_eq!(uav_tbl.srv_mask_ready(10, 21, 0xD000, mask_of(&[0]), false), None);

        // 6. 惰性 `populated_mask` 跨 PSO 差集补槽：PSO1 物化 `{0, 1, 86}`，PSO2 仅补 `{5, 19}`。
        let mut lazy_tbl = FreshTable::new_on_miss(128, 0x7000);
        let pso1_want = mask_of(&[0, 1, 86]);
        let pso2_want = mask_of(&[0, 1, 5, 19, 86]);
        let pso3_want = mask_of(&[1, 5, 86]);
        lazy_tbl.populated_mask = pso1_want;
        assert!(!lazy_tbl.populated_all);
        let delta_for_pso2 = pso2_want.and_not(lazy_tbl.populated_mask);
        assert_eq!(delta_for_pso2, mask_of(&[5, 19]));
        lazy_tbl.populated_mask.or_assign(delta_for_pso2);
        assert!(pso2_want.is_subset_of(lazy_tbl.populated_mask));
        assert!(pso3_want.is_subset_of(lazy_tbl.populated_mask));
    }

    #[test]
    fn table_plan_merge_plans_dedups_compatible_stages_and_guards_conflicts() {
        use super::{SlotMask, TablePlan};
        use victory_shader::native::{ResourceType, RootType, UsedResource};

        let mk = |slot: u8, kind: ResourceType, k: u32| UsedResource {
            kind,
            root: RootType::Table,
            table_offset_dwords: k * 8,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 0,
            slot,
        };
        let mut expected_used = SlotMask::empty();
        for k in [0, 2, 14, 86] {
            expected_used.set(k);
        }
        let mut expected_srv = SlotMask::empty();
        for k in [2, 14, 86] {
            expected_srv.set(k);
        }

        // 1. 兼容 VS + PS 共享根表 0：合并并去重共享槽 `k = 0, 2`，保留全量 `used_mask`/`srv_mask`。
        let vs = TablePlan::new(&[mk(0, ResourceType::Cbv, 0), mk(0, ResourceType::Srv, 2)], &[]);
        let ps = TablePlan::new(
            &[
                mk(0, ResourceType::Cbv, 0),
                mk(0, ResourceType::Srv, 2),
                mk(0, ResourceType::Srv, 14),
                mk(0, ResourceType::Srv, 86),
            ],
            &[],
        );
        let merged = TablePlan::merge_plans(&[&vs, &ps]).expect("compatible VS+PS must merge");
        assert_eq!(merged.groups.len(), 1);
        assert_eq!(merged.groups[0].entries.len(), 4);
        assert_eq!(merged.groups[0].used_mask, expected_used);
        assert_eq!(merged.groups[0].srv_mask, expected_srv);

        // 2. 直读阶段 `max_dword <= cbv_max_dword` 可安全合并，但 `max_dword > cbv_max_dword` 必须拒绝防膨胀。
        let small_dir = TablePlan::new(&[mk(0, ResourceType::Srv, 4)], &[]);
        let big_cbv = TablePlan::new(&[mk(0, ResourceType::Cbv, 0), mk(0, ResourceType::Srv, 10)], &[]);
        assert!(TablePlan::merge_plans(&[&small_dir, &big_cbv]).is_some());

        let huge_dir = TablePlan::new(&[mk(0, ResourceType::Srv, 80)], &[]);
        let tiny_cbv = TablePlan::new(&[mk(0, ResourceType::Cbv, 0)], &[]);
        assert!(
            TablePlan::merge_plans(&[&huge_dir, &tiny_cbv]).is_none(),
            "direct stage exceeding CBV table length must not inflate fresh snapshot"
        );

        // 3. 不同阶段同偏移声明不同 `ResourceType` 必须拒绝合并。
        let s_srv = TablePlan::new(&[mk(0, ResourceType::Srv, 3)], &[]);
        let s_uav = TablePlan::new(&[mk(0, ResourceType::Uav, 3)], &[]);
        assert!(TablePlan::merge_plans(&[&s_srv, &s_uav]).is_none());
    }

    #[test]
    fn host_list_vacant_vs_occupied_epoch_isolation_and_first_use_pair() {
        let Some(host) = crate::host::host() else {
            return; // no host GPU
        };
        let Ok(list) = host.new_list() else {
            return;
        };
        // 1. 单锁 `first_use_pair` 仅在 `k1` 首次出现时才插入 `k2`（含短路语义与 `k1 == k2` 边界）。
        assert_eq!(list.first_use_pair(0x1001, 0x1002), (true, true));
        assert_eq!(list.first_use_pair(0x1001, 0x1003), (false, false));
        assert!(!list.used(0x1003), "short-circuit on seen k1 must not insert k2");
        assert_eq!(list.first_use_pair(0x1003, 0x1002), (true, false));
        assert_eq!(list.first_use_pair(0x1002, 0x1003), (false, false));
        assert_eq!(list.first_use_pair(0x2001, 0x2001), (true, false));

        // 2. `Vacant` 首次 RT/UAV 登记只推进 `epoch`，绝不推进 `write_epoch` 或 `buf_epoch`；
        //    `Occupied` 状态切换（如 RT -> SRV / UAV -> SRV）推进 `write_epoch` 但不推进 `buf_epoch`。
        let backing = vec![0u8; 4096];
        // `[dimension=3(2D), pad, align_lo, align_hi, width_lo=16, width_hi, height=16, depth1|mip1, format=28(RGBA8), sample=1, quality=0, layout=0, flags=5(RT|UAV), pad]`
        let res_words = [3u32, 0, 0, 0, 16, 0, 16, 0x0001_0001, 28, 1, 0, 0, 5, 0];
        let Some(this) = crate::resource::texture_at(backing.as_ptr() as u64, &res_words) else {
            return;
        };
        let Some(tex) = crate::resource::host_copy(this) else {
            return;
        };
        let (e0, w0, b0) = (list.epoch(), list.write_epoch(), list.buf_epoch());
        // Vacant RT (0x4): 仅 `epoch` 变化，`write_epoch` 与 `buf_epoch` 严格保持不变。
        assert!(list.transition_copy(tex.clone(), 0x4).is_none());
        assert_ne!(list.epoch(), e0);
        assert_eq!(list.write_epoch(), w0, "Vacant RT first-use must not bump write_epoch");
        assert_eq!(list.buf_epoch(), b0, "Vacant RT first-use must not bump buf_epoch");

        // Occupied RT (0x4) -> SRV (0xC0): `write_epoch` 必须推进，`buf_epoch` 保持不变！
        let w1 = list.write_epoch();
        assert!(list.transition_copy(tex.clone(), 0xC0).is_some());
        assert_ne!(list.write_epoch(), w1, "Occupied RT->SRV transition must bump write_epoch");
        assert_eq!(list.buf_epoch(), b0, "Occupied texture transition must not bump buf_epoch");

        // Occupied SRV (0xC0) -> UAV (0x8) -> SRV (0xC0): 每次真实状态迁移都推进 `write_epoch`，保留 UAV->SRV 屏障。
        let w2 = list.write_epoch();
        assert!(list.transition_copy(tex.clone(), 0x8).is_some());
        assert_ne!(list.write_epoch(), w2);
        let w3 = list.write_epoch();
        assert!(list.transition_copy(tex, 0xC0).is_some());
        assert_ne!(list.write_epoch(), w3);
        assert_eq!(list.buf_epoch(), b0);

        // `defer`（标题内存写入回调）推进 `buf_epoch` 与 `write_epoch`。
        let (w4, b4) = (list.write_epoch(), list.buf_epoch());
        list.defer(|| {});
        assert_ne!(list.write_epoch(), w4);
        assert_ne!(list.buf_epoch(), b4);
    }
}

#[cfg(test)]
mod record_hash_tests {
    use super::{Few, RecordHash};

    #[test]
    fn a_few_things_are_kept_in_order_however_many() {
        for n in 0..10u32 {
            let mut few: Few<u32, 4> = Few::default();
            (0..n).for_each(|i| few.push(n - i));
            assert_eq!(few.to_vec(), (0..n).map(|i| n - i).collect::<Vec<_>>());
            few.sort_unstable();
            assert_eq!(few.to_vec(), (1..=n).collect::<Vec<_>>());
        }
    }

    #[test]
    fn records_that_differ_hash_apart() {
        let of = |records: &[[u32; 3]]| {
            let mut h = RecordHash::default();
            records.iter().for_each(|r| h.add(*r));
            h.0
        };
        let mut seen = std::collections::HashSet::new();
        // One record, one word or two of it different; runs of zeros; order.
        for a in 0..64u32 {
            for b in 0..64u32 {
                for c in [0, 1, 0x8000_0000, u32::MAX] {
                    assert!(seen.insert(of(&[[a, b, c]])));
                    assert!(seen.insert(of(&[[1, 2, 3], [a, b, c]])));
                    assert!(seen.insert(of(&[[a, b, c], [1, 2, 3], [0, 0, 0]])));
                }
            }
        }
        assert!(seen.insert(of(&[])));
        // (One record of zeros is among the above.)
        let zeros: Vec<u64> = (2..100).map(|n| of(&vec![[0; 3]; n])).collect();
        assert!(zeros.iter().all(|h| seen.insert(*h)));
    }
}
