//! What goes up to copies in the card's memory goes up as it was when its
//! submission was prepared (`VICTORY_SEND_OWN`, on by default; `0`: as
//! before).
//!
//! The sends were copies out of the copies' CPU sides, which the card makes
//! when it comes to the submission. By then later submissions are prepared
//! (two frames of them with `VICTORY_RELAY`), and their refreshes have
//! written the same CPU sides: the earlier submission's shaders then read a
//! later one's bytes. For what the title's CPU writes that is as on the
//! console (it does not write what the card still reads). But the title's
//! own buffer copies are commands in its lists, and those are done by us
//! when a submission is prepared: "a value to a buffer, a draw that reads
//! it" in one submission and the same with another value in the next is
//! ordinary, and both draws read the second value.
//!
//! So each submission's bytes are taken out of the CPU sides into memory of
//! the submission's own when they are taken from the dirty lists, and the
//! card copies them from there. Runs of a few words, which a refresh that
//! sends only what changed makes many of, go as pairs of offset and value,
//! stored by one dispatch per copy; the others as a copy each.

use super::*;
use crate::shadow::Shadow;

pub(super) fn own() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SEND_OWN").is_none_or(|v| v != "0"))
}

/// Runs up to this many bytes go as pairs.
const SHORT: usize = 256;

/// Whether a run of `len` bytes at offset `at` of a copy goes as pairs.
fn short(at: usize, len: usize) -> bool {
    len <= SHORT && at.is_multiple_of(4) && len.is_multiple_of(4)
}

/// Whether a run of `len` bytes at offset `at` of a copy in the card's memory
/// is no copy command of its own, but pairs of one dispatch.
pub(crate) fn goes_as_words(at: usize, len: usize) -> bool {
    own() && short(at, len)
}

/// Whether the title's bytes that go in under flights' writes
/// (`Shadow::merge_under_writes`) go in by whole words
/// (`VICTORY_UNDER_WORDS=0`: by the bytes that changed, as before).
///
/// By bytes nearly every run (a float's three low bytes) was a copy command
/// of its own, and a submission with more than 4,096 of them stood until the
/// flights had landed: 4 to 14 ms of a steady frame (session play-1125-0203:
/// "more changed runs than a submission sends up"), for some 20 KB. Whole
/// words are pairs of one dispatch, and are not counted.
///
/// A word is taken to be the title's or the shaders', not shared: where the
/// title changed a byte of a word of which a flight's shader writes another
/// byte, that byte is as it was before the flight. The landing rests on the
/// same ([`crate::shadow::exact_back`]).
pub(crate) fn words_under() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| own() && std::env::var_os("VICTORY_UNDER_WORDS").is_none_or(|v| v != "0"))
}

const SCATTER: &str = r#"
#define RS "RootConstants(num32BitConstants=2, b0), SRV(t0), UAV(u0)"
cbuffer Part : register(b0) { uint at; uint count; };
ByteAddressBuffer pairs : register(t0);
RWByteAddressBuffer card : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= count) return;
    uint2 p = pairs.Load2(at + id.x * 8u);
    card.Store(p.x, p.y);
}
"#;

struct Pass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

fn pass(host: &Host) -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let code = compile(SCATTER, windows::core::s!("main"), windows::core::s!("cs_5_1")).ok()?;
        // SAFETY: the code lives through the calls; the root signature is
        // inside it.
        unsafe {
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &code).ok()?;
            let pso: ID3D12PipelineState = host
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })
                .ok()?;
            name(&pso, || "victory: changed words sent to the card".into());
            Some(Pass { root, pso })
        }
    })
    .as_ref()
}

/// Memory a submission's sends come from, mapped.
pub(super) struct Memory {
    buffer: ID3D12Resource,
    data: usize,
    size: u64,
}

// SAFETY: a D3D12 object (free-threaded) and its mapping, with one owner.
unsafe impl Send for Memory {}

impl Drop for Memory {
    fn drop(&mut self) {
        COUNTS[ALIVE].fetch_sub(1, Ordering::Relaxed);
        COUNTS[ALIVE_BYTES].fetch_sub(self.size, Ordering::Relaxed);
    }
}

/// About the memory, for the line ([`report`]): buffers alive and their
/// bytes; of them the spare ones and their bytes (the others are with
/// submissions in flight); the most bytes one submission asked for; the most
/// in flight at once; buffers made since the start; and those let go, by the
/// trim and for being over what is kept ([`kept`]).
static COUNTS: [std::sync::atomic::AtomicU64; 9] = [const { std::sync::atomic::AtomicU64::new(0) }; 9];
const ALIVE: usize = 0;
const ALIVE_BYTES: usize = 1;
const SPARE_NOW: usize = 2;
const SPARE_BYTES: usize = 3;
const LARGEST: usize = 4;
const MOST_FLYING: usize = 5;
const MADE: usize = 6;
const TRIMMED: usize = 7;
const OVER: usize = 8;

/// The line about the memory submissions' sends come from.
pub(crate) fn report() -> String {
    let c = COUNTS.each_ref().map(|c| c.load(Ordering::Relaxed));
    let mb = |bytes: u64| bytes as f64 / f64::from(1u32 << 20);
    format!(
        "bytes submissions send up: {} buffers alive ({:.1} MB), {} in flight, {} spare ({:.1} MB), \
         largest asked {} KB, most in flight at once {}, made {}, let go by the trim {}, \
         let go over the {} MB kept {}",
        c[ALIVE],
        mb(c[ALIVE_BYTES]),
        c[ALIVE].saturating_sub(c[SPARE_NOW]),
        c[SPARE_NOW],
        mb(c[SPARE_BYTES]),
        c[LARGEST].div_ceil(1 << 10),
        c[MOST_FLYING],
        c[MADE],
        c[TRIMMED],
        kept() >> 20,
        c[OVER],
    )
}

/// The bytes of the buffers alive, for who adds up the upload buffers.
pub(crate) fn alive_bytes() -> u64 {
    COUNTS[ALIVE_BYTES].load(Ordering::Relaxed)
}

/// The least a buffer is made with. (It was 8 MiB: every submission in
/// flight at the busiest moment kept 8 MiB on the card, 71 buffers and
/// 568 MB, for 0.1 MB sent a frame. Buffers under 2 MiB the layer below cuts
/// from chunks of its own.)
const LEAST: u64 = 64 << 10;

/// The size a buffer for `asked` bytes is made with: by doubles, so that
/// the next of about this size finds it (what submissions send differs from
/// frame to frame).
fn made_size(asked: u64) -> u64 {
    asked.max(LEAST).next_power_of_two()
}

/// Things of some sizes that nothing holds now, with, for each size, the
/// fewest there were since the last trim: that many nobody needed in all
/// that time, whichever of them were taken and given back meanwhile.
struct Kept<T> {
    things: Vec<(T, u64)>,
    /// By size. A size without an entry had none at the last trim: 0.
    low: std::collections::BTreeMap<u64, usize>,
}

impl<T> Kept<T> {
    const fn new() -> Self {
        Kept {
            things: Vec::new(),
            low: std::collections::BTreeMap::new(),
        }
    }

    fn bytes(&self) -> u64 {
        self.things.iter().map(|(_, size)| size).sum()
    }

    /// One of `size` went: the fewest of that size since the last trim.
    fn fewer(&mut self, size: u64) {
        let now = self.things.iter().filter(|(_, s)| *s == size).count();
        if let Some(low) = self.low.get_mut(&size) {
            *low = (*low).min(now);
        }
    }

    /// The smallest thing of at least `size` bytes, with its size.
    fn take(&mut self, size: u64) -> Option<(T, u64)> {
        let at = self
            .things
            .iter()
            .enumerate()
            .filter(|(_, (_, s))| *s >= size)
            .min_by_key(|(_, (_, s))| *s)
            .map(|(i, _)| i)?;
        let taken = self.things.swap_remove(at);
        self.fewer(taken.1);
        Some(taken)
    }

    /// Evicts largest entries until kept bytes are at most `most`.
    fn cap_bytes(&mut self, most: u64) -> Vec<(T, u64)> {
        let mut over = Vec::new();
        while self.bytes() > most {
            let Some(at) = (0..self.things.len()).max_by_key(|&i| self.things[i].1) else {
                break;
            };
            let gone = self.things.swap_remove(at);
            self.fewer(gone.1);
            over.push(gone);
        }
        over
    }

    /// Keeps `thing` (`size` bytes). What comes back is what goes for the
    /// kept bytes being over `most`, the largest first.
    fn give(&mut self, thing: T, size: u64, most: u64) -> Vec<(T, u64)> {
        self.things.push((thing, size));
        self.cap_bytes(most)
    }

    /// Removes and returns all kept entries, resetting idle watermarks.
    fn drain_all(&mut self) -> Vec<(T, u64)> {
        self.low.clear();
        std::mem::take(&mut self.things)
    }

    /// What nobody needed since the last trim, taken out; the time until
    /// the next begins.
    #[cfg(test)]
    fn trim(&mut self) -> Vec<(T, u64)> {
        self.trim_preserving_warm(0)
    }

    /// 按空闲水位淘汰自上次 trim 以来未被使用的缓冲；当 `max_warm_bytes > 0` 时，
    /// 保留 1 块体积不超过 `max_warm_bytes` 的最大温热缓冲，防止切场景大上传缓冲被周期性误杀重建。
    #[cfg(test)]
    fn trim_preserving_warm(&mut self, max_warm_bytes: u64) -> Vec<(T, u64)> {
        self.trim_preserving_warm_with_small(max_warm_bytes, 0, 0)
    }

    /// 按空闲水位淘汰自上次 trim 以来未被使用的缓冲：
    /// - 当 `max_warm_bytes > 0` 时，保留 1 块体积不超过 `max_warm_bytes` 的最大温热缓冲；
    /// - 当 `small_max_size > 0 && small_budget > 0` 时，额外保留总计不超过 `small_budget`
    ///   且单块不超过 `small_max_size` 的小号温热上传缓冲（避免长停顿/菜单回归后重建小上传缓冲）。
    ///
    /// 受限内存（16 GB RAM）、BAR 或任何内存/显存压力态下调用方传入 `(0, 0, 0)`，维持全量淘汰不变。
    fn trim_preserving_warm_with_small(
        &mut self,
        max_warm_bytes: u64,
        small_max_size: u64,
        small_budget: u64,
    ) -> Vec<(T, u64)> {
        let warm_size = if max_warm_bytes > 0 {
            self.things
                .iter()
                .map(|(_, s)| *s)
                .filter(|&s| s <= max_warm_bytes)
                .max()
        } else {
            None
        };
        let mut small_rem = small_budget;
        let mut out = Vec::new();
        for (size, idle) in std::mem::take(&mut self.low) {
            let count = self.things.iter().filter(|(_, s)| *s == size).count();
            let base_keep = count.saturating_sub(idle);
            let mut keep = base_keep;
            if warm_size == Some(size) {
                keep = keep.max(1).min(count);
                if small_max_size > 0 && size <= small_max_size && keep > base_keep {
                    small_rem = small_rem.saturating_sub(size);
                }
            }
            if small_max_size > 0 && size > 0 && size <= small_max_size && small_rem >= size {
                let extra_avail = count.saturating_sub(keep);
                if extra_avail > 0 {
                    let can_keep = ((small_rem / size) as usize).min(extra_avail);
                    keep += can_keep;
                    small_rem -= (can_keep as u64) * size;
                }
            }
            let drop_n = count.saturating_sub(keep);
            for _ in 0..drop_n {
                let Some(at) = self.things.iter().position(|(_, s)| *s == size) else {
                    break;
                };
                out.push(self.things.swap_remove(at));
            }
        }
        for (_, size) in &self.things {
            *self.low.entry(*size).or_insert(0) += 1;
        }
        out
    }
}

/// What submissions that have run gave back.
static SPARE: Mutex<Kept<Memory>> = Mutex::new(Kept::new());

/// Between two trims of the spare ones on limited-RAM or BAR hosts, milliseconds.
const TRIM_EVERY: u64 = 10_000;
/// 充裕内存主机上的常规空闲回收周期（ms）：避免 10 s 频繁清掉切场景大上传缓冲。
const TRIM_EVERY_ABUNDANT: u64 = 60_000;
/// 充裕内存主机在常规周期回收中保留的单块最大温热上传缓冲上限（256 MiB）。
const WARM_LARGE_KEEP_MAX: u64 = 256 << 20;
/// 充裕内存主机在常规周期回收中额外保活的小号上传缓冲单块上限（4 MiB）与总预算（16 MiB）。
const WARM_SMALL_KEEP_MAX: u64 = 4 << 20;
const WARM_SMALL_KEEP_TOTAL: u64 = 16 << 20;

/// 按内存规模与是否走 BAR 解析空闲回收周期（16 GB RAM 基线维持 10 s 不变）。
#[inline]
fn trim_every_ms_for(limited_ram: bool, card: bool) -> u64 {
    if limited_ram || card {
        TRIM_EVERY
    } else {
        TRIM_EVERY_ABUNDANT
    }
}

/// 按当前主机内存与压力状态解析常规周期回收时允许保留的最大温热缓冲体积（0 表示不保活）。
#[inline]
fn warm_keep_max_for(
    limited_ram: bool,
    card: bool,
    pressured: bool,
    critical_commit: bool,
    emergency: bool,
    shared_tight: bool,
) -> u64 {
    if limited_ram || card || pressured || critical_commit || emergency || shared_tight {
        0
    } else {
        WARM_LARGE_KEEP_MAX
    }
}

/// The spare ones, for the line. Under their lock.
fn note_spare(spare: &Kept<Memory>) {
    COUNTS[SPARE_NOW].store(spare.things.len() as u64, Ordering::Relaxed);
    COUNTS[SPARE_BYTES].store(spare.bytes(), Ordering::Relaxed);
}

/// At most this much is kept: 128 MiB on tight-RAM hosts (enough for two
/// 64 MiB in-flight upload buffers without per-frame CreateCommittedResource
/// thrashing), 768 MiB otherwise, or 256 MiB of the card's memory with
/// [`on_card`]. `VICTORY_SEND_SPARE_MB` overrides it (`0`: none kept; `auto`
/// or unset uses the scaled default).
fn kept() -> u64 {
    static ASKED: OnceLock<Option<u64>> = OnceLock::new();
    let asked = *ASKED.get_or_init(|| crate::residency::env_override_u64("VICTORY_SEND_SPARE_MB"));
    match asked {
        Some(mb) => mb.saturating_mul(1 << 20),
        None if on_card() => 256 << 20,
        None if crate::residency::limited_host_ram() => 256 << 20,
        None => 768 << 20,
    }
}

/// [`kept`] for a limit asked in MiB and [`on_card`].
#[cfg(test)]
fn kept_for(asked_mb: Option<u64>, card: bool) -> u64 {
    match asked_mb {
        Some(mb) => mb.saturating_mul(1 << 20),
        None if card => 256 << 20,
        None => 768 << 20,
    }
}

/// Whether the memory lies in the card's memory, written by the CPU through
/// the bus (`VICTORY_SEND_BAR=1`): the copies on the card's drawing queue, which
/// nothing overlaps, then cross no bus. In a captured frame they took 5.4 ms of
/// the card's 30 (342 copies), and take 0.4 this way; but filling it takes the
/// submitting thread 8-9 ms a frame instead of 3 (73-93 MB, run card-3 against
/// card-1), so it is a loss while the card waits for that thread: off by
/// default.
fn on_card() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SEND_BAR").is_some_and(|v| v == "1"))
}

static ALLOCS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DIRECT_STATS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

fn memory(host: &Host, size: u64) -> Option<Memory> {
    COUNTS[LARGEST].fetch_max(size, Ordering::Relaxed);
    let spare = {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        let taken = spare.take(size);
        note_spare(&spare);
        taken
    };
    let memory = match spare {
        Some((memory, _)) => memory,
        None => {
            let size = made_size(size);
            let mapped = if on_card() { host.mapped_card_buffer(size, false) } else { None };
            let (buffer, data) = match mapped {
                Some(made) => made,
                None => host.upload_buffer(size)?,
            };
            ALLOCS.fetch_add(1, Ordering::Relaxed);
            name(&buffer, || "bytes a submission sends up".into());
            COUNTS[ALIVE].fetch_add(1, Ordering::Relaxed);
            COUNTS[ALIVE_BYTES].fetch_add(size, Ordering::Relaxed);
            COUNTS[MADE].fetch_add(1, Ordering::Relaxed);
            Memory {
                buffer,
                data: data as usize,
                size,
            }
        }
    };
    let flying = COUNTS[ALIVE]
        .load(Ordering::Relaxed)
        .saturating_sub(COUNTS[SPARE_NOW].load(Ordering::Relaxed));
    COUNTS[MOST_FLYING].fetch_max(flying, Ordering::Relaxed);
    Some(memory)
}

/// The submission has run: its memory is kept for the next. What is over
/// what is kept ([`kept`]) goes, and every [`TRIM_EVERY`] what no submission
/// needed in that time. Those are spare, with no submission, and the ones
/// they were with have run: retired outside the lock.
pub(super) fn give_back(memory: Memory) {
    let mut gone = Vec::new();
    {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        let size = memory.size;
        let over = spare.give(memory, size, kept());
        COUNTS[OVER].fetch_add(over.len() as u64, Ordering::Relaxed);
        gone.extend(over);
        static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let limited = crate::residency::limited_host_ram();
        let card = on_card();
        let interval = trim_every_ms_for(limited, card);
        let now = now_ms();
        let last = LAST.load(Ordering::Relaxed);
        if now >= last.saturating_add(interval)
            && LAST
                .compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
        {
            let warm_max = warm_keep_max_for(
                limited,
                card,
                crate::residency::pressured(),
                crate::residency::critical_commit(),
                emergency_pressure(),
                is_shared_tight(),
            );
            let (small_max, small_budget) = if warm_max > 0 {
                (WARM_SMALL_KEEP_MAX, WARM_SMALL_KEEP_TOTAL)
            } else {
                (0, 0)
            };
            let idle = spare.trim_preserving_warm_with_small(warm_max, small_max, small_budget);
            COUNTS[TRIMMED].fetch_add(idle.len() as u64, Ordering::Relaxed);
            gone.extend(idle);
        }
        note_spare(&spare);
    }
    // Let go outside the lock, and like every other object of the host's:
    // once the submissions that could name it have long finished.
    for (memory, _) in gone {
        crate::host::retire(memory);
    }
}

pub(super) fn trim() {
    let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
    if crate::residency::critical_commit() || emergency_pressure() || is_shared_tight() {
        let dropped = spare.drain_all();
        COUNTS[TRIMMED].fetch_add(dropped.len() as u64, Ordering::Relaxed);
        note_spare(&spare);
        drop(spare);
        drop(dropped);
        return;
    }
    // Under moderate host pressure, keep up to 128 MiB of warm upload ring
    // buffers so active frames do not thrash `CreateCommittedResource` across
    // in-flight submissions.
    const WARM_CAP: u64 = 128 << 20;
    let dropped = spare.cap_bytes(WARM_CAP);
    COUNTS[TRIMMED].fetch_add(dropped.len() as u64, Ordering::Relaxed);
    note_spare(&spare);
    drop(spare);
    for (memory, _) in dropped {
        crate::host::retire(memory);
    }
}

/// Since the last frame-rate line: bytes copied, runs copied, words stored,
/// microseconds of taking them out of the CPU sides.
pub(super) static STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// One copy's sends: ranges copied (offset in the copy, in the memory,
/// bytes), and its pairs (where in the memory, how many).
struct Copy {
    runs: Vec<(usize, u64, usize)>,
    pairs: (u64, u32),
}

/// Where a submission's bytes are taken to.
pub(super) struct Own {
    memory: Memory,
    copies: Vec<Copy>,
    /// Bytes of memory used.
    used: u64,
}

/// Runs whose pairs are one piece of work.
const RUNS_AT_A_TIME: usize = 4096;

/// Source, ranges, byte offset of their pairs in the submission memory, and
/// whether `from` is direct title memory (requiring SEH-safe `copy_mapped`).
type PairWork<'a> = (usize, &'a [(usize, usize)], u64, bool);

/// Plan the long runs and short-word chunks in a single pass. Pair offsets
/// are relative to the start of this copy's pair area until its long runs
/// have been assigned. The layout stays exactly as before: long runs first,
/// followed by the aligned pair area.
fn plan_copy<'a>(
    from: usize,
    direct: bool,
    ranges: &'a [(usize, usize)],
    at: &mut u64,
    work: &mut Vec<PairWork<'a>>,
) -> Copy {
    let mut runs = Vec::new();
    let mut words = 0usize;
    let first_work = work.len();
    for chunk in ranges.chunks(RUNS_AT_A_TIME) {
        let before = words;
        for &(a, b) in chunk {
            let len = b - a;
            if short(a, len) {
                words += len / 4;
            } else {
                runs.push((a, *at, len));
                *at += (len as u64).next_multiple_of(16);
            }
        }
        if words > before {
            work.push((from, chunk, before as u64 * 8, direct));
        }
    }
    let pairs = (*at, words as u32);
    for (_, _, to, _) in &mut work[first_work..] {
        *to += *at;
    }
    *at += (words as u64 * 8).next_multiple_of(16);
    Copy { runs, pairs }
}

/// 从客体内存直拷 `[src, src + len)` 到本提交独占可写的上传缓冲/栈缓冲 `dst`：
/// 在 `x86_64` 且 VEH + AVX2 就绪时直走 `shadow::direct_copy_into_slice`（0 次 `ReadProcessMemory`、
/// 未映射空洞经单次 `VirtualQuery` 整洞填零且 0 次 `CMAP_FALLBACK`），否则安全回退 `copy_mapped`。
#[inline]
fn copy_direct_title_slice(dst: *mut u8, src: usize, len: usize) {
    if len == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if crate::shadow::can_direct_avx2() {
        // SAFETY: `dst` 指向本提交独占可写的上传/栈缓冲 `[0, len)`，与客体内存 `[src, src + len)` 互不重叠；
        // `can_direct_avx2()` 已确保 VEH 与 AVX2 就绪。
        unsafe { crate::shadow::direct_copy_into_slice(dst, src, len) };
        return;
    }
    crate::host::copy_mapped(dst, src as *const u8, len, false);
}

/// 线程局部复用的拷贝切片与屏障暂存区，压降 `send::take` 与 `Own::record` 每提交堆分配。
#[derive(Default)]
struct SendScratch {
    direct_moves: Vec<(usize, usize, usize)>,
    parts: Vec<(usize, usize, usize)>,
    first_barriers: Vec<D3D12_RESOURCE_BARRIER>,
    last_barriers: Vec<D3D12_RESOURCE_BARRIER>,
}

const SEND_SCRATCH_CAP_LIMIT: usize = 4096;

impl SendScratch {
    fn clear_moves(&mut self) {
        self.direct_moves.clear();
        self.parts.clear();
        if self.direct_moves.capacity() > SEND_SCRATCH_CAP_LIMIT {
            self.direct_moves = Vec::new();
        }
        if self.parts.capacity() > SEND_SCRATCH_CAP_LIMIT {
            self.parts = Vec::new();
        }
    }

    fn clear_barriers(&mut self) {
        self.first_barriers.clear();
        self.last_barriers.clear();
        if self.first_barriers.capacity() > SEND_SCRATCH_CAP_LIMIT {
            self.first_barriers = Vec::new();
        }
        if self.last_barriers.capacity() > SEND_SCRATCH_CAP_LIMIT {
            self.last_barriers = Vec::new();
        }
    }
}

thread_local! {
    static SEND_SCRATCH: std::cell::RefCell<SendScratch> = std::cell::RefCell::new(SendScratch::default());
}

/// 离开作用域时强制清空 TLS 屏障暂存区，杜绝借用 D3D12 资源指针跨调用残留。
struct ClearBarriersOnDrop<'a>(&'a mut SendScratch);

impl Drop for ClearBarriersOnDrop<'_> {
    fn drop(&mut self) {
        self.0.clear_barriers();
    }
}

/// Takes what `dirty` sends up out of the CPU sides (or safely from title
/// memory for zero-staging direct VRAM windows).
pub(super) fn take(host: &Host, dirty: &[(std::sync::Arc<Shadow>, Vec<(usize, usize)>)]) -> Option<Own> {
    let began = std::time::Instant::now();
    pass(host)?;
    // Runs of whole words of the copy: only those are pairs. (A byte beside
    // them in a word may be the card's.)
    let mut at = 0u64;
    let mut copies = Vec::with_capacity(dirty.len());
    let mut work = Vec::new();
    for (shadow, ranges) in dirty {
        let direct = shadow.card_direct();
        let from = if direct { shadow.span().0 as usize } else { shadow.card_data() as usize };
        copies.push(plan_copy(from, direct, ranges, &mut at, &mut work));
    }
    if at == 0 {
        return None;
    }
    let memory = {
        let _p2_sm = crate::phase2_prof::span(crate::phase2_prof::t::SEND_MEM);
        memory(host, at)?
    };
    let mut moves: Vec<(usize, usize, usize)> = Vec::new();
    SEND_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        scratch.clear_moves();
        for ((shadow, _), copy) in dirty.iter().zip(&copies) {
            if shadow.card_direct() {
                let from = shadow.span().0 as usize;
                scratch
                    .direct_moves
                    .extend(copy.runs.iter().map(|&(a, to, n)| (from + a, memory.data + to as usize, n)));
            } else {
                let from = shadow.card_data() as usize;
                moves.extend(copy.runs.iter().map(|&(a, to, n)| (from + a, memory.data + to as usize, n)));
            }
        }
        let one = |i: usize| {
            let (from, ranges, to, direct) = work[i];
            let mut to = (memory.data + to as usize) as *mut [u32; 2];
            let mut scratch_short = [0u8; SHORT];
            for &(a, b) in ranges.iter().filter(|&&(a, b)| short(a, b - a)) {
                if direct {
                    let len = b - a;
                    copy_direct_title_slice(scratch_short.as_mut_ptr(), from + a, len);
                    for (k, chunk) in scratch_short[..len].chunks_exact(4).enumerate() {
                        let word = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                        // SAFETY: inside `memory`, room reserved by `plan_copy`.
                        unsafe {
                            to.write([(a + k * 4) as u32, word]);
                            to = to.add(1);
                        }
                    }
                } else {
                    for offset in (a..b).step_by(4) {
                        // SAFETY: inside the copy's mapping (its CPU side, which
                        // the thread that asked, and waits, alone writes in these
                        // ranges) and inside the memory, which has room for every
                        // pair, a piece of work's behind the last one's.
                        unsafe {
                            let word = ((from + offset) as *const u32).read_unaligned();
                            to.write([offset as u32, word]);
                            to = to.add(1);
                        }
                    }
                }
            }
        };
        if work.len() == 1 {
            let _p2_sp = crate::phase2_prof::span(crate::phase2_prof::t::SEND_PAIRS);
            one(0);
        } else if !work.is_empty() {
            let _p2_sp = crate::phase2_prof::span(crate::phase2_prof::t::SEND_PAIRS);
            crate::land::each_under(work.len(), &one);
        }
        let direct_total: u64 = scratch.direct_moves.iter().map(|m| m.2 as u64).sum();
        let total_moved: u64 = moves.iter().map(|m| m.2 as u64).sum::<u64>() + direct_total;
        STATS[0].fetch_add(total_moved, Ordering::Relaxed);
        STATS[1].fetch_add((moves.len() + scratch.direct_moves.len()) as u64, Ordering::Relaxed);
        STATS[2].fetch_add(copies.iter().map(|c| u64::from(c.pairs.1)).sum(), Ordering::Relaxed);
        if !moves.is_empty() {
            let _p2_ca = crate::phase2_prof::span(crate::phase2_prof::t::CB_SEND_COPY_ALL);
            crate::shadow::copy_all(moves);
        }
        if !scratch.direct_moves.is_empty() {
            let _p2_sd = crate::phase2_prof::span(crate::phase2_prof::t::SEND_DIRECT);
            const CHUNK: usize = 64 << 10;
            let direct_bytes = direct_total as usize;
            if direct_bytes >= CHUNK || scratch.direct_moves.len() >= 16 {
                let SendScratch { direct_moves, parts, .. } = &mut *scratch;
                parts.clear();
                for &(src, dst, len) in direct_moves.iter() {
                    let mut off = 0;
                    while off < len {
                        let n = (len - off).min(CHUNK);
                        parts.push((src + off, dst + off, n));
                        off += n;
                    }
                }
                if parts.len() > 1 {
                    crate::land::each_under(parts.len(), &|i| {
                        let (src, dst, len) = parts[i];
                        copy_direct_title_slice(dst as *mut u8, src, len);
                    });
                } else if let Some(&(src, dst, len)) = parts.first() {
                    copy_direct_title_slice(dst as *mut u8, src, len);
                }
            } else {
                for &(src, dst, len) in &scratch.direct_moves {
                    copy_direct_title_slice(dst as *mut u8, src, len);
                }
            }
        }
        scratch.clear_moves();
        let elapsed_us = began.elapsed().as_micros() as u64;
        STATS[3].fetch_add(elapsed_us, Ordering::Relaxed);
        DIRECT_STATS[0].fetch_add(direct_total, Ordering::Relaxed);
        DIRECT_STATS[1].fetch_add(total_moved, Ordering::Relaxed);
        DIRECT_STATS[2].fetch_add(elapsed_us, Ordering::Relaxed);
    });
    static LAST_SEND_LOG: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let now = crate::host::now_ms();
    let prev = LAST_SEND_LOG.load(Ordering::Relaxed);
    if now.saturating_sub(prev) >= 15_000
        && LAST_SEND_LOG.compare_exchange(prev, now, Ordering::Relaxed, Ordering::Relaxed).is_ok()
    {
        let d_mb = DIRECT_STATS[0].swap(0, Ordering::Relaxed) >> 20;
        let t_mb = DIRECT_STATS[1].swap(0, Ordering::Relaxed) >> 20;
        let ms = DIRECT_STATS[2].swap(0, Ordering::Relaxed) / 1000;
        let allocs = ALLOCS.swap(0, Ordering::Relaxed);
        tracing::debug!(
            direct_mb = d_mb,
            total_mb = t_mb,
            take_ms = ms,
            send_allocs = allocs,
            kept_mb = kept() >> 20,
            "send::take 15s summary"
        );
    }
    Some(Own { memory, copies, used: at })
}

impl Own {
    /// Records the sends into `list`; the copies that `looked` says are in
    /// `COPY_DEST`, the others in the common state. Those with a "before" are
    /// left readable by compute shaders.
    ///
    /// # Safety
    /// An open list of ours, whose compute state is set anew behind this.
    pub(super) unsafe fn record(
        &self,
        host: &Host,
        list: &ID3D12GraphicsCommandList,
        dirty: &[(std::sync::Arc<Shadow>, Vec<(usize, usize)>)],
        looked: impl Fn(&Shadow) -> bool,
        from: Option<&ID3D12Resource>,
    ) {
        // (With `crate::host::upq`: a copy of the memory in the card's.)
        let source = from.unwrap_or(&self.memory.buffer);
        let read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        let write = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let dest = D3D12_RESOURCE_STATE_COPY_DEST;
        SEND_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            scratch.clear_barriers();
            let guard = ClearBarriersOnDrop(&mut scratch);
            let SendScratch {
                first_barriers: first,
                last_barriers: last,
                ..
            } = &mut *guard.0;
            for ((shadow, _), copy) in dirty.iter().zip(&self.copies) {
                for &(a, from, n) in &copy.runs {
                    // SAFETY: the caller's; live buffers, ranges inside them.
                    unsafe { list.CopyBufferRegion(&shadow.buffer, a as u64, source, from, n as u64) };
                }
                let mut state = (looked(shadow) || !copy.runs.is_empty()).then_some(dest);
                if copy.pairs.1 > 0 {
                    if let Some(was) = state {
                        first.push(transition(&shadow.buffer, was, write));
                    }
                    state = Some(write);
                }
                let hashed = shadow.card_sides().is_some_and(|(_, before, _)| before.is_some());
                if let Some(was) = state
                    && hashed
                    && (!copy.runs.is_empty() || copy.pairs.1 > 0)
                {
                    last.push(transition(&shadow.buffer, was, read));
                }
            }
            // SAFETY: the caller's; live objects.
            unsafe {
                if !first.is_empty() {
                    list.ResourceBarrier(first);
                }
                if let Some(pass) = pass(host)
                    && self.copies.iter().any(|c| c.pairs.1 > 0)
                {
                    list.SetComputeRootSignature(&pass.root);
                    list.SetPipelineState(&pass.pso);
                    list.SetComputeRootShaderResourceView(1, source.GetGPUVirtualAddress());
                    for ((shadow, _), copy) in dirty.iter().zip(&self.copies).filter(|(_, c)| c.pairs.1 > 0) {
                        list.SetComputeRootUnorderedAccessView(2, shadow.buffer.GetGPUVirtualAddress());
                        const MOST: u32 = 64 * D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION;
                        let (at, words) = copy.pairs;
                        let mut done = 0;
                        while done < words {
                            let n = (words - done).min(MOST);
                            let constants = [at as u32 + done * 8, n];
                            list.SetComputeRoot32BitConstants(0, 2, constants.as_ptr().cast(), 0);
                            list.Dispatch(n.div_ceil(64), 1, 1);
                            done += n;
                        }
                    }
                }
                if !last.is_empty() {
                    list.ResourceBarrier(last);
                }
            }
        });
    }

    /// The memory and the bytes of it used.
    pub(super) fn source(&self) -> (&ID3D12Resource, u64) {
        (&self.memory.buffer, self.used)
    }

    /// The memory, to be kept until the submission has run.
    pub(super) fn memory(self) -> Memory {
        self.memory
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Unset, as before: 768 MiB, 256 MiB in the card's memory. An asked
    /// limit wins.
    #[test]
    fn kept_is_as_before_unless_asked() {
        assert_eq!(kept_for(None, false), 768 << 20);
        assert_eq!(kept_for(None, true), 256 << 20);
        for card in [false, true] {
            assert_eq!(kept_for(Some(64), card), 64 << 20);
            assert_eq!(kept_for(Some(0), card), 0);
        }
    }

    // Reference layout from the old multi-pass planner.
    fn reference<'a>(
        from: usize,
        ranges: &'a [(usize, usize)],
        at: &mut u64,
        work: &mut Vec<PairWork<'a>>,
    ) -> Copy {
        let mut runs = Vec::new();
        for &(a, b) in ranges.iter().filter(|&&(a, b)| !short(a, b - a)) {
            runs.push((a, *at, b - a));
            *at += ((b - a) as u64).next_multiple_of(16);
        }
        let words = ranges.iter().filter(|&&(a, b)| short(a, b - a))
            .map(|&(a, b)| (b - a) / 4).sum::<usize>();
        let pairs = (*at, words as u32);
        *at += (words as u64 * 8).next_multiple_of(16);
        let mut to = pairs.0;
        for chunk in ranges.chunks(RUNS_AT_A_TIME) {
            let words = chunk.iter().filter(|&&(a, b)| short(a, b - a))
                .map(|&(a, b)| (b - a) / 4).sum::<usize>();
            if words != 0 {
                work.push((from, chunk, to, false));
                to += words as u64 * 8;
            }
        }
        Copy { runs, pairs }
    }

    #[test]
    fn single_scan_preserves_upload_layout() {
        let mixed: Vec<_> = (0..RUNS_AT_A_TIME * 3 + 7)
            .map(|i| {
                let a = i * 512;
                match i % 6 {
                    0 => (a, a + 256),
                    1 => (a, a + 260),
                    2 => (a + 1, a + 5),
                    3 => (a, a + 3),
                    4 => (a, a + 4),
                    _ => (a, a),
                }
            })
            .collect();
        let only_long = vec![(0, 512); RUNS_AT_A_TIME + 1];
        let only_short = vec![(0, 4); RUNS_AT_A_TIME + 1];
        let cases = [&[][..], &mixed[..], &only_long[..], &only_short[..], &mixed[..]];
        let (mut old_at, mut new_at) = (0, 0);
        let (mut old_work, mut new_work) = (Vec::new(), Vec::new());
        for (i, ranges) in cases.into_iter().enumerate() {
            let old = reference(i, ranges, &mut old_at, &mut old_work);
            let new = plan_copy(i, false, ranges, &mut new_at, &mut new_work);
            assert_eq!(new.runs, old.runs);
            assert_eq!(new.pairs, old.pairs);
            assert_eq!(new_at, old_at);
        }
        assert_eq!(new_work, old_work);
    }

    fn sizes<T>(things: &[(T, u64)]) -> Vec<u64> {
        let mut sizes: Vec<u64> = things.iter().map(|(_, s)| *s).collect();
        sizes.sort_unstable();
        sizes
    }

    /// A buffer is as large as what is asked, by doubles, and not under the
    /// least: a submission that sends a few KB does not make 8 MiB.
    #[test]
    fn a_buffer_is_made_for_what_is_sent() {
        assert_eq!(made_size(1), 64 << 10);
        assert_eq!(made_size(4000), 64 << 10);
        assert_eq!(made_size(64 << 10), 64 << 10);
        assert_eq!(made_size((64 << 10) + 1), 128 << 10);
        assert_eq!(made_size(100 << 10), 128 << 10);
        assert_eq!(made_size(3 << 20), 4 << 20);
        assert_eq!(made_size(9 << 20), 16 << 20);
    }

    /// The smallest that fits is taken, and nothing if none fits.
    #[test]
    fn the_smallest_that_fits_is_taken() {
        let mut kept = Kept::new();
        for (name, size) in [('a', 256), ('b', 64), ('c', 128)] {
            assert!(kept.give(name, size, u64::MAX).is_empty());
        }
        assert_eq!(kept.take(100), Some(('c', 128)));
        assert_eq!(kept.take(100), Some(('a', 256)));
        assert_eq!(kept.take(100), None);
        assert_eq!(kept.take(1), Some(('b', 64)));
    }

    /// Past the most kept, the largest go until the rest is under it.
    #[test]
    fn over_the_most_kept_the_largest_go() {
        let mut kept = Kept::new();
        assert!(kept.give('a', 64, 200).is_empty());
        assert!(kept.give('b', 128, 200).is_empty());
        assert_eq!(kept.give('c', 64, 200), vec![('b', 128)]);
        assert_eq!(kept.bytes(), 128);
        assert_eq!(kept.give('d', 512, 200), vec![('d', 512)]);
        assert_eq!(sizes(&kept.things), [64, 64]);
    }

    /// Five of a size, of which at most two are out at once between two
    /// trims: three go, whichever were taken. What came back since the last
    /// trim stays one time more.
    #[test]
    fn the_trim_lets_go_what_was_never_needed() {
        let mut kept = Kept::new();
        for i in 0..5 {
            kept.give(i, 64, u64::MAX);
        }
        kept.give(9, 1024, u64::MAX);
        // All came since the last trim: none is known to be idle.
        assert!(kept.trim().is_empty());
        for _ in 0..3 {
            let a = kept.take(10).unwrap();
            let b = kept.take(10).unwrap();
            kept.give(a.0, a.1, u64::MAX);
            kept.give(b.0, b.1, u64::MAX);
        }
        // The large one was never taken; of the small ones three never
        // were needed at once with the others.
        assert_eq!(sizes(&kept.trim()), [64, 64, 64, 1024]);
        assert_eq!(sizes(&kept.things), [64, 64]);
        // The same use again: nothing more to let go.
        let a = kept.take(10).unwrap();
        let b = kept.take(10).unwrap();
        assert_eq!(kept.take(10), None);
        kept.give(a.0, a.1, u64::MAX);
        kept.give(b.0, b.1, u64::MAX);
        assert!(kept.trim().is_empty());
        assert_eq!(sizes(&kept.things), [64, 64]);
    }

    /// A larger one that served a smaller asking was needed: it stays.
    #[test]
    fn a_larger_one_taken_for_want_of_a_smaller_stays() {
        let mut kept = Kept::new();
        kept.give('a', 64, u64::MAX);
        kept.give('b', 256, u64::MAX);
        assert!(kept.trim().is_empty());
        let a = kept.take(10).unwrap();
        let b = kept.take(10).unwrap();
        assert_eq!((a.1, b.1), (64, 256));
        kept.give(a.0, a.1, u64::MAX);
        kept.give(b.0, b.1, u64::MAX);
        assert!(kept.trim().is_empty());
        assert_eq!(kept.things.len(), 2);
    }

    /// After one went for being over the most kept, the trim lets go the
    /// idle one that is left, and not the one that came since.
    #[test]
    fn the_trim_after_one_went_over_the_most_kept() {
        let mut kept = Kept::new();
        kept.give('a', 128, u64::MAX);
        kept.give('b', 128, u64::MAX);
        assert!(kept.trim().is_empty());
        // Now both count as idle; one goes for room.
        assert_eq!(kept.give('c', 64, 200).len(), 1);
        let out = kept.trim();
        assert_eq!(sizes(&out), [128]);
        assert_eq!(sizes(&kept.things), [64]);
    }

    /// Pressure trimming (`cap_bytes` and `drain_all`) keeps idle watermarks
    /// consistent and drops largest buffers first.
    #[test]
    fn pressure_trim_caps_and_drains_cleanly() {
        let mut kept = Kept::new();
        kept.give('a', 64, u64::MAX);
        kept.give('b', 256, u64::MAX);
        kept.give('c', 128, u64::MAX);
        assert!(kept.trim().is_empty());
        let dropped = kept.cap_bytes(200);
        assert_eq!(sizes(&dropped), [256]);
        assert_eq!(kept.bytes(), 192);
        // Remaining idle buffers still trim cleanly without stale watermark counts.
        let drained = kept.drain_all();
        assert_eq!(sizes(&drained), [64, 128]);
        assert_eq!(kept.bytes(), 0);
        assert!(kept.trim().is_empty());
    }

    #[test]
    fn report_and_alive_bytes_format_cleanly() {
        let line = report();
        assert!(line.starts_with("bytes submissions send up:"));
        let _ = alive_bytes();
    }

    #[test]
    fn warm_large_upload_buffer_is_preserved_on_abundant_ram_and_drained_under_pressure() {
        const MIB: u64 = 1 << 20;
        // 16 GB RAM 与 BAR 场景严格保持原 10 s 周期且不保活。
        assert_eq!(trim_every_ms_for(true, false), TRIM_EVERY);
        assert_eq!(trim_every_ms_for(false, true), TRIM_EVERY);
        assert_eq!(trim_every_ms_for(false, false), TRIM_EVERY_ABUNDANT);
        assert_eq!(warm_keep_max_for(true, false, false, false, false, false), 0);
        assert_eq!(warm_keep_max_for(false, false, true, false, false, false), 0);
        assert_eq!(warm_keep_max_for(false, false, false, false, true, false), 0);
        assert_eq!(warm_keep_max_for(false, false, false, false, false, true), 0);
        assert_eq!(warm_keep_max_for(false, false, false, false, false, false), WARM_LARGE_KEEP_MAX);

        // 256 MiB 温热缓冲在常规 60 s 空闲回收中保留 1 块，其余闲置中小块及超限 512 MiB 块正常回收。
        let mut kept = Kept::new();
        kept.give("small1", 4 * MIB, u64::MAX);
        kept.give("small2", 4 * MIB, u64::MAX);
        kept.give("warm256", 256 * MIB, u64::MAX);
        kept.give("oversize512", 512 * MIB, u64::MAX);
        // 首轮建立低水位基线。
        assert!(kept.trim_preserving_warm(WARM_LARGE_KEEP_MAX).is_empty());
        // 第二轮全闲置：仅保留 1 块 256 MiB，其余全部淘汰。
        let dropped = kept.trim_preserving_warm(WARM_LARGE_KEEP_MAX);
        assert_eq!(sizes(&dropped), [4 * MIB, 4 * MIB, 512 * MIB]);
        assert_eq!(sizes(&kept.things), [256 * MIB]);

        // 压力/紧急态下 `warm_max = 0` 或 `drain_all()` 立即清空。
        let emergency_dropped = kept.drain_all();
        assert_eq!(sizes(&emergency_dropped), [256 * MIB]);
        assert_eq!(kept.bytes(), 0);
    }

    #[test]
    fn warm_small_upload_floor_keeps_up_to_16mib_on_abundant_and_zero_on_limited_or_pressure() {
        const MIB: u64 = 1 << 20;
        let mut kept = Kept::new();
        kept.give("m1_a", MIB, u64::MAX);
        kept.give("m1_b", MIB, u64::MAX);
        kept.give("m4_a", 4 * MIB, u64::MAX);
        kept.give("m4_b", 4 * MIB, u64::MAX);
        kept.give("m4_c", 4 * MIB, u64::MAX);
        kept.give("m4_d", 4 * MIB, u64::MAX);
        kept.give("m4_e", 4 * MIB, u64::MAX);
        kept.give("m256", 256 * MIB, u64::MAX);
        kept.give("m512", 512 * MIB, u64::MAX);

        // 首轮建立低水位基线。
        assert!(
            kept.trim_preserving_warm_with_small(
                WARM_LARGE_KEEP_MAX,
                WARM_SMALL_KEEP_MAX,
                WARM_SMALL_KEEP_TOTAL,
            )
            .is_empty()
        );
        // 第二轮全闲置：保留 2x1 MiB + 3x4 MiB (=14 MiB <= 16 MiB) + 1x256 MiB，淘汰 2x4 MiB 与 1x512 MiB。
        let dropped = kept.trim_preserving_warm_with_small(
            WARM_LARGE_KEEP_MAX,
            WARM_SMALL_KEEP_MAX,
            WARM_SMALL_KEEP_TOTAL,
        );
        assert_eq!(sizes(&dropped), [4 * MIB, 4 * MIB, 512 * MIB]);
        assert_eq!(
            sizes(&kept.things),
            [MIB, MIB, 4 * MIB, 4 * MIB, 4 * MIB, 256 * MIB]
        );

        // 压力/受限态下传入 `(0, 0, 0)`：全部清空，0 保活。
        let pressure_dropped = kept.trim_preserving_warm_with_small(0, 0, 0);
        assert_eq!(
            sizes(&pressure_dropped),
            [MIB, MIB, 4 * MIB, 4 * MIB, 4 * MIB, 256 * MIB]
        );
        assert_eq!(kept.bytes(), 0);

        // 无大缓冲仅有 5 块 4 MiB 时，`warm_size` 与小缓冲共享 16 MiB 严格总额（保留 4 块 = 16 MiB）。
        for tag in ["s0", "s1", "s2", "s3", "s4"] {
            kept.give(tag, 4 * MIB, u64::MAX);
        }
        assert!(
            kept.trim_preserving_warm_with_small(
                WARM_LARGE_KEEP_MAX,
                WARM_SMALL_KEEP_MAX,
                WARM_SMALL_KEEP_TOTAL,
            )
            .is_empty()
        );
        let dropped_only_small = kept.trim_preserving_warm_with_small(
            WARM_LARGE_KEEP_MAX,
            WARM_SMALL_KEEP_MAX,
            WARM_SMALL_KEEP_TOTAL,
        );
        assert_eq!(sizes(&dropped_only_small), [4 * MIB]);
        assert_eq!(kept.bytes(), WARM_SMALL_KEEP_TOTAL);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn send_direct_copies_across_unmapped_hole_with_zero_cmap_fallback() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const PAGE: usize = 4096;
        const TOTAL: usize = 16 * PAGE;

        // SAFETY: 独立测试保留 64 KiB 虚拟地址空间并在末尾释放。
        let region = unsafe {
            VirtualAlloc(std::ptr::null(), TOTAL, MEM_RESERVE, PAGE_READWRITE)
        } as usize;
        assert_ne!(region, 0);

        // 提交前 2 页（填 0xA5）与后 2 页（填 0x5A），中间 12 页（48 KiB）保留为空洞。
        // SAFETY: 在本测试保留区内提交前后各 2 页并写入测试字节。
        unsafe {
            assert!(!VirtualAlloc(region as *const _, 2 * PAGE, MEM_COMMIT, PAGE_READWRITE).is_null());
            assert!(
                !VirtualAlloc(
                    (region + 14 * PAGE) as *const _,
                    2 * PAGE,
                    MEM_COMMIT,
                    PAGE_READWRITE,
                )
                .is_null()
            );
            (region as *mut u8).write_bytes(0xA5, 2 * PAGE);
            ((region + 14 * PAGE) as *mut u8).write_bytes(0x5A, 2 * PAGE);
        }

        let mut dst = vec![0xCCu8; TOTAL];
        crate::shadow::reset_test_direct_counters();
        copy_direct_title_slice(dst.as_mut_ptr(), region, TOTAL);

        assert!(dst[..2 * PAGE].iter().all(|&b| b == 0xA5));
        assert!(dst[2 * PAGE..14 * PAGE].iter().all(|&b| b == 0x00));
        assert!(dst[14 * PAGE..].iter().all(|&b| b == 0x5A));
        if crate::shadow::can_direct_avx2() {
            let (skips, hole_bytes, cmap_fallbacks) = crate::shadow::test_direct_counters();
            assert!(skips >= 1, "应经 VirtualQuery 整洞跳过空洞");
            assert_eq!(hole_bytes, (12 * PAGE) as u64);
            assert_eq!(cmap_fallbacks, 0, "SEND_DIRECT 跨纯未映射空洞必须保持 0 次 CMAP_FALLBACK");
        }

        // 同步验证 `copy_mapped_sparse` 对同一稀疏布局产生一致字节（跳过首轮整段 ReadProcessMemory）。
        let mut sparse_dst = vec![0xDDu8; TOTAL];
        crate::host::copy_mapped_sparse(sparse_dst.as_mut_ptr(), region as *const u8, TOTAL);
        assert_eq!(sparse_dst, dst);

        // SAFETY: 释放测试保留区。
        unsafe { VirtualFree(region as *mut _, 0, MEM_RELEASE) };
    }
}
