//! 按提交共享的 prelude 命令分配器/列表池、同批过渡屏障合并与 `E_INVALIDARG` 隔离恢复。
//!
//! 同一 `submit_with` 中多个非空 prelude 顺序录制、彼此不重叠打开，满足 D3D12
//! “同一 `ID3D12CommandAllocator` 任意时刻至多一个开放 `ID3D12GraphicsCommandList`”
//! 约束；同时提供同资源屏障首尾合并、分步错误标签、限频诊断快照与毒化分配器隔离恢复，
//! 避免偶发 `0x80070057` 触发 `TerminateProcess` 闪退。

use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use windows::Win32::Foundation::{E_INVALIDARG, E_OUTOFMEMORY};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_RESOURCE_BARRIER, D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
    D3D12_RESOURCE_STATES, ID3D12CommandAllocator, ID3D12CommandList, ID3D12GraphicsCommandList,
    ID3D12Resource,
};
use windows::core::Interface;

use super::{ByCopy, Host, LISTS, legal_for, now_ms, transition};

/// `(正常空闲上限, 内存承压上限)`：按提交共享分配器后 128 个已覆盖 ~6 帧飞行提交。
const ALLOCS_MOST: (usize, usize) = (128, 32);
/// `(正常空闲上限, 内存承压上限)`：与原 `PRELUDES_MOST` 对齐，覆盖多帧非空 prelude 列表。
const LISTS_MOST: (usize, usize) = (512, 128);
/// 暂存容器回池时的最大保留容量，避免偶发大提交长期占用堆内存。
const MAX_SCRATCH_CAP: usize = 512;
/// 每次从 `PRELUDE_POOL` 批量预取的空闲 prelude 列表上限，压降单帧锁获取次数。
const PRELUDE_LIST_BATCH: usize = 8;
/// `E_INVALIDARG` 现场快照日志限频间隔（前 5 次立即输出，之后每 5 s 最多 1 次）。
const SNAPSHOT_INTERVAL_MS: u64 = 5_000;
/// 单次现场快照最多展开的过渡屏障条目数，防止日志刷屏。
const SNAPSHOT_MAX_BARRIERS: usize = 16;

/// `PreludeBatch` 单次录制中的精确子步骤标签，用于定位失败 API。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PreludeStep {
    AllocReset,
    CreateCommandAllocator,
    ListReset,
    CreateCommandList,
    ListClose,
    ListCast,
}

impl PreludeStep {
    pub(super) const fn as_str(self) -> &'static str {
        match self {
            Self::AllocReset => "alloc.Reset",
            Self::CreateCommandAllocator => "CreateCommandAllocator",
            Self::ListReset => "list.Reset",
            Self::CreateCommandList => "CreateCommandList",
            Self::ListClose => "list.Close",
            Self::ListCast => "list.cast",
        }
    }
}

/// 携带精确步骤标签的 prelude 录制错误。
pub(super) struct PreludeError {
    pub(super) step: PreludeStep,
    pub(super) error: windows::core::Error,
}

/// `PreludeBatch::record_with_recovery` 的执行结果。
pub(super) enum RecordOutcome {
    /// 正常或经隔离恢复成功录制并关闭的命令列表。
    Recorded(ID3D12CommandList),
    /// 遭遇 `E_INVALIDARG` 且降级恢复亦无法闭合，但设备仍健康；跳过该 prelude 保活进程。
    SkippedAfterInvalidArg,
    /// 不可恢复错误（设备移除、OOM 耗尽或底层对象创建失败），交由调用方走 `fail()`。
    Fatal(PreludeError),
}

/// 与 D3D12 解耦的泛型分配器/列表池核心（所有丢弃对象由调用方在锁外释放）。
struct PoolCore<A, L> {
    allocs: Vec<A>,
    lists: Vec<L>,
    allocs_cap: usize,
    lists_cap: usize,
}

impl<A, L> PoolCore<A, L> {
    const fn new(allocs_cap: usize, lists_cap: usize) -> Self {
        Self {
            allocs: Vec::new(),
            lists: Vec::new(),
            allocs_cap,
            lists_cap,
        }
    }

    fn pop_alloc(&mut self) -> Option<A> {
        self.allocs.pop()
    }

    /// 单锁批量弹出至多 `want_lists` 个空闲列表，避免同批内逐列表重复争抢池锁。
    fn pop_lists(&mut self, want_lists: usize, out_lists: &mut Vec<L>) {
        let take = want_lists.min(self.lists.len());
        let split = self.lists.len() - take;
        out_lists.extend(self.lists.drain(split..));
    }

    /// 单锁同时取出 1 个分配器与一批空闲列表，将首次 prelude 录制从两次加锁合并为一次。
    fn pop_alloc_and_lists(&mut self, want_lists: usize, out_lists: &mut Vec<L>) -> Option<A> {
        let alloc = self.pop_alloc();
        if want_lists > 0 {
            self.pop_lists(want_lists, out_lists);
        }
        alloc
    }

    /// 归还未曾使用的预取列表至空闲池（超上限部分写入 `overflow_lists` 由调用方锁外释放）。
    fn give_lists(&mut self, lists: impl IntoIterator<Item = L>, overflow_lists: &mut Vec<L>) {
        for l in lists {
            if self.lists.len() < self.lists_cap {
                self.lists.push(l);
            } else {
                overflow_lists.push(l);
            }
        }
    }

    fn give_batch(
        &mut self,
        batch: BatchCore<A, L>,
        overflow_allocs: &mut Vec<A>,
        overflow_lists: &mut Vec<L>,
    ) {
        for a in batch.allocator.into_iter().chain(batch.extra_allocators) {
            if self.allocs.len() < self.allocs_cap {
                self.allocs.push(a);
            } else {
                overflow_allocs.push(a);
            }
        }
        // 发生过失败隔离的毒化分配器仅保活至 GPU 完成，绝不重新放回空闲池。
        overflow_allocs.extend(batch.retired_allocators);
        self.give_lists(
            batch.lists.into_iter().chain(batch.spare_lists),
            overflow_lists,
        );
    }

    fn trim_to(
        &mut self,
        keep_allocs: usize,
        keep_lists: usize,
        gone_allocs: &mut Vec<A>,
        gone_lists: &mut Vec<L>,
    ) {
        let ka = self.allocs.len().min(keep_allocs);
        gone_allocs.extend(self.allocs.drain(ka..));
        let kl = self.lists.len().min(keep_lists);
        gone_lists.extend(self.lists.drain(kl..));
    }
}

/// 单次提交内共享分配器与已关闭列表的泛型批状态。
struct BatchCore<A, L> {
    allocator: Option<A>,
    /// 本提交中途发生 OOM 并换用新分配器时，此前已录列表所依赖的旧分配器保留至此，GPU 完成后回池。
    extra_allocators: Vec<A>,
    /// 挂着未成功 `Close()` 列表的毒化分配器：若批内已有已录列表则保活至 GPU 完成，随后直接销毁绝不复用。
    retired_allocators: Vec<A>,
    lists: Vec<L>,
    /// 从 `PRELUDE_POOL` 批量预取、尚未用于录制的空闲列表缓存；批结束时即时还池，不随飞行提交滞留。
    spare_lists: Vec<L>,
    /// 每次批量向池预取的列表数上限（由本提交列表总数裁剪至 `1..=PRELUDE_LIST_BATCH`）。
    batch_want: usize,
}

impl<A, L> Default for BatchCore<A, L> {
    fn default() -> Self {
        Self {
            allocator: None,
            extra_allocators: Vec::new(),
            retired_allocators: Vec::new(),
            lists: Vec::new(),
            spare_lists: Vec::new(),
            batch_want: PRELUDE_LIST_BATCH,
        }
    }
}

impl<A, L> BatchCore<A, L> {
    fn with_hint(runs_len: usize) -> Self {
        Self {
            batch_want: runs_len.clamp(1, PRELUDE_LIST_BATCH),
            ..Self::default()
        }
    }

    fn is_empty(&self) -> bool {
        self.allocator.is_none()
            && self.extra_allocators.is_empty()
            && self.retired_allocators.is_empty()
            && self.lists.is_empty()
            && self.spare_lists.is_empty()
    }

    /// 切换掉当前分配器以准备 OOM 重试：若已有已录列表则保留旧分配器至 GPU 完成，否则直接丢弃。
    fn rotate_allocator_on_oom(&mut self) -> Option<A> {
        let prev = self.allocator.take()?;
        if !self.lists.is_empty() {
            self.extra_allocators.push(prev);
            None
        } else {
            Some(prev)
        }
    }

    /// 隔离挂着未正常关闭列表的当前分配器，防止同分配器继续 `Reset` 下一列表或污染空闲池：
    /// 批内已有已录列表时移入 `retired_allocators` 保活至 GPU 完成再销毁；否则立即释放。
    fn isolate_failed_allocator(&mut self) -> Option<A> {
        let prev = self.allocator.take()?;
        if !self.lists.is_empty() {
            self.retired_allocators.push(prev);
            None
        } else {
            Some(prev)
        }
    }
}

/// O(1) 同批过渡屏障合并：过滤 `before == after`，对同 `key` 合并首尾状态，若首尾相消则剔除。
#[allow(clippy::too_many_arguments)]
fn push_coalesced<T>(
    items: &mut Vec<T>,
    index: &mut ByCopy<usize>,
    key: usize,
    before: u32,
    after: u32,
    make: impl FnOnce(u32, u32) -> T,
    get_key: impl Fn(&T) -> usize,
    get_before: impl Fn(&T) -> u32,
    set_after: impl Fn(&mut T, u32),
) {
    if before == after {
        return;
    }
    if let Some(&idx) = index.get(&key) {
        if get_before(&items[idx]) == after {
            index.remove(&key);
            items.swap_remove(idx);
            if idx < items.len() {
                let moved_key = get_key(&items[idx]);
                index.insert(moved_key, idx);
            }
        } else {
            set_after(&mut items[idx], after);
        }
        return;
    }
    let idx = items.len();
    items.push(make(before, after));
    index.insert(key, idx);
}

#[inline]
fn barrier_resource_key(b: &D3D12_RESOURCE_BARRIER) -> usize {
    debug_assert_eq!(b.Type, D3D12_RESOURCE_BARRIER_TYPE_TRANSITION);
    // SAFETY: 仅用于本模块构造的 `TRANSITION` 屏障。
    unsafe {
        b.Anonymous
            .Transition
            .pResource
            .as_ref()
            .map_or(0, |r| r.as_raw() as usize)
    }
}

#[inline]
fn barrier_state_before(b: &D3D12_RESOURCE_BARRIER) -> u32 {
    debug_assert_eq!(b.Type, D3D12_RESOURCE_BARRIER_TYPE_TRANSITION);
    // SAFETY: 仅用于本模块构造的 `TRANSITION` 屏障。
    unsafe { b.Anonymous.Transition.StateBefore.0 as u32 }
}

#[inline]
fn barrier_set_after(b: &mut D3D12_RESOURCE_BARRIER, after: u32) {
    debug_assert_eq!(b.Type, D3D12_RESOURCE_BARRIER_TYPE_TRANSITION);
    // SAFETY: 仅用于本模块构造的 `TRANSITION` 屏障；`D3D12_RESOURCE_STATES` 为 `Copy`，无析构副作用。
    unsafe {
        (*b.Anonymous.Transition).StateAfter = D3D12_RESOURCE_STATES(after as i32);
    }
}

/// 按资源实时 `GetDesc().Flags` 重新清洗并合并一组过渡屏障，剔除非法/无效项供恢复录制使用。
pub(super) fn sanitize_transition_barriers(
    barriers: &[D3D12_RESOURCE_BARRIER],
) -> Vec<D3D12_RESOURCE_BARRIER> {
    let mut out: Vec<D3D12_RESOURCE_BARRIER> = Vec::with_capacity(barriers.len());
    let mut idx: ByCopy<usize> = ByCopy::default();
    for b in barriers {
        if b.Type != D3D12_RESOURCE_BARRIER_TYPE_TRANSITION {
            continue;
        }
        // SAFETY: `b` 为 `TRANSITION` 屏障，其借用资源由调用方 `states`/`syncs`/`uploads` 保活。
        let (res, raw_before, raw_after) = unsafe {
            let t = &b.Anonymous.Transition;
            let Some(res) = t.pResource.as_ref() else {
                continue;
            };
            (res, t.StateBefore.0 as u32, t.StateAfter.0 as u32)
        };
        // SAFETY: 存活的 D3D12 资源。
        let flags = unsafe { res.GetDesc() }.Flags.0 as u32;
        let before = legal_for(flags, raw_before);
        let after = legal_for(flags, raw_after);
        push_coalesced(
            &mut out,
            &mut idx,
            res.as_raw() as usize,
            before,
            after,
            |b_st, a_st| {
                transition(
                    res,
                    D3D12_RESOURCE_STATES(b_st as i32),
                    D3D12_RESOURCE_STATES(a_st as i32),
                )
            },
            barrier_resource_key,
            barrier_state_before,
            barrier_set_after,
        );
    }
    out
}

fn format_barriers_snapshot(barriers: &[D3D12_RESOURCE_BARRIER]) -> String {
    use std::fmt::Write;
    let mut out = String::new();
    for (i, b) in barriers.iter().take(SNAPSHOT_MAX_BARRIERS).enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        if b.Type != D3D12_RESOURCE_BARRIER_TYPE_TRANSITION {
            let _ = write!(out, "type={}", b.Type.0);
            continue;
        }
        // SAFETY: `b` 为 `TRANSITION` 屏障，资源存活。
        unsafe {
            let t = &b.Anonymous.Transition;
            let before = t.StateBefore.0 as u32;
            let after = t.StateAfter.0 as u32;
            match t.pResource.as_ref() {
                Some(res) => {
                    let d = res.GetDesc();
                    let _ = write!(
                        out,
                        "[{before:#x}->{after:#x} fmt={} flags={:#x} dim={} {}x{}x{} mips={}]",
                        d.Format.0,
                        d.Flags.0 as u32,
                        d.Dimension.0,
                        d.Width,
                        d.Height,
                        d.DepthOrArraySize,
                        d.MipLevels
                    );
                }
                None => {
                    let _ = write!(out, "[{before:#x}->{after:#x} null]");
                }
            }
        }
    }
    if barriers.len() > SNAPSHOT_MAX_BARRIERS {
        let _ = write!(out, " ...(+{})", barriers.len() - SNAPSHOT_MAX_BARRIERS);
    }
    out
}

struct IdleAlloc(ID3D12CommandAllocator);
struct IdleList(ID3D12GraphicsCommandList);

// SAFETY: D3D12 命令分配器与已关闭命令列表为自由线程安全，池内闲置期间无任何执行引用。
unsafe impl Send for IdleAlloc {}
unsafe impl Send for IdleList {}

static PRELUDE_POOL: Mutex<PoolCore<IdleAlloc, IdleList>> =
    Mutex::new(PoolCore::new(ALLOCS_MOST.0, LISTS_MOST.0));

/// 单次提交共享的 prelude 批：随 `Sent` / `Flight` 存活直至 GPU fence 完成后统一回池。
#[derive(Default)]
pub(super) struct PreludeBatch {
    core: BatchCore<IdleAlloc, IdleList>,
}

// SAFETY: 批内分配器与已关闭列表均为自由线程安全 COM 对象，仅在 GPU 完成后由 `give_batch` 回收。
unsafe impl Send for PreludeBatch {}

impl PreludeBatch {
    /// 按本提交列表数量构造批状态，裁剪每次预取上限，避免小提交多取空退。
    pub(super) fn with_hint(runs_len: usize) -> Self {
        Self {
            core: BatchCore::with_hint(runs_len),
        }
    }

    /// 结束本次提交的 prelude 录制：先将未用完的预取列表立刻归还空闲池，再决定是否需随飞行提交保活。
    pub(super) fn into_option(mut self) -> Option<Self> {
        if !self.core.spare_lists.is_empty() {
            let mut overflow_lists = Vec::new();
            {
                let mut pool = PRELUDE_POOL.lock().unwrap_or_else(|e| e.into_inner());
                pool.give_lists(self.core.spare_lists.drain(..), &mut overflow_lists);
            }
            drop(overflow_lists);
        }
        (!self.core.is_empty()).then_some(self)
    }

    /// 在本提交共享分配器上顺序录制一个非空 prelude 列表并立即关闭：
    /// - 遭遇 `E_OUTOFMEMORY`：轮换分配器并执行 OOM 回收后重试一次；
    /// - 遭遇 `list.Close` / `list.Reset` 返回 `E_INVALIDARG (0x80070057)`：输出限频诊断快照，
    ///   立即隔离毒化分配器并换用新分配器执行降级恢复录制，避免单次异常秒杀游戏。
    pub(super) fn record_with_recovery(
        &mut self,
        host: &Host,
        uploads_len: usize,
        scratch: &PreludeScratch,
        record_main: impl Fn(&ID3D12GraphicsCommandList),
        record_sanitized: impl Fn(&ID3D12GraphicsCommandList, &[D3D12_RESOURCE_BARRIER], &[D3D12_RESOURCE_BARRIER]),
        record_barriers_only: impl Fn(&ID3D12GraphicsCommandList, &[D3D12_RESOURCE_BARRIER]),
    ) -> RecordOutcome {
        let first_err = match self.try_record_once(host, &record_main) {
            Ok(cmd) => return RecordOutcome::Recorded(cmd),
            Err(e) if e.error.code() == E_OUTOFMEMORY => {
                crate::residency::allocation_error(&e.error);
                let dropped_alloc = self.core.rotate_allocator_on_oom();
                drop(dropped_alloc);
                host.reclaim_for_oom();
                match self.try_record_once(host, &record_main) {
                    Ok(cmd) => return RecordOutcome::Recorded(cmd),
                    Err(e2) => e2,
                }
            }
            Err(e) => e,
        };

        if first_err.error.code() != E_INVALIDARG
            || !matches!(
                first_err.step,
                PreludeStep::ListClose | PreludeStep::ListReset
            )
        {
            return RecordOutcome::Fatal(first_err);
        }

        scratch.log_invalid_arg_snapshot(first_err.step, &first_err.error, uploads_len);
        // 严禁在挂着未成功 Close 列表的旧分配器上继续 Reset 下一列表：立即隔离。
        let dropped_poisoned = self.core.isolate_failed_allocator();
        drop(dropped_poisoned);
        // SAFETY: 常规设备状态查询。
        if unsafe { host.device.GetDeviceRemovedReason() }.is_err() {
            return RecordOutcome::Fatal(first_err);
        }

        let safe_to_copy = sanitize_transition_barriers(&scratch.to_copy);
        let safe_barriers = sanitize_transition_barriers(&scratch.barriers);

        // 恢复 1：在新分配器上跳过 aliasing / gpu_stamp，按实时清洗后的屏障重录拷贝与过渡。
        match self.try_record_once(host, &|list| {
            record_sanitized(list, &safe_to_copy, &safe_barriers);
        }) {
            Ok(cmd) => {
                tracing::warn!(
                    step = first_err.step.as_str(),
                    to_copy = safe_to_copy.len(),
                    barriers = safe_barriers.len(),
                    "host state prelude recovered on fresh allocator after E_INVALIDARG"
                );
                return RecordOutcome::Recorded(cmd);
            }
            Err(rec_err) => {
                let dropped = self.core.isolate_failed_allocator();
                drop(dropped);
                // SAFETY: 常规设备状态查询。
                if unsafe { host.device.GetDeviceRemovedReason() }.is_err()
                    || rec_err.error.code() != E_INVALIDARG
                {
                    return RecordOutcome::Fatal(rec_err);
                }
            }
        }

        // 恢复 2：若拷贝命令自身被拒绝，再在新分配器上仅保留已清洗的状态过渡屏障以维系状态机。
        if !safe_barriers.is_empty() {
            match self.try_record_once(host, &|list| {
                record_barriers_only(list, &safe_barriers);
            }) {
                Ok(cmd) => {
                    tracing::warn!(
                        barriers = safe_barriers.len(),
                        "host state prelude recovered via barrier-only fallback after E_INVALIDARG"
                    );
                    return RecordOutcome::Recorded(cmd);
                }
                Err(rec_err2) => {
                    let dropped = self.core.isolate_failed_allocator();
                    drop(dropped);
                    // SAFETY: 常规设备状态查询。
                    if unsafe { host.device.GetDeviceRemovedReason() }.is_err()
                        || rec_err2.error.code() != E_INVALIDARG
                    {
                        return RecordOutcome::Fatal(rec_err2);
                    }
                }
            }
        }

        tracing::error!(
            step = first_err.step.as_str(),
            "host state prelude skipped after E_INVALIDARG recovery failed (device healthy)"
        );
        RecordOutcome::SkippedAfterInvalidArg
    }

    fn try_record_once(
        &mut self,
        host: &Host,
        record: &impl Fn(&ID3D12GraphicsCommandList),
    ) -> Result<ID3D12CommandList, PreludeError> {
        let want = self.core.batch_want.clamp(1, PRELUDE_LIST_BATCH);
        if self.core.allocator.is_none() {
            let idle = {
                let mut pool = PRELUDE_POOL.lock().unwrap_or_else(|e| e.into_inner());
                let want_lists = if self.core.spare_lists.is_empty() {
                    want
                } else {
                    0
                };
                pool.pop_alloc_and_lists(want_lists, &mut self.core.spare_lists)
            };
            let alloc = match idle {
                Some(IdleAlloc(a)) => {
                    let _p2_pr = crate::phase2_prof::span(crate::phase2_prof::t::PREL_RESET);
                    // SAFETY: 池中分配器仅在 GPU 完成其所有命令列表后才回池。
                    unsafe { a.Reset() }.map_err(|error| PreludeError {
                        step: PreludeStep::AllocReset,
                        error,
                    })?;
                    a
                }
                None => {
                    let _p2_pm = crate::phase2_prof::span(crate::phase2_prof::t::PREL_MAKE);
                    host.maybe_emergency_reclaim("pre-prelude-alloc pressure");
                    // SAFETY: 新建命令分配器默认处于已重置态，可直接用于录制。
                    unsafe { host.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }
                        .map_err(|error| PreludeError {
                            step: PreludeStep::CreateCommandAllocator,
                            error,
                        })?
                }
            };
            self.core.allocator = Some(IdleAlloc(alloc));
        }

        let allocator = &self.core.allocator.as_ref().expect("allocator initialized").0;
        let idle_list = self.core.spare_lists.pop().or_else(|| {
            let mut pool = PRELUDE_POOL.lock().unwrap_or_else(|e| e.into_inner());
            pool.pop_lists(want, &mut self.core.spare_lists);
            self.core.spare_lists.pop()
        });
        let list = match idle_list {
            Some(IdleList(l)) => {
                let _p2_pr = crate::phase2_prof::span(crate::phase2_prof::t::PREL_RESET);
                // SAFETY: 池中列表均为已关闭态，且同一时刻仅此列表在 `allocator` 上打开。
                unsafe { l.Reset(allocator, None) }.map_err(|error| PreludeError {
                    step: PreludeStep::ListReset,
                    error,
                })?;
                l
            }
            None => {
                let _p2_pm = crate::phase2_prof::span(crate::phase2_prof::t::PREL_MAKE);
                host.maybe_emergency_reclaim("pre-prelude-list pressure");
                LISTS[1].fetch_add(1, Ordering::Relaxed);
                // SAFETY: `CreateCommandList` 返回处于开放录制态并绑定至 `allocator` 的列表。
                unsafe {
                    host.device.CreateCommandList(
                        0,
                        D3D12_COMMAND_LIST_TYPE_DIRECT,
                        allocator,
                        None,
                    )
                }
                .map_err(|error| PreludeError {
                    step: PreludeStep::CreateCommandList,
                    error,
                })?
            }
        };

        record(&list);
        {
            let _p2_pc = crate::phase2_prof::span(crate::phase2_prof::t::PREL_CLOSE);
            // SAFETY: 列表处于开放录制态且所录制资源均存活。
            unsafe { list.Close() }.map_err(|error| PreludeError {
                step: PreludeStep::ListClose,
                error,
            })?;
        }
        let cmd: ID3D12CommandList = list.cast().map_err(|error| PreludeError {
            step: PreludeStep::ListCast,
            error,
        })?;
        self.core.lists.push(IdleList(list));
        Ok(cmd)
    }
}

/// GPU 完成对应提交后归还整批 prelude 分配器与已关闭列表（超上限与毒化分配器在锁外释放）。
pub(super) fn give_batch(batch: PreludeBatch) {
    let mut overflow_allocs = Vec::new();
    let mut overflow_lists = Vec::new();
    {
        let mut pool = PRELUDE_POOL.lock().unwrap_or_else(|e| e.into_inner());
        pool.give_batch(batch.core, &mut overflow_allocs, &mut overflow_lists);
    }
    drop(overflow_lists);
    drop(overflow_allocs);
}

/// 单锁批量归还多个已落地提交的 prelude 批，减少 `relay_land` 批量收口时的锁争用。
pub(super) fn give_batches(batches: Vec<PreludeBatch>) {
    if batches.is_empty() {
        return;
    }
    let mut overflow_allocs = Vec::new();
    let mut overflow_lists = Vec::new();
    {
        let mut pool = PRELUDE_POOL.lock().unwrap_or_else(|e| e.into_inner());
        for batch in batches {
            pool.give_batch(batch.core, &mut overflow_allocs, &mut overflow_lists);
        }
    }
    drop(overflow_lists);
    drop(overflow_allocs);
}

/// 将 prelude 分配器/列表池裁剪至指定上限（`0` 表示完全排空以响应 OOM / 紧急回收）。
pub(super) fn trim_to(keep_allocs: usize, keep_lists: usize) {
    let mut gone_allocs = Vec::new();
    let mut gone_lists = Vec::new();
    {
        let mut pool = PRELUDE_POOL.lock().unwrap_or_else(|e| e.into_inner());
        pool.trim_to(keep_allocs, keep_lists, &mut gone_allocs, &mut gone_lists);
    }
    drop(gone_lists);
    drop(gone_allocs);
}

/// 承压状态下按低水位裁剪 prelude 池，释放 NON_LOCAL 命令内存。
pub(super) fn trim_pressure() {
    trim_to(ALLOCS_MOST.1, LISTS_MOST.1);
}

/// 跨列表复用的 `HostList::prelude` 暂存容器，消除每次调用的临时 `Vec` / `HashMap` 分配。
#[derive(Default)]
pub(super) struct PreludeScratch {
    pub(super) syncs: Vec<(
        Arc<crate::resource::HostTexture>,
        Arc<crate::resource::Twin>,
        bool,
    )>,
    pub(super) aliasing: Vec<D3D12_RESOURCE_BARRIER>,
    pub(super) to_copy: Vec<D3D12_RESOURCE_BARRIER>,
    to_copy_index: ByCopy<usize>,
    pub(super) barriers: Vec<D3D12_RESOURCE_BARRIER>,
    barriers_index: ByCopy<usize>,
    pub(super) copying: ByCopy<u32>,
}

// SAFETY: `ScratchGuard` 在归还至静态池前必然调用 `clear_and_shrink()`，保证池中不残留任何借用资源指针。
unsafe impl Send for PreludeScratch {}

impl PreludeScratch {
    /// 为 `syncs` 中每组深度/颜色孪生拷贝生成 `to_copy` 与恢复过渡屏障（拆借字段避免借用冲突）。
    pub(super) fn plan_syncs(&mut self, states_has: impl Fn(usize) -> bool) {
        const COPY_DEST: u32 = 0x400;
        const COPY_SOURCE: u32 = 0x800;
        let Self {
            syncs,
            to_copy,
            to_copy_index,
            barriers,
            barriers_index,
            copying,
            ..
        } = self;
        for (depth, twin, colour) in syncs.iter() {
            let (from, to) = if *colour {
                (depth, &twin.colour)
            } else {
                (&twin.colour, depth)
            };
            for (texture, state) in [(from, COPY_SOURCE), (to, COPY_DEST)] {
                let key = Arc::as_ptr(texture) as usize;
                let real = legal_for(texture.flags(), texture.state.load(Ordering::Relaxed));
                copying.insert(key, state);
                if real != state {
                    push_coalesced(
                        to_copy,
                        to_copy_index,
                        texture.texture.as_raw() as usize,
                        real,
                        state,
                        |b, a| {
                            transition(
                                &texture.texture,
                                D3D12_RESOURCE_STATES(b as i32),
                                D3D12_RESOURCE_STATES(a as i32),
                            )
                        },
                        barrier_resource_key,
                        barrier_state_before,
                        barrier_set_after,
                    );
                    if !states_has(key) {
                        push_coalesced(
                            barriers,
                            barriers_index,
                            texture.texture.as_raw() as usize,
                            state,
                            real,
                            |b, a| {
                                transition(
                                    &texture.texture,
                                    D3D12_RESOURCE_STATES(b as i32),
                                    D3D12_RESOURCE_STATES(a as i32),
                                )
                            },
                            barrier_resource_key,
                            barrier_state_before,
                            barrier_set_after,
                        );
                    }
                }
            }
        }
    }

    /// 推入 `to_copy` 过渡屏障：自动过滤 `before == after` 并按 `pResource` 合并首尾状态。
    #[inline]
    pub(super) fn push_to_copy(&mut self, resource: &ID3D12Resource, before: u32, after: u32) {
        push_coalesced(
            &mut self.to_copy,
            &mut self.to_copy_index,
            resource.as_raw() as usize,
            before,
            after,
            |b, a| {
                transition(
                    resource,
                    D3D12_RESOURCE_STATES(b as i32),
                    D3D12_RESOURCE_STATES(a as i32),
                )
            },
            barrier_resource_key,
            barrier_state_before,
            barrier_set_after,
        );
    }

    /// 推入 `barriers` 过渡屏障：自动过滤 `before == after` 并按 `pResource` 合并首尾状态。
    #[inline]
    pub(super) fn push_barrier(&mut self, resource: &ID3D12Resource, before: u32, after: u32) {
        push_coalesced(
            &mut self.barriers,
            &mut self.barriers_index,
            resource.as_raw() as usize,
            before,
            after,
            |b, a| {
                transition(
                    resource,
                    D3D12_RESOURCE_STATES(b as i32),
                    D3D12_RESOURCE_STATES(a as i32),
                )
            },
            barrier_resource_key,
            barrier_state_before,
            barrier_set_after,
        );
    }

    /// 零哈希快径：调用方已确保资源指针去重（如 `!has_twins && uploads.is_empty()` 线性遍历 `self.states`），
    /// 跳过 `barriers_index` 哈希重建直接写入过渡屏障。
    #[inline]
    pub(super) fn push_barrier_unchecked(&mut self, resource: &ID3D12Resource, before: u32, after: u32) {
        if before == after {
            return;
        }
        self.barriers.push(transition(
            resource,
            D3D12_RESOURCE_STATES(before as i32),
            D3D12_RESOURCE_STATES(after as i32),
        ));
    }

    /// 输出限频的 `E_INVALIDARG` 现场快照，包含精确子步骤、各集合数量与过渡屏障明细。
    pub(super) fn log_invalid_arg_snapshot(
        &self,
        step: PreludeStep,
        error: &windows::core::Error,
        uploads_len: usize,
    ) {
        static COUNT: AtomicU64 = AtomicU64::new(0);
        static LAST_MS: AtomicU64 = AtomicU64::new(0);
        let total = COUNT.fetch_add(1, Ordering::Relaxed) + 1;
        let now = now_ms();
        let last = LAST_MS.load(Ordering::Relaxed);
        let should_log = total <= 5
            || (now.saturating_sub(last) >= SNAPSHOT_INTERVAL_MS
                && LAST_MS
                    .compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed)
                    .is_ok());
        if !should_log {
            return;
        }
        if total <= 5 {
            LAST_MS.store(now, Ordering::Relaxed);
        }
        let to_copy_desc = format_barriers_snapshot(&self.to_copy);
        let barriers_desc = format_barriers_snapshot(&self.barriers);
        tracing::error!(
            step = step.as_str(),
            error = %error,
            occurrences = total,
            aliasing = self.aliasing.len(),
            to_copy = self.to_copy.len(),
            syncs = self.syncs.len(),
            uploads = uploads_len,
            barriers = self.barriers.len(),
            to_copy_detail = %to_copy_desc,
            barriers_detail = %barriers_desc,
            "prelude E_INVALIDARG snapshot; isolating allocator and attempting sanitized recovery"
        );
    }

    /// 清空所有暂存集合并立即释放 `Arc` 引用，保留复用容量。
    pub(super) fn clear(&mut self) {
        self.syncs.clear();
        self.aliasing.clear();
        self.to_copy.clear();
        if !self.to_copy_index.is_empty() {
            self.to_copy_index.clear();
        }
        self.barriers.clear();
        if !self.barriers_index.is_empty() {
            self.barriers_index.clear();
        }
        if !self.copying.is_empty() {
            self.copying.clear();
        }
    }

    /// 清空并裁剪偶发大提交留下的过大堆容量。
    fn clear_and_shrink(&mut self) {
        self.clear();
        if self.syncs.capacity() > MAX_SCRATCH_CAP {
            self.syncs = Vec::new();
        }
        if self.aliasing.capacity() > MAX_SCRATCH_CAP {
            self.aliasing = Vec::new();
        }
        if self.to_copy.capacity() > MAX_SCRATCH_CAP {
            self.to_copy = Vec::new();
        }
        if self.to_copy_index.capacity() > MAX_SCRATCH_CAP {
            self.to_copy_index = ByCopy::default();
        }
        if self.barriers.capacity() > MAX_SCRATCH_CAP {
            self.barriers = Vec::new();
        }
        if self.barriers_index.capacity() > MAX_SCRATCH_CAP {
            self.barriers_index = ByCopy::default();
        }
        if self.copying.capacity() > MAX_SCRATCH_CAP {
            self.copying = ByCopy::default();
        }
    }
}

static SCRATCH_CACHE: Mutex<Option<PreludeScratch>> = Mutex::new(None);

/// RAII 暂存区借用守卫：离开 `submit_with` 时自动清空并归还，杜绝 `Arc` 滞留。
pub(super) struct ScratchGuard(Option<PreludeScratch>);

impl Deref for ScratchGuard {
    type Target = PreludeScratch;

    fn deref(&self) -> &Self::Target {
        self.0.as_ref().expect("scratch guard active")
    }
}

impl DerefMut for ScratchGuard {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.0.as_mut().expect("scratch guard active")
    }
}

impl Drop for ScratchGuard {
    fn drop(&mut self) {
        if let Some(mut scratch) = self.0.take() {
            scratch.clear_and_shrink();
            let mut slot = SCRATCH_CACHE.lock().unwrap_or_else(|e| e.into_inner());
            if slot.is_none() {
                *slot = Some(scratch);
            }
        }
    }
}

pub(super) fn take_scratch() -> ScratchGuard {
    let cached = SCRATCH_CACHE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take()
        .unwrap_or_default();
    ScratchGuard(Some(cached))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::{legal_for, texture_state};

    #[test]
    fn single_allocator_is_shared_across_multiple_lists_and_returned_within_caps() {
        let mut pool: PoolCore<u32, u32> = PoolCore::new(2, 3);
        let mut batch: BatchCore<u32, u32> = BatchCore::default();
        assert!(batch.is_empty());

        // 模拟单次提交录制 5 个非空 prelude 仅共享 1 个分配器。
        batch.allocator = Some(100);
        for id in 1..=5 {
            batch.lists.push(id);
        }
        assert!(!batch.is_empty());

        let mut ov_a = Vec::new();
        let mut ov_l = Vec::new();
        pool.give_batch(batch, &mut ov_a, &mut ov_l);
        assert_eq!(pool.allocs, vec![100]);
        assert_eq!(pool.lists, vec![1, 2, 3]);
        assert!(ov_a.is_empty());
        assert_eq!(ov_l, vec![4, 5]);
    }

    #[test]
    fn oom_rotation_preserves_allocator_when_prior_lists_exist_and_drops_when_empty() {
        // 尚无已录列表时遭遇 OOM：直接释放坏分配器，不留入 extra_allocators。
        let mut empty_batch: BatchCore<u32, u32> = BatchCore::default();
        empty_batch.allocator = Some(10);
        let dropped = empty_batch.rotate_allocator_on_oom();
        assert_eq!(dropped, Some(10));
        assert!(empty_batch.allocator.is_none());
        assert!(empty_batch.extra_allocators.is_empty());

        // 已有已录列表时遭遇 OOM：旧分配器移入 extra_allocators，待 GPU 完成一并归还。
        let mut active_batch: BatchCore<u32, u32> = BatchCore::default();
        active_batch.allocator = Some(20);
        active_batch.lists.push(1);
        active_batch.lists.push(2);
        let dropped = active_batch.rotate_allocator_on_oom();
        assert_eq!(dropped, None);
        assert!(active_batch.allocator.is_none());
        assert_eq!(active_batch.extra_allocators, vec![20]);

        // 换用新分配器继续录制第 3 个列表，完成后 2 个分配器与 3 个列表一并回池。
        active_batch.allocator = Some(21);
        active_batch.lists.push(3);
        let mut pool: PoolCore<u32, u32> = PoolCore::new(4, 4);
        let (mut ov_a, mut ov_l) = (Vec::new(), Vec::new());
        pool.give_batch(active_batch, &mut ov_a, &mut ov_l);
        assert_eq!(pool.allocs, vec![21, 20]);
        assert_eq!(pool.lists, vec![1, 2, 3]);
        assert!(ov_a.is_empty() && ov_l.is_empty());
    }

    #[test]
    fn invalid_arg_isolation_retires_poisoned_allocator_without_returning_to_pool() {
        // 批为空时毒化分配器立即丢弃。
        let mut empty: BatchCore<u32, u32> = BatchCore::default();
        empty.allocator = Some(77);
        assert_eq!(empty.isolate_failed_allocator(), Some(77));
        assert!(empty.is_empty());

        // 批内已有已录列表时，毒化分配器移入 retired_allocators 保活至 GPU 完成，回池时走 overflow 销毁绝不复用。
        let mut active: BatchCore<u32, u32> = BatchCore::default();
        active.allocator = Some(88);
        active.lists.push(1);
        assert_eq!(active.isolate_failed_allocator(), None);
        assert!(active.allocator.is_none());
        assert_eq!(active.retired_allocators, vec![88]);
        assert!(!active.is_empty());

        // 恢复分配器录制第 2 个列表。
        active.allocator = Some(99);
        active.lists.push(2);
        let mut pool: PoolCore<u32, u32> = PoolCore::new(4, 4);
        let (mut ov_a, mut ov_l) = (Vec::new(), Vec::new());
        pool.give_batch(active, &mut ov_a, &mut ov_l);
        assert_eq!(pool.allocs, vec![99]);
        assert_eq!(ov_a, vec![88]);
        assert_eq!(pool.lists, vec![1, 2]);
        assert!(ov_l.is_empty());
    }

    #[test]
    fn texture_state_and_legal_for_preserve_compound_reads_and_resolve_compound_writes() {
        // 白名单剥离保留位、缓冲位、VIDEO_*、RAYTRACING_AS 及高 7 位压缩标志。
        let dirty = 0xfe00_0000 | 0x0080_0000 | 0x0040_0000 | 0x0001_0000 | 0x8000 | 0x4000 | 0x303 | 0x80;
        assert_eq!(texture_state(dirty), 0x80);
        assert_eq!(texture_state(0), 0);

        // 纯读态合法多位置位原样保留（含 DEPTH_READ | NON_PIXEL_SR | PIXEL_SR | COPY_SOURCE）。
        let depth_flags = 0x2;
        assert_eq!(legal_for(depth_flags, 0x20 | 0x40 | 0x80), 0x20 | 0x40 | 0x80);
        assert_eq!(
            legal_for(depth_flags, 0x20 | 0x40 | 0x80 | 0x800),
            0x20 | 0x40 | 0x80 | 0x800
        );

        // 非法复合写态（写+读 或 写+写）强制消解为单一最高优先级写态。
        assert_eq!(legal_for(depth_flags, 0x10 | 0x20), 0x10);
        assert_eq!(legal_for(depth_flags, 0x10 | 0x40 | 0x80), 0x10);
        assert_eq!(legal_for(0x1, 0x4 | 0x80), 0x4);
        assert_eq!(legal_for(0x4, 0x8 | 0x400), 0x8);
        assert_eq!(legal_for(0x0, 0x400 | 0x800), 0x400);
        assert_eq!(legal_for(0x0, 0x1000 | 0x2000), 0x1000);

        // 资源不支持的写位先被 FORBIDDEN 剥离，剩下的合法读态保持不变。
        assert_eq!(legal_for(depth_flags, 0x8 | 0x80), 0x80);
    }

    #[test]
    fn push_coalesced_merges_duplicate_resources_and_drops_noops() {
        #[derive(Debug, PartialEq, Eq)]
        struct Tr {
            key: usize,
            before: u32,
            after: u32,
        }
        let mut items: Vec<Tr> = Vec::new();
        let mut idx: ByCopy<usize> = ByCopy::default();
        let push = |items: &mut Vec<Tr>, idx: &mut ByCopy<usize>, key: usize, b: u32, a: u32| {
            push_coalesced(
                items,
                idx,
                key,
                b,
                a,
                |before, after| Tr { key, before, after },
                |t| t.key,
                |t| t.before,
                |t, after| t.after = after,
            );
        };

        // 同态 noop 直接忽略。
        push(&mut items, &mut idx, 1, 0x80, 0x80);
        assert!(items.is_empty());

        // 同资源串联过渡合并首尾：0x80 -> 0x800 再 0x800 -> 0x400 合并为 0x80 -> 0x400。
        push(&mut items, &mut idx, 1, 0x80, 0x800);
        push(&mut items, &mut idx, 2, 0x10, 0x400);
        push(&mut items, &mut idx, 1, 0x800, 0x400);
        assert_eq!(
            items,
            vec![
                Tr { key: 1, before: 0x80, after: 0x400 },
                Tr { key: 2, before: 0x10, after: 0x400 },
            ]
        );

        // 首尾相消：key 1 再从 0x400 回到 0x80，整条移除且 key 2 索引同步更新。
        push(&mut items, &mut idx, 1, 0x400, 0x80);
        assert_eq!(items, vec![Tr { key: 2, before: 0x10, after: 0x400 }]);
        assert_eq!(idx.get(&1), None);
        assert_eq!(idx.get(&2), Some(&0));

        // 随后对 key 2 继续合并仍命中新索引 0。
        push(&mut items, &mut idx, 2, 0x400, 0xC0);
        assert_eq!(items, vec![Tr { key: 2, before: 0x10, after: 0xC0 }]);

        // 再让 key 2 也首尾相消，表与索引均归空。
        push(&mut items, &mut idx, 2, 0xC0, 0x10);
        assert!(items.is_empty());
        assert!(idx.is_empty());
    }

    #[test]
    fn trim_to_pressure_and_zero_drains_both_allocator_and_list_pools() {
        let mut pool: PoolCore<u32, u32> = PoolCore::new(128, 512);
        for i in 0..40 {
            pool.allocs.push(i);
        }
        for i in 0..200 {
            pool.lists.push(i);
        }

        let (mut ga, mut gl) = (Vec::new(), Vec::new());
        pool.trim_to(ALLOCS_MOST.1, LISTS_MOST.1, &mut ga, &mut gl);
        assert_eq!(pool.allocs.len(), ALLOCS_MOST.1);
        assert_eq!(pool.lists.len(), LISTS_MOST.1);
        assert_eq!(ga.len(), 8);
        assert_eq!(gl.len(), 72);

        ga.clear();
        gl.clear();
        pool.trim_to(0, 0, &mut ga, &mut gl);
        assert!(pool.allocs.is_empty());
        assert!(pool.lists.is_empty());
        assert_eq!(ga.len(), ALLOCS_MOST.1);
        assert_eq!(gl.len(), LISTS_MOST.1);
    }

    #[test]
    fn scratch_clear_and_shrink_resets_oversized_buffers() {
        let mut scratch = PreludeScratch::default();
        scratch.copying.reserve(MAX_SCRATCH_CAP * 2);
        scratch.copying.insert(1, 0x80);
        scratch.clear();
        assert!(scratch.copying.is_empty());
        assert!(scratch.copying.capacity() > MAX_SCRATCH_CAP);

        scratch.clear_and_shrink();
        assert_eq!(scratch.copying.capacity(), 0);
    }

    #[test]
    fn pool_batch_pop_and_spare_return_preserve_caps_without_leaks() {
        let mut pool: PoolCore<u32, u32> = PoolCore::new(4, 10);
        pool.allocs.extend([100, 101]);
        pool.lists.extend(1..=10);

        let mut batch: BatchCore<u32, u32> = BatchCore::with_hint(12);
        assert_eq!(batch.batch_want, PRELUDE_LIST_BATCH);

        // 单锁同时取出 1 个分配器与 8 个列表。
        let alloc = pool.pop_alloc_and_lists(batch.batch_want, &mut batch.spare_lists);
        assert_eq!(alloc, Some(101));
        assert_eq!(batch.spare_lists.len(), 8);
        assert_eq!(pool.lists.len(), 2);

        // 仅消费其中 3 个列表，剩余 5 个未用列表直接还池。
        batch.allocator = alloc;
        for _ in 0..3 {
            batch.lists.push(batch.spare_lists.pop().unwrap());
        }
        let mut ov_l = Vec::new();
        pool.give_lists(batch.spare_lists.drain(..), &mut ov_l);
        assert!(ov_l.is_empty());
        assert_eq!(pool.lists.len(), 7);
        assert!(batch.spare_lists.is_empty());

        // 批内已录列表完成后再归还整批，池数量完整恢复且无泄露。
        let mut ov_a = Vec::new();
        pool.give_batch(batch, &mut ov_a, &mut ov_l);
        assert!(ov_a.is_empty() && ov_l.is_empty());
        assert_eq!(pool.allocs.len(), 2);
        assert_eq!(pool.lists.len(), 10);
    }
}
