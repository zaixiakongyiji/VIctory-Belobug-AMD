//! 按提交共享的 prelude 命令分配器/列表池与可复用暂存区。
//!
//! 同一 `submit_with` 中多个非空 prelude 顺序录制、彼此不重叠打开，满足 D3D12
//! “同一 `ID3D12CommandAllocator` 任意时刻至多一个开放 `ID3D12GraphicsCommandList`”
//! 约束；由此将每帧 `allocator.Reset()` 从按列表（~75 次/帧）收敛至按提交（~21 次/帧），
//! 同时保留 16 GB RAM / `emergency_reclaim` 下的全量排空不变量。

use std::ops::{Deref, DerefMut};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

use windows::Win32::Foundation::E_OUTOFMEMORY;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_RESOURCE_BARRIER, ID3D12CommandAllocator,
    ID3D12CommandList, ID3D12GraphicsCommandList,
};
use windows::core::Interface;

use super::{ByCopy, Host, LISTS};

/// `(正常空闲上限, 内存承压上限)`：按提交共享分配器后 128 个已覆盖 ~6 帧飞行提交。
const ALLOCS_MOST: (usize, usize) = (128, 32);
/// `(正常空闲上限, 内存承压上限)`：与原 `PRELUDES_MOST` 对齐，覆盖多帧非空 prelude 列表。
const LISTS_MOST: (usize, usize) = (512, 128);
/// 暂存容器回池时的最大保留容量，避免偶发大提交长期占用堆内存。
const MAX_SCRATCH_CAP: usize = 512;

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

    fn pop_list(&mut self) -> Option<L> {
        self.lists.pop()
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
        for l in batch.lists {
            if self.lists.len() < self.lists_cap {
                self.lists.push(l);
            } else {
                overflow_lists.push(l);
            }
        }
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
    /// 本提交中途发生 OOM 并换用新分配器时，此前已录列表所依赖的旧分配器保留至此。
    extra_allocators: Vec<A>,
    lists: Vec<L>,
}

impl<A, L> Default for BatchCore<A, L> {
    fn default() -> Self {
        Self {
            allocator: None,
            extra_allocators: Vec::new(),
            lists: Vec::new(),
        }
    }
}

impl<A, L> BatchCore<A, L> {
    fn is_empty(&self) -> bool {
        self.allocator.is_none() && self.extra_allocators.is_empty() && self.lists.is_empty()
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
    /// 若本提交未录制任何 prelude 则返回 `None`，避免空提交触碰回池锁。
    pub(super) fn into_option(self) -> Option<Self> {
        (!self.core.is_empty()).then_some(self)
    }

    /// 在本提交共享分配器上顺序录制一个非空 prelude 列表并立即关闭。
    ///
    /// 若中途遭遇 `E_OUTOFMEMORY`，保留此前已录列表所依赖的旧分配器并执行一次 OOM 回收后重试。
    pub(super) fn record_one(
        &mut self,
        host: &Host,
        record: impl Fn(&ID3D12GraphicsCommandList),
    ) -> windows::core::Result<ID3D12CommandList> {
        match self.try_record_once(host, &record) {
            Ok(cmd) => Ok(cmd),
            Err(e) if e.code() == E_OUTOFMEMORY => {
                crate::residency::allocation_error(&e);
                let dropped_alloc = self.core.rotate_allocator_on_oom();
                drop(dropped_alloc);
                host.reclaim_for_oom();
                self.try_record_once(host, &record)
            }
            Err(e) => Err(e),
        }
    }

    fn try_record_once(
        &mut self,
        host: &Host,
        record: &impl Fn(&ID3D12GraphicsCommandList),
    ) -> windows::core::Result<ID3D12CommandList> {
        if self.core.allocator.is_none() {
            let idle = PRELUDE_POOL
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .pop_alloc();
            let alloc = match idle {
                Some(IdleAlloc(a)) => {
                    let _p2_pr = crate::phase2_prof::span(crate::phase2_prof::t::PREL_RESET);
                    // SAFETY: 池中分配器仅在 GPU 完成其所有命令列表后才回池。
                    unsafe { a.Reset()? };
                    a
                }
                None => {
                    let _p2_pm = crate::phase2_prof::span(crate::phase2_prof::t::PREL_MAKE);
                    host.maybe_emergency_reclaim("pre-prelude-alloc pressure");
                    // SAFETY: 新建命令分配器默认处于已重置态，可直接用于录制。
                    unsafe { host.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)? }
                }
            };
            self.core.allocator = Some(IdleAlloc(alloc));
        }

        let allocator = &self.core.allocator.as_ref().expect("allocator initialized").0;
        let idle_list = PRELUDE_POOL
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop_list();
        let list = match idle_list {
            Some(IdleList(l)) => {
                let _p2_pr = crate::phase2_prof::span(crate::phase2_prof::t::PREL_RESET);
                // SAFETY: 池中列表均为已关闭态，且同一时刻仅此列表在 `allocator` 上打开。
                unsafe { l.Reset(allocator, None)? };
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
                    )?
                }
            }
        };

        record(&list);
        {
            let _p2_pc = crate::phase2_prof::span(crate::phase2_prof::t::PREL_CLOSE);
            // SAFETY: 列表处于开放录制态且所录制资源均存活。
            unsafe { list.Close()? };
        }
        let cmd: ID3D12CommandList = list.cast()?;
        self.core.lists.push(IdleList(list));
        Ok(cmd)
    }
}

/// GPU 完成对应提交后归还整批 prelude 分配器与已关闭列表（超上限对象在锁外释放）。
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
    pub(super) barriers: Vec<D3D12_RESOURCE_BARRIER>,
    pub(super) copying: ByCopy<u32>,
}

// SAFETY: `ScratchGuard` 在归还至静态池前必然调用 `clear_and_shrink()`，保证池中不残留任何借用资源指针。
unsafe impl Send for PreludeScratch {}

impl PreludeScratch {
    /// 清空所有暂存集合并立即释放 `Arc` 引用，保留复用容量。
    pub(super) fn clear(&mut self) {
        self.syncs.clear();
        self.aliasing.clear();
        self.to_copy.clear();
        self.barriers.clear();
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
        if self.barriers.capacity() > MAX_SCRATCH_CAP {
            self.barriers = Vec::new();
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
}
