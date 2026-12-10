//! `HostList::budget` 持久化 256 KiB Slab 分配器（1024 槽 × 256 B）。
//!
//! 单个 `HostList` 的间接绘制预算仅读写前 20 B，旧实现每个列表独立申请 256 B
//! （WDDM 实际提交 64 KiB）`shared_buffer`，切回大世界列表数扩容时会触发密集
//! `CreateCommittedResource` 尖刺与数十 MiB 页碎片。
//!
//! 本模块改用按需扩块的持久化 `256 KiB` `WRITE_BACK` `shared_buffer` + 空闲位图：
//! - 每槽独占 256 B（跨 4 个 CPU/GPU 缓存行，零伪共享），偏移 `slot * 256` 满足 D3D12
//!   `CopyBufferRegion` 与未启用 `card_budget` 时的直写 UAV 地址对齐；
//! - `HostList::drop` 已确认 `landed_for_retire` 时经 `return_ready` 立即归还位图；
//! - 未确认落地就析构的槽位经 `resting` 队列按 `STARTED + queued + bury_lag()` 门控，
//!   待 GPU 栅栏完成后再归还位图复用，严防在途 GPU 拷贝写脏复用槽。

use std::collections::VecDeque;
use std::sync::Mutex;
use std::sync::atomic::Ordering;

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use super::{FINISHED, Host, STARTED, bury_lag, name};

/// 单个预算槽字节数（256 B 对齐，覆盖 20 B 计数且隔离缓存行）。
pub(super) const SLOT_BYTES: usize = 256;
/// 每块持久化 Slab 容纳的预算槽数（1024 槽）。
pub(super) const SLOTS_PER_SLAB: usize = 1024;
/// 每块持久化 Slab 大小（256 KiB）。
pub(super) const SLAB_BYTES: u64 = (SLOT_BYTES * SLOTS_PER_SLAB) as u64;
/// 位图字数：`16 × 64 = 1024` 槽。
const BITMAP_WORDS: usize = SLOTS_PER_SLAB / 64;

struct SlabEntry<B> {
    inner: B,
    /// `1` 表示空闲，`0` 表示已分配。
    free_bits: [u64; BITMAP_WORDS],
    free_count: u16,
}

struct RestingSlot {
    ready_at: u64,
    slab: u32,
    slot: u16,
}

/// 与 D3D12 解耦的持久化 Slab 位图池核心，便于纯 CPU 单元测试覆盖。
struct SlabCore<B> {
    slabs: Vec<SlabEntry<B>>,
    resting: VecDeque<RestingSlot>,
    last_ready_at: u64,
}

impl<B> SlabCore<B> {
    const fn new() -> Self {
        Self {
            slabs: Vec::new(),
            resting: VecDeque::new(),
            last_ready_at: 0,
        }
    }

    fn mark_free(&mut self, slab_id: u32, slot_idx: u16) {
        let Some(entry) = self.slabs.get_mut(slab_id as usize) else {
            return;
        };
        let slot = slot_idx as usize;
        if slot >= SLOTS_PER_SLAB {
            return;
        }
        let word = slot / 64;
        let mask = 1u64 << (slot % 64);
        if entry.free_bits[word] & mask == 0 {
            entry.free_bits[word] |= mask;
            entry.free_count += 1;
        }
    }

    fn promote(&mut self, finished: u64) {
        while let Some(front) = self.resting.front() {
            if front.ready_at > finished {
                break;
            }
            let item = self.resting.pop_front().expect("checked front");
            self.mark_free(item.slab, item.slot);
        }
    }

    fn try_take(&mut self, finished: u64) -> Option<(u32, u16, &B)> {
        self.promote(finished);
        for (slab_idx, entry) in self.slabs.iter_mut().enumerate() {
            if entry.free_count == 0 {
                continue;
            }
            for (word_idx, word) in entry.free_bits.iter_mut().enumerate() {
                if *word != 0 {
                    let bit = word.trailing_zeros() as usize;
                    *word &= !(1u64 << bit);
                    entry.free_count -= 1;
                    let slot_idx = (word_idx * 64 + bit) as u16;
                    return Some((slab_idx as u32, slot_idx, &entry.inner));
                }
            }
        }
        None
    }

    fn add_slab_and_take(&mut self, inner: B) -> (u32, u16, &B) {
        let slab_idx = self.slabs.len();
        let mut free_bits = [u64::MAX; BITMAP_WORDS];
        free_bits[0] &= !1u64;
        self.slabs.push(SlabEntry {
            inner,
            free_bits,
            free_count: (SLOTS_PER_SLAB - 1) as u16,
        });
        (slab_idx as u32, 0, &self.slabs[slab_idx].inner)
    }

    fn give_ready(&mut self, slab_id: u32, slot_idx: u16) {
        self.mark_free(slab_id, slot_idx);
    }

    fn give_deferred(&mut self, slab_id: u32, slot_idx: u16, ready_at: u64, finished: u64, lag: u64) {
        self.promote(finished);
        if lag == 0 && ready_at <= finished {
            self.mark_free(slab_id, slot_idx);
            return;
        }
        let stamped = ready_at.max(self.last_ready_at);
        self.last_ready_at = stamped;
        self.resting.push_back(RestingSlot {
            ready_at: stamped,
            slab: slab_id,
            slot: slot_idx,
        });
    }
}

struct SlabBuf {
    buffer: ID3D12Resource,
    data: usize,
    gpu_va: u64,
}

// SAFETY: 持久化 `WRITE_BACK` 共享缓冲与只读常驻映射地址；各槽位按 256 B 互斥分配，无重叠读写。
unsafe impl Send for SlabBuf {}

static BUDGET_SLABS: Mutex<SlabCore<SlabBuf>> = Mutex::new(SlabCore::new());

/// 借自持久化预算 Slab 的单个 256 B 槽位句柄。
pub(super) struct BudgetSlot {
    slab_id: u32,
    slot_idx: u16,
    returned: bool,
    buffer: ID3D12Resource,
    data: usize,
    offset: u64,
    gpu_va: u64,
}

// SAFETY: D3D12 资源为自由线程安全，槽位地址在持有期内唯一归属当前 `HostList`；
// `returned` 仅在 `&mut self`（`HostList::drop` / `BudgetSlot::drop`）修改。
unsafe impl Send for BudgetSlot {}
unsafe impl Sync for BudgetSlot {}

impl BudgetSlot {
    #[inline]
    pub(super) fn buffer(&self) -> &ID3D12Resource {
        &self.buffer
    }

    /// CPU 写回映射基址（已加上 `slot * 256` 字节偏移）。
    #[inline]
    pub(super) fn data(&self) -> usize {
        self.data
    }

    /// 本槽位在 Slab 缓冲内的字节偏移（`slot * 256`）。
    #[inline]
    pub(super) fn offset(&self) -> u64 {
        self.offset
    }

    /// 本槽位的 GPU 虚拟地址（`slab_gpu_va + slot * 256`），用于未启用 `card_budget` 路径。
    #[inline]
    pub(super) fn gpu_va(&self) -> u64 {
        self.gpu_va
    }

    /// 列表已确认过 GPU fence（`landed_for_retire`）时立即归还位图复用。
    pub(super) fn return_ready(&mut self) {
        if self.returned {
            return;
        }
        self.returned = true;
        BUDGET_SLABS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .give_ready(self.slab_id, self.slot_idx);
    }
}

impl Drop for BudgetSlot {
    fn drop(&mut self) {
        if self.returned {
            return;
        }
        self.returned = true;
        let lag = bury_lag();
        let ready_at = STARTED
            .load(Ordering::Acquire)
            .saturating_add(crate::queue::queued())
            .saturating_add(lag);
        let finished = FINISHED.load(Ordering::Acquire);
        BUDGET_SLABS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .give_deferred(self.slab_id, self.slot_idx, ready_at, finished, lag);
    }
}

#[inline]
fn build_slot(slab_id: u32, slot_idx: u16, slab: &SlabBuf) -> BudgetSlot {
    let offset = u64::from(slot_idx) * (SLOT_BYTES as u64);
    let data = slab.data + offset as usize;
    BudgetSlot {
        slab_id,
        slot_idx,
        returned: false,
        buffer: slab.buffer.clone(),
        data,
        offset,
        gpu_va: slab.gpu_va + offset,
    }
}

/// 从持久化 256 KiB Slab 分配一个已清零的 256 B 预算槽（锁外按需扩块）。
pub(super) fn take(host: &Host) -> Option<BudgetSlot> {
    let finished = FINISHED.load(Ordering::Acquire);
    let hit = {
        let mut pool = BUDGET_SLABS.lock().unwrap_or_else(|e| e.into_inner());
        pool.try_take(finished)
            .map(|(slab_id, slot_idx, slab)| build_slot(slab_id, slot_idx, slab))
    };
    let slot = match hit {
        Some(slot) => slot,
        None => {
            // 在锁外创建 256 KiB 共享缓冲，避免阻塞其他录制线程取槽。
            let (buffer, data) = host.shared_buffer(SLAB_BYTES)?;
            name(&buffer, || "indirect budget slab".to_owned());
            // SAFETY: 新建存活缓冲。
            let gpu_va = unsafe { buffer.GetGPUVirtualAddress() };
            let new_slab = SlabBuf {
                buffer,
                data: data as usize,
                gpu_va,
            };
            let mut redundant: Option<SlabBuf> = None;
            let slot = {
                let mut pool = BUDGET_SLABS.lock().unwrap_or_else(|e| e.into_inner());
                let finished_now = FINISHED.load(Ordering::Acquire);
                if let Some((slab_id, slot_idx, slab)) = pool.try_take(finished_now) {
                    redundant = Some(new_slab);
                    build_slot(slab_id, slot_idx, slab)
                } else {
                    let (slab_id, slot_idx, slab) = pool.add_slab_and_take(new_slab);
                    build_slot(slab_id, slot_idx, slab)
                }
            };
            // 若并发竞争下其他线程已扩块，则在锁外销毁多余缓冲。
            drop(redundant);
            slot
        }
    };
    // 槽位刚获得独占权，清零 256 B 避免复用槽残留上个列表的未读统计字。
    // SAFETY: `slot.data` 指向当前槽独占的 256 B 有效写回映射区。
    unsafe {
        (slot.data as *mut u8).write_bytes(0, SLOT_BYTES);
    }
    Some(slot)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocates_unique_slots_and_expands_to_second_slab_after_1024() {
        let mut core: SlabCore<u64> = SlabCore::new();
        assert!(core.try_take(0).is_none());

        let (s0, i0, &base0) = core.add_slab_and_take(0x1000_0000);
        assert_eq!((s0, i0, base0), (0, 0, 0x1000_0000));

        for expected in 1..SLOTS_PER_SLAB {
            let (slab_id, slot_idx, &base) = core.try_take(0).expect("slot available");
            assert_eq!(slab_id, 0);
            assert_eq!(slot_idx as usize, expected);
            assert_eq!(base, 0x1000_0000);
            assert_eq!(u64::from(slot_idx) * SLOT_BYTES as u64, (expected * 256) as u64);
        }
        // 第一块 1024 槽耗尽后需扩第二块。
        assert!(core.try_take(0).is_none());

        let (s1, i1, &base1) = core.add_slab_and_take(0x2000_0000);
        assert_eq!((s1, i1, base1), (1, 0, 0x2000_0000));
        assert_eq!(core.slabs.len(), 2);
        assert_eq!(core.slabs[0].free_count, 0);
        assert_eq!(core.slabs[1].free_count, (SLOTS_PER_SLAB - 1) as u16);
    }

    #[test]
    fn return_ready_reuses_immediately_and_ignores_double_free() {
        let mut core: SlabCore<u64> = SlabCore::new();
        let (s0, i0, _) = core.add_slab_and_take(0x1000);
        let (_, i1, _) = core.try_take(0).unwrap();
        assert_eq!((s0, i0, i1), (0, 0, 1));
        assert_eq!(core.slabs[0].free_count, (SLOTS_PER_SLAB - 2) as u16);

        core.give_ready(0, 0);
        // 重复归还同一槽位应保持幂等，不破坏 free_count。
        core.give_ready(0, 0);
        assert_eq!(core.slabs[0].free_count, (SLOTS_PER_SLAB - 1) as u16);

        let (re_slab, re_slot, _) = core.try_take(0).unwrap();
        assert_eq!((re_slab, re_slot), (0, 0));
    }

    #[test]
    fn deferred_return_waits_for_bury_lag_fence_before_reuse() {
        let mut core: SlabCore<u64> = SlabCore::new();
        core.add_slab_and_take(0x1000);
        for _ in 1..SLOTS_PER_SLAB {
            assert!(core.try_take(0).is_some());
        }
        assert!(core.try_take(0).is_none());

        // 未确认落地时经 bury_lag 延迟归还：在 finished 达到 ready_at 前不可复用。
        core.give_deferred(0, 42, 100, 50, 64);
        core.give_deferred(0, 7, 90, 50, 64); // 非单调输入会被夹紧到 last_ready_at=100。
        assert!(core.try_take(99).is_none());

        // fence 达到 100 后两个槽位按序晋升可复用。
        let (s_a, slot_a, _) = core.try_take(100).expect("promoted at fence 100");
        let (s_b, slot_b, _) = core.try_take(100).expect("second promoted at fence 100");
        assert_eq!((s_a, s_b), (0, 0));
        // 位图扫描按槽号升序取出（7 先于 42）。
        assert_eq!((slot_a, slot_b), (7, 42));
        assert!(core.try_take(100).is_none());

        // bury_lag == 0 且 ready_at <= finished 时直接立即可用。
        core.give_deferred(0, 123, 100, 100, 0);
        let (s_c, slot_c, _) = core.try_take(100).expect("immediate when lag=0");
        assert_eq!((s_c, slot_c), (0, 123));
    }
}
