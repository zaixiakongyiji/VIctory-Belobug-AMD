//! GPU fence 门控的 17 级分桶共享缓冲复用池（`D3D12_HEAP_TYPE_CUSTOM` / `WRITE_BACK` / `L0`）。
//!
//! 专用于短命 `Shadow`（`exact`、`loose` 4 MiB 窗口、短命小 `BUFFERS`）与 `HostList::budget`
//! 的 `Host::shared_buffer` 复用，消除稳态下 `CreateCommittedResource + Map` 引发的
//! `d3d[alloc]` 尖刺，同时严格遵守 GPU fence 退役保护与 16 GB RAM / `VICTORY_SEGMENT_TIGHT`
//! 内存压力主动排空不变量。

use std::collections::VecDeque;
use std::sync::Mutex;
use std::sync::atomic::Ordering;

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use super::{
    CACHED_SHARED_PCT, FINISHED, Host, STARTED, bury_lag, emergency_pressure, is_shared_tight,
    now_ms, references,
};

/// 最小池化分桶：256 B（覆盖 `exact` 与 `HostList::budget`）。
pub(super) const MIN_BUCKET: u64 = 256;
/// 最大池化分桶：16 MiB（超出直通原生分配，避免大堆常驻空闲内存）。
pub(super) const MAX_BUCKET: u64 = 16 << 20;
/// 2 的幂分桶总数：`2^8`（256 B）..=`2^24`（16 MiB）共 17 级。
const BUCKETS: usize = 17;
/// 小桶上限索引：`0..=8` 对应 `256 B..=64 KiB`。
const SMALL_END: usize = 8;
/// 16 GB RAM 受限主机单个小桶最大缓存数量（9 个小桶全满亦 `< 8 MiB`）。
const SMALL_BUCKET_MAX_COUNT: usize = 64;
/// 充裕内存主机单个小桶最大缓存数量（接住 `shadow::exact` 瞬时突发，峰值 `< 32 MiB`）。
const SMALL_BUCKET_MAX_ABUNDANT: usize = 256;
/// 在总预算中为小桶（`exact` / 短命小缓冲）保底预留的基础字节数。
const SMALL_RESERVE_BYTES: u64 = 8 << 20;
/// 充裕内存 256 MiB 档位为小桶保底预留的字节数。
const SMALL_RESERVE_ABUNDANT: u64 = 32 << 20;
/// 16 GB RAM 受限主机周期性空闲水位淘汰间隔（毫秒）。
const TRIM_EVERY_MS: u64 = 10_000;
/// 充裕内存主机周期性空闲水位淘汰间隔（毫秒，180 s 跨越常见过场/菜单避免回归大世界时误清零温热缓冲池）。
const TRIM_EVERY_MS_ABUNDANT: u64 = 180_000;

/// 按主机内存规模返回单个小桶上限（16 GB RAM 基线维持 64）。
#[inline]
pub(super) fn small_bucket_max_for(limited_host_ram: bool) -> usize {
    if limited_host_ram {
        SMALL_BUCKET_MAX_COUNT
    } else {
        SMALL_BUCKET_MAX_ABUNDANT
    }
}

/// 按主机内存规模返回周期水位淘汰间隔（16 GB RAM 基线维持 10 s）。
#[inline]
pub(super) fn trim_every_ms_for(limited_host_ram: bool) -> u64 {
    if limited_host_ram {
        TRIM_EVERY_MS
    } else {
        TRIM_EVERY_MS_ABUNDANT
    }
}

/// 计算请求字节数对应的 2 的幂分桶大小；超过 `MAX_BUCKET` 返回 `None`（不入池）。
#[inline]
pub(super) fn bucket_size(requested: u64) -> Option<u64> {
    if requested > MAX_BUCKET {
        return None;
    }
    Some(requested.max(MIN_BUCKET).next_power_of_two())
}

/// 将精确的 2 的幂分桶大小映射为桶索引 `0..BUCKETS`。
#[inline]
fn bucket_idx(alloc_size: u64) -> Option<usize> {
    if !(MIN_BUCKET..=MAX_BUCKET).contains(&alloc_size) || !alloc_size.is_power_of_two() {
        return None;
    }
    let idx = (alloc_size.trailing_zeros() - MIN_BUCKET.trailing_zeros()) as usize;
    (idx < BUCKETS).then_some(idx)
}

#[inline]
const fn is_small(bucket: usize) -> bool {
    bucket <= SMALL_END
}

/// 已持久映射的共享缓冲条目。
struct SharedBuf {
    buffer: ID3D12Resource,
    data: usize,
    size: u64,
}

// SAFETY: D3D12 资源为自由线程安全；持久映射指针仅在独占出池后由新持有者读写。
unsafe impl Send for SharedBuf {}

/// 按当前内存与共享显存压力动态计算池容量上限（纯函数，便于单测）。
pub(super) fn budget_for(
    critical_commit: bool,
    emergency: bool,
    shared_tight: bool,
    pressured: bool,
    shared_pct: u32,
    limited_host_ram: bool,
) -> u64 {
    if critical_commit || emergency || shared_tight {
        0
    } else if pressured || shared_pct >= 70 {
        32 << 20
    } else if limited_host_ram {
        64 << 20
    } else {
        384 << 20
    }
}

/// 采样当前运行时状态并解析池容量上限。
pub(super) fn shared_pool_budget() -> u64 {
    budget_for(
        crate::residency::critical_commit(),
        emergency_pressure(),
        is_shared_tight(),
        crate::residency::pressured(),
        CACHED_SHARED_PCT.load(Ordering::Relaxed),
        crate::residency::limited_host_ram(),
    )
}

struct RestingEntry<T> {
    ready_at: u64,
    bucket: usize,
    size: u64,
    item: T,
}

/// 通用 GPU fence 门控分桶池核心（与 D3D12 解耦，所有资源释放均返回由调用方在锁外执行）。
struct PoolCore<T> {
    /// 待完成 GPU fence 的退役队列，按单调递增 `ready_at` 排列。
    resting: VecDeque<RestingEntry<T>>,
    /// 各分桶可立即复用的空闲缓冲。
    ready: [Vec<T>; BUCKETS],
    /// 各桶当前仍在 `resting` 中的条目数（用于小桶数量上限判定）。
    resting_count: [usize; BUCKETS],
    /// `resting` 总字节与大桶字节。
    resting_bytes: u64,
    resting_large_bytes: u64,
    /// `ready` 总字节与大桶字节。
    ready_bytes: u64,
    ready_large_bytes: u64,
    /// 保证并发归还时 `resting` 队尾 `ready_at` 单调不减。
    last_ready_at: u64,
    /// 自上次周期淘汰以来各桶出现过的最小 `ready` 数量。
    low: [usize; BUCKETS],
    /// 上次执行周期水位淘汰的时间戳（ms）。
    last_trim_ms: u64,
}

impl<T> PoolCore<T> {
    const fn new() -> Self {
        Self {
            resting: VecDeque::new(),
            ready: [const { Vec::new() }; BUCKETS],
            resting_count: [0; BUCKETS],
            resting_bytes: 0,
            resting_large_bytes: 0,
            ready_bytes: 0,
            ready_large_bytes: 0,
            last_ready_at: 0,
            low: [0; BUCKETS],
            last_trim_ms: 0,
        }
    }

    #[inline]
    fn total_bytes(&self) -> u64 {
        self.resting_bytes.saturating_add(self.ready_bytes)
    }

    #[inline]
    fn large_bytes(&self) -> u64 {
        self.resting_large_bytes.saturating_add(self.ready_large_bytes)
    }

    #[inline]
    fn large_cap(budget: u64) -> u64 {
        let reserve = if budget >= (256 << 20) {
            SMALL_RESERVE_ABUNDANT
        } else {
            SMALL_RESERVE_BYTES
        };
        budget.saturating_sub(reserve.min(budget))
    }

    #[inline]
    fn bucket_bytes(bucket: usize) -> u64 {
        MIN_BUCKET << bucket
    }

    /// 从指定桶弹出最早入池的 `ready` 条目并更新统计。
    fn pop_ready_oldest(&mut self, bucket: usize) -> Option<T> {
        if self.ready[bucket].is_empty() {
            return None;
        }
        let item = self.ready[bucket].remove(0);
        let size = Self::bucket_bytes(bucket);
        self.ready_bytes = self.ready_bytes.saturating_sub(size);
        if !is_small(bucket) {
            self.ready_large_bytes = self.ready_large_bytes.saturating_sub(size);
        }
        self.low[bucket] = self.low[bucket].min(self.ready[bucket].len());
        Some(item)
    }

    /// 从指定桶弹出最新入池的 `ready` 条目（LIFO 利于缓存局部性）。
    fn pop_ready_newest(&mut self, bucket: usize) -> Option<T> {
        let item = self.ready[bucket].pop()?;
        let size = Self::bucket_bytes(bucket);
        self.ready_bytes = self.ready_bytes.saturating_sub(size);
        if !is_small(bucket) {
            self.ready_large_bytes = self.ready_large_bytes.saturating_sub(size);
        }
        self.low[bucket] = self.low[bucket].min(self.ready[bucket].len());
        Some(item)
    }

    /// 将 `ready_at <= finished` 的退役条目晋升到 `ready`，超预算或超小桶上限的直接移入 `dropped`。
    fn promote(&mut self, finished: u64, budget: u64, small_max: usize, dropped: &mut Vec<T>) {
        let large_cap = Self::large_cap(budget);
        while let Some(front) = self.resting.front() {
            if front.ready_at > finished {
                break;
            }
            let entry = self.resting.pop_front().expect("checked front");
            self.resting_bytes = self.resting_bytes.saturating_sub(entry.size);
            self.resting_count[entry.bucket] = self.resting_count[entry.bucket].saturating_sub(1);
            if !is_small(entry.bucket) {
                self.resting_large_bytes = self.resting_large_bytes.saturating_sub(entry.size);
            }
            if budget == 0 {
                dropped.push(entry.item);
                continue;
            }
            if is_small(entry.bucket) {
                if self.ready[entry.bucket].len() >= small_max
                    || self.total_bytes().saturating_add(entry.size) > budget
                {
                    dropped.push(entry.item);
                    continue;
                }
            } else if self.large_bytes().saturating_add(entry.size) > large_cap
                || self.total_bytes().saturating_add(entry.size) > budget
            {
                dropped.push(entry.item);
                continue;
            }
            self.ready[entry.bucket].push(entry.item);
            self.ready_bytes = self.ready_bytes.saturating_add(entry.size);
            if !is_small(entry.bucket) {
                self.ready_large_bytes = self.ready_large_bytes.saturating_add(entry.size);
            }
        }
    }

    /// 优先淘汰大桶 `ready`（从大到小），必要时再淘汰小桶，将池占用压至目标预算以内。
    fn enforce_budget(&mut self, budget: u64, dropped: &mut Vec<T>) {
        if budget == 0 {
            for b in 0..BUCKETS {
                dropped.append(&mut self.ready[b]);
                self.low[b] = 0;
            }
            self.ready_bytes = 0;
            self.ready_large_bytes = 0;
            return;
        }
        let large_cap = Self::large_cap(budget);
        // 先收敛大桶占用，确保不挤占小桶保底空间。
        while self.large_bytes() > large_cap {
            let Some(b) = (SMALL_END + 1..BUCKETS).rev().find(|&i| !self.ready[i].is_empty()) else {
                break;
            };
            if let Some(item) = self.pop_ready_oldest(b) {
                dropped.push(item);
            }
        }
        // 若总字节仍超预算，从最大非空桶依次淘汰。
        while self.total_bytes() > budget {
            let Some(b) = (0..BUCKETS).rev().find(|&i| !self.ready[i].is_empty()) else {
                break;
            };
            if let Some(item) = self.pop_ready_oldest(b) {
                dropped.push(item);
            }
        }
    }

    /// 取一个对应分桶且已通过 GPU fence 的条目（配合调用方独占性谓词 `is_exclusive`）。
    fn take(
        &mut self,
        bucket: usize,
        finished: u64,
        budget: u64,
        small_max: usize,
        mut is_exclusive: impl FnMut(&T) -> bool,
        dropped: &mut Vec<T>,
    ) -> Option<T> {
        self.promote(finished, budget, small_max, dropped);
        while let Some(item) = self.pop_ready_newest(bucket) {
            if is_exclusive(&item) {
                return Some(item);
            }
            dropped.push(item);
        }
        None
    }

    /// 将条目归还至 `resting` 退役队列；若超出压力/容量上限则淘汰旧 `ready` 或拒绝入池。
    #[allow(clippy::too_many_arguments)]
    fn give(
        &mut self,
        item: T,
        size: u64,
        ready_at: u64,
        finished: u64,
        budget: u64,
        small_max: usize,
        dropped: &mut Vec<T>,
    ) {
        let Some(bucket) = bucket_idx(size) else {
            dropped.push(item);
            return;
        };
        self.promote(finished, budget, small_max, dropped);
        if budget == 0 {
            self.enforce_budget(0, dropped);
            dropped.push(item);
            return;
        }
        if is_small(bucket) {
            while self.resting_count[bucket] + self.ready[bucket].len() >= small_max {
                if let Some(old) = self.pop_ready_oldest(bucket) {
                    dropped.push(old);
                } else {
                    dropped.push(item);
                    return;
                }
            }
            while self.total_bytes().saturating_add(size) > budget {
                // 优先释放大桶 `ready` 保住小桶。
                let victim = (SMALL_END + 1..BUCKETS)
                    .rev()
                    .find(|&i| !self.ready[i].is_empty())
                    .or_else(|| (0..=SMALL_END).rev().find(|&i| !self.ready[i].is_empty()));
                let Some(b) = victim else {
                    dropped.push(item);
                    return;
                };
                if let Some(old) = self.pop_ready_oldest(b) {
                    dropped.push(old);
                }
            }
        } else {
            let large_cap = Self::large_cap(budget);
            while self.large_bytes().saturating_add(size) > large_cap
                || self.total_bytes().saturating_add(size) > budget
            {
                let Some(b) = (SMALL_END + 1..BUCKETS).rev().find(|&i| !self.ready[i].is_empty()) else {
                    dropped.push(item);
                    return;
                };
                if let Some(old) = self.pop_ready_oldest(b) {
                    dropped.push(old);
                }
            }
        }
        let stamped = ready_at.max(self.last_ready_at);
        self.last_ready_at = stamped;
        self.resting.push_back(RestingEntry {
            ready_at: stamped,
            bucket,
            size,
            item,
        });
        self.resting_bytes = self.resting_bytes.saturating_add(size);
        self.resting_count[bucket] += 1;
        if !is_small(bucket) {
            self.resting_large_bytes = self.resting_large_bytes.saturating_add(size);
        }
    }

    /// 立即按给定预算收缩池（不提前释放尚未过 GPU fence 的 `resting` 条目）。
    fn trim(&mut self, finished: u64, budget: u64, small_max: usize, dropped: &mut Vec<T>) {
        self.promote(finished, budget, small_max, dropped);
        self.enforce_budget(budget, dropped);
    }

    /// 每秒清扫钩子：推进 fence 晋升、执行压力预算，并按 `trim_every_ms` 淘汰整窗未被取用的空闲水位。
    fn tick(
        &mut self,
        now: u64,
        finished: u64,
        budget: u64,
        small_max: usize,
        trim_every_ms: u64,
        dropped: &mut Vec<T>,
    ) {
        self.promote(finished, budget, small_max, dropped);
        self.enforce_budget(budget, dropped);
        if budget == 0 {
            self.last_trim_ms = now;
            return;
        }
        if now.saturating_sub(self.last_trim_ms) < trim_every_ms {
            return;
        }
        self.last_trim_ms = now;
        for b in 0..BUCKETS {
            let idle = self.low[b].min(self.ready[b].len());
            for _ in 0..idle {
                if let Some(old) = self.pop_ready_oldest(b) {
                    dropped.push(old);
                }
            }
            self.low[b] = self.ready[b].len();
        }
    }
}

static POOL: Mutex<PoolCore<SharedBuf>> = Mutex::new(PoolCore::new());

/// 获取一块 `WRITE_BACK` `L0` 共享缓冲：命中池则在锁外清零复用，未命中则新建。
/// 返回 `(buffer, data, pool_alloc_size)`；超大缓冲直通新建且 `pool_alloc_size == 0`。
#[track_caller]
pub(super) fn take(host: &Host, requested: u64) -> Option<(ID3D12Resource, *mut u8, u64)> {
    let Some(alloc) = bucket_size(requested) else {
        let (buffer, data) = host.shared_buffer(requested)?;
        return Some((buffer, data, 0));
    };
    let Some(bucket) = bucket_idx(alloc) else {
        let (buffer, data) = host.shared_buffer(requested)?;
        return Some((buffer, data, 0));
    };
    let finished = FINISHED.load(Ordering::Acquire);
    let budget = shared_pool_budget();
    let small_max = small_bucket_max_for(crate::residency::limited_host_ram());
    let mut dropped = Vec::new();
    let hit = {
        let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        pool.take(bucket, finished, budget, small_max, |b| references(&b.buffer) == 1, &mut dropped)
    };
    // 淘汰的 COM 对象一律在锁外释放。
    drop(dropped);
    if let Some(entry) = hit {
        let data = entry.data as *mut u8;
        // SAFETY: `entry.buffer` 独占且保持持久写回映射，长度精确等于 `entry.size`。
        unsafe { std::ptr::write_bytes(data, 0, entry.size as usize) };
        return Some((entry.buffer, data, entry.size));
    }
    let (buffer, data) = host.shared_buffer(alloc)?;
    Some((buffer, data, alloc))
}

/// 归还独占的共享缓冲，打上 `STARTED + queued + bury_lag()` 的 GPU fence 退役标记。
pub(super) fn give(buffer: ID3D12Resource, data: *mut u8, alloc_size: u64) {
    if alloc_size == 0 || data.is_null() || bucket_idx(alloc_size).is_none() {
        return;
    }
    let budget = shared_pool_budget();
    if budget == 0 {
        // 紧急/紧绷态不入池，但若当前池里仍有残留也顺带排空。
        trim(0);
        return;
    }
    let queued = crate::queue::queued();
    let ready_at = STARTED
        .load(Ordering::Acquire)
        .saturating_add(queued)
        .saturating_add(bury_lag());
    let finished = FINISHED.load(Ordering::Acquire);
    let small_max = small_bucket_max_for(crate::residency::limited_host_ram());
    let entry = SharedBuf {
        buffer,
        data: data as usize,
        size: alloc_size,
    };
    let mut dropped = Vec::new();
    {
        let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        pool.give(entry, alloc_size, ready_at, finished, budget, small_max, &mut dropped);
    }
    drop(dropped);
}

/// 立即按 `budget` 收缩共享缓冲池（`emergency_reclaim` / `shared_tight` 传 `0` 主动排空）。
pub(super) fn trim(budget: u64) {
    let finished = FINISHED.load(Ordering::Acquire);
    let small_max = small_bucket_max_for(crate::residency::limited_host_ram());
    let mut dropped = Vec::new();
    {
        let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        pool.trim(finished, budget, small_max, &mut dropped);
    }
    drop(dropped);
    if budget == 0 {
        trim_uav(0);
    }
}

/// 周期清扫入口（由 1s `host::sweep` 调用）。
pub(super) fn tick() {
    let now = now_ms();
    let finished = FINISHED.load(Ordering::Acquire);
    let limited = crate::residency::limited_host_ram();
    let budget = shared_pool_budget();
    let small_max = small_bucket_max_for(limited);
    let interval = trim_every_ms_for(limited);
    let mut dropped = Vec::new();
    {
        let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        pool.tick(now, finished, budget, small_max, interval, &mut dropped);
    }
    drop(dropped);
    tick_uav(now, finished);
}

/// 紧急态下在 `bury_raw` 推进后同步晋升并丢弃已过 fence 的退役缓冲。
pub(super) fn promote_after_bury(finished: u64) {
    let budget = shared_pool_budget();
    let small_max = small_bucket_max_for(crate::residency::limited_host_ram());
    let mut dropped = Vec::new();
    {
        let Ok(mut pool) = POOL.try_lock() else {
            return;
        };
        if pool.resting.is_empty() && (budget > 0 || pool.ready_bytes == 0) {
            drop(pool);
            promote_uav_after_bury(finished);
            return;
        }
        pool.trim(finished, budget, small_max, &mut dropped);
    }
    drop(dropped);
    promote_uav_after_bury(finished);
}

// ---------------------------------------------------------------------------
// GPU fence 门控的列表 UAV 复用池（`HostList::card_budget` 256 B + `indirect_args` 64 KiB..4 MiB）
// ---------------------------------------------------------------------------

/// `card_budget` UAV 专用分桶大小（256 B；D3D12 实际按 64 KiB 对齐提交，容量按物理页预算）。
pub(super) const UAV_BUDGET_SIZE: u64 = 256;
/// `indirect_args` 最小池化分桶：64 KiB。
const UAV_INDIRECT_MIN: u64 = 64 << 10;
/// `indirect_args` 最大池化分桶：4 MiB（2 的幂共 7 级：64K..=4M）。
const UAV_INDIRECT_MAX: u64 = 4 << 20;
/// 总桶数：桶 0 专供 `card_budget`（256 B），桶 `1..=7` 供 `indirect_args`（64 KiB..=4 MiB）。
const UAV_BUCKETS: usize = 8;

/// 将请求字节映射为 UAV 池分桶大小；超过 `UAV_INDIRECT_MAX` 不入池（返回 `None`）。
#[inline]
pub(super) fn uav_bucket_size(requested: u64) -> Option<u64> {
    if requested == UAV_BUDGET_SIZE {
        return Some(UAV_BUDGET_SIZE);
    }
    if requested > UAV_INDIRECT_MAX {
        return None;
    }
    Some(requested.max(UAV_INDIRECT_MIN).next_power_of_two())
}

#[inline]
fn uav_bucket_idx(alloc_size: u64) -> Option<usize> {
    if alloc_size == UAV_BUDGET_SIZE {
        return Some(0);
    }
    if !(UAV_INDIRECT_MIN..=UAV_INDIRECT_MAX).contains(&alloc_size) || !alloc_size.is_power_of_two() {
        return None;
    }
    let idx = 1 + (alloc_size.trailing_zeros() - UAV_INDIRECT_MIN.trailing_zeros()) as usize;
    (idx < UAV_BUCKETS).then_some(idx)
}

#[inline]
const fn uav_physical_bytes(bucket: usize) -> u64 {
    if bucket == 0 {
        // D3D12 独立提交资源最小占用 64 KiB 物理显存页。
        64 << 10
    } else {
        UAV_INDIRECT_MIN << (bucket - 1)
    }
}

/// 按内存/压力状态计算 UAV 复用池容量 `(card_budget 个数上限, indirect 总字节上限)`。
pub(super) fn uav_limits_for(
    critical_commit: bool,
    emergency: bool,
    shared_tight: bool,
    pressured: bool,
    limited_host_ram: bool,
) -> (usize, u64) {
    if critical_commit || emergency || shared_tight {
        (0, 0)
    } else if pressured || limited_host_ram {
        // 16 GB RAM 基线最多 2 MiB + 2 MiB = 4 MiB 显存，极保守。
        (32, 2 << 20)
    } else {
        // 充裕内存主机最多 256 × 64 KiB（16 MiB）+ 16 MiB indirect = 32 MiB 显存，覆盖过场回归 +230 列表突发。
        (256, 16 << 20)
    }
}

fn current_uav_limits() -> (usize, u64) {
    uav_limits_for(
        crate::residency::critical_commit(),
        emergency_pressure(),
        is_shared_tight(),
        crate::residency::pressured(),
        crate::residency::limited_host_ram(),
    )
}

struct UavBuf(ID3D12Resource);
// SAFETY: D3D12 资源为自由线程安全；仅在独占且处于 `D3D12_RESOURCE_STATE_COMMON` 并过 GPU fence 后复用。
unsafe impl Send for UavBuf {}

struct UavResting<T> {
    ready_at: u64,
    bucket: usize,
    item: T,
}

struct UavPoolCore<T> {
    resting: VecDeque<UavResting<T>>,
    ready: [Vec<T>; UAV_BUCKETS],
    resting_budget_count: usize,
    resting_indirect_bytes: u64,
    ready_indirect_bytes: u64,
    last_ready_at: u64,
    low: [usize; UAV_BUCKETS],
    last_trim_ms: u64,
}

impl<T> UavPoolCore<T> {
    const fn new() -> Self {
        Self {
            resting: VecDeque::new(),
            ready: [const { Vec::new() }; UAV_BUCKETS],
            resting_budget_count: 0,
            resting_indirect_bytes: 0,
            ready_indirect_bytes: 0,
            last_ready_at: 0,
            low: [0; UAV_BUCKETS],
            last_trim_ms: 0,
        }
    }

    fn pop_ready_oldest(&mut self, bucket: usize) -> Option<T> {
        if self.ready[bucket].is_empty() {
            return None;
        }
        let item = self.ready[bucket].remove(0);
        if bucket > 0 {
            self.ready_indirect_bytes = self.ready_indirect_bytes.saturating_sub(uav_physical_bytes(bucket));
        }
        self.low[bucket] = self.low[bucket].min(self.ready[bucket].len());
        Some(item)
    }

    fn pop_ready_newest(&mut self, bucket: usize) -> Option<T> {
        let item = self.ready[bucket].pop()?;
        if bucket > 0 {
            self.ready_indirect_bytes = self.ready_indirect_bytes.saturating_sub(uav_physical_bytes(bucket));
        }
        self.low[bucket] = self.low[bucket].min(self.ready[bucket].len());
        Some(item)
    }

    fn promote(&mut self, finished: u64, budget_cap: usize, indirect_cap: u64, dropped: &mut Vec<T>) {
        while let Some(front) = self.resting.front() {
            if front.ready_at > finished {
                break;
            }
            let entry = self.resting.pop_front().expect("checked front");
            if entry.bucket == 0 {
                self.resting_budget_count = self.resting_budget_count.saturating_sub(1);
                if self.ready[0].len() >= budget_cap {
                    dropped.push(entry.item);
                    continue;
                }
            } else {
                let sz = uav_physical_bytes(entry.bucket);
                self.resting_indirect_bytes = self.resting_indirect_bytes.saturating_sub(sz);
                if self.ready_indirect_bytes.saturating_add(sz) > indirect_cap {
                    dropped.push(entry.item);
                    continue;
                }
                self.ready_indirect_bytes = self.ready_indirect_bytes.saturating_add(sz);
            }
            self.ready[entry.bucket].push(entry.item);
        }
    }

    fn enforce(&mut self, budget_cap: usize, indirect_cap: u64, dropped: &mut Vec<T>) {
        while self.ready[0].len() > budget_cap {
            if let Some(old) = self.pop_ready_oldest(0) {
                dropped.push(old);
            }
        }
        while self.ready_indirect_bytes > indirect_cap {
            let Some(b) = (1..UAV_BUCKETS).rev().find(|&i| !self.ready[i].is_empty()) else {
                break;
            };
            if let Some(old) = self.pop_ready_oldest(b) {
                dropped.push(old);
            }
        }
    }

    fn take(
        &mut self,
        bucket: usize,
        finished: u64,
        budget_cap: usize,
        indirect_cap: u64,
        mut is_exclusive: impl FnMut(&T) -> bool,
        dropped: &mut Vec<T>,
    ) -> Option<T> {
        self.promote(finished, budget_cap, indirect_cap, dropped);
        while let Some(item) = self.pop_ready_newest(bucket) {
            if is_exclusive(&item) {
                return Some(item);
            }
            dropped.push(item);
        }
        None
    }

    #[allow(clippy::too_many_arguments)]
    fn give(
        &mut self,
        item: T,
        bucket: usize,
        ready_at: u64,
        finished: u64,
        budget_cap: usize,
        indirect_cap: u64,
        dropped: &mut Vec<T>,
    ) {
        self.promote(finished, budget_cap, indirect_cap, dropped);
        if bucket == 0 {
            if budget_cap == 0 {
                self.enforce(0, indirect_cap, dropped);
                dropped.push(item);
                return;
            }
            while self.resting_budget_count + self.ready[0].len() >= budget_cap {
                if let Some(old) = self.pop_ready_oldest(0) {
                    dropped.push(old);
                } else {
                    dropped.push(item);
                    return;
                }
            }
            self.resting_budget_count += 1;
        } else {
            let sz = uav_physical_bytes(bucket);
            if indirect_cap < sz {
                self.enforce(budget_cap, indirect_cap, dropped);
                dropped.push(item);
                return;
            }
            while self
                .resting_indirect_bytes
                .saturating_add(self.ready_indirect_bytes)
                .saturating_add(sz)
                > indirect_cap
            {
                let Some(b) = (1..UAV_BUCKETS).rev().find(|&i| !self.ready[i].is_empty()) else {
                    dropped.push(item);
                    return;
                };
                if let Some(old) = self.pop_ready_oldest(b) {
                    dropped.push(old);
                }
            }
            self.resting_indirect_bytes = self.resting_indirect_bytes.saturating_add(sz);
        }
        let stamped = ready_at.max(self.last_ready_at);
        self.last_ready_at = stamped;
        self.resting.push_back(UavResting {
            ready_at: stamped,
            bucket,
            item,
        });
    }

    fn trim(&mut self, finished: u64, budget_cap: usize, indirect_cap: u64, dropped: &mut Vec<T>) {
        self.promote(finished, budget_cap, indirect_cap, dropped);
        self.enforce(budget_cap, indirect_cap, dropped);
    }

    fn tick(
        &mut self,
        now: u64,
        finished: u64,
        budget_cap: usize,
        indirect_cap: u64,
        trim_every_ms: u64,
        dropped: &mut Vec<T>,
    ) {
        self.promote(finished, budget_cap, indirect_cap, dropped);
        self.enforce(budget_cap, indirect_cap, dropped);
        if budget_cap == 0 && indirect_cap == 0 {
            self.last_trim_ms = now;
            return;
        }
        if now.saturating_sub(self.last_trim_ms) < trim_every_ms {
            return;
        }
        self.last_trim_ms = now;
        for b in 0..UAV_BUCKETS {
            let idle = self.low[b].min(self.ready[b].len());
            for _ in 0..idle {
                if let Some(old) = self.pop_ready_oldest(b) {
                    dropped.push(old);
                }
            }
            self.low[b] = self.ready[b].len();
        }
    }
}

static SPARE_UAV: Mutex<UavPoolCore<UavBuf>> = Mutex::new(UavPoolCore::new());

/// 从 `SPARE_UAV` 池获取处于 `COMMON` 态的设备侧 UAV 缓冲（`256 B` 预算或 `64 KiB..4 MiB` 间接参数），
/// 未命中则调用 `host.uav_buffer`。返回 `(buffer, pool_alloc_size)`（超大缓冲 `pool_alloc_size == 0`）。
#[track_caller]
pub(super) fn take_uav(host: &Host, requested: u64) -> Option<(ID3D12Resource, u64)> {
    let Some(alloc) = uav_bucket_size(requested) else {
        let buffer = host.uav_buffer(requested)?;
        return Some((buffer, 0));
    };
    let Some(bucket) = uav_bucket_idx(alloc) else {
        let buffer = host.uav_buffer(requested)?;
        return Some((buffer, 0));
    };
    let finished = FINISHED.load(Ordering::Acquire);
    let (budget_cap, indirect_cap) = current_uav_limits();
    let mut dropped = Vec::new();
    let hit = {
        let mut pool = SPARE_UAV.lock().unwrap_or_else(|e| e.into_inner());
        pool.take(bucket, finished, budget_cap, indirect_cap, |b| references(&b.0) == 1, &mut dropped)
    };
    drop(dropped);
    if let Some(UavBuf(buffer)) = hit {
        return Some((buffer, alloc));
    }
    let buffer = host.uav_buffer(alloc)?;
    Some((buffer, alloc))
}

/// 归还独占且处于 `COMMON` 态的列表 UAV 缓冲至 GPU fence 门控的 `SPARE_UAV` 池。
pub(super) fn give_uav(buffer: ID3D12Resource, alloc_size: u64) {
    let Some(bucket) = uav_bucket_idx(alloc_size) else {
        return;
    };
    let (budget_cap, indirect_cap) = current_uav_limits();
    if budget_cap == 0 && indirect_cap == 0 {
        trim_uav(0);
        return;
    }
    let queued = crate::queue::queued();
    let ready_at = STARTED
        .load(Ordering::Acquire)
        .saturating_add(queued)
        .saturating_add(bury_lag());
    let finished = FINISHED.load(Ordering::Acquire);
    let mut dropped = Vec::new();
    {
        let mut pool = SPARE_UAV.lock().unwrap_or_else(|e| e.into_inner());
        pool.give(UavBuf(buffer), bucket, ready_at, finished, budget_cap, indirect_cap, &mut dropped);
    }
    drop(dropped);
}

/// 立即排空或收缩 `SPARE_UAV`（`emergency_reclaim` / `shared_tight` 传 `0` 排空）。
pub(super) fn trim_uav(indirect_cap: u64) {
    let finished = FINISHED.load(Ordering::Acquire);
    let budget_cap = if indirect_cap == 0 { 0 } else { current_uav_limits().0 };
    let mut dropped = Vec::new();
    {
        let mut pool = SPARE_UAV.lock().unwrap_or_else(|e| e.into_inner());
        pool.trim(finished, budget_cap, indirect_cap, &mut dropped);
    }
    drop(dropped);
}

fn tick_uav(now: u64, finished: u64) {
    let (budget_cap, indirect_cap) = current_uav_limits();
    let interval = trim_every_ms_for(crate::residency::limited_host_ram());
    let mut dropped = Vec::new();
    {
        let mut pool = SPARE_UAV.lock().unwrap_or_else(|e| e.into_inner());
        pool.tick(now, finished, budget_cap, indirect_cap, interval, &mut dropped);
    }
    drop(dropped);
}

fn promote_uav_after_bury(finished: u64) {
    let (budget_cap, indirect_cap) = current_uav_limits();
    let mut dropped = Vec::new();
    {
        let Ok(mut pool) = SPARE_UAV.try_lock() else {
            return;
        };
        if pool.resting.is_empty() && (budget_cap > 0 || pool.ready[0].is_empty()) && (indirect_cap > 0 || pool.ready_indirect_bytes == 0) {
            return;
        }
        pool.trim(finished, budget_cap, indirect_cap, &mut dropped);
    }
    drop(dropped);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bucket_sizing_covers_256b_to_16mib_and_preserves_exact_powers() {
        assert_eq!(bucket_size(1), Some(256));
        assert_eq!(bucket_size(128), Some(256));
        assert_eq!(bucket_size(256), Some(256));
        assert_eq!(bucket_size(4 * 456), Some(2048));
        assert_eq!(bucket_size(64 << 10), Some(64 << 10));
        assert_eq!(bucket_size(4 << 20), Some(4 << 20));
        assert_eq!(bucket_size(16 << 20), Some(16 << 20));
        assert_eq!(bucket_size((16 << 20) + 1), None);

        assert_eq!(bucket_idx(256), Some(0));
        assert_eq!(bucket_idx(2048), Some(3));
        assert_eq!(bucket_idx(64 << 10), Some(SMALL_END));
        assert_eq!(bucket_idx(4 << 20), Some(14));
        assert_eq!(bucket_idx(16 << 20), Some(BUCKETS - 1));
        assert_eq!(bucket_idx(300), None);
    }

    #[test]
    fn fence_gate_blocks_reuse_until_finished_reaches_ready_at() {
        let mut pool: PoolCore<u32> = PoolCore::new();
        let mut dropped = Vec::new();
        let b4m = bucket_idx(4 << 20).unwrap();

        pool.give(101, 4 << 20, 20, 5, 64 << 20, SMALL_BUCKET_MAX_COUNT, &mut dropped);
        assert!(dropped.is_empty());
        assert_eq!(pool.resting_bytes, 4 << 20);
        assert_eq!(pool.ready_bytes, 0);

        // fence 未到 20 前禁止复用。
        assert_eq!(pool.take(b4m, 19, 64 << 20, SMALL_BUCKET_MAX_COUNT, |_| true, &mut dropped), None);
        assert_eq!(pool.resting_bytes, 4 << 20);

        // fence 到达 20 后晋升并可复用。
        assert_eq!(pool.take(b4m, 20, 64 << 20, SMALL_BUCKET_MAX_COUNT, |_| true, &mut dropped), Some(101));
        assert_eq!(pool.resting_bytes, 0);
        assert_eq!(pool.ready_bytes, 0);
    }

    #[test]
    fn non_exclusive_entry_is_discarded_instead_of_reused() {
        let mut pool: PoolCore<(u32, u32)> = PoolCore::new();
        let mut dropped = Vec::new();
        let b1k = bucket_idx(1024).unwrap();

        // 模拟一条仍有外部引用（refcount=2）的条目与一条独占条目（refcount=1）。
        pool.give((1, 1), 1024, 10, 10, 64 << 20, SMALL_BUCKET_MAX_COUNT, &mut dropped);
        pool.give((2, 2), 1024, 10, 10, 64 << 20, SMALL_BUCKET_MAX_COUNT, &mut dropped);

        let picked = pool.take(b1k, 10, 64 << 20, SMALL_BUCKET_MAX_COUNT, |&(_, refs)| refs == 1, &mut dropped);
        assert_eq!(picked, Some((1, 1)));
        assert_eq!(dropped, vec![(2, 2)]);
    }

    #[test]
    fn large_buffers_cannot_evict_small_bucket_reserve() {
        let mut pool: PoolCore<u32> = PoolCore::new();
        let mut dropped = Vec::new();
        let budget = 32 << 20; // 大桶上限 24 MiB（6 个 4 MiB），小桶保底 8 MiB

        // 放入 4 个 64 KiB 小缓冲并晋升为 ready。
        for i in 0..4 {
            pool.give(i, 64 << 10, 1, 10, budget, SMALL_BUCKET_MAX_COUNT, &mut dropped);
        }
        pool.promote(10, budget, SMALL_BUCKET_MAX_COUNT, &mut dropped);
        assert_eq!(pool.ready[SMALL_END].len(), 4);

        // 灌入 8 个 4 MiB（32 MiB）大缓冲：应仅保留 6 个（24 MiB），小桶 4 个纹丝不动。
        for i in 100..108 {
            pool.give(i, 4 << 20, 1, 10, budget, SMALL_BUCKET_MAX_COUNT, &mut dropped);
            pool.promote(10, budget, SMALL_BUCKET_MAX_COUNT, &mut dropped);
        }
        assert_eq!(pool.ready[SMALL_END].len(), 4);
        assert_eq!(pool.ready_large_bytes, 24 << 20);
        assert_eq!(dropped.len(), 2);
    }

    #[test]
    fn idle_watermark_trims_unused_entries_after_10s_and_pressure_drains_zero() {
        let mut pool: PoolCore<u32> = PoolCore::new();
        let mut dropped = Vec::new();
        let budget = 64 << 20;
        let b4m = bucket_idx(4 << 20).unwrap();

        for i in 0..4 {
            pool.give(i, 4 << 20, 1, 10, budget, SMALL_BUCKET_MAX_COUNT, &mut dropped);
        }
        // 首轮 10s：晋升 4 个后将 low 记为 4（尚不淘汰）。
        pool.tick(10_000, 10, budget, SMALL_BUCKET_MAX_COUNT, TRIM_EVERY_MS, &mut dropped);
        assert!(dropped.is_empty());
        assert_eq!(pool.ready[b4m].len(), 4);

        // 期间仅取走 1 个又还回：low 降至 3。
        let got = pool.take(b4m, 10, budget, SMALL_BUCKET_MAX_COUNT, |_| true, &mut dropped).unwrap();
        pool.give(got, 4 << 20, 10, 10, budget, SMALL_BUCKET_MAX_COUNT, &mut dropped);
        assert_eq!(pool.low[b4m], 3);

        // 满下一个 10s：淘汰 3 个全程未动的条目，仅保留 1 个热条目。
        pool.tick(20_000, 10, budget, SMALL_BUCKET_MAX_COUNT, TRIM_EVERY_MS, &mut dropped);
        assert_eq!(dropped.len(), 3);
        assert_eq!(pool.ready[b4m].len(), 1);

        // 再放一个尚未过 fence 的 resting 条目，随后触发 0 MiB 紧急排空：
        // ready 立即清零，未过 fence 的 resting 保留至 fence 完成后再释放。
        dropped.clear();
        pool.give(99, 4 << 20, 50, 10, budget, SMALL_BUCKET_MAX_COUNT, &mut dropped);
        pool.trim(10, 0, SMALL_BUCKET_MAX_COUNT, &mut dropped);
        assert_eq!(pool.ready_bytes, 0);
        assert_eq!(pool.resting_bytes, 4 << 20);
        assert_eq!(dropped.len(), 1);

        dropped.clear();
        pool.trim(50, 0, SMALL_BUCKET_MAX_COUNT, &mut dropped);
        assert_eq!(pool.resting_bytes, 0);
        assert_eq!(dropped, vec![99]);
    }

    #[test]
    fn budget_policy_respects_tight_ram_and_pressure_tiers() {
        assert_eq!(budget_for(true, false, false, false, 0, false), 0);
        assert_eq!(budget_for(false, true, false, false, 0, false), 0);
        assert_eq!(budget_for(false, false, true, false, 0, false), 0);
        assert_eq!(budget_for(false, false, false, true, 50, false), 32 << 20);
        assert_eq!(budget_for(false, false, false, false, 70, false), 32 << 20);
        assert_eq!(budget_for(false, false, false, false, 50, true), 64 << 20);
        assert_eq!(budget_for(false, false, false, false, 50, false), 384 << 20);
        assert_eq!(small_bucket_max_for(true), 64);
        assert_eq!(small_bucket_max_for(false), 256);
        assert_eq!(trim_every_ms_for(true), 10_000);
        assert_eq!(trim_every_ms_for(false), 180_000);
    }

    #[test]
    fn spare_uav_pool_gates_on_fence_reuses_buckets_and_drains_on_emergency() {
        assert_eq!(uav_bucket_size(UAV_BUDGET_SIZE), Some(UAV_BUDGET_SIZE));
        assert_eq!(uav_bucket_size(1), Some(UAV_INDIRECT_MIN));
        assert_eq!(uav_bucket_size(64 << 10), Some(64 << 10));
        assert_eq!(uav_bucket_size(192 << 10), Some(256 << 10));
        assert_eq!(uav_bucket_size(4 << 20), Some(4 << 20));
        assert_eq!(uav_bucket_size((4 << 20) + 1), None);

        assert_eq!(uav_limits_for(true, false, false, false, false), (0, 0));
        assert_eq!(uav_limits_for(false, true, false, false, false), (0, 0));
        assert_eq!(uav_limits_for(false, false, true, false, false), (0, 0));
        assert_eq!(uav_limits_for(false, false, false, false, true), (32, 2 << 20));
        assert_eq!(uav_limits_for(false, false, false, false, false), (256, 16 << 20));

        let mut pool: UavPoolCore<u32> = UavPoolCore::new();
        let mut dropped = Vec::new();
        let b_budget = uav_bucket_idx(UAV_BUDGET_SIZE).unwrap();
        let b_64k = uav_bucket_idx(64 << 10).unwrap();

        // 归还 1 个 card_budget 与 1 个 64 KiB indirect_args，未过 fence 前不可复用。
        pool.give(10, b_budget, 30, 10, 128, 8 << 20, &mut dropped);
        pool.give(20, b_64k, 30, 10, 128, 8 << 20, &mut dropped);
        assert!(dropped.is_empty());
        assert_eq!(pool.take(b_budget, 29, 128, 8 << 20, |_| true, &mut dropped), None);
        assert_eq!(pool.take(b_64k, 29, 128, 8 << 20, |_| true, &mut dropped), None);

        // fence 到达后立即复用。
        assert_eq!(pool.take(b_budget, 30, 128, 8 << 20, |_| true, &mut dropped), Some(10));
        assert_eq!(pool.take(b_64k, 30, 128, 8 << 20, |_| true, &mut dropped), Some(20));

        // 紧急态排空：已过 fence 的 ready 立即清空，未过 fence 的 resting 等过 fence 后再清。
        pool.give(30, b_budget, 30, 30, 128, 8 << 20, &mut dropped);
        pool.give(40, b_64k, 80, 30, 128, 8 << 20, &mut dropped);
        pool.trim(30, 0, 0, &mut dropped);
        assert_eq!(dropped, vec![30]);
        assert!(pool.ready[b_budget].is_empty());
        assert_eq!(pool.resting_indirect_bytes, 64 << 10);

        dropped.clear();
        pool.trim(80, 0, 0, &mut dropped);
        assert_eq!(dropped, vec![40]);
        assert_eq!(pool.resting_indirect_bytes, 0);
    }
}
