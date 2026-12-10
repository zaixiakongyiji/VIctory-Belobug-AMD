//! GPU fence 门控的 18 级分桶共享缓冲复用池（`D3D12_HEAP_TYPE_CUSTOM` / `WRITE_BACK` / `L0`）。
//!
//! 专用于短命 `Shadow`（`exact`、`loose` 4 MiB 窗口、短命 `BUFFERS` 与切区 1–32 MiB 缓冲）与
//! `HostList::budget` 的 `Host::shared_buffer` 复用，消除稳态与切区 `CreateCommittedResource + Map`
//! 引发的 `d3d[alloc]` 尖刺，同时严格遵守 GPU fence 退役保护与 16 GB RAM / `VICTORY_SEGMENT_TIGHT`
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
/// 16 GB RAM 受限主机最大池化分桶：16 MiB（维持原基线行为不变）。
const MAX_BUCKET_LIMITED: u64 = 16 << 20;
/// 充裕内存主机最大池化分桶：32 MiB（覆盖切区 16..=32 MiB 大共享缓冲复用）。
const MAX_BUCKET_ABUNDANT: u64 = 32 << 20;
/// 池表支持的最大分桶上限（供 `host.rs` `UPLOAD_POOL` 回流判界；`give` 内部仍按内存档位二次限界）。
pub(super) const MAX_BUCKET: u64 = MAX_BUCKET_ABUNDANT;
/// 2 的幂分桶总数：`2^8`（256 B）..=`2^25`（32 MiB）共 18 级。
const BUCKETS: usize = 18;
/// 小桶上限索引：`0..=8` 对应 `256 B..=64 KiB`。
const SMALL_END: usize = 8;
/// 中大桶上限索引：`9..=15` 对应 `128 KiB..=8 MiB`（核心切区 `1–8 MiB` shadow 热点段）。
const MID_LARGE_END: usize = 15;
/// 超大桶起始索引：`16..=17` 对应 `16 MiB` 与 `32 MiB`。
const HUGE_START: usize = MID_LARGE_END + 1;
/// 16 GB RAM 受限主机单个小桶最大缓存数量（9 个小桶全满亦 `< 8 MiB`）。
const SMALL_BUCKET_MAX_COUNT: usize = 64;
/// 充裕内存主机单个小桶最大缓存数量（接住 `shadow::exact` 瞬时突发，峰值 `< 32 MiB`）。
const SMALL_BUCKET_MAX_ABUNDANT: usize = 256;
/// 在总预算中为小桶（`exact` / 短命小缓冲）保底预留的基础字节数。
const SMALL_RESERVE_BYTES: u64 = 8 << 20;
/// 充裕内存档位（`budget >= 256 MiB`）为小桶保底预留的字节数。
const SMALL_RESERVE_ABUNDANT: u64 = 32 << 20;
/// 充裕内存无压力态总池预算（1024 MiB）：覆盖切区 `184–499 MB` 突发 + 16/32 MiB 大桶复用且保持严格有界。
const BUDGET_ABUNDANT: u64 = 1024 << 20;
/// 充裕内存档位 `16/32 MiB` 超大桶合计上限（256 MiB），保证至少留出 `736 MiB` 保护 `128 KiB..=8 MiB` 热点段。
const HUGE_CAP_ABUNDANT: u64 = 256 << 20;
/// 16 GB RAM 受限主机周期性空闲水位淘汰间隔（毫秒）。
const TRIM_EVERY_MS: u64 = 10_000;
/// 充裕内存主机周期性空闲水位淘汰间隔（毫秒，180 s 跨越常见过场/菜单避免回归大世界时误清零温热缓冲池）。
const TRIM_EVERY_MS_ABUNDANT: u64 = 180_000;
/// 充裕内存无压力态允许维持 `4/8 MiB` 热点分桶温热下限的最低池预算门槛（256 MiB）。
const WARM_FLOOR_BUDGET_MIN: u64 = 256 << 20;
/// 充裕内存无压力态 `4 MiB` 分桶跨越空闲水位清扫时保活的最大温热数量（64 MiB）。
const WARM_FLOOR_4M_SIZE: u64 = 4 << 20;
const WARM_FLOOR_4M_KEEP: usize = 16;
/// 充裕内存无压力态 `8 MiB` 分桶跨越空闲水位清扫时保活的最大温热数量（32 MiB）。
const WARM_FLOOR_8M_SIZE: u64 = 8 << 20;
const WARM_FLOOR_8M_KEEP: usize = 4;

/// 返回指定分桶在周期空闲水位清扫中允许保活的最小就绪数量：
/// - 16 GB RAM 受限主机（`limited_host_ram == true`）或压力预算 `< 256 MiB` 时恒为 `0`（完全保持原有全量清扫）；
/// - 充裕内存无压力态保留 `4 MiB <= 16`（64 MiB）与 `8 MiB <= 4`（32 MiB），防止菜单/暂停回归后突发重建。
#[inline]
const fn warm_floor_for_bucket(bucket: usize, limited_host_ram: bool, budget: u64) -> usize {
    if limited_host_ram || budget < WARM_FLOOR_BUDGET_MIN {
        return 0;
    }
    match MIN_BUCKET << bucket {
        WARM_FLOOR_4M_SIZE => WARM_FLOOR_4M_KEEP,
        WARM_FLOOR_8M_SIZE => WARM_FLOOR_8M_KEEP,
        _ => 0,
    }
}

/// 按主机内存规模返回允许入池的最大分桶字节数（16 GB RAM 基线维持 16 MiB，充裕内存扩至 32 MiB）。
#[inline]
pub(super) const fn max_bucket_for(limited_host_ram: bool) -> u64 {
    if limited_host_ram {
        MAX_BUCKET_LIMITED
    } else {
        MAX_BUCKET_ABUNDANT
    }
}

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

/// 按内存档位计算请求字节数对应的 2 的幂分桶大小；超过当前档位上限返回 `None`（直通原生分配）。
#[inline]
pub(super) fn bucket_size_for(requested: u64, limited_host_ram: bool) -> Option<u64> {
    if requested > max_bucket_for(limited_host_ram) {
        return None;
    }
    Some(requested.max(MIN_BUCKET).next_power_of_two())
}

/// 将精确的 2 的幂分桶大小按当前档位上限 `max_bucket` 映射为安全桶索引 `0..BUCKETS`。
#[inline]
fn bucket_idx_for(alloc_size: u64, max_bucket: u64) -> Option<usize> {
    let cap = max_bucket.min(MAX_BUCKET);
    if !(MIN_BUCKET..=cap).contains(&alloc_size) || !alloc_size.is_power_of_two() {
        return None;
    }
    let idx = (alloc_size.trailing_zeros() - MIN_BUCKET.trailing_zeros()) as usize;
    (idx < BUCKETS).then_some(idx)
}

#[inline]
const fn is_small(bucket: usize) -> bool {
    bucket <= SMALL_END
}

#[inline]
const fn is_huge(bucket: usize) -> bool {
    bucket >= HUGE_START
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
        BUDGET_ABUNDANT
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
    /// `resting` 总字节、大桶字节与超大桶（16/32 MiB）字节。
    resting_bytes: u64,
    resting_large_bytes: u64,
    resting_huge_bytes: u64,
    /// `ready` 总字节、大桶字节与超大桶（16/32 MiB）字节。
    ready_bytes: u64,
    ready_large_bytes: u64,
    ready_huge_bytes: u64,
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
            resting_huge_bytes: 0,
            ready_bytes: 0,
            ready_large_bytes: 0,
            ready_huge_bytes: 0,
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
    fn huge_bytes(&self) -> u64 {
        self.resting_huge_bytes.saturating_add(self.ready_huge_bytes)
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

    /// 超大桶（`16/32 MiB`）联合上限：充裕内存档限为 `256 MiB` 保护 `1–8 MiB` 热点段；16 GB 档与 `large_cap` 一致。
    #[inline]
    fn huge_cap(budget: u64) -> u64 {
        let large_cap = Self::large_cap(budget);
        if budget >= (256 << 20) {
            HUGE_CAP_ABUNDANT.min(large_cap)
        } else {
            large_cap
        }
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
        if is_huge(bucket) {
            self.ready_huge_bytes = self.ready_huge_bytes.saturating_sub(size);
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
        if is_huge(bucket) {
            self.ready_huge_bytes = self.ready_huge_bytes.saturating_sub(size);
        }
        self.low[bucket] = self.low[bucket].min(self.ready[bucket].len());
        Some(item)
    }

    /// 将 `ready_at <= finished` 的退役条目晋升到 `ready`，超预算或超小桶上限的直接移入 `dropped`。
    fn promote(&mut self, finished: u64, budget: u64, small_max: usize, dropped: &mut Vec<T>) {
        let large_cap = Self::large_cap(budget);
        let huge_cap = Self::huge_cap(budget);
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
            if is_huge(entry.bucket) {
                self.resting_huge_bytes = self.resting_huge_bytes.saturating_sub(entry.size);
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
            } else if is_huge(entry.bucket) {
                if self.huge_bytes().saturating_add(entry.size) > huge_cap
                    || self.large_bytes().saturating_add(entry.size) > large_cap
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
            if is_huge(entry.bucket) {
                self.ready_huge_bytes = self.ready_huge_bytes.saturating_add(entry.size);
            }
        }
    }

    /// 优先淘汰超大/大桶 `ready`（从大到小），必要时再淘汰小桶，将池占用压至目标预算以内。
    fn enforce_budget(&mut self, budget: u64, dropped: &mut Vec<T>) {
        if budget == 0 {
            for b in 0..BUCKETS {
                dropped.append(&mut self.ready[b]);
                self.low[b] = 0;
            }
            self.ready_bytes = 0;
            self.ready_large_bytes = 0;
            self.ready_huge_bytes = 0;
            return;
        }
        let huge_cap = Self::huge_cap(budget);
        // 先收敛 16/32 MiB 超大桶，保护 1–8 MiB 热点中大桶余量。
        while self.huge_bytes() > huge_cap {
            let Some(b) = (HUGE_START..BUCKETS).rev().find(|&i| !self.ready[i].is_empty()) else {
                break;
            };
            if let Some(item) = self.pop_ready_oldest(b) {
                dropped.push(item);
            }
        }
        let large_cap = Self::large_cap(budget);
        // 再收敛全部大桶占用，确保不挤占小桶保底空间。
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
        if bucket >= BUCKETS {
            return None;
        }
        self.promote(finished, budget, small_max, dropped);
        while let Some(item) = self.pop_ready_newest(bucket) {
            if is_exclusive(&item) {
                return Some(item);
            }
            dropped.push(item);
        }
        None
    }

    /// 归还前校验档位、预算、小桶上限与超大桶护栏并腾挪必要旧 `ready` 条目；
    /// 通过返回 `Some((bucket, item))`，拒收则推入 `dropped` 并返回 `None`。
    #[allow(clippy::too_many_arguments)]
    fn prepare_give(
        &mut self,
        item: T,
        size: u64,
        finished: u64,
        budget: u64,
        small_max: usize,
        max_bucket: u64,
        dropped: &mut Vec<T>,
    ) -> Option<(usize, T)> {
        let Some(bucket) = bucket_idx_for(size, max_bucket) else {
            dropped.push(item);
            return None;
        };
        self.promote(finished, budget, small_max, dropped);
        if budget == 0 {
            self.enforce_budget(0, dropped);
            dropped.push(item);
            return None;
        }
        if is_small(bucket) {
            if self.resting_bytes.saturating_add(size) > budget {
                dropped.push(item);
                return None;
            }
            while self.resting_count[bucket] + self.ready[bucket].len() >= small_max {
                if let Some(old) = self.pop_ready_oldest(bucket) {
                    dropped.push(old);
                } else {
                    dropped.push(item);
                    return None;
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
                    return None;
                };
                if let Some(old) = self.pop_ready_oldest(b) {
                    dropped.push(old);
                }
            }
        } else if is_huge(bucket) {
            let huge_cap = Self::huge_cap(budget);
            let large_cap = Self::large_cap(budget);
            let small_ready = self.ready_bytes.saturating_sub(self.ready_large_bytes);
            if self.resting_huge_bytes.saturating_add(size) > huge_cap
                || self.resting_large_bytes.saturating_add(size) > large_cap
                || self.resting_bytes.saturating_add(small_ready).saturating_add(size) > budget
            {
                dropped.push(item);
                return None;
            }
            // 超大桶上限仅淘汰旧的超大桶，绝不挤占 1–8 MiB 热点中大桶。
            while self.huge_bytes().saturating_add(size) > huge_cap {
                let Some(b) = (HUGE_START..BUCKETS).rev().find(|&i| !self.ready[i].is_empty()) else {
                    dropped.push(item);
                    return None;
                };
                if let Some(old) = self.pop_ready_oldest(b) {
                    dropped.push(old);
                }
            }
            while self.large_bytes().saturating_add(size) > large_cap
                || self.total_bytes().saturating_add(size) > budget
            {
                let Some(b) = (SMALL_END + 1..BUCKETS).rev().find(|&i| !self.ready[i].is_empty()) else {
                    dropped.push(item);
                    return None;
                };
                if let Some(old) = self.pop_ready_oldest(b) {
                    dropped.push(old);
                }
            }
        } else {
            let large_cap = Self::large_cap(budget);
            let small_ready = self.ready_bytes.saturating_sub(self.ready_large_bytes);
            if self.resting_large_bytes.saturating_add(size) > large_cap
                || self.resting_bytes.saturating_add(small_ready).saturating_add(size) > budget
            {
                dropped.push(item);
                return None;
            }
            while self.large_bytes().saturating_add(size) > large_cap
                || self.total_bytes().saturating_add(size) > budget
            {
                let Some(b) = (SMALL_END + 1..BUCKETS).rev().find(|&i| !self.ready[i].is_empty()) else {
                    dropped.push(item);
                    return None;
                };
                if let Some(old) = self.pop_ready_oldest(b) {
                    dropped.push(old);
                }
            }
        }
        Some((bucket, item))
    }

    /// 将条目归还至 `resting` 退役队列；若超出档位上限/压力/容量上限则淘汰旧 `ready` 或拒绝入池。
    #[allow(clippy::too_many_arguments)]
    fn give(
        &mut self,
        item: T,
        size: u64,
        ready_at: u64,
        finished: u64,
        budget: u64,
        small_max: usize,
        max_bucket: u64,
        dropped: &mut Vec<T>,
    ) {
        let Some((bucket, item)) =
            self.prepare_give(item, size, finished, budget, small_max, max_bucket, dropped)
        else {
            return;
        };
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
        if is_huge(bucket) {
            self.resting_huge_bytes = self.resting_huge_bytes.saturating_add(size);
        }
    }

    /// 将已确认完成 GPU fence 的独占条目直接放回 `ready` 立即可用（绕过 `resting` 与 `last_ready_at`），
    /// 完整遵守双内存档位预算、`small_max` 与 `HUGE_CAP` 护栏。
    #[allow(clippy::too_many_arguments)]
    fn give_ready(
        &mut self,
        item: T,
        size: u64,
        finished: u64,
        budget: u64,
        small_max: usize,
        max_bucket: u64,
        dropped: &mut Vec<T>,
    ) {
        let Some((bucket, item)) =
            self.prepare_give(item, size, finished, budget, small_max, max_bucket, dropped)
        else {
            return;
        };
        self.ready[bucket].push(item);
        self.ready_bytes = self.ready_bytes.saturating_add(size);
        if !is_small(bucket) {
            self.ready_large_bytes = self.ready_large_bytes.saturating_add(size);
        }
        if is_huge(bucket) {
            self.ready_huge_bytes = self.ready_huge_bytes.saturating_add(size);
        }
    }

    /// 立即按给定预算收缩池（不提前释放尚未过 GPU fence 的 `resting` 条目）。
    fn trim(&mut self, finished: u64, budget: u64, small_max: usize, dropped: &mut Vec<T>) {
        self.promote(finished, budget, small_max, dropped);
        self.enforce_budget(budget, dropped);
    }

    /// 每秒清扫钩子（默认按受限主机语义，无温热下限；供既有单测沿用）。
    #[cfg(test)]
    fn tick(
        &mut self,
        now: u64,
        finished: u64,
        budget: u64,
        small_max: usize,
        trim_every_ms: u64,
        dropped: &mut Vec<T>,
    ) {
        self.tick_with_warm(now, finished, budget, small_max, trim_every_ms, true, dropped);
    }

    /// 每秒清扫钩子：推进 fence 晋升、执行压力预算，并按 `trim_every_ms` 淘汰整窗未被取用的空闲水位。
    /// 当 `!limited_host_ram && budget >= WARM_FLOOR_BUDGET_MIN` 时，为 `4 MiB`/`8 MiB` 热点分桶维持温热下限；
    /// 一旦进入受限内存或压力收缩态，立即按 0 下限与 `enforce_budget` 全量排空。
    #[allow(clippy::too_many_arguments)]
    fn tick_with_warm(
        &mut self,
        now: u64,
        finished: u64,
        budget: u64,
        small_max: usize,
        trim_every_ms: u64,
        limited_host_ram: bool,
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
            let floor = warm_floor_for_bucket(b, limited_host_ram, budget);
            let max_drop = self.ready[b].len().saturating_sub(floor);
            let idle = self.low[b].min(max_drop);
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
    let limited = crate::residency::limited_host_ram();
    let max_bucket = max_bucket_for(limited);
    let Some(alloc) = bucket_size_for(requested, limited) else {
        let (buffer, data) = host.shared_buffer(requested)?;
        return Some((buffer, data, 0));
    };
    let Some(bucket) = bucket_idx_for(alloc, max_bucket) else {
        let (buffer, data) = host.shared_buffer(requested)?;
        return Some((buffer, data, 0));
    };
    let finished = FINISHED.load(Ordering::Acquire);
    let budget = shared_pool_budget();
    let small_max = small_bucket_max_for(limited);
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
    let limited = crate::residency::limited_host_ram();
    let max_bucket = max_bucket_for(limited);
    if alloc_size == 0 || data.is_null() || bucket_idx_for(alloc_size, max_bucket).is_none() {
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
    let small_max = small_bucket_max_for(limited);
    let entry = SharedBuf {
        buffer,
        data: data as usize,
        size: alloc_size,
    };
    let mut dropped = Vec::new();
    {
        let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        pool.give(entry, alloc_size, ready_at, finished, budget, small_max, max_bucket, &mut dropped);
    }
    drop(dropped);
}

/// 归还已确认过 GPU fence（来自已落地退役 `HostList`）的独占共享缓冲，直接进入就绪复用态免 `bury_lag`。
pub(super) fn give_ready(buffer: ID3D12Resource, data: *mut u8, alloc_size: u64) {
    let limited = crate::residency::limited_host_ram();
    let max_bucket = max_bucket_for(limited);
    if alloc_size == 0 || data.is_null() || bucket_idx_for(alloc_size, max_bucket).is_none() {
        return;
    }
    let budget = shared_pool_budget();
    if budget == 0 {
        trim(0);
        return;
    }
    let finished = FINISHED.load(Ordering::Acquire);
    let small_max = small_bucket_max_for(limited);
    let entry = SharedBuf {
        buffer,
        data: data as usize,
        size: alloc_size,
    };
    let mut dropped = Vec::new();
    {
        let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        pool.give_ready(entry, alloc_size, finished, budget, small_max, max_bucket, &mut dropped);
    }
    drop(dropped);
}

/// 延迟回池 RAII 包装：当 `Shadow::drop` 时因 `list.keep`/描述符槽位仍在 `RETIRED` 队列中
/// 导致 `references(&buffer) > 1`，挂入 `RETIRED` 尾分片等待 `bury_lag` 次提交后再析构；
/// 若析构时已降为独占（`references == 1`）则经 [`give_ready`] 直接归还 `ready` 桶，
/// 若仍被外部持有则安全放弃并直接释放，绝不递归重入 `RETIRED`。
pub(super) struct DeferredSharedReturn {
    buffer: Option<ID3D12Resource>,
    data: usize,
    alloc_size: u64,
}

// SAFETY: D3D12 资源为自由线程安全；持久映射指针随 `buffer` 生命周期有效，仅在独占回池后由新持有者读写。
unsafe impl Send for DeferredSharedReturn {}

impl DeferredSharedReturn {
    /// 仅当 `alloc_size` 在当前内存档位可池化分桶内且当前预算非零时构造守卫；否则返回 `None` 直接释放。
    pub(super) fn new(buffer: ID3D12Resource, data: *mut u8, alloc_size: u64) -> Option<Self> {
        let limited = crate::residency::limited_host_ram();
        let max_bucket = max_bucket_for(limited);
        if alloc_size == 0
            || data.is_null()
            || bucket_idx_for(alloc_size, max_bucket).is_none()
            || shared_pool_budget() == 0
        {
            return None;
        }
        Some(Self {
            buffer: Some(buffer),
            data: data as usize,
            alloc_size,
        })
    }
}

impl Drop for DeferredSharedReturn {
    fn drop(&mut self) {
        if let Some(buffer) = self.buffer.take()
            && self.alloc_size > 0
            && self.data != 0
            && references(&buffer) == 1
        {
            give_ready(buffer, self.data as *mut u8, self.alloc_size);
        }
    }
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
        pool.tick_with_warm(now, finished, budget, small_max, interval, limited, &mut dropped);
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

    fn prepare_give(
        &mut self,
        item: T,
        bucket: usize,
        finished: u64,
        budget_cap: usize,
        indirect_cap: u64,
        dropped: &mut Vec<T>,
    ) -> Option<T> {
        if bucket >= UAV_BUCKETS {
            dropped.push(item);
            return None;
        }
        self.promote(finished, budget_cap, indirect_cap, dropped);
        if bucket == 0 {
            if budget_cap == 0 {
                self.enforce(0, indirect_cap, dropped);
                dropped.push(item);
                return None;
            }
            while self.resting_budget_count + self.ready[0].len() >= budget_cap {
                if let Some(old) = self.pop_ready_oldest(0) {
                    dropped.push(old);
                } else {
                    dropped.push(item);
                    return None;
                }
            }
        } else {
            let sz = uav_physical_bytes(bucket);
            if indirect_cap < sz {
                self.enforce(budget_cap, indirect_cap, dropped);
                dropped.push(item);
                return None;
            }
            while self
                .resting_indirect_bytes
                .saturating_add(self.ready_indirect_bytes)
                .saturating_add(sz)
                > indirect_cap
            {
                let Some(b) = (1..UAV_BUCKETS).rev().find(|&i| !self.ready[i].is_empty()) else {
                    dropped.push(item);
                    return None;
                };
                if let Some(old) = self.pop_ready_oldest(b) {
                    dropped.push(old);
                }
            }
        }
        Some(item)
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
        let Some(item) = self.prepare_give(item, bucket, finished, budget_cap, indirect_cap, dropped) else {
            return;
        };
        if bucket == 0 {
            self.resting_budget_count += 1;
        } else {
            self.resting_indirect_bytes = self.resting_indirect_bytes.saturating_add(uav_physical_bytes(bucket));
        }
        let stamped = ready_at.max(self.last_ready_at);
        self.last_ready_at = stamped;
        self.resting.push_back(UavResting {
            ready_at: stamped,
            bucket,
            item,
        });
    }

    /// 将已确认完成 GPU fence 且处于 `COMMON` 态的 UAV 条目直接放回 `ready` 立即可用（绕过 `resting`）。
    fn give_ready(
        &mut self,
        item: T,
        bucket: usize,
        finished: u64,
        budget_cap: usize,
        indirect_cap: u64,
        dropped: &mut Vec<T>,
    ) {
        let Some(item) = self.prepare_give(item, bucket, finished, budget_cap, indirect_cap, dropped) else {
            return;
        };
        self.ready[bucket].push(item);
        if bucket > 0 {
            self.ready_indirect_bytes = self.ready_indirect_bytes.saturating_add(uav_physical_bytes(bucket));
        }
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

/// 归还已确认过 GPU fence（来自已落地退役 `HostList`）且处于 `COMMON` 态的独占 UAV 缓冲，直接进入就绪复用态。
pub(super) fn give_uav_ready(buffer: ID3D12Resource, alloc_size: u64) {
    let Some(bucket) = uav_bucket_idx(alloc_size) else {
        return;
    };
    let (budget_cap, indirect_cap) = current_uav_limits();
    if budget_cap == 0 && indirect_cap == 0 {
        trim_uav(0);
        return;
    }
    let finished = FINISHED.load(Ordering::Acquire);
    let mut dropped = Vec::new();
    {
        let mut pool = SPARE_UAV.lock().unwrap_or_else(|e| e.into_inner());
        pool.give_ready(UavBuf(buffer), bucket, finished, budget_cap, indirect_cap, &mut dropped);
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
    fn bucket_sizing_scales_16mib_limited_and_32mib_abundant_without_oob() {
        // 16 GB RAM 受限档严格维持 256 B..=16 MiB，超出即返回 None。
        assert_eq!(max_bucket_for(true), 16 << 20);
        assert_eq!(bucket_size_for(1, true), Some(256));
        assert_eq!(bucket_size_for(128, true), Some(256));
        assert_eq!(bucket_size_for(256, true), Some(256));
        assert_eq!(bucket_size_for(4 * 456, true), Some(2048));
        assert_eq!(bucket_size_for(64 << 10, true), Some(64 << 10));
        assert_eq!(bucket_size_for(4 << 20, true), Some(4 << 20));
        assert_eq!(bucket_size_for(16 << 20, true), Some(16 << 20));
        assert_eq!(bucket_size_for((16 << 20) + 1, true), None);
        assert_eq!(bucket_size_for(32 << 20, true), None);

        // 充裕内存档扩展至 32 MiB，16 MiB+1..=32 MiB 落入 32 MiB 桶，超过 32 MiB 直通。
        assert_eq!(max_bucket_for(false), 32 << 20);
        assert_eq!(bucket_size_for(16 << 20, false), Some(16 << 20));
        assert_eq!(bucket_size_for((16 << 20) + 1, false), Some(32 << 20));
        assert_eq!(bucket_size_for(24 << 20, false), Some(32 << 20));
        assert_eq!(bucket_size_for(32 << 20, false), Some(32 << 20));
        assert_eq!(bucket_size_for((32 << 20) + 1, false), None);

        // 桶索引严格零越界（含两档边界与非法超大上限）。
        assert_eq!(bucket_idx_for(256, MAX_BUCKET_LIMITED), Some(0));
        assert_eq!(bucket_idx_for(2048, MAX_BUCKET_LIMITED), Some(3));
        assert_eq!(bucket_idx_for(64 << 10, MAX_BUCKET_LIMITED), Some(SMALL_END));
        assert_eq!(bucket_idx_for(4 << 20, MAX_BUCKET_LIMITED), Some(14));
        assert_eq!(bucket_idx_for(8 << 20, MAX_BUCKET_LIMITED), Some(MID_LARGE_END));
        assert_eq!(bucket_idx_for(16 << 20, MAX_BUCKET_LIMITED), Some(HUGE_START));
        assert_eq!(bucket_idx_for(32 << 20, MAX_BUCKET_LIMITED), None);
        assert_eq!(bucket_idx_for(32 << 20, MAX_BUCKET_ABUNDANT), Some(BUCKETS - 1));
        assert_eq!(bucket_idx_for(64 << 20, u64::MAX), None);
        assert_eq!(bucket_idx_for(300, MAX_BUCKET_ABUNDANT), None);
        assert_eq!(PoolCore::<u32>::bucket_bytes(BUCKETS - 1), MAX_BUCKET_ABUNDANT);
    }

    #[test]
    fn fence_gate_blocks_reuse_until_finished_reaches_ready_at() {
        let mut pool: PoolCore<u32> = PoolCore::new();
        let mut dropped = Vec::new();
        let b4m = bucket_idx_for(4 << 20, MAX_BUCKET_LIMITED).unwrap();

        pool.give(101, 4 << 20, 20, 5, 64 << 20, SMALL_BUCKET_MAX_COUNT, MAX_BUCKET_LIMITED, &mut dropped);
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
        let b1k = bucket_idx_for(1024, MAX_BUCKET_LIMITED).unwrap();

        // 模拟一条仍有外部引用（refcount=2）的条目与一条独占条目（refcount=1）。
        pool.give((1, 1), 1024, 10, 10, 64 << 20, SMALL_BUCKET_MAX_COUNT, MAX_BUCKET_LIMITED, &mut dropped);
        pool.give((2, 2), 1024, 10, 10, 64 << 20, SMALL_BUCKET_MAX_COUNT, MAX_BUCKET_LIMITED, &mut dropped);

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
            pool.give(i, 64 << 10, 1, 10, budget, SMALL_BUCKET_MAX_COUNT, MAX_BUCKET_LIMITED, &mut dropped);
        }
        pool.promote(10, budget, SMALL_BUCKET_MAX_COUNT, &mut dropped);
        assert_eq!(pool.ready[SMALL_END].len(), 4);

        // 灌入 8 个 4 MiB（32 MiB）大缓冲：应仅保留 6 个（24 MiB），小桶 4 个纹丝不动。
        for i in 100..108 {
            pool.give(i, 4 << 20, 1, 10, budget, SMALL_BUCKET_MAX_COUNT, MAX_BUCKET_LIMITED, &mut dropped);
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
        let b4m = bucket_idx_for(4 << 20, MAX_BUCKET_LIMITED).unwrap();

        for i in 0..4 {
            pool.give(i, 4 << 20, 1, 10, budget, SMALL_BUCKET_MAX_COUNT, MAX_BUCKET_LIMITED, &mut dropped);
        }
        // 首轮 10s：晋升 4 个后将 low 记为 4（尚不淘汰）。
        pool.tick(10_000, 10, budget, SMALL_BUCKET_MAX_COUNT, TRIM_EVERY_MS, &mut dropped);
        assert!(dropped.is_empty());
        assert_eq!(pool.ready[b4m].len(), 4);

        // 期间仅取走 1 个又还回：low 降至 3。
        let got = pool.take(b4m, 10, budget, SMALL_BUCKET_MAX_COUNT, |_| true, &mut dropped).unwrap();
        pool.give(got, 4 << 20, 10, 10, budget, SMALL_BUCKET_MAX_COUNT, MAX_BUCKET_LIMITED, &mut dropped);
        assert_eq!(pool.low[b4m], 3);

        // 满下一个 10s：淘汰 3 个全程未动的条目，仅保留 1 个热条目。
        pool.tick(20_000, 10, budget, SMALL_BUCKET_MAX_COUNT, TRIM_EVERY_MS, &mut dropped);
        assert_eq!(dropped.len(), 3);
        assert_eq!(pool.ready[b4m].len(), 1);

        // 再放一个尚未过 fence 的 resting 条目，随后触发 0 MiB 紧急排空：
        // ready 立即清零，未过 fence 的 resting 保留至 fence 完成后再释放。
        dropped.clear();
        pool.give(99, 4 << 20, 50, 10, budget, SMALL_BUCKET_MAX_COUNT, MAX_BUCKET_LIMITED, &mut dropped);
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
        assert_eq!(BUDGET_ABUNDANT, 1024 << 20);
        assert_eq!(HUGE_CAP_ABUNDANT, 256 << 20);
        assert_eq!(PoolCore::<u32>::large_cap(BUDGET_ABUNDANT), 992 << 20);
        assert_eq!(PoolCore::<u32>::huge_cap(BUDGET_ABUNDANT), 256 << 20);
        assert_eq!(
            PoolCore::<u32>::large_cap(BUDGET_ABUNDANT) - PoolCore::<u32>::huge_cap(BUDGET_ABUNDANT),
            736 << 20
        );
        assert_eq!(budget_for(true, false, false, false, 0, false), 0);
        assert_eq!(budget_for(false, true, false, false, 0, false), 0);
        assert_eq!(budget_for(false, false, true, false, 0, false), 0);
        assert_eq!(budget_for(false, false, false, true, 50, false), 32 << 20);
        assert_eq!(budget_for(false, false, false, false, 70, false), 32 << 20);
        assert_eq!(budget_for(false, false, false, false, 50, true), 64 << 20);
        assert_eq!(budget_for(false, false, false, false, 50, false), BUDGET_ABUNDANT);
        assert_eq!(max_bucket_for(true), 16 << 20);
        assert_eq!(max_bucket_for(false), 32 << 20);
        assert_eq!(small_bucket_max_for(true), 64);
        assert_eq!(small_bucket_max_for(false), 256);
        assert_eq!(trim_every_ms_for(true), 10_000);
        assert_eq!(trim_every_ms_for(false), 180_000);
    }

    #[test]
    fn abundant_tier_reuses_32mib_protects_mid_large_bursts_and_trims_cleanly() {
        let mut pool: PoolCore<u32> = PoolCore::new();
        let mut dropped = Vec::new();
        let budget = BUDGET_ABUNDANT;
        let b4m = bucket_idx_for(4 << 20, MAX_BUCKET_ABUNDANT).unwrap();
        let b8m = bucket_idx_for(8 << 20, MAX_BUCKET_ABUNDANT).unwrap();
        let b32m = bucket_idx_for(32 << 20, MAX_BUCKET_ABUNDANT).unwrap();

        // 1. 16 GB 受限档拒绝 32 MiB 入池（直接落入 dropped，不进入 resting）。
        pool.give(1, 32 << 20, 10, 5, 64 << 20, SMALL_BUCKET_MAX_COUNT, MAX_BUCKET_LIMITED, &mut dropped);
        assert_eq!(dropped, vec![1]);
        assert_eq!(pool.total_bytes(), 0);
        dropped.clear();

        // 2. 充裕内存档允许 32 MiB 经 GPU fence 门控后复用。
        pool.give(2, 32 << 20, 20, 5, budget, SMALL_BUCKET_MAX_ABUNDANT, MAX_BUCKET_ABUNDANT, &mut dropped);
        assert!(dropped.is_empty());
        assert_eq!(pool.resting_huge_bytes, 32 << 20);
        assert_eq!(pool.take(b32m, 19, budget, SMALL_BUCKET_MAX_ABUNDANT, |_| true, &mut dropped), None);
        assert_eq!(pool.take(b32m, 20, budget, SMALL_BUCKET_MAX_ABUNDANT, |_| true, &mut dropped), Some(2));
        assert_eq!(pool.huge_bytes(), 0);
        assert_eq!(pool.take(BUCKETS, 20, budget, SMALL_BUCKET_MAX_ABUNDANT, |_| true, &mut dropped), None);

        // 3. 写入 92 个 4 MiB（368 MiB）+ 46 个 8 MiB（368 MiB）= 736 MiB 切区热点中大桶并晋升。
        for i in 0..92u32 {
            pool.give(100 + i, 4 << 20, 20, 20, budget, SMALL_BUCKET_MAX_ABUNDANT, MAX_BUCKET_ABUNDANT, &mut dropped);
        }
        for i in 0..46u32 {
            pool.give(200 + i, 8 << 20, 20, 20, budget, SMALL_BUCKET_MAX_ABUNDANT, MAX_BUCKET_ABUNDANT, &mut dropped);
        }
        pool.promote(20, budget, SMALL_BUCKET_MAX_ABUNDANT, &mut dropped);
        assert!(dropped.is_empty());
        assert_eq!(pool.ready[b4m].len(), 92);
        assert_eq!(pool.ready[b8m].len(), 46);
        assert_eq!(pool.ready_large_bytes, 736 << 20);

        // 4. 连续灌入 10 个 32 MiB（320 MiB > HUGE_CAP_ABUNDANT 256 MiB）：
        // 超大桶严格受限于 8 个（256 MiB），只淘汰最老的 2 个 32 MiB，绝不挤占 736 MiB 的 4/8 MiB 热点桶。
        for i in 0..10u32 {
            pool.give(300 + i, 32 << 20, 20, 20, budget, SMALL_BUCKET_MAX_ABUNDANT, MAX_BUCKET_ABUNDANT, &mut dropped);
            pool.promote(20, budget, SMALL_BUCKET_MAX_ABUNDANT, &mut dropped);
        }
        assert_eq!(dropped, vec![300, 301]);
        assert_eq!(pool.ready[b32m].len(), 8);
        assert_eq!(pool.ready_huge_bytes, HUGE_CAP_ABUNDANT);
        assert_eq!(pool.ready[b4m].len(), 92);
        assert_eq!(pool.ready[b8m].len(), 46);
        assert_eq!(pool.ready_large_bytes, 992 << 20);

        // 5. 压力收缩至 32 MiB（large_cap = 24 MiB）：立即清掉全部 32 MiB 条目，且后续 32 MiB 归还不会误逐已有 4 MiB。
        dropped.clear();
        pool.trim(20, 32 << 20, SMALL_BUCKET_MAX_ABUNDANT, &mut dropped);
        assert_eq!(pool.ready_huge_bytes, 0);
        assert!(pool.ready_large_bytes <= 24 << 20);
        let kept_4m = pool.ready[b4m].len();
        assert!(kept_4m > 0);
        dropped.clear();
        pool.give(400, 32 << 20, 25, 20, 32 << 20, SMALL_BUCKET_MAX_ABUNDANT, MAX_BUCKET_ABUNDANT, &mut dropped);
        assert_eq!(dropped, vec![400]);
        assert_eq!(pool.ready[b4m].len(), kept_4m);

        // 6. 充裕内存 180 s 空闲水位回收：两轮 tick 后彻底清零未取用的 32 MiB 与 4 MiB 条目，防无限膨胀。
        dropped.clear();
        pool.give(500, 32 << 20, 20, 20, budget, SMALL_BUCKET_MAX_ABUNDANT, MAX_BUCKET_ABUNDANT, &mut dropped);
        pool.tick(TRIM_EVERY_MS_ABUNDANT, 20, budget, SMALL_BUCKET_MAX_ABUNDANT, TRIM_EVERY_MS_ABUNDANT, &mut dropped);
        assert_eq!(pool.ready[b32m].len(), 1);
        pool.tick(
            TRIM_EVERY_MS_ABUNDANT * 2,
            20,
            budget,
            SMALL_BUCKET_MAX_ABUNDANT,
            TRIM_EVERY_MS_ABUNDANT,
            &mut dropped,
        );
        assert_eq!(pool.ready_huge_bytes, 0);
        assert_eq!(pool.ready_large_bytes, 0);
        assert_eq!(pool.ready_bytes, 0);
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

    #[test]
    fn give_ready_and_give_uav_ready_reuse_immediately_and_converge_under_pressure() {
        // 1. `PoolCore::give_ready`：即使存在未过 fence（ready_at=100）的在飞 `resting` 条目，
        //    已落地列表归还的缓冲也立即可取，不受 `last_ready_at=100` 阻塞，且不提前释放旧 `resting`。
        let mut pool: PoolCore<u32> = PoolCore::new();
        let mut dropped = Vec::new();
        let b256 = bucket_idx_for(256, MAX_BUCKET_ABUNDANT).unwrap();
        let b32m = bucket_idx_for(32 << 20, MAX_BUCKET_ABUNDANT).unwrap();
        let budget = BUDGET_ABUNDANT;

        pool.give(1, 256, 100, 10, budget, SMALL_BUCKET_MAX_ABUNDANT, MAX_BUCKET_ABUNDANT, &mut dropped);
        assert_eq!(pool.last_ready_at, 100);
        pool.give_ready(2, 256, 10, budget, SMALL_BUCKET_MAX_ABUNDANT, MAX_BUCKET_ABUNDANT, &mut dropped);
        assert!(dropped.is_empty());
        assert_eq!(pool.take(b256, 10, budget, SMALL_BUCKET_MAX_ABUNDANT, |_| true, &mut dropped), Some(2));
        // 在飞条目 1 仍严格受 fence 门控直到 finished == 100。
        assert_eq!(pool.take(b256, 99, budget, SMALL_BUCKET_MAX_ABUNDANT, |_| true, &mut dropped), None);
        assert_eq!(pool.take(b256, 100, budget, SMALL_BUCKET_MAX_ABUNDANT, |_| true, &mut dropped), Some(1));

        // 16 GB 档拒绝 32 MiB，超大桶护栏与压力 budget=0 立即收敛。
        pool.give_ready(3, 32 << 20, 100, 64 << 20, SMALL_BUCKET_MAX_COUNT, MAX_BUCKET_LIMITED, &mut dropped);
        assert_eq!(dropped, vec![3]);
        dropped.clear();
        for i in 0..9u32 {
            pool.give_ready(10 + i, 32 << 20, 100, budget, SMALL_BUCKET_MAX_ABUNDANT, MAX_BUCKET_ABUNDANT, &mut dropped);
        }
        assert_eq!(dropped, vec![10]);
        assert_eq!(pool.ready[b32m].len(), 8);
        assert_eq!(pool.ready_huge_bytes, HUGE_CAP_ABUNDANT);
        dropped.clear();
        pool.give_ready(99, 256, 100, 0, SMALL_BUCKET_MAX_ABUNDANT, MAX_BUCKET_ABUNDANT, &mut dropped);
        assert!(dropped.contains(&99));
        assert_eq!(pool.ready_bytes, 0);
        assert_eq!(pool.ready_huge_bytes, 0);

        // 2. `UavPoolCore::give_ready`：card_budget 与 indirect_args 免 bury_lag 立即可取，受压归零即清。
        let mut uav: UavPoolCore<u32> = UavPoolCore::new();
        dropped.clear();
        let b_budget = uav_bucket_idx(UAV_BUDGET_SIZE).unwrap();
        let b_64k = uav_bucket_idx(64 << 10).unwrap();

        uav.give(101, b_budget, 100, 10, 256, 16 << 20, &mut dropped);
        uav.give(102, b_64k, 100, 10, 256, 16 << 20, &mut dropped);
        uav.give_ready(201, b_budget, 10, 256, 16 << 20, &mut dropped);
        uav.give_ready(202, b_64k, 10, 256, 16 << 20, &mut dropped);
        assert!(dropped.is_empty());
        assert_eq!(uav.take(b_budget, 10, 256, 16 << 20, |_| true, &mut dropped), Some(201));
        assert_eq!(uav.take(b_64k, 10, 256, 16 << 20, |_| true, &mut dropped), Some(202));
        // 旧 resting 条目仍在 fence 保护中，不得提前取出。
        assert_eq!(uav.take(b_budget, 99, 256, 16 << 20, |_| true, &mut dropped), None);
        assert_eq!(uav.take(b_64k, 99, 256, 16 << 20, |_| true, &mut dropped), None);
        assert_eq!(uav.take(b_budget, 100, 256, 16 << 20, |_| true, &mut dropped), Some(101));
        assert_eq!(uav.take(b_64k, 100, 256, 16 << 20, |_| true, &mut dropped), Some(102));

        // 紧急压力 `(0, 0)` 下 `give_ready` 立即拒收并排空既有 ready。
        uav.give_ready(301, b_budget, 100, 256, 16 << 20, &mut dropped);
        uav.give_ready(302, b_64k, 100, 256, 16 << 20, &mut dropped);
        assert_eq!(uav.ready[b_budget].len(), 1);
        assert_eq!(uav.ready_indirect_bytes, 64 << 10);
        uav.give_ready(303, b_budget, 100, 0, 0, &mut dropped);
        assert!(dropped.contains(&301) && dropped.contains(&302) && dropped.contains(&303));
        assert!(uav.ready[b_budget].is_empty());
        assert_eq!(uav.ready_indirect_bytes, 0);
    }

    #[test]
    fn deferred_shared_return_reuses_after_external_drop_and_abandons_when_still_referenced() {
        const TEST_SIZE: u64 = 16 << 10;
        let Some(host) = crate::host::host() else {
            return;
        };
        if shared_pool_budget() == 0 {
            return;
        }
        let max_bucket = max_bucket_for(crate::residency::limited_host_ram());
        let bucket = bucket_idx_for(TEST_SIZE, max_bucket).unwrap();

        // 1. 非法尺寸/空指针/超上限分桶直接返回 `None`（不进 `RETIRED` 队列）。
        let (buf_chk, data_chk) = host.shared_buffer(TEST_SIZE).unwrap();
        assert!(DeferredSharedReturn::new(buf_chk.clone(), std::ptr::null_mut(), TEST_SIZE).is_none());
        assert!(DeferredSharedReturn::new(buf_chk.clone(), data_chk, 0).is_none());
        assert!(DeferredSharedReturn::new(buf_chk.clone(), data_chk, 64 << 20).is_none());
        assert_eq!(references(&buf_chk), 1);
        drop(buf_chk);

        // 2. 外部引用先释放 -> `DeferredSharedReturn::drop` 见 `references == 1` 自动经 `give_ready` 回池并立即可取。
        let (buf1, data1) = host.shared_buffer(TEST_SIZE).unwrap();
        let ext1 = buf1.clone();
        assert_eq!(references(&buf1), 2);
        let guard1 = DeferredSharedReturn::new(buf1, data1, TEST_SIZE).expect("16 KiB must be poolable");
        drop(ext1);
        drop(guard1);
        {
            let pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
            assert!(
                pool.ready[bucket].iter().any(|e| e.data == data1 as usize),
                "deferred shared buffer must land in ready bucket immediately once external ref drops"
            );
        }
        let (reused_buf, reused_data, reused_alloc) = take(host, TEST_SIZE).unwrap();
        assert_eq!(reused_data, data1);
        assert_eq!(reused_alloc, TEST_SIZE);
        drop(reused_buf);

        // 3. 外部引用仍存活 -> `DeferredSharedReturn::drop` 见 `references > 1` 安全放弃，不回池也不递归重入 `RETIRED`。
        let (buf2, data2) = host.shared_buffer(TEST_SIZE).unwrap();
        let ext2 = buf2.clone();
        let guard2 = DeferredSharedReturn::new(buf2, data2, TEST_SIZE).expect("16 KiB must be poolable");
        drop(guard2);
        assert_eq!(
            references(&ext2),
            1,
            "still-referenced buffer must be abandoned cleanly without pooling or re-retiring"
        );
        {
            let pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
            assert!(
                !pool.ready[bucket].iter().any(|e| e.data == data2 as usize),
                "abandoned non-exclusive buffer must not enter pool"
            );
        }
        drop(ext2);
    }

    #[test]
    fn abundant_warm_floor_preserves_4m_and_8m_and_drains_on_limited_ram_or_pressure() {
        let mut pool = PoolCore::<u32>::new();
        let mut dropped = Vec::new();
        let b_4m = bucket_idx_for(WARM_FLOOR_4M_SIZE, MAX_BUCKET_ABUNDANT).unwrap();
        let b_8m = bucket_idx_for(WARM_FLOOR_8M_SIZE, MAX_BUCKET_ABUNDANT).unwrap();
        let b_16m = bucket_idx_for(16 << 20, MAX_BUCKET_ABUNDANT).unwrap();

        // 填入 20 个 4 MiB、6 个 8 MiB、2 个 16 MiB 就绪缓冲。
        for id in 0..20u32 {
            pool.give_ready(
                id,
                WARM_FLOOR_4M_SIZE,
                10,
                BUDGET_ABUNDANT,
                SMALL_BUCKET_MAX_ABUNDANT,
                MAX_BUCKET_ABUNDANT,
                &mut dropped,
            );
        }
        for id in 100..106u32 {
            pool.give_ready(
                id,
                WARM_FLOOR_8M_SIZE,
                10,
                BUDGET_ABUNDANT,
                SMALL_BUCKET_MAX_ABUNDANT,
                MAX_BUCKET_ABUNDANT,
                &mut dropped,
            );
        }
        for id in 200..202u32 {
            pool.give_ready(
                id,
                16 << 20,
                10,
                BUDGET_ABUNDANT,
                SMALL_BUCKET_MAX_ABUNDANT,
                MAX_BUCKET_ABUNDANT,
                &mut dropped,
            );
        }
        assert!(dropped.is_empty());

        // 1. 充裕内存无压力态：经过 2 轮 180s 全闲置清扫，4 MiB 保留 16 个、8 MiB 保留 4 个、16 MiB 清零。
        pool.tick_with_warm(
            TRIM_EVERY_MS_ABUNDANT,
            10,
            BUDGET_ABUNDANT,
            SMALL_BUCKET_MAX_ABUNDANT,
            TRIM_EVERY_MS_ABUNDANT,
            false,
            &mut dropped,
        );
        pool.tick_with_warm(
            TRIM_EVERY_MS_ABUNDANT * 2,
            10,
            BUDGET_ABUNDANT,
            SMALL_BUCKET_MAX_ABUNDANT,
            TRIM_EVERY_MS_ABUNDANT,
            false,
            &mut dropped,
        );
        assert_eq!(pool.ready[b_4m].len(), WARM_FLOOR_4M_KEEP);
        assert_eq!(pool.ready[b_8m].len(), WARM_FLOOR_8M_KEEP);
        assert_eq!(pool.ready[b_16m].len(), 0);
        assert_eq!(dropped.len(), (20 - WARM_FLOOR_4M_KEEP) + (6 - WARM_FLOOR_8M_KEEP) + 2);
        dropped.clear();

        // 2. 再次全闲置清扫仍稳稳保活 16 x 4 MiB + 4 x 8 MiB（96 MiB）。
        pool.tick_with_warm(
            TRIM_EVERY_MS_ABUNDANT * 3,
            10,
            BUDGET_ABUNDANT,
            SMALL_BUCKET_MAX_ABUNDANT,
            TRIM_EVERY_MS_ABUNDANT,
            false,
            &mut dropped,
        );
        assert!(dropped.is_empty());
        assert_eq!(pool.ready[b_4m].len(), WARM_FLOOR_4M_KEEP);
        assert_eq!(pool.ready[b_8m].len(), WARM_FLOOR_8M_KEEP);

        // 3. 16 GB RAM 受限主机（`limited_host_ram = true`）：温热下限恒为 0，全量清空。
        let mut limited_pool = PoolCore::<u32>::new();
        for id in 0..4u32 {
            limited_pool.give_ready(
                id,
                WARM_FLOOR_4M_SIZE,
                10,
                BUDGET_ABUNDANT,
                SMALL_BUCKET_MAX_COUNT,
                MAX_BUCKET_LIMITED,
                &mut dropped,
            );
        }
        limited_pool.tick_with_warm(TRIM_EVERY_MS, 10, BUDGET_ABUNDANT, SMALL_BUCKET_MAX_COUNT, TRIM_EVERY_MS, true, &mut dropped);
        limited_pool.tick_with_warm(TRIM_EVERY_MS * 2, 10, BUDGET_ABUNDANT, SMALL_BUCKET_MAX_COUNT, TRIM_EVERY_MS, true, &mut dropped);
        assert_eq!(limited_pool.ready[b_4m].len(), 0);
        assert_eq!(limited_pool.ready_bytes, 0);
        dropped.clear();

        // 4. 压力收缩态（预算降为 0）：不等待周期，单拍立即全量排空温热下限。
        pool.tick_with_warm(
            TRIM_EVERY_MS_ABUNDANT * 3 + 1_000,
            10,
            0,
            SMALL_BUCKET_MAX_ABUNDANT,
            TRIM_EVERY_MS_ABUNDANT,
            false,
            &mut dropped,
        );
        assert_eq!(pool.ready[b_4m].len(), 0);
        assert_eq!(pool.ready[b_8m].len(), 0);
        assert_eq!(pool.ready_bytes, 0);
        assert_eq!(dropped.len(), WARM_FLOOR_4M_KEEP + WARM_FLOOR_8M_KEEP);
    }
}
