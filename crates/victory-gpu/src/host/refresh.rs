//! 提交批次内的缓冲区与纹理刷新规划与并行执行子模块。

use super::*;

/// Whether a submission's refreshes of host copies run on several threads,
/// a copy to a thread (`VICTORY_WIDE_REFRESH=0` disables it; `=1` forces it).
///
/// A submission brings some sixty copies up to date, one after the other
/// on the submitting thread: for each, the pages the title wrote are asked
/// for and read through the kernel into the copy. That is the frame line's
/// "copies", 45-50 ms a frame, and the copies have nothing to do with one
/// another: each refresh writes its own copy and its own notes, and reads
/// title memory. With the switch the copies of a flush (four or more) are
/// spread over the threads kept for the snapshots (`crate::shadow::wide`).
/// The write-watch journal and the guards are behind their own locks, as
/// they are for the title's threads.
fn wide_refresh() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        wide_refresh_enabled(
            std::env::var("VICTORY_WIDE_REFRESH").ok().as_deref(),
            std::thread::available_parallelism().ok().map(|n| n.get()),
        )
    })
}

/// 阶段 A 单遍融合规划启用 `wide_each` 并行调度的门槛（微批直接内联执行，免除自旋线程唤醒争核）。
const PARALLEL_PLAN_MIN_GROUPS: usize = 12;
const PARALLEL_PLAN_MIN_SPANS: usize = 96;

#[inline]
fn should_parallel_plan(wide_on: bool, group_count: usize, total_spans: usize) -> bool {
    wide_on
        && group_count >= 2
        && (group_count >= PARALLEL_PLAN_MIN_GROUPS || total_spans >= PARALLEL_PLAN_MIN_SPANS)
}

fn wide_refresh_enabled(setting: Option<&str>, logical_cpus: Option<usize>) -> bool {
    match setting {
        Some("1") => true,
        Some("0") => false,
        _ => logical_cpus.is_some_and(|n| n >= 4),
    }
}

#[cfg(test)]
mod wide_refresh_tests {
    use super::wide_refresh_enabled;

    #[test]
    fn parallel_refresh_is_default_on_multicore_and_can_be_overridden() {
        assert!(wide_refresh_enabled(None, Some(4)));
        assert!(wide_refresh_enabled(None, Some(16)));
        assert!(!wide_refresh_enabled(None, Some(2)));
        assert!(!wide_refresh_enabled(None, None));
        assert!(wide_refresh_enabled(Some("1"), Some(1)));
        assert!(!wide_refresh_enabled(Some("0"), Some(16)));
        assert!(wide_refresh_enabled(Some("auto"), Some(4)));
    }
}

/// 提交批次内已验干净的副本区间集合：
/// - 仅缓存本提交中已刷新/验证无脏且无挂起着色器写的副本子区间；
/// - 遇 `Step::GpuWrite(shadow)` 立即移除该副本，遇 `Step::Copy`/`Step::Placed` 精准失效
///   重叠区间及物理页别名，遇 `Step::Run` 全清空；
/// - 命中时 O(1) 短路，免去重复进入 `Shadow` 锁与分页位图扫描。
#[derive(Default)]
struct CleanSet {
    by_copy: ByCopy<Vec<(usize, usize)>>,
}

impl CleanSet {
    fn insert(&mut self, key: usize, from: usize, to: usize) {
        if from >= to {
            return;
        }
        let list = self.by_copy.entry(key).or_default();
        if list.len() == 1 {
            let only = &mut list[0];
            if from <= only.1 && to >= only.0 {
                only.0 = only.0.min(from);
                only.1 = only.1.max(to);
                return;
            }
        }
        list.push((from, to));
        list.sort_unstable();
        let mut out = 0usize;
        for i in 0..list.len() {
            let (a, b) = list[i];
            if out > 0 && a <= list[out - 1].1 {
                list[out - 1].1 = list[out - 1].1.max(b);
            } else {
                list[out] = (a, b);
                out += 1;
            }
        }
        list.truncate(out);
    }

    #[inline]
    fn contains(&self, key: usize, from: usize, to: usize) -> bool {
        if from >= to {
            return true;
        }
        let Some(list) = self.by_copy.get(&key) else {
            return false;
        };
        list.iter().any(|&(a, b)| a <= from && to <= b)
    }

    #[inline]
    fn remove_copy(&mut self, key: usize) {
        self.by_copy.remove(&key);
    }

    fn invalidate_range(&mut self, write_from: usize, write_to: usize) {
        if write_from >= write_to {
            return;
        }
        self.by_copy.retain(|_, list| {
            list.retain(|&(a, b)| !(a < write_to && write_from < b));
            !list.is_empty()
        });
    }

    fn clear(&mut self) {
        self.by_copy.clear();
    }
}

/// 4 槽微型 LRU 缓存，加速 `Batch::add` 中多个热点 `Shadow` 的精确区间命中检查，
/// 严守绝不跨越未刷新空洞的契约。
#[derive(Default)]
struct AheadLru {
    slots: [(usize, usize, usize); 4],
}

impl AheadLru {
    #[inline]
    fn contains(&mut self, key: usize, from: usize, to: usize) -> bool {
        let s0 = self.slots[0];
        if s0.0 == key && s0.1 <= from && to <= s0.2 {
            return true;
        }
        for i in 1..4 {
            let s = self.slots[i];
            if s.0 == key && s.1 <= from && to <= s.2 {
                let mut j = i;
                while j > 0 {
                    self.slots[j] = self.slots[j - 1];
                    j -= 1;
                }
                self.slots[0] = s;
                return true;
            }
        }
        false
    }

    #[inline]
    fn insert(&mut self, key: usize, from: usize, to: usize) {
        let mut pos = 3usize;
        for i in 0..4 {
            let s = self.slots[i];
            if s.0 == 0 || (s.0 == key && s.1 == from && s.2 == to) {
                pos = i;
                break;
            }
        }
        while pos > 0 {
            self.slots[pos] = self.slots[pos - 1];
            pos -= 1;
        }
        self.slots[0] = (key, from, to);
    }

    #[inline]
    fn remove_copy(&mut self, key: usize) {
        for s in &mut self.slots {
            if s.0 == key {
                *s = (0, 0, 0);
            }
        }
    }

    #[inline]
    fn invalidate_range(&mut self, from: usize, to: usize) {
        for s in &mut self.slots {
            if s.0 != 0 && s.1 < to && from < s.2 {
                *s = (0, 0, 0);
            }
        }
    }

    #[inline]
    fn clear(&mut self) {
        self.slots = [(0, 0, 0); 4];
    }
}

/// A submission's refreshes not done yet, merged per buffer copy into the
/// range that covers them: done before a step that writes title memory or
/// gives a range to shaders, and before the lists run.
///
/// Also the textures brought up to date in the submission so far: most
/// lists of a world submission sample the same textures, and a texture in
/// physical-page memory is hashed whole each time it is checked. Checked
/// once, it is checked again only after a step that writes title memory.
#[derive(Default)]
pub(super) struct Batch {
    refreshes: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
    /// Where each copy's disjoint sub-intervals (by address) live in
    /// `refreshes`, split at gaps wider than [`REFRESH_GAP_BYTES`].
    index: ByCopy<Vec<usize>>,
    /// Staging buffers (by address) refreshed since the last overlapping title
    /// write, or due to be, with their title memory range when known.
    textures: ByCopy<Option<(usize, usize)>>,
    /// Those due ([`Batch::refresh_textures`]).
    pub(super) due: Vec<std::sync::Arc<crate::texture::Staging>>,
    /// What copies at their place in the submission's lists put into title
    /// memory ([`place`]): the host copy, the title address, the bytes.
    pub(super) placed: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, Vec<u8>)>,
    /// Fills not done yet (destination, source, bytes): [`wide_fills`].
    pub(super) fills: Vec<(usize, usize, usize)>,
    /// Copies (by address) brought up to date ahead of the steps, and their
    /// exact refreshed sub-intervals ([`Batch::refresh_ahead`],
    /// [`Batch::refresh_front`]).
    ahead: ByCopy<Vec<(usize, usize)>>,
    /// 4 槽微型 LRU，缓存近期命中的精确前置刷新区间，免去重复 `ByCopy` 哈希查找。
    last_ahead: AheadLru,
    /// 本提交批次内已验干净的副本区间集合（跨非重叠 `Copy`/`Placed` 保留，遇重叠写或 `GpuWrite`/`Run` 失效）。
    clean: CleanSet,
    /// `ahead` holds everything the submission refreshes
    /// ([`Batch::refresh_front`]).
    front: bool,
    /// 标记本批次内有挂起的全局客体写后置预刷失效（在 `copy_mapped`/`work()` 完成后再补刷一次，消除并发窗口）。
    pending_pre_inv_all: bool,
    /// 标记本批次内有挂起的局部客体写区间后置预刷失效。
    pending_pre_inv_ranges: Vec<(usize, usize)>,
}

impl Drop for Batch {
    fn drop(&mut self) {
        self.flush_pending_pre_invalidation();
    }
}

/// Whether the copies that a submission's shaders write are brought up to
/// date together, on several threads, ahead of its steps
/// (`VICTORY_REFRESH_AHEAD=0`: each before the step that gives it to them).
///
/// 580 copies a frame, one after the other on the submitting thread, 3.4 to
/// 6.5 ms (session play-1125-0203).
pub(super) fn ahead_of_writes() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REFRESH_AHEAD").is_none_or(|v| v != "0") && wide_refresh() && crate::watch::light())
}

/// Whether everything a submission refreshes is brought up to date in one go,
/// on several threads, ahead of its steps (`VICTORY_REFRESH_FRONT=1`, and with
/// `VICTORY_JOIN_PARTS`, which needs it; else in groups where the steps ask
/// for it). Measured on its own at nothing (run submit-1: refreshes 17.1 ms a
/// frame without, 18.3 with).
///
/// A submission's refreshes were done in up to five groups one after the other
/// (the copies its shaders write, those between its steps, what is left),
/// each ending with the threads waiting for the last copy; and the submitting
/// thread went over all the steps once for each question it has (what to ask
/// about, what flights may write too, what shaders write). A refresh may come
/// earlier than its step: the title's bytes are the same until a step writes
/// title memory, and behind such a step everything is asked for again, as it
/// was.
pub(super) fn closed_plan() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_CLOSED_PLAN"))
}

pub(super) fn refresh_front() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    ahead_of_writes() && (closed_plan() || joins_asked().0 > 1 || *ON.get_or_init(|| crate::switch::on("VICTORY_REFRESH_FRONT")))
}

/// Per copy what is refreshed in front of a submission's steps, as
/// [`written_spans`]'s but of all copies, up to the copy's first write by
/// shaders in each part of the submission (`Touch::Part`: another begins).
/// Disjoint sub-intervals separated by more than [`REFRESH_GAP_BYTES`] stay
/// split. What a part refreshes of a copy it has given to its shaders stays
/// where it stands: around what they write. What a later part refreshes is the
/// title's bytes of before either.
fn front_spans(steps: impl Iterator<Item = Touch>) -> Vec<(usize, usize, usize)> {
    let mut at: ByCopy<usize> = ByCopy::default();
    // (Copy, sorted disjoint sub-intervals), in the order they first appear,
    // and the part that gave it to shaders last.
    let mut spans: Vec<(usize, Vec<(usize, usize)>)> = Vec::new();
    let mut given: Vec<u32> = Vec::new();
    let (mut part, mut last) = (1, usize::MAX);
    for step in steps {
        match step {
            Touch::Refresh(copy, from, to) => {
                // (Most come several times on end.)
                let i = if spans.get(last).is_some_and(|s| s.0 == copy) {
                    last
                } else {
                    *at.entry(copy).or_insert_with(|| {
                        spans.push((copy, Vec::new()));
                        given.push(0);
                        spans.len() - 1
                    })
                };
                last = i;
                if given[i] != part {
                    insert_refresh_span(&mut spans[i].1, from, to);
                }
            }
            Touch::Write(copy) => {
                let i = *at.entry(copy).or_insert_with(|| {
                    spans.push((copy, Vec::new()));
                    given.push(0);
                    spans.len() - 1
                });
                given[i] = part;
            }
            Touch::Part => part += 1,
            Touch::Title | Touch::Nothing => {}
        }
    }
    spans
        .into_iter()
        .flat_map(|(copy, ranges)| ranges.into_iter().map(move |(from, to)| (copy, from, to)))
        .collect()
}

/// Steps of a submission's lists from which [`Batch::refresh_front`] makes
/// each list's part beside the submitting thread (renderer port #6).
const WIDE_PLAN_STEPS: usize = 4096;

/// One copy's folded touches within a single command list:
/// `(copy_key, disjoint_refresh_spans_before_first_write, written_by_shaders)`.
type ListFrontCopy = (usize, Vec<(usize, usize)>, bool);

/// One list's part of [`front_spans`] (renderer port #6, [`list_front`]).
#[derive(Default)]
pub(super) struct ListFront {
    /// 列表内无任何 `Step::GpuWrite` 时为 `true`：此时 `all_refreshes` 与前置刷新集合
    /// 1:1 完全等价，`copies` 保持空表以省去录制期与提交期的重复折叠和分配。
    pub(super) all_matches_front: bool,
    /// The copies it touches, in the order of their first touch, each with
    /// the disjoint refresh sub-intervals before the list's first write of it
    /// by shaders (empty if none) and whether it writes it: what [`join_keys`]
    /// takes. Empty when `all_matches_front == true`.
    copies: Vec<ListFrontCopy>,
    /// 该列表内全部非 `in_place` 副本的折叠刷新区间（含 `Step::GpuWrite` 之后的刷新），
    /// 供 `Batch::plan_submission`（`SUB_WATCH_ONCE`）与 `stale_under_flights` 复用，免去提交线程重扫全量 `Step`。
    pub(super) all_refreshes: Vec<(usize, std::sync::Arc<crate::shadow::Shadow>, Vec<(usize, usize)>)>,
    /// The textures to bring up to date, in order.
    textures: Vec<std::sync::Arc<crate::texture::Staging>>,
}

/// 判断当前线程是否为录制线程（非提交线程、非并行刷新/预刷/落地工作线程），仅首访时查线程名并缓存于 TLS。
#[inline]
fn on_recording_thread() -> bool {
    thread_local! {
        static IS_RECORDER: bool = {
            let cur = std::thread::current();
            match cur.name() {
                Some(name) => {
                    name != "victory-submit"
                        && name != "victory-behind"
                        && !name.starts_with("victory-wide-")
                        && !name.starts_with("victory-tex-pre-")
                        && !name.starts_with("victory-land")
                }
                None => true,
            }
        };
    }
    IS_RECORDER.with(|&v| v)
}

/// 将已排序且遵循 `REFRESH_GAP_BYTES` 的区间切片快速合入目标切片（空目标直拷 + 单区间 O(1) 快径）。
#[inline]
fn merge_sorted_spans(dst: &mut Vec<(usize, usize)>, src: &[(usize, usize)]) {
    if src.is_empty() {
        return;
    }
    if dst.is_empty() {
        dst.extend_from_slice(src);
        return;
    }
    if dst.len() == 1 && src.len() == 1 {
        let (a0, a1) = dst[0];
        let (b0, b1) = src[0];
        if b0 <= a1.saturating_add(REFRESH_GAP_BYTES) && a0 <= b1.saturating_add(REFRESH_GAP_BYTES)
        {
            dst[0] = (a0.min(b0), a1.max(b1));
        } else if b0 > a1 {
            dst.push((b0, b1));
        } else {
            dst.insert(0, (b0, b1));
        }
        return;
    }
    for &(from, to) in src {
        insert_refresh_span(dst, from, to);
    }
}

/// A list's steps as [`front_spans`] takes them, folded per copy
/// ([`ListFront`]). 录制线程关闭列表调用时自动触发纹理异步预刷。
pub(super) fn list_front(steps: &[Step], textures: bool) -> ListFront {
    list_front_inner(steps, textures, true)
}

fn list_front_inner(steps: &[Step], textures: bool, pre_refresh: bool) -> ListFront {
    let mut all_refreshes: Vec<(usize, std::sync::Arc<crate::shadow::Shadow>, Vec<(usize, usize)>)> = Vec::new();
    let mut staged: Vec<std::sync::Arc<crate::texture::Staging>> = Vec::new();
    let mut seen_tex: Option<ByCopy<()>> = None;
    let mut at_all: ByCopy<usize> = ByCopy::default();
    let mut last_all = usize::MAX;
    let mut has_gpu_write = false;
    let mut copies: Vec<ListFrontCopy> = Vec::new();
    let mut at_copies: ByCopy<usize> = ByCopy::default();
    let mut last_copies = usize::MAX;
    for step in steps {
        match step {
            Step::Refresh(shadow, from, len) => {
                if shadow.in_place() || *len == 0 {
                    continue;
                }
                let key = std::sync::Arc::as_ptr(shadow) as usize;
                let to = *from + *len;
                let idx = if all_refreshes.get(last_all).is_some_and(|e| e.0 == key) {
                    last_all
                } else {
                    *at_all.entry(key).or_insert_with(|| {
                        all_refreshes.push((key, shadow.clone(), Vec::new()));
                        all_refreshes.len() - 1
                    })
                };
                last_all = idx;
                insert_refresh_span(&mut all_refreshes[idx].2, *from, to);
                if has_gpu_write {
                    let ci = if copies.get(last_copies).is_some_and(|c| c.0 == key) {
                        last_copies
                    } else {
                        *at_copies.entry(key).or_insert_with(|| {
                            copies.push((key, Vec::new(), false));
                            copies.len() - 1
                        })
                    };
                    last_copies = ci;
                    let c = &mut copies[ci];
                    if !c.2 {
                        insert_refresh_span(&mut c.1, *from, to);
                    }
                }
            }
            Step::GpuWrite(shadow, ..) => {
                let key = std::sync::Arc::as_ptr(shadow) as usize;
                if !has_gpu_write {
                    has_gpu_write = true;
                    copies.reserve(all_refreshes.len() + 4);
                    for (k, _, spans) in &all_refreshes {
                        copies.push((*k, spans.clone(), false));
                    }
                    at_copies = at_all.clone();
                    last_copies = last_all;
                }
                let ci = if copies.get(last_copies).is_some_and(|c| c.0 == key) {
                    last_copies
                } else {
                    *at_copies.entry(key).or_insert_with(|| {
                        copies.push((key, Vec::new(), false));
                        copies.len() - 1
                    })
                };
                last_copies = ci;
                copies[ci].2 = true;
            }
            Step::Texture(upload) if textures => {
                // 单列表内按指针去重，减少提交期 `plan_submission` 重复克隆与查表。
                let tkey = std::sync::Arc::as_ptr(&upload.staging) as usize;
                let fresh = if let Some(seen) = seen_tex.as_mut() {
                    seen.insert(tkey, ()).is_none()
                } else if staged.iter().any(|s| std::sync::Arc::ptr_eq(s, &upload.staging)) {
                    false
                } else {
                    if staged.len() >= 8 {
                        let mut map = ByCopy::default();
                        map.reserve(16);
                        for s in &staged {
                            map.insert(std::sync::Arc::as_ptr(s) as usize, ());
                        }
                        map.insert(tkey, ());
                        seen_tex = Some(map);
                    }
                    true
                };
                if fresh {
                    staged.push(upload.staging.clone());
                }
            }
            _ => {}
        }
    }
    if pre_refresh && !staged.is_empty() && on_recording_thread() {
        crate::texture::enqueue_pre_refresh(&staged);
    }
    ListFront {
        all_matches_front: !has_gpu_write,
        copies,
        all_refreshes,
        textures: staged,
    }
}

/// Touches of one list, per copy in the order of their first touch: the
/// disjoint sub-intervals of its refreshes before its first write, and whether
/// it is written.
#[cfg(test)]
fn fold_touches(touches: impl Iterator<Item = Touch>) -> Vec<ListFrontCopy> {
    let mut at: ByCopy<usize> = ByCopy::default();
    let mut copies: Vec<ListFrontCopy> = Vec::new();
    let mut last = usize::MAX;
    for touch in touches {
        let (key, range) = match touch {
            Touch::Refresh(key, from, to) => (key, Some((from, to))),
            Touch::Write(key) => (key, None),
            _ => continue,
        };
        // (Most come several times on end.)
        let i = if copies.get(last).is_some_and(|c| c.0 == key) {
            last
        } else {
            *at.entry(key).or_insert_with(|| {
                copies.push((key, Vec::new(), false));
                copies.len() - 1
            })
        };
        last = i;
        let c = &mut copies[i];
        match range {
            Some((from, to)) if !c.2 => insert_refresh_span(&mut c.1, from, to),
            Some(_) => {}
            None => c.2 = true,
        }
    }
    copies
}

/// [`front_spans`] of the lists whose parts are `lists` ([`fold_touches`]), a
/// new part of the submission beginning at each of `parts`: the same disjoint
/// spans, in the same order (`front_tests`).
#[cfg(test)]
fn join_keys<'a>(
    lists: impl Iterator<Item = &'a [ListFrontCopy]>,
    parts: &[usize],
) -> Vec<(usize, usize, usize)> {
    let mut at: ByCopy<usize> = ByCopy::default();
    let mut spans: Vec<(usize, Vec<(usize, usize)>)> = Vec::new();
    let mut given: Vec<u32> = Vec::new();
    let mut part = 1;
    for (n, copies) in lists.enumerate() {
        if parts.contains(&n) {
            part += 1;
        }
        for (key, ranges, written) in copies {
            let i = *at.entry(*key).or_insert_with(|| {
                spans.push((*key, Vec::new()));
                given.push(0);
                spans.len() - 1
            });
            // What the list refreshes before it writes the copy counts unless
            // an earlier list of this part gave the copy to shaders.
            if given[i] != part {
                for &(from, to) in ranges {
                    insert_refresh_span(&mut spans[i].1, from, to);
                }
            }
            if *written {
                given[i] = part;
            }
        }
    }
    spans
        .into_iter()
        .flat_map(|(key, ranges)| ranges.into_iter().map(move |(from, to)| (key, from, to)))
        .collect()
}

/// 单遍融合扫描 `runs` 产出的提交计划：同步产出 `ask_once` 区间、`stale_spans`、
/// 按 `Shadow` 预分组的前置刷新区间与去重后的纹理刷新列表，消除二次锁 `deferred()` 与 `group_spans_by_shadow` 排序。
pub(super) struct SubmissionPlan {
    pub(super) ask_ranges: Vec<(usize, usize)>,
    pub(super) stale_spans: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
    pub(super) front_groups: Vec<(std::sync::Arc<crate::shadow::Shadow>, Vec<(usize, usize)>)>,
    pub(super) due: Vec<std::sync::Arc<crate::texture::Staging>>,
}

struct PlanEntry {
    shadow: Option<std::sync::Arc<crate::shadow::Shadow>>,
    ask: bool,
    stale: bool,
    given_part: u32,
    same_as_all: bool,
    all_spans: Vec<(usize, usize)>,
    front_spans: Vec<(usize, usize)>,
}

#[derive(Default)]
struct PlanScratch {
    by_copy: ByCopy<usize>,
    entries: Vec<PlanEntry>,
    vec_pool: Vec<Vec<(usize, usize)>>,
}

impl PlanScratch {
    const MAX_POOL_VECS: usize = 1024;
    const MAX_POOLED_CAP: usize = 64;

    #[inline]
    fn take_vec(&mut self) -> Vec<(usize, usize)> {
        self.vec_pool.pop().unwrap_or_default()
    }

    #[inline]
    fn recycle_vec_into(pool: &mut Vec<Vec<(usize, usize)>>, mut v: Vec<(usize, usize)>) {
        if pool.len() < Self::MAX_POOL_VECS
            && v.capacity() > 0
            && v.capacity() <= Self::MAX_POOLED_CAP
        {
            v.clear();
            pool.push(v);
        }
    }

    #[inline]
    fn recycle_vec(&mut self, v: Vec<(usize, usize)>) {
        Self::recycle_vec_into(&mut self.vec_pool, v);
    }

    fn clear_after_extract(&mut self) {
        self.by_copy.clear();
        if self.by_copy.capacity() > 4096 {
            self.by_copy.shrink_to(1024);
        }
        if self.entries.capacity() > 4096 {
            self.entries.shrink_to(1024);
        }
    }

    #[inline]
    fn ensure_entry(
        &mut self,
        key: usize,
        shadow: Option<&std::sync::Arc<crate::shadow::Shadow>>,
        need_ask_stale: bool,
        behind: bool,
        last: &mut (usize, usize),
    ) -> usize {
        let idx = if last.0 == key {
            last.1
        } else if let Some(&existing) = self.by_copy.get(&key) {
            *last = (key, existing);
            existing
        } else {
            let idx = self.entries.len();
            let all_spans = self.take_vec();
            let (sh, ask, stale) = match shadow {
                Some(s) => (
                    Some(s.clone()),
                    need_ask_stale && s.asked_ahead(),
                    need_ask_stale && behind && s.writes_pending(),
                ),
                None => (None, false, false),
            };
            self.entries.push(PlanEntry {
                shadow: sh,
                ask,
                stale,
                given_part: 0,
                same_as_all: true,
                all_spans,
                front_spans: Vec::new(),
            });
            self.by_copy.insert(key, idx);
            *last = (key, idx);
            idx
        };
        if let Some(s) = shadow {
            let entry = &mut self.entries[idx];
            if entry.shadow.is_none() {
                entry.shadow = Some(s.clone());
                entry.ask = need_ask_stale && s.asked_ahead();
                entry.stale = need_ask_stale && behind && s.writes_pending();
            }
        }
        idx
    }

    fn fork_front(&mut self, idx: usize) {
        if self.entries[idx].same_as_all {
            if !self.entries[idx].ask && !self.entries[idx].stale {
                // 不需要 `all_spans`（非 `asked_ahead` 且无在途写）：直接零拷贝交换缓冲区。
                let entry = &mut self.entries[idx];
                std::mem::swap(&mut entry.front_spans, &mut entry.all_spans);
                entry.all_spans.clear();
                entry.same_as_all = false;
            } else {
                let mut front = self.take_vec();
                front.extend_from_slice(&self.entries[idx].all_spans);
                let entry = &mut self.entries[idx];
                entry.front_spans = front;
                entry.same_as_all = false;
            }
        }
    }

    fn add_front(
        &mut self,
        front: &ListFront,
        part: u32,
        need_ask_stale: bool,
        behind: bool,
        last: &mut (usize, usize),
    ) {
        if front.all_matches_front {
            for (key, shadow, spans) in &front.all_refreshes {
                let idx = self.ensure_entry(*key, Some(shadow), need_ask_stale, behind, last);
                if self.entries[idx].given_part != part {
                    let entry = &mut self.entries[idx];
                    if entry.same_as_all {
                        merge_sorted_spans(&mut entry.all_spans, spans);
                    } else {
                        if entry.ask || entry.stale {
                            merge_sorted_spans(&mut entry.all_spans, spans);
                        }
                        merge_sorted_spans(&mut entry.front_spans, spans);
                    }
                } else {
                    self.fork_front(idx);
                    let entry = &mut self.entries[idx];
                    if entry.ask || entry.stale {
                        merge_sorted_spans(&mut entry.all_spans, spans);
                    }
                }
            }
            return;
        }
        for (key, shadow, spans) in &front.all_refreshes {
            let idx = self.ensure_entry(*key, Some(shadow), need_ask_stale, behind, last);
            self.fork_front(idx);
            let entry = &mut self.entries[idx];
            if entry.ask || entry.stale {
                merge_sorted_spans(&mut entry.all_spans, spans);
            }
        }
        for (key, pre_write_spans, written) in &front.copies {
            let idx = self.ensure_entry(*key, None, need_ask_stale, behind, last);
            self.fork_front(idx);
            let entry = &mut self.entries[idx];
            if entry.given_part != part {
                merge_sorted_spans(&mut entry.front_spans, pre_write_spans);
            }
            if *written {
                entry.given_part = part;
            }
        }
    }

    fn finish(
        &mut self,
        need_ask_stale: bool,
    ) -> (
        Vec<(usize, usize)>,
        Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
        Vec<(std::sync::Arc<crate::shadow::Shadow>, Vec<(usize, usize)>)>,
    ) {
        let mut ask_ranges = Vec::new();
        let mut stale_spans = Vec::new();
        let mut front_groups = Vec::with_capacity(self.entries.len());
        for mut entry in self.entries.drain(..) {
            let Some(shadow) = entry.shadow.take() else {
                Self::recycle_vec_into(&mut self.vec_pool, entry.all_spans);
                Self::recycle_vec_into(&mut self.vec_pool, entry.front_spans);
                continue;
            };
            if need_ask_stale {
                if entry.ask {
                    ask_ranges.extend_from_slice(&entry.all_spans);
                }
                if entry.stale {
                    for &(from, to) in &entry.all_spans {
                        stale_spans.push((shadow.clone(), from, to));
                    }
                }
            }
            if entry.same_as_all {
                Self::recycle_vec_into(&mut self.vec_pool, entry.front_spans);
                if !entry.all_spans.is_empty() {
                    front_groups.push((shadow, entry.all_spans));
                } else {
                    Self::recycle_vec_into(&mut self.vec_pool, entry.all_spans);
                }
            } else {
                Self::recycle_vec_into(&mut self.vec_pool, entry.all_spans);
                if !entry.front_spans.is_empty() {
                    front_groups.push((shadow, entry.front_spans));
                } else {
                    Self::recycle_vec_into(&mut self.vec_pool, entry.front_spans);
                }
            }
        }
        self.clear_after_extract();
        (ask_ranges, stale_spans, front_groups)
    }
}

thread_local! {
    /// 提交线程局部复用的规划暂存区，消除每提交重复创建 `ByCopy` HashMap 与大量小区间 `Vec`。
    static PLAN_SCRATCH: std::cell::RefCell<PlanScratch> = std::cell::RefCell::new(PlanScratch::default());
}

fn recycle_span_vec(v: Vec<(usize, usize)>) {
    PLAN_SCRATCH.with(|cell| {
        if let Ok(mut scratch) = cell.try_borrow_mut() {
            scratch.recycle_vec(v);
        }
    });
}

/// 将已折叠好的 `fronts` 合并为按 `Shadow` 预分组的前置刷新区间（复用 `PLAN_SCRATCH`）。
fn join_fronts_grouped<F: std::borrow::Borrow<ListFront>>(
    fronts: &[F],
    parts: &[usize],
) -> Vec<(std::sync::Arc<crate::shadow::Shadow>, Vec<(usize, usize)>)> {
    PLAN_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let mut last = (0usize, 0usize);
        let mut part = 1u32;
        for (n, front) in fronts.iter().enumerate() {
            if parts.contains(&n) {
                part += 1;
            }
            scratch.add_front(front.borrow(), part, false, false, &mut last);
        }
        scratch.finish(false).2
    })
}

/// 并行扁平调度中使用的无锁写入槽：调用方确保每个下标至多由唯一线程写入一次，汇合后单线程按值取回。
#[repr(transparent)]
struct SyncSlot<T>(std::cell::UnsafeCell<Option<T>>);

// SAFETY: 并行批次内每个下标独占写入，批次结束后仅在调用线程独占读取。
unsafe impl<T: Send> Sync for SyncSlot<T> {}

/// 将零散的 `(Shadow, from, to)` 归组为每副本唯一的 `(Shadow, Vec<(from, to)>)`（用于非 `closed_plan` 回退路径）。
fn group_flat_spans(
    mut spans: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
) -> Vec<(std::sync::Arc<crate::shadow::Shadow>, Vec<(usize, usize)>)> {
    if spans.is_empty() {
        return Vec::new();
    }
    let ranges = group_spans_by_shadow(&mut spans);
    let mut out = Vec::with_capacity(ranges.len());
    for (lo, hi) in ranges {
        let shadow = spans[lo].0.clone();
        let mut vec = Vec::with_capacity(hi - lo);
        for &(_, from, to) in &spans[lo..hi] {
            vec.push((from, to));
        }
        out.push((shadow, vec));
    }
    out
}

#[cfg(test)]
mod front_tests {
    use super::{REFRESH_GAP_BYTES, Touch, fold_touches, front_spans, join_keys};

    /// Random submissions of lists (refreshes and shaders' writes of a few
    /// copies, new parts now and then): each list folded on its own and the
    /// folds joined in order give what the whole submission's touches give,
    /// span for span, in the same order (renderer port #6's planning).
    #[test]
    fn lists_folded_apart_and_joined_give_the_submissions_spans() {
        let mut seed = 0x9e37_79b9_u64;
        let mut next = |n: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as usize % n
        };
        for _ in 0..3000 {
            let lists = 1 + next(8);
            let copies = 1 + next(6);
            let mut parts = Vec::new();
            let mut whole: Vec<Touch> = Vec::new();
            let mut folds = Vec::new();
            for n in 0..lists {
                if n > 0 && next(4) == 0 {
                    parts.push(n);
                    whole.push(Touch::Part);
                }
                let mut mine: Vec<Touch> = Vec::new();
                for _ in 0..next(12) {
                    let key = 0x1000 * (1 + next(copies));
                    if next(5) == 0 {
                        mine.push(Touch::Write(key));
                        whole.push(Touch::Write(key));
                    } else {
                        let from = next(100);
                        let to = from + 1 + next(50);
                        mine.push(Touch::Refresh(key, from, to));
                        whole.push(Touch::Refresh(key, from, to));
                    }
                }
                folds.push(fold_touches(mine.into_iter()));
            }
            let want = front_spans(whole.into_iter());
            let got = join_keys(folds.iter().map(|f| f.as_slice()), &parts);
            assert_eq!(got, want, "parts {parts:?}");
        }
    }

    /// Renderer port #6's per-list fold and join preserve disjoint spans across
    /// gaps wider than `REFRESH_GAP_BYTES` and match `front_spans` span for span,
    /// including when a later list bridges two earlier disjoint spans.
    #[test]
    fn lists_folded_apart_and_joined_preserve_disjoint_holes() {
        let mut seed = 0x243f_6a88_85a3_08d3_u64;
        let mut next = |n: usize| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) as usize % n
        };
        let stride = REFRESH_GAP_BYTES + 4096;
        for _ in 0..1000 {
            let lists = 1 + next(6);
            let copies = 1 + next(4);
            let mut parts = Vec::new();
            let mut whole: Vec<Touch> = Vec::new();
            let mut folds = Vec::new();
            for n in 0..lists {
                if n > 0 && next(4) == 0 {
                    parts.push(n);
                    whole.push(Touch::Part);
                }
                let mut mine: Vec<Touch> = Vec::new();
                for _ in 0..next(12) {
                    let key = 0x1000 * (1 + next(copies));
                    if next(6) == 0 {
                        mine.push(Touch::Write(key));
                        whole.push(Touch::Write(key));
                    } else {
                        // Mix small offsets and multi-gap jumps so both coalescing
                        // and disjoint holes occur across list boundaries.
                        let bucket = next(5);
                        let from = bucket * stride + next(REFRESH_GAP_BYTES);
                        let to = from + 1 + next(8192);
                        mine.push(Touch::Refresh(key, from, to));
                        whole.push(Touch::Refresh(key, from, to));
                    }
                }
                folds.push(fold_touches(mine.into_iter()));
            }
            let want = front_spans(whole.into_iter());
            let got = join_keys(folds.iter().map(|f| f.as_slice()), &parts);
            assert_eq!(got, want, "parts {parts:?}");
        }
    }

    /// 验证 `list_front::all_refreshes` 完整保留 `Step::GpuWrite` 前后的全部刷新区间，
    /// 而 `copies` 仍仅包含首次着色器写之前的前置刷新。
    #[test]
    fn list_front_all_refreshes_includes_post_gpu_write_spans() {
        let mut backing = vec![0u8; 4 * crate::watch::PAGE];
        let base = 0x1000_0000usize;
        let shadow = crate::shadow::Shadow::unbacked(base as u64, backing.as_mut_ptr(), backing.len() as u64, false);
        let key = std::sync::Arc::as_ptr(&shadow) as usize;
        let steps = [
            super::Step::Refresh(shadow.clone(), base + 0x100, 0x200),
            super::Step::GpuWrite(shadow.clone(), base + 0x100, 0x200),
            super::Step::Refresh(shadow.clone(), base + 0x2000, 0x400),
            // 超过 `REFRESH_GAP_BYTES`（256 KiB）的远端刷新应拆为独立子区间。
            super::Step::Refresh(shadow.clone(), base + 0x10_0000, 0x100),
        ];
        let front = super::list_front(&steps, false);
        assert_eq!(front.copies.len(), 1);
        assert_eq!(front.copies[0].0, key);
        assert_eq!(front.copies[0].1, vec![(base + 0x100, base + 0x300)]);
        assert!(front.copies[0].2);
        assert_eq!(front.all_refreshes.len(), 1);
        assert_eq!(front.all_refreshes[0].0, key);
        assert_eq!(
            front.all_refreshes[0].2,
            vec![(base + 0x100, base + 0x2400), (base + 0x10_0000, base + 0x10_0100)]
        );
    }
}

/// What a step is to the copies' refreshes, for [`written_spans`].
enum Touch {
    /// A refresh of a copy (by address), from, to.
    Refresh(usize, usize, usize),
    /// The copy is given to shaders.
    Write(usize),
    /// Title memory is written.
    #[allow(dead_code)]
    Title,
    Nothing,
    /// Another part of the submission begins.
    Part,
}

/// Of `steps`, up to the first that writes title memory: the copies given to
/// shaders, each with the disjoint refresh sub-intervals before that.
fn written_spans(steps: impl Iterator<Item = Touch>) -> Vec<(usize, usize, usize)> {
    // (Disjoint refresh spans coalesced within `REFRESH_GAP_BYTES`, given to shaders.)
    let mut spans: ByCopy<(Vec<(usize, usize)>, bool)> = ByCopy::default();
    for step in steps {
        match step {
            Touch::Refresh(copy, from, to) => {
                let entry = spans.entry(copy).or_insert_with(|| (Vec::new(), false));
                if !entry.1 {
                    insert_refresh_span(&mut entry.0, from, to);
                }
            }
            // (Not refreshed before: nothing of it is due.)
            Touch::Write(copy) => {
                if let Some(entry) = spans.get_mut(&copy) {
                    entry.1 = true;
                }
            }
            Touch::Title => break,
            Touch::Nothing | Touch::Part => {}
        }
    }
    spans
        .into_iter()
        .filter(|(_, (ranges, written))| *written && !ranges.is_empty())
        .flat_map(|(copy, (ranges, _))| ranges.into_iter().map(move |(from, to)| (copy, from, to)))
        .collect()
}

#[cfg(test)]
mod written_spans_tests {
    use super::{Touch, front_spans, split, written_spans};

    #[test]
    fn everything_is_refreshed_in_front_but_what_a_part_gave_its_shaders() {
        use Touch::{Nothing, Part, Refresh, Title, Write};
        let found = front_spans(
            [
                Refresh(1, 10, 20),
                Refresh(1, 12, 25),
                Refresh(2, 0, 5),
                Nothing,
                Write(1),
                // (Around what the part's own shaders write.)
                Refresh(1, 0, 100),
                Write(3),
                Refresh(3, 1, 2),
                Title,
                Refresh(4, 7, 9),
                Part,
                // The next part's bytes under the first one's writes.
                Refresh(1, 30, 40),
                Write(4),
                Refresh(4, 0, 9),
            ]
            .into_iter(),
        );
        assert_eq!(found, [(1, 10, 40), (2, 0, 5), (4, 7, 9)]);
    }

    #[test]
    fn a_submission_is_cut_between_its_lists() {
        // Lists c and e are in neither half's order: they go with the first.
        let Ok([first, second]) = split(vec!['a', 'b', 'c', 'd', 'e'], vec![1, 3, 0], 1) else {
            panic!("no list is named twice");
        };
        let run = |(lists, order): &(Vec<char>, Vec<usize>)| order.iter().map(|&i| lists[i]).collect::<String>();
        assert_eq!((run(&first), run(&second)), ("b".into(), "da".into()));
        assert_eq!(first.0.len() + second.0.len(), 5);
        assert!(split(vec!['a', 'b'], vec![0, 1, 0], 2).is_err());
        assert!(split(vec!['a', 'b'], vec![0, 1], 0).is_err());
    }

    #[test]
    fn what_is_written_is_refreshed_ahead_up_to_its_write_and_to_title_writes() {
        use Touch::{Nothing, Refresh, Title, Write};
        let mut found = written_spans(
            [
                Refresh(1, 10, 20),
                Refresh(2, 0, 5),
                Nothing,
                Refresh(1, 30, 40),
                Write(1),
                Refresh(1, 0, 100),
                Write(3),
                Refresh(3, 1, 2),
                Refresh(4, 7, 9),
                Write(4),
                Title,
                Write(2),
            ]
            .into_iter(),
        );
        found.sort_unstable();
        assert_eq!(found, [(1, 10, 40), (4, 7, 9)]);
    }
}

/// Whether the fills of a submission's upload memory are done together on
/// several threads (`VICTORY_WIDE_FILLS=0`: one after the other, where the
/// lists name them).
///
/// They are 7,000 to 12,000 a frame, some 500 bytes each, 5 ms of the
/// submitting thread. Each reads title memory and writes memory of its own
/// that the card alone reads, when the lists run; they are done before the
/// next step that writes title memory or runs code of ours, and before the
/// submission goes on from its steps.
pub(super) fn wide_fills() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WIDE_FILLS").is_none_or(|v| v != "0") && wide_refresh())
}

/// Whether a submission's textures are brought up to date on several
/// threads (`VICTORY_WIDE_TEXTURES=0`: one after the other, where the lists
/// name them, as before).
///
/// They are read, hashed and, if they changed, detiled into their staging
/// buffers: 5 ms a frame of the submitting thread, for some 16 MB. Each has
/// its own buffer, notes and lock, and is refreshed by the title's own
/// threads as it is. They are done before the next step that writes title
/// memory, as the copies' refreshes are, and before the lists go to the
/// card. What is new: the note of a list that its upload takes what the
/// buffer then holds (`texture.rs`, `dirty`) may come ahead of the refresh
/// an earlier list of the submission asked for, not behind it. The texture
/// is then uploaded by a later list too, once more than needed.
pub(super) fn wide_textures() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WIDE_TEXTURES").is_none_or(|v| v != "0") && wide_refresh())
}

/// Groups dirty sub-intervals by `Shadow` instance (`Arc::as_ptr` unique) and
/// start address, returning contiguous `[lo, hi)` slices.
///
/// Running each slice sequentially on one worker keeps multi-MiB holes skipped
/// while ensuring no two parallel workers ever contend on the same
/// `Shadow::copied` mutex or re-enter on the same copy.
fn group_spans_by_shadow(
    spans: &mut [(std::sync::Arc<crate::shadow::Shadow>, usize, usize)],
) -> Vec<(usize, usize)> {
    if spans.is_empty() {
        return Vec::new();
    }
    spans.sort_unstable_by_key(|(s, from, _)| (std::sync::Arc::as_ptr(s) as usize, *from));
    let mut groups = Vec::with_capacity(spans.len());
    let mut start = 0usize;
    let mut cur_key = std::sync::Arc::as_ptr(&spans[0].0) as usize;
    for (idx, (s, _, _)) in spans.iter().enumerate().skip(1) {
        let key = std::sync::Arc::as_ptr(s) as usize;
        if key != cur_key {
            groups.push((start, idx));
            start = idx;
            cur_key = key;
        }
    }
    groups.push((start, spans.len()));
    groups
}

impl Batch {
    pub(super) fn add(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>, address: usize, len: usize) {
        crate::phase2_prof::inc(crate::phase2_prof::c::BADD_CALLS);
        if len == 0 || shadow.in_place() {
            return;
        }
        let end = address + len;
        let key = std::sync::Arc::as_ptr(shadow) as usize;
        if self.last_ahead.contains(key, address, end) {
            crate::phase2_prof::inc(crate::phase2_prof::c::BADD_HIT_LAST);
            return;
        }
        if let Some((from, to)) = self
            .ahead
            .get(&key)
            .and_then(|ranges| spans_covering_range(ranges, address, end))
        {
            crate::phase2_prof::inc(crate::phase2_prof::c::BADD_HIT_AHEAD);
            self.last_ahead.insert(key, from, to);
            return;
        }
        if self.clean.contains(key, address, end) {
            return;
        }
        crate::phase2_prof::inc(crate::phase2_prof::c::BADD_PUSHED);
        let indices = self.index.entry(key).or_default();
        if indices.is_empty() {
            indices.push(self.refreshes.len());
            self.refreshes.push((shadow.clone(), address, end));
            return;
        }
        // Fast path for the common single-span case: extend in place when
        // within `REFRESH_GAP_BYTES` without allocating or sorting.
        if indices.len() == 1 {
            let pos = indices[0];
            let r = &mut self.refreshes[pos];
            if r.1 < r.2
                && address <= r.2.saturating_add(REFRESH_GAP_BYTES)
                && r.1 <= end.saturating_add(REFRESH_GAP_BYTES)
            {
                r.1 = r.1.min(address);
                r.2 = r.2.max(end);
                return;
            }
        }
        // Multi-span or new disjoint sub-interval: append, sort this copy's
        // slots by start address, and coalesce neighbors within
        // `REFRESH_GAP_BYTES`. Absorbed entries are tombstoned as `(0, 0)` so
        // other copies' indices in `self.index` remain stable.
        let new_pos = self.refreshes.len();
        self.refreshes.push((shadow.clone(), address, end));
        indices.push(new_pos);
        indices.sort_unstable_by_key(|&pos| self.refreshes[pos].1);
        let mut out = 0usize;
        for i in 0..indices.len() {
            let pos = indices[i];
            let (from, to) = (self.refreshes[pos].1, self.refreshes[pos].2);
            if from >= to {
                continue;
            }
            if out > 0 {
                let prev_pos = indices[out - 1];
                let prev_to = self.refreshes[prev_pos].2;
                if from <= prev_to.saturating_add(REFRESH_GAP_BYTES) {
                    self.refreshes[prev_pos].2 = prev_to.max(to);
                    self.refreshes[pos].1 = 0;
                    self.refreshes[pos].2 = 0;
                    continue;
                }
            }
            indices[out] = pos;
            out += 1;
        }
        indices.truncate(out);
        while indices.len() > MAX_REFRESH_SPANS_PER_SHADOW {
            let mut best = 0usize;
            let mut best_gap = usize::MAX;
            for i in 0..indices.len() - 1 {
                let a_to = self.refreshes[indices[i]].2;
                let b_from = self.refreshes[indices[i + 1]].1;
                let gap = b_from.saturating_sub(a_to);
                if gap < best_gap {
                    best_gap = gap;
                    best = i;
                }
            }
            let keep = indices[best];
            let drop_pos = indices[best + 1];
            self.refreshes[keep].2 = self.refreshes[keep].2.max(self.refreshes[drop_pos].2);
            self.refreshes[drop_pos].1 = 0;
            self.refreshes[drop_pos].2 = 0;
            indices.remove(best + 1);
        }
    }

    /// Before shaders are given a range of `shadow`'s copy: its pending
    /// refreshes are done, the others stay pending.
    pub(super) fn flush_one(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>) {
        // From here on it is refreshed around what the shaders write. (What
        // is in front of all the steps was, up to here.)
        let key = std::sync::Arc::as_ptr(shadow) as usize;
        self.clean.remove_copy(key);
        if !self.front {
            self.ahead.remove(&key);
            self.last_ahead.remove_copy(key);
        }
        let Some(positions) = self.index.remove(&key) else {
            return;
        };
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        let mut count = 0u64;
        for pos in positions {
            let (ref s, from, to) = self.refreshes[pos];
            if from >= to {
                continue;
            }
            let s = s.clone();
            // Tombstone the slot so other copies' indices in `self.index` stay valid.
            self.refreshes[pos].1 = 0;
            self.refreshes[pos].2 = 0;
            if !(crate::watch::light() && s.nothing_new(from, to - from)) {
                Self::update(&s, from, to);
            }
            #[cfg(feature = "diagnostics")]
            {
                count += 1;
            }
        }
        #[cfg(feature = "diagnostics")]
        if count > 0 {
            let ns = started.elapsed().as_nanos() as u64;
            SPLIT[6].fetch_add(ns, Ordering::Relaxed);
            SPLIT[9].fetch_add(ns, Ordering::Relaxed);
            SPLIT[10].fetch_add(count, Ordering::Relaxed);
        }
    }

    /// Brings `[from, to)` of a copy up to date, timed.
    fn update(shadow: &crate::shadow::Shadow, from: usize, to: usize) {
        let started = std::time::Instant::now();
        let _one = crate::timeline::span("a copy's refresh");
        let copied = shadow.update(from, to - from);
        crate::phase2_prof::inc(crate::phase2_prof::c::UPD_CALLS);
        if copied == 0 {
            crate::phase2_prof::inc(crate::phase2_prof::c::UPD_ZERO_BYTES);
        } else {
            crate::phase2_prof::inc_by(crate::phase2_prof::c::UPD_COPIED_BYTES, copied as u64);
        }
        crate::wc::up(from, copied as u64);
        let us = started.elapsed().as_micros() as u64;
        #[cfg(feature = "diagnostics")]
        crate::copystat::range(from, to - from, us, 0);
        PREPARING[0].fetch_add(us, Ordering::Relaxed);
        PREPARING[1].fetch_add(copied as u64, Ordering::Relaxed);
    }

    /// Whether `staging` is still to be refreshed in this submission (and
    /// notes it refreshed).
    #[cfg_attr(not(test), allow(dead_code))]
    fn texture_due<T>(&mut self, staging: &std::sync::Arc<T>) -> bool {
        let key = std::sync::Arc::as_ptr(staging) as *const () as usize;
        self.textures.insert(key, None).is_none()
    }

    /// 记录纹理对应的客体内存范围，便于局部写仅失效重叠纹理；已登记时 O(1) 短路跳过 `staging.memory()`。
    pub(super) fn texture_due_at(&mut self, staging: &std::sync::Arc<crate::texture::Staging>) -> bool {
        use std::collections::hash_map::Entry;
        let key = std::sync::Arc::as_ptr(staging) as *const () as usize;
        match self.textures.entry(key) {
            Entry::Occupied(_) => false,
            Entry::Vacant(slot) => {
                let (at, len) = staging.memory();
                let range = (len > 0).then(|| (at, at.saturating_add(len)));
                slot.insert(range);
                true
            }
        }
    }

    /// 补刷挂起的后置预刷失效（在 `copy_mapped`/`work()` 完成后执行，关闭后台预刷并发窗口）。
    #[inline]
    fn flush_pending_pre_invalidation(&mut self) {
        if self.pending_pre_inv_all {
            self.pending_pre_inv_all = false;
            self.pending_pre_inv_ranges.clear();
            crate::texture::invalidate_prerefresh_all();
        } else if !self.pending_pre_inv_ranges.is_empty() {
            for (from, to) in self.pending_pre_inv_ranges.drain(..) {
                crate::texture::invalidate_prerefresh_range(from, to);
            }
        }
    }

    /// Before a step that writes unknown title memory: pending refreshes are
    /// done first, and all cached clean/ahead/texture state is cleared.
    pub(super) fn title_written(&mut self) {
        self.flush();
        self.ahead.clear();
        self.last_ahead.clear();
        self.clean.clear();
        self.textures.clear();
        self.pending_pre_inv_all = true;
        self.pending_pre_inv_ranges.clear();
        crate::texture::invalidate_prerefresh_all();
    }

    /// 在 `Step::Copy` / `Step::Placed` 写已知客体区间 `[dst, dst + len)` 之前：
    /// 先刷清当前挂起刷新（严守不跨写合并契约），随后仅精准失效与写入区间及其物理页别名
    /// 重叠的 `ahead`/`clean`/`textures` 缓存条目，避免每次小拷贝导致全批次上百副本空刷。
    pub(super) fn title_written_range(&mut self, dst: usize, len: usize, extra_shadow: Option<usize>) {
        self.flush();
        if let Some(key) = extra_shadow {
            self.ahead.remove(&key);
            self.last_ahead.remove_copy(key);
            self.clean.remove_copy(key);
        }
        if len == 0 {
            return;
        }
        let Some(end) = dst.checked_add(len) else {
            self.ahead.clear();
            self.last_ahead.clear();
            self.clean.clear();
            self.textures.clear();
            self.pending_pre_inv_all = true;
            self.pending_pre_inv_ranges.clear();
            crate::texture::invalidate_prerefresh_all();
            return;
        };
        self.invalidate_span(dst, end);
        const BLOCK: usize = crate::land::BLOCK;
        let lo = dst / BLOCK * BLOCK;
        for (_, others) in crate::inplace::shown_elsewhere(lo, end) {
            for at in others {
                self.invalidate_span(at, at.saturating_add(BLOCK));
            }
        }
    }

    fn invalidate_span(&mut self, from: usize, to: usize) {
        if from >= to {
            return;
        }
        self.last_ahead.invalidate_range(from, to);
        self.ahead.retain(|_, list| {
            list.retain(|&(a, b)| !(a < to && from < b));
            !list.is_empty()
        });
        self.clean.invalidate_range(from, to);
        self.textures.retain(|_, range| match *range {
            Some((a, b)) => !(a < to && from < b),
            None => false,
        });
        crate::texture::invalidate_prerefresh_range(from, to);
        if !self.pending_pre_inv_all {
            self.pending_pre_inv_ranges.push((from, to));
        }
    }

    /// 单遍锁 `list.deferred()` 融合构建提交计划（`watch::once() && refresh_front() && closed_plan()` 热路径），
    /// 同步产出 `ask_ranges` / `stale_spans` / 按 `Shadow` 预分组的 `front_groups` 与去重纹理 `due`。
    pub(super) fn plan_submission(
        &mut self,
        runs: &[&HostList],
        parts: &[usize],
        behind: bool,
    ) -> SubmissionPlan {
        let textures = wide_textures();
        let mut due = Vec::new();
        let (ask_ranges, stale_spans, front_groups) = PLAN_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            let mut last = (0usize, 0usize);
            let mut part = 1u32;
            for (n, list) in runs.iter().enumerate() {
                if parts.contains(&n) {
                    part += 1;
                }
                let deferred = list.deferred();
                if let Some(front) = deferred.closed_front.as_ref() {
                    for staging in &front.textures {
                        if self.texture_due_at(staging) {
                            due.push(staging.clone());
                        }
                    }
                    scratch.add_front(front, part, true, behind, &mut last);
                } else {
                    let local = list_front_inner(&deferred.copies, textures, false);
                    for staging in &local.textures {
                        if self.texture_due_at(staging) {
                            due.push(staging.clone());
                        }
                    }
                    scratch.add_front(&local, part, true, behind, &mut last);
                }
            }
            scratch.finish(true)
        });
        SubmissionPlan {
            ask_ranges,
            stale_spans,
            front_groups,
            due,
        }
    }

    /// 消费由 [`Batch::plan_submission`] 预先单遍规划好的前置刷新分组与纹理列表，
    /// 直接进入单遍融合快筛规划与统一扁平 LPT 并行刷新。
    pub(super) fn refresh_front_planned(
        &mut self,
        list_count: usize,
        front_groups: Vec<(std::sync::Arc<crate::shadow::Shadow>, Vec<(usize, usize)>)>,
        due: Vec<std::sync::Arc<crate::texture::Staging>>,
    ) {
        crate::phase2_prof::inc_by(crate::phase2_prof::c::SUBMIT_LISTS, list_count as u64);
        let planning = crate::timeline::span("refreshes in front: the steps gathered");
        self.refresh_spans_grouped(front_groups, due, planning);
    }

    /// Before the steps of `runs` ([`refresh_front`]), a new part of the
    /// submission beginning at each of `parts`.
    pub(super) fn refresh_front(&mut self, runs: &[&HostList], parts: &[usize]) {
        crate::phase2_prof::inc_by(crate::phase2_prof::c::SUBMIT_LISTS, runs.len() as u64);
        let mut planning = crate::timeline::span("refreshes in front: the steps gathered");
        let mut due = Vec::new();
        if closed_plan() {
            let front_groups = {
                let _p2_rfp = crate::phase2_prof::span(crate::phase2_prof::t::RF_PLAN);
                let textures = wide_textures();
                PLAN_SCRATCH.with(|cell| {
                    let mut scratch = cell.borrow_mut();
                    let mut last = (0usize, 0usize);
                    let mut part = 1u32;
                    for (n, list) in runs.iter().enumerate() {
                        if parts.contains(&n) {
                            part += 1;
                        }
                        let deferred = list.deferred();
                        if let Some(front) = deferred.closed_front.as_ref() {
                            for staging in &front.textures {
                                if self.texture_due_at(staging) {
                                    due.push(staging.clone());
                                }
                            }
                            scratch.add_front(front, part, false, false, &mut last);
                        } else {
                            let local = list_front_inner(&deferred.copies, textures, false);
                            for staging in &local.textures {
                                if self.texture_due_at(staging) {
                                    due.push(staging.clone());
                                }
                            }
                            scratch.add_front(&local, part, false, false, &mut last);
                        }
                    }
                    scratch.finish(false).2
                })
            };
            self.refresh_spans_grouped(front_groups, due, planning);
            return;
        }
        // Renderer port #6: each list's part made on the threads beside, and
        // joined here in order (`list_front`, `join_fronts_grouped`): one submission
        // a frame has most of the frame's steps, 3-6 ms of this alone (run
        // guard-4).
        let steps: usize = runs.iter().map(|list| list.deferred().copies.len()).sum();
        if crate::watch::port_guard_plan() && runs.len() >= 2 && steps >= WIDE_PLAN_STEPS {
            #[derive(Clone, Copy)]
            struct Lists(*const *const HostList, usize);
            // SAFETY: the lists outlive the call, which waits for every job.
            unsafe impl Send for Lists {}
            unsafe impl Sync for Lists {}
            let lists: Vec<*const HostList> = runs.iter().map(|&list| std::ptr::from_ref(list)).collect();
            let at = Lists(lists.as_ptr(), lists.len());
            let fronts: Vec<SyncSlot<ListFront>> = (0..runs.len())
                .map(|_| SyncSlot(std::cell::UnsafeCell::new(None)))
                .collect();
            let textures = wide_textures();
            let at_ref = &at;
            crate::shadow::wide_each(runs.len(), |n| {
                // SAFETY: as above; a list's deferred steps are behind its lock.
                let list = unsafe { &**at_ref.0.add(n) };
                debug_assert!(n < at_ref.1);
                let front = list_front_inner(&list.deferred().copies, textures, false);
                // SAFETY: `wide_each` 将每个下标 `n` 仅分发给单一线程一次。
                unsafe { *fronts[n].0.get() = Some(front) };
            });
            drop(lists);
            planning.next("refreshes in front: the spans");
            let fronts: Vec<ListFront> = fronts
                .into_iter()
                .map(|slot| slot.0.into_inner().unwrap_or_default())
                .collect();
            for front in &fronts {
                for staging in &front.textures {
                    if self.texture_due_at(staging) {
                        due.push(staging.clone());
                    }
                }
            }
            let front_groups = join_fronts_grouped(&fronts, parts);
            self.refresh_spans_grouped(front_groups, due, planning);
            return;
        }
        let mut copies: ByCopy<std::sync::Arc<crate::shadow::Shadow>> = ByCopy::default();
        let mut touches = Vec::new();
        for (n, list) in runs.iter().enumerate() {
            if parts.contains(&n) {
                touches.push(Touch::Part);
            }
            let mut last = 0;
            for step in &list.deferred().copies {
                match step {
                    Step::Refresh(shadow, at, len) => {
                        if shadow.in_place() || *len == 0 {
                            continue;
                        }
                        let key = std::sync::Arc::as_ptr(shadow) as usize;
                        if key != last {
                            copies.entry(key).or_insert_with(|| shadow.clone());
                            last = key;
                        }
                        touches.push(Touch::Refresh(key, *at, *at + *len));
                    }
                    Step::GpuWrite(shadow, ..) => touches.push(Touch::Write(std::sync::Arc::as_ptr(shadow) as usize)),
                    Step::Texture(upload) if wide_textures() => {
                        if self.texture_due_at(&upload.staging) {
                            due.push(upload.staging.clone());
                        }
                    }
                    _ => {}
                }
            }
        }
        planning.next("refreshes in front: the spans");
        let spans: Vec<_> = front_spans(touches.into_iter())
            .into_iter()
            .filter_map(|(key, from, to)| Some((copies.get(&key)?.clone(), from, to)))
            .collect();
        self.refresh_spans_grouped(group_flat_spans(spans), due, planning);
    }

    /// 扁平化并行执行前置缓冲切片与纹理刷新：
    /// 1) 登记 `ahead`/`clean_marks`；
    /// 2) 阶段 A 单遍融合 `plan_refresh_if_changed`：单次 `copied.lock()` 内完成快筛（全干净直接跳过）
    ///    与脏段 256 KiB 互斥切片规划，消除旧两遍锁与两轮 `wide_each`；
    /// 3) 阶段 B 将全部纹理与缓冲切片按权降序统一排入单次扁平 `wide_each`（已预刷纹理降权免唤醒）；
    /// 4) 阶段 C 批末按副本一次性合并 `card_changed_runs` 与可选诊断复核。
    fn refresh_spans_grouped(
        &mut self,
        front_groups: Vec<(std::sync::Arc<crate::shadow::Shadow>, Vec<(usize, usize)>)>,
        due: Vec<std::sync::Arc<crate::texture::Staging>>,
        planning: crate::timeline::Span,
    ) {
        planning.end();
        self.front = true;
        self.flush_pending_pre_invalidation();
        if front_groups.is_empty() && due.is_empty() {
            return;
        }
        let mut total_spans = 0usize;
        let mut clean_marks: Vec<(usize, usize, usize)> = Vec::new();
        for (shadow, spans) in &front_groups {
            total_spans += spans.len();
            let key = std::sync::Arc::as_ptr(shadow) as usize;
            let can_clean = !shadow.in_place() && !shadow.unwatched() && !shadow.writes_pending();
            let ahead_entry = self.ahead.entry(key).or_default();
            for &(from, to) in spans {
                insert_exact_span(ahead_entry, from, to);
                if can_clean && from < to {
                    clean_marks.push((key, from, to));
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        {
            FLUSHES[0].fetch_add(1, Ordering::Relaxed);
            FLUSHES[1].fetch_add(total_spans as u64, Ordering::Relaxed);
        }
        let _flush = crate::timeline::span("refreshes of copies");
        let started = std::time::Instant::now();
        let before = [0, 2].map(|i| PREPARING[i].load(Ordering::Relaxed));

        // 若未启用 `watch::once()`（单提交一次询问），提前合并一次 `ask_ahead`；
        // `watch::once()` 开启时本提交已由 `ask_once` 填充日志，跳过冗余区间收集。
        let mut asked_ahead = false;
        if !crate::watch::once() && total_spans > 1 {
            let _p2_rfa = crate::phase2_prof::span(crate::phase2_prof::t::RF_ASK_AHEAD);
            let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(total_spans);
            for (shadow, spans) in &front_groups {
                if shadow.asked_ahead() {
                    ranges.extend_from_slice(spans);
                }
            }
            if !ranges.is_empty() {
                crate::watch::ask_ahead(&ranges);
                asked_ahead = true;
            }
        }

        // 阶段 A：单遍融合快筛 + 切片规划（单次 `Shadow::copied` 锁，全干净直接 O(1) 跳过）。
        let plan_group = |shadow: &std::sync::Arc<crate::shadow::Shadow>, spans: &[(usize, usize)]| {
            let _p2_rfb = crate::phase2_prof::span(crate::phase2_prof::t::RF_BUF_UPD);
            let plan_started = std::time::Instant::now();
            let planned = shadow.plan_refresh_if_changed(spans);
            if !planned.per_span.is_empty() {
                let plan_us = plan_started.elapsed().as_micros() as u64;
                let mut total_copied = 0usize;
                for &(from, _to, copied) in &planned.per_span {
                    crate::phase2_prof::inc(crate::phase2_prof::c::UPD_CALLS);
                    if copied == 0 {
                        crate::phase2_prof::inc(crate::phase2_prof::c::UPD_ZERO_BYTES);
                    } else {
                        crate::phase2_prof::inc_by(
                            crate::phase2_prof::c::UPD_COPIED_BYTES,
                            copied as u64,
                        );
                    }
                    crate::wc::up(from, copied as u64);
                    total_copied += copied;
                    #[cfg(feature = "diagnostics")]
                    if copied == 0 {
                        crate::copystat::range(from, _to.saturating_sub(from), plan_us, 0);
                    }
                }
                if plan_us > 0 {
                    PREPARING[0].fetch_add(plan_us, Ordering::Relaxed);
                }
                if total_copied > 0 {
                    PREPARING[1].fetch_add(total_copied as u64, Ordering::Relaxed);
                }
            }
            planned
        };

        // 仅当副本数 `>= 12` 或总区间数 `>= 96`（且至少 2 个副本）时启用 `wide_each` 并行单遍规划；
        // 小批直接在提交线程内联完成，避免微批频繁唤醒自旋工作线程与录制线程争核。
        let parallel_plan = should_parallel_plan(wide_refresh(), front_groups.len(), total_spans);
        let planned_list: Vec<crate::shadow::PlannedRefresh> = if parallel_plan {
            let slots: Vec<SyncSlot<crate::shadow::PlannedRefresh>> = (0..front_groups.len())
                .map(|_| SyncSlot(std::cell::UnsafeCell::new(None)))
                .collect();
            crate::shadow::wide_each(front_groups.len(), |i| {
                let (ref shadow, ref spans) = front_groups[i];
                let planned = plan_group(shadow, spans);
                // SAFETY: `wide_each` 将每个下标 `i` 仅分发给唯一线程一次。
                unsafe { *slots[i].0.get() = Some(planned) };
            });
            slots.into_iter().filter_map(|s| s.0.into_inner()).collect()
        } else {
            front_groups
                .iter()
                .map(|(shadow, spans)| plan_group(shadow, spans))
                .collect()
        };

        #[cfg(feature = "diagnostics")]
        {
            let skipped_spans: usize = planned_list.iter().map(|p| p.skipped_spans).sum();
            FLUSHES[2].fetch_add(skipped_spans as u64, Ordering::Relaxed);
            FLUSHES[3].fetch_add(total_spans.saturating_sub(skipped_spans) as u64, Ordering::Relaxed);
        }

        struct PlannedGroup {
            shadow: std::sync::Arc<crate::shadow::Shadow>,
            chunk_start: usize,
            chunk_end: usize,
            check_ranges: Vec<(usize, usize)>,
        }

        /// `refresh_front` LPT 细分阈值与子切片上限：将 `[256 KiB, 512 KiB)` 或更大单段按 64 KiB 页界拆为
        /// `128 KiB` 升序切片，消灭单核长尾且保持 `finish_card_changed_runs` 合并语义与 `pending` 边界不变量。
        const SUB_SPLIT_THRESHOLD: usize = 256 << 10;
        const SUB_SPLIT_MAX_BYTES: usize = 128 << 10;
        let mut groups: Vec<PlannedGroup> = Vec::with_capacity(front_groups.len());
        let mut all_chunks: Vec<(usize, crate::shadow::RefreshChunk)> = Vec::new();
        let mut sub_buf: Vec<crate::shadow::RefreshChunk> = Vec::new();
        for ((shadow, spans), planned) in front_groups.into_iter().zip(planned_list) {
            recycle_span_vec(spans);
            if planned.chunks.is_empty() && planned.check_ranges.is_empty() {
                continue;
            }
            let group_idx = groups.len();
            let chunk_start = all_chunks.len();
            for chunk in planned.chunks {
                if chunk.len() >= SUB_SPLIT_THRESHOLD {
                    sub_buf.clear();
                    chunk.split_page_aligned(SUB_SPLIT_MAX_BYTES, &mut sub_buf);
                    for sub in sub_buf.drain(..) {
                        all_chunks.push((group_idx, sub));
                    }
                } else {
                    all_chunks.push((group_idx, chunk));
                }
            }
            let chunk_end = all_chunks.len();
            groups.push(PlannedGroup {
                shadow,
                chunk_start,
                chunk_end,
                check_ranges: planned.check_ranges,
            });
        }

        // 阶段 B：用历史实测每 KiB 耗时 EMA 修正 LPT 权重，将全部纹理刷新与缓冲切片按预估耗时降序排入单次扁平 `wide_each`。
        #[derive(Clone, Copy)]
        enum FlatJob {
            Texture {
                idx: usize,
                bytes: usize,
                preready: bool,
                weight: u64,
            },
            Buffer {
                chunk_idx: usize,
                weight: u64,
            },
        }
        impl FlatJob {
            #[inline]
            fn weight(self) -> u64 {
                match self {
                    FlatJob::Texture { weight, .. } | FlatJob::Buffer { weight, .. } => weight,
                }
            }
        }

        let tex_ns_per_kib = TEX_NS_PER_KIB_EMA.load(Ordering::Relaxed);
        let buf_ns_per_kib = BUF_NS_PER_KIB_EMA.load(Ordering::Relaxed);
        let cur_frame = crate::frame::current();
        let mut jobs: Vec<FlatJob> = Vec::with_capacity(due.len() + all_chunks.len());
        let mut all_tex_preready = true;
        for (idx, tex) in due.iter().enumerate() {
            let preready = tex.is_prerefresh_ready(cur_frame);
            if !preready {
                all_tex_preready = false;
            }
            let bytes = tex.memory().1;
            let weight = if preready {
                1
            } else {
                estimated_refresh_weight(bytes, tex_ns_per_kib)
            };
            jobs.push(FlatJob::Texture {
                idx,
                bytes,
                preready,
                weight,
            });
        }
        for (chunk_idx, (_, chunk)) in all_chunks.iter().enumerate() {
            jobs.push(FlatJob::Buffer {
                chunk_idx,
                weight: estimated_refresh_weight(chunk.len(), buf_ns_per_kib),
            });
        }
        if jobs.len() > 1 {
            jobs.sort_unstable_by_key(|job| std::cmp::Reverse(job.weight()));
        }

        let mut chunk_dirty: Vec<SyncSlot<Vec<(usize, usize)>>> = (0..all_chunks.len())
            .map(|_| SyncSlot(std::cell::UnsafeCell::new(None)))
            .collect();

        if !jobs.is_empty() {
            let run_job = |j: usize| match jobs[j] {
                FlatJob::Texture { idx, bytes, preready, .. } => {
                    let _p2_rft = crate::phase2_prof::span(crate::phase2_prof::t::RF_TEX_REF);
                    let tex_started = (!preready && bytes >= EMA_MIN_SAMPLE_BYTES).then(std::time::Instant::now);
                    due[idx].refresh();
                    if let Some(t0) = tex_started {
                        record_cost_ema(&TEX_NS_PER_KIB_EMA, bytes, t0.elapsed().as_nanos() as u64);
                    }
                }
                FlatJob::Buffer { chunk_idx, .. } => {
                    let _p2_rfb = crate::phase2_prof::span(crate::phase2_prof::t::RF_BUF_UPD);
                    let _one = crate::timeline::span("a copy's refresh");
                    let chunk_started = std::time::Instant::now();
                    let (group_idx, ref chunk) = all_chunks[chunk_idx];
                    let dirty = groups[group_idx].shadow.execute_refresh_chunk(chunk);
                    let elapsed_ns = chunk_started.elapsed().as_nanos() as u64;
                    let us = elapsed_ns / 1000;
                    record_cost_ema(&BUF_NS_PER_KIB_EMA, chunk.len(), elapsed_ns);
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::range(chunk.from, chunk.len(), us, 0);
                    if us > 0 {
                        PREPARING[0].fetch_add(us, Ordering::Relaxed);
                    }
                    if !dirty.is_empty() {
                        // SAFETY: 每个 `chunk_idx` 在 `jobs` 中唯一出现，仅由单一线程写入一次。
                        unsafe { *chunk_dirty[chunk_idx].0.get() = Some(dirty) };
                    }
                }
            };
            // 若全部作业均为已完成异步预刷的轻量纹理 O(1) 校验（无缓冲切片），直接内联执行，免除 `wide_each` 唤醒/join 长尾。
            let inline_fast = jobs.len() == 1
                || !wide_refresh()
                || (all_chunks.is_empty() && all_tex_preready && jobs.len() <= 32);
            if inline_fast {
                (0..jobs.len()).for_each(run_job);
            } else {
                crate::shadow::wide_each(jobs.len(), run_job);
            }
        }

        // 阶段 C：批末按副本一次性合并显存侧脏区间（切片已按起址升序排列）与诊断复核。
        for group in &groups {
            let slice = &mut chunk_dirty[group.chunk_start..group.chunk_end];
            if slice
                .iter_mut()
                .any(|slot| slot.0.get_mut().as_ref().is_some_and(|v| !v.is_empty()))
            {
                let runs = slice
                    .iter_mut()
                    .filter_map(|slot| slot.0.get_mut().as_deref())
                    .flatten()
                    .copied();
                group.shadow.finish_card_changed_runs(runs);
            }
            for &(from, to) in &group.check_ranges {
                group.shadow.finish_refresh_check(from, to);
            }
        }

        if asked_ahead {
            crate::watch::ask_ahead_done();
        }
        for (key, from, to) in clean_marks {
            self.clean.insert(key, from, to);
        }
        // The time counted is the time it took, not the threads' sum.
        let took = started.elapsed().as_micros() as u64;
        let summed = [0, 2]
            .map(|i| PREPARING[i].load(Ordering::Relaxed))
            .iter()
            .zip(before)
            .map(|(now, was)| now.saturating_sub(was))
            .collect::<Vec<_>>();
        PREPARING[2].fetch_sub(summed[1], Ordering::Relaxed);
        PREPARING[0].fetch_sub(summed[0], Ordering::Relaxed);
        PREPARING[0].fetch_add(took, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        SPLIT[6].fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }

    /// 并行快筛 `spans` 中真正需要刷新的脏区间（按 64 条/块分片，无锁写位图）。
    fn filter_changed_wide(spans: &mut Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>) {
        const CHUNK: usize = 64;
        let chunks = spans.len().div_ceil(CHUNK);
        let keep: Vec<std::sync::atomic::AtomicBool> =
            (0..spans.len()).map(|_| std::sync::atomic::AtomicBool::new(false)).collect();
        let spans_ptr = spans.as_ptr() as usize;
        let spans_len = spans.len();
        let keep_ptr = keep.as_ptr() as usize;
        crate::shadow::wide_each(chunks, move |c| {
            let lo = c * CHUNK;
            let hi = (lo + CHUNK).min(spans_len);
            // SAFETY: `spans` 与 `keep` 在 `wide_each` 返回前均有效，且各 chunk 区间严格互斥。
            let spans_slice = unsafe {
                std::slice::from_raw_parts(
                    spans_ptr as *const (std::sync::Arc<crate::shadow::Shadow>, usize, usize),
                    spans_len,
                )
            };
            let keep_slice = unsafe {
                std::slice::from_raw_parts(keep_ptr as *const std::sync::atomic::AtomicBool, spans_len)
            };
            for i in lo..hi {
                let (shadow, from, to) = &spans_slice[i];
                if !shadow.nothing_new(*from, *to - *from) {
                    keep_slice[i].store(true, Ordering::Relaxed);
                }
            }
        });
        let mut idx = 0usize;
        spans.retain(|_| {
            let k = keep[idx].load(Ordering::Relaxed);
            idx += 1;
            k
        });
    }

    /// Before the steps of `runs` ([`ahead_of_writes`]); copies and fills
    /// that `taken` names are not done on the CPU.
    pub(super) fn refresh_ahead(&mut self, runs: &[&HostList], taken: impl Fn(&HostList, usize) -> bool) {
        let mut copies: ByCopy<std::sync::Arc<crate::shadow::Shadow>> = ByCopy::default();
        let mut touches = Vec::new();
        'steps: for list in runs {
            for (i, step) in list.deferred().copies.iter().enumerate() {
                touches.push(match step {
                    Step::Refresh(shadow, at, len) => {
                        if shadow.in_place() || *len == 0 {
                            Touch::Nothing
                        } else {
                            let key = std::sync::Arc::as_ptr(shadow) as usize;
                            copies.entry(key).or_insert_with(|| shadow.clone());
                            Touch::Refresh(key, *at, *at + *len)
                        }
                    }
                    Step::GpuWrite(shadow, ..) => Touch::Write(std::sync::Arc::as_ptr(shadow) as usize),
                    Step::Copy(..) if taken(list, i) => Touch::Nothing,
                    Step::Copy(..) | Step::Run(_) | Step::Placed(_) => break 'steps,
                    _ => Touch::Nothing,
                });
            }
        }
        let mut due: Vec<_> = written_spans(touches.into_iter())
            .into_iter()
            .filter_map(|(key, from, to)| Some((copies.get(&key)?.clone(), from, to)))
            .collect();
        if due.is_empty() {
            return;
        }
        let mut clean_marks: Vec<(usize, usize, usize)> = Vec::with_capacity(due.len());
        for (shadow, from, to) in &due {
            let key = std::sync::Arc::as_ptr(shadow) as usize;
            insert_exact_span(self.ahead.entry(key).or_default(), *from, *to);
            if *from < *to && !shadow.in_place() && !shadow.unwatched() && !shadow.writes_pending() {
                clean_marks.push((key, *from, *to));
            }
        }
        #[cfg(feature = "diagnostics")]
        let began = std::time::Instant::now();
        let started = std::time::Instant::now();
        let before = PREPARING[0].load(Ordering::Relaxed);
        let groups = group_spans_by_shadow(&mut due);
        if groups.len() == 1 {
            let (lo, hi) = groups[0];
            let shadow = &due[lo].0;
            for &(_, from, to) in &due[lo..hi] {
                if !shadow.nothing_new(from, to - from) {
                    Self::update(shadow, from, to);
                }
            }
        } else if groups.len() > 1 {
            crate::shadow::wide_each(groups.len(), move |g| {
                let (lo, hi) = groups[g];
                let shadow = &due[lo].0;
                for &(_, from, to) in &due[lo..hi] {
                    if !shadow.nothing_new(from, to - from) {
                        Self::update(shadow, from, to);
                    }
                }
            });
        }
        for (key, from, to) in clean_marks {
            self.clean.insert(key, from, to);
        }
        // The time counted is the time it took, not the threads' sum.
        let summed = PREPARING[0].load(Ordering::Relaxed).saturating_sub(before);
        PREPARING[0].fetch_sub(
            summed.saturating_sub(started.elapsed().as_micros() as u64),
            Ordering::Relaxed,
        );
        #[cfg(feature = "diagnostics")]
        {
            let ns = began.elapsed().as_nanos() as u64;
            SPLIT[6].fetch_add(ns, Ordering::Relaxed);
            SPLIT[9].fetch_add(ns, Ordering::Relaxed);
        }
    }

    /// The fills noted are done.
    pub(super) fn fill(&mut self) {
        // Below this many the threads cost more than they save.
        const FEW: usize = 96;
        const PART: usize = 64;
        if self.fills.is_empty() {
            return;
        }
        let started = std::time::Instant::now();
        if self.fills.len() < FEW {
            for (dst, src, len) in self.fills.drain(..) {
                copy_mapped(dst as *mut u8, src as *const u8, len, false);
            }
        } else {
            let fills = std::mem::take(&mut self.fills);
            crate::shadow::wide_each(fills.len().div_ceil(PART), move |i| {
                for &(dst, src, len) in fills.iter().skip(i * PART).take(PART) {
                    copy_mapped(dst as *mut u8, src as *const u8, len, false);
                }
            });
        }
        let took = started.elapsed();
        PREPARING[0].fetch_add(took.as_micros() as u64, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        SPLIT[7].fetch_add(took.as_nanos() as u64, Ordering::Relaxed);
    }

    /// The textures due are brought up to date.
    pub(super) fn refresh_textures(&mut self) {
        self.flush_pending_pre_invalidation();
        if self.due.is_empty() {
            return;
        }
        if self.due.len() < 2 || !wide_textures() {
            self.due.drain(..).for_each(|staging| staging.refresh());
            return;
        }
        let cur_frame = crate::frame::current();
        if self.due.len() <= 32 && self.due.iter().all(|s| s.is_prerefresh_ready(cur_frame)) {
            self.due.drain(..).for_each(|staging| staging.refresh());
            return;
        }
        let _textures = crate::timeline::span("textures brought up to date");
        // The time counted is the time it took, not the threads' sum.
        let started = std::time::Instant::now();
        let before = PREPARING[2].load(Ordering::Relaxed);
        let mut due = std::mem::take(&mut self.due);
        due.sort_unstable_by_key(|a| {
            let w = if a.is_prerefresh_ready(cur_frame) { 1 } else { a.memory().1.max(2) };
            std::cmp::Reverse(w)
        });
        crate::shadow::wide_each(due.len(), move |i| due[i].refresh());
        let summed = PREPARING[2].load(Ordering::Relaxed).saturating_sub(before);
        PREPARING[2].fetch_sub(summed.saturating_sub(started.elapsed().as_micros() as u64), Ordering::Relaxed);
    }

    pub(super) fn flush(&mut self) {
        self.refresh_textures();
        self.index.clear();
        self.refreshes.retain(|(_, from, to)| from < to);
        if self.refreshes.is_empty() {
            return;
        }
        #[cfg(feature = "diagnostics")]
        let (began, all) = (std::time::Instant::now(), self.refreshes.len());
        let _flush = crate::timeline::span("refreshes of copies");
        self.flush_all();
        #[cfg(feature = "diagnostics")]
        {
            SPLIT[6].fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
            FLUSHES[0].fetch_add(1, Ordering::Relaxed);
            FLUSHES[1].fetch_add(all as u64, Ordering::Relaxed);
        }
    }

    fn flush_all(&mut self) {
        // 先记录所有候选干净区间，待本次刷新/验证完成后写入 `self.clean`。
        let mut clean_marks: Vec<(usize, usize, usize)> = Vec::with_capacity(self.refreshes.len());
        for (shadow, from, to) in &self.refreshes {
            if *from < *to && !shadow.in_place() && !shadow.unwatched() && !shadow.writes_pending() {
                clean_marks.push((std::sync::Arc::as_ptr(shadow) as usize, *from, *to));
            }
        }
        // 先过滤无脏副本（> FEW 并行快筛），全干净时跳过 `ask_ahead` 与工作线程唤醒。
        const FEW: usize = 256;
        let light = crate::watch::light();
        if light {
            let started = std::time::Instant::now();
            #[cfg(feature = "diagnostics")]
            let all = self.refreshes.len();
            if self.refreshes.len() <= FEW || !wide_refresh() {
                self.refreshes.retain(|(shadow, from, to)| !shadow.nothing_new(*from, *to - *from));
            } else {
                Self::filter_changed_wide(&mut self.refreshes);
            }
            PREPARING[0].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            FLUSHES[2].fetch_add((all - self.refreshes.len()) as u64, Ordering::Relaxed);
        }
        if self.refreshes.is_empty() {
            for (key, from, to) in clean_marks {
                self.clean.insert(key, from, to);
            }
            return;
        }
        // One write-watch asking for the copies that lie close together,
        // not one per copy.
        let ahead = self.refreshes.len() > 1;
        if ahead {
            let started = std::time::Instant::now();
            let ranges: Vec<(usize, usize)> = self
                .refreshes
                .iter()
                .filter(|r| r.0.asked_ahead())
                .map(|r| (r.1, r.2))
                .collect();
            crate::watch::ask_ahead(&ranges);
            PREPARING[0].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
        if wide_refresh() && self.refreshes.len() >= 4 {
            let mut refreshes = std::mem::take(&mut self.refreshes);
            let groups = group_spans_by_shadow(&mut refreshes);
            if groups.len() >= 2 {
                // Each copy on its own, several at a time: a copy's refresh
                // writes that copy and reads title memory, nothing of another's.
                // The time counted is the time it took, not the threads' sum.
                let started = std::time::Instant::now();
                let before = PREPARING[0].load(Ordering::Relaxed);
                #[cfg(feature = "diagnostics")]
                FLUSHES[3].fetch_add(refreshes.len() as u64, Ordering::Relaxed);
                if light {
                    // A number to a free thread, not a job to each copy.
                    crate::shadow::wide_each(groups.len(), move |g| {
                        let (lo, hi) = groups[g];
                        let shadow = &refreshes[lo].0;
                        for &(_, from, to) in &refreshes[lo..hi] {
                            Self::update(shadow, from, to);
                        }
                    });
                } else {
                    let refreshes = std::sync::Arc::new(refreshes);
                    let jobs: Vec<Box<dyn FnOnce() + Send>> = groups
                        .into_iter()
                        .map(|(lo, hi)| {
                            let refreshes = refreshes.clone();
                            Box::new(move || {
                                let shadow = &refreshes[lo].0;
                                for &(_, from, to) in &refreshes[lo..hi] {
                                    Self::update(shadow, from, to);
                                }
                            }) as Box<dyn FnOnce() + Send>
                        })
                        .collect();
                    crate::shadow::wide_run(jobs);
                }
                let summed = PREPARING[0].load(Ordering::Relaxed).saturating_sub(before);
                PREPARING[0].fetch_sub(
                    summed.saturating_sub(started.elapsed().as_micros() as u64),
                    Ordering::Relaxed,
                );
            } else {
                for (shadow, from, to) in refreshes {
                    Self::update(&shadow, from, to);
                }
            }
        } else {
            for (shadow, from, to) in self.refreshes.drain(..) {
                Self::update(&shadow, from, to);
            }
        }
        if ahead {
            crate::watch::ask_ahead_done();
        }
        for (key, from, to) in clean_marks {
            self.clean.insert(key, from, to);
        }
    }
}

#[cfg(test)]
mod refresh_tests {
    use super::Batch;
    use crate::shadow::Shadow;
    use std::sync::Arc;
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, FILE_MAP_WRITE, MEM_COMMIT, MEM_RESERVE, MapViewOfFile, PAGE_READWRITE,
        VirtualAlloc,
    };

    const PAGE: usize = 64 << 10;
    const MEM_WRITE_WATCH: u32 = 0x20_0000;

    /// Title memory for the tests (never given back: copies of it stay in
    /// the guards): write-watched, or a view of a section.
    fn title(len: usize, view: bool) -> usize {
        // SAFETY: plain allocations.
        let at = unsafe {
            if view {
                let section =
                    CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, len as u32, std::ptr::null());
                let at = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, len).Value as usize;
                // As the runtime tells of it.
                crate::title_memory_section(section as usize, len as u64, true);
                crate::title_memory_remapped(at, len);
                crate::title_memory_view(at, len, section as usize, 0);
                at
            } else {
                VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) as usize
            }
        };
        assert_ne!(at, 0);
        at
    }

    /// Title memory of `blocks` pages in a placeholder, one view to a page,
    /// and every fourth page not there: as a title that streams has it.
    fn with_holes(blocks: usize) -> usize {
        use windows_sys::Win32::System::Memory::{
            MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE, MEM_REPLACE_PLACEHOLDER, MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS,
            VirtualAlloc2, VirtualFree,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a placeholder and a section of our own.
        unsafe {
            let at = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                blocks * PAGE,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(at, 0);
            let len = blocks * PAGE;
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, (len >> 32) as u32, len as u32, std::ptr::null());
            for block in (0..blocks).filter(|b| b % 4 != 3) {
                let to = at + block * PAGE;
                VirtualFree(to as *mut _, PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
                let view = MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    to as *const _,
                    (block * PAGE) as u64,
                    PAGE,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                );
                assert_eq!(view.Value as usize, to);
                crate::title_memory_remapped(to, PAGE);
            }
            at
        }
    }

    fn memory(len: usize) -> *mut u8 {
        // SAFETY: a plain allocation.
        unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE).cast() }
    }

    struct Random(u64);

    impl Random {
        fn below(&mut self, n: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as usize % n
        }
    }

    /// Prepares as a submission does: one asking for all the ranges, the
    /// refreshes in several flushes, the asking's end.
    fn submission(ranges: &[(Arc<Shadow>, usize, usize)], flushes: usize) {
        // One at a time, as submissions are.
        static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
        let asked: Vec<(usize, usize)> = ranges.iter().filter(|r| !r.0.unwatched()).map(|r| (r.1, r.1 + r.2)).collect();
        crate::watch::ask_once(&asked);
        let mut batch = Batch::default();
        for part in ranges.chunks(ranges.len().div_ceil(flushes).max(1)) {
            for (shadow, at, len) in part {
                batch.add(shadow, *at, *len);
            }
            batch.flush();
        }
        crate::watch::ask_once_end();
    }

    /// Whatever is written where, by the title or by us, and whichever
    /// copies (of both kinds of memory, over one another, none on a page
    /// line) are refreshed in which ranges: a refreshed range holds what
    /// title memory holds.
    #[test]
    fn refreshed_ranges_hold_title_memory() {
        // SAFETY (all blocks): title memory and copies of the test's own,
        // written by this thread and, in `Batch::flush`, by the threads that
        // refresh, which are done when it returns.
        let mut random = Random(0x1234_5678_9ABC_DEF1);
        const LEN: usize = 24 * PAGE;
        let regions = [title(LEN, false), title(LEN, true)];
        let mut copies = Vec::new();
        for &region in &regions {
            for (from, to) in [(0, LEN), (100, LEN - 5000), (3 * PAGE + 777, 9 * PAGE + 10), (8 * PAGE, 8 * PAGE + 300), (PAGE, 20 * PAGE)] {
                let data = memory(to - from);
                copies.push((Shadow::unbacked((region + from) as u64, data, (to - from) as u64, false), data));
            }
        }
        let byte = |at: usize| unsafe { (at as *const u8).read_volatile() };
        for round in 0..600 {
            for _ in 0..random.below(4) {
                let at = regions[random.below(2)] + random.below(LEN - 64);
                let n = 1 + random.below(60);
                if random.below(3) == 0 {
                    // What shaders wrote.
                    let was: Vec<u8> = (0..n).map(|i| byte(at + i)).collect();
                    let now: Vec<u8> = was.iter().map(|b| if random.below(2) == 0 { *b } else { random.below(256) as u8 }).collect();
                    Shadow::put(at, &was, &now);
                    assert!(now.iter().enumerate().all(|(i, &b)| byte(at + i) == b), "not put");
                    continue;
                }
                for i in 0..n {
                    unsafe { ((at + i) as *mut u8).write_volatile(random.below(256) as u8) };
                }
            }
            let mut ranges = Vec::new();
            for (shadow, _) in &copies {
                if random.below(3) == 0 {
                    continue;
                }
                let (start, len) = shadow.span();
                let (start, len) = (start as usize, len as usize);
                // Often the range of the time before, as a list's is.
                let from = if random.below(2) == 0 { 0 } else { random.below(len) };
                let n = if random.below(2) == 0 { len - from } else { 1 + random.below(len - from) };
                ranges.push((shadow.clone(), start + from, n));
            }
            if ranges.is_empty() {
                continue;
            }
            let flushes = 1 + random.below(3);
            submission(&ranges, flushes);
            for (shadow, at, n) in &ranges {
                let data = copies.iter().find(|c| Arc::ptr_eq(&c.0, shadow)).unwrap().1;
                let start = shadow.span().0 as usize;
                let same = unsafe {
                    std::slice::from_raw_parts(*at as *const u8, *n) == std::slice::from_raw_parts(data.add(at - start), *n)
                };
                assert!(same, "round {round}: {at:#x}+{n:#x} of a copy at {start:#x}; first byte {}", byte(*at));
            }
        }
    }

    /// A copy in the card's memory, with the card's side and the sends to it
    /// played by the test.
    struct Carded {
        shadow: Arc<Shadow>,
        data: usize,
        start: usize,
        len: usize,
        /// The last send, the last send every fetch to come is behind, and
        /// the card's bytes: the queue's order is the order it is locked in.
        card: std::sync::Mutex<(u64, u64, Vec<u8>)>,
        /// Whether a flight that writes it has not landed.
        flying: std::sync::atomic::AtomicBool,
        /// The dword of each eight its shaders write.
        class: usize,
    }

    impl Carded {
        fn new(start: usize, len: usize, class: usize) -> Carded {
            let data = memory(len);
            Carded {
                shadow: Shadow::unbacked(start as u64, data, len as u64, true),
                data: data as usize,
                start,
                len,
                card: std::sync::Mutex::new((0, 0, vec![0; len])),
                flying: std::sync::atomic::AtomicBool::new(false),
                class,
            }
        }

        /// What changed on the CPU's side goes up.
        fn send(&self) {
            let mut card = self.card.lock().unwrap();
            card.0 += 1;
            let (number, merged) = (card.0, card.1);
            for (a, b) in self.shadow.send_up(number, merged) {
                // SAFETY: the copy's bytes; nothing writes those that are to
                // go up.
                unsafe { std::ptr::copy_nonoverlapping((self.data + a) as *const u8, card.2[a..b].as_mut_ptr(), b - a) };
            }
        }
    }

    /// Everything at once: the title writes its memory on two threads, the
    /// submitting thread puts its bytes in under shader writes
    /// (`Shadow::merge_under_writes`), refreshes copies that overlap (two in
    /// the card's memory, one not), sends up what changed and declares what
    /// the next flight's shaders write, and what flights wrote is landed
    /// meanwhile (`crate::land`, beside the guards). When all of it stands
    /// still and the copies are refreshed once more, each of them, and the
    /// card's side of those that have one, hold what title memory holds, and
    /// title memory what was written last.
    ///
    /// Into the first copy shaders write besides through a view nobody
    /// declared, words the title does not write: nothing that goes up ever
    /// puts an older value over those.
    ///
    /// (It fails in the first rounds if `landed_beside` notes nothing, or
    /// only takes the block out of the guards' clean ones and leaves its bit,
    /// or if a fault leaves the bit; in some thousand rounds,
    /// `VICTORY_TEST_ROUNDS`, if what is landed is noted before it is in.)
    #[test]
    fn landings_title_writes_and_light_refreshes_at_once() {
        use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
        assert!(crate::safecopy::on());
        const LEN: usize = 24 * PAGE;
        let rounds: usize = std::env::var("VICTORY_TEST_ROUNDS").ok().and_then(|v| v.parse().ok()).unwrap_or(120);
        let region = title(LEN, true);
        let dword = |at: usize| unsafe { &*((region + at) as *const AtomicU32) };
        let carded = [Carded::new(region, LEN, 3), Carded::new(region + 4 * PAGE + 1000, LEN - 6 * PAGE - 4, 5)];
        let plain = {
            let (start, len) = (region + 700, LEN - 9000);
            let data = memory(len);
            (Shadow::unbacked(start as u64, data, len as u64, false), start, len, data as usize)
        };
        // What was last written so, by offset.
        let mut undeclared = std::collections::HashMap::new();
        let exact = std::env::var_os("VICTORY_SEND_CHANGED").is_some_and(|v| v != "0");
        let stop = AtomicBool::new(false);
        // Also when an assertion fails on one of the threads.
        struct Stop<'a>(&'a AtomicBool);
        impl Drop for Stop<'_> {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Relaxed);
            }
        }
        // Held shared by who writes title memory, alone while it is looked at.
        let still = std::sync::RwLock::new(());
        let (fly, flights) = std::sync::mpsc::channel::<(usize, Vec<(usize, usize)>, u32)>();
        std::thread::scope(|s| {
            for t in 0..2usize {
                let (stop, still) = (&stop, &still);
                s.spawn(move || {
                    let mut random = Random(0x7777_1234_0000_0001 + t as u64 * 0x1111);
                    let mut value = 0u32;
                    while !stop.load(Ordering::Relaxed) {
                        {
                            let _moving = still.read().unwrap();
                            for _ in 0..3 {
                                value += 1;
                                // Of each eight dwords, one a thread.
                                let at = random.below(LEN / 32) * 32 + 4 * (1 + t);
                                dword(at).store(value, Ordering::Relaxed);
                            }
                        }
                        std::thread::sleep(std::time::Duration::from_micros(20));
                    }
                });
            }
            // Lands flights.
            {
                let (carded, stop) = (&carded, &stop);
                s.spawn(move || {
                    let _stop = Stop(stop);
                    while let Ok((which, ranges, value)) = flights.recv() {
                        let c = &carded[which];
                        // Fetched: the card's bytes, behind every send so far.
                        let (after, now) = {
                            let card = c.card.lock().unwrap();
                            (card.0, card.2.clone())
                        };
                        // By piece: 64 KiB of title memory.
                        let mut pieces = Vec::new();
                        for &(from, to) in &ranges {
                            let mut at = from;
                            while at < to {
                                let next = ((c.start + at) / PAGE * PAGE + PAGE - c.start).min(to);
                                pieces.push((at, next, now.as_ptr() as usize + at));
                                at = next;
                            }
                        }
                        let parts: Vec<_> = pieces.chunks(3).collect();
                        crate::land::each(parts.len(), &|i| {
                            let mut notes = crate::land::Notes::default();
                            // SAFETY: the bytes of `now`; each piece once.
                            unsafe { c.shadow.land_card(parts[i], after, &mut notes) };
                            notes.flush();
                        });
                        for &(from, to) in &ranges {
                            for at in (from..to).filter(|at| (c.start - region + at) % 32 == 4 * c.class) {
                                // (The next fetch may have brought more.)
                                assert!(dword(c.start - region + at).load(Ordering::Relaxed) >= value, "not landed");
                            }
                        }
                        let done: Vec<_> = ranges.iter().map(|&(a, b)| (c.start + a, c.start + b)).collect();
                        c.shadow.copy_back_done(&done);
                        c.card.lock().unwrap().1 = after;
                        c.flying.store(false, Ordering::Release);
                    }
                });
            }
            let _stop = Stop(&stop);
            let mut random = Random(0xABCD_EF01_2345_6789);
            let check = |round: usize, random: &mut Random, quiet: bool| {
                for c in &carded {
                    if c.shadow.writes_pending() {
                        let mut runs = usize::MAX;
                        assert!(!c.shadow.merge_under_writes(c.start, c.len, &mut runs), "round {round}");
                    }
                }
                let mut ranges = Vec::new();
                for (shadow, start, len) in
                    carded.iter().map(|c| (&c.shadow, c.start, c.len)).chain([(&plain.0, plain.1, plain.2)])
                {
                    // All of it, or a part; often the same part.
                    let (from, n) = match random.below(3) {
                        _ if quiet => (0, len),
                        0 => (0, len),
                        1 => (len / 3 / 4 * 4, len / 2 / 4 * 4),
                        _ => {
                            let from = random.below(len / 4) * 4;
                            (from, (4 + random.below((len - from) / 4) * 4).min(len - from))
                        }
                    };
                    ranges.push((shadow.clone(), start + from, n));
                }
                submission(&ranges, 1 + random.below(3));
                carded.iter().for_each(Carded::send);
            };
            let mut value = 1u32;
            for round in 0..rounds {
                check(round, &mut random, false);
                if exact {
                    let c = &carded[0];
                    let mut card = c.card.lock().unwrap();
                    for _ in 0..40 {
                        value += 1;
                        let at = random.below(LEN / 32) * 32 + 4 * 6;
                        card.2[at..at + 4].copy_from_slice(&value.to_le_bytes());
                        undeclared.insert(at, value);
                    }
                }
                // The flight of this submission: its shaders' writes.
                for (which, c) in carded.iter().enumerate() {
                    if c.flying.swap(true, Ordering::Acquire) {
                        continue;
                    }
                    value += 1;
                    let mut ranges: Vec<(usize, usize)> = Vec::new();
                    let first = random.below(6) * PAGE / 2;
                    for k in 0..2 {
                        let from = first + k * 9 * PAGE + 4 * random.below(9000);
                        let to = (from + 4 * (1 + random.below(7 * PAGE / 4))).min(c.len);
                        if from < to {
                            ranges.push((from, to));
                        }
                    }
                    for &(from, to) in &ranges {
                        c.shadow.writing(c.start + from, to - from);
                    }
                    {
                        let mut card = c.card.lock().unwrap();
                        for &(from, to) in &ranges {
                            for at in (from..to).filter(|at| (c.start - region + at) % 32 == 4 * c.class) {
                                card.2[at..at + 4].copy_from_slice(&value.to_le_bytes());
                            }
                        }
                    }
                    fly.send((which, ranges, value)).unwrap();
                }
                if round % 20 != 19 {
                    continue;
                }
                // Still: no flight in the air, no title write.
                let _still = still.write().unwrap();
                while carded.iter().any(|c| c.flying.load(Ordering::Acquire)) {
                    assert!(!stop.load(Ordering::Relaxed), "the landing thread failed");
                    std::thread::yield_now();
                }
                check(round, &mut random, true);
                // SAFETY: the test's own memory, written by nobody now.
                let bytes = |at: usize, len: usize| unsafe { std::slice::from_raw_parts(at as *const u8, len) };
                let first = |a: &[u8], b: &[u8]| a.iter().zip(b).position(|(x, y)| x != y);
                for c in &carded {
                    let (held, there) = (bytes(c.data, c.len), bytes(c.start, c.len));
                    assert_eq!(first(held, there), None, "round {round}: a card copy's CPU side (class {})", c.class);
                    let card = c.card.lock().unwrap();
                    let mut side = card.2.clone();
                    if c.class == carded[0].class {
                        // (They may have been landed meanwhile, by a flight
                        // that declared their range, and may not.)
                        for (&at, &value) in &undeclared {
                            let on_card = u32::from_le_bytes(side[at..at + 4].try_into().unwrap());
                            assert_eq!(on_card, value, "round {round}: an older value at {at:#x}");
                            side[at..at + 4].copy_from_slice(&there[at..at + 4]);
                        }
                    }
                    assert_eq!(first(&side, there), None, "round {round}: a card copy's card side (class {})", c.class);
                }
                assert_eq!(first(bytes(plain.3, plain.2), bytes(plain.1, plain.2)), None, "round {round}: the other copy");
            }
            drop(fly);
        });
    }

    /// The title's bytes put in under shader writes, for a copy of 174 MB
    /// whose shader writes were declared as 40 ranges that overlap, with 12
    /// pages written since. Run with `--ignored --nocapture`, and with
    /// `VICTORY_LIGHT_REFRESH=0` for the way it was.
    #[test]
    #[ignore]
    fn bytes_under_overlapping_ranges() {
        const BIG: usize = 174 << 20;
        let big = title(BIG, true);
        // SAFETY (both): the test's own memory.
        unsafe { std::ptr::write_bytes(big as *mut u8, 1, BIG) };
        let copy = Shadow::unbacked(big as u64, memory(BIG), BIG as u64, true);
        copy.update(big, BIG);
        copy.take_dirty();
        for i in 0..40 {
            copy.writing(big + i * 5920, BIG - i * 5920);
        }
        let mut best = f64::MAX;
        for round in 0..30 {
            for i in 0..12 {
                unsafe { ((big + (i * 211 + round) % 2700 * PAGE + 64) as *mut u8).write_volatile(round as u8) };
            }
            let started = std::time::Instant::now();
            let mut runs = usize::MAX;
            assert!(!copy.merge_under_writes(big, BIG, &mut runs));
            best = best.min(started.elapsed().as_secs_f64() * 1e3);
            copy.take_dirty();
        }
        println!("VICTORY_LIGHT_REFRESH {}: best {best:.3} ms", crate::watch::light());
    }

    /// A range nothing wrote is known to be as it was, at its ends too, and
    /// is so no more once something wrote it.
    #[test]
    fn unchanged_ranges_are_known() {
        for view in [false, true] {
            let region = title(8 * PAGE, view);
            // (A page read for the first time counts as written.)
            // SAFETY: the test's own memory.
            unsafe { std::ptr::write_bytes(region as *mut u8, 1, 8 * PAGE) };
            let data = memory(8 * PAGE);
            let copy = Shadow::unbacked(region as u64, data, (8 * PAGE) as u64, false);
            // Ends in the middle of pages.
            let (at, len) = (region + 500, 5 * PAGE);
            let look = |expected: bool, what: &str| {
                // The submission's one asking, which takes two ranges. (Again
                // if a submission of another test ended it.)
                let mut known = false;
                for _ in 0..100 {
                    crate::watch::ask_once(&[(at, at + len), (region + 7 * PAGE, region + 8 * PAGE)]);
                    known = copy.nothing_new(at, len);
                    if known || !expected {
                        break;
                    }
                }
                assert_eq!(known, expected, "view {view}: {what}");
                let copied = copy.update(at, len);
                crate::watch::ask_once_end();
                copied
            };
            assert_eq!(look(false, "never taken"), len);
            assert_eq!(look(true, "taken"), 0);
            assert_eq!(look(true, "taken"), 0);
            // SAFETY: the test's own memory.
            unsafe { ((region + 600) as *mut u8).write_volatile(1) };
            // (The kernel names the 4 KiB, the guards only the block.)
            assert_eq!(look(false, "written at its end"), if view { PAGE } else { 4096 } - 500);
            assert_eq!(look(true, "taken again"), 0);
            // Outside the range, on its last page.
            // SAFETY: as above.
            unsafe { ((region + 5 * PAGE + 600) as *mut u8).write_volatile(1) };
            assert_eq!(look(false, "written on its last page"), 500);
            // A longer range was never taken whole.
            assert!(!copy.nothing_new(region, 6 * PAGE));
        }
    }

    /// Of a copy in the card's memory only the dwords title memory changed go
    /// up, and none beside them, not even between two in 64 bytes; a page
    /// never taken goes up whole.
    #[test]
    fn only_what_differs_goes_up() {
        let region = title(4 * PAGE, true);
        let data = memory(4 * PAGE);
        let copy = Shadow::unbacked(region as u64, data, (4 * PAGE) as u64, true);
        copy.update(region, 4 * PAGE);
        assert_eq!(copy.take_dirty(), [(0, 4 * PAGE)], "all of it, though zeros are no change");
        // What the relay does: shader writes into title memory, and into the
        // CPU's side.
        crate::watch::landing(region + PAGE + 640, 64);
        // SAFETY: the test's own memory.
        unsafe {
            std::ptr::write_bytes((region + PAGE + 640) as *mut u8, 7, 64);
            std::ptr::write_bytes(data.add(PAGE + 640), 7, 64);
        }
        copy.update(region, 4 * PAGE);
        let again = copy.take_dirty();
        // SAFETY: as above.
        unsafe {
            ((region + 2 * PAGE + 129) as *mut u8).write_volatile(9);
            ((region + 2 * PAGE + 136) as *mut u32).write_volatile(9);
            ((region + 2 * PAGE + 140) as *mut u32).write_volatile(9);
            // The value that was there.
            ((region + 2 * PAGE + 132) as *mut u32).write_volatile(0);
        }
        copy.update(region, 4 * PAGE);
        let written = copy.take_dirty();
        if std::env::var_os("VICTORY_SEND_CHANGED").is_some_and(|v| v != "0") {
            assert_eq!(again, []);
            assert_eq!(written, [(2 * PAGE + 128, 2 * PAGE + 132), (2 * PAGE + 136, 2 * PAGE + 144)]);
        } else {
            assert_eq!(again, [(PAGE, 2 * PAGE)]);
            assert_eq!(written, [(2 * PAGE, 3 * PAGE)]);
        }
        // SAFETY: as above.
        assert_eq!(unsafe { data.add(2 * PAGE + 129).read() }, 9);
    }

    /// The refreshes of a frame as run record-1 had them: 30 submissions, the
    /// first with a copy for each of 4,400 ranges, the others with 60 and a
    /// big copy that 55 landed pieces and 9 title writes opened, while a
    /// thread lands what shaders wrote. Run with `--ignored --nocapture`,
    /// and with `VICTORY_LIGHT_REFRESH=0` for the way it was.
    #[test]
    #[ignore]
    fn frame_of_refreshes() {
        let mut random = Random(0x9876_5432_1234_5671);
        const EACH: usize = 224 << 10;
        const BIG: usize = 174 << 20;
        let watched = title(3000 * EACH, false);
        // `VICTORY_BENCH_HOLES=0`: views without holes.
        let holes = std::env::var_os("VICTORY_BENCH_HOLES").is_none_or(|v| v != "0");
        let views = if holes { with_holes(1400 * EACH / PAGE) } else { title(1400 * EACH, true) };
        let there = |at: usize| !holes || (at - views) / PAGE % 4 != 3;
        let big = title(BIG, true);
        // SAFETY: the test's own memory.
        unsafe {
            std::ptr::write_bytes(watched as *mut u8, 1, 3000 * EACH);
            for at in (views..views + 1400 * EACH).step_by(PAGE).filter(|&at| there(at)) {
                std::ptr::write_bytes(at as *mut u8, 1, PAGE);
            }
            std::ptr::write_bytes(big as *mut u8, 1, BIG);
        }
        let mut small = Vec::new();
        for i in 0..4400 {
            let (start, at) = if i < 3000 { (watched, i * EACH) } else { (views, (i - 3000) * EACH) };
            let data = memory(EACH);
            // The range views read, not all of the copy.
            small.push((Shadow::unbacked((start + at) as u64, data, EACH as u64, false), start + at + 4000, EACH - 9000));
        }
        let heap = (Shadow::unbacked(big as u64, memory(BIG), BIG as u64, true), big, BIG);
        // The same memory, as another copy: what is landed is landed through
        // it, and the refreshes are of the first.
        let lands = Shadow::unbacked(big as u64, memory(BIG), BIG as u64, true);
        let (mut best, mut asking) = ([f64::MAX; 2], [0f64; 2]);
        let (mut sum, mut landing) = (0.0, 0.0);
        const FRAMES: usize = 12;
        for frame in 0..FRAMES {
            let mut took = [0f64; 2];
            for i in 0..30 {
                // The title's writes, and the relay's beside the submission.
                for _ in 0..9 {
                    let at = views + random.below(1400 * EACH / 8) * 8;
                    if there(at) {
                        // SAFETY: the test's own memory.
                        unsafe { (at as *mut u64).write_volatile(frame as u64) };
                    }
                }
                for _ in 0..60 {
                    let at = watched + random.below(3000 * EACH / 8) * 8;
                    // SAFETY: the test's own memory.
                    unsafe { (at as *mut u64).write_volatile(frame as u64) };
                }
                let first = random.below(BIG / PAGE - 60);
                let lands = lands.clone();
                let land = std::thread::spawn(move || {
                    let now = vec![frame as u8 ^ i as u8 ^ 0x55; PAGE];
                    let started = std::time::Instant::now();
                    for pieces in (first..first + 55).collect::<Vec<_>>().chunks(4) {
                        let pieces: Vec<_> =
                            pieces.iter().map(|p| (p * PAGE + 8, (p + 1) * PAGE - 8, now.as_ptr() as usize)).collect();
                        let mut notes = crate::land::Notes::default();
                        // SAFETY: the bytes of `now`; nothing else lands here.
                        unsafe { lands.land_card(&pieces, 0, &mut notes) };
                        notes.flush();
                    }
                    started.elapsed().as_secs_f64() * 1e3
                });
                let ranges: Vec<(Arc<Shadow>, usize, usize)> = if i == 0 {
                    small.iter().cloned().chain([heap.clone()]).collect()
                } else {
                    (0..60).map(|_| small[random.below(4400)].clone()).chain([heap.clone()]).collect()
                };
                let started = std::time::Instant::now();
                submission(&ranges, 3);
                took[usize::from(i != 0)] += started.elapsed().as_secs_f64() * 1e3;
                let put = land.join().unwrap();
                if frame >= 2 {
                    landing += put;
                }
                heap.0.take_dirty();
            }
            if frame >= 2 {
                sum += took[0] + took[1];
                for k in 0..2 {
                    best[k] = best[k].min(took[k]);
                    asking[k] += took[k];
                }
            }
        }
        println!(
            "VICTORY_LIGHT_REFRESH {}: a frame's refreshes {:.2} ms in the mean; the submission of all copies {:.2} (best {:.2}), the 29 \
             others {:.2} (best {:.2}); the landing thread's puts {:.2}",
            crate::watch::light(),
            sum / (FRAMES - 2) as f64,
            asking[0] / (FRAMES - 2) as f64,
            best[0],
            asking[1] / (FRAMES - 2) as f64,
            best[1],
            landing / (FRAMES - 2) as f64,
        );
        #[cfg(feature = "diagnostics")]
        println!("per frame, as `crate::watch::asks`: {:?}", crate::watch::asks().map(|n| n / FRAMES as u64));
    }
}

#[cfg(test)]
mod batch_tests {
    use super::Batch;
    use std::sync::Arc;

    #[test]
    fn a_texture_is_checked_once_per_submission() {
        let mut batch = Batch::default();
        let (a, b) = (Arc::new([0u8; 16]), Arc::new([0u8; 16]));
        // The first list sampling each texture checks it ...
        assert!(batch.texture_due(&a));
        assert!(batch.texture_due(&b));
        // ... later lists of the same submission do not.
        assert!(!batch.texture_due(&a));
        assert!(!batch.texture_due(&a.clone()));
        assert!(!batch.texture_due(&b));
    }

    #[test]
    fn title_writes_make_textures_due_again() {
        let mut batch = Batch::default();
        let a = Arc::new(1u32);
        assert!(batch.texture_due(&a));
        assert!(!batch.texture_due(&a));
        // A copy into title memory or work that may write it may have
        // changed the texture's memory.
        batch.title_written();
        assert!(batch.texture_due(&a));
        assert!(!batch.texture_due(&a));
        // A fresh submission starts over.
        let mut next = Batch::default();
        assert!(next.texture_due(&a));
    }

    /// The hashing a submission does for textures in physical-page memory,
    /// with every list checking the textures it samples (before) and with
    /// each checked once (after). Run with
    /// `cargo test --release -p victory-gpu -- --ignored --nocapture texture_checks`.
    #[test]
    #[ignore = "benchmark"]
    fn texture_checks_per_submission() {
        const TEXTURES: usize = 48;
        const SIZE: usize = 4 << 20;
        const LISTS: usize = 12;
        let textures: Vec<Arc<Vec<u8>>> = (0..TEXTURES)
            .map(|t| Arc::new((0..SIZE).map(|i| (i * 31 + t) as u8).collect()))
            .collect();
        let submit = |dedupe: bool| {
            let mut batch = Batch::default();
            let mut hashed = 0usize;
            let started = std::time::Instant::now();
            for _ in 0..LISTS {
                for t in &textures {
                    if !dedupe || batch.texture_due(t) {
                        std::hint::black_box(blake3::hash(t));
                        hashed += 1;
                    }
                }
            }
            (started.elapsed(), hashed)
        };
        submit(false); // warm up
        let (before, n_before) = submit(false);
        let (after, n_after) = submit(true);
        assert_eq!((n_before, n_after), (TEXTURES * LISTS, TEXTURES));
        println!(
            "{LISTS} lists sampling {TEXTURES} textures of {} MiB: \
             before {n_before} hashes in {before:?}, after {n_after} in {after:?} ({:.1}x)",
            SIZE >> 20,
            before.as_secs_f64() / after.as_secs_f64()
        );
    }

    /// Verifies that 256 KiB gap-aware coalescing preserves multi-MiB holes
    /// across `front_spans`, renderer port #6's `fold_touches`/`join_keys`,
    /// `written_spans`, `Batch::add`, and `Batch::ahead` (including `last_ahead`).
    #[test]
    fn disjoint_refresh_spans_preserve_174mb_hole_across_front_written_and_batch() {
        use super::{
            REFRESH_GAP_BYTES, Touch, fold_touches, front_spans, insert_exact_span,
            insert_refresh_span, join_keys, written_spans,
        };
        use crate::shadow::Shadow;

        // Boundary check: `<= REFRESH_GAP_BYTES` merges, `REFRESH_GAP_BYTES + 1` stays disjoint.
        let mut ranges = Vec::new();
        insert_refresh_span(&mut ranges, 0, 4096);
        insert_refresh_span(
            &mut ranges,
            4096 + REFRESH_GAP_BYTES,
            8192 + REFRESH_GAP_BYTES,
        );
        assert_eq!(ranges, vec![(0, 8192 + REFRESH_GAP_BYTES)]);
        let far = ranges[0].1 + REFRESH_GAP_BYTES + 1;
        insert_refresh_span(&mut ranges, far, far + 4096);
        assert_eq!(
            ranges,
            vec![(0, 8192 + REFRESH_GAP_BYTES), (far, far + 4096)]
        );

        // 174 MiB buffer with two nearby head views and one far tail view.
        const BASE: usize = 0x277b_0000;
        const SIZE: usize = 0x0ae0_0000;
        const PAGE: usize = 4096;
        let mut backing = vec![0u8; PAGE];
        let shadow = Shadow::unbacked(BASE as u64, backing.as_mut_ptr(), SIZE as u64, false);
        let key = Arc::as_ptr(&shadow) as usize;
        let head_a = BASE;
        let head_b = BASE + 32 * 1024;
        let tail_a = BASE + SIZE - PAGE;
        let expected = vec![(head_a, head_b + PAGE), (tail_a, tail_a + PAGE)];

        let touches = [
            Touch::Refresh(key, head_a, head_a + PAGE),
            Touch::Refresh(key, tail_a, tail_a + PAGE),
            Touch::Refresh(key, head_b, head_b + PAGE),
        ];
        assert_eq!(
            front_spans(touches.into_iter()),
            vec![(key, head_a, head_b + PAGE), (key, tail_a, tail_a + PAGE)]
        );

        let fold_a = fold_touches(
            [
                Touch::Refresh(key, head_a, head_a + PAGE),
                Touch::Refresh(key, tail_a, tail_a + PAGE),
            ]
            .into_iter(),
        );
        let fold_b = fold_touches([Touch::Refresh(key, head_b, head_b + PAGE)].into_iter());
        assert_eq!(
            join_keys([fold_a.as_slice(), fold_b.as_slice()].into_iter(), &[]),
            vec![(key, head_a, head_b + PAGE), (key, tail_a, tail_a + PAGE)]
        );

        assert_eq!(
            written_spans(
                [
                    Touch::Refresh(key, head_a, head_a + PAGE),
                    Touch::Refresh(key, tail_a, tail_a + PAGE),
                    Touch::Refresh(key, head_b, head_b + PAGE),
                    Touch::Write(key),
                ]
                .into_iter(),
            ),
            vec![(key, head_a, head_b + PAGE), (key, tail_a, tail_a + PAGE)]
        );

        let mut batch = Batch::default();
        batch.add(&shadow, head_a, PAGE);
        batch.add(&shadow, tail_a, PAGE);
        batch.add(&shadow, head_b, PAGE);
        let mut live: Vec<(usize, usize)> = batch
            .refreshes
            .iter()
            .filter(|(_, a, b)| a < b)
            .map(|(_, a, b)| (*a, *b))
            .collect();
        live.sort_unstable();
        assert_eq!(live, expected);

        // `Batch::ahead` (and `last_ahead`) must track exact disjoint spans so
        // a subsequent refresh inside the unrefreshed middle hole is NOT skipped.
        let mut ahead_batch = Batch::default();
        let entry = ahead_batch.ahead.entry(key).or_default();
        insert_exact_span(entry, head_a, head_b + PAGE);
        insert_exact_span(entry, tail_a, tail_a + PAGE);
        ahead_batch.add(&shadow, head_a, PAGE); // already covered (populates last_ahead)
        ahead_batch.add(&shadow, head_b, PAGE); // already covered (hits last_ahead)
        ahead_batch.add(&shadow, tail_a, PAGE); // already covered (updates last_ahead)
        let mid = BASE + SIZE / 2;
        ahead_batch.add(&shadow, mid, PAGE); // inside unrefreshed hole -> must be queued
        let queued: Vec<(usize, usize)> = ahead_batch
            .refreshes
            .iter()
            .filter(|(_, a, b)| a < b)
            .map(|(_, a, b)| (*a, *b))
            .collect();
        assert_eq!(queued, vec![(mid, mid + PAGE)]);

        // Exceeding `MAX_REFRESH_SPANS_PER_SHADOW` (64) merges the smallest
        // adjacent gaps first while preserving the widest hole.
        let mut many = Vec::new();
        let mut cap_batch = Batch::default();
        for i in 0..70usize {
            // First 69 spans separated by 300 KiB (> 256 KiB), plus one far tail span.
            let at = if i == 69 {
                BASE + SIZE - PAGE
            } else {
                BASE + i * (300 * 1024 + PAGE)
            };
            insert_refresh_span(&mut many, at, at + PAGE);
            cap_batch.add(&shadow, at, PAGE);
        }
        assert_eq!(many.len(), super::MAX_REFRESH_SPANS_PER_SHADOW);
        assert_eq!(many.last().copied(), Some((tail_a, tail_a + PAGE)));
        let cap_live: Vec<(usize, usize)> = cap_batch
            .refreshes
            .iter()
            .filter(|(_, a, b)| a < b)
            .map(|(_, a, b)| (*a, *b))
            .collect();
        assert_eq!(cap_live.len(), super::MAX_REFRESH_SPANS_PER_SHADOW);
    }

    /// Multiple disjoint sub-intervals of the same `Shadow` must group into one
    /// worker slice in ascending order with holes preserved so every parallel
    /// worker owns a distinct `Shadow`.
    #[test]
    fn group_spans_by_shadow_keeps_same_shadow_on_single_worker_and_preserves_holes() {
        use super::group_spans_by_shadow;

        let mut buf_a = vec![0u8; 4096];
        let mut buf_b = vec![0u8; 4096];
        let mut buf_c = vec![0u8; 4096];
        let sa =
            crate::shadow::Shadow::unbacked(0x1000_0000, buf_a.as_mut_ptr(), 0x200_0000, false);
        let sb =
            crate::shadow::Shadow::unbacked(0x2000_0000, buf_b.as_mut_ptr(), 0x200_0000, false);
        let sc =
            crate::shadow::Shadow::unbacked(0x3000_0000, buf_c.as_mut_ptr(), 0x200_0000, false);

        // Deliberately interleave out-of-order disjoint spans (>256 KiB gaps).
        let mut spans = vec![
            (sa.clone(), 0x1080_0000, 0x1081_0000),
            (sb.clone(), 0x2090_0000, 0x2092_0000),
            (sa.clone(), 0x1000_0000, 0x1001_0000),
            (sc.clone(), 0x3000_0000, 0x3000_4000),
            (sb.clone(), 0x2000_0000, 0x2001_0000),
            (sa.clone(), 0x1100_0000, 0x1102_0000),
        ];

        let groups = group_spans_by_shadow(&mut spans);
        assert_eq!(
            groups.len(),
            3,
            "three distinct shadows must produce three worker groups"
        );

        let mut seen_ptrs = std::collections::HashSet::new();
        for (lo, hi) in groups {
            assert!(lo < hi);
            let ptr = Arc::as_ptr(&spans[lo].0) as usize;
            assert!(
                seen_ptrs.insert(ptr),
                "the same Shadow must never appear in more than one parallel worker group"
            );
            for idx in lo..hi {
                assert_eq!(Arc::as_ptr(&spans[idx].0) as usize, ptr);
                if idx > lo {
                    assert!(
                        spans[idx - 1].2 < spans[idx].1,
                        "sub-intervals within a group must stay ascending with holes preserved"
                    );
                }
            }
            if ptr == Arc::as_ptr(&sa) as usize {
                let sub: Vec<(usize, usize)> =
                    spans[lo..hi].iter().map(|&(_, a, b)| (a, b)).collect();
                assert_eq!(
                    sub,
                    vec![
                        (0x1000_0000, 0x1001_0000),
                        (0x1080_0000, 0x1081_0000),
                        (0x1100_0000, 0x1102_0000),
                    ]
                );
            }
        }
    }

    #[test]
    fn clean_set_merges_and_invalidates_only_overlapping_ranges() {
        use super::CleanSet;
        let mut c = CleanSet::default();
        c.insert(1, 100, 200);
        c.insert(1, 200, 350);
        c.insert(1, 500, 600);
        c.insert(2, 1000, 2000);
        assert!(c.contains(1, 120, 340) && c.contains(1, 500, 600) && !c.contains(1, 300, 550) && c.contains(2, 1100, 1900));
        c.invalidate_range(250, 260);
        assert!(!c.contains(1, 100, 200) && c.contains(1, 500, 600) && c.contains(2, 1000, 2000));
        c.remove_copy(1);
        assert!(!c.contains(1, 500, 600) && c.contains(2, 1000, 2000));
        c.clear();
        assert!(!c.contains(2, 1000, 2000));
    }

    #[test]
    fn batch_clean_cache_short_circuits_and_invalidates_range_and_aliases() {
        use crate::shadow::Shadow;
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MEM_COMMIT, MEM_RESERVE, MapViewOfFile, PAGE_READWRITE, VirtualAlloc,
        };
        const BLOCK: usize = 64 << 10;
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        // SAFETY: 测试用写监视区与共享 section 别名视图。
        let (reg_a, reg_b, view1, view2, buf_a, buf_b, buf_v2) = unsafe {
            let reg_a = VirtualAlloc(std::ptr::null(), BLOCK, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) as usize;
            let reg_b = VirtualAlloc(std::ptr::null(), BLOCK, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) as usize;
            let sec = CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, BLOCK as u32, std::ptr::null());
            let view1 = MapViewOfFile(sec, FILE_MAP_WRITE, 0, 0, BLOCK).Value as usize;
            let view2 = MapViewOfFile(sec, FILE_MAP_WRITE, 0, 0, BLOCK).Value as usize;
            crate::title_memory_section(sec as usize, BLOCK as u64, true);
            for v in [view1, view2] {
                crate::title_memory_remapped(v, BLOCK);
                crate::title_memory_view(v, BLOCK, sec as usize, 0);
            }
            let alloc = || VirtualAlloc(std::ptr::null(), BLOCK, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE).cast::<u8>();
            (reg_a, reg_b, view1, view2, alloc(), alloc(), alloc())
        };
        let (sa, sb, sv2) = (
            Shadow::unbacked(reg_a as u64, buf_a, BLOCK as u64, false),
            Shadow::unbacked(reg_b as u64, buf_b, BLOCK as u64, false),
            Shadow::unbacked(view2 as u64, buf_v2, BLOCK as u64, false),
        );
        let mut batch = Batch::default();
        batch.add(&sa, reg_a, 4096);
        batch.add(&sb, reg_b, 4096);
        batch.add(&sv2, view2, 4096);
        assert_eq!(batch.refreshes.len(), 3);
        batch.flush();
        batch.add(&sa, reg_a + 64, 512);
        batch.add(&sb, reg_b, 4096);
        batch.add(&sv2, view2, 2048);
        assert!(batch.refreshes.is_empty());
        batch.title_written_range(reg_a, 128, None);
        batch.add(&sa, reg_a, 512);
        batch.add(&sb, reg_b, 4096);
        batch.add(&sv2, view2, 2048);
        assert_eq!(batch.refreshes.len(), 1);
        assert!(Arc::ptr_eq(&batch.refreshes[0].0, &sa));
        batch.flush();
        batch.title_written_range(view1, 64, None);
        batch.add(&sv2, view2, 2048);
        batch.add(&sb, reg_b, 4096);
        assert_eq!(batch.refreshes.len(), 1);
        assert!(Arc::ptr_eq(&batch.refreshes[0].0, &sv2));
        batch.flush();
        batch.flush_one(&sb);
        batch.add(&sb, reg_b, 4096);
        assert_eq!(batch.refreshes.len(), 1);
        assert!(Arc::ptr_eq(&batch.refreshes[0].0, &sb));
    }

    /// 验证单遍融合 `PlanScratch`（含 `all_matches_front` 快速分支、跨 `parts`、
    /// `REFRESH_GAP_BYTES` 256 KiB 空洞、有无 `Step::GpuWrite` 混合及 `behind` 滞留追踪）
    /// 与旧两遍（`SUB_WATCH_ONCE` + `front_spans`）产出 1:1 严格等价。
    #[test]
    fn single_pass_submission_plan_matches_legacy_two_pass_on_randomized_lists() {
        use super::{
            ByCopy, PlanScratch, REFRESH_GAP_BYTES, Step, Touch, front_spans, insert_refresh_span,
            list_front,
        };
        use crate::shadow::Shadow;

        const COPY_LEN: usize = 2 << 20;
        let mut backings: Vec<Vec<u8>> = (0..5).map(|_| vec![0u8; COPY_LEN]).collect();
        let shadows: Vec<Arc<Shadow>> = backings
            .iter_mut()
            .enumerate()
            .map(|(idx, buf)| {
                let base = 0x2000_0000usize + idx * 0x0100_0000;
                Shadow::unbacked(base as u64, buf.as_mut_ptr(), COPY_LEN as u64, true)
            })
            .collect();
        // 给第 1、3 号副本挂上在途写，验证 `stale_spans` 与旧逻辑完全一致。
        for &idx in &[1usize, 3usize] {
            let base = 0x2000_0000usize + idx * 0x0100_0000;
            shadows[idx].note_pending_for_test(base, base + 4096);
        }

        let mut seed = 0xdead_beef_cafe_1234_u64;
        let mut next = |n: usize| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) as usize % n
        };
        let stride = REFRESH_GAP_BYTES + 8192;
        let mut scratch = PlanScratch::default();

        for round in 0..400 {
            let num_lists = 1 + next(7);
            let behind = round % 2 == 0;
            let mut parts: Vec<usize> = Vec::new();
            let mut list_steps: Vec<Vec<Step>> = Vec::with_capacity(num_lists);
            let mut whole_touches: Vec<Touch> = Vec::new();

            for n in 0..num_lists {
                if n > 0 && next(4) == 0 {
                    parts.push(n);
                    whole_touches.push(Touch::Part);
                }
                let allow_write = next(2) == 0;
                let mut steps = Vec::new();
                for _ in 0..next(12) {
                    let s_idx = next(shadows.len());
                    let shadow = &shadows[s_idx];
                    let key = Arc::as_ptr(shadow) as usize;
                    let base = 0x2000_0000usize + s_idx * 0x0100_0000;
                    if allow_write && next(5) == 0 {
                        steps.push(Step::GpuWrite(shadow.clone(), base, 4096));
                        whole_touches.push(Touch::Write(key));
                    } else {
                        let bucket = next(4);
                        let off = bucket * stride + next(REFRESH_GAP_BYTES);
                        let len = 1 + next(4096);
                        let from = base + off;
                        steps.push(Step::Refresh(shadow.clone(), from, len));
                        whole_touches.push(Touch::Refresh(key, from, from + len));
                    }
                }
                list_steps.push(steps);
            }

            // 构造 `ListFront`，确认无 `GpuWrite` 列表触发 `all_matches_front == true` 且 `copies` 为空。
            let fronts: Vec<super::ListFront> = list_steps
                .iter()
                .map(|steps| {
                    let has_w = steps.iter().any(|s| matches!(s, Step::GpuWrite(..)));
                    let f = list_front(steps, false);
                    assert_eq!(f.all_matches_front, !has_w);
                    if !has_w {
                        assert!(f.copies.is_empty());
                    }
                    f
                })
                .collect();

            // 单遍规划路径。
            let mut last = (0usize, 0usize);
            let mut part = 1u32;
            for (n, front) in fronts.iter().enumerate() {
                if parts.contains(&n) {
                    part += 1;
                }
                scratch.add_front(front, part, true, behind, &mut last);
            }
            let (mut got_ask, got_stale, got_groups) = scratch.finish(true);

            // 旧两遍基线：`ask_ranges` + `stale_spans` 扫全部 `Step::Refresh`；`front` 跑 `front_spans`。
            let mut legacy_ask_map: ByCopy<Vec<(usize, usize)>> = ByCopy::default();
            let mut legacy_stale_map: ByCopy<Vec<(usize, usize)>> = ByCopy::default();
            for steps in &list_steps {
                for step in steps {
                    if let Step::Refresh(shadow, from, len) = step
                        && *len > 0
                    {
                        let key = Arc::as_ptr(shadow) as usize;
                        if shadow.asked_ahead() {
                            insert_refresh_span(
                                legacy_ask_map.entry(key).or_default(),
                                *from,
                                *from + *len,
                            );
                        }
                        if behind && shadow.writes_pending() {
                            insert_refresh_span(
                                legacy_stale_map.entry(key).or_default(),
                                *from,
                                *from + *len,
                            );
                        }
                    }
                }
            }
            let mut want_ask: Vec<(usize, usize)> =
                legacy_ask_map.into_values().flatten().collect();
            let mut want_stale: Vec<(usize, usize, usize)> = legacy_stale_map
                .into_iter()
                .flat_map(|(k, v)| v.into_iter().map(move |(a, b)| (k, a, b)))
                .collect();
            let mut got_stale_flat: Vec<(usize, usize, usize)> = got_stale
                .iter()
                .map(|(s, a, b)| (Arc::as_ptr(s) as usize, *a, *b))
                .collect();

            // `front_groups` 必须每副本唯一，展开后与 `front_spans` 1:1 匹配。
            let mut seen_keys = std::collections::HashSet::new();
            let mut got_front_flat: Vec<(usize, usize, usize)> = Vec::new();
            for (s, spans) in &got_groups {
                let key = Arc::as_ptr(s) as usize;
                assert!(seen_keys.insert(key), "duplicate shadow in front_groups");
                for w in spans.windows(2) {
                    assert!(
                        w[1].0 > w[0].1.saturating_add(REFRESH_GAP_BYTES),
                        "spans within group must be sorted disjoint with > 256 KiB gap"
                    );
                }
                for &(a, b) in spans {
                    got_front_flat.push((key, a, b));
                }
            }
            let mut want_front_flat = front_spans(whole_touches.into_iter());

            got_ask.sort_unstable();
            want_ask.sort_unstable();
            assert_eq!(got_ask, want_ask, "round {round}: ask_ranges mismatch");

            got_stale_flat.sort_unstable();
            want_stale.sort_unstable();
            assert_eq!(got_stale_flat, want_stale, "round {round}: stale_spans mismatch");

            got_front_flat.sort_unstable();
            want_front_flat.sort_unstable();
            assert_eq!(got_front_flat, want_front_flat, "round {round}: front_groups mismatch");
        }
    }

    /// 验证 `Batch::refresh_spans_grouped` 扁平调度大缓冲切片与多副本并行刷新，
    /// 正确刷新客体字节、合并卡侧脏区间并写入 `ahead`/`clean` 缓存。
    #[test]
    fn flat_refresh_spans_grouped_splits_large_buffers_and_updates_caches() {
        use crate::shadow::Shadow;
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        const BLOCK: usize = crate::watch::PAGE;
        const BIG: usize = 1 << 20; // 1 MiB (>= 512 KiB -> 4x 256 KiB chunks)
        const SMALL: usize = 128 << 10; // 128 KiB (< 512 KiB -> 1 chunk)
        // SAFETY: 测试用写监视客体内存。
        let (reg_big, reg_small) = unsafe {
            let a = VirtualAlloc(
                std::ptr::null(),
                BIG,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            ) as usize;
            let b = VirtualAlloc(
                std::ptr::null(),
                SMALL,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            ) as usize;
            (a, b)
        };
        assert_ne!(reg_big, 0);
        assert_ne!(reg_small, 0);
        for page in 0..(BIG / BLOCK) {
            // SAFETY: 已提交测试内存。
            unsafe {
                std::ptr::write_bytes((reg_big + page * BLOCK) as *mut u8, (page as u8).wrapping_add(1), BLOCK);
            }
        }
        // SAFETY: 已提交测试内存。
        unsafe {
            std::ptr::write_bytes(reg_small as *mut u8, 0x5A, SMALL);
        }
        let mut buf_big = vec![0u8; BIG];
        let mut buf_small = vec![0u8; SMALL];
        let s_big = Shadow::unbacked(reg_big as u64, buf_big.as_mut_ptr(), BIG as u64, true);
        let s_small = Shadow::unbacked(reg_small as u64, buf_small.as_mut_ptr(), SMALL as u64, true);

        let mut batch = Batch::default();
        batch.refresh_front_planned(
            2,
            vec![
                (s_big.clone(), vec![(reg_big, reg_big + BIG)]),
                (s_small.clone(), vec![(reg_small, reg_small + SMALL)]),
            ],
            Vec::new(),
        );

        for page in 0..(BIG / BLOCK) {
            let off = page * BLOCK;
            let want = (page as u8).wrapping_add(1);
            assert!(buf_big[off..off + BLOCK].iter().all(|&b| b == want));
        }
        assert!(buf_small.iter().all(|&b| b == 0x5A));
        assert_eq!(s_big.take_dirty(), vec![(0, BIG)]);
        assert_eq!(s_small.take_dirty(), vec![(0, SMALL)]);

        // `ahead` / `clean` 已登记，二次 `batch.add` 命中短路零入队。
        batch.add(&s_big, reg_big + 4096, 8192);
        batch.add(&s_small, reg_small, 4096);
        assert!(batch.refreshes.is_empty());

        crate::watch::title_memory_freed(reg_big, 0);
        crate::watch::title_memory_freed(reg_small, 0);
        // SAFETY: 释放测试分配。
        unsafe {
            VirtualFree(reg_big as *mut _, 0, MEM_RELEASE);
            VirtualFree(reg_small as *mut _, 0, MEM_RELEASE);
        }
    }

    /// 验证 4 槽 `AheadLru` 正确提升热项、保留 4 个活跃区间、精准局部失效且绝不跨越空洞。
    #[test]
    fn ahead_lru_4_slots_promotes_and_invalidates_without_bridging_holes() {
        use super::AheadLru;
        let mut lru = AheadLru::default();
        lru.insert(1, 0x1000, 0x2000);
        lru.insert(2, 0x4000, 0x5000);
        lru.insert(3, 0x8000, 0x9000);
        lru.insert(4, 0xC000, 0xD000);
        assert!(lru.contains(1, 0x1100, 0x1800));
        assert_eq!(lru.slots[0], (1, 0x1000, 0x2000), "命中槽应提升至 MRU 槽 0");
        // 插入第 5 个区间时淘汰最久未用的槽 3（即 key=2），1/3/4/5 均保持命中。
        lru.insert(5, 0x1_0000, 0x1_1000);
        assert!(!lru.contains(2, 0x4000, 0x5000));
        assert!(lru.contains(3, 0x8000, 0x9000));
        assert!(lru.contains(4, 0xC000, 0xD000));
        assert!(lru.contains(5, 0x1_0000, 0x1_1000));
        assert!(lru.contains(1, 0x1000, 0x2000));
        // 同 key 的不相交区间插入后（淘汰槽 3 的 key=3）两区间同时保活，且不得桥接中间空洞。
        lru.insert(1, 0x3_0000, 0x3_1000);
        assert!(lru.contains(1, 0x1000, 0x1800));
        assert!(lru.contains(1, 0x3_0000, 0x3_0800));
        assert!(!lru.contains(1, 0x2_0000, 0x2_1000));
        // 区间失效仅清理重叠项（key=4）。
        lru.invalidate_range(0xC200, 0xC400);
        assert!(!lru.contains(4, 0xC000, 0xD000));
        assert!(lru.contains(1, 0x1000, 0x2000));
        assert!(lru.contains(5, 0x1_0000, 0x1_1000));
        lru.remove_copy(1);
        assert!(!lru.contains(1, 0x1000, 0x2000));
        assert!(!lru.contains(1, 0x3_0000, 0x3_1000));
        assert!(lru.contains(5, 0x1_0000, 0x1_1000));
        lru.clear();
        assert!(!lru.contains(5, 0x1_0000, 0x1_1000));
    }

    /// 验证 `PlanScratch` 跳过 `!asked_ahead && !writes_pending` 的冗余 `all_spans` 构造与 `merge_sorted_spans` 快径，
    /// 并验证融合单遍 `refresh_spans_grouped` 在二次调用时跳过全部干净副本、局部写后仅刷新脏副本。
    #[test]
    fn fused_refresh_spans_grouped_skips_clean_and_refreshes_dirty_single_pass() {
        use super::{PlanScratch, Step, list_front_inner, merge_sorted_spans, should_parallel_plan};
        use crate::shadow::Shadow;
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        const BLOCK: usize = crate::watch::PAGE;
        const GROUPS: usize = 12;

        // 核验微批内联与并行规划门槛（`front_groups >= 12 || total_spans >= 96` 且 `>= 2` 副本）。
        assert!(!should_parallel_plan(false, 12, 96));
        assert!(!should_parallel_plan(true, 1, 128));
        assert!(!should_parallel_plan(true, 4, 16));
        assert!(!should_parallel_plan(true, 11, 95));
        assert!(should_parallel_plan(true, 12, 12));
        assert!(should_parallel_plan(true, 2, 96));

        // `merge_sorted_spans` 单区间合并与保空洞验证。
        let mut dst = Vec::new();
        merge_sorted_spans(&mut dst, &[(0x1000, 0x2000)]);
        assert_eq!(dst, vec![(0x1000, 0x2000)]);
        merge_sorted_spans(&mut dst, &[(0x2000, 0x3000)]);
        assert_eq!(dst, vec![(0x1000, 0x3000)]);
        merge_sorted_spans(&mut dst, &[(0x10_0000, 0x10_1000)]);
        assert_eq!(dst, vec![(0x1000, 0x3000), (0x10_0000, 0x10_1000)]);

        // SAFETY: 测试用 12 块写监视内存，同时覆盖小批（4 副本内联）与并行门槛（12 副本 `wide_each`）。
        let regs: Vec<usize> = (0..GROUPS)
            .map(|_| unsafe {
                let p = VirtualAlloc(
                    std::ptr::null(),
                    BLOCK,
                    MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                    PAGE_READWRITE,
                ) as usize;
                assert_ne!(p, 0);
                std::ptr::write_bytes(p as *mut u8, 0x33, BLOCK);
                p
            })
            .collect();
        let mut bufs: Vec<Vec<u8>> = (0..GROUPS).map(|_| vec![0u8; BLOCK]).collect();
        let shadows: Vec<Arc<Shadow>> = (0..GROUPS)
            .map(|i| Shadow::unbacked(regs[i] as u64, bufs[i].as_mut_ptr(), BLOCK as u64, false))
            .collect();

        // 验证 `PlanScratch` 在 `need_ask_stale = false`（跳过 `all_spans`）时仍正确产出 `front_groups`。
        let steps = vec![
            Step::Refresh(shadows[0].clone(), regs[0], BLOCK),
            Step::GpuWrite(shadows[0].clone(), regs[0], 4096),
            Step::Refresh(shadows[0].clone(), regs[0] + 4096, 4096),
        ];
        let front = list_front_inner(&steps, false, false);
        let mut scratch = PlanScratch::default();
        let mut last = (0usize, 0usize);
        scratch.add_front(&front, 1, false, false, &mut last);
        let (ask, stale, groups) = scratch.finish(false);
        assert!(ask.is_empty() && stale.is_empty());
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].1, vec![(regs[0], regs[0] + BLOCK)]);

        let mk_groups = |n: usize| {
            (0..n)
                .map(|i| (shadows[i].clone(), vec![(regs[i], regs[i] + BLOCK)]))
                .collect::<Vec<_>>()
        };

        // 先测微批内联路径（4 副本 `< 12`），再测并行路径（12 副本 `>= 12`）。
        let mut batch_small = Batch::default();
        batch_small.refresh_front_planned(1, mk_groups(4), Vec::new());
        for buf in &bufs[..4] {
            assert!(buf.iter().all(|&b| b == 0x33));
        }

        let mut batch = Batch::default();
        batch.refresh_front_planned(1, mk_groups(GROUPS), Vec::new());
        for buf in &bufs {
            assert!(buf.iter().all(|&b| b == 0x33));
        }

        // 在 `ask_once` 窗口内验证单遍融合 `plan_refresh_if_changed` 全干净快跳（并发测试可能结束 `ask_once`，允许重试）。
        let ask_ranges: Vec<(usize, usize)> = regs.iter().map(|&r| (r, r + BLOCK)).collect();
        let mut all_skipped = false;
        for _ in 0..100 {
            crate::watch::ask_once(&ask_ranges);
            all_skipped = (0..GROUPS).all(|i| {
                let p = shadows[i].plan_refresh_if_changed(&[(regs[i], regs[i] + BLOCK)]);
                p.skipped_spans == 1 && p.chunks.is_empty()
            });
            crate::watch::ask_once_end();
            if all_skipped {
                break;
            }
        }
        assert!(all_skipped, "未改写副本在 `ask_once` 下应全数命中单遍快跳");

        // 未改写时二次 `refresh_front_planned`（12 副本并行路径）保持数据不变。
        let mut batch2 = Batch::default();
        batch2.refresh_front_planned(1, mk_groups(GROUPS), Vec::new());
        for buf in &bufs {
            assert!(buf.iter().all(|&b| b == 0x33));
        }

        // 仅改写第 2 号（微批内联路径）与第 7 号（并行路径）副本首字节，验证精准刷新且不误伤其余副本。
        // SAFETY: 已提交测试内存。
        unsafe { (regs[2] as *mut u8).write_volatile(0x7E) };
        let mut batch3 = Batch::default();
        batch3.refresh_front_planned(1, mk_groups(4), Vec::new());
        assert_eq!(bufs[2][0], 0x7E);
        assert_eq!(bufs[0][0], 0x33);

        // SAFETY: 已提交测试内存。
        unsafe { (regs[7] as *mut u8).write_volatile(0x6D) };
        let mut batch4 = Batch::default();
        batch4.refresh_front_planned(1, mk_groups(GROUPS), Vec::new());
        assert_eq!(bufs[7][0], 0x6D);
        assert_eq!(bufs[0][0], 0x33);

        for reg in regs {
            crate::watch::title_memory_freed(reg, 0);
            // SAFETY: 释放测试分配。
            unsafe { VirtualFree(reg as *mut _, 0, MEM_RELEASE) };
        }
    }

    #[test]
    fn refresh_lpt_ema_weights_and_chunk_subsplit_preserve_order() {
        use std::sync::atomic::Ordering::Relaxed;
        // 相同字节下纹理每 KiB 耗时高于缓冲时，LPT 权重应将纹理排在缓冲之前。
        let tex_w = super::estimated_refresh_weight(256 << 10, 1024);
        let buf_w = super::estimated_refresh_weight(256 << 10, 256);
        assert!(tex_w > buf_w * 3);
        // EMA 随实测样本平滑收敛且受上下界保护。
        let ema = std::sync::atomic::AtomicU64::new(256);
        for _ in 0..32 {
            super::record_cost_ema(&ema, 64 << 10, 64 * 2048);
        }
        let converged = ema.load(Relaxed);
        assert!((1800..=2048).contains(&converged), "EMA 应收敛到实测 2048 ns/KiB 附近，实际 {converged}");
        // 超小样本不应扰动 EMA。
        super::record_cost_ema(&ema, 512, 999_999);
        assert_eq!(ema.load(Relaxed), converged);
    }
}

/// 刷新 LPT 耗时估算 EMA 最小采样字节阈值（4 KiB，过滤极短计时噪声）。
const EMA_MIN_SAMPLE_BYTES: usize = 4 << 10;
const EMA_MIN_NS_PER_KIB: u64 = 16;
const EMA_MAX_NS_PER_KIB: u64 = 65_536;

/// 历史实测每 KiB 刷新耗时 EMA（纳秒/KiB）：纹理含解瓦片与哈希开销，初值高于缓冲。
static TEX_NS_PER_KIB_EMA: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1024);
static BUF_NS_PER_KIB_EMA: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(256);

#[inline]
fn estimated_refresh_weight(bytes: usize, ns_per_kib: u64) -> u64 {
    let kib = (bytes.max(1024) >> 10) as u64;
    kib.saturating_mul(ns_per_kib.clamp(EMA_MIN_NS_PER_KIB, EMA_MAX_NS_PER_KIB)).max(2)
}

#[inline]
fn record_cost_ema(ema: &std::sync::atomic::AtomicU64, bytes: usize, elapsed_ns: u64) {
    if bytes < EMA_MIN_SAMPLE_BYTES || elapsed_ns == 0 {
        return;
    }
    let sample = (u128::from(elapsed_ns).saturating_mul(1024) / bytes as u128)
        .clamp(u128::from(EMA_MIN_NS_PER_KIB), u128::from(EMA_MAX_NS_PER_KIB)) as u64;
    let old = ema.load(Ordering::Relaxed);
    let next = (old.saturating_mul(7).saturating_add(sample) / 8)
        .clamp(EMA_MIN_NS_PER_KIB, EMA_MAX_NS_PER_KIB);
    ema.store(next, Ordering::Relaxed);
}
