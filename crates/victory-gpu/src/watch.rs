//! Which title memory the title wrote since a host copy took it (decision
//! 0007, "Copies of title memory"). The runtime reserves title GPU memory
//! with write watching (`victory-hle` xmem), so the kernel keeps a dirty bit
//! per 4 KiB page; asking for a range's written pages also clears them. Host
//! copies of the same memory can overlap (nested buffers, textures in
//! buffers), so what one asks is kept here for the others: a journal of
//! each page's last write, numbered by the asking.
//!
//! Physical-page views (xmem's sections) cannot be write-watched. There a
//! copy leaves each 64 KiB block it took read-only, and our vectored handler
//! takes the first write to it: it notes the block as written and gives the
//! write access back. The runtime tells us when it maps or unmaps views
//! ([`title_memory_remapped`]), which resets their protection. Blocks found
//! wholly uncommitted are skipped while they remain so; one query can
//! confirm a whole region, including ordinary reservations between views.
//!
//! The title shows one physical page at several addresses, and writes it
//! through one while the card reads it at another. So a block is clean, and
//! known by its bit, only while every view of its page is read-only
//! ([`cover`]): a write through any of them faults, opens them all and takes
//! clean and bit from all of them ([`open`]). A view mapped anew of a page
//! that is guarded elsewhere has the others looked at again
//! ([`views_mapped_batch`]). What we write ourselves is told at one address and
//! counts at all ([`writing`], [`landed_beside`], [`wrote`]). Not so for a
//! page shown in more than [`MANY_VIEWS`] places (what the title shows where
//! it has nothing). `VICTORY_VIEW_GUARD=0`: each address for itself, as
//! before.

use std::collections::BTreeMap;
use std::ops::{Bound, RangeBounds};
use std::sync::{Condvar, Mutex, RwLock};

/// The unit tracked and copied: 64 KiB, the console's page (the kernel's
/// 4 KiB pages fold into it). Finer units made the checks of the world's
/// big buffers cost more than the copies they saved.
pub(crate) const PAGE: usize = 64 << 10;
/// The kernel's page, the unit of its answers.
const KERNEL_PAGE: usize = 4096;

/// The parts of a page.
const PARTS: usize = PAGE / KERNEL_PAGE;
/// All of them.
const WHOLE: u16 = u16::MAX;

/// Whether the parts of a page that the kernel names are kept, and a refresh
/// copies those (`VICTORY_PAGE_PARTS=0`: the 64 KiB page, as before).
///
/// The kernel says which 4 KiB pages were written, and a copy took the 64 KiB
/// around each: 29 MB a frame written so were most of 114 MB copied, and as
/// much sent up and hashed again on the card (session play-1125-0203, run
/// cpu-2). What is checked is as before, a page.
fn parts_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PAGE_PARTS").is_none_or(|v| v != "0"))
}

/// 单分片 `Shard::written` 触发惰性老化裁剪的高水位（每分片覆盖 64 MiB 条带）；
/// 超阈且达冷却步数后，将 `stamp <= now - SHARD_PRUNE_AGE` 的古早冷页并入紧致 `pruned_runs` 并抬高 `pruned_floor`。
const SHARD_PRUNE_HIGH: usize = 1024;
/// 单分片 `Shard::parts` 触发老化清理的高水位（每项 `[u64; 16]` 占 128 B；缺失时 `parts_since` 保守回落 `WHOLE`，零漏写）。
const SHARD_PARTS_HIGH: usize = 512;
/// 仅对距当前 `now` 超过该询问代数的冷页执行老化裁剪（稳态约 0.5–2 s），绝不波及活跃缓冲。
const SHARD_PRUNE_AGE: u64 = 16_384;
/// 同分片裁剪冷却步数，防止高写入热点分片在每次 `note` 时反复扫表。
const SHARD_PRUNE_COOLDOWN: u32 = 256;
/// 单分片 `pruned_runs` 条目上限（仅在同 64 MiB 块内按最小缝隙保守并拢，保证页号严格归属本分片）。
const SHARD_PRUNED_RUNS_MAX: usize = 1024;

impl Shard {
    const fn new() -> Shard {
        Shard {
            written: BTreeMap::new(),
            parts: std::collections::HashMap::with_hasher(std::hash::BuildHasherDefault::new()),
            pruned_floor: 0,
            pruned_runs: Vec::new(),
            prune_ops: 0,
            parts_prune_ops: 0,
        }
    }

    /// 判定 `page` 是否已落入本分片的老化裁剪区间 `pruned_runs`。
    #[inline]
    fn pruned_contains(&self, page: usize) -> bool {
        if self.pruned_floor == 0 || self.pruned_runs.is_empty() {
            return false;
        }
        let idx = self.pruned_runs.partition_point(|r| r.1 <= page);
        self.pruned_runs.get(idx).is_some_and(|&(f, l)| (f..l).contains(&page))
    }

    /// 将严格升序的已老化页列表并入 `self.pruned_runs`（相邻合并，超上限时仅在同 `SHARD_SHIFT` 块内保守并拢最小缝隙）。
    fn add_pruned_pages(&mut self, pages: &[usize]) {
        if pages.is_empty() {
            return;
        }
        let mut incoming: Vec<(usize, usize)> = Vec::new();
        for &p in pages {
            match incoming.last_mut() {
                Some((_, end)) if *end == p => *end = p + 1,
                Some((_, end)) if p < *end => {}
                _ => incoming.push((p, p + 1)),
            }
        }
        let mut merged: Vec<(usize, usize)> = Vec::with_capacity(self.pruned_runs.len() + incoming.len());
        let (mut i, mut j) = (0usize, 0usize);
        let push_merged = |out: &mut Vec<(usize, usize)>, (f, l): (usize, usize)| {
            match out.last_mut() {
                Some((_, prev_l)) if f <= *prev_l => *prev_l = (*prev_l).max(l),
                _ => out.push((f, l)),
            }
        };
        while i < self.pruned_runs.len() && j < incoming.len() {
            if self.pruned_runs[i].0 <= incoming[j].0 {
                push_merged(&mut merged, self.pruned_runs[i]);
                i += 1;
            } else {
                push_merged(&mut merged, incoming[j]);
                j += 1;
            }
        }
        for &r in &self.pruned_runs[i..] {
            push_merged(&mut merged, r);
        }
        for &r in &incoming[j..] {
            push_merged(&mut merged, r);
        }
        // 超上限时仅合并同一 64 MiB 分片块内的最小缝隙，严防跨 4 GiB 块吞入其他分片的页号。
        while merged.len() > SHARD_PRUNED_RUNS_MAX {
            let mut best: Option<(usize, usize)> = None;
            for k in 0..merged.len() - 1 {
                let a = merged[k];
                let b = merged[k + 1];
                if ((a.1 - 1) >> SHARD_SHIFT) != (b.0 >> SHARD_SHIFT) {
                    continue;
                }
                let gap = b.0 - a.1;
                if best.is_none_or(|(_, bg)| gap < bg) {
                    best = Some((k, gap));
                }
            }
            let Some((k, _)) = best else {
                break;
            };
            merged[k].1 = merged[k + 1].1;
            merged.remove(k + 1);
        }
        self.pruned_runs = merged;
    }

    /// 从 `self.pruned_runs` 中精确挖去已释放/解映射页区间 `[first, last)`。
    fn subtract_pruned_range(&mut self, first: usize, last: usize) {
        if first >= last || self.pruned_runs.is_empty() {
            return;
        }
        let start_idx = self.pruned_runs.partition_point(|r| r.1 <= first);
        if self.pruned_runs.get(start_idx).is_none_or(|r| r.0 >= last) {
            return;
        }
        let mut out: Vec<(usize, usize)> = Vec::with_capacity(self.pruned_runs.len() + 1);
        out.extend_from_slice(&self.pruned_runs[..start_idx]);
        let mut idx = start_idx;
        while idx < self.pruned_runs.len() {
            let (rf, rl) = self.pruned_runs[idx];
            if rf >= last {
                out.extend_from_slice(&self.pruned_runs[idx..]);
                break;
            }
            if rf < first {
                out.push((rf, first));
            }
            if rl > last {
                out.push((last, rl));
            }
            idx += 1;
        }
        self.pruned_runs = out;
    }

    /// 老化裁剪本分片中所有最后写入 `<= cutoff` 的冷页并抬高 `pruned_floor`，返回裁剪页数。
    fn prune_older_than(&mut self, cutoff: u64) -> usize {
        if cutoff == 0 || cutoff <= self.pruned_floor {
            return 0;
        }
        let old: Vec<usize> = self
            .written
            .iter()
            .filter_map(|(&p, &w)| (w <= cutoff).then_some(p))
            .collect();
        if old.is_empty() {
            return 0;
        }
        for &p in &old {
            self.written.remove(&p);
            self.parts.remove(&p);
        }
        self.add_pruned_pages(&old);
        self.pruned_floor = cutoff;
        let written = &self.written;
        self.parts.retain(|p, _| written.get(p).is_some_and(|&w| w > cutoff));
        old.len()
    }

    /// 仅清理 `Shard::parts` 中过旧的 4 KiB 子页记录（缺失项在 `parts_since` 保守回落 `WHOLE`，零漏写）。
    fn prune_parts_older_than(&mut self, cutoff: u64) {
        if cutoff == 0 {
            return;
        }
        let written = &self.written;
        self.parts.retain(|p, _| written.get(p).is_some_and(|&w| w > cutoff));
    }

    /// 精确移除 `[first, last)` 内不晚于 `cutoff` 的历史写入记录（用于 `title_memory_freed` / `unmapping`）。
    fn forget_range(&mut self, first: usize, last: usize, cutoff: u64) -> usize {
        if first >= last {
            return 0;
        }
        let gone: Vec<usize> = self
            .written
            .range(first..last)
            .filter_map(|(&p, &w)| (w <= cutoff).then_some(p))
            .collect();
        for &p in &gone {
            self.written.remove(&p);
            self.parts.remove(&p);
        }
        if self.pruned_floor <= cutoff {
            self.subtract_pruned_range(first, last);
        }
        gone.len()
    }

    /// 读锁快检本分片在 `[first, last)` 内是否存在任意活跃或已老化记录。
    #[inline]
    fn has_any_in(&self, first: usize, last: usize) -> bool {
        if first >= last {
            return false;
        }
        if self.written.range(first..last).next().is_some() {
            return true;
        }
        if self.pruned_floor != 0 && !self.pruned_runs.is_empty() {
            let idx = self.pruned_runs.partition_point(|r| r.1 <= first);
            if self.pruned_runs.get(idx).is_some_and(|r| r.0 < last) {
                return true;
            }
        }
        false
    }

    /// 按页号严格升序归并输出 `[first, last)` 内的 `written` 与 `pruned_runs`（`written` 优先，无重复页）。
    fn extend_range(&self, first: usize, last: usize, out: &mut Vec<(usize, u64)>) {
        if first >= last {
            return;
        }
        if self.pruned_floor == 0 || self.pruned_runs.is_empty() {
            out.extend(self.written.range(first..last).map(|(&p, &w)| (p, w)));
            return;
        }
        let floor = self.pruned_floor;
        let mut w_iter = self.written.range(first..last).peekable();
        let start_idx = self.pruned_runs.partition_point(|r| r.1 <= first);
        for &(rf, rl) in &self.pruned_runs[start_idx..] {
            if rf >= last {
                break;
            }
            let lo = rf.max(first);
            let hi = rl.min(last);
            while let Some(&(&wp, &ww)) = w_iter.peek() {
                if wp >= lo {
                    break;
                }
                out.push((wp, ww));
                w_iter.next();
            }
            let mut p = lo;
            while p < hi {
                match w_iter.peek() {
                    Some(&(&wp, &ww)) if wp < hi => {
                        while p < wp {
                            out.push((p, floor));
                            p += 1;
                        }
                        out.push((wp, ww.max(floor)));
                        p = wp + 1;
                        w_iter.next();
                    }
                    _ => {
                        while p < hi {
                            out.push((p, floor));
                            p += 1;
                        }
                    }
                }
            }
        }
        for (&wp, &ww) in w_iter {
            out.push((wp, ww));
        }
    }

    /// 供 `nothing_new` 检查本分片 `[s_from, s_to)` 内是否存在被 `pruned_runs` 覆盖且 `taken < pruned_floor` 的陈旧页。
    #[inline]
    fn any_pruned_stale(
        &self,
        s_from: usize,
        s_to: usize,
        base_first: usize,
        taken: &[u64],
        ranged: u64,
    ) -> bool {
        let floor = self.pruned_floor;
        if floor == 0 || ranged >= floor || self.pruned_runs.is_empty() || s_from >= s_to {
            return false;
        }
        let idx = self.pruned_runs.partition_point(|r| r.1 <= s_from);
        for &(rf, rl) in &self.pruned_runs[idx..] {
            if rf >= s_to {
                break;
            }
            let lo = rf.max(s_from);
            let hi = rl.min(s_to);
            if taken[lo - base_first..hi - base_first].iter().any(|&t| t < floor) {
                return true;
            }
        }
        false
    }

    /// Page `page` was found written by asking `now`: the parts in `parts`
    /// (a bit each). The asking that found it written before (0: none).
    ///
    /// A page's notes only go up: with the journal held alone `now` is the
    /// newest number there is, as it always was; noted under the shared lock
    /// (renderer port #7) another asking with a higher number may have
    /// noted it first.
    fn note(&mut self, page: usize, parts: u16, now: u64) -> u64 {
        let before = self.written.get(&page).copied().unwrap_or_else(|| {
            if self.pruned_floor != 0 && self.pruned_contains(page) {
                self.pruned_floor
            } else {
                0
            }
        });
        self.written.insert(page, before.max(now));
        if parts == WHOLE || !parts_on() {
            if now >= before {
                self.parts.remove(&page);
            } else if let Some(all) = self.parts.get_mut(&page) {
                all.iter_mut().for_each(|at| *at = (*at).max(now));
            }
        } else {
            let all = self.parts.entry(page).or_insert([before; PARTS]);
            for (k, at) in all.iter_mut().enumerate() {
                if parts >> k & 1 != 0 {
                    *at = (*at).max(now);
                }
            }
        }
        self.prune_ops = self.prune_ops.wrapping_add(1);
        if self.written.len() > SHARD_PRUNE_HIGH && self.prune_ops >= SHARD_PRUNE_COOLDOWN {
            self.prune_ops = 0;
            self.prune_older_than(now.saturating_sub(SHARD_PRUNE_AGE));
        } else if self.parts.len() > SHARD_PARTS_HIGH {
            self.parts_prune_ops = self.parts_prune_ops.wrapping_add(1);
            if self.parts_prune_ops >= SHARD_PRUNE_COOLDOWN {
                self.parts_prune_ops = 0;
                self.prune_parts_older_than(now.saturating_sub(SHARD_PRUNE_AGE));
            }
        }
        before
    }

    /// The parts of `page` written by an asking after `taken`.
    fn parts_since(&self, page: usize, taken: u64) -> u16 {
        match self.parts.get(&page) {
            Some(all) => all.iter().enumerate().filter(|(_, at)| **at > taken).fold(0, |m, (k, _)| m | 1 << k),
            None => WHOLE,
        }
    }
}

/// The pages of a part of the journal ([`Notes`]): pieces of
/// `1 << SHARD_SHIFT` pages (64 MiB), every [`SHARDS`]th piece in one part.
const SHARD_SHIFT: u32 = 10;
/// The parts: a bit each in a `u64` ([`shards_of`]).
const SHARDS: usize = 64;

fn shard_of(page: usize) -> usize {
    (page >> SHARD_SHIFT) % SHARDS
}

/// The parts that hold pages `[first, last)`, a bit each.
fn shards_of(first: usize, last: usize) -> u64 {
    if first >= last {
        return 0;
    }
    let (a, b) = (first >> SHARD_SHIFT, (last - 1) >> SHARD_SHIFT);
    if b - a + 1 >= SHARDS {
        return u64::MAX;
    }
    (a..=b).fold(0, |m, piece| m | 1 << (piece % SHARDS))
}

/// The parts that hold `pages`, a bit each.
fn shards_of_pages(pages: impl IntoIterator<Item = usize>) -> u64 {
    pages.into_iter().fold(0, |m, page| m | 1 << shard_of(page))
}

/// The pages' notes, in parts of their own, each under a lock of its own
/// (renderer port #7). Only reached through [`JOURNAL`]: held alone, its
/// holder changes them with no part's lock; held shared, a reader reads a
/// part at a time, and who notes or needs a number that counts holds the
/// parts it touches ([`Notes::hold`]).
#[repr(align(64))]
struct AlignedShard(RwLock<Shard>);

struct Notes([AlignedShard; SHARDS]);

/// A part of [`Notes`].
struct Shard {
    /// Page number → the asking that last found it written.
    written: BTreeMap<usize, u64>,
    /// The same for each of a page's sixteen parts ([`KERNEL_PAGE`]), where
    /// the parts are known ([`parts_on`]); a page that is not here was
    /// written whole, as far as anyone knows.
    parts: std::collections::HashMap<usize, [u64; PARTS], std::hash::BuildHasherDefault<PageHash>>,
    /// 本分片已完成老化裁剪的询问水位线：`pruned_runs` 内历史写页均不晚于此值。
    pruned_floor: u64,
    /// 按页号严格升序、互不相交且相邻合并的已老化写页区间 `[first, last)`（全部归属本分片）。
    pruned_runs: Vec<(usize, usize)>,
    /// `written` / `parts` 老化裁剪冷却计数。
    prune_ops: u32,
    parts_prune_ops: u32,
}

impl Notes {
    const fn new() -> Notes {
        Notes([const { AlignedShard(RwLock::new(Shard::new())) }; SHARDS])
    }

    /// The part of `page`, with the journal held alone.
    fn shard_mut(&mut self, page: usize) -> &mut Shard {
        self.0[shard_of(page)].0.get_mut().unwrap_or_else(|e| e.into_inner())
    }

    /// A part to read, the journal held shared or alone.
    fn read(&self, shard: usize) -> std::sync::RwLockReadGuard<'_, Shard> {
        if let Ok(s) = self.0[shard].0.try_read() {
            return s;
        }
        let began = std::time::Instant::now();
        let s = self.0[shard].0.read().unwrap_or_else(|e| e.into_inner());
        port7_waited(P7_PART_WAITS, began);
        s
    }

    /// See [`Shard::note`]; the journal held alone.
    fn note(&mut self, page: usize, parts: u16, now: u64) -> u64 {
        self.shard_mut(page).note(page, parts, now)
    }

    /// See [`Shard::parts_since`].
    #[allow(dead_code)]
    fn parts_since(&self, page: usize, taken: u64) -> u16 {
        self.read(shard_of(page)).parts_since(page, taken)
    }

    /// 按分片逐段校验 `[first, last)`：回调收到当前分片读锁 `&Shard` 及该分片对应的页子区间 `[s_from, s_to)`，
    /// 供 `nothing_new` 先核对 `pruned_floor`/`pruned_runs` 再扫精简后的 `written` 与 `parts_since`，零堆分配。
    fn all_shards_clean(
        &self,
        first: usize,
        last: usize,
        mut check: impl FnMut(&Shard, usize, usize) -> bool,
    ) -> bool {
        if first >= last {
            return true;
        }
        let (a, b) = (first >> SHARD_SHIFT, (last - 1) >> SHARD_SHIFT);
        if a == b {
            let s = self.read(a % SHARDS);
            return check(&s, first, last);
        }
        if b - a < 4 * SHARDS {
            for piece in a..=b {
                let from = first.max(piece << SHARD_SHIFT);
                let to = last.min((piece + 1) << SHARD_SHIFT);
                let s = self.read(piece % SHARDS);
                if !check(&s, from, to) {
                    return false;
                }
            }
            return true;
        }
        for shard in 0..SHARDS {
            let s = self.read(shard);
            if !check(&s, first, last) {
                return false;
            }
        }
        true
    }

    /// The notes of pages `[first, last)` in page order. A part at a time.
    fn range(&self, first: usize, last: usize) -> Vec<(usize, u64)> {
        if first >= last {
            return Vec::new();
        }
        let (a, b) = (first >> SHARD_SHIFT, (last - 1) >> SHARD_SHIFT);
        let mut out = Vec::new();
        if a == b {
            self.read(a % SHARDS).extend_range(first, last, &mut out);
            return out;
        }
        if b - a < 4 * SHARDS {
            for piece in a..=b {
                let from = first.max(piece << SHARD_SHIFT);
                let to = last.min((piece + 1) << SHARD_SHIFT);
                self.read(piece % SHARDS).extend_range(from, to, &mut out);
            }
            return out;
        }
        for shard in 0..SHARDS {
            self.read(shard).extend_range(first, last, &mut out);
        }
        out.sort_unstable();
        out
    }

    /// 精确清理 `page_runs` 覆盖且写入序号 `<= cutoff` 的页日志（读锁预检快径，仅对有命中的分片加写锁）。
    fn forget_runs(&self, page_runs: &[(usize, usize)], cutoff: u64) {
        let mut mask = 0u64;
        for &(first, last) in page_runs {
            mask |= shards_of(first, last);
        }
        let mut m = mask;
        while m != 0 {
            let shard = m.trailing_zeros() as usize;
            m &= m - 1;
            let hit = {
                let s = self.read(shard);
                page_runs.iter().any(|&(f, l)| s.has_any_in(f, l))
            };
            if !hit {
                continue;
            }
            let mut s = self.write(shard);
            for &(f, l) in page_runs {
                if shards_of(f, l) & (1u64 << shard) != 0 {
                    s.forget_range(f, l, cutoff);
                }
            }
        }
    }

    /// The parts `shards` (a bit each), held until dropped: for writing
    /// (`write`) or reading. Taken in order: whoever waits for a part holds
    /// only lower ones, so no two holders wait for each other.
    fn hold(&self, shards: u64, write: bool) -> Held<'_> {
        let count = shards.count_ones() as usize;
        if count == 0 {
            return Held::Empty;
        }
        if count == 1 {
            let shard = shards.trailing_zeros() as usize;
            return if write {
                Held::OneWrite(shard, self.write(shard))
            } else {
                Held::OneRead(shard, self.read(shard))
            };
        }
        let mut read = if write { Vec::new() } else { Vec::with_capacity(count) };
        let mut write_guards = if write { Vec::with_capacity(count) } else { Vec::new() };
        let mut m = shards;
        while m != 0 {
            let shard = m.trailing_zeros() as usize;
            m &= m - 1;
            if write {
                write_guards.push(self.write(shard));
            } else {
                read.push(self.read(shard));
            }
        }
        Held::Many { shards, read, write: write_guards }
    }

    fn write(&self, shard: usize) -> std::sync::RwLockWriteGuard<'_, Shard> {
        let lock = &self.0[shard].0;
        match lock.try_write() {
            Ok(g) => g,
            Err(_) => {
                let began = std::time::Instant::now();
                let g = lock.write().unwrap_or_else(|e| e.into_inner());
                port7_waited(P7_PART_WAITS, began);
                g
            }
        }
    }
}

/// The pieces of pages `[first, last)` in page order, each in one part;
/// `None` for a range of more pieces than is worth walking (then each part
/// is looked at once).
#[cfg(test)]
fn pieces(first: usize, last: usize) -> Option<Vec<(usize, usize)>> {
    if first >= last {
        return Some(Vec::new());
    }
    let (a, b) = (first >> SHARD_SHIFT, (last - 1) >> SHARD_SHIFT);
    if b - a >= 4 * SHARDS {
        return None;
    }
    Some((a..=b).map(|piece| (first.max(piece << SHARD_SHIFT), last.min((piece + 1) << SHARD_SHIFT))).collect())
}

/// Parts of [`Notes`] held ([`Notes::hold`]): inline for the common
/// single-shard case so hot refreshes avoid heap allocations.
enum Held<'a> {
    Empty,
    OneRead(usize, std::sync::RwLockReadGuard<'a, Shard>),
    OneWrite(usize, std::sync::RwLockWriteGuard<'a, Shard>),
    Many {
        shards: u64,
        read: Vec<std::sync::RwLockReadGuard<'a, Shard>>,
        write: Vec<std::sync::RwLockWriteGuard<'a, Shard>>,
    },
}

impl Held<'_> {
    /// The place among those held of the part of `page`.
    fn place(shards: u64, page: usize) -> usize {
        let shard = shard_of(page);
        assert!(shards >> shard & 1 != 0, "page {page:#x}: its part is not held");
        (shards & ((1u64 << shard) - 1)).count_ones() as usize
    }

    fn shard(&self, page: usize) -> &Shard {
        match self {
            Held::OneRead(s, g) => {
                assert_eq!(*s, shard_of(page), "page {page:#x}: its part is not held");
                g
            }
            Held::OneWrite(s, g) => {
                assert_eq!(*s, shard_of(page), "page {page:#x}: its part is not held");
                g
            }
            Held::Many { shards, read, write } => {
                let at = Self::place(*shards, page);
                if write.is_empty() { &read[at] } else { &write[at] }
            }
            Held::Empty => panic!("page {page:#x}: its part is not held"),
        }
    }

    /// See [`Shard::note`]; held for writing.
    fn note(&mut self, page: usize, parts: u16, now: u64) -> u64 {
        match self {
            Held::OneWrite(s, g) => {
                assert_eq!(*s, shard_of(page), "page {page:#x}: its part is not held");
                g.note(page, parts, now)
            }
            Held::Many { shards, write, .. } => {
                let at = Self::place(*shards, page);
                write[at].note(page, parts, now)
            }
            _ => panic!("page {page:#x}: its part is not held for writing"),
        }
    }

    /// The notes of pages `[first, last)` in page order; their parts held.
    fn range(&self, first: usize, last: usize) -> Vec<(usize, u64)> {
        if first >= last {
            return Vec::new();
        }
        let (a, b) = (first >> SHARD_SHIFT, (last - 1) >> SHARD_SHIFT);
        let mut out = Vec::new();
        if a == b {
            self.shard(first).extend_range(first, last, &mut out);
            return out;
        }
        if b - a < 4 * SHARDS {
            for piece in a..=b {
                let from = first.max(piece << SHARD_SHIFT);
                let to = last.min((piece + 1) << SHARD_SHIFT);
                self.shard(from).extend_range(from, to, &mut out);
            }
            return out;
        }
        match self {
            Held::Many { read, write, .. } => {
                if write.is_empty() {
                    for s in read {
                        s.extend_range(first, last, &mut out);
                    }
                } else {
                    for s in write {
                        s.extend_range(first, last, &mut out);
                    }
                }
            }
            Held::OneRead(_, s) => s.extend_range(first, last, &mut out),
            Held::OneWrite(_, s) => s.extend_range(first, last, &mut out),
            Held::Empty => {}
        }
        out.sort_unstable();
        out
    }
}

/// Of the pages of a copy that were written after it took them (page number,
/// the asking it took the page at): the parts to take again, a bit for each
/// 4 KiB, in the same order.
pub(crate) fn parts_written(pages: &[(usize, u64)]) -> Vec<u16> {
    if pages.is_empty() {
        return Vec::new();
    }
    if !parts_on() {
        return vec![WHOLE; pages.len()];
    }
    let j = journal();
    let mut out = Vec::with_capacity(pages.len());
    let mut cached: Option<(usize, std::sync::RwLockReadGuard<'_, Shard>)> = None;
    for &(page, taken) in pages {
        let shard = shard_of(page);
        if cached.as_ref().is_none_or(|(s, _)| *s != shard) {
            drop(cached.take());
            cached = Some((shard, j.notes.read(shard)));
        }
        out.push(cached.as_ref().unwrap().1.parts_since(page, taken));
    }
    out
}

/// 在 `PUBLISHED` / `GUARDS` 已清零且于放锁前采得 `cutoff = current_asking()` 后，
/// 安全移除已释放页区间 `[first, last)` 内不晚于 `cutoff` 的历史写日志：
/// 严格保留任何并发新写入（`stamp > cutoff`），且绝不与 `GUARDS` 嵌套加锁。
fn forget_notes_pages(first: usize, last: usize, cutoff: u64) {
    if first >= last || cutoff == 0 {
        return;
    }
    let j = journal();
    j.notes.forget_runs(&[(first, last)], cutoff);
}

/// 批量清理客体字节区间 `runs` 内不晚于 `cutoff` 的页写日志（须在解除 `PUBLISHED`/`GUARDS` 之后、未持 `GUARDS` 时调用）。
fn forget_notes_runs(runs: &[(usize, usize)], cutoff: u64) {
    if runs.is_empty() || cutoff == 0 {
        return;
    }
    let mut page_runs: Vec<(usize, usize)> = Vec::with_capacity(runs.len());
    for &(at, len) in runs {
        if len == 0 {
            continue;
        }
        let first = at / PAGE;
        let last = at.saturating_add(len).div_ceil(PAGE);
        if first < last {
            page_runs.push((first, last));
        }
    }
    if page_runs.is_empty() {
        return;
    }
    let j = journal();
    j.notes.forget_runs(&page_runs, cutoff);
}

/// Numbers the askings; 0 is "never". Counted up with the journal held
/// (shared will do: what notes an answer holds it alone).
static ASKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[inline]
fn current_asking() -> u64 {
    ASKED.load(std::sync::atomic::Ordering::SeqCst)
}

fn next_asking() -> u64 {
    ASKED.fetch_add(1, std::sync::atomic::Ordering::AcqRel) + 1
}

/// A title-memory range whose changed pages another subsystem needs to read.
pub(crate) struct Tracked {
    start: usize,
    end: usize,
    seen: Mutex<BTreeMap<usize, u64>>,
}

/// Tracks a runtime GPU-memory range, including physical-page views when
/// `views` is true. Other process memory is not tracked.
pub(crate) fn track(start: usize, len: usize, views: bool) -> Option<Tracked> {
    let end = start.checked_add(len)?;
    if len == 0 || writes(start, end, views).is_none() {
        return None;
    }
    Some(Tracked {
        start,
        end,
        seen: Mutex::default(),
    })
}

struct Journal {
    /// Per page, the asking that last found it written, and its parts'
    /// ([`Shard`]).
    notes: Notes,
    /// Page ranges asked ahead for a submission's refreshes ([`ask_ahead`])
    /// and the asking that did: `writes` answers for a range inside one
    /// from the journal, without another kernel call.
    ahead: Ahead,
    ahead_asked: u64,
    /// The ahead asking stands for a whole submission ([`ask_once`]): no
    /// other ahead asking is made, and `ahead` stays, until
    /// [`ask_once_end`].
    kept: bool,
}

/// Read by many threads at once (a submission's refreshes run on several),
/// written only to note an answer: the kernel is asked, and view memory
/// guarded, with the range held in [`ASKING`] and not under this lock. Under
/// one lock for all of it those threads ran one at a time: 22 of 96 looks at
/// the submitting thread, and one in six of those at the six threads beside
/// it, found it waiting for that lock (run pooloff1).
static JOURNAL: RwLock<Journal> = RwLock::new(Journal {
    notes: Notes::new(),
    ahead: Ahead::new(),
    ahead_asked: 0,
    kept: false,
});

/// The page ranges of [`Journal::ahead`], by their starts, and for each the
/// furthest end of it and those before it: whether one holds a range is
/// found in a few steps. Each refresh asked it two or three times, through
/// all of the ranges (10,000 refreshes a frame, a few hundred ranges).
struct Ahead {
    ranges: Vec<(usize, usize)>,
    most: Vec<usize>,
}

impl Ahead {
    const fn new() -> Ahead {
        Ahead { ranges: Vec::new(), most: Vec::new() }
    }

    fn set(&mut self, mut ranges: Vec<(usize, usize)>) {
        ranges.sort_unstable();
        self.most.clear();
        let mut most = 0;
        self.most.extend(ranges.iter().map(|r| {
            most = most.max(r.1);
            most
        }));
        self.ranges = ranges;
    }

    fn clear(&mut self) {
        self.ranges.clear();
        self.most.clear();
    }

    #[cfg(test)]
    fn take(&mut self) -> Vec<(usize, usize)> {
        self.most.clear();
        std::mem::take(&mut self.ranges)
    }

    /// Whether one of the ranges holds pages `[first, last)`.
    fn holds(&self, first: usize, last: usize) -> bool {
        // Those that start at `first` or before; of them the furthest end.
        let n = self.ranges.partition_point(|r| r.0 <= first);
        n > 0 && self.most[n - 1] >= last
    }
}

fn journal() -> std::sync::RwLockReadGuard<'static, Journal> {
    if let Ok(j) = JOURNAL.try_read() {
        crate::phase2_prof::note_lock_contended(crate::phase2_prof::lock::L_WATCH_JR, 0);
        return j;
    }
    let began = std::time::Instant::now();
    let j = waited(1, || JOURNAL.read().unwrap_or_else(|e| e.into_inner()));
    let us = began.elapsed().as_micros() as u64;
    crate::phase2_prof::note_lock_contended(crate::phase2_prof::lock::L_WATCH_JR, us);
    port7_waited(P7_READ_WAITS, began);
    j
}

fn journal_mut() -> std::sync::RwLockWriteGuard<'static, Journal> {
    port7_count(P7_ALONE, 1);
    if let Ok(j) = JOURNAL.try_write() {
        crate::phase2_prof::note_lock_contended(crate::phase2_prof::lock::L_WATCH_JW, 0);
        return j;
    }
    let began = std::time::Instant::now();
    let j = waited(2, || JOURNAL.write().unwrap_or_else(|e| e.into_inner()));
    let us = began.elapsed().as_micros() as u64;
    crate::phase2_prof::note_lock_contended(crate::phase2_prof::lock::L_WATCH_JW, us);
    port7_waited(P7_ALONE_WAITS, began);
    j
}

/// Renderer port #7 (`VICTORY_PORT_JOURNAL=1`, off by default; read here,
/// and A/B-able in one run with `VICTORY_AB=<s>,VICTORY_PORT_JOURNAL`): the
/// journal's lock no longer makes the threads that read it wait for those
/// that note in it, nor those for each other, unless the standing asking
/// changes. (The switch also covers `crate::port_journal`'s heaps' records.)
///
/// What it was (runs guard-4, merge-4; ports 1, 2, 5, 6 on): every note in
/// the journal ([`JOURNAL`]) took it alone: the answers of askings found
/// written (`writes`, a submission's one asking, what shaders put in beside a
/// guard), and also what has nothing to change: each title buffer copy told
/// ([`wrote`]) with no asking standing, every flush's [`ask_ahead_done`] and
/// [`ask_once_end`]. 200 such takings a frame waited, 3-3.6 ms; the readers
/// (a refresh's every look, ~10,000 a frame on seven threads) waited 480
/// times, 5.4-5.9 ms; ~2.8 ms of it was the submitting thread's.
///
/// What it is with the switch: the pages' notes are in [`SHARDS`] parts of
/// their own ([`Notes`]), each with a lock of its own. What changes the
/// standing asking (its ranges, its number, whether it stands) still takes
/// the journal alone, and so does what our steps write while it stands
/// ([`wrote`], which moves its number). Noting an answer takes the journal
/// shared and the parts of its pages for writing ([`Notes::hold`]): an
/// asking about a range (`writes`), what shaders put in beside a guard
/// ([`landed_beside`]), and the pages a submission's asking found (noted
/// before its ranges and number are set, alone and briefly). What has
/// nothing to change looks first under the shared lock.
///
/// Why nothing is lost: an answer `(number, pages)` must hold every note of
/// a lower number of those pages. A number is taken only holding the parts
/// of the pages it notes or answers for (who takes a fresh number to answer
/// with holds the parts of its range for reading, switch or not), so a note
/// of a lower number is in, or its number is higher. The standing asking's
/// number is set with the journal held alone, after every shared holder that
/// took a lower one let go. A page's note only goes up ([`Shard::note`]).
/// Parts are taken in order, the journal's lock before them and never while
/// holding them, and no holder of a part waits for anything else: no two
/// wait for each other. Tests: `port7_tests`.
///
/// Measured (Series S, ports 1, 2, 5, 6 on; reports/PORT-PATCH-7.md): the
/// journal's waits 8-9 ms a frame of all threads -> ~0.8 ms (for parts), the
/// lane's 1.0 -> 0.0 ms; with the heaps' records (`crate::port_journal`)
/// the lane works 42.9 -> 40.4 ms and the frame is 1.3-2.9 ms faster in the
/// same run (A/B p7-1, p7-2), 46.1 -> 45.1-45.2 ms across runs.
pub(crate) fn port_journal() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_PORT_JOURNAL") {
        return on;
    }
    #[cfg(test)]
    if PORT_JOURNAL_IN_TEST.get() {
        return true;
    }
    // Read here: the switch of renderer port #7.
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_PORT_JOURNAL").is_ok_and(|v| v.trim() == "1"))
}

#[cfg(test)]
thread_local! {
    /// [`port_journal`], for what this thread does.
    pub(crate) static PORT_JOURNAL_IN_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

thread_local! {
    /// Whether this thread is the submitting lane ("victory-submit").
    static ON_LANE: bool = std::thread::current().name() == Some("victory-submit");
}

/// Renderer port #7's counts since the last line: takings of the journal
/// alone; of them, those that waited and nanoseconds; waits for it shared
/// and nanoseconds; the lane's waits for it (both kinds) and nanoseconds;
/// takings alone found needless and left out; notings done shared; waits for
/// a part and nanoseconds.
static PORT7: [std::sync::atomic::AtomicU64; 12] = [const { std::sync::atomic::AtomicU64::new(0) }; 12];
const P7_ALONE: usize = 0;
/// (A count and its nanoseconds next to it, as the others below.)
const P7_ALONE_WAITS: usize = 1;
const P7_READ_WAITS: usize = 3;
const P7_LANE_WAITS: usize = 5;
const P7_SKIPPED: usize = 7;
const P7_SHARED_NOTES: usize = 8;
const P7_PART_WAITS: usize = 9;

fn port7_count(what: usize, n: u64) {
    PORT7[what].fetch_add(n, std::sync::atomic::Ordering::Relaxed);
}

/// A wait of kind `what` (a count, its nanoseconds next) that began then.
fn port7_waited(what: usize, began: std::time::Instant) {
    let ns = began.elapsed().as_nanos() as u64;
    port7_count(what, 1);
    port7_count(what + 1, ns);
    if what != P7_PART_WAITS && ON_LANE.with(|l| *l) {
        port7_count(P7_LANE_WAITS, 1);
        port7_count(P7_LANE_WAITS + 1, ns);
    }
}

/// Renderer port #7's journal counts, taken ([`crate::port_journal::line`]).
pub(crate) struct Port7Counts([u64; 12]);

pub(crate) fn port_journal_counts() -> Port7Counts {
    Port7Counts(std::array::from_fn(|i| PORT7[i].swap(0, std::sync::atomic::Ordering::Relaxed)))
}

impl Port7Counts {
    /// For the line, per frame.
    pub(crate) fn per_frame(&self, frames: f64) -> String {
        let n = |i: usize| self.0[i] as f64 / frames;
        let ms = |i: usize| self.0[i] as f64 / 1e6 / frames;
        format!(
            "the lane waited for its lock {:.1} times, {:.2} ms; all threads waited to take it alone {:.1} times ({:.2} ms) of {:.1} \
             takings alone, shared {:.1} times ({:.2} ms); {:.1} takings alone found needless, {:.1} notings done shared, {:.1} waits \
             for a part ({:.2} ms)",
            n(P7_LANE_WAITS),
            ms(P7_LANE_WAITS + 1),
            n(P7_ALONE_WAITS),
            ms(P7_ALONE_WAITS + 1),
            n(P7_ALONE),
            n(P7_READ_WAITS),
            ms(P7_READ_WAITS + 1),
            n(P7_SKIPPED),
            n(P7_SHARED_NOTES),
            n(P7_PART_WAITS),
            ms(P7_PART_WAITS + 1),
        )
    }
}

/// Since the last line: waits and nanoseconds of waiting, of all threads, for
/// the ranges held ([`ASKING`]), the journal to read it, the journal to note
/// in it, and the guards (faults of the title's among them).
#[cfg(feature = "diagnostics")]
static WAITS: [[std::sync::atomic::AtomicU64; 2]; 4] = [const { [const { std::sync::atomic::AtomicU64::new(0) }; 2] }; 4];

#[cfg(feature = "diagnostics")]
fn waited<T>(what: usize, f: impl FnOnce() -> T) -> T {
    use std::sync::atomic::Ordering::Relaxed;
    let began = std::time::Instant::now();
    let got = f();
    WAITS[what][0].fetch_add(1, Relaxed);
    WAITS[what][1].fetch_add(began.elapsed().as_nanos() as u64, Relaxed);
    got
}

#[cfg(not(feature = "diagnostics"))]
fn waited<T>(_: usize, f: impl FnOnce() -> T) -> T {
    f()
}

/// [`WAITS`], taken, for the log: per frame.
#[cfg(feature = "diagnostics")]
pub(crate) fn lock_waits(frames: f64) -> String {
    let of = |what: usize| {
        let [n, ns] = [0, 1].map(|i| WAITS[what][i].swap(0, std::sync::atomic::Ordering::Relaxed));
        format!("{:.0} {:.2} ms", n as f64 / frames, ns as f64 / 1e6 / frames)
    };
    format!("ranges held {}, journal read {}, journal noted in {}, guards {}", of(0), of(1), of(2), of(3))
}

/// The page ranges some thread is asking about: asking forgets what it
/// answers, so until the answer is in the journal no other thread may ask
/// about any of the same pages (it would be told they were not written).
/// Taken before the journal's lock, never under it.
static ASKING: (Mutex<Vec<(usize, usize)>>, Condvar) = (Mutex::new(Vec::new()), Condvar::new());

/// Pages `[first, last)` held in [`ASKING`] until dropped.
struct Asking(usize, usize);

impl Asking {
    fn hold(first: usize, last: usize) -> Asking {
        let mut held = ASKING.0.lock().unwrap_or_else(|e| e.into_inner());
        if held.iter().any(|&(a, b)| a < last && first < b) {
            held = waited(0, || {
                let mut held = held;
                while held.iter().any(|&(a, b)| a < last && first < b) {
                    held = ASKING.1.wait(held).unwrap_or_else(|e| e.into_inner());
                }
                held
            });
        }
        held.push((first, last));
        Asking(first, last)
    }

    /// Everything: an asking for a whole submission.
    fn hold_all() -> Asking {
        Asking::hold(0, usize::MAX)
    }
}

impl Drop for Asking {
    fn drop(&mut self) {
        let mut held = ASKING.0.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(i) = held.iter().position(|&r| r == (self.0, self.1)) {
            held.swap_remove(i);
        }
        drop(held);
        ASKING.1.notify_all();
    }
}

thread_local! {
    /// Room for the kernel's answer.
    static FOUND: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Whether an asking walks the pages without the kernel's reset, and resets
/// only the pages it found written after (`VICTORY_ASK_NORESET=1`; off by
/// default). What is answered is the same: a page found written is reset
/// before the caller copies it, so a write after the walk is in the copy or
/// seen by the next asking; a page not found is not reset.
fn no_reset() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_ASK_NORESET") {
        return on;
    }
    // Read here: askings that reset only what they found.
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_ASK_NORESET").is_some_and(|v| v == "1"))
}

/// Resets the write watch of the 4 KiB pages at `found` (in order), a run of
/// neighbours at a time.
fn reset_found(found: &[usize]) {
    use windows_sys::Win32::System::Memory::ResetWriteWatch;
    let mut i = 0;
    while i < found.len() {
        let mut k = i + 1;
        while k < found.len() && found[k] == found[k - 1] + KERNEL_PAGE {
            k += 1;
        }
        // SAFETY: pages the kernel just reported write-watched.
        unsafe { ResetWriteWatch(found[i] as *const _, (k - i) * KERNEL_PAGE) };
        i = k;
    }
}

/// 提交期写监视询问是否并行分发（`VICTORY_ASK_SPREAD=0` 显式关闭、`=1` 强制开启；
/// 未显式指定时对齐 `wide_refresh`，在 `>= 4` 逻辑核且未设 `VICTORY_WIDE_REFRESH=0` 时默认开启）。
fn spread() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_ASK_SPREAD") {
        return on;
    }
    // Read here: askings on several threads.
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        spread_enabled(
            std::env::var("VICTORY_ASK_SPREAD").ok().as_deref(),
            std::env::var("VICTORY_WIDE_REFRESH").ok().as_deref(),
            std::thread::available_parallelism().ok().map(|n| n.get()),
        )
    })
}

/// 判定 `ask_once`/`ask_ahead` 是否允许并发执行 `GetWriteWatch`：
/// `VICTORY_ASK_SPREAD=0` 显式关闭、`=1` 强制开启；未设时对齐 `wide_refresh`。
fn spread_enabled(
    ask_setting: Option<&str>,
    wide_setting: Option<&str>,
    logical_cpus: Option<usize>,
) -> bool {
    match ask_setting.map(str::trim) {
        Some("1") => true,
        Some("0") => false,
        _ => match wide_setting.map(str::trim) {
            Some("1") => true,
            Some("0") => false,
            _ => logical_cpus.is_some_and(|n| n >= 4),
        },
    }
}

/// 供 [`spread_each_with`] 使用的并发写入槽位：`land::each_under` 保证每个下标
/// `0..n` 至多被一个线程写入一次，且在全部工作线程汇合后才由调用线程读取，免除每项 `Mutex` 堆分配。
#[repr(transparent)]
struct SyncSlot<T>(std::cell::UnsafeCell<Option<T>>);

// SAFETY: 并行阶段每个下标仅由唯一线程写入一次，批次同步结束后才按值取回。
unsafe impl<T: Send> Sync for SyncSlot<T> {}

/// 并行 `GetWriteWatch` 的大跨度门槛（16 MiB，按 64 KiB 页计）。
const SPREAD_MIN_PAGES: usize = (16 << 20) / PAGE;

/// 是否通过 `land::each_under` 并行分发 `n` 批写监视询问：
/// 保留原 `n >= 4` 并行路径，并将大跨度并行门槛下调至 `n >= 2 && total_pages >= 16 MiB`。
fn should_spread(enabled: bool, n: usize, total_pages: usize) -> bool {
    enabled && (n >= 4 || (n >= 2 && total_pages >= SPREAD_MIN_PAGES))
}

/// `each(i)` for every `i` below `n`, on the threads kept for landing if
/// [`should_spread`] holds; what each returns, in order.
fn spread_each_with<T: Send>(
    enabled: bool,
    n: usize,
    total_pages: usize,
    each: impl Fn(usize) -> T + Sync,
) -> Vec<T> {
    if !should_spread(enabled, n, total_pages) {
        return (0..n).map(each).collect();
    }
    let out: Vec<SyncSlot<T>> = (0..n)
        .map(|_| SyncSlot(std::cell::UnsafeCell::new(None)))
        .collect();
    crate::land::each_under(n, &|i| {
        let v = each(i);
        // SAFETY: `land::each_under` 通过原子计数保证每个 `i in 0..n` 仅分发给单一线程一次。
        unsafe { *out[i].0.get() = Some(v) };
    });
    out.into_iter().filter_map(|slot| slot.0.into_inner()).collect()
}

/// `each(i)` for every `i` below `n`, on the threads kept for landing if
/// [`spread`] and [`should_spread`]; what each returns, in order.
fn spread_each<T: Send>(n: usize, total_pages: usize, each: impl Fn(usize) -> T + Sync) -> Vec<T> {
    spread_each_with(spread(), n, total_pages, each)
}

/// The pages of `[first, last)` the kernel says were written since it was
/// last asked, in order, each once, with their written parts; `None` if the range is not write-watched
/// memory of one reservation. The caller holds the range ([`Asking`]).
fn kernel_written(first: usize, last: usize) -> Option<Vec<(usize, u16)>> {
    use windows_sys::Win32::System::Memory::GetWriteWatch;
    const WRITE_WATCH_FLAG_RESET: u32 = 1;
    FOUND.with(|found| {
        let mut found = found.borrow_mut();
        let mut count = (last - first) * PAGE / KERNEL_PAGE;
        if found.len() < count {
            found.resize(count, 0);
        }
        let mut granularity = 0;
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        let keep = no_reset();
        // SAFETY: the answer buffer holds `count` entries.
        let failed = unsafe {
            GetWriteWatch(
                if keep { 0 } else { WRITE_WATCH_FLAG_RESET },
                (first * PAGE) as *const _,
                (last - first) * PAGE,
                found.as_mut_ptr().cast(),
                &mut count,
                &mut granularity,
            )
        } != 0;
        #[cfg(feature = "diagnostics")]
        {
            tally(10, u64::from(failed));
            tally(11, started.elapsed().as_nanos() as u64);
        }
        if failed {
            // (On the timeline: how many askings the kernel refuses.)
            crate::timeline::span("asking refused").end();
            return None;
        }
        if keep {
            reset_found(&found[..count]);
        }
        #[cfg(feature = "diagnostics")]
        {
            tally(12, count as u64);
            use crate::copystat::{C, add};
            add(C::Watches, 1);
            add(C::WatchUs, started.elapsed().as_micros() as u64);
            slow(started.elapsed().as_micros() as u64);
            tally(0, 1);
            tally(1, ((last - first) * (PAGE >> 10)) as u64);
        }
        let mut pages: Vec<(usize, u16)> = Vec::new();
        for &at in &found[..count] {
            let (page, part) = (at / PAGE, 1u16 << (at % PAGE / KERNEL_PAGE));
            match pages.last_mut() {
                Some((last, parts)) if *last == page => *parts |= part,
                _ => pages.push((page, part)),
            }
        }
        Some(pages)
    })
}

/// Ranges of one submission closer than this are asked about together:
/// walking the pages between them costs less than another kernel call (a
/// call that resets written pages costs 30-70 microseconds whatever the
/// range).
const AHEAD_GAP: usize = (8 << 20) / PAGE;
/// The most one asking covers (its answer needs 8 bytes per 4 KiB page).
const AHEAD_MAX: usize = (1 << 30) / PAGE;

/// 单个 `VirtualAlloc` 私有写监视保留区的 64 KiB 页边界 `[first, last)`。
/// 仅用于 `ask_once` / `ask_ahead` 判定两个区间是否同属一个保留区，严禁跨保留区合并。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct WatchedRes {
    first: usize,
    last: usize,
}

/// 虚拟内存保留区缓存项：
/// - `watched == true`：已证实支持 `MEM_WRITE_WATCH` 的 `MEM_PRIVATE` 保留区（同区内 `gap <= AHEAD_GAP` 可安全合并）；
/// - `watched == false`：已证实不支持写监视的保留区负缓存（`MEM_MAPPED` 物理页视图、`MEM_IMAGE` 或未开 `MEM_WRITE_WATCH` 的私有内存），
///   `ask_once` / `ask_ahead` 直接跳过，避免每帧重复 `VirtualQuery` 与必败 `GetWriteWatch` 死循环。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ResEntry {
    first: usize,
    last: usize,
    watched: bool,
}

/// 单段页区间经 `WATCHED_RES` 解析后的保留区归属。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ResolvedRes {
    Watched(WatchedRes),
    Unwatched,
    Unknown,
}

/// 已发现保留区缓存（含写监视与非写监视负缓存，按 `first` 升序且互不重叠）。
/// 在 `title_memory_freed` / `title_memory_allocated` / `title_memory_unmapping` / `title_memory_remapped` 及
/// `GetWriteWatch` 意外失败时精准失效。
static WATCHED_RES: RwLock<Vec<ResEntry>> = RwLock::new(Vec::new());

/// `WATCHED_RES` 失效代数：每次失效入口（早退前）递增，防护 `resolve_watched_reservations` 锁外探测回填 TOCTOU。
static WATCHED_RES_GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// 失效与页区间 `[first, last)` 重叠的 `WATCHED_RES` 缓存项（读锁快径避免视图重映射争写锁）。
fn invalidate_watched_res_pages(first: usize, last: usize) {
    if first >= last {
        return;
    }
    // 无论当前缓存是否已有重叠项均先递增代数，阻断并发锁外探测将刚被释放/重分配前的旧结果回填进缓存。
    WATCHED_RES_GEN.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    let has_overlap = {
        let cache = WATCHED_RES.read().unwrap_or_else(|e| e.into_inner());
        if cache.is_empty() {
            return;
        }
        let idx = cache.partition_point(|r| r.last <= first);
        cache.get(idx).is_some_and(|r| r.first < last)
    };
    if !has_overlap {
        return;
    }
    let mut cache = WATCHED_RES.write().unwrap_or_else(|e| e.into_inner());
    cache.retain(|r| r.last <= first || r.first >= last);
}

/// 按客体字节区间 `[at, at + len)` 失效重叠的 `WATCHED_RES` 项；`len == 0` 视作释放 `at` 所在整块保留区。
fn invalidate_watched_res(at: usize, len: usize) {
    invalidate_watched_res_batch(&[(at, len)]);
}

/// 批量失效与多段客体区间重叠的 `WATCHED_RES` 缓存项，整批仅递增一次代数、最多获取一次读/写锁。
fn invalidate_watched_res_batch(runs: &[(usize, usize)]) {
    if runs.is_empty() {
        return;
    }
    WATCHED_RES_GEN.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    let mut page_runs: Vec<(usize, usize)> = Vec::with_capacity(runs.len());
    for &(at, len) in runs {
        let first = at / PAGE;
        let last = if len == 0 {
            first.saturating_add(1)
        } else {
            at.saturating_add(len).div_ceil(PAGE).max(first.saturating_add(1))
        };
        if first < last {
            page_runs.push((first, last));
        }
    }
    if page_runs.is_empty() {
        return;
    }
    let has_overlap = {
        let cache = WATCHED_RES.read().unwrap_or_else(|e| e.into_inner());
        if cache.is_empty() {
            return;
        }
        page_runs.iter().any(|&(first, last)| {
            let idx = cache.partition_point(|r| r.last <= first);
            cache.get(idx).is_some_and(|r| r.first < last)
        })
    };
    if !has_overlap {
        return;
    }
    let mut cache = WATCHED_RES.write().unwrap_or_else(|e| e.into_inner());
    cache.retain(|r| !page_runs.iter().any(|&(first, last)| r.first < last && r.last > first));
}

/// 零副作用只读探测 `page` 所在保留区是否启用了 `MEM_WRITE_WATCH`：
/// 传 `dwFlags = 0`（绝不传 `WRITE_WATCH_FLAG_RESET`），绝不清零内核脏位，栈上零堆分配。
fn probe_write_watch(page: usize) -> bool {
    use windows_sys::Win32::System::Memory::GetWriteWatch;
    let mut buf = [0usize; PARTS];
    let mut count = PARTS;
    let mut granularity = 0u32;
    // SAFETY: `buf` 容纳 `PARTS`（16）个 4 KiB 页地址，足以放下单个 64 KiB `PAGE` 的全部结果；`dwFlags = 0` 只读不清除脏位。
    unsafe {
        GetWriteWatch(
            0,
            (page * PAGE) as *const _,
            PAGE,
            buf.as_mut_ptr().cast(),
            &mut count,
            &mut granularity,
        ) == 0
    }
}

/// 向有序不重叠的 `WATCHED_RES` 插入新项；仅对紧邻的非写监视负缓存项做合并（绝不合并写监视保留区，严守 `GetWriteWatch` 边界）。
fn insert_res_entry(cache: &mut Vec<ResEntry>, mut entry: ResEntry) {
    if entry.first >= entry.last {
        return;
    }
    cache.retain(|old| old.last <= entry.first || old.first >= entry.last);
    let mut pos = cache.partition_point(|old| old.first < entry.first);
    if !entry.watched {
        if pos > 0 && !cache[pos - 1].watched && cache[pos - 1].last == entry.first {
            entry.first = cache[pos - 1].first;
            cache.remove(pos - 1);
            pos -= 1;
        }
        if pos < cache.len() && !cache[pos].watched && entry.last == cache[pos].first {
            entry.last = cache[pos].last;
            cache.remove(pos);
        }
    }
    cache.insert(pos, entry);
}

/// 查询 `first` 所在的完整保留区边界并一次性判定是否支持 `MEM_WRITE_WATCH`；
/// `MEM_FREE` 永不入缓存（返回 `None`），非私有内存直接归入负缓存，`MEM_PRIVATE` 通过零副作用只读 `GetWriteWatch(0, ...)` 区分。
fn query_reservation(first: usize, last: usize) -> Option<ResEntry> {
    use windows_sys::Win32::System::Memory::{MEM_FREE, MEM_PRIVATE, MEMORY_BASIC_INFORMATION, VirtualQuery};
    if first >= last {
        return None;
    }
    let addr = first.checked_mul(PAGE)?;
    // SAFETY: `VirtualQuery` 仅写入栈上结构体。
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    let n = unsafe { VirtualQuery(addr as *const _, &mut info, size_of_val(&info)) };
    if n == 0 || info.State == MEM_FREE {
        return None;
    }
    let alloc_base = info.AllocationBase as usize;
    if alloc_base == 0 || !alloc_base.is_multiple_of(PAGE) {
        return None;
    }
    let mut end = (info.BaseAddress as usize).saturating_add(info.RegionSize);
    loop {
        // SAFETY: 沿同一 `AllocationBase` 向前扫描完整保留区末尾。
        let mut next_info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let m = unsafe { VirtualQuery(end as *const _, &mut next_info, size_of_val(&next_info)) };
        if m == 0 || next_info.AllocationBase as usize != alloc_base {
            break;
        }
        let next_end = (next_info.BaseAddress as usize).saturating_add(next_info.RegionSize);
        if next_end <= end {
            break;
        }
        end = next_end;
    }
    let res_first = alloc_base / PAGE;
    if info.Type != MEM_PRIVATE {
        // `MEM_MAPPED` / `MEM_IMAGE` 绝不支持 `MEM_WRITE_WATCH`，直接归入负缓存（按 64 KiB 分配槽上取整）。
        let res_last = end.div_ceil(PAGE);
        return (res_first < res_last).then_some(ResEntry {
            first: res_first,
            last: res_last,
            watched: false,
        });
    }
    let res_last = end / PAGE;
    if res_first >= res_last {
        return None;
    }
    // 始终探测保留区首整页 `res_first`（`res_first < res_last` 保证 `[res_first*PAGE, (res_first+1)*PAGE) ⊆ [alloc_base, end)`），
    // 避免非 64 KiB 整倍保留区尾部越界踩到 `MEM_FREE` 将合法写监视区误标为 `Unwatched`。
    let watched = probe_write_watch(res_first);
    Some(ResEntry {
        first: res_first,
        last: res_last,
        watched,
    })
}

/// 若探测期间未发生保留区失效（`WATCHED_RES_GEN == gen_before`），将锁外探测结果写入 `WATCHED_RES` 并返回 `true`；
/// 否则放弃回填（防旧负缓存/正缓存覆盖并发释放或原地重分配），本次调用仍安全使用局部 `out`。
fn commit_discovered_reservations(gen_before: u64, discovered: Vec<ResEntry>) -> bool {
    if discovered.is_empty() {
        return false;
    }
    let mut cache = WATCHED_RES.write().unwrap_or_else(|e| e.into_inner());
    if WATCHED_RES_GEN.load(std::sync::atomic::Ordering::SeqCst) != gen_before {
        return false;
    }
    for r in discovered {
        insert_res_entry(&mut cache, r);
    }
    true
}

/// 根据已知保留区 `r` 对页区间 `[first, last)` 分类：
/// 完整落入返回 `Watched`/`Unwatched`；跨越保留区边界或与负缓存重叠则单次 `GetWriteWatch` 必败，直接归 `Unwatched`。
fn classify_in_entry(first: usize, last: usize, r: ResEntry) -> Option<ResolvedRes> {
    if r.first <= first && last <= r.last {
        Some(if r.watched {
            ResolvedRes::Watched(WatchedRes { first: r.first, last: r.last })
        } else {
            ResolvedRes::Unwatched
        })
    } else if r.first < last && first < r.last {
        Some(ResolvedRes::Unwatched)
    } else {
        None
    }
}

/// 批量解析已排序去重页区间所属保留区：稳态仅持一次 `WATCHED_RES` 读锁，零 `VirtualQuery`。
fn resolve_watched_reservations(pieces: &[(usize, usize)]) -> Vec<(usize, usize, ResolvedRes)> {
    let mut out = Vec::with_capacity(pieces.len());
    let mut misses: Vec<usize> = Vec::new();
    {
        let cache = WATCHED_RES.read().unwrap_or_else(|e| e.into_inner());
        for (idx, &(first, last)) in pieces.iter().enumerate() {
            let pos = cache.partition_point(|r| r.last <= first);
            if let Some(&r) = cache.get(pos)
                && let Some(resolved) = classify_in_entry(first, last, r)
            {
                out.push((first, last, resolved));
            } else {
                out.push((first, last, ResolvedRes::Unknown));
                misses.push(idx);
            }
        }
    }
    if misses.is_empty() {
        return out;
    }
    // 探测前采样失效代数；若探测期间并发发生内存释放/重分配，回填写锁阶段自动跳过过时结果。
    let gen_before = WATCHED_RES_GEN.load(std::sync::atomic::Ordering::SeqCst);
    let mut discovered: Vec<ResEntry> = Vec::new();
    for idx in misses {
        let (first, last, _) = out[idx];
        if let Some(resolved) = discovered.iter().find_map(|&r| classify_in_entry(first, last, r)) {
            out[idx].2 = resolved;
            continue;
        }
        if let Some(r) = query_reservation(first, last) {
            if let Some(resolved) = classify_in_entry(first, last, r) {
                out[idx].2 = resolved;
            }
            discovered.push(r);
        }
    }
    commit_discovered_reservations(gen_before, discovered);
    out
}

/// 按保留区边界规划 `GetWriteWatch` 批次：
/// - `ResolvedRes::Unwatched` 直接跳过（零必败系统调用）；
/// - 绝不跨不同 `WatchedRes` 边界合并；
/// - 同写监视保留区内严格仅合并 `gap <= AHEAD_GAP`（8 MiB）且总跨度 `<= AHEAD_MAX` 的相邻区间，避免宽跨度拉高内核扫描开销；
/// - `respect_cold_gaps` 为真时，若两相邻活跃子段之间存在连续 `>= COLD_SPLIT_MIN_GAP` 页 `COLD_CLEAN` 冷洞则不重合并。
fn plan_watched_runs(pieces: &[(usize, usize, ResolvedRes)]) -> Vec<std::ops::Range<usize>> {
    plan_watched_runs_with_cold(pieces, false)
}

fn plan_watched_runs_with_cold(
    pieces: &[(usize, usize, ResolvedRes)],
    respect_cold_gaps: bool,
) -> Vec<std::ops::Range<usize>> {
    let mut runs = Vec::new();
    let mut i = 0;
    while i < pieces.len() {
        let (first, mut last, res) = pieces[i];
        if matches!(res, ResolvedRes::Unwatched) {
            i += 1;
            continue;
        }
        let mut k = i + 1;
        if let ResolvedRes::Watched(r) = res {
            while k < pieces.len() {
                let (pf, pl, pr) = pieces[k];
                if pr != ResolvedRes::Watched(r) {
                    break;
                }
                let new_last = last.max(pl);
                if new_last - first > AHEAD_MAX || pf > last.saturating_add(AHEAD_GAP) {
                    break;
                }
                if respect_cold_gaps
                    && pf >= last.saturating_add(COLD_SPLIT_MIN_GAP)
                    && cold_clean_range(last, pf)
                {
                    break;
                }
                last = new_last;
                k += 1;
            }
        }
        runs.push(i..k);
        i = k;
    }
    runs
}

/// 过滤、排序并去除被更宽区间完全包含的子区间（返回按起点升序、终点严格递增的 64 KiB 页区间）。
fn collect_dedup_pages(ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut raw: Vec<(usize, usize)> = ranges
        .iter()
        // Not view memory known by its bits: the kernel would refuse the
        // asking (and, asked together with others, theirs).
        .filter(|r| r.0 < r.1 && !published(r.0, r.1) && !refused_as_view(r.0, r.1))
        .map(|&(start, end)| (start / PAGE, end.div_ceil(PAGE)))
        .collect();
    if raw.len() < 2 {
        return raw;
    }
    raw.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)));
    let mut dedup: Vec<(usize, usize)> = Vec::with_capacity(raw.len());
    let mut max_end = 0usize;
    for (first, last) in raw {
        if last > max_end {
            dedup.push((first, last));
            max_end = last;
        }
    }
    dedup
}

/// 连续空问 `watch_alone`（或合并批中 `>= 256 KiB` 静止切片）达到该阈值后，尝试晋升为硬件只读冷护栏
/// （`PAGE_READONLY` + VEH 写故障单块瞬醒），在不放宽 `AHEAD_GAP`（8 MiB）的前提下消除静态缓冲的重复空问。
/// 设为 `8` 加速冷静止页晋升，复醒块按 `8 << wakes.min(3)` 指数退避。
const COLD_STREAK_THRESHOLD: u16 = 8;
/// 单次冷护栏晋升最大跨度（128 MiB，覆盖 45–64 MiB 静态大缓冲）。
const COLD_MAX_PAGES: usize = (128 << 20) / PAGE;
/// 合并批（`pieces.len() >= 2`）及局部脏区间干净切片的冷追踪最小页数（256 KiB），避免动态热邻区碎片抖动。
const COLD_MULTI_MIN_PAGES: usize = 4;
/// 中段冷洞切分最小连续 `COLD_CLEAN` 页数（8 MiB = 128 个 64 KiB 页，与 `AHEAD_GAP` 对齐）：
/// 两端仍按 1 页起裁剪，内部仅对连续 `>= 128` 页的大冷洞切开跳过，避免小冷洞切碎同保留区 `GetWriteWatch`。
const COLD_SPLIT_MIN_GAP: usize = 128;
/// 单块允许由写故障或写通知唤醒的最大次数；达到上限后暂退冷护栏，须经静默期衰减后才恢复资格（杜绝热块故障风暴）。
const COLD_MAX_WAKES: u8 = 4;
/// 单次 `ask_once` 最多晋升的冷区间数，加快关卡加载后静态大缓冲的冷护栏覆盖速度。
const COLD_PROMOTE_PER_ASK: usize = 16;
/// 冷追踪表条目上限，防止短命动态地址持续增长。
const COLD_TRACK_MAX: usize = 4096;
/// 连续未再发生写唤醒或写脏达到该批记账周期数后，允许 `wakes` 衰减 1 级（约 100 帧静默窗口），
/// 防止阶段性写入的热块被长期放逐，同时避免短窗口重复抖动。
const COLD_WAKE_DECAY_TICKS: u64 = 2048;
/// `ensure_capacity()` 第二阶段按 LRU 淘汰最老非武装墓碑后的目标表长（75% 水位，防上限边缘每帧抖动）。
const COLD_EVICT_TARGET: usize = COLD_TRACK_MAX * 3 / 4;

/// 已处于只读冷护栏保护（或正在武装）的 64 KiB 页位图；与视图 `PROTECTED` 完全隔离，供 VEH `on_write` 零锁判定。
static COLD_ARMED: Bits = Bits::new();
/// 已完成 `VirtualProtect(PAGE_READONLY)` 且随后 `GetWriteWatch(RESET)` 验证为零写入的冷只读 64 KiB 页位图；
/// 供 `ask_once` / `writes` / `nothing_new` 零锁跳过内核系统调用。
static COLD_CLEAN: Bits = Bits::new();
/// 当前在 `COLD_WATCH.entries` 中建项追踪的 64 KiB 页位图（仅在 `COLD_WATCH` 锁内维护，与 `entries` 保持精确同步）；
/// 供 `disarm_cold_pages` / `disarm_cold_runs_batch` 零锁过滤无交集区间（彻底消除 `xmem` 视图重映射无效抢锁）。
static COLD_TRACKED: Bits = Bits::new();
/// 当前已武装冷区间数：为 `0` 时全路径仅 1 次原子读即跳过冷护栏过滤。
static COLD_ARMED_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// 当前冷追踪表条目数：用于内存释放/重分配时按需清理，空表零锁跳过。
static COLD_TRACK_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[cfg(test)]
static TEST_ASK_ONCE_LOCK: Mutex<()> = Mutex::new(());

#[cfg(test)]
thread_local! {
    /// 供单测统计本线程 `ask_once` 通过 `COLD_CLEAN` 整段免除 `GetWriteWatch` 的区间命中次数。
    static TEST_COLD_HITS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// 供单测统计本线程 `ask_once` 通过 `split_cold_clean_gaps` 从局部冷区间两端与中段冷洞跳过的 64 KiB 页数。
    static TEST_COLD_TRIMMED_PAGES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// 供单测统计本线程 `disarm_cold_runs_batch` 实际获取 `COLD_WATCH.lock()` 的次数。
    static TEST_COLD_DISARM_LOCKS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ColdEntry {
    empty_streak: u16,
    wakes: u8,
    ineligible: bool,
}

impl ColdEntry {
    #[inline]
    fn is_zero(self) -> bool {
        self.empty_streak == 0 && self.wakes == 0 && !self.ineligible
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ColdSpan {
    last: usize,
    entry: ColdEntry,
    /// 最近一次在 `COLD_WATCH` 中被触达/更新时的逻辑时钟，供表满时按 LRU 淘汰最老非武装墓碑。
    last_seen: u64,
    /// 最近一次写唤醒或热写入重置时的逻辑时钟，供静默期衰减 `wakes`。
    last_wake: u64,
}

#[derive(Clone, Copy, Debug)]
struct ColdOutcome {
    first: usize,
    last: usize,
    empty: bool,
    /// `true` 表示来自纯空 `watch_alone` 单区间（允许整段 `>= 1` 页晋升）；
    /// `false` 表示来自合并批或局部脏区间的干净子段（须达到 `COLD_MULTI_MIN_PAGES` = 256 KiB）。
    allow_small: bool,
}

#[derive(Clone, Copy, Debug)]
struct ColdCandidate {
    first: usize,
    last: usize,
}

/// 冷只读护栏状态（叶锁：绝不在持此锁期间获取 `Asking` / `GUARDS` / `JOURNAL` / `WATCHED_RES`）。
struct ColdWatch {
    /// 互不重叠、按起点升序且相邻同值自动合并的页级冷追踪区间表 `[first, span.last)`；
    /// 端点轻微抖动时交叠页共享连续空问计数且不归零，唤醒次数与不可晋升标记精确附着于页段。
    entries: BTreeMap<usize, ColdSpan>,
    /// 已武装的互不重叠区间（按 `first` 升序），供 VEH 写故障按单块就地裂变唤醒。
    armed_runs: Vec<(usize, usize)>,
    /// 逻辑时钟（每次 `record_cold_outcomes` 批记账递增 1），零系统调用开销。
    tick: u64,
}

impl ColdWatch {
    const fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
            armed_runs: Vec::new(),
            tick: 0,
        }
    }

    fn insert_armed_run(&mut self, first: usize, last: usize) {
        let pos = self.armed_runs.partition_point(|r| r.0 < first);
        self.armed_runs.insert(pos, (first, last));
    }

    fn remove_armed_run(&mut self, first: usize, last: usize) -> bool {
        let pos = self.armed_runs.partition_point(|r| r.0 < first);
        if self.armed_runs.get(pos) == Some(&(first, last)) {
            self.armed_runs.remove(pos);
            true
        } else {
            false
        }
    }

    fn ensure_capacity(&mut self) -> bool {
        if self.entries.len() < COLD_TRACK_MAX {
            return true;
        }
        // 第一阶段：优先丢弃尚未成熟（`empty_streak < 4`）且无唤醒/不可晋升记录的短命条目。
        let mut drop_transient: Vec<(usize, usize)> = Vec::new();
        self.entries.retain(|&sf, s| {
            let keep = s.entry.wakes > 0 || s.entry.ineligible || s.entry.empty_streak >= 4;
            if !keep {
                drop_transient.push((sf, s.last));
            }
            keep
        });
        for (sf, sl) in drop_transient {
            COLD_TRACKED.clear_range(sf, sl);
        }
        if self.entries.len() < COLD_TRACK_MAX.saturating_sub(256) {
            return true;
        }
        // 第二阶段：表仍接近上限时，按 `last_seen` LRU 淘汰最老的非武装条目（含旧 `wakes`/`ineligible` 墓碑）
        // 至 75% 水位，绝不驱逐仍处于 `COLD_ARMED` 的活跃护栏区间，杜绝长时运行表满失灵。
        let need = self.entries.len().saturating_sub(COLD_EVICT_TARGET);
        if need > 0 {
            let mut evictable: Vec<(u64, usize, usize)> = self
                .entries
                .iter()
                .filter(|&(&sf, s)| !COLD_ARMED.any(sf, s.last))
                .map(|(&sf, s)| (s.last_seen, sf, s.last))
                .collect();
            if evictable.len() > need {
                evictable.select_nth_unstable_by_key(need, |&(seen, sf, _)| (seen, sf));
                evictable.truncate(need);
            }
            for (_, sf, sl) in evictable {
                self.entries.remove(&sf);
                COLD_TRACKED.clear_range(sf, sl);
            }
        }
        self.entries.len() < COLD_TRACK_MAX
    }

    /// 插入与现有表项互不重叠的非空区间 `[first, last)`，自动丢弃全零项并与左右同值邻段合并。
    fn insert_coalesced(
        &mut self,
        mut first: usize,
        mut last: usize,
        entry: ColdEntry,
        mut last_seen: u64,
        mut last_wake: u64,
    ) {
        if first >= last || entry.is_zero() {
            return;
        }
        if let Some((&pf, &ps)) = self.entries.range(..first).next_back()
            && ps.last == first
            && ps.entry == entry
        {
            self.entries.remove(&pf);
            first = pf;
            last_seen = last_seen.max(ps.last_seen);
            last_wake = last_wake.max(ps.last_wake);
        }
        if let Some(&ns) = self.entries.get(&last)
            && ns.entry == entry
        {
            self.entries.remove(&last);
            last = ns.last;
            last_seen = last_seen.max(ns.last_seen);
            last_wake = last_wake.max(ns.last_wake);
        }
        self.entries.insert(
            first,
            ColdSpan {
                last,
                entry,
                last_seen,
                last_wake,
            },
        );
    }

    /// 取出并移除所有与 `[first, last)` 相交的有序互不重叠条目。
    fn take_overlapping(&mut self, first: usize, last: usize) -> Vec<(usize, ColdSpan)> {
        let mut keys: Vec<usize> = Vec::new();
        if let Some((&pf, &ps)) = self.entries.range(..first).next_back()
            && ps.last > first
        {
            keys.push(pf);
        }
        keys.extend(self.entries.range(first..last).map(|(&k, _)| k));
        let mut out = Vec::with_capacity(keys.len());
        for k in keys {
            if let Some(span) = self.entries.remove(&k) {
                out.push((k, span));
            }
        }
        out
    }

    /// 对 `[first, last)` 覆盖到的全部页应用状态更新 `f`（接收 `&mut ColdEntry` 与 `&mut last_wake`）；
    /// `create_missing` 为真时为未追踪空隙新建条目，并保持 `COLD_TRACKED` 位图与 `entries` 精确同步。
    fn update_range(
        &mut self,
        first: usize,
        last: usize,
        create_missing: bool,
        mut f: impl FnMut(&mut ColdEntry, &mut u64),
    ) {
        if first >= last {
            return;
        }
        let now = self.tick;
        let allow_create = create_missing && self.ensure_capacity();
        let overlaps = self.take_overlapping(first, last);
        let mut cur = first;
        for (sf, span) in overlaps {
            if sf < first {
                self.insert_coalesced(sf, first, span.entry, span.last_seen, span.last_wake);
            }
            let ov_f = sf.max(first);
            let ov_l = span.last.min(last);
            if allow_create && cur < ov_f {
                let mut e = ColdEntry::default();
                let mut lw = 0u64;
                f(&mut e, &mut lw);
                if !e.is_zero() {
                    self.insert_coalesced(cur, ov_f, e, now, lw);
                    COLD_TRACKED.set_range(cur, ov_f);
                }
            }
            let mut e = span.entry;
            let mut lw = span.last_wake;
            f(&mut e, &mut lw);
            if e.is_zero() {
                COLD_TRACKED.clear_range(ov_f, ov_l);
            } else {
                self.insert_coalesced(ov_f, ov_l, e, now, lw);
            }
            cur = ov_l;
            if span.last > last {
                self.insert_coalesced(last, span.last, span.entry, span.last_seen, span.last_wake);
            }
        }
        if allow_create && cur < last {
            let mut e = ColdEntry::default();
            let mut lw = 0u64;
            f(&mut e, &mut lw);
            if !e.is_zero() {
                self.insert_coalesced(cur, last, e, now, lw);
                COLD_TRACKED.set_range(cur, last);
            }
        }
    }

    /// 精确清除 `[first, last)` 内的冷追踪状态与 `COLD_TRACKED` 位，完整保留边界外邻段的计数与唤醒记录。
    fn remove_range(&mut self, first: usize, last: usize) {
        if first >= last {
            return;
        }
        let overlaps = self.take_overlapping(first, last);
        for (sf, span) in overlaps {
            if sf < first {
                self.insert_coalesced(sf, first, span.entry, span.last_seen, span.last_wake);
            }
            let ov_f = sf.max(first);
            let ov_l = span.last.min(last);
            if ov_f < ov_l {
                COLD_TRACKED.clear_range(ov_f, ov_l);
            }
            if span.last > last {
                self.insert_coalesced(last, span.last, span.entry, span.last_seen, span.last_wake);
            }
        }
    }

    /// 判定 `[first, last)` 内是否存在任意已被标为 `ineligible` 或达到 `COLD_MAX_WAKES` 上限的页。
    fn any_blocked(&self, first: usize, last: usize) -> bool {
        if let Some((_, &span)) = self.entries.range(..first).next_back()
            && span.last > first
            && (span.entry.ineligible || span.entry.wakes >= COLD_MAX_WAKES)
        {
            return true;
        }
        for (_, &span) in self.entries.range(first..last) {
            if span.entry.ineligible || span.entry.wakes >= COLD_MAX_WAKES {
                return true;
            }
        }
        false
    }

    /// 收集 `[first, last)` 内已满足冷晋升阈值且尚未 `COLD_ARMED` 的极大连续页段（长度 `>= min_pages`）。
    fn collect_ready_runs(&self, first: usize, last: usize, min_pages: usize) -> Vec<(usize, usize)> {
        let mut ready: Vec<(usize, usize)> = Vec::new();
        let mut cur_run: Option<(usize, usize)> = None;
        let flush_run = |cur: &mut Option<(usize, usize)>, out: &mut Vec<(usize, usize)>| {
            if let Some((rf, rl)) = cur.take()
                && rl - rf >= min_pages
            {
                out.push((rf, rl));
            }
        };
        let push_segment = |sf: usize, sl: usize, cur: &mut Option<(usize, usize)>, out: &mut Vec<(usize, usize)>| {
            if let Some((_, rl)) = cur.as_mut()
                && *rl == sf
            {
                *rl = sl;
                return;
            }
            flush_run(cur, out);
            *cur = Some((sf, sl));
        };

        let mut visit = |sf: usize, span: ColdSpan| {
            let ov_f = sf.max(first);
            let ov_l = span.last.min(last);
            if ov_f >= ov_l {
                return;
            }
            let e = span.entry;
            if e.ineligible || e.wakes >= COLD_MAX_WAKES || e.empty_streak < cold_threshold_for(e.wakes) {
                flush_run(&mut cur_run, &mut ready);
                return;
            }
            if !COLD_ARMED.any(ov_f, ov_l) {
                push_segment(ov_f, ov_l, &mut cur_run, &mut ready);
                return;
            }
            // 仅少数部分已武装场景逐页跳过 `COLD_ARMED` 位。
            let mut b = ov_f;
            while b < ov_l {
                if COLD_ARMED.any(b, b + 1) {
                    flush_run(&mut cur_run, &mut ready);
                    b += 1;
                    continue;
                }
                let start = b;
                while b < ov_l && !COLD_ARMED.any(b, b + 1) {
                    b += 1;
                }
                push_segment(start, b, &mut cur_run, &mut ready);
            }
        };

        if let Some((&pf, &ps)) = self.entries.range(..first).next_back()
            && ps.last > first
        {
            visit(pf, ps);
        }
        for (&sf, &span) in self.entries.range(first..last) {
            visit(sf, span);
        }
        flush_run(&mut cur_run, &mut ready);
        ready
    }

    /// 按本批 `outcomes` 推进逻辑时钟、重置热写入计数、静默衰减 `wakes` 并收集就绪冷晋升候选（至多 `COLD_PROMOTE_PER_ASK` 段）。
    fn record_outcomes(&mut self, outcomes: &[ColdOutcome]) -> Vec<ColdCandidate> {
        self.tick = self.tick.wrapping_add(1);
        let now_tick = self.tick;
        // 先处理全部非空重置，确保写脏页计数归零且热区刷新 `last_wake`（防仍在写入的热缓冲误衰减）。
        for &ColdOutcome { first, last, empty, .. } in outcomes {
            if !empty && first < last && last - first <= COLD_MAX_PAGES {
                self.update_range(first, last, false, |e, last_wake| {
                    e.empty_streak = 0;
                    if e.wakes > 0 {
                        *last_wake = now_tick;
                    }
                });
            }
        }
        let mut promote: Vec<ColdCandidate> = Vec::new();
        for &ColdOutcome {
            first,
            last,
            empty,
            allow_small,
        } in outcomes
        {
            if !empty || first >= last || last - first > COLD_MAX_PAGES {
                continue;
            }
            self.update_range(first, last, true, |e, last_wake| {
                if !e.ineligible {
                    if e.wakes > 0 && now_tick.saturating_sub(*last_wake) >= COLD_WAKE_DECAY_TICKS {
                        e.wakes -= 1;
                        *last_wake = now_tick;
                    }
                    if e.wakes < COLD_MAX_WAKES {
                        e.empty_streak = e.empty_streak.saturating_add(1);
                    }
                }
            });
            if promote.len() >= COLD_PROMOTE_PER_ASK {
                continue;
            }
            let min_pages = if allow_small { 1 } else { COLD_MULTI_MIN_PAGES };
            for (rf, rl) in self.collect_ready_runs(first, last, min_pages) {
                if promote.len() >= COLD_PROMOTE_PER_ASK {
                    break;
                }
                if !promote.iter().any(|p| p.first < rl && rf < p.last) {
                    promote.push(ColdCandidate { first: rf, last: rl });
                }
            }
        }
        promote
    }
}

static COLD_WATCH: Mutex<ColdWatch> = Mutex::new(ColdWatch::new());

/// 是否允许启用写监视冷只读护栏：复用 `light()` 与 `safecopy::on()`（安全模式或禁用快径时自动关闭）。
#[inline]
fn cold_watch_on() -> bool {
    light() && crate::safecopy::on()
}

/// 零锁判定 `[first, last)` 是否全部处于已验证零写入的只读冷护栏下。
#[inline]
fn cold_clean_range(first: usize, last: usize) -> bool {
    first < last
        && light()
        && COLD_ARMED_COUNT.load(std::sync::atomic::Ordering::Acquire) != 0
        && COLD_CLEAN.all(first, last)
}

/// 按 64 位字步长过滤 `[first, last)` 中已处于 `COLD_CLEAN` 的冷页：
/// - 两端前缀/后缀凡处于 `COLD_CLEAN` 均按 1 页起裁去（整段皆冷则不推入任何子段）；
/// - 内部若存在连续 `>= COLD_SPLIT_MIN_GAP`（128 个 64 KiB 页，8 MiB）处于 `COLD_CLEAN`，将区间切开跳过冷中段，
///   仅把活跃子段推入 `out`；返回总共跳过的冷页数。
fn split_cold_clean_gaps(first: usize, last: usize, out: &mut Vec<(usize, usize)>) -> usize {
    split_cold_clean_gaps_in(&COLD_CLEAN, first, last, COLD_SPLIT_MIN_GAP, out)
}

/// 在给定冷位图 `bits` 上执行两端裁剪与中段冷洞切分（按 64 位字快速跳扫），返回跳过的冷页数。
fn split_cold_clean_gaps_in(
    bits: &Bits,
    first: usize,
    last: usize,
    min_gap: usize,
    out: &mut Vec<(usize, usize)>,
) -> usize {
    if first >= last {
        return 0;
    }
    let mut cur_first = first;
    while cur_first < last {
        let word = cur_first / 64;
        let until = ((word + 1) * 64).min(last);
        let shift = cur_first % 64;
        let width = until - cur_first;
        let mask = (u64::MAX >> (64 - width)) << shift;
        let missing = (!bits.word(word)) & mask;
        if missing == 0 {
            cur_first = until;
        } else {
            cur_first = word * 64 + missing.trailing_zeros() as usize;
            break;
        }
    }
    if cur_first >= last {
        return last - first;
    }
    let mut cur_last = last;
    while cur_first < cur_last {
        let last_block = cur_last - 1;
        let word = last_block / 64;
        let start = (word * 64).max(cur_first);
        let shift = start % 64;
        let width = cur_last - start;
        let mask = (u64::MAX >> (64 - width)) << shift;
        let missing = (!bits.word(word)) & mask;
        if missing == 0 {
            cur_last = start;
        } else {
            let highest_missing = 63 - missing.leading_zeros() as usize;
            cur_last = word * 64 + highest_missing + 1;
            break;
        }
    }
    if cur_first >= cur_last {
        return last - first;
    }
    let mut skipped = (cur_first - first) + (last - cur_last);
    if min_gap == 0 || cur_last - cur_first < min_gap.saturating_add(2) {
        out.push((cur_first, cur_last));
        return skipped;
    }
    let mut seg_start = cur_first;
    let mut cold_run_start: Option<usize> = None;
    let mut pos = cur_first;
    while pos < cur_last {
        let word_idx = pos / 64;
        if bits.piece(word_idx).is_none() {
            if let Some(cs) = cold_run_start.take()
                && pos - cs >= min_gap
            {
                if seg_start < cs {
                    out.push((seg_start, cs));
                }
                skipped += pos - cs;
                seg_start = pos;
            }
            pos = ((word_idx / Bits::WORDS + 1) * Bits::WORDS * 64).min(cur_last);
            continue;
        }
        let word_end = ((word_idx + 1) * 64).min(cur_last);
        let shift = pos % 64;
        let width = word_end - pos;
        let mask = (u64::MAX >> (64 - width)) << shift;
        let w = bits.word(word_idx) & mask;
        if w == 0 {
            if let Some(cs) = cold_run_start.take()
                && pos - cs >= min_gap
            {
                if seg_start < cs {
                    out.push((seg_start, cs));
                }
                skipped += pos - cs;
                seg_start = pos;
            }
            pos = word_end;
            continue;
        }
        if w == mask {
            if cold_run_start.is_none() {
                cold_run_start = Some(pos);
            }
            pos = word_end;
            continue;
        }
        let mut bit_pos = shift;
        let bit_end = shift + width;
        while bit_pos < bit_end {
            let rem = bit_end - bit_pos;
            let rem_mask = u64::MAX >> (64 - rem);
            let slice = (w >> bit_pos) & rem_mask;
            if cold_run_start.is_some() {
                let ones = (((!slice) & rem_mask).trailing_zeros() as usize).min(rem);
                bit_pos += ones;
                if bit_pos < bit_end {
                    let run_end = word_idx * 64 + bit_pos;
                    if let Some(cs) = cold_run_start.take()
                        && run_end - cs >= min_gap
                    {
                        if seg_start < cs {
                            out.push((seg_start, cs));
                        }
                        skipped += run_end - cs;
                        seg_start = run_end;
                    }
                }
            } else {
                let zeros = (slice.trailing_zeros() as usize).min(rem);
                bit_pos += zeros;
                if bit_pos < bit_end {
                    cold_run_start = Some(word_idx * 64 + bit_pos);
                }
            }
        }
        pos = word_end;
    }
    if let Some(cs) = cold_run_start
        && cur_last - cs >= min_gap
    {
        if seg_start < cs {
            out.push((seg_start, cs));
        }
        skipped += cur_last - cs;
        return skipped;
    }
    if seg_start < cur_last {
        out.push((seg_start, cur_last));
    }
    skipped
}

/// 保持活跃页区间按起点严格递增、终点严格递增且无完全包含子段（常见已归一化输入零排序零分配）。
fn normalize_page_spans(spans: &mut Vec<(usize, usize)>) {
    if spans.len() < 2 {
        return;
    }
    if spans.windows(2).all(|w| w[0].0 < w[1].0 && w[0].1 < w[1].1) {
        return;
    }
    spans.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)));
    let mut write = 0usize;
    let mut max_end = 0usize;
    for read in 0..spans.len() {
        let (first, last) = spans[read];
        if last > max_end {
            spans[write] = (first, last);
            write += 1;
            max_end = last;
        }
    }
    spans.truncate(write);
}

/// 判定 `[first, last)` 每一页是否均由本趟 `ahead` 或实时原子 `COLD_CLEAN` 共同覆盖；
/// 绝不把 `COLD_CLEAN` 缓存进 `ahead`，故提交期间一旦发生冷->热写唤醒即立刻返回 `false` 并回落 `kernel_written`。
fn covered_by_ahead_or_cold(ahead: &Ahead, first: usize, last: usize) -> bool {
    if first >= last {
        return true;
    }
    if ahead.holds(first, last) {
        return true;
    }
    if !light() || COLD_ARMED_COUNT.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return false;
    }
    if COLD_CLEAN.all(first, last) {
        return true;
    }
    if ahead.ranges.is_empty() {
        return false;
    }
    let mut cur = first;
    let mut idx = ahead.ranges.partition_point(|r| r.0 <= cur);
    if idx > 0 && ahead.most[idx - 1] > cur {
        cur = ahead.most[idx - 1].min(last);
    }
    while cur < last {
        let next_ahead = ahead.ranges.get(idx).map_or(last, |r| r.0.min(last));
        if cur < next_ahead {
            if !COLD_CLEAN.all(cur, next_ahead) {
                return false;
            }
            cur = next_ahead;
        }
        while let Some(&(rf, rl)) = ahead.ranges.get(idx) {
            if rf > cur {
                break;
            }
            if rl > cur {
                cur = rl.min(last);
            }
            idx += 1;
        }
    }
    true
}

#[inline]
fn cold_threshold_for(wakes: u8) -> u16 {
    COLD_STREAK_THRESHOLD.checked_shl(u32::from(wakes.min(3))).unwrap_or(u16::MAX)
}

/// 扫描 `[first * PAGE, last * PAGE)`，分离出纯 `MEM_COMMIT | MEM_PRIVATE | PAGE_READWRITE` 的完整 64 KiB 连续子段
/// 与含未提交空洞/非私有/特殊保护的无效 64 KiB 页区间：
/// - 无论连续还是稀疏保留区，全部完整 64 KiB 的纯私有已提交 `PAGE_READWRITE` 子段（`>= 1` 页）均可晋升；
/// - 任何含未提交空洞、非私有或 `[RO, RX, RO]` 混合保护的 64 KiB 页一律划入 `invalid_runs`，绝不触碰。
fn collect_pure_private_rw_runs(
    first: usize,
    last: usize,
) -> (Vec<(usize, usize)>, Vec<(usize, usize)>) {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_PRIVATE, MEMORY_BASIC_INFORMATION, PAGE_READWRITE, VirtualQuery,
    };
    let Some(start_byte) = first.checked_mul(PAGE) else {
        return (Vec::new(), Vec::new());
    };
    let Some(end_byte) = last.checked_mul(PAGE) else {
        return (Vec::new(), Vec::new());
    };
    if start_byte >= end_byte {
        return (Vec::new(), Vec::new());
    }

    let mut valid_byte_runs: Vec<(usize, usize)> = Vec::new();
    let mut at = start_byte;
    let mut query_ok = true;
    while at < end_byte {
        // SAFETY: `VirtualQuery` 仅写入栈上结构体。
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
        if n == 0 {
            query_ok = false;
            break;
        }
        let region_end = (info.BaseAddress as usize).saturating_add(info.RegionSize);
        if region_end <= at {
            query_ok = false;
            break;
        }
        let next = region_end.min(end_byte);
        if info.State == MEM_COMMIT
            && info.Type == MEM_PRIVATE
            && info.Protect == PAGE_READWRITE
        {
            match valid_byte_runs.last_mut() {
                Some((_, prev_end)) if *prev_end == at => *prev_end = next,
                _ => valid_byte_runs.push((at, next)),
            }
        }
        at = next;
    }

    if query_ok && valid_byte_runs.len() == 1 && valid_byte_runs[0] == (start_byte, end_byte) {
        return (vec![(first, last)], Vec::new());
    }

    let mut all_valid_page_runs: Vec<(usize, usize)> = Vec::new();
    for (bs, be) in valid_byte_runs {
        let pf = bs.div_ceil(PAGE).max(first);
        let pl = (be / PAGE).min(last);
        if pf < pl {
            all_valid_page_runs.push((pf, pl));
        }
    }

    let mut invalid_runs: Vec<(usize, usize)> = Vec::new();
    let mut cur = first;
    for &(vf, vl) in &all_valid_page_runs {
        if cur < vf {
            invalid_runs.push((cur, vf));
        }
        cur = vl;
    }
    if cur < last {
        invalid_runs.push((cur, last));
    }

    (all_valid_page_runs, invalid_runs)
}

/// 按 `VirtualQuery` 分段仅将 `[first, last)` 内仍为 `MEM_COMMIT | MEM_PRIVATE | PAGE_READONLY` 的子区间
/// 恢复为 `PAGE_READWRITE`（连续只读段仅 1 次 `VirtualQuery` + 1 次 `VirtualProtect`），
/// 并在 `VirtualProtect` 返回 `old` 非只读/可读写时立即还原，杜绝误改并发释放重分配后的代码页或护栏页。
fn restore_rw_pages(first: usize, last: usize) {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_PRIVATE, MEMORY_BASIC_INFORMATION, PAGE_READONLY, PAGE_READWRITE,
        VirtualProtect, VirtualQuery,
    };
    let Some(mut at) = first.checked_mul(PAGE) else {
        return;
    };
    let Some(end) = last.checked_mul(PAGE) else {
        return;
    };
    while at < end {
        // SAFETY: `VirtualQuery` 仅写入栈上结构体。
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
        if n == 0 {
            break;
        }
        let region_end = (info.BaseAddress as usize).saturating_add(info.RegionSize);
        if region_end <= at {
            break;
        }
        let next = region_end.min(end);
        if info.State == MEM_COMMIT
            && info.Type == MEM_PRIVATE
            && info.Protect == PAGE_READONLY
        {
            let mut old = 0u32;
            // SAFETY: 刚核验 `[at, next)` 为已提交 `MEM_PRIVATE | PAGE_READONLY`；若并发变化且 `old` 非预期则立即还原。
            unsafe {
                if VirtualProtect(at as *const _, next - at, PAGE_READWRITE, &mut old) != 0
                    && !matches!(old, PAGE_READONLY | PAGE_READWRITE)
                {
                    VirtualProtect(at as *const _, next - at, old, &mut old);
                }
            }
        }
        at = next;
    }
}

/// 汇总本趟 `ask_once` 观测到的写监视空问/非空结果（端点抖动无关，按页段交叠累加并合并相邻就绪页），
/// 返回达到冷晋升阈值的候选区间（每次至多 `COLD_PROMOTE_PER_ASK` 段）。
fn record_cold_outcomes(outcomes: &[ColdOutcome]) -> Vec<ColdCandidate> {
    let mut state = COLD_WATCH.lock().unwrap_or_else(|e| e.into_inner());
    let promote = state.record_outcomes(outcomes);
    COLD_TRACK_COUNT.store(state.entries.len(), std::sync::atomic::Ordering::Release);
    promote
}

/// 在持有 `Asking::hold_all()` 期间尝试将静止的 `MEM_WRITE_WATCH` 候选区间（含稀疏保留区内的 `>= 1` 页已提交子段）
/// 晋升为硬件只读冷护栏：
/// 1. 在 `GUARD_LOCKS.read_mask(...)` + `COLD_WATCH` 下分离已提交纯 `PAGE_READWRITE` 子段与空洞/特殊页，逐段核验无并发 `kernel_writing`/视图护栏后先置 `COLD_ARMED` 再改 `PAGE_READONLY`；
/// 2. 放锁后对各已武装子段调用 `GetWriteWatch(RESET)` 捕获改保护前的窗口写入；
/// 3. 仅当验证零写入且期间未被 VEH/写通知撤除的已武装子段置 `COLD_CLEAN`；否则立即撤除并返回捕获到的脏页（零漏写）。
fn arm_cold_range(cand: ColdCandidate, budget: &mut usize) -> Option<Vec<(usize, u16)>> {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, PAGE_READWRITE, VirtualProtect};
    if *budget == 0 || cand.first >= cand.last || cand.last - cand.first > COLD_MAX_PAGES {
        return None;
    }
    // 武装任何只读保护前必须确保 VEH `on_write` 已注册。
    install();
    let mut armed_now: Vec<(usize, usize)> = Vec::new();
    {
        let _g = GUARD_LOCKS.read_mask(guard_shards_of(cand.first, cand.last));
        let mut state = COLD_WATCH.lock().unwrap_or_else(|e| e.into_inner());
        let (eligible_runs, invalid_runs) = collect_pure_private_rw_runs(cand.first, cand.last);
        for &(ivf, ivl) in &invalid_runs {
            state.update_range(ivf, ivl, true, |e, _| {
                e.ineligible = true;
                e.empty_streak = 0;
            });
        }
        if eligible_runs.is_empty() {
            state.update_range(cand.first, cand.last, false, |e, _| e.empty_streak = 0);
            COLD_TRACK_COUNT.store(state.entries.len(), std::sync::atomic::Ordering::Release);
            return None;
        }
        for (sf, sl) in eligible_runs {
            if *budget == 0 {
                break;
            }
            if left_alone_any(sf, sl)
                || PROTECTED.any(sf, sl)
                || VIEWS.any(sf, sl)
                || COLD_ARMED.any(sf, sl)
                || state.any_blocked(sf, sl)
            {
                continue;
            }
            *budget -= 1;
            (sf..sl).for_each(|b| COLD_ARMED.set(b));
            state.insert_armed_run(sf, sl);
            COLD_ARMED_COUNT.store(state.armed_runs.len(), std::sync::atomic::Ordering::SeqCst);
            // Dekker 二次核验：置稳 `COLD_ARMED` 与 `COLD_ARMED_COUNT`（SeqCst）后再查 `LEFT_ALONE`，
            // 与 `kernel_writing` / `unmapping`（先写 `LEFT_ALONE` 再 `disarm_cold_*` 读 `COLD_ARMED_COUNT`）闭环。
            if left_alone_any(sf, sl) {
                (sf..sl).for_each(|b| COLD_ARMED.clear(b));
                state.remove_armed_run(sf, sl);
                COLD_ARMED_COUNT.store(state.armed_runs.len(), std::sync::atomic::Ordering::SeqCst);
                *budget += 1;
                continue;
            }
            let mut old = 0u32;
            // SAFETY: 刚在同一锁内验证 `[sf * PAGE, sl * PAGE)` 全段为已提交 `MEM_PRIVATE | PAGE_READWRITE` 且 `on_write` 已就绪。
            let ok = unsafe {
                VirtualProtect((sf * PAGE) as *const _, (sl - sf) * PAGE, PAGE_READONLY, &mut old) != 0
            };
            if !ok || old != PAGE_READWRITE {
                if ok {
                    let mut tmp = 0u32;
                    // SAFETY: 恢复原始保护。
                    unsafe {
                        VirtualProtect((sf * PAGE) as *const _, (sl - sf) * PAGE, old, &mut tmp);
                    }
                }
                (sf..sl).for_each(|b| COLD_ARMED.clear(b));
                state.remove_armed_run(sf, sl);
                COLD_ARMED_COUNT.store(state.armed_runs.len(), std::sync::atomic::Ordering::SeqCst);
                state.update_range(sf, sl, true, |e, _| {
                    e.ineligible = true;
                    e.empty_streak = 0;
                });
                continue;
            }
            armed_now.push((sf, sl));
        }
        COLD_TRACK_COUNT.store(state.entries.len(), std::sync::atomic::Ordering::Release);
    }

    if armed_now.is_empty() {
        return None;
    }

    let mut extra_written: Vec<(usize, u16)> = Vec::new();
    for (sf, sl) in armed_now {
        // 关键窗口关闭：`VirtualProtect(PAGE_READONLY)` 完成后再跑一次 `GetWriteWatch(RESET)`，
        // 改保护前写入必被此查询捕获，改保护后写入必触发 VEH 清除 `COLD_ARMED`。
        let verify = kernel_written(sf, sl);

        let mut state = COLD_WATCH.lock().unwrap_or_else(|e| e.into_inner());
        let still_armed = COLD_ARMED.all(sf, sl);
        if still_armed && matches!(verify.as_ref(), Some(pages) if pages.is_empty()) {
            (sf..sl).for_each(|b| COLD_CLEAN.set(b));
            continue;
        }
        // 单块裂变可能已在验证窗口内切分 `(sf, sl)`：若 `verify` 零写入，则仍留在 `armed_runs` 内的子段
        // 均已确认只读且无改保护前写入，直接为其置位 `COLD_CLEAN`（故障块已解除，不置位）。
        if matches!(verify.as_ref(), Some(pages) if pages.is_empty()) {
            for &(rf, rl) in &state.armed_runs {
                if rf >= sl {
                    break;
                }
                if rf >= sf && rl <= sl {
                    (rf..rl).for_each(|b| COLD_CLEAN.set(b));
                }
            }
            continue;
        }
        // 验证失败或捕获到改保护前写入：撤除 `[sf, sl)` 内全部残留已武装子段，防孤儿只读页。
        let mut removed_runs: Vec<(usize, usize)> = Vec::new();
        state.armed_runs.retain(|&(rf, rl)| {
            if rf < sl && sf < rl {
                removed_runs.push((rf, rl));
                false
            } else {
                true
            }
        });
        let removed_any = !removed_runs.is_empty();
        for &(rf, rl) in &removed_runs {
            (rf..rl).for_each(|b| COLD_CLEAN.clear(b));
            restore_rw_pages(rf, rl);
            (rf..rl).for_each(|b| COLD_ARMED.clear(b));
        }
        if removed_any {
            COLD_ARMED_COUNT.store(state.armed_runs.len(), std::sync::atomic::Ordering::SeqCst);
        }
        let mark_ineligible = verify.is_none();
        let now_tick = state.tick;
        state.update_range(sf, sl, mark_ineligible, |e, _| {
            e.empty_streak = 0;
            if mark_ineligible {
                e.ineligible = true;
            }
        });
        if let Some(pages) = verify
            && !pages.is_empty()
        {
            // 仅对本次回滚子段内捕获到改保护前写入的脏页计 `wakes += 1`，避免整段连坐或与 VEH 重复计数。
            if removed_any {
                for &(p, _) in &pages {
                    if removed_runs.iter().any(|&(rf, rl)| (rf..rl).contains(&p)) {
                        state.update_range(p, p + 1, true, |e, last_wake| {
                            e.empty_streak = 0;
                            e.wakes = e.wakes.saturating_add(1);
                            *last_wake = now_tick;
                        });
                    }
                }
            }
            extra_written.extend(pages);
        }
        COLD_TRACK_COUNT.store(state.entries.len(), std::sync::atomic::Ordering::Release);
    }
    (!extra_written.is_empty()).then_some(extra_written)
}

/// VEH `on_write` 写故障单块裂变瞬醒：命中 `COLD_ARMED` 时严格按
/// `COLD_CLEAN.clear(block) -> restore_rw_pages(block, block + 1) -> COLD_ARMED.clear(block)`
/// 的 Dekker `SeqCst` 安全顺序仅解封故障单块 64 KiB 页，并将 `armed_runs` 原区间 `(first, last)`
/// 就地裂变为 `[first, block)` 与 `[block + 1, last)`（非空子段保持只读护栏与零影响）；
/// 仅持有叶锁 `COLD_WATCH`，绝不触碰 `GUARDS`/`Asking`/`JOURNAL`，重试存储指令原生置位 `MEM_WRITE_WATCH`。
fn open_cold_faulted(block: usize) -> bool {
    let mut state = COLD_WATCH.lock().unwrap_or_else(|e| e.into_inner());
    let pos = state.armed_runs.partition_point(|r| r.1 <= block);
    let Some(&(first, last)) = state.armed_runs.get(pos) else {
        return false;
    };
    if !(first..last).contains(&block) {
        return false;
    }
    COLD_CLEAN.clear(block);
    restore_rw_pages(block, block + 1);
    COLD_ARMED.clear(block);
    match (first < block, block + 1 < last) {
        (true, true) => {
            state.armed_runs[pos] = (first, block);
            state.armed_runs.insert(pos + 1, (block + 1, last));
        }
        (true, false) => {
            state.armed_runs[pos] = (first, block);
        }
        (false, true) => {
            state.armed_runs[pos] = (block + 1, last);
        }
        (false, false) => {
            state.armed_runs.remove(pos);
        }
    }
    COLD_ARMED_COUNT.store(state.armed_runs.len(), std::sync::atomic::Ordering::SeqCst);
    let now_tick = state.tick;
    state.update_range(block, block + 1, true, |e, last_wake| {
        e.empty_streak = 0;
        e.wakes = e.wakes.saturating_add(1);
        *last_wake = now_tick;
    });
    COLD_TRACK_COUNT.store(state.entries.len(), std::sync::atomic::Ordering::Release);
    true
}

/// 解除与 `[first, last)` 重叠的所有只读冷护栏；无重叠时零锁直接返回。
fn disarm_cold_pages(first: usize, last: usize, restore_protect: bool, count_wake: bool, purge_entries: bool) {
    if first >= last {
        return;
    }
    let armed_hit = COLD_ARMED_COUNT.load(std::sync::atomic::Ordering::SeqCst) != 0
        && COLD_ARMED.any(first, last);
    let track_hit = purge_entries
        && COLD_TRACK_COUNT.load(std::sync::atomic::Ordering::Acquire) != 0
        && COLD_TRACKED.any(first, last);
    if !armed_hit && !track_hit {
        return;
    }
    let mut state = COLD_WATCH.lock().unwrap_or_else(|e| e.into_inner());
    if armed_hit {
        let mut removed: Vec<(usize, usize)> = Vec::new();
        state.armed_runs.retain(|&(rf, rl)| {
            if rf < last && first < rl {
                removed.push((rf, rl));
                false
            } else {
                true
            }
        });
        let now_tick = state.tick;
        for &(rf, rl) in &removed {
            (rf..rl).for_each(|b| COLD_CLEAN.clear(b));
            if restore_protect {
                restore_rw_pages(rf, rl);
            }
            (rf..rl).for_each(|b| COLD_ARMED.clear(b));
            if purge_entries {
                state.update_range(rf, rl, false, |e, _| e.empty_streak = 0);
            } else {
                state.update_range(rf, rl, count_wake, |e, last_wake| {
                    e.empty_streak = 0;
                    if count_wake {
                        e.wakes = e.wakes.saturating_add(1);
                        *last_wake = now_tick;
                    }
                });
            }
        }
        COLD_ARMED_COUNT.store(state.armed_runs.len(), std::sync::atomic::Ordering::Release);
    }
    if purge_entries {
        state.remove_range(first, last);
    }
    COLD_TRACK_COUNT.store(state.entries.len(), std::sync::atomic::Ordering::Release);
}

/// 批量解除并清理与 `runs`（客体字节区间）重叠的冷护栏及未晋升追踪条目（整批至多持 `COLD_WATCH` 一次）；
/// 借助 `COLD_ARMED` 与 `COLD_TRACKED` 位图零锁、零堆分配跳过所有无交集区间（如 `xmem` `MEM_MAPPED` 视图重映射）。
fn disarm_cold_runs_batch(runs: &[(usize, usize)], restore_protect: bool) {
    if runs.is_empty() {
        return;
    }
    let armed_any = COLD_ARMED_COUNT.load(std::sync::atomic::Ordering::SeqCst) != 0;
    let track_any = COLD_TRACK_COUNT.load(std::sync::atomic::Ordering::Acquire) != 0;
    if !armed_any && !track_any {
        return;
    }
    let mut armed_hit = false;
    let mut track_hit = false;
    for &(at, len) in runs {
        if len == 0 {
            continue;
        }
        let first = at / BLOCK;
        let last = at.saturating_add(len).div_ceil(BLOCK);
        if first >= last {
            continue;
        }
        if armed_any && !armed_hit && COLD_ARMED.any(first, last) {
            armed_hit = true;
        }
        if track_any && !track_hit && COLD_TRACKED.any(first, last) {
            track_hit = true;
        }
        if armed_hit && track_hit {
            break;
        }
    }
    if !armed_hit && !track_hit {
        return;
    }
    let mut page_runs: Vec<(usize, usize)> = Vec::with_capacity(runs.len());
    for &(at, len) in runs {
        if len == 0 {
            continue;
        }
        let first = at / BLOCK;
        let last = at.saturating_add(len).div_ceil(BLOCK);
        if first < last {
            page_runs.push((first, last));
        }
    }
    if page_runs.is_empty() {
        return;
    }
    #[cfg(test)]
    TEST_COLD_DISARM_LOCKS.with(|c| c.set(c.get() + 1));
    let mut state = COLD_WATCH.lock().unwrap_or_else(|e| e.into_inner());
    if armed_hit {
        let mut removed: Vec<(usize, usize)> = Vec::new();
        state.armed_runs.retain(|&(rf, rl)| {
            if page_runs.iter().any(|&(f, l)| rf < l && f < rl) {
                removed.push((rf, rl));
                false
            } else {
                true
            }
        });
        for &(rf, rl) in &removed {
            (rf..rl).for_each(|b| COLD_CLEAN.clear(b));
            if restore_protect {
                restore_rw_pages(rf, rl);
            }
            (rf..rl).for_each(|b| COLD_ARMED.clear(b));
            state.update_range(rf, rl, false, |e, _| e.empty_streak = 0);
        }
        COLD_ARMED_COUNT.store(state.armed_runs.len(), std::sync::atomic::Ordering::Release);
    }
    for &(f, l) in &page_runs {
        state.remove_range(f, l);
    }
    COLD_TRACK_COUNT.store(state.entries.len(), std::sync::atomic::Ordering::Release);
}

/// Asks the kernel about many ranges `(start, end)` at once, before the
/// [`writes`] of each: ranges close together are one asking, and `writes`
/// then answers from the journal until [`ask_ahead_done`]. The world's
/// submissions refresh thousands of host copies (6,664 askings a frame,
/// 456 ms, in run 14). Ranges that are not write-watched, or lie alone, are
/// left to `writes`.
pub(crate) fn ask_ahead(ranges: &[(usize, usize)]) {
    ask_ahead_held(ranges, false);
}

/// [`ask_ahead`]; `held`: the caller holds everything ([`Asking::hold_all`]).
fn ask_ahead_held(ranges: &[(usize, usize)], held: bool) {
    let dedup = collect_dedup_pages(ranges);
    if dedup.len() < 2 {
        return;
    }
    // The submission's one asking stands ([`ask_once`]): what it does not
    // hold is left to `writes`.
    if journal().kept {
        return;
    }
    let resolved = resolve_watched_reservations(&dedup);
    let runs: Vec<std::ops::Range<usize>> = plan_watched_runs(&resolved)
        .into_iter()
        .filter(|r| r.len() >= 2)
        .collect();
    if runs.is_empty() {
        return;
    }
    let _all = (!held).then(Asking::hold_all);
    let (mut asked, mut written) = (Vec::new(), Vec::new());
    let total_pages: usize = runs
        .iter()
        .map(|r| resolved[r.end - 1].1.saturating_sub(resolved[r.start].0))
        .sum();
    for (a, w) in spread_each(runs.len(), total_pages, |r| {
        let (mut a, mut w) = (Vec::new(), Vec::new());
        ask_run(&resolved[runs[r].clone()], &mut a, &mut w);
        (a, w)
    }) {
        asked.extend(a);
        written.extend(w);
    }
    note_hot(&written);
    if port_journal() {
        // Renderer port #7: the pages noted shared, under their parts; then
        // the number and the ranges, alone (no shared holder with a lower
        // number is left by then).
        let now = note_shared(&written);
        let mut j = journal_mut();
        j.ahead_asked = now;
        j.ahead.set(asked);
        return;
    }
    let mut j = journal_mut();
    j.ahead_asked = next_asking();
    j.ahead.set(asked);
    let now = j.ahead_asked;
    for (page, parts) in written {
        j.notes.note(page, parts, now);
    }
}

/// Renderer port #7: notes `written` (pages and their parts) as found by an
/// asking with a number taken now, holding the journal shared and their
/// parts for writing; the number.
fn note_shared(written: &[(usize, u16)]) -> u64 {
    let j = journal();
    let mut held = j.notes.hold(shards_of_pages(written.iter().map(|w| w.0)), true);
    let now = next_asking();
    for &(page, parts) in written {
        held.note(page, parts, now);
    }
    port7_count(P7_SHARED_NOTES, 1);
    now
}

/// Whether the kernel would refuse to ask about `[start, end)` for its view
/// memory (renderer port #6): read-only by our hand, or known a view
/// ([`VIEWS`]). Such a range is left to [`writes`], which goes to the guards
/// at once; asked with others it failed their asking too, which was then
/// asked again by halves.
fn refused_as_view(start: usize, end: usize) -> bool {
    if !port_guard() || !light() {
        return false;
    }
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    let refused = PROTECTED.any(first, last) || VIEWS.any(first, last);
    if refused {
        port6_count(P6_NOT_ASKED, 1);
    }
    refused
}

/// Since the last frame line: the kernel askings that took a millisecond
/// or more, their microseconds, and the longest asking's. An asking walks
/// page tables, some ten microseconds for most ranges; in run 75 the 2,644
/// askings of a frame took 219 ms in the lines where the pass over the
/// heap's views ran long, 25-50 ms in the others. These numbers say
/// whether a few askings wait for something or all of them are slow.
#[cfg(feature = "diagnostics")]
static SLOW: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

#[cfg(feature = "diagnostics")]
fn slow(us: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    if us >= 1000 {
        SLOW[0].fetch_add(1, Relaxed);
        SLOW[1].fetch_add(us, Relaxed);
    }
    SLOW[2].fetch_max(us, Relaxed);
}

/// [`SLOW`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn slow_asks() -> [u64; 3] {
    [0, 1, 2].map(|i| SLOW[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// Whether a thread asks, between a submission's askings, about the memory
/// they found written (`VICTORY_ASK_EARLY=<ms>` between its rounds; off
/// unless given: in run cpu-2 the submissions' own askings were none the
/// cheaper for its 650 a frame, 12 to 18 ms where 9 were).
///
/// An asking's cost is the pages it finds written and resets, some 1.4
/// microseconds each, and the title writes 7,000 a frame: the first
/// submission that refreshes its 174 MB heap stood 8 to 10 ms in one call
/// (session play-1125-0203). Asked a little at a time while the title
/// records, the same pages are in the journal when the submission comes, and
/// its own asking finds those written since.
///
/// Nothing is seen later than before: a page goes into the journal as found
/// written by an asking of its own number, as from any thread that asks, and
/// the submission still asks for itself. A page the title writes again after
/// such a round faults once more.
fn early() -> Option<std::time::Duration> {
    static EVERY: std::sync::OnceLock<Option<std::time::Duration>> = std::sync::OnceLock::new();
    *EVERY.get_or_init(|| {
        let ms = match std::env::var("VICTORY_ASK_EARLY") {
            Ok(v) => v.trim().parse::<f64>().unwrap_or(2.0),
            Err(_) => 0.0,
        };
        std::time::Duration::try_from_secs_f64(ms / 1000.0).ok().filter(|d| !d.is_zero())
    })
}

/// The pieces of memory (by [`EARLY_PIECE`] pages) that submissions' askings
/// found written lately: how many pages each, halved every round of 64.
static HOT: Mutex<BTreeMap<usize, u32>> = Mutex::new(BTreeMap::new());
/// The pieces asked in a round, at most.
const EARLY_MOST: usize = 24;
/// The pages of a piece: 2 MiB.
const EARLY_PIECE: usize = (2 << 20) / PAGE;
/// Told when a submission asked.
static HOT_MOVED: Condvar = Condvar::new();

/// Since the last frame line: pieces asked early, the microseconds of it.
static EARLY: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// [`EARLY`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn early_asks() -> [u64; 2] {
    [0, 1].map(|i| EARLY[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// A submission's asking found `written` (pages).
fn note_hot(written: &[(usize, u16)]) {
    let Some(every) = early() else {
        return;
    };
    let mut hot = HOT.lock().unwrap_or_else(|e| e.into_inner());
    for (page, _) in written {
        let n = hot.entry(page / EARLY_PIECE).or_default();
        *n = (*n + 1).min(1 << 10);
    }
    HOT_MOVED.notify_one();
    drop(hot);
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let _ = std::thread::Builder::new().name("victory-ask-early".into()).spawn(move || ask_early(every));
    });
}

fn ask_early(every: std::time::Duration) {
    use std::sync::atomic::Ordering::Relaxed;
    // So many rounds without a submission's asking: wait for one.
    const IDLE: u32 = 100;
    let mut round = 0u32;
    let mut idle = 0;
    let mut last = 0u64;
    loop {
        std::thread::sleep(every);
        let pieces: Vec<usize> = {
            let mut hot = HOT.lock().unwrap_or_else(|e| e.into_inner());
            let now = ASKED.load(Relaxed);
            idle = if now == last { idle + 1 } else { 0 };
            while idle > IDLE {
                hot = HOT_MOVED.wait(hot).unwrap_or_else(|e| e.into_inner());
                idle = 0;
            }
            round += 1;
            if round.is_multiple_of(64) {
                hot.retain(|_, n| {
                    *n /= 2;
                    *n > 0
                });
            }
            // The most written: a piece with a few pages is as dear to ask as
            // one with many.
            let mut most: Vec<(u32, usize)> = hot.iter().filter(|h| *h.1 >= 16).map(|(&p, &n)| (n, p)).collect();
            most.sort_unstable_by(|a, b| b.cmp(a));
            most.into_iter().take(EARLY_MOST).map(|(_, p)| p).collect()
        };
        let began = std::time::Instant::now();
        let mut asked = 0;
        for piece in pieces {
            // (A submission's asking stands: what it holds is answered from
            // the journal, and costs nothing here.)
            if published(piece * EARLY_PIECE * PAGE, (piece + 1) * EARLY_PIECE * PAGE) {
                continue;
            }
            asked += 1;
            let _ = writes(piece * EARLY_PIECE * PAGE, (piece + 1) * EARLY_PIECE * PAGE, false);
        }
        EARLY[0].fetch_add(asked, Relaxed);
        EARLY[1].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
        last = ASKED.load(Relaxed);
    }
}

/// The submission's refreshes are done: `writes` asks the kernel again.
pub(crate) fn ask_ahead_done() {
    // Renderer port #7: nothing to change is seen shared.
    if port_journal() {
        let j = journal();
        if j.kept || j.ahead.ranges.is_empty() {
            port7_count(P7_SKIPPED, 1);
            return;
        }
    }
    let mut j = journal_mut();
    if !j.kept {
        j.ahead.clear();
    }
}

/// Whether a submission asks the kernel once, before its first refresh,
/// about every range its lists refresh (`VICTORY_ASK_ONCE=1`; off by
/// default).
///
/// A submission's refreshes are done in groups, between the title's own
/// buffer copies (each copy flushes the refreshes recorded before it), and
/// every group asked the kernel again: 2,644 askings a frame, 70 a
/// submission. With the switch the journal answers all of them from one
/// asking made when the submission starts.
///
/// What changes: memory the title's other threads write while the
/// submission is being prepared is seen by the next submission's asking,
/// not by this one's later groups. What this submission's lists read was
/// written before they were submitted, so before the asking. Our own
/// writes into title memory while preparing are told to the journal
/// ([`wrote`]) or end the asking ([`ask_once_end`]).
pub(crate) fn once() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On by default since run 81 (with card buffers: 375-450 ms a frame
    // against 573-647, the picture unchanged over four minutes);
    // `VICTORY_ASK_ONCE=0` asks per range, as before.
    *ON.get_or_init(|| std::env::var_os("VICTORY_ASK_ONCE").is_none_or(|v| v != "0"))
}

/// With [`once`]: asks about `ranges` (everything a submission's lists
/// refresh) in a single reservation-aware pass, and lets that asking stand
/// until [`ask_once_end`].
pub(crate) fn ask_once(ranges: &[(usize, usize)]) {
    if !once() {
        return;
    }
    let _spent = crate::timeline::span("asking: ahead");
    ask_once_end();
    let dedup = collect_dedup_pages(ranges);
    if dedup.is_empty() {
        return;
    }
    let cold_on = cold_watch_on();
    let mut asked: Vec<(usize, usize)> = Vec::new();
    let mut active_dedup: Vec<(usize, usize)> = Vec::new();
    let query_dedup: &[(usize, usize)] =
        if cold_on && COLD_ARMED_COUNT.load(std::sync::atomic::Ordering::Acquire) != 0 {
            active_dedup.reserve(dedup.len());
            for &(first, last) in &dedup {
                let before = active_dedup.len();
                let skipped = split_cold_clean_gaps(first, last, &mut active_dedup);
                if active_dedup.len() == before {
                    // 不写入 `j.ahead`：后续 `writes()`/`nothing_new()`/`asked()` 直接按瞬时原子 `COLD_CLEAN`
                    // 零锁跳过内核调用，且若在提交期间被任意写入唤醒则立即可见并回落 `kernel_written`，零漏写。
                    #[cfg(test)]
                    TEST_COLD_HITS.with(|c| c.set(c.get() + 1));
                } else if skipped > 0 {
                    #[cfg(test)]
                    TEST_COLD_TRIMMED_PAGES.with(|c| c.set(c.get() + skipped as u64));
                }
            }
            normalize_page_spans(&mut active_dedup);
            &active_dedup
        } else {
            &dedup
        };
    let mut written: Vec<(usize, u16)> = Vec::new();
    if !query_dedup.is_empty() {
        let resolved = resolve_watched_reservations(query_dedup);
        let runs = plan_watched_runs_with_cold(&resolved, cold_on);
        if !runs.is_empty() {
            // 整趟持有一把 `Asking::hold_all()`，避免合并区间与单区间分两趟反复抢 `JOURNAL` 写锁。
            let _all = Asking::hold_all();
            asked.reserve(runs.len());
            let (mut alone_asked, mut alone_empty) = (0u64, 0u64);
            let mut outcomes: Vec<ColdOutcome> = Vec::new();
            let total_pages: usize = runs
                .iter()
                .map(|r| resolved[r.end - 1].1.saturating_sub(resolved[r.start].0))
                .sum();
            for part in spread_each(runs.len(), total_pages, |r| {
                let mut out = AskRunOut::default();
                ask_run_unified(&resolved[runs[r].clone()], cold_on, &mut out);
                out
            }) {
                asked.extend(part.asked);
                written.extend(part.written);
                alone_asked += part.alone_asked;
                alone_empty += part.alone_empty;
                outcomes.extend(part.outcomes);
            }
            if alone_asked > 0 {
                crate::phase2_prof::inc_by(crate::phase2_prof::c::WATCH_ALONE_ASKED, alone_asked);
            }
            if alone_empty > 0 {
                crate::phase2_prof::inc_by(crate::phase2_prof::c::WATCH_ALONE_EMPTY, alone_empty);
            }
            // 在仍持有 `Asking::hold_all()` 时晋升达到连续空问阈值的冷静态区间（含稀疏保留区已提交子段）；若晋升窗口捕获并发写入则并入本趟 `written`。
            if cold_on && !outcomes.is_empty() {
                let mut budget = COLD_PROMOTE_PER_ASK;
                for cand in record_cold_outcomes(&outcomes) {
                    if budget == 0 {
                        break;
                    }
                    if let Some(extra_pages) = arm_cold_range(cand, &mut budget) {
                        written.extend(extra_pages);
                    }
                }
            }
        }
    }
    if asked.is_empty() {
        return;
    }
    note_hot(&written);
    if port_journal() {
        let now = note_shared(&written);
        let mut j = journal_mut();
        j.ahead_asked = now;
        j.kept = true;
        j.ahead.set(asked);
        return;
    }
    let mut j = journal_mut();
    let now = next_asking();
    j.ahead_asked = now;
    for (page, parts) in written {
        j.notes.note(page, parts, now);
    }
    j.kept = true;
    j.ahead.set(asked);
}

/// [`ask_once`] after its [`ask_ahead`]: what that left to `writes`, and the
/// asking stands.
#[cfg(test)]
fn ask_rest(ranges: &[(usize, usize)], held: bool) {
    let _all = (!held).then(Asking::hold_all);
    let mut ahead = {
        let mut j = journal_mut();
        j.ahead.take()
    };
    let mut written = Vec::new();
    let mut candidates: Vec<(usize, usize)> = Vec::new();
    let mut held_ahead = Ahead::new();
    held_ahead.set(std::mem::take(&mut ahead));
    for &(start, end) in ranges {
        if start >= end || published(start, end) || refused_as_view(start, end) {
            continue;
        }
        let (first, last) = (start / PAGE, end.div_ceil(PAGE));
        if !held_ahead.holds(first, last) {
            candidates.push((first, last));
        }
    }
    candidates.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)));
    let mut alone_ranges: Vec<(usize, usize)> = Vec::with_capacity(candidates.len());
    let mut max_end = 0usize;
    for (first, last) in candidates {
        if last > max_end {
            alone_ranges.push((first, last));
            max_end = last;
        }
    }
    let mut ahead = held_ahead.take();
    let total_pages: usize = alone_ranges.iter().map(|&(f, l)| l.saturating_sub(f)).sum();
    let answers = spread_each(alone_ranges.len(), total_pages, |r| {
        let (first, last) = alone_ranges[r];
        #[cfg(feature = "diagnostics")]
        let asking = std::time::Instant::now();
        let found = kernel_written(first, last);
        #[cfg(feature = "diagnostics")]
        alone(first * PAGE, last * PAGE, found.as_ref().map_or(0, Vec::len), asking.elapsed());
        found
    });
    for (&(first, last), found) in alone_ranges.iter().zip(answers) {
        if let Some(pages) = found {
            written.extend(pages);
            ahead.push((first, last));
        }
    }
    note_hot(&written);
    if port_journal() {
        let now = note_shared(&written);
        let mut j = journal_mut();
        j.ahead_asked = now;
        j.kept = !ahead.is_empty();
        j.ahead.set(ahead);
        return;
    }
    let mut j = journal_mut();
    let now = next_asking();
    j.ahead_asked = now;
    for (page, parts) in written {
        j.notes.note(page, parts, now);
    }
    j.kept = !ahead.is_empty();
    j.ahead.set(ahead);
}

/// Diagnostics: the ranges a submission's asking asks about alone
/// ([`ask_rest`]), by (start, end): askings, 64 KiB pages found written,
/// microseconds.
#[cfg(feature = "diagnostics")]
static ALONE: Mutex<Option<std::collections::HashMap<(usize, usize), (u64, u64, u64)>>> = Mutex::new(None);

#[cfg(feature = "diagnostics")]
fn alone(start: usize, end: usize, pages: usize, took: std::time::Duration) {
    let mut all = ALONE.lock().unwrap_or_else(|e| e.into_inner());
    let e = all.get_or_insert_with(Default::default).entry((start, end)).or_default();
    *e = (e.0 + 1, e.1 + pages as u64, e.2 + took.as_micros() as u64);
}

/// Diagnostics, for the frame lines: [`ALONE`] per frame, the busiest.
#[cfg(feature = "diagnostics")]
pub(crate) fn alone_line(frames: f64) {
    let all = ALONE.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
    if all.is_empty() {
        return;
    }
    let (n, pages, us) = all.values().fold((0, 0, 0), |s, v| (s.0 + v.0, s.1 + v.1, s.2 + v.2));
    let mut all: Vec<_> = all.into_iter().collect();
    all.sort_unstable_by_key(|(_, v)| std::cmp::Reverse(v.2));
    let top: Vec<String> = all
        .iter()
        .take(12)
        .map(|((s, e), (k, p, u))| {
            format!("{s:#x}+{:#x} {:.1}x {:.1} pages {:.2} ms", e - s, *k as f64 / frames, *p as f64 / frames, *u as f64 / 1e3 / frames)
        })
        .collect();
    tracing::info!(
        "ranges a submission's asking asks about alone, per frame: {:.1} askings of {} ranges, {:.1} pages of 64 KiB found written, \
         {:.2} ms; the costliest: {}",
        n as f64 / frames,
        all.len(),
        pages as f64 / frames,
        us as f64 / 1e3 / frames,
        top.join("; ")
    );
}

/// The submission's one asking stands no longer: its refreshes are done,
/// or title memory was written in a way the journal was not told.
pub(crate) fn ask_once_end() {
    // Renderer port #7: none standing is seen shared.
    if port_journal() && !journal().kept {
        port7_count(P7_SKIPPED, 1);
        return;
    }
    let mut j = journal_mut();
    if j.kept {
        j.kept = false;
        j.ahead.clear();
    }
}

/// We wrote title memory `[at, at + len)` while a submission's one asking
/// stands (the title's buffer copies, done at submission): its pages count
/// as written after that asking, so the refreshes that follow copy them.
pub(crate) fn wrote(at: usize, len: usize) {
    if len != 0 {
        disarm_cold_pages(at / PAGE, at.saturating_add(len).div_ceil(PAGE), true, true, false);
    }
    // Renderer port #7: with no asking standing there is nothing to note,
    // which is seen shared. (Standing, its number moves: alone, as before.)
    if port_journal() && (len == 0 || !journal().kept) {
        port7_count(P7_SKIPPED, 1);
        return;
    }
    let mut j = journal_mut();
    if !j.kept || len == 0 {
        return;
    }
    let now = next_asking();
    // What is copied from now on counts as copied after these writes (fork
    // PR 410): answers older than the writes in them made every refresh
    // until the next asking copy the pages again.
    j.ahead_asked = now;
    for page in at / PAGE..at.saturating_add(len).div_ceil(PAGE) {
        j.notes.note(page, WHOLE, now);
    }
    for (_, others) in elsewhere(at, len) {
        for other in others {
            j.notes.note(other / PAGE, WHOLE, now);
        }
    }
}

/// The blocks of `[at, at + len)` whose pages the title shows at other
/// addresses too, and there.
fn elsewhere(at: usize, len: usize) -> Vec<(usize, Vec<usize>)> {
    if !view_guard() || len == 0 {
        return Vec::new();
    }
    crate::inplace::shown_elsewhere(at / BLOCK * BLOCK, at.saturating_add(len))
}

/// One kernel asking for `pieces` (page ranges in order); by halves if it
/// fails, as a run across two reservations or into memory that is not
/// write-watched does. A piece alone is left to [`writes`]. Adds what was
/// asked to `asked` and the pages found written to `written`.
fn ask_run(pieces: &[(usize, usize, ResolvedRes)], asked: &mut Vec<(usize, usize)>, written: &mut Vec<(usize, u16)>) {
    if pieces.len() < 2 {
        return;
    }
    let first = pieces[0].0;
    let last = pieces.iter().map(|p| p.1).max().unwrap_or(first);
    if let Some(pages) = kernel_written(first, last) {
        written.extend(pages);
        asked.push((first, last));
        return;
    }
    invalidate_watched_res_pages(first, last);
    let (a, b) = pieces.split_at(pieces.len() / 2);
    ask_run(a, asked, written);
    ask_run(b, asked, written);
}

#[derive(Default)]
struct AskRunOut {
    asked: Vec<(usize, usize)>,
    written: Vec<(usize, u16)>,
    alone_asked: u64,
    alone_empty: u64,
    outcomes: Vec<ColdOutcome>,
}

/// 将含局部写脏页的监视区间 `[first, last)` 切分为脏页重置段与干净子段：
/// `>= COLD_MULTI_MIN_PAGES`（256 KiB）的干净子段允许累积冷计数，短于阈值的热页邻区一并重置。
/// 调用方须保证 `dirty_sorted` 按页号升序排列。
fn emit_partial_cold_outcomes(
    first: usize,
    last: usize,
    dirty_sorted: impl IntoIterator<Item = usize>,
    out: &mut Vec<ColdOutcome>,
) {
    let mut clean_cur = first;
    let mut dirty_run: Option<(usize, usize)> = None;
    for p in dirty_sorted {
        if p < first {
            continue;
        }
        if p >= last {
            break;
        }
        if let Some((_, dl)) = dirty_run.as_mut()
            && p <= *dl
        {
            *dl = (*dl).max(p + 1);
            continue;
        }
        if let Some((df, dl)) = dirty_run.replace((p, p + 1)) {
            if clean_cur < df {
                out.push(ColdOutcome {
                    first: clean_cur,
                    last: df,
                    empty: df - clean_cur >= COLD_MULTI_MIN_PAGES,
                    allow_small: false,
                });
            }
            out.push(ColdOutcome {
                first: df,
                last: dl,
                empty: false,
                allow_small: false,
            });
            clean_cur = dl;
        }
    }
    if let Some((df, dl)) = dirty_run {
        if clean_cur < df {
            out.push(ColdOutcome {
                first: clean_cur,
                last: df,
                empty: df - clean_cur >= COLD_MULTI_MIN_PAGES,
                allow_small: false,
            });
        }
        out.push(ColdOutcome {
            first: df,
            last: dl,
            empty: false,
            allow_small: false,
        });
        clean_cur = dl;
    }
    if clean_cur < last {
        out.push(ColdOutcome {
            first: clean_cur,
            last,
            empty: last - clean_cur >= COLD_MULTI_MIN_PAGES,
            allow_small: false,
        });
    }
}

/// 统一执行单个批次（含单区间与合并区间）的 `GetWriteWatch`；
/// 合并查询若意外失败则立即失效对应保留区缓存并二分回退至单区间，保证零漏问。
fn ask_run_unified(
    pieces: &[(usize, usize, ResolvedRes)],
    track_cold: bool,
    out: &mut AskRunOut,
) {
    if pieces.is_empty() {
        return;
    }
    if pieces.len() == 1 {
        let (first, last, res) = pieces[0];
        out.alone_asked += 1;
        #[cfg(feature = "diagnostics")]
        let asking = std::time::Instant::now();
        let found = kernel_written(first, last);
        #[cfg(feature = "diagnostics")]
        alone(first * PAGE, last * PAGE, found.as_ref().map_or(0, Vec::len), asking.elapsed());
        if let Some(pages) = found {
            let empty = pages.is_empty();
            if empty {
                out.alone_empty += 1;
            }
            if track_cold && matches!(res, ResolvedRes::Watched(_)) && last - first <= COLD_MAX_PAGES {
                if empty {
                    out.outcomes.push(ColdOutcome {
                        first,
                        last,
                        empty: true,
                        allow_small: true,
                    });
                } else if pages.is_sorted_by_key(|&(p, _)| p) {
                    emit_partial_cold_outcomes(first, last, pages.iter().map(|&(p, _)| p), &mut out.outcomes);
                } else {
                    let mut sorted: Vec<usize> = pages.iter().map(|&(p, _)| p).collect();
                    sorted.sort_unstable();
                    sorted.dedup();
                    emit_partial_cold_outcomes(first, last, sorted, &mut out.outcomes);
                }
            }
            out.written.extend(pages);
            out.asked.push((first, last));
        } else {
            invalidate_watched_res_pages(first, last);
            disarm_cold_pages(first, last, false, false, true);
        }
        return;
    }
    let first = pieces[0].0;
    let last = pieces.iter().map(|p| p.1).max().unwrap_or(first);
    if let Some(pages) = kernel_written(first, last) {
        if track_cold {
            if pages.is_empty() {
                for &(pf, pl, pr) in pieces {
                    let span = pl.saturating_sub(pf);
                    if matches!(pr, ResolvedRes::Watched(_))
                        && (COLD_MULTI_MIN_PAGES..=COLD_MAX_PAGES).contains(&span)
                    {
                        out.outcomes.push(ColdOutcome {
                            first: pf,
                            last: pl,
                            empty: true,
                            allow_small: false,
                        });
                    }
                }
            } else if pages.is_sorted_by_key(|&(p, _)| p) {
                // `GetWriteWatch` 返回地址按页升序；按双指针扫描每个 `>= 256 KiB` 切片并按脏页精细拆分。
                let mut cursor = 0usize;
                for &(pf, pl, pr) in pieces {
                    let span = pl.saturating_sub(pf);
                    if !matches!(pr, ResolvedRes::Watched(_))
                        || !(COLD_MULTI_MIN_PAGES..=COLD_MAX_PAGES).contains(&span)
                    {
                        continue;
                    }
                    while cursor < pages.len() && pages[cursor].0 < pf {
                        cursor += 1;
                    }
                    let mut end = cursor;
                    while end < pages.len() && pages[end].0 < pl {
                        end += 1;
                    }
                    if cursor == end {
                        out.outcomes.push(ColdOutcome {
                            first: pf,
                            last: pl,
                            empty: true,
                            allow_small: false,
                        });
                    } else {
                        emit_partial_cold_outcomes(
                            pf,
                            pl,
                            pages[cursor..end].iter().map(|&(p, _)| p),
                            &mut out.outcomes,
                        );
                    }
                }
            } else {
                let mut sorted: Vec<usize> = pages.iter().map(|&(p, _)| p).collect();
                sorted.sort_unstable();
                sorted.dedup();
                let mut cursor = 0usize;
                for &(pf, pl, pr) in pieces {
                    let span = pl.saturating_sub(pf);
                    if !matches!(pr, ResolvedRes::Watched(_))
                        || !(COLD_MULTI_MIN_PAGES..=COLD_MAX_PAGES).contains(&span)
                    {
                        continue;
                    }
                    while cursor < sorted.len() && sorted[cursor] < pf {
                        cursor += 1;
                    }
                    let mut end = cursor;
                    while end < sorted.len() && sorted[end] < pl {
                        end += 1;
                    }
                    if cursor == end {
                        out.outcomes.push(ColdOutcome {
                            first: pf,
                            last: pl,
                            empty: true,
                            allow_small: false,
                        });
                    } else {
                        emit_partial_cold_outcomes(
                            pf,
                            pl,
                            sorted[cursor..end].iter().copied(),
                            &mut out.outcomes,
                        );
                    }
                }
            }
        }
        out.written.extend(pages);
        out.asked.push((first, last));
        return;
    }
    invalidate_watched_res_pages(first, last);
    let (a, b) = pieces.split_at(pieces.len() / 2);
    ask_run_unified(a, track_cold, out);
    ask_run_unified(b, track_cold, out);
}

/// What [`writes`] would say of `[start, end)` from the journal alone, if
/// the range lies in one asked ahead ([`ask_ahead`], [`ask_once`]): the
/// pages written since tracking began and the asking that last found each
/// written, with the number of the asking that stands (as [`writes`] gives
/// it). `None` if the kernel would have to be asked.
pub(crate) fn asked(start: usize, end: usize) -> Option<(u64, Vec<(usize, u64)>)> {
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let j = journal();
    if j.ahead.holds(first, last) {
        return Some((j.ahead_asked, j.notes.range(first, last)));
    }
    if cold_clean_range(first, last) {
        let held = j.notes.hold(shards_of(first, last), false);
        return Some((next_asking(), held.range(first, last)));
    }
    if j.kept && !j.ahead.ranges.is_empty() && covered_by_ahead_or_cold(&j.ahead, first, last) {
        return Some((j.ahead_asked, j.notes.range(first, last)));
    }
    None
}

/// The pages of `[start, end)` (whole pages) as last written, for pages
/// written since tracking began: `(page number, asking)` in page order, and
/// this asking's number, which is higher than any in the list but those the
/// kernel just reported. `None` if the memory is not write-watched (nor,
/// with `guarded`, view memory, which is then guarded).
pub(crate) fn writes(start: usize, end: usize, guarded: bool) -> Option<(u64, Vec<(usize, u64)>)> {
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    // Asked ahead with the submission's other ranges: the journal has it.
    // (The standing number changes only with the journal held alone, so its
    // notes are all in: a part at a time will do.)
    let ahead = |j: &Journal| j.ahead.holds(first, last).then(|| (j.ahead_asked, j.notes.range(first, last)));
    let ahead_with_cold = |j: &Journal| {
        (j.kept && !j.ahead.ranges.is_empty() && covered_by_ahead_or_cold(&j.ahead, first, last))
            .then(|| (j.ahead_asked, j.notes.range(first, last)))
    };
    // A fresh number and the notes of the range, its parts held meanwhile
    // (renderer port #7, switch or not: who notes shared takes its number
    // holding the parts it notes in).
    let fresh = || {
        let j = journal();
        let held = j.notes.hold(shards_of(first, last), false);
        (next_asking(), held.range(first, last))
    };
    if let Some(known) = ahead(&journal()) {
        return Some(known);
    }
    // Read-only since an asking noted it: the bits first, then the journal.
    if guarded && published(start, end) {
        #[cfg(feature = "diagnostics")]
        {
            tally(2, 1);
            crate::faultbook::note(crate::faultbook::What::Known, first, last, 0);
        }
        return Some(fresh());
    }
    if cold_clean_range(first, last) {
        return Some(fresh());
    }
    if let Some(known) = ahead_with_cold(&journal()) {
        return Some(known);
    }
    // Renderer port #6: view memory, which the kernel would refuse, and the
    // caller does not ask the guards (textures, which then guard by a way of
    // their own): no kernel call, ~300 a frame (run guard-2).
    if !guarded && refused_as_view(start, end) {
        return None;
    }
    // Asked, and the answer noted, with the range held: nothing else asks
    // about any of it in between.
    let _range = Asking::hold(first, last);
    {
        let j = journal();
        if let Some(known) = ahead(&j).or_else(|| ahead_with_cold(&j)) {
            return Some(known);
        }
    }
    let mut guards_asked = false;
    // (View memory read-only by our hand: the kernel would refuse. With
    // renderer port #6 also view memory known as such, [`VIEWS`].)
    let protected = guarded && light() && PROTECTED.any(first, last);
    let viewed = guarded && !protected && known_views(first, last);
    if viewed {
        port6_count(P6_NOT_ASKED, 1);
    }
    let refused = protected || viewed;
    let pages = match if refused { None } else { kernel_written(first, last) } {
        Some(pages) => pages,
        None => {
            guards_asked = true;
            if !guarded {
                return None;
            }
            #[cfg(feature = "diagnostics")]
            let guarding = std::time::Instant::now();
            let mut written = guard(first * PAGE, last * PAGE).map(|pages| pages.into_iter().map(|p| (p, WHOLE)).collect::<Vec<_>>());
            if written.is_none() && viewed {
                // Not a view after all (other memory there now): forgotten as
                // one, and the kernel asked as before.
                (first..last).for_each(|block| VIEWS.clear(block));
                if let Some(pages) = kernel_written(first, last) {
                    guards_asked = false;
                    written = Some(pages);
                }
            }
            #[cfg(feature = "diagnostics")]
            {
                use crate::copystat::{C, add};
                let us = guarding.elapsed().as_micros() as u64;
                add(C::GuardUs, us);
                if written.is_some() {
                    add(C::Watches, 1);
                    add(C::WatchUs, us);
                    slow(us);
                }
            }
            written?
        }
    };
    if pages.is_empty() {
        // Nothing to note: the others may go on reading.
        let answer = fresh();
        if guards_asked && light() && !published(first * PAGE, last * PAGE) {
            // `guard()` 返回空集时若块已处于 clean/held 但尚未置位 `PUBLISHED`，在此补齐发布位，
            // 避免后续帧因位图未置位反复跌回 `Asking::hold` 与 `guard()`。
            publish_missing_range(first, last);
        }
        return Some(answer);
    }
    let answer = if port_journal() {
        // Renderer port #7: shared, the range's parts held for writing (the
        // range is held too: no other asking notes any of it meanwhile).
        let j = journal();
        let mut held = j.notes.hold(shards_of(first, last) | shards_of_pages(pages.iter().map(|p| p.0)), true);
        let now = next_asking();
        for &(page, parts) in &pages {
            held.note(page, parts, now);
        }
        port7_count(P7_SHARED_NOTES, 1);
        (now, held.range(first, last))
    } else {
        let mut j = journal_mut();
        let now = next_asking();
        for &(page, parts) in &pages {
            j.notes.note(page, parts, now);
        }
        (now, j.notes.range(first, last))
    };
    // Noted: what the guards made clean of it is known by its bits from
    // now on. (The range is still held: no other asking of any of it came
    // between.)
    if guards_asked && light() {
        publish_iter(pages.iter().map(|p| p.0));
    }
    Some(answer)
}

/// 计算 `[start, end)` 与 64 KiB 页 `page` 相交的 4 KiB 子页 16-bit 掩码。
#[inline]
fn page_parts_mask(page: usize, start: usize, end: usize) -> u16 {
    let page_start = page * PAGE;
    let a = start.max(page_start);
    let b = end.min(page_start.saturating_add(PAGE));
    if a >= b {
        return 0;
    }
    let lo = (a - page_start) / KERNEL_PAGE;
    let hi = (b - page_start).div_ceil(KERNEL_PAGE);
    let count = hi - lo;
    if count >= PARTS {
        WHOLE
    } else {
        (((1u32 << count) - 1) << lo) as u16
    }
}

/// Whether nothing of `[start, end)` was written that a copy with the notes
/// `copied` (the asking after which each page from page `base` on was taken)
/// and `ranged` (the asking after which a range that holds this one was
/// taken whole, or 0) does not hold, as [`writes`] would answer with nothing
/// asked: the submission's asking covers the range, or its blocks are known
/// by their bits. `false` if something would have to be asked.
pub(crate) fn nothing_new(start: usize, end: usize, base: usize, copied: &[u64], ranged: u64) -> bool {
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    // The bits first, then the journal, as in `writes`.
    let known = published(start, end) || cold_clean_range(first, last);
    #[cfg(feature = "diagnostics")]
    if known {
        crate::faultbook::note(crate::faultbook::What::Known, first, last, 1);
    }
    let j = journal();
    if !known && !covered_by_ahead_or_cold(&j.ahead, first, last) {
        return false;
    }
    let Some(taken) = first.checked_sub(base).and_then(|from| copied.get(from..last - base)) else {
        return false;
    };
    if ranged == 0 && !taken.iter().all(|&at| at != 0) {
        return false;
    }
    let use_parts = parts_on();
    j.notes.all_shards_clean(first, last, |shard, s_from, s_to| {
        if shard.any_pruned_stale(s_from, s_to, first, taken, ranged) {
            return false;
        }
        shard.written.range(s_from..s_to).all(|(&page, &write)| {
            let taken_at = taken[page - first].max(ranged);
            if write <= taken_at {
                return true;
            }
            if !use_parts {
                return false;
            }
            // 同 64 KiB 页被邻近对象写脏时，按 4 KiB 子页掩码精准放行无关子页，消除零字节白扫；
            // 整页覆盖（`mask == WHOLE`）已确定必含写脏子页，跳过 `parts_since` 哈希查找。
            let mask = page_parts_mask(page, start, end);
            if mask == WHOLE {
                return false;
            }
            shard.parts_since(page, taken_at) & mask == 0
        })
    })
}

impl Tracked {
    /// Takes changed pages of `[from, to)`, cut to the tracked range. A
    /// partial page stays changed so a later take can read its other bytes.
    pub(crate) fn take(&self, from: usize, to: usize) -> Vec<(usize, usize)> {
        let (from, to) = (from.max(self.start), to.min(self.end));
        if from >= to {
            return Vec::new();
        }
        let Some((_, pages)) = writes(from, to, true) else {
            return Vec::new();
        };
        let mut seen = self.seen.lock().unwrap_or_else(|e| e.into_inner());
        let mut new: Vec<(usize, u64)> = Vec::new();
        for (page, write) in pages {
            let last = seen.get(&page).copied();
            if last.is_some_and(|last| last >= write) || (page * PAGE).max(from) >= ((page + 1) * PAGE).min(to) {
                continue;
            }
            // Keep partial pages dirty: the caller has not taken the rest.
            if (page * PAGE).max(self.start) >= from
                && ((page + 1) * PAGE).min(self.end) <= to
            {
                seen.insert(page, write);
            }
            new.push((page, last.unwrap_or(0)));
        }
        // Of a page taken before, the parts written since, where they are
        // known (`VICTORY_TAKE_PARTS=0`: the page).
        let parts = if crate::toggled!("VICTORY_TAKE_PARTS") { parts_written(&new) } else { vec![WHOLE; new.len()] };
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        for (&(page, last), &parts) in new.iter().zip(&parts) {
            let mut parts = if last == 0 { WHOLE } else { parts };
            while parts != 0 {
                let first = parts.trailing_zeros() as usize;
                let past = first + (!(parts >> first)).trailing_zeros() as usize;
                parts &= if past >= PARTS { 0 } else { u16::MAX << past };
                let (start, end) = ((page * PAGE + first * KERNEL_PAGE).max(from), (page * PAGE + past.min(PARTS) * KERNEL_PAGE).min(to));
                if start >= end {
                    continue;
                }
                match ranges.last_mut() {
                    Some((_, last)) if *last == start => *last = end,
                    _ => ranges.push((start, end)),
                }
            }
        }
        ranges
    }
}

/// Guarded blocks of view memory.
const BLOCK: usize = PAGE;

/// Whether the refreshes of host copies go the light way
/// (`VICTORY_LIGHT_REFRESH=0`: as before): view memory nothing wrote since
/// it was last asked about is known by its bits ([`PUBLISHED`]), a copy
/// nothing of whose range changed is told so before any thread is woken
/// for it (`crate::host`, `Shadow::nothing_new`), and the ends of a range,
/// pages the range holds in part, are not copied again at every refresh
/// (`Shadow::copy_stale`).
///
/// A frame asked about view memory some 1,500 times, for nearly all of it
/// to hear that nothing was written, on up to seven threads at once, each
/// asking under the guards' one lock and behind [`ASKING`]'s: 94 ms a frame
/// of all threads' time (run record-1), most of it waiting.
pub(crate) fn light() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LIGHT_REFRESH").is_none_or(|v| v != "0"))
}

/// Renderer port #6 (`VICTORY_PORT_GUARD=1`, off by default; read here, and
/// A/B-able in one run with `VICTORY_AB=<s>,VICTORY_PORT_GUARD`): the guards'
/// one lock no longer makes the title's write faults, and the refreshes'
/// looks at view memory, wait for one another.
///
/// What it was (run best-1, Series S, ports 1, 2 and 5 on): some 350 write
/// faults a frame, each taking [`GUARD_LOCKS`] alone to give one block its write
/// access back, and some 220 refreshes a frame guarding view memory block by
/// block under the same lock (every `VirtualProtect` of theirs under it):
/// 450 waits for the lock, 58-62 ms a frame of all threads' time, 20 of it the
/// refreshes' (2.5-4.5 ms of the submitting thread's), the rest the title's
/// threads, mostly queued behind one another.
///
/// What it is with the switch: [`GUARD_LOCKS`] is sharded into 64 locks for readers and one
/// writer. The sets of blocks in it are of atomic words, so what changes a
/// block's state needs no lock of all of them: a block's own claim does
/// ([`BUSY`]). A fault, a refresh guarding its range and a block made known
/// by its bits ([`publish`]) take the lock shared and the claims of the
/// blocks they change, so they wait only for those who change the same
/// block (a `VirtualProtect` of it) and for the few things that still take
/// the lock alone (a mapping changed, a kernel read, memory freed, the holes
/// looked at, ...), which take no claims: holding the lock alone, nobody
/// holds one. Who waits for a claim holds no other claim, or only claims of
/// lower blocks (faults take theirs in order); who holds claims and wants
/// more only tries for them (a refresh: what it cannot claim it leaves as it
/// is, written, told so at the next asking), so no two wait for each other.
///
/// Also with the switch:
/// - view memory is not asked of the kernel, which refuses it
///   ([`VIEWS`]; ~300 refused askings a frame);
/// - the planning of a submission's refreshes is made beside the submitting
///   thread ([`port_guard_plan`]);
/// - only if asked for (`VICTORY_GUARD_HOT=<ms>`, [`hot_rest`]): a block the
///   title writes again soon after each time it was taken rests longer.
///   Measured worse (run guard-6: 45.6 -> 47.8 ms a frame): off.
pub(crate) fn port_guard() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_PORT_GUARD") {
        return on;
    }
    #[cfg(test)]
    if PORT_GUARD_IN_TEST.get() {
        return true;
    }
    // Read here: the switch of renderer port #6.
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_PORT_GUARD").is_ok_and(|v| v.trim() == "1"))
}

/// With renderer port #6: whether a submission's look at which refreshes
/// copy nothing (`Shadow::nothing_new`, before the threads are woken for the
/// others) is made on the threads beside the submitting one, as it already
/// was for more than 256 refreshes (`VICTORY_PORT_GUARD_PLAN=0`: on the
/// submitting thread, as before; A/B-able by that name).
///
/// A look walks the journal's every page ever written in the range; one
/// submission a frame spent up to 6 ms in it alone, the six threads beside it
/// idle (runs lane-1, guard-3).
pub(crate) fn port_guard_plan() -> bool {
    if !port_guard() {
        return false;
    }
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_PORT_GUARD_PLAN") {
        return on;
    }
    // Read here: renderer port #6's planning beside the submitting thread.
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PORT_GUARD_PLAN").is_none_or(|v| v != "0"))
}

#[cfg(test)]
thread_local! {
    /// [`hot_rest`] in milliseconds, for what this thread does (0: as set).
    pub(crate) static HOT_IN_TEST: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// [`port_guard`], for what this thread does.
    pub(crate) static PORT_GUARD_IN_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The blocks a thread holding [`GUARD_LOCKS`] shared is changing the state of
/// (renderer port #6, [`port_guard`]): a bit each, set by who changes it
/// ([`Claims`]).
static BUSY: Bits = Bits::new();

/// Claims of blocks ([`BUSY`]), let go when dropped. Uses an inline slot for
/// single-block claims so faults, `publish`, and 1-block guards avoid heap
/// allocations without ever re-assigning `self` (which would trigger `Drop`).
struct Claims {
    first: Option<usize>,
    rest: Vec<usize>,
}

impl Claims {
    /// Claims a single block without heap allocation.
    fn wait_one(block: usize) -> Claims {
        let mut tries = 0u32;
        let mut spun = 0u64;
        while !BUSY.try_set(block) {
            tries += 1;
            spun += 1;
            if tries < 64 {
                std::hint::spin_loop();
            } else {
                // Another thread's `VirtualProtect` of the block.
                std::thread::yield_now();
            }
        }
        if spun != 0 {
            port6_count(P6_CLAIM_SPINS, spun);
        }
        Claims { first: Some(block), rest: Vec::new() }
    }

    /// The claims of `blocks` (in order, each once), waited for one after
    /// the other: who waits holds only claims of lower blocks.
    fn wait_for(blocks: &[usize]) -> Claims {
        if let &[block] = blocks {
            return Self::wait_one(block);
        }
        debug_assert!(blocks.windows(2).all(|w| w[0] < w[1]));
        let mut spun = 0u64;
        for &block in blocks {
            let mut tries = 0u32;
            while !BUSY.try_set(block) {
                tries += 1;
                spun += 1;
                if tries < 64 {
                    std::hint::spin_loop();
                } else {
                    // Another thread's `VirtualProtect` of the block.
                    std::thread::yield_now();
                }
            }
        }
        if spun != 0 {
            port6_count(P6_CLAIM_SPINS, spun);
        }
        Claims { first: None, rest: blocks.to_vec() }
    }

    /// 获取已排序去重 `Vec<usize>` 的块声明（免二次拷贝）。
    fn wait_vec(blocks: Vec<usize>) -> Claims {
        if blocks.is_empty() {
            return Claims::none();
        }
        if blocks.len() == 1 {
            return Self::wait_one(blocks[0]);
        }
        debug_assert!(blocks.windows(2).all(|w| w[0] < w[1]));
        let mut spun = 0u64;
        for &block in &blocks {
            let mut tries = 0u32;
            while !BUSY.try_set(block) {
                tries += 1;
                spun += 1;
                if tries < 64 {
                    std::hint::spin_loop();
                } else {
                    std::thread::yield_now();
                }
            }
        }
        if spun != 0 {
            port6_count(P6_CLAIM_SPINS, spun);
        }
        Claims { first: None, rest: blocks }
    }

    /// 针对有序 `Claims`（由 `wait_one`/`wait_for`/`wait_vec` 构造）的二分包含判定。
    #[inline]
    fn contains_sorted(&self, block: usize) -> bool {
        self.first == Some(block) || self.rest.binary_search(&block).is_ok()
    }

    /// The claim of `block` if it is free; nothing waited for.
    fn try_one(&mut self, block: usize) -> bool {
        let got = BUSY.try_set(block);
        if got {
            if self.first.is_none() && self.rest.is_empty() {
                self.first = Some(block);
            } else {
                self.rest.push(block);
            }
        } else {
            port6_count(P6_CLAIMS_MISSED, 1);
        }
        got
    }

    /// 立即释放已取得的单个块 `claim`（用于 Dekker 二次核验命中 `LEFT_ALONE` 时立刻撤回）。
    fn release_one(&mut self, block: usize) {
        if self.first == Some(block) {
            self.first = None;
            BUSY.clear(block);
        } else if let Some(pos) = self.rest.iter().rposition(|&b| b == block) {
            self.rest.swap_remove(pos);
            BUSY.clear(block);
        }
    }

    fn none() -> Claims {
        Claims { first: None, rest: Vec::new() }
    }

    fn holds(&self, block: usize) -> bool {
        self.first == Some(block) || self.rest.contains(&block)
    }
}

impl Drop for Claims {
    fn drop(&mut self) {
        if let Some(block) = self.first {
            BUSY.clear(block);
        }
        for &block in &self.rest {
            BUSY.clear(block);
        }
    }
}

/// 跨分片别名保护的单块临时 `BUSY` 声明；须声明在跨分片锁之后，按 LIFO 先清 `BUSY` 再放分片锁。
struct ScopedClaim(usize);

impl Drop for ScopedClaim {
    fn drop(&mut self) {
        BUSY.clear(self.0);
    }
}

/// Renderer port #6's counts since the last line: faults opened under the
/// shared lock; nanoseconds they waited for the lock; refreshes' guards
/// done shared; blocks a refresh could not claim (left written); spins for
/// claims; blocks rested longer for being hot; kernel askings left out for
/// view memory; blocks found hot.
static PORT6: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];
const P6_FAULTS: usize = 0;
const P6_FAULT_WAIT_NS: usize = 1;
const P6_GUARDS: usize = 2;
const P6_CLAIMS_MISSED: usize = 3;
const P6_CLAIM_SPINS: usize = 4;
const P6_RESTED_HOT: usize = 5;
const P6_NOT_ASKED: usize = 6;
const P6_HOT: usize = 7;

fn port6_count(what: usize, n: u64) {
    PORT6[what].fetch_add(n, std::sync::atomic::Ordering::Relaxed);
}

/// Renderer port #6's line of the frame lines, per frame.
pub(crate) fn port_guard_line(frames: f64) {
    let n: Vec<f64> = PORT6.iter().map(|c| c.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames).collect();
    if !port_guard() && n.iter().all(|&v| v == 0.0) {
        return;
    }
    tracing::info!(
        "renderer port 6 (VICTORY_PORT_GUARD=1) per frame: faults opened under the shared lock {:.1} ({:.2} ms waiting for it), \
         refreshes' guards done shared {:.1}, blocks left written for want of their claim {:.1}, spins for claims {:.0}; \
         blocks found hot {:.1}, rests longer for it {:.1} (VICTORY_GUARD_HOT); kernel askings left out for view memory {:.1}",
        n[P6_FAULTS],
        n[P6_FAULT_WAIT_NS] / 1e6,
        n[P6_GUARDS],
        n[P6_CLAIMS_MISSED],
        n[P6_CLAIM_SPINS],
        n[P6_HOT],
        n[P6_RESTED_HOT],
        n[P6_NOT_ASKED],
    );
}

/// The blocks known to be view memory (renderer port #6): guarded by us
/// once, or found a view by [`guard`]. The kernel refuses to ask about them
/// (its write watch is not kept for views), and with the switch such a
/// range goes to the guards at once. Forgotten when the memory is unmapped
/// or freed; a block wrongly here is only looked at by the guards, which
/// find it no view ([`is_view`]) and say the range is not watched.
static VIEWS: Bits = Bits::new();

/// Whether a block of `[first, last)` is known view memory and the kernel
/// need not be asked ([`VIEWS`]).
fn known_views(first: usize, last: usize) -> bool {
    port_guard() && light() && VIEWS.any(first, last)
}

/// A bit per block of the address space, in pieces made when first needed
/// and never let go.
struct Bits([std::sync::atomic::AtomicPtr<BitsPiece>; Bits::PIECES]);

/// The bits of 4 GiB.
type BitsPiece = [std::sync::atomic::AtomicU64; Bits::WORDS];

impl Bits {
    const WORDS: usize = 1 << 10;
    /// 128 TiB, what a process has.
    const PIECES: usize = 1 << 15;

    const fn new() -> Bits {
        Bits([const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; Bits::PIECES])
    }

    fn piece(&self, word: usize) -> Option<&BitsPiece> {
        let piece = self.0.get(word / Bits::WORDS)?.load(std::sync::atomic::Ordering::Acquire);
        // SAFETY: null, or a piece made by `set`, which is never freed.
        unsafe { piece.as_ref() }
    }

    fn set(&self, block: usize) {
        use std::sync::atomic::Ordering::{AcqRel, Acquire, SeqCst};
        let word = block / 64;
        let Some(place) = self.0.get(word / Bits::WORDS) else {
            return;
        };
        if place.load(Acquire).is_null() {
            let piece: Box<BitsPiece> = Box::new([const { std::sync::atomic::AtomicU64::new(0) }; Bits::WORDS]);
            let piece = Box::into_raw(piece);
            if place.compare_exchange(std::ptr::null_mut(), piece, AcqRel, Acquire).is_err() {
                // SAFETY: made just now, and another thread's is there.
                drop(unsafe { Box::from_raw(piece) });
            }
        }
        if let Some(piece) = self.piece(word) {
            piece[word % Bits::WORDS].fetch_or(1 << (block % 64), SeqCst);
        }
    }

    /// Sets it if it was not set: whether it was not.
    fn try_set(&self, block: usize) -> bool {
        self.set_was(block) == Some(false)
    }

    /// Sets it; whether it was set before (`None`: out of the address space).
    fn set_was(&self, block: usize) -> Option<bool> {
        use std::sync::atomic::Ordering::{AcqRel, Acquire, SeqCst};
        let word = block / 64;
        let place = self.0.get(word / Bits::WORDS)?;
        if place.load(Acquire).is_null() {
            let piece: Box<BitsPiece> = Box::new([const { std::sync::atomic::AtomicU64::new(0) }; Bits::WORDS]);
            let piece = Box::into_raw(piece);
            if place.compare_exchange(std::ptr::null_mut(), piece, AcqRel, Acquire).is_err() {
                // SAFETY: made just now, and another thread's is there.
                drop(unsafe { Box::from_raw(piece) });
            }
        }
        let bit = 1 << (block % 64);
        self.piece(word).map(|piece| piece[word % Bits::WORDS].fetch_or(bit, SeqCst) & bit != 0)
    }

    /// Whether it was set; it is not now.
    fn clear_was(&self, block: usize) -> bool {
        let word = block / 64;
        let bit = 1 << (block % 64);
        self.piece(word)
            .is_some_and(|piece| piece[word % Bits::WORDS].fetch_and(!bit, std::sync::atomic::Ordering::SeqCst) & bit != 0)
    }

    /// Those set of `[first, last)`, in order (`last` at most the address
    /// space's end).
    fn set_in(&self, first: usize, last: usize) -> impl Iterator<Item = usize> + '_ {
        let last = last.min(Bits::PIECES * Bits::WORDS * 64).max(first);
        let mut word = first / 64;
        let end = last.div_ceil(64);
        let mut bits = 0u64;
        std::iter::from_fn(move || {
            loop {
                if bits != 0 {
                    let bit = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    return Some((word - 1) * 64 + bit);
                }
                if word >= end {
                    return None;
                }
                match self.piece(word) {
                    Some(piece) => {
                        bits = piece[word % Bits::WORDS].load(std::sync::atomic::Ordering::SeqCst) & in_word(word * 64, first, last);
                        word += 1;
                    }
                    None => word = (word / Bits::WORDS + 1) * Bits::WORDS,
                }
            }
        })
    }

    /// How many are set.
    #[cfg(test)]
    fn count(&self) -> usize {
        self.0
            .iter()
            .filter_map(|p| {
                // SAFETY: null, or a piece made by `set`, which is never freed.
                unsafe { p.load(std::sync::atomic::Ordering::Acquire).as_ref() }
            })
            .map(|piece| piece.iter().map(|w| w.load(std::sync::atomic::Ordering::SeqCst).count_ones() as usize).sum::<usize>())
            .sum()
    }

    /// Sixty-four of them.
    fn word(&self, word: usize) -> u64 {
        self.piece(word).map_or(0, |piece| piece[word % Bits::WORDS].load(std::sync::atomic::Ordering::SeqCst))
    }

    /// Whether it was set, and is no more.
    fn take(&self, block: usize) -> bool {
        self.any(block, block + 1) && {
            let (word, bit) = (block / 64, 1 << (block % 64));
            self.piece(word)
                .is_some_and(|piece| piece[word % Bits::WORDS].fetch_and(!bit, std::sync::atomic::Ordering::SeqCst) & bit != 0)
        }
    }

    fn clear(&self, block: usize) {
        let word = block / 64;
        if let Some(piece) = self.piece(word) {
            // Ahead of the protection's change, and seen by whoever the
            // writer tells of its write.
            piece[word % Bits::WORDS].fetch_and(!(1 << (block % 64)), std::sync::atomic::Ordering::SeqCst);
        }
    }

    /// 按 64 位字粒度批量置位 `[first, last)`。
    fn set_range(&self, first: usize, last: usize) {
        use std::sync::atomic::Ordering::{AcqRel, Acquire, SeqCst};
        let last = last.min(Bits::PIECES * Bits::WORDS * 64);
        let mut block = first;
        while block < last {
            let word = block / 64;
            let piece_idx = word / Bits::WORDS;
            let Some(place) = self.0.get(piece_idx) else {
                return;
            };
            let mut piece = place.load(Acquire);
            if piece.is_null() {
                let made: Box<BitsPiece> = Box::new([const { std::sync::atomic::AtomicU64::new(0) }; Bits::WORDS]);
                let made = Box::into_raw(made);
                piece = match place.compare_exchange(std::ptr::null_mut(), made, AcqRel, Acquire) {
                    Ok(_) => made,
                    Err(there) => {
                        // SAFETY: made just now, and another thread's is there.
                        drop(unsafe { Box::from_raw(made) });
                        there
                    }
                };
            }
            // SAFETY: non-null piece made via `Box::into_raw`, never freed.
            let words = unsafe { &*piece };
            let piece_end = ((piece_idx + 1) * Bits::WORDS * 64).min(last);
            while block < piece_end {
                let w = block / 64;
                let until = ((w + 1) * 64).min(piece_end);
                let mask = (u64::MAX >> (64 - (until - block))) << (block % 64);
                words[w % Bits::WORDS].fetch_or(mask, SeqCst);
                block = until;
            }
        }
    }

    /// 按 64 位字粒度批量清除 `[first, last)`；未分配的分片直接跳过。
    fn clear_range(&self, first: usize, last: usize) {
        use std::sync::atomic::Ordering::{Acquire, SeqCst};
        let last = last.min(Bits::PIECES * Bits::WORDS * 64);
        let mut block = first;
        while block < last {
            let word = block / 64;
            let piece_idx = word / Bits::WORDS;
            let piece_end = ((piece_idx + 1) * Bits::WORDS * 64).min(last);
            let Some(words) = self.piece(word) else {
                block = piece_end;
                continue;
            };
            while block < piece_end {
                let w = block / 64;
                let until = ((w + 1) * 64).min(piece_end);
                let mask = (u64::MAX >> (64 - (until - block))) << (block % 64);
                let slot = &words[w % Bits::WORDS];
                if slot.load(Acquire) & mask != 0 {
                    slot.fetch_and(!mask, SeqCst);
                }
                block = until;
            }
        }
    }

    /// Whether a bit of `[first, last)` is set.
    fn any(&self, first: usize, last: usize) -> bool {
        let last = last.min(Bits::PIECES * Bits::WORDS * 64).max(first);
        let mut block = first;
        while block < last {
            let word = block / 64;
            let until = ((word + 1) * 64).min(last);
            let mask = (u64::MAX >> (64 - (until - block))) << (block % 64);
            match self.piece(word) {
                Some(piece) => {
                    if piece[word % Bits::WORDS].load(std::sync::atomic::Ordering::SeqCst) & mask != 0 {
                        return true;
                    }
                    block = until;
                }
                // None of the piece's.
                None => block = (word / Bits::WORDS + 1) * Bits::WORDS * 64,
            }
        }
        false
    }

    /// Whether the bits of all of `[first, last)` are set (not so of none).
    fn all(&self, first: usize, last: usize) -> bool {
        let mut block = first;
        while block < last {
            let word = block / 64;
            let until = ((word + 1) * 64).min(last);
            let mask = (u64::MAX >> (64 - (until - block))) << (block % 64);
            let Some(piece) = self.piece(word) else {
                return false;
            };
            if piece[word % Bits::WORDS].load(std::sync::atomic::Ordering::Acquire) & mask != mask {
                return false;
            }
            block = until;
        }
        first < last
    }
}

/// The blocks that are read-only by our hand, not written since, and of
/// which the journal holds every write from before that: for those, what
/// [`writes`] answers is in the journal, and neither the kernel, nor the
/// guards' lock, nor [`ASKING`] need be asked.
///
/// Why that is so: a block's bit is set under the guards' lock while the
/// block is clean, by the asking that made it clean, after that asking noted
/// in the journal what it found ([`publish`]). It is cleared under the same
/// lock, before the block becomes writable again ([`open`]) or is forgotten
/// ([`title_memory_remapped`]). So while the bit is set nothing can have
/// written the block through this address, and who sees the bit and looks
/// at the journal after that finds every earlier write in it. A write that
/// comes while the bit is looked at is no different from one that comes just
/// after an asking: the next asking finds the block open.
///
/// So too for the blocks of placeholders that were copied as zeros
/// (`GuardsState::held`): nothing can be there before the runtime maps it, and
/// it tells of that ([`title_memory_remapped`]) before the title is.
static PUBLISHED: Bits = Bits::new();

/// The blocks read-only by our hand, or about to be: set under the guards'
/// lock ahead of the protection, cleared under it when the block is open
/// again. Who finds none set has no guard to open and need not wait for the
/// lock ([`writing`]): some 700 pieces a frame are landed in memory that is
/// no view.
static PROTECTED: Bits = Bits::new();

/// The blocks the title's bytes were put in beside their guards
/// ([`put_beside`]) and that no asking has told as written since. Such a
/// block is as it was else: read-only, clean, and an asking that finds its
/// bit here takes the bit and tells it as written.
///
/// The bit is set when the bytes are in, at every view of the page, and
/// [`PUBLISHED`]'s is cleared after that. So an asking either finds the bit
/// or came before the title's thread went on from its write; and who takes
/// the bit reads the bytes after.
static BESIDE: Bits = Bits::new();

/// How much was put into a block beside its guard since it was last told as
/// written (`crate::titlewrite::MOST`), by a few bits of its number.
static PUT: [std::sync::atomic::AtomicU32; 1 << 13] = [const { std::sync::atomic::AtomicU32::new(0) }; 1 << 13];

fn put_count(block: usize) -> &'static std::sync::atomic::AtomicU32 {
    &PUT[block % PUT.len()]
}

/// Whether [`put_beside`] put it there.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Beside {
    Done,
    /// The block has had its share.
    Full,
    /// Not guarded, or there is no other way to its page, or the runtime is
    /// changing a mapping.
    Cannot,
}

/// Whether a block of `[at, at + len)` is (or is about to be) read-only by
/// our hand. `len` is not 0.
#[inline]
pub(crate) fn guards_any(at: usize, len: usize) -> bool {
    PROTECTED.any(at / BLOCK, (at.saturating_add(len) - 1) / BLOCK + 1)
}

/// The title's bytes for a guarded block, put in by `put` at our own view of
/// the same page: it is given what to add to an address of the block (as by
/// `wrapping_add`). `weight`: how much of the block's share it is.
pub(crate) fn put_beside(block: usize, weight: u32, put: impl FnOnce(usize)) -> Beside {
    use std::sync::atomic::Ordering::Relaxed;
    if !light() || !view_guard() || !PROTECTED.any(block, block + 1) {
        return Beside::Cannot;
    }
    let count = put_count(block);
    if count.load(Relaxed) + weight > crate::titlewrite::MOST {
        return Beside::Full;
    }
    // No mapping changes until all is told: a view of the page that came
    // after the look at them would not be.
    let Some(_reading) = title_memory_reading_now() else {
        return Beside::Cannot;
    };
    let Some((page, shown)) = crate::inplace::beside_page(block * BLOCK) else {
        return Beside::Cannot;
    };
    put(page.wrapping_sub(block * BLOCK));
    count.fetch_add(weight, Relaxed);
    for view in shown.iter().filter(|&&view| view != 0) {
        BESIDE.set(view / BLOCK);
    }
    for view in shown.iter().filter(|&&view| view != 0) {
        PUBLISHED.clear(view / BLOCK);
    }
    Beside::Done
}

/// A faulting store of the title's leaves `block` as it is: whether it may be
/// left out (until that has been so often, since the block was taken, that
/// the faults cost more than opening it).
pub(crate) fn nothing_put(block: usize) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let count = put_count(block);
    count.load(Relaxed) < crate::titlewrite::MOST && count.fetch_add(1, Relaxed) < crate::titlewrite::MOST
}

/// The title is about to write block by block around `at`: as by a fault.
pub(crate) fn opened_for_writing(at: usize) {
    open_faulted(at);
}

/// Opens the guarded block at `at` for a write of the title's that faulted
/// there (or is about to be made), and notes it opened: how many blocks were
/// opened (0: it was not guarded, or another thread opened it first), and how
/// long the guards' lock was waited for.
///
/// With renderer port #6 the lock is taken shared and the claims of the block
/// and of its page's other views are waited for, in order: the block's state
/// is changed by nobody else meanwhile, and other faults go on beside this.
fn open_faulted(at: usize) -> (usize, std::time::Duration) {
    let block = at / BLOCK;
    if !port_guard() {
        let mut mask = 1u64 << guard_shard_of(block);
        let mut waited = std::time::Duration::ZERO;
        loop {
            let step = std::time::Instant::now();
            let locks = GUARD_LOCKS.write_mask(mask);
            waited += step.elapsed();
            if !GUARDS_STATE.protected.contains(block) {
                return (0, waited);
            }
            let given = if GUARDS_STATE.aliased.contains(block) {
                let mut now: Vec<usize> = crate::inplace::pages_of(block * BLOCK).into_iter().map(|p| p / BLOCK).collect();
                now.push(block);
                now.sort_unstable();
                now.dedup();
                let need_mask = mask | guard_shards_of_blocks(&now);
                if need_mask != mask {
                    drop(locks);
                    mask = need_mask;
                    continue;
                }
                Some(now)
            } else {
                None
            };
            let opened = open_given(&GUARDS_STATE, at, at + 1, given.as_deref(), mask);
            if opened != 0 {
                GUARDS_STATE.opened(block);
            }
            return (opened, waited);
        }
    }
    let mut mask = 1u64 << guard_shard_of(block);
    let mut views: Option<Vec<usize>> = None;
    let mut waited = std::time::Duration::ZERO;
    loop {
        let step = std::time::Instant::now();
        let locks = GUARD_LOCKS.read_mask(mask);
        let step_wait = step.elapsed();
        waited += step_wait;
        port6_count(P6_FAULT_WAIT_NS, step_wait.as_nanos() as u64);
        let claims = match &views {
            None => Claims::wait_one(block),
            Some(v) => Claims::wait_for(v),
        };
        if !GUARDS_STATE.protected.contains(block) {
            return (0, waited);
        }
        let given = if GUARDS_STATE.aliased.contains(block) {
            // (The views as the table has them now, as `open` looks them up;
            // a view mapped after this opens what is guarded of the page
            // again: `views_mapped_batch`.)
            let mut now: Vec<usize> = crate::inplace::pages_of(block * BLOCK).into_iter().map(|p| p / BLOCK).collect();
            now.push(block);
            now.sort_unstable();
            now.dedup();
            let need_mask = mask | guard_shards_of_blocks(&now);
            let missing = match &views {
                None => now.iter().any(|&b| b != block),
                Some(v) => now.iter().any(|b| v.binary_search(b).is_err()),
            };
            if need_mask != mask || missing {
                // 跨分片别名：严格先释 `BUSY` 再释分片锁，随后按 `0..64` 升序重取扩展后的分片与块声明。
                drop(claims);
                drop(locks);
                mask = need_mask;
                views = Some(now);
                continue;
            }
            Some(now)
        } else {
            None
        };
        let opened = open_given(&GUARDS_STATE, at, at + 1, given.as_deref(), mask);
        if opened != 0 {
            GUARDS_STATE.opened(block);
            port6_count(P6_FAULTS, 1);
        }
        return (opened, waited);
    }
}

/// An asking made blocks of `pages` clean and noted them in the journal.
fn publish_iter(pages: impl IntoIterator<Item = usize>) {
    // 逐分片持读锁并无条件取单块 `BUSY` 声明：消除混合 A/B 模式下与 `open_faulted` 的发布竞态。
    let mut cached: Option<(usize, std::sync::RwLockReadGuard<'static, ()>)> = None;
    for page in pages {
        let shard = guard_shard_of(page);
        if cached.as_ref().is_none_or(|(s, _)| *s != shard) {
            drop(cached.take());
            cached = Some((shard, GUARD_LOCKS.read_one(shard)));
        }
        let _claim = Claims::wait_one(page);
        if GUARDS_STATE.clean.contains(page) || GUARDS_STATE.held.contains(page) {
            PUBLISHED.set(page);
            if BESIDE.any(page, page + 1) {
                PUBLISHED.clear(page);
            }
        }
    }
}

#[allow(dead_code)]
fn publish(pages: &[usize]) {
    publish_iter(pages.iter().copied());
}

/// 按 16 MiB 条带与 64 块位图补齐 `[first, last)` 中已 `clean`/`held` 却尚未置位 `PUBLISHED` 的块，
/// 无待发布块的条带零锁跳过，避免大范围重复争抢分片锁与单块 `Claims`。
fn publish_missing_range(first: usize, last: usize) {
    if first >= last {
        return;
    }
    let a = first >> GUARD_SHARD_SHIFT;
    let b = (last - 1) >> GUARD_SHARD_SHIFT;
    for stripe in a..=b {
        let s_from = first.max(stripe << GUARD_SHARD_SHIFT);
        let s_to = last.min((stripe + 1) << GUARD_SHARD_SHIFT);
        let mut any_ready = false;
        for word in s_from / 64..s_to.div_ceil(64) {
            let mask = in_word(word * 64, s_from, s_to);
            let ready = (GUARDS_STATE.clean.word(word) | GUARDS_STATE.held.word(word))
                & !PUBLISHED.word(word)
                & !BESIDE.word(word)
                & mask;
            if ready != 0 {
                any_ready = true;
                break;
            }
        }
        if !any_ready {
            continue;
        }
        let _lock = GUARD_LOCKS.read_one(guard_shard_of_stripe(stripe));
        for word in s_from / 64..s_to.div_ceil(64) {
            let mask = in_word(word * 64, s_from, s_to);
            let ready = (GUARDS_STATE.clean.word(word) | GUARDS_STATE.held.word(word))
                & !PUBLISHED.word(word)
                & !BESIDE.word(word)
                & mask;
            if ready == 0 {
                continue;
            }
            for bit in BitsOf(ready) {
                let page = word * 64 + bit;
                let _claim = Claims::wait_one(page);
                if GUARDS_STATE.clean.contains(page) || GUARDS_STATE.held.contains(page) {
                    PUBLISHED.set(page);
                    if BESIDE.any(page, page + 1) {
                        PUBLISHED.clear(page);
                    }
                }
            }
        }
    }
}

/// Whether placeholders are known for what they are (`VICTORY_KNOWN_HOLES=0`:
/// every hole is looked at at every asking, as before).
///
/// Most ranges asked about have holes, reservations the title maps its pages
/// into as it streams (231,000 regions, 1,125 of a frame's 1,530 asked view
/// ranges, run next1-1). Such a range was never known whole: each asking put
/// a question to Windows for each of its holes, under the guards' lock, and
/// 111 ms a frame of all threads' time went into waiting for that lock.
fn known_holes() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_KNOWN_HOLES").is_none_or(|v| v != "0") && light())
}

/// Whether `block` lies in a placeholder: a reservation in which pages come
/// to be only by mapping a view (or an allocation) in its place, which an
/// ordinary commit cannot do.
fn placeholder(block: usize) -> bool {
    /// `MEMORY_REGION_INFORMATION` (ntddk).
    #[repr(C)]
    #[derive(Default)]
    struct Region {
        allocation_base: usize,
        allocation_protect: u32,
        region_type: u32,
        region_size: usize,
        commit_size: usize,
        partition_id: usize,
        node_preference: usize,
    }
    #[link(name = "ntdll", kind = "raw-dylib")]
    unsafe extern "system" {
        fn NtQueryVirtualMemory(
            process: *mut std::ffi::c_void,
            at: *const std::ffi::c_void,
            class: u32,
            out: *mut std::ffi::c_void,
            len: usize,
            returned: *mut usize,
        ) -> i32;
    }
    // (Class 3 answers with the kind of memory in that word, not the flags.)
    const MEMORY_REGION_INFORMATION_EX: u32 = 7;
    const PLACEHOLDER_RESERVATION: u32 = 1 << 8;
    let mut region = Region::default();
    // SAFETY: the answer's room and its size.
    let status = unsafe {
        NtQueryVirtualMemory(
            windows_sys::Win32::System::Threading::GetCurrentProcess(),
            (block * BLOCK) as *const _,
            MEMORY_REGION_INFORMATION_EX,
            (&raw mut region).cast(),
            size_of::<Region>(),
            std::ptr::null_mut(),
        )
    };
    status >= 0 && region.region_type & PLACEHOLDER_RESERVATION != 0
}

/// The runtime gave the title memory at `[at, at + len)`, allocated or
/// committed: what was known of holes there is asked again.
pub fn title_memory_allocated(at: usize, len: usize) {
    invalidate_watched_res(at, len);
    if len != 0 {
        disarm_cold_pages(at / PAGE, at.saturating_add(len).div_ceil(PAGE), true, false, true);
    }
    forget_holes(at, len);
    if len == 0 || !known_holes() {
        return;
    }
    let (first, last) = (at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
    if first >= last {
        return;
    }
    let _ = with_guards_access(&[(first, last)], SCAN_ALLOCATED, false, true, false, |access| {
        match access {
            GuardAccess::Shared(targets, _) => {
                for block in targets {
                    GUARDS_STATE.held.remove(block);
                    PUBLISHED.clear(block);
                }
            }
            GuardAccess::Exclusive(_) => {
                let blocks: Vec<usize> = GUARDS_STATE.held.range(first..last).collect();
                for block in blocks {
                    GUARDS_STATE.held.remove(block);
                    PUBLISHED.clear(block);
                }
            }
        }
    });
}

/// [`look_at_holes`] 跨帧续扫游标（64 KiB 块号）。
static LOOK_AT_HOLES_FROM: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[cfg(test)]
thread_local! {
    /// 供单测统计本线程 `look_at_holes()` 实际发出的 `VirtualQuery` 次数。
    static TEST_LOOK_AT_HOLES_QUERIES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// 按单帧 `VirtualQuery` 上限扫描 `blocks`，返回 `(已填充块列表, 下帧续扫游标, 实际查询次数)`；
/// 达到上限立即在当前未查块停止并返回该块作为下次起点，保证零跳漏。
fn scan_holes_step(
    blocks: &[usize],
    reached_end: bool,
    max_queries: usize,
    mut uncommitted: impl FnMut(usize) -> usize,
) -> (Vec<usize>, usize, usize) {
    let mut until = 0usize;
    let mut queries = 0usize;
    let mut next_from: Option<usize> = None;
    let mut filled: Vec<usize> = Vec::new();
    for &block in blocks {
        if block >= until {
            if queries >= max_queries {
                // 达到单帧 `VirtualQuery` 上限：下帧直接从当前未查块续扫，零跳漏。
                next_from = Some(block);
                break;
            }
            queries += 1;
            until = uncommitted(block);
        }
        if block >= until {
            filled.push(block);
        }
    }
    let store_from = match next_from {
        Some(resume) => resume,
        None if reached_end => 0,
        None => blocks.last().map_or(0, |b| b.saturating_add(1)),
    };
    (filled, store_from, queries)
}

/// Once a frame: a hundredth of the known holes are looked at, in case one
/// was filled with nobody telling ([`title_memory_allocated`],
/// [`title_memory_remapped`]), which no title we know does.
pub(crate) fn look_at_holes() {
    const PARTS: usize = 100;
    const MAX_QUERIES_PER_FRAME: usize = 16;
    const MAX_BLOCKS_PER_PASS: usize = 4096;
    if !known_holes() {
        return;
    }
    let (blocks, reached_end) = {
        let total = GUARDS_STATE.held.len();
        if total == 0 {
            LOOK_AT_HOLES_FROM.store(0, std::sync::atomic::Ordering::Relaxed);
            return;
        }
        let from = LOOK_AT_HOLES_FROM.load(std::sync::atomic::Ordering::Relaxed);
        let take = (total / PARTS + 1).min(MAX_BLOCKS_PER_PASS);
        let mut part: Vec<usize> = GUARDS_STATE.held.range(from..).take(take).collect();
        if part.is_empty() && from != 0 {
            part = GUARDS_STATE.held.range(0..).take(take).collect();
        }
        let reached_end = part.len() < take;
        (part, reached_end)
    };
    if blocks.is_empty() {
        LOOK_AT_HOLES_FROM.store(0, std::sync::atomic::Ordering::Relaxed);
        return;
    }
    let (mut filled, store_from, queries) = scan_holes_step(&blocks, reached_end, MAX_QUERIES_PER_FRAME, uncommitted_end);
    #[cfg(test)]
    TEST_LOOK_AT_HOLES_QUERIES.with(|c| c.set(c.get() + queries as u64));
    #[cfg(not(test))]
    let _ = queries;
    LOOK_AT_HOLES_FROM.store(store_from, std::sync::atomic::Ordering::Relaxed);
    if !filled.is_empty() {
        filled.sort_unstable();
        filled.dedup();
        let mask = guard_shards_of_blocks(&filled);
        let mut removed_any = None;
        if port_guard() && filled.len() <= SHARED_CLAIM_LIMIT {
            let _locks = GUARD_LOCKS.read_mask(mask);
            let _claims = Claims::wait_for(&filled);
            for block in filled {
                if GUARDS_STATE.held.remove(block) {
                    PUBLISHED.clear(block);
                    removed_any.get_or_insert(block);
                }
            }
        } else {
            let _locks = GUARD_LOCKS.write_mask(mask);
            for block in filled {
                if GUARDS_STATE.held.remove(block) {
                    PUBLISHED.clear(block);
                    removed_any.get_or_insert(block);
                }
            }
        }
        if let Some(block) = removed_any {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                tracing::warn!(
                    address = format_args!("{:#x}", block * BLOCK),
                    "a placeholder of the title's was filled with nobody telling (VICTORY_KNOWN_HOLES=0 asks every time)"
                );
            });
        }
    }
}

/// Whether a block of `[start, end)` is view memory read-only by our hand:
/// the kernel keeps no written pages of it and would refuse an asking.
pub(crate) fn guarded(start: usize, end: usize) -> bool {
    PROTECTED.any(start / BLOCK, end.div_ceil(BLOCK))
}

/// Whether nothing of `[start, end)` can have been written since an asking
/// noted it in the journal ([`PUBLISHED`]).
fn published(start: usize, end: usize) -> bool {
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    // (In this order: who puts something in beside a guard sets the one bit,
    // then clears the other, which an asking that is publishing the block may
    // just be setting.)
    light() && PUBLISHED.all(first, last) && !BESIDE.any(first, last)
}

/// Since the last frame line: what asking about title memory was. Kernel
/// askings and the KiB they walked; view ranges answered by their bits, by
/// the guards whole clean, and block by block; blocks made read-only; blocks
/// opened by ourselves; nanoseconds waiting for the guards' lock and
/// nanoseconds of changing protections (all threads); questions to Windows
/// about holes; kernel askings refused; nanoseconds in kernel askings; the
/// 4 KiB pages they found written.
#[cfg(feature = "diagnostics")]
static ASKS: [std::sync::atomic::AtomicU64; 13] = [const { std::sync::atomic::AtomicU64::new(0) }; 13];

#[cfg(feature = "diagnostics")]
fn tally(what: usize, n: u64) {
    ASKS[what].fetch_add(n, std::sync::atomic::Ordering::Relaxed);
}

/// [`ASKS`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn asks() -> [u64; 13] {
    std::array::from_fn(|i| ASKS[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// A set of blocks, a bit each: a fault, or a look at a range of thousands of
/// blocks, is a few words of it and no walk through a tree of every guarded
/// block there is. Of atomic words (renderer port #6): a thread holding
/// [`GUARD_LOCKS`] shared changes the bits of the blocks it holds the claims of
/// ([`BUSY`]), while others read and change other blocks' bits of the same
/// words. Who holds the lock alone sees and changes them as before.
struct Blocks(Bits);

impl Blocks {
    /// The blocks of 4 GiB (a piece of [`Bits`]).
    #[cfg(test)]
    const IN_PIECE: usize = Bits::WORDS * 64;

    const fn new() -> Blocks {
        Blocks(Bits::new())
    }

    fn word(&self, word: usize) -> u64 {
        self.0.word(word)
    }

    fn contains(&self, block: usize) -> bool {
        self.word(block / 64) >> (block % 64) & 1 != 0
    }

    /// Whether it was not there.
    fn insert(&self, block: usize) -> bool {
        self.0.set_was(block) == Some(false)
    }

    /// Whether it was there.
    fn remove(&self, block: usize) -> bool {
        self.0.clear_was(block)
    }

    fn insert_all(&self, blocks: std::ops::Range<usize>) {
        for block in blocks {
            self.insert(block);
        }
    }

    /// Those of `range`, in order.
    fn range(&self, range: impl RangeBounds<usize>) -> impl Iterator<Item = usize> + '_ {
        let first = match range.start_bound() {
            Bound::Included(&first) => first,
            Bound::Excluded(&before) => before.saturating_add(1),
            Bound::Unbounded => 0,
        };
        // (Exclusive. No block's number is near the top.)
        let last = match range.end_bound() {
            Bound::Included(&last) => last.saturating_add(1),
            Bound::Excluded(&last) => last,
            Bound::Unbounded => usize::MAX,
        }
        .max(first);
        self.0.set_in(first, last)
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.0.count()
    }
}

/// 带原子计数与高水位上界的块位图（供 [`GuardsState::held`] 使用）：
/// - `len()` 为 O(1) 原子读，消除每帧 [`look_at_holes`] 全表 `SeqCst` 扫描所有 4 GiB 分片；
/// - `end_bound` 在置位前单调抬高，将 `range(from..)` 与 `any(first, last)` 收紧至有界范围。
struct CountedBlocks {
    bits: Blocks,
    count: std::sync::atomic::AtomicUsize,
    end_bound: std::sync::atomic::AtomicUsize,
}

impl CountedBlocks {
    const fn new() -> Self {
        Self {
            bits: Blocks::new(),
            count: std::sync::atomic::AtomicUsize::new(0),
            end_bound: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    #[inline]
    fn word(&self, word: usize) -> u64 {
        self.bits.word(word)
    }

    #[inline]
    fn contains(&self, block: usize) -> bool {
        self.bits.contains(block)
    }

    #[inline]
    fn any(&self, first: usize, last: usize) -> bool {
        if first >= last {
            return false;
        }
        let bound = self.end_bound.load(std::sync::atomic::Ordering::SeqCst);
        if first >= bound {
            return false;
        }
        self.bits.0.any(first, last.min(bound))
    }

    fn insert(&self, block: usize) -> bool {
        self.end_bound.fetch_max(block.saturating_add(1), std::sync::atomic::Ordering::SeqCst);
        if self.bits.insert(block) {
            self.count.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            true
        } else {
            false
        }
    }

    fn remove(&self, block: usize) -> bool {
        if self.bits.remove(block) {
            self.count.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
            true
        } else {
            false
        }
    }

    fn range(&self, range: impl RangeBounds<usize>) -> impl Iterator<Item = usize> + '_ {
        let bound = self.end_bound.load(std::sync::atomic::Ordering::SeqCst);
        let first = match range.start_bound() {
            Bound::Included(&first) => first,
            Bound::Excluded(&before) => before.saturating_add(1),
            Bound::Unbounded => 0,
        };
        let last = match range.end_bound() {
            Bound::Included(&last) => last.saturating_add(1),
            Bound::Excluded(&last) => last,
            Bound::Unbounded => bound,
        }
        .min(bound)
        .max(first);
        self.bits.0.set_in(first, last)
    }

    #[inline]
    fn len(&self) -> usize {
        self.count.load(std::sync::atomic::Ordering::Acquire)
    }
}

/// Of the 64 blocks from `at` on, those in `[from, to)`, a bit each.
fn in_word(at: usize, from: usize, to: usize) -> u64 {
    let low = from.saturating_sub(at).min(64);
    let high = to.saturating_sub(at).min(64);
    if low >= high { 0 } else { (u64::MAX >> (64 - (high - low))) << low }
}

/// The bits of a word that are set, by number.
struct BitsOf(u64);

impl Iterator for BitsOf {
    type Item = usize;
    fn next(&mut self) -> Option<usize> {
        let bit = (self.0 != 0).then(|| self.0.trailing_zeros() as usize)?;
        self.0 &= self.0 - 1;
        Some(bit)
    }
}

/// Whether a write fault opens the view that was written and leaves the
/// page's other views read-only, not clean any more
/// (`VICTORY_OPEN_ONE_VIEW=0`: opens them all, as before).
///
/// The others were opened (a change of protection each, under the guards'
/// lock, with other faults waiting) and made read-only again when the page
/// was next taken, though the title writes through one of them: 586 faults a
/// frame opened 880 blocks (run faults-1). A write through one left as it was
/// faults, and opens it.
fn open_one_view() -> bool {
    crate::toggled!("VICTORY_OPEN_ONE_VIEW")
}

/// How long a block the title has just opened by a write is left open by
/// those that take it (`VICTORY_GUARD_REST=<microseconds>`, 3,000 unless
/// given; `0`: not at all, as before).
///
/// 220 of a frame's 586 faults came within 3 ms after a refresh had taken the
/// block and made it read-only, while the title was still writing it, and
/// what a refresh takes is asked about again by the next within a millisecond
/// (run faults-1): made read-only, written, opened, up to a dozen times a
/// frame. A block that rests counts as written at each asking, so nothing is
/// missed; it is read-only at the first asking after its rest, which the
/// title's later writes are seen by.
fn rest() -> std::time::Duration {
    #[cfg(test)]
    {
        REST_IN_TEST.get()
    }
    #[cfg(not(test))]
    {
        static US: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        if !crate::toggled!("VICTORY_GUARD_REST") {
            return std::time::Duration::ZERO;
        }
        let us = *US.get_or_init(|| {
            std::env::var("VICTORY_GUARD_REST").ok().and_then(|v| v.trim().parse().ok()).filter(|us| *us > 1).unwrap_or(3000)
        });
        std::time::Duration::from_micros(us)
    }
}

#[cfg(test)]
thread_local! {
    /// [`rest`], for what this thread asks.
    static REST_IN_TEST: std::cell::Cell<std::time::Duration> = const { std::cell::Cell::new(std::time::Duration::ZERO) };
}

/// 护栏分片条带移位：每条带 `1 << 8 = 256` 个 64 KiB 块（16 MiB）。
const GUARD_SHARD_SHIFT: u32 = 8;
/// 护栏分片数：64 个缓存行对齐分片，位掩码无堆分配收入单 `u64`。
const GUARD_SHARDS: usize = 64;
/// `VICTORY_PORT_GUARD=1` 稳态共享声明路径的受影响块上限；超阈回落按分片写锁。
const SHARED_CLAIM_LIMIT: usize = 256;
/// 单分片 `opened` 冷却表裁剪水位（64 分片总容量 16,384 项，覆盖原全局 `8,192` 上限）。
const SHARD_OPENED_MANY: usize = 256;

/// 将 16 MiB 条带号映射至 `0..64` 分片，混入高位域索引以防 4 GiB 对齐区域同偏移撞片。
#[inline]
const fn guard_shard_of_stripe(stripe: usize) -> usize {
    (stripe.wrapping_add((stripe >> 6).wrapping_mul(17))) & (GUARD_SHARDS - 1)
}

#[inline]
const fn guard_shard_of(block: usize) -> usize {
    guard_shard_of_stripe(block >> GUARD_SHARD_SHIFT)
}

/// 页块区间 `[first, last)` 覆盖的护栏分片位掩码。
#[inline]
fn guard_shards_of(first: usize, last: usize) -> u64 {
    if first >= last {
        return 0;
    }
    let a = first >> GUARD_SHARD_SHIFT;
    let b = (last - 1) >> GUARD_SHARD_SHIFT;
    if a == b {
        return 1u64 << guard_shard_of_stripe(a);
    }
    if b - a >= 127 {
        return u64::MAX;
    }
    let mut mask = 0u64;
    let mut stripe = a;
    while stripe <= b {
        mask |= 1u64 << guard_shard_of_stripe(stripe);
        if mask == u64::MAX {
            break;
        }
        stripe += 1;
    }
    mask
}

#[inline]
fn guard_shards_of_blocks(blocks: &[usize]) -> u64 {
    let mut mask = 0u64;
    for &b in blocks {
        mask |= 1u64 << guard_shard_of(b);
    }
    mask
}

#[inline]
fn guard_shards_of_block_runs(runs: &[(usize, usize)]) -> u64 {
    let mut mask = 0u64;
    for &(first, last) in runs {
        mask |= guard_shards_of(first, last);
        if mask == u64::MAX {
            break;
        }
    }
    mask
}

/// 缓存行对齐的单个护栏分片锁与本分片写故障冷却表。
#[repr(align(64))]
struct AlignedGuardShard {
    lock: RwLock<()>,
    opened: Mutex<std::collections::HashMap<usize, Opened, std::hash::BuildHasherDefault<PageHash>>>,
}

impl AlignedGuardShard {
    const fn new() -> Self {
        Self {
            lock: RwLock::new(()),
            opened: Mutex::new(std::collections::HashMap::with_hasher(
                std::hash::BuildHasherDefault::new(),
            )),
        }
    }
}

/// 持有的护栏分片锁集合：单分片内联零堆分配，多分片严格按 `0..64` 升序加锁防死锁。
enum HeldGuardLocks {
    Empty,
    OneRead(#[allow(dead_code)] std::sync::RwLockReadGuard<'static, ()>),
    OneWrite(#[allow(dead_code)] std::sync::RwLockWriteGuard<'static, ()>),
    ManyRead(#[allow(dead_code)] Vec<std::sync::RwLockReadGuard<'static, ()>>),
    ManyWrite(#[allow(dead_code)] Vec<std::sync::RwLockWriteGuard<'static, ()>>),
}

struct GuardLocks([AlignedGuardShard; GUARD_SHARDS]);

impl GuardLocks {
    const fn new() -> Self {
        Self([const { AlignedGuardShard::new() }; GUARD_SHARDS])
    }

    #[inline]
    fn read_one(&'static self, shard: usize) -> std::sync::RwLockReadGuard<'static, ()> {
        let lock = &self.0[shard].lock;
        if let Ok(g) = lock.try_read() {
            return g;
        }
        waited(3, || lock.read().unwrap_or_else(|e| e.into_inner()))
    }

    #[inline]
    fn read_one_timed(&'static self, shard: usize) -> std::sync::RwLockReadGuard<'static, ()> {
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        let g = self.read_one(shard);
        #[cfg(feature = "diagnostics")]
        tally(7, started.elapsed().as_nanos() as u64);
        g
    }

    #[inline]
    fn write_one(&'static self, shard: usize) -> std::sync::RwLockWriteGuard<'static, ()> {
        #[cfg(test)]
        TEST_GUARD_EXCLUSIVE_WRITES.with(|c| c.set(c.get() + 1));
        let lock = &self.0[shard].lock;
        if let Ok(g) = lock.try_write() {
            return g;
        }
        waited(3, || lock.write().unwrap_or_else(|e| e.into_inner()))
    }

    #[inline]
    fn write_one_timed(&'static self, shard: usize) -> std::sync::RwLockWriteGuard<'static, ()> {
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        let g = self.write_one(shard);
        #[cfg(feature = "diagnostics")]
        tally(7, started.elapsed().as_nanos() as u64);
        g
    }

    #[inline]
    fn try_read_shard(&'static self, shard: usize) -> Option<std::sync::RwLockReadGuard<'static, ()>> {
        match self.0[shard].lock.try_read() {
            Ok(g) => Some(g),
            Err(std::sync::TryLockError::Poisoned(e)) => Some(e.into_inner()),
            Err(std::sync::TryLockError::WouldBlock) => None,
        }
    }

    /// 按 `0..64` 严格升序获取掩码 `mask` 覆盖的所有分片读锁。
    fn read_mask(&'static self, mask: u64) -> HeldGuardLocks {
        let count = mask.count_ones() as usize;
        if count == 0 {
            return HeldGuardLocks::Empty;
        }
        if count == 1 {
            return HeldGuardLocks::OneRead(self.read_one(mask.trailing_zeros() as usize));
        }
        let mut guards = Vec::with_capacity(count);
        let mut m = mask;
        while m != 0 {
            let shard = m.trailing_zeros() as usize;
            m &= m - 1;
            guards.push(self.read_one(shard));
        }
        HeldGuardLocks::ManyRead(guards)
    }

    fn read_mask_timed(&'static self, mask: u64) -> HeldGuardLocks {
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        let g = self.read_mask(mask);
        #[cfg(feature = "diagnostics")]
        tally(7, started.elapsed().as_nanos() as u64);
        g
    }

    /// 按 `0..64` 严格升序获取掩码 `mask` 覆盖的所有分片写锁。
    fn write_mask(&'static self, mask: u64) -> HeldGuardLocks {
        let count = mask.count_ones() as usize;
        if count == 0 {
            return HeldGuardLocks::Empty;
        }
        if count == 1 {
            return HeldGuardLocks::OneWrite(self.write_one(mask.trailing_zeros() as usize));
        }
        let mut guards = Vec::with_capacity(count);
        let mut m = mask;
        while m != 0 {
            let shard = m.trailing_zeros() as usize;
            m &= m - 1;
            guards.push(self.write_one(shard));
        }
        HeldGuardLocks::ManyWrite(guards)
    }

    fn write_mask_timed(&'static self, mask: u64) -> HeldGuardLocks {
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        let g = self.write_mask(mask);
        #[cfg(feature = "diagnostics")]
        tally(7, started.elapsed().as_nanos() as u64);
        g
    }

    fn write_all(&'static self) -> HeldGuardLocks {
        self.write_mask(u64::MAX)
    }
}

/// 全局无锁原子护栏位图集合：所有字段均基于 `SeqCst` 原子位图，按分片锁 + 块级 `BUSY` 声明协调并发访问。
struct GuardsState {
    /// Blocks we made read-only.
    protected: Blocks,
    /// Of those, the ones not written since a copy took them.
    clean: Blocks,
    /// Blocks already copied as zeros. While they remain wholly uncommitted,
    /// the copy can skip hundreds of MB of failing kernel reads per world frame.
    absent: Blocks,
    /// Of those, the ones in placeholders ([`known_holes`]).
    held: CountedBlocks,
    /// Blocks that were absent and turned out to be other memory than views
    /// when something was there again: never guarded, copied every time.
    foreign: Blocks,
    /// Blocks whose page is shown at other addresses too and that were made
    /// read-only together with those (which are in it as well): what opens
    /// one opens them all. (A write's range can be huge, `fread`'s, so only
    /// these are looked up.)
    aliased: Blocks,
}

/// When a write fault opened a block, and how often it had been written again
/// soon after it was taken ([`hot_rest`]).
#[derive(Clone, Copy)]
struct Opened {
    at: std::time::Instant,
    hot: u8,
}

/// How long a block the title writes again soon after each time it is taken
/// rests at most (renderer port #6, `VICTORY_GUARD_HOT=<ms>`; unset or 0:
/// off, [`rest`] for all). A block opened by a fault within its rest and
/// 50 ms more after it last was rests twice as long the next time, up to
/// this; one that stayed clean longer rests [`rest`] again. Such a block is
/// told as written at every asking while it rests (as a resting block always
/// was), so what is missed is nothing; what it costs is a look at its bytes
/// at every refresh of a copy over it instead of a protection change and a
/// fault each time.
fn hot_rest() -> std::time::Duration {
    #[cfg(test)]
    if HOT_IN_TEST.get() != 0 {
        return std::time::Duration::from_millis(HOT_IN_TEST.get());
    }
    #[cfg(feature = "diagnostics")]
    if crate::ab::pick("VICTORY_GUARD_HOT") == Some(false) {
        return std::time::Duration::ZERO;
    }
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let ms = *MS.get_or_init(|| {
        std::env::var("VICTORY_GUARD_HOT").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0).min(1000)
    });
    if ms == 0 || !port_guard() {
        return std::time::Duration::ZERO;
    }
    std::time::Duration::from_millis(ms)
}

impl Opened {
    /// How long a block opened so rests.
    fn rest(&self, rest: std::time::Duration) -> std::time::Duration {
        if self.hot == 0 || rest.is_zero() {
            return rest;
        }
        let most = hot_rest();
        if most.is_zero() {
            return rest;
        }
        rest.saturating_mul(1 << self.hot.min(16)).min(most.max(rest))
    }
}

/// 正在由内核写入（[`kernel_writing`]）或运行时解映射重排（[`title_memory_unmapping_batch`] /
/// [`title_memory_splitting`]）的 64 KiB 块区间集合。
/// 拆离出 [`GUARD_LOCKS`] 为独立叶锁以消除流式 I/O 与重映射高频争抢分片写锁阻塞 VEH；
/// **严格锁序**：允许持 `GUARD_LOCKS` 或 `COLD_WATCH` 时单向读 `LEFT_ALONE`，绝不反向持 `LEFT_ALONE` 求其他锁。
struct LeftAlone {
    kernel: Vec<(usize, usize)>,
    changing: Vec<(usize, usize)>,
}

static LEFT_ALONE: Mutex<LeftAlone> = Mutex::new(LeftAlone {
    kernel: Vec::new(),
    changing: Vec::new(),
});

/// `LEFT_ALONE` 当前非空区间总数（`kernel.len() + changing.len()`）：
/// 为 `0` 时热路径以单次 `SeqCst` 读零锁跳过；与 `BUSY` / `COLD_ARMED` 构成 Dekker 双向闭环。
static LEFT_ALONE_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[inline]
fn left_alone_block(block: usize) -> bool {
    if LEFT_ALONE_COUNT.load(std::sync::atomic::Ordering::SeqCst) == 0 {
        return false;
    }
    let la = LEFT_ALONE.lock().unwrap_or_else(|e| e.into_inner());
    la.kernel
        .iter()
        .chain(&la.changing)
        .any(|&(first, last)| (first..last).contains(&block))
}

#[inline]
fn left_alone_any(first: usize, last: usize) -> bool {
    if first >= last || LEFT_ALONE_COUNT.load(std::sync::atomic::Ordering::SeqCst) == 0 {
        return false;
    }
    let la = LEFT_ALONE.lock().unwrap_or_else(|e| e.into_inner());
    la.kernel
        .iter()
        .chain(&la.changing)
        .any(|&(kf, kl)| kf < last && first < kl)
}

#[inline]
fn left_alone_kernel_block(block: usize) -> bool {
    if LEFT_ALONE_COUNT.load(std::sync::atomic::Ordering::SeqCst) == 0 {
        return false;
    }
    let la = LEFT_ALONE.lock().unwrap_or_else(|e| e.into_inner());
    la.kernel.iter().any(|&(first, last)| (first..last).contains(&block))
}

fn left_alone_push_kernel(first: usize, last: usize) {
    let mut la = LEFT_ALONE.lock().unwrap_or_else(|e| e.into_inner());
    la.kernel.push((first, last));
    LEFT_ALONE_COUNT.store(la.kernel.len() + la.changing.len(), std::sync::atomic::Ordering::SeqCst);
}

fn left_alone_remove_kernel(first: usize, last: usize) {
    let mut la = LEFT_ALONE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(i) = la.kernel.iter().position(|&r| r == (first, last)) {
        la.kernel.swap_remove(i);
        LEFT_ALONE_COUNT.store(la.kernel.len() + la.changing.len(), std::sync::atomic::Ordering::SeqCst);
    }
}

fn left_alone_push_changing_runs(runs: &[(usize, usize)]) -> bool {
    let mut pushed = false;
    let mut la = LEFT_ALONE.lock().unwrap_or_else(|e| e.into_inner());
    for &(at, len) in runs {
        if len == 0 {
            continue;
        }
        let (first, last) = (at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
        if first >= last {
            continue;
        }
        pushed = true;
        match la.changing.last_mut() {
            Some(before) if before.1 == first => before.1 = last,
            _ => la.changing.push((first, last)),
        }
    }
    if pushed {
        LEFT_ALONE_COUNT.store(la.kernel.len() + la.changing.len(), std::sync::atomic::Ordering::SeqCst);
    }
    pushed
}

fn left_alone_push_changing_blocks(others: &[usize]) {
    if others.is_empty() {
        return;
    }
    let mut la = LEFT_ALONE.lock().unwrap_or_else(|e| e.into_inner());
    for &other in others {
        let block = other / BLOCK;
        la.changing.push((block, block + 1));
    }
    LEFT_ALONE_COUNT.store(la.kernel.len() + la.changing.len(), std::sync::atomic::Ordering::SeqCst);
}

fn left_alone_clear_changing() {
    let mut la = LEFT_ALONE.lock().unwrap_or_else(|e| e.into_inner());
    if !la.changing.is_empty() {
        la.changing.clear();
        LEFT_ALONE_COUNT.store(la.kernel.len(), std::sync::atomic::Ordering::SeqCst);
    }
}

impl GuardsState {
    fn left_alone(&self, block: usize) -> bool {
        left_alone_block(block)
    }

    /// Whether `block` is left open for now: the title has just written it.
    fn rests(&self, block: usize, rest: std::time::Duration) -> bool {
        if rest.is_zero() {
            return false;
        }
        let opened = GUARD_LOCKS.0[guard_shard_of(block)].opened.lock().unwrap_or_else(|e| e.into_inner());
        opened.get(&block).is_some_and(|o| {
            let elapsed = o.at.elapsed();
            let longer = o.rest(rest);
            if elapsed >= rest && elapsed < longer {
                port6_count(P6_RESTED_HOT, 1);
            }
            elapsed < longer
        })
    }

    /// A write fault opened `block`.
    fn opened(&self, block: usize) {
        let rest = rest();
        let mut opened = GUARD_LOCKS.0[guard_shard_of(block)].opened.lock().unwrap_or_else(|e| e.into_inner());
        if opened.len() >= SHARD_OPENED_MANY {
            let keep = std::time::Duration::from_millis(50).max(hot_rest() + std::time::Duration::from_millis(50));
            opened.retain(|_, o| o.at.elapsed() < keep);
            if opened.len() >= SHARD_OPENED_MANY {
                opened.clear();
            }
        }
        put_count(block).store(0, std::sync::atomic::Ordering::Relaxed);
        let now = std::time::Instant::now();
        let hot = match opened.get(&block) {
            // Written again within its rest and a little more: hotter.
            Some(o) if !hot_rest().is_zero() && now.duration_since(o.at) < o.rest(rest) + std::time::Duration::from_millis(50) => {
                port6_count(P6_HOT, 1);
                o.hot.saturating_add(1).min(16)
            }
            _ => 0,
        };
        opened.insert(block, Opened { at: now, hot });
    }
}

/// 64 个缓存行对齐的护栏分片锁（16 MiB 条带 + 高位反混叠映射）。
static GUARD_LOCKS: GuardLocks = GuardLocks::new();

/// 全局原子护栏状态位图。
static GUARDS_STATE: GuardsState = GuardsState {
    protected: Blocks::new(),
    clean: Blocks::new(),
    absent: Blocks::new(),
    held: CountedBlocks::new(),
    foreign: Blocks::new(),
    aliased: Blocks::new(),
};

/// 护栏受影响块扫描位掩码。
const SCAN_BUSY: u8 = 1 << 0;
const SCAN_PROTECTED: u8 = 1 << 1;
const SCAN_ALIASED: u8 = 1 << 2;
const SCAN_CLEAN: u8 = 1 << 3;
const SCAN_ABSENT: u8 = 1 << 4;
const SCAN_HELD: u8 = 1 << 5;
const SCAN_FOREIGN: u8 = 1 << 6;

const SCAN_WRITING: u8 = SCAN_BUSY | SCAN_PROTECTED | SCAN_ALIASED;
const SCAN_KERNEL: u8 = SCAN_BUSY | SCAN_PROTECTED | SCAN_ALIASED | SCAN_ABSENT | SCAN_HELD;
const SCAN_VIEWS_MAPPED: u8 = SCAN_BUSY | SCAN_PROTECTED;
const SCAN_CHANGED: u8 =
    SCAN_BUSY | SCAN_PROTECTED | SCAN_ALIASED | SCAN_CLEAN | SCAN_ABSENT | SCAN_HELD | SCAN_FOREIGN;
const SCAN_ALLOCATED: u8 = SCAN_BUSY | SCAN_HELD;

/// 将客体字节区间列表归一化为非空 64 KiB 块区间 `(first, last)`。
fn byte_runs_to_block_runs(runs: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut out = Vec::with_capacity(runs.len());
    for &(at, len) in runs {
        if len == 0 {
            continue;
        }
        let first = at / BLOCK;
        let last = at.saturating_add(len).div_ceil(BLOCK);
        if first < last {
            out.push((first, last));
        }
    }
    out
}

/// O(1) 跳过未分配 4 GiB 位图块，快速判定 `[first, last)` 是否命中 `flags` 中任意位图。
fn has_any_in_scan(first: usize, last: usize, flags: u8) -> bool {
    if first >= last {
        return false;
    }
    (flags & SCAN_BUSY != 0 && BUSY.any(first, last))
        || (flags & SCAN_PROTECTED != 0 && (PROTECTED.any(first, last) || GUARDS_STATE.protected.0.any(first, last)))
        || (flags & SCAN_ALIASED != 0 && GUARDS_STATE.aliased.0.any(first, last))
        || (flags & SCAN_CLEAN != 0 && GUARDS_STATE.clean.0.any(first, last))
        || (flags & SCAN_ABSENT != 0 && GUARDS_STATE.absent.0.any(first, last))
        || (flags & SCAN_HELD != 0 && GUARDS_STATE.held.any(first, last))
        || (flags & SCAN_FOREIGN != 0 && GUARDS_STATE.foreign.0.any(first, last))
}

/// 按字合并收集 `block_runs` 中命中 `flags` 的全部块号（排序去重）；超过 `limit` 立即返回 `Err(())` 以走分片写锁回落。
fn collect_scan_blocks(block_runs: &[(usize, usize)], flags: u8, limit: usize) -> Result<Vec<usize>, ()> {
    let mut out = Vec::new();
    for &(first, last) in block_runs {
        if !has_any_in_scan(first, last, flags) {
            continue;
        }
        if limit == 0 {
            return Err(());
        }
        for word in first / 64..last.div_ceil(64) {
            let mut bits = 0u64;
            if flags & SCAN_BUSY != 0 {
                bits |= BUSY.word(word);
            }
            if flags & SCAN_PROTECTED != 0 {
                bits |= PROTECTED.word(word) | GUARDS_STATE.protected.word(word);
            }
            if flags & SCAN_ALIASED != 0 {
                bits |= GUARDS_STATE.aliased.word(word);
            }
            if flags & SCAN_CLEAN != 0 {
                bits |= GUARDS_STATE.clean.word(word);
            }
            if flags & SCAN_ABSENT != 0 {
                bits |= GUARDS_STATE.absent.word(word);
            }
            if flags & SCAN_HELD != 0 {
                bits |= GUARDS_STATE.held.word(word);
            }
            if flags & SCAN_FOREIGN != 0 {
                bits |= GUARDS_STATE.foreign.word(word);
            }
            bits &= in_word(word * 64, first, last);
            if bits == 0 {
                continue;
            }
            for bit in BitsOf(bits) {
                if out.len() >= limit {
                    return Err(());
                }
                out.push(word * 64 + bit);
            }
        }
    }
    if block_runs.len() > 1 && out.len() > 1 {
        out.sort_unstable();
        out.dedup();
    }
    Ok(out)
}

/// 护栏清理/解护栏路径的并发持有模式。
enum GuardAccess<'a> {
    /// `VICTORY_PORT_GUARD=1` 稳态零写锁路径：持有升序分片读锁及 `targets`（含跨分片别名）的升序 `BUSY` 声明。
    Shared(Vec<usize>, &'a Claims),
    /// 回落路径（`!port_guard()`、受影响块超 `SHARED_CLAIM_LIMIT` 或独立解映射）：持有 `wmask` 覆盖分片的升序写锁。
    Exclusive(u64),
}

/// 在受影响分片上统一执行护栏清理/解护栏（带首次分片读锁内回调，供 `kernel_writing` 同锁执行 `census::disarm`）。
fn with_guards_access_ext<R>(
    block_runs: &[(usize, usize)],
    scan_flags: u8,
    follow_aliases: bool,
    allow_shared: bool,
    timed: bool,
    mut on_first_read: impl FnMut(),
    mut on_access: impl FnMut(GuardAccess<'_>) -> R,
) -> Result<R, u64> {
    let mut mask = guard_shards_of_block_runs(block_runs);
    if mask == 0 {
        return Err(current_asking());
    }
    let use_shared = allow_shared && port_guard();
    let mut ran_first_read = false;
    loop {
        let locks = if timed {
            GUARD_LOCKS.read_mask_timed(mask)
        } else {
            GUARD_LOCKS.read_mask(mask)
        };
        if !ran_first_read {
            on_first_read();
            ran_first_read = true;
        }
        let fast_cutoff = current_asking();
        match collect_scan_blocks(block_runs, scan_flags, if use_shared { SHARED_CLAIM_LIMIT } else { 0 }) {
            Ok(targets) if targets.is_empty() => {
                drop(locks);
                return Err(fast_cutoff);
            }
            Ok(targets) if use_shared => {
                let mut claim_blocks = targets.clone();
                if follow_aliases {
                    for &b in &targets {
                        if GUARDS_STATE.aliased.contains(b) {
                            claim_blocks.extend(
                                crate::inplace::pages_of(b * BLOCK).into_iter().map(|p| p / BLOCK),
                            );
                        }
                    }
                    if claim_blocks.len() > targets.len() {
                        claim_blocks.sort_unstable();
                        claim_blocks.dedup();
                    }
                }
                let need_mask = mask | guard_shards_of_blocks(&claim_blocks);
                if need_mask != mask {
                    // 严守分片锁序：绝不在持锁状态下扩展更高或更低分片，先全释再按 `0..64` 升序重取。
                    drop(locks);
                    mask = need_mask;
                    continue;
                }
                let claims = Claims::wait_vec(claim_blocks);
                if follow_aliases {
                    let mut extra_mask = 0u64;
                    let mut missing_alias = false;
                    for &b in &targets {
                        if GUARDS_STATE.aliased.contains(b) {
                            for p in crate::inplace::pages_of(b * BLOCK) {
                                let ob = p / BLOCK;
                                if !claims.contains_sorted(ob) {
                                    missing_alias = true;
                                    extra_mask |= 1u64 << guard_shard_of(ob);
                                }
                            }
                        }
                    }
                    if missing_alias {
                        drop(claims);
                        drop(locks);
                        mask |= extra_mask;
                        continue;
                    }
                }
                let res = on_access(GuardAccess::Shared(targets, &claims));
                drop(claims);
                drop(locks);
                return Ok(res);
            }
            _ => {
                drop(locks);
                let mut wmask = mask;
                loop {
                    if follow_aliases {
                        for &(first, last) in block_runs {
                            if GUARDS_STATE.aliased.0.any(first, last) {
                                for b in GUARDS_STATE.aliased.range(first..last) {
                                    for p in crate::inplace::pages_of(b * BLOCK) {
                                        wmask |= 1u64 << guard_shard_of(p / BLOCK);
                                    }
                                }
                            }
                        }
                    }
                    let wlocks = if timed {
                        GUARD_LOCKS.write_mask_timed(wmask)
                    } else {
                        GUARD_LOCKS.write_mask(wmask)
                    };
                    if follow_aliases {
                        let mut extra = 0u64;
                        for &(first, last) in block_runs {
                            if GUARDS_STATE.aliased.0.any(first, last) {
                                for b in GUARDS_STATE.aliased.range(first..last) {
                                    for p in crate::inplace::pages_of(b * BLOCK) {
                                        let bit = 1u64 << guard_shard_of(p / BLOCK);
                                        if wmask & bit == 0 {
                                            extra |= bit;
                                        }
                                    }
                                }
                            }
                        }
                        if extra != 0 {
                            drop(wlocks);
                            wmask |= extra;
                            continue;
                        }
                    }
                    let res = on_access(GuardAccess::Exclusive(wmask));
                    drop(wlocks);
                    return Ok(res);
                }
            }
        }
    }
}

/// 在受影响分片上统一执行护栏清理/解护栏。
fn with_guards_access<R>(
    block_runs: &[(usize, usize)],
    scan_flags: u8,
    follow_aliases: bool,
    allow_shared: bool,
    timed: bool,
    on_access: impl FnMut(GuardAccess<'_>) -> R,
) -> Result<R, u64> {
    with_guards_access_ext(block_runs, scan_flags, follow_aliases, allow_shared, timed, || {}, on_access)
}

#[cfg(test)]
struct TestGuardsGuard {
    _locks: HeldGuardLocks,
}

#[cfg(test)]
impl std::ops::Deref for TestGuardsGuard {
    type Target = GuardsState;
    fn deref(&self) -> &GuardsState {
        &GUARDS_STATE
    }
}

#[cfg(test)]
fn guards() -> TestGuardsGuard {
    TestGuardsGuard {
        _locks: GUARD_LOCKS.write_all(),
    }
}

#[cfg(test)]
fn guards_shared() -> TestGuardsGuard {
    TestGuardsGuard {
        _locks: GUARD_LOCKS.read_mask(u64::MAX),
    }
}

/// The 4 KiB pages of title memory that what shaders wrote was put into,
/// and the frame it last was: in pieces made when first needed and never let
/// go. Some 20,000 pages a frame are noted by the relay and the landing
/// threads: in a map behind one lock that was 309 waits for it and 280 looks
/// at its table in the 40 s of a profile, as many as all else of the landings'
/// notes (run faults-5).
struct Landed([std::sync::atomic::AtomicPtr<LandedPiece>; Landed::PIECES]);

/// Of 256 MiB: the frame (its low 31 bits and one), 0 for never.
type LandedPiece = [std::sync::atomic::AtomicU32; Landed::PAGES];

impl Landed {
    const PAGES: usize = 1 << 16;
    /// 128 TiB, what a process has.
    const PIECES: usize = 1 << 19;

    fn stamp(frame: u64) -> u32 {
        (frame as u32 & 0x7fff_ffff) + 1
    }

    fn note(&self, page: usize, frame: u64) {
        use std::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed};
        let Some(place) = self.0.get(page / Landed::PAGES) else {
            return;
        };
        let mut piece = place.load(Acquire);
        if piece.is_null() {
            let made: Box<LandedPiece> = Box::new([const { std::sync::atomic::AtomicU32::new(0) }; Landed::PAGES]);
            let made = Box::into_raw(made);
            piece = match place.compare_exchange(std::ptr::null_mut(), made, AcqRel, Acquire) {
                Ok(_) => made,
                Err(there) => {
                    // SAFETY: made just now, and another thread's is there.
                    drop(unsafe { Box::from_raw(made) });
                    there
                }
            };
        }
        // SAFETY: a piece, which is never freed.
        let at = unsafe { &(&*piece)[page % Landed::PAGES] };
        let stamp = Landed::stamp(frame);
        // (Most are noted several times a frame: no write then.)
        if at.load(Relaxed) != stamp {
            at.store(stamp, Relaxed);
        }
    }

    /// Whether `page` was noted in a frame from `since` on, up to `now`.
    fn since(&self, page: usize, since: u64, now: u64) -> bool {
        let Some(place) = self.0.get(page / Landed::PAGES) else {
            return false;
        };
        // SAFETY: null, or a piece, which is never freed.
        let Some(piece) = (unsafe { place.load(std::sync::atomic::Ordering::Acquire).as_ref() }) else {
            return false;
        };
        let stamp = piece[page % Landed::PAGES].load(std::sync::atomic::Ordering::Relaxed);
        stamp != 0 && u64::from(Landed::stamp(now).wrapping_sub(stamp) & 0x7fff_ffff) <= now.saturating_sub(since)
    }
}

static LANDED: Landed = Landed([const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; Landed::PIECES]);

/// A page's number, spread.
#[derive(Default)]
struct PageHash(u64);

impl std::hash::Hasher for PageHash {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.write_u64(u64::from(byte));
        }
    }
    fn write_u64(&mut self, n: u64) {
        self.0 = (self.0 ^ n).wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(26).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
    fn write_usize(&mut self, n: usize) {
        self.write_u64(n as u64);
    }
}

/// What shaders wrote is about to go into title memory at `[at, at + len)`.
pub(crate) fn landing(at: usize, len: usize) {
    {
        let frame = crate::frame::current();
        let (first, last) = (at / KERNEL_PAGE, (at + len.max(1) - 1) / KERNEL_PAGE);
        (first..=last).for_each(|page| LANDED.note(page, frame));
        for (block, others) in elsewhere(at, len) {
            let block = block / KERNEL_PAGE;
            let here = first.max(block)..=last.min(block + BLOCK / KERNEL_PAGE - 1);
            for other in others {
                here.clone().for_each(|page| LANDED.note(page - block + other / KERNEL_PAGE, frame));
            }
        }
    }
    writing(at, len);
}


/// What shaders wrote went into title memory through another view of the
/// same pages (`crate::inplace::beside`): `pages` (of 4 KiB, by number)
/// hold some of it, all of them in `spans` (address, bytes).
///
/// Nothing faulted and no guard was opened. A guarded block stays read-only,
/// clean, and known by its bit ([`PUBLISHED`]), all of which say that the
/// title wrote nothing there: our write is an entry of the journal, which
/// every answer about the block comes from, the quick ones and the guards'
/// alike (a block whose guard is off they report anyway). So neither the
/// guards' lock nor a protection is touched here, or by the next refresh.
/// Noted after the bytes are in, never before: a copy that read the block
/// before they were did so with the number of an asking made before that,
/// which is under the one given here, and takes it again; noted before, a
/// copy could read the older bytes with a number above the note's.
///
/// Returns the note's number, and for each 64 KiB block noted the number of
/// the block's last write before (0: none is known).
pub(crate) fn landed_beside(pages: &[usize], spans: &[(usize, usize)]) -> (u64, Vec<(usize, u64)>) {
    let mut before = Vec::with_capacity(spans.len());
    let noted;
    // The same pages at other addresses: copies of the memory there have not
    // what was put in either.
    let elsewhere: Vec<(usize, Vec<usize>)> = spans.iter().flat_map(|&(at, len)| elsewhere(at, len)).collect();
    {
        let frame = crate::frame::current();
        for &page in pages {
            LANDED.note(page, frame);
        }
        for (block, others) in &elsewhere {
            let first = block / KERNEL_PAGE;
            for &page in pages.iter().filter(|&&page| (first..first + BLOCK / KERNEL_PAGE).contains(&page)) {
                others.iter().for_each(|other| LANDED.note(page - first + other / KERNEL_PAGE, frame));
            }
        }
    }
    {
        let mut blocks: Vec<(usize, u16)> = Vec::with_capacity(spans.len());
        for &page in pages {
            let (block, part) = (page / PARTS, 1u16 << (page % PARTS));
            match blocks.last_mut() {
                Some((last, parts)) if *last == block => *parts |= part,
                _ => blocks.push((block, part)),
            }
        }
        let others = || elsewhere.iter().flat_map(|(_, others)| others.iter().map(|other| other / PAGE));
        if port_journal() {
            // Renderer port #7: shared, the parts of its pages held.
            let j = journal();
            let mut held = j.notes.hold(shards_of_pages(blocks.iter().map(|b| b.0).chain(others())), true);
            let now = next_asking();
            noted = now;
            for (block, parts) in blocks {
                before.push((block, held.note(block, parts, now)));
            }
            for other in others() {
                held.note(other, WHOLE, now);
            }
            port7_count(P7_SHARED_NOTES, 1);
        } else {
            let mut j = journal_mut();
            let now = next_asking();
            noted = now;
            for (block, parts) in blocks {
                before.push((block, j.notes.note(block, parts, now)));
            }
            for other in others() {
                j.notes.note(other, WHOLE, now);
            }
        }
    }
    for &(at, len) in spans {
        // A placed texture there changes with no descriptor written.
        crate::descriptor::host::remapped(at, len);
    }
    for other in elsewhere.into_iter().flat_map(|(_, others)| others) {
        crate::descriptor::host::remapped(other, BLOCK);
    }
    (noted, before)
}

/// Whether every write of the title's to 64 KiB block `block` so far is in
/// the journal ([`PUBLISHED`]).
pub(crate) fn block_published(block: usize) -> bool {
    published(block * BLOCK, (block + 1) * BLOCK)
}

/// Whether shaders' writes went into a page of `[at, at + len)` in the last
/// `frames` frames.
pub(crate) fn landed_lately(at: usize, len: usize, frames: u64) -> bool {
    let now = crate::frame::current();
    (at / 4096..=(at + len.max(1) - 1) / 4096).any(|page| LANDED.since(page, now.saturating_sub(frames), now))
}

/// Whether every block of `[at, at + len)` is view memory written since a
/// host copy last took it: guarded then, and the guard is off. (Written by
/// the title, or by us putting a flight's shader writes into it, if not
/// beside the guard, [`landed_beside`].) Not for
/// blocks no copy ever took, which were never guarded: the caller's range
/// lies in a copy a flight was given, which took all of it. (Nor for blocks
/// read-only by way of another view of their page: whether they were written
/// since is not known.)
pub(crate) fn written_since_taken(at: usize, len: usize) -> bool {
    if len == 0 {
        return false;
    }
    let first = at / BLOCK;
    let last = at.saturating_add(len - 1) / BLOCK + 1;
    let _locks = GUARD_LOCKS.read_mask(guard_shards_of(first, last));
    (first..last).all(|b| {
        !GUARDS_STATE.clean.contains(b)
            && !GUARDS_STATE.absent.contains(b)
            && !GUARDS_STATE.protected.contains(b)
    })
}

/// For view memory: the pages of `[start, end)`'s blocks written since
/// they were last guarded (all of a block's pages), guarding them again
/// before the caller copies them. `None` if the memory is not a view.
fn guard(start: usize, end: usize) -> Option<Vec<usize>> {
    // A range whose first block the guards hold already (read-only by our
    // hand, or noted absent) is a view: no question to Windows. The
    // question walks the page tables to the end of the pages that share the
    // first one's state, and a guarded view is one long run of read-only
    // pages: 0.6 ms for the title's 174 MB heap, 16 times a frame, and most
    // of the 68 ms a frame of "guards" (run 58).
    // `VICTORY_GUARD_ASK=1` asks every time, as before.
    static ASK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    let known = !*ASK.get_or_init(|| std::env::var_os("VICTORY_GUARD_ASK").is_some_and(|v| v == "1"))
        && (PROTECTED.any(first, first + 1) || {
            let shard = guard_shard_of(first);
            let _lock = if port_guard() {
                HeldGuardLocks::OneRead(GUARD_LOCKS.read_one_timed(shard))
            } else {
                HeldGuardLocks::OneWrite(GUARD_LOCKS.write_one_timed(shard))
            };
            GUARDS_STATE.protected.contains(first) || GUARDS_STATE.absent.contains(first)
        });
    if !known && !is_view(start, end) {
        return None;
    }
    if first >= last {
        return Some(Vec::new());
    }
    install();
    // The holes that an ordinary commit may have filled, with no word of the
    // runtime's. Windows is asked with the lock not held (the range is, no
    // other thread asks about it: `ASKING`); what the runtime tells meanwhile
    // takes the block out of the set, and it is looked at as any other.
    let unsure: Vec<usize> = if port_guard() {
        // 逐 16 MiB 条带单分片读检：字级 `clean.all` 替代逐位计数，且同时最多持 1 把分片读锁。
        let mut all_clean = true;
        let mut unsure_blocks = Vec::new();
        let a = first >> GUARD_SHARD_SHIFT;
        let b = (last - 1) >> GUARD_SHARD_SHIFT;
        for stripe in a..=b {
            let s_from = first.max(stripe << GUARD_SHARD_SHIFT);
            let s_to = last.min((stripe + 1) << GUARD_SHARD_SHIFT);
            let _lock = GUARD_LOCKS.read_one_timed(guard_shard_of_stripe(stripe));
            if GUARDS_STATE.clean.0.all(s_from, s_to) && !BESIDE.any(s_from, s_to) {
                continue;
            }
            all_clean = false;
            for word in s_from / 64..s_to.div_ceil(64) {
                let bits = GUARDS_STATE.absent.word(word)
                    & !GUARDS_STATE.held.word(word)
                    & in_word(word * 64, s_from, s_to);
                unsure_blocks.extend(BitsOf(bits).map(|bit| word * 64 + bit));
            }
        }
        if all_clean {
            #[cfg(feature = "diagnostics")]
            tally(3, 1);
            return Some(Vec::new());
        }
        unsure_blocks
    } else {
        let _locks = GUARD_LOCKS.write_mask_timed(guard_shards_of(first, last));
        if GUARDS_STATE.clean.0.all(first, last) && !BESIDE.any(first, last) {
            #[cfg(feature = "diagnostics")]
            tally(3, 1);
            return Some(Vec::new());
        }
        let mut unsure_blocks = Vec::new();
        for word in first / 64..last.div_ceil(64) {
            let bits = GUARDS_STATE.absent.word(word)
                & !GUARDS_STATE.held.word(word)
                & in_word(word * 64, first, last);
            unsure_blocks.extend(BitsOf(bits).map(|bit| word * 64 + bit));
        }
        unsure_blocks
    };
    let mut came: Vec<(usize, bool)> = Vec::new();
    let mut uncommitted_until = first;
    for block in unsure {
        // One question for the blocks of a region.
        if block >= uncommitted_until {
            uncommitted_until = uncommitted_end_cached(block);
            #[cfg(feature = "diagnostics")]
            tally(9, 1);
        }
        if block >= uncommitted_until {
            // The hole may have been given up, and its address be the
            // title's heap's, or code's, now: not ours to guard.
            came.push((block, is_view(block * BLOCK, (block + 1) * BLOCK)));
        }
    }
    let rest = rest();
    if port_guard() {
        // (Renderer port #6: known for a view from now on.)
        if !VIEWS.all(first, last) {
            (first..last).for_each(|block| VIEWS.set(block));
        }
        return Some(guard_shared(first, last, &came, rest));
    }
    let mut mask = guard_shards_of(first, last);
    if mask != u64::MAX && view_guard() {
        for (_, others) in elsewhere(
            first.saturating_mul(BLOCK),
            last.saturating_sub(first).saturating_mul(BLOCK),
        ) {
            for other in others {
                mask |= 1u64 << guard_shard_of(other / BLOCK);
            }
            if mask == u64::MAX {
                break;
            }
        }
    }
    let mut locks = GUARD_LOCKS.write_mask_timed(mask);
    #[cfg(feature = "diagnostics")]
    tally(4, 1);
    for &(block, view) in &came {
        if GUARDS_STATE.absent.remove(block) && !view {
            GUARDS_STATE.foreign.insert(block);
        }
    }
    // The range's blocks that are neither clean nor known to be holes. A
    // frame asks about some 10 GB of view memory, 150,000 blocks, nearly all
    // clean.
    let mut written = Vec::new();
    for word in first / 64..last.div_ceil(64) {
        let known = GUARDS_STATE.clean.word(word) & !BESIDE.word(word) | GUARDS_STATE.absent.word(word);
        written.extend(BitsOf(!known & in_word(word * 64, first, last)).map(|bit| word * 64 + bit));
    }
    let mut run: Option<(usize, usize)> = None;
    for &block in &written {
        if let Some((from, to)) = run
            && to != block
        {
            protect(&GUARDS_STATE, from, to, mask);
            run = None;
            // Faults of the title's wait for the lock: each block is done on
            // its own, and looked at anew below.
            drop(locks);
            locks = GUARD_LOCKS.write_mask_timed(mask);
        }
        // Told as written by this, and read by the caller after.
        if BESIDE.take(block) {
            put_count(block).store(0, std::sync::atomic::Ordering::Relaxed);
        }
        if GUARDS_STATE.protected.contains(block) {
            // Read-only by way of another view of its page, or not clean
            // because one could not be made so. (Or clean, and bytes were put
            // in beside the guard: it stays.)
            if let Some((from, to)) = run.take() {
                protect(&GUARDS_STATE, from, to, mask);
            }
            if GUARDS_STATE.clean.contains(block) {
                continue;
            }
            if cover(&GUARDS_STATE, block, block + 1, mask, None, None) {
                GUARDS_STATE.clean.insert(block);
            }
        } else if !GUARDS_STATE.foreign.contains(block)
            && !GUARDS_STATE.left_alone(block)
            && !GUARDS_STATE.rests(block, rest)
        {
            run = Some((run.map_or(block, |r| r.0), block + 1));
        } else if let Some((from, to)) = run.take() {
            protect(&GUARDS_STATE, from, to, mask);
        }
    }
    if let Some((from, to)) = run {
        protect(&GUARDS_STATE, from, to, mask);
    }
    drop(locks);
    #[cfg(feature = "diagnostics")]
    crate::faultbook::note(crate::faultbook::What::Asked, first, last, written.len() as u64);
    Some(written)
}

/// The rest of [`guard`] with renderer port #6: per-stripe single-shard shared
/// lock, and a block's claim held while its state changes. Zero exclusive shard
/// writes even when holes become committed (`came`).
fn guard_shared(first: usize, last: usize, came: &[(usize, bool)], rest: std::time::Duration) -> Vec<usize> {
    if !came.is_empty() {
        // 零写锁更新刚提交的空洞块状态：单分片读锁 + 单块 `BUSY` 声明。
        let mut cached: Option<(usize, std::sync::RwLockReadGuard<'static, ()>)> = None;
        for &(block, view) in came {
            let shard = guard_shard_of(block);
            if cached.as_ref().is_none_or(|(s, _)| *s != shard) {
                drop(cached.take());
                cached = Some((shard, GUARD_LOCKS.read_one_timed(shard)));
            }
            let _claim = Claims::wait_one(block);
            if GUARDS_STATE.absent.remove(block) && !view {
                GUARDS_STATE.foreign.insert(block);
            }
        }
    }
    port6_count(P6_GUARDS, 1);
    #[cfg(feature = "diagnostics")]
    tally(4, 1);
    let mut written = Vec::new();
    let mut retry_cover: Vec<(usize, u64)> = Vec::new();
    if first < last {
        let a = first >> GUARD_SHARD_SHIFT;
        let b = (last - 1) >> GUARD_SHARD_SHIFT;
        let mut stripe_dirty = Vec::new();
        for stripe in a..=b {
            let s_from = first.max(stripe << GUARD_SHARD_SHIFT);
            let s_to = last.min((stripe + 1) << GUARD_SHARD_SHIFT);
            // 无锁快筛整 16 MiB 条带（至多 4 个 u64 字），干净/空洞条带零锁跳过。
            let mut any_dirty = false;
            for word in s_from / 64..s_to.div_ceil(64) {
                let mask = in_word(word * 64, s_from, s_to);
                let known = GUARDS_STATE.clean.word(word) & !BESIDE.word(word) | GUARDS_STATE.absent.word(word);
                if (!known & mask) != 0 {
                    any_dirty = true;
                    break;
                }
            }
            if !any_dirty {
                continue;
            }
            let shard = guard_shard_of_stripe(stripe);
            let held_mask = 1u64 << shard;
            let _lock = GUARD_LOCKS.read_one_timed(shard);
            stripe_dirty.clear();
            for word in s_from / 64..s_to.div_ceil(64) {
                let mask = in_word(word * 64, s_from, s_to);
                let known = GUARDS_STATE.clean.word(word) & !BESIDE.word(word) | GUARDS_STATE.absent.word(word);
                stripe_dirty.extend(BitsOf(!known & mask).map(|bit| word * 64 + bit));
            }
            written.extend_from_slice(&stripe_dirty);
            let mut run: Option<(usize, usize)> = None;
            for &block in &stripe_dirty {
                if let Some((from, to)) = run
                    && to != block
                {
                    protect_claimed(&GUARDS_STATE, from, to, held_mask, Some(&mut retry_cover));
                    run = None;
                }
                // Told as written by this, and read by the caller after.
                if BESIDE.take(block) {
                    put_count(block).store(0, std::sync::atomic::Ordering::Relaxed);
                }
                if GUARDS_STATE.protected.contains(block) {
                    if let Some((from, to)) = run.take() {
                        protect_claimed(&GUARDS_STATE, from, to, held_mask, Some(&mut retry_cover));
                    }
                    if GUARDS_STATE.clean.contains(block) {
                        continue;
                    }
                    // (No other claim is held here.)
                    let mut claims = Claims::wait_one(block);
                    if GUARDS_STATE.protected.contains(block)
                        && !GUARDS_STATE.clean.contains(block)
                        && cover(
                            &GUARDS_STATE,
                            block,
                            block + 1,
                            held_mask,
                            Some(&mut claims),
                            Some(&mut retry_cover),
                        )
                    {
                        GUARDS_STATE.clean.insert(block);
                    }
                } else if !GUARDS_STATE.foreign.contains(block)
                    && !GUARDS_STATE.left_alone(block)
                    && !GUARDS_STATE.rests(block, rest)
                {
                    run = Some((run.map_or(block, |r| r.0), block + 1));
                } else if let Some((from, to)) = run.take() {
                    protect_claimed(&GUARDS_STATE, from, to, held_mask, Some(&mut retry_cover));
                }
            }
            if let Some((from, to)) = run {
                protect_claimed(&GUARDS_STATE, from, to, held_mask, Some(&mut retry_cover));
            }
        }
    }
    if !retry_cover.is_empty() {
        // 跨分片别名 `try_read_shard` 仅在撞上罕见分片写锁时未命中；此时已释放全部单分片锁与声明，
        // 按升序 `read_mask_timed` 零写锁重补别名覆盖，消除伪 `!clean` 抖动。
        let mut mask = 0u64;
        for &(block, alias_shards) in &retry_cover {
            mask |= (1u64 << guard_shard_of(block)) | alias_shards;
        }
        let _locks = GUARD_LOCKS.read_mask_timed(mask);
        for &(block, _) in &retry_cover {
            let mut claims = Claims::wait_one(block);
            if GUARDS_STATE.protected.contains(block)
                && !GUARDS_STATE.clean.contains(block)
                && cover(&GUARDS_STATE, block, block + 1, mask, Some(&mut claims), None)
            {
                GUARDS_STATE.clean.insert(block);
            }
        }
    }
    #[cfg(feature = "diagnostics")]
    crate::faultbook::note(crate::faultbook::What::Asked, first, last, written.len() as u64);
    written
}

/// [`protect`] of `[from, to)` with the lock shared: of the blocks whose
/// claims can be had now, each run, its other views' blocks only where their
/// claims can be had too.
fn protect_claimed(
    g: &GuardsState,
    from: usize,
    to: usize,
    held_shards: u64,
    mut retry_cover: Option<&mut Vec<(usize, u64)>>,
) {
    let mut claims = Claims::none();
    let mut start = None;
    for block in from..to {
        if claims.try_one(block) {
            // Dekker 二次核验：占稳 `BUSY` claim 后再查 `LEFT_ALONE`，
            // 若并发 `kernel_writing` / `unmapping` 刚登记则立刻撤回 claim 并截断本段。
            if left_alone_block(block) {
                if let Some(s) = start.take() {
                    protect_run(g, s, block, held_shards, &mut claims, retry_cover.as_deref_mut());
                }
                claims.release_one(block);
                continue;
            }
            start.get_or_insert(block);
        } else if let Some(s) = start.take() {
            protect_run(g, s, block, held_shards, &mut claims, retry_cover.as_deref_mut());
        }
    }
    if let Some(s) = start {
        protect_run(g, s, to, held_shards, &mut claims, retry_cover);
    }
}

fn protect_run(
    g: &GuardsState,
    from: usize,
    to: usize,
    held_shards: u64,
    claims: &mut Claims,
    retry_cover: Option<&mut Vec<(usize, u64)>>,
) {
    #[cfg(feature = "diagnostics")]
    crate::faultbook::note(crate::faultbook::What::Taken, from, to, 0);
    protect_here(g, from, to);
    cover(g, from, to, held_shards, Some(claims), retry_cover);
}

/// Whether `[start, end)` is view memory. The title's views lie in
/// placeholders, mapped and unmapped block by block as it streams, so a
/// range can begin in a block that is not mapped right now: the first
/// pages of the range that are there decide. A range with nothing there
/// counts as a view (its blocks are noted absent, and looked at again when
/// the runtime maps them).
///
/// Looking at the first address only took such a range for "not a view":
/// its copy was marked not watched for good and copied whole at every
/// refresh, around its unmapped pages (run 54: 300 such ranges, 570 MB
/// copied a frame for them, 255 copies a frame reading around holes).
/// `VICTORY_GUARD_HOLES=0` looks at the first address only, as before.
fn is_view(start: usize, end: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_MAPPED, MEMORY_BASIC_INFORMATION, VirtualQuery,
    };
    static HOLES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let holes = *HOLES.get_or_init(|| std::env::var_os("VICTORY_GUARD_HOLES").is_none_or(|v| v != "0"));
    let mut at = start;
    loop {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
        if n == 0 {
            return false;
        }
        if info.Type == MEM_MAPPED {
            return true;
        }
        // Committed memory that is no view (the title's heaps, ours), or
        // the answer as it was before.
        if info.State == MEM_COMMIT || !holes {
            return false;
        }
        // A hole (a placeholder, or free): on to what follows it.
        let next = (info.BaseAddress as usize).saturating_add(info.RegionSize);
        if next <= at || next >= end {
            return true;
        }
        at = next;
    }
}

/// Makes blocks `[from, to)` read-only and notes them guarded and clean;
/// block by block if they span views, leaving out any that fail, and
/// noting those not committed (unmapped) absent. The same physical pages
/// at every other view of them are made read-only too: a write through
/// one of those is this memory written, and only a fault can say so.
/// `VICTORY_VIEW_GUARD=0` leaves the other views as they are, as before.
fn protect(g: &GuardsState, from: usize, to: usize, held_shards: u64) {
    #[cfg(feature = "diagnostics")]
    crate::faultbook::note(crate::faultbook::What::Taken, from, to, 0);
    protect_here(g, from, to);
    cover(g, from, to, held_shards, None, None);
}

/// Views of one page past which its views are not guarded together.
pub(crate) const MANY_VIEWS: usize = 64;

/// Whether all the views of a guarded page are guarded together
/// (`VICTORY_VIEW_GUARD`).
pub(crate) fn view_guard() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_GUARD").is_none_or(|v| v != "0"))
}

/// Diagnostics: blocks guarded together with their other views, blocks
/// opened because another view of theirs was written, and blocks opened
/// because a view of theirs was mapped; since the start.
#[cfg(feature = "diagnostics")]
pub(crate) static ALIASES: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Of the blocks `[from, to)`, which are read-only by our hand where they
/// can be: every other view of their pages is made read-only too. Where one
/// cannot be (the kernel writes through it now, or the runtime is changing
/// it), a write through it would not be seen: that block is not clean, and
/// told as written at every asking, until it can. Whether all are covered.
///
/// With the lock shared (renderer port #6), `claims` holds the claims of
/// `[from, to)`'s blocks, and gets those of the other views' blocks it can
/// have now; a view whose block's claim cannot be had is not covered.
/// `protect_alias` 对别名块的护栏覆盖结果。
enum AliasCover {
    /// 别名块已受保护。
    Covered,
    /// 别名块当前不可保护（`LEFT_ALONE` / 冷却期 / `BUSY` 竞争 / 非可写页）。
    Uncovered,
    /// 跨分片别名因目标分片正持独占写锁导致 `try_read_shard` 未命中，返回对应分片位。
    BlockedShard(u64),
}

fn cover(
    g: &GuardsState,
    from: usize,
    to: usize,
    held_shards: u64,
    mut claims: Option<&mut Claims>,
    mut retry_cover: Option<&mut Vec<(usize, u64)>>,
) -> bool {
    let mut all = true;
    for (page, others) in elsewhere(from * BLOCK, (to - from) * BLOCK) {
        let block = page / BLOCK;
        if !g.protected.contains(block) {
            continue; // not there, or not ours to guard
        }
        #[cfg(feature = "diagnostics")]
        ALIASES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        g.aliased.insert(block);
        let mut covered = true;
        let mut hard_uncovered = false;
        let mut blocked_shards = 0u64;
        let mut all_alias_shards = 0u64;
        for other in others {
            let ob = other / BLOCK;
            all_alias_shards |= 1u64 << guard_shard_of(ob);
            match protect_alias(g, ob, held_shards, claims.as_deref_mut()) {
                AliasCover::Covered => {}
                AliasCover::Uncovered => {
                    covered = false;
                    hard_uncovered = true;
                }
                AliasCover::BlockedShard(bit) => {
                    covered = false;
                    blocked_shards |= bit;
                }
            }
        }
        if !covered {
            all = false;
            g.clean.remove(block);
            if blocked_shards != 0
                && !hard_uncovered
                && let Some(retry) = retry_cover.as_deref_mut()
            {
                retry.push((block, all_alias_shards));
            }
        }
    }
    all
}

/// Makes `block` read-only: another view of a page a copy is about to take
/// through its own, so that a write through this one faults too. It is not
/// noted clean: the copies of title memory at this view have not taken the
/// page ([`guard`] tells such a block as written, then notes it clean).
/// One that is clean stays so: had the page been written since its copies
/// took it, [`open`] would have opened it. Whether it is read-only now.
fn protect_alias(
    g: &GuardsState,
    block: usize,
    held_shards: u64,
    mut claims: Option<&mut Claims>,
) -> AliasCover {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, PAGE_READWRITE, VirtualProtect};
    let shard = guard_shard_of(block);
    let cross_shard = held_shards & (1u64 << shard) == 0;
    // 跨分片别名（无论 `port_guard()` 开关与否）：统一非阻塞取目标分片读锁 + 临时 `BUSY` 声明；
    // 既与目标分片的 `!port_guard()` 写锁互斥，也与 `port_guard()` 共享声明线程按块互斥，且不被无关读锁误拒；
    // 声明顺序确保 LIFO 析构先清 `BUSY` 再放分片读锁，绝不死锁。
    let _cross_lock = if cross_shard {
        debug_assert!(claims.as_deref().is_none_or(|c| !c.holds(block)));
        match GUARD_LOCKS.try_read_shard(shard) {
            Some(l) => Some(l),
            None => return AliasCover::BlockedShard(1u64 << shard),
        }
    } else {
        None
    };
    let _cross_claim = if cross_shard {
        if !BUSY.try_set(block) {
            port6_count(P6_CLAIMS_MISSED, 1);
            return AliasCover::Uncovered;
        }
        Some(ScopedClaim(block))
    } else {
        None
    };
    let mut claimed_here = false;
    if !cross_shard
        && let Some(c) = claims.as_deref_mut()
        && !c.holds(block)
    {
        if !c.try_one(block) {
            // Another changes it now (a fault opens it): not covered.
            return AliasCover::Uncovered;
        }
        claimed_here = true;
    }
    // Dekker 二次核验：占稳 `BUSY` claim 后再查 `LEFT_ALONE`，命中时撤回本次 claim 且不修改状态。
    if left_alone_block(block) {
        if claimed_here
            && let Some(c) = claims
        {
            c.release_one(block);
        }
        return AliasCover::Uncovered;
    }
    g.aliased.insert(block);
    if g.protected.contains(block) {
        return AliasCover::Covered;
    }
    if g.rests(block, rest()) {
        return AliasCover::Uncovered;
    }
    // Ahead of the protection.
    PROTECTED.set(block);
    let mut old = 0;
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    // SAFETY: title view memory; only its protection changes.
    let done = unsafe { VirtualProtect((block * BLOCK) as *const _, BLOCK, PAGE_READONLY, &mut old) } != 0;
    #[cfg(feature = "diagnostics")]
    {
        tally(5, 1);
        tally(8, started.elapsed().as_nanos() as u64);
    }
    if done && matches!(old, PAGE_READWRITE | PAGE_READONLY) {
        g.protected.insert(block);
        #[cfg(feature = "diagnostics")]
        crate::faultbook::note(crate::faultbook::What::Alias, block, 0, 0);
        return AliasCover::Covered;
    }
    if done {
        // Not for us to guard: as it was.
        // SAFETY: as above.
        unsafe { VirtualProtect((block * BLOCK) as *const _, BLOCK, old, &mut old) };
    }
    PROTECTED.clear(block);
    AliasCover::Uncovered
}

/// [`protect`] for one range, without the other views of its pages.
fn protect_here(g: &GuardsState, from: usize, to: usize) {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, PAGE_READWRITE, VirtualProtect};
    let set = |from: usize, to: usize| {
        let mut old = 0;
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        // SAFETY: title view memory; only its protection changes.
        let mut done = unsafe {
            VirtualProtect(
                (from * BLOCK) as *const _,
                (to - from) * BLOCK,
                PAGE_READONLY,
                &mut old,
            ) != 0
        };
        if done && !matches!(old, PAGE_READWRITE | PAGE_READONLY) {
            // What is there is not for us to guard (code, or memory the
            // title protects itself): as it was.
            // SAFETY: as above.
            unsafe { VirtualProtect((from * BLOCK) as *const _, (to - from) * BLOCK, old, &mut old) };
            done = false;
        }
        #[cfg(feature = "diagnostics")]
        {
            tally(5, (to - from) as u64);
            tally(8, started.elapsed().as_nanos() as u64);
        }
        done
    };
    let note = |g: &GuardsState, from: usize, to: usize| {
        g.protected.insert_all(from..to);
        g.clean.insert_all(from..to);
    };
    // Ahead of the protection (`PROTECTED`).
    (from..to).for_each(|block| PROTECTED.set(block));
    if set(from, to) {
        note(g, from, to);
        return;
    }
    let mut uncommitted_until = from;
    for block in from..to {
        // (Not one question a block of a region that is not there.)
        if block >= uncommitted_until && set(block, block + 1) {
            note(g, block, block + 1);
            continue;
        }
        PROTECTED.clear(block);
        if block >= uncommitted_until {
            uncommitted_until = uncommitted_end(block);
            #[cfg(feature = "diagnostics")]
            tally(9, 1);
        }
        if block < uncommitted_until {
            g.absent.insert(block);
            if known_holes() && placeholder(block) {
                g.held.insert(block);
            }
        }
    }
}

/// Holes asked about (`VICTORY_HOLES_ONCE=<frames>`): by first block, the
/// hole's end ([`uncommitted_end`]) and the frame it was asked in; no two
/// overlap. Refreshes ask about holes in the title's streaming pools thousands
/// of times a frame. What the runtime maps, unmaps or commits forgets the holes
/// it touches; a commit it is not told of shows that many frames later at most.
static HOLES_ASKED: Mutex<std::collections::BTreeMap<usize, (usize, u64)>> = Mutex::new(std::collections::BTreeMap::new());

/// [`uncommitted_end`], or the answer for the hole holding `block` from fewer
/// than `VICTORY_HOLES_ONCE` frames ago.
fn uncommitted_end_cached(block: usize) -> usize {
    let frames = holes_once();
    if frames == 0 {
        return uncommitted_end(block);
    }
    let frame = crate::frame::current();
    if let Some((_, &(end, at))) = HOLES_ASKED.lock().unwrap_or_else(|e| e.into_inner()).range(..=block).next_back()
        && block < end
        && frame.saturating_sub(at) < frames
    {
        return end;
    }
    let end = uncommitted_end(block);
    if end > block {
        let mut holes = HOLES_ASKED.lock().unwrap_or_else(|e| e.into_inner());
        forget_holes_in(&mut holes, block, end);
        holes.insert(block, (end, frame));
    }
    end
}

/// How many frames a hole's answer stands (`VICTORY_HOLES_ONCE=<frames>`,
/// 30 unless given; 0: asked every time, as before; with `VICTORY_AB` naming
/// it, 30 frames in its phases).
fn holes_once() -> u64 {
    // (Tests map and free memory with no word to the runtime.)
    if cfg!(test) {
        return 0;
    }
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_HOLES_ONCE") {
        return if on { 30 } else { 0 };
    }
    static FRAMES: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *FRAMES.get_or_init(|| std::env::var("VICTORY_HOLES_ONCE").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(30))
}

/// What the runtime maps, unmaps or commits at `[at, at + len)`: the answers
/// for holes there no longer stand.
fn forget_holes(at: usize, len: usize) {
    forget_holes_batch(&[(at, len)]);
}

/// 批量遗忘 `runs` 覆盖的空洞缓存条目，整批仅锁一次 `HOLES_ASKED`。
fn forget_holes_batch(runs: &[(usize, usize)]) {
    if runs.is_empty() {
        return;
    }
    let mut holes = HOLES_ASKED.lock().unwrap_or_else(|e| e.into_inner());
    for &(at, len) in runs {
        forget_holes_in(&mut holes, at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
    }
}

/// Takes the holes overlapping blocks `[first, last)` out of `holes`.
fn forget_holes_in(holes: &mut std::collections::BTreeMap<usize, (usize, u64)>, first: usize, last: usize) {
    let before = holes.range(..first).next_back().filter(|(_, (end, _))| *end > first).map(|(&start, _)| start);
    let inside: Vec<usize> = holes.range(first..last).map(|(&start, _)| start).collect();
    for start in before.into_iter().chain(inside) {
        holes.remove(&start);
    }
}

/// The end (exclusive) of the whole uncommitted blocks starting at `block`.
fn uncommitted_end(block: usize) -> usize {
    use windows_sys::Win32::System::Memory::{
        MEM_FREE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery((block * BLOCK) as *const _, &mut info, size_of_val(&info)) };
    if n != 0 && matches!(info.State, MEM_RESERVE | MEM_FREE) {
        (info.BaseAddress as usize).saturating_add(info.RegionSize) / BLOCK
    } else {
        block
    }
}

/// Gives write access back to the guarded blocks of `[start, end)` and
/// notes them written; how many there were. The same physical pages at
/// every other view of them are written by that too (the write that faulted,
/// or is ours, `crate::host::copy_mapped`, goes through one view): they are
/// clean no longer, whether they are opened as well ([`open_one_view`]) or
/// not.
fn open(g: &GuardsState, start: usize, end: usize, held_shards: u64) -> usize {
    open_given(g, start, end, None, held_shards)
}

/// [`open`]; `given`: the blocks of the page's views, for a fault opening one
/// block with the lock shared, which holds their claims ([`open_faulted`]).
/// `held_shards` 限定只操作当前已持锁分片内的别名块，杜绝二次查询 `inplace::pages_of` 的 TOCTOU 越片访问。
fn open_given(
    g: &GuardsState,
    start: usize,
    end: usize,
    given: Option<&[usize]>,
    held_shards: u64,
) -> usize {
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    if first >= last {
        return 0;
    }
    let mut blocks: Vec<usize> = g.protected.range(first..last).collect();
    let here = blocks.len();
    let aliased: Vec<usize> = g.aliased.range(first..last).collect();
    if !aliased.is_empty() {
        let one = open_one_view();
        for block in aliased {
            g.aliased.remove(block);
            let others: Vec<usize> = match given {
                Some(given) => given.to_vec(),
                None => crate::inplace::pages_of(block * BLOCK).into_iter().map(|p| p / BLOCK).collect(),
            };
            for other in others {
                // 严格防 TOCTOU：并发新映射到未持锁分片的别名视图会由其自身的 `views_mapped_batch` 立即解护栏，
                // 此处绝不触碰未持锁分片的元数据或 `VirtualProtect`。
                if held_shards & (1u64 << guard_shard_of(other)) == 0 {
                    continue;
                }
                // A write through this view also updates any placed texture viewing the
                // same physical 64 KiB page at an aliased virtual address.
                crate::descriptor::host::remapped(other * BLOCK, BLOCK);
                if one {
                    // Before the first can be written.
                    g.clean.remove(other);
                    PUBLISHED.clear(other);
                    continue;
                }
                g.aliased.remove(other);
                if !(first..last).contains(&other) && g.protected.contains(other) {
                    blocks.push(other);
                }
            }
        }
        if blocks.len() > here {
            blocks.sort_unstable();
            blocks.dedup();
        }
        #[cfg(feature = "diagnostics")]
        ALIASES[1].fetch_add((blocks.len() - here) as u64, std::sync::atomic::Ordering::Relaxed);
    }
    unguard(g, &blocks);
    here
}

/// 仅对已持有升序 `BUSY` 声明的有序去重目标块集合 `targets`（及同样已被 `claims` 声明的别名）执行解护栏，
/// 严防共享模式下二次查询 `inplace::pages_of` 时误触并发新映射进未声明块或未持锁分片的视图。
fn open_blocks(g: &GuardsState, targets: &[usize], claims: &Claims) -> usize {
    if targets.is_empty() {
        return 0;
    }
    debug_assert!(targets.iter().all(|&b| claims.contains_sorted(b)));
    let mut blocks: Vec<usize> = targets.iter().copied().filter(|&b| g.protected.contains(b)).collect();
    let here = blocks.len();
    let aliased: Vec<usize> = targets.iter().copied().filter(|&b| g.aliased.contains(b)).collect();
    if !aliased.is_empty() {
        let one = open_one_view();
        for block in aliased {
            g.aliased.remove(block);
            let others: Vec<usize> = crate::inplace::pages_of(block * BLOCK).into_iter().map(|p| p / BLOCK).collect();
            for other in others {
                // 严格防 TOCTOU：只允许操作已持有分片读锁与 `BUSY` 声明的别名块；
                // 并发新映射进 `inplace::VIEWS` 的未声明视图会由其自身的 `views_mapped_batch` 立即解护栏。
                if !claims.contains_sorted(other) {
                    continue;
                }
                crate::descriptor::host::remapped(other * BLOCK, BLOCK);
                if one {
                    g.clean.remove(other);
                    PUBLISHED.clear(other);
                    continue;
                }
                g.aliased.remove(other);
                if targets.binary_search(&other).is_err() && g.protected.contains(other) {
                    blocks.push(other);
                }
            }
        }
        if blocks.len() > here {
            blocks.sort_unstable();
            blocks.dedup();
        }
        #[cfg(feature = "diagnostics")]
        ALIASES[1].fetch_add((blocks.len() - here) as u64, std::sync::atomic::Ordering::Relaxed);
    }
    unguard(g, &blocks);
    here
}

/// Gives write access back to `blocks`, guarded ones.
fn unguard(g: &GuardsState, blocks: &[usize]) {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_READONLY, PAGE_READWRITE, VirtualProtect, VirtualQuery,
    };
    if blocks.is_empty() {
        return;
    }
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    // All of them before the first can be written: a write through one is a
    // write of the others' bytes.
    for &block in blocks {
        g.protected.remove(block);
        g.clean.remove(block);
        PUBLISHED.clear(block);
    }
    let unguard_one = |block: usize| {
        let mut old = 0;
        #[cfg(test)]
        TEST_UNGUARD_VP_CALLS.with(|c| c.set(c.get() + 1));
        // SAFETY: a block we made read-only.
        unsafe {
            if VirtualProtect((block * BLOCK) as *const _, BLOCK, PAGE_READWRITE, &mut old) != 0
                && !matches!(old, PAGE_READONLY | PAGE_READWRITE)
            {
                // Not what we left there: the address is other memory's
                // (code's, say), which keeps its protection.
                VirtualProtect((block * BLOCK) as *const _, BLOCK, old, &mut old);
            }
        }
        PROTECTED.clear(block);
    };
    // 合并连续相邻 64 KiB 块：对 `count >= 2` 先用 `VirtualQuery` 按同保护连续上界切片，
    // 严防同分配内混合 `[RO, RX]` / `[RX, RO]` 区域被 `VirtualProtect` 仅回报首块 `old` 误改代码页权限。
    let mut i = 0;
    while i < blocks.len() {
        let run_start = blocks[i];
        let mut run_end = run_start.saturating_add(1);
        i += 1;
        while i < blocks.len() && blocks[i] == run_end {
            run_end = run_end.saturating_add(1);
            i += 1;
        }
        if run_end - run_start == 1 {
            unguard_one(run_start);
            continue;
        }
        let mut cur = run_start;
        while cur < run_end {
            // SAFETY: 纯只读查询本进程虚拟内存页属性。
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: 有效输出缓冲区与长度。
            let queried = unsafe {
                VirtualQuery((cur * BLOCK) as *const _, &mut info, size_of_val(&info)) != 0
            };
            let uniform_end = if queried {
                ((info.BaseAddress as usize).saturating_add(info.RegionSize) / BLOCK).min(run_end)
            } else {
                cur
            };
            if queried && info.State == MEM_COMMIT && uniform_end > cur {
                if matches!(info.Protect, PAGE_READONLY | PAGE_READWRITE) {
                    let span = uniform_end - cur;
                    let mut old = 0;
                    #[cfg(test)]
                    TEST_UNGUARD_VP_CALLS.with(|c| c.set(c.get() + 1));
                    // SAFETY: `VirtualQuery` 已证实 `[cur * BLOCK, uniform_end * BLOCK)` 为同保护已提交 RO/RW 连续区。
                    let ok = unsafe {
                        VirtualProtect(
                            (cur * BLOCK) as *const _,
                            span * BLOCK,
                            PAGE_READWRITE,
                            &mut old,
                        ) != 0
                    };
                    if ok {
                        if !matches!(old, PAGE_READONLY | PAGE_READWRITE) {
                            let mut tmp = 0;
                            // SAFETY: 复原并发变更后的同一连续区间。
                            unsafe {
                                VirtualProtect((cur * BLOCK) as *const _, span * BLOCK, old, &mut tmp);
                            }
                        }
                        for block in cur..uniform_end {
                            PROTECTED.clear(block);
                        }
                    } else {
                        for block in cur..uniform_end {
                            unguard_one(block);
                        }
                    }
                } else {
                    // 非常规保护区（如代码页 `PAGE_EXECUTE_READ`）：完全跳过 `VirtualProtect`，消除短暂失权窗口。
                    for block in cur..uniform_end {
                        PROTECTED.clear(block);
                    }
                }
                cur = uniform_end;
            } else {
                unguard_one(cur);
                cur += 1;
            }
        }
    }
    #[cfg(feature = "diagnostics")]
    tally(8, started.elapsed().as_nanos() as u64);
}

/// Before our own write into title memory `[at, at + len)` through the
/// kernel (which does not fault into our handler): opens its guarded blocks.
/// The runtime calls it (as `kernel_will_write`) before the title's kernel
/// reads into its own memory.
pub fn writing(at: usize, len: usize) {
    // The length is the title's (`fread`'s size times count, saturated).
    let first = at / BLOCK;
    let last = at.saturating_add(len).div_ceil(BLOCK);
    disarm_cold_pages(first, last, true, true, false);
    if first < last && (!light() || PROTECTED.any(first, last)) {
        let end = at.saturating_add(len);
        let opened = with_guards_access(&[(first, last)], SCAN_WRITING, true, true, true, |access| match access {
            GuardAccess::Shared(targets, claims) => open_blocks(&GUARDS_STATE, &targets, claims),
            GuardAccess::Exclusive(wmask) => open(&GUARDS_STATE, at, end, wmask),
        })
        .unwrap_or(0);
        #[cfg(feature = "diagnostics")]
        {
            tally(6, opened as u64);
            crate::faultbook::note(crate::faultbook::What::Ours, first, last, opened as u64);
        }
        let _ = opened;
    }
    // A placed texture there changes with no descriptor written.
    crate::descriptor::host::remapped(at, len);
}

/// Like [`writing`], plus notifies any other title virtual addresses that map
/// the same physical 64 KiB pages (`crate::inplace::shown_elsewhere`). Used by
/// DirectStorage plain-address reads (`PAGE_DESTINATION == 0`) so placed
/// textures viewing the same physical pages at aliased VAs re-upload promptly.
pub fn writing_with_aliases(at: usize, len: usize) {
    writing(at, len);
    if len == 0 {
        return;
    }
    let end = at.saturating_add(len);
    let aliases = crate::inplace::shown_elsewhere(at & !(BLOCK - 1), end);
    if aliases.is_empty() {
        return;
    }
    let mut pages: Vec<usize> = aliases.into_iter().flat_map(|(_, others)| others).collect();
    pages.sort_unstable();
    pages.dedup();
    let mut i = 0;
    while i < pages.len() {
        let start = pages[i];
        let mut run_end = start.saturating_add(BLOCK);
        i += 1;
        while i < pages.len() && pages[i] == run_end {
            run_end = run_end.saturating_add(BLOCK);
            i += 1;
        }
        writing(start, run_end - start);
    }
}

/// The kernel writes title memory `[at, at + len)` until what this returns
/// is dropped ([`kernel_writing`]).
pub struct KernelWrite(usize, usize);

/// The runtime is about to have the kernel write title memory
/// `[at, at + len)` (a file read): its guarded blocks are opened, as by
/// [`writing`], and no refresh guards them again before what this returns is
/// dropped, at the end of that call. One that did would make the kernel's
/// write fail (the kernel does not fault into our handler): a read cut
/// short, which the title takes for what the file holds.
pub fn kernel_writing(at: usize, len: usize) -> KernelWrite {
    let (first, last) = (at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
    let track_kernel = len != 0 && first < last;
    // 先写独立叶锁 `LEFT_ALONE` 并立即释锁（绝不持 `LEFT_ALONE` 求护栏分片锁或 `COLD_WATCH`），
    // 再按顺序撤除冷护栏并进入受影响分片读锁；`port_guard()` 稳态全程零分片写锁。
    if track_kernel {
        left_alone_push_kernel(first, last);
    }
    let kw = KernelWrite(first, if track_kernel { last } else { first });
    if first < last {
        disarm_cold_pages(first, last, true, true, false);
        let end = at.saturating_add(len);
        let _ = with_guards_access_ext(
            &[(first, last)],
            SCAN_KERNEL,
            true,
            true,
            true,
            || {
                // `census::disarm` 依赖与 `census_arm`（持全部护栏分片写锁）的互斥序。
                crate::census::disarm(at, len);
            },
            |access| match access {
                GuardAccess::Shared(targets, claims) => {
                    open_blocks(&GUARDS_STATE, &targets, claims);
                    if len != 0 {
                        for block in targets {
                            GUARDS_STATE.absent.remove(block);
                            if GUARDS_STATE.held.remove(block) {
                                PUBLISHED.clear(block);
                            }
                        }
                    }
                }
                GuardAccess::Exclusive(wmask) => {
                    #[cfg(test)]
                    TEST_KERNEL_GUARDS_WRITES.with(|c| c.set(c.get() + 1));
                    open(&GUARDS_STATE, at, end, wmask);
                    if len != 0 {
                        // Nothing known of them stands while they are left alone.
                        let absent: Vec<usize> = GUARDS_STATE.absent.range(first..last).collect();
                        for block in absent {
                            GUARDS_STATE.absent.remove(block);
                            if GUARDS_STATE.held.remove(block) {
                                PUBLISHED.clear(block);
                            }
                        }
                        let held: Vec<usize> = GUARDS_STATE.held.range(first..last).collect();
                        for block in held {
                            GUARDS_STATE.held.remove(block);
                            PUBLISHED.clear(block);
                        }
                    }
                }
            },
        );
    }
    crate::descriptor::host::remapped(at, len);
    kw
}

/// For the census ([`crate::census::arm`]): runs `f` holding every guard shard
/// alone (in ascending `0..64` order), so that no block's protection changes meanwhile.
pub(crate) fn census_arm(f: impl FnOnce(&dyn Fn(usize) -> bool)) {
    let _locks = GUARD_LOCKS.write_all();
    let busy = |at: usize| {
        let block = at / BLOCK;
        PROTECTED.any(block, block + 1)
            || COLD_ARMED.any(block, block + 1)
            || GUARDS_STATE.protected.contains(block)
            || left_alone_kernel_block(block)
    };
    f(&busy);
}

impl Drop for KernelWrite {
    fn drop(&mut self) {
        if self.0 == self.1 {
            return;
        }
        left_alone_remove_kernel(self.0, self.1);
    }
}

/// What `VICTORY_PAGE_WRITES` asks to be done with a write the guards do
/// not see once its bytes are there ([`title_memory_written`]), as bits:
/// 1, the guarded blocks under it are opened and count as written (host
/// copies of buffers and textures read through tables take them again);
/// 2, the placed textures picked by index that lie under it are due again;
/// 4, both also for reads to plain addresses when they have finished.
/// Unset or `guards`: bit 1 alone. `0`: nothing, counted only (the default
/// until run 199). `1`: bits 1 and 2. `slots`: bit 2 alone. `all`:
/// everything.
/// (Bit 1 by default: in every run 10,000 to 50,000 guarded blocks of host
/// copies lay under such writes and kept the bytes from before; runs 197
/// and 198 opened them, 9,766 and 10,796 blocks, with nothing worse for
/// it. Bit 2 makes texture slots due and is the one that flooded the
/// queue in an earlier form: still asked for by name.)
pub(crate) fn page_writes() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_PAGE_WRITES").as_deref().map(str::trim) {
        Ok("0") => 0,
        Ok("1") => 3,
        Ok("slots") => 2,
        Ok("all") => 7,
        _ => 1,
    })
}

/// Since the start: writes into physical pages through the runtime's own
/// views that landed at addresses the title has mapped (one for each run
/// of addresses); their bytes; guarded blocks that lay under them (host
/// copies that would otherwise keep the bytes from before); reads to
/// plain addresses that finished.
pub(crate) static WRITTEN: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// The bytes of a write the guards do not see are there: title memory
/// `[at, at + len)`. `pages`: DirectStorage wrote them into physical pages
/// through a view of the runtime's own, and this is an address where the
/// title has those pages mapped (no title address faulted, nothing was
/// mapped or unmapped; the shortcut this file's header names). Otherwise a
/// read to a plain address has finished, of which [`writing`] was told
/// before it began.
///
/// Upstream's c75fdba does the same for its trackers (its `Writing` marks
/// the pages once more when dropped; page destinations are reported at
/// each address showing them). Here it is counted always and acted on as
/// [`page_writes`] says. Called without the runtime's page-table lock;
/// takes the guards' lock, then, alone, the lock of the ranges kept for
/// the texture pass.
pub fn title_memory_written(at: usize, len: usize, pages: bool) {
    use std::sync::atomic::Ordering::Relaxed;
    if len == 0 {
        return;
    }
    let end = at.saturating_add(len);
    disarm_cold_pages(at / BLOCK, end.div_ceil(BLOCK), true, true, false);
    let mode = page_writes();
    if pages {
        WRITTEN[0].fetch_add(1, Relaxed);
        WRITTEN[1].fetch_add(len as u64, Relaxed);
    } else {
        WRITTEN[3].fetch_add(1, Relaxed);
        if mode & 4 == 0 {
            return;
        }
    }
    let (first, last) = (at / BLOCK, end.div_ceil(BLOCK));
    if first < last && PROTECTED.any(first, last) {
        let _ = with_guards_access(&[(first, last)], SCAN_WRITING, true, true, false, |access| match access {
            GuardAccess::Shared(targets, claims) => {
                let guarded = targets.iter().filter(|&&b| GUARDS_STATE.protected.contains(b)).count() as u64;
                if pages {
                    WRITTEN[2].fetch_add(guarded, Relaxed);
                }
                if mode & 1 != 0 && guarded != 0 {
                    open_blocks(&GUARDS_STATE, &targets, claims);
                }
            }
            GuardAccess::Exclusive(wmask) => {
                let guarded = GUARDS_STATE.protected.range(first..last).count() as u64;
                if pages {
                    WRITTEN[2].fetch_add(guarded, Relaxed);
                }
                if mode & 1 != 0 && guarded != 0 {
                    open(&GUARDS_STATE, at, end, wmask);
                }
            }
        });
    }
    // A placed texture there changed with no descriptor written.
    crate::descriptor::host::page_written(at, len);
}

/// 批量处理运行时新映射视图（由 `crate::inplace::title_memory_views_batch` 在单次 `VIEWS.write()` 中收集区间后调用）：
/// 对别名区间通知置放贴图刷新，并仅在命中 `PROTECTED` 块时批量解护栏（`port_guard()` 稳态走分片读锁 + `BUSY` 声明）。
pub(crate) fn views_mapped_batch(aliased_ranges: &[(usize, usize)], guard_ranges: &[(usize, usize)]) {
    // If these physical pages are aliased across multiple virtual views, notify
    // placed texture slots at every alias so textures filled via a temporary
    // write-alias mapping re-upload immediately instead of staying black/stale.
    for &(at, n) in aliased_ranges {
        crate::descriptor::host::remapped(at, n);
    }
    if !view_guard() || guard_ranges.is_empty() {
        return;
    }
    // (A block is noted in `PROTECTED` ahead of the look at its page's views
    // that did not find this one yet.)
    if !guard_ranges
        .iter()
        .any(|&(at, n)| n != 0 && PROTECTED.any(at / BLOCK, at.saturating_add(n).div_ceil(BLOCK)))
    {
        return;
    }
    let block_runs = byte_runs_to_block_runs(guard_ranges);
    if block_runs.is_empty() {
        return;
    }
    // All of them, once one is guarded: another may have been made clean
    // since that look, relying on those that are opened here. And all
    // together: none may be writable while another is clean (who asks about
    // that one by its bits takes no lock).
    let _ = with_guards_access(&block_runs, SCAN_VIEWS_MAPPED, false, true, false, |access| {
        let mut blocks: Vec<usize> = match access {
            GuardAccess::Shared(targets, _) => targets
                .into_iter()
                .filter(|&b| GUARDS_STATE.protected.contains(b))
                .collect(),
            GuardAccess::Exclusive(_) => {
                let mut out = Vec::new();
                for &(first, last) in &block_runs {
                    out.extend(GUARDS_STATE.protected.range(first..last));
                }
                if out.len() > 1 {
                    out.sort_unstable();
                    out.dedup();
                }
                out
            }
        };
        if blocks.len() > 1 {
            blocks.sort_unstable();
            blocks.dedup();
        }
        #[cfg(feature = "diagnostics")]
        ALIASES[2].fetch_add(blocks.len() as u64, std::sync::atomic::Ordering::Relaxed);
        unguard(&GUARDS_STATE, &blocks);
    });
}

/// The runtime is about to unmap a view of which it maps a part again at
/// once ([`title_memory_unmapping`] of all of it comes next): the title's
/// threads may write through that part before we are told of it
/// ([`views_mapped_batch`]). What is guarded of its pages at other views is opened,
/// and not guarded again before the change is done ([`Remapping`]).
pub fn title_memory_splitting(at: usize, len: usize) {
    let others: Vec<usize> = elsewhere(at, len).into_iter().flat_map(|(_, others)| others).collect();
    if others.is_empty() {
        return;
    }
    if CHANGING.get().0 {
        CHANGING.set((true, true));
        left_alone_push_changing_blocks(&others);
    }
    let first = at / BLOCK;
    let last = at.saturating_add(len).div_ceil(BLOCK);
    let other_blocks: Vec<usize> = others.iter().map(|&other| other / BLOCK).collect();
    let mut wmask = guard_shards_of(first, last) | guard_shards_of_blocks(&other_blocks);
    let _locks = loop {
        let locks = GUARD_LOCKS.write_mask(wmask);
        let mut extra = 0u64;
        if first < last && GUARDS_STATE.aliased.0.any(first, last) {
            for b in GUARDS_STATE.aliased.range(first..last) {
                for p in crate::inplace::pages_of(b * BLOCK) {
                    let bit = 1u64 << guard_shard_of(p / BLOCK);
                    if wmask & bit == 0 {
                        extra |= bit;
                    }
                }
            }
        }
        for &ob in &other_blocks {
            if GUARDS_STATE.aliased.contains(ob) {
                for p in crate::inplace::pages_of(ob * BLOCK) {
                    let bit = 1u64 << guard_shard_of(p / BLOCK);
                    if wmask & bit == 0 {
                        extra |= bit;
                    }
                }
            }
        }
        if extra == 0 {
            break locks;
        }
        drop(locks);
        wmask |= extra;
    };
    // (The view itself too: the part that stays is read-only until then. And
    // all of them told as written before the first is writable.)
    for &ob in &other_blocks {
        GUARDS_STATE.clean.remove(ob);
        PUBLISHED.clear(ob);
    }
    open(&GUARDS_STATE, at, at.saturating_add(len), wmask);
    for other in others {
        open(&GUARDS_STATE, other, other + BLOCK, wmask);
    }
}

/// Held shared by a read of title memory in place, and alone by the runtime
/// while it changes what title memory shows.
///
/// The runtime does not change a mapping in one step. To unmap one page of
/// a view it unmaps the whole view and maps what stays again
/// (`xmem.rs` `unmap`), and a view it maps is a reservation until the next
/// call commits it (`map`, then `commit`). For that moment pages the title
/// never gave up are "reserved, never committed", and a thread reading
/// them in place takes an access violation: run 71 in `Layout::detile`,
/// run 74 in the hash before it, both under `Staging::refresh_now`, which
/// had asked whether the texture was all mapped and been told yes. Asking
/// cannot help; not changing the mapping while such a read is under way
/// does.
static MAPPING: std::sync::RwLock<()> = std::sync::RwLock::new(());

/// What the runtime holds while it changes what title memory shows
/// ([`title_memory_remapping`]).
pub struct Remapping(#[allow(dead_code)] std::sync::RwLockWriteGuard<'static, ()>);

impl Drop for Remapping {
    fn drop(&mut self) {
        // The change is done: what is there now may be guarded.
        if CHANGING.replace((false, false)).1 {
            left_alone_clear_changing();
        }
        CHANGES.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }
}

/// How often the runtime began or ended a change of what title memory
/// shows: odd while one is under way.
static CHANGES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

thread_local! {
    /// This thread holds [`Remapping`]; and put blocks in
    /// [`LeftAlone::changing`].
    static CHANGING: std::cell::Cell<(bool, bool)> = const { std::cell::Cell::new((false, false)) };
}

/// For [`again_after_change`]: to be asked before what may fail.
pub(crate) fn changes() -> u64 {
    CHANGES.load(std::sync::atomic::Ordering::SeqCst)
}

/// `f` failed to read or write title memory, at some time since [`changes`]
/// said `since`. If the runtime changed a mapping in that time, the pages
/// may have been away for that moment only ([`MAPPING`]): again, when the
/// change is done. Whether `f` did it.
pub(crate) fn again_after_change(since: u64, mut f: impl FnMut() -> bool) -> bool {
    let mut since = since;
    for _ in 0..4 {
        let now = change_done();
        if now == since {
            return false;
        }
        since = now;
        if f() {
            return true;
        }
    }
    false
}

/// Returns when the change of a mapping that is under way, if one is, is
/// over (or has been going on for 2 ms): pages it took away for its moment
/// are back. Another may have begun.
pub(crate) fn change_over() {
    let now = changes();
    if now.is_multiple_of(2) {
        return;
    }
    let started = std::time::Instant::now();
    let mut tries = 0u32;
    while changes() == now && started.elapsed().as_millis() < 2 {
        tries += 1;
        if tries <= 16 {
            std::hint::spin_loop();
        } else if tries <= 64 {
            std::thread::yield_now();
        } else {
            // SAFETY: yields remainder of timeslice instead of burning a core.
            unsafe { windows_sys::Win32::System::Threading::Sleep(1) };
        }
    }
}

/// [`changes`], when no change is under way (or one has been for a second).
fn change_done() -> u64 {
    let mut tries = 0;
    let mut started = None;
    loop {
        let now = changes();
        if now.is_multiple_of(2) {
            return now;
        }
        tries += 1;
        if tries < 16 {
            std::hint::spin_loop();
            continue;
        }
        if started.get_or_insert_with(std::time::Instant::now).elapsed().as_secs() >= 1 {
            return now;
        }
        // SAFETY: gives the processor to another thread.
        unsafe { windows_sys::Win32::System::Threading::Sleep(u32::from(tries > 48)) };
    }
}

/// Faults of title threads that met a change of mapping and went on after
/// it ([`came_back`]).
static MET: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A title thread's access to `at` (`write`: a write) faulted. Whether it
/// can be made now: if a change of mapping is under way, after it.
///
/// The console changes one page's mapping and no other's. Here the rest of
/// a view is unmapped and mapped again ([`MAPPING`]), and a title thread that
/// uses a page of it just then, which the title never gave up, faulted
/// ("reserved, never committed", or read-only for the moment between our
/// forgetting a guarded block and its unmapping). It waits here instead.
/// Memory that is not there with no change under way is not waited for.
fn came_back(at: usize, write: bool) -> bool {
    let there = || {
        if !write {
            return readable_view(at);
        }
        // (A refresh may have guarded the page that came back.)
        open_faulted(at).0 != 0 || writable(at)
    };
    let before = changes();
    if there() || again_after_change(before, there) {
        MET.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return true;
    }
    false
}

/// Whether `at` is in a committed page of a view that can be read.
fn readable_view(at: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_MAPPED, MEMORY_BASIC_INFORMATION, PAGE_READONLY, PAGE_READWRITE, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    n != 0
        && info.State == MEM_COMMIT
        && info.Type == MEM_MAPPED
        && matches!(info.Protect, PAGE_READONLY | PAGE_READWRITE)
}

/// Title memory that could not be written with what was to go there (what a
/// shader wrote, a title's copy): counted, and said at the 1st, 2nd, 4th, 8th
/// and so on. A page the title unmapped loses nothing by it; a page that is
/// there does.
pub(crate) fn lost(what: &'static str, at: usize, len: usize) {
    static LOST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = LOST.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        let there = writable(at);
        tracing::warn!(n, what, at = format_args!("{at:#x}"), len, there, "title memory not written");
    }
}


/// The runtime is about to map, unmap or move physical pages of title
/// memory: until what it returns is dropped, no read of title memory in
/// place is under way and none begins ([`title_memory_reading`]). Taken
/// around the whole change, the unmapping and the mapping again.
pub fn title_memory_remapping() -> Remapping {
    // For the title's own threads ([`came_back`]).
    install();
    let met = MET.load(std::sync::atomic::Ordering::Relaxed);
    if met != 0 {
        static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if met >= 2 * SAID.load(std::sync::atomic::Ordering::Relaxed) {
            SAID.store(met, std::sync::atomic::Ordering::Relaxed);
            tracing::info!(met, "accesses of title threads that waited for a change of mapping");
        }
    }
    let changing = MAPPING.write().unwrap_or_else(|e| e.into_inner());
    CHANGES.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    CHANGING.set((true, false));
    Remapping(changing)
}

/// What a read of title memory in place holds ([`title_memory_reading`]).
pub struct Reading(#[allow(dead_code)] std::sync::RwLockReadGuard<'static, ()>);

/// For reading title memory in place: until what it returns is dropped,
/// the runtime changes no mapping, so memory found mapped stays mapped.
/// Not to be taken twice by one thread, nor held across anything that
/// maps title memory.
pub fn title_memory_reading() -> Reading {
    Reading(MAPPING.read().unwrap_or_else(|e| e.into_inner()))
}

/// [`title_memory_reading`] if it can be had at once: `None` while the
/// runtime changes a mapping (or waits to), for a caller that has another
/// way to read and would rather not wait.
pub fn title_memory_reading_now() -> Option<Reading> {
    match MAPPING.try_read() {
        Ok(guard) => Some(Reading(guard)),
        Err(std::sync::TryLockError::Poisoned(e)) => Some(Reading(e.into_inner())),
        Err(std::sync::TryLockError::WouldBlock) => None,
    }
}

/// The runtime mapped title memory `[at, at + len)`: what it shows is new,
/// so it is no longer guarded (nor known unmapped), and read-write.
///
/// The view is there before we are told of it, and a copy's refresh on
/// another thread may have guarded its blocks in between (it finds blocks
/// it knew absent committed, and holds [`GUARD_LOCKS`], which we wait for).
/// Forgetting such a block and leaving it read-only would make the title's
/// next write to it an access violation nobody takes (`on_write` finds it
/// neither guarded nor writable) and a kernel read into it fail, so the
/// write access is given back.
/// Monotonic epoch bumped whenever title memory mappings are unmapped, freed,
/// remapped, or split.
static REMAP_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// Current title-memory mapping epoch (`Acquire`).
#[allow(dead_code)]
#[inline]
pub(crate) fn remap_epoch() -> u64 {
    REMAP_EPOCH.load(std::sync::atomic::Ordering::Acquire)
}

#[inline]
fn bump_remap_epoch() {
    REMAP_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
}

pub fn title_memory_remapped(at: usize, len: usize) {
    title_memory_remapped_batch(&[(at, len)]);
}

/// 批量通知运行时已完成多段客体内存重映射：整批仅递增一次 `REMAP_EPOCH`、单次扫/锁
/// `WATCHED_RES` / `HOLES_ASKED` / `inplace::VIEWS`，且在 `port_guard()` 下走分片读锁 + `BUSY` 声明零写锁清理。
pub fn title_memory_remapped_batch(runs: &[(usize, usize)]) {
    if runs.is_empty() {
        return;
    }
    invalidate_watched_res_batch(runs);
    disarm_cold_runs_batch(runs, true);
    bump_remap_epoch();
    for &(at, len) in runs {
        crate::host::card_steps::invalidate_mapped_range(at, len);
    }
    forget_holes_batch(runs);
    for &(at, len) in runs {
        crate::texback::remapped(at, len);
    }
    notify_title_memory_changed_batch(runs);
    let block_runs = byte_runs_to_block_runs(runs);
    if block_runs.is_empty() {
        return;
    }
    let _ = with_guards_access(&block_runs, SCAN_CHANGED, false, true, false, |access| match access {
        GuardAccess::Shared(targets, claims) => {
            for &block in &targets {
                GUARDS_STATE.absent.remove(block);
                if GUARDS_STATE.held.remove(block) {
                    PUBLISHED.clear(block);
                }
                GUARDS_STATE.foreign.remove(block);
                GUARDS_STATE.aliased.remove(block);
            }
            open_blocks(&GUARDS_STATE, &targets, claims);
        }
        GuardAccess::Exclusive(wmask) => {
            #[cfg(test)]
            TEST_CHANGED_GUARDS_WRITES.with(|c| c.set(c.get() + 1));
            clear_changed_metadata_runs(&block_runs);
            for &(at, len) in runs {
                open(&GUARDS_STATE, at, at.saturating_add(len), wmask);
            }
        }
    });
}

/// The runtime is about to unmap title memory `[at, at + len)`: it is
/// nothing of ours any more. Its protection goes with it. Until the change
/// is done ([`Remapping`]) no refresh guards what is there: one that did
/// before the unmapping would leave the address guarded, clean and known by
/// its bits ([`PUBLISHED`]) with no view behind it.
pub fn title_memory_unmapping(at: usize, len: usize) {
    title_memory_unmapping_batch(&[(at, len)]);
}

/// 批量通知运行时即将解映射多段客体内存：压缩 `WATCHED_RES` / `HOLES_ASKED` / `inplace::VIEWS`；
/// `CHANGING` 激活时先登记独立叶锁 `LEFT_ALONE`，`port_guard()` 下全程分片读锁 + `BUSY` 声明零写锁清理。
pub fn title_memory_unmapping_batch(runs: &[(usize, usize)]) {
    if runs.is_empty() {
        return;
    }
    // 先写独立叶锁 `LEFT_ALONE.changing` 再立即释锁，与并发 `protect_claimed` / `arm_cold_range` 形成 Dekker 闭环。
    let under_changing = CHANGING.get().0;
    if under_changing && left_alone_push_changing_runs(runs) {
        CHANGING.set((true, true));
    }
    invalidate_watched_res_batch(runs);
    disarm_cold_runs_batch(runs, false);
    bump_remap_epoch();
    for &(at, len) in runs {
        crate::host::card_steps::invalidate_mapped_range(at, len);
    }
    forget_holes_batch(runs);
    for &(at, len) in runs {
        crate::texback::remapped(at, len);
        forget_views(at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
    }
    notify_title_memory_changed_batch(runs);
    let block_runs = byte_runs_to_block_runs(runs);
    let cutoff = if block_runs.is_empty() {
        current_asking()
    } else {
        with_guards_access(&block_runs, SCAN_CHANGED, false, under_changing, false, |access| {
            match access {
                GuardAccess::Shared(targets, _) => {
                    for block in targets {
                        GUARDS_STATE.absent.remove(block);
                        GUARDS_STATE.held.remove(block);
                        GUARDS_STATE.foreign.remove(block);
                        GUARDS_STATE.aliased.remove(block);
                        GUARDS_STATE.protected.remove(block);
                        GUARDS_STATE.clean.remove(block);
                        PUBLISHED.clear(block);
                        PROTECTED.clear(block);
                    }
                }
                GuardAccess::Exclusive(_) => {
                    #[cfg(test)]
                    TEST_CHANGED_GUARDS_WRITES.with(|c| c.set(c.get() + 1));
                    clear_changed_metadata_runs(&block_runs);
                    for &(first, last) in &block_runs {
                        let blocks: Vec<usize> = GUARDS_STATE.protected.range(first..last).collect();
                        for block in blocks {
                            GUARDS_STATE.protected.remove(block);
                            GUARDS_STATE.clean.remove(block);
                            PUBLISHED.clear(block);
                            PROTECTED.clear(block);
                        }
                    }
                }
            }
            current_asking()
        })
        .unwrap_or_else(|fast_cutoff| fast_cutoff)
    };
    forget_notes_runs(runs, cutoff);
}

/// The title is about to free or decommit memory of its own,
/// `[at, at + len)`, or with no length the whole allocation at `at`: what
/// was noted of its blocks (guarded, clean, absent) would be taken for true
/// of the next memory at the address.
pub fn title_memory_freed(at: usize, len: usize) {
    // 先在无锁状态下确定真实字节区间 `[at, alloc_end_bytes)`，绝不在持锁期间做 `VirtualQuery`。
    let alloc_end_bytes = if len != 0 {
        at.saturating_add(len)
    } else {
        allocation_end(at, at)
    };
    let first = at / BLOCK;
    let end = alloc_end_bytes.div_ceil(BLOCK);
    let has_span = alloc_end_bytes > at && first < end;
    let inv_len = if alloc_end_bytes > at { alloc_end_bytes - at } else { len };
    invalidate_watched_res(at, inv_len);
    disarm_cold_pages(
        first,
        if has_span { end } else { first.saturating_add(1) },
        has_span,
        false,
        true,
    );
    bump_remap_epoch();
    crate::host::card_steps::invalidate_mapped_range(at, inv_len);
    if !has_span {
        return;
    }
    forget_views(first, end);
    forget_holes_batch(&[(at, alloc_end_bytes - at)]);
    let cutoff = with_guards_access(&[(first, end)], SCAN_CHANGED, true, true, false, |access| {
        match access {
            GuardAccess::Shared(targets, claims) => {
                for &block in &targets {
                    GUARDS_STATE.absent.remove(block);
                    if GUARDS_STATE.held.remove(block) {
                        PUBLISHED.clear(block);
                    }
                    GUARDS_STATE.foreign.remove(block);
                }
                open_blocks(&GUARDS_STATE, &targets, claims);
                for block in targets {
                    GUARDS_STATE.clean.remove(block);
                    PUBLISHED.clear(block);
                    GUARDS_STATE.aliased.remove(block);
                }
            }
            GuardAccess::Exclusive(wmask) => {
                #[cfg(test)]
                TEST_FREED_GUARDS_WRITES.with(|c| c.set(c.get() + 1));
                let absent: Vec<usize> = GUARDS_STATE.absent.range(first..end).collect();
                for block in absent {
                    GUARDS_STATE.absent.remove(block);
                    if GUARDS_STATE.held.remove(block) {
                        PUBLISHED.clear(block);
                    }
                }
                let held: Vec<usize> = GUARDS_STATE.held.range(first..end).collect();
                for block in held {
                    GUARDS_STATE.held.remove(block);
                    PUBLISHED.clear(block);
                }
                let foreign: Vec<usize> = GUARDS_STATE.foreign.range(first..end).collect();
                for block in foreign {
                    GUARDS_STATE.foreign.remove(block);
                }
                // (Memory that is still a view is not freed by that call, which fails:
                // it must not stay read-only.)
                open(&GUARDS_STATE, at, alloc_end_bytes, wmask);
                let clean: Vec<usize> = GUARDS_STATE.clean.range(first..end).collect();
                for block in clean {
                    GUARDS_STATE.clean.remove(block);
                    PUBLISHED.clear(block);
                }
                let aliased: Vec<usize> = GUARDS_STATE.aliased.range(first..end).collect();
                for block in aliased {
                    GUARDS_STATE.aliased.remove(block);
                }
            }
        }
        current_asking()
    })
    .unwrap_or_else(|fast_cutoff| fast_cutoff);
    forget_notes_pages(first, end, cutoff);
}

/// The end of the allocation at `at`, if `inside` lies in it; else `at`.
fn allocation_end(at: usize, inside: usize) -> usize {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    let ask = |address: usize| {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(address as *const _, &mut info, size_of_val(&info)) };
        (n != 0 && info.AllocationBase as usize == at)
            .then(|| (info.BaseAddress as usize).saturating_add(info.RegionSize))
    };
    let mut end = at;
    let mut next = ask(inside.max(at));
    while let Some(to) = next {
        end = to;
        next = ask(to);
    }
    end
}

/// What is known of `[first, last)` as view memory ([`VIEWS`]) is forgotten.
fn forget_views(first: usize, last: usize) {
    if !VIEWS.any(first, last) {
        return;
    }
    let set: Vec<usize> = VIEWS.set_in(first, last).collect();
    for block in set {
        VIEWS.clear(block);
    }
}

#[cfg(test)]
fn needs_guards_write(runs: &[(usize, usize)]) -> bool {
    let block_runs = byte_runs_to_block_runs(runs);
    if block_runs.is_empty() {
        return false;
    }
    let _locks = GUARD_LOCKS.read_mask(guard_shards_of_block_runs(&block_runs));
    block_runs.iter().any(|&(first, last)| has_any_in_scan(first, last, SCAN_CHANGED))
}

/// 批量通知贴图/就地视图缓存客体内存映射已变化（在获取任何护栏分片锁前释放 `inplace::VIEWS` 写锁）。
fn notify_title_memory_changed_batch(runs: &[(usize, usize)]) {
    for &(at, len) in runs {
        crate::descriptor::host::remapped(at, len);
    }
    let aliases = crate::inplace::views_gone_batch(runs, view_guard());
    for other in aliases {
        crate::descriptor::host::remapped(other, BLOCK);
    }
    for &(at, len) in runs {
        crate::inplace::title_memory_freeing(at, len);
    }
}

/// 独占回落路径下批量清除 `block_runs` 覆盖的 `absent`/`held`/`foreign`/`aliased` 状态。
fn clear_changed_metadata_runs(block_runs: &[(usize, usize)]) {
    for &(first, last) in block_runs {
        let range = first..last;
        let absent: Vec<usize> = GUARDS_STATE.absent.range(range.clone()).collect();
        for block in absent {
            GUARDS_STATE.absent.remove(block);
            if GUARDS_STATE.held.remove(block) {
                PUBLISHED.clear(block);
            }
        }
        let held: Vec<usize> = GUARDS_STATE.held.range(range.clone()).collect();
        for block in held {
            GUARDS_STATE.held.remove(block);
            PUBLISHED.clear(block);
        }
        let foreign: Vec<usize> = GUARDS_STATE.foreign.range(range.clone()).collect();
        for block in foreign {
            GUARDS_STATE.foreign.remove(block);
        }
        let aliased: Vec<usize> = GUARDS_STATE.aliased.range(range).collect();
        for block in aliased {
            GUARDS_STATE.aliased.remove(block);
        }
    }
}

#[cfg(test)]
thread_local! {
    /// 单测核验 `title_memory_changed_batch` 实际进入独占分片写锁回落的次数（线程局部，零并行干扰）。
    static TEST_CHANGED_GUARDS_WRITES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// 单测核验 `title_memory_freed` 实际进入独占分片写锁回落的次数（线程局部，零并行干扰）。
    static TEST_FREED_GUARDS_WRITES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// 单测核验 `kernel_writing` 实际进入独占分片写锁回落的次数（线程局部，零并行干扰）。
    static TEST_KERNEL_GUARDS_WRITES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// 单测核验任意护栏分片 `RwLock::write()` 的实际调用次数（验证 `VICTORY_PORT_GUARD=1` 稳态零写锁）。
    static TEST_GUARD_EXCLUSIVE_WRITES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// 单测核验 `unguard` 实际触发 `VirtualProtect` 的调用次数（用于验证连续块合并）。
    static TEST_UNGUARD_VP_CALLS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Registers the handler that takes writes to guarded blocks, once, ahead
/// of the crash reporter's.
pub(crate) fn install() {
    use windows_sys::Win32::Foundation::{
        EXCEPTION_ACCESS_VIOLATION, NTSTATUS, STATUS_GUARD_PAGE_VIOLATION,
    };
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
        EXCEPTION_POINTERS,
    };
    unsafe extern "system" fn on_write(info: *mut EXCEPTION_POINTERS) -> i32 {
        let _fault = crate::timeline::span("a fault looked at");
        // SAFETY: the system passes the exception being dispatched.
        let r = unsafe { &*(*info).ExceptionRecord };
        const READ: usize = 0;
        const WRITE: usize = 1;
        // A fault of our own copies (`crate::safecopy`, `crate::shadow`): whatever it is, if
        // it is not a block we guard, the copy fails and goes on from there.
        let ours = crate::safecopy::failing_exit(r.ExceptionAddress as usize)
            .or_else(|| crate::shadow::failing_exit(r.ExceptionAddress as usize));
        // SAFETY: as above.
        let context = unsafe { (*info).ContextRecord };
        let fail = move |exit: usize| {
            // SAFETY: the context the system passes, to go on from.
            unsafe { (*context).Rip = exit as u64 };
            EXCEPTION_CONTINUE_EXECUTION
        };
        if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS
            || r.NumberParameters < 2
            || r.ExceptionInformation[0] != WRITE
        {
            return match ours {
                Some(exit) => {
                    // A guard page of title memory fails the copy as the kernel's read would: the
                    // fault cleared its guard flag, so it is set again (or counted, if it cannot be).
                    if r.ExceptionCode == STATUS_GUARD_PAGE_VIOLATION {
                        rearm_guard((r.NumberParameters >= 2).then(|| r.ExceptionInformation[1]));
                    }
                    fail(exit)
                }
                None if r.ExceptionCode == EXCEPTION_ACCESS_VIOLATION as NTSTATUS
                    && r.NumberParameters >= 2
                    && r.ExceptionInformation[0] == READ
                    && came_back(r.ExceptionInformation[1], false) =>
                {
                    EXCEPTION_CONTINUE_EXECUTION
                }
                None => EXCEPTION_CONTINUE_SEARCH,
            };
        }
        let at = r.ExceptionInformation[1];
        let block = at / BLOCK;
        if COLD_ARMED.any(block, block + 1) && open_cold_faulted(block) {
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        if ours.is_none()
            && PROTECTED.any(block, block + 1)
            // SAFETY: the context the system passes, to go on from.
            && crate::titlewrite::store(unsafe { &mut *context }, at)
        {
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        // Another thread may have opened the block since this one faulted
        // (then nothing waits for the lock), and a copy may have guarded it
        // again since that (then it is ours again, not read-only for some
        // other reason).
        for _ in 0..3 {
            if !PROTECTED.any(block, block + 1) && writable(at) {
                #[cfg(feature = "diagnostics")]
                crate::faultbook::note(crate::faultbook::What::Open, block, 0, 0);
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            #[cfg(feature = "diagnostics")]
            let began = std::time::Instant::now();
            // (Let go again before the next look: the runtime wants the
            // guards to end a change.)
            let (opened, _waited) = open_faulted(at);
            #[cfg(feature = "diagnostics")]
            let waited = _waited;
            if opened != 0 {
                // Renderer port #2's fallback says who wrote a block of the heap.
                crate::port_descriptors::faulted(at, r.ExceptionAddress as usize);
                #[cfg(feature = "diagnostics")]
                {
                    crate::copystat::add(crate::copystat::C::GuardFaults, 1);
                    let ns = waited.as_nanos().min(u128::from(u32::MAX)) as usize;
                    let held = began.elapsed().saturating_sub(waited).as_nanos() as u64;
                    crate::faultbook::note(crate::faultbook::What::Fault, block, opened << 32 | ns, held);
                    crate::faultbook::note(crate::faultbook::What::Site, r.ExceptionAddress as usize, block, 0);
                }
                return EXCEPTION_CONTINUE_EXECUTION;
            }
        }
        if writable(at) {
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        match ours {
            Some(exit) => fail(exit),
            None if came_back(at, true) => EXCEPTION_CONTINUE_EXECUTION,
            None => EXCEPTION_CONTINUE_SEARCH,
        }
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    // SAFETY: the handler only touches our guard state and protections.
    ONCE.call_once(|| unsafe {
        AddVectoredExceptionHandler(1, Some(on_write));
    });
}

/// Sets the guard flag again on the page holding `at` (the address the fault
/// reported, if it did), with the protection the page has now: the fault
/// cleared the flag. False, and counted by [`not_rearmed`], if the address is
/// not known, the page is not committed any more, or its protection cannot be
/// set.
fn rearm_guard(at: Option<usize>) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, VirtualProtect, VirtualQuery,
    };
    let done = at.is_some_and(|at| {
        let page = at / KERNEL_PAGE * KERNEL_PAGE;
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let mut old = 0;
        // SAFETY: valid out pointers of the right size; the protection change is of one page, and
        // only if that page is committed.
        unsafe {
            VirtualQuery(page as *const _, &mut info, size_of_val(&info)) != 0
                && info.State == MEM_COMMIT
                && VirtualProtect(page as *const _, KERNEL_PAGE, info.Protect | PAGE_GUARD, &mut old) != 0
        }
    });
    if !done {
        not_rearmed(at);
    }
    done
}

/// Guard pages that a copy stopped at and that could not be guarded again.
static NOT_REARMED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Counts a guard page that could not be guarded again; the first is said
/// (the title may then not grow its stack, or catch that guard, at the page).
fn not_rearmed(at: Option<usize>) {
    if NOT_REARMED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 0 {
        tracing::warn!(
            at = format_args!("{:#x}", at.unwrap_or(0)),
            "guard not re-armed: a copy of title memory took a guard page and it could not be set again (0: no address)"
        );
    }
}

/// Whether `at` is committed read-write memory now.
fn writable(at: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_READWRITE, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    n != 0 && info.State == MEM_COMMIT && info.Protect == PAGE_READWRITE
}

#[cfg(test)]
mod parts_tests {
    use super::*;

    #[test]
    fn ranges_asked_ahead_hold_what_lies_in_one_of_them() {
        let all = [(10, 20), (12, 14), (30, 40), (15, 35), (50, 51)];
        let mut ahead = Ahead::new();
        ahead.set(all.to_vec());
        for first in 0..60 {
            for last in first + 1..62 {
                let slow = all.iter().any(|&(a, b)| a <= first && last <= b);
                assert_eq!(ahead.holds(first, last), slow, "{first}..{last}");
            }
        }
        assert!(!Ahead::new().holds(0, 1));
        assert_eq!(ahead.take().len(), all.len());
        assert!(ahead.ranges.is_empty() && !ahead.holds(10, 11));
    }

    #[test]
    fn the_parts_of_a_page_written_since_it_was_taken() {
        let mut j = Shard::new();
        assert_eq!(j.parts_since(7, 0), WHOLE);
        assert_eq!(j.note(7, WHOLE, 3), 0);
        // Parts 0 and 5 at 4, part 5 again at 6: at 2 the whole page is due.
        assert_eq!(j.note(7, 0b10_0001, 4), 3);
        assert_eq!(j.note(7, 0b10_0000, 6), 4);
        assert_eq!(j.parts_since(7, 2), WHOLE);
        assert_eq!(j.parts_since(7, 3), 0b10_0001);
        assert_eq!(j.parts_since(7, 4), 0b10_0000);
        assert_eq!(j.parts_since(7, 5), 0b10_0000);
        assert_eq!(j.parts_since(7, 6), 0);
        // Written whole: all of it, whoever took it before.
        assert_eq!(j.note(7, WHOLE, 8), 6);
        assert_eq!(j.parts_since(7, 7), WHOLE);
        // A page never written before: what was not named was never written.
        assert_eq!(j.note(9, 0b100, 9), 0);
        assert_eq!(j.parts_since(9, 5), 0b100);
    }

    #[test]
    fn page_parts_mask_and_nothing_new_filter_4k_subpages() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;

        // 1. 掩码边界核验：整页、单子页、跨子页边界、末子页。
        let p0 = 100usize;
        let base = p0 * PAGE;
        assert_eq!(page_parts_mask(p0, base, base + PAGE), WHOLE);
        assert_eq!(page_parts_mask(p0, base, base + 1), 0b0001);
        assert_eq!(page_parts_mask(p0, base + 4095, base + 4097), 0b0011);
        assert_eq!(page_parts_mask(p0, base + 4096, base + 8192), 0b0010);
        assert_eq!(page_parts_mask(p0, base + 15 * KERNEL_PAGE, base + PAGE), 0x8000);
        assert_eq!(page_parts_mask(p0, base + KERNEL_PAGE, base + PAGE), 0xFFFE);

        // 2. 真实写监视内存：同 64 KiB 页内不同 4 KiB 子页被邻近对象写脏时 `nothing_new` 仍为真。
        // SAFETY: 独立申请并释放的写监视测试内存。
        let p = unsafe {
            VirtualAlloc(std::ptr::null(), 2 * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert!(p != 0 && p.is_multiple_of(PAGE));
        let (sub_a_start, sub_a_end) = (p + 256, p + 2048); // 子页 0
        // 初始写入并建立基线。
        // SAFETY: 已提交测试内存。
        unsafe { (sub_a_start as *mut u8).write_volatile(1) };
        let (baseline, _) = writes(p, p + 2 * PAGE, false).expect("watched");
        let copied = [baseline, baseline];

        // 仅改写同 64 KiB 页的子页 2（[8 KiB, 12 KiB)），与 sub_a 无交集。
        let _serial = TEST_ASK_ONCE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: 已提交测试内存。
        unsafe { ((p + 2 * KERNEL_PAGE + 64) as *mut u8).write_volatile(2) };
        ask_once(&[(p, p + 2 * PAGE)]);
        assert!(
            nothing_new(sub_a_start, sub_a_end, p / PAGE, &copied, 0),
            "同 64 KiB 页中其他 4 KiB 子页写入不应误判 sub_a 为脏"
        );
        // 与 sub_a 重叠的子页 0 改写后应立即判脏。
        // SAFETY: 已提交测试内存。
        unsafe { ((p + 512) as *mut u8).write_volatile(3) };
        ask_once(&[(p, p + 2 * PAGE)]);
        assert!(
            !nothing_new(sub_a_start, sub_a_end, p / PAGE, &copied, 0),
            "重叠 4 KiB 子页写入必须触发刷新"
        );
        // 全页写入（`wrote`）即使走子页掩码也必须判脏。
        let (after_a, _) = writes(p, p + 2 * PAGE, false).expect("watched");
        let copied2 = [after_a, after_a];
        ask_once(&[(p, p + 2 * PAGE)]);
        wrote(p + 3 * KERNEL_PAGE, 64);
        assert!(
            !nothing_new(sub_a_start, sub_a_end, p / PAGE, &copied2, 0),
            "整页标记（WHOLE）必须触发刷新"
        );
        ask_once_end();
        title_memory_freed(p, 0);
        // SAFETY: 释放测试分配。
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn plan_watched_runs_never_merges_across_reservations_and_negative_caches_unwatched() {
        let _serial = TEST_ASK_ONCE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;

        // 1. 纯逻辑规划校验：零间隙相邻保留区绝不合并；同区仅合并 `gap <= AHEAD_GAP`（8 MiB）；Unwatched 直接跳过。
        let res_a = WatchedRes { first: 1000, last: 4000 };
        let res_b = WatchedRes { first: 4000, last: 8000 };
        let adjacent = [
            (3990, 4000, ResolvedRes::Watched(res_a)),
            (4000, 4010, ResolvedRes::Watched(res_b)),
        ];
        assert_eq!(plan_watched_runs(&adjacent), vec![0..1, 1..2]);

        let big = WatchedRes { first: 10_000, last: 20_000 };
        let mixed = [
            (10_000, 10_010, ResolvedRes::Watched(big)),
            (10_138, 10_148, ResolvedRes::Watched(big)), // gap = 128 == AHEAD_GAP（合并）
            (10_277, 10_287, ResolvedRes::Watched(big)), // gap = 129 > AHEAD_GAP（拆开，不再跨 128 MiB 宽合并）
            (10_290, 10_300, ResolvedRes::Unwatched),    // 负缓存跳过（不生成任何 run）
            (10_310, 10_320, ResolvedRes::Unknown),      // 未知区永不合并
        ];
        assert_eq!(plan_watched_runs(&mixed), vec![0..2, 2..3, 4..5]);

        // 2. 紧邻负缓存合并与写监视保留区不合并校验。
        let mut cache = Vec::new();
        insert_res_entry(&mut cache, ResEntry { first: 100, last: 110, watched: false });
        insert_res_entry(&mut cache, ResEntry { first: 110, last: 120, watched: false });
        insert_res_entry(&mut cache, ResEntry { first: 120, last: 130, watched: true });
        insert_res_entry(&mut cache, ResEntry { first: 130, last: 140, watched: true });
        assert_eq!(
            cache,
            vec![
                ResEntry { first: 100, last: 120, watched: false },
                ResEntry { first: 120, last: 130, watched: true },
                ResEntry { first: 130, last: 140, watched: true },
            ]
        );

        // 3. 真实 Windows：写监视双保留区（含未提交空洞 + 只读探针不丢脏页）与非写监视负缓存及失效校验。
        // SAFETY: 独立测试分配并在末尾释放。
        let r1 = unsafe {
            VirtualAlloc(std::ptr::null(), 32 * PAGE, MEM_RESERVE | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        let r2 = unsafe {
            VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        let plain = unsafe {
            VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
        } as usize;
        assert!(r1 != 0 && r2 != 0 && plain != 0);
        // 仅提交 r1 的首 2 页与尾 2 页，中间 28 页保持未提交 MEM_RESERVE 空洞。
        // SAFETY: 在 r1 保留区内按页提交。
        let c1 = unsafe { VirtualAlloc(r1 as *const _, 2 * PAGE, MEM_COMMIT, PAGE_READWRITE) };
        let c2 = unsafe { VirtualAlloc((r1 + 30 * PAGE) as *const _, 2 * PAGE, MEM_COMMIT, PAGE_READWRITE) };
        assert!(!c1.is_null() && !c2.is_null());

        // 未提交写监视页也可通过只读 `probe_write_watch` 验证支持 `MEM_WRITE_WATCH`。
        assert!(probe_write_watch(r1 / PAGE + 10));
        assert!(!probe_write_watch(plain / PAGE));

        // 清除初始脏位后写入 r1/r2；随后首次触发 `resolve_watched_reservations`（内部调用 `probe_write_watch`）绝不得清掉脏位。
        let _ = writes(r1, r1 + 2 * PAGE, false).expect("r1 head watched");
        let _ = writes(r1 + 30 * PAGE, r1 + 32 * PAGE, false).expect("r1 tail watched");
        let (b2, _) = writes(r2, r2 + 4 * PAGE, false).expect("r2 watched");
        title_memory_freed(r1, 0);
        title_memory_freed(r2, 0);
        title_memory_freed(plain, 0);
        // SAFETY: 已提交内存。
        unsafe {
            ((r1 + 16) as *mut u8).write_volatile(0xA1);
            ((r1 + 30 * PAGE + 16) as *mut u8).write_volatile(0xA2);
            ((r2 + PAGE + 16) as *mut u8).write_volatile(0xB1);
            ((plain + 16) as *mut u8).write_volatile(0xC1);
        }
        ask_once(&[
            (r1, r1 + 2 * PAGE),
            (r1 + 30 * PAGE, r1 + 32 * PAGE),
            (r2, r2 + 4 * PAGE),
            (plain, plain + 4 * PAGE),
        ]);
        // 写监视三段全部覆盖且首帧脏页未因 `probe_write_watch` 丢失；非写监视 `plain` 被负缓存跳过（`asked` 返回 `None`）。
        let (a_head, w_head) = asked(r1, r1 + 2 * PAGE).expect("r1 head covered");
        let (a_tail, w_tail) = asked(r1 + 30 * PAGE, r1 + 32 * PAGE).expect("r1 tail covered");
        let (a_r2, w_r2) = asked(r2, r2 + 4 * PAGE).expect("r2 covered");
        assert!(asked(plain, plain + 4 * PAGE).is_none(), "非写监视保留区不应纳入 ahead");
        assert_eq!(a_head, a_tail);
        assert_eq!(a_head, a_r2);
        assert!(w_head.iter().any(|&(p, w)| p == r1 / PAGE && w == a_head));
        assert!(w_tail.iter().any(|&(p, w)| p == r1 / PAGE + 30 && w == a_tail));
        assert!(w_r2.iter().any(|&(p, w)| p == r2 / PAGE + 1 && w > b2));
        ask_once_end();

        // 校验 `WATCHED_RES` 中 `r1`/`r2` 为 `watched == true`，`plain` 已进入负缓存（`watched == false`）。
        {
            let cache = WATCHED_RES.read().unwrap_or_else(|e| e.into_inner());
            assert!(cache.iter().any(|r| r.first <= r1 / PAGE && r1 / PAGE < r.last && r.watched));
            assert!(cache.iter().any(|r| r.first <= r2 / PAGE && r2 / PAGE < r.last && r.watched));
            assert!(cache.iter().any(|r| r.first <= plain / PAGE && plain / PAGE < r.last && !r.watched));
        }
        // 二次解析直接命中负缓存且不触发跨区合并。
        let again = resolve_watched_reservations(&[(plain / PAGE, plain / PAGE + 4)]);
        assert_eq!(again, vec![(plain / PAGE, plain / PAGE + 4, ResolvedRes::Unwatched)]);
        assert!(plan_watched_runs(&again).is_empty());

        // 原地重分配入口 `title_memory_allocated` 必须精准失效 `Unwatched` 负缓存，防止残留负缓存永不自愈。
        title_memory_allocated(plain, 4 * PAGE);
        {
            let cache = WATCHED_RES.read().unwrap_or_else(|e| e.into_inner());
            assert!(cache.iter().all(|r| !(r.first <= plain / PAGE && plain / PAGE < r.last)));
        }

        // `WATCHED_RES_GEN` 防护锁外探测回填 TOCTOU：即使失效时缓存尚无重叠项，并发旧 `discovered` 也不得回填。
        let stale_first = plain / PAGE;
        let stale_entry = ResEntry { first: stale_first, last: stale_first + 4, watched: false };
        let gen_before = WATCHED_RES_GEN.load(std::sync::atomic::Ordering::SeqCst);
        title_memory_allocated(plain, 4 * PAGE);
        assert!(
            !commit_discovered_reservations(gen_before, vec![stale_entry]),
            "并发失效后过时探测结果不得写回 WATCHED_RES"
        );
        {
            let cache = WATCHED_RES.read().unwrap_or_else(|e| e.into_inner());
            assert!(cache.iter().all(|r| !(r.first <= stale_first && stale_first < r.last)));
        }
        // 代数未变时允许正常回填，并能被 `title_memory_freed` 再次精准清除。
        let gen_now = WATCHED_RES_GEN.load(std::sync::atomic::Ordering::SeqCst);
        assert!(commit_discovered_reservations(gen_now, vec![stale_entry]));

        // 释放并确认正/负缓存项均精准失效。
        title_memory_freed(r1, 0);
        title_memory_freed(r2, 0);
        title_memory_freed(plain, 0);
        {
            let cache = WATCHED_RES.read().unwrap_or_else(|e| e.into_inner());
            assert!(cache.iter().all(|r| {
                !(r.first <= r1 / PAGE && r1 / PAGE < r.last)
                    && !(r.first <= r2 / PAGE && r2 / PAGE < r.last)
                    && !(r.first <= plain / PAGE && plain / PAGE < r.last)
            }));
        }
        // SAFETY: 释放测试分配。
        unsafe {
            VirtualFree(r1 as *mut _, 0, MEM_RELEASE);
            VirtualFree(r2 as *mut _, 0, MEM_RELEASE);
            VirtualFree(plain as *mut _, 0, MEM_RELEASE);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };
    const MEM_WRITE_WATCH: u32 = 0x20_0000;

    #[test]
    fn written_pages_are_reported_to_every_asker() {
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let p = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                4 * PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert_ne!(p, 0);
        let (start, end) = (p, p + 4 * PAGE);
        // The journal may hold pages of another test's memory that was here.
        let (none, before) = writes(start, end, false).expect("watched");
        assert!(before.iter().all(|&(_, w)| w < none), "{before:?}");
        // SAFETY: committed pages of ours.
        unsafe { ((p + PAGE + 8) as *mut u8).write(1) };
        let (now, after) = writes(start, end, false).expect("watched");
        let new = |w: Vec<(usize, u64)>| w.into_iter().filter(|w| w.1 > none).collect::<Vec<_>>();
        assert_eq!(new(after), [(p / PAGE + 1, now)]);
        // Another asker after the kernel's bit was cleared still sees it.
        let (later, again) = writes(p + PAGE, p + 2 * PAGE, false).expect("watched");
        assert!(later > now);
        assert_eq!(new(again), [(p / PAGE + 1, now)]);
        let mut plain = vec![0u8; PAGE];
        assert!(
            writes(
                plain.as_mut_ptr() as usize,
                plain.as_ptr() as usize + PAGE,
                true
            )
            .is_none()
        );
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// A kernel read into a guarded view block fails; opened first, it
    /// lands and the block counts as written.
    #[test]
    fn kernel_reads_into_guarded_blocks_after_opening() {
        use std::io::{Read, Seek, Write};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile,
        };
        // SAFETY: a pagefile section of two blocks, mapped read-write.
        let view = unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * BLOCK).Value as usize
        };
        assert_ne!(view, 0);
        assert!(guard(view, view + 2 * BLOCK).is_some()); // now read-only
        let mut file = tempfile::tempfile().unwrap();
        file.write_all(b"from the disk").unwrap();
        // `ReadFile` inside: the kernel writes the view.
        let read = |file: &mut std::fs::File| {
            file.rewind().unwrap();
            // SAFETY: 13 bytes of our view, nothing else refers to them.
            let into = unsafe { std::slice::from_raw_parts_mut((view + 100) as *mut u8, 13) };
            file.read(into).is_ok_and(|n| n == 13)
        };
        assert!(
            !read(&mut file),
            "the kernel does not fault into our handler"
        );
        writing(view + 100, 13);
        assert!(read(&mut file));
        // SAFETY: the bytes just read.
        let landed = unsafe { std::slice::from_raw_parts((view + 100) as *const u8, 13) };
        assert_eq!(landed, b"from the disk");
        assert_eq!(
            guard(view, view + 2 * BLOCK),
            Some((view / PAGE..view / PAGE + 1).collect())
        );
        // Before the view goes, as the runtime does: the address may be
        // another test's the moment it is free.
        title_memory_unmapping(view, 2 * BLOCK);
        // SAFETY: our view.
        unsafe {
            UnmapViewOfFile(
                windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: view as *mut _,
                },
            )
        };
    }

    /// A placeholder of `blocks` blocks, each its own.
    fn placeholder(blocks: usize) -> usize {
        use windows_sys::Win32::System::Memory::{
            MEM_PRESERVE_PLACEHOLDER, MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a fresh placeholder, split.
        unsafe {
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                blocks * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            for block in 0..blocks - 1 {
                assert_ne!(
                    VirtualFree((p + block * BLOCK) as *mut _, BLOCK, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER),
                    0
                );
            }
            p
        }
    }

    /// Private memory of `protect` in place of the placeholder of one block.
    fn private_at(at: usize, protect: u32) {
        use windows_sys::Win32::System::Memory::{MEM_REPLACE_PLACEHOLDER, VirtualAlloc2};
        // SAFETY: our placeholder.
        let got = unsafe {
            VirtualAlloc2(
                windows_sys::Win32::System::Threading::GetCurrentProcess(),
                at as *const _,
                BLOCK,
                MEM_RESERVE | MEM_COMMIT | MEM_REPLACE_PLACEHOLDER,
                protect,
                std::ptr::null_mut(),
                0,
            )
        };
        assert_eq!(got as usize, at);
    }

    fn protection(at: usize) -> u32 {
        use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
        // SAFETY: plain data the query fills in.
        unsafe {
            let mut info: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
            VirtualQuery(at as *const _, &mut info, size_of_val(&info));
            info.Protect
        }
    }

    /// A refresh between the opening of a kernel read's destination and the
    /// read itself leaves it open: the read lands, and is seen.
    #[test]
    fn a_refresh_leaves_open_what_the_kernel_is_writing() {
        use std::io::{Read, Seek, Write};
        use windows_sys::Win32::System::Memory::{CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile};
        // SAFETY: a pagefile section of two blocks, mapped read-write.
        let view = unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * BLOCK)
        };
        let at = view.Value as usize;
        assert_ne!(at, 0);
        let pages = |block: usize| at / PAGE + block..at / PAGE + block + 1;
        assert!(writes(at, at + 2 * BLOCK, true).is_some());
        assert!(published(at, at + 2 * BLOCK) || !light());
        let mut file = tempfile::tempfile().unwrap();
        file.write_all(b"from the disk").unwrap();
        file.rewind().unwrap();
        let writing = kernel_writing(at + 100, 13);
        // The refresh: the block being written is new to it every time, and
        // stays open; the other is as it was.
        for _ in 0..2 {
            assert_eq!(guard(at, at + 2 * BLOCK), Some(pages(0).collect()));
            let (now, found) = writes(at, at + BLOCK, true).expect("a view");
            assert!(found.contains(&(at / PAGE, now)));
            assert!(writable(at) && !writable(at + BLOCK));
            assert!(!published(at, at + BLOCK));
        }
        // SAFETY: 13 bytes of our view, nothing else refers to them.
        let into = unsafe { std::slice::from_raw_parts_mut((at + 100) as *mut u8, 13) };
        assert_eq!(file.read(into).expect("the kernel's write lands"), 13);
        assert_eq!(into, b"from the disk");
        drop(writing);
        // Seen by the next refresh, and guarded again.
        assert_eq!(guard(at, at + 2 * BLOCK), Some(pages(0).collect()));
        assert!(!writable(at));
        assert_eq!(guard(at, at + 2 * BLOCK), Some(Vec::new()));
        title_memory_unmapping(at, 2 * BLOCK);
        // SAFETY: our view.
        unsafe { UnmapViewOfFile(view) };
    }

    /// A hole the kernel is to write is no known hole meanwhile, nor is one
    /// the runtime has begun to change; after that it is again.
    #[test]
    fn what_is_left_alone_is_no_known_hole() {
        let p = placeholder(3);
        let known = |block: usize| published(p + block * BLOCK, p + (block + 1) * BLOCK);
        let ask = || writes(p, p + 3 * BLOCK, true).expect("as a view");
        ask();
        let holes = known_holes();
        assert!((0..3).all(known) == holes);
        let writing = kernel_writing(p + BLOCK + 5, 100);
        for _ in 0..2 {
            assert!(known(0) == holes && !known(1) && known(2) == holes);
            let (now, written) = ask();
            assert!(written.contains(&(p / PAGE + 1, now)));
            assert!(written.iter().all(|w| w.0 == p / PAGE + 1 || w.1 < now));
        }
        assert!(!guards().held.contains(p / BLOCK + 1));
        drop(writing);
        ask();
        assert!((0..3).all(known) == holes);
        {
            let _changing = title_memory_remapping();
            title_memory_unmapping(p, BLOCK);
            ask();
            assert!(!known(0) && !guards().held.contains(p / BLOCK));
        }
        ask();
        assert!((0..3).all(known) == holes);
        title_memory_freed(p, BLOCK);
        assert!(!known(0) && !guards().held.contains(p / BLOCK));
        title_memory_unmapping(p, 3 * BLOCK);
        // SAFETY: our placeholders.
        unsafe {
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
        }
    }

    /// A refresh during a change of mapping guards nothing the runtime has
    /// begun to unmap: no note of it stays behind.
    #[test]
    fn nothing_is_guarded_between_our_forgetting_it_and_its_unmapping() {
        use windows_sys::Win32::System::Memory::{CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile};
        // SAFETY: a pagefile section of a block, mapped read-write.
        let view = unsafe {
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, BLOCK as u32, std::ptr::null());
            assert!(!section.is_null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, BLOCK)
        };
        let at = view.Value as usize;
        assert_ne!(at, 0);
        assert!(writes(at, at + BLOCK, true).is_some());
        let changing = title_memory_remapping();
        title_memory_unmapping(at, BLOCK);
        assert!(writes(at, at + BLOCK, true).is_some());
        {
            let g = guards();
            assert!(!g.protected.contains(at / BLOCK) && !g.clean.contains(at / BLOCK));
        }
        assert!(!published(at, at + BLOCK));
        // SAFETY: our view.
        unsafe { UnmapViewOfFile(view) };
        drop(changing);
        assert!(!guards().left_alone(at / BLOCK));
    }

    /// Memory at an address where blocks were guarded or absent is not
    /// taken for them: code stays code, private memory is not guarded.
    #[test]
    fn other_memory_at_a_guarded_address_keeps_its_protection() {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER, MapViewOfFile3, PAGE_EXECUTE_READ,
            PAGE_EXECUTE_READWRITE, UnmapViewOfFile2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let p = placeholder(3);
        // SAFETY: a section's block in place of the first placeholder.
        let view = unsafe {
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, BLOCK as u32, std::ptr::null());
            assert!(!section.is_null());
            MapViewOfFile3(
                section,
                GetCurrentProcess(),
                p as *const _,
                0,
                BLOCK,
                MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            )
        };
        assert_eq!(view.Value as usize, p);
        // One block guarded, two absent.
        assert_eq!(guard(p, p + 3 * BLOCK).map(|w| w.len()), Some(3));
        // Not told of what comes: the view goes, code is there; and private
        // memory in the holes.
        // SAFETY: our view.
        assert_ne!(unsafe { UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER) }, 0);
        private_at(p, PAGE_EXECUTE_READ);
        private_at(p + BLOCK, PAGE_READWRITE);
        private_at(p + 2 * BLOCK, PAGE_EXECUTE_READWRITE);
        // (The runtime's allocations it tells of, or the holes stay known.)
        title_memory_allocated(p + BLOCK, 2 * BLOCK);
        let as_made = || {
            assert_eq!(protection(p), PAGE_EXECUTE_READ);
            assert_eq!(protection(p + BLOCK), PAGE_READWRITE);
            assert_eq!(protection(p + 2 * BLOCK), PAGE_EXECUTE_READWRITE);
        };
        let holes = [p / PAGE + 1, p / PAGE + 2];
        for _ in 0..2 {
            let written = guard(p, p + 3 * BLOCK).expect("as a view");
            assert!(holes.iter().all(|page| written.contains(page)), "copied every time");
            as_made();
            let g = guards();
            assert!(holes.iter().all(|&block| !g.held.contains(block) && !g.absent.contains(block)));
        }
        writing(p, BLOCK);
        as_made();
        title_memory_unmapping(p, 3 * BLOCK);
        // SAFETY: our allocations.
        unsafe {
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
        }
    }

    /// Memory the title frees leaves no note of its blocks, whether it names
    /// its length or the allocation.
    #[test]
    fn freed_memory_leaves_no_notes() {
        let p = placeholder(3);
        let noted = |block: usize| {
            let g = guards();
            let block = p / BLOCK + block;
            g.protected.contains(block) || g.clean.contains(block) || g.absent.contains(block)
        };
        assert!(guard(p, p + 3 * BLOCK).is_some());
        assert!(noted(0) && noted(1) && noted(2));
        // The middle allocation.
        title_memory_freed(p + BLOCK, 0);
        assert!(noted(0) && !noted(1) && noted(2));
        title_memory_freed(p, BLOCK);
        assert!(!noted(0) && noted(2));
        // Nothing noted there: nothing to do, and nothing beside it.
        title_memory_freed(p + BLOCK, 0);
        assert!(noted(2));
        title_memory_freed(p + 2 * BLOCK, 0);
        assert!(!noted(2));
        // SAFETY: our placeholders.
        unsafe {
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
        }
    }

    /// A write between another thread's asking about a range and the second
    /// part of a submission's one asking is later than what that thread
    /// copied.
    #[test]
    fn the_rest_of_the_one_asking_has_a_number_of_its_own() {
        let _serial = TEST_ASK_ONCE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let p = unsafe {
            VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert_ne!(p, 0);
        // One range: `ask_ahead` leaves it.
        let ranges = [(p, p + 4 * PAGE)];
        ask_ahead(&ranges);
        let (copied, _) = writes(p, p + 4 * PAGE, false).expect("watched");
        // SAFETY: committed pages of ours.
        unsafe { ((p + PAGE) as *mut u8).write_volatile(1) };
        ask_rest(&ranges, false);
        let last = journal().notes.range(p / PAGE + 1, p / PAGE + 2).first().map(|n| n.1);
        ask_once_end();
        assert!(last.is_some_and(|last| last > copied), "{last:?} is not after {copied}");
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// The runtime maps a view and then tells us; a copy's refresh on another
    /// thread can guard it in between. Told, it is the title's to write: a
    /// block left read-only and forgotten would be an access violation in
    /// title code.
    #[test]
    fn a_block_guarded_before_we_were_told_of_its_view_can_be_written() {
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile,
        };
        // SAFETY: a pagefile section of two blocks, mapped read-write; the
        // view holds it.
        let view = unsafe {
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let view = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * BLOCK);
            CloseHandle(section);
            view
        };
        let at = view.Value as usize;
        assert_ne!(at, 0);
        // The refresh, then the runtime's word.
        assert!(guard(at, at + 2 * BLOCK).is_some());
        assert!(!writable(at) && !writable(at + BLOCK));
        title_memory_remapped(at, 2 * BLOCK);
        assert!(writable(at) && writable(at + BLOCK));
        // SAFETY: inside the view; a fault would end the process.
        unsafe { ((at + 8) as *mut u8).write_volatile(1) };
        // Looked at again as new, and guarded again.
        assert_eq!(
            guard(at, at + 2 * BLOCK),
            Some((at / PAGE..at / PAGE + 2).collect())
        );
        assert!(!writable(at));
        title_memory_unmapping(at, 2 * BLOCK);
        // SAFETY: our view.
        unsafe { UnmapViewOfFile(view) };
    }

    #[test]
    fn writes_in_partly_committed_view_blocks_are_reported() {
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile,
            SEC_RESERVE, UnmapViewOfFile,
        };

        const SIZE: usize = 3 * BLOCK;
        struct View(MEMORY_MAPPED_VIEW_ADDRESS);
        impl Drop for View {
            fn drop(&mut self) {
                title_memory_unmapping(self.0.Value as usize, SIZE);
                // SAFETY: our view is still mapped.
                unsafe { UnmapViewOfFile(self.0) };
            }
        }
        // SAFETY: a new reserved pagefile section. The view holds its own
        // reference after we close the handle, including on assertion failure.
        let view = unsafe {
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE | SEC_RESERVE,
                0,
                SIZE as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let view = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, SIZE);
            CloseHandle(section);
            assert!(!view.Value.is_null());
            View(view)
        };
        let start = view.0.Value as usize;
        let commit = |at: usize, len| {
            // SAFETY: these pages belong to our reserved view.
            let committed = unsafe { VirtualAlloc(at as _, len, MEM_COMMIT, PAGE_READWRITE) };
            assert_eq!(committed as usize, at);
        };
        let early = start + BLOCK + 3 * KERNEL_PAGE;
        let late = start + 2 * BLOCK + 3 * KERNEL_PAGE;
        commit(start, BLOCK);
        commit(early, KERNEL_PAGE);
        let refresh = || guard(start, start + SIZE).unwrap();
        assert_eq!(refresh(), [start / PAGE, early / PAGE, late / PAGE]);
        // The last block is still entirely reserved.
        assert!(!refresh().contains(&(late / PAGE)));

        commit(late, KERNEL_PAGE); // Ordinary commit, without a runtime mapping notification.
        for at in [early, late] {
            assert!(writable(at));
            // SAFETY: each address is inside its committed read-write page.
            unsafe { (at as *mut u8).write_volatile(1) };
        }
        assert_eq!(refresh(), [early / PAGE, late / PAGE]);
    }

    /// A range of view memory whose first block is not mapped is a view
    /// all the same: its blocks are reported once, then the ones written
    /// or mapped since.
    #[test]
    fn a_range_that_begins_in_an_unmapped_block_is_guarded() {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER,
            MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS, UnmapViewOfFile2,
            VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a fresh placeholder of three blocks and a pagefile
        // section of three; the middle block is mapped first.
        let (p, section) = unsafe {
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                3 * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (3 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            (p, section)
        };
        let map = |block: usize| {
            // SAFETY: splits the placeholder at the block and maps the
            // section's block there.
            let view = unsafe {
                VirtualFree(
                    (p + block * BLOCK) as *mut _,
                    BLOCK,
                    MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                );
                MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    (p + block * BLOCK) as *const _,
                    (block * BLOCK) as u64,
                    BLOCK,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                )
            };
            assert_eq!(view.Value as usize, p + block * BLOCK);
            view
        };
        let pages = |block: usize| (p + block * BLOCK) / PAGE..(p + (block + 1) * BLOCK) / PAGE;
        let all: Vec<usize> = (0..3).flat_map(pages).collect();
        // Nothing mapped at all: a view with every block absent.
        assert!(is_view(p, p + 3 * BLOCK));
        let middle = map(1);
        title_memory_remapped(p + BLOCK, BLOCK);
        // The range begins in the placeholder, its middle block is a view.
        assert!(is_view(p, p + 3 * BLOCK));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(all));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(Vec::new()), "nothing written since");
        // SAFETY: inside the mapped middle block.
        unsafe { ((p + BLOCK + 8) as *mut u8).write_volatile(1) };
        assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(1).collect()));
        let first = map(0);
        title_memory_remapped(p, BLOCK);
        assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(0).collect()));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(Vec::new()));
        // Memory of ours that is no view stays none.
        let mut local = [0u8; 16];
        let at = local.as_mut_ptr() as usize;
        assert!(!is_view(at, at + local.len()));
        title_memory_unmapping(p, 3 * BLOCK);
        // SAFETY: our views and placeholder.
        unsafe {
            UnmapViewOfFile2(GetCurrentProcess(), first, MEM_PRESERVE_PLACEHOLDER);
            UnmapViewOfFile2(GetCurrentProcess(), middle, MEM_PRESERVE_PLACEHOLDER);
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
    }

    /// Blocks of a placeholder between views are reported once, then not
    /// again (they cannot be guarded) until the runtime maps them.
    #[test]
    fn unmapped_blocks_are_reported_once_until_mapped() {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER,
            MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS, UnmapViewOfFile2,
            VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a fresh placeholder of three blocks and a pagefile
        // section of two; block 0 shows the section's first block, as the
        // runtime maps physical pages.
        let (p, section) = unsafe {
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                3 * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            (p, section)
        };
        let map = |block: usize| {
            // SAFETY: splits the placeholder at the block and maps the
            // section's block there.
            let view = unsafe {
                VirtualFree(
                    (p + block * BLOCK) as *mut _,
                    BLOCK,
                    MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                );
                MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    (p + block * BLOCK) as *const _,
                    (block * BLOCK) as u64,
                    BLOCK,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                )
            };
            assert_eq!(view.Value as usize, p + block * BLOCK);
            view
        };
        let first = map(0);
        let pages = |block: usize| (p + block * BLOCK) / PAGE..(p + (block + 1) * BLOCK) / PAGE;
        let all: Vec<usize> = (0..3).flat_map(pages).collect();
        assert_eq!(guard(p, p + 3 * BLOCK), Some(all));
        assert_eq!(
            guard(p, p + 3 * BLOCK),
            Some(Vec::new()),
            "nothing written since"
        );
        let second = map(1);
        title_memory_remapped(p + BLOCK, BLOCK);
        assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(1).collect()));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(Vec::new()));
        title_memory_unmapping(p, 3 * BLOCK);
        // SAFETY: our views and placeholder.
        unsafe {
            UnmapViewOfFile2(GetCurrentProcess(), first, MEM_PRESERVE_PLACEHOLDER);
            UnmapViewOfFile2(GetCurrentProcess(), second, MEM_PRESERVE_PLACEHOLDER);
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
    }

    /// A pagefile section mapped twice: two views of the same physical
    /// pages, the second left for the test; the section handle, the two
    /// addresses.
    fn two_views(bytes: usize) -> (usize, usize, usize) {
        use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile,
        };
        // SAFETY: a fresh pagefile section, mapped twice; the views keep
        // the section alive and the handle is closed by the caller.
        unsafe {
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                bytes as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let one = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, bytes).Value as usize;
            let two = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, bytes).Value as usize;
            assert_ne!(one, 0);
            assert_ne!(two, 0);
            crate::inplace::title_memory_view(one, bytes, section as usize, 0);
            crate::inplace::title_memory_view(two, bytes, section as usize, 0);
            (section as usize, one, two)
        }
    }

    /// The section of [`two_views`] is closed and its views unmapped; the
    /// guard is told they are gone first.
    fn drop_views(section: usize, views: &[usize], bytes: usize) {
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Memory::{MEMORY_MAPPED_VIEW_ADDRESS, UnmapViewOfFile};
        for &view in views {
            title_memory_remapped(view, bytes);
            // SAFETY: a view of the section mapped by `two_views`.
            unsafe {
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: view as *mut _,
                })
            };
        }
        // SAFETY: the section's last reference.
        unsafe { CloseHandle(section as *mut std::ffi::c_void) };
    }

    /// The title wrote the pages of a guarded texture through another view
    /// of them: the fault at that view is the guard's to see, and the
    /// guarded view's next check reports the pages written.
    #[test]
    fn a_write_through_another_view_is_reported_at_the_guarded_one() {
        const SIZE: usize = 2 * BLOCK;
        let (section, guarded, other) = two_views(SIZE);
        let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
        // The first check takes it in (and every view of its pages).
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()), "nothing written yet");
        // Writing through the other view faults into the handler, which
        // opens that view and the guarded one: the next check sees it.
        // SAFETY: the second view, read-write once the handler has opened it.
        unsafe { ((other + BLOCK + 8) as *mut u8).write(1) };
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
        drop_views(section, &[guarded, other], SIZE);
    }

    /// A view of guarded pages is mapped anew: it is writable, so the
    /// guarded view checks its pages again (and guards the new view).
    #[test]
    fn a_view_mapped_beside_a_guarded_one_makes_it_check_again() {
        const SIZE: usize = 2 * BLOCK;
        let (section, guarded, other) = two_views(SIZE);
        let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()), "nothing written yet");
        title_memory_remapped(other, SIZE);
        crate::inplace::title_memory_view(other, SIZE, section, 0);
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
        drop_views(section, &[guarded, other], SIZE);
    }

    /// A write of the runtime's own, told at one view of the pages
    /// (`writing`): the other views' next checks report the pages written.
    #[test]
    fn a_write_told_at_one_view_is_reported_at_the_others() {
        const SIZE: usize = 2 * BLOCK;
        let (section, guarded, other) = two_views(SIZE);
        let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()), "nothing written yet");
        writing(other + BLOCK, BLOCK);
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
        // Half a page and the next: both blocks, not just the first's.
        writing(other + BLOCK / 2, BLOCK);
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        drop_views(section, &[guarded, other], SIZE);
    }

    /// Both views of the pages are checked, each for a copy of its own
    /// (the title shows one physical page at several addresses, and each
    /// address has its host copy): a write through either is reported at
    /// both, whichever is checked first. Guarding the pages for the first
    /// view's check must not note the second view clean, or its copy would
    /// keep the bytes from before the write.
    #[test]
    fn a_write_is_reported_at_every_checked_view() {
        const SIZE: usize = 2 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        let pages = |view: usize, block: usize| (view + block * BLOCK) / PAGE;
        assert_eq!(guard(one, one + SIZE), Some(vec![pages(one, 0), pages(one, 1)]));
        assert_eq!(guard(two, two + SIZE), Some(vec![pages(two, 0), pages(two, 1)]), "the second view's first check");
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()), "nothing written yet");
        assert_eq!(guard(two, two + SIZE), Some(Vec::new()), "nothing written yet");
        // SAFETY: the second view, read-write once the handler has opened it.
        unsafe { ((two + BLOCK + 8) as *mut u8).write(1) };
        assert_eq!(guard(one, one + SIZE), Some(vec![pages(one, 1)]));
        assert_eq!(guard(two, two + SIZE), Some(vec![pages(two, 1)]), "written through this view, checked second");
        // SAFETY: the first view, as above.
        unsafe { ((one + 8) as *mut u8).write(1) };
        assert_eq!(guard(two, two + SIZE), Some(vec![pages(two, 0)]));
        assert_eq!(guard(one, one + SIZE), Some(vec![pages(one, 0)]), "written through this view, checked second");
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()));
        assert_eq!(guard(two, two + SIZE), Some(Vec::new()));
        drop_views(section, &[one, two], SIZE);
    }

    /// A write opens the view it goes through and no other: the others stay
    /// read-only, are told as written, and take writes of their own.
    #[test]
    fn a_write_opens_the_view_it_goes_through() {
        let (section, one, two) = two_views(BLOCK);
        let page = |view: usize| view / PAGE;
        for view in [one, two] {
            assert_eq!(guard(view, view + BLOCK), Some(vec![page(view)]));
        }
        // SAFETY (all): a view, opened by the handler.
        unsafe { ((two + 8) as *mut u8).write(1) };
        assert!(writable(two) && !writable(one));
        unsafe { ((one + 8) as *mut u8).write(1) };
        assert!(writable(two) && writable(one));
        assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
        assert_eq!(guard(two, two + BLOCK), Some(vec![page(two)]));
        // Written at the view that was left as it was, after the other.
        unsafe { ((two + 8) as *mut u8).write(1) };
        assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]), "not clean, though never opened");
        assert!(!writable(two) && !writable(one));
        assert_eq!(guard(two, two + BLOCK), Some(vec![page(two)]));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        // Of a page that was told at one view, a kernel write to the other
        // finds it open.
        unsafe { ((two + 8) as *mut u8).write(1) };
        assert!(!writable(one));
        writing(one, 8);
        assert!(writable(one));
        drop_views(section, &[one, two], BLOCK);
    }

    /// A block the title has just written is not made read-only, and is told
    /// as written at each asking, at every view of it, until it has rested.
    #[test]
    fn a_block_just_written_rests() {
        let (section, one, two) = two_views(BLOCK);
        let page = one / PAGE;
        let rests = |rests: bool| REST_IN_TEST.set(std::time::Duration::from_secs(if rests { 3600 } else { 0 }));
        assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        rests(true);
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()), "nothing written: as it was");
        // SAFETY (all): a view, opened by the handler.
        unsafe { ((two + 8) as *mut u8).write(1) };
        for _ in 0..3 {
            assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
            assert!(writable(two), "no fault for the next write");
            assert!(writes(two, two + BLOCK, true).is_some() && !published(two, two + BLOCK) && !published(one, one + BLOCK));
            unsafe { ((two + 8) as *mut u8).write(1) };
        }
        rests(false);
        assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
        assert!(!writable(two) && !writable(one));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        drop_views(section, &[one, two], BLOCK);
    }

    /// What is put in beside a guard is told at every view, once, and the
    /// block stays read-only; until it has had its share.
    #[test]
    fn what_the_title_puts_in_beside_a_guard_is_told() {
        let (section, one, two) = two_views(BLOCK);
        crate::title_memory_section(section, BLOCK as u64, true);
        let page = |view: usize| view / PAGE;
        for view in [one, two] {
            assert_eq!(guard(view, view + BLOCK), Some(vec![page(view)]));
        }
        assert!(writes(one, one + BLOCK, true).is_some() && writes(two, two + BLOCK, true).is_some());
        put_count(one / BLOCK).store(0, std::sync::atomic::Ordering::Relaxed);
        let put = |byte: u8| loop {
            // SAFETY: a byte of the section's only page.
            let done = put_beside(one / BLOCK, 1, |delta| unsafe { ((one + 100).wrapping_add(delta) as *mut u8).write(byte) });
            // (Other tests hold changes of mapping.)
            if done != Beside::Cannot {
                return done;
            }
        };
        for round in 1..4 {
            assert_eq!(put(round), Beside::Done);
            // SAFETY: the view the title reads it by.
            assert_eq!(unsafe { ((two + 100) as *const u8).read_volatile() }, round);
            assert!(!writable(one) && !writable(two) && !published(one, one + BLOCK) && !published(two, two + BLOCK));
            for view in [two, one] {
                assert_eq!(guard(view, view + BLOCK), Some(vec![page(view)]));
                assert_eq!(guard(view, view + BLOCK), Some(Vec::new()));
            }
        }
        for _ in 0..crate::titlewrite::MOST {
            assert_eq!(put(9), Beside::Done);
        }
        assert_eq!(put(9), Beside::Full);
        // A refresh between gives it its share again.
        assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
        assert_eq!(put(9), Beside::Done);
        // Opened by a fault, it is told by that.
        assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
        // SAFETY: a view, opened by the handler.
        unsafe { ((one + 8) as *mut u8).write(1) };
        assert_eq!(put_beside(one / BLOCK, 1, |_| panic!("it is not guarded")), Beside::Cannot);
        assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        drop_views(section, &[one, two], BLOCK);
        crate::title_memory_section_gone(section);
    }

    /// Stores that fault, and copies, as the title makes them: what is there
    /// after, the block's guard and what the next asking says.
    #[test]
    fn stores_and_copies_of_the_title_leave_the_guard() {
        use std::sync::atomic::{AtomicU32, Ordering};
        unsafe extern "system-unwind" fn real(to: *mut u8, from: *const u8, n: usize) -> *mut u8 {
            // SAFETY: by the caller.
            unsafe { std::ptr::copy(from, to, n) };
            to
        }
        const SIZE: usize = 2 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        crate::title_memory_section(section, SIZE as u64, true);
        let pages = |view: usize| vec![view / PAGE, view / PAGE + 1];
        assert_eq!(guard(one, one + SIZE), Some(pages(one)));
        assert_eq!(guard(two, two + SIZE), Some(pages(two)));
        let copy = crate::titlewrite::import("memcpy", real as *const () as usize);
        crate::titlewrite::ON_IN_TEST.set(true);
        let copy = if copy == real as *const () as usize {
            crate::titlewrite::copy_for_test(real as *const () as usize)
        } else {
            copy
        };
        // SAFETY: of that signature.
        let copy: unsafe extern "system-unwind" fn(*mut u8, *const u8, usize) -> *mut u8 = unsafe { std::mem::transmute(copy) };
        // No change of mapping meanwhile but the other tests' moments of it:
        // a store that meets one opens the block, as before.
        let mut kept = 0;
        let quiet = || {
            while title_memory_reading_now().is_none() {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        };
        for round in 1..200u32 {
            quiet();
            // SAFETY (all): words of the view.
            unsafe { ((one + 64) as *mut u32).write_volatile(round) };
            let was = unsafe { AtomicU32::from_ptr((two + 64) as *mut u32) }.fetch_sub(1, Ordering::SeqCst);
            assert_eq!((was, unsafe { ((one + 64) as *const u32).read_volatile() }), (round, round - 1));
            let bytes = vec![round as u8; 3000 + round as usize];
            // Over the end of the first block.
            assert_eq!(unsafe { copy((one + BLOCK - 1000) as *mut u8, bytes.as_ptr(), bytes.len()) } as usize, one + BLOCK - 1000);
            let there = unsafe { std::slice::from_raw_parts((two + BLOCK - 1000) as *const u8, bytes.len()) };
            assert!(there == bytes && unsafe { ((two + BLOCK + 2000 + round as usize) as *const u8).read_volatile() } != round as u8);
            kept += usize::from(!writable(one) && !writable(two));
            for view in [one, two] {
                assert_eq!(guard(view, view + SIZE), Some(pages(view)), "round {round}");
                assert_eq!(guard(view, view + SIZE), Some(Vec::new()), "round {round}");
            }
        }
        assert!(kept > 10, "the guard stayed {kept} times: {:?}", crate::titlewrite::DONE);
        // What is there already is not written: nothing to tell.
        for k in 0..10 {
            // SAFETY (all): as above.
            unsafe { ((one + 64) as *mut u32).write_volatile(198) };
            let same = unsafe { std::slice::from_raw_parts((one + BLOCK - 900) as *const u8, 1500) }.to_vec();
            unsafe { copy((one + BLOCK - 900) as *mut u8, same.as_ptr(), same.len()) };
            assert!(!writable(one) && !writable(two), "{k}");
        }
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()));
        // Many stores to a block: it is opened.
        quiet();
        for k in 0..20 {
            unsafe { ((one + 128 + k * 4) as *mut u32).write_volatile(7) };
        }
        assert!(writable(one));
        crate::titlewrite::ON_IN_TEST.set(false);
        drop_views(section, &[one, two], SIZE);
        crate::title_memory_section_gone(section);
    }

    /// Of a page taken before, what is taken again is the kernel's pages
    /// written since; where they are not known, all of it.
    #[test]
    fn what_is_taken_again_is_what_was_written() {
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let p = unsafe {
            VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert_ne!(p, 0);
        let write = |at: usize| {
            // SAFETY: committed pages of ours.
            unsafe { ((p + at) as *mut u8).write_volatile(1) }
        };
        let tracked = track(p, 4 * PAGE, false).expect("watched");
        // (Other tests' memory was here.)
        (0..4).for_each(|page| write(page * PAGE + 5));
        assert_eq!(tracked.take(p, p + 4 * PAGE), [(p, p + 4 * PAGE)], "never taken");
        assert!(tracked.take(p, p + 4 * PAGE).is_empty());
        write(PAGE + 5000);
        write(PAGE + 8192);
        write(PAGE + 65535);
        write(2 * PAGE);
        assert_eq!(
            tracked.take(p, p + 4 * PAGE),
            [(p + PAGE + 4096, p + PAGE + 3 * 4096), (p + 2 * PAGE - 4096, p + 2 * PAGE + 4096)]
        );
        write(2 * PAGE + 70);
        // Two askings' writes are in what is taken after both.
        assert!(writes(p, p + 4 * PAGE, false).is_some());
        write(2 * PAGE + 9000);
        assert_eq!(tracked.take(p, p + 4 * PAGE), [(p + 2 * PAGE, p + 2 * PAGE + 4096), (p + 2 * PAGE + 8192, p + 2 * PAGE + 12288)]);
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// The frames pages were last landed in.
    #[test]
    fn landed_pages_are_known_by_their_frame() {
        static LANDED: Landed = Landed([const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; Landed::PIECES]);
        let landed = &LANDED;
        for page in [0, 5, Landed::PAGES - 1, Landed::PAGES, 7 * Landed::PAGES + 3] {
            assert!(!landed.since(page, 0, 100));
            landed.note(page, 100);
            assert!(landed.since(page, 100, 100) && landed.since(page, 0, 100) && landed.since(page, 90, 110));
            assert!(!landed.since(page, 101, 110));
            landed.note(page, 0x1_0000_0005);
            assert!(landed.since(page, 0x1_0000_0000, 0x1_0000_0007) && !landed.since(page, 0x1_0000_0006, 0x1_0000_0007));
            assert!(!landed.since(page + 1, 0, 0x1_0000_0007));
        }
        landed.note(usize::MAX / 4096, 1);
        assert!(!landed.since(usize::MAX / 4096, 0, 1));
    }

    /// The set of blocks against another of the same.
    #[test]
    fn blocks_are_a_set() {
        let (set, mut other) = (Blocks::new(), std::collections::BTreeSet::new());
        let mut seed = 1u64;
        let mut next = |n: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as usize % n
        };
        for round in 0..40_000u32 {
            // About the ends of pieces and words.
            let block = [0, 63, Blocks::IN_PIECE, 3 * Blocks::IN_PIECE - 70][next(4)] + next(140);
            if next(3) == 0 {
                assert_eq!(set.remove(block), other.remove(&block));
            } else {
                assert_eq!(set.insert(block), other.insert(block));
            }
            assert_eq!(set.contains(block), other.contains(&block));
            if round.is_multiple_of(64) {
                let a = [0, 63, Blocks::IN_PIECE, 3 * Blocks::IN_PIECE - 70][next(4)] + next(140);
                let b = a + [next(10), next(300), 2 * Blocks::IN_PIECE + next(100)][next(3)];
                assert!(set.range(a..b).eq(other.range(a..b).copied()), "{a}..{b}");
                assert!(set.range(a..).eq(other.range(a..).copied()) && set.range(..).eq(other.iter().copied()));
                assert!(set.range(a..=b).eq(other.range(a..=b).copied()));
                assert_eq!(set.len(), other.len());
            }
        }
        assert_eq!(set.range(5..usize::MAX).next(), other.range(5..).next().copied());
    }

    /// What is known of a block by its bit is so at every view of its page:
    /// the write through one takes the bits of all.
    #[test]
    fn bits_go_at_every_view() {
        const SIZE: usize = 2 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        let ask = |at: usize| writes(at, at + SIZE, true).expect("a view");
        for at in [one, two, one, two] {
            ask(at);
        }
        assert!(published(one, one + SIZE) && published(two, two + SIZE));
        let (before, _) = ask(two);
        // SAFETY: the first view, opened by the handler.
        unsafe { ((one + BLOCK + 8) as *mut u8).write(1) };
        assert!(published(one, one + BLOCK) && published(two, two + BLOCK), "the other block is as it was");
        assert!(!published(one + BLOCK, one + SIZE) && !published(two + BLOCK, two + SIZE));
        let told = |at: usize| ask(at).1.iter().find(|w| w.0 == (at + BLOCK) / PAGE).map_or(0, |w| w.1);
        assert!(told(two) > before && told(one) > before);
        drop_views(section, &[one, two], SIZE);
    }

    /// While the kernel writes through one view, the same page at another
    /// is told as written at every asking, and the first is not guarded.
    #[test]
    fn what_the_kernel_writes_through_is_not_guarded_for_another_view() {
        let (section, one, two) = two_views(BLOCK);
        let page = one / PAGE;
        assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        let writing = kernel_writing(two, 100);
        for _ in 0..3 {
            assert_eq!(guard(one, one + BLOCK), Some(vec![page]), "the kernel may be writing it");
            assert!(writable(two));
        }
        assert!(!written_since_taken(one, 8), "by whom is not known");
        drop(writing);
        assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
        assert!(!writable(two));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        // SAFETY: opened by the handler.
        unsafe { ((two + 8) as *mut u8).write(1) };
        assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
        drop_views(section, &[one, two], BLOCK);
    }

    /// What shaders wrote, put in past the guards and told at one view, is
    /// told at the others, whose copies have not got it; and so is what we
    /// wrote while a submission's one asking stands.
    #[test]
    fn what_is_put_in_beside_the_guards_is_told_at_every_view() {
        let (section, one, two) = two_views(BLOCK);
        writes(two, two + BLOCK, true).expect("a view");
        let (before, _) = writes(two, two + BLOCK, true).expect("a view");
        assert!(published(two, two + BLOCK));
        landed_beside(&[one / 4096 + 3], &[(one + 3 * 4096, 16)]);
        let (_, told) = writes(two, two + BLOCK, true).expect("a view");
        assert!(told.iter().any(|w| w.0 == two / PAGE && w.1 > before), "{told:?} after {before}");
        assert!(landed_lately(two + 3 * 4096, 16, 1) && !landed_lately(two + 4 * 4096, 16, 1));
        drop_views(section, &[one, two], BLOCK);
    }

    /// A view is cut in two by the runtime: until that is done, its pages
    /// count as written wherever else they are shown.
    #[test]
    fn a_view_being_split_leaves_its_pages_unguarded_elsewhere() {
        const SIZE: usize = 3 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        let pages: Vec<usize> = (0..3).map(|k| one / PAGE + k).collect();
        assert_eq!(guard(one, one + SIZE), Some(pages.clone()));
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()));
        let changing = title_memory_remapping();
        title_memory_splitting(two, SIZE);
        title_memory_unmapping(two, SIZE);
        for _ in 0..2 {
            assert_eq!(guard(one, one + SIZE), Some(pages.clone()), "written through the part that stays");
        }
        // The first and last page stay mapped.
        for k in [0, 2] {
            title_memory_remapped(two + k * BLOCK, BLOCK);
            crate::inplace::title_memory_view(two + k * BLOCK, BLOCK, section, (k * BLOCK) as u64);
        }
        drop(changing);
        assert_eq!(guard(one, one + SIZE), Some(pages));
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()));
        assert!(!writable(two) && writable(two + BLOCK) && !writable(two + 2 * BLOCK));
        drop_views(section, &[one, two], SIZE);
    }

    /// A page shown in more than `MANY_VIEWS` views is guarded at each by
    /// itself: the others stay writable, and nothing looks through them all.
    #[test]
    fn a_page_of_many_views_is_guarded_one_view_at_a_time() {
        let (section, one, two) = two_views(BLOCK);
        let filler = one + (1 << 45);
        for n in 0..MANY_VIEWS {
            crate::inplace::title_memory_view(filler + n * BLOCK, BLOCK, section, 0);
        }
        assert_eq!(guard(one, one + BLOCK), Some(vec![one / PAGE]));
        assert!(writable(two), "another view of it is left alone");
        // SAFETY: the guarded view, opened by the handler.
        unsafe { ((one + 8) as *mut u8).write(1) };
        assert_eq!(guard(one, one + BLOCK), Some(vec![one / PAGE]));
        title_memory_remapped(filler, MANY_VIEWS * BLOCK);
        drop_views(section, &[one, two], BLOCK);
    }

    /// A write or mapping that runs past the end of the address space (a
    /// title's `fread` with a huge count) covers up to the end; the sum used
    /// to overflow. Up there no test has guarded blocks.
    #[test]
    fn ranges_past_the_address_space_end_do_not_overflow() {
        let top = usize::MAX - 16;
        writing(top, PAGE);
        title_memory_remapped(top, usize::MAX);
        title_memory_remapped_batch(&[(top, usize::MAX)]);
        title_memory_unmapping_batch(&[]);
        title_memory_remapped_batch(&[]);
    }

    #[test]
    fn title_memory_batch_skips_guards_write_when_unaffected_and_clears_protected_absent_foreign() {
        let writes = || TEST_CHANGED_GUARDS_WRITES.with(std::cell::Cell::get);
        let clean = 0x6_8000_0000usize;
        let clean_runs = [(clean, BLOCK), (clean + 2 * BLOCK, BLOCK)];
        assert!(!needs_guards_write(&clean_runs));

        // 无受影响区间调用批接口应直接走快径完成，0 次进入 `GUARDS.write()`。
        let before = writes();
        title_memory_remapped_batch(&clean_runs);
        title_memory_unmapping_batch(&clean_runs);
        assert_eq!(writes(), before, "unaffected batch must skip GUARDS.write()");

        // `CHANGING` 激活时：`unmapping` 登记独立叶锁 `LEFT_ALONE.changing`，无护栏交集时 0 次进入 `GUARDS.write()`。
        {
            let _changing = title_memory_remapping();
            assert!(!needs_guards_write(&[(clean, BLOCK)]));
            let w0 = writes();
            title_memory_remapped_batch(&clean_runs);
            assert_eq!(writes(), w0, "remapped batch does not take GUARDS.write()");
            title_memory_unmapping_batch(&[(clean, BLOCK), (clean + BLOCK, BLOCK)]);
            assert_eq!(
                writes(),
                w0,
                "unaffected unmapping batch under CHANGING must skip GUARDS.write()"
            );
            assert!(left_alone_block(clean / BLOCK) && left_alone_block(clean / BLOCK + 1));
            assert!(
                LEFT_ALONE
                    .lock()
                    .unwrap()
                    .changing
                    .iter()
                    .any(|&(a, b)| a <= clean / BLOCK && b >= clean / BLOCK + 2)
            );
        }
        assert!(
            !LEFT_ALONE
                .lock()
                .unwrap()
                .changing
                .iter()
                .any(|&(a, b)| a <= clean / BLOCK && b >= clean / BLOCK + 2)
        );

        // `absent` + `held` + `PUBLISHED` 命中时不得跳过写锁，批通知后须全部清除。
        let abs_blk = 0x6_8100_0000usize / BLOCK;
        {
            let g = guards();
            g.absent.insert(abs_blk);
            g.held.insert(abs_blk);
            PUBLISHED.set(abs_blk);
        }
        assert!(needs_guards_write(&[(abs_blk * BLOCK, BLOCK)]));
        let w_abs = writes();
        title_memory_remapped_batch(&[(abs_blk * BLOCK, BLOCK)]);
        assert_eq!(writes(), w_abs + 1);
        {
            let g = guards_shared();
            assert!(!g.absent.contains(abs_blk));
            assert!(!g.held.contains(abs_blk));
            assert!(!PUBLISHED.any(abs_blk, abs_blk + 1));
        }

        // `foreign` 命中时不得跳过写锁，批解映射后须清除。
        let for_blk = 0x6_8200_0000usize / BLOCK;
        {
            let g = guards();
            g.foreign.insert(for_blk);
        }
        assert!(needs_guards_write(&[(for_blk * BLOCK, BLOCK)]));
        let w_for = writes();
        title_memory_unmapping_batch(&[(for_blk * BLOCK, BLOCK)]);
        assert_eq!(writes(), w_for + 1);
        assert!(!guards_shared().foreign.contains(for_blk));

        // 真实受护栏视图命中 `protected` 时不得跳过写锁，2 段区间仅取 1 次写锁并全部恢复可写。
        let (section, one, two) = two_views(2 * BLOCK);
        assert_eq!(guard(one, one + 2 * BLOCK), Some(vec![one / PAGE, (one + BLOCK) / PAGE]));
        assert!(!writable(one) && !writable(one + BLOCK));
        assert!(needs_guards_write(&[(one, BLOCK), (one + BLOCK, BLOCK)]));
        let w_prot = writes();
        title_memory_remapped_batch(&[(one, BLOCK), (one + BLOCK, BLOCK)]);
        assert_eq!(writes(), w_prot + 1);
        assert!(writable(one) && writable(one + BLOCK));
        drop_views(section, &[one, two], 2 * BLOCK);
    }

    #[test]
    fn title_memory_views_batch_unguards_aliased_protected_views() {
        use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
        use windows_sys::Win32::System::Memory::{CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile};
        const SIZE: usize = 2 * BLOCK;
        // SAFETY: fresh pagefile section mapped twice for alias guard verification.
        let (section, one, two) = unsafe {
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                SIZE as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let one = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, SIZE).Value as usize;
            let two = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, SIZE).Value as usize;
            assert_ne!(one, 0);
            assert_ne!(two, 0);
            (section as usize, one, two)
        };
        crate::inplace::title_memory_view(one, SIZE, section, 0);
        assert_eq!(guard(one, one + SIZE), Some(vec![one / PAGE, (one + BLOCK) / PAGE]));
        assert!(!writable(one) && !writable(one + BLOCK));
        // 批量登记指向同一物理段的新别名视图 `two`：必须单次解开已护栏的 `one` 两块。
        crate::inplace::title_memory_views_batch(&[
            (two, BLOCK, section, 0),
            (two + BLOCK, BLOCK, section, BLOCK as u64),
        ]);
        assert!(writable(one) && writable(one + BLOCK));
        drop_views(section, &[one, two], SIZE);
    }

    #[test]
    fn kernel_writing_on_private_memory_skips_guards_write_and_opens_guarded_views() {
        // 1. 普通未护栏私有页：`kernel_writing` 与 `Drop` 均应 0 次获取 `GUARDS.write()`。
        // SAFETY: 独立测试分配并在末尾释放。
        let priv_p = unsafe {
            VirtualAlloc(std::ptr::null(), 2 * BLOCK, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
        } as usize;
        assert!(priv_p != 0 && priv_p.is_multiple_of(BLOCK));
        let b0 = priv_p / BLOCK;

        TEST_KERNEL_GUARDS_WRITES.with(|c| c.set(0));
        {
            let kw = kernel_writing(priv_p, 2 * BLOCK);
            assert_eq!(
                TEST_KERNEL_GUARDS_WRITES.with(std::cell::Cell::get),
                0,
                "普通未护栏私有页 kernel_writing 不得进入 GUARDS.write()"
            );
            assert!(left_alone_block(b0) && left_alone_block(b0 + 1));
            assert!(left_alone_kernel_block(b0) && left_alone_kernel_block(b0 + 1));
            drop(kw);
        }
        assert!(!left_alone_block(b0) && !left_alone_block(b0 + 1));
        assert_eq!(TEST_KERNEL_GUARDS_WRITES.with(std::cell::Cell::get), 0);

        // 2. 命中已护栏视图时必须升写锁打开只读保护，并在 `Drop` 后从 `LEFT_ALONE` 移除。
        let (section, one, two) = two_views(2 * BLOCK);
        assert_eq!(guard(one, one + 2 * BLOCK), Some(vec![one / PAGE, (one + BLOCK) / PAGE]));
        assert!(!writable(one) && !writable(one + BLOCK));

        TEST_KERNEL_GUARDS_WRITES.with(|c| c.set(0));
        {
            let kw = kernel_writing(one, 2 * BLOCK);
            assert_eq!(TEST_KERNEL_GUARDS_WRITES.with(std::cell::Cell::get), 1);
            assert!(writable(one) && writable(one + BLOCK));
            assert!(left_alone_block(one / BLOCK) && left_alone_block(one / BLOCK + 1));
            drop(kw);
        }
        assert!(!left_alone_block(one / BLOCK) && !left_alone_block(one / BLOCK + 1));

        title_memory_unmapping(one, 2 * BLOCK);
        drop_views(section, &[one, two], 2 * BLOCK);
        // SAFETY: 释放测试私有分配。
        unsafe { VirtualFree(priv_p as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn changing_unmapping_skips_guards_write_and_dekker_blocks_readonly_arming() {
        // 1. `protect_claimed` Dekker 双检：中间块被 `kernel_writing` 登记在 `LEFT_ALONE` 时，
        //    不得设只读且须释放 `claim`，同时左右相邻块正常受护栏保护。
        let (sec3, v3_a, v3_b) = two_views(3 * BLOCK);
        let b0 = v3_a / BLOCK;
        {
            let _kw = kernel_writing(v3_a + BLOCK, BLOCK);
            {
                let g = guards_shared();
                protect_claimed(&g, b0, b0 + 3, u64::MAX, None);
            }
            assert!(!writable(v3_a) && !writable(v3_a + 2 * BLOCK));
            assert!(writable(v3_a + BLOCK), "LEFT_ALONE 中间块不得被 protect_claimed 设只读");
            assert!(!PROTECTED.any(b0 + 1, b0 + 2));
            assert!(!BUSY.any(b0, b0 + 3), "protect_claimed 返回后不得遗留 BUSY claim");
        }
        title_memory_unmapping(v3_a, 3 * BLOCK);
        drop_views(sec3, &[v3_a, v3_b], 3 * BLOCK);

        // 2. `CHANGING` 重映射无护栏交集：`unmapping_batch` 走 `LEFT_ALONE` 0 次 `GUARDS.write()`，
        //    且期间并发 `guard()` 不得将正在解映射的视图块设只读。
        let (sec2, v2_a, v2_b) = two_views(2 * BLOCK);
        let c0 = v2_a / BLOCK;
        {
            let changing = title_memory_remapping();
            TEST_CHANGED_GUARDS_WRITES.with(|c| c.set(0));
            title_memory_unmapping_batch(&[(v2_a, 2 * BLOCK)]);
            assert_eq!(
                TEST_CHANGED_GUARDS_WRITES.with(std::cell::Cell::get),
                0,
                "CHANGING 下无护栏交集解映射不得进入 GUARDS.write()"
            );
            assert!(left_alone_any(c0, c0 + 2));
            assert!(guard(v2_a, v2_a + 2 * BLOCK).is_some());
            assert!(writable(v2_a) && writable(v2_a + BLOCK));
            assert!(!PROTECTED.any(c0, c0 + 2));
            drop(changing);
        }
        assert!(!left_alone_any(c0, c0 + 2));
        title_memory_unmapping(v2_a, 2 * BLOCK);
        drop_views(sec2, &[v2_a, v2_b], 2 * BLOCK);

        // 3. `arm_cold_range` Dekker 双检：与 `LEFT_ALONE` 交叠时不得置只读或残留 `COLD_ARMED`。
        // SAFETY: 独立写监视测试分配并在末尾释放。
        let priv_p = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                2 * PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert!(priv_p != 0 && priv_p.is_multiple_of(PAGE));
        let p0 = priv_p / PAGE;
        {
            let _kw = kernel_writing(priv_p, 2 * PAGE);
            let mut budget = 4usize;
            let extra = arm_cold_range(
                ColdCandidate { first: p0, last: p0 + 2 },
                &mut budget,
            );
            assert!(extra.is_none());
            assert_eq!(budget, 4);
            assert!(writable(priv_p) && writable(priv_p + PAGE));
            assert!(!COLD_ARMED.any(p0, p0 + 2));
            assert!(!COLD_CLEAN.any(p0, p0 + 2));
        }
        title_memory_freed(priv_p, 0);
        // SAFETY: 释放测试分配。
        unsafe { VirtualFree(priv_p as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn unguard_coalesces_contiguous_blocks_and_preserves_foreign_protection() {
        use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READ, PAGE_READONLY, VirtualProtect};

        // 1. 同分配 4 个连续护栏块应合并为单次 `VirtualProtect` 并全部恢复可写。
        let (section, one, two) = two_views(4 * BLOCK);
        assert_eq!(
            guard(one, one + 4 * BLOCK).map(|w| w.len()),
            Some(4),
            "4 块视图应全部进入受护栏状态"
        );
        let b0 = one / BLOCK;
        for k in 0..4 {
            assert!(!writable(one + k * BLOCK));
        }
        TEST_UNGUARD_VP_CALLS.with(|c| c.set(0));
        {
            let g = guards();
            unguard(&g, &[b0, b0 + 1, b0 + 2, b0 + 3]);
        }
        assert_eq!(
            TEST_UNGUARD_VP_CALLS.with(std::cell::Cell::get),
            1,
            "4 个连续同分配块应合并为 1 次 VirtualProtect"
        );
        for k in 0..4 {
            assert!(writable(one + k * BLOCK));
        }
        assert!(!PROTECTED.any(b0, b0 + 4));
        title_memory_unmapping(one, 4 * BLOCK);
        drop_views(section, &[one, two], 4 * BLOCK);

        // 2. 跨独立分配且含代码页：按 `VirtualQuery` 同保护区段切片，直接跳过代码页、仅对只读块调 1 次 `VirtualProtect`。
        let ph = placeholder(2);
        private_at(ph, PAGE_EXECUTE_READ);
        private_at(ph + BLOCK, PAGE_READONLY);
        let pb0 = ph / BLOCK;
        {
            let g = guards();
            g.protected.insert(pb0);
            g.protected.insert(pb0 + 1);
            PROTECTED.set(pb0);
            PROTECTED.set(pb0 + 1);
            TEST_UNGUARD_VP_CALLS.with(|c| c.set(0));
            unguard(&g, &[pb0, pb0 + 1]);
        }
        assert_eq!(
            TEST_UNGUARD_VP_CALLS.with(std::cell::Cell::get),
            1,
            "代码页跳过 VirtualProtect，仅对相邻只读块调用 1 次"
        );
        assert_eq!(protection(ph), PAGE_EXECUTE_READ, "代码页保护不得被改写");
        assert!(writable(ph + BLOCK), "相邻只读块须恢复可写");
        assert!(!PROTECTED.any(pb0, pb0 + 2));
        // SAFETY: 释放占位符替换得到的两段独立私有分配。
        unsafe {
            VirtualFree(ph as *mut _, 0, MEM_RELEASE);
            VirtualFree((ph + BLOCK) as *mut _, 0, MEM_RELEASE);
        }

        // 3. 同分配混合保护 `[PAGE_READONLY, PAGE_EXECUTE_READ]` 与 `[PAGE_EXECUTE_READ, PAGE_READONLY]`：
        //    `VirtualQuery` 按同保护边界拆分，绝不剥离 `.text` 的 `EXECUTE` 权限，也不误把只读数据改可执行。
        // SAFETY: 独立 3 块私有分配并在末尾释放。
        let mixed = unsafe {
            VirtualAlloc(std::ptr::null(), 3 * BLOCK, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
        } as usize;
        assert!(mixed != 0 && mixed.is_multiple_of(BLOCK));
        let mut old = 0u32;
        // SAFETY: 本测试独占的 3 块已提交私有内存。
        unsafe {
            assert_ne!(VirtualProtect(mixed as *const _, BLOCK, PAGE_READONLY, &mut old), 0);
            assert_ne!(
                VirtualProtect((mixed + BLOCK) as *const _, BLOCK, PAGE_EXECUTE_READ, &mut old),
                0
            );
            assert_ne!(
                VirtualProtect((mixed + 2 * BLOCK) as *const _, BLOCK, PAGE_READONLY, &mut old),
                0
            );
        }
        let mb0 = mixed / BLOCK;
        {
            let g = guards();
            for k in 0..3 {
                g.protected.insert(mb0 + k);
                PROTECTED.set(mb0 + k);
            }
            TEST_UNGUARD_VP_CALLS.with(|c| c.set(0));
            unguard(&g, &[mb0, mb0 + 1, mb0 + 2]);
        }
        assert_eq!(
            TEST_UNGUARD_VP_CALLS.with(std::cell::Cell::get),
            2,
            "中间代码页零 VirtualProtect，两端只读块各 1 次"
        );
        assert!(writable(mixed), "首块只读区须恢复可写");
        assert_eq!(
            protection(mixed + BLOCK),
            PAGE_EXECUTE_READ,
            "同分配混合区中的代码页 EXECUTE 权限绝不可被剥离"
        );
        assert!(writable(mixed + 2 * BLOCK), "尾块只读区须恢复可写");
        assert!(!PROTECTED.any(mb0, mb0 + 3));
        // SAFETY: 释放测试分配。
        unsafe { VirtualFree(mixed as *mut _, 0, MEM_RELEASE) };

        // 4. 同分配多块全为 `PAGE_EXECUTE_READ`：零 `VirtualProtect` 直接跳过并清 `PROTECTED`。
        // SAFETY: 独立可执行只读测试分配并在末尾释放。
        let exec = unsafe {
            VirtualAlloc(std::ptr::null(), 2 * BLOCK, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READ)
        } as usize;
        assert!(exec != 0 && exec.is_multiple_of(BLOCK));
        let eb0 = exec / BLOCK;
        {
            let g = guards();
            g.protected.insert(eb0);
            g.protected.insert(eb0 + 1);
            PROTECTED.set(eb0);
            PROTECTED.set(eb0 + 1);
            TEST_UNGUARD_VP_CALLS.with(|c| c.set(0));
            unguard(&g, &[eb0, eb0 + 1]);
        }
        assert_eq!(TEST_UNGUARD_VP_CALLS.with(std::cell::Cell::get), 0);
        assert_eq!(protection(exec), PAGE_EXECUTE_READ);
        assert_eq!(protection(exec + BLOCK), PAGE_EXECUTE_READ);
        assert!(!PROTECTED.any(eb0, eb0 + 2));
        // SAFETY: 释放测试分配。
        unsafe { VirtualFree(exec as *mut _, 0, MEM_RELEASE) };
    }
}

#[cfg(test)]
mod mapping_tests {
    use super::{title_memory_reading, title_memory_remapping};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, mpsc};
    use std::time::Duration;

    /// A change of mapping waits for a read in place that is under way, and
    /// a read in place waits for a change of mapping.
    #[test]
    fn reads_in_place_and_remappings_wait_for_each_other() {
        // A reader holds; the change does not begin until it lets go.
        let changed = Arc::new(AtomicBool::new(false));
        let reading = title_memory_reading();
        let (began, wait) = mpsc::channel();
        let change = {
            let changed = changed.clone();
            std::thread::spawn(move || {
                began.send(()).unwrap();
                let _changing = title_memory_remapping();
                changed.store(true, Ordering::SeqCst);
            })
        };
        wait.recv().unwrap();
        std::thread::sleep(Duration::from_millis(100));
        assert!(!changed.load(Ordering::SeqCst), "the mapping changed under a read in place");
        drop(reading);
        change.join().unwrap();
        assert!(changed.load(Ordering::SeqCst));
        // A change holds; the read does not begin until it is done.
        let read = Arc::new(AtomicBool::new(false));
        let changing = title_memory_remapping();
        let (began, wait) = mpsc::channel();
        let reader = {
            let read = read.clone();
            std::thread::spawn(move || {
                began.send(()).unwrap();
                let _reading = title_memory_reading();
                read.store(true, Ordering::SeqCst);
            })
        };
        wait.recv().unwrap();
        std::thread::sleep(Duration::from_millis(100));
        assert!(!read.load(Ordering::SeqCst), "a read in place began during a change of mapping");
        drop(changing);
        reader.join().unwrap();
        assert!(read.load(Ordering::SeqCst));
    }
}

#[cfg(test)]
mod many_askers_tests {
    use super::{PAGE, writes};
    use windows_sys::Win32::System::Memory::*;

    /// Threads that write pages and ask about overlapping ranges at the same
    /// time: whoever wrote a page before asking is told of that write (by
    /// its own asking or by one that took the kernel's answer before it).
    #[test]
    fn no_write_is_lost_between_askers() {
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        const PAGES: usize = 48;
        const THREADS: usize = 8;
        // SAFETY: a reservation of our own, freed at the end.
        let at = unsafe {
            VirtualAlloc(std::ptr::null(), PAGES * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert!(at != 0 && at.is_multiple_of(PAGE));
        std::thread::scope(|s| {
            for t in 0..THREADS {
                s.spawn(move || {
                    let mut last = [0u64; PAGES];
                    let mut seed = t as u64 * 7919 + 1;
                    let mut next = |n: usize| {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        (seed >> 33) as usize % n
                    };
                    for _ in 0..4000 {
                        let page = next(PAGES);
                        let from = page - next(page.min(12) + 1);
                        let to = page + 1 + next((PAGES - page).min(12));
                        // SAFETY: committed memory of ours; what the racing
                        // writers leave in it does not matter.
                        unsafe { ((at + page * PAGE + t * 8) as *mut u64).write_volatile(1) };
                        let (now, written) = writes(at + from * PAGE, at + to * PAGE, false).expect("write-watched");
                        let number = written.iter().find(|w| w.0 == at / PAGE + page).map_or(0, |w| w.1);
                        assert!(number > last[page], "page {page}: {number} is not after {}", last[page]);
                        for l in &mut last[from..to] {
                            *l = now;
                        }
                    }
                });
            }
        });
        // SAFETY: the reservation made above.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    /// The same of view memory, which is guarded: what its bits answer
    /// misses no write either, however often blocks are opened and guarded
    /// again between.
    #[test]
    fn no_write_to_views_is_lost_between_askers() {
        writes_to_views_are_not_lost::<1>(0, 0);
    }

    /// The same with renderer port #6 ([`super::port_guard`]): faults and
    /// refreshes beside one another under the shared lock, each block's state
    /// changed by the holder of its claim.
    #[test]
    fn no_write_to_views_is_lost_between_askers_with_port_6() {
        writes_to_views_are_not_lost::<1>(0, 1);
    }

    /// Pages at three addresses, a view coming and going, with port #6; and
    /// with half the threads under the shared lock and half under the lock
    /// alone (the switch changes in an A/B run).
    #[test]
    fn no_write_through_another_view_is_lost_with_port_6() {
        writes_to_views_are_not_lost::<3>(0, 1);
        writes_to_views_are_not_lost::<3>(0, 2);
    }

    /// Resting blocks with port #6, hot ones resting longer.
    #[test]
    fn no_write_to_resting_views_is_lost_with_port_6() {
        writes_to_views_are_not_lost::<3>(50, 1);
        writes_to_views_are_not_lost::<1>(50, 2);
    }

    /// The same with blocks that rest after a write ([`super::rest`]).
    #[test]
    fn no_write_to_resting_views_is_lost_between_askers() {
        writes_to_views_are_not_lost::<1>(50, 0);
        writes_to_views_are_not_lost::<3>(50, 0);
    }

    /// The same of pages shown at three addresses, each of which has copies
    /// of its own: a write through any of them, or put past the guards, is
    /// told at all. A fourth view comes and goes meanwhile, and is written
    /// too. (The first assertion fails within a few rounds if a guard holds
    /// for one address only, `VICTORY_VIEW_GUARD=0`.)
    #[test]
    fn no_write_through_another_view_is_lost_between_askers() {
        writes_to_views_are_not_lost::<3>(0, 0);
    }

    /// `port`: 0, renderer port #6 off; 1, on in all threads; 2, on in every
    /// other thread.
    fn writes_to_views_are_not_lost<const VIEWS: usize>(rest: u64, port: u8) {
        let rest = std::time::Duration::from_micros(rest);
        const PAGES: usize = 12;
        const THREADS: usize = 8;
        // SAFETY: views of a section of our own.
        let (section, all): (usize, [usize; VIEWS]) = unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (PAGES * PAGE) as u32,
                std::ptr::null(),
            );
            crate::title_memory_section(section as usize, (PAGES * PAGE) as u64, true);
            let all = std::array::from_fn(|_| {
                let at = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, PAGES * PAGE).Value as usize;
                assert!(at != 0 && at.is_multiple_of(PAGE));
                super::title_memory_remapped(at, PAGES * PAGE);
                crate::title_memory_view(at, PAGES * PAGE, section as usize, 0);
                at
            });
            (section as usize, all)
        };
        let by_bits = std::sync::atomic::AtomicUsize::new(0);
        let port6 = |what: usize| super::PORT6[what].load(std::sync::atomic::Ordering::Relaxed);
        let port6_before = [super::P6_FAULTS, super::P6_GUARDS].map(port6);
        let past = std::sync::atomic::AtomicUsize::new(0);
        let title_beside = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|s| {
            if VIEWS > 1 {
                s.spawn(move || {
                    super::REST_IN_TEST.set(rest);
                    super::PORT_GUARD_IN_TEST.set(port == 1);
                    let mut last = [0u64; VIEWS];
                    for round in 0..300usize {
                        let (page, asked) = (round * 5 % PAGES, round % VIEWS);
                        // SAFETY (all): a view of one page of the section,
                        // this thread's alone.
                        let one = unsafe {
                            MapViewOfFile(section as _, FILE_MAP_WRITE, 0, (page * PAGE) as u32, PAGE).Value as usize
                        };
                        assert_ne!(one, 0);
                        super::title_memory_remapped(one, PAGE);
                        crate::title_memory_view(one, PAGE, section, (page * PAGE) as u64);
                        unsafe { ((one + THREADS * 8) as *mut u64).write_volatile(round as u64) };
                        let (now, written) =
                            writes(all[asked] + page * PAGE, all[asked] + (page + 1) * PAGE, true).expect("a view");
                        let number = written.first().map_or(0, |w| w.1);
                        assert!(number > last[asked], "page {page}, through a new view: {number} is not after {}", last[asked]);
                        last[asked] = now.max(last[asked]);
                        {
                            let _changing = super::title_memory_remapping();
                            super::title_memory_unmapping(one, PAGE);
                            unsafe { UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: one as *mut _ }) };
                        }
                        last = [last[asked]; VIEWS];
                    }
                });
            }
            for t in 0..THREADS {
                let (by_bits, past, title_beside) = (&by_bits, &past, &title_beside);
                s.spawn(move || {
                    super::REST_IN_TEST.set(rest);
                    super::PORT_GUARD_IN_TEST.set(port == 1 || port == 2 && t % 2 == 1);
                    super::HOT_IN_TEST.set(if rest.is_zero() { 0 } else { 20 });
                    let mut last = [[0u64; PAGES]; VIEWS];
                    let mut seed = t as u64 * 7919 + 1;
                    let mut next = |n: usize| {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        (seed >> 33) as usize % n
                    };
                    for _ in 0..500 {
                        let page = next(PAGES);
                        let from = page - next(page.min(3) + 1);
                        let to = page + 1 + next((PAGES - page).min(3));
                        // Written through one view, asked about at another.
                        let (through, asked) = (all[next(VIEWS)], next(VIEWS));
                        #[allow(unused_assignments)]
                        let mut how = 0;
                        let (at, last) = (all[asked], &mut last[asked]);
                        if next(4) != 0 {
                            // As in the test above, or after a word of ours,
                            // or past the guard.
                            let word = through + page * PAGE + t * 8;
                            // SAFETY (both): as above.
                            // (Waited for: other tests hold changes of mapping.)
                            // (Some as a copy of the title's, or a store of it, does.)
                            if next(3) == 0
                                && super::put_beside(word / PAGE, 1, |delta| unsafe {
                                    (word.wrapping_add(delta) as *mut u64).write_volatile(3);
                                }) == super::Beside::Done
                            {
                                title_beside.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                let (now, written) = writes(at + from * PAGE, at + to * PAGE, true).expect("a view");
                                let number = written.iter().find(|w| w.0 == at / PAGE + page).map_or(0, |w| w.1);
                                assert!(number > last[page], "page {page}, beside: {number} is not after {}", last[page]);
                                for l in &mut last[from..to] {
                                    *l = now;
                                }
                                continue;
                            }
                            let reading = (next(3) == 0).then(super::title_memory_reading);
                            how = usize::from(reading.is_some());
                            let beside = reading.as_ref().and_then(|_| crate::inplace::beside(word, 8));
                            if let Some(to) = beside {
                                unsafe { (to as *mut u64).write_volatile(2) };
                                super::landed_beside(&[word / 4096], &[(word, 8)]);
                                past.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                assert_eq!(unsafe { (word as *const u64).read_volatile() }, 2, "put elsewhere");
                            } else {
                                how += 2;
                                if next(4) == 0 {
                                    super::writing(word, 8);
                                    how += 4;
                                }
                                unsafe { (word as *mut u64).write_volatile(1) };
                            }
                        } else {
                            // Nothing written: what is asked counts as before.
                            by_bits.fetch_add(
                                usize::from(super::published(at + from * PAGE, at + to * PAGE)),
                                std::sync::atomic::Ordering::Relaxed,
                            );
                            let (now, _) = writes(at + from * PAGE, at + to * PAGE, true).expect("a view");
                            for l in &mut last[from..to] {
                                *l = now;
                            }
                            continue;
                        }
                        let (now, written) = writes(at + from * PAGE, at + to * PAGE, true).expect("a view");
                        let number = written.iter().find(|w| w.0 == at / PAGE + page).map_or(0, |w| w.1);
                        assert!(
                            number > last[page],
                            "{VIEWS} views, page {page}, through {:x} ({how}), asked at {:x}: {number} is not after {}",
                            through / PAGE + page,
                            at / PAGE + page,
                            last[page]
                        );
                        for l in &mut last[from..to] {
                            *l = now;
                        }
                    }
                });
            }
        });
        assert!(by_bits.into_inner() > 0, "the bits answered none");
        if port != 0 {
            let after = [super::P6_FAULTS, super::P6_GUARDS].map(port6);
            assert!(after[0] > port6_before[0] && after[1] > port6_before[1], "port 6: no fault or guard under the shared lock");
        }
        assert!(past.into_inner() > 0, "nothing was put past the guards");
        assert!(title_beside.into_inner() > 0, "nothing of the title's was put in beside the guards");
        // (The view stays: at its address other tests' memory would be told
        // of these writes.)
    }

    /// A range of a placeholder with views in it is known whole, its holes
    /// among it, until something is mapped into one, unmapped from it or
    /// allocated there. A hole that is no placeholder's is asked about.
    #[test]
    fn holes_are_known_until_the_runtime_tells() {
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        const BLOCKS: usize = 8;
        // SAFETY (all): a placeholder and a section of our own, which stay.
        let (at, section) = unsafe {
            let at = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                BLOCKS * PAGE,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, (BLOCKS * PAGE) as u32, std::ptr::null());
            (at, section)
        };
        let map = |block: usize| unsafe {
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
            super::title_memory_remapped(to, PAGE);
        };
        map(1);
        map(5);
        assert!(super::placeholder(at / PAGE) && super::placeholder(at / PAGE + 7) && !super::placeholder(at / PAGE + 5));
        let end = at + BLOCKS * PAGE;
        let ask = |since: u64| -> (u64, Vec<usize>) {
            let (now, written) = writes(at, end, true).expect("a view");
            (now, written.into_iter().filter(|w| w.1 > since).map(|w| w.0 - at / PAGE).collect())
        };
        let (first, all) = ask(0);
        assert_eq!(all, (0..BLOCKS).collect::<Vec<_>>());
        assert!(super::published(at, end), "with its holes");
        // Written; mapped into; unmapped.
        unsafe { ((at + 5 * PAGE) as *mut u8).write_volatile(1) };
        assert!(!super::published(at, end));
        let (second, all) = ask(first);
        assert_eq!(all, [5]);
        map(2);
        assert!(!super::published(at, end));
        let (third, all) = ask(second);
        assert_eq!(all, [2]);
        unsafe { ((at + 2 * PAGE) as *mut u8).write_volatile(1) };
        let (fourth, all) = ask(third);
        assert_eq!(all, [2]);
        super::title_memory_unmapping(at + 5 * PAGE, PAGE);
        unsafe {
            let view = MEMORY_MAPPED_VIEW_ADDRESS { Value: (at + 5 * PAGE) as *mut _ };
            UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER);
        }
        let (fifth, all) = ask(fourth);
        assert_eq!(all, [5]);
        assert!(super::published(at, end));
        // Told of memory there, though there is none: asked about again.
        super::title_memory_allocated(at, PAGE);
        assert!(!super::published(at, end));
        let (_, all) = ask(fifth);
        assert_eq!(all, []);
        // A reservation of the ordinary kind is no placeholder.
        let plain = unsafe { VirtualAlloc(std::ptr::null(), PAGE, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        assert!(!super::placeholder(plain / PAGE));
        super::look_at_holes();
        assert!(!super::published(at, end), "block 0 stays asked about");
        assert!(super::published(at + PAGE, end), "the others are as they were");
        super::title_memory_unmapping(at, BLOCKS * PAGE);
    }

    /// Pages mapped into a placeholder, written and unmapped again, each by a
    /// thread of its own as the runtime does it, while others ask about all
    /// of it: what was written, and that a page came or went, is told to
    /// whoever asks after it, and blocks are known by their bits meanwhile.
    #[test]
    fn no_mapping_is_lost_between_askers() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        const BLOCKS: usize = 12;
        // SAFETY (all): a placeholder and a section of our own, which stay.
        let (at, section) = unsafe {
            let at = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                BLOCKS * PAGE,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            for block in 0..BLOCKS - 1 {
                VirtualFree((at + block * PAGE) as *mut _, PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
            }
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, (BLOCKS * PAGE) as u32, std::ptr::null());
            (at, section as usize)
        };
        let end = at + BLOCKS * PAGE;
        let (stop, by_bits) = (AtomicBool::new(false), AtomicUsize::new(0));
        let number = |written: &[(usize, u64)], block: usize| written.iter().find(|w| w.0 == at / PAGE + block).map_or(0, |w| w.1);
        std::thread::scope(|s| {
            let mappers: Vec<_> = (0..4usize)
                .map(|t| {
                    let number = &number;
                    s.spawn(move || {
                        for round in 0..120 {
                            let block = t * 3 + round % 3;
                            let to = at + block * PAGE;
                            let (before, _) = writes(at, end, true).expect("a view");
                            unsafe {
                                let view = MapViewOfFile3(
                                    section as _,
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
                                super::title_memory_remapped(to, PAGE);
                                (to as *mut u8).write_volatile(round as u8);
                            }
                            let (mapped, written) = writes(at, end, true).expect("a view");
                            assert!(number(&written, block) > before, "mapped and written: not told");
                            unsafe { ((to + 9) as *mut u8).write_volatile(round as u8) };
                            let (again, written) = writes(to, to + PAGE, true).expect("a view");
                            assert!(number(&written, block) > mapped, "written again: not told");
                            super::title_memory_unmapping(to, PAGE);
                            unsafe {
                                let view = MEMORY_MAPPED_VIEW_ADDRESS { Value: to as *mut _ };
                                assert_ne!(UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER), 0);
                            }
                            let _ = again;
                        }
                    })
                })
                .collect();
            for t in 0..3usize {
                let (stop, by_bits) = (&stop, &by_bits);
                s.spawn(move || {
                    let mut k = t;
                    while !stop.load(Ordering::Relaxed) {
                        k = (k * 5 + 3) % 64;
                        let (from, to) = (at + k % 6 * PAGE, end - k / 8 % 5 * PAGE);
                        by_bits.fetch_add(usize::from(super::published(from, to)), Ordering::Relaxed);
                        assert!(writes(from, to, true).is_some());
                    }
                });
            }
            let failed = mappers.into_iter().map(|m| m.join()).filter(Result::is_err).count();
            stop.store(true, Ordering::Relaxed);
            assert_eq!(failed, 0);
        });
        assert!(by_bits.into_inner() > 0, "the bits answered none");
        // All unmapped: known whole, and nothing but holes.
        writes(at, end, true).expect("a view");
        assert!(super::published(at, end));
        super::title_memory_unmapping(at, BLOCKS * PAGE);
    }

    /// A block's bit goes with everything that makes it the title's to write,
    /// or forgets it.
    #[test]
    fn bits_go_with_the_guard() {
        // SAFETY: a view of a section of our own, which stays.
        let at = unsafe {
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, (2 * PAGE) as u32, std::ptr::null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * PAGE).Value as usize
        };
        let end = at + 2 * PAGE;
        let takes: [&dyn Fn(); 4] = [
            &|| super::title_memory_remapped(at, PAGE),
            // SAFETY: the view.
            &|| unsafe { ((at + 8) as *mut u8).write_volatile(1) },
            &|| super::writing(at, 1),
            // (Told again, as of a view mapped there next: it is read-only.)
            &|| {
                super::title_memory_unmapping(at, PAGE);
                assert!(!super::published(at, end), "forgotten");
                super::title_memory_remapped(at, PAGE);
                let mut old = 0;
                // SAFETY: the view.
                unsafe { VirtualProtect(at as *const _, PAGE, PAGE_READWRITE, &mut old) };
            },
        ];
        for (i, take) in takes.iter().enumerate() {
            writes(at, end, true).expect("a view");
            assert!(super::published(at, end), "{i}");
            take();
            assert!(!super::published(at, end), "{i}");
            assert!(super::published(at + PAGE, end), "{i}: the other block");
        }
        super::title_memory_unmapping(at, 2 * PAGE);
    }

    /// A range's bits are all of its blocks', whatever lies beside them.
    #[test]
    fn bits_of_ranges() {
        static BITS: super::Bits = super::Bits::new();
        let blocks = [0usize, 1, 63, 64, 65, 127, 128, 200, 65535, 65536, 65537, 1 << 20, (1 << 31) - 1];
        for &b in &blocks {
            assert!(!BITS.all(b, b + 1));
            BITS.set(b);
            assert!(BITS.all(b, b + 1));
        }
        assert!(BITS.all(0, 2) && BITS.all(63, 66) && BITS.all(127, 129) && BITS.all(65535, 65538));
        assert!(!BITS.all(0, 3) && !BITS.all(62, 64) && !BITS.all(65534, 65536) && !BITS.all(5, 5));
        for b in 300..700 {
            BITS.set(b);
        }
        assert!(BITS.all(300, 700) && !BITS.all(299, 700) && !BITS.all(300, 701));
        BITS.clear(511);
        assert!(!BITS.all(300, 700) && BITS.all(300, 511) && BITS.all(512, 700));
        assert!(!BITS.all(1 << 40, (1 << 40) + 1), "outside the address space");
    }
}

/// Renderer port #7 ([`port_journal`]): the journal's notes in parts.
#[cfg(test)]
mod port7_tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    use windows_sys::Win32::System::Memory::*;

    fn rng(seed: &mut u64, n: usize) -> usize {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (*seed >> 33) as usize % n.max(1)
    }

    /// The parts of a range, its pieces, and what is read of it a part at a
    /// time or holding its parts, over ranges across the parts' bounds.
    #[test]
    fn parts_pieces_and_ranges_agree() {
        const P: usize = 1 << SHARD_SHIFT;
        assert_eq!(shards_of(0, 0), 0);
        assert_eq!(shards_of(0, 1), 1);
        assert_eq!(shards_of(P - 1, P + 1), 0b11);
        assert_eq!(shards_of(63 * P, 65 * P), 1 << 63 | 1);
        assert_eq!(shards_of(5, 5 + SHARDS * P), u64::MAX);
        assert_eq!(pieces(P - 2, 2 * P + 3), Some(vec![(P - 2, P), (P, 2 * P), (2 * P, 2 * P + 3)]));
        assert_eq!(pieces(0, 1 << 40), None);
        let notes = Notes::new();
        let mut want: BTreeMap<usize, u64> = BTreeMap::new();
        let mut seed = 7;
        for n in 1..4000u64 {
            let page = rng(&mut seed, 70 * P);
            let mut held = notes.hold(shards_of_pages([page]), true);
            held.note(page, WHOLE, n);
            want.insert(page, n);
        }
        for _ in 0..500 {
            let first = rng(&mut seed, 70 * P);
            let last = first + rng(&mut seed, 3 * P);
            let expected: Vec<(usize, u64)> = want.range(first..last).map(|(&p, &w)| (p, w)).collect();
            assert_eq!(notes.range(first, last), expected, "{first}..{last} a part at a time");
            assert_eq!(notes.hold(shards_of(first, last), false).range(first, last), expected, "{first}..{last} held");
        }
        // The whole space: each part once.
        assert_eq!(notes.range(0, usize::MAX / 2), want.iter().map(|(&p, &w)| (p, w)).collect::<Vec<_>>());
        assert_eq!(notes.hold(u64::MAX, false).range(0, usize::MAX / 2).len(), want.len());
    }

    /// Noted out of order (shared noters' numbers may come in any order): a
    /// page's note, and its parts', only go up.
    #[test]
    fn notes_only_go_up() {
        let mut s = Shard::new();
        assert_eq!(s.note(3, WHOLE, 9), 0);
        assert_eq!(s.note(3, 0b11, 5), 9);
        assert_eq!(s.written[&3], 9);
        assert_eq!(s.parts_since(3, 8), WHOLE, "all of it at 9");
        assert_eq!(s.note(3, 0b100, 12), 9);
        assert_eq!(s.parts_since(3, 9), 0b100);
        // An older whole note leaves the newer part as it is.
        assert_eq!(s.note(3, WHOLE, 10), 12);
        assert_eq!(s.parts_since(3, 10), 0b100);
        assert_eq!(s.parts_since(3, 9), WHOLE);
        assert_eq!(s.written[&3], 12);
    }

    /// Many threads note pages (holding their parts for writing, a number
    /// taken under them) and read ranges with a fresh number (holding their
    /// parts for reading), the parts taken in any mix: every reader sees
    /// every note of a lower number of its range's pages (what keeps a write
    /// from being lost), and nobody waits for ever. (A watchdog fails the
    /// test after 60 s.)
    #[test]
    fn a_fresh_number_sees_every_lower_note_and_nobody_deadlocks() {
        const P: usize = 1 << SHARD_SHIFT;
        const THREADS: usize = 8;
        const ROUNDS: usize = 3000;
        static NOTES: Notes = Notes::new();
        static NUMBER: AtomicU64 = AtomicU64::new(0);
        let (done, wait) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            // Per thread: what it noted (page, number) and what it read
            // (first, last, number, the notes read).
            type Read = (usize, usize, u64, Vec<(usize, u64)>);
            let logs: Vec<(Vec<(usize, u64)>, Vec<Read>)> = std::thread::scope(|s| {
                let all: Vec<_> = (0..THREADS)
                    .map(|t| {
                        s.spawn(move || {
                            let mut seed = t as u64 * 104_729 + 3;
                            let (mut noted, mut read) = (Vec::new(), Vec::new());
                            for _ in 0..ROUNDS {
                                let first = rng(&mut seed, 200 * P);
                                if rng(&mut seed, 2) == 0 {
                                    // A few pages, some far apart.
                                    let mut pages: Vec<usize> =
                                        (0..1 + rng(&mut seed, 6)).map(|_| first + rng(&mut seed, 3 * P)).collect();
                                    if rng(&mut seed, 4) == 0 {
                                        pages.push(rng(&mut seed, 200 * P));
                                    }
                                    let mut held = NOTES.hold(shards_of_pages(pages.iter().copied()), true);
                                    let now = NUMBER.fetch_add(1, Relaxed) + 1;
                                    for &p in &pages {
                                        held.note(p, WHOLE, now);
                                        noted.push((p, now));
                                    }
                                } else {
                                    let last = first + 1 + rng(&mut seed, 3 * P);
                                    let held = NOTES.hold(shards_of(first, last), false);
                                    let now = NUMBER.fetch_add(1, Relaxed) + 1;
                                    read.push((first, last, now, held.range(first, last)));
                                }
                            }
                            (noted, read)
                        })
                    })
                    .collect();
                all.into_iter().map(|h| h.join().unwrap()).collect()
            });
            let mut by_page: std::collections::HashMap<usize, Vec<u64>> = Default::default();
            for (noted, _) in &logs {
                for &(p, n) in noted {
                    by_page.entry(p).or_default().push(n);
                }
            }
            by_page.values_mut().for_each(|v| v.sort_unstable());
            let mut checked = 0;
            for (_, read) in &logs {
                for (first, last, now, seen) in read {
                    let seen: std::collections::HashMap<usize, u64> = seen.iter().copied().collect();
                    for (&p, ns) in by_page.iter().filter(|(p, _)| (*first..*last).contains(*p)) {
                        // The highest note below the reader's number.
                        let below = ns.partition_point(|n| n < now);
                        if below > 0 {
                            let wanted = ns[below - 1];
                            let got = seen.get(&p).copied().unwrap_or(0);
                            assert!(got >= wanted, "page {p}: read {got} with number {now}, note {wanted} missed");
                            checked += 1;
                        }
                    }
                }
            }
            assert!(checked > 1000, "only {checked} checks");
            done.send(()).unwrap();
        });
        wait.recv_timeout(std::time::Duration::from_secs(60)).expect("the parts' holders deadlocked (or a check failed)");
    }

    /// The journal's functions themselves, with the switch on in all threads
    /// and in every other one (as in an A/B run): writers and askers of one
    /// region; a submission's one asking standing over another region, its
    /// thread writing there (told with `wrote` or found by its asking), and
    /// other threads asking about that region meanwhile. Whoever wrote a page
    /// before asking is told of that write.
    #[test]
    fn no_write_is_lost_with_port_7() {
        askers_and_a_submission(1);
        askers_and_a_submission(2);
    }

    /// `port`: 1, renderer port #7 on in all threads; 2, in every other.
    fn askers_and_a_submission(port: u8) {
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        const PAGES: usize = 48;
        const HALF: usize = PAGES / 2;
        const THREADS: usize = 6;
        // SAFETY: a reservation of our own, freed at the end.
        let at = unsafe {
            VirtualAlloc(std::ptr::null(), PAGES * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert!(at != 0 && at.is_multiple_of(PAGE));
        let shared_before = PORT7[P7_SHARED_NOTES].load(Relaxed);
        let skipped_before = PORT7[P7_SKIPPED].load(Relaxed);
        std::thread::scope(|s| {
            // Writers and askers of the first half.
            for t in 0..THREADS {
                s.spawn(move || {
                    PORT_JOURNAL_IN_TEST.set(port == 1 || t % 2 == 0);
                    let mut last = [0u64; HALF];
                    let mut seed = t as u64 * 7919 + 1;
                    for _ in 0..2500 {
                        let page = rng(&mut seed, HALF);
                        let from = page - rng(&mut seed, page.min(8) + 1);
                        let to = page + 1 + rng(&mut seed, (HALF - page).min(8));
                        // SAFETY: committed memory of ours.
                        unsafe { ((at + page * PAGE + t * 8) as *mut u64).write_volatile(1) };
                        let (now, written) = writes(at + from * PAGE, at + to * PAGE, false).expect("write-watched");
                        let number = written.iter().find(|w| w.0 == at / PAGE + page).map_or(0, |w| w.1);
                        assert!(number > last[page], "page {page}: {number} is not after {}", last[page]);
                        for l in &mut last[from..to] {
                            *l = now;
                        }
                        // Now and then a no-op of the standing asking's.
                        if rng(&mut seed, 16) == 0 {
                            wrote(at + page * PAGE, 8);
                            ask_ahead_done();
                        }
                    }
                });
            }
            // Askers of the second half that write nothing there: they take
            // the kernel's answers from the submission's thread.
            for t in 0..2 {
                s.spawn(move || {
                    PORT_JOURNAL_IN_TEST.set(port == 1 || t == 0);
                    let mut seed = t as u64 * 31 + 5;
                    for _ in 0..3000 {
                        let page = HALF + rng(&mut seed, HALF);
                        let to = (page + 1 + rng(&mut seed, 4)).min(PAGES);
                        let _ = writes(at + page * PAGE, at + to * PAGE, false);
                    }
                });
            }
            // The submission: writes pages of the second half, asks once over
            // all of it, writes more and tells `wrote`, reads everything from
            // the standing asking, ends it.
            s.spawn(move || {
                let mut last = [0u64; HALF];
                let mut seed = 99;
                for round in 0..400 {
                    PORT_JOURNAL_IN_TEST.set(port == 1 || round % 2 == 0);
                    let before: Vec<usize> = (0..3).map(|_| rng(&mut seed, HALF)).collect();
                    for &p in &before {
                        // SAFETY: committed memory of ours.
                        unsafe { ((at + (HALF + p) * PAGE) as *mut u64).write_volatile(round) };
                    }
                    let ranges: Vec<(usize, usize)> =
                        (0..4).map(|k| (at + (HALF + k * 6) * PAGE, at + (HALF + k * 6 + 6) * PAGE)).collect();
                    let _serial = TEST_ASK_ONCE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
                    ask_once(&ranges);
                    let told = rng(&mut seed, HALF);
                    // SAFETY: committed memory of ours.
                    unsafe { ((at + (HALF + told) * PAGE + 64) as *mut u64).write_volatile(round) };
                    wrote(at + (HALF + told) * PAGE + 64, 8);
                    let mut read: Vec<usize> = before.iter().copied().chain([told]).collect();
                    read.sort_unstable();
                    read.dedup();
                    for p in read {
                        let (now, written) =
                            writes(at + (HALF + p) * PAGE, at + (HALF + p + 1) * PAGE, false).expect("write-watched");
                        let number = written.iter().find(|w| w.0 == at / PAGE + HALF + p).map_or(0, |w| w.1);
                        assert!(number > last[p], "round {round}, page {p}: {number} is not after {}", last[p]);
                        last[p] = now;
                    }
                    ask_ahead_done();
                    ask_once_end();
                }
            });
        });
        assert!(PORT7[P7_SHARED_NOTES].load(Relaxed) > shared_before, "the shared notings ran");
        assert!(PORT7[P7_SKIPPED].load(Relaxed) > skipped_before, "needless takings alone were left out");
        title_memory_freed(at, 0);
        // SAFETY: the reservation made above.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }
}

#[cfg(test)]
mod rearm_tests {
    use super::*;
    use std::sync::atomic::Ordering::Relaxed;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_READWRITE,
        VirtualAlloc, VirtualFree, VirtualQuery,
    };

    /// A committed page is guarded again; one that is not committed any more is
    /// not, and that is counted, as is a fault that gave no address.
    #[test]
    fn a_page_that_cannot_be_guarded_again_is_counted() {
        // SAFETY: a fresh page of our own.
        let page = unsafe { VirtualAlloc(std::ptr::null(), 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(page, 0);
        let before = NOT_REARMED.load(Relaxed);
        assert!(rearm_guard(Some(page)));
        let mut info = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: a valid out pointer of the right size.
        assert_ne!(unsafe { VirtualQuery(page as *const _, &mut info, size_of_val(&info)) }, 0);
        assert_ne!(info.Protect & PAGE_GUARD, 0, "a committed page is guarded again");
        // SAFETY: our page; decommitted, it is reserved and not committed.
        unsafe { VirtualFree(page as *mut _, 4096, MEM_DECOMMIT) };
        assert!(!rearm_guard(Some(page)), "a page that is not committed cannot be guarded");
        assert!(!rearm_guard(None), "a fault that gave no address");
        assert_eq!(NOT_REARMED.load(Relaxed), before + 2);
        // SAFETY: our allocation.
        unsafe { VirtualFree(page as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn spread_each_threshold_and_lockfree_slot_order() {
        assert_eq!(AHEAD_GAP * PAGE, 8 << 20);
        assert_eq!(SPREAD_MIN_PAGES * PAGE, 16 << 20);

        // 默认对齐 `wide_refresh`：`>= 4` 逻辑核默认开启，`VICTORY_ASK_SPREAD=0` 可显式关闭。
        assert!(spread_enabled(None, None, Some(4)));
        assert!(spread_enabled(None, None, Some(12)));
        assert!(!spread_enabled(None, None, Some(2)));
        assert!(!spread_enabled(None, None, None));
        assert!(!spread_enabled(Some("0"), None, Some(12)));
        assert!(!spread_enabled(Some("0"), Some("1"), Some(12)));
        assert!(spread_enabled(Some("1"), Some("0"), Some(1)));
        assert!(!spread_enabled(None, Some("0"), Some(12)));
        assert!(spread_enabled(None, Some("1"), Some(2)));

        assert!(!should_spread(false, 8, SPREAD_MIN_PAGES * 2));
        assert!(!should_spread(true, 0, SPREAD_MIN_PAGES * 2));
        assert!(!should_spread(true, 1, SPREAD_MIN_PAGES * 2));
        assert!(!should_spread(true, 2, SPREAD_MIN_PAGES - 1));
        assert!(!should_spread(true, 3, SPREAD_MIN_PAGES - 1));
        assert!(should_spread(true, 2, SPREAD_MIN_PAGES));
        assert!(should_spread(true, 3, SPREAD_MIN_PAGES + 1));
        assert!(should_spread(true, 4, 4));

        // 串行路径与并行无锁 `SyncSlot` 路径必须按原始下标顺序返回完全一致结果。
        let serial: Vec<(usize, Vec<u64>)> =
            spread_each_with(false, 32, SPREAD_MIN_PAGES * 2, |i| (i, vec![i as u64, (i * i) as u64]));
        let parallel: Vec<(usize, Vec<u64>)> =
            spread_each_with(true, 32, SPREAD_MIN_PAGES * 2, |i| (i, vec![i as u64, (i * i) as u64]));
        assert_eq!(parallel, serial);

        // 2 批大跨度（>= 16 MiB）走并行无锁路径同样保序完整。
        let two_big: Vec<usize> = spread_each_with(true, 2, SPREAD_MIN_PAGES, |i| i * 100 + 7);
        assert_eq!(two_big, vec![7, 107]);
    }

    #[test]
    fn cold_watch_suppresses_empty_watch_alone_wakes_on_real_write_and_respects_ahead_gap() {
        let _serial = TEST_ASK_ONCE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        assert_eq!(AHEAD_GAP * PAGE, 8 << 20, "AHEAD_GAP 必须严格锁定为 8 MiB");

        // 两个独立 `MEM_WRITE_WATCH` 保留区：`r_cold`（256 KiB，静止）与 `r_hot`（128 KiB，每轮写入）。
        // SAFETY: 独立测试分配并在末尾释放。
        let r_cold = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                4 * PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        let r_hot = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                2 * PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert!(r_cold != 0 && r_hot != 0);

        // 先触摸并清空初始脏位。
        // SAFETY: 本测试已提交内存。
        unsafe {
            std::ptr::write_bytes(r_cold as *mut u8, 0x11, 4 * PAGE);
            std::ptr::write_bytes(r_hot as *mut u8, 0x22, 2 * PAGE);
        }
        ask_once(&[(r_cold, r_cold + 4 * PAGE), (r_hot, r_hot + 2 * PAGE)]);
        ask_once_end();

        let cold_first = r_cold / PAGE;
        let cold_last = cold_first + 4;
        let hot_first = r_hot / PAGE;
        let hot_last = hot_first + 2;

        // 连续 `COLD_STREAK_THRESHOLD` 轮：`r_hot` 每轮写入、`r_cold` 静止空问。
        for round in 0..COLD_STREAK_THRESHOLD {
            // SAFETY: 已提交内存。
            unsafe { ((r_hot + 16) as *mut u16).write_volatile(round) };
            ask_once(&[(r_cold, r_cold + 4 * PAGE), (r_hot, r_hot + 2 * PAGE)]);
            ask_once_end();
        }
        assert!(
            COLD_CLEAN.all(cold_first, cold_last),
            "连续空问达阈值的静止 watch_alone 区间应晋升为 COLD_CLEAN"
        );
        assert!(
            !COLD_ARMED.any(hot_first, hot_last),
            "持续写入的热区间不得进入冷护栏"
        );

        // 稳态阶段连续 5 次 `ask_once` 必须全部命中 `COLD_CLEAN` 零系统调用跳过。
        TEST_COLD_HITS.with(|c| c.set(0));
        for _ in 0..5 {
            ask_once(&[(r_cold, r_cold + 4 * PAGE)]);
            assert!(
                COLD_CLEAN.all(cold_first, cold_last),
                "无写入期间冷护栏应持续有效"
            );
            ask_once_end();
        }
        assert_eq!(TEST_COLD_HITS.with(std::cell::Cell::get), 5);

        // 冷->热真实写入（提交进行中竞态 + 单块裂变验证）：
        // 先跑一次混合 `ask_once(&[r_cold, r_hot])` 让 `j.kept == true`；随后在不结束提交（未调 `ask_once_end`）
        // 的状态下直接写入 `r_cold + 2 * PAGE`，仅该单块裂变解封，左右邻块继续保持 `COLD_CLEAN`，
        // 且紧接着调 `writes()` 立即可见脏页（绝不被 `j.ahead` 掩盖）。
        let (before_write, _) = writes(r_cold, r_cold + 4 * PAGE, false).expect("cold range still watched");
        ask_once(&[(r_cold, r_cold + 4 * PAGE), (r_hot, r_hot + 2 * PAGE)]);
        let target_addr = r_cold + 2 * PAGE + 128;
        // SAFETY: 已提交内存；由 `on_write` VEH 透明恢复故障单块为 `PAGE_READWRITE` 后完成写入。
        unsafe { (target_addr as *mut u32).write_volatile(0x55AA_1234) };
        assert_eq!(
            // SAFETY: 同上。
            unsafe { (target_addr as *const u32).read_volatile() },
            0x55AA_1234
        );
        assert!(
            !COLD_CLEAN.any(cold_first + 2, cold_first + 3) && !COLD_ARMED.any(cold_first + 2, cold_first + 3),
            "写故障块必须清除 COLD_CLEAN 与 COLD_ARMED"
        );
        assert!(
            COLD_CLEAN.all(cold_first, cold_first + 2) && COLD_CLEAN.all(cold_first + 3, cold_last),
            "单块裂变不得连坐解封左右邻块"
        );
        let (_after_write, written) = writes(r_cold, r_cold + 4 * PAGE, false).expect("watched after mid-submit wake");
        assert!(
            written.iter().any(|&(p, stamp)| p == cold_first + 2 && stamp > before_write),
            "提交中冷->热写唤醒后绝不得被 j.ahead 掩盖，必须立即捕获脏页"
        );
        ask_once_end();

        // 故障单块唤醒 1 次后按 `8 << 1 = 16` 退避重武装；累计唤醒达 `COLD_MAX_WAKES`（4）次后仅该单块退出冷护栏。
        for wake_round in 1..COLD_MAX_WAKES {
            let need = cold_threshold_for(wake_round);
            for _ in 0..(need - 1) {
                ask_once(&[(r_cold, r_cold + 4 * PAGE)]);
                ask_once_end();
            }
            assert!(
                !COLD_ARMED.any(cold_first + 2, cold_first + 3),
                "第 {wake_round} 次唤醒后未满退避阈值 {need} 不得过早重武装"
            );
            ask_once(&[(r_cold, r_cold + 4 * PAGE)]);
            ask_once_end();
            assert!(
                COLD_CLEAN.all(cold_first + 2, cold_first + 3),
                "满退避阈值 {need} 后故障块允许再次武装"
            );
            // SAFETY: 再次写入同一块以累计 `wakes`。
            unsafe { (target_addr as *mut u32).write_volatile(0x9988_7760 + u32::from(wake_round)) };
            assert!(!COLD_ARMED.any(cold_first + 2, cold_first + 3));
            assert!(
                COLD_CLEAN.all(cold_first, cold_first + 2) && COLD_CLEAN.all(cold_first + 3, cold_last),
                "反复裂变期间无关邻块始终保持 COLD_CLEAN"
            );
            // 清空刚写入产生的内核脏位，使下一轮严格从第 1 次空问开始计数。
            ask_once(&[(r_cold, r_cold + 4 * PAGE)]);
            ask_once_end();
        }
        // 已达 `COLD_MAX_WAKES`（4）次后在静默衰减前不再重武装该故障块。
        for _ in 0..(cold_threshold_for(COLD_MAX_WAKES) * 2) {
            ask_once(&[(r_cold, r_cold + 4 * PAGE)]);
            ask_once_end();
        }
        assert!(
            !COLD_ARMED.any(cold_first + 2, cold_first + 3),
            "达到 COLD_MAX_WAKES 上限后该故障块在静默衰减前不得再武装"
        );
        assert!(COLD_CLEAN.all(cold_first, cold_first + 2) && COLD_CLEAN.all(cold_first + 3, cold_last));

        // `kernel_writing` 生命周期校验：内核写前必须立即恢复 `PAGE_READWRITE`。
        // SAFETY: 独立测试分配并在末尾释放。
        let r_life = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                2 * PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert_ne!(r_life, 0);
        // SAFETY: 已提交内存。
        unsafe { std::ptr::write_bytes(r_life as *mut u8, 0x33, 2 * PAGE) };
        ask_once(&[(r_life, r_life + 2 * PAGE)]);
        ask_once_end();
        for _ in 0..COLD_STREAK_THRESHOLD {
            ask_once(&[(r_life, r_life + 2 * PAGE)]);
            ask_once_end();
        }
        assert!(COLD_CLEAN.all(r_life / PAGE, r_life / PAGE + 2));
        {
            let _kw = kernel_writing(r_life, 2 * PAGE);
            assert!(!COLD_ARMED.any(r_life / PAGE, r_life / PAGE + 2));
            let mut info = MEMORY_BASIC_INFORMATION::default();
            // SAFETY: 有效输出结构体指针。
            assert_ne!(unsafe { VirtualQuery(r_life as *const _, &mut info, size_of_val(&info)) }, 0);
            assert_eq!(info.Protect, PAGE_READWRITE, "kernel_writing 必须先恢复 PAGE_READWRITE");
        }

        // 清理全部测试分配与冷追踪状态。
        title_memory_freed(r_cold, 0);
        title_memory_freed(r_hot, 0);
        title_memory_freed(r_life, 0);
        // SAFETY: 释放测试分配。
        unsafe {
            VirtualFree(r_cold as *mut _, 0, MEM_RELEASE);
            VirtualFree(r_hot as *mut _, 0, MEM_RELEASE);
            VirtualFree(r_life as *mut _, 0, MEM_RELEASE);
        }
    }

    #[test]
    fn cold_watch_sparse_reservation_promotes_committed_subruns_and_trims_clean_ends() {
        let _serial = TEST_ASK_ONCE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        assert_eq!(AHEAD_GAP * PAGE, 8 << 20, "AHEAD_GAP 必须严格锁定为 8 MiB");

        // 预留 14 * PAGE（896 KiB）稀疏 `MEM_WRITE_WATCH` 保留区：
        // - [0..4)  (256 KiB) 已提交纯 RW（应晋升）
        // - [4..6)  (128 KiB) 未提交 `MEM_RESERVE` 空洞（不得触碰/武装）
        // - [6..8)  (128 KiB) 已提交纯 RW（< 256 KiB，解除阈值封锁后同样应晋升）
        // - [8..10) (128 KiB) 未提交 `MEM_RESERVE` 空洞
        // - [10..14)(256 KiB) 已提交纯 RW（应晋升）
        // SAFETY: 独立测试分配并在末尾释放。
        let base = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                14 * PAGE,
                MEM_RESERVE | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert!(base != 0 && base.is_multiple_of(PAGE));

        let commit = |page_off: usize, pages: usize| {
            // SAFETY: 在本测试稀疏保留区内提交指定子段。
            let p = unsafe {
                VirtualAlloc(
                    (base + page_off * PAGE) as *const _,
                    pages * PAGE,
                    MEM_COMMIT,
                    PAGE_READWRITE,
                )
            };
            assert!(!p.is_null());
            // SAFETY: 刚提交的可读写测试内存。
            unsafe { std::ptr::write_bytes((base + page_off * PAGE) as *mut u8, 0x2A, pages * PAGE) };
        };
        commit(0, 4);
        commit(6, 2);
        commit(10, 4);

        let b0 = base / PAGE;
        // 清空初始写脏位。
        ask_once(&[(base, base + 14 * PAGE)]);
        ask_once_end();

        // 连续 `COLD_STREAK_THRESHOLD` 轮静止空问整段稀疏保留区。
        for _ in 0..COLD_STREAK_THRESHOLD {
            ask_once(&[(base, base + 14 * PAGE)]);
            ask_once_end();
        }

        // 全部已提交纯私有 RW 子段（含 `< 256 KiB` 的 `[6..8)`）均应晋升为 `COLD_CLEAN`，未提交空洞绝不武装。
        assert!(COLD_CLEAN.all(b0, b0 + 4), "稀疏首段 256 KiB 已提交子段应晋升为 COLD_CLEAN");
        assert!(COLD_CLEAN.all(b0 + 6, b0 + 8), "稀疏中段 <256 KiB 已提交子段 [6..8) 应晋升为 COLD_CLEAN");
        assert!(COLD_CLEAN.all(b0 + 10, b0 + 14), "稀疏尾段 256 KiB 已提交子段应晋升为 COLD_CLEAN");
        assert!(!COLD_ARMED.any(b0 + 4, b0 + 6), "未提交空洞 [4..6) 不得被武装");
        assert!(!COLD_ARMED.any(b0 + 8, b0 + 10), "未提交空洞 [8..10) 不得被武装");

        // 核验空洞仍保持 `MEM_RESERVE` 未被破坏。
        let mut hole_info = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: 有效输出结构体指针。
        assert_ne!(
            unsafe { VirtualQuery((base + 4 * PAGE) as *const _, &mut hole_info, size_of_val(&hole_info)) },
            0
        );
        assert_eq!(hole_info.State, MEM_RESERVE);

        // 1. 整段查询应裁去前后共 8 页 `COLD_CLEAN`（中间 `[6..8)` 仅 2 页 `< COLD_SPLIT_MIN_GAP` 不切开），且 `asked`/`writes` 无缝覆盖整段。
        TEST_COLD_TRIMMED_PAGES.with(|c| c.set(0));
        TEST_COLD_HITS.with(|c| c.set(0));
        ask_once(&[(base, base + 14 * PAGE)]);
        assert_eq!(TEST_COLD_TRIMMED_PAGES.with(std::cell::Cell::get), 8);
        assert!(asked(base, base + 14 * PAGE).is_some());
        let (before_write, _) = writes(base, base + 14 * PAGE, false).expect("mixed ahead+cold range watched");

        // 2. 提交进行中（`j.kept == true`）直接写入首段 `b0 + 1`：单块裂变仅解封 `b0 + 1`，邻块与尾段继续保持 `COLD_CLEAN`。
        let addr_head = base + PAGE + 64;
        // SAFETY: 已提交内存；VEH 透明恢复单块 `PAGE_READWRITE`。
        unsafe { (addr_head as *mut u32).write_volatile(0x1357_2468) };
        assert_eq!(unsafe { (addr_head as *const u32).read_volatile() }, 0x1357_2468);
        assert!(!COLD_ARMED.any(b0 + 1, b0 + 2), "故障单块应解除冷护栏");
        assert!(
            COLD_CLEAN.all(b0, b0 + 1) && COLD_CLEAN.all(b0 + 2, b0 + 4),
            "同段内非故障邻块应继续保持 COLD_CLEAN"
        );
        assert!(COLD_CLEAN.all(b0 + 10, b0 + 14), "无关尾段冷子段应保持 COLD_CLEAN");
        let (_, written_head) = writes(base, base + 14 * PAGE, false).expect("watched after head wake");
        assert!(
            written_head.iter().any(|&(p, stamp)| p == b0 + 1 && stamp > before_write),
            "稀疏首段提交中写唤醒绝不得漏报"
        );
        ask_once_end();

        // 3. 单独查询尾段 [10..14) 应 100% 零系统调用命中 `COLD_CLEAN`，随后写入 `b0 + 12` 仅单块瞬醒且零漏写。
        TEST_COLD_HITS.with(|c| c.set(0));
        ask_once(&[(base + 10 * PAGE, base + 14 * PAGE)]);
        assert_eq!(TEST_COLD_HITS.with(std::cell::Cell::get), 1);
        let (before_tail, _) = writes(base + 10 * PAGE, base + 14 * PAGE, false).expect("tail cold watched");
        let addr_tail = base + 12 * PAGE + 96;
        // SAFETY: 已提交内存。
        unsafe { (addr_tail as *mut u32).write_volatile(0xCAFE_0123) };
        assert!(!COLD_ARMED.any(b0 + 12, b0 + 13));
        assert!(COLD_CLEAN.all(b0 + 10, b0 + 12) && COLD_CLEAN.all(b0 + 13, b0 + 14));
        let (_, written_tail) = writes(base + 10 * PAGE, base + 14 * PAGE, false).expect("tail watched after wake");
        assert!(written_tail.iter().any(|&(p, stamp)| p == b0 + 12 && stamp > before_tail));
        ask_once_end();

        title_memory_freed(base, 0);
        // SAFETY: 释放测试分配。
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn cold_watch_endpoint_jitter_accumulates_streak_and_wakes_cleanly() {
        let _serial = TEST_ASK_ONCE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        assert_eq!(AHEAD_GAP * PAGE, 8 << 20, "AHEAD_GAP 必须严格锁定为 8 MiB");

        // SAFETY: 独立测试分配并在末尾释放。
        let r = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                6 * PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert!(r != 0 && r.is_multiple_of(PAGE));
        // SAFETY: 已提交内存。
        unsafe { std::ptr::write_bytes(r as *mut u8, 0x41, 6 * PAGE) };
        ask_once(&[(r, r + 6 * PAGE)]);
        ask_once_end();

        let f0 = r / PAGE;
        // 交替使用 4 种抖动端点切片，任意单一精确 `(first, last)` 仅出现 `COLD_STREAK_THRESHOLD / 4` 次，
        // 但共享核心 `[f0 + 1, f0 + 3)` 每轮均被覆盖，须不归零并按期晋升。
        let patterns = [
            (r, r + 3 * PAGE),
            (r + PAGE, r + 4 * PAGE),
            (r, r + 5 * PAGE),
            (r + PAGE, r + 6 * PAGE),
        ];
        for round in 0..COLD_STREAK_THRESHOLD {
            let (s, e) = patterns[round as usize % patterns.len()];
            ask_once(&[(s, e)]);
            ask_once_end();
        }
        assert!(
            COLD_CLEAN.all(f0 + 1, f0 + 3),
            "端点抖动下持续空问的共享核心页段应如期晋升为 COLD_CLEAN"
        );

        // 继续若干轮抖动后，前后边缘页段各自累积满阈值并晋升，整段 `[f0, f0 + 6)` 全部覆盖。
        for round in 0..(COLD_STREAK_THRESHOLD * 4) {
            let (s, e) = patterns[round as usize % patterns.len()];
            ask_once(&[(s, e)]);
            ask_once_end();
        }
        assert!(COLD_CLEAN.all(f0, f0 + 6), "持续空问后抖动缓冲全段均应进入 COLD_CLEAN");

        // 稳态下以全新任意子端点查询均 100% 命中 `COLD_CLEAN`（零内核调用）。
        TEST_COLD_HITS.with(|c| c.set(0));
        ask_once(&[(r, r + 6 * PAGE)]);
        ask_once_end();
        ask_once(&[(r + PAGE, r + 5 * PAGE)]);
        ask_once_end();
        assert_eq!(TEST_COLD_HITS.with(std::cell::Cell::get), 2);

        // 验证第 1 次真实写入立即单块唤醒且零漏写。
        let (before_w, _) = writes(r, r + 6 * PAGE, false).expect("cold jitter range watched");
        ask_once(&[(r + PAGE, r + 5 * PAGE)]);
        let w_addr = r + 2 * PAGE + 256;
        // SAFETY: 已提交内存。
        unsafe { (w_addr as *mut u32).write_volatile(0xABCD_EF01) };
        assert!(!COLD_ARMED.any(f0 + 2, f0 + 3));
        assert!(COLD_CLEAN.all(f0, f0 + 2) && COLD_CLEAN.all(f0 + 3, f0 + 6));
        let (_, written) = writes(r, r + 6 * PAGE, false).expect("jitter range watched after wake");
        assert!(written.iter().any(|&(p, stamp)| p == f0 + 2 && stamp > before_w));
        ask_once_end();

        // 同一块累计唤醒达 `COLD_MAX_WAKES`（4）次后：
        // 即使后续继续变化查询端点，块级 `wakes` 仍阻止该块再次武装（防端点抖动绕过上限），且邻块不受影响。
        for wake_round in 1..COLD_MAX_WAKES {
            let need = cold_threshold_for(wake_round);
            for _ in 0..need {
                ask_once(&[(r + PAGE, r + 3 * PAGE)]);
                ask_once_end();
            }
            assert!(
                COLD_CLEAN.all(f0 + 2, f0 + 3),
                "第 {wake_round} 次唤醒满退避 {need} 后核心块允许再武装"
            );
            // SAFETY: 已提交内存。
            unsafe { (w_addr as *mut u32).write_volatile(0x7654_3210 + u32::from(wake_round)) };
            assert!(!COLD_ARMED.any(f0 + 2, f0 + 3));
            // 清空刚写入产生的内核脏位，使下一轮严格从第 1 次空问开始计数。
            ask_once(&[(r + PAGE, r + 3 * PAGE)]);
            ask_once_end();
        }
        for round in 0..(cold_threshold_for(COLD_MAX_WAKES) * 2) {
            let (s, e) = patterns[round as usize % patterns.len()];
            ask_once(&[(s, e)]);
            ask_once_end();
        }
        assert!(
            !COLD_ARMED.any(f0 + 2, f0 + 3),
            "达到 COLD_MAX_WAKES 后即使查询端点抖动也不得绕过退出上限"
        );
        assert!(
            COLD_CLEAN.all(f0, f0 + 2) && COLD_CLEAN.all(f0 + 3, f0 + 6),
            "未写邻块必须持续保留 COLD_CLEAN"
        );

        title_memory_freed(r, 0);
        // SAFETY: 释放测试分配。
        unsafe { VirtualFree(r as *mut _, 0, MEM_RELEASE) };
    }
}

#[cfg(test)]
mod wave7_tests {
    use super::*;
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, FILE_MAP_WRITE, MEM_COMMIT, MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE, MEM_RESERVE,
        MEM_RESERVE_PLACEHOLDER, MapViewOfFile, PAGE_NOACCESS, PAGE_READWRITE, UnmapViewOfFile, VirtualAlloc,
        VirtualAlloc2, VirtualFree,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    fn split_placeholders(blocks: usize) -> usize {
        // SAFETY: 独立预留并拆分为单块占位符，测试结束前逐块释放。
        unsafe {
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                blocks * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            for block in 0..blocks - 1 {
                assert_ne!(
                    VirtualFree((p + block * BLOCK) as *mut _, BLOCK, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER),
                    0
                );
            }
            p
        }
    }

    #[test]
    fn notes_shard_pruned_floor_and_forget_preserve_zero_missed_writes() {
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        assert_eq!(AHEAD_GAP * PAGE, 8 << 20, "AHEAD_GAP 必须严格锁定为 8 MiB");

        // 1. 单分片水位线老化裁剪 + 零漏写数学不变量验证（全部页均落入 shard 0）。
        let mut shard = Shard::new();
        let stripe_b = SHARDS << SHARD_SHIFT; // 64 * 1024，同属 shard 0
        for i in 0..1024usize {
            assert_eq!(shard_of(i), 0);
            shard.note(i, if i.is_multiple_of(4) { 0b0101 } else { WHOLE }, (i + 1) as u64);
        }
        for i in 0..200usize {
            let p = stripe_b + i;
            assert_eq!(shard_of(p), 0);
            shard.note(p, WHOLE, (1025 + i) as u64);
        }
        assert_eq!(shard.written.len(), 1224);
        assert_eq!(shard.pruned_floor, 0);

        // 在远超 `SHARD_PRUNE_AGE` 的新询问序号下触发冷却到期后的惰性裁剪。
        let mut latest_hot = 0u64;
        for step in 0..SHARD_PRUNE_COOLDOWN {
            let now = 30_000 + u64::from(step);
            shard.note(5, WHOLE, now);
            latest_hot = now;
        }
        assert!(shard.pruned_floor >= 13_600, "超阈冷页应自动老化并抬高 pruned_floor");
        assert!(
            shard.written.len() <= 4,
            "老化裁剪后 written 仅应保留活跃热页，实际={}",
            shard.written.len()
        );
        assert!(shard.parts.is_empty(), "古早冷页的 4 KiB parts 记录应同步回收");

        // 1a. `extend_range` 合并输出严格升序、无重复且热点页保持最新序号。
        let mut out = Vec::new();
        shard.extend_range(0, 16, &mut out);
        assert_eq!(out.len(), 16);
        for (idx, &(p, stamp)) in out.iter().enumerate() {
            assert_eq!(p, idx);
            if idx == 5 {
                assert_eq!(stamp, latest_hot);
            } else {
                assert_eq!(stamp, shard.pruned_floor);
            }
        }

        // 1b. 陈旧副本（`taken < pruned_floor`）必被判脏，活跃副本（`taken >= pruned_floor`）直通精准判定。
        let stale_taken = [500u64; 16];
        assert!(
            shard.any_pruned_stale(0, 16, 0, &stale_taken, 0),
            "since < pruned_floor 必须保守返回脏（零漏写）"
        );
        let fresh_taken = [shard.pruned_floor; 16];
        assert!(
            !shard.any_pruned_stale(0, 16, 0, &fresh_taken, 0),
            "since >= pruned_floor 应快速跳过 pruned_runs"
        );
        assert!(
            !shard.any_pruned_stale(0, 16, 0, &stale_taken, shard.pruned_floor),
            "ranged >= pruned_floor 应 O(1) 跳过 pruned_runs"
        );

        // 1c. 对已老化页执行部分 4 KiB 写入时，`before` 继承 `pruned_floor`（非 0），确保陈旧副本仍得 `WHOLE`。
        let prev = shard.note(10, 0b0010, 40_000);
        assert_eq!(prev, shard.pruned_floor);
        assert_eq!(shard.parts_since(10, 500), WHOLE);
        assert_eq!(shard.parts_since(10, shard.pruned_floor), 0b0010);
        assert_eq!(shard.parts_since(10, 40_000), 0);

        // 1d. `forget_range` 精确挖去 `[10, 20)` 中 `<= 35_000` 的历史与老化记录，同时保留更新写入（`40_000`）。
        shard.forget_range(10, 20, 35_000);
        let mut after_forget = Vec::new();
        shard.extend_range(8, 22, &mut after_forget);
        let pages_left: Vec<usize> = after_forget.iter().map(|&(p, _)| p).collect();
        assert_eq!(pages_left, vec![8, 9, 10, 20, 21]);
        assert_eq!(after_forget.iter().find(|&&(p, _)| p == 10).map(|&(_, w)| w), Some(40_000));

        // 2. 端到端：`title_memory_freed` 清理全局写日志；`title_memory_unmapping_batch` 清理后重映射零漏写。
        // SAFETY: 独立测试分配并在末尾释放。
        let priv_p = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                4 * PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert!(priv_p != 0 && priv_p.is_multiple_of(PAGE));
        // SAFETY: 本测试已提交内存。
        unsafe { ((priv_p + PAGE + 16) as *mut u32).write_volatile(0x1122_3344) };
        let (_, w_before) = writes(priv_p, priv_p + 4 * PAGE, false).expect("write-watched");
        assert!(w_before.iter().any(|&(p, _)| p == priv_p / PAGE + 1));
        title_memory_freed(priv_p, 0);
        {
            let j = journal();
            let remaining = j.notes.range(priv_p / PAGE, priv_p / PAGE + 4);
            assert!(remaining.is_empty(), "title_memory_freed 应精准清理该区间历史写日志");
        }
        // SAFETY: 释放测试分配。
        unsafe { VirtualFree(priv_p as *mut _, 0, MEM_RELEASE) };

        // SAFETY: 独立文件映射视图用于验证解映射清理后重读仍判脏（零漏写）。
        let (section, view_addr) = unsafe {
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let view = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * BLOCK);
            assert!(!view.Value.is_null());
            (section, view)
        };
        let v = view_addr.Value as usize;
        let (t1, _) = writes(v, v + 2 * BLOCK, true).expect("view guarded");
        assert!(published(v, v + 2 * BLOCK));
        title_memory_unmapping_batch(&[(v, 2 * BLOCK)]);
        assert!(!published(v, v + 2 * BLOCK));
        {
            let j = journal();
            assert!(
                j.notes.range(v / PAGE, v / PAGE + 2).is_empty(),
                "title_memory_unmapping_batch 应清理旧视图写日志"
            );
        }
        // 紧接着刷新必须仍捕获新页（绝不因清理旧日志而漏报重映射内容）。
        let copied = [t1, t1];
        assert!(
            !nothing_new(v, v + 2 * BLOCK, v / PAGE, &copied, 0),
            "解映射后 nothing_new 必须返回 false"
        );
        let (t2, w_after) = writes(v, v + 2 * BLOCK, true).expect("view re-guarded");
        assert!(t2 > t1);
        assert!(w_after.iter().any(|&(p, stamp)| p == v / PAGE && stamp > t1));
        assert!(w_after.iter().any(|&(p, stamp)| p == v / PAGE + 1 && stamp > t1));
        title_memory_unmapping_batch(&[(v, 2 * BLOCK)]);
        // SAFETY: 释放测试视图与节句柄。
        unsafe {
            UnmapViewOfFile(view_addr);
            CloseHandle(section);
        }
    }

    #[test]
    fn title_memory_freed_skips_guards_write_lock_on_private_memory_and_cleans_bounded() {
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        assert_eq!(AHEAD_GAP * PAGE, 8 << 20);

        // 1. 普通私有写监视内存无 `GUARDS` 状态：`title_memory_freed(p, 0)` 与定长释放均须 0 次进入 `GUARDS.write()`。
        // SAFETY: 独立测试分配并在末尾释放。
        let priv_buf = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                4 * BLOCK,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert!(priv_buf != 0 && priv_buf.is_multiple_of(BLOCK));
        TEST_FREED_GUARDS_WRITES.with(|c| c.set(0));
        title_memory_freed(priv_buf, 2 * BLOCK);
        title_memory_freed(priv_buf, 0);
        assert_eq!(
            TEST_FREED_GUARDS_WRITES.with(std::cell::Cell::get),
            0,
            "无受影响块的私有内存释放不得获取 GUARDS.write()"
        );
        // SAFETY: 释放测试分配。
        unsafe { VirtualFree(priv_buf as *mut _, 0, MEM_RELEASE) };

        // 2. 3 块拆分占位符命中 `absent`/`held`/`PUBLISHED` 时：仅对目标块升级一次写锁并有界清理，绝不误伤邻块。
        let ph = split_placeholders(3);
        let b0 = ph / BLOCK;
        assert!(guard(ph, ph + 3 * BLOCK).is_some());
        {
            let g = guards_shared();
            assert!(g.absent.contains(b0) && g.absent.contains(b0 + 1) && g.absent.contains(b0 + 2));
            if known_holes() {
                assert!(g.held.contains(b0) && g.held.contains(b0 + 1) && g.held.contains(b0 + 2));
            }
        }
        TEST_FREED_GUARDS_WRITES.with(|c| c.set(0));
        title_memory_freed(ph + BLOCK, 0);
        assert_eq!(TEST_FREED_GUARDS_WRITES.with(std::cell::Cell::get), 1);
        {
            let g = guards_shared();
            assert!(g.absent.contains(b0));
            assert!(!g.absent.contains(b0 + 1) && !g.held.contains(b0 + 1));
            assert!(!PUBLISHED.any(b0 + 1, b0 + 2));
            assert!(g.absent.contains(b0 + 2));
        }
        // 再次释放已清干净的中间块必须走快径跳过 `GUARDS.write()`。
        title_memory_freed(ph + BLOCK, 0);
        assert_eq!(
            TEST_FREED_GUARDS_WRITES.with(std::cell::Cell::get),
            1,
            "已清理块的重复 title_memory_freed 应零写锁快径返回"
        );
        // 极端越界参数不得溢出或 panic。
        title_memory_freed(usize::MAX - 16, usize::MAX);

        title_memory_freed(ph, 0);
        title_memory_freed(ph + 2 * BLOCK, 0);
        // SAFETY: 逐块释放拆分占位符。
        unsafe {
            for block in 0..3 {
                VirtualFree((ph + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
        }
    }

    #[test]
    fn held_count_and_look_at_holes_respect_query_cap_and_full_coverage() {
        assert_eq!(AHEAD_GAP * PAGE, 8 << 20);

        // 1. `CountedBlocks` 原子计数与有界扫描精确性验证。
        let cb = CountedBlocks::new();
        assert_eq!(cb.len(), 0);
        assert!(!cb.any(0, 1024));
        for b in (10..60).chain(100_000..100_050) {
            assert!(cb.insert(b));
        }
        assert_eq!(cb.len(), 100);
        assert!(!cb.insert(10));
        assert_eq!(cb.len(), 100);
        assert!(cb.any(55, 65));
        assert!(!cb.any(60, 100_000));
        assert!(!cb.any(100_050, 200_000));
        let tail: Vec<usize> = cb.range(50..).collect();
        assert_eq!(tail.len(), 60);
        assert_eq!(tail.first(), Some(&50));
        assert_eq!(tail.last(), Some(&100_049));
        for b in (10..60).chain(100_000..100_050) {
            assert!(cb.remove(b));
        }
        assert!(!cb.remove(10));
        assert_eq!(cb.len(), 0);
        assert!(cb.range(0..).next().is_none());

        // 2. `scan_holes_step` 单帧 `VirtualQuery` 上限（<= 16）与跨帧零跳漏全覆盖验证。
        // 40 个互不相邻的 1 块空洞（间距 2 块，强制每次只能覆盖 1 块），其中偶数位已被悄悄填充。
        let all_blocks: Vec<usize> = (0..40).map(|i| 1000 + i * 2).collect();
        let mut cursor = 0usize;
        let mut visited_filled = Vec::new();
        let mut passes = 0usize;
        let mut total_queries = 0usize;
        loop {
            let start_idx = all_blocks.partition_point(|&b| b < cursor);
            let slice = &all_blocks[start_idx..];
            let (filled, next_from, queries) = scan_holes_step(slice, true, 16, |block| {
                let idx = (block - 1000) / 2;
                if idx.is_multiple_of(2) { block } else { block + 1 }
            });
            assert!(queries <= 16, "单趟查询次数不得超过上限 16，实际={queries}");
            total_queries += queries;
            visited_filled.extend(filled);
            passes += 1;
            cursor = next_from;
            if cursor == 0 {
                break;
            }
            assert!(passes < 10, "多趟续扫必须有限步回绕");
        }
        assert_eq!(passes, 3, "40 块互异区按上限 16 应分 16+16+8 三趟完成");
        assert_eq!(total_queries, 40, "每块恰好查询 1 次，零跳漏、零重查");
        let expected_filled: Vec<usize> = (0..40usize).filter(|i| i.is_multiple_of(2)).map(|i| 1000 + i * 2).collect();
        assert_eq!(visited_filled, expected_filled);

        // 3. 端到端真实 `look_at_holes()` 调用：单帧查询数严格 `<= 16` 且全局 `held.len()` 随释放同步归还。
        let ph = split_placeholders(2);
        assert!(guard(ph, ph + 2 * BLOCK).is_some());
        TEST_LOOK_AT_HOLES_QUERIES.with(|c| c.set(0));
        look_at_holes();
        assert!(
            TEST_LOOK_AT_HOLES_QUERIES.with(std::cell::Cell::get) <= 16,
            "look_at_holes 单帧 VirtualQuery 必须受 <= 16 限额保护"
        );
        title_memory_freed(ph, 0);
        title_memory_freed(ph + BLOCK, 0);
        {
            let g = guards_shared();
            assert!(!g.held.contains(ph / BLOCK) && !g.held.contains(ph / BLOCK + 1));
        }
        // SAFETY: 释放拆分占位符。
        unsafe {
            VirtualFree(ph as *mut _, 0, MEM_RELEASE);
            VirtualFree((ph + BLOCK) as *mut _, 0, MEM_RELEASE);
        }
    }

    #[test]
    fn cold_watch_tombstone_aging_wake_decay_and_mapped_view_zero_lock() {
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        assert_eq!(AHEAD_GAP * PAGE, 8 << 20, "AHEAD_GAP 必须严格锁定为 8 MiB");

        // 1. 表满墓碑 LRU 淘汰（含 `COLD_ARMED` 保护）与 `wakes` 静默衰减验证（使用独立高位合成页段，零并行干扰）。
        let synth_base = 0x6_4000_0000usize / PAGE;
        let mut cw = ColdWatch::new();
        for i in 0..COLD_TRACK_MAX {
            let tick = (i + 1) as u64;
            cw.tick = tick;
            let p = synth_base + i * 2;
            cw.update_range(p, p + 1, true, |e, lw| {
                if i.is_multiple_of(2) {
                    e.wakes = COLD_MAX_WAKES;
                    *lw = tick;
                } else {
                    e.ineligible = true;
                }
            });
        }
        assert_eq!(cw.entries.len(), COLD_TRACK_MAX);
        assert!(COLD_TRACKED.any(synth_base, synth_base + 1));
        assert!(cw.ensure_capacity(), "满表墓碑须通过 LRU 第二阶段释放容量");
        assert_eq!(cw.entries.len(), COLD_EVICT_TARGET);
        assert!(
            !cw.entries.contains_key(&synth_base) && !COLD_TRACKED.any(synth_base, synth_base + 1),
            "最老墓碑须被淘汰并清除 COLD_TRACKED 位"
        );
        let newest_p = synth_base + (COLD_TRACK_MAX - 1) * 2;
        assert!(
            cw.entries.contains_key(&newest_p) && COLD_TRACKED.any(newest_p, newest_p + 1),
            "较新条目须保留"
        );

        // 验证处于 `COLD_ARMED` 的最老条目绝不会被 LRU 误驱逐。
        let armed_p = *cw.entries.keys().next().expect("remaining entries");
        COLD_ARMED.set(armed_p);
        let fill_start = synth_base + COLD_TRACK_MAX * 2;
        let to_fill = COLD_TRACK_MAX - cw.entries.len();
        for i in 0..to_fill {
            cw.tick += 1;
            let p = fill_start + i * 2;
            cw.update_range(p, p + 1, true, |e, _| e.ineligible = true);
        }
        assert_eq!(cw.entries.len(), COLD_TRACK_MAX);
        assert!(cw.ensure_capacity());
        assert!(cw.entries.contains_key(&armed_p), "已武装冷区间不得被 LRU 淘汰");
        COLD_ARMED.clear(armed_p);

        // 验证 `wakes` 静默衰减：短窗口内不衰减；持续写入刷新 `last_wake` 不衰减；静默满 `COLD_WAKE_DECAY_TICKS` 后衰减并重新累积。
        // 选取严格位于已填充合成区之后的干净页段，绝不与上面 `ineligible` 条目重叠。
        let decay_p = fill_start + (to_fill + 16) * 2;
        cw.tick = 100;
        cw.update_range(decay_p, decay_p + 2, true, |e, lw| {
            e.wakes = COLD_MAX_WAKES;
            *lw = 100;
        });
        // 短窗口（128 轮 < COLD_WAKE_DECAY_TICKS）绝不衰减。
        cw.tick = 100 + u64::from(COLD_STREAK_THRESHOLD * 4);
        let _ = cw.record_outcomes(&[ColdOutcome {
            first: decay_p,
            last: decay_p + 2,
            empty: true,
            allow_small: true,
        }]);
        assert_eq!(cw.entries.get(&decay_p).map(|s| s.entry.wakes), Some(COLD_MAX_WAKES));
        // 若期间发生真实写入（`empty: false`），刷新 `last_wake`，再过短时间不会误衰减。
        cw.tick = 100 + COLD_WAKE_DECAY_TICKS + 10;
        let _ = cw.record_outcomes(&[ColdOutcome {
            first: decay_p,
            last: decay_p + 2,
            empty: false,
            allow_small: true,
        }]);
        assert_eq!(cw.entries.get(&decay_p).map(|s| s.entry.wakes), Some(COLD_MAX_WAKES));
        let _ = cw.record_outcomes(&[ColdOutcome {
            first: decay_p,
            last: decay_p + 2,
            empty: true,
            allow_small: true,
        }]);
        assert_eq!(
            cw.entries.get(&decay_p).map(|s| s.entry.wakes),
            Some(COLD_MAX_WAKES),
            "刚写脏的热缓冲不得立刻衰减 wakes"
        );
        // 真正连续静默满 `COLD_WAKE_DECAY_TICKS` 后，下一次空问将 `wakes` 从 2 衰减为 1 并开始累积 `empty_streak`。
        cw.tick += COLD_WAKE_DECAY_TICKS;
        let _ = cw.record_outcomes(&[ColdOutcome {
            first: decay_p,
            last: decay_p + 2,
            empty: true,
            allow_small: true,
        }]);
        let decayed = cw.entries.get(&decay_p).expect("decayed span");
        assert_eq!(decayed.entry.wakes, COLD_MAX_WAKES - 1);
        assert_eq!(decayed.entry.empty_streak, 1);

        // 清理全部合成页段的 `COLD_TRACKED` 位。
        let synth_clear_end = decay_p + 16;
        cw.remove_range(synth_base, synth_clear_end);
        assert!(!COLD_TRACKED.any(synth_base, synth_clear_end));

        // 2. 端到端：`COLD_TRACK_COUNT > 0` 时对 `MEM_MAPPED` 视图反复重映射/解映射必须 0 次争抢 `COLD_WATCH.lock()`。
        // SAFETY: 独立测试分配并在末尾释放。
        let priv_p = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                2 * PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert!(priv_p != 0 && priv_p.is_multiple_of(PAGE));
        let _ = record_cold_outcomes(&[ColdOutcome {
            first: priv_p / PAGE,
            last: priv_p / PAGE + 2,
            empty: true,
            allow_small: true,
        }]);
        assert!(COLD_TRACK_COUNT.load(std::sync::atomic::Ordering::Acquire) > 0);
        assert!(COLD_TRACKED.any(priv_p / PAGE, priv_p / PAGE + 2));

        // SAFETY: 独立 `MEM_MAPPED` 视图。
        let (section, view) = unsafe {
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let view = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * BLOCK);
            assert!(!view.Value.is_null());
            (section, view)
        };
        let v = view.Value as usize;
        TEST_COLD_DISARM_LOCKS.with(|c| c.set(0));
        for _ in 0..8 {
            title_memory_remapped_batch(&[(v, 2 * BLOCK)]);
            title_memory_unmapping_batch(&[(v, 2 * BLOCK)]);
        }
        assert_eq!(
            TEST_COLD_DISARM_LOCKS.with(std::cell::Cell::get),
            0,
            "MEM_MAPPED 视图批量重映射/解映射不得争抢 COLD_WATCH 锁"
        );
        // 命中已追踪私有页段时必须正常加锁并清除 `COLD_TRACKED`。
        title_memory_unmapping_batch(&[(priv_p, 2 * PAGE)]);
        assert_eq!(TEST_COLD_DISARM_LOCKS.with(std::cell::Cell::get), 1);
        assert!(!COLD_TRACKED.any(priv_p / PAGE, priv_p / PAGE + 2));

        title_memory_freed(priv_p, 0);
        // SAFETY: 释放测试分配与文件映射。
        unsafe {
            UnmapViewOfFile(view);
            CloseHandle(section);
            VirtualFree(priv_p as *mut _, 0, MEM_RELEASE);
        }
    }
}

#[cfg(test)]
mod wave9_tests {
    use super::*;
    use std::io::{Read, Seek, Write};
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, FILE_MAP_WRITE, MEM_COMMIT, MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE,
        MEM_REPLACE_PLACEHOLDER, MEM_RESERVE, MEM_RESERVE_PLACEHOLDER, MEMORY_BASIC_INFORMATION,
        MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile, MapViewOfFile3, PAGE_EXECUTE_READ,
        PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE, UnmapViewOfFile, UnmapViewOfFile2,
        VirtualAlloc, VirtualAlloc2, VirtualFree, VirtualProtect, VirtualQuery,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    struct PortGuardScope(bool);

    impl PortGuardScope {
        fn set(on: bool) -> Self {
            let prev = PORT_GUARD_IN_TEST.replace(on);
            Self(prev)
        }
    }

    impl Drop for PortGuardScope {
        fn drop(&mut self) {
            PORT_GUARD_IN_TEST.set(self.0);
        }
    }

    fn query_protect(at: usize) -> u32 {
        // SAFETY: 纯只读查询虚拟内存页属性。
        unsafe {
            let mut info: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
            let n = VirtualQuery(at as *const _, &mut info, size_of_val(&info));
            assert_ne!(n, 0);
            info.Protect
        }
    }

    #[test]
    fn guard_shards_anti_alias_and_range_mask() {
        assert_eq!(GUARD_SHARD_SHIFT, 8);
        assert_eq!(GUARD_SHARDS, 64);
        assert_eq!(1usize << GUARD_SHARD_SHIFT, (16 << 20) / BLOCK);

        // 空区间、单块、跨 16 MiB 条带边界与全覆盖上限校验。
        assert_eq!(guard_shards_of(0, 0), 0);
        assert_eq!(guard_shards_of(5, 5), 0);
        assert_eq!(guard_shards_of(0, 1), 1u64 << guard_shard_of(0));
        let cross = guard_shards_of(255, 257);
        assert_eq!(cross.count_ones(), 2);
        assert_eq!(cross, (1u64 << guard_shard_of(255)) | (1u64 << guard_shard_of(256)));
        assert_eq!(guard_shards_of(0, 128 << GUARD_SHARD_SHIFT), u64::MAX);
        assert_eq!(guard_shards_of(5, usize::MAX), u64::MAX);

        // 三个 4 GiB 对齐主域（0x1_0000_0000 / 0x5_0000_0000 / 0x9_0000_0000）必须落入互异分片，杜绝同偏移撞片。
        let s1 = guard_shard_of(0x1_0000_0000usize / BLOCK);
        let s5 = guard_shard_of(0x5_0000_0000usize / BLOCK);
        let s9 = guard_shard_of(0x9_0000_0000usize / BLOCK);
        assert_ne!(s1, s5, "0x1_0000_0000 与 0x5_0000_0000 不得撞入同一分片");
        assert_ne!(s1, s9, "0x1_0000_0000 与 0x9_0000_0000 不得撞入同一分片");
        assert_ne!(s5, s9, "0x5_0000_0000 与 0x9_0000_0000 不得撞入同一分片");

        // 与逐块暴力并集完全一致（含跨 64 条带高域翻转点）。
        let cases = [
            (0usize, 1usize),
            (250, 520),
            ((63 << GUARD_SHARD_SHIFT) + 200, (66 << GUARD_SHARD_SHIFT) + 10),
            ((0x5_0000_0000usize / BLOCK) - 5, (0x5_0000_0000usize / BLOCK) + 600),
            (100, 100 + (90 << GUARD_SHARD_SHIFT)),
        ];
        for (first, last) in cases {
            let mut brute = 0u64;
            let mut b = first;
            while b < last {
                brute |= 1u64 << guard_shard_of(b);
                b = ((b >> GUARD_SHARD_SHIFT) + 1) << GUARD_SHARD_SHIFT;
            }
            assert_eq!(guard_shards_of(first, last), brute, "range {first}..{last}");
        }
    }

    #[test]
    fn port6_writers_take_zero_exclusive_shard_locks() {
        let _pg = PortGuardScope::set(true);
        const SIZE: usize = 2 * BLOCK;

        // SAFETY: 独立文件映射节与双别名视图，测试末尾完整释放。
        let (section, v1_addr, v2_addr) = unsafe {
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                SIZE as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let v1 = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, SIZE);
            let v2 = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, SIZE);
            assert!(!v1.Value.is_null() && !v2.Value.is_null());
            (section, v1, v2)
        };
        let v1 = v1_addr.Value as usize;
        let v2 = v2_addr.Value as usize;
        crate::inplace::title_memory_view(v1, SIZE, section as usize, 0);

        // 1. 稳态 `guard`/`writing`/`kernel_writing`/`title_memory_written`/`views_mapped_batch`/`remapped`/`unmapping` 均须 0 次分片写锁。
        TEST_GUARD_EXCLUSIVE_WRITES.with(|c| c.set(0));
        assert!(writes(v1, v1 + SIZE, true).is_some());
        assert!(!writable(v1) && !writable(v1 + BLOCK));
        assert_eq!(TEST_GUARD_EXCLUSIVE_WRITES.with(std::cell::Cell::get), 0);

        writing(v1, BLOCK);
        assert!(writable(v1) && !writable(v1 + BLOCK));
        assert_eq!(TEST_GUARD_EXCLUSIVE_WRITES.with(std::cell::Cell::get), 0);

        assert!(writes(v1, v1 + SIZE, true).is_some());
        assert!(!writable(v1));
        {
            let _kw = kernel_writing(v1, SIZE);
            assert!(writable(v1) && writable(v1 + BLOCK));
        }
        assert_eq!(TEST_GUARD_EXCLUSIVE_WRITES.with(std::cell::Cell::get), 0);

        assert!(writes(v1, v1 + SIZE, true).is_some());
        assert!(!writable(v1));
        title_memory_written(v1, BLOCK, true);
        assert!(writable(v1));
        assert_eq!(TEST_GUARD_EXCLUSIVE_WRITES.with(std::cell::Cell::get), 0);

        assert!(writes(v1, v1 + SIZE, true).is_some());
        assert!(!writable(v1) && !writable(v1 + BLOCK));
        crate::inplace::title_memory_views_batch(&[(v2, SIZE, section as usize, 0)]);
        assert!(writable(v1) && writable(v1 + BLOCK));
        assert_eq!(TEST_GUARD_EXCLUSIVE_WRITES.with(std::cell::Cell::get), 0);

        assert!(writes(v1, v1 + SIZE, true).is_some());
        assert!(!writable(v1) && !writable(v1 + BLOCK));
        title_memory_remapped_batch(&[(v1, SIZE)]);
        assert!(writable(v1) && writable(v1 + BLOCK));
        assert_eq!(TEST_GUARD_EXCLUSIVE_WRITES.with(std::cell::Cell::get), 0);

        assert!(writes(v1, v1 + SIZE, true).is_some());
        assert!(!writable(v1) && !writable(v1 + BLOCK));
        {
            let _changing = title_memory_remapping();
            title_memory_unmapping_batch(&[(v1, SIZE)]);
        }
        assert!(!PROTECTED.any(v1 / BLOCK, v1 / BLOCK + 2));
        assert!(!PUBLISHED.any(v1 / BLOCK, v1 / BLOCK + 2));
        assert_eq!(TEST_GUARD_EXCLUSIVE_WRITES.with(std::cell::Cell::get), 0);

        // 2. 占位符 `title_memory_allocated`、普通保留区提交触发 `guard_shared(!came.is_empty())` 与 `title_memory_freed` 均须 0 次分片写锁。
        // SAFETY: 独立占位符与普通保留区，测试末尾释放。
        let (ph, plain_res) = unsafe {
            let ph = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                SIZE,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(ph, 0);
            assert_ne!(VirtualFree(ph as *mut _, BLOCK, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER), 0);
            let plain = VirtualAlloc(std::ptr::null(), BLOCK, MEM_RESERVE, PAGE_NOACCESS) as usize;
            assert_ne!(plain, 0);
            (ph, plain)
        };
        assert!(writes(ph, ph + SIZE, true).is_some());
        assert!(published(ph, ph + SIZE) || !known_holes());
        title_memory_allocated(ph, BLOCK);
        assert!(!GUARDS_STATE.held.contains(ph / BLOCK));
        assert!(!PUBLISHED.any(ph / BLOCK, ph / BLOCK + 1));
        assert_eq!(TEST_GUARD_EXCLUSIVE_WRITES.with(std::cell::Cell::get), 0);

        // 非占位符空洞首次被记入 `absent`，随后提交私有页触发 `guard_shared(!came.is_empty())` 零写锁标记 `foreign`。
        assert!(guard(plain_res, plain_res + BLOCK).is_some());
        assert!(GUARDS_STATE.absent.contains(plain_res / BLOCK));
        // SAFETY: 提交独立保留区。
        assert!(!unsafe { VirtualAlloc(plain_res as *const _, BLOCK, MEM_COMMIT, PAGE_READWRITE) }.is_null());
        assert!(guard(plain_res, plain_res + BLOCK).is_some());
        assert!(!GUARDS_STATE.absent.contains(plain_res / BLOCK));
        assert!(GUARDS_STATE.foreign.contains(plain_res / BLOCK));
        assert_eq!(TEST_GUARD_EXCLUSIVE_WRITES.with(std::cell::Cell::get), 0);

        title_memory_freed(ph, BLOCK);
        title_memory_freed(ph + BLOCK, BLOCK);
        title_memory_freed(plain_res, 0);
        assert!(!GUARDS_STATE.foreign.contains(plain_res / BLOCK));
        assert_eq!(
            TEST_GUARD_EXCLUSIVE_WRITES.with(std::cell::Cell::get),
            0,
            "VICTORY_PORT_GUARD=1 稳态路径不得获取任何护栏分片独占写锁"
        );

        // 清理全部测试映射。
        {
            let _changing = title_memory_remapping();
            title_memory_unmapping_batch(&[(v2, SIZE)]);
        }
        // SAFETY: 释放测试分配与文件映射。
        unsafe {
            UnmapViewOfFile(v1_addr);
            UnmapViewOfFile(v2_addr);
            CloseHandle(section);
            VirtualFree(ph as *mut _, 0, MEM_RELEASE);
            VirtualFree((ph + BLOCK) as *mut _, 0, MEM_RELEASE);
            VirtualFree(plain_res as *mut _, 0, MEM_RELEASE);
        }
    }

    #[test]
    fn cross_shard_span_and_cross_shard_alias_stress() {
        const TOTAL: usize = 48 << 20;
        const STRIPE_BYTES: usize = 16 << 20;
        const PAGES: usize = 4;
        const VIEW_BYTES: usize = PAGES * BLOCK;
        const THREADS: usize = 8;

        // SAFETY: 预留 48 MiB 占位符并切出跨 16 MiB 边界视图 `view_a` 与异分片别名视图 `view_b`。
        let (base, view_a, view_b, section, free_segs) = unsafe {
            let base = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                TOTAL,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert!(base != 0 && base.is_multiple_of(BLOCK));
            let min_boundary = base + 2 * BLOCK;
            let boundary = min_boundary.div_ceil(STRIPE_BYTES) * STRIPE_BYTES;
            let va = boundary - 2 * BLOCK;
            let vb = boundary + STRIPE_BYTES + BLOCK;
            assert!(va >= base && vb + VIEW_BYTES <= base + TOTAL);

            let mut segs: Vec<usize> = Vec::new();
            let mut cur = base;
            for target in [va, vb] {
                if target > cur {
                    assert_ne!(
                        VirtualFree(cur as *mut _, target - cur, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER),
                        0
                    );
                    segs.push(cur);
                }
                if target + VIEW_BYTES < base + TOTAL {
                    assert_ne!(
                        VirtualFree(target as *mut _, VIEW_BYTES, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER),
                        0
                    );
                }
                segs.push(target);
                cur = target + VIEW_BYTES;
            }
            if cur < base + TOTAL {
                segs.push(cur);
            }

            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                VIEW_BYTES as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let map = |to: usize| {
                let v = MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    to as *const _,
                    0,
                    VIEW_BYTES,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                );
                assert_eq!(v.Value as usize, to);
            };
            map(va);
            map(vb);
            (base, va, vb, section as usize, segs)
        };
        let _ = base;

        // 确认 `view_a` 自身横跨两个 16 MiB 分片，且 `view_b` 位于第三个独立分片。
        let sa0 = guard_shard_of(view_a / BLOCK);
        let sa1 = guard_shard_of((view_a + 3 * BLOCK) / BLOCK);
        let sb0 = guard_shard_of(view_b / BLOCK);
        assert_ne!(sa0, sa1, "view_a 必须跨越 16 MiB 分片边界");
        assert_ne!(sb0, sa0, "view_b 必须与 view_a 首块位于不同分片");
        assert_ne!(sb0, sa1, "view_b 必须与 view_a 尾块位于不同分片");

        title_memory_remapped(view_a, VIEW_BYTES);
        title_memory_remapped(view_b, VIEW_BYTES);
        crate::inplace::title_memory_view(view_a, VIEW_BYTES, section, 0);
        crate::inplace::title_memory_view(view_b, VIEW_BYTES, section, 0);

        let (done, wait) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            for mode in [1u8, 2u8] {
                std::thread::scope(|s| {
                    for t in 0..THREADS {
                        s.spawn(move || {
                            let _pg = PortGuardScope::set(mode == 1 || t % 2 == 1);
                            let mut last = [[0u64; PAGES]; 2];
                            let mut seed = (t as u64 + 1) * 13_107 + u64::from(mode) * 97;
                            let mut next = |n: usize| {
                                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                                (seed >> 33) as usize % n
                            };
                            let views = [view_a, view_b];
                            for round in 0..400u64 {
                                let page = next(PAGES);
                                let through_idx = next(2);
                                let ask_idx = next(2);
                                let through = views[through_idx];
                                let ask = views[ask_idx];
                                let word = through + page * BLOCK + t * 8;
                                match next(5) {
                                    0 => {
                                        let _kw = kernel_writing(through + page * BLOCK, BLOCK);
                                        // SAFETY: 已打开并登记 `LEFT_ALONE` 的有效映射视图。
                                        unsafe { (word as *mut u64).write_volatile(round) };
                                    }
                                    1 => {
                                        writing(word, 8);
                                        // SAFETY: 已打开的有效映射视图。
                                        unsafe { (word as *mut u64).write_volatile(round) };
                                    }
                                    _ => {
                                        // SAFETY: 触发 VEH 跨分片别名写故障并透明恢复可写。
                                        unsafe { (word as *mut u64).write_volatile(round) };
                                    }
                                }
                                let (now, written) = writes(ask, ask + VIEW_BYTES, true).expect("cross-shard view");
                                let number = written.iter().find(|w| w.0 == ask / PAGE + page).map_or(0, |w| w.1);
                                assert!(
                                    number > last[ask_idx][page],
                                    "mode {mode} page {page}: {number} <= {}",
                                    last[ask_idx][page]
                                );
                                for slot in &mut last[ask_idx] {
                                    *slot = now;
                                }
                            }
                        });
                    }
                });
            }
            done.send(()).unwrap();
        });
        wait.recv_timeout(std::time::Duration::from_secs(30))
            .expect("跨分片跨别名并发压测超时或死锁");

        {
            let _changing = title_memory_remapping();
            title_memory_unmapping_batch(&[(view_a, VIEW_BYTES), (view_b, VIEW_BYTES)]);
        }
        // SAFETY: 卸载两个占位符视图并释放所有切分占位符段与节句柄。
        unsafe {
            assert_ne!(
                UnmapViewOfFile2(
                    GetCurrentProcess(),
                    MEMORY_MAPPED_VIEW_ADDRESS { Value: view_a as *mut _ },
                    MEM_PRESERVE_PLACEHOLDER,
                ),
                0
            );
            assert_ne!(
                UnmapViewOfFile2(
                    GetCurrentProcess(),
                    MEMORY_MAPPED_VIEW_ADDRESS { Value: view_b as *mut _ },
                    MEM_PRESERVE_PLACEHOLDER,
                ),
                0
            );
            for seg in free_segs {
                VirtualFree(seg as *mut _, 0, MEM_RELEASE);
            }
            CloseHandle(section as *mut std::ffi::c_void);
        }
    }

    #[test]
    fn cross_shard_unguard_preserves_mixed_ro_rx_ro_protection() {
        let _pg = PortGuardScope::set(true);
        const TOTAL: usize = 32 << 20;
        const STRIPE_BYTES: usize = 16 << 20;

        // SAFETY: 独立预留 32 MiB 私有区，测试末尾完整释放。
        let base = unsafe { VirtualAlloc(std::ptr::null(), TOTAL, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        assert!(base != 0 && base.is_multiple_of(BLOCK));
        let boundary = (base + 2 * BLOCK).div_ceil(STRIPE_BYTES) * STRIPE_BYTES;
        let start = boundary - 2 * BLOCK;
        assert!(start >= base && start + 4 * BLOCK <= base + TOTAL);

        // SAFETY: 在跨 16 MiB 分片边界处提交 4 个连续块并配置 `[RO, RX, RX, RO]` 混合保护。
        unsafe {
            let committed = VirtualAlloc(start as *const _, 4 * BLOCK, MEM_COMMIT, PAGE_READWRITE);
            assert_eq!(committed as usize, start);
            let mut old = 0u32;
            assert_ne!(VirtualProtect(start as *const _, BLOCK, PAGE_READONLY, &mut old), 0);
            assert_ne!(
                VirtualProtect((start + BLOCK) as *const _, 2 * BLOCK, PAGE_EXECUTE_READ, &mut old),
                0
            );
            assert_ne!(
                VirtualProtect((start + 3 * BLOCK) as *const _, BLOCK, PAGE_READONLY, &mut old),
                0
            );
        }

        let b0 = start / BLOCK;
        assert_ne!(
            guard_shard_of(b0 + 1),
            guard_shard_of(b0 + 2),
            "测试区间必须横跨两个 16 MiB 护栏分片"
        );
        for k in 0..4 {
            GUARDS_STATE.protected.insert(b0 + k);
            PROTECTED.set(b0 + k);
        }

        TEST_GUARD_EXCLUSIVE_WRITES.with(|c| c.set(0));
        TEST_UNGUARD_VP_CALLS.with(|c| c.set(0));
        writing(start, 4 * BLOCK);

        assert_eq!(
            TEST_GUARD_EXCLUSIVE_WRITES.with(std::cell::Cell::get),
            0,
            "跨分片共享模式 writing/unguard 不得获取独占分片写锁"
        );
        assert_eq!(
            TEST_UNGUARD_VP_CALLS.with(std::cell::Cell::get),
            2,
            "中间两块跨分片代码页必须零 VirtualProtect 跳过，仅两端只读块各调 1 次"
        );
        assert_eq!(query_protect(start), PAGE_READWRITE);
        assert_eq!(query_protect(start + BLOCK), PAGE_EXECUTE_READ);
        assert_eq!(query_protect(start + 2 * BLOCK), PAGE_EXECUTE_READ);
        assert_eq!(query_protect(start + 3 * BLOCK), PAGE_READWRITE);
        assert!(!PROTECTED.any(b0, b0 + 4));
        assert!(!GUARDS_STATE.protected.0.any(b0, b0 + 4));

        // SAFETY: 释放测试保留区。
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn fault_vs_guard_shared_no_out_of_order_virtualprotect() {
        const PAGES: usize = 4;
        const SIZE: usize = PAGES * BLOCK;

        // SAFETY: 独立 4 块文件映射视图，测试末尾完整释放。
        let (section, view) = unsafe {
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                SIZE as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let view = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, SIZE);
            assert!(!view.Value.is_null());
            (section, view)
        };
        let v = view.Value as usize;
        let b0 = v / BLOCK;
        title_memory_remapped(v, SIZE);

        let (done, wait) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let stop = AtomicBool::new(false);
            let exclusive_writes = AtomicU64::new(0);
            std::thread::scope(|s| {
                // 2 条刷新线程持续触发 `guard_shared` -> `VirtualProtect(PAGE_READONLY)`。
                for _ in 0..2 {
                    let stop = &stop;
                    let exclusive_writes = &exclusive_writes;
                    s.spawn(move || {
                        let _pg = PortGuardScope::set(true);
                        TEST_GUARD_EXCLUSIVE_WRITES.with(|c| c.set(0));
                        while !stop.load(Ordering::Relaxed) {
                            assert!(writes(v, v + SIZE, true).is_some());
                        }
                        exclusive_writes.fetch_add(TEST_GUARD_EXCLUSIVE_WRITES.with(std::cell::Cell::get), Ordering::Relaxed);
                    });
                }

                // 2 条写入线程高频触发 VEH `open_faulted` -> `VirtualProtect(PAGE_READWRITE)` 并校验零漏写。
                let writers: Vec<_> = (0..2usize)
                    .map(|t| {
                        let exclusive_writes = &exclusive_writes;
                        s.spawn(move || {
                            let _pg = PortGuardScope::set(true);
                            TEST_GUARD_EXCLUSIVE_WRITES.with(|c| c.set(0));
                            let mut last = [0u64; PAGES];
                            for round in 0..500u64 {
                                let page = (round as usize + t) % PAGES;
                                let word = v + page * BLOCK + t * 16;
                                // SAFETY: 视图内有效偏移；若只读则由 VEH 透明放开。
                                unsafe { (word as *mut u64).write_volatile(round + 1) };
                                let (now, written) = writes(v, v + SIZE, true).expect("view");
                                let number = written.iter().find(|w| w.0 == b0 + page).map_or(0, |w| w.1);
                                assert!(number > last[page], "page {page} round {round}: {number} <= {}", last[page]);
                                for l in &mut last {
                                    *l = now;
                                }
                            }
                            exclusive_writes.fetch_add(TEST_GUARD_EXCLUSIVE_WRITES.with(std::cell::Cell::get), Ordering::Relaxed);
                        })
                    })
                    .collect();

                // 1 条内核 I/O 线程持续执行 `kernel_writing` + 真实 `ReadFile`：
                // 任何乱序延迟落地的 `VirtualProtect(PAGE_READONLY)` 都会立即导致内核读返回 `ERROR_NOACCESS`。
                let io_thread = {
                    let exclusive_writes = &exclusive_writes;
                    s.spawn(move || {
                        let _pg = PortGuardScope::set(true);
                        TEST_GUARD_EXCLUSIVE_WRITES.with(|c| c.set(0));
                        let mut file = tempfile::tempfile().unwrap();
                        let payload = b"wave9-kernel-read-no-ooo-vp-check-64bytes-payload-ok!!";
                        file.write_all(payload).unwrap();
                        for round in 0..300usize {
                            let page = round % PAGES;
                            let dst = v + page * BLOCK + 512;
                            let _kw = kernel_writing(dst, payload.len());
                            file.rewind().unwrap();
                            // SAFETY: 目标字节落于独立偏移 `512..512+len`，与写入线程 `0..32` 互不重叠。
                            let buf = unsafe { std::slice::from_raw_parts_mut(dst as *mut u8, payload.len()) };
                            let n = file.read(buf).expect("并发 guard_shared 不得导致内核读遭遇 ERROR_NOACCESS");
                            assert_eq!(n, payload.len());
                            assert_eq!(buf, payload);
                        }
                        exclusive_writes.fetch_add(TEST_GUARD_EXCLUSIVE_WRITES.with(std::cell::Cell::get), Ordering::Relaxed);
                    })
                };

                for w in writers {
                    w.join().unwrap();
                }
                io_thread.join().unwrap();
                stop.store(true, Ordering::Relaxed);
            });
            assert_eq!(
                exclusive_writes.load(Ordering::Relaxed),
                0,
                "并发故障/刷新/内核写稳态全程不得获取分片独占写锁"
            );
            done.send(()).unwrap();
        });
        wait.recv_timeout(std::time::Duration::from_secs(30))
            .expect("fault vs guard_shared 并发压测超时或死锁");

        // 稳态核验：绝不允许存在元数据未保护但系统页仍卡死 `PAGE_READONLY` 的孤儿状态。
        for page in 0..PAGES {
            if !GUARDS_STATE.protected.contains(b0 + page) {
                assert!(
                    writable(v + page * BLOCK),
                    "块 {page} 元数据未保护但 OS 页保护卡在只读（乱序 VirtualProtect 缺陷）"
                );
            }
        }

        {
            let _changing = title_memory_remapping();
            title_memory_unmapping_batch(&[(v, SIZE)]);
        }
        // SAFETY: 释放测试视图与节句柄。
        unsafe {
            UnmapViewOfFile(view);
            CloseHandle(section);
        }
    }
}

#[cfg(test)]
mod wave10_tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READ,
        PAGE_READONLY, PAGE_READWRITE, VirtualAlloc, VirtualFree, VirtualProtect, VirtualQuery,
    };

    const MEM_WRITE_WATCH: u32 = 0x20_0000;

    fn query_mbi(at: usize) -> MEMORY_BASIC_INFORMATION {
        // SAFETY: 纯只读查询虚拟内存页状态与保护。
        unsafe {
            let mut info: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
            let n = VirtualQuery(at as *const _, &mut info, size_of_val(&info));
            assert_ne!(n, 0);
            info
        }
    }

    #[test]
    fn cold_watch_block_split_preserves_neighbors_and_edge_splits() {
        let _serial = TEST_ASK_ONCE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(COLD_STREAK_THRESHOLD, 8);
        assert_eq!(COLD_MAX_WAKES, 4);
        assert_eq!(COLD_WAKE_DECAY_TICKS, 2048);
        assert_eq!(COLD_PROMOTE_PER_ASK, 16);
        assert_eq!(cold_threshold_for(0), 8);
        assert_eq!(cold_threshold_for(1), 16);
        assert_eq!(cold_threshold_for(2), 32);
        assert_eq!(cold_threshold_for(3), 64);
        assert_eq!(cold_threshold_for(4), 64);

        // 分配 10 页连续写监视缓冲并晋升整段为 `COLD_CLEAN`。
        // SAFETY: 独立测试分配并在末尾释放。
        let base = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                10 * PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert!(base != 0 && base.is_multiple_of(PAGE));
        // SAFETY: 已提交内存。
        unsafe { std::ptr::write_bytes(base as *mut u8, 0x1A, 10 * PAGE) };
        ask_once(&[(base, base + 10 * PAGE)]);
        ask_once_end();
        for _ in 0..COLD_STREAK_THRESHOLD {
            ask_once(&[(base, base + 10 * PAGE)]);
            ask_once_end();
        }
        let b0 = base / PAGE;
        assert!(COLD_CLEAN.all(b0, b0 + 10));

        // 1. 写中间块 `b0 + 4`：仅 `b0 + 4` 恢复 RW 并清除冷位，左右子段 `[0..4)` 与 `[5..10)` 完整保留只读与 `armed_runs` 裂变结果。
        // SAFETY: 已提交内存；由 VEH 单块裂变放行。
        unsafe { ((base + 4 * PAGE + 64) as *mut u32).write_volatile(0xDEAD_BEEF) };
        assert!(!COLD_ARMED.any(b0 + 4, b0 + 5) && !COLD_CLEAN.any(b0 + 4, b0 + 5));
        assert!(COLD_CLEAN.all(b0, b0 + 4) && COLD_CLEAN.all(b0 + 5, b0 + 10));
        assert_eq!(query_mbi(base + 4 * PAGE).Protect, PAGE_READWRITE);
        assert_eq!(query_mbi(base + 3 * PAGE).Protect, PAGE_READONLY);
        assert_eq!(query_mbi(base + 5 * PAGE).Protect, PAGE_READONLY);
        {
            let state = COLD_WATCH.lock().unwrap_or_else(|e| e.into_inner());
            let sub: Vec<(usize, usize)> = state
                .armed_runs
                .iter()
                .copied()
                .filter(|&(f, l)| f >= b0 && l <= b0 + 10)
                .collect();
            assert_eq!(sub, vec![(b0, b0 + 4), (b0 + 5, b0 + 10)]);
        }

        // 2. 写左端 `b0` 与右端 `b0 + 9`：验证边界裂变不产生空区间。
        // SAFETY: 已提交内存。
        unsafe {
            ((base + 16) as *mut u32).write_volatile(0x1111_2222);
            ((base + 9 * PAGE + 16) as *mut u32).write_volatile(0x3333_4444);
        }
        assert!(!COLD_ARMED.any(b0, b0 + 1) && !COLD_ARMED.any(b0 + 9, b0 + 10));
        assert!(COLD_CLEAN.all(b0 + 1, b0 + 4) && COLD_CLEAN.all(b0 + 5, b0 + 9));
        {
            let state = COLD_WATCH.lock().unwrap_or_else(|e| e.into_inner());
            let sub: Vec<(usize, usize)> = state
                .armed_runs
                .iter()
                .copied()
                .filter(|&(f, l)| f >= b0 && l <= b0 + 10)
                .collect();
            assert_eq!(sub, vec![(b0 + 1, b0 + 4), (b0 + 5, b0 + 9)]);
        }

        // 3. 逐块裂变直至 `[1..4)` 仅剩单页 `b0 + 2` 再写 `b0 + 2`：单页区间彻底移除不留空洞。
        // SAFETY: 已提交内存。
        unsafe {
            ((base + PAGE + 8) as *mut u32).write_volatile(1);
            ((base + 3 * PAGE + 8) as *mut u32).write_volatile(2);
            ((base + 2 * PAGE + 8) as *mut u32).write_volatile(3);
        }
        assert!(!COLD_ARMED.any(b0, b0 + 5));
        assert!(COLD_CLEAN.all(b0 + 5, b0 + 9));
        {
            let state = COLD_WATCH.lock().unwrap_or_else(|e| e.into_inner());
            let sub: Vec<(usize, usize)> = state
                .armed_runs
                .iter()
                .copied()
                .filter(|&(f, l)| f >= b0 && l <= b0 + 10)
                .collect();
            assert_eq!(sub, vec![(b0 + 5, b0 + 9)]);
        }

        title_memory_freed(base, 0);
        // SAFETY: 释放测试分配。
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn cold_watch_split_cold_clean_gaps_skips_middle_and_catches_mid_submit_write() {
        let _serial = TEST_ASK_ONCE_LOCK.lock().unwrap_or_else(|e| e.into_inner());

        // 1. 位图级 `split_cold_clean_gaps_in` 边界与跨 64 位字验证（门槛锁定 8 MiB = 128 页，与 `AHEAD_GAP` 对齐）。
        assert_eq!(COLD_SPLIT_MIN_GAP, AHEAD_GAP);
        assert_eq!(COLD_SPLIT_MIN_GAP * PAGE, 8 << 20);
        let bits = Bits::new();
        // 全冷 -> 空输出。
        bits.set_range(10, 20);
        let mut out = Vec::new();
        assert_eq!(split_cold_clean_gaps_in(&bits, 10, 20, COLD_SPLIT_MIN_GAP, &mut out), 10);
        assert!(out.is_empty());

        // 内部仅 127 页冷洞（< COLD_SPLIT_MIN_GAP）不切分。
        bits.clear_range(10, 150);
        bits.set_range(12, 139);
        out.clear();
        assert_eq!(split_cold_clean_gaps_in(&bits, 10, 150, COLD_SPLIT_MIN_GAP, &mut out), 0);
        assert_eq!(out, vec![(10, 150)]);

        // 内部 128 页冷洞（== COLD_SPLIT_MIN_GAP）+ 两端冷页（各 1 页）精准裁切。
        bits.clear_range(10, 150);
        bits.set(10);
        bits.set_range(12, 140);
        bits.set(141);
        out.clear();
        assert_eq!(split_cold_clean_gaps_in(&bits, 10, 142, COLD_SPLIT_MIN_GAP, &mut out), 130);
        assert_eq!(out, vec![(11, 12), (140, 141)]);

        // 同区间内 4 页小冷洞（62..66，`< 128`）保持合拢不切碎，仅切开跨多个 64 位字的大冷洞（70..210，140 页）。
        bits.clear_range(0, 256);
        bits.set_range(62, 66);
        bits.set_range(70, 210);
        out.clear();
        assert_eq!(split_cold_clean_gaps_in(&bits, 60, 215, COLD_SPLIT_MIN_GAP, &mut out), 140);
        assert_eq!(out, vec![(60, 70), (210, 215)]);

        // 跨 3 个 64 位字边界的恰好 128 页冷洞（62..190）精准切分。
        bits.clear_range(0, 256);
        bits.set_range(62, 190);
        out.clear();
        assert_eq!(split_cold_clean_gaps_in(&bits, 60, 200, COLD_SPLIT_MIN_GAP, &mut out), 128);
        assert_eq!(out, vec![(60, 62), (190, 200)]);

        // 重叠原始区间切分后的乱序/包含子段由 `normalize_page_spans` 原地归一。
        let mut messy = vec![(0, 4), (10, 12), (2, 4), (10, 20)];
        normalize_page_spans(&mut messy);
        assert_eq!(messy, vec![(0, 4), (10, 20)]);

        // 2. 端到端真实 `MEM_WRITE_WATCH` 130 页（8.125 MiB）缓冲：两端活跃、中间 128 页 `COLD_CLEAN`，
        //    `ask_once` 仅在大冷洞（>= 8 MiB）处切开并跳过冷中段，且提交中写冷中段仍零漏报；
        //    当冷中段被单块写入拆为两段 `< 8 MiB` 小冷洞后，下次 `ask_once` 不再切碎 `GetWriteWatch`。
        const TOTAL_PAGES: usize = COLD_SPLIT_MIN_GAP + 2;
        // SAFETY: 独立测试分配并在末尾释放。
        let base = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                TOTAL_PAGES * PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert!(base != 0 && base.is_multiple_of(PAGE));
        // 清理可能由先前未调 `title_memory_freed` 的旧单测遗留于复用虚址上的冷追踪状态。
        title_memory_freed(base, TOTAL_PAGES * PAGE);
        // SAFETY: 已提交内存。
        unsafe { std::ptr::write_bytes(base as *mut u8, 0x5C, TOTAL_PAGES * PAGE) };
        ask_once(&[(base, base + TOTAL_PAGES * PAGE)]);
        ask_once_end();
        for _ in 0..COLD_STREAK_THRESHOLD {
            ask_once(&[(base, base + TOTAL_PAGES * PAGE)]);
            ask_once_end();
        }
        let b0 = base / PAGE;
        assert!(COLD_CLEAN.all(b0, b0 + TOTAL_PAGES));

        // 仅写入两端 `b0` 与 `b0 + 129`，使中间 `[b0 + 1, b0 + 129)`（128 页 == COLD_SPLIT_MIN_GAP）继续保持 `COLD_CLEAN`。
        // SAFETY: 已提交内存。
        unsafe {
            ((base + 32) as *mut u32).write_volatile(0xAA01);
            ((base + (TOTAL_PAGES - 1) * PAGE + 32) as *mut u32).write_volatile(0xAA02);
        }
        assert!(!COLD_ARMED.any(b0, b0 + 1) && !COLD_ARMED.any(b0 + TOTAL_PAGES - 1, b0 + TOTAL_PAGES));
        assert!(COLD_CLEAN.all(b0 + 1, b0 + TOTAL_PAGES - 1));

        TEST_COLD_TRIMMED_PAGES.with(|c| c.set(0));
        ask_once(&[(base, base + TOTAL_PAGES * PAGE)]);
        assert_eq!(
            TEST_COLD_TRIMMED_PAGES.with(std::cell::Cell::get),
            COLD_SPLIT_MIN_GAP as u64,
            "中段 128 页（8 MiB）COLD_CLEAN 大冷洞必须被 O(1) 跳过"
        );
        {
            let j = journal();
            assert_eq!(
                j.ahead.ranges,
                vec![(b0, b0 + 1), (b0 + TOTAL_PAGES - 1, b0 + TOTAL_PAGES)],
                "plan_watched_runs 不得跨 >= 8 MiB 中段冷洞重新合并回整段 GetWriteWatch"
            );
        }
        assert!(asked(base, base + TOTAL_PAGES * PAGE).is_some());
        let (before_mid, _) = writes(base, base + TOTAL_PAGES * PAGE, false).expect("split ahead+cold covered");

        // 提交进行中写入中段冷页 `b0 + 64`：单块裂变解封且 `writes` 立刻捕获，不漏写。
        // SAFETY: 已提交内存。
        unsafe { ((base + 64 * PAGE + 128) as *mut u32).write_volatile(0x7777_8888) };
        assert!(!COLD_ARMED.any(b0 + 64, b0 + 65));
        assert!(COLD_CLEAN.all(b0 + 1, b0 + 64) && COLD_CLEAN.all(b0 + 65, b0 + TOTAL_PAGES - 1));
        let (_, written) = writes(base, base + TOTAL_PAGES * PAGE, false).expect("mid-submit middle wake");
        assert!(
            written.iter().any(|&(p, stamp)| p == b0 + 64 && stamp > before_mid),
            "中段冷洞内提交期写入必须立即可见，零漏写"
        );
        ask_once_end();

        // 此时内部两个冷洞 `[1..64)`（63 页）与 `[65..129)`（64 页）均 `< COLD_SPLIT_MIN_GAP`，
        // 下次整段 `ask_once` 不得切碎为多次 `GetWriteWatch`。
        TEST_COLD_TRIMMED_PAGES.with(|c| c.set(0));
        ask_once(&[(base, base + TOTAL_PAGES * PAGE)]);
        assert_eq!(
            TEST_COLD_TRIMMED_PAGES.with(std::cell::Cell::get),
            0,
            "小于 8 MiB 的中段冷洞不应被切分"
        );
        {
            let j = journal();
            assert_eq!(
                j.ahead.ranges,
                vec![(b0, b0 + TOTAL_PAGES)],
                "小于 8 MiB 的中段冷洞应保留单一 GetWriteWatch 区间"
            );
        }
        ask_once_end();

        title_memory_freed(base, 0);
        // SAFETY: 释放测试分配。
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn cold_watch_sparse_single_page_promotion_and_mixed_ro_rx_ro_safety() {
        let _serial = TEST_ASK_ONCE_LOCK.lock().unwrap_or_else(|e| e.into_inner());

        // 构造含空洞与 `[RO, RX, 混合子页]` 的 7 页稀疏 `MEM_WRITE_WATCH` 保留区：
        // - [0..1): 1 页（64 KiB）纯私有已提交 RW -> 允许单页晋升
        // - [1..2): 未提交 `MEM_RESERVE` 空洞 -> 严禁触碰
        // - [2..3): 已提交 `PAGE_READONLY` -> 严禁触碰
        // - [3..4): 已提交 `PAGE_EXECUTE_READ` -> 严禁触碰
        // - [4..5): 单 64 KiB 页内混合 `[RW 4K, RX 4K, RW 56K]` -> 整 64 KiB 页判无效，严禁触碰
        // - [5..7): 2 页（128 KiB）纯私有已提交 RW -> 允许 `< 256 KiB` 子段晋升
        // SAFETY: 独立测试分配并在末尾释放。
        let base = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                7 * PAGE,
                MEM_RESERVE | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert!(base != 0 && base.is_multiple_of(PAGE));

        let commit_rw = |off: usize, pages: usize| {
            // SAFETY: 本测试保留区内提交指定页段。
            let p = unsafe {
                VirtualAlloc(
                    (base + off * PAGE) as *const _,
                    pages * PAGE,
                    MEM_COMMIT,
                    PAGE_READWRITE,
                )
            };
            assert!(!p.is_null());
            // SAFETY: 已提交可写页。
            unsafe { std::ptr::write_bytes((base + off * PAGE) as *mut u8, 0x3E, pages * PAGE) };
        };
        commit_rw(0, 1);
        commit_rw(2, 3);
        commit_rw(5, 2);

        let mut old = 0u32;
        // SAFETY: 对页 2/3 及页 4 中部 4 KiB 子页设置非 RW 保护。
        unsafe {
            assert_ne!(VirtualProtect((base + 2 * PAGE) as *const _, PAGE, PAGE_READONLY, &mut old), 0);
            assert_ne!(VirtualProtect((base + 3 * PAGE) as *const _, PAGE, PAGE_EXECUTE_READ, &mut old), 0);
            assert_ne!(
                VirtualProtect((base + 4 * PAGE + KERNEL_PAGE) as *const _, KERNEL_PAGE, PAGE_EXECUTE_READ, &mut old),
                0
            );
        }

        let b0 = base / PAGE;
        ask_once(&[(base, base + 7 * PAGE)]);
        ask_once_end();
        for _ in 0..COLD_STREAK_THRESHOLD {
            ask_once(&[(base, base + 7 * PAGE)]);
            ask_once_end();
        }

        assert!(COLD_CLEAN.all(b0, b0 + 1), "稀疏单页（64 KiB）纯 RW 子段应晋升为 COLD_CLEAN");
        assert!(COLD_CLEAN.all(b0 + 5, b0 + 7), "稀疏双页（128 KiB）纯 RW 子段应晋升为 COLD_CLEAN");
        assert!(!COLD_ARMED.any(b0 + 1, b0 + 5), "空洞、RO、RX 与混合子页均不得被武装");

        // 严守 `[RO, RX, RO]` 混合保护不变量：全部特殊页保护与未提交空洞丝毫未变。
        assert_eq!(query_mbi(base + PAGE).State, MEM_RESERVE);
        assert_eq!(query_mbi(base + 2 * PAGE).Protect, PAGE_READONLY);
        assert_eq!(query_mbi(base + 3 * PAGE).Protect, PAGE_EXECUTE_READ);
        assert_eq!(query_mbi(base + 4 * PAGE).Protect, PAGE_READWRITE);
        assert_eq!(query_mbi(base + 4 * PAGE + KERNEL_PAGE).Protect, PAGE_EXECUTE_READ);
        assert_eq!(query_mbi(base + 4 * PAGE + 2 * KERNEL_PAGE).Protect, PAGE_READWRITE);

        // 写入已晋升单页 `b0`：透明唤醒且不影响 `[5..7)`。
        // SAFETY: 已提交内存。
        unsafe { ((base + 64) as *mut u32).write_volatile(0x1234_5678) };
        assert!(!COLD_ARMED.any(b0, b0 + 1));
        assert_eq!(query_mbi(base).Protect, PAGE_READWRITE);
        assert!(COLD_CLEAN.all(b0 + 5, b0 + 7));

        title_memory_freed(base, 0);
        // SAFETY: 释放测试分配。
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    }
}
