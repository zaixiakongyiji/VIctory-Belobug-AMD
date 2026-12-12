//! How long textures take to be shown as the title asks (always counted; a
//! line every few seconds with the memory lines): from the moment a title
//! slot of a texture picked by index is written (or its memory is mapped or
//! written) to the moment the pass brought it up to date, apart for slots
//! whose memory was there at the first look and those that waited for it
//! (the title's streaming, or ours of its files); and from an upload's
//! recording to the slot that shows it being made from it, for a slot that
//! showed another level of the texture meanwhile (a sharper level arriving)
//! and for one that showed nothing of it (a texture new to the slot).

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{
    AtomicU64, AtomicUsize,
    Ordering::{Acquire, Relaxed, Release},
};

/// What is timed.
#[derive(Clone, Copy)]
pub(crate) enum Kind {
    /// Slot written to brought up to date, its memory there at once.
    Ready = 0,
    /// The same, after waiting for its memory.
    Waited = 1,
    /// Upload recorded to the slot showing its sharper level.
    Sharper = 2,
    /// Upload recorded to the slot showing a texture new to it.
    New = 3,
    /// A texture first viewed from a smaller level to its first view of its
    /// whole level 0 (the title's streaming, ours of its files, and ours),
    /// or to a list that copied its larger levels from the store being sent.
    Full = 4,
    /// The last look that found a slot's memory away to its upload: how
    /// late its memory's arrival was noticed, at most.
    Noticed = 5,
}

const KINDS: usize = 6;
/// Upper bounds of the buckets, in ms (the last is open).
const BOUNDS: [u64; 14] = [16, 33, 66, 100, 166, 250, 500, 1000, 2000, 4000, 8000, 16000, 32000, u64::MAX];

static COUNTS: [[AtomicU64; BOUNDS.len()]; KINDS] =
    [const { [const { AtomicU64::new(0) }; BOUNDS.len()] }; KINDS];
static SUMS: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];

/// One of `kind` that took from `since` (`crate::host::now_ms`) to now.
pub(crate) fn note(kind: Kind, since: u64) {
    if since == 0 {
        return;
    }
    let ms = crate::host::now_ms().saturating_sub(since);
    let bucket = BOUNDS.iter().position(|&b| ms < b).unwrap_or(BOUNDS.len() - 1);
    COUNTS[kind as usize][bucket].fetch_add(1, Relaxed);
    SUMS[kind as usize].fetch_add(ms, Relaxed);
}

/// 64 分片追踪处于非 0 级视图的放置纹理，并配合每分片原子非空计数实现零锁快跳。
const PARTLY_SHARDS: usize = 64;
const PARTLY_CAP: usize = 1 << 20;

#[repr(align(64))]
struct PartlyShard {
    count: AtomicUsize,
    map: Mutex<Option<HashMap<usize, u64>>>,
}

impl PartlyShard {
    const fn new() -> Self {
        Self {
            count: AtomicUsize::new(0),
            map: Mutex::new(None),
        }
    }
}

static PARTLY: [PartlyShard; PARTLY_SHARDS] = [const { PartlyShard::new() }; PARTLY_SHARDS];
static PARTLY_TOTAL: AtomicUsize = AtomicUsize::new(0);

#[inline]
fn partly_shard(texture: usize) -> &'static PartlyShard {
    let idx = ((texture.wrapping_mul(0x9E37_79B9_7F4A_7C15usize)) >> (usize::BITS - 6))
        & (PARTLY_SHARDS - 1);
    &PARTLY[idx]
}

/// 放置纹理 `texture` 建立起始层级为 `first` 的视图。
pub(crate) fn viewed(texture: usize, first: u32) {
    let shard = partly_shard(texture);
    if first == 0 {
        if shard.count.load(Acquire) == 0 {
            return;
        }
        let since = {
            let mut map = shard.map.lock().unwrap_or_else(|e| e.into_inner());
            let removed = map.as_mut().and_then(|p| p.remove(&texture));
            if removed.is_some() {
                shard.count.fetch_sub(1, Release);
                PARTLY_TOTAL.fetch_sub(1, Relaxed);
            }
            removed
        };
        if let Some(since) = since {
            note(Kind::Full, since);
        }
        return;
    }
    if PARTLY_TOTAL.load(Relaxed) >= PARTLY_CAP {
        return;
    }
    let mut map = shard.map.lock().unwrap_or_else(|e| e.into_inner());
    let partly = map.get_or_insert_with(HashMap::new);
    if let std::collections::hash_map::Entry::Vacant(slot) = partly.entry(texture)
        && PARTLY_TOTAL.load(Relaxed) < PARTLY_CAP
    {
        slot.insert(crate::host::now_ms());
        shard.count.fetch_add(1, Release);
        PARTLY_TOTAL.fetch_add(1, Relaxed);
    }
}

/// 纹理 `texture` 的更清晰层级已从存储区拷贝提交，不再按缺级计时。
pub(crate) fn whole(texture: usize) {
    let shard = partly_shard(texture);
    if shard.count.load(Acquire) == 0 {
        return;
    }
    let since = {
        let mut map = shard.map.lock().unwrap_or_else(|e| e.into_inner());
        let removed = map.as_mut().and_then(|p| p.remove(&texture));
        if removed.is_some() {
            shard.count.fetch_sub(1, Release);
            PARTLY_TOTAL.fetch_sub(1, Relaxed);
        }
        removed
    };
    if let Some(since) = since {
        note(Kind::Full, since);
    }
}

/// 纹理已释放：停止追踪其缺级等待。
pub(crate) fn gone(texture: usize) {
    let shard = partly_shard(texture);
    if shard.count.load(Acquire) == 0 {
        return;
    }
    let mut map = shard.map.lock().unwrap_or_else(|e| e.into_inner());
    if map.as_mut().and_then(|p| p.remove(&texture)).is_some() {
        shard.count.fetch_sub(1, Release);
        PARTLY_TOTAL.fetch_sub(1, Relaxed);
    }
}

/// The bucket bound under which `share` of `counts` lie.
fn under(counts: &[u64], share: f64) -> String {
    let all: u64 = counts.iter().sum();
    if all == 0 {
        return "-".into();
    }
    let want = (all as f64 * share).ceil() as u64;
    let mut seen = 0;
    for (i, &c) in counts.iter().enumerate() {
        seen += c;
        if seen >= want {
            return match BOUNDS[i] {
                u64::MAX => ">32 s".into(),
                b => format!("<{b} ms"),
            };
        }
    }
    "-".into()
}

/// The line: per kind, how many since the start, their mean, and under
/// which bound half, nine tenths and 99 in 100 of them were.
pub(crate) fn line() -> String {
    const NAMES: [&str; KINDS] = [
        "written to shown up to date, memory there",
        "the same after waiting for memory",
        "upload to a sharper level shown",
        "upload to a new texture shown",
        "first viewed in part to shown whole",
        "last look that found the memory away to the upload",
    ];
    let mut parts = Vec::new();
    for (k, name) in NAMES.iter().enumerate() {
        let counts: Vec<u64> = COUNTS[k].iter().map(|c| c.load(Relaxed)).collect();
        let n: u64 = counts.iter().sum();
        let mean = SUMS[k].load(Relaxed) as f64 / n.max(1) as f64;
        parts.push(format!(
            "{name}: {n}, mean {mean:.0} ms, half {}, 90% {}, 99% {}",
            under(&counts, 0.5),
            under(&counts, 0.9),
            under(&counts, 0.99)
        ));
    }
    parts.join("; ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shares_by_bucket() {
        let counts = [0, 5, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1];
        assert_eq!(under(&counts, 0.5), "<33 ms");
        assert_eq!(under(&counts, 0.9), "<100 ms");
        assert_eq!(under(&counts, 0.99), ">32 s");
        assert_eq!(under(&[0; 14], 0.5), "-");
    }

    #[test]
    fn partly_sharded_tracks_and_fast_skips_empty_shards() {
        let tex_a = 0x1000_0040usize;
        let tex_b = 0x1000_0080usize;
        let tex_c = 0x1000_00c0usize;
        // 确保测试起点干净。
        gone(tex_a);
        gone(tex_b);
        gone(tex_c);

        // 空分片下 `first == 0`、`whole`、`gone` 走零锁快跳不报错。
        viewed(tex_a, 0);
        whole(tex_b);
        gone(tex_c);

        let before = PARTLY_TOTAL.load(Relaxed);
        viewed(tex_a, 2);
        viewed(tex_a, 1); // 重复登记不重复计入总数。
        viewed(tex_b, 3);
        viewed(tex_c, 1);
        assert_eq!(PARTLY_TOTAL.load(Relaxed), before + 3);
        assert!(partly_shard(tex_a).count.load(Acquire) >= 1);

        viewed(tex_a, 0);
        whole(tex_b);
        gone(tex_c);
        assert_eq!(PARTLY_TOTAL.load(Relaxed), before);
    }
}
