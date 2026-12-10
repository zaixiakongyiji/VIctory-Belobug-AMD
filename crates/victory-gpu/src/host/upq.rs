//! What changed on the CPU's side of copies in the card's memory goes up on
//! a copy queue of its own (`VICTORY_UP_QUEUE=1`; off by default; A/B-able
//! with `VICTORY_AB=<s>,VICTORY_UP_QUEUE`).
//!
//! Without it the drawing queue copies the changed ranges from the PC's
//! memory to the card's side before a submission's lists: in a replay of
//! capture replay5, 269 copies and 76.6 MB, about 5 ms in which the drawing
//! queue does nothing else (PCIe-bound). With it the copy queue brings the
//! same bytes into a buffer of ours in the card's memory as soon as the
//! submission is prepared, while the drawing queue still runs earlier
//! submissions; the drawing queue waits for that copy (a fence) and then
//! copies from our buffer to the card's side, in the card's memory (about
//! 0.2 ms for those 76 MB), at the same place in its order as before. So
//! every list of the submission and of later ones finds the new bytes, and
//! no earlier one does: the card's side is still written only by the
//! drawing queue.
//!
//! With the sends of `send` (`VICTORY_SEND_OWN`, on by default) the bytes are
//! in the submission's own memory in the PC's: that comes up whole, in one
//! copy, and the sends (copies and pairs of offset and word) read it from our
//! buffer instead.
//!
//! The copy queue reads the CPU's side when the drawing queue would have,
//! or earlier, and never before the bytes were put there (it is sent after
//! that). Our buffer and lists belong to the submission's plan
//! (`CardPlan::up`) and come back with it when its submission has run
//! (`Host::card_done`), so they are not written again while in use.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::*;

/// Whether it is on now (`VICTORY_UP_QUEUE=1`, or its phase of `VICTORY_AB`).
pub(super) fn on() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_UP_QUEUE") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_UP_QUEUE").is_some_and(|v| v == "1"))
}

/// The most bytes one submission sends this way; more go as before.
const MOST: u64 = 512 << 20;

/// 启用 copy queue 双队列中转的最小字节门槛（256 KiB）：
/// `<= 256 KiB` 小包绕过 copy queue 录制与跨队列围栏同步，直接由绘制队列 `sync` 列表上传。
const UPQ_MIN_BYTES: u64 = 256 << 10;

/// Our buffers are made in sizes of powers of two from this on.
const LEAST: u64 = 4 << 20;

/// 判断本次上传字节量是否值得经 copy queue 双队列 bounce。
#[inline]
fn should_use_copy_queue(total: u64) -> bool {
    total > UPQ_MIN_BYTES && total <= MOST
}

/// The size of a new buffer for `total` bytes, or `None` if the one we
/// have (`have` bytes) holds them.
fn bounce_size(have: Option<u64>, total: u64) -> Option<u64> {
    if have.is_some_and(|have| have >= total) {
        return None;
    }
    Some(total.next_power_of_two().max(LEAST))
}

fn idle_slot(total: u64, capacities: impl Iterator<Item = u64>) -> Option<usize> {
    let mut smallest_fit: Option<(usize, u64)> = None;
    let mut largest: Option<(usize, u64)> = None;
    for (index, cap) in capacities.enumerate() {
        if cap >= total && smallest_fit.is_none_or(|(_, best)| cap < best) {
            smallest_fit = Some((index, cap));
        }
        if largest.is_none_or(|(_, best)| cap > best) {
            largest = Some((index, cap));
        }
    }
    smallest_fit.or(largest).map(|(index, _)| index)
}

/// One submission's: a copy list and our buffer in the card's memory.
pub(super) struct Slot {
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    bounce: Option<(ID3D12Resource, u64)>,
}

// SAFETY: free-threaded D3D12 objects, used by one submission at a time.
unsafe impl Send for Slot {}

impl Slot {
    /// Our buffer, which holds what went up.
    pub(super) fn bounce(&self) -> Option<&ID3D12Resource> {
        self.bounce.as_ref().map(|b| &b.0)
    }
}

struct Queue {
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    sent: u64,
    free: Vec<Slot>,
}

// SAFETY: as `Slot`.
unsafe impl Send for Queue {}

/// `None` inside: none could be made (then nothing goes this way).
static QUEUE: Mutex<Option<Option<Queue>>> = Mutex::new(None);

/// Since the last frame-rate line: submissions, bytes, copies sent this
/// way; submissions that went as before because they were too big or
/// something could not be made.
pub(super) static STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

fn make_queue(device: &ID3D12Device) -> Option<Queue> {
    // SAFETY: plain object creation.
    let made = unsafe {
        (|| -> windows::core::Result<Queue> {
            let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_COPY,
                Priority: D3D12_COMMAND_QUEUE_PRIORITY_HIGH.0,
                ..Default::default()
            })?;
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            Ok(Queue { queue, fence, sent: 0, free: Vec::new() })
        })()
    };
    match made {
        Ok(q) => {
            super::name(&q.queue, || "copies in the card's memory: up queue".into());
            Some(q)
        }
        Err(e) => {
            tracing::warn!(error = %e, "no copy queue for what goes up to copies in the card's memory: it goes on the drawing queue");
            None
        }
    }
}

fn make_slot(device: &ID3D12Device) -> Option<Slot> {
    // SAFETY: plain object creation.
    unsafe {
        (|| -> windows::core::Result<Slot> {
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)?;
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None)?;
            list.Close()?;
            Ok(Slot { allocator, list, bounce: None })
        })()
        .ok()
    }
}

/// One range: the card side, its offset, the CPU side, the bytes.
pub(super) type Range<'a> = (&'a ID3D12Resource, u64, &'a ID3D12Resource, u64);

/// Sends `ranges` (card side, offset, CPU side, bytes; the same offset on
/// both sides) up on the copy queue into our buffer and makes the drawing
/// queue wait for that; then `record` gets, for each range, our buffer and
/// the range's offset in it, to copy from there on the drawing queue.
/// `None`: nothing was sent (too many bytes, or nothing could be made); the
/// caller copies as before.
///
/// # Safety
/// Live buffers, the ranges lie in them; the CPU's sides hold the bytes to
/// send; `drawing` is the queue the lists that read the card sides go to.
pub(super) unsafe fn send(
    host: &super::Host,
    drawing: &ID3D12CommandQueue,
    ranges: &[Range<'_>],
    mut record: impl FnMut(usize, &ID3D12Resource, u64),
) -> Option<Slot> {
    let began = std::time::Instant::now();
    let total: u64 = ranges.iter().map(|r| r.3.next_multiple_of(256)).sum();
    if !should_use_copy_queue(total) {
        STATS[3].fetch_add(1, Relaxed);
        return None;
    }
    let mut guard = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(q) = guard.get_or_insert_with(|| make_queue(&host.device)).as_mut() else {
        STATS[3].fetch_add(1, Relaxed);
        return None;
    };
    let idle = idle_slot(total, q.free.iter().map(|slot| slot.bounce.as_ref().map_or(0, |b| b.1)));
    let Some(mut slot) = idle
        .map(|index| q.free.swap_remove(index))
        .or_else(|| make_slot(&host.device))
    else {
        STATS[3].fetch_add(1, Relaxed);
        return None;
    };
    if let Some(size) = bounce_size(slot.bounce.as_ref().map(|b| b.1), total) {
        // The slot's last submission has run, but a buffer let go goes
        // through the bury lag like every other object of ours: the device
        // losses of 2026-11-25 were memory freed too early.
        if let Some((old, _)) = slot.bounce.take() {
            super::retire_resource(old);
        }
        let Some(made) = host.uav_buffer(size) else {
            q.free.push(slot);
            STATS[3].fetch_add(1, Relaxed);
            return None;
        };
        super::name(&made, || format!("copies in the card's memory: what goes up, {} MB", size >> 20));
        slot.bounce = Some((made, size));
    }
    let (bounce, _) = slot.bounce.clone()?;
    // SAFETY: the slot's last submission has run (it came back with its
    // plan); the caller's for the buffers.
    let recorded = unsafe {
        (|| -> windows::core::Result<()> {
            slot.allocator.Reset()?;
            slot.list.Reset(&slot.allocator, None)?;
            let mut at = 0u64;
            let mut i = 0;
            while i < ranges.len() {
                let (_, offset, cpu, mut bytes) = ranges[i];
                let start_at = at;
                at += bytes.next_multiple_of(256);
                // Coalesce immediately adjacent ranges on the same CPU buffer
                // when the first range's length is already 256-byte aligned so
                // `record()` offsets into `bounce` remain exact.
                let cpu_raw = windows::core::Interface::as_raw(cpu);
                while i + 1 < ranges.len()
                    && bytes.is_multiple_of(256)
                    && windows::core::Interface::as_raw(ranges[i + 1].2) == cpu_raw
                    && ranges[i + 1].1 == offset + bytes
                {
                    i += 1;
                    let next_bytes = ranges[i].3;
                    bytes += next_bytes;
                    at += next_bytes.next_multiple_of(256);
                }
                slot.list.CopyBufferRegion(&bounce, start_at, cpu, offset, bytes);
                i += 1;
            }
            slot.list.Close()?;
            q.queue.ExecuteCommandLists(&[Some(windows::core::Interface::cast(&slot.list)?)]);
            q.sent += 1;
            q.queue.Signal(&q.fence, q.sent)?;
            Ok(())
        })()
    };
    if let Err(e) = recorded {
        // (Nothing waits for a copy that was not sent.)
        tracing::warn!(error = %e, "what goes up to copies in the card's memory could not go on the copy queue: as before");
        q.free.push(slot);
        STATS[3].fetch_add(1, Relaxed);
        return None;
    }
    let fence = q.fence.clone();
    let sent = q.sent;
    // Release `QUEUE` before waiting/recording on the drawing queue so the
    // landing thread's `give_back` does not contend with submission recording.
    drop(guard);
    // SAFETY: a fence of ours that the copy queue signals.
    {
        let _p2_dw = crate::phase2_prof::span(crate::phase2_prof::t::CB_UPQ_DRAW_WAIT);
        if let Err(e) = unsafe { drawing.Wait(&fence, sent) } {
            // The drawing queue cannot be made to wait: wait here, so that
            // what follows still finds the bytes.
            tracing::warn!(error = %e, "the drawing queue could not wait for the up queue: waited on the CPU");
            // SAFETY: as above; a null event waits until the value is reached.
            let _ = unsafe { fence.SetEventOnCompletion(sent, windows::Win32::Foundation::HANDLE::default()) };
        }
    }
    let mut at = 0u64;
    let mut total_bytes = 0u64;
    for (i, r) in ranges.iter().enumerate() {
        record(i, &bounce, at);
        total_bytes += r.3;
        at += r.3.next_multiple_of(256);
    }
    STATS[0].fetch_add(1, Relaxed);
    STATS[1].fetch_add(total_bytes, Relaxed);
    STATS[2].fetch_add(ranges.len() as u64, Relaxed);
    crate::port_cbv::TRACE_UPQ[0].fetch_add(1, Relaxed);
    crate::port_cbv::TRACE_UPQ[1].fetch_add(total_bytes, Relaxed);
    crate::port_cbv::TRACE_UPQ[2].fetch_add(ranges.len() as u64, Relaxed);
    crate::port_cbv::TRACE_US[1].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    Some(slot)
}

/// A plan's slot, back once its submission has run.
pub(super) fn give_back(slot: Slot) {
    let mut guard = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(Some(q)) = guard.as_mut() {
        q.free.push(slot);
    }
}

/// For the frame-rate line.
pub(super) fn line(frames: f64) {
    let [subs, bytes, copies, before] = [0, 1, 2, 3].map(|i| STATS[i].swap(0, Relaxed) as f64 / frames);
    if subs + before > 0.0 {
        tracing::info!(
            "copies in the card's memory brought up on a copy queue per frame (VICTORY_UP_QUEUE): {subs:.1} submissions, \
             {copies:.0} ranges, {:.1} MB; {before:.1} submissions sent up on the drawing queue (too big, or nothing to send with)",
            bytes / 1048576.0
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_buffer_is_made_only_when_the_one_we_have_is_too_small() {
        assert_eq!(bounce_size(None, 1), Some(LEAST));
        assert_eq!(bounce_size(Some(LEAST), LEAST), None);
        assert_eq!(bounce_size(Some(LEAST), LEAST + 256), Some(2 * LEAST));
        assert_eq!(bounce_size(Some(64 << 20), 5 << 20), None);
        assert_eq!(bounce_size(None, (5 << 20) + 1), Some(8 << 20));
        assert_eq!(bounce_size(None, MOST), Some(MOST));
    }

    #[test]
    fn small_and_oversized_batches_bypass_copy_queue() {
        assert!(!should_use_copy_queue(0));
        assert!(!should_use_copy_queue(256));
        assert!(!should_use_copy_queue(UPQ_MIN_BYTES));
        assert!(should_use_copy_queue(UPQ_MIN_BYTES + 256));
        assert!(should_use_copy_queue(MOST));
        assert!(!should_use_copy_queue(MOST + 256));
    }
}
