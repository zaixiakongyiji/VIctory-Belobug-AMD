//! Where the deferred real present goes among the next frame's submissions: after `ceil(f * W)` lists, aiming at half a frame.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Trigger {
    Units,
    Title,
    Idle,
    /// Shown before anything else changes (no pacing to learn from).
    Flush,
}

const ALPHA: f64 = 0.2;
const GAIN: f64 = 0.25;
const F_LEAST: f64 = 0.2;
const F_MOST: f64 = 0.8;
const DELTA_MOST: f64 = 0.2;
/// A longer interval between landings is a pause, not a frame.
const LONGEST_MS: f64 = 150.0;
/// Deferred this long, it goes at the next idle look whatever the card does.
const STALE: Duration = Duration::from_millis(120);
/// Upper bound on half-frame idle wait so transient stalls never compound into extra hold.
const IDLE_HALF_MAX: Duration = Duration::from_millis(45);
/// 当下一帧已有在飞提交（`!caught_up`）且插帧已落地时，在半周期 `T/2` 基础上叠加的小安全余量，
/// 既给临近完成的 `Units` 批次留出短窗口，又防止拖至整周期 `T` 压扁 `R -> G_next`。
const BUSY_HALF_MARGIN: Duration = Duration::from_millis(2);
const KEPT: usize = 8;

#[inline]
fn busy_half_wait(period_ms: f64) -> Duration {
    let full = Duration::from_secs_f64((period_ms / 1e3).max(0.0)).min(STALE);
    let half = Duration::from_secs_f64((period_ms / 2e3).max(0.0));
    half.saturating_add(BUSY_HALF_MARGIN)
        .min(IDLE_HALF_MAX)
        .min(full)
}

pub(crate) struct Slot {
    period_ms: Option<f64>,
    cost_ms: Option<f64>,
    delta: f64,
    /// Units submitted when the last generating list was sent.
    base: Option<u64>,
    /// Generating lists sent and not landed, by submission number.
    flying: VecDeque<u64>,
    landings: VecDeque<(u64, Instant)>,
    last_landing: Option<Instant>,
    /// 上一已配对真实帧的 `(fg, real_landed)`，用于与下一生成帧 `G_next` 落地配对计算 `R -> G_next`。
    last_real: Option<(u64, Instant)>,
    pending: Option<Pending>,
    feedback: VecDeque<Feedback>,
    stats: Stats,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Pending {
    fg: u64,
    since: Instant,
}

struct Feedback {
    fg: u64,
    /// The last submission before the real present: it lands right before it.
    after: u64,
    real: Option<Instant>,
}

#[derive(Default, Clone, Copy, Debug, PartialEq)]
pub(crate) struct Stats {
    pub(crate) units: u64,
    pub(crate) title: u64,
    pub(crate) idle: u64,
    pub(crate) flush: u64,
    pub(crate) f_sum: f64,
    pub(crate) w_sum: u64,
    pub(crate) frames: u64,
    pub(crate) gap_ms_sum: f64,
    pub(crate) gap_max_ms: f64,
    pub(crate) next_gap_ms_sum: f64,
    pub(crate) next_gap_max_ms: f64,
    pub(crate) half_ms_sum: f64,
    pub(crate) gaps: u64,
    pub(crate) next_gaps: u64,
}

impl Slot {
    pub(crate) const fn new() -> Self {
        Self {
            period_ms: None,
            cost_ms: None,
            delta: 0.0,
            base: None,
            flying: VecDeque::new(),
            landings: VecDeque::new(),
            last_landing: None,
            last_real: None,
            pending: None,
            feedback: VecDeque::new(),
            stats: Stats {
                units: 0,
                title: 0,
                idle: 0,
                flush: 0,
                f_sum: 0.0,
                w_sum: 0,
                frames: 0,
                gap_ms_sum: 0.0,
                gap_max_ms: 0.0,
                next_gap_ms_sum: 0.0,
                next_gap_max_ms: 0.0,
                half_ms_sum: 0.0,
                gaps: 0,
                next_gaps: 0,
            },
        }
    }

    pub(crate) fn fraction(&self) -> f64 {
        let aim = match self.period_ms {
            None => 0.5,
            Some(t) => {
                let rest = t - self.cost_ms.unwrap_or(0.0);
                if rest <= t / 2.0 {
                    F_MOST
                } else {
                    (t / 2.0) / rest
                }
            }
        };
        (aim + self.delta).clamp(F_LEAST, F_MOST)
    }

    /// The unit count the real frame is due at; `u64::MAX` leaves it to the title's present or the idle look.
    pub(crate) fn sent(&mut self, fg: u64, units: u64, now: Instant) -> u64 {
        let width = self.base.map(|b| units.saturating_sub(b));
        self.base = Some(units);
        self.flying.push_back(fg);
        while self.flying.len() > KEPT {
            self.flying.pop_front();
        }
        let f = self.fraction();
        self.pending = Some(Pending { fg, since: now });
        self.stats.frames += 1;
        self.stats.f_sum += f;
        match width {
            Some(w) if w > 0 => {
                self.stats.w_sum += w;
                units + (f * w as f64).ceil() as u64
            }
            _ => u64::MAX,
        }
    }

    /// After a frame without generating, the next width and landing interval would span two frames.
    pub(crate) fn broken(&mut self) {
        self.base = None;
        self.last_landing = None;
        self.last_real = None;
    }

    /// 记录上一真实帧落地到下一生成帧落地的后半程间隔 `R -> G_next`（过滤超长暂停）。
    fn record_next_gap(&mut self, real: Instant, next_fg_landed: Instant) {
        let next_gap = next_fg_landed.saturating_duration_since(real).as_secs_f64() * 1e3;
        if next_gap <= LONGEST_MS {
            self.stats.next_gap_ms_sum += next_gap;
            self.stats.next_gap_max_ms = self.stats.next_gap_max_ms.max(next_gap);
            self.stats.next_gaps += 1;
        }
    }

    /// Submissions up to `number` landed at `at`.
    pub(crate) fn landed(&mut self, number: u64, at: Instant) {
        while let Some(&fg) = self.flying.front()
            && fg <= number
        {
            self.flying.pop_front();
            if let Some((prev_fg, prev_real)) = self.last_real
                && fg > prev_fg
            {
                self.last_real = None;
                self.record_next_gap(prev_real, at);
            }
            if let Some(last) = self.last_landing {
                let ms = at.saturating_duration_since(last).as_secs_f64() * 1e3;
                if ms > 0.0 && ms <= LONGEST_MS {
                    self.period_ms = Some(match self.period_ms {
                        Some(t) => t + ALPHA * (ms - t),
                        None => ms,
                    });
                }
            }
            self.last_landing = Some(at);
            self.landings.push_back((fg, at));
            while self.landings.len() > KEPT {
                self.landings.pop_front();
            }
        }
        for fb in &mut self.feedback {
            if fb.real.is_none() && fb.after <= number {
                fb.real = Some(at);
            }
        }
        self.learn();
    }

    /// The lowest submission number a landing has to reach to matter.
    pub(crate) fn watching(&self) -> u64 {
        let fg = self.flying.front().copied();
        let after = self
            .feedback
            .iter()
            .filter(|fb| fb.real.is_none())
            .map(|fb| fb.after)
            .min();
        fg.into_iter().chain(after).min().unwrap_or(u64::MAX)
    }

    pub(crate) fn landing(&self, fg: u64) -> Option<Instant> {
        self.landings.iter().find(|l| l.0 == fg).map(|l| l.1)
    }

    pub(crate) fn idle_due(&self, now: Instant, caught_up: bool) -> bool {
        let Some(p) = self.pending else {
            return false;
        };
        if now.saturating_duration_since(p.since) >= STALE {
            return true;
        }
        if !caught_up {
            // 插帧已确认在 GPU 落地后按半周期 T/2（加小安全余量）判定到期，
            // 避免因下一帧局部提交在飞而拖至整周期 T 压扁 R -> G_next。
            if let (Some(landed), Some(t)) = (self.landing(p.fg), self.period_ms) {
                return now.saturating_duration_since(landed) >= busy_half_wait(t);
            }
            return false;
        }
        // (Its landing can be missed when it landed before it was watched for.)
        let landed = self.landing(p.fg).unwrap_or(p.since);
        let half = Duration::from_secs_f64(self.period_ms.unwrap_or(0.0) / 2e3).min(IDLE_HALF_MAX);
        now.saturating_duration_since(landed) >= half
    }

    /// 当 GPU 仍有后续提交在飞（`caught_up == false`）时，挂起真帧最迟应释放的时刻。
    pub(crate) fn overdue_deadline(&self) -> Option<Instant> {
        let p = self.pending?;
        let hard = p.since + STALE;
        if let (Some(landed), Some(t)) = (self.landing(p.fg), self.period_ms) {
            let by_half = landed + busy_half_wait(t);
            Some(hard.min(by_half))
        } else {
            Some(hard)
        }
    }

    /// 挂起真帧的目标半周期释放时刻（插帧落地后为 `G_landed + min(T/2, IDLE_HALF_MAX)`，
    /// 未落地前退回 `STALE` 兜底），供 `queue/behind` 在临近该窗口时截断合批。
    pub(crate) fn half_deadline(&self) -> Option<Instant> {
        let p = self.pending?;
        let hard = p.since + STALE;
        if let (Some(landed), Some(t)) = (self.landing(p.fg), self.period_ms) {
            let half = Duration::from_secs_f64((t / 2e3).max(0.0)).min(IDLE_HALF_MAX);
            Some(hard.min(landed + half))
        } else {
            Some(hard)
        }
    }

    pub(crate) fn presented(&mut self, trigger: Trigger, now: Instant, after: u64, finished: u64) {
        let Some(p) = self.pending.take() else {
            return;
        };
        match trigger {
            Trigger::Units => self.stats.units += 1,
            Trigger::Title => self.stats.title += 1,
            Trigger::Idle => self.stats.idle += 1,
            Trigger::Flush => {
                self.stats.flush += 1;
                self.last_real = None;
                return;
            }
        }
        self.feedback.push_back(Feedback {
            fg: p.fg,
            after,
            real: (finished >= after).then_some(now),
        });
        while self.feedback.len() > 4 {
            self.feedback.pop_front();
        }
        self.learn();
    }

    fn learn(&mut self) {
        while let Some(fb) = self.feedback.front()
            && let Some(real) = fb.real
        {
            let fg = fb.fg;
            self.feedback.pop_front();
            let (Some(landed), Some(t)) = (self.landing(fg), self.period_ms) else {
                continue;
            };
            let gap = real.saturating_duration_since(landed).as_secs_f64() * 1e3;
            self.stats.gap_ms_sum += gap;
            self.stats.gap_max_ms = self.stats.gap_max_ms.max(gap);
            self.stats.half_ms_sum += t / 2.0;
            self.stats.gaps += 1;
            let error = gap / t - 0.5;
            self.delta = (self.delta - GAIN * error).clamp(-DELTA_MOST, DELTA_MOST);
            if let Some(&(_, next_at)) = self.landings.iter().find(|&&(next_fg, _)| next_fg > fg) {
                if self.last_real.is_some_and(|(prev_fg, _)| prev_fg <= fg) {
                    self.last_real = None;
                }
                self.record_next_gap(real, next_at);
            } else {
                self.last_real = Some((fg, real));
            }
        }
    }

    pub(crate) fn cost(&mut self, ms: f64) {
        if ms.is_finite() && ms >= 0.0 {
            self.cost_ms = Some(match self.cost_ms {
                Some(c) => c + ALPHA * (ms - c),
                None => ms,
            });
        }
    }

    pub(crate) fn take_stats(&mut self) -> Stats {
        std::mem::take(&mut self.stats)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ms(n: f64) -> Duration {
        Duration::from_secs_f64(n / 1e3)
    }

    fn settled(slot: &mut Slot, t0: Instant, t: f64, frames: u64) -> Instant {
        let mut at = t0;
        for n in 0..frames {
            slot.sent(n * 10, n * 100, at);
            at += ms(t);
            slot.landed(n * 10, at);
            slot.presented(Trigger::Flush, at, n * 10, n * 10);
        }
        at
    }

    #[test]
    fn aims_at_half_a_frame_of_the_work_after_the_generating_list() {
        let mut slot = Slot::new();
        assert_eq!(slot.fraction(), 0.5, "nothing known: half");
        let t0 = Instant::now();
        settled(&mut slot, t0, 30.0, 40);
        assert!((slot.period_ms.unwrap() - 30.0).abs() < 0.01);
        // f* = (T/2) / (T - c)
        slot.cost(6.0);
        assert!((slot.fraction() - 15.0 / 24.0).abs() < 1e-9);
        slot.cost_ms = Some(20.0);
        assert_eq!(
            slot.fraction(),
            F_MOST,
            "most of the frame is ours: as late as allowed"
        );
    }

    #[test]
    fn due_after_a_share_of_the_last_frames_lists() {
        let mut slot = Slot::new();
        let t0 = Instant::now();
        assert_eq!(slot.sent(1, 100, t0), u64::MAX, "no width yet");
        slot.presented(Trigger::Title, t0, 1, 0);
        // 40 lists in the frame: due after 20 more.
        assert_eq!(slot.sent(2, 140, t0), 160);
        slot.presented(Trigger::Units, t0, 2, 0);
        // A share rounds up.
        let mut short = Slot::new();
        short.sent(1, 0, t0);
        assert_eq!(short.sent(2, 3, t0), 5);
        // A frame without generating breaks the width.
        slot.broken();
        assert_eq!(slot.sent(3, 500, t0), u64::MAX);
        assert_eq!(slot.stats.units + slot.stats.title, 2);
    }

    #[test]
    fn the_idle_look_waits_for_the_card_and_half_a_frame() {
        let mut slot = Slot::new();
        let t0 = Instant::now();
        let at = settled(&mut slot, t0, 20.0, 10);
        slot.sent(500, 1000, at);
        assert!(!slot.idle_due(at + ms(9.0), false), "unlanded fg waits on busy card");
        let landed = at + ms(20.0);
        slot.landed(500, landed);
        // 半周期 10 ms + 安全余量 2 ms = 12 ms：未到 12 ms 前不抢先释放，到达后及时放行。
        assert!(!slot.idle_due(landed + ms(11.0), false), "within busy half-frame margin");
        assert!(slot.idle_due(landed + ms(12.5), false), "past busy half-frame deadline");
        assert!(!slot.idle_due(landed + ms(9.0), true));
        assert!(slot.idle_due(landed + ms(10.5), true));
        assert!(slot.idle_due(at + STALE, false), "never held for good");
        slot.presented(Trigger::Idle, landed + ms(10.5), 500, 500);
        assert!(slot.pending.is_none());
        assert!(!slot.idle_due(landed + ms(30.0), true));
    }

    #[test]
    fn learns_from_where_the_real_frames_landed() {
        let mut slot = Slot::new();
        let t0 = Instant::now();
        let mut at = settled(&mut slot, t0, 20.0, 20);
        let start = slot.fraction();
        // Real frames land a quarter frame after the generated ones: too early.
        for n in 100..110u64 {
            slot.sent(n * 10, n * 100, at);
            at += ms(20.0);
            slot.landed(n * 10, at);
            slot.presented(Trigger::Units, at, n * 10 + 5, n * 10);
            assert_eq!(slot.watching(), n * 10 + 5);
            slot.landed(n * 10 + 5, at + ms(5.0));
            assert_eq!(slot.watching(), u64::MAX);
        }
        assert!(
            slot.fraction() > start,
            "later: {} > {start}",
            slot.fraction()
        );
        assert!(slot.fraction() <= F_MOST);
        let stats = slot.take_stats();
        assert_eq!(stats.gaps, 10);
        assert!((stats.gap_ms_sum / 10.0 - 5.0).abs() < 0.01);
        assert!((stats.half_ms_sum / 10.0 - 10.0).abs() < 0.01);
        // Real frames at the title's present: far too late, so earlier.
        let late = slot.fraction();
        for n in 200..210u64 {
            slot.sent(n * 10, n * 100, at);
            at += ms(20.0);
            slot.landed(n * 10, at);
            slot.presented(Trigger::Title, at + ms(19.0), n * 10, n * 10);
        }
        assert!(slot.fraction() < late);
        assert!(slot.fraction() >= F_LEAST);
    }

    #[test]
    fn a_pause_is_not_a_frame() {
        let mut slot = Slot::new();
        let t0 = Instant::now();
        let at = settled(&mut slot, t0, 20.0, 10);
        slot.sent(900, 9000, at);
        slot.landed(900, at + ms(2000.0));
        assert!((slot.period_ms.unwrap() - 20.0).abs() < 0.01);
        slot.sent(910, 9100, at + ms(2000.0));
        slot.landed(910, at + ms(2160.0));
        assert!(
            (slot.period_ms.unwrap() - 20.0).abs() < 0.01,
            "stalls over LONGEST_MS must not inflate period_ms"
        );
    }

    #[test]
    fn busy_card_releases_at_half_period_plus_margin_once_fg_landed() {
        let mut slot = Slot::new();
        let t0 = Instant::now();
        let at = settled(&mut slot, t0, 20.0, 10);
        slot.sent(600, 1000, at);
        // 插帧尚未落地时，不提前释放，超期与半周期截止线均回退至 STALE 兜底。
        assert!(!slot.idle_due(at + ms(30.0), false));
        assert_eq!(slot.overdue_deadline(), Some(at + STALE));
        assert_eq!(slot.half_deadline(), Some(at + STALE));
        let landed = at + ms(20.0);
        slot.landed(600, landed);
        // 落地后周期 T=20 ms -> 半周期 10 ms，在飞安全余量 2 ms -> 12 ms 释放，而非整周期 20 ms。
        assert!(!slot.idle_due(landed + ms(11.5), false));
        assert!(slot.idle_due(landed + ms(12.2), false));
        let overdue = slot.overdue_deadline().unwrap();
        assert!(overdue >= landed + ms(11.9) && overdue <= landed + ms(12.1));
        let half = slot.half_deadline().unwrap();
        assert!(half >= landed + ms(9.9) && half <= landed + ms(10.1));
    }

    #[test]
    fn idle_wait_caps_half_frame_at_idle_half_max() {
        let mut slot = Slot::new();
        let t0 = Instant::now();
        let at = settled(&mut slot, t0, 120.0, 15);
        assert!((slot.period_ms.unwrap() - 120.0).abs() < 0.1);
        slot.sent(700, 1000, at);
        let landed = at + ms(10.0);
        slot.landed(700, landed);
        // Raw half would be 60 ms, capped at IDLE_HALF_MAX (45 ms) for both idle and busy paths.
        assert!(!slot.idle_due(landed + ms(44.0), true));
        assert!(slot.idle_due(landed + ms(45.5), true));
        assert!(!slot.idle_due(landed + ms(44.0), false));
        assert!(slot.idle_due(landed + ms(45.5), false));
    }

    #[test]
    fn tracks_both_halves_g_to_r_and_r_to_next_g() {
        let mut slot = Slot::new();
        let t0 = Instant::now();
        let mut at = settled(&mut slot, t0, 20.0, 12);
        let _ = slot.take_stats();

        // 帧 1：G1 落地于 at+20，R1 落地于 at+28（G->R = 8 ms），G2 落地于 at+40（R->G_next = 12 ms）。
        slot.sent(1000, 10_000, at);
        at += ms(20.0);
        slot.landed(1000, at);
        slot.presented(Trigger::Units, at + ms(8.0), 1005, 1005);

        // 帧 2：G2 落地于 at+20，触发上一帧 R1 -> G2 配对（12 ms）；R2 与 G3 同批落地（G->R = 14 ms, R->G_next = 0 ms）。
        slot.sent(1010, 10_100, at);
        at += ms(20.0);
        slot.landed(1010, at);
        slot.presented(Trigger::Units, at, 1015, 1010);

        slot.sent(1020, 10_200, at);
        at += ms(14.0);
        slot.landed(1020, at);

        let stats = slot.take_stats();
        assert_eq!(stats.gaps, 2);
        assert!((stats.gap_ms_sum / 2.0 - 11.0).abs() < 0.05);
        assert!((stats.gap_max_ms - 14.0).abs() < 0.05);
        assert_eq!(stats.next_gaps, 2);
        assert!((stats.next_gap_ms_sum / 2.0 - 6.0).abs() < 0.05);
        assert!((stats.next_gap_max_ms - 12.0).abs() < 0.05);
    }

    #[test]
    fn broken_and_pause_do_not_pollute_r_to_next_g() {
        let mut slot = Slot::new();
        let t0 = Instant::now();
        let at = settled(&mut slot, t0, 20.0, 10);
        let _ = slot.take_stats();

        slot.sent(2000, 20_000, at);
        let g1 = at + ms(20.0);
        slot.landed(2000, g1);
        slot.presented(Trigger::Units, g1 + ms(10.0), 2005, 2005);
        // 长暂停超过 LONGEST_MS 不计入 R -> G_next。
        slot.sent(2010, 20_100, g1 + ms(20.0));
        slot.landed(2010, g1 + ms(300.0));
        let stats = slot.take_stats();
        assert_eq!(stats.gaps, 1);
        assert_eq!(stats.next_gaps, 0);

        // broken() 清除挂起的 last_real，不跨无生成帧错误配对。
        slot.sent(2020, 20_200, g1 + ms(300.0));
        let g2 = g1 + ms(320.0);
        slot.landed(2020, g2);
        slot.presented(Trigger::Units, g2 + ms(10.0), 2025, 2025);
        slot.broken();
        slot.sent(2030, 20_300, g2 + ms(20.0));
        slot.landed(2030, g2 + ms(40.0));
        let stats2 = slot.take_stats();
        assert_eq!(stats2.next_gaps, 0);
    }
}
