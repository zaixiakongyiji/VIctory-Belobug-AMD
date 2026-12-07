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
const KEPT: usize = 8;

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
    pub(crate) half_ms_sum: f64,
    pub(crate) gaps: u64,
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
                half_ms_sum: 0.0,
                gaps: 0,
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
    }

    /// Submissions up to `number` landed at `at`.
    pub(crate) fn landed(&mut self, number: u64, at: Instant) {
        while let Some(&fg) = self.flying.front()
            && fg <= number
        {
            self.flying.pop_front();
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
            // 插帧已确认在 GPU 落地且距落地已满一整帧周期时，不再因下一帧局部提交在飞而拖至 STALE。
            if let (Some(landed), Some(t)) = (self.landing(p.fg), self.period_ms) {
                let overdue = Duration::from_secs_f64(t / 1e3).min(STALE);
                return now.saturating_duration_since(landed) >= overdue;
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
            let by_period = landed + Duration::from_secs_f64(t / 1e3).min(STALE);
            Some(hard.min(by_period))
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
            self.stats.half_ms_sum += t / 2.0;
            self.stats.gaps += 1;
            let error = gap / t - 0.5;
            self.delta = (self.delta - GAIN * error).clamp(-DELTA_MOST, DELTA_MOST);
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
        assert!(!slot.idle_due(at + ms(9.0), false), "the card is busy");
        let landed = at + ms(20.0);
        slot.landed(500, landed);
        assert!(!slot.idle_due(landed + ms(15.0), false), "the card is busy");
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
    fn busy_card_releases_once_landed_frame_reaches_full_period() {
        let mut slot = Slot::new();
        let t0 = Instant::now();
        let at = settled(&mut slot, t0, 20.0, 10);
        slot.sent(600, 1000, at);
        assert_eq!(slot.overdue_deadline(), Some(at + STALE));
        let landed = at + ms(20.0);
        slot.landed(600, landed);
        assert!(!slot.idle_due(landed + ms(15.0), false));
        assert!(slot.idle_due(landed + ms(20.5), false));
        let due = slot.overdue_deadline().unwrap();
        assert!(due >= landed + ms(19.9) && due <= landed + ms(20.1));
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
        // Raw half would be 60 ms, capped at IDLE_HALF_MAX (45 ms).
        assert!(!slot.idle_due(landed + ms(44.0), true));
        assert!(slot.idle_due(landed + ms(45.5), true));
    }
}
