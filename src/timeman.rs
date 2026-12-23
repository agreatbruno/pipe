use crate::types::MAX_PLY;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// Shared state for a UCI ponder search. The clock budget starts only when the
/// GUI confirms the prediction with `ponderhit`; CPU work performed before
/// that point remains available through the same live search and TT.
#[derive(Default)]
pub struct PonderControl {
    state: Mutex<PonderState>,
    changed: Condvar,
}

#[derive(Default)]
struct PonderState {
    hit_at: Option<Instant>,
    stopped: bool,
}

impl PonderControl {
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns true only for the first valid ponderhit.
    pub fn hit(&self) -> bool {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.hit_at.is_some() || state.stopped {
            return false;
        }
        state.hit_at = Some(Instant::now());
        self.changed.notify_all();
        true
    }

    pub fn stop(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.stopped = true;
        self.changed.notify_all();
    }

    pub fn is_pondering(&self) -> bool {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.hit_at.is_none() && !state.stopped
    }

    fn elapsed_since_hit(&self) -> Option<Duration> {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.hit_at.map(|hit| hit.elapsed())
    }

    /// If a bounded ponder search finishes before the GUI sends ponderhit,
    /// hold the result rather than emitting bestmove too early.
    pub fn wait_for_hit_or_stop(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while state.hit_at.is_none() && !state.stopped {
            let waited = self.changed.wait(state).unwrap_or_else(|e| e.into_inner());
            state = waited;
        }
    }
}

#[derive(Clone)]
pub struct TimeLimits {
    pub start: Instant,
    pub soft_limit: Option<Duration>,
    pub hard_limit: Option<Duration>,
    pub max_depth: i32,
    pub max_nodes: Option<u64>,
    pub infinite: bool,
    /// Explicit UCI limits (`movetime`, `depth` or `nodes`) must not be cut by
    /// adaptive soft-stop or by the optional early-mate shortcut.
    pub exact_search_limit: bool,
    /// When present, time limits are frozen until this ponder receives a hit.
    pub ponder: Option<Arc<PonderControl>>,
}

impl TimeLimits {
    /// Search without a clock budget until the GUI sends `stop`. An explicit
    /// depth is a ceiling to repeat while infinite; an explicit node cap remains
    /// enforceable. `MAX_PLY - 4` is only the internal safety ceiling.
    pub fn until_stop(depth: Option<i32>, nodes: Option<u64>) -> Self {
        Self {
            start: Instant::now(),
            soft_limit: None,
            hard_limit: None,
            max_depth: depth.unwrap_or((MAX_PLY - 4) as i32),
            max_nodes: nodes,
            infinite: true,
            exact_search_limit: false,
            ponder: None,
        }
    }

    pub fn infinite() -> Self {
        Self::until_stop(None, None)
    }

    pub fn from_uci(
        my_time_ms: Option<u64>,
        my_inc_ms: u64,
        movestogo: Option<u64>,
        movetime_ms: Option<u64>,
        depth: Option<i32>,
        nodes: Option<u64>,
        infinite: bool,
        overhead_ms: u64,
    ) -> Self {
        Self::from_uci_at_ply(
            my_time_ms,
            my_inc_ms,
            movestogo,
            movetime_ms,
            depth,
            nodes,
            infinite,
            0,
            overhead_ms,
        )
    }

    /// Creates limits while accounting for the current game ply. The game-ply
    /// input lets a sudden-death clock allocate slightly more as the game
    /// progresses, without assuming that only 24 moves remain.
    pub fn from_uci_at_ply(
        my_time_ms: Option<u64>,
        my_inc_ms: u64,
        movestogo: Option<u64>,
        movetime_ms: Option<u64>,
        depth: Option<i32>,
        nodes: Option<u64>,
        infinite: bool,
        root_ply: u32,
        overhead_ms: u64,
    ) -> Self {
        let start = Instant::now();
        if infinite {
            let mut limits = Self::until_stop(depth, nodes);
            limits.start = start;
            return limits;
        }

        let exact_search_limit = movetime_ms.is_some() || depth.is_some() || nodes.is_some();
        if let Some(mt) = movetime_ms {
            // `movetime` is an explicit duration, not a clock-allocation hint.
            // Honor it exactly and do not apply MoveOverhead or adaptive soft stop.
            return Self {
                start,
                soft_limit: None,
                hard_limit: Some(Duration::from_millis(mt)),
                max_depth: depth.unwrap_or((MAX_PLY - 4) as i32),
                max_nodes: nodes,
                infinite: false,
                exact_search_limit: true,
                ponder: None,
            };
        }

        if let Some(t) = my_time_ms {
            // MoveOverhead is reserved from clock-based searches. If the
            // remaining clock is already inside that reserve, the safe budget
            // is zero; never manufacture a 1 ms allowance that exceeds it.
            let usable = t.saturating_sub(overhead_ms);
            let default_horizon = 50u64.saturating_sub(u64::from(root_ply) / 4).clamp(20, 50);
            let horizon = movestogo.unwrap_or(default_horizon).clamp(1, 60);
            // Spend only the remaining usable clock plus half of the increments
            // that may arrive before the next allocation horizon. The other half
            // is deliberately excluded so blitz budgets do not rely on time that
            // has not yet been received.
            let inc_credit =
                my_inc_ms.saturating_mul(horizon.saturating_sub(1)) / 2;
            let projected_bank = usable.saturating_add(inc_credit);
            let per_move = projected_bank / horizon;

            // A small progress adjustment lets later moves use a little more,
            // but the optimum remains based on a conservative projected bank.
            let progress_permille = 880u64 + u64::from(root_ply.min(120)) * 2;
            let optimum = (per_move.saturating_mul(progress_permille) / 1_000).max(1);

            // Keep the hard stop at or below exactly 25% of usable clock.
            // Duration division retains sub-millisecond precision, so even a
            // positive 1-3 ms usable clock has a positive cap without violating
            // the percentage invariant through integer-millisecond rounding.
            let hard_cap = Duration::from_millis(usable) / 4;
            let hard_target = Duration::from_millis(optimum.saturating_mul(3));
            let hard = hard_target.max(Duration::from_millis(30)).min(hard_cap);
            let soft = Duration::from_millis(optimum).min(hard);

            return Self {
                start,
                // Adaptive soft stopping is reserved for clock-only searches.
                // Explicit depth/nodes commands must reach their own limit.
                soft_limit: if exact_search_limit {
                    None
                } else {
                    Some(soft)
                },
                hard_limit: Some(hard),
                max_depth: depth.unwrap_or((MAX_PLY - 4) as i32),
                max_nodes: nodes,
                infinite: false,
                exact_search_limit,
                ponder: None,
            };
        }

        Self {
            start,
            soft_limit: None,
            hard_limit: None,
            max_depth: depth.unwrap_or((MAX_PLY - 4) as i32),
            max_nodes: nodes,
            infinite: false,
            exact_search_limit,
            ponder: None,
        }
    }

    pub fn with_ponder(mut self, control: Arc<PonderControl>) -> Self {
        self.ponder = Some(control);
        self
    }

    #[inline(always)]
    fn budget_elapsed(&self) -> Option<Duration> {
        match self.ponder.as_ref() {
            Some(control) => control.elapsed_since_hit(),
            None => Some(self.start.elapsed()),
        }
    }

    #[inline(always)]
    pub fn is_pondering(&self) -> bool {
        self.ponder
            .as_ref()
            .map_or(false, |control| control.is_pondering())
    }

    #[inline(always)]
    pub fn should_stop_hard(&self, nodes: u64) -> bool {
        if let Some(limit) = self.max_nodes {
            if nodes >= limit {
                return true;
            }
        }
        if let Some(hard) = self.hard_limit {
            return self
                .budget_elapsed()
                .map_or(false, |elapsed| elapsed >= hard);
        }
        false
    }

    /// Computes the dynamic soft budget. The best-move node share only reduces
    /// time after the move has remained stable; by itself, node dominance is not
    /// sufficient evidence that the root position is easy.
    #[inline]
    fn adjusted_soft_limit(
        &self,
        stability: u32,
        score_drop: i32,
        best_move_node_share_permille: u16,
    ) -> Option<Duration> {
        let soft = self.soft_limit?;
        if self.exact_search_limit {
            return None;
        }

        // A real score collapse takes precedence over stability/node-dominance
        // signals. Otherwise a stable bestmove could cancel the tactical time
        // extension we are trying to preserve.
        let factor = if score_drop > 150 {
            2.50
        } else if score_drop > 75 {
            1.75
        } else if score_drop > 45 {
            1.35
        } else if score_drop > 20 {
            1.15
        } else {
            let stable_factor = match stability {
                0 => 1.80,
                1 => 1.50,
                2 => 1.25,
                3 => 1.00,
                _ => (1.0 - f64::from(stability.saturating_sub(3).min(6)) * 0.08).max(0.52),
            };

            // Node dominance is a secondary signal and is deliberately gated
            // by several stable iterations to avoid reacting to initial ordering.
            if stability >= 2 && best_move_node_share_permille >= 850 {
                stable_factor * 0.78
            } else if stability >= 2 && best_move_node_share_permille >= 700 {
                stable_factor * 0.88
            } else {
                stable_factor
            }
        };

        let adjusted = Duration::from_secs_f64((soft.as_secs_f64() * factor).max(0.0));
        Some(self.hard_limit.map_or(adjusted, |hard| adjusted.min(hard)))
    }

    /// Adaptive stop for clock-only searches. `score_drop` is one-sided and
    /// `best_move_node_share_permille` is the winning root move's share (0..1000).
    #[inline(always)]
    pub fn should_stop_soft(
        &self,
        nodes: u64,
        stability: u32,
        score_drop: i32,
        best_move_node_share_permille: u16,
    ) -> bool {
        if let Some(limit) = self.max_nodes {
            if nodes >= limit {
                return true;
            }
        }
        let Some(adjusted) = self.adjusted_soft_limit(
            stability,
            score_drop.max(0),
            best_move_node_share_permille.min(1000),
        ) else {
            return false;
        };
        self.budget_elapsed()
            .map_or(false, |elapsed| elapsed >= adjusted)
    }

    #[inline(always)]
    pub fn elapsed_ms(&self) -> u128 {
        self.start.elapsed().as_millis()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiny_positive_clock_budget_allows_a_real_first_search_iteration() {
        let limits =
            TimeLimits::from_uci_at_ply(Some(100), 0, None, None, None, None, false, 0, 50);

        assert_eq!(limits.soft_limit, Some(Duration::from_millis(1)));
        assert_eq!(limits.hard_limit, Some(Duration::from_micros(12_500)));

        // A 100 ms clock with 50 ms overhead leaves 50 ms usable.
        // The hard budget must remain at or below 25% of usable time.
        assert!(limits.hard_limit.unwrap() <= Duration::from_millis(50) / 4);

        // With no usable time, the emergency floor must remain zero.
        let exhausted =
            TimeLimits::from_uci_at_ply(Some(40), 0, None, None, None, None, false, 0, 50);

        assert_eq!(exhausted.soft_limit, Some(Duration::ZERO));
        assert_eq!(exhausted.hard_limit, Some(Duration::ZERO));
    }


    #[test]
    fn clock_budgets_preserve_all_required_invariants() {
        for usable in 1..=2_000 {
            let limits = TimeLimits::from_uci_at_ply(
                Some(usable + 25),
                1_000,
                None,
                None,
                None,
                None,
                false,
                0,
                25,
            );
            let hard = limits.hard_limit.unwrap();
            let cap = Duration::from_millis(usable) / 4;
            assert!(hard <= cap, "usable={usable} hard={hard:?} cap={cap:?}");
            assert!(hard > Duration::ZERO, "usable={usable} must have a positive sub-ms budget");
            let soft = limits.soft_limit.unwrap();
            assert!(soft <= hard, "usable={usable} soft={soft:?} hard={hard:?}");
        }
    }

    #[test]
    fn three_plus_one_with_fifteen_seconds_left_keeps_a_bounded_budget() {
        let limits = TimeLimits::from_uci_at_ply(
            Some(15_000),
            1_000,
            None,
            None,
            None,
            None,
            false,
            0,
            50,
        );
        let hard = limits.hard_limit.unwrap();
        assert!(hard > Duration::ZERO);
        assert!(hard <= Duration::from_millis(14_950) / 4);
        assert!(limits.soft_limit.unwrap() <= hard);
        assert!(limits.soft_limit.unwrap() >= Duration::from_millis(1));
    }

    #[test]
    fn infinite_search_uses_internal_ply_ceiling_not_depth_64() {
        let limits = TimeLimits::from_uci(None, 0, None, None, None, None, true, 0);
        assert!(limits.infinite);
        assert_eq!(limits.max_depth, (MAX_PLY - 4) as i32);
        assert!(!limits.exact_search_limit);
    }

    #[test]
    fn until_stop_has_no_clock_limits_and_retains_internal_safety_ceiling() {
        let limits = TimeLimits::until_stop(None, None);
        assert!(limits.infinite);
        assert_eq!(limits.soft_limit, None);
        assert_eq!(limits.hard_limit, None);
        assert_eq!(limits.max_depth, (MAX_PLY - 4) as i32);
        assert_eq!(limits.max_nodes, None);
    }

    #[test]
    fn until_stop_preserves_explicit_depth_ceiling_and_node_cap() {
        let limits = TimeLimits::until_stop(Some(24), Some(500_000));
        assert!(limits.infinite);
        assert_eq!(limits.max_depth, 24);
        assert_eq!(limits.max_nodes, Some(500_000));
        assert_eq!(limits.hard_limit, None);
    }

    #[test]
    fn movetime_uses_the_exact_requested_duration_and_ignores_adaptive_stop() {
        let limits = TimeLimits::from_uci(None, 0, None, Some(100), None, None, false, 50);
        assert_eq!(limits.hard_limit, Some(Duration::from_millis(100)));
        assert!(limits.exact_search_limit);
        assert_eq!(limits.soft_limit, None);

        let mut long = TimeLimits::from_uci(None, 0, None, Some(180_000), None, None, false, 50);
        long.start = Instant::now() - Duration::from_millis(168_500);
        assert!(!long.should_stop_soft(0, 5, 0, 1000));
        long.start = Instant::now() - Duration::from_millis(180_001);
        assert!(long.should_stop_hard(0));
    }

    #[test]
    fn sudden_death_budget_reserves_time_for_a_longer_game() {
        let early =
            TimeLimits::from_uci_at_ply(Some(180_000), 0, None, None, None, None, false, 0, 50);
        assert_eq!(early.soft_limit, Some(Duration::from_millis(3_167)));
        assert_eq!(early.hard_limit, Some(Duration::from_millis(9_501)));

        let later =
            TimeLimits::from_uci_at_ply(Some(180_000), 0, None, None, None, None, false, 80, 50);
        assert!(later.soft_limit > early.soft_limit);
        assert!(later.hard_limit > early.hard_limit);

        let explicit_horizon =
            TimeLimits::from_uci_at_ply(Some(180_000), 0, Some(20), None, None, None, false, 0, 50);
        assert!(explicit_horizon.soft_limit > early.soft_limit);
    }

    #[test]
    fn increment_is_budgeted_without_spending_the_whole_clock_now() {
        let limits =
            TimeLimits::from_uci_at_ply(Some(601_000), 1_000, None, None, None, None, false, 0, 50);
        assert_eq!(limits.soft_limit, Some(Duration::from_millis(11_007)));
        assert_eq!(limits.hard_limit, Some(Duration::from_millis(33_021)));
    }

    #[test]
    fn explicit_depth_or_nodes_disables_adaptive_soft_stop() {
        let by_depth =
            TimeLimits::from_uci_at_ply(Some(60_000), 0, None, None, Some(18), None, false, 0, 50);
        let by_nodes = TimeLimits::from_uci_at_ply(
            Some(60_000),
            0,
            None,
            None,
            None,
            Some(100_000),
            false,
            0,
            50,
        );
        assert_eq!(by_depth.soft_limit, None);
        assert_eq!(by_nodes.soft_limit, None);
        assert!(by_depth.exact_search_limit);
        assert!(by_nodes.exact_search_limit);
    }

    #[test]
    fn large_score_drop_extends_soft_stop_but_never_hard_stop() {
        let limits = TimeLimits {
            start: Instant::now() - Duration::from_millis(100),
            soft_limit: Some(Duration::from_millis(100)),
            hard_limit: Some(Duration::from_millis(200)),
            max_depth: 20,
            max_nodes: None,
            infinite: false,
            exact_search_limit: false,
            ponder: None,
        };
        assert!(limits.should_stop_soft(0, 4, 0, 0));
        assert!(!limits.should_stop_soft(0, 4, 50, 0));

        let hard_expired = TimeLimits {
            start: Instant::now() - Duration::from_millis(201),
            ..limits
        };
        assert!(hard_expired.should_stop_soft(0, 4, 500, 0));
    }

    #[test]
    fn only_score_deterioration_extends_the_soft_budget() {
        let limits = TimeLimits {
            start: Instant::now() - Duration::from_millis(150),
            soft_limit: Some(Duration::from_millis(100)),
            hard_limit: Some(Duration::from_millis(300)),
            max_depth: 20,
            max_nodes: None,
            infinite: false,
            exact_search_limit: false,
            ponder: None,
        };
        assert!(limits.should_stop_soft(0, 4, 0, 0));
        assert!(limits.should_stop_soft(0, 4, -400, 0));
        assert!(!limits.should_stop_soft(0, 4, 423, 0));
    }

    #[test]
    fn tactical_score_drop_overrides_stability_and_node_dominance() {
        let limits = TimeLimits {
            start: Instant::now() - Duration::from_millis(200),
            soft_limit: Some(Duration::from_millis(100)),
            hard_limit: Some(Duration::from_millis(300)),
            max_depth: 20,
            max_nodes: None,
            infinite: false,
            exact_search_limit: false,
            ponder: None,
        };
        assert!(!limits.should_stop_soft(0, 9, 151, 1_000));
    }

    #[test]
    fn stable_dominant_best_move_reduces_soft_budget_gradually() {
        let limits = TimeLimits {
            start: Instant::now() - Duration::from_millis(90),
            soft_limit: Some(Duration::from_millis(100)),
            hard_limit: Some(Duration::from_millis(250)),
            max_depth: 20,
            max_nodes: None,
            infinite: false,
            exact_search_limit: false,
            ponder: None,
        };
        assert!(!limits.should_stop_soft(0, 1, 0, 950));
        assert!(limits.should_stop_soft(0, 4, 0, 950));
        assert!(
            !limits.should_stop_soft(0, 1, 0, 950),
            "node share alone must not shorten an unstable search"
        );
    }

    #[test]
    fn ponder_freezes_clock_budget_until_hit_then_starts_it() {
        let control = Arc::new(PonderControl::new());
        let mut limits =
            TimeLimits::from_uci(Some(10_000), 0, Some(10), None, None, None, false, 0)
                .with_ponder(control.clone());
        limits.start = Instant::now() - Duration::from_secs(20);
        assert!(limits.is_pondering());
        assert!(!limits.should_stop_hard(0));
        assert!(!limits.should_stop_soft(0, 9, 0, 0));

        assert!(control.hit());
        assert!(!limits.is_pondering());
        assert!(
            !control.hit(),
            "a duplicate ponderhit must not reset the clock"
        );
        assert!(!limits.should_stop_hard(0));
    }

    #[test]
    fn ponder_time_is_not_charged_before_hit_but_hard_limit_applies_after_hit() {
        let control = Arc::new(PonderControl::new());
        let limits = TimeLimits::from_uci(None, 0, None, Some(35), None, None, false, 0)
            .with_ponder(control.clone());

        std::thread::sleep(Duration::from_millis(55));
        assert!(
            !limits.should_stop_hard(0),
            "opponent time must not consume movetime"
        );
        assert!(control.hit());
        std::thread::sleep(Duration::from_millis(55));
        assert!(
            limits.should_stop_hard(0),
            "movetime must begin at ponderhit"
        );
    }

    #[test]
    fn ponder_node_limit_remains_active_before_ponderhit() {
        let control = Arc::new(PonderControl::new());
        let limits =
            TimeLimits::from_uci(Some(10_000), 0, Some(10), None, None, Some(100), false, 0)
                .with_ponder(control);
        assert!(!limits.should_stop_hard(99));
        assert!(limits.should_stop_hard(100));
    }

    #[test]
    fn ponder_wait_releases_on_hit_or_stop() {
        let control = Arc::new(PonderControl::new());
        let worker_control = control.clone();
        let join = std::thread::spawn(move || worker_control.wait_for_hit_or_stop());
        assert!(control.hit());
        join.join().unwrap();

        let stopped = Arc::new(PonderControl::new());
        let worker_stopped = stopped.clone();
        let join = std::thread::spawn(move || worker_stopped.wait_for_hit_or_stop());
        stopped.stop();
        join.join().unwrap();
    }

    #[test]
    fn clock_limits_never_exceed_remaining_usable_time() {
        let exhausted = TimeLimits::from_uci(Some(20), 0, Some(1), None, None, None, false, 2_000);
        assert_eq!(exhausted.hard_limit, Some(Duration::ZERO));
        assert_eq!(exhausted.soft_limit, Some(Duration::ZERO));
        assert!(exhausted.should_stop_hard(0));

        let normal = TimeLimits::from_uci(Some(20_000), 0, Some(1), None, None, None, false, 50);
        assert!(normal.hard_limit.unwrap() <= Duration::from_millis(19_950));
    }
}
