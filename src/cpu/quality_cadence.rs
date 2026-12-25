//! Pure observational schedule; never changes the update rule or policy.
pub(crate) struct Observation {
    pub round: usize,
    pub half: f64,
    pub check_s: f64,
    pub step_s: f64, // Mean training-only wall time per completed round.
}

pub(crate) struct Cadence {
    target: f64,
    interval: usize,
    adaptive_max: Option<usize>,
    next: usize,
    previous: Option<Observation>,
}

impl Cadence {
    pub(crate) fn new(target: f64, interval: usize, adaptive_max: Option<usize>) -> Self {
        debug_assert!(interval > 0);
        debug_assert!(adaptive_max.is_none_or(|gap| target > 0. && gap >= interval));
        Self {
            target,
            interval,
            adaptive_max,
            next: if adaptive_max.is_some() { 1 } else { interval },
            previous: None,
        }
    }

    pub(crate) fn profile(&self) -> &'static str {
        if self.target == 0. {
            "no-target"
        } else if self.adaptive_max.is_some() {
            "adaptive-v1"
        } else {
            "fixed-target"
        }
    }

    pub(crate) fn due(
        &self,
        round: usize,
        rounds: usize,
        elapsed_s: f64,
        step_s: f64,
        time_ms: usize,
    ) -> Option<&'static str> {
        if self.target == 0. {
            return None; // Always audited at the final frozen policy.
        }
        if self.adaptive_max.is_none() {
            return if round == rounds {
                Some("final")
            } else if round % self.interval == 0 {
                Some("interval")
            } else {
                None
            };
        }
        if round == 1 {
            return Some("initial");
        }
        if round == rounds {
            return Some("final");
        }
        if round >= self.next {
            return Some("scheduled");
        }
        // A wall budget is soft: a round or an exact check cannot be
        // interrupted. Near exhaustion audit this state, rather than wait
        // for an interval that is unlikely to complete.
        if time_ms > 0
            && elapsed_s + step_s + self.previous.as_ref().map_or(0., |p| p.check_s)
                >= time_ms as f64 / 1000.
        {
            return Some("budget");
        }
        None
    }

    pub(crate) fn observed(&mut self, now: Observation, rounds: usize) -> usize {
        let gap = match self.adaptive_max {
            None => self.interval,
            Some(_) if now.half <= 2. * self.target => 1,
            Some(_) if now.half <= 4. * self.target => self.interval.min(3),
            Some(_)
                if self
                    .previous
                    .as_ref()
                    .is_some_and(|p| now.half >= p.half || now.half < p.half / 2.) =>
            {
                self.interval.min(3)
            }
            // Do not stretch sparse checks merely because quality is poor:
            // (a) far from target, (b) checking costs meaningful wall time,
            // (c) a previous declining sample established the trend.
            Some(max)
                if now.half >= 10. * self.target
                    && now.check_s >= now.step_s * 0.5
                    && now.step_s > 0.
                    && self.previous.is_some() =>
            {
                max
            }
            Some(_) => self.interval,
        };
        self.next = if now.half <= self.target {
            now.round
        } else {
            (now.round + gap).min(rounds)
        };
        self.previous = Some(now);
        self.next
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn obs(round: usize, half: f64, check_s: f64) -> Observation {
        Observation {
            round,
            half,
            check_s,
            step_s: 1.,
        }
    }

    #[test]
    fn no_target_has_no_training_checks_fixed_target_keeps_old_rounds() {
        let fixed = Cadence::new(1., 10, None);
        let disabled = Cadence::new(0., 10, None);
        assert_eq!(disabled.profile(), "no-target");
        for i in 1..=27 {
            assert_eq!(disabled.due(i, 27, 29., 1., 10), None);
            assert_eq!(
                fixed.due(i, 27, 29., 1., 10).is_some(),
                [10, 20, 27].contains(&i)
            );
        }
    }

    #[test]
    fn adaptive_first_check_then_bounded_far_gap_if_expensive() {
        let mut c = Cadence::new(1., 10, Some(50));
        assert_eq!(c.due(1, 101, 1., 1., 0), Some("initial"));
        assert_eq!(c.observed(obs(1, 80., 5.), 101), 11);
        assert_eq!(c.observed(obs(11, 75., 0.1), 101), 21); // Cheap quality.
        assert_eq!(c.observed(obs(21, 70., 5.), 101), 71);
        for r in 22..=70 {
            assert_eq!(c.due(r, 101, r as f64, 1., 0), None);
        }
        assert_eq!(c.due(71, 101, 71., 1., 0), Some("scheduled"));
        assert_eq!(c.observed(obs(71, 60., 5.), 101), 101); // Final clamps.
    }

    #[test]
    fn nonmonotonic_steep_and_near_threshold_tighten_checks() {
        let mut c = Cadence::new(1., 10, Some(50));
        assert_eq!(c.observed(obs(1, 80., 5.), 100), 11);
        assert_eq!(c.observed(obs(11, 81., 5.), 100), 14);
        assert_eq!(c.observed(obs(14, 30., 5.), 100), 17);
        assert_eq!(c.observed(obs(17, 3., 5.), 100), 20);
        assert_eq!(c.observed(obs(20, 1.9, 5.), 100), 21);
        assert_eq!(c.due(21, 100, 80., 1., 0), Some("scheduled"));
        assert_eq!(c.observed(obs(21, 0.95, 5.), 100), 21);
    }

    #[test]
    fn wall_budget_preempts_sparse_schedule_and_round_cap_preempts_all() {
        let mut c = Cadence::new(1., 10, Some(50));
        c.observed(obs(1, 80., 5.), 90);
        c.observed(obs(11, 75., 5.), 90);
        assert_eq!(c.due(20, 90, 24., 1., 31_000), None);
        assert_eq!(c.due(21, 90, 25., 1., 31_000), Some("budget"));
        assert_eq!(c.due(90, 90, 25., 1., 31_000), Some("final"));
    }
}
