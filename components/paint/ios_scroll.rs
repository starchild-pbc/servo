/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

use super::native_scroll::{
    DESIRED_FRAME_TIME_MS, MINIMUM_VELOCITY_FOR_DECELERATION, ScrollDeceleration, ScrollMove,
    ScrollRelease, ScrollTracking, clamp_scroll_offset, move_scroll_tracking_using,
    scroll_release_velocity, should_track_scroll_release,
};

const DRAG_THRESHOLD: f64 = 10.0;
const DECELERATION_RATE_PER_MS: f64 = 0.998;
const SPRING_TIME_MS: f64 = 70.0;
const COAST_STOP_SPEED: f64 = 0.010;
const SPRING_STOP_SPEED: f64 = 0.001;
const RUBBER_BAND_COEFFICIENT: f64 = 0.55;
pub(super) const SNAP_DURATION_MS: f64 = 600.0;

fn tracked_scroll_offset(start_offset: f64, delta: f64, minimum: f64, height: f64) -> f64 {
    let offset = start_offset + delta;
    let edge = clamp_scroll_offset(offset, minimum);
    let excess = offset - edge;
    if excess == 0.0 {
        return offset;
    }
    edge + excess.signum()
        * height
        * (RUBBER_BAND_COEFFICIENT * excess.abs()
            / (height + RUBBER_BAND_COEFFICIENT * excess.abs()))
}

pub(super) fn move_scroll_tracking_in_viewport(
    state: ScrollTracking,
    position: f64,
    time: f64,
    viewport_height: f64,
) -> ScrollMove {
    move_scroll_tracking_using(
        state,
        position,
        time,
        |start, delta, min| tracked_scroll_offset(start, delta, min, viewport_height),
        DRAG_THRESHOLD,
        false,
    )
}

pub(super) fn end_scroll_tracking_in_viewport(
    state: ScrollTracking,
    time: f64,
    position: Option<f64>,
    viewport_height: f64,
    native_velocity: Option<f64>,
) -> ScrollRelease {
    let mut state = match position {
        Some(y) if state.dragging && y != state.last_touch_position => {
            move_scroll_tracking_in_viewport(state, y, time, viewport_height).state
        },
        _ => state,
    };
    let was_dragging = state.dragging;
    let mut velocity = match native_velocity {
        Some(speed) if was_dragging => speed,
        Some(_) => 0.0,
        None if was_dragging
            && state
                .last_move_time
                .is_some_and(|last| should_track_scroll_release(last, time)) =>
        {
            scroll_release_velocity(
                state.offset,
                state.start_time_offset,
                time - state.start_time,
            ) / DESIRED_FRAME_TIME_MS
        },
        None => 0.0,
    };
    let edge = clamp_scroll_offset(state.offset, state.min_offset);
    if native_velocity.is_some() && state.offset != edge && viewport_height > 0.0 {
        let remaining = 1.0 - (state.offset - edge).abs() / viewport_height;
        velocity *= RUBBER_BAND_COEFFICIENT * remaining * remaining;
    }
    state.tracking = false;
    state.dragging = false;
    let decelerating = if native_velocity.is_some() {
        velocity.abs() > COAST_STOP_SPEED
    } else {
        velocity.abs() > MINIMUM_VELOCITY_FOR_DECELERATION / DESIRED_FRAME_TIME_MS
    };
    ScrollRelease {
        deceleration: ScrollDeceleration {
            offset: state.offset,
            min_offset: state.min_offset,
            velocity,
            decelerating,
        },
        state,
        was_dragging,
        should_snap: !decelerating,
    }
}

fn spring(mut state: ScrollDeceleration, edge: f64, elapsed_ms: f64) -> ScrollDeceleration {
    let distance = state.offset - edge;
    let slope = state.velocity + distance / SPRING_TIME_MS;
    let decay = (-elapsed_ms / SPRING_TIME_MS).exp();
    let displacement = (distance + slope * elapsed_ms) * decay;
    state.velocity = (state.velocity - slope * elapsed_ms / SPRING_TIME_MS) * decay;
    if distance * displacement < 0.0
        || (displacement.abs() < 0.1 && state.velocity.abs() < SPRING_STOP_SPEED)
    {
        state.offset = edge;
        state.velocity = 0.0;
        state.decelerating = false;
    } else {
        state.offset = edge + displacement;
    }
    state
}

pub(super) fn advance_scroll(mut state: ScrollDeceleration, elapsed_ms: f64) -> ScrollDeceleration {
    if !state.decelerating || elapsed_ms <= 0.0 {
        return state;
    }
    let edge = clamp_scroll_offset(state.offset, state.min_offset);
    if state.offset != edge {
        return spring(state, edge, elapsed_ms);
    }
    let decay_per_ms = -DECELERATION_RATE_PER_MS.ln();
    let stop_time = (state.velocity.abs() / COAST_STOP_SPEED).ln().max(0.0) / decay_per_ms;
    let decay = (-decay_per_ms * elapsed_ms.min(stop_time)).exp();
    let offset = state.offset + state.velocity * (1.0 - decay) / decay_per_ms;
    let edge = clamp_scroll_offset(offset, state.min_offset);
    if edge != offset {
        let travel = edge - state.offset;
        let crossing_ms = -(-travel * decay_per_ms / state.velocity).ln_1p() / decay_per_ms;
        state.velocity -= decay_per_ms * travel;
        state.offset = edge;
        return spring(state, edge, (elapsed_ms - crossing_ms).max(0.0));
    }
    state.offset = offset;
    state.velocity *= decay;
    state.decelerating = elapsed_ms < stop_time;
    state
}

pub(crate) fn ease_snap_progress(elapsed_ms: f64) -> f64 {
    if elapsed_ms >= SNAP_DURATION_MS {
        return 1.0;
    }
    let t = elapsed_ms.max(0.0) / SPRING_TIME_MS;
    1.0 - (1.0 + t) * (-t).exp()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_scroll::begin_scroll_tracking;

    #[test]
    fn accelerating_flick_keeps_moving_across_tracking_boundaries() {
        let mut drag = begin_scroll_tracking(-1200.0, -6000.0, 300.0, 0.0);
        for (time, y) in [
            (25.0, 288.0),
            (105.0, 258.0),
            (165.0, 212.0),
            (210.0, 150.0),
        ] {
            drag = move_scroll_tracking_in_viewport(drag, y, time, 145.0).state;
        }
        let release = end_scroll_tracking_in_viewport(drag, 211.0, None, 320.0, None);
        assert!(release.deceleration.decelerating);
        assert!(release.deceleration.velocity < -0.5);
    }

    #[test]
    fn held_drag_keeps_rows_visible_in_a_short_viewport() {
        for direction in [-1.0, 1.0] {
            let visual = tracked_scroll_offset(0.0, direction * 430.0, 0.0, 145.0);
            assert!((85.0..100.0).contains(&(visual * direction)));
            assert!(tracked_scroll_offset(0.0, direction * 20000.0, 0.0, 145.0).abs() < 145.0);
        }
        assert_eq!(tracked_scroll_offset(-100.0, -50.0, -300.0, 145.0), -150.0);
        assert_eq!(tracked_scroll_offset(0.0, 50.0, 0.0, 0.0), 0.0);
    }

    #[test]
    fn drag_threshold_and_lift_preserve_taps_and_holds() {
        let start = begin_scroll_tracking(15.0, -500.0, 100.0, 0.0);
        let tap = move_scroll_tracking_in_viewport(start, 93.0, 5.0, 145.0);
        assert!(!tap.state.dragging);
        assert_eq!(tap.state.offset, 0.0);
        let began = move_scroll_tracking_in_viewport(tap.state, 90.0, 10.0, 145.0);
        assert!(began.began_dragging);
        assert_eq!(began.state.offset, 0.0);
        let moved = move_scroll_tracking_in_viewport(began.state, 60.0, 30.0, 145.0).state;
        assert_eq!(moved.offset, -30.0);
        assert!(
            !end_scroll_tracking_in_viewport(moved, 180.0, Some(60.0), 145.0, None)
                .deceleration
                .decelerating
        );
        let end = end_scroll_tracking_in_viewport(moved, 45.0, Some(40.0), 145.0, None);
        assert_eq!(end.state.offset, -50.0);
        assert!(end.deceleration.velocity < -0.9);
    }

    #[test]
    fn curve_uses_elapsed_time_across_frame_rates_and_a_missed_frame() {
        let initial = ScrollDeceleration {
            offset: -100.0,
            velocity: -1.4,
            min_offset: -5000.0,
            decelerating: true,
        };
        for rate in [30., 50., 60., 120.] {
            let mut state = initial;
            for _ in 0..rate as usize {
                state = advance_scroll(state, 1000.0 / rate);
            }
            assert!((state.offset - advance_scroll(initial, 1000.0).offset).abs() < 0.001);
        }
        let distance = (advance_scroll(initial, 1250.0).offset - initial.offset).abs();
        assert!((635.0..650.0).contains(&distance));
    }

    #[test]
    fn spring_finishes_at_the_edge_even_after_a_long_frame() {
        for velocity in [-3.0, 3.0] {
            let initial = ScrollDeceleration {
                offset: -50.0,
                velocity,
                min_offset: -100.0,
                decelerating: true,
            };
            let mut s = advance_scroll(initial, 55.0);
            assert!(s.offset < -100.0 || s.offset > 0.0);
            for _ in 0..100 {
                s = advance_scroll(s, 1000.0 / 120.0);
            }
            assert!(!s.decelerating);
            assert_eq!(s.offset, if velocity < 0.0 { -100.0 } else { 0.0 });
            assert_eq!(advance_scroll(initial, 4000.0).offset, s.offset);
        }
    }

    #[test]
    fn native_release_preserves_a_last_moment_reversal() {
        let mut drag = begin_scroll_tracking(-1200.0, -6000.0, 300.0, 0.0);
        for (time, y) in [
            (20., 270.),
            (75., 170.),
            (100., 155.),
            (130., 195.),
            (160., 235.),
            (160., 235.),
        ] {
            drag = move_scroll_tracking_in_viewport(drag, y, time, 145.0).state;
        }
        assert!(
            end_scroll_tracking_in_viewport(drag, 161., Some(235.), 320.0, Some(1.2))
                .deceleration
                .velocity
                > 1.0
        );
    }
    #[test]
    fn a_native_release_without_momentum_stops_after_lift() {
        let start = begin_scroll_tracking(-500.0, -1000.0, 200.0, 0.0);
        let drag = move_scroll_tracking_in_viewport(start, 160.0, 200.0, 145.0).state;
        let release = end_scroll_tracking_in_viewport(drag, 210.0, None, 145.0, Some(0.0));
        assert!(!release.deceleration.decelerating);
    }
    #[test]
    fn a_held_edge_returns_smoothly_to_rest() {
        assert_eq!(ease_snap_progress(0.0), 0.0);
        assert!((0.38..0.45).contains(&ease_snap_progress(100.0)));
        assert_eq!(ease_snap_progress(SNAP_DURATION_MS), 1.0);
    }
    #[test]
    fn projected_distance_ends_at_the_native_rest_speed() {
        let initial = ScrollDeceleration {
            offset: -1000.0,
            velocity: -0.4859,
            min_offset: -6000.0,
            decelerating: true,
        };
        let end = advance_scroll(initial, 10_000.0);
        assert!(!end.decelerating);
        assert!((initial.offset - end.offset - 237.7).abs() < 0.2);
    }
}
