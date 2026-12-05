//! The timeline's curve strip: the screen mapping for plotted animation
//! samples.
//!
//! Drawing is egui's business, but *where* a sample, a key or a click lands is
//! plain arithmetic, so it lives here where it can be tested without a frame:
//! time runs left to right across the strip's rect and a channel's value runs
//! bottom to top.

use eframe::egui::{Pos2, Rect};
use openforge_animation::curve::CurveSample;

/// The time/value box a set of samples occupies.
///
/// A flat value would divide by zero, so its box is given a unit of height
/// either side of it and the line draws through the strip's middle.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct CurveBounds {
    pub min_time: f64,
    pub max_time: f64,
    pub min_value: f32,
    pub max_value: f32,
}

/// The box `samples` occupy, or `None` when there are no samples (or none with
/// a finite value).
pub fn bounds(samples: &[CurveSample]) -> Option<CurveBounds> {
    let mut min_time = f64::INFINITY;
    let mut max_time = f64::NEG_INFINITY;
    let mut min_value = f32::INFINITY;
    let mut max_value = f32::NEG_INFINITY;
    for sample in samples {
        if !sample.time.is_finite() || !sample.value.is_finite() {
            continue;
        }
        min_time = min_time.min(sample.time);
        max_time = max_time.max(sample.time);
        min_value = min_value.min(sample.value);
        max_value = max_value.max(sample.value);
    }
    if !min_time.is_finite() || !min_value.is_finite() {
        return None;
    }
    if max_value - min_value < 1e-6 {
        let mid = min_value;
        min_value = mid - 1.0;
        max_value = mid + 1.0;
    }
    Some(CurveBounds {
        min_time,
        max_time,
        min_value,
        max_value,
    })
}

/// The strip position a sample draws at.
pub fn to_screen(rect: Rect, bounds: &CurveBounds, sample: &CurveSample) -> Pos2 {
    let x = x_at_time(rect, bounds, sample.time);
    let span = (bounds.max_value - bounds.min_value) as f64;
    let fraction = if span > f64::EPSILON {
        ((sample.value - bounds.min_value) as f64 / span).clamp(0.0, 1.0)
    } else {
        0.5
    };
    Pos2::new(x, rect.bottom() - rect.height() * fraction as f32)
}

/// The strip x a time draws at.
pub fn x_at_time(rect: Rect, bounds: &CurveBounds, time: f64) -> f32 {
    let span = bounds.max_time - bounds.min_time;
    let fraction = if span > f64::EPSILON {
        ((time - bounds.min_time) / span).clamp(0.0, 1.0)
    } else {
        0.0
    };
    rect.left() + rect.width() * fraction as f32
}

/// The time a click at `x` scrubs to, clamped to the plotted range.
pub fn time_at_x(rect: Rect, bounds: &CurveBounds, x: f32) -> f64 {
    if rect.width() <= 0.0 {
        return bounds.min_time;
    }
    let fraction = ((x - rect.left()) / rect.width()).clamp(0.0, 1.0) as f64;
    bounds.min_time + (bounds.max_time - bounds.min_time) * fraction
}

#[cfg(test)]
mod tests {
    use super::*;
    use eframe::egui::pos2;

    fn strip() -> Rect {
        Rect::from_min_max(pos2(10.0, 100.0), pos2(210.0, 180.0))
    }

    fn samples(values: &[(f64, f32)]) -> Vec<CurveSample> {
        values
            .iter()
            .map(|(time, value)| CurveSample {
                time: *time,
                value: *value,
            })
            .collect()
    }

    #[test]
    fn a_rising_curve_runs_left_to_right_and_bottom_to_top() {
        let data = samples(&[(0.0, 0.0), (1.0, 5.0), (2.0, 10.0)]);
        let bounds = bounds(&data).unwrap();
        assert_eq!(bounds.min_time, 0.0);
        assert_eq!(bounds.max_time, 2.0);
        assert_eq!(bounds.min_value, 0.0);
        assert_eq!(bounds.max_value, 10.0);
        let rect = strip();
        let start = to_screen(rect, &bounds, &data[0]);
        let middle = to_screen(rect, &bounds, &data[1]);
        let end = to_screen(rect, &bounds, &data[2]);
        assert!((start.x - rect.left()).abs() < 1e-3);
        assert!((start.y - rect.bottom()).abs() < 1e-3, "the low value sits low");
        assert!((middle.x - 110.0).abs() < 1e-3);
        assert!((middle.y - 140.0).abs() < 1e-3, "half way up a 80 px strip");
        assert!((end.x - rect.right()).abs() < 1e-3);
        assert!((end.y - rect.top()).abs() < 1e-3);
    }

    #[test]
    fn a_flat_channel_draws_through_the_middle() {
        let data = samples(&[(0.0, 3.0), (1.0, 3.0)]);
        let bounds = bounds(&data).unwrap();
        assert!(bounds.min_value < 3.0 && bounds.max_value > 3.0);
        let rect = strip();
        let y = to_screen(rect, &bounds, &data[0]).y;
        assert!((y - rect.center().y).abs() < 1e-3, "y = {y}");
    }

    #[test]
    fn clicking_on_the_strip_scrubs_to_that_time() {
        let data = samples(&[(0.0, 0.0), (2.0, 10.0)]);
        let bounds = bounds(&data).unwrap();
        let rect = strip();
        assert!((time_at_x(rect, &bounds, rect.left()) - 0.0).abs() < 1e-9);
        assert!((time_at_x(rect, &bounds, rect.center().x) - 1.0).abs() < 1e-9);
        assert!((time_at_x(rect, &bounds, rect.right()) - 2.0).abs() < 1e-9);
        // Outside the strip clamps rather than scrubbing past the clip.
        assert!((time_at_x(rect, &bounds, rect.left() - 50.0) - 0.0).abs() < 1e-9);
        assert!((time_at_x(rect, &bounds, rect.right() + 50.0) - 2.0).abs() < 1e-9);
        // And the mapping inverts: a time's own x reads back as that time.
        let x = x_at_time(rect, &bounds, 0.5);
        assert!((time_at_x(rect, &bounds, x) - 0.5).abs() < 1e-9);
    }

    #[test]
    fn an_empty_or_non_finite_plot_has_no_bounds() {
        assert!(bounds(&[]).is_none());
        assert!(bounds(&samples(&[(f64::NAN, 1.0), (0.0, f32::NAN)])).is_none());
        // One finite sample out of several still plots.
        let mut data = samples(&[(0.0, 4.0), (1.0, 2.0)]);
        data[1].value = f32::NAN;
        let bounds = bounds(&data).unwrap();
        assert!(bounds.min_value < 4.0 && bounds.max_value > 4.0);
    }
}
