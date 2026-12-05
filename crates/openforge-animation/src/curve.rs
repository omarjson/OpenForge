//! Plotted animation channels: one scalar of a node's transform sampled over
//! time, the data a curve view draws.
//!
//! The clip stays the source of truth — this module only asks it for its
//! transforms at evenly spaced times and reads one component out of each, so a
//! curve always agrees with what playback poses. A rotation channel is not
//! read as an absolute Euler angle (which folds at ±90°/±180° and would make a
//! spin zig-zag); it is the **accumulated turn about its axis**, taking the
//! signed rotation from each sample to the next, so a full turn plots as one
//! continuous rise from 0° to 360°.

use crate::clip::Clip;
use glam::Vec3;
use openforge_core::math::Transform;
use openforge_core::NodeId;

/// One scalar channel of a node's animated transform.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CurveChannel {
    /// Position along X.
    PositionX,
    /// Position along Y.
    PositionY,
    /// Position along Z.
    PositionZ,
    /// Rotation about X, in degrees.
    RotationX,
    /// Rotation about Y, in degrees.
    RotationY,
    /// Rotation about Z, in degrees.
    RotationZ,
    /// Scale along X.
    ScaleX,
    /// Scale along Y.
    ScaleY,
    /// Scale along Z.
    ScaleZ,
}

impl CurveChannel {
    /// Every channel, in the order a picker lists them.
    pub const ALL: [CurveChannel; 9] = [
        CurveChannel::PositionX,
        CurveChannel::PositionY,
        CurveChannel::PositionZ,
        CurveChannel::RotationX,
        CurveChannel::RotationY,
        CurveChannel::RotationZ,
        CurveChannel::ScaleX,
        CurveChannel::ScaleY,
        CurveChannel::ScaleZ,
    ];

    /// The channel's short name, as a curve view labels it.
    pub fn label(self) -> &'static str {
        match self {
            CurveChannel::PositionX => "Px",
            CurveChannel::PositionY => "Py",
            CurveChannel::PositionZ => "Pz",
            CurveChannel::RotationX => "Rx",
            CurveChannel::RotationY => "Ry",
            CurveChannel::RotationZ => "Rz",
            CurveChannel::ScaleX => "Sx",
            CurveChannel::ScaleY => "Sy",
            CurveChannel::ScaleZ => "Sz",
        }
    }

    /// Whether the channel is read from the rotation (and so is an angle in
    /// degrees, unwrapped by [`plot_clip`]).
    pub fn is_rotation(self) -> bool {
        matches!(
            self,
            CurveChannel::RotationX | CurveChannel::RotationY | CurveChannel::RotationZ
        )
    }

    /// The channel's axis, or `None` for a position or scale channel.
    pub fn axis(self) -> Option<Vec3> {
        match self {
            CurveChannel::RotationX => Some(Vec3::X),
            CurveChannel::RotationY => Some(Vec3::Y),
            CurveChannel::RotationZ => Some(Vec3::Z),
            _ => None,
        }
    }

    /// The signed angle of `rotation` about the channel's axis, in degrees.
    ///
    /// A rotation that is not purely about that axis is projected onto it: the
    /// swing of its axis vector, which is what a curve view can honestly plot
    /// for a compound turn. Non-rotation channels read `0.0`.
    pub fn axis_angle(self, rotation: &glam::Quat) -> f32 {
        let Some(axis) = self.axis() else {
            return 0.0;
        };
        (2.0 * rotation.xyz().dot(axis).atan2(rotation.w)).to_degrees()
    }

    /// The signed turn, in degrees, that takes `from` to `to` about the
    /// channel's axis — always the short way round (at most 180°), which is
    /// what makes summing these steps through a spin land on 360° rather than
    /// unwinding at the half-way point. Non-rotation channels read `0.0`.
    pub fn step_angle(self, from: &glam::Quat, to: &glam::Quat) -> f32 {
        let Some(axis) = self.axis() else {
            return 0.0;
        };
        let mut delta = *to * from.inverse();
        if delta.w < 0.0 {
            delta = -delta;
        }
        (2.0 * delta.xyz().dot(axis).atan2(delta.w)).to_degrees()
    }

    /// The channel's value in `transform`.
    ///
    /// Rotation channels answer their XYZ Euler reading, which is the angle a
    /// property panel shows; [`plot_clip`] accumulates axis turns instead, for
    /// the reason its docs give.
    pub fn value(self, transform: &Transform) -> f32 {
        let pick = |v: Vec3, axis: usize| -> f32 {
            match axis {
                0 => v.x,
                1 => v.y,
                _ => v.z,
            }
        };
        let (kind, axis) = match self {
            CurveChannel::PositionX => (0, 0),
            CurveChannel::PositionY => (0, 1),
            CurveChannel::PositionZ => (0, 2),
            CurveChannel::RotationX => (1, 0),
            CurveChannel::RotationY => (1, 1),
            CurveChannel::RotationZ => (1, 2),
            CurveChannel::ScaleX => (2, 0),
            CurveChannel::ScaleY => (2, 1),
            CurveChannel::ScaleZ => (2, 2),
        };
        match kind {
            0 => pick(transform.translation, axis),
            1 => transform.euler_degrees()[axis],
            _ => pick(transform.scale, axis),
        }
    }
}

/// One plotted sample: the channel's value at a time.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct CurveSample {
    /// The time it was sampled at, in seconds.
    pub time: f64,
    /// The channel's value there.
    pub value: f32,
}

/// Sample `channel` of `node`'s animation in `clip` at `steps` evenly spaced
/// times across the `start..=end` range.
///
/// Empty when the range is not a finite, non-decreasing span, when the clip has
/// no track for `node`, or when that track holds no keys at all (there is no
/// curve to draw, rather than a flat line that would say the node is animated
/// when it is not). `steps` is clamped to at least two, so a range always has
/// both ends. Rotation channels accumulate the signed turn from sample to
/// sample, so a spin plots as one continuous rise from its start angle.
pub fn plot_clip(
    clip: &Clip,
    node: NodeId,
    channel: CurveChannel,
    start: f64,
    end: f64,
    steps: usize,
) -> Vec<CurveSample> {
    if !start.is_finite() || !end.is_finite() || end <= start {
        return Vec::new();
    }
    // The last track targeting the node wins, exactly as `Clip::sample_all`.
    let Some(track) = clip
        .tracks()
        .iter()
        .rev()
        .find(|track| track.target == Some(node))
    else {
        return Vec::new();
    };
    if track.is_empty() {
        return Vec::new();
    }

    let steps = steps.max(2);
    let span = end - start;
    let mut samples = Vec::with_capacity(steps);
    let mut rotation_value = 0.0f32;
    let mut previous_rotation: Option<glam::Quat> = None;
    for i in 0..steps {
        let time = start + span * (i as f64) / ((steps - 1) as f64);
        let Some(transform) = track.sample(time) else {
            continue;
        };
        let value = if channel.is_rotation() {
            let step = match previous_rotation {
                None => channel.axis_angle(&transform.rotation),
                Some(previous) => channel.step_angle(&previous, &transform.rotation),
            };
            rotation_value += step;
            previous_rotation = Some(transform.rotation);
            rotation_value
        } else {
            channel.value(&transform)
        };
        samples.push(CurveSample { time, value });
    }
    samples
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clip::TransformTrack;
    use crate::interpolation::Interp;
    use glam::Quat;

    fn node() -> NodeId {
        NodeId(7)
    }

    fn position_clip(interp: Interp) -> Clip {
        let mut clip = Clip::new("move");
        let mut track = TransformTrack::targeting(node());
        track.add_position_key(0.0, Vec3::ZERO, interp);
        track.add_position_key(2.0, Vec3::new(10.0, 0.0, 0.0), interp);
        clip.add_track(track);
        clip
    }

    #[test]
    fn a_linear_track_plots_a_straight_line() {
        let samples = plot_clip(
            &position_clip(Interp::Linear),
            node(),
            CurveChannel::PositionX,
            0.0,
            2.0,
            5,
        );
        assert_eq!(samples.len(), 5);
        let values: Vec<f32> = samples.iter().map(|s| s.value).collect();
        assert_eq!(values, vec![0.0, 2.5, 5.0, 7.5, 10.0]);
        let times: Vec<f64> = samples.iter().map(|s| s.time).collect();
        assert_eq!(times, vec![0.0, 0.5, 1.0, 1.5, 2.0]);
        // The other two axes are not animated and read zero throughout.
        let flat = plot_clip(
            &position_clip(Interp::Linear),
            node(),
            CurveChannel::PositionY,
            0.0,
            2.0,
            3,
        );
        assert!(flat.iter().all(|s| s.value == 0.0));
    }

    #[test]
    fn a_step_key_holds_its_value_until_the_next() {
        let samples = plot_clip(
            &position_clip(Interp::Step),
            node(),
            CurveChannel::PositionX,
            0.0,
            2.0,
            5,
        );
        let values: Vec<f32> = samples.iter().map(|s| s.value).collect();
        assert_eq!(values, vec![0.0, 0.0, 0.0, 0.0, 10.0]);
    }

    #[test]
    fn a_full_turn_plots_as_one_continuous_rise() {
        let mut clip = Clip::new("spin");
        let mut track = TransformTrack::targeting(node());
        for step in 0..=8 {
            track.add_rotation_key(
                f64::from(step) * 0.25,
                Quat::from_rotation_y(std::f32::consts::TAU * step as f32 / 8.0),
                Interp::Linear,
            );
        }
        clip.add_track(track);
        let samples = plot_clip(&clip, node(), CurveChannel::RotationY, 0.0, 2.0, 9);
        assert_eq!(samples.len(), 9);
        let first = samples.first().unwrap().value;
        let last = samples.last().unwrap().value;
        assert!((first.abs()) < 1e-3, "starts at the identity: {first}");
        assert!(
            (last - 360.0).abs() < 1e-3,
            "one full turn reads 360°, not 0: {last}"
        );
        for pair in samples.windows(2) {
            assert!(
                pair[1].value >= pair[0].value - 1e-3,
                "unwrapped, the curve never falls back: {:?}",
                pair
            );
        }
    }

    #[test]
    fn degenerate_ranges_and_unanimated_nodes_plot_nothing() {
        let clip = position_clip(Interp::Linear);
        assert!(plot_clip(&clip, NodeId(99), CurveChannel::PositionX, 0.0, 2.0, 4).is_empty());
        assert!(plot_clip(&clip, node(), CurveChannel::PositionX, 2.0, 2.0, 4).is_empty());
        assert!(plot_clip(&clip, node(), CurveChannel::PositionX, 2.0, 0.0, 4).is_empty());
        assert!(plot_clip(&clip, node(), CurveChannel::PositionX, f64::NAN, 2.0, 4).is_empty());
        // A track with no keys has no curve, even though it names the node.
        let mut empty = Clip::new("empty");
        empty.add_track(TransformTrack::targeting(node()));
        assert!(plot_clip(&empty, node(), CurveChannel::PositionX, 0.0, 1.0, 4).is_empty());
        // Fewer than two steps is raised to two, so both ends are there.
        let samples = plot_clip(&clip, node(), CurveChannel::PositionX, 0.0, 2.0, 0);
        assert_eq!(samples.len(), 2);
    }

    #[test]
    fn every_channel_reads_its_own_component() {
        let mut transform = Transform::identity();
        transform.translation = Vec3::new(1.0, 2.0, 3.0);
        transform.scale = Vec3::new(4.0, 5.0, 6.0);
        transform.set_euler_degrees([10.0, 20.0, 30.0]);
        for (channel, expected) in [
            (CurveChannel::PositionX, 1.0),
            (CurveChannel::PositionY, 2.0),
            (CurveChannel::PositionZ, 3.0),
            (CurveChannel::RotationX, 10.0),
            (CurveChannel::RotationY, 20.0),
            (CurveChannel::RotationZ, 30.0),
            (CurveChannel::ScaleX, 4.0),
            (CurveChannel::ScaleY, 5.0),
            (CurveChannel::ScaleZ, 6.0),
        ] {
            assert!(
                (channel.value(&transform) - expected).abs() < 1e-3,
                "{:?} read {}",
                channel,
                channel.value(&transform)
            );
        }
        // The nine labels are distinct, so a picker never shows two the same.
        let labels: Vec<&str> = CurveChannel::ALL.iter().map(|c| c.label()).collect();
        let unique: std::collections::BTreeSet<&str> = labels.iter().copied().collect();
        assert_eq!(unique.len(), 9);
        assert!(CurveChannel::RotationZ.is_rotation() && !CurveChannel::ScaleZ.is_rotation());
    }

    #[test]
    fn axis_turns_read_one_axis_and_never_take_the_long_way_round() {
        let quarter = Quat::from_rotation_y(90f32.to_radians());
        assert!((CurveChannel::RotationY.axis_angle(&quarter) - 90.0).abs() < 1e-3);
        assert!(CurveChannel::RotationY.axis_angle(&Quat::IDENTITY).abs() < 1e-3);
        // The first sample has nothing to be relative to, so it reads the
        // turn as it stands: 350° is 350, not the equivalent -10.
        let almost = Quat::from_rotation_y(350f32.to_radians());
        assert!((CurveChannel::RotationY.axis_angle(&almost) - 350.0).abs() < 1e-3);
        // ...but stepping from it to 10° is +20°, not -340°.
        let next = Quat::from_rotation_y(10f32.to_radians());
        assert!((CurveChannel::RotationY.step_angle(&almost, &next) - 20.0).abs() < 1e-3);
        // The same short way holds across the sign flip: 170° -> -170° is +20°.
        let a = Quat::from_rotation_y(170f32.to_radians());
        let b = Quat::from_rotation_y(-170f32.to_radians());
        assert!((CurveChannel::RotationY.step_angle(&a, &b) - 20.0).abs() < 1e-3);
        // Position and scale channels have no axis, so they contribute nothing.
        assert!(CurveChannel::PositionX.axis().is_none());
        assert_eq!(CurveChannel::ScaleY.step_angle(&quarter, &quarter), 0.0);
        assert_eq!(CurveChannel::ScaleZ.axis_angle(&quarter), 0.0);
    }
}
