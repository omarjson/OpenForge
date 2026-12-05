//! A single bone: a name, a parent link, a local (rest/bind) transform and an
//! optional hinge limit.

use glam::{Mat4, Quat, Vec3};

/// A hinge limit on a bone's pose: how far it may swing about one local axis,
/// measured from its rest (bind) rotation.
///
/// The angle is the bone's own, not the world's: `0°` is the rest pose, and
/// the limit is applied to the part of the pose rotation that turns about
/// [`axis`](Self::axis). A pose that also twists or swings about other axes
/// keeps those parts — only the limited swing is clamped.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct JointLimit {
    /// The local axis the limit is measured about (normalized on use).
    pub axis: Vec3,
    /// The most negative allowed swing, in degrees.
    pub min_degrees: f32,
    /// The most positive allowed swing, in degrees.
    pub max_degrees: f32,
}

impl JointLimit {
    /// A limit about `axis` between `min_degrees` and `max_degrees`.
    ///
    /// The values are canonicalized on construction: a non-finite angle falls
    /// back to `0`, angles are clamped to `-180..=180`, the two ends are
    /// swapped when given the wrong way round, and a zero (or non-finite) axis
    /// becomes `X` — a limit always names a real axis to measure about.
    pub fn new(axis: Vec3, min_degrees: f32, max_degrees: f32) -> Self {
        JointLimit {
            axis,
            min_degrees,
            max_degrees,
        }
        .clamped()
    }

    /// This limit with the same canonical values [`JointLimit::new`] applies.
    pub fn clamped(mut self) -> Self {
        let axis = self.axis.normalize_or_zero();
        self.axis = if axis == Vec3::ZERO { Vec3::X } else { axis };
        let angle = |value: f32| {
            if value.is_finite() {
                value.clamp(-180.0, 180.0)
            } else {
                0.0
            }
        };
        let a = angle(self.min_degrees);
        let b = angle(self.max_degrees);
        self.min_degrees = a.min(b);
        self.max_degrees = a.max(b);
        self
    }

    /// `degrees` brought inside the allowed range.
    pub fn clamp_degrees(&self, degrees: f32) -> f32 {
        let limit = self.clamped();
        degrees.clamp(limit.min_degrees, limit.max_degrees)
    }

    /// Whether `degrees` (a swing from the rest pose) is allowed.
    pub fn allows(&self, degrees: f32) -> bool {
        let limit = self.clamped();
        degrees.is_finite()
            && degrees >= limit.min_degrees - 1e-4
            && degrees <= limit.max_degrees + 1e-4
    }

    /// The signed swing `pose` makes about the limit's axis, from `rest`, in
    /// degrees. The angle an out-of-limit pose is judged and clamped by.
    pub fn swing_degrees(&self, rest: Quat, pose: Quat) -> f32 {
        let axis = self.clamped().axis;
        let relative = rest.inverse() * pose;
        let degrees = (2.0 * relative.xyz().dot(axis).atan2(relative.w)).to_degrees();
        if !degrees.is_finite() {
            return 0.0;
        }
        // Fold into -180..180: the nearest turn is the one being limited.
        (degrees + 180.0).rem_euclid(360.0) - 180.0
    }

    /// `pose` brought inside the limit, measured from `rest`.
    ///
    /// Only the swing about the axis is touched: the pose rotation is split
    /// into that swing and the rest of it, the swing is clamped, and the two
    /// are put back together, so a twist beyond the hinge survives.
    pub fn apply(&self, rest: Quat, pose: Quat) -> Quat {
        let limit = self.clamped();
        let degrees = limit.swing_degrees(rest, pose);
        let clamped = limit.clamp_degrees(degrees);
        if (clamped - degrees).abs() < 1e-4 {
            return pose;
        }
        let relative = rest.inverse() * pose;
        let swing = Quat::from_axis_angle(limit.axis, degrees.to_radians());
        let remainder = swing.inverse() * relative;
        rest * Quat::from_axis_angle(limit.axis, clamped.to_radians()) * remainder
    }
}

/// A TRS transform in the space of a bone's parent.
///
/// Stored as separate translation/rotation/scale components so poses can be
/// edited (and later interpolated) component-wise before being composed into
/// a matrix.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct LocalTransform {
    pub translation: Vec3,
    pub rotation: Quat,
    pub scale: Vec3,
}

impl LocalTransform {
    /// The identity transform.
    pub const IDENTITY: LocalTransform = LocalTransform {
        translation: Vec3::ZERO,
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
    };

    /// The identity transform.
    pub fn identity() -> Self {
        Self::IDENTITY
    }

    /// A pure translation.
    pub fn from_translation(translation: Vec3) -> Self {
        Self { translation, ..Self::IDENTITY }
    }

    /// A pure rotation.
    pub fn from_rotation(rotation: Quat) -> Self {
        Self { rotation, ..Self::IDENTITY }
    }

    /// This transform with its translation replaced (builder style).
    pub fn with_translation(mut self, translation: Vec3) -> Self {
        self.translation = translation;
        self
    }

    /// A translation, rotation and scale.
    pub fn from_scale_rotation_translation(scale: Vec3, rotation: Quat, translation: Vec3) -> Self {
        Self { translation, rotation, scale }
    }

    /// The matrix form `T * R * S` (rotation and scale applied first, in the
    /// parent bone's space).
    pub fn matrix(&self) -> Mat4 {
        Mat4::from_scale_rotation_translation(self.scale, self.rotation, self.translation)
    }

    /// Transform a point by this TRS.
    pub fn transform_point(&self, p: Vec3) -> Vec3 {
        self.matrix().transform_point3(p)
    }
}

impl Default for LocalTransform {
    fn default() -> Self {
        // Not derived: a default scale of zero would collapse the bone.
        Self::IDENTITY
    }
}

/// One bone of a [`crate::Skeleton`].
///
/// `transform` is the bone's local **rest (bind) pose** transform relative to
/// its parent; the animated pose lives on the skeleton, not on the bone.
/// `parent` is an index into the skeleton's bone list; by the skeleton's
/// invariant it is always `None` (a root) or refers to an *earlier* bone.
#[derive(Clone, PartialEq, Debug)]
pub struct Bone {
    /// Human-readable bone name (not required to be unique).
    pub name: String,
    /// Index of the parent bone, or `None` for a root.
    pub parent: Option<usize>,
    /// Local rest (bind) pose transform relative to the parent.
    pub transform: LocalTransform,
    /// The bone's hinge limit, when it has one. Every pose set through
    /// [`crate::Skeleton::set_pose_rotation`] is brought inside it, so a bone
    /// cannot be folded past its range — by the UI or by an IK solve.
    pub limit: Option<JointLimit>,
}

impl Bone {
    /// A bone at the identity local transform, unlimited.
    pub fn new(name: impl Into<String>, parent: Option<usize>) -> Self {
        Self {
            name: name.into(),
            parent,
            transform: LocalTransform::IDENTITY,
            limit: None,
        }
    }

    /// This bone with a hinge limit (builder style).
    pub fn with_limit(mut self, limit: JointLimit) -> Self {
        self.limit = Some(limit.clamped());
        self
    }

    /// A bone with a local transform relative to its parent, unlimited.
    pub fn with_transform(
        name: impl Into<String>,
        parent: Option<usize>,
        transform: LocalTransform,
    ) -> Self {
        Self {
            name: name.into(),
            parent,
            transform,
            limit: None,
        }
    }

    /// The bone's local rest (bind) pose matrix.
    pub fn local_matrix(&self) -> Mat4 {
        self.transform.matrix()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::FRAC_PI_2;

    #[test]
    fn default_bone_is_identity() {
        let b = Bone::new("root", None);
        assert_eq!(b.name, "root");
        assert_eq!(b.parent, None);
        assert_eq!(b.transform, LocalTransform::IDENTITY);
        assert_eq!(b.local_matrix(), Mat4::IDENTITY);
    }

    #[test]
    fn a_joint_limit_canonicalizes_its_range_and_axis() {
        let limit = JointLimit::new(Vec3::new(0.0, 0.0, 2.0), 45.0, -30.0);
        assert!(limit.axis.abs_diff_eq(Vec3::Z, 1e-6));
        assert_eq!((limit.min_degrees, limit.max_degrees), (-30.0, 45.0));
        assert!(limit.allows(20.0));
        assert!(!limit.allows(60.0));
        assert_eq!(limit.clamp_degrees(90.0), 45.0);
        assert_eq!(limit.clamp_degrees(-90.0), -30.0);

        // A zero axis still names one, and a nonsense angle becomes a real
        // range rather than a limit nothing can satisfy.
        let bent = JointLimit::new(Vec3::ZERO, f32::NAN, 400.0).clamped();
        assert_eq!(bent.axis, Vec3::X);
        assert_eq!((bent.min_degrees, bent.max_degrees), (0.0, 180.0));
    }

    #[test]
    fn applying_a_limit_clamps_only_the_swing_about_its_axis() {
        let limit = JointLimit::new(Vec3::Z, -20.0, 20.0);
        let rest = Quat::IDENTITY;

        // A 60° hinge about the limited axis comes back to 20°.
        let clamped = limit.apply(rest, Quat::from_rotation_z(60f32.to_radians()));
        assert!((limit.swing_degrees(rest, clamped) - 20.0).abs() < 1e-3);

        // A rotation purely about another axis has no limited swing at all.
        let twist = Quat::from_rotation_y(0.5);
        assert!(limit.apply(rest, twist).abs_diff_eq(twist, 1e-5));

        // An allowed pose is returned exactly as it was.
        let small = Quat::from_rotation_z(10f32.to_radians());
        assert_eq!(limit.apply(rest, small), small);

        // A compound pose keeps its off-axis part: only the hinge is cut.
        let mixed = Quat::from_rotation_y(0.4) * Quat::from_rotation_z(60f32.to_radians());
        let kept = limit.apply(rest, mixed);
        assert!((limit.swing_degrees(rest, kept) - 20.0).abs() < 1e-2);
        assert!(
            !kept.abs_diff_eq(Quat::from_rotation_z(20f32.to_radians()), 1e-4),
            "the off-axis part was kept"
        );
    }

    #[test]
    fn local_matrix_is_translation_times_rotation_times_scale() {
        let t = LocalTransform::from_scale_rotation_translation(
            Vec3::splat(2.0),
            Quat::from_rotation_z(FRAC_PI_2),
            Vec3::new(1.0, 0.0, 0.0),
        );
        // Scale first (X -> 2X), then rotate 90° about Z (2X -> 2Y), then
        // translate by +X.
        let p = t.transform_point(Vec3::X);
        assert!(p.abs_diff_eq(Vec3::new(1.0, 2.0, 0.0), 1e-5), "{p:?}");
    }

    #[test]
    fn from_translation_and_from_rotation_are_pure() {
        let tr = LocalTransform::from_translation(Vec3::new(0.0, 3.0, 0.0));
        assert_eq!(tr.transform_point(Vec3::ZERO), Vec3::new(0.0, 3.0, 0.0));
        let rot = LocalTransform::from_rotation(Quat::from_rotation_x(FRAC_PI_2));
        assert!(rot
            .transform_point(Vec3::Y)
            .abs_diff_eq(Vec3::new(0.0, 0.0, 1.0), 1e-5));
    }
}
