//! Inverse kinematics: swinging a bone chain so its tip reaches a target.
//!
//! This is cyclic-coordinate descent (CCD): starting at the joint nearest the
//! tip and walking back up the chain, each joint turns about the world axis
//! that swings the tip toward the target, and the pass repeats until the tip
//! is close enough or the iteration budget runs out. Only rotations change, so
//! bone lengths and joint offsets are exactly preserved — the chain bends, it
//! never stretches.

use glam::{Mat3, Quat, Vec3};

use crate::error::RigError;
use crate::skeleton::Skeleton;

/// How hard [`solve_ccd`] works.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct IkSettings {
    /// Stop when the tip is this close to the target, in model units.
    pub tolerance: f32,
    /// Most passes up the chain before giving up.
    pub iterations: usize,
}

impl Default for IkSettings {
    /// A centimetre-deep tolerance and 64 passes: enough for a hand-built
    /// chain to settle, short enough to stay interactive while dragging.
    /// CCD converges linearly and a chain that has straightened out can stall
    /// a millimetre or two short of an interior target, so the default is
    /// deliberately looser than a single-millimetre solve would be.
    fn default() -> Self {
        IkSettings {
            tolerance: 1e-2,
            iterations: 64,
        }
    }
}

impl IkSettings {
    /// Clamp the settings to values the solver can honour: a finite,
    /// non-negative tolerance (at least `1e-6`) and between 1 and 256 passes.
    pub fn clamped(self) -> Self {
        let tolerance = if self.tolerance.is_finite() {
            self.tolerance.max(1e-6)
        } else {
            IkSettings::default().tolerance
        };
        IkSettings {
            tolerance,
            iterations: self.iterations.clamp(1, 256),
        }
    }
}

/// What a solve did.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct IkSolution {
    /// Passes the solver took before stopping (0 when it started on target).
    pub iterations: usize,
    /// Distance from the chain's tip to the target at the end.
    pub error: f32,
    /// Whether that distance is within the requested tolerance.
    pub reached: bool,
}

/// Rotate `chain`'s joints so its tip reaches `target`.
///
/// `chain` lists bone indices from the chain's root to its tip, all inside the
/// skeleton. Every joint may rotate; translations (and so bone lengths) are
/// left alone. A target the chain cannot reach is not an error: the solver
/// does its best and reports `reached: false` with the remaining `error`.
///
/// An empty chain changes nothing and reports an infinite error; a target
/// that is not a finite point is refused with [`RigError::InvalidTarget`], and
/// a chain index the skeleton does not hold with [`RigError::InvalidBone`].
pub fn solve_ccd(
    skeleton: &mut Skeleton,
    chain: &[usize],
    target: Vec3,
    settings: IkSettings,
) -> Result<IkSolution, RigError> {
    if !target.is_finite() {
        return Err(RigError::InvalidTarget(target));
    }
    let settings = settings.clamped();
    let count = skeleton.len();
    for &index in chain {
        if index >= count {
            return Err(RigError::InvalidBone { index, count });
        }
    }
    let Some(&tip) = chain.last() else {
        return Ok(IkSolution {
            iterations: 0,
            error: f32::INFINITY,
            reached: false,
        });
    };

    let mut error = tip_error(skeleton, tip, target);
    let mut iterations = 0;
    while iterations < settings.iterations && error > settings.tolerance {
        // From the joint nearest the tip back to the chain's root: swinging a
        // near joint moves the whole end of the chain the most.
        let mut moved = false;
        for &joint in chain.iter().rev() {
            moved |= turn_joint_toward(skeleton, joint, tip, target)?;
        }
        error = tip_error(skeleton, tip, target);
        iterations += 1;
        if !moved {
            // A pass where no joint could turn is a fixed point: the chain is
            // straight through the target (or out of reach along that line).
            // More passes would report the same answer, so stop here.
            break;
        }
    }
    Ok(IkSolution {
        iterations,
        error,
        reached: error <= settings.tolerance,
    })
}

/// The distance between a bone's joint and `target`, or infinity when the
/// bone's world matrix cannot be read.
fn tip_error(skeleton: &Skeleton, tip: usize, target: Vec3) -> f32 {
    skeleton
        .world_matrix(tip)
        .map(|matrix| matrix.transform_point3(Vec3::ZERO).distance(target))
        .unwrap_or(f32::INFINITY)
}

/// Turn `joint` about the world axis that swings the chain's tip toward
/// `target`.
///
/// The turn is taken in world space and written back as the joint's local
/// rotation: `local' = parent_world⁻¹ · turn · parent_world · local`, which
/// leaves every other joint and every translation untouched. Returns whether
/// the joint actually turned.
fn turn_joint_toward(
    skeleton: &mut Skeleton,
    joint: usize,
    tip: usize,
    target: Vec3,
) -> Result<bool, RigError> {
    let Ok(world) = skeleton.world_matrix(joint) else {
        return Ok(false);
    };
    let joint_position = world.transform_point3(Vec3::ZERO);
    let Ok(tip_world) = skeleton.world_matrix(tip) else {
        return Ok(false);
    };
    let tip_position = tip_world.transform_point3(Vec3::ZERO);
    let to_tip = tip_position - joint_position;
    let to_target = target - joint_position;
    if to_tip.length_squared() < 1e-12 || to_target.length_squared() < 1e-12 {
        return Ok(false);
    }
    let axis = to_tip.cross(to_target);
    if axis.length_squared() < 1e-12 {
        // Already pointing at the target (or exactly away from it, where there
        // is no preferred axis to turn about).
        return Ok(false);
    }
    let angle = to_tip.angle_between(to_target);
    if !angle.is_finite() || angle < 1e-6 {
        return Ok(false);
    }
    let turn = Quat::from_axis_angle(axis.normalize(), angle);

    let parent_rotation = skeleton
        .bones()
        .get(joint)
        .and_then(|bone| bone.parent)
        .and_then(|parent| skeleton.world_matrix(parent).ok())
        .map(|matrix| Quat::from_mat3(&Mat3::from_mat4(matrix)))
        .unwrap_or(Quat::IDENTITY);
    let local = skeleton.pose_local(joint)?.rotation;
    let rotated = parent_rotation.inverse() * turn * parent_rotation * local;
    skeleton.set_pose_rotation(joint, rotated.normalize())?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chain_bones(count: usize, step: f32) -> Skeleton {
        Skeleton::chain("bone", count, Vec3::new(0.0, step, 0.0))
    }

    fn joint(skeleton: &Skeleton, index: usize) -> Vec3 {
        skeleton
            .world_matrix(index)
            .unwrap()
            .transform_point3(Vec3::ZERO)
    }

    #[test]
    fn a_reachable_target_is_reached_and_the_chain_bends() {
        let mut skeleton = chain_bones(3, 1.0);
        let rest_tip = joint(&skeleton, 2);
        assert!((rest_tip - Vec3::new(0.0, 2.0, 0.0)).length() < 1e-5);

        let target = Vec3::new(1.2, 1.4, 0.0);
        let solution = solve_ccd(
            &mut skeleton,
            &[0, 1, 2],
            target,
            IkSettings {
                tolerance: 1e-2,
                iterations: 128,
            },
        )
        .unwrap();
        assert!(
            solution.reached,
            "error {} after {} passes",
            solution.error, solution.iterations
        );
        assert!(solution.error <= 1e-2);
        let tip = joint(&skeleton, 2);
        assert!((tip - target).length() <= 1e-2, "tip at {tip:?}");

        // Rotations only: every link is still exactly one unit long.
        let root = joint(&skeleton, 0);
        let middle = joint(&skeleton, 1);
        assert!((root.distance(middle) - 1.0).abs() < 1e-4);
        assert!((middle.distance(tip) - 1.0).abs() < 1e-4);
        // And the joints' local translations were not touched.
        for index in 0..3 {
            let expected = if index == 0 {
                Vec3::ZERO
            } else {
                Vec3::new(0.0, 1.0, 0.0)
            };
            let local = skeleton.pose_local(index).unwrap();
            assert!((local.translation - expected).length() < 1e-6);
        }
    }

    #[test]
    fn an_unreachable_target_is_approached_as_far_as_the_chain_goes() {
        let mut skeleton = chain_bones(3, 1.0);
        let solution = solve_ccd(
            &mut skeleton,
            &[0, 1, 2],
            Vec3::new(10.0, 0.0, 0.0),
            IkSettings {
                tolerance: 1e-3,
                iterations: 64,
            },
        )
        .unwrap();
        assert!(!solution.reached);
        // Two unit links on the +X side of the root leave eight units to go.
        assert!((solution.error - 8.0).abs() < 1e-2, "error {}", solution.error);
        let tip = joint(&skeleton, 2);
        assert!((tip.length() - 2.0).abs() < 1e-3, "stretched to the limit: {tip:?}");
        assert!(tip.x > 1.999, "pointing at the target: {tip:?}");
    }

    #[test]
    fn a_single_link_swings_to_a_target_on_its_own_sphere() {
        // One rotating joint: the tip's distance from the root can never
        // change, so a target one unit out is reachable exactly.
        let mut skeleton = chain_bones(2, 1.0);
        let target = Vec3::new(0.6, 0.8, 0.0);
        let solution =
            solve_ccd(&mut skeleton, &[0, 1], target, IkSettings::default()).unwrap();
        assert!(solution.reached, "error {}", solution.error);
        let tip = joint(&skeleton, 1);
        assert!((tip - target).length() <= 1e-3, "{tip:?}");
        // The root never moves, and neither does the link's length.
        assert!(joint(&skeleton, 0).length() < 1e-6);
        assert!((tip.length() - 1.0).abs() < 1e-4);

        // A target inside the reachable sphere is out of the chain's hands:
        // the tip stops on the sphere in its direction instead of shrinking.
        let inside = Vec3::new(0.3, 0.4, 0.0);
        let mut skeleton = chain_bones(2, 1.0);
        let solution =
            solve_ccd(&mut skeleton, &[0, 1], inside, IkSettings::default()).unwrap();
        assert!(!solution.reached);
        assert!(
            (solution.error - 0.5).abs() < 1e-2,
            "half a unit short: {}",
            solution.error
        );
        let tip = joint(&skeleton, 1);
        assert!((tip.length() - 1.0).abs() < 1e-4, "still one unit out");
        assert!(
            (tip.normalize() - inside.normalize()).length() < 1e-2,
            "pointing at the target: {tip:?}"
        );
    }

    #[test]
    fn degenerate_input_is_reported_rather_than_guessed() {
        let mut skeleton = chain_bones(2, 1.0);
        // An empty chain is nothing to solve.
        let empty = solve_ccd(&mut skeleton, &[], Vec3::ZERO, IkSettings::default()).unwrap();
        assert_eq!(empty.iterations, 0);
        assert!(!empty.reached);
        assert!(empty.error.is_infinite());

        // A target that is not a point is refused.
        let err = solve_ccd(&mut skeleton, &[0, 1], Vec3::new(f32::NAN, 0.0, 0.0), IkSettings::default())
            .unwrap_err();
        assert!(matches!(err, RigError::InvalidTarget(_)), "{err:?}");

        // An index the skeleton does not hold is reported by index.
        let err = solve_ccd(&mut skeleton, &[0, 9], Vec3::ZERO, IkSettings::default()).unwrap_err();
        assert!(matches!(err, RigError::InvalidBone { index: 9, .. }), "{err:?}");

        // A target already at the tip is a zero-pass success.
        let tip = joint(&skeleton, 1);
        let idle = solve_ccd(&mut skeleton, &[0, 1], tip, IkSettings::default()).unwrap();
        assert_eq!(idle.iterations, 0);
        assert!(idle.reached);
        assert!(idle.error <= 1e-6);

        // Bad settings are clamped rather than trusted.
        let clamped = IkSettings {
            tolerance: f32::NAN,
            iterations: 0,
        }
        .clamped();
        assert!(clamped.tolerance.is_finite() && clamped.tolerance > 0.0);
        assert_eq!(clamped.iterations, 1);
        // A rest pose is unchanged by its own settings.
        let mut still = chain_bones(3, 1.0);
        let before = joint(&still, 2);
        let _ = solve_ccd(&mut still, &[0, 1, 2], before, IkSettings::default()).unwrap();
        let after = joint(&still, 2);
        assert!((before - after).length() < 1e-5);
    }
}
