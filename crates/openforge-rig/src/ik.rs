//! Inverse kinematics: swinging a bone chain so its tip reaches a target.
//!
//! This is cyclic-coordinate descent (CCD): starting at the joint nearest the
//! tip and walking back up the chain, each joint turns about the world axis
//! that swings the tip toward the target, and the pass repeats until the tip
//! is close enough or the iteration budget runs out. Only rotations change, so
//! bone lengths and joint offsets are exactly preserved — the chain bends, it
//! never stretches.
//!
//! CCD has one well-known fixed point: a chain that points *straight at* the
//! target with its tip short of (or past) it can turn no joint, because every
//! joint sees the target on its own line. When a whole pass turns nothing and
//! the target is inside the chain's reach, the solver nudges the joint nearest
//! the tip a few degrees sideways and keeps going, so that bent solution is
//! found instead of reported as a stall.
//!
//! Every turn goes through [`Skeleton::set_pose_rotation`], so a bone's joint
//! limit holds it back: a joint that takes none of its requested turn counts as
//! not having moved, and the solver stops against the limits rather than
//! iterating against them.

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
/// A pass that cannot turn any joint is a fixed point, not necessarily a
/// failure: when the target is inside the chain's reach the solver nudges the
/// joint nearest the tip sideways and solves on, then (if that kick is undone)
/// the chain's root, up to [`MAX_NUDGES`] kicks — which is how a target just
/// inside reach gets its bent solution rather than a stall on the straight
/// line. A target out of reach is left alone.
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
    // The kicks that break a straight-chain fixed point, in order: the joint
    // nearest the tip bends only the last link, which is enough when the stall
    // is slightly off-axis; a chain whose shoulder still points at the target
    // slides back onto that line, so the root follows and takes every joint off
    // it. A chain of one or two bones cannot bend at all.
    let mut kicks: Vec<usize> = Vec::new();
    if chain.len() >= 3 {
        kicks.push(chain[chain.len() - 2]);
        kicks.push(chain[0]);
    }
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
            // A pass where no joint could turn is a fixed point: every joint
            // sees the target on its own line, or a joint limit is holding the
            // chain still. If the target is inside the chain's reach a bent
            // solution may exist, so kick the chain off the line and keep
            // solving; with no kicks left (or a target out of reach) there is
            // nothing to find and more passes would repeat the same answer.
            if kicks.is_empty() || !target_inside_reach(skeleton, chain, target) {
                break;
            }
            let pivot = kicks.remove(0);
            if !nudge_chain(skeleton, pivot, target)? {
                break;
            }
            error = tip_error(skeleton, tip, target);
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

/// How far one nudge turns a joint, in radians (about 3°).
const NUDGE_RADIANS: f32 = 0.05;

/// Turn `joint` about the world axis that swings the chain's tip toward
/// `target`.
///
/// Returns whether the joint actually turned; the turn itself goes through
/// [`turn_joint`].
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
    turn_joint(skeleton, joint, axis, to_tip.angle_between(to_target))
}

/// Turn a joint about a world axis by `angle` radians.
///
/// The turn is taken in world space and written back as the joint's local
/// rotation: `local' = parent_world⁻¹ · turn · parent_world · local`, which
/// leaves every other joint and every translation untouched. Returns whether
/// the joint actually turned.
fn turn_joint(
    skeleton: &mut Skeleton,
    joint: usize,
    axis: Vec3,
    angle: f32,
) -> Result<bool, RigError> {
    let axis = axis.normalize_or_zero();
    if axis == Vec3::ZERO || !angle.is_finite() || angle.abs() < 1e-6 {
        return Ok(false);
    }
    let turn = Quat::from_axis_angle(axis, angle);
    let parent_rotation = skeleton
        .bones()
        .get(joint)
        .and_then(|bone| bone.parent)
        .and_then(|parent| skeleton.world_matrix(parent).ok())
        .map(|matrix| Quat::from_mat3(&Mat3::from_mat4(matrix)))
        .unwrap_or(Quat::IDENTITY);
    let local = skeleton.pose_local(joint)?.rotation;
    let requested = (parent_rotation.inverse() * turn * parent_rotation * local).normalize();
    skeleton.set_pose_rotation(joint, requested)?;
    // A joint held back by its limit may take none of the turn; that is a
    // stalled pass, not a turn.
    let applied = skeleton.pose_local(joint)?.rotation;
    // The threshold is loose because f32 dot products of equal quaternions
    // land a hair under one; a limit that cuts less than a quarter degree is
    // no different from taking the turn.
    Ok(applied.dot(requested).abs() > 1.0 - 1e-5)
}

/// Whether `target` lies strictly inside the sphere the chain's own link
/// lengths reach — that is, whether a bent solution exists at all.
fn target_inside_reach(skeleton: &Skeleton, chain: &[usize], target: Vec3) -> bool {
    let Some(&root) = chain.first() else {
        return false;
    };
    let Ok(root_world) = skeleton.world_matrix(root) else {
        return false;
    };
    let root_position = root_world.transform_point3(Vec3::ZERO);
    let mut reach = 0.0f32;
    for pair in chain.windows(2) {
        let (Ok(a), Ok(b)) = (
            skeleton.world_matrix(pair[0]),
            skeleton.world_matrix(pair[1]),
        ) else {
            return false;
        };
        reach += a
            .transform_point3(Vec3::ZERO)
            .distance(b.transform_point3(Vec3::ZERO));
    }
    root_position.distance(target) < reach - 1e-3
}

/// Bend the chain off the straight line through the target: turn `pivot` by
/// a few degrees about an axis perpendicular to the direction it has to
/// reach.
///
/// CCD's fixed point has the tip, the target and every joint collinear, so any
/// perpendicular axis turns the tip off that line and gives the next passes
/// something to fold.
fn nudge_chain(skeleton: &mut Skeleton, pivot: usize, target: Vec3) -> Result<bool, RigError> {
    let Ok(world) = skeleton.world_matrix(pivot) else {
        return Ok(false);
    };
    let position = world.transform_point3(Vec3::ZERO);
    let to_target = target - position;
    if to_target.length_squared() < 1e-12 {
        return Ok(false);
    }
    let mut axis = to_target.cross(Vec3::Y);
    if axis.length_squared() < 1e-12 {
        axis = to_target.cross(Vec3::X);
    }
    if axis.length_squared() < 1e-12 {
        return Ok(false);
    }
    turn_joint(skeleton, pivot, axis, NUDGE_RADIANS)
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
    fn a_target_just_inside_reach_is_reached_instead_of_stalling() {
        // The classic CCD fixed point: the chain points exactly at the target
        // (straight up its own links), so every joint sees the target on its
        // own line and none can turn — yet the tip is only two units out while
        // the target sits at 1.6, inside reach. A bent solution exists; the
        // solver has to nudge the chain off the line to find it.
        let mut skeleton = chain_bones(3, 1.0);
        let target = Vec3::new(0.0, 1.6, 0.0);
        let solution = solve_ccd(
            &mut skeleton,
            &[0, 1, 2],
            target,
            IkSettings {
                tolerance: 1e-3,
                iterations: 128,
            },
        )
        .unwrap();
        assert!(
            solution.reached,
            "error {} after {} passes (the two kicks were spent)",
            solution.error, solution.iterations
        );
        let tip = joint(&skeleton, 2);
        assert!(tip.distance(target) <= 1e-3, "tip at {tip:?}");

        // The bend is real: both links are still exactly one unit long, and
        // the chain is no longer the straight line it started as.
        let root = joint(&skeleton, 0);
        let middle = joint(&skeleton, 1);
        assert!((root.distance(middle) - 1.0).abs() < 1e-4);
        assert!((middle.distance(tip) - 1.0).abs() < 1e-4);
        let first = (middle - root).normalize();
        let second = (tip - middle).normalize();
        assert!(
            first.dot(second) < 0.999,
            "the chain bent instead of staying straight: {}",
            first.dot(second)
        );

        // The same straight chain aiming at a target further out than it can
        // reach has nothing to find: it is left on the line, one unit short,
        // rather than being bent toward a point it cannot touch.
        let mut skeleton = chain_bones(3, 1.0);
        let solution = solve_ccd(
            &mut skeleton,
            &[0, 1, 2],
            Vec3::new(0.0, 3.0, 0.0),
            IkSettings::default(),
        )
        .unwrap();
        assert!(!solution.reached);
        assert!((solution.error - 1.0).abs() < 1e-3, "error {}", solution.error);
        let straight = (joint(&skeleton, 1) - joint(&skeleton, 0)).normalize();
        let still = (joint(&skeleton, 2) - joint(&skeleton, 1)).normalize();
        assert!(straight.dot(still) > 0.9999, "left straight, not nudged");
    }

    #[test]
    fn a_joint_limit_holds_the_chain_short_of_a_target_it_could_otherwise_reach() {
        use crate::bone::JointLimit;

        // The elbow may only bend ±5°. Both links still fit the target's
        // distance, but only by folding the elbow ~74°, so the solve has to
        // stop against the limit rather than turning through it.
        let mut skeleton = chain_bones(3, 1.0);
        let elbow = JointLimit::new(Vec3::Z, -5.0, 5.0);
        skeleton.set_bone_limit(1, Some(elbow)).unwrap();
        let target = Vec3::new(0.0, 1.6, 0.0);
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
        assert!(!solution.reached, "error {}", solution.error);
        assert!(
            solution.error > 0.1,
            "held well short of the target: {}",
            solution.error
        );

        let rest = Quat::IDENTITY;
        let pose = skeleton.pose_local(1).unwrap().rotation;
        let swing = elbow.swing_degrees(rest, pose);
        assert!(
            (-5.0 - 1e-3..=5.0 + 1e-3).contains(&swing),
            "elbow swung {swing}° past its ±5° limit"
        );
        // Rotations only, limits or not: the links did not stretch.
        assert!((joint(&skeleton, 0).distance(joint(&skeleton, 1)) - 1.0).abs() < 1e-4);
        assert!((joint(&skeleton, 1).distance(joint(&skeleton, 2)) - 1.0).abs() < 1e-4);

        // With a hinge wide enough to fold that far, the same solve reaches.
        let mut skeleton = chain_bones(3, 1.0);
        skeleton
            .set_bone_limit(1, Some(JointLimit::new(Vec3::Z, -90.0, 90.0)))
            .unwrap();
        let solution = solve_ccd(
            &mut skeleton,
            &[0, 1, 2],
            target,
            IkSettings::default(),
        )
        .unwrap();
        assert!(solution.reached, "error {}", solution.error);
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

