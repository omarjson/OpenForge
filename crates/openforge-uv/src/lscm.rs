//! Chart-based least-squares conformal mapping (LSCM).
//!
//! Cutting a mesh at its seams gives *charts*. A chart that has no cut at all
//! (a closed solid, for instance) is flattened as one piece. Each chart is then
//! flattened by minimising the conformal (angle) energy: every triangle asks
//! that its UV triangle be a rotated, uniformly scaled copy of itself, and the
//! least-squares fit over all of them is solved for the UV positions.
//!
//! A seam is only real if the two sides of it may land in different places, so
//! the chart's *corners* are welded into UV vertices through the edges that are
//! not cuts: the corners meeting at a seam vertex get one UV vertex per side.
//! Two chart vertices are then pinned so the system has a unique answer, and
//! every chart is fitted into its own cell of a square atlas.
//!
//! The [`UvOps`](crate::UvOps) method that calls into this module lives in the
//! crate root's single impl block.

use std::collections::{HashMap, HashSet};

use glam::{Vec2, Vec3};
use openforge_core::mesh::Mesh;

use crate::projection_basis;
use crate::unwrap::{uv_seams_from_angle, UnionFind};

/// Dihedral angle assumed when the caller passes a non-finite seam angle:
/// every crease is cut, which is the safe default for an unusable value.
const DEFAULT_SEAM_ANGLE: f32 = 0.0;

/// Relative residual the conformal solve stops at.
const SOLVE_TOLERANCE: f32 = 1e-9;

/// Cap on conjugate-gradient iterations, as a multiple of the free unknowns
/// (with a floor for tiny charts and a ceiling so a pathological chart cannot
/// spin forever).
const SOLVE_ITERATIONS_PER_UNKNOWN: usize = 40;
const SOLVE_MIN_ITERATIONS: usize = 200;
const SOLVE_MAX_ITERATIONS: usize = 8000;

/// Charts larger than this sample their boundary when picking the two pinned
/// vertices, so the O(n²) farthest-pair search stays bounded.
const PIN_SAMPLE_LIMIT: usize = 400;

/// One linearised triangle: the two conformal residuals of one triangle, as
/// `(coefficient, unknown index)` pairs over the chart's `2 * vertices`
/// unknowns (u and v interleaved), already weighted by `sqrt(area)`.
type Row = Vec<(usize, f32)>;

/// Every cut edge of the mesh: boundary edges, creases sharper than
/// `angle_deg`, non-manifold edges, and the user's marked seams.
fn cut_edges(mesh: &Mesh, angle_deg: f32) -> HashSet<(u32, u32)> {
    let angle = if angle_deg.is_finite() {
        angle_deg.max(0.0)
    } else {
        DEFAULT_SEAM_ANGLE
    };
    let n_pos = mesh.positions.len();
    let mut cuts: HashSet<(u32, u32)> =
        uv_seams_from_angle(mesh, angle).into_iter().collect();
    // The user's marked seams cut in addition to the angle threshold. Entries
    // left over from an edit are skipped here rather than rejected when they
    // are marked: only an edge that still exists can be a cut.
    for &[a, b] in &mesh.seams {
        if a != b && (a as usize) < n_pos && (b as usize) < n_pos {
            cuts.insert(if a < b { (a, b) } else { (b, a) });
        }
    }
    cuts
}

/// Faces welded across every shared edge that is not a cut: the face groups one
/// unwrap solves at a time. Charts are ordered by their smallest face index and
/// hold ascending face indices, exactly like the UV-island partition.
fn chart_faces(mesh: &Mesh, cuts: &HashSet<(u32, u32)>) -> Vec<Vec<u32>> {
    let n_faces = mesh.faces.len();
    if n_faces == 0 {
        return Vec::new();
    }
    let n_pos = mesh.positions.len();

    // Undirected position edges -> the faces using them, one entry per face.
    let mut edges: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
    for (fi, face) in mesh.faces.iter().enumerate() {
        let cs = &face.corners;
        if cs.len() < 3 {
            continue;
        }
        for i in 0..cs.len() {
            let a = cs[i].position;
            let b = cs[(i + 1) % cs.len()].position;
            if a == b || a as usize >= n_pos || b as usize >= n_pos {
                continue;
            }
            let key = if a < b { (a, b) } else { (b, a) };
            let users = edges.entry(key).or_default();
            if users.last() != Some(&(fi as u32)) {
                users.push(fi as u32);
            }
        }
    }

    // Weld every pair of faces meeting on an edge that is not a cut.
    let mut uf = UnionFind::new(n_faces);
    for (&key, users) in &edges {
        if cuts.contains(&key) {
            continue;
        }
        for i in 0..users.len() {
            for j in i + 1..users.len() {
                if users[i] != users[j] {
                    uf.union(users[i], users[j]);
                }
            }
        }
    }

    // Collect in face order: charts by smallest face, faces ascending.
    let mut root_to_chart: HashMap<u32, usize> = HashMap::new();
    let mut charts: Vec<Vec<u32>> = Vec::new();
    for fi in 0..n_faces {
        let root = uf.find(fi as u32);
        if let Some(&chart) = root_to_chart.get(&root) {
            charts[chart].push(fi as u32);
        } else {
            root_to_chart.insert(root, charts.len());
            charts.push(vec![fi as u32]);
        }
    }
    charts
}

/// Per-corner welding: where each face's corner run starts, the position each
/// corner names, and the welded UV-vertex root of each corner.
///
/// Corners meet — and share one UV — through a mesh edge that is not a cut. A
/// seam therefore splits the corners along it, which is what lets a marked cut
/// genuinely open a chart instead of pinning its two sides together.
struct Corners {
    offsets: Vec<usize>,
    roots: Vec<u32>,
}

impl Corners {
    fn build(mesh: &Mesh, cuts: &HashSet<(u32, u32)>) -> Self {
        let mut offsets = Vec::with_capacity(mesh.faces.len() + 1);
        let mut positions: Vec<u32> = Vec::new();
        for face in &mesh.faces {
            offsets.push(positions.len());
            positions.extend(face.corners.iter().map(|c| c.position));
        }
        offsets.push(positions.len());

        // Undirected edges, with the faces that use them (one entry per face).
        let n_pos = mesh.positions.len();
        let mut users: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
        for (fi, face) in mesh.faces.iter().enumerate() {
            let cs = &face.corners;
            for i in 0..cs.len() {
                let (a, b) = (cs[i].position, cs[(i + 1) % cs.len()].position);
                if a == b || a as usize >= n_pos || b as usize >= n_pos {
                    continue;
                }
                let key = if a < b { (a, b) } else { (b, a) };
                let list = users.entry(key).or_default();
                if list.last() != Some(&(fi as u32)) {
                    list.push(fi as u32);
                }
            }
        }

        let mut uf = UnionFind::new(positions.len());
        for (&key, faces) in &users {
            // A cut, or a non-manifold edge, does not weld the corners.
            if cuts.contains(&key) || faces.len() != 2 {
                continue;
            }
            let (fx, fy) = (faces[0] as usize, faces[1] as usize);
            for position in [key.0, key.1] {
                let (Some(cx), Some(cy)) = (
                    corner_at(mesh, fx, position),
                    corner_at(mesh, fy, position),
                ) else {
                    continue;
                };
                uf.union((offsets[fx] + cx) as u32, (offsets[fy] + cy) as u32);
            }
        }
        let roots = (0..positions.len() as u32).map(|i| uf.find(i)).collect();
        Self { offsets, roots }
    }

    /// The global corner index of `face`'s `corner`.
    fn corner(&self, face: usize, corner: usize) -> usize {
        self.offsets[face] + corner
    }
}

/// The first corner of `face` that names `position`.
fn corner_at(mesh: &Mesh, face: usize, position: u32) -> Option<usize> {
    mesh.faces
        .get(face)?
        .corners
        .iter()
        .position(|c| c.position == position)
}

/// A chart's UV vertices: one per welded corner group, in the order the chart
/// meets them, with the world position of each group and the map from a global
/// corner index to its local vertex.
fn chart_uv_vertices(
    mesh: &Mesh,
    chart: &[u32],
    corners: &Corners,
) -> (Vec<Vec3>, HashMap<usize, usize>) {
    let mut by_root: HashMap<u32, usize> = HashMap::new();
    let mut positions: Vec<Vec3> = Vec::new();
    let mut local_of_corner: HashMap<usize, usize> = HashMap::new();
    for &fi in chart {
        let fi = fi as usize;
        let Some(face) = mesh.faces.get(fi) else { continue };
        for ci in 0..face.corners.len() {
            let corner = corners.corner(fi, ci);
            let root = corners.roots[corner];
            let local = *by_root.entry(root).or_insert_with(|| {
                let position = mesh
                    .positions
                    .get(face.corners[ci].position as usize)
                    .copied()
                    .unwrap_or(Vec3::ZERO);
                positions.push(position);
                positions.len() - 1
            });
            local_of_corner.insert(corner, local);
        }
    }
    (positions, local_of_corner)
}

/// The two chart vertices to pin: the farthest-apart pair on the chart
/// boundary (or over every chart vertex when the chart has no boundary, as a
/// closed solid does). `None` when the chart has fewer than two vertices.
fn pin_vertices(
    mesh: &Mesh,
    faces: &[u32],
    corners: &Corners,
    positions: &[Vec3],
    local_of_corner: &HashMap<usize, usize>,
) -> Option<(usize, usize)> {
    let n = positions.len();
    if n < 2 {
        return None;
    }
    // Count, inside the chart, how many of its faces use each local edge.
    let mut counts: HashMap<(u32, u32), u32> = HashMap::new();
    for &fi in faces {
        let Some(face) = mesh.faces.get(fi as usize) else {
            continue;
        };
        let len = face.corners.len();
        for i in 0..len {
            let (Some(&a), Some(&b)) = (
                local_of_corner.get(&corners.corner(fi as usize, i)),
                local_of_corner.get(&corners.corner(fi as usize, (i + 1) % len)),
            ) else {
                continue;
            };
            if a == b {
                continue;
            }
            let (a, b) = (a as u32, b as u32);
            let key = if a < b { (a, b) } else { (b, a) };
            *counts.entry(key).or_default() += 1;
        }
    }
    let mut boundary: Vec<u32> = Vec::new();
    for (key, count) in &counts {
        if *count == 1 {
            boundary.extend([key.0, key.1]);
        }
    }
    boundary.sort_unstable();
    boundary.dedup();
    let pool: Vec<u32> = if boundary.len() >= 2 {
        boundary
    } else {
        (0..n as u32).collect()
    };

    // Deterministic sampling keeps the quadratic search bounded on big charts.
    let stride = (pool.len() / PIN_SAMPLE_LIMIT).max(1);
    let mut best: Option<(u32, u32, f32)> = None;
    for (i, &a) in pool.iter().enumerate() {
        if i % stride != 0 {
            continue;
        }
        let pa = positions[a as usize];
        for &b in pool.iter().skip(i + 1) {
            let d = (positions[b as usize] - pa).length_squared();
            if best.is_none_or(|(_, _, best_d)| d > best_d) {
                best = Some((a, b, d));
            }
        }
    }
    let (a, b, _) = best?;
    if a == b {
        return None;
    }
    Some((a as usize, b as usize))
}

/// Fan-triangulate a chart and append its conformal residuals to `rows`.
///
/// Each triangle `(i, j, k)` is measured in its own 2D frame (`i` at the
/// origin, `j` on +x). A conformal map sends that frame to a rotated, scaled
/// copy, which is the complex equation `(w_j − w_i)·z_k = (w_k − w_i)·z_j`;
/// its real and imaginary parts are the two rows. Rows are weighted by
/// `sqrt(area)` so the least-squares energy is area-weighted.
fn add_chart_rows(
    mesh: &Mesh,
    faces: &[u32],
    corners: &Corners,
    local_of_corner: &HashMap<usize, usize>,
    rows: &mut Vec<Row>,
) {
    for &fi in faces {
        let fi = fi as usize;
        let Some(face) = mesh.faces.get(fi) else {
            continue;
        };
        let positions: Option<Vec<Vec3>> = face
            .corners
            .iter()
            .map(|c| mesh.positions.get(c.position as usize).copied())
            .collect();
        let Some(positions) = positions else {
            continue;
        };
        if positions.len() < 3 {
            continue;
        }
        let Some(&li) = local_of_corner.get(&corners.corner(fi, 0)) else {
            continue;
        };
        for t in 1..positions.len() - 1 {
            let (Some(&lj), Some(&lk)) = (
                local_of_corner.get(&corners.corner(fi, t)),
                local_of_corner.get(&corners.corner(fi, t + 1)),
            ) else {
                continue;
            };
            let p = [positions[0], positions[t], positions[t + 1]];
            let e = p[1] - p[0];
            let l = e.length();
            if !(l > 1e-9) {
                continue;
            }
            let ex = e / l;
            let q = p[2] - p[0];
            let xk = q.dot(ex);
            let yk = (q - ex * xk).length();
            if !(yk > 1e-9) {
                continue;
            }
            let w = (0.5 * l * yk).sqrt();
            let (ui, vi) = (2 * li, 2 * li + 1);
            let (uj, vj) = (2 * lj, 2 * lj + 1);
            let (uk, vk) = (2 * lk, 2 * lk + 1);
            // Real part: (l − xk)·u_i + yk·v_i + xk·u_j − yk·v_j − l·u_k = 0.
            rows.push(vec![
                (ui, (l - xk) * w),
                (vi, yk * w),
                (uj, xk * w),
                (vj, -yk * w),
                (uk, -l * w),
            ]);
            // Imaginary part: −yk·u_i + (l − xk)·v_i + yk·u_j + xk·v_j − l·v_k = 0.
            rows.push(vec![
                (ui, -yk * w),
                (vi, (l - xk) * w),
                (uj, yk * w),
                (vj, xk * w),
                (vk, -l * w),
            ]);
        }
    }
}

/// Flatten one chart: solve the conformal least-squares system with two pinned
/// vertices, then fit the result into the unit square.
///
/// Falls back to a projection along the chart's average normal when the solve
/// cannot produce finite values (a degenerate chart, for instance), so a chart
/// always receives usable, in-range UVs.
fn flatten_chart(
    mesh: &Mesh,
    faces: &[u32],
    corners: &Corners,
    positions: &[Vec3],
    local_of_corner: &HashMap<usize, usize>,
) -> Vec<Vec2> {
    let n = positions.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![Vec2::ZERO];
    }
    let mut solved = solve_chart(mesh, faces, corners, positions, local_of_corner);
    if solved
        .as_ref()
        .is_none_or(|uvs| uvs.iter().any(|uv| !uv.is_finite()))
    {
        solved = Some(project_chart(mesh, faces, positions));
    }
    let mut uvs = solved.unwrap_or_else(|| vec![Vec2::ZERO; n]);
    orient_and_fit(&mut uvs);
    uvs
}

/// The conformal least-squares solve for one chart, or `None` when the chart
/// has no usable triangle or nothing to pin.
fn solve_chart(
    mesh: &Mesh,
    faces: &[u32],
    corners: &Corners,
    positions: &[Vec3],
    local_of_corner: &HashMap<usize, usize>,
) -> Option<Vec<Vec2>> {
    let mut rows: Vec<Row> = Vec::new();
    add_chart_rows(mesh, faces, corners, local_of_corner, &mut rows);
    if rows.is_empty() {
        return None;
    }
    let (ia, ib) = pin_vertices(mesh, faces, corners, positions, local_of_corner)?;

    let n = positions.len();
    let unknowns = 2 * n;
    // Pin `a` at the origin and `b` a chart-width away along +u, so the solved
    // scale is the chart's own and later fitting only normalizes it.
    let distance = (positions[ib] - positions[ia]).length().max(1e-3);
    let pinned = [
        (2 * ia, 0.0f32),
        (2 * ia + 1, 0.0),
        (2 * ib, distance),
        (2 * ib + 1, 0.0),
    ];

    // Free-unknown numbering; pinned entries keep their values in `fixed`.
    let mut fixed = vec![0.0f32; unknowns];
    let mut free = vec![usize::MAX; unknowns];
    for &(index, value) in &pinned {
        fixed[index] = value;
    }
    let mut free_count = 0usize;
    for (index, slot) in free.iter_mut().enumerate() {
        if pinned.iter().any(|&(i, _)| i == index) {
            continue;
        }
        *slot = free_count;
        free_count += 1;
    }
    if free_count == 0 {
        return None;
    }

    // AᵀA·x, projected onto the free unknowns.
    let gradient = |x: &[f32]| -> Vec<f32> {
        let mut full = vec![0.0f32; unknowns];
        for row in &rows {
            let mut sum = 0.0;
            for &(index, coeff) in row {
                sum += coeff * x[index];
            }
            for &(index, coeff) in row {
                full[index] += coeff * sum;
            }
        }
        let mut out = vec![0.0f32; free_count];
        for (index, &slot) in free.iter().enumerate() {
            if slot != usize::MAX {
                out[slot] = full[index];
            }
        }
        out
    };
    // H = A_freeᵀ·A_free: the pinned columns are held at zero, so this is the
    // operator of the reduced system whose unknowns are `y`.
    let apply = |y: &[f32]| -> Vec<f32> {
        let mut x = vec![0.0f32; unknowns];
        for (index, &slot) in free.iter().enumerate() {
            if slot != usize::MAX {
                x[index] = y[slot];
            }
        }
        gradient(&x)
    };

    // Jacobi preconditioner: each row's squared coefficient per free entry.
    let mut diag = vec![0.0f32; free_count];
    for row in &rows {
        for &(index, coeff) in row {
            let slot = free[index];
            if slot != usize::MAX {
                diag[slot] += coeff * coeff;
            }
        }
    }
    for d in &mut diag {
        if *d > 0.0 {
            *d = 1.0 / *d;
        } else {
            *d = 1.0;
        }
    }

    // Solve H·y = −A_freeᵀ·A·x_pinned: the pinned offsets are the only
    // right-hand side.
    let mut r = gradient(&fixed).into_iter().map(|v| -v).collect::<Vec<f32>>();
    let mut z: Vec<f32> = r.iter().zip(&diag).map(|(v, d)| v * d).collect();
    let mut p = z.clone();
    let mut rz: f32 = r.iter().zip(&z).map(|(a, b)| a * b).sum();
    let mut x = vec![0.0f32; free_count];
    let start = r.iter().map(|v| v * v).sum::<f32>().sqrt();
    let target = SOLVE_TOLERANCE * start.max(1.0);
    let max_iter = (free_count * SOLVE_ITERATIONS_PER_UNKNOWN)
        .clamp(SOLVE_MIN_ITERATIONS, SOLVE_MAX_ITERATIONS);

    for _ in 0..max_iter {
        let norm = r.iter().map(|v| v * v).sum::<f32>().sqrt();
        if norm <= target {
            break;
        }
        let ap = apply(&p);
        let denom: f32 = p.iter().zip(&ap).map(|(a, b)| a * b).sum();
        if !(denom > 0.0) {
            break;
        }
        let alpha = rz / denom;
        for i in 0..free_count {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        z = r.iter().zip(&diag).map(|(v, d)| v * d).collect();
        let rz_new: f32 = r.iter().zip(&z).map(|(a, b)| a * b).sum();
        if !rz_new.is_finite() || rz == 0.0 {
            break;
        }
        let beta = rz_new / rz;
        rz = rz_new;
        for i in 0..free_count {
            p[i] = z[i] + beta * p[i];
        }
    }

    let mut full = fixed;
    for (index, &slot) in free.iter().enumerate() {
        if slot != usize::MAX {
            full[index] = x[slot];
        }
    }
    Some((0..n).map(|i| Vec2::new(full[2 * i], full[2 * i + 1])).collect())
}

/// Last-resort flattening: project the chart's vertices onto the plane of its
/// area-weighted average normal. Angle-distorting, but always finite.
fn project_chart(mesh: &Mesh, faces: &[u32], positions: &[Vec3]) -> Vec<Vec2> {
    let mut normal = Vec3::ZERO;
    for &fi in faces {
        if let Some(n) = crate::face_normal_opt(mesh, fi as usize) {
            normal += n;
        }
    }
    let (_, u, v) = projection_basis(normal);
    positions
        .iter()
        .map(|p| Vec2::new(p.dot(u), p.dot(v)))
        .collect()
}

/// Give a chart a consistent orientation (mirror it when its UV faces come
/// out wound the other way) and fit it into the unit square, preserving its
/// aspect ratio.
fn orient_and_fit(uvs: &mut [Vec2]) {
    if uvs.len() < 3 {
        for uv in uvs.iter_mut() {
            *uv = Vec2::ZERO;
        }
        return;
    }
    // Sum of the fan-ordered corner areas; sign says which way it is wound.
    let mut area = 0.0f32;
    for i in 1..uvs.len() - 1 {
        let (a, b, c) = (uvs[0], uvs[i], uvs[i + 1]);
        // This is only a consistent orientation probe, not a real triangulation.
        area += (b - a).perp_dot(c - a);
    }
    if area.is_sign_negative() {
        for uv in uvs.iter_mut() {
            uv.x = -uv.x;
        }
    }
    let (mut min, mut max) = (uvs[0], uvs[0]);
    for uv in uvs.iter() {
        min = min.min(*uv);
        max = max.max(*uv);
    }
    let span = max - min;
    if !span.is_finite() || (span.x <= 1e-9 && span.y <= 1e-9) {
        for uv in uvs.iter_mut() {
            *uv = Vec2::ZERO;
        }
        return;
    }
    let scale = 1.0 / span.x.max(span.y);
    for uv in uvs.iter_mut() {
        *uv = (*uv - min) * scale;
    }
}

/// Flatten every chart and install the result: one UV entry per welded chart
/// vertex, so a vertex on a seam gets one entry per side. Charts are laid out in
/// a `ceil(sqrt(charts))` square atlas, each fitted into its own cell with a
/// small margin, so they never overlap.
pub(crate) fn uv_unwrap_lscm(mesh: &mut Mesh, angle_deg: f32) -> usize {
    let cuts = cut_edges(mesh, angle_deg);
    let charts = chart_faces(mesh, &cuts);
    if charts.is_empty() {
        mesh.uvs.clear();
        return 0;
    }
    let corners = Corners::build(mesh, &cuts);

    let mut new_uvs: Vec<Vec2> = Vec::new();
    let mut base_of_chart: Vec<u32> = Vec::with_capacity(charts.len());
    let mut local_of_chart: Vec<HashMap<usize, usize>> = Vec::with_capacity(charts.len());
    let grid = (charts.len() as f32).sqrt().ceil().max(1.0) as u32;
    let cell = 1.0 / grid as f32;
    let margin = cell * 0.02;
    let inner = cell - 2.0 * margin;
    for (k, chart) in charts.iter().enumerate() {
        let (positions, local_of_corner) = chart_uv_vertices(mesh, chart, &corners);
        let mut uvs = flatten_chart(mesh, chart, &corners, &positions, &local_of_corner);
        let origin = Vec2::new((k as u32 % grid) as f32, (k as u32 / grid) as f32) * cell
            + Vec2::splat(margin);
        for uv in uvs.iter_mut() {
            *uv = origin + *uv * inner;
        }
        base_of_chart.push(new_uvs.len() as u32);
        new_uvs.extend(uvs);
        local_of_chart.push(local_of_corner);
    }

    for (chart_index, chart) in charts.iter().enumerate() {
        let base = base_of_chart[chart_index];
        let local_of_corner = &local_of_chart[chart_index];
        for &fi in chart {
            let fi = fi as usize;
            let Some(face) = mesh.faces.get_mut(fi) else { continue };
            for ci in 0..face.corners.len() {
                let corner = corners.corner(fi, ci);
                let local = local_of_corner.get(&corner).copied().unwrap_or(0);
                face.corners[ci].uv = base + local as u32;
            }
        }
    }
    mesh.uvs = new_uvs;
    charts.len()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::{assert_uv_indices_valid, cube, open_cylinder, unit_quad};
    use crate::UvOps;

    /// The four UVs of a face, in corner order.
    fn face_uvs(m: &Mesh, face: usize) -> Vec<Vec2> {
        m.faces[face]
            .corners
            .iter()
            .map(|c| m.uvs[c.uv as usize])
            .collect()
    }

    fn quad_area(uvs: &[Vec2]) -> f32 {
        let mut area = 0.0;
        for i in 1..uvs.len() - 1 {
            area += (uvs[i] - uvs[0]).perp_dot(uvs[i + 1] - uvs[0]) * 0.5;
        }
        area
    }

    /// Every UV edge of `mesh`, as the ratio of its UV length to its 3D length.
    fn edge_ratios(mesh: &Mesh) -> Vec<f32> {
        let mut ratios = Vec::new();
        for [a, b] in mesh.edges() {
            let Some(face) = mesh.faces.iter().find(|f| {
                f.corners.iter().any(|c| c.position == a)
                    && f.corners.iter().any(|c| c.position == b)
            }) else {
                continue;
            };
            let uv_at = |p: u32| {
                let corner = face.corners.iter().find(|c| c.position == p).unwrap();
                mesh.uvs[corner.uv as usize]
            };
            let world = (mesh.positions[b as usize] - mesh.positions[a as usize]).length();
            if world > 1e-6 {
                ratios.push((uv_at(b) - uv_at(a)).length() / world);
            }
        }
        ratios
    }

    #[test]
    fn planar_quad_unwraps_to_a_square() {
        let mut m = unit_quad();
        assert_eq!(m.uv_unwrap_lscm(45.0), 1, "a flat quad is one chart");
        assert_uv_indices_valid(&m);
        let uvs = face_uvs(&m, 0);
        assert_eq!(uvs.len(), 4);
        // A conformal map of a square is a similar square: four equal sides
        // and four right angles (its rotation and scale are free).
        let sides: Vec<f32> = (0..4)
            .map(|i| (uvs[(i + 1) % 4] - uvs[i]).length())
            .collect();
        for side in &sides {
            assert!((side - sides[0]).abs() < 1e-3, "sides differ: {sides:?}");
        }
        for i in 0..4 {
            let a = uvs[(i + 1) % 4] - uvs[i];
            let b = uvs[(i + 2) % 4] - uvs[(i + 1) % 4];
            assert!(a.dot(b).abs() < 1e-3, "corner {i} is not square");
        }
        assert!(sides[0] > 0.5, "the quad fills its cell: {sides:?}");
        for uv in &uvs {
            assert!((0.0..=1.0).contains(&uv.x) && (0.0..=1.0).contains(&uv.y));
        }
    }

    #[test]
    fn rectangle_keeps_its_aspect_ratio() {
        let mut m = Mesh::new();
        m.add_vertex(Vec3::new(0.0, 0.0, 0.0));
        m.add_vertex(Vec3::new(2.0, 0.0, 0.0));
        m.add_vertex(Vec3::new(2.0, 1.0, 0.0));
        m.add_vertex(Vec3::new(0.0, 1.0, 0.0));
        m.add_face(&[0, 1, 2, 3]);
        assert_eq!(m.uv_unwrap_lscm(45.0), 1);
        let uvs = face_uvs(&m, 0);
        let long = (uvs[1] - uvs[0]).length();
        let short = (uvs[2] - uvs[1]).length();
        assert!((long - short * 2.0).abs() < 1e-3, "2:1 became {long}:{short}");
        assert!(
            (uvs[1] - uvs[0]).dot(uvs[2] - uvs[1]).abs() < 1e-3,
            "corners stay square"
        );
        // The chart fills its cell along its longest side (the cell keeps a
        // 2% margin on every edge of the unit tile).
        let size = m.uv_bounds().unwrap().size();
        assert!(
            (size.max_element() - 0.96).abs() < 1e-3,
            "chart fills the tile: {size:?}"
        );
        assert!(
            (size.min_element() - 0.768).abs() < 1e-3,
            "2:1 kept: {size:?}"
        );
    }

    #[test]
    fn l_shape_is_unwrapped_without_angle_distortion() {
        // Two coplanar quads sharing an edge: one chart, six vertices.
        let mut m = Mesh::new();
        for p in [
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (1.0, 1.0, 0.0),
            (0.0, 1.0, 0.0),
            (2.0, 0.0, 0.0),
            (2.0, 1.0, 0.0),
        ] {
            m.add_vertex(Vec3::new(p.0, p.1, p.2));
        }
        m.add_face(&[0, 1, 2, 3]);
        m.add_face(&[1, 4, 5, 2]);
        assert_eq!(m.uv_unwrap_lscm(45.0), 1);
        assert_eq!(m.uvs.len(), 6, "one entry per welded chart vertex");
        // Every UV edge is the same multiple of its 3D length, which is what
        // makes a conformal map of a flat chart a similarity.
        let ratios = edge_ratios(&m);
        assert!(ratios.len() >= 6, "the L-shape has seven edges");
        for ratio in &ratios {
            assert!(
                (ratio - ratios[0]).abs() < 1e-3,
                "distorted edge: {ratios:?}"
            );
        }
    }

    #[test]
    fn cube_cuts_every_face_at_ninety_degree_creases() {
        let mut m = cube();
        let charts = m.uv_unwrap_lscm(45.0);
        assert_eq!(charts, 6, "every cube edge is a 90° crease");
        assert_uv_indices_valid(&m);
        assert_eq!(m.uvs.len(), 24, "one entry per chart vertex, so seams split");
        for face in 0..6 {
            let uvs = face_uvs(&m, face);
            // Every cube face is a unit square in 3D, so every chart is one in
            // UV too, up to rotation and the common atlas scale.
            let sides: Vec<f32> = (0..4)
                .map(|i| (uvs[(i + 1) % 4] - uvs[i]).length())
                .collect();
            for side in &sides {
                assert!((side - sides[0]).abs() < 1e-3, "face {face}: {sides:?}");
            }
            let a = uvs[1] - uvs[0];
            let b = uvs[2] - uvs[1];
            assert!(a.dot(b).abs() < 1e-3, "face {face} is not square");
            for uv in &uvs {
                assert!((0.0..=1.0).contains(&uv.x) && (0.0..=1.0).contains(&uv.y));
            }
        }
        // The three charts of the first atlas row and the next three each get
        // their own third of the tile.
        for face in 0..6 {
            let centre = face_uvs(&m, face).iter().copied().sum::<Vec2>() / 4.0;
            let cell = ((centre.x * 3.0) as u32, (centre.y * 3.0) as u32);
            assert_eq!(cell, (face as u32 % 3, face as u32 / 3), "face {face} cell");
        }
    }

    #[test]
    fn a_high_crease_threshold_leaves_one_closed_chart_finite() {
        let mut m = cube();
        assert_eq!(m.uv_unwrap_lscm(95.0), 1, "no cube edge exceeds 95°");
        assert_uv_indices_valid(&m);
        assert_eq!(m.uvs.len(), 8);
        for uv in &m.uvs {
            assert!(uv.is_finite(), "closed chart gave a non-finite uv: {uv:?}");
            assert!((0.0..=1.0).contains(&uv.x) && (0.0..=1.0).contains(&uv.y));
        }
        // A closed surface has no boundary, so the pins come from every
        // vertex; the chart must still have a non-degenerate extent.
        let size = m.uv_bounds().unwrap().size();
        assert!(size.x.max(size.y) > 0.5, "the chart collapsed: {size:?}");
    }

    /// A simply connected strip bent around the Y axis: `segments` quads over
    /// `span` radians, radius 1, height 1, open at every edge.
    fn bent_strip(segments: u32, span: f32) -> Mesh {
        let mut m = Mesh::new();
        for i in 0..=segments {
            let a = span * i as f32 / segments as f32;
            let (s, c) = a.sin_cos();
            m.add_vertex(Vec3::new(c, 0.0, s));
            m.add_vertex(Vec3::new(c, 1.0, s));
        }
        for i in 0..segments {
            m.add_face(&[i * 2, i * 2 + 2, i * 2 + 3, i * 2 + 1]);
        }
        m
    }

    #[test]
    fn bent_strip_unrolls_exactly() {
        // A developable, simply connected chart has a zero-energy flattening:
        // every edge must come out the same multiple of its 3D length.
        let mut m = bent_strip(8, 2.4);
        assert_eq!(m.uv_unwrap_lscm(180.0), 1, "the crease is far above 180°");
        assert_uv_indices_valid(&m);
        let ratios = edge_ratios(&m);
        assert!(ratios.len() > 10);
        for ratio in &ratios {
            assert!(
                (ratio - ratios[0]).abs() < 1e-2,
                "the strip is stretched: {ratios:?}"
            );
        }
        // It fills its cell rather than collapsing.
        let size = m.uv_bounds().unwrap().size();
        assert!(size.max_element() > 0.9, "the chart did not fill the tile");
    }

    #[test]
    fn closed_ring_flattens_to_valid_uvs() {
        // A cylinder chart is an annulus: no continuous flattening is
        // distortion-free, but it must still be finite, in range and have no
        // collapsed face.
        let mut m = open_cylinder(16);
        assert_eq!(m.uv_unwrap_lscm(180.0), 1, "only the rims are boundary");
        assert_uv_indices_valid(&m);
        for (fi, face) in m.faces.iter().enumerate() {
            let uv: Vec<Vec2> = face
                .corners
                .iter()
                .map(|c| m.uvs[c.uv as usize])
                .collect();
            assert!(quad_area(&uv).abs() > 1e-6, "face {fi} collapsed");
        }
        for uv in &m.uvs {
            assert!(uv.is_finite(), "non-finite uv: {uv:?}");
            assert!((0.0..=1.0).contains(&uv.x) && (0.0..=1.0).contains(&uv.y));
        }
        assert!(m.uv_bounds().unwrap().size().max_element() > 0.9);
    }

    #[test]
    fn a_marked_seam_opens_a_closed_ring() {
        // The cylinder wall is an annulus: the angle threshold alone cannot
        // open it, so the flattening distorts. Marking one vertical edge splits
        // the corners along it and turns the wall into a developable strip,
        // which must unroll exactly.
        let mut m = open_cylinder(8);
        assert!(m.mark_seam(0, 1), "the wall's vertical edge at angle 0");
        assert_eq!(m.uv_unwrap_lscm(180.0), 1, "the cut does not split the chart");
        assert_uv_indices_valid(&m);
        // The rim edges are cuts too, so only the vertical edges weld: 16
        // welded rim vertices along the strip, plus the two corners on face 7's
        // side of the cut, which get their own entries instead of face 0's.
        assert_eq!(m.uvs.len(), 18, "the cut's two sides are separate entries");
        let ratios = edge_ratios(&m);
        assert!(ratios.len() > 16);
        for ratio in &ratios {
            assert!(
                (ratio - ratios[0]).abs() < 1e-2,
                "an opened ring must unroll isometrically: {ratios:?}"
            );
        }
    }

    #[test]
    fn marked_seams_cut_where_the_angle_would_not() {
        // Above every crease the cube is one chart; marking its edges cuts it
        // into the six faces exactly as a low threshold would.
        let mut m = cube();
        let edges = m.edges();
        assert_eq!(edges.len(), 12);
        for [a, b] in edges {
            assert!(m.mark_seam(a, b));
        }
        assert_eq!(m.uv_unwrap_lscm(180.0), 6);
        assert_eq!(m.uvs.len(), 24, "a seam vertex gets one entry per chart");
        assert_uv_indices_valid(&m);
        for face in 0..6 {
            let uvs = face_uvs(&m, face);
            let sides: Vec<f32> = (0..4)
                .map(|i| (uvs[(i + 1) % 4] - uvs[i]).length())
                .collect();
            assert!((sides[0] - sides[1]).abs() < 1e-3, "face {face}: {sides:?}");
        }
    }

    #[test]
    fn disjoint_quads_become_separate_charts() {
        let mut m = Mesh::new();
        for p in [
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (1.0, 1.0, 0.0),
            (0.0, 1.0, 0.0),
            (5.0, 5.0, 0.0),
            (6.0, 5.0, 0.0),
            (6.0, 6.0, 0.0),
            (5.0, 6.0, 0.0),
        ] {
            m.add_vertex(Vec3::new(p.0, p.1, p.2));
        }
        m.add_face(&[0, 1, 2, 3]);
        m.add_face(&[4, 5, 6, 7]);
        assert_eq!(m.uv_unwrap_lscm(45.0), 2);
        assert_eq!(m.uvs.len(), 8, "each chart owns its four entries");
        // Two charts land in the two cells of a 2x2 atlas, so chart 0 is in
        // the low half of U and chart 1 in the high half.
        for face in 0..2 {
            let uvs = face_uvs(&m, face);
            let sides: Vec<f32> = (0..4)
                .map(|i| (uvs[(i + 1) % 4] - uvs[i]).length())
                .collect();
            assert!((sides[0] - sides[1]).abs() < 1e-3, "face {face} is not square");
            assert!(sides[0] > 0.2, "face {face} collapses: {sides:?}");
        }
        assert!(face_uvs(&m, 0).iter().all(|uv| uv.x < 0.5));
        assert!(face_uvs(&m, 1).iter().all(|uv| uv.x > 0.5));
    }

    #[test]
    fn unwrapped_charts_read_back_as_separate_islands() {
        let mut m = cube();
        assert_eq!(m.uv_unwrap_lscm(45.0), 6);
        // The layout separates the charts, so the continuity partition sees
        // six islands — no two charts accidentally weld on coincident UVs.
        assert_eq!(m.uv_face_islands(1e-4).len(), 6);
        assert_eq!(m.uv_pack_islands(3, 0.02), 6);
        assert_uv_indices_valid(&m);
        for uv in &m.uvs {
            assert!((0.0..=1.0).contains(&uv.x) && (0.0..=1.0).contains(&uv.y));
        }
    }

    #[test]
    fn unwrap_is_scale_invariant() {
        let mut small = cube();
        let mut large = cube();
        for p in large.positions.iter_mut() {
            *p *= 100.0;
        }
        small.uv_unwrap_lscm(45.0);
        large.uv_unwrap_lscm(45.0);
        assert_eq!(small.uvs.len(), large.uvs.len());
        for (a, b) in small.uvs.iter().zip(&large.uvs) {
            assert!((*a - *b).length() < 1e-3, "{a:?} vs {b:?}");
        }
    }

    #[test]
    fn unwrap_is_deterministic_and_leaves_geometry_alone() {
        let mut m = open_cylinder(8);
        let positions = m.positions.clone();
        let faces = m.faces.clone();
        m.uv_unwrap_lscm(120.0);
        let first = m.uvs.clone();
        m.uv_unwrap_lscm(120.0);
        assert_eq!(m.uvs, first, "a second unwrap gives the same UVs");
        assert_eq!(m.positions, positions, "positions must not move");
        assert_eq!(m.faces.len(), faces.len());
        for (a, b) in m.faces.iter().zip(&faces) {
            assert_eq!(a.corners.len(), b.corners.len());
            for (ca, cb) in a.corners.iter().zip(&b.corners) {
                assert_eq!(ca.position, cb.position);
                assert_eq!(ca.normal, cb.normal);
            }
        }
    }

    #[test]
    fn empty_and_degenerate_inputs_are_safe() {
        // Empty mesh: no charts, nothing to install.
        let mut empty = Mesh::new();
        assert_eq!(empty.uv_unwrap_lscm(45.0), 0);
        assert!(empty.uvs.is_empty());

        // A face whose corner position is out of range still gets a valid uv
        // index and does not panic.
        let mut broken = unit_quad();
        broken.faces[0].corners[0].position = 999;
        assert_eq!(broken.uv_unwrap_lscm(45.0), 1);
        assert_uv_indices_valid(&broken);

        // A zero-area triangle has no conformal equation: the fallback still
        // installs finite, in-range UVs.
        let mut flat = Mesh::new();
        flat.add_vertex(Vec3::ZERO);
        flat.add_vertex(Vec3::new(1.0, 0.0, 0.0));
        flat.add_vertex(Vec3::new(2.0, 0.0, 0.0));
        flat.add_face(&[0, 1, 2]);
        assert_eq!(flat.uv_unwrap_lscm(45.0), 1);
        assert_uv_indices_valid(&flat);
        for uv in &flat.uvs {
            assert!(uv.is_finite() && (0.0..=1.0).contains(&uv.x));
        }
    }

    #[test]
    fn non_finite_seam_angle_cuts_every_crease() {
        let mut m = cube();
        assert_eq!(m.uv_unwrap_lscm(f32::NAN), 6);
        let mut m = cube();
        assert_eq!(m.uv_unwrap_lscm(f32::INFINITY), 6);
    }

    #[test]
    fn a_single_triangle_unwraps_to_a_non_degenerate_triangle() {
        let mut m = Mesh::new();
        m.add_vertex(Vec3::new(0.0, 0.0, 0.0));
        m.add_vertex(Vec3::new(1.0, 0.0, 0.0));
        m.add_vertex(Vec3::new(0.0, 1.0, 0.0));
        m.add_face(&[0, 1, 2]);
        assert_eq!(m.uv_unwrap_lscm(45.0), 1);
        assert_eq!(m.uvs.len(), 3);
        let uvs = face_uvs(&m, 0);
        let area = quad_area(&uvs).abs();
        assert!(area > 0.1, "triangle collapsed: {area}");
        // Right isosceles in 3D stays right isosceles: equal legs, one right
        // angle (the legs' dot product is zero).
        let (a, b, c) = (uvs[0], uvs[1], uvs[2]);
        assert!(((b - a).length() - (c - a).length()).abs() < 1e-3);
        assert!((b - a).dot(c - a).abs() < 1e-3);
    }
}
