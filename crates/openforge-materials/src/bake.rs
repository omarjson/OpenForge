//! Baking a mesh's shading into its UV layout.
//!
//! A bake answers "what does this surface *look like*", written into the
//! texture space its UVs already use: every face is rasterised in UV space,
//! and each covered texel is shaded with the same
//! [`shade_surface_configured`] call the viewport paths make. The result is a
//! plain [`Texture`] — the material's maps at the interpolated UV, the
//! interpolated corner normal (with a normal map applied through the
//! triangle's own tangent frame), the bake's light and view directions — so a
//! lit model can be flattened into a single texture and the material pointed
//! at it.

use glam::{Vec2, Vec3};

use crate::library::MaterialLibrary;
use crate::maps::{apply_normal_map, tangent_frame, MapTexels};
use crate::material::Material;
use crate::shading::{shade_surface_configured, ShadeOptions, ShadingMode};
use crate::texture::Texture;
use openforge_core::mesh::Mesh;

/// How [`bake_mesh`] turns one mesh's shading into a texture.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct BakeOptions {
    /// Texture extents in texels; `0` yields an empty texture.
    pub size: u32,
    /// The direction the key light comes *from*, in the mesh's own space.
    pub light_dir: Vec3,
    /// The view direction shading is baked for. A bake has no camera, so this
    /// is fixed per bake rather than varying across the surface.
    pub view_dir: Vec3,
    /// Which viewport shading mode is baked ([`ShadingMode::Lit`] by default).
    pub shading: ShadingMode,
    /// The ambient / occlusion knobs, exactly as the viewport uses them.
    pub shade: ShadeOptions,
    /// The texel written where no face covers the layout.
    pub background: [u8; 4],
}

impl Default for BakeOptions {
    /// A 512² lit bake with the viewport's default key light, transparent
    /// background.
    fn default() -> Self {
        BakeOptions {
            size: 512,
            light_dir: Vec3::new(0.4, 0.8, 0.5).normalize(),
            view_dir: Vec3::Z,
            shading: ShadingMode::Lit,
            shade: ShadeOptions::default(),
            background: [0, 0, 0, 0],
        }
    }
}

/// Bake `mesh`'s shading into a `size`×`size` texture addressed by its UVs.
///
/// Every face is rasterised in UV space — a corner's UV *is* its texel
/// position — and each covered texel is shaded from the material's colour and
/// maps at the interpolated UV, its interpolated corner normal (a normal map
/// is put into the triangle's tangent frame first), the bake's light and view
/// directions, and the bake's shading mode. N-gons are fan-triangulated, the
/// same triangles the renderer would draw.
///
/// A face is skipped whole when a corner's position or UV index is out of
/// range: there is no place in the texture to put it. A triangle whose three
/// UVs span no area writes nothing. Where faces overlap in UV space the later
/// face wins, and texels no face covers keep `opts.background` (transparent
/// by default) so empty layout space stays empty.
///
/// The mesh is baked where it is — node transforms are not applied, so the
/// light and view directions are in the same space as the mesh's positions.
pub fn bake_mesh(
    mesh: &Mesh,
    material: &Material,
    library: &MaterialLibrary,
    name: impl Into<String>,
    opts: &BakeOptions,
) -> Texture {
    let mut texture = Texture::solid(name, opts.size, opts.size, opts.background);
    if opts.size == 0 || mesh.positions.is_empty() || mesh.faces.is_empty() {
        return texture;
    }

    for (index, face) in mesh.faces.iter().enumerate() {
        if face.corners.len() < 3 {
            continue;
        }
        let fallback_normal = mesh.face_normal(index);
        let mut corners = Vec::with_capacity(face.corners.len());
        let mut usable = true;
        for corner in &face.corners {
            let (Some(position), Some(uv)) = (
                mesh.positions.get(corner.position as usize).copied(),
                mesh.uvs.get(corner.uv as usize).copied(),
            ) else {
                usable = false;
                break;
            };
            let normal = mesh
                .normals
                .get(corner.normal as usize)
                .copied()
                .unwrap_or(fallback_normal);
            corners.push(Corner { position, normal, uv });
        }
        if !usable || corners.len() < 3 {
            continue;
        }
        for i in 1..corners.len() - 1 {
            rasterize(
                &mut texture,
                material,
                library,
                opts,
                corners[0],
                corners[i],
                corners[i + 1],
            );
        }
    }
    texture
}

/// One face corner, flattened for rasterising.
#[derive(Clone, Copy)]
struct Corner {
    position: Vec3,
    normal: Vec3,
    uv: Vec2,
}

/// Fill the texels a triangle covers, in UV space.
fn rasterize(
    texture: &mut Texture,
    material: &Material,
    library: &MaterialLibrary,
    opts: &BakeOptions,
    a: Corner,
    b: Corner,
    c: Corner,
) {
    let size = opts.size;
    if size == 0 {
        return;
    }
    let extent = size as f32;
    // Pixel-space corners: UV `u` addresses column `u * size`.
    let pa = a.uv * extent;
    let pb = b.uv * extent;
    let pc = c.uv * extent;
    let area = (pb.x - pa.x) * (pc.y - pa.y) - (pb.y - pa.y) * (pc.x - pa.x);
    if !area.is_finite() || area.abs() < 1e-9 {
        return;
    }
    let last = size as i64 - 1;
    let clamp = |v: f32| {
        if v.is_finite() {
            v.floor() as i64
        } else {
            0
        }
    };
    let min_x = clamp(pa.x.min(pb.x).min(pc.x)).clamp(0, last);
    let max_x = clamp(pa.x.max(pb.x).max(pc.x)).clamp(0, last);
    let min_y = clamp(pa.y.min(pb.y).min(pc.y)).clamp(0, last);
    let max_y = clamp(pa.y.max(pb.y).max(pc.y)).clamp(0, last);
    let inverse = 1.0 / area;
    // A texel whose centre sits on a shared edge is covered; the sliver of
    // tolerance keeps the seam between two triangles from leaving a gap.
    const EDGE_EPS: f32 = 1e-6;

    for y in min_y..=max_y {
        for x in min_x..=max_x {
            let p = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
            let wa = ((pb.x - p.x) * (pc.y - p.y) - (pb.y - p.y) * (pc.x - p.x)) * inverse;
            let wb = ((pc.x - p.x) * (pa.y - p.y) - (pc.y - p.y) * (pa.x - p.x)) * inverse;
            let wc = 1.0 - wa - wb;
            if wa < -EDGE_EPS || wb < -EDGE_EPS || wc < -EDGE_EPS {
                continue;
            }
            let uv = a.uv * wa + b.uv * wb + c.uv * wc;
            let position = a.position * wa + b.position * wb + c.position * wc;
            let normal = (a.normal * wa + b.normal * wb + c.normal * wc).normalize_or_zero();
            let shaded = shade_texel(material, library, opts, uv, position, normal, a, b, c);
            let offset = ((y as u32 * size + x as u32) * 4) as usize;
            if let Some(texel) = texture.pixels.get_mut(offset..offset + 4) {
                texel.copy_from_slice(&shaded);
            }
        }
    }
}

/// The colour one baked texel takes.
#[allow(clippy::too_many_arguments)]
fn shade_texel(
    material: &Material,
    library: &MaterialLibrary,
    opts: &BakeOptions,
    uv: Vec2,
    position: Vec3,
    normal: Vec3,
    a: Corner,
    b: Corner,
    c: Corner,
) -> [u8; 4] {
    let color = material.effective_color();
    let maps = MapTexels::sample(library, material, uv);
    let byte = |value: f32| (value.clamp(0.0, 1.0) * 255.0).round() as u8;
    let base = [
        byte(color.x * maps.diffuse[0]),
        byte(color.y * maps.diffuse[1]),
        byte(color.z * maps.diffuse[2]),
        byte(color.w * maps.diffuse[3]),
    ];
    // A normal map is relative to the triangle's own tangent frame, built from
    // its positions and UVs; a triangle without one keeps its own normal.
    let frame = tangent_frame(
        (a.position, a.uv),
        (b.position, b.uv),
        (c.position, c.uv),
    );
    let normal = apply_normal_map(normal, frame, maps.normal);
    shade_surface_configured(
        base,
        material.specular * maps.specular,
        material.emissive + maps.emissive,
        material.shininess,
        normal,
        opts.light_dir,
        opts.view_dir,
        position.y,
        opts.shade,
        opts.shading,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shading::ShadeOptions;
    use crate::Texture;
    use glam::Vec4;

    /// A unit quad in the XZ plane with the given per-corner UVs.
    fn quad(uvs: [Vec2; 4]) -> Mesh {
        let mut mesh = Mesh::new();
        for (x, y) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            mesh.add_vertex(Vec3::new(x, 0.0, y));
        }
        mesh.add_face(&[0, 1, 2, 3]);
        mesh.ensure_attributes();
        set_corner_uvs(&mut mesh, &uvs);
        mesh.compute_flat_normals();
        mesh
    }

    /// Give the mesh one UV per corner, in the order the corners are walked.
    fn set_corner_uvs(mesh: &mut Mesh, uvs: &[Vec2]) {
        mesh.uvs = uvs.to_vec();
        let mut next = 0u32;
        for face in mesh.faces.iter_mut() {
            for corner in face.corners.iter_mut() {
                corner.uv = next;
                next += 1;
            }
        }
    }

    /// A quad covering the whole `0..1` UV square.
    fn full_quad() -> Mesh {
        quad([
            Vec2::new(0.0, 0.0),
            Vec2::new(1.0, 0.0),
            Vec2::new(1.0, 1.0),
            Vec2::new(0.0, 1.0),
        ])
    }

    fn unlit(size: u32, background: [u8; 4]) -> BakeOptions {
        BakeOptions {
            size,
            shading: ShadingMode::Unlit,
            background,
            ..BakeOptions::default()
        }
    }

    fn texel(texture: &Texture, x: u32, y: u32) -> [u8; 4] {
        let offset = ((y * texture.width + x) * 4) as usize;
        let mut out = [0u8; 4];
        out.copy_from_slice(&texture.pixels[offset..offset + 4]);
        out
    }

    #[test]
    fn a_full_quad_bakes_its_material_into_every_texel() {
        let mesh = full_quad();
        let library = MaterialLibrary::new();
        let mut material = Material::new("Red");
        material.diffuse = Vec4::new(1.0, 0.25, 0.0, 1.0);
        let texture = bake_mesh(
            &mesh,
            &material,
            &library,
            "baked",
            &unlit(8, [0, 255, 0, 255]),
        );
        assert_eq!((texture.width, texture.height), (8, 8));
        assert_eq!(texture.pixels.len(), 8 * 8 * 4);
        assert_eq!(texture.name, "baked");
        // Every texel is covered, so the background never shows.
        for chunk in texture.pixels.chunks_exact(4) {
            assert_eq!(chunk, [255, 64, 0, 255], "round(0.25 * 255) = 64");
        }
    }

    #[test]
    fn the_diffuse_map_is_sampled_at_each_texel_s_own_uv() {
        let mesh = full_quad();
        let mut library = MaterialLibrary::new();
        let checker = Texture::checkerboard(
            "checker",
            8,
            4,
            [255, 0, 0, 255],
            [0, 0, 255, 255],
        );
        let index = library.add_texture(checker.clone());
        let mut material = Material::new("Checkered");
        material.diffuse = Vec4::ONE;
        material.diffuse_map = Some(index);
        let texture = bake_mesh(&mesh, &material, &library, "baked", &unlit(8, [0, 0, 0, 0]));
        // The quad maps `0..1` onto the whole texture, so the bake is the map
        // itself — and row 0 is `v = 0` on both sides.
        for y in 0..8 {
            for x in 0..8 {
                let uv = Vec2::new((x as f32 + 0.5) / 8.0, (y as f32 + 0.5) / 8.0);
                let [r, g, b, a] = checker.sample_nearest(uv.x, uv.y);
                assert_eq!(
                    texel(&texture, x, y),
                    [r, g, b, a],
                    "texel ({x}, {y}) should sample the map at its own UV"
                );
            }
        }
        // A quarter of the texture is the other checker colour.
        assert_eq!(texel(&texture, 1, 1), [255, 0, 0, 255]);
        assert_eq!(texel(&texture, 6, 1), [0, 0, 255, 255]);
    }

    #[test]
    fn only_the_area_a_face_covers_is_written() {
        let mut mesh = Mesh::new();
        for (x, y) in [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)] {
            mesh.add_vertex(Vec3::new(x, 0.0, y));
        }
        mesh.add_face(&[0, 1, 2]);
        mesh.ensure_attributes();
        // The triangle's UVs map onto the lower-right half of the square.
        set_corner_uvs(
            &mut mesh,
            &[
                Vec2::new(0.0, 0.0),
                Vec2::new(1.0, 0.0),
                Vec2::new(1.0, 1.0),
            ],
        );
        mesh.compute_flat_normals();
        let library = MaterialLibrary::new();
        let material = Material::new("Plain");
        let texture = bake_mesh(
            &mesh,
            &material,
            &library,
            "baked",
            &unlit(8, [0, 255, 0, 255]),
        );
        assert_eq!(texel(&texture, 7, 1), [128, 128, 128, 255], "inside");
        assert_eq!(texel(&texture, 1, 6), [0, 255, 0, 255], "outside");
        let covered = texture
            .pixels
            .chunks_exact(4)
            .filter(|p| *p != [0, 255, 0, 255])
            .count();
        assert!(
            (20..=44).contains(&covered),
            "about half the square is covered, got {covered}"
        );
    }

    #[test]
    fn lit_bakes_follow_the_light_and_the_normals_mode_paints_normals() {
        let mesh = full_quad();
        let library = MaterialLibrary::new();
        let mut material = Material::new("Grey");
        material.diffuse = Vec4::ONE;
        material.specular = Vec3::ZERO;
        let flat = ShadeOptions {
            ambient: 0.0,
            ao_strength: 0.0,
            shadow_strength: 0.0,
            contact_radius: 1.0,
        };
        // The quad lies in XZ: a light along its own face normal lights it, a
        // light from the opposite side leaves it black.
        let normal = mesh.face_normal(0);
        let lit = |direction: Vec3| {
            bake_mesh(
                &mesh,
                &material,
                &library,
                "baked",
                &BakeOptions {
                    size: 4,
                    light_dir: direction,
                    shading: ShadingMode::Lit,
                    shade: flat,
                    ..BakeOptions::default()
                },
            )
        };
        assert_eq!(texel(&lit(normal), 2, 2), [255, 255, 255, 255]);
        assert_eq!(texel(&lit(-normal), 2, 2), [0, 0, 0, 255]);

        let normals = bake_mesh(
            &mesh,
            &material,
            &library,
            "baked",
            &BakeOptions {
                size: 4,
                shading: ShadingMode::Normals,
                ..BakeOptions::default()
            },
        );
        let encode = |c: f32| ((c * 0.5 + 0.5) * 255.0).round() as u8;
        assert_eq!(
            texel(&normals, 1, 1),
            [encode(normal.x), encode(normal.y), encode(normal.z), 255],
            "the normals mode paints the face normal as bytes"
        );
    }

    #[test]
    fn degenerate_input_bakes_nothing_rather_than_panicking() {
        let library = MaterialLibrary::new();
        let material = Material::new("Plain");
        let empty = Mesh::new();
        let texture = bake_mesh(&empty, &material, &library, "baked", &unlit(4, [9, 8, 7, 6]));
        assert_eq!(texture.pixels.len(), 4 * 4 * 4);
        assert!(texture.pixels.chunks_exact(4).all(|p| p == [9, 8, 7, 6]));

        // A zero-sized bake is an empty texture, not a panic.
        let zero = bake_mesh(&full_quad(), &material, &library, "baked", &unlit(0, [0; 4]));
        assert_eq!((zero.width, zero.height), (0, 0));
        assert!(zero.is_empty());

        // A corner whose UV index is past the end makes the face unplaceable:
        // it is skipped whole, leaving only the background.
        let mut broken = full_quad();
        broken.faces[0].corners[2].uv = 99;
        let skipped = bake_mesh(
            &broken,
            &material,
            &library,
            "baked",
            &unlit(4, [1, 2, 3, 255]),
        );
        assert!(skipped
            .pixels
            .chunks_exact(4)
            .all(|p| p == [1, 2, 3, 255]));

        // A triangle with no UV area writes nothing either.
        let mut flat = full_quad();
        for uv in flat.uvs.iter_mut() {
            *uv = Vec2::new(0.5, 0.5);
        }
        let degenerate = bake_mesh(&flat, &material, &library, "baked", &unlit(4, [4, 5, 6, 7]));
        assert!(degenerate
            .pixels
            .chunks_exact(4)
            .all(|p| p == [4, 5, 6, 7]));
    }
}
