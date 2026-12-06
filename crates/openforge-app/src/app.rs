//! The OpenForge application: UI layout, viewport interaction, and the glue
//! between egui and the openforge-core scene model.

use crate::curve_view;
use crate::file_options::{self, FileOptions, UpAxis};
use crate::gizmo;
use crate::gpu_viewport::{self, GpuViewport};
use crate::settings::{self, Settings, Theme, WorkspacePanels, SHORTCUTS};
use crate::snap::{self, SnapMode};
use crate::uv_editor::{self, UvEditor};
use crate::viewport::{self, Camera, SnapKind, ViewKind};
use eframe::egui;
use eframe::egui_wgpu::RenderState;
use glam::{Mat4, Vec2, Vec3, Vec4};
use openforge_animation::{
    plot_clip, Clip, ClipLibrary, CurveChannel, CurveSample, Interp, Player, TransformTrack,
};
use openforge_core::math::{Ray, Transform};
use openforge_core::mesh::{self, Mesh};
use openforge_core::node::NodeKind;
use openforge_core::scene::Scene;
use openforge_core::selection::{SelectLevel, Selection};
use openforge_core::subselect;
use openforge_core::tool::{
    DragState, Pointer, SelectTool, Tool, ToolContext, TransformMode,
};
use openforge_core::undo::UndoStack;
use openforge_core::NodeId;
use openforge_ops::MeshOps;
use openforge_materials::{
    MapKind, Material, MaterialLibrary, ShadeOptions, ShadingMode, Texture,
};
use openforge_plugin::{builtin_plugins, PluginHost};
use openforge_project::{Project, ProjectRig};
use openforge_render::{FaceShading, FrameStats, NodeMaterials, PickElement, TextureLayer};
use openforge_rig::ik::{solve_ccd, IkSettings};
use openforge_rig::{skin_positions, Bone, JointLimit, LocalTransform, Quat, Skeleton, SkinWeights};
use openforge_uv::UvOps;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// The material library a new scene starts with: the crate's default grey at
/// slot 0 plus a few presets, so the materials panel is not empty on first run.
///
/// Slot `0` must stay the default (and untextured): it is what every
/// unassigned face resolves to. One preset carries a procedural checkerboard,
/// so texturing can be seen without importing an image first.
/// How long the "Spin Selected" clip runs, and how many keys carry the turn.
///
/// Four quarter-turn keys rather than a single 360° one: quaternion tracks
/// blend along the shortest arc, and a 360° end key would blend back the way
/// it came — the keys make the turn happen in the direction asked for.
const SPIN_SECONDS: f64 = 2.0;
const SPIN_STEPS: u32 = 4;

/// How long a document may hold unsaved edits before they are written to the
/// autosave beside its project file, in seconds of the app's own frame clock.
const AUTOSAVE_INTERVAL_SECS: f64 = 30.0;

/// The game-model report over a set of nodes: mesh nodes and triangles per LOD
/// level, with the untagged pile first — the budget a game model is judged by.
#[derive(Clone, Debug, Default, PartialEq)]
struct LodReport {
    /// `(level, mesh nodes, triangles)`, `None` (untagged) first, then levels
    /// ascending.
    levels: Vec<(Option<u8>, usize, usize)>,
    /// Every mesh node in the set, tagged or not.
    nodes: usize,
    /// Every triangle those nodes hold.
    triangles: usize,
}

impl LodReport {
    /// Fold one mesh node into the report.
    fn add(&mut self, lod: Option<u8>, triangles: usize) {
        self.nodes += 1;
        self.triangles += triangles;
        match self.levels.iter_mut().find(|(level, _, _)| *level == lod) {
            Some((_, nodes, tris)) => {
                *nodes += 1;
                *tris += triangles;
            }
            None => self.levels.push((lod, 1, triangles)),
        }
        self.levels.sort_by_key(|(level, _, _)| match level {
            None => (0, 0),
            Some(n) => (1, *n),
        });
    }

    /// The panel lines: one per level, then the total.
    fn lines(&self) -> Vec<String> {
        let mut out: Vec<String> = self
            .levels
            .iter()
            .map(|(level, nodes, tris)| match level {
                Some(n) => format!("LOD {n}: {nodes} node(s), {tris} tri(s)."),
                None => format!("Untagged: {nodes} node(s), {tris} tri(s)."),
            })
            .collect();
        if self.nodes > 0 {
            out.push(format!(
                "Total: {} node(s), {} tri(s).",
                self.nodes, self.triangles
            ));
        }
        out
    }
}

/// One built-in plugin and everything it brings, measured by registering the
/// plugin alone into a scratch host — so the Plugins panel can name what a
/// disable takes away.
#[derive(Clone, Debug, PartialEq)]
struct PluginInfo {
    name: String,
    version: String,
    description: String,
    /// Whether the plugin is currently registered in the app's host.
    enabled: bool,
    services: Vec<(String, String)>,
    tools: Vec<(String, String)>,
    filters: Vec<(String, String, Vec<String>)>,
}

/// A file the pickers chose, waiting on its options dialog.
///
/// Nothing is read or written until the dialog is confirmed; Cancel just drops
/// this, so a half-open dialog never touches the disk.
struct PendingFile {
    /// The file to read (import) or write (export) on confirmation.
    path: PathBuf,
    /// Export when true, import otherwise.
    export: bool,
    /// The up-axis and scale the dialog is editing.
    options: FileOptions,
}

/// An action the discard guard is holding until the user answers.
///
/// The guard is the one place that asks before unsaved edits are thrown
/// away: New, a chosen project file, and closing the window all pass through
/// it. Discard runs the action, Cancel forgets it.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Guard {
    /// File ▸ New.
    New,
    /// A project file chosen from the dialog or the recent list.
    Open(PathBuf),
    /// File ▸ Quit, or the window's own close button.
    Quit,
}

fn default_materials() -> MaterialLibrary {
    let mut library = MaterialLibrary::new();
    for (name, rgb, shininess, specular) in [
        ("Clay", [0.72, 0.70, 0.68], 16.0, 0.05),
        ("Painted Red", [0.78, 0.16, 0.14], 48.0, 0.20),
        ("Steel", [0.62, 0.65, 0.70], 160.0, 0.50),
        ("Gold", [0.86, 0.70, 0.28], 96.0, 0.60),
    ] {
        let mut material = Material::new(name);
        material.diffuse = Vec4::new(rgb[0], rgb[1], rgb[2], 1.0);
        material.shininess = shininess;
        material.specular = Vec3::splat(specular);
        library.add_material(material);
    }
    let checker = library.add_texture(Texture::checkerboard(
        "Checker",
        256,
        32,
        [236, 236, 236, 255],
        [64, 84, 116, 255],
    ));
    let mut textured = Material::new("Checker Test");
    textured.diffuse = Vec4::ONE;
    textured.shininess = 24.0;
    textured.specular = Vec3::splat(0.1);
    textured.diffuse_map = Some(checker);
    library.add_material(textured);
    library
}

/// One textured triangle as an egui mesh shape.
///
/// A mesh multiplies its texture by the vertex colour, so a caller passes the
/// face's *shaded* material colour. UVs address the texture directly: this
/// painter and the GPU both sample row 0 at `v = 0`, so neither flips.
fn textured_triangle(
    pts: [egui::Pos2; 3],
    uv: [Vec2; 3],
    color: egui::Color32,
    id: egui::TextureId,
) -> egui::Shape {
    let mut mesh = egui::Mesh::default();
    mesh.texture_id = id;
    for i in 0..3 {
        mesh.vertices.push(egui::epaint::Vertex {
            pos: pts[i],
            uv: egui::pos2(uv[i].x, uv[i].y),
            color,
        });
        mesh.indices.push(i as u32);
    }
    egui::Shape::mesh(mesh)
}

/// Which tool is active.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ActiveTool {
    Select,
    Move,
    Scale,
    Rotate,
}

impl ActiveTool {
    /// Every tool the app knows how to drive, in toolbar order.
    fn all() -> [ActiveTool; 4] {
        [
            ActiveTool::Select,
            ActiveTool::Move,
            ActiveTool::Scale,
            ActiveTool::Rotate,
        ]
    }

    /// The name the tool answers to in the plugin host's registry.
    fn registry_name(self) -> &'static str {
        match self {
            ActiveTool::Select => "Select",
            ActiveTool::Move => "Move",
            ActiveTool::Scale => "Scale",
            ActiveTool::Rotate => "Rotate",
        }
    }

    /// The hotkey the toolbar prints beside the tool.
    fn hotkey(self) -> egui::Key {
        match self {
            ActiveTool::Select => egui::Key::Q,
            ActiveTool::Move => egui::Key::W,
            ActiveTool::Scale => egui::Key::E,
            ActiveTool::Rotate => egui::Key::R,
        }
    }
}

/// The colour of a directly selected sub-object, as an egui colour.
fn element_selected_color() -> egui::Color32 {
    egui::Color32::from_rgb(
        viewport::ELEMENT_SELECTED_SRGB[0],
        viewport::ELEMENT_SELECTED_SRGB[1],
        viewport::ELEMENT_SELECTED_SRGB[2],
    )
}

/// The overlay mode a frame actually draws.
///
/// Edge level is where edges are picked, and a pick has a tolerance but a line
/// nobody can see is a line nobody can aim at: an *off* overlay falls back to
/// the selected meshes' outline there, the same context the vertex level gets
/// from its dots. The setting itself is untouched — the Z key still cycles it
/// and the View menu still reports it.
fn overlay_mode(level: SelectLevel, wireframe: viewport::Wireframe) -> viewport::Wireframe {
    if level == SelectLevel::Edge && wireframe == viewport::Wireframe::Off {
        viewport::Wireframe::Selection
    } else {
        wireframe
    }
}

/// The rig state an undo step carries: the skeleton, its weights, the bind
/// positions and the node they belong to.
///
/// Which bone the panel points at and the live pose angle are UI state and
/// stay put across undo.
#[derive(Clone, PartialEq)]
struct RigSnapshot {
    skeleton: Skeleton,
    weights: SkinWeights,
    bind: Vec<Vec3>,
    node: Option<NodeId>,
}

/// One undo snapshot: everything a single edit can touch.
///
/// Scene edits were once the whole story; clip edits (keying, retiming,
/// deleting) and skin-weight edits are the next surfaces, so all of them ride
/// every step and Edit ▸ Undo puts back whichever one moved.
#[derive(Clone)]
struct AppSnapshot {
    scene: Scene,
    clips: ClipLibrary,
    rig: Option<RigSnapshot>,
    materials: Arc<MaterialLibrary>,
    current_material: usize,
}

impl AppSnapshot {
    /// Same content? The scene compares structurally; clips, the rig and the
    /// material library derive equality. Two snapshots taken across an edit
    /// that never touched the library share one allocation, so the texture
    /// data is only compared when they genuinely differ.
    fn same(&self, other: &Self) -> bool {
        self.scene.content_eq(&other.scene)
            && self.clips == other.clips
            && self.rig == other.rig
            && self.current_material == other.current_material
            && (Arc::ptr_eq(&self.materials, &other.materials)
                || self.materials == other.materials)
    }
}

pub struct OpenForgeApp {
    scene: Scene,
    selection: Selection,
    undo: UndoStack<AppSnapshot>,
    tool: ActiveTool,
    /// Scene state captured at the start of the current edit (for undo).
    edit_before: Option<Scene>,
    status: String,
    current_file: Option<PathBuf>,
    /// Whether the document holds edits that are not in a file yet: the
    /// title's star, and what the discard guard asks about.
    modified: bool,
    /// When the next autosave is due, on the frame clock (`InputState::time`);
    /// infinite when there is nothing unsaved to write.
    autosave_due: f64,
    /// Whether the last autosave failed, so a failing write says so once
    /// instead of every interval.
    autosave_failed: bool,
    /// The title the window was last handed, so a change is sent once.
    window_title: Option<String>,
    /// An action the discard guard is holding until the user answers.
    pending_guard: Option<Guard>,
    /// Cached triangles for the frame being painted (CPU viewport only).
    tris: Vec<viewport::Tri>,
    /// The wgpu viewport, when eframe is running the wgpu backend.
    gpu: Option<GpuViewport>,
    /// UV editor panel state.
    uv: UvEditor,
    /// The animation transport: the clips made in the app, the selected one,
    /// and the playback clock the timeline drives.
    anim: Player,
    /// Whether the timeline panel is open.
    anim_open: bool,
    /// The key time picked in the timeline's key row, if any.
    key_selected: Option<f64>,
    /// While a key is being dragged, its time as started and the live spot it
    /// would land on — the release commits them as one edit.
    key_drag: Option<(f64, f64)>,
    /// The clip-time tools' fields: how far the timeline's Shift moves the
    /// clip, and the factor its Stretch scales every key time by.
    clip_shift: f32,
    clip_stretch: f32,
    /// The channel the timeline's curve strip plots.
    curve_channel: CurveChannel,
    /// Whether the viewport was interacted with this frame (drives repaint).
    dirty: bool,
    show_outliner: bool,
    show_properties: bool,
    /// Picks ignore occlusion ("Select Through"): the sub-object picks answer
    /// from the projection — the nearest element under the pointer, or every
    /// element a rectangle covers, geometry in front of it or not — instead of
    /// the occluding ID pass.
    select_through: bool,
    /// Deformer axis index (0 = X, 1 = Y, 2 = Z).
    deform_axis: usize,
    /// Deformer amount: taper factor, or twist/bend angle in radians.
    deform_amount: f32,
    /// Whether the weight brush is on: a drag over the rigged mesh paints the
    /// active bone's weight onto the vertices under the cursor.
    rig_brush: bool,
    /// The brush's radius, in world units.
    rig_brush_radius: f32,
    /// Whether the brush takes weight away instead of adding it.
    rig_brush_subtract: bool,
    /// The state before the current brush stroke, so the whole stroke is one
    /// undo step.
    brush_before: Option<AppSnapshot>,
    /// Rig state for the active skinned mesh.
    rig_skeleton: Option<Skeleton>,
    rig_weights: Option<SkinWeights>,
    /// Bind (rest) pose vertex positions, skinned from on every pose change.
    rig_bind: Vec<Vec3>,
    rig_node: Option<NodeId>,
    rig_bone: usize,
    rig_angle: f32,
    /// The hinge range the rig panel shows and edits, in degrees about X —
    /// the axis the angle slider turns about.
    rig_limit_min: f32,
    rig_limit_max: f32,
    /// Where the IK solve swings the active bone's chain to.
    ik_target: Vec3,
    rig_bones: usize,
    /// How much influence the Blend tool moves onto the active bone, and how
    /// many passes Smooth runs.
    rig_weight: f32,
    rig_smooth_passes: u32,
    /// Depth a Boolean ▸ Shave removes from the selected face, in world units.
    shave_depth: f32,
    /// Live transform-gizmo state (hover, drag, this frame's handle layout).
    gizmo: gizmo::Gizmo,
    /// Which way the gizmo's handles point: the world's axes, the selected
    /// node's own, or the screen's.
    axes: gizmo::Axes,
    /// Whether a sub-object drag also carries the vertices around the selection,
    /// fading out with the distance (proportional editing).
    soft_selection: bool,
    /// How far that fade reaches, in world units.
    soft_radius: f32,
    /// A pivot the user placed: while it is set the gizmo sits there and
    /// rotations and scales turn about it, whatever the selection does. `None`
    /// means the gizmo follows the selection's own centre.
    pivot: Option<Vec3>,
    /// The ray the cursor last cast into the viewport, which is what "place the
    /// pivot at the cursor" works from.
    cursor_ray: Option<Ray>,
    /// What a transform drag snaps to.
    snap: snap::Snap,
    /// Where a live snapped drag is landing, as an absolute screen position:
    /// what the marker is painted at for as long as that drag runs.
    snap_marker: Option<egui::Pos2>,
    /// A live rectangle-selection drag: its start and its current corner, in
    /// absolute screen positions. Painted as a marquee and resolved into a
    /// selection on release; `None` whenever no such drag is up.
    marquee: Option<(egui::Pos2, egui::Pos2)>,
    /// How much edge overlay the viewport draws over the shading.
    wireframe: viewport::Wireframe,
    /// The project's materials and textures. Undo snapshots share this
    /// allocation, so a texture is copied only when an edit changes the
    /// library (see `materials_mut`).
    materials: Arc<MaterialLibrary>,
    /// Bumped whenever the texture list changes, so both viewports know when
    /// their uploaded copies of it are stale.
    texture_epoch: u64,
    /// The texture list's epoch as the CPU painter last loaded it.
    cpu_texture_epoch: u64,
    /// One egui texture per library texture (lazily uploaded, `None` while
    /// unloaded), for the CPU painter and the UV editor's background.
    cpu_textures: Vec<Option<egui::TextureHandle>>,
    /// The texture list's epoch as the GPU viewport last uploaded it.
    gpu_texture_epoch: u64,
    /// Whether the UV editor paints the material's texture behind the UVs.
    uv_texture_background: bool,
    /// Loaded plugins: services, tools and format filters.
    plugins: PluginHost,
    /// The built-in plugins a user turned off in the Plugins panel, by name.
    /// Changing it rebuilds the host from the rest.
    disabled_plugins: BTreeSet<String>,
    /// The file an import/export options dialog is waiting on, if one is open.
    pending_file: Option<PendingFile>,
    /// The library entry the materials panel is editing.
    current_material: usize,
    /// Scene captured when a text field took focus, so committing the edit
    /// leaves one undo entry for the whole rename rather than one per keystroke.
    rename_before: Option<Scene>,
    /// In-progress free-form tool drag, held here because a drag spans frames.
    tool_drag: Option<DragState>,
    /// Preferences: the theme, the ground grid and the camera speed
    /// multipliers, as the Preferences window edits them.
    settings: Settings,
    /// Where the preferences are filed away between runs, following the
    /// platform's config-directory convention. `None` when the environment
    /// names no such directory — and in the test constructor, so tests
    /// never read or write the real user's file.
    settings_path: Option<PathBuf>,
    /// The theme the egui context currently carries, so a changed one is
    /// applied once rather than re-styling every frame.
    applied_theme: Option<Theme>,
    /// One camera per viewport pane, so each pane has its own view.
    cameras: [Camera; 4],
    /// Which pane the pointer is in — the one the tools work through.
    active_pane: usize,
    /// How the viewport area is split.
    layout: viewport::LayoutKind,
    /// Whether the active pane takes the whole area.
    maximized: bool,
    /// The window's size in points, as the last frame saw it — what the
    /// workspace record keeps so the next start comes back the same size.
    window_size: [f32; 2],
    /// Whether the Find and Replace window is open.
    find_open: bool,
    /// The name the search looks for, and the name a match is replaced with.
    find_text: String,
    find_replace: String,
    /// Which match the last search landed on, so *Replace current* knows
    /// which one it means.
    find_index: usize,
    /// Whether the Preferences, Keyboard Shortcuts or About window is open.
    preferences_open: bool,
    shortcuts_open: bool,
    about_open: bool,
}

impl OpenForgeApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        // eframe hands us a live wgpu device when it runs the wgpu backend;
        // otherwise `gpu` stays `None` and the CPU painter takes over.
        let mut app = Self::with_gpu(cc.wgpu_render_state.as_ref().map(GpuViewport::new));
        // Preferences are the one piece of state that outlives the process:
        // point them at the platform's config directory and read them back
        // before the first frame paints. (The test constructor leaves the
        // path out, so tests never touch the real user's file.)
        app.settings_path = settings::default_settings_path();
        app.load_settings();
        // The default theme — or the loaded one — is part of the settings
        // now; put it on the real context (tests apply it to a bare one).
        app.apply_settings(&cc.egui_ctx);
        app
    }

    /// The initial application state for a given viewport backend.
    ///
    /// Split out of [`Self::new`] because an [`eframe::CreationContext`] can
    /// only be built by eframe itself; the headless interaction tests at the
    /// bottom of this file come in through here.
    fn with_gpu(gpu: Option<GpuViewport>) -> Self {
        let mut scene = Scene::new();
        // Seed with a cube so the viewport isn't empty on first run.
        let cube = mesh::uv_sphere(1.0, 24, 16);
        scene.create_mesh("Sphere", cube);
        let backend = if gpu.is_some() { "wgpu" } else { "CPU" };
        Self {
            scene,
            selection: Selection::new(),
            undo: UndoStack::new(100),
            tool: ActiveTool::Select,
            edit_before: None,
            status: format!(
                "{backend} viewport. Left-drag selects; W/E/R show the transform gizmo; middle-drag orbits; scroll zooms."
            ),
            current_file: None,
            modified: false,
            autosave_due: f64::INFINITY,
            autosave_failed: false,
            window_title: None,
            pending_guard: None,
            tris: Vec::new(),
            gpu,
            uv: UvEditor::default(),
            anim: Player::new(),
            anim_open: false,
            key_selected: None,
            key_drag: None,
            clip_shift: 0.0,
            clip_stretch: 1.0,
            curve_channel: CurveChannel::PositionY,
            dirty: true,
            show_outliner: true,
            show_properties: true,
            cameras: [Camera::default(); 4],
            active_pane: 0,
            layout: viewport::LayoutKind::One,
            maximized: false,
            window_size: [1280.0, 800.0],
            select_through: false,
            axes: gizmo::Axes::World,
            soft_selection: false,
            soft_radius: 1.0,
            pivot: None,
            cursor_ray: None,
            deform_axis: 1,
            deform_amount: 0.5,
            rig_skeleton: None,
            rig_weights: None,
            rig_bind: Vec::new(),
            rig_node: None,
            rig_brush: false,
            rig_brush_radius: 0.5,
            rig_brush_subtract: false,
            brush_before: None,
            rig_bone: 0,
            rig_angle: 0.0,
            rig_limit_min: -90.0,
            rig_limit_max: 90.0,
            ik_target: Vec3::new(1.0, 1.0, 0.0),
            rig_bones: 4,
            rig_weight: 0.5,
            rig_smooth_passes: 2,
            shave_depth: 0.25,
            gizmo: gizmo::Gizmo::default(),
            snap: snap::Snap::default(),
            snap_marker: None,
            marquee: None,
            wireframe: viewport::Wireframe::default(),
            materials: Arc::new(default_materials()),
            texture_epoch: 0,
            cpu_texture_epoch: 0,
            cpu_textures: Vec::new(),
            gpu_texture_epoch: u64::MAX,
            uv_texture_background: true,
            plugins: openforge_plugin::builtin_host(),
            disabled_plugins: BTreeSet::new(),
            pending_file: None,
            current_material: 0,
            rename_before: None,
            tool_drag: None,
            settings: Settings::default(),
            settings_path: None,
            applied_theme: None,
            find_open: false,
            find_text: String::new(),
            find_replace: String::new(),
            find_index: 0,
            preferences_open: false,
            shortcuts_open: false,
            about_open: false,
        }
    }

    /// The tool for the current mode, built by the plugin host.
    ///
    /// The built-in tools are plugins like any other, so this is the seam a
    /// replacement `Move` would come through. The fallback only fires if the
    /// host somehow lacks a built-in.
    fn active_tool(&mut self) -> Box<dyn Tool> {
        let name = self.tool.registry_name();
        self.plugins
            .make_tool(name)
            .unwrap_or_else(|| Box::new(SelectTool { additive: false }))
    }

    /// The tools the plugin host offers, in toolbar order.
    ///
    /// The registry is the single source: each tool the app drives is looked
    /// up by name, so a disabled `openforge.core-tools` leaves the toolbar
    /// empty rather than showing buttons that cannot build a tool.
    fn tool_entries(&self) -> Vec<(ActiveTool, String, String)> {
        ActiveTool::all()
            .into_iter()
            .filter_map(|tool| {
                let name = tool.registry_name();
                self.plugins
                    .tool_entries()
                    .find(|(entry, _)| *entry == name)
                    .map(|(_, description)| (tool, name.to_string(), description.to_string()))
            })
            .collect()
    }

    /// Switch the active tool, refusing one whose plugin is off instead of
    /// leaving the toolbar pointing at something the host cannot build.
    ///
    /// Returns whether the tool was taken.
    fn activate_tool(&mut self, tool: ActiveTool) -> bool {
        if !self.plugins.has_tool(tool.registry_name()) {
            self.status = format!(
                "{} is off — enable its plugin in the Plugins panel.",
                tool.registry_name()
            );
            return false;
        }
        self.tool = tool;
        true
    }

    /// Run a closure that may edit the scene or the clips, capturing undo
    /// state around it.
    fn with_edit(&mut self, label: &str, f: impl FnOnce(&mut Self)) {
        let before = self.snapshot();
        f(self);
        let after = self.snapshot();
        // Only record if something actually changed.
        if !after.same(&before) {
            self.undo.push(label, before, after);
            self.dirty = true;
            self.modified = true;
        }
    }

    /// The current undo snapshot: the scene, the clip library and the rig.
    fn snapshot(&self) -> AppSnapshot {
        let rig = self.rig_skeleton.as_ref().map(|skeleton| RigSnapshot {
            skeleton: skeleton.clone(),
            weights: self
                .rig_weights
                .clone()
                .unwrap_or_else(|| SkinWeights::new(0, 0)),
            bind: self.rig_bind.clone(),
            node: self.rig_node,
        });
        AppSnapshot {
            scene: self.scene.clone(),
            clips: self.anim.library().clone(),
            rig,
            materials: self.materials.clone(),
            current_material: self.current_material,
        }
    }

    /// The material library, writable.
    ///
    /// Undo snapshots hold the same `Arc`, so the first write after one copies
    /// the library — which keeps a 4k texture from being duplicated into every
    /// scene edit.
    fn materials_mut(&mut self) -> &mut MaterialLibrary {
        Arc::make_mut(&mut self.materials)
    }

    /// Push a scene-only edit: `before` is the scene captured where the
    /// gesture started. A gesture cannot span a clip or rig edit, so today's
    /// library and rig are the same ones it began with.
    fn push_scene_edit(&mut self, label: impl Into<String>, before: Scene) {
        let after = self.snapshot();
        let before = AppSnapshot {
            scene: before,
            clips: after.clips.clone(),
            rig: after.rig.clone(),
            materials: after.materials.clone(),
            current_material: after.current_material,
        };
        self.undo.push(label, before, after);
        self.dirty = true;
        self.modified = true;
    }

    /// Put a snapshot's rig back into the app's rig fields.
    fn restore_rig(&mut self, rig: Option<RigSnapshot>) {
        match rig {
            Some(rig) => {
                self.rig_skeleton = Some(rig.skeleton);
                self.rig_weights = Some(rig.weights);
                self.rig_bind = rig.bind;
                self.rig_node = rig.node;
            }
            None => {
                self.rig_skeleton = None;
                self.rig_weights = None;
                self.rig_bind.clear();
                self.rig_node = None;
            }
        }
    }

    // --- Commands -----------------------------------------------------------------

    fn new_scene(&mut self) {
        self.scene = Scene::new();
        self.selection.clear();
        self.undo.clear();
        self.current_file = None;
        self.modified = false;
        self.status = "New scene.".into();
        self.dirty = true;
    }

    fn create_primitive(&mut self, kind: &str) {
        let m = match kind {
            "Box" => primitive_box(1.0),
            "Sphere" => mesh::uv_sphere(1.0, 24, 16),
            "Cylinder" => primitive_cylinder(1.0, 2.0, 24),
            "Cone" => primitive_cone(1.0, 2.0, 24),
            "Plane" => primitive_plane(2.0, 2.0),
            _ => primitive_box(1.0),
        };
        let name = format!("{} {}", kind, self.scene.node_count() + 1);
        self.with_edit(&format!("Create {}", kind), |app| {
            let id = app.scene.create_mesh(name, m);
            app.selection.clear();
            app.selection.select_node(id);
        });
        self.status = format!("Created {}.", kind);
    }

    /// Duplicate every selected node, leaving the copies selected.
    ///
    /// The copy is independent (its mesh is cloned) but shallow: children are
    /// not duplicated, and a duplicated child becomes a root node.
    fn duplicate_selected(&mut self) {
        let ids: Vec<NodeId> = self.selection.selected_nodes().collect();
        if ids.is_empty() {
            self.status = "Select something to duplicate.".into();
            return;
        }
        let mut copies = Vec::new();
        self.with_edit("Duplicate", |app| {
            copies = ids
                .iter()
                .filter_map(|id| {
                    let mut copy = app.scene.get(*id).ok()?.clone();
                    // An invalid id makes the scene hand out a fresh one; keeping
                    // the original id would overwrite the node it came from.
                    copy.id = NodeId::INVALID;
                    copy.name = format!("{} copy", copy.name);
                    copy.children.clear();
                    copy.parent = None;
                    Some(app.scene.insert(copy))
                })
                .collect();
            app.selection.clear();
            for id in &copies {
                app.selection.select_node(*id);
            }
        });
        self.status = format!("Duplicated {} node(s).", copies.len());
    }

    fn delete_selected(&mut self) {
        let ids: Vec<NodeId> = self.selection.selected_nodes().collect();
        if ids.is_empty() {
            return;
        }
        self.with_edit("Delete", |app| {
            for id in ids {
                app.scene.remove_subtree(id);
            }
            app.selection.clear();
        });
        self.status = "Deleted selection.".into();
    }

    // --- Sub-object modeling operations -----------------------------------------

    /// The first selected mesh node, if any.
    fn active_mesh_node(&self) -> Option<NodeId> {
        self.selection
            .selected_nodes()
            .find(|id| self.scene.get(*id).map(|n| n.is_mesh()).unwrap_or(false))
    }

    /// The selected face indices (as `usize`) for a node.
    ///
    /// Empty unless the face level is the one being edited: element indices
    /// belong to the level that produced them (`Selection::selected_faces`),
    /// so the modeling ops that ask for faces refuse at any other level.
    fn selected_faces(&self, id: NodeId) -> Vec<usize> {
        self.selection
            .selected_faces(id)
            .map(|s| s.iter().map(|&x| x as usize).collect())
            .unwrap_or_default()
    }

    /// Run a modeling op on the active mesh's selected faces with undo. The
    /// closure receives the mesh and the selected faces and returns a status
    /// string describing what it did.
    fn with_mesh_faces(&mut self, label: &str, need_faces: bool, f: impl FnOnce(&mut Mesh, &[usize]) -> String) {
        let Some(id) = self.active_mesh_node() else {
            self.status = "Select a mesh first.".into();
            return;
        };
        let faces = self.selected_faces(id);
        if need_faces && faces.is_empty() {
            self.status = "Switch to Face level and select faces.".into();
            return;
        }
        let mut msg = String::new();
        self.with_edit(label, |app| {
            if let Ok(node) = app.scene.get_mut(id) {
                if let Some(mesh) = node.mesh_mut() {
                    msg = f(mesh, &faces);
                }
            }
        });
        if !msg.is_empty() {
            self.status = msg;
        }
    }

    fn extrude_selected(&mut self, distance: f32) {
        self.with_mesh_faces("Extrude", true, |mesh, faces| {
            match mesh.extrude_faces(faces, distance) {
                Some(r) => format!("Extruded {} face(s), {} wall(s).", r.cap_faces.len(), r.side_faces),
                None => "Extrude failed.".into(),
            }
        });
    }

    fn inset_selected(&mut self, amount: f32) {
        self.with_mesh_faces("Inset", true, |mesh, faces| {
            match mesh.inset_faces(faces, amount) {
                Some(caps) => format!("Inset {} face(s) -> {} cap(s).", faces.len(), caps.len()),
                None => "Inset failed.".into(),
            }
        });
    }

    fn poke_selected(&mut self) {
        self.with_mesh_faces("Poke", true, |mesh, faces| {
            let added = mesh.poke_faces(faces);
            format!("Poked {} face(s) -> +{} face(s).", faces.len(), added)
        });
    }

    fn subdivide_selected(&mut self) {
        self.with_mesh_faces("Subdivide", true, |mesh, faces| {
            let added = mesh.subdivide_faces(faces);
            format!("Subdivided {} face(s) -> +{} face(s).", faces.len(), added)
        });
    }

    fn delete_faces_selected(&mut self) {
        self.with_mesh_faces("Delete Faces", true, |mesh, faces| {
            let removed = mesh.delete_faces(faces);
            format!("Deleted {} face(s).", removed)
        });
    }

    /// Weld coincident vertices of the active mesh (whole-mesh, vertex level).
    fn weld_selected(&mut self, eps: f32) {
        let Some(id) = self.active_mesh_node() else {
            self.status = "Select a mesh first.".into();
            return;
        };
        let mut merged = 0usize;
        self.with_edit("Weld", |app| {
            if let Ok(node) = app.scene.get_mut(id) {
                if let Some(mesh) = node.mesh_mut() {
                    merged = mesh.weld_close(eps);
                }
            }
        });
        self.status = format!("Welded {} vertex/vertices (eps={:.3}).", merged, eps);
    }

    /// Chamfer the vertices of the selected faces (via `MeshOps`).
    fn bevel_selected(&mut self, amount: f32) {
        self.with_mesh_faces("Bevel", true, |mesh, faces| {
            let mut verts: Vec<u32> = Vec::new();
            for &fi in faces {
                if let Some(f) = mesh.faces.get(fi) {
                    for c in &f.corners {
                        if !verts.contains(&c.position) {
                            verts.push(c.position);
                        }
                    }
                }
            }
            if verts.is_empty() {
                return "Bevel: no vertices selected.".into();
            }
            let (bv, bf) = (mesh.vertex_count(), mesh.face_count());
            mesh.bevel_vertices(&verts, amount);
            format!(
                "Beveled {} vertex/vertices (+{} verts, +{} faces).",
                verts.len(),
                mesh.vertex_count() - bv,
                mesh.face_count() - bf,
            )
        });
    }

    /// Triangulate every face of the active mesh (via `MeshOps`).
    fn triangulate_selected(&mut self) {
        let Some(id) = self.active_mesh_node() else {
            self.status = "Select a mesh first.".into();
            return;
        };
        let (mut before, mut after) = (0usize, 0usize);
        self.with_edit("Triangulate", |app| {
            if let Ok(node) = app.scene.get_mut(id) {
                if let Some(mesh) = node.mesh_mut() {
                    before = mesh.face_count();
                    mesh.triangulate_all();
                    after = mesh.face_count();
                }
            }
        });
        self.status = format!("Triangulated: {} -> {} faces.", before, after);
    }

    /// Reverse the winding/normals of the active mesh (via `MeshOps`).
    fn flip_normals_selected(&mut self) {
        let Some(id) = self.active_mesh_node() else {
            self.status = "Select a mesh first.".into();
            return;
        };
        self.with_edit("Flip Normals", |app| {
            if let Ok(node) = app.scene.get_mut(id) {
                if let Some(mesh) = node.mesh_mut() {
                    mesh.flip_normals();
                }
            }
        });
        self.status = "Flipped normals.".into();
    }

    /// Duplicate the mesh mirrored across an axis plane (via `MeshOps`).
    fn mirror_selected(&mut self, axis: Vec3) {
        let Some(id) = self.active_mesh_node() else {
            self.status = "Select a mesh first.".into();
            return;
        };
        let mut verts = 0usize;
        self.with_edit("Mirror", |app| {
            if let Ok(node) = app.scene.get_mut(id) {
                if let Some(mesh) = node.mesh_mut() {
                    mesh.mirror_axis(axis, 0.001);
                    verts = mesh.vertex_count();
                }
            }
        });
        self.status = format!("Mirrored; mesh now has {} vertices.", verts);
    }

    /// Map the stored deformer axis index to a vector.
    fn deform_axis_vec(&self) -> Vec3 {
        match self.deform_axis {
            0 => Vec3::X,
            1 => Vec3::Y,
            _ => Vec3::Z,
        }
    }

    /// Apply a deformer (Taper / Twist / Bend) to the whole active mesh.
    fn deform_selected(&mut self, kind: &str) {
        let axis = self.deform_axis_vec();
        // Bend curls the length axis around a perpendicular one.
        let bend_axis = if axis == Vec3::X { Vec3::Y } else { Vec3::X };
        let amount = self.deform_amount;
        let Some(id) = self.active_mesh_node() else {
            self.status = "Select a mesh first.".into();
            return;
        };
        self.with_edit(kind, |app| {
            if let Ok(node) = app.scene.get_mut(id) {
                if let Some(mesh) = node.mesh_mut() {
                    match kind {
                        "Taper" => mesh.taper(axis, amount),
                        "Twist" => mesh.twist(axis, amount),
                        "Bend" => mesh.bend(axis, bend_axis, amount),
                        _ => {}
                    }
                }
            }
        });
        self.status = format!("{} applied along {:?} (amount {:.2}).", kind, axis, amount);
    }

    /// Combine the two first selected meshes with a boolean op (the second is
    /// consumed; the first takes the result).
    fn boolean_selected(&mut self, kind: &str) {
        let ids: Vec<NodeId> = self
            .selection
            .selected_nodes()
            .filter(|id| self.scene.get(*id).map(|n| n.is_mesh()).unwrap_or(false))
            .collect();
        if ids.len() < 2 {
            self.status = "Select two meshes for a boolean.".into();
            return;
        }
        let (a, b) = (ids[0], ids[1]);
        let Some((ma, mb, slots)) = self.boolean_inputs(a, b) else {
            self.status = "Could not read the two meshes.".into();
            return;
        };
        let result = match kind {
            "Union" => openforge_boolean::union(&ma, &mb),
            "Subtract" => openforge_boolean::subtract(&ma, &mb),
            "Intersect" => openforge_boolean::intersect(&ma, &mb),
            _ => return,
        };
        match result {
            Ok(mesh) => {
                let verts = mesh.vertex_count();
                // Whether the result came out closed is worth saying: an open
                // shell is the difference between a solid and a puddle.
                let closed = openforge_boolean::is_watertight(&mesh);
                self.with_edit(kind, |app| {
                    if let Ok(node) = app.scene.get_mut(a) {
                        if let NodeKind::Mesh {
                            mesh: slot_mesh,
                            material_slots,
                        } = &mut node.kind
                        {
                            *slot_mesh = mesh;
                            // The two solids' materials live in one list now.
                            *material_slots = slots;
                        }
                    }
                    app.scene.remove_subtree(b);
                    app.selection.clear();
                    app.selection.select_node(a);
                });
                self.status = format!(
                    "{}: result has {} vertices, {}.",
                    kind,
                    verts,
                    if closed { "closed" } else { "open — not a closed solid" }
                );
            }
            Err(e) => self.status = format!("Boolean failed: {}", e),
        }
    }

    /// Remove a uniform slab from the first selected face of the active mesh.
    /// A single undo entry replaces that node's mesh; the face selection stays
    /// so another Shave can be applied to the same face.
    fn shave_selected_face(&mut self) {
        let Some(id) = self
            .selection
            .selected_element_node()
            .or_else(|| self.active_mesh_node())
        else {
            self.status = "Select a mesh face to shave.".into();
            return;
        };
        let Some(face) = self
            .selection
            .selected_faces(id)
            .and_then(|faces| faces.iter().next().copied())
        else {
            self.status = "Select a face (Face select level) to shave.".into();
            return;
        };
        let Some((mesh, _slots)) = self.node_mesh_and_slots(id) else {
            self.status = "Could not read the mesh to shave.".into();
            return;
        };
        match openforge_boolean::shave_face(&mesh, face as usize, self.shave_depth) {
            Ok(result) => {
                let closed = openforge_boolean::is_watertight(&result);
                self.with_edit("Shave face", |app| {
                    if let Ok(node) = app.scene.get_mut(id) {
                        if let NodeKind::Mesh { mesh: slot_mesh, .. } = &mut node.kind {
                            *slot_mesh = result;
                        }
                    }
                });
                self.status = format!(
                    "Shaved face {face} by {:.2}: {}.",
                    self.shave_depth,
                    if closed { "still closed" } else { "open — not a closed solid" }
                );
            }
            Err(e) => self.status = format!("Shave failed: {}", e),
        }
    }

    /// The two nodes' meshes with their per-face material indices renumbered
    /// into one list, and that list.
    ///
    /// A face's material is an index into its *own* node's slot list, so the
    /// second solid's faces are moved past the first's slots: the result then
    /// carries both nodes' materials, and the library entries behind them are
    /// the same ones the two nodes were showing.
    fn boolean_inputs(&self, a: NodeId, b: NodeId) -> Option<(Mesh, Mesh, Vec<u32>)> {
        let (ma, slots_a) = self.node_mesh_and_slots(a)?;
        let (mut mb, slots_b) = self.node_mesh_and_slots(b)?;
        for f in &mut mb.faces {
            f.material += slots_a.len() as u32;
        }
        let mut slots = slots_a;
        slots.extend(slots_b);
        Some((ma, mb, slots))
    }

    /// A node's mesh and its material slots, an empty slot list read as the
    /// default material — the fallback the node itself uses.
    fn node_mesh_and_slots(&self, id: NodeId) -> Option<(Mesh, Vec<u32>)> {
        let node = self.scene.get(id).ok()?;
        let NodeKind::Mesh {
            mesh,
            material_slots,
        } = &node.kind
        else {
            return None;
        };
        let slots = if material_slots.is_empty() {
            vec![0]
        } else {
            material_slots.clone()
        };
        Some((mesh.clone(), slots))
    }

    // --- Rigging -----------------------------------------------------------------

    /// Build a vertical bone chain spanning the active mesh and auto-weight its
    /// vertices by height (smooth two-bone blend at each joint).
    fn rig_create(&mut self) {
        let Some(id) = self.active_mesh_node() else {
            self.status = "Select a mesh to rig.".into();
            return;
        };
        let Some(mesh) = self.scene.get(id).ok().and_then(|n| n.mesh()) else {
            self.status = "Could not read the mesh.".into();
            return;
        };
        let positions = mesh.positions.clone();
        if positions.is_empty() {
            self.status = "Mesh has no vertices.".into();
            return;
        }
        let (mut min_y, mut max_y) = (f32::INFINITY, f32::NEG_INFINITY);
        for p in &positions {
            min_y = min_y.min(p.y);
            max_y = max_y.max(p.y);
        }
        if !min_y.is_finite() || !max_y.is_finite() {
            min_y = 0.0;
            max_y = 0.0;
        }
        let bones = self.rig_bones.max(1);
        let span = (max_y - min_y).max(1e-4);
        let step = if bones >= 2 { span / (bones as f32 - 1.0) } else { 0.0 };

        // Chain along Y: root sits at min_y, each child advances by `step`.
        let mut sk = Skeleton::new();
        for i in 0..bones {
            let parent = if i == 0 { None } else { Some(i - 1) };
            let t = if i == 0 {
                LocalTransform::from_translation(Vec3::new(0.0, min_y, 0.0))
            } else {
                LocalTransform::from_translation(Vec3::new(0.0, step, 0.0))
            };
            let _ = sk.add_bone(Bone::with_transform(format!("bone_{i}"), parent, t));
        }

        // Auto-weight each vertex by its height along the chain.
        let mut w = SkinWeights::new(positions.len(), bones);
        for (vi, p) in positions.iter().enumerate() {
            let s = if step > 1e-6 {
                ((p.y - min_y) / step).clamp(0.0, (bones - 1) as f32)
            } else {
                0.0
            };
            let lower = (s.floor() as usize).min(bones - 1);
            let frac = (s - lower as f32).clamp(0.0, 1.0);
            if bones == 1 || frac < 1e-3 {
                let _ = w.set_weights(vi, &[(lower, 1.0)]);
            } else {
                let upper = (lower + 1).min(bones - 1);
                let _ = w.set_weights(vi, &[(lower, 1.0 - frac), (upper, frac)]);
            }
        }

        self.rig_bind = positions;
        self.rig_skeleton = Some(sk);
        self.rig_weights = Some(w);
        self.rig_node = Some(id);
        self.rig_bone = 0;
        self.rig_angle = 0.0;
        self.status = format!("Rig created: {} bones, auto-weighted.", bones);
    }

    /// Pose the selected bone and re-skin the mesh from its bind pose. This is
    /// a live preview driven by the angle slider, so it does not push undo.
    fn rig_apply_pose(&mut self) {
        let Some(bone_count) = self.rig_skeleton.as_ref().map(|s| s.len()) else { return };
        if bone_count == 0 {
            return;
        }
        let bone = self.rig_bone.min(bone_count - 1);
        let angle = self.rig_angle;
        if let Some(sk) = self.rig_skeleton.as_mut() {
            let _ = sk.set_pose_rotation(bone, Quat::from_rotation_x(angle));
        }
        self.rig_reskin();
    }

    /// Deform the rigged mesh from the skeleton's current pose and the bound
    /// weights. The caller decides about undo (the angle slider is a live
    /// preview; an IK solve is one edit).
    fn rig_reskin(&mut self) {
        let Some(node) = self.rig_node else { return };
        let Some(skeleton) = self.rig_skeleton.as_ref() else { return };
        let Some(weights) = self.rig_weights.as_ref() else { return };
        let matrices = skeleton.skinning_matrices();
        let Ok(newpos) = skin_positions(&self.rig_bind, &matrices, weights) else { return };
        if let Ok(n) = self.scene.get_mut(node) {
            if let Some(mesh) = n.mesh_mut() {
                if mesh.positions.len() == newpos.len() {
                    mesh.positions = newpos;
                    mesh.compute_flat_normals();
                    self.dirty = true;
                }
            }
        }
    }

    /// Solve the chain from the rig's root down to the active bone so its tip
    /// reaches the IK target, then re-skin. One undo entry.
    fn rig_solve_ik(&mut self) {
        let Some(bone_count) = self.rig_skeleton.as_ref().map(|s| s.len()) else {
            self.status = "Build a rig first.".into();
            return;
        };
        if bone_count == 0 {
            self.status = "The rig has no bones.".into();
            return;
        }
        let tip = self.rig_bone.min(bone_count - 1);
        let chain: Vec<usize> = (0..=tip).collect();
        let target = self.ik_target;
        let mut solution = None;
        let mut failure = None;
        self.with_edit("Pose IK", |app| {
            let result = match app.rig_skeleton.as_mut() {
                Some(skeleton) => solve_ccd(skeleton, &chain, target, IkSettings::default()),
                None => return,
            };
            match result {
                Ok(ok) => {
                    solution = Some(ok);
                    app.rig_reskin();
                }
                Err(err) => failure = Some(err),
            }
        });
        if let Some(err) = failure {
            self.status = format!("IK failed: {err}");
            return;
        }
        let Some(solution) = solution else { return };
        self.status = format!(
            "IK: tip {:.3} from the target after {} pass(es){}.",
            solution.error,
            solution.iterations,
            if solution.reached { " (reached)" } else { " (out of reach)" }
        );
    }

    /// Set (or clear, with `None`) the active bone's hinge limit.
    ///
    /// The limit is stored on the bone — saved with the project and undone with
    /// the rest of the rig — and every pose set afterwards, including an IK
    /// solve, is held inside it.
    fn rig_set_limit(&mut self, limit: Option<JointLimit>) {
        let bone = self.rig_bone;
        let mut applied = false;
        self.with_edit("Joint Limit", |app| {
            if let Some(sk) = app.rig_skeleton.as_mut() {
                applied = sk.set_bone_limit(bone, limit).is_ok();
            }
            if applied {
                app.rig_reskin();
            }
        });
        if applied {
            self.status = match limit {
                Some(limit) => format!(
                    "Bone {bone} limited to {:.0}°..{:.0}° about X.",
                    limit.min_degrees, limit.max_degrees
                ),
                None => format!("Bone {bone} joint limit cleared."),
            };
        }
    }

    /// Return the rig (and its mesh) to the rest pose.
    fn rig_reset(&mut self) {
        let Some(node) = self.rig_node else { return };
        self.rig_angle = 0.0;
        if let Some(sk) = self.rig_skeleton.as_mut() {
            sk.reset_pose();
        }
        let bind = self.rig_bind.clone();
        if let Ok(n) = self.scene.get_mut(node) {
            if let Some(mesh) = n.mesh_mut() {
                if mesh.positions.len() == bind.len() {
                    mesh.positions = bind;
                    mesh.compute_flat_normals();
                    self.dirty = true;
                }
            }
        }
        self.status = "Rig reset to rest pose.".into();
    }

    /// Restore the mesh to its bind pose and drop the rig.
    fn rig_clear(&mut self) {
        if let Some(node) = self.rig_node {
            let bind = self.rig_bind.clone();
            if let Ok(n) = self.scene.get_mut(node) {
                if let Some(mesh) = n.mesh_mut() {
                    if mesh.positions.len() == bind.len() {
                        mesh.positions = bind;
                        mesh.compute_flat_normals();
                        self.dirty = true;
                    }
                }
            }
        }
        self.rig_skeleton = None;
        self.rig_weights = None;
        self.rig_bind.clear();
        self.rig_node = None;
        self.rig_bone = 0;
        self.rig_angle = 0.0;
        self.status = "Rig cleared.".into();
    }

    /// The rig's bone names, for the panel's picker and the statuses.
    fn rig_bone_names(&self) -> Vec<String> {
        self.rig_skeleton
            .as_ref()
            .map(|skeleton| skeleton.bones().iter().map(|bone| bone.name.clone()).collect())
            .unwrap_or_default()
    }

    /// The name of one bone, for a status ("bone 2" when it has gone).
    fn rig_bone_name(&self, bone: usize) -> String {
        self.rig_skeleton
            .as_ref()
            .and_then(|skeleton| skeleton.bone(bone).ok())
            .map(|bone| bone.name.clone())
            .unwrap_or_else(|| format!("bone {bone}"))
    }

    /// The vertex set the weight tools work on: the rigged mesh selected, the
    /// vertex level active, and at least one vertex in the element selection.
    ///
    /// Every refusal says which of the three is missing.
    fn rig_weight_target(&self) -> Result<Vec<u32>, String> {
        let Some(node) = self.rig_node else {
            return Err("Create a rig first.".into());
        };
        if self.rig_weights.is_none() {
            return Err("Create a rig first.".into());
        }
        if !self.selection.is_node_selected(node) {
            return Err("Select the rigged mesh to weigh.".into());
        }
        if self.selection.level != SelectLevel::Vertex {
            return Err("Switch to vertex level to weigh.".into());
        }
        match self.selection.selected_elements(node) {
            Some(vertices) if !vertices.is_empty() => Ok(vertices.iter().copied().collect()),
            _ => Err("Select vertices to weigh.".into()),
        }
    }

    /// Bind the selected vertices to the active bone at full weight. One undo
    /// step; a repeat that changes nothing says so and leaves the stack alone.
    fn rig_assign_weights(&mut self) {
        let vertices = match self.rig_weight_target() {
            Ok(vertices) => vertices,
            Err(message) => {
                self.status = message;
                return;
            }
        };
        let bone = self.rig_bone;
        let name = self.rig_bone_name(bone);
        let mut changed = 0usize;
        self.with_edit("Assign Weights", |app| {
            if let Some(weights) = app.rig_weights.as_mut() {
                changed = weights.assign(&vertices, bone);
            }
        });
        if changed == 0 {
            self.status = format!("{name} already binds the selected vertices.");
            return;
        }
        // The mesh shows the new weights straight away.
        self.rig_apply_pose();
        self.status = format!("Bound {changed} vertex(es) to {name}.");
    }

    /// Move [`Self::rig_weight`] of the selected vertices' influence onto the
    /// active bone. One undo step.
    fn rig_blend_weights(&mut self) {
        let vertices = match self.rig_weight_target() {
            Ok(vertices) => vertices,
            Err(message) => {
                self.status = message;
                return;
            }
        };
        let bone = self.rig_bone;
        let share = self.rig_weight.clamp(0.0, 1.0);
        let name = self.rig_bone_name(bone);
        let mut changed = 0usize;
        self.with_edit("Blend Weights", |app| {
            if let Some(weights) = app.rig_weights.as_mut() {
                changed = weights.blend(&vertices, bone, share);
            }
        });
        if changed == 0 {
            self.status = format!("Nothing to blend — {name} already holds that share.");
            return;
        }
        // The mesh shows the new weights straight away.
        self.rig_apply_pose();
        self.status = format!("Blended {share:.2} onto {name} ({changed} vertex(es)).");
    }

    /// Average the selected vertices' weights over the mesh's edges, one undo
    /// step for all passes. The untouched vertices keep their weights.
    fn rig_smooth_weights(&mut self) {
        let vertices = match self.rig_weight_target() {
            Ok(vertices) => vertices,
            Err(message) => {
                self.status = message;
                return;
            }
        };
        let edges = match self.rig_node.and_then(|node| {
            self.scene
                .get(node)
                .ok()
                .and_then(|n| n.mesh())
                .map(|mesh| mesh.edges())
        }) {
            Some(edges) => edges,
            None => {
                self.status = "The rigged node has no mesh.".into();
                return;
            }
        };
        let passes = self.rig_smooth_passes.max(1) as usize;
        let before = self.rig_weights.clone();
        self.with_edit("Smooth Weights", |app| {
            if let Some(weights) = app.rig_weights.as_ref() {
                app.rig_weights = Some(weights.smooth(&edges, &vertices, passes));
            }
        });
        if self.rig_weights == before {
            self.status = "Nothing to smooth — the neighbours agree already.".into();
            return;
        }
        // The mesh shows the new weights straight away.
        self.rig_apply_pose();
        self.status = format!(
            "Smoothed weights over {} vertex(es) ({passes} pass{}).",
            vertices.len(),
            if passes == 1 { "" } else { "es" }
        );
    }

    /// Paint the weight brush at the cursor: the rigged mesh's vertices within
    /// the brush's radius take the stroke, with the falloff folded into the
    /// amount.
    ///
    /// The brush sits on the vertex under the cursor, so it works at any
    /// selection level. `true` when the stroke reached the mesh.
    fn rig_brush_stroke(&mut self, pos: egui::Pos2, rect: egui::Rect, aspect: f32) -> bool {
        let Some(node) = self.rig_node else { return false };
        let Some(mesh) = self.scene.get(node).ok().and_then(|n| n.mesh()).cloned() else {
            return false;
        };
        let Ok(world) = self.scene.world_matrix(node) else {
            return false;
        };
        // The vertex under the cursor is where the brush sits.
        let ray = Self::pick_ray(self.camera(), pos, rect, aspect);
        let eye = self.camera().eye();
        let tol = (self.camera().distance * 0.02).max(0.01);
        let Some(hit) = viewport::pick_vertex(&mut self.scene, ray, eye, tol) else {
            return false;
        };
        let Some(point) = mesh.positions.get(hit.vertex as usize).copied() else {
            return false;
        };
        let centre = world.transform_point3(point);
        let amounts = self.rig_brush_amounts(centre, &mesh, world);
        if amounts.is_empty() {
            return false;
        }
        if self.rig_paint_weights(&amounts) == 0 {
            return false;
        }
        // The mesh shows the new weights straight away.
        self.rig_apply_pose();
        self.dirty = true;
        true
    }

    /// The vertices the brush covers: those of `mesh` within the brush's
    /// radius of `centre`, with the falloff folded into the amount.
    fn rig_brush_amounts(
        &self,
        centre: Vec3,
        mesh: &Mesh,
        world: glam::Mat4,
    ) -> Vec<(u32, f32)> {
        let radius = self.rig_brush_radius.max(1e-3);
        let strength = if self.rig_brush_subtract {
            -self.rig_weight
        } else {
            self.rig_weight
        };
        let mut amounts: Vec<(u32, f32)> = Vec::new();
        for (i, p) in mesh.positions.iter().enumerate() {
            let w = world.transform_point3(*p);
            let distance = (w - centre).length();
            if distance > radius {
                continue;
            }
            // The stroke fades out with the distance from the cursor.
            let falloff = 1.0 - distance / radius;
            amounts.push((i as u32, falloff * strength));
        }
        amounts
    }

    /// Move a brush stroke onto the active bone, and re-skin the mesh.
    ///
    /// Returns how many vertices moved.
    fn rig_paint_weights(&mut self, amounts: &[(u32, f32)]) -> usize {
        let bone = self.rig_bone;
        let mut changed = 0;
        if let Some(weights) = self.rig_weights.as_mut() {
            changed = weights.brush(amounts, bone);
        }
        changed
    }

    fn undo_edit(&mut self) {
        if let Some(snapshot) = self.undo.undo() {
            self.scene = snapshot.scene;
            *self.anim.library_mut() = snapshot.clips;
            self.restore_rig(snapshot.rig);
            self.materials = snapshot.materials;
            self.current_material = snapshot
                .current_material
                .min(self.materials.material_count().saturating_sub(1));
            self.texture_epoch += 1;
            self.selection.clear();
            self.key_selected = None;
            self.key_drag = None;
            self.dirty = true;
            self.modified = true;
            self.status = format!(
                "Undo{}",
                self.undo.undo_label().map(|l| format!(": {}", l)).unwrap_or_default()
            );
        }
    }

    fn redo_edit(&mut self) {
        if let Some(snapshot) = self.undo.redo() {
            self.scene = snapshot.scene;
            *self.anim.library_mut() = snapshot.clips;
            self.restore_rig(snapshot.rig);
            self.materials = snapshot.materials;
            self.current_material = snapshot
                .current_material
                .min(self.materials.material_count().saturating_sub(1));
            self.texture_epoch += 1;
            self.selection.clear();
            self.key_selected = None;
            self.key_drag = None;
            self.dirty = true;
            self.modified = true;
            self.status = format!(
                "Redo{}",
                self.undo.redo_label().map(|l| format!(": {}", l)).unwrap_or_default()
            );
        }
    }

    /// Import one file with the default options — the path drops take.
    ///
    /// The menu's Import… opens the options dialog first; a drop cannot wait
    /// for one, so dropped files land as the file has them.
    fn import_file(&mut self, path: PathBuf) {
        self.import_file_with(path, FileOptions::default());
    }

    /// Import one file through the plugin host's filter registry: a plugin
    /// that registers a new extension is picked up here with no app change.
    ///
    /// A path no filter knows is refused before anything is read, naming what
    /// the registry does know. The options turn every loaded mesh into the
    /// world's Y-up space and scale it, all in one undo step.
    fn import_file_with(&mut self, path: PathBuf, options: FileOptions) {
        let Some(label) = self.format_label(&path).map(str::to_string) else {
            self.status = self.unknown_format_line("Skipped", &Self::file_label(&path));
            return;
        };
        match self.plugins.import(&path) {
            Ok(mut loaded) => {
                file_options::apply_loaded(&mut loaded, options);
                let count = loaded.mesh_count();
                self.with_edit("Import", |app| {
                    for md in loaded.meshes {
                        app.scene.create_mesh(md.name, md.mesh);
                    }
                });
                self.status = format!(
                    "Imported {} mesh(es) from {} ({label}{}).",
                    count,
                    Self::file_label(&path),
                    Self::options_note(options)
                );
            }
            Err(e) => self.status = format!("Import failed: {}", e),
        }
    }

    /// Open the options dialog for an import of `path`.
    fn import_begin(&mut self, path: PathBuf) {
        self.status = format!(
            "Import {} — set its up-axis and scale.",
            Self::file_label(&path)
        );
        self.pending_file = Some(PendingFile {
            path,
            export: false,
            options: FileOptions::default(),
        });
    }

    /// Open the options dialog for an export to `path`, refusing straight away
    /// when there is nothing to export.
    fn export_begin(&mut self, path: PathBuf) {
        match self.export_candidate() {
            Ok(_) => {
                self.status = format!(
                    "Export to {} — set its up-axis and scale.",
                    Self::file_label(&path)
                );
                self.pending_file = Some(PendingFile {
                    path,
                    export: true,
                    options: FileOptions::default(),
                });
            }
            Err(message) => self.status = message,
        }
    }

    /// Run the import or export its options dialog was opened for.
    fn confirm_pending(&mut self) {
        let Some(pending) = self.pending_file.take() else {
            return;
        };
        if pending.export {
            self.export_selected_with(pending.path, pending.options);
        } else {
            self.import_file_with(pending.path, pending.options);
        }
    }

    /// Drop the pending file without touching it.
    fn cancel_pending(&mut self) {
        if self.pending_file.take().is_some() {
            self.status = "Cancelled.".to_string();
        }
    }

    // --- Project files -------------------------------------------------------
    // A project is the whole document — the scene, the material library and
    // the clips — in one file (see `openforge-project`). Import/export move
    // *meshes* through the plugin registry; these move the document.

    /// The document exactly as a file would hold it right now: the scene, the
    /// material library and the clips, plus the rig when there is one — the
    /// skeleton with its current pose, the weights, the bind positions and the
    /// node it drives.
    fn project_snapshot(&self) -> Project {
        let mut project = Project::from_parts(&self.scene, &self.materials, self.anim.library());
        project.rig = self.rig_skeleton.as_ref().map(|skeleton| ProjectRig {
            skeleton: skeleton.clone(),
            weights: self
                .rig_weights
                .clone()
                .unwrap_or_else(|| SkinWeights::new(0, 0)),
            bind: self.rig_bind.clone(),
            node: self.rig_node,
        });
        project
    }

    /// Save the document to `path` and remember it as the current project.
    fn save_project_to(&mut self, path: PathBuf) {
        let project = self.project_snapshot();
        match project.save(&path) {
            Ok(()) => {
                // The edits are in the real file now, so the autosave beside it
                // has nothing left to rescue.
                if let Err(error) = Project::discard_autosave(&path) {
                    log::warn!(
                        "could not remove the autosave beside {}: {error}",
                        path.display()
                    );
                }
                self.autosave_due = f64::INFINITY;
                self.autosave_failed = false;
                self.status = format!(
                    "Saved project to {} ({}).",
                    Self::file_label(&path),
                    project.summary().describe()
                );
                self.current_file = Some(path.clone());
                self.modified = false;
                self.remember_recent(&path);
            }
            Err(error) => {
                self.status =
                    format!("Could not save project to {}: {error}.", Self::file_label(&path));
            }
        }
    }

    /// Write unsaved edits to the autosave beside the project file when one is
    /// due, and reschedule. `now` is the frame clock's own time.
    ///
    /// Nothing is written for a document that has never been saved (there is
    /// no file to sit beside), and the first look at an edit only schedules
    /// the write, so a quick save is never preceded by a stray autosave. A
    /// failed write is reported once and retried at the next interval; a
    /// successful one is silent, because the title's star already says the
    /// document is not in its file yet.
    fn tick_autosave(&mut self, now: f64) {
        if !self.modified {
            self.autosave_due = f64::INFINITY;
            self.autosave_failed = false;
            return;
        }
        let Some(path) = self.current_file.clone() else {
            self.autosave_due = f64::INFINITY;
            return;
        };
        if self.autosave_due.is_infinite() {
            self.autosave_due = now + AUTOSAVE_INTERVAL_SECS;
            return;
        }
        if now < self.autosave_due {
            return;
        }
        self.autosave_due = now + AUTOSAVE_INTERVAL_SECS;
        match self.project_snapshot().save_autosave(&path) {
            Ok(_) => self.autosave_failed = false,
            Err(error) => {
                log::warn!(
                    "could not autosave beside {}: {error}",
                    path.display()
                );
                if !self.autosave_failed {
                    self.autosave_failed = true;
                    self.status = format!(
                        "Could not autosave beside {}: {error}.",
                        Self::file_label(&path)
                    );
                }
            }
        }
    }

    /// Note a project file as recently used, filing the list away between
    /// runs. Quiet: the caller's own status line (the save or open message)
    /// is the one the user should read.
    fn remember_recent(&mut self, path: &Path) {
        if self.settings.remember_recent(path) {
            self.store_settings();
        }
    }

    /// Write the settings file without touching the status line. `false`
    /// when there is nowhere to write, or the write failed (the reason is
    /// logged); [`Self::save_settings`] is the version that says so.
    fn store_settings(&mut self) -> bool {
        let Some(path) = self.settings_path.clone() else {
            return false;
        };
        match self.settings.save(&path) {
            Ok(()) => true,
            Err(error) => {
                log::warn!("could not save settings at {}: {error}", path.display());
                false
            }
        }
    }

    /// Save where the document was last saved (File ▸ Save Project, Ctrl+S),
    /// asking for a path when it has none yet.
    fn save_project(&mut self) {
        match self.current_file.clone() {
            Some(path) => self.save_project_to(path),
            None => self.save_project_as(),
        }
    }

    /// Ask for a path and save there (File ▸ Save Project As…, Ctrl+Shift+S).
    fn save_project_as(&mut self) {
        let extensions = vec![openforge_project::EXTENSION.to_string()];
        if let Some(path) = rfd_save_file("OpenForge project", &extensions, "project.ofproj") {
            self.save_project_to(path);
        }
    }

    /// Ask for a project file and open it (File ▸ Open Project…, Ctrl+O).
    ///
    /// The file is picked before the guard asks anything, so a cancelled
    /// dialog never leaves a question behind.
    fn open_project(&mut self) {
        let groups = vec![(
            "OpenForge project".to_string(),
            vec![openforge_project::EXTENSION.to_string()],
        )];
        if let Some(path) = rfd_pick_file(groups) {
            self.open_or_guard(path);
        }
    }

    /// Open a project file now, or park it behind the discard guard when the
    /// document has unsaved edits.
    fn open_or_guard(&mut self, path: PathBuf) {
        if self.modified {
            self.pending_guard = Some(Guard::Open(path));
        } else {
            self.open_project_from(path);
        }
    }

    /// Open one of the recent projects. A file that is no longer there says
    /// so and drops off the list rather than opening nothing.
    fn open_recent(&mut self, path: PathBuf) {
        if !path.exists() {
            self.settings.forget_recent(&path);
            self.store_settings();
            self.status = format!(
                "{} is no longer there — it was dropped from the recent list.",
                Self::file_label(&path)
            );
            return;
        }
        self.open_or_guard(path);
    }

    /// Empty the recent list (File ▸ Open Recent ▸ Clear the list).
    fn clear_recent(&mut self) {
        if self.settings.clear_recent() {
            self.status = "Cleared the recent project list.".into();
            self.store_settings();
        }
    }

    /// Replace the document with the project at `path`.
    ///
    /// Opening is a fresh start, the way New is: the selection and the undo
    /// history belong to the document being replaced, so they go with it. The
    /// rig comes from the file when it carries one (since version 2) and is
    /// cleared otherwise — a stale rig pointing at old node ids would be
    /// worse than none.
    fn open_project_from(&mut self, path: PathBuf) {
        let label = Self::file_label(&path);
        match Project::load(&path) {
            Ok(project) => {
                // A crash can leave unsaved work beside the file: recover it
                // and keep the document marked unsaved, so the recovered work
                // only stays once it is saved over the project. An autosave
                // that cannot be read does not keep the project from opening;
                // it is reported and left for the user to deal with.
                let (project, recovered, autosave_note) = match Project::load_autosave(&path) {
                    Ok(Some(autosave)) => (autosave, true, None),
                    Ok(None) => (project, false, None),
                    Err(error) => (
                        project,
                        false,
                        Some(format!("its autosave could not be read: {error}")),
                    ),
                };
                let summary = project.summary().describe();
                self.scene = project.scene;
                self.materials = Arc::new(project.materials);
                self.texture_epoch += 1;
                self.current_material = 0;
                self.anim = Player::with_library(project.clips);
                self.restore_rig(project.rig.map(|rig| RigSnapshot {
                    skeleton: rig.skeleton,
                    weights: rig.weights,
                    bind: rig.bind,
                    node: rig.node,
                }));
                self.selection.clear();
                self.undo.clear();
                self.key_selected = None;
                self.key_drag = None;
                self.current_file = Some(path.clone());
                self.modified = recovered;
                self.autosave_due = f64::INFINITY;
                self.autosave_failed = false;
                self.remember_recent(&path);
                self.dirty = true;
                self.status = match (recovered, autosave_note) {
                    (true, _) => format!(
                        "Recovered unsaved changes beside {label} ({summary}) — save to keep them."
                    ),
                    (false, Some(note)) => {
                        format!("Opened project {label} ({summary}), but {note}.")
                    }
                    (false, None) => format!("Opened project {label} ({summary})."),
                };
            }
            Err(error) => {
                self.status = format!("Could not open project {label}: {error}.");
            }
        }
    }

    /// The part a status line adds when the options were not the defaults.
    fn options_note(options: FileOptions) -> String {
        if options.is_identity() {
            String::new()
        } else {
            format!(", {:.2}× scale, {}", options.scale, options.up.label())
        }
    }

    /// Import every path a drop delivered, in order.
    ///
    /// One file reports like a menu import; a pile ends on a summary of what
    /// the drop added, so the status line answers for the whole gesture.
    fn import_files(&mut self, paths: &[PathBuf]) {
        if paths.len() == 1 {
            self.import_file(paths[0].clone());
            return;
        }
        if paths.is_empty() {
            return;
        }
        let before = self.scene.node_count();
        for path in paths {
            self.import_file(path.clone());
        }
        let added = self.scene.node_count() - before;
        self.status = format!(
            "Dropped {} file(s) — imported {added} mesh node(s).",
            paths.len()
        );
    }

    /// Import whatever files the frame's input says were dropped on the
    /// window, through the same registry the File menu uses.
    ///
    /// Runs at the end of a frame, so the status a drop leaves is the frame's
    /// own — the viewport hint must not overwrite what it just did.
    fn import_dropped_files(&mut self, ctx: &egui::Context) {
        let dropped: Vec<PathBuf> = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .filter_map(|file| file.path.clone())
                .collect()
        });
        if !dropped.is_empty() {
            self.import_files(&dropped);
        }
    }

    /// The one mesh node an export would write, or the status that refuses it.
    fn export_candidate(&self) -> Result<NodeId, String> {
        let selected: Vec<NodeId> = self.selection.selected_nodes().collect();
        let meshes = self.selected_mesh_nodes();
        match meshes.len() {
            0 if selected.is_empty() => Err("Select a mesh node to export.".into()),
            0 => Err("Selected node has no mesh.".into()),
            1 => Ok(meshes[0]),
            n => Err(format!(
                "Select one mesh to export — {n} mesh nodes selected."
            )),
        }
    }

    /// Export the one selected mesh node, naming the format in the status.
    ///
    /// The path's extension picks the filter, so one no filter knows is
    /// refused before anything is written; a selection holding more than one
    /// mesh node is refused too, rather than quietly writing one of them. The
    /// options turn the mesh back into the file's up-axis and scale.
    fn export_selected_with(&mut self, path: PathBuf, options: FileOptions) {
        let id = match self.export_candidate() {
            Ok(id) => id,
            Err(message) => {
                self.status = message;
                return;
            }
        };
        let Some(label) = self.format_label(&path).map(str::to_string) else {
            self.status =
                self.unknown_format_line("Can't export to", &Self::file_label(&path));
            return;
        };
        let Some(mut mesh) = self.mesh_copy(id) else {
            self.status = "Selected node has no mesh.".into();
            return;
        };
        // Where the object stands is part of what is exported: a cube that
        // sits at (5, 0, 0) has to land there in the file, not at the origin.
        if let Ok(world) = self.scene.world_matrix(id) {
            mesh.transform(world);
        }
        options.apply(&mut mesh, false);
        let name = self
            .scene
            .get(id)
            .map(|n| n.name.clone())
            .unwrap_or_else(|_| "mesh".into());
        let data = openforge_io::MeshData {
            name: name.clone(),
            mesh,
            material: None,
        };
        match self.plugins.export(&path, &data) {
            Ok(()) => {
                self.status = format!(
                    "Exported {name} to {} ({label}{}).",
                    Self::file_label(&path),
                    Self::options_note(options)
                )
            }
            Err(e) => self.status = format!("Export failed: {}", e),
        }
    }

    /// The label of the filter that would handle `path`'s extension.
    fn format_label(&self, path: &Path) -> Option<&str> {
        self.plugins.filters.for_path(path).map(|f| f.label())
    }

    /// Every extension the registry serves, as one readable list, for the
    /// status that turns a path down.
    fn known_extensions(&self) -> String {
        let mut extensions: Vec<&str> = self.plugins.filters.extensions().collect();
        extensions.sort_unstable();
        extensions.join(", ")
    }

    /// What a path no filter knows is told: which formats are known, or that
    /// every format plugin is off.
    fn unknown_format_line(&self, lead: &str, file: &str) -> String {
        let known = self.known_extensions();
        let why = if known.is_empty() {
            "every format plugin is disabled (see the Plugins panel)".to_string()
        } else {
            format!("no filter knows it ({known})")
        };
        format!("{lead} {file} — {why}.")
    }

    /// A path as the status should name it: the file's own name when it has
    /// one, the whole path otherwise.
    fn file_label(path: &Path) -> String {
        path.file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_else(|| path.display().to_string())
    }

    /// The window title: the document's name, a star while it holds edits
    /// that are not in a file yet, and `Untitled` for a document that has
    /// never been saved.
    fn title(&self) -> String {
        let name = match &self.current_file {
            Some(path) => Self::file_label(path),
            None => "Untitled".to_string(),
        };
        let star = if self.modified { " *" } else { "" };
        format!("OpenForge — {name}{star}")
    }

    /// Hand the window its title when it has changed, so a frame that does
    /// not touch the document sends nothing.
    fn sync_title(&mut self, ctx: &egui::Context) {
        let title = self.title();
        if self.window_title.as_deref() != Some(title.as_str()) {
            ctx.send_viewport_cmd(egui::ViewportCommand::Title(title.clone()));
            self.window_title = Some(title);
        }
    }

    /// Ask to quit (File ▸ Quit), through the discard guard.
    fn request_quit(&mut self, ctx: &egui::Context) {
        if self.modified {
            self.pending_guard = Some(Guard::Quit);
        } else {
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
    }

    /// Run the action the discard guard was holding.
    fn run_guard(&mut self, action: Guard, ctx: &egui::Context) {
        match action {
            Guard::New => self.new_scene(),
            Guard::Open(path) => self.open_project_from(path),
            Guard::Quit => ctx.send_viewport_cmd(egui::ViewportCommand::Close),
        }
    }

    /// The guard's Discard: let the held action run.
    fn discard_guard(&mut self, ctx: &egui::Context) {
        if let Some(action) = self.pending_guard.take() {
            self.run_guard(action, ctx);
        }
    }

    /// The guard's Cancel: keep the document and say so.
    fn cancel_guard(&mut self) {
        if self.pending_guard.take().is_some() {
            self.status = format!("Kept the unsaved changes to {}.", self.document_name());
        }
    }

    /// What the status line and the guard call the document: its file's
    /// name, or "This scene" while it has never been saved.
    fn document_name(&self) -> String {
        match &self.current_file {
            Some(path) => Self::file_label(path),
            None => "This scene".to_string(),
        }
    }

    /// The unsaved-changes guard: a modal that holds New, Open and Quit
    /// until the user says the edits may go.
    ///
    /// Discard runs the action and Cancel puts it back, so a stray click
    /// never loses work. There is no Save button here: saving is Ctrl+S, and
    /// a guard that opened a file dialog would have to answer what happens
    /// when *that* is cancelled.
    fn handle_guard(&mut self, ctx: &egui::Context) {
        let Some(action) = self.pending_guard.clone() else {
            return;
        };
        let name = self.document_name();
        let mut discard = false;
        let mut cancel = false;
        egui::Window::new("Unsaved changes")
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, egui::Vec2::ZERO)
            .show(ctx, |ui| {
                ui.label(format!("{name} has unsaved changes."));
                ui.label(if matches!(action, Guard::Quit) {
                    "Quit and discard them?"
                } else {
                    "Discard them?"
                });
                ui.separator();
                ui.horizontal(|ui| {
                    if ui.button("Discard").clicked() {
                        discard = true;
                    }
                    if ui.button("Cancel").clicked() {
                        cancel = true;
                    }
                });
            });
        if discard {
            self.discard_guard(ctx);
        } else if cancel {
            self.cancel_guard();
        }
    }

    /// The registered formats as file-dialog filter groups, `(label,
    /// extensions)` per filter — what the import and export dialogs offer, so
    /// a plugin's format shows up in them too.
    fn format_groups(&self) -> Vec<(String, Vec<String>)> {
        self.plugins
            .filters
            .entries()
            .map(|(_, label, extensions)| {
                (
                    label.to_string(),
                    extensions.iter().map(|e| e.to_string()).collect(),
                )
            })
            .collect()
    }

    // --- Viewport interaction ----------------------------------------------------

    /// Normalized device coordinates (`-1..1`) for a screen position inside the
    /// viewport rect.
    fn viewport_ndc(pos: egui::Pos2, rect: egui::Rect) -> glam::Vec2 {
        glam::Vec2::new(
            ((pos.x - rect.left()) / rect.width()) * 2.0 - 1.0,
            1.0 - ((pos.y - rect.top()) / rect.height()) * 2.0,
        )
    }

    /// Per-face shading for the GPU path, resolved from the material library.
    ///
    /// `openforge-render` knows nothing about materials, so the app resolves
    /// each face's slot (plus the node/face selection tint and its texture)
    /// into a linear RGB — the offscreen target is sRGB and the shader works
    /// in linear — and hands the renderer the whole list. The GPU path
    /// therefore shades per face exactly like the CPU path, including meshes
    /// that mix several slots and textured faces.
    fn node_materials(&self) -> NodeMaterials {
        let mut materials = NodeMaterials::new();
        for node in self.scene.iter().filter(|n| n.is_mesh()) {
            let selected = self.selection.is_node_selected(node.id);
            let sel_faces = self.selection.selected_faces(node.id).cloned();
            let Some(mesh) = node.mesh() else { continue };
            let faces: Vec<FaceShading> = (0..mesh.faces.len())
                .map(|face| {
                    let face_selected = sel_faces
                        .as_ref()
                        .map(|s| s.contains(&(face as u32)))
                        .unwrap_or(false);
                    let slot = node.face_material_slot(face);
                    let material = self.materials.resolve(slot);
                    let base = viewport::material_base(
                        material,
                        selected,
                        face_selected,
                    );
                    // Every map the material carries reaches the GPU as a
                    // layer; the shader reads the identity layer where there
                    // is none. The highlight and the glow ride the vertex in
                    // the material's own linear terms.
                    FaceShading {
                        color: openforge_render::gpu::linear_from_srgb_u8([base[0], base[1], base[2]]),
                        layer: viewport::face_texture(&self.materials, slot),
                        normal_layer: viewport::face_map(&self.materials, slot, MapKind::Normal),
                        specular_layer: viewport::face_map(&self.materials, slot, MapKind::Specular),
                        emissive_layer: viewport::face_map(&self.materials, slot, MapKind::Emissive),
                        specular: [
                            material.specular.x,
                            material.specular.y,
                            material.specular.z,
                            material.shininess,
                        ],
                        emissive: material.emissive.to_array(),
                    }
                })
                .collect();
            materials = materials.with_faces(node.id, faces);
        }
        materials
    }

    // --- Materials -----------------------------------------------------------------

    /// The library's textures, resampled to the size the GPU's texture array
    /// uses and packed as its layers.
    ///
    /// Every layer of a texture array shares one size, and a `Texture` can be
    /// any size (a 4x4 procedural checker, a 2048px import), so the GPU copies
    /// are resampled to [`gpu_viewport::TEXTURE_LAYER_SIZE`]. Layer order is
    /// the library's texture order.
    fn texture_layers(&self) -> Vec<TextureLayer> {
        let size = gpu_viewport::TEXTURE_LAYER_SIZE;
        self.materials
            .textures
            .iter()
            .map(|texture| {
                let resized = texture.resized(size, size);
                TextureLayer::new(resized.width, resized.height, resized.pixels)
            })
            .collect()
    }

    /// Hand the library's textures to the GPU viewport, when it has not seen
    /// this revision of the library yet.
    fn sync_gpu_textures(&mut self, state: &RenderState) {
        if self.gpu_texture_epoch == self.texture_epoch {
            return;
        }
        let layers = self.texture_layers();
        if let Some(gpu) = self.gpu.as_mut() {
            gpu.set_textures(state, &layers);
        }
        self.gpu_texture_epoch = self.texture_epoch;
    }

    /// The egui texture for library texture `index`, uploaded on first use.
    ///
    /// The CPU painter and the UV editor's background both sample through
    /// these; a library edit (see [`Self::texture_epoch`]) drops the cache and
    /// the next frame re-uploads.
    fn cpu_texture(&mut self, ctx: &egui::Context, index: usize) -> Option<egui::TextureId> {
        if self.cpu_texture_epoch != self.texture_epoch {
            self.cpu_textures.clear();
            self.cpu_texture_epoch = self.texture_epoch;
        }
        self.cpu_textures.resize(self.materials.texture_count(), None);
        let slot = self.cpu_textures.get_mut(index)?;
        if slot.is_none() {
            let texture = self.materials.textures.get(index)?;
            if texture.is_empty() {
                return None;
            }
            let image = egui::ColorImage::from_rgba_unmultiplied(
                [texture.width as usize, texture.height as usize],
                &texture.pixels,
            );
            // Linear filtering and repeat addressing mirror the GPU sampler.
            let options = egui::TextureOptions {
                magnification: egui::TextureFilter::Linear,
                minification: egui::TextureFilter::Linear,
                wrap_mode: egui::TextureWrapMode::Repeat,
                ..Default::default()
            };
            *slot = Some(ctx.load_texture(texture.name.clone(), image, options));
        }
        slot.as_ref().map(|handle| handle.id())
    }

    /// Every library texture's egui handle, for a frame that draws several.
    fn cpu_texture_ids(&mut self, ctx: &egui::Context) -> Vec<Option<egui::TextureId>> {
        (0..self.materials.texture_count())
            .map(|index| self.cpu_texture(ctx, index))
            .collect()
    }

    /// Add a procedural checkerboard to the library and return its index.
    fn add_checker_texture(&mut self) -> usize {
        let name = format!("Checker {}", self.materials.texture_count() + 1);
        let index = self.materials_mut().add_texture(Texture::checkerboard(
            name,
            256,
            32,
            [236, 236, 236, 255],
            [176, 96, 48, 255],
        ));
        self.texture_epoch += 1;
        self.dirty = true;
        index
    }

    /// Load a PNG or JPEG into the library, reporting the outcome.
    fn load_texture(&mut self, path: &std::path::Path) -> Option<usize> {
        match self.materials_mut().try_load_texture_from_file(path) {
            Ok(index) => {
                self.texture_epoch += 1;
                self.dirty = true;
                let name = self.materials.textures[index].name.clone();
                self.status = format!("Loaded texture \"{name}\" ({} x {}).", self.materials.textures[index].width, self.materials.textures[index].height);
                Some(index)
            }
            Err(e) => {
                self.status = format!("Could not load {}: {e}", path.display());
                None
            }
        }
    }

    /// Point the material the panel is editing at a library texture.
    fn map_texture_to_current(&mut self, texture: usize) {
        let name = self.materials.textures.get(texture).map(|t| t.name.clone());
        let index = self.current_material;
        if let Some(material) = self.materials_mut().materials.get_mut(index) {
            material.diffuse_map = Some(texture);
            let material_name = material.name.clone();
            self.dirty = true;
            self.modified = true;
            if let Some(name) = name {
                self.status = format!("Mapped \"{name}\" onto \"{material_name}\".");
            }
        }
    }

    /// The texture the UV editor paints behind the UVs: the selected mesh's
    /// first face's material map, falling back to the material the panel is
    /// editing so a preset can be inspected before it is assigned.
    fn uv_background_texture(&self) -> Option<usize> {
        let slot = self
            .selection
            .selected_nodes()
            .next()
            .and_then(|id| self.scene.get(id).ok().map(|n| n.face_material_slot(0)))
            .unwrap_or(self.current_material as u32);
        viewport::face_texture(&self.materials, slot)
    }

    /// Assign a library material to every selected mesh node.
    fn assign_material_to_selection(&mut self, slot: u32) {
        let ids: Vec<NodeId> = self
            .selection
            .selected_nodes()
            .filter(|id| self.scene.get(*id).map(|n| n.is_mesh()).unwrap_or(false))
            .collect();
        if ids.is_empty() {
            self.status = "Select a mesh node to assign a material to.".into();
            return;
        }
        self.with_edit("Assign Material", |app| {
            for id in ids {
                if let Ok(node) = app.scene.get_mut(id) {
                    node.assign_material(slot);
                }
            }
        });
        let name = self.materials.resolve(slot).name.clone();
        self.status = format!("Assigned \"{name}\" to {} node(s).", self.selection.node_count());
    }

    /// Assign a library material to the selected faces of every mesh node,
    /// leaving each node's other faces on the material they already had.
    ///
    /// This is the sub-object counterpart of
    /// [`assign_material_to_selection`](Self::assign_material_to_selection): a
    /// mesh can carry several materials at once, resolved per face by both
    /// viewport paths.
    fn assign_material_to_faces(&mut self, slot: u32) {
        if self.selection.level != SelectLevel::Face || self.selection.total_element_count() == 0 {
            self.status = "Switch to Face level and select faces.".into();
            return;
        }
        // Only the faces that would actually change, so a no-op assignment
        // does not push an undo entry.
        let targets: Vec<(NodeId, Vec<u32>)> = self
            .selection
            .selected_nodes()
            .filter_map(|id| {
                let node = self.scene.get(id).ok()?;
                let faces: Vec<u32> = self
                    .selection
                    .selected_elements(id)?
                    .iter()
                    .copied()
                    .filter(|&f| node.face_material_slot(f as usize) != slot)
                    .collect();
                if faces.is_empty() {
                    None
                } else {
                    Some((id, faces))
                }
            })
            .collect();
        if targets.is_empty() {
            self.status = "Those faces already use that material.".into();
            return;
        }
        let name = self.materials.resolve(slot).name.clone();
        let mut changed = 0;
        self.with_edit("Assign Material to Faces", |app| {
            for (id, faces) in &targets {
                if let Ok(node) = app.scene.get_mut(*id) {
                    if node.assign_material_to_faces(faces, slot) {
                        changed += 1;
                    }
                }
            }
        });
        let faces = targets.iter().map(|(_, f)| f.len()).sum::<usize>();
        if changed == 0 {
            self.status = "Select a mesh node to assign a material to.".into();
        } else {
            self.status = format!("Assigned \"{name}\" to {faces} face(s).");
        }
    }

    // --- Selection tools -------------------------------------------------------

    /// The word the selection statuses use for a level's elements.
    fn element_word(level: SelectLevel) -> &'static str {
        match level {
            SelectLevel::Object => "node",
            SelectLevel::Vertex => "vertex",
            SelectLevel::Edge => "edge",
            SelectLevel::Face => "face",
        }
    }

    /// The mesh nodes a Select action applies to: every selected mesh node.
    ///
    /// Sub-object selections belong to a node, so the actions that step one
    /// run on the meshes being edited, exactly like the modeling ops.
    fn selected_mesh_nodes(&self) -> Vec<NodeId> {
        self.selection
            .selected_nodes()
            .filter(|id| self.scene.get(*id).map(|n| n.is_mesh()).unwrap_or(false))
            .collect()
    }

    /// The node's mesh, cloned, for maths that reads it while the selection is
    /// updated.
    fn mesh_copy(&self, id: NodeId) -> Option<openforge_core::mesh::Mesh> {
        self.scene.get(id).ok().and_then(|n| n.mesh().cloned())
    }

    /// "Select All — 12 face(s) selected."
    fn selection_status(&self, action: &str) -> String {
        format!(
            "{action} — {} {}(s) selected.",
            self.selection.total_element_count(),
            Self::element_word(self.selection.level)
        )
    }

    /// Select every element of the current level.
    ///
    /// At the object level that is every visible node; at a sub-object level
    /// every element of the meshes being edited, through
    /// [`openforge_core::subselect::all_elements`] — the same lists the
    /// pickers answer from, so "all" is exactly what can be picked.
    fn select_all_elements(&mut self) {
        if self.selection.level == SelectLevel::Object {
            let ids: Vec<NodeId> = self
                .scene
                .iter()
                .filter(|n| n.visible)
                .map(|n| n.id)
                .collect();
            for id in ids {
                self.selection.select_node(id);
            }
            self.status = format!("Select All — {} node(s) selected.", self.selection.node_count());
            return;
        }
        let ids = self.selected_mesh_nodes();
        if ids.is_empty() {
            self.status = "Select a mesh first.".into();
            return;
        }
        let level = self.selection.level;
        for id in ids {
            let all = self.mesh_copy(id).map(|m| subselect::all_elements(&m, level));
            if let Some(all) = all {
                self.selection.set_elements(id, all);
            }
        }
        self.status = self.selection_status("Select All");
    }

    /// Drop the element selection, keeping the nodes being edited.
    fn clear_element_selection(&mut self) {
        if self.selection.level == SelectLevel::Object {
            self.selection.clear();
            self.status = "Select None — nothing selected.".into();
            return;
        }
        self.selection.clear_elements();
        self.status = format!(
            "Select None — no {}(s) selected.",
            Self::element_word(self.selection.level)
        );
    }

    /// Flip the element selection at the current level.
    fn invert_element_selection(&mut self) {
        if self.selection.level == SelectLevel::Object {
            let ids: Vec<NodeId> = self
                .scene
                .iter()
                .filter(|n| n.visible)
                .map(|n| n.id)
                .collect();
            for id in ids {
                self.selection.toggle_node(id);
            }
            self.status = format!("Invert — {} node(s) selected.", self.selection.node_count());
            return;
        }
        let ids = self.selected_mesh_nodes();
        if ids.is_empty() {
            self.status = "Select a mesh first.".into();
            return;
        }
        let level = self.selection.level;
        for id in ids {
            let current = self.selection.selected_elements(id).cloned().unwrap_or_default();
            let flipped = self
                .mesh_copy(id)
                .map(|m| subselect::invert_selection(&m, level, &current));
            if let Some(flipped) = flipped {
                self.selection.set_elements(id, flipped);
            }
        }
        self.status = self.selection_status("Invert");
    }

    /// Grow the element selection to everything adjacent to it.
    fn grow_element_selection(&mut self) {
        self.step_element_selection(true);
    }

    /// Shrink the element selection to what no outside neighbour touches.
    fn shrink_element_selection(&mut self) {
        self.step_element_selection(false);
    }

    /// One grow or shrink step on every mesh being edited.
    ///
    /// The object level has no topology to step along, and an empty element
    /// selection has no seed, so both are status messages rather than an
    /// error: the frame simply keeps showing what it showed.
    fn step_element_selection(&mut self, grow: bool) {
        if self.selection.level == SelectLevel::Object {
            self.status = "Growing and shrinking work at the vertex, edge and face levels.".into();
            return;
        }
        let ids = self.selected_mesh_nodes();
        if ids.is_empty() {
            self.status = "Select a mesh first.".into();
            return;
        }
        let level = self.selection.level;
        for id in ids {
            let current = self.selection.selected_elements(id).cloned().unwrap_or_default();
            let next = self.mesh_copy(id).map(|m| {
                if grow {
                    subselect::grow_selection(&m, level, &current)
                } else {
                    subselect::shrink_selection(&m, level, &current)
                }
            });
            if let Some(next) = next {
                self.selection.set_elements(id, next);
            }
        }
        self.status = self.selection_status(if grow { "Grow" } else { "Shrink" });
    }

    /// Add the edge loop through every selected edge (edge level only).
    fn select_edge_loops(&mut self) {
        self.walk_edge_selection(true);
    }

    /// Add the edge ring through every selected edge.
    fn select_edge_rings(&mut self) {
        self.walk_edge_selection(false);
    }

    /// Add the loop (or ring) of every selected edge to the selection.
    ///
    /// An edge-level walk, so it refuses at the other levels; each selected
    /// edge contributes its chain and the picked edges stay picked, which
    /// makes a second press a no-op.
    fn walk_edge_selection(&mut self, loop_walk: bool) {
        let name = if loop_walk { "Loop" } else { "Ring" };
        if self.selection.level != SelectLevel::Edge {
            self.status = format!("{name} is an edge-level walk — switch to the edge level first.");
            return;
        }
        let ids = self.selected_mesh_nodes();
        if ids.is_empty() {
            self.status = "Select a mesh first.".into();
            return;
        }
        let mut walked = false;
        for id in ids {
            let current = self.selection.selected_elements(id).cloned().unwrap_or_default();
            if current.is_empty() {
                continue;
            }
            walked = true;
            if let Some(mesh) = self.mesh_copy(id) {
                let mut out = current.clone();
                for &edge in &current {
                    let chain = if loop_walk {
                        subselect::edge_loop(&mesh, edge)
                    } else {
                        subselect::edge_ring(&mesh, edge)
                    };
                    out.extend(chain);
                }
                self.selection.set_elements(id, out);
            }
        }
        if !walked {
            self.status = "Select an edge to walk from.".into();
            return;
        }
        self.status = self.selection_status(name);
    }

    /// Flip **Select Through**: with it on, the picks stop asking the ID pass
    /// and answer from the projection instead, so occluded elements can be
    /// picked.
    fn toggle_select_through(&mut self) {
        self.select_through = !self.select_through;
        self.status = if self.select_through {
            "Select Through on — picks ignore occlusion (P).".into()
        } else {
            "Select Through off — picks follow the drawn frame (P).".into()
        };
    }

    /// Show or hide one node, the outliner's visibility box.
    ///
    /// The same scene edit the H shortcut makes, scaled to one node: one undo
    /// step, and hiding drops the node from the selection the way H does.
    fn set_node_visible(&mut self, id: NodeId, visible: bool) {
        let name = match self.scene.get(id) {
            Ok(node) => node.name.clone(),
            Err(_) => return,
        };
        self.with_edit(if visible { "Show Node" } else { "Hide Node" }, |app| {
            if let Ok(node) = app.scene.get_mut(id) {
                node.visible = visible;
            }
        });
        if !visible {
            self.selection.deselect_node(id);
        }
        self.status = if visible {
            format!("Shown {name}.")
        } else {
            format!("Hidden {name}.")
        };
    }

    /// Hide every selected node and drop it from the selection.
    ///
    /// Hiding is a scene edit — the undo stack records it — and the hidden
    /// node leaves the selection, so the gizmo does not sit on something the
    /// frame no longer draws.
    fn hide_selected_nodes(&mut self) {
        let ids: Vec<NodeId> = self.selection.selected_nodes().collect();
        if ids.is_empty() {
            self.status = "Select a node to hide.".into();
            return;
        }
        self.with_edit("Hide Selected", |app| {
            for id in &ids {
                if let Ok(node) = app.scene.get_mut(*id) {
                    node.visible = false;
                }
            }
        });
        for id in &ids {
            self.selection.deselect_node(*id);
        }
        self.status = format!("Hidden {} node(s).", ids.len());
    }

    /// Show only the selected nodes: everything else is hidden.
    ///
    /// The selection is kept — this is the "work on this one piece" view — and
    /// the whole thing is one undo step.
    fn isolate_selected_nodes(&mut self) {
        let keep: Vec<NodeId> = self.selection.selected_nodes().collect();
        if keep.is_empty() {
            self.status = "Select a node to isolate.".into();
            return;
        }
        let all: Vec<NodeId> = self.scene.iter().map(|n| n.id).collect();
        self.with_edit("Isolate", |app| {
            for id in &all {
                if let Ok(node) = app.scene.get_mut(*id) {
                    node.visible = keep.contains(id);
                }
            }
        });
        let hidden = all.len() - keep.len();
        self.status = format!("Isolate — {} node(s) visible, {hidden} hidden.", keep.len());
    }

    /// Make every hidden node visible again.
    fn unhide_all_nodes(&mut self) {
        let hidden: Vec<NodeId> = self
            .scene
            .iter()
            .filter(|n| !n.visible)
            .map(|n| n.id)
            .collect();
        if hidden.is_empty() {
            self.status = "Every node is already visible.".into();
            return;
        }
        self.with_edit("Unhide All", |app| {
            for id in &hidden {
                if let Ok(node) = app.scene.get_mut(*id) {
                    node.visible = true;
                }
            }
        });
        self.status = format!("Unhidden {} node(s).", hidden.len());
    }

    /// Whether any mesh node in the scene uses `slot`.
    fn material_in_use(&self, slot: u32) -> bool {
        self.scene.iter().filter(|n| n.is_mesh()).any(|n| {
            (0..n.mesh().map(|m| m.faces.len()).unwrap_or(0)).any(|f| n.face_material_slot(f) == slot)
        })
    }

    /// Append a copy of the material the panel is editing and select it.
    ///
    /// One undo step: the library and the panel's selection come back
    /// together.
    fn duplicate_current_material(&mut self) -> usize {
        let mut material = self.materials.resolve(self.current_material as u32).clone();
        material.name = format!("{} copy", material.name);
        let mut slot = self.current_material;
        self.with_edit("New Material", |app| {
            slot = app.materials_mut().add_material(material);
            app.current_material = slot;
        });
        self.status = format!("Added material \"{}\".", self.materials.materials[slot].name);
        slot
    }

    /// Remove the library's last material, if nothing uses it.
    ///
    /// Only the last entry can be removed: deleting one in the middle would
    /// renumber every slot above it and silently reassign geometry. The
    /// library rides the undo snapshot, so a delete that could dangle a slot is
    /// still refused, and an undoable one comes back with its selection.
    fn delete_current_material(&mut self) {
        let index = self.current_material;
        let last = self.materials.material_count().saturating_sub(1);
        if index == 0 || index != last {
            self.status = "Only the last material can be removed.".into();
            return;
        }
        if self.material_in_use(index as u32) {
            self.status = "That material is assigned to a mesh.".into();
            return;
        }
        let name = self.materials.materials[index].name.clone();
        self.with_edit("Delete Material", |app| {
            app.materials_mut().materials.remove(index);
            app.current_material = 0;
        });
        self.status = format!("Removed material \"{name}\".");
    }

    /// What a new gizmo drag should move: the vertices behind a sub-object
    /// selection when there is one, otherwise the selected nodes' transforms.
    fn gizmo_targets(&mut self, nodes: &[NodeId]) -> gizmo::Targets {
        let vertices = viewport::selected_vertices(&mut self.scene, &self.selection);
        if !vertices.is_empty() {
            // Soft selection is resolved once, when the drag begins: the
            // weights belong to the geometry the user grabbed.
            let soft = self.soft_selection && self.soft_radius > 0.0;
            let radius = self.soft_radius;
            return gizmo::Targets::Vertices(
                vertices
                    .into_iter()
                    .map(|(node, positions)| {
                        let soft = if soft {
                            let world = self.scene.world_matrix(node).ok();
                            let mesh = self.scene.get(node).ok().and_then(|n| n.mesh());
                            match (world, mesh) {
                                (Some(world), Some(mesh)) => {
                                    gizmo::soft_targets(mesh, world, &positions, radius)
                                }
                                _ => Vec::new(),
                            }
                        } else {
                            Vec::new()
                        };
                        gizmo::VertexTarget { node, positions, soft }
                    })
                    .collect(),
            );
        }
        gizmo::Targets::Nodes(
            nodes
                .iter()
                .filter_map(|id| self.scene.get(*id).ok().map(|n| (*id, n.transform)))
                .collect(),
        )
    }

    /// The scene point a live Move drag would land on this frame: the vertex,
    /// edge, edge midpoint or face centre nearest the cursor within
    /// [`snap::SNAP_RADIUS_PIXELS`] on screen, excluding the geometry the drag
    /// itself is carrying.
    ///
    /// `None` unless a geometry-snapping mode is in force, so nothing else pays
    /// for the scene walk.
    fn snap_target(
        &mut self,
        cursor: egui::Pos2,
        rect: egui::Rect,
        vp: glam::Mat4,
        mode: SnapMode,
    ) -> Option<viewport::SnapCandidate> {
        if !mode.snaps_to_geometry() {
            return None;
        }
        let kind = match mode {
            SnapMode::Vertex => SnapKind::Vertex,
            SnapMode::Edge => SnapKind::Edge,
            SnapMode::Midpoint => SnapKind::Midpoint,
            SnapMode::Face => SnapKind::Face,
            _ => return None,
        };
        let targets = self.gizmo.drag.as_ref()?.targets.clone();
        let (moving_nodes, moving_vertices) = targets.moving();
        let size = [rect.width(), rect.height()];
        let candidates = viewport::snap_candidates_kind(
            &mut self.scene,
            &moving_nodes,
            &moving_vertices,
            vp,
            size,
            kind,
        );
        // `project` yields viewport-relative pixels; the cursor is in window
        // space, so bring it into the same frame before measuring.
        let local = [cursor.x - rect.min.x, cursor.y - rect.min.y];
        viewport::nearest_candidate(&candidates, local, snap::SNAP_RADIUS_PIXELS)
    }

    /// The status bar's readout for a live gizmo drag — `Move X · Δ X 1.250`
    /// — with what it snapped to folded in while snapping is on (`Move X ·
    /// snap grid 0.25 · Δ X 1.250`), and `None` when no drag is in progress.
    fn drag_readout(
        &self,
        snap: snap::Snap,
        ray: openforge_core::math::Ray,
        target: Option<viewport::SnapCandidate>,
    ) -> Option<String> {
        let drag = self.gizmo.drag.as_ref()?;
        let measure = drag.anchor.measure(ray)?;
        let measure = snap::snap_measure(
            snap,
            &drag.handle.axes(),
            drag.anchor.origin,
            measure,
            target.map(|c| c.world),
        );
        let tool = match drag.mode {
            TransformMode::Move => "Move",
            TransformMode::Scale => "Scale",
            TransformMode::Rotate => "Rotate",
        };
        let what = match snap.mode {
            SnapMode::Off => String::new(),
            SnapMode::Grid => format!(" · snap grid {}", snap.grid),
            SnapMode::Vertex => " · snap vertex".to_string(),
            SnapMode::Edge => " · snap edge".to_string(),
            SnapMode::Midpoint => " · snap midpoint".to_string(),
            SnapMode::Face => " · snap face".to_string(),
        };
        Some(format!(
            "{tool} {}{what} · {}",
            drag.handle.label(),
            snap::format_measure(measure)
        ))
    }

    /// A world-space picking ray for a screen position inside the viewport.
    ///
    /// Takes the camera by reference rather than `&self` so it can be called
    /// while the scene is mutably borrowed by a tool context.
    fn pick_ray(
        camera: &Camera,
        pos: egui::Pos2,
        rect: egui::Rect,
        aspect: f32,
    ) -> openforge_core::math::Ray {
        let ndc = Self::viewport_ndc(pos, rect);
        camera.ray_from_ndc(ndc.x, ndc.y, aspect)
    }

    /// Whether the picks may run through the occluding ID pass: only a backend
    /// that has one, and only while Select Through is off.
    ///
    /// Select Through is the author asking for the *other* answer — the one
    /// the projection gives on a machine without wgpu: the nearest element
    /// under the pointer, or everything a rectangle covers, hidden behind
    /// geometry or not.
    fn occluding_picks(select_through: bool, has_backend: bool) -> bool {
        has_backend && !select_through
    }

    /// What the GPU's ID pass finds under a click, at the current selection
    /// level.
    ///
    /// `None` when there is no wgpu backend, or when the patch around the
    /// click holds no element the level can use — the caller then falls back
    /// to its own raycast. With Select Through on, it answers `None` at once:
    /// the mode is exactly the request *not* to draw a line at what the image
    /// shows, so the raycast always gets the question.
    fn gpu_pick(
        &mut self,
        render_state: Option<&RenderState>,
        rect: egui::Rect,
        pos: egui::Pos2,
        scale: f32,
        level: SelectLevel,
    ) -> Option<PickElement> {
        if !Self::occluding_picks(self.select_through, render_state.is_some() && self.gpu.is_some()) {
            return None;
        }
        let Some(state) = render_state else { return None };
        let Some(gpu) = self.gpu.as_mut() else { return None };
        let camera = gpu_viewport::orbit_camera(&self.cameras[self.active_pane]);
        let hits = gpu.pick(
            state,
            self.active_pane,
            rect,
            pos,
            scale,
            &mut self.scene,
            &camera,
        );
        gpu_viewport::chosen_hit(level, &hits)
    }

    /// The element a click resolves to: the GPU ID pass first, the CPU raycast
    /// as the fallback.
    ///
    /// The ID pass draws exactly what the frame drew, so a click can only land
    /// on geometry the image shows. The raycast answers when there is no wgpu
    /// backend, when the patch holds nothing the level can use, and for the
    /// levels the ID pass does not serve. With **Select Through** on, the
    /// raycast answers every time — a click may then land on geometry the
    /// frame hides.
    fn resolve_click(
        &mut self,
        render_state: Option<&RenderState>,
        rect: egui::Rect,
        ray: openforge_core::math::Ray,
        pos: egui::Pos2,
        scale: f32,
        level: SelectLevel,
    ) -> Option<PickElement> {
        self.gpu_pick(render_state, rect, pos, scale, level)
            .or_else(|| match level {
                SelectLevel::Face => viewport::pick_face(&mut self.scene, ray)
                    .map(|hit| PickElement::Face { node: hit.node, face: hit.face }),
                SelectLevel::Vertex => {
                    let camera = self.cameras[self.active_pane].clone();
                    let tol = (camera.distance * 0.02).max(0.01);
                    viewport::pick_vertex(&mut self.scene, ray, camera.eye(), tol)
                        .map(|hit| PickElement::Vertex { node: hit.node, vertex: hit.vertex })
                }
                SelectLevel::Edge => {
                    let tol = (self.camera().distance * 0.02).max(0.01);
                    viewport::pick_edge(&mut self.scene, ray, tol)
                        .map(|hit| PickElement::Edge { node: hit.node, edge: hit.edge })
                }
                _ => None,
            })
    }

    /// Resolve a marquee rectangle into elements: the GPU's ID pass when there
    /// is one — only it can tell hidden geometry from visible — and the CPU
    /// projection otherwise.
    ///
    /// A GPU answer is trusted as it stands, empty or not: a rectangle over
    /// empty space selects nothing, and one that covers no pixel of the target
    /// at all covers no element either. Falling back to a projection that
    /// selects through geometry would contradict the picture the click path
    /// obeys — so the projection serves a machine without wgpu, and whoever
    /// turned **Select Through** on and asked for exactly that answer.
    fn marquee_hits(
        &mut self,
        render_state: Option<&RenderState>,
        rect: egui::Rect,
        box_: egui::Rect,
        vp: Mat4,
        scale: f32,
        level: SelectLevel,
    ) -> Vec<PickElement> {
        if let (Some(state), Some(gpu)) = (render_state, self.gpu.as_mut()) {
            // Select Through sends the rectangle to the projection below, so
            // the walk through the ID pass is skipped, not re-run.
            if Self::occluding_picks(self.select_through, true) {
                let camera = gpu_viewport::orbit_camera(&self.cameras[self.active_pane]);
                return gpu
                    .pick_rect(
                        state,
                        self.active_pane,
                        rect,
                        box_.min,
                        box_.max,
                        scale,
                        &mut self.scene,
                        &camera,
                        level,
                    )
                    .unwrap_or_default();
            }
        }
        // The fallback works in viewport-local points, exactly like the
        // painter's own projection.
        let local = egui::Rect::from_min_max(
            egui::pos2(box_.min.x - rect.min.x, box_.min.y - rect.min.y),
            egui::pos2(box_.max.x - rect.min.x, box_.max.y - rect.min.y),
        );
        viewport::marquee_elements(&mut self.scene, vp, [rect.width(), rect.height()], local, level)
    }

    /// Apply what a rectangle (or a resolved click) found to the selection.
    ///
    /// A plain rectangle replaces the selection and Shift extends it; the
    /// elements go in per node, node selection included, exactly like a click.
    /// Selection only — nothing in the mesh changes, so there is nothing to
    /// undo.
    fn apply_marquee(&mut self, level: SelectLevel, hits: &[PickElement], additive: bool) {
        if !additive {
            self.selection.clear();
        }
        for hit in hits {
            if matches!(level, SelectLevel::Object) {
                self.selection.select_node(hit.node());
            } else {
                self.selection.select_elements(hit.node(), [hit.index()]);
            }
        }
        self.dirty = true;
    }

    /// Paint the live rectangle-selection drag over the viewport.
    ///
    /// A wash with a firmer edge, drawn like the gizmo overlay — on top of
    /// whichever backend painted the frame, so both show the same rectangle.
    fn paint_marquee(&self, painter: &egui::Painter) {
        let Some((a, b)) = self.marquee else { return };
        let rect = egui::Rect::from_two_pos(a, b);
        let fill = egui::Color32::from_rgba_unmultiplied(96, 156, 255, 32);
        let stroke = egui::Color32::from_rgb(120, 176, 255);
        painter.rect_filled(rect, 0.0, fill);
        painter.rect_stroke(rect, 0.0, egui::Stroke::new(1.0_f32, stroke));
    }

    /// Handle one frame of viewport interaction: camera controls, gizmo grabs,
    /// free-form tool drags and clicks.
    ///
    /// `render_state` is the wgpu device when eframe runs the wgpu backend:
    /// sub-object clicks then resolve through the renderer's ID pass first (see
    /// [`Self::gpu_pick`]), which is what makes picking match the drawn image.
    fn handle_viewport_input(
        &mut self,
        ui: &mut egui::Ui,
        rect: egui::Rect,
        render_state: Option<&RenderState>,
    ) {
        let response = ui.interact(rect, ui.id().with("viewport"), egui::Sense::click_and_drag());
        let aspect = rect.width() / rect.height().max(1.0);

        // Where the cursor points in the scene this frame, which is what the
        // pivot command works from (a ray, so it knows the depth the ground
        // plane gives it).
        self.cursor_ray = ui
            .input(|i| i.pointer.hover_pos())
            .filter(|p| rect.contains(*p))
            .map(|p| Self::pick_ray(self.camera(), p, rect, aspect));

        // Camera controls: middle mouse orbits, shift+middle pans, scroll zooms.
        let middle = response.dragged_by(egui::PointerButton::Middle);
        if middle {
            let delta = response.drag_delta();
            self.drag_camera(delta, ui.input(|i| i.modifiers.shift));
        }
        if response.hovered() {
            let scroll = ui.input(|i| i.raw_scroll_delta.y);
            if scroll.abs() > 0.0 {
                self.scroll_camera(scroll);
            }
        }

        // --- Gizmo ----------------------------------------------------------------
        // Lay the handles out once per frame: this same layout drives both the
        // hit-testing below and the painting later in the frame, so the arm that
        // lights up is exactly the arm that was grabbed.
        let size = [rect.width(), rect.height()];
        let vp = self.camera().view_proj(aspect);
        let gizmo_mode = match self.tool {
            ActiveTool::Select => None,
            ActiveTool::Move => Some(TransformMode::Move),
            ActiveTool::Scale => Some(TransformMode::Scale),
            ActiveTool::Rotate => Some(TransformMode::Rotate),
        };
        let ids: Vec<NodeId> = self.selection.selected_nodes().collect();
        // A sub-object selection is transformed about its own centroid, a node
        // selection about its bounds. While a drag is live the frame stays where
        // that drag began — otherwise the handles would chase the geometry they
        // are moving, and each frame's hit-test would be against a new origin.
        // A pivot the user placed wins over all of that.
        let origin = self
            .pivot
            .or_else(|| self.gizmo.drag.as_ref().map(|drag| drag.anchor.origin))
            .or_else(|| self.selection_centre());
        // Which way the handles point. The basis is read every frame by the
        // hit-test and the paint; a live drag keeps its own, taken when it
        // began, so a local gizmo cannot chase the object it is turning.
        let basis = self.gizmo_basis();
        let frame = match (gizmo_mode, origin) {
            (Some(_), Some(origin)) => Some(gizmo::Frame::for_camera(
                self.camera(),
                rect.height(),
                gizmo::HANDLE_PIXELS,
                origin,
                basis,
            )),
            _ => None,
        };
        self.gizmo.layout = frame.and_then(|f| {
            gizmo::Layout::build(vp, size, rect.min.to_vec2(), &f, gizmo::RING_SEGMENTS)
        });

        // Which handle is under the cursor, and what the pointer is doing. The
        // cursor has to come from the raw pointer state rather than
        // `Response::hover_pos`: a widget stops reporting itself as hovered on
        // the very frame its press starts, which is exactly the frame a grab
        // has to be recognised on.
        let (cursor, pressed, press_pos, released) = ui.input(|i| {
            (
                i.pointer.hover_pos().filter(|p| rect.contains(*p)),
                i.pointer.primary_pressed(),
                i.pointer.press_origin().filter(|p| rect.contains(*p)),
                i.pointer.any_released(),
            )
        });
        let hovered = match (gizmo_mode, self.gizmo.layout.as_ref(), cursor) {
            (Some(mode), Some(layout), Some(pos)) => layout.hit(mode, pos, gizmo::HIT_TOLERANCE),
            _ => None,
        };
        if !self.gizmo.is_dragging() && hovered != self.gizmo.hovered {
            self.gizmo.hovered = hovered;
            self.dirty = true;
        }

        // A handle grab owns the pointer for the whole gesture, so the free-form
        // tool drag below never competes with it. The grab is taken on the press
        // itself — by the time egui reports a drag the cursor has already left
        // the handle, so hit-testing then would always miss.
        let mut consumed = false;
        let mut gizmo_undo: Option<(String, Scene)> = None;
        // What a live drag reports in the status bar, if anything.
        let mut drag_readout: Option<String> = None;
        // Snapping is resolved per frame, so a held modifier takes effect the
        // moment it goes down or comes up, mid-drag. Both the gizmo and the
        // free-form tool drag below read the same resolved settings.
        let snap_now = if ui.input(|i| i.modifiers.ctrl) {
            self.snap.inverted()
        } else {
            self.snap
        };
        // A snap marker only lives for the drag that shows it.
        if !self.gizmo.is_dragging() {
            self.snap_marker = None;
        }
        if self.gizmo.is_dragging() {
            consumed = true;
            if let Some(pos) = cursor {
                let ray = Self::pick_ray(self.camera(), pos, rect, aspect);
                let snap = snap_now;
                let target = self.snap_target(pos, rect, vp, snap.mode);
                self.snap_marker = target.map(|c| rect.min + egui::vec2(c.screen[0], c.screen[1]));
                if self.gizmo.apply(&mut self.scene, ray, snap, target.map(|c| c.world)) {
                    self.dirty = true;
                }
                drag_readout = self.drag_readout(snap, ray, target);
            }
            if released {
                self.snap_marker = None;
                if let Some(label) = self.gizmo.finish() {
                    if let Some(before) = self.edit_before.take() {
                        gizmo_undo = Some((label.to_string(), before));
                    }
                }
            }
        } else if pressed {
            if let (Some(mode), Some(frame), Some(pos)) = (gizmo_mode, frame, press_pos) {
                let handle = match self.gizmo.layout.as_ref() {
                    Some(layout) => layout.hit(mode, pos, gizmo::HIT_TOLERANCE),
                    None => None,
                };
                if let Some(handle) = handle {
                    let ray = Self::pick_ray(self.camera(), pos, rect, aspect);
                    let view = self.camera().forward();
                    if let Some(anchor) =
                        gizmo::Anchor::new(mode, handle, frame.origin, frame.basis, ray, view)
                    {
                        let targets = self.gizmo_targets(&ids);
                        self.gizmo.begin(gizmo::Drag { mode, handle, anchor, targets });
                        if self.edit_before.is_none() {
                            self.edit_before = Some(self.scene.clone());
                        }
                        consumed = true;
                        self.dirty = true;
                    }
                }
            }
        }

        // The weight brush: while it is on, a drag over the rigged mesh
        // paints the active bone's weight onto the vertices under the cursor.
        // It owns the pointer, so the tools do not compete with it.
        if self.rig_brush && self.rig_skeleton.is_some() {
            let down = ui.input(|i| i.pointer.primary_down());
            if pressed {
                if let Some(pos) = press_pos {
                    // The state before the stroke, so the whole stroke is one
                    // undo step.
                    self.brush_before = Some(self.snapshot());
                    if self.rig_brush_stroke(pos, rect, aspect) {
                        consumed = true;
                    }
                }
            } else if down {
                if let Some(pos) = cursor {
                    if self.rig_brush_stroke(pos, rect, aspect) {
                        consumed = true;
                    }
                }
            }
            if released {
                if let Some(before) = self.brush_before.take() {
                    let after = self.snapshot();
                    if !after.same(&before) {
                        self.undo.push("Paint Weights", before, after);
                        self.dirty = true;
                        self.modified = true;
                    }
                }
            }
        }

        // Build the active tool and a context borrowing the scene + selection.
        let mut tool = self.active_tool();
        let level = self.selection.level;
        let mut tctx = ToolContext {
            scene: &mut self.scene,
            selection: &mut self.selection,
            // A drag spans many frames, so its state is owned by the app and
            // handed back to the tool on every frame of the gesture.
            drag: self.tool_drag.take(),
        };

        // A rectangle lives only while the primary button is held: if the
        // release never arrived as a frame of its own — the window lost the
        // pointer, say — the next frame drops it rather than leave it painted
        // over the viewport.
        if self.marquee.is_some()
            && !ui.input(|i| i.pointer.primary_down())
            && !response.drag_stopped()
        {
            self.marquee = None;
            self.dirty = true;
        }

        let mut pending_undo: Option<(String, Scene)> = None;
        // For sub-object picking we stash the click ray *and* the position it
        // landed on (the GPU pick needs the latter), and resolve both once the
        // tool context's borrows on the scene/selection are released.
        let mut click_pick: Option<(openforge_core::math::Ray, egui::Pos2)> = None;
        // A released marquee, resolved the same way once the borrows are gone.
        let mut marquee_pick: Option<(egui::Pos2, egui::Pos2)> = None;
        if let Some(pos) = response.interact_pointer_pos() {
            let ndc = Self::viewport_ndc(pos, rect);
            let camera = self.cameras[self.active_pane].clone();
            let ray = Self::pick_ray(&camera, pos, rect, aspect);
            let pointer = Pointer {
                ray,
                ndc,
                snap: snap_now.free_snap(),
            };

            // Rectangle selection: in the Select tool a primary drag draws a
            // marquee instead of reaching the tool, which only reacts to
            // clicks — and the handle grab above has already had its say.
            if !consumed && matches!(self.tool, ActiveTool::Select) {
                if response.drag_started_by(egui::PointerButton::Primary) {
                    // egui only calls a press a drag once the pointer has moved
                    // a little, so the rectangle has to start at the press
                    // origin, not at the position that decided the drag.
                    let start = ui.input(|i| i.pointer.press_origin()).unwrap_or(pos);
                    self.marquee = Some((start, pos));
                    consumed = true;
                    self.dirty = true;
                } else if response.dragged_by(egui::PointerButton::Primary) {
                    if let Some(marquee) = self.marquee.as_mut() {
                        marquee.1 = pos;
                        consumed = true;
                        self.dirty = true;
                    }
                } else if response.drag_stopped() {
                    if let Some(marquee) = self.marquee.take() {
                        consumed = true;
                        marquee_pick = Some(marquee);
                    }
                }
            }

            if !consumed && response.drag_started_by(egui::PointerButton::Primary) {
                if self.edit_before.is_none() {
                    self.edit_before = Some(tctx.scene.clone());
                }
                tool.on_pointer_down(&mut tctx, &pointer);
                self.dirty = true;
            } else if !consumed && response.dragged_by(egui::PointerButton::Primary) {
                tool.on_pointer_move(&mut tctx, &pointer);
                self.dirty = true;
            } else if !consumed && response.drag_stopped() {
                if let Some(outcome) = tool.on_pointer_up(&mut tctx, &pointer) {
                    let before = self.edit_before.take();
                    pending_undo = before.map(|b| (outcome.label, b));
                    self.dirty = true;
                }
            } else if !consumed && response.clicked() {
                if level == SelectLevel::Object {
                    // Object level: delegate to the select tool.
                    if matches!(self.tool, ActiveTool::Select) {
                        tool.on_pointer_down(&mut tctx, &pointer);
                        tool.on_pointer_up(&mut tctx, &pointer);
                        self.dirty = true;
                    }
                } else {
                    // Face/Vertex level: stash the click and pick below.
                    click_pick = Some((ray, pos));
                }
            }
        }
        // Hand the (possibly advanced) drag state back to the app.
        self.tool_drag = tctx.drag.take();
        drop(tctx);

        // Resolve a sub-object pick now that the borrows are released. The GPU
        // answers first when there is one, the CPU raycast otherwise — see
        // [`Self::resolve_click`].
        if let Some((ray, pos)) = click_pick {
            let scale = ui.ctx().pixels_per_point();
            if let Some(element) = self.resolve_click(render_state, rect, ray, pos, scale, level) {
                self.apply_marquee(level, &[element], false);
            }
        }

        // A released marquee turns into a selection: the rectangle's own
        // answer, or — when the pointer came back to where it started, leaving
        // no rectangle behind — the click that drag really was.
        if let Some((a, b)) = marquee_pick {
            let box_ = egui::Rect::from_two_pos(a, b);
            let scale = ui.ctx().pixels_per_point();
            if box_.width() <= 0.0 && box_.height() <= 0.0 {
                let ray = Self::pick_ray(self.camera(), b, rect, aspect);
                if let Some(element) = self.resolve_click(render_state, rect, ray, b, scale, level)
                {
                    self.apply_marquee(level, &[element], false);
                }
            } else {
                let additive = ui.input(|i| i.modifiers.shift);
                let hits = self.marquee_hits(render_state, rect, box_, vp, scale, level);
                self.apply_marquee(level, &hits, additive);
            }
        }

        // Record the undo entries now that the scene borrow is released. A gizmo
        // drag and a tool drag never end on the same frame, but both feed the
        // same stack — and a gesture that moved nothing leaves no entry.
        for (label, before) in [gizmo_undo, pending_undo].into_iter().flatten() {
            if !self.scene.content_eq(&before) {
                self.push_scene_edit(label, before);
            }
        }

        // A live drag reports its own measure instead of the tool hint.
        self.status = match drag_readout {
            Some(readout) => readout,
            None => match self.tool {
                ActiveTool::Select => match self.selection.level {
                    SelectLevel::Object => {
                        format!("Select — {} object(s) selected.", self.selection.node_count())
                    }
                    SelectLevel::Vertex => format!(
                        "Select — {} vertex(es) selected.",
                        self.selection.total_element_count()
                    ),
                    SelectLevel::Face => format!(
                        "Select — {} face(s) selected.",
                        self.selection.total_element_count()
                    ),
                    SelectLevel::Edge => format!(
                        "Select — {} edge(s) selected.",
                        self.selection.total_element_count()
                    ),
                },
                ActiveTool::Move => {
                    "Move — drag an axis handle, or drag the mesh in the view plane.".into()
                }
                ActiveTool::Scale => "Scale — drag an axis handle away from the centre.".into(),
                ActiveTool::Rotate => "Rotate — drag one of the axis rings.".into(),
            },
        };
    }

    fn paint_viewport(&mut self, ui: &mut egui::Ui, rect: egui::Rect, pane: usize) {
        let size = [rect.width(), rect.height()];
        let aspect = size[0] / size[1].max(1.0);
        let vp = self.cameras[pane].view_proj(aspect);
        let painter = ui.painter_at(rect);

        // Clip to the viewport.
        painter.rect_filled(rect, 0.0, egui::Color32::from_gray(24));

        // Ground grid.
        self.paint_grid(&painter, vp, rect);

        // Collect and depth-sort triangles (painter's algorithm).
        self.tris = viewport::collect_triangles(&mut self.scene, &self.selection);
        let cam = self.camera().eye();
        let mut order: Vec<(f32, usize)> = Vec::with_capacity(self.tris.len());
        for (i, t) in self.tris.iter().enumerate() {
            let centroid = (t.v[0].pos + t.v[1].pos + t.v[2].pos) / 3.0;
            order.push((centroid.distance(cam), i));
        }
        // Draw far-to-near.
        order.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

        let light = Vec3::new(0.4, 0.8, 0.5).normalize();
        // Library textures as egui handles; loaded before the loop because the
        // loop holds `self.tris` borrowed.
        let texture_ids = self.cpu_texture_ids(ui.ctx());
        for (_, i) in order {
            let t = &self.tris[i];
            let mut pts: Vec<egui::Pos2> = Vec::with_capacity(3);
            let mut behind = false;
            for v in &t.v {
                match viewport::project(vp, v.pos, size) {
                    Some((x, y, _)) => pts.push(egui::pos2(rect.left() + x, rect.top() + y)),
                    None => {
                        behind = true;
                        break;
                    }
                }
            }
            if behind || pts.len() < 3 {
                continue;
            }
            // The face's resolved material is the surface colour; selection
            // tints it towards the highlight colours.
            let material = self.materials.resolve(t.material);
            let base = viewport::material_base(material, t.selected, t.face_selected);
            // The maps at the triangle's middle. Its one per-pixel feature is
            // the diffuse texel the egui mesh interpolates, so the normal,
            // specular and emissive maps are sampled once here — resolution,
            // not behaviour: the GPU samples the same maps per fragment and
            // both take their "no map" values from `MapTexels::IDENTITY`.
            let uv_mid = (t.v[0].uv + t.v[1].uv + t.v[2].uv) / 3.0;
            let maps = openforge_materials::MapTexels::sample(&self.materials, material, uv_mid);
            // Phong shade using the shared materials crate: the material's own
            // specular colour and exponent, scaled by any specular map, with
            // its self-illumination and any emissive map added.
            let centroid = (t.v[0].pos + t.v[1].pos + t.v[2].pos) / 3.0;
            let view_dir = (cam - centroid).normalize_or_zero();
            // A normal map is relative to the triangle's own tangent frame,
            // built from its positions and UVs; a triangle without one keeps
            // the face's normal.
            let frame = openforge_materials::tangent_frame(
                (t.v[0].pos, t.v[0].uv),
                (t.v[1].pos, t.v[1].uv),
                (t.v[2].pos, t.v[2].uv),
            );
            let normal = openforge_materials::apply_normal_map(t.v[0].normal, frame, maps.normal);
            // Viewport shading mode and occlusion come from the Preferences
            // and View menu. The GPU path reads the same two values, so the
            // fallback and the wgpu frame agree in every mode.
            let opts: ShadeOptions = self.settings.shade_options();
            let mode = self.settings.shading_mode;
            let [r, g, b, _] = openforge_materials::shade_surface_configured(
                base,
                material.specular * maps.specular,
                material.emissive + maps.emissive,
                material.shininess,
                normal,
                light,
                view_dir,
                centroid.y,
                opts,
                mode,
            );
            let color = egui::Color32::from_rgb(r, g, b);
            // A textured face paints its texels through an egui mesh, which
            // multiplies them by the vertex colour (the shaded material colour
            // above) exactly like the GPU path's `color * texel * lit`. The
            // untextured faces keep the painter's polygon, which is cheaper.
            let texture = viewport::face_texture(&self.materials, t.material)
                .and_then(|index| texture_ids.get(index).copied().flatten());
            let shape = match texture {
                Some(id) => textured_triangle(
                    [pts[0], pts[1], pts[2]],
                    [t.v[0].uv, t.v[1].uv, t.v[2].uv],
                    color,
                    id,
                ),
                None => egui::Shape::convex_polygon(
                    pts,
                    color,
                    egui::Stroke::new(0.5_f32, color.gamma_multiply(0.6)),
                ),
            };
            painter.add(shape);
        }

        // Overlay selected vertices as small dots (vertex level editing aid).
        self.paint_vertex_dots(&painter, rect, pane);
        self.paint_wireframe(&painter, rect);
        // The picked edges over that, in the element highlight (edge level
        // editing aid): drawn last so the bold line wins where they overlap.
        self.paint_selected_edges(&painter, rect, pane);
        self.paint_seams(&painter, rect, pane);
        self.paint_bones(&painter, rect, pane);
        // The transform gizmo sits above the geometry so its handles stay
        // grabbable even when they overlap the mesh — and it belongs to the
        // pane the tools work through.
        if pane == self.active_pane {
            self.paint_gizmo(&painter, rect);
            self.paint_marquee(&painter);
        }

        // Overlay label: which projection this viewport shows, and what is in
        // it.
        let label = format!(
            "{}  |  {} tris  |  {} selected",
            self.cameras[pane].view.label(),
            self.tris.len(),
            self.selection.node_count()
        );
        painter.text(
            rect.left_top() + egui::vec2(8.0, 8.0),
            egui::Align2::LEFT_TOP,
            label,
            egui::FontId::monospace(12.0),
            egui::Color32::from_gray(200),
        );
    }

    /// Switch the viewport to a projection (View ▸ Viewport, or a digit).
    /// An orthographic view snaps the camera to its own angle; picking and the
    /// gizmo read the same view matrix either way, and the corner label is
    /// what tells the user which projection is showing.
    fn set_view(&mut self, view: viewport::ViewKind) {
        self.camera_mut().set_view(view);
        self.dirty = true;
    }

    /// Split the viewport area into panes, or back to one.
    fn set_layout(&mut self, layout: viewport::LayoutKind) {
        self.layout = layout;
        self.maximized = false;
        self.dirty = true;
        self.status = format!("Viewport layout: {}.", layout.label());
    }

    /// Give the active pane the whole area, or give the panes back.
    fn set_maximized(&mut self, maximized: bool) {
        self.maximized = maximized;
        self.dirty = true;
        self.status = if maximized {
            "Pane maximized.".into()
        } else {
            "Panes restored.".into()
        };
    }

    /// The camera of the pane the pointer is in — the one the tools and the
    /// picks work through.
    fn camera(&self) -> &Camera {
        &self.cameras[self.active_pane]
    }

    /// The same camera, mutably: the orbit, the pan and the zoom change the
    /// pane they happen in.
    fn camera_mut(&mut self) -> &mut Camera {
        &mut self.cameras[self.active_pane]
    }

    /// The gizmo's origin when no pivot is placed: a sub-object selection's
    /// centroid, or the bounds' centre for whole nodes. `None` when nothing is
    /// selected.
    fn selection_centre(&mut self) -> Option<Vec3> {
        let ids: Vec<NodeId> = self.selection.selected_nodes().collect();
        let bounds = self.scene.world_bounds(&ids);
        viewport::element_centroid(&mut self.scene, &self.selection)
            .or_else(|| (!bounds.is_empty()).then(|| bounds.center()))
    }

    /// The node a local gizmo takes its axes from: the first selected node, or
    /// the node whose sub-objects are being edited.
    fn local_axis_node(&self) -> Option<NodeId> {
        self.selection
            .selected_nodes()
            .next()
            .or_else(|| self.selection.selected_element_node())
    }

    /// Which way the gizmo's handles point this frame, from the axes mode.
    ///
    /// A local gizmo takes the selected node's own axes; with nothing selected
    /// (or a node that will not resolve) it falls back to the world's.
    fn gizmo_basis(&mut self) -> gizmo::Basis {
        match self.axes {
            gizmo::Axes::World => gizmo::Basis::WORLD,
            gizmo::Axes::Local => self
                .local_axis_node()
                .and_then(|id| self.scene.world_matrix(id).ok())
                .map(gizmo::Basis::of_matrix)
                .unwrap_or(gizmo::Basis::WORLD),
            gizmo::Axes::Screen => gizmo::Basis::of_camera(self.camera()),
        }
    }

    /// Switch the gizmo's axes (View ▸ Axes Mode, or the toolbar). A live drag
    /// keeps the basis it began with, so the mode cannot change under it.
    fn set_axes(&mut self, axes: gizmo::Axes) {
        if self.axes == axes || self.gizmo.is_dragging() {
            return;
        }
        self.axes = axes;
        self.status = format!("Gizmo axes: {}.", axes.label());
        self.dirty = true;
    }

    /// Set the transform pivot, which the gizmo then sits on: drags turn and
    /// scale about it whatever the selection does.
    ///
    /// Ignored while a drag is live, like a change of axes: the gesture keeps
    /// the pivot it began with.
    fn set_pivot(&mut self, pivot: Vec3, what: &str) {
        if self.gizmo.is_dragging() {
            return;
        }
        self.pivot = Some(pivot);
        self.status = format!(
            "Pivot placed {} at ({:.3}, {:.3}, {:.3}).",
            what, pivot.x, pivot.y, pivot.z
        );
        self.dirty = true;
    }

    /// Put the pivot where the cursor last pointed, on the ground plane.
    fn place_pivot_at_cursor(&mut self) {
        let Some(ray) = self.cursor_ray else {
            self.status = "Place pivot: point the cursor at the viewport first.".into();
            return;
        };
        match gizmo::ray_plane(ray, Vec3::ZERO, Vec3::Y) {
            Some(p) => self.set_pivot(p, "at the cursor"),
            None => {
                self.status = "Place pivot: the view runs along the ground plane here.".into();
            }
        }
    }

    /// Put the pivot on the selection's own centre, which freezes it where the
    /// selection is now — so a later drag turns about that point rather than
    /// following the geometry.
    fn place_pivot_at_selection(&mut self) {
        match self.selection_centre() {
            Some(p) => self.set_pivot(p, "at the selection"),
            None => self.status = "Place pivot: nothing is selected.".into(),
        }
    }

    /// Drop the pivot: the gizmo follows the selection again.
    fn clear_pivot(&mut self) {
        if self.pivot.is_none() || self.gizmo.is_dragging() {
            return;
        }
        self.pivot = None;
        self.status = "Pivot cleared — the gizmo follows the selection.".into();
        self.dirty = true;
    }

    /// Middle-drag on the viewport: orbit, or pan with Shift. The settings'
    /// multipliers apply, so Preferences can slow the camera down.
    fn drag_camera(&mut self, delta: egui::Vec2, shift: bool) {
        if shift {
            let speed = self.settings.pan_step();
            self.camera_mut().pan(delta.x * speed, delta.y * speed);
        } else {
            let speed = self.settings.orbit_step();
            self.camera_mut().orbit(delta.x * speed, delta.y * speed);
        }
        self.dirty = true;
    }

    /// Scroll on the viewport: zoom, through the settings' multiplier.
    fn scroll_camera(&mut self, scroll: f32) {
        let step = self.settings.zoom_step();
        self.camera_mut().zoom(scroll * 0.01 * step);
        self.dirty = true;
    }

    /// Paint the ground grid from the settings, returning how many lines were
    /// drawn (a line with an end off screen draws nothing). Zero while the
    /// grid is turned off.
    fn paint_grid(&self, painter: &egui::Painter, vp: glam::Mat4, rect: egui::Rect) -> usize {
        if !self.settings.show_grid {
            return 0;
        }
        let size = [rect.width(), rect.height()];
        let grid_color = egui::Color32::from_gray(45);
        let axis_x = egui::Color32::from_rgb(180, 70, 70);
        let axis_z = egui::Color32::from_rgb(70, 120, 180);
        let mut drawn = 0;
        for line in self.settings.grid_lines() {
            let (Some(a), Some(b)) = (
                viewport::project(vp, line.start, size),
                viewport::project(vp, line.end, size),
            ) else {
                continue;
            };
            let color = if line.axis {
                if line.along_x {
                    axis_z
                } else {
                    axis_x
                }
            } else {
                grid_color
            };
            painter.line_segment(
                [
                    egui::pos2(rect.left() + a.0, rect.top() + a.1),
                    egui::pos2(rect.left() + b.0, rect.top() + b.1),
                ],
                egui::Stroke::new(if line.axis { 1.5_f32 } else { 1.0_f32 }, color),
            );
            drawn += 1;
        }
        drawn
    }

    /// Put the settings that reach the egui context (the theme) in place when
    /// they changed — not every frame.
    fn apply_settings(&mut self, ctx: &egui::Context) {
        if self.applied_theme != Some(self.settings.theme) {
            self.settings.apply(ctx);
            self.applied_theme = Some(self.settings.theme);
        }
    }

    /// Put the workspace's panels where the settings file says they are.
    fn apply_workspace_panels(&mut self) {
        let panels = self.settings.panels;
        self.show_outliner = panels.outliner;
        self.show_properties = panels.properties;
        self.uv.open = panels.uv_editor;
        self.anim_open = panels.timeline;
    }

    /// The workspace as it is now: which panels are open, and how big the
    /// window is.
    ///
    /// This is what the settings file keeps, so the next start comes back with
    /// the workspace the user left.
    fn workspace_snapshot(&self) -> WorkspacePanels {
        WorkspacePanels {
            outliner: self.show_outliner,
            properties: self.show_properties,
            uv_editor: self.uv.open,
            timeline: self.anim_open,
        }
    }
}

impl eframe::App for OpenForgeApp {
    fn update(&mut self, ctx: &egui::Context, frame: &mut eframe::Frame) {
        self.draw(ctx, frame.wgpu_render_state());
    }

    /// eframe asks the app to save when the window closes, which is when the
    /// workspace's own size is worth writing down.
    fn save(&mut self, _storage: &mut dyn eframe::Storage) {
        self.remember_workspace();
    }
}

impl OpenForgeApp {
    /// One frame of the whole application surface: everything the window
    /// draws and handles, with the wgpu render state passed in rather than
    /// read from `eframe::Frame`, so a headless test drives the same frame
    /// the window does.
    fn draw(&mut self, ctx: &egui::Context, render_state: Option<&RenderState>) {
        // The window's size, for the workspace record.
        self.window_size = ctx.input(|i| {
            i.viewport()
                .inner_rect
                .map(|r| [r.width(), r.height()])
                .unwrap_or(self.window_size)
        });
        // Preferences first: the theme has to be on the context before
        // anything styles itself this frame.
        self.apply_settings(ctx);
        // The transport advances on the frame's own clock, before anything
        // paints, so the picture shows the pose it lands on. A hitch (a
        // dragged window, a sleeping machine) must not jump the clip, so the
        // step is capped.
        self.advance_animation(ctx.input(|i| i.stable_dt as f64).min(0.25));
        // Autosave rides the frame clock rather than the frame's delta: the
        // clock keeps moving while the app is idle, so unsaved work is still
        // written when nothing is being touched.
        let now = ctx.input(|i| i.time);
        self.tick_autosave(now);
        if self.modified && self.current_file.is_some() && self.autosave_due.is_finite() {
            let remaining = (self.autosave_due - now).max(0.5);
            ctx.request_repaint_after(std::time::Duration::from_secs_f64(remaining));
        }
        self.handle_menu(ctx);
        self.handle_shortcuts(ctx);
        self.handle_top_toolbar(ctx);
        // Pack the edges first (status bar lowest, then the UV editor), then
        // the side panels, and only then the central viewport, which takes what
        // is left. That order is what keeps the viewport's rect — and its mouse
        // input — clear of the bottom panels.
        self.handle_status_bar(ctx);
        self.handle_uv_editor(ctx);
        self.handle_timeline(ctx);
        self.handle_file_dialog(ctx);
        self.handle_guard(ctx);
        self.handle_side_panels(ctx);
        self.handle_preferences(ctx);
        self.handle_shortcuts_window(ctx);
        self.handle_find_window(ctx);
        self.handle_about_window(ctx);
        self.handle_central_viewport(ctx, render_state);
        self.import_dropped_files(ctx);
        // The window's own close button goes through the same guard as File
        // ▸ Quit: hold the close, ask, and close on Discard. Without edits
        // the close simply goes through.
        if ctx.input(|input| input.viewport().close_requested()) && self.modified {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            self.pending_guard = Some(Guard::Quit);
        }
        self.sync_title(ctx);
        if self.dirty {
            ctx.request_repaint();
            self.dirty = false;
        }
    }
}

impl OpenForgeApp {
    fn handle_menu(&mut self, ctx: &egui::Context) {
        egui::TopBottomPanel::top("menu").show(ctx, |ui| {
            egui::menu::bar(ui, |ui| {
                ui.menu_button("File", |ui| {
                    if ui
                        .button("New")
                        .on_hover_text("Start an empty document")
                        .clicked()
                    {
                        if self.modified {
                            self.pending_guard = Some(Guard::New);
                        } else {
                            self.new_scene();
                        }
                        ui.close_menu();
                    }
                    ui.separator();
                    if ui
                        .button("Open Project…")
                        .on_hover_text(
                            "Replace the scene, materials and clips with a project file (Ctrl+O)",
                        )
                        .clicked()
                    {
                        self.open_project();
                        ui.close_menu();
                    }
                    ui.menu_button("Open Recent", |ui| {
                        if self.settings.recent_files.is_empty() {
                            ui.add_enabled(false, egui::Button::new("No recent projects"));
                        }
                        for path in self.settings.recent_paths() {
                            let label = Self::file_label(&path);
                            if ui
                                .button(label)
                                .on_hover_text(path.display().to_string())
                                .clicked()
                            {
                                self.open_recent(path);
                                ui.close_menu();
                            }
                        }
                        if !self.settings.recent_files.is_empty() {
                            ui.separator();
                            if ui.button("Clear the list").clicked() {
                                self.clear_recent();
                                ui.close_menu();
                            }
                        }
                    });
                    if ui
                        .button("Save Project")
                        .on_hover_text(
                            "Save the scene, materials and clips to the project file (Ctrl+S)",
                        )
                        .clicked()
                    {
                        self.save_project();
                        ui.close_menu();
                    }
                    if ui
                        .button("Save Project As…")
                        .on_hover_text("Save the project under a new name (Ctrl+Shift+S)")
                        .clicked()
                    {
                        self.save_project_as();
                        ui.close_menu();
                    }
                    ui.separator();
                    if ui
                        .button("Import…")
                        .on_hover_text("Or drop model files on the window")
                        .clicked()
                    {
                        if let Some(path) = rfd_pick_file(self.format_groups()) {
                            self.import_begin(path);
                        }
                        ui.close_menu();
                    }
                    ui.menu_button("Export selected as", |ui| {
                        for (label, extensions) in self.format_groups() {
                            if ui.button(format!("{label}…")).clicked() {
                                let default_name = format!(
                                    "export.{}",
                                    extensions.first().map(String::as_str).unwrap_or("obj")
                                );
                                if let Some(path) =
                                    rfd_save_file(&label, &extensions, &default_name)
                                {
                                    self.export_begin(path);
                                }
                                ui.close_menu();
                            }
                        }
                    });
                    ui.separator();
                    if ui
                        .button("Quit")
                        .on_hover_text("Close the window (edits are guarded)")
                        .clicked()
                    {
                        self.request_quit(ctx);
                    }
                });
                ui.menu_button("Edit", |ui| {
                    let can_undo = self.undo.can_undo();
                    let can_redo = self.undo.can_redo();
                    if ui.add_enabled(can_undo, egui::Button::new("Undo")).clicked() {
                        self.undo_edit();
                        ui.close_menu();
                    }
                    if ui.add_enabled(can_redo, egui::Button::new("Redo")).clicked() {
                        self.redo_edit();
                        ui.close_menu();
                    }
                    if ui
                        .add_enabled(self.selection.node_count() > 0, egui::Button::new("Duplicate"))
                        .clicked()
                    {
                        self.duplicate_selected();
                        ui.close_menu();
                    }
                    ui.separator();
                    if ui
                        .add_enabled(self.selection.node_count() > 0, egui::Button::new("Delete"))
                        .clicked()
                    {
                        self.delete_selected();
                        ui.close_menu();
                    }
                    ui.separator();
                    if ui.button("Find and Replace…").clicked() {
                        self.find_open = true;
                        ui.close_menu();
                    }
                    if ui.button("Preferences…").clicked() {
                        self.open_preferences();
                        ui.close_menu();
                    }
                });
                ui.menu_button("Create", |ui| {
                    for kind in ["Box", "Sphere", "Cylinder", "Cone", "Plane"] {
                        if ui.button(kind).clicked() {
                            self.create_primitive(kind);
                            ui.close_menu();
                        }
                    }
                });
                ui.menu_button("Animate", |ui| {
                    if ui
                        .button("Spin Selected (2 s)")
                        .on_hover_text("One full turn about Y from each node's own pose")
                        .clicked()
                    {
                        self.add_spin_clip();
                        ui.close_menu();
                    }
                    ui.separator();
                    if ui.button("Play / Pause (Space)").clicked() {
                        self.toggle_playback();
                        ui.close_menu();
                    }
                    if ui.button("Stop").clicked() {
                        self.stop_playback();
                        ui.close_menu();
                    }
                    if ui
                        .button(format!(
                            "Timeline: {}",
                            if self.anim_open { "shown" } else { "hidden" }
                        ))
                        .clicked()
                    {
                        self.anim_open = !self.anim_open;
                        self.remember_workspace();
                        ui.close_menu();
                    }
                    if ui
                        .button(format!(
                            "Outliner: {}",
                            if self.show_outliner { "shown" } else { "hidden" }
                        ))
                        .on_hover_text("Show the scene tree on the left")
                        .clicked()
                    {
                        self.show_outliner = !self.show_outliner;
                        self.remember_workspace();
                        ui.close_menu();
                    }
                    if ui
                        .button(format!(
                            "Properties: {}",
                            if self.show_properties { "shown" } else { "hidden" }
                        ))
                        .on_hover_text("Show the properties, materials and plugins on the right")
                        .clicked()
                    {
                        self.show_properties = !self.show_properties;
                        self.remember_workspace();
                        ui.close_menu();
                    }
                });
                ui.menu_button("Game", |ui| {
                    if ui
                        .button("Add Dummy")
                        .on_hover_text("A non-rendered attach point at the selection's centre")
                        .clicked()
                    {
                        self.add_dummy();
                        ui.close_menu();
                    }
                    if ui
                        .button("Generate LODs")
                        .on_hover_text(
                            "Cluster-decimated copies tagged LOD 1–3, hidden until you isolate one",
                        )
                        .clicked()
                    {
                        self.generate_lods();
                        ui.close_menu();
                    }
                    ui.separator();
                    ui.menu_button("Set LOD", |ui| {
                        for level in 0u8..=3 {
                            if ui.button(level.to_string()).clicked() {
                                self.set_lod(Some(level));
                                ui.close_menu();
                            }
                        }
                        if ui.button("Clear").clicked() {
                            self.set_lod(None);
                            ui.close_menu();
                        }
                    });
                    ui.menu_button("Isolate LOD", |ui| {
                        for level in 0u8..=3 {
                            if ui
                                .button(level.to_string())
                                .on_hover_text("Hide everything the level does not hold (U shows it again)")
                                .clicked()
                            {
                                self.isolate_lod(level);
                                ui.close_menu();
                            }
                        }
                    });
                });
                ui.menu_button("Select", |ui| {
                    let sub_level = self.selection.level != SelectLevel::Object;
                    if ui.button("All (Ctrl+A)").clicked() {
                        self.select_all_elements();
                        ui.close_menu();
                    }
                    if ui.button("None (Ctrl+Shift+A)").clicked() {
                        self.clear_element_selection();
                        ui.close_menu();
                    }
                    if ui.button("Invert (Ctrl+I)").clicked() {
                        self.invert_element_selection();
                        ui.close_menu();
                    }
                    ui.separator();
                    if ui
                        .add_enabled(sub_level, egui::Button::new("Grow (Ctrl+Plus)"))
                        .on_hover_text("Add everything adjacent to the selection")
                        .clicked()
                    {
                        self.grow_element_selection();
                        ui.close_menu();
                    }
                    if ui
                        .add_enabled(sub_level, egui::Button::new("Shrink (Ctrl+Minus)"))
                        .on_hover_text("Drop what touches an unselected neighbour")
                        .clicked()
                    {
                        self.shrink_element_selection();
                        ui.close_menu();
                    }
                    ui.separator();
                    let edge_walk = self.selection.level == SelectLevel::Edge
                        && self.selection.total_element_count() > 0;
                    if ui
                        .add_enabled(edge_walk, egui::Button::new("Edge Loop (L)"))
                        .on_hover_text("Add the loop through every selected edge")
                        .clicked()
                    {
                        self.select_edge_loops();
                        ui.close_menu();
                    }
                    if ui
                        .add_enabled(edge_walk, egui::Button::new("Edge Ring (Shift+L)"))
                        .on_hover_text("Add the ring through every selected edge")
                        .clicked()
                    {
                        self.select_edge_rings();
                        ui.close_menu();
                    }
                });
                ui.menu_button("View", |ui| {
                    ui.menu_button("Viewport", |ui| {
                        for view in ViewKind::ALL {
                            let label =
                                format!("{} ({:?})", view.label(), view.hotkey());
                            if ui
                                .selectable_label(self.camera().view == view, label)
                                .on_hover_text(if view.is_ortho() {
                                    "Axis-aligned orthographic view"
                                } else {
                                    "The free orbit camera"
                                })
                                .clicked()
                            {
                                self.set_view(view);
                                ui.close_menu();
                            }
                        }
                    });
                    ui.menu_button("Shading", |ui| {
                        for mode in ShadingMode::ALL {
                            if ui
                                .selectable_label(self.settings.shading_mode == mode, mode.label())
                                .on_hover_text(match mode {
                                    ShadingMode::Lit => "Material colours, ambient occlusion and contact shadows",
                                    ShadingMode::Unlit => "Material colours without lighting",
                                    ShadingMode::Clay => "Neutral clay, to read the form",
                                    ShadingMode::Normals => "World-space shading normals as RGB",
                                })
                                .clicked()
                            {
                                self.settings.shading_mode = mode;
                                ui.close_menu();
                            }
                        }
                    });
                    ui.menu_button("Layout", |ui| {
                        for layout in viewport::LayoutKind::ALL {
                            if ui
                                .selectable_label(self.layout == layout, layout.label())
                                .on_hover_text(format!(
                                    "{} viewport{}",
                                    layout.panes(),
                                    if layout.panes() == 1 { "" } else { "s" }
                                ))
                                .clicked()
                            {
                                self.set_layout(layout);
                                ui.close_menu();
                            }
                        }
                        ui.separator();
                        if ui
                            .selectable_label(self.maximized, "Maximize / Restore")
                            .on_hover_text("Give the active pane the whole area, and back")
                            .clicked()
                        {
                            self.set_maximized(!self.maximized);
                            ui.close_menu();
                        }
                    });
                    ui.menu_button("Axes Mode", |ui| {
                        for axes in gizmo::Axes::ALL {
                            if ui.selectable_label(self.axes == axes, axes.label()).clicked() {
                                self.set_axes(axes);
                                ui.close_menu();
                            }
                        }
                    });
                    ui.menu_button("Pivot", |ui| {
                        if ui
                            .button("Place at Cursor")
                            .on_hover_text("Put the pivot where the cursor meets the ground plane")
                            .clicked()
                        {
                            self.place_pivot_at_cursor();
                            ui.close_menu();
                        }
                        if ui
                            .button("Place at Selection")
                            .on_hover_text("Freeze the pivot on the selection's centre")
                            .clicked()
                        {
                            self.place_pivot_at_selection();
                            ui.close_menu();
                        }
                        if ui.button("Place at Origin").clicked() {
                            self.set_pivot(Vec3::ZERO, "at the origin");
                            ui.close_menu();
                        }
                        ui.separator();
                        if ui
                            .add_enabled(self.pivot.is_some(), egui::Button::new("Clear Pivot"))
                            .on_hover_text("Let the gizmo follow the selection again")
                            .clicked()
                        {
                            self.clear_pivot();
                            ui.close_menu();
                        }
                    });
                    if ui.button("Frame All (F)").clicked() {
                        self.frame_all();
                        ui.close_menu();
                    }
                    if ui.button("UV Editor").clicked() {
                        self.uv.open = !self.uv.open;
                        self.remember_workspace();
                        ui.close_menu();
                    }
                    if ui
                        .button(format!(
                            "Select Through: {}",
                            if self.select_through { "on" } else { "off" }
                        ))
                        .on_hover_text(
                            "Picks ignore occlusion — occluded elements answer too (P)",
                        )
                        .clicked()
                    {
                        self.toggle_select_through();
                        ui.close_menu();
                    }
                    if ui
                        .button(format!("Wireframe: {}", self.wireframe.label()))
                        .on_hover_text("Cycle Off / Selection / All (Z)")
                        .clicked()
                    {
                        self.wireframe = self.wireframe.next();
                        self.dirty = true;
                        ui.close_menu();
                    }
                    if ui
                        .button(format!(
                            "Ground Grid: {}",
                            if self.settings.show_grid { "on" } else { "off" }
                        ))
                        .on_hover_text("The ground grid's step and reach live in Preferences")
                        .clicked()
                    {
                        self.settings.show_grid = !self.settings.show_grid;
                        self.dirty = true;
                        ui.close_menu();
                    }
                    if ui.button("Reset Camera").clicked() {
                        *self.camera_mut() = Camera::default();
                        self.dirty = true;
                        ui.close_menu();
                    }
                    ui.separator();
                    if ui.button("Hide Selected (H)").clicked() {
                        self.hide_selected_nodes();
                        ui.close_menu();
                    }
                    if ui.button("Isolate Selected (Shift+H)").clicked() {
                        self.isolate_selected_nodes();
                        ui.close_menu();
                    }
                    if ui.button("Unhide All (U)").clicked() {
                        self.unhide_all_nodes();
                        ui.close_menu();
                    }
                });
                ui.menu_button("Help", |ui| {
                    ui.label("OpenForge — clean-room open-source 3D modeler.");
                    ui.label("A from-scratch reimplementation of a node/scene editing model.");
                    ui.separator();
                    if ui.button("Keyboard Shortcuts…").clicked() {
                        self.open_shortcuts();
                        ui.close_menu();
                    }
                    if ui.button("About OpenForge").clicked() {
                        self.open_about();
                        ui.close_menu();
                    }
                });
            });
        });
    }

    fn handle_shortcuts(&mut self, ctx: &egui::Context) {
        // Project files. Ctrl+Shift+S is checked before Ctrl+S; egui's
        // `consume_key` matches modifiers exactly, so the two never collide.
        if ctx.input_mut(|i| {
            i.consume_key(egui::Modifiers::COMMAND | egui::Modifiers::SHIFT, egui::Key::S)
        }) {
            self.save_project_as();
        }
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, egui::Key::S)) {
            self.save_project();
        }
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, egui::Key::O)) {
            self.open_project();
        }
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, egui::Key::Z)) {
            self.undo_edit();
        }
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND | egui::Modifiers::SHIFT, egui::Key::Z)) {
            self.redo_edit();
        }
        if ctx.input(|i| i.key_pressed(egui::Key::Delete)) {
            // Level-aware delete: element-level deletes sub-objects, object
            // level deletes whole nodes.
            match self.selection.level {
                SelectLevel::Face if self.active_mesh_node().is_some() => self.delete_faces_selected(),
                _ => self.delete_selected(),
            }
        }
        if ctx.input(|i| i.key_pressed(egui::Key::F)) {
            self.frame_all();
        }
        // Viewport projections: 0 is the perspective camera, 1-6 the six
        // axis-aligned views. Held back while a text field has the keyboard,
        // so typing a number into a panel does not change the view under it.
        if !ctx.wants_keyboard_input() {
            for view in ViewKind::ALL {
                if ctx.input(|i| i.key_pressed(view.hotkey())) {
                    self.set_view(view);
                }
            }
        }
        if ctx.input(|i| i.key_pressed(egui::Key::Z)) {
            self.wireframe = self.wireframe.next();
            self.dirty = true;
        }
        // Selection tools. Ctrl+Shift+A is checked on its own: egui's
        // `consume_key` matches modifiers exactly, so the two never collide.
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND | egui::Modifiers::SHIFT, egui::Key::A)) {
            self.clear_element_selection();
        }
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, egui::Key::A)) {
            self.select_all_elements();
        }
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, egui::Key::I)) {
            self.invert_element_selection();
        }
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, egui::Key::Plus))
            || ctx.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, egui::Key::Equals))
        {
            self.grow_element_selection();
        }
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, egui::Key::Minus)) {
            self.shrink_element_selection();
        }
        // Edge walks: the loop through the picked edges, the ring with Shift.
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::SHIFT, egui::Key::L)) {
            self.select_edge_rings();
        }
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::L)) {
            self.select_edge_loops();
        }
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::P)) {
            self.toggle_select_through();
        }
        // Space is the transport: start and pause the animation.
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Space)) {
            self.toggle_playback();
        }
        // Visibility.
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::SHIFT, egui::Key::H)) {
            self.isolate_selected_nodes();
        }
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::H)) {
            self.hide_selected_nodes();
        }
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::U)) {
            self.unhide_all_nodes();
        }
        // Snapping: G cycles Off → Grid → Vertex → Edge → Midpoint → Face.
        if ctx.input(|i| i.key_pressed(egui::Key::G)) {
            self.snap.mode = self.snap.mode.next();
            self.dirty = true;
        }
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, egui::Key::D)) {
            self.duplicate_selected();
        }
        // Tool hotkeys — through the registry, so a hotkey for a disabled
        // tool refuses out loud rather than leaving a dead selection. The keys
        // are the same `ActiveTool::hotkey` the toolbar prints and the
        // shortcuts window lists, so the three cannot drift apart.
        for tool in ActiveTool::all() {
            if ctx.input(|i| i.key_pressed(tool.hotkey())) {
                self.activate_tool(tool);
            }
        }
        // Modeling hotkeys (sub-object ops).
        if ctx.input(|i| i.key_pressed(egui::Key::X)) {
            self.extrude_selected(0.5);
        }
        if ctx.input(|i| i.key_pressed(egui::Key::I)) {
            self.inset_selected(0.3);
        }
        if ctx.input(|i| i.key_pressed(egui::Key::O)) {
            self.poke_selected();
        }
        if ctx.input(|i| i.key_pressed(egui::Key::S)) {
            self.subdivide_selected();
        }
        if ctx.input(|i| i.key_pressed(egui::Key::V)) {
            self.weld_selected(0.001);
        }
        // MeshOps hotkeys: bevel (faces), triangulate, flip, mirror.
        if ctx.input(|i| i.key_pressed(egui::Key::B)) {
            self.bevel_selected(0.5);
        }
        if ctx.input(|i| i.key_pressed(egui::Key::T)) {
            self.triangulate_selected();
        }
        if ctx.input(|i| i.key_pressed(egui::Key::N)) {
            self.flip_normals_selected();
        }
        if ctx.input(|i| i.key_pressed(egui::Key::M)) {
            self.mirror_selected(Vec3::X);
        }
    }

    fn handle_top_toolbar(&mut self, ctx: &egui::Context) {
        egui::TopBottomPanel::top("toolbar").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.label("Tools:");
                for (tool, name, description) in self.tool_entries() {
                    let label = format!("{name} ({:?})", tool.hotkey());
                    if ui
                        .selectable_label(self.tool == tool, label)
                        .on_hover_text(description)
                        .clicked()
                    {
                        self.activate_tool(tool);
                    }
                }
                ui.separator();
                ui.label("Level:");
                let level_before = self.selection.level;
                ui.selectable_value(&mut self.selection.level, SelectLevel::Object, "Object");
                ui.selectable_value(&mut self.selection.level, SelectLevel::Vertex, "Vertex");
                ui.selectable_value(&mut self.selection.level, SelectLevel::Face, "Face");
                if self.selection.level != level_before {
                    // Element indices are level-specific: keeping them would read
                    // a face index as a vertex index, and the next drag would
                    // transform the wrong thing.
                    self.selection.clear_elements();
                    self.dirty = true;
                }
                ui.separator();
                if ui.button("Frame All").clicked() {
                    self.frame_all();
                }
                if ui
                    .selectable_label(self.uv.open, "UV Editor")
                    .on_hover_text("Show the UV editor panel")
                    .clicked()
                {
                    self.uv.open = !self.uv.open;
                    self.remember_workspace();
                }
                ui.separator();
                ui.label("Snap:");
                for mode in SnapMode::ALL {
                    let hover = match mode {
                        SnapMode::Off => "Free transforms (hold Ctrl to snap to the grid)",
                        SnapMode::Grid => {
                            "Land on grid values; rotations and scales snap to their steps (hold Ctrl to turn off)"
                        }
                        SnapMode::Vertex => {
                            "Move lands the grabbed point on the vertex under the cursor (hold Ctrl to turn off)"
                        }
                        SnapMode::Edge => {
                            "Move lands the grabbed point on the nearest point of an edge (hold Ctrl to turn off)"
                        }
                        SnapMode::Midpoint => {
                            "Move lands the grabbed point on an edge midpoint (hold Ctrl to turn off)"
                        }
                        SnapMode::Face => {
                            "Move lands the grabbed point on a face centre (hold Ctrl to turn off)"
                        }
                    };
                    if ui
                        .selectable_label(self.snap.mode == mode, mode.label())
                        .on_hover_text(hover)
                        .clicked()
                    {
                        self.snap.mode = mode;
                    }
                }
                if self.snap.mode == SnapMode::Grid {
                    ui.add(
                        egui::DragValue::new(&mut self.snap.grid)
                            .speed(0.01)
                            .range(0.01..=10.0)
                            .fixed_decimals(2)
                            .prefix("step "),
                    )
                    .on_hover_text("World units between grid values");
                    let mut degrees = self.snap.angle.to_degrees();
                    if ui
                        .add(
                            egui::DragValue::new(&mut degrees)
                                .speed(0.5)
                                .range(1.0..=90.0)
                                .fixed_decimals(0)
                                .suffix("°"),
                        )
                        .on_hover_text("Degrees per rotation step")
                        .changed()
                    {
                        self.snap.angle = degrees.to_radians();
                    }
                    ui.add(
                        egui::DragValue::new(&mut self.snap.factor)
                            .speed(0.01)
                            .range(0.01..=1.0)
                            .fixed_decimals(2)
                            .prefix("× "),
                    )
                    .on_hover_text("Scale factor step");
                }
                ui.separator();
                ui.label("Axes:");
                for axes in gizmo::Axes::ALL {
                    let hover = match axes {
                        gizmo::Axes::World => "Handles along the world's own axes",
                        gizmo::Axes::Local => {
                            "Handles along the selected object's axes, so a turned object moves the way it faces"
                        }
                        gizmo::Axes::Screen => {
                            "Handles along the screen's axes — right, up and the view direction"
                        }
                    };
                    if ui
                        .selectable_label(self.axes == axes, axes.label())
                        .on_hover_text(hover)
                        .clicked()
                    {
                        self.set_axes(axes);
                    }
                }
                ui.separator();
                if ui
                    .checkbox(&mut self.soft_selection, "Soft")
                    .on_hover_text(
                        "Proportional editing: a sub-object drag carries the vertices within \
                         the radius too, fading out with the distance",
                    )
                    .clicked()
                {
                    self.status = if self.soft_selection {
                        format!("Soft selection on, radius {}.", self.soft_radius)
                    } else {
                        "Soft selection off.".to_string()
                    };
                }
                if self.soft_selection {
                    ui.add(
                        egui::DragValue::new(&mut self.soft_radius)
                            .speed(0.02)
                            .range(0.01..=100.0)
                            .fixed_decimals(2)
                            .prefix("r "),
                    )
                    .on_hover_text("World-unit radius of the falloff");
                }
            });
            // Second row: selection tools, at every level.
            ui.separator();
            ui.horizontal(|ui| {
                ui.label("Select:");
                let sub_level = self.selection.level != SelectLevel::Object;
                let has_mesh = self.active_mesh_node().is_some();
                let edge_walk = self.selection.level == SelectLevel::Edge
                    && self.selection.total_element_count() > 0;
                if ui
                    .button("All")
                    .on_hover_text("Select everything at the current level (Ctrl+A)")
                    .clicked()
                {
                    self.select_all_elements();
                }
                if ui
                    .add_enabled(!self.selection.is_empty(), egui::Button::new("None"))
                    .on_hover_text("Drop the selection (Ctrl+Shift+A)")
                    .clicked()
                {
                    self.clear_element_selection();
                }
                if ui
                    .add_enabled(!self.selection.is_empty(), egui::Button::new("Invert"))
                    .on_hover_text("Flip the selection (Ctrl+I)")
                    .clicked()
                {
                    self.invert_element_selection();
                }
                if ui
                    .add_enabled(has_mesh && sub_level, egui::Button::new("Grow"))
                    .on_hover_text("Add everything adjacent to the selection (Ctrl+Plus)")
                    .clicked()
                {
                    self.grow_element_selection();
                }
                if ui
                    .add_enabled(has_mesh && sub_level, egui::Button::new("Shrink"))
                    .on_hover_text("Drop what touches an unselected neighbour (Ctrl+Minus)")
                    .clicked()
                {
                    self.shrink_element_selection();
                }
                if ui
                    .add_enabled(edge_walk, egui::Button::new("Loop"))
                    .on_hover_text("Add the edge loop through the selected edges (L)")
                    .clicked()
                {
                    self.select_edge_loops();
                }
                if ui
                    .add_enabled(edge_walk, egui::Button::new("Ring"))
                    .on_hover_text("Add the edge ring through the selected edges (Shift+L)")
                    .clicked()
                {
                    self.select_edge_rings();
                }
            });
            // Third row: sub-object modeling operations.
            ui.separator();
            ui.horizontal(|ui| {
                ui.label("Model:");
                let has_mesh = self.active_mesh_node().is_some();
                let has_faces = has_mesh && self.selection.total_element_count() > 0
                    && self.selection.level == SelectLevel::Face;
                if ui
                    .add_enabled(has_faces, egui::Button::new("Extrude (X)"))
                    .on_hover_text("Extrude selected faces outward")
                    .clicked()
                {
                    self.extrude_selected(0.5);
                }
                if ui
                    .add_enabled(has_faces, egui::Button::new("Inset (I)"))
                    .on_hover_text("Inset selected faces")
                    .clicked()
                {
                    self.inset_selected(0.3);
                }
                if ui
                    .add_enabled(has_faces, egui::Button::new("Poke (O)"))
                    .on_hover_text("Poke selected faces to their centroid")
                    .clicked()
                {
                    self.poke_selected();
                }
                if ui
                    .add_enabled(has_faces, egui::Button::new("Subdivide (S)"))
                    .on_hover_text("Subdivide selected faces into quads")
                    .clicked()
                {
                    self.subdivide_selected();
                }
                if ui
                    .add_enabled(has_mesh, egui::Button::new("Weld (V)"))
                    .on_hover_text("Weld coincident vertices")
                    .clicked()
                {
                    self.weld_selected(0.001);
                }
                if ui
                    .add_enabled(has_faces, egui::Button::new("Delete Faces"))
                    .on_hover_text("Delete selected faces")
                    .clicked()
                {
                    self.delete_faces_selected();
                }
                if ui
                    .add_enabled(has_faces, egui::Button::new("Bevel (B)"))
                    .on_hover_text("Chamfer the vertices of the selected faces")
                    .clicked()
                {
                    self.bevel_selected(0.5);
                }
                if ui
                    .add_enabled(has_mesh, egui::Button::new("Triangulate (T)"))
                    .on_hover_text("Convert every face to triangles")
                    .clicked()
                {
                    self.triangulate_selected();
                }
                if ui
                    .add_enabled(has_mesh, egui::Button::new("Flip Normals (N)"))
                    .on_hover_text("Reverse face winding and normals")
                    .clicked()
                {
                    self.flip_normals_selected();
                }
                if ui
                    .add_enabled(has_mesh, egui::Button::new("Mirror X (M)"))
                    .on_hover_text("Duplicate the mesh mirrored across the X plane")
                    .clicked()
                {
                    self.mirror_selected(Vec3::X);
                }
                if ui
                    .add_enabled(has_mesh, egui::Button::new("Mirror Y"))
                    .on_hover_text("Duplicate the mesh mirrored across the Y plane")
                    .clicked()
                {
                    self.mirror_selected(Vec3::Y);
                }
                if ui
                    .add_enabled(has_mesh, egui::Button::new("Mirror Z"))
                    .on_hover_text("Duplicate the mesh mirrored across the Z plane")
                    .clicked()
                {
                    self.mirror_selected(Vec3::Z);
                }
            });
            // Fourth row: deformers and boolean operations.
            ui.separator();
            ui.horizontal(|ui| {
                let has_mesh = self.active_mesh_node().is_some();
                ui.label("Deform:");
                ui.label("Axis:");
                ui.selectable_value(&mut self.deform_axis, 0, "X");
                ui.selectable_value(&mut self.deform_axis, 1, "Y");
                ui.selectable_value(&mut self.deform_axis, 2, "Z");
                ui.add(
                    egui::Slider::new(&mut self.deform_amount, -3.0..=3.0)
                        .fixed_decimals(2)
                        .text("Amount"),
                );
                if ui
                    .add_enabled(has_mesh, egui::Button::new("Taper"))
                    .on_hover_text("Narrow one end along the axis (factor)")
                    .clicked()
                {
                    self.deform_selected("Taper");
                }
                if ui
                    .add_enabled(has_mesh, egui::Button::new("Twist"))
                    .on_hover_text("Twist around the axis (radians)")
                    .clicked()
                {
                    self.deform_selected("Twist");
                }
                if ui
                    .add_enabled(has_mesh, egui::Button::new("Bend"))
                    .on_hover_text("Bend into an arc (radians)")
                    .clicked()
                {
                    self.deform_selected("Bend");
                }
                ui.separator();
                ui.label("Boolean:");
                let two_meshes = self
                    .selection
                    .selected_nodes()
                    .filter(|id| self.scene.get(*id).map(|n| n.is_mesh()).unwrap_or(false))
                    .count()
                    >= 2;
                for (label, kind) in [("Union", "Union"), ("Subtract", "Subtract"), ("Intersect", "Intersect")] {
                    if ui
                        .add_enabled(two_meshes, egui::Button::new(label))
                        .on_hover_text("Combine the two selected meshes (the second is consumed)")
                        .clicked()
                    {
                        self.boolean_selected(kind);
                    }
                }
                ui.separator();
                ui.add(
                    egui::DragValue::new(&mut self.shave_depth)
                        .speed(0.05)
                        .range(0.01..=10.0)
                        .fixed_decimals(2),
                )
                .on_hover_text("Depth removed by Shave");
                let has_face = self
                    .selection
                    .selected_element_node()
                    .or_else(|| self.active_mesh_node())
                    .is_some();
                if ui
                    .add_enabled(has_face, egui::Button::new("Shave"))
                    .on_hover_text("Remove a slab from the first selected face, capping the result")
                    .clicked()
                {
                    self.shave_selected_face();
                }
            });
            // Fourth row: rigging and skinning.
            ui.separator();
            ui.horizontal(|ui| {
                let has_mesh = self.active_mesh_node().is_some();
                let has_rig = self.rig_skeleton.is_some();
                ui.label("Rig:");
                ui.label("Bones:");
                ui.add(egui::DragValue::new(&mut self.rig_bones).range(1..=16));
                if ui
                    .add_enabled(has_mesh, egui::Button::new("Create Rig"))
                    .on_hover_text("Build a bone chain along Y and auto-weight the active mesh")
                    .clicked()
                {
                    self.rig_create();
                }
                if has_rig {
                    let bone_count = self.rig_skeleton.as_ref().map(|s| s.len()).unwrap_or(0);
                    self.rig_bone = self.rig_bone.min(bone_count.saturating_sub(1));
                    ui.label("Bone:");
                    let names = self.rig_bone_names();
                    egui::ComboBox::from_id_salt("rig-bone")
                        .selected_text(
                            names
                                .get(self.rig_bone)
                                .cloned()
                                .unwrap_or_else(|| self.rig_bone.to_string()),
                        )
                        .show_ui(ui, |ui| {
                            for (index, name) in names.iter().enumerate() {
                                ui.selectable_value(&mut self.rig_bone, index, name);
                            }
                        });
                    let posed = ui
                        .add(
                            egui::Slider::new(&mut self.rig_angle, -3.0..=3.0)
                                .fixed_decimals(2)
                                .text("Angle"),
                        )
                        .changed();
                    if posed {
                        self.rig_apply_pose();
                    }
                    // Hinge limit about the slider's axis: the angle slider and
                    // the IK solve both stay inside it.
                    let current = self
                        .rig_skeleton
                        .as_ref()
                        .and_then(|sk| sk.bones().get(self.rig_bone))
                        .and_then(|bone| bone.limit);
                    if let Some(limit) = current {
                        self.rig_limit_min = limit.min_degrees;
                        self.rig_limit_max = limit.max_degrees;
                    }
                    let mut limited = current.is_some();
                    ui.horizontal(|ui| {
                        if ui
                            .checkbox(&mut limited, "Limit")
                            .on_hover_text(
                                "Hold this bone's swing about X inside a range; IK cannot \
                                 fold past it",
                            )
                            .changed()
                        {
                            let limit = if limited {
                                Some(JointLimit::new(
                                    Vec3::X,
                                    self.rig_limit_min,
                                    self.rig_limit_max,
                                ))
                            } else {
                                None
                            };
                            self.rig_set_limit(limit);
                        }
                        if limited {
                            let mut min = self.rig_limit_min;
                            let mut max = self.rig_limit_max;
                            let changed = ui
                                .add(
                                    egui::DragValue::new(&mut min)
                                        .range(-180.0..=180.0)
                                        .speed(0.5)
                                        .suffix("°"),
                                )
                                .changed()
                                | ui.add(
                                    egui::DragValue::new(&mut max)
                                        .range(-180.0..=180.0)
                                        .speed(0.5)
                                        .suffix("°"),
                                )
                                .changed();
                            if changed {
                                self.rig_limit_min = min.min(max);
                                self.rig_limit_max = min.max(max);
                                self.rig_set_limit(Some(JointLimit::new(
                                    Vec3::X,
                                    self.rig_limit_min,
                                    self.rig_limit_max,
                                )));
                            }
                        }
                    });
                    if ui
                        .button("Reset")
                        .on_hover_text("Return the rig to its rest pose")
                        .clicked()
                    {
                        self.rig_reset();
                    }
                    if ui.button("Clear").clicked() {
                        self.rig_clear();
                    }
                }
            });
            // IK: swing the chain above the active bone to a point.
            if self.rig_skeleton.is_some() {
                ui.separator();
                ui.horizontal(|ui| {
                    ui.label("IK to:");
                    ui.add(
                        egui::DragValue::new(&mut self.ik_target.x)
                            .speed(0.05)
                            .prefix("x "),
                    );
                    ui.add(
                        egui::DragValue::new(&mut self.ik_target.y)
                            .speed(0.05)
                            .prefix("y "),
                    );
                    ui.add(
                        egui::DragValue::new(&mut self.ik_target.z)
                            .speed(0.05)
                            .prefix("z "),
                    );
                    if ui
                        .button("Solve")
                        .on_hover_text(
                            "Turn the chain from the root to the active bone so its tip \
                             reaches this point (rotations only, so the bones keep their length)",
                        )
                        .clicked()
                    {
                        self.rig_solve_ik();
                    }
                });
            }
            // Fifth row: skin weights, over the vertex selection.
            if self.rig_skeleton.is_some() {
                ui.separator();
                ui.horizontal(|ui| {
                    ui.label("Weights:");
                    ui.add(
                        egui::DragValue::new(&mut self.rig_weight)
                            .range(0.0..=1.0)
                            .speed(0.01)
                            .fixed_decimals(2),
                    )
                    .on_hover_text("The share Blend moves onto the active bone");
                    if ui
                        .button("Assign")
                        .on_hover_text("Bind the selected vertices to the active bone (weight 1)")
                        .clicked()
                    {
                        self.rig_assign_weights();
                    }
                    if ui
                        .button("Blend")
                        .on_hover_text(
                            "Move that share of the selected vertices' influence onto the active bone",
                        )
                        .clicked()
                    {
                        self.rig_blend_weights();
                    }
                    ui.add(egui::DragValue::new(&mut self.rig_smooth_passes).range(1..=8))
                        .on_hover_text("How many passes Smooth runs");
                    if ui
                        .button("Smooth")
                        .on_hover_text("Average the selected vertices' weights over the mesh edges")
                        .clicked()
                    {
                        self.rig_smooth_weights();
                    }
                    ui.separator();
                    ui.checkbox(&mut self.rig_brush, "Paint")
                        .on_hover_text("Drag over the mesh to paint the active bone's weight");
                    if self.rig_brush {
                        ui.add(
                            egui::DragValue::new(&mut self.rig_brush_radius)
                                .range(0.01..=10.0)
                                .speed(0.01)
                                .fixed_decimals(2),
                        )
                        .on_hover_text("The brush's radius, in world units");
                        ui.checkbox(&mut self.rig_brush_subtract, "Subtract")
                            .on_hover_text("Take the weight away instead of adding it");
                    }
                });
            }
        });
    }

    /// The import/export options dialog: the chosen file's name, its up-axis,
    /// its scale, and Import/Export or Cancel.
    ///
    /// Drawn while a file waits; nothing is read or written until the
    /// confirming button is clicked.
    fn handle_file_dialog(&mut self, ctx: &egui::Context) {
        if self.pending_file.is_none() {
            return;
        }
        let mut confirmed = false;
        let mut cancelled = false;
        {
            let pending = self.pending_file.as_mut().expect("checked above");
            egui::Window::new(if pending.export {
                "Export options"
            } else {
                "Import options"
            })
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, egui::Vec2::ZERO)
            .show(ctx, |ui| {
                ui.label(Self::file_label(&pending.path));
                ui.horizontal(|ui| {
                    ui.label("Up-axis:");
                    for axis in [UpAxis::Y, UpAxis::Z, UpAxis::X] {
                        ui.selectable_value(&mut pending.options.up, axis, axis.label());
                    }
                });
                ui.horizontal(|ui| {
                    ui.label("Scale:");
                    ui.add(
                        egui::DragValue::new(&mut pending.options.scale)
                            .range(0.001..=1000.0)
                            .speed(0.01),
                    );
                });
                ui.separator();
                ui.horizontal(|ui| {
                    if ui
                        .button(if pending.export { "Export" } else { "Import" })
                        .clicked()
                    {
                        confirmed = true;
                    }
                    if ui.button("Cancel").clicked() {
                        cancelled = true;
                    }
                });
            });
        }
        if confirmed {
            self.confirm_pending();
        } else if cancelled {
            self.cancel_pending();
        }
    }

    /// Open the Preferences window (Edit ▸ Preferences…).
    fn open_preferences(&mut self) {
        self.preferences_open = true;
    }

    /// Read the preferences file back in. `true` when it was there and
    /// parsed; a missing or unparsable file leaves the defaults.
    fn load_settings(&mut self) -> bool {
        let Some(path) = self.settings_path.clone() else {
            return false;
        };
        let Some(settings) = Settings::load(&path) else {
            return false;
        };
        self.settings = settings;
        // The workspace the file describes is the one the window comes back
        // with: the panels it had open, and the size it was.
        self.apply_workspace_panels();
        self.status = format!("Loaded preferences from {}.", path.display());
        true
    }

    /// Note the workspace as it is now — the panels that are open and the
    /// window's size — and write the preferences file, quietly.
    ///
    /// Called when the window closes and whenever a panel is toggled, so the
    /// next start comes back to the workspace the user left.
    fn remember_workspace(&mut self) {
        self.settings.panels = self.workspace_snapshot();
        if self.settings.window_size != self.window_size {
            self.settings.window_size = self.window_size;
        }
        let Some(path) = self.settings_path.clone() else {
            return; // no config directory: the choices stay in this session
        };
        if let Err(error) = self.settings.save(&path) {
            log::warn!("could not save the workspace at {}: {error}", path.display());
        }
    }

    /// Write the preferences file. `false` — with the reason in the status —
    /// when the environment names no config directory or the write fails.
    fn save_settings(&mut self) -> bool {
        let Some(path) = self.settings_path.clone() else {
            self.status = "Preferences are kept for this session only: there is no config directory to write them to."
                .into();
            return false;
        };
        match self.settings.save(&path) {
            Ok(()) => {
                self.status = format!("Preferences saved to {}.", path.display());
                true
            }
            Err(error) => {
                self.status = format!("Could not save preferences to {}: {error}", path.display());
                false
            }
        }
    }

    /// Close the Preferences window (the Close button, the X, or a test)
    /// and file the choices away.
    fn close_preferences(&mut self) {
        self.preferences_open = false;
        self.save_settings();
    }

    /// The Preferences window: theme, ground grid, camera speeds, reset.
    fn handle_preferences(&mut self, ctx: &egui::Context) {
        if !self.preferences_open {
            return;
        }
        let mut open = true;
        let mut close = false;
        egui::Window::new("Preferences")
            .open(&mut open)
            .resizable(false)
            .default_width(320.0)
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label("Theme:");
                    for theme in Theme::all() {
                        ui.selectable_value(&mut self.settings.theme, theme, theme.label());
                    }
                });
                ui.separator();
                ui.checkbox(&mut self.settings.show_grid, "Show the ground grid");
                ui.horizontal(|ui| {
                    ui.label("Grid step:");
                    ui.add(
                        egui::DragValue::new(&mut self.settings.grid_step)
                            .speed(0.1)
                            .range(0.1..=10.0)
                            .fixed_decimals(2),
                    )
                    .on_hover_text("World units between grid lines");
                    ui.label("lines each way:");
                    ui.add(egui::DragValue::new(&mut self.settings.grid_half).range(1..=64));
                });
                ui.separator();
                ui.label("Shading");
                ui.horizontal(|ui| {
                    ui.label("Ambient:");
                    ui.add(
                        egui::DragValue::new(&mut self.settings.ambient)
                            .speed(0.01)
                            .range(0.0..=1.0)
                            .fixed_decimals(2),
                    )
                    .on_hover_text("Light reaching a surface facing away from the key light");
                });
                ui.horizontal(|ui| {
                    ui.label("AO:");
                    ui.add(
                        egui::DragValue::new(&mut self.settings.ao_strength)
                            .speed(0.01)
                            .range(0.0..=1.0)
                            .fixed_decimals(2),
                    )
                    .on_hover_text("Hemisphere ambient occlusion strength");
                });
                ui.horizontal(|ui| {
                    ui.label("Contact:");
                    ui.add(
                        egui::DragValue::new(&mut self.settings.shadow_strength)
                            .speed(0.01)
                            .range(0.0..=1.0)
                            .fixed_decimals(2),
                    )
                    .on_hover_text("Ground contact-shadow strength");
                    ui.label("radius:");
                    ui.add(
                        egui::DragValue::new(&mut self.settings.contact_radius)
                            .speed(0.05)
                            .range(0.01..=10.0)
                            .fixed_decimals(2),
                    )
                    .on_hover_text("Height over which the contact shadow fades");
                });
                ui.separator();
                ui.label("Camera");
                ui.horizontal_wrapped(|ui| {
                    ui.label("Orbit ×");
                    ui.add(
                        egui::DragValue::new(&mut self.settings.orbit_speed)
                            .speed(0.05)
                            .range(0.1..=4.0),
                    );
                    ui.label("Pan ×");
                    ui.add(
                        egui::DragValue::new(&mut self.settings.pan_speed)
                            .speed(0.05)
                            .range(0.1..=4.0),
                    );
                    ui.label("Zoom ×");
                    ui.add(
                        egui::DragValue::new(&mut self.settings.zoom_speed)
                            .speed(0.05)
                            .range(0.1..=4.0),
                    );
                });
                ui.separator();
                ui.horizontal(|ui| {
                    if ui.button("Reset to defaults").clicked() {
                        self.settings.reset();
                        self.status = "Preferences reset to their defaults.".into();
                        self.dirty = true;
                    }
                    if ui.button("Close").clicked() {
                        close = true;
                    }
                });
            });
        if !open || close {
            // The X and the button both file the choices away; before this,
            // the running session was the only place they lived.
            self.close_preferences();
        }
    }

    /// Every shortcut the Keyboard Shortcuts window lists: the fixed table,
    /// then one row per tool, keyed the way the frame reads them (the same
    /// `ActiveTool` the toolbar and the registry names share).
    fn shortcut_rows(&self) -> Vec<(String, String)> {
        let mut rows: Vec<(String, String)> = SHORTCUTS
            .iter()
            .map(|(keys, action)| ((*keys).to_string(), (*action).to_string()))
            .collect();
        for tool in ActiveTool::all() {
            rows.push((
                format!("{:?}", tool.hotkey()),
                format!("{} tool", tool.registry_name()),
            ));
        }
        for view in ViewKind::ALL {
            rows.push((
                format!("{:?}", view.hotkey()),
                format!("{} viewport", view.label()),
            ));
        }
        rows
    }

    /// Open the Keyboard Shortcuts window (Help ▸ Keyboard Shortcuts…).
    fn open_shortcuts(&mut self) {
        self.shortcuts_open = true;
    }

    /// The Keyboard Shortcuts window: the table `shortcut_rows` builds.
    fn handle_shortcuts_window(&mut self, ctx: &egui::Context) {
        if !self.shortcuts_open {
            return;
        }
        let mut open = self.shortcuts_open;
        egui::Window::new("Keyboard Shortcuts")
            .open(&mut open)
            .resizable(false)
            .default_width(380.0)
            .show(ctx, |ui| {
                let rows = self.shortcut_rows();
                egui::Grid::new("shortcut_rows")
                    .num_columns(2)
                    .striped(true)
                    .show(ui, |ui| {
                        for (keys, action) in rows {
                            ui.monospace(keys);
                            ui.label(action);
                            ui.end_row();
                        }
                    });
            });
        self.shortcuts_open = self.shortcuts_open && open;
    }

    /// What the About window says: name, version, licence, and the one
    /// promise that matters (nothing proprietary is shipped).
    fn about_lines(&self) -> Vec<String> {
        vec![
            format!("OpenForge {}", env!("CARGO_PKG_VERSION")),
            "A clean-room, open-source 3D modeler.".to_string(),
            "Open source under MIT OR Apache-2.0.".to_string(),
            "Only standard, openly-documented formats — no proprietary formats, assets or code."
                .to_string(),
        ]
    }

    /// Open the About window (Help ▸ About OpenForge).
    fn open_about(&mut self) {
        self.about_open = true;
    }

    /// The About window: the lines `about_lines` builds.
    /// The Find and Replace window: find an object by name, and rename it.
    ///
    /// The reference application has the same panel under Edit, with *Find
    /// object*, *Find next*, *Find previous* and *Replace current*.
    fn handle_find_window(&mut self, ctx: &egui::Context) {
        if !self.find_open {
            return;
        }
        let mut open = self.find_open;
        egui::Window::new("Find and Replace")
            .open(&mut open)
            .resizable(false)
            .default_width(320.0)
            .show(ctx, |ui| {
                ui.label("Find:");
                ui.text_edit_singleline(&mut self.find_text);
                ui.label("Replace with:");
                ui.text_edit_singleline(&mut self.find_replace);
                ui.separator();
                let matches = self.find_matches();
                ui.label(format!(
                    "{} object(s) match \"{}\".",
                    matches.len(),
                    self.find_text
                ));
                ui.horizontal(|ui| {
                    if ui.button("Find next").clicked() {
                        self.find_next(true);
                    }
                    if ui.button("Find previous").clicked() {
                        self.find_next(false);
                    }
                });
                ui.horizontal(|ui| {
                    if ui
                        .add_enabled(!matches.is_empty(), egui::Button::new("Replace current"))
                        .clicked()
                    {
                        self.replace_current();
                    }
                    if ui
                        .add_enabled(!matches.is_empty(), egui::Button::new("Replace all"))
                        .clicked()
                    {
                        self.replace_all();
                    }
                });
            });
        self.find_open = self.find_open && open;
    }

    /// The nodes whose name contains the search text, in name order.
    fn find_matches(&self) -> Vec<NodeId> {
        let needle = self.find_text.trim().to_lowercase();
        if needle.is_empty() {
            return Vec::new();
        }
        let mut hits: Vec<(String, NodeId)> = self
            .scene
            .iter()
            .filter(|n| n.name.to_lowercase().contains(&needle))
            .map(|n| (n.name.clone(), n.id))
            .collect();
        // The scene's own iteration order is a hash order, so the matches are
        // sorted: the search walks the same list every time.
        hits.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
        hits.into_iter().map(|(_, id)| id).collect()
    }

    /// Select the next (or previous) match, and say which one it is.
    fn find_next(&mut self, forward: bool) {
        let matches = self.find_matches();
        if matches.is_empty() {
            self.status = "No object matches that name.".into();
            return;
        }
        let current = matches
            .iter()
            .position(|id| self.selection.is_node_selected(*id));
        let next = match current {
            Some(i) if forward => (i + 1) % matches.len(),
            Some(i) => (i + matches.len() - 1) % matches.len(),
            None => 0,
        };
        let id = matches[next];
        self.find_index = next;
        self.selection.clear();
        self.selection.select_node(id);
        let name = self.scene.get(id).map(|n| n.name.clone()).unwrap_or_default();
        self.status = format!(
            "Found \"{name}\" ({}/{}).",
            next + 1,
            matches.len()
        );
    }

    /// The name with the matched part replaced.
    ///
    /// The match is case-insensitive, and the case of the name around it is
    /// kept: *Wheel_Left* with *wheel* replaced by *Rim* is *Rim_Left*.
    fn replaced_name(&self, name: &str) -> String {
        let needle: Vec<char> = self.find_text.trim().to_lowercase().chars().collect();
        if needle.is_empty() {
            return name.to_string();
        }
        let chars: Vec<char> = name.chars().collect();
        let at = chars.windows(needle.len()).position(|window| {
            window
                .iter()
                .zip(needle.iter())
                .all(|(a, b)| a.to_lowercase().eq(std::iter::once(*b)))
        });
        match at {
            Some(at) => {
                let mut out: String = chars[..at].iter().collect();
                out.push_str(&self.find_replace);
                out.extend(chars[at + needle.len()..].iter());
                out
            }
            None => name.to_string(),
        }
    }

    /// Rename the current match.
    fn replace_current(&mut self) {
        let matches = self.find_matches();
        let Some(id) = matches.get(self.find_index.min(matches.len().saturating_sub(1))).copied()
        else {
            self.status = "Nothing to replace.".into();
            return;
        };
        let name = self.replaced_name(
            &self
                .scene
                .get(id)
                .map(|n| n.name.clone())
                .unwrap_or_default(),
        );
        self.with_edit("Rename", |app| {
            if let Ok(node) = app.scene.get_mut(id) {
                node.name = name.clone();
            }
        });
        self.status = format!("Renamed to \"{name}\".");
    }

    /// Rename every match.
    fn replace_all(&mut self) {
        let matches = self.find_matches();
        if matches.is_empty() {
            self.status = "Nothing to replace.".into();
            return;
        }
        let count = matches.len();
        let names: Vec<(NodeId, String)> = matches
            .iter()
            .map(|id| {
                let old = self
                    .scene
                    .get(*id)
                    .map(|n| n.name.clone())
                    .unwrap_or_default();
                (*id, self.replaced_name(&old))
            })
            .collect();
        self.with_edit("Rename", |app| {
            for (id, name) in &names {
                if let Ok(node) = app.scene.get_mut(*id) {
                    node.name = name.clone();
                }
            }
        });
        self.status = format!("Renamed {count} object(s).");
    }

    fn handle_about_window(&mut self, ctx: &egui::Context) {
        if !self.about_open {
            return;
        }
        let mut open = self.about_open;
        egui::Window::new("About OpenForge")
            .open(&mut open)
            .resizable(false)
            .default_width(360.0)
            .show(ctx, |ui| {
                for line in self.about_lines() {
                    ui.label(line);
                }
                ui.separator();
                if ui.button("Close").clicked() {
                    self.about_open = false;
                }
            });
        self.about_open = self.about_open && open;
    }

    fn handle_side_panels(&mut self, ctx: &egui::Context) {
        // Outliner on the left.
        if self.show_outliner {
            egui::SidePanel::left("outliner")
                .default_width(220.0)
                .show(ctx, |ui| {
                    ui.heading("Scene");
                    ui.separator();
                    let roots = self.scene.roots().to_vec();
                    for id in roots {
                        self.outliner_node(ui, id);
                    }
                });
        }
        // Properties on the right.
        if self.show_properties {
            egui::SidePanel::right("properties")
                .default_width(260.0)
                .show(ctx, |ui| {
                    egui::ScrollArea::vertical().show(ui, |ui| {
                        ui.heading("Properties");
                        ui.separator();
                        self.properties_panel(ui);
                        ui.separator();
                        self.materials_panel(ui);
                        ui.separator();
                        self.plugins_panel(ui);
                    });
                });
        }
    }

    fn outliner_node(&mut self, ui: &mut egui::Ui, id: NodeId) {
        // Snapshot the node's display data so we don't hold a borrow on the
        // scene while recursively painting children.
        let (name, icon, has_children, children, visible, lod) = match self.scene.get(id) {
            Ok(node) => {
                let icon = match &node.kind {
                    NodeKind::Group => "[] ",
                    NodeKind::Dummy => "() ",
                    NodeKind::Mesh { .. } => "/\\ ",
                };
                (
                    node.name.clone(),
                    icon,
                    !node.children.is_empty(),
                    node.children.clone(),
                    node.visible,
                    node.lod,
                )
            }
            Err(_) => return,
        };
        let selected = self.selection.is_node_selected(id);

        ui.push_id(id.0, |ui| {
            let mut shown = visible;
            let mut resp = None;
            ui.horizontal(|ui| {
                if ui
                    .checkbox(&mut shown, "")
                    .on_hover_text("Visible in the viewport — one undo step, like H")
                    .changed()
                {
                    self.set_node_visible(id, shown);
                }
                let tag = lod.map(|level| format!("  LOD {level}")).unwrap_or_default();
                let line = ui.selectable_label(selected, format!("{}{}{}", icon, name, tag));
                resp = Some(line);
            });
            if resp.map(|r| r.clicked()).unwrap_or(false) {
                self.selection.clear();
                self.selection.select_node(id);
            }
            if has_children {
                ui.indent(id.0, |ui| {
                    for child in children {
                        self.outliner_node(ui, child);
                    }
                });
            }
        });
    }

    /// The lines the Plugins panel shows: the loaded plugins and the services,
    /// tools and formats they contributed.
    ///
    /// Split out of the panel so the content can be asserted without a display;
    /// an empty line means "separator" to [`Self::plugins_panel`].
    fn plugin_report(&self) -> Vec<String> {
        let mut lines = Vec::new();
        for plugin in self.plugins.plugins() {
            lines.push(format!("{} {}", plugin.name, plugin.version));
            if !plugin.description.is_empty() {
                lines.push(format!("    {}", plugin.description));
            }
        }
        lines.push(String::new());
        lines.push(format!("Services ({})", self.plugins.services.len()));
        for (name, description) in self.plugins.services.entries() {
            lines.push(format!("    {name} — {description}"));
        }
        lines.push(String::new());
        lines.push(format!("Tools ({})", self.plugins.tool_count()));
        for (name, description) in self.plugins.tool_entries() {
            lines.push(format!("    {name} — {description}"));
        }
        lines.push(String::new());
        lines.push(format!("Formats ({})", self.plugins.filters.len()));
        for (id, label, extensions) in self.plugins.filters.entries() {
            lines.push(format!("    {id} — {label} ({})", extensions.join(", ")));
        }
        lines
    }

    /// Rebuild the plugin host from the built-ins, minus the disabled ones.
    ///
    /// Everything the host serves — formats, tools, services — is rebuilt in
    /// one go, so a disabled plugin cannot leave half of itself behind.
    fn rebuild_plugins(&mut self) {
        let mut host = PluginHost::new();
        for plugin in builtin_plugins() {
            if self.disabled_plugins.contains(plugin.name()) {
                continue;
            }
            if let Err(err) = host.register(plugin.as_ref()) {
                log::warn!("built-in plugin `{}` rejected: {err}", plugin.name());
            }
        }
        self.plugins = host;
        // An active tool whose plugin just went away falls back rather than
        // staying selected over a tool the host cannot build.
        if !self.plugins.has_tool(self.tool.registry_name()) {
            self.tool = ActiveTool::Select;
        }
    }

    /// The built-ins and what each one brings, as the Plugins panel draws them.
    ///
    /// Each plugin's own report is measured by registering it alone into a
    /// scratch host, so every row can say what turning it off would take away.
    fn plugin_infos(&self) -> Vec<PluginInfo> {
        builtin_plugins()
            .iter()
            .map(|plugin| {
                let mut alone = PluginHost::new();
                let _ = alone.register(plugin.as_ref());
                PluginInfo {
                    name: plugin.name().to_string(),
                    version: plugin.version().to_string(),
                    description: plugin.description().to_string(),
                    enabled: !self.disabled_plugins.contains(plugin.name()),
                    services: alone
                        .services
                        .entries()
                        .map(|(name, text)| (name.to_string(), text.to_string()))
                        .collect(),
                    tools: alone
                        .tool_entries()
                        .map(|(name, text)| (name.to_string(), text.to_string()))
                        .collect(),
                    filters: alone
                        .filters
                        .entries()
                        .map(|(id, label, extensions)| {
                            (
                                id.to_string(),
                                label.to_string(),
                                extensions.iter().map(|e| e.to_string()).collect(),
                            )
                        })
                        .collect(),
                }
            })
            .collect()
    }

    /// Enable or disable one built-in plugin and rebuild what the host serves.
    fn set_plugin_enabled(&mut self, name: &str, enabled: bool) {
        if enabled {
            self.disabled_plugins.remove(name);
        } else {
            self.disabled_plugins.insert(name.to_string());
        }
        self.rebuild_plugins();
        self.status = format!(
            "{} {name} — {} format(s) active.",
            if enabled { "Enabled" } else { "Disabled" },
            self.plugins.filters.len()
        );
    }

    /// What the plugin host has loaded, as reported by [`Self::plugin_report`].
    fn plugins_panel(&mut self, ui: &mut egui::Ui) {
        egui::CollapsingHeader::new("Plugins")
            .default_open(false)
            .show(ui, |ui| {
                for info in self.plugin_infos() {
                    let mut enabled = info.enabled;
                    let title = format!("{} {}", info.name, info.version);
                    if ui
                        .checkbox(&mut enabled, title)
                        .on_hover_text(
                            "Rebuild the host without this plugin's formats, tools and services",
                        )
                        .changed()
                    {
                        self.set_plugin_enabled(&info.name, enabled);
                    }
                    if !info.description.is_empty() {
                        ui.label(egui::RichText::new(&info.description).weak().small());
                    }
                    // What a disable would take away.
                    let mut brings: Vec<String> = Vec::new();
                    if !info.filters.is_empty() {
                        brings.push(format!(
                            "formats: {}",
                            info.filters
                                .iter()
                                .map(|(_, label, _)| label.as_str())
                                .collect::<Vec<_>>()
                                .join(", ")
                        ));
                    }
                    if !info.services.is_empty() {
                        brings.push(format!("services: {}", info.services.len()));
                    }
                    if !info.tools.is_empty() {
                        brings.push(format!("tools: {}", info.tools.len()));
                    }
                    if !brings.is_empty() {
                        ui.label(
                            egui::RichText::new(format!("    {}", brings.join(" · ")))
                                .weak()
                                .small(),
                        );
                    }
                }
                ui.separator();
                for line in self.plugin_report() {
                    if line.is_empty() {
                        ui.separator();
                    } else if let Some(detail) = line.strip_prefix("    ") {
                        ui.label(egui::RichText::new(detail).weak().small());
                    } else {
                        ui.label(line);
                    }
                }
            });
    }

    /// The material library: pick an entry, assign it to the selection and edit
    /// it. Always visible — the library belongs to the project, not to the
    /// current selection.
    fn materials_panel(&mut self, ui: &mut egui::Ui) {
        ui.heading("Materials");
        let assigned = self
            .selection
            .selected_nodes()
            .next()
            .and_then(|id| self.scene.get(id).ok().map(|n| n.face_material_slot(0)));

        egui::ScrollArea::vertical().max_height(150.0).show(ui, |ui| {
            for index in 0..self.materials.material_count() {
                let material = self.materials.resolve(index as u32).clone();
                let swatch = viewport::material_base(&material, false, false);
                ui.horizontal(|ui| {
                    let (rect, _) =
                        ui.allocate_exact_size(egui::vec2(12.0, 12.0), egui::Sense::hover());
                    ui.painter().rect_filled(
                        rect,
                        2.0,
                        egui::Color32::from_rgb(swatch[0], swatch[1], swatch[2]),
                    );
                    let label = if Some(index as u32) == assigned {
                        format!("{} ✓", material.name)
                    } else {
                        material.name.clone()
                    };
                    if ui
                        .selectable_label(self.current_material == index, label)
                        .on_hover_text(format!("slot {index}"))
                        .clicked()
                    {
                        self.current_material = index;
                    }
                });
            }
        });

        ui.horizontal(|ui| {
            if ui
                .add_enabled(assigned.is_some(), egui::Button::new("Assign"))
                .on_hover_text("Assign the selected material to the selection")
                .clicked()
            {
                self.assign_material_to_selection(self.current_material as u32);
            }
            let face_level = self.selection.level == SelectLevel::Face
                && self.selection.total_element_count() > 0;
            if ui
                .add_enabled(face_level, egui::Button::new("Assign to Faces"))
                .on_hover_text(
                    "Assign the selected material to the selected faces, keeping the \
                     rest of the mesh on its current material",
                )
                .clicked()
            {
                self.assign_material_to_faces(self.current_material as u32);
            }
            if ui
                .button("New")
                .on_hover_text("Duplicate the selected material")
                .clicked()
            {
                self.duplicate_current_material();
            }
            let last = self.materials.material_count().saturating_sub(1);
            let removable = self.current_material == last
                && last > 0
                && !self.material_in_use(last as u32);
            if ui
                .add_enabled(removable, egui::Button::new("Delete"))
                .on_hover_text("Only the last, unassigned material can be removed")
                .clicked()
            {
                self.delete_current_material();
            }
        });

        let index = self.current_material;
        // Read the texture list (and upload any missing egui handles) before
        // touching the material itself. The panel edits a copy and writes it
        // back at the end, so no borrow of the library is held across egui.
        let texture_names: Vec<String> =
            self.materials.textures.iter().map(|t| t.name.clone()).collect();
        let texture_ids = self.cpu_texture_ids(ui.ctx());
        let Some(original) = self.materials.materials.get(index).cloned() else {
            return;
        };
        let mut material = original.clone();
        ui.separator();
        ui.label(format!("slot {index}"));
        ui.horizontal(|ui| {
            ui.label("Name");
            ui.text_edit_singleline(&mut material.name);
        });
        // One row per map: what the material wears, with a thumbnail of it.
        // Every map the shaders read has a row here, so the four of them
        // cannot drift apart in the UI.
        for kind in MapKind::ALL {
            let combo_id = match kind {
                MapKind::Diffuse => "material-map-diffuse",
                MapKind::Normal => "material-map-normal",
                MapKind::Specular => "material-map-specular",
                MapKind::Emissive => "material-map-emissive",
            };
            let mut map = material.map(kind);
            ui.horizontal(|ui| {
                ui.label(kind.label());
                let selected = match map.and_then(|i| texture_names.get(i)) {
                    Some(name) => name.clone(),
                    None => "None".to_owned(),
                };
                egui::ComboBox::from_id_salt(combo_id)
                    .selected_text(selected)
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut map, None, "None");
                        for (i, name) in texture_names.iter().enumerate() {
                            ui.selectable_value(&mut map, Some(i), name);
                        }
                    });
                // A thumbnail of what the map looks like, when there is one.
                if let Some(tex) = map.and_then(|i| texture_ids.get(i).copied().flatten()) {
                    ui.add(egui::Image::new(egui::load::SizedTexture::new(
                        tex,
                        egui::vec2(20.0, 20.0),
                    )));
                }
            });
            if map != material.map(kind) {
                material.set_map(kind, map);
            }
        }
        if texture_names.is_empty() {
            ui.label("(no textures yet — import one in the Textures list)");
        }
        let mut rgba = egui::Color32::from_rgba_unmultiplied(
            (material.diffuse.x.clamp(0.0, 1.0) * 255.0).round() as u8,
            (material.diffuse.y.clamp(0.0, 1.0) * 255.0).round() as u8,
            (material.diffuse.z.clamp(0.0, 1.0) * 255.0).round() as u8,
            (material.diffuse.w.clamp(0.0, 1.0) * 255.0).round() as u8,
        );
        if ui.color_edit_button_srgba(&mut rgba).changed() {
            material.diffuse = Vec4::new(
                rgba.r() as f32 / 255.0,
                rgba.g() as f32 / 255.0,
                rgba.b() as f32 / 255.0,
                rgba.a() as f32 / 255.0,
            );
        }
        ui.add(egui::Slider::new(&mut material.shininess, 1.0..=256.0).text("Shininess"));
        ui.add(egui::Slider::new(&mut material.opacity, 0.0..=1.0).text("Opacity"));
        if material != original {
            // A map pick is a discrete choice, so it commits as one undo step.
            // The free fields around it (name, colour, sliders) stay live like
            // every other drag and are written back without one.
            let map_changed = MapKind::ALL
                .iter()
                .any(|kind| material.map(*kind) != original.map(*kind));
            if map_changed {
                self.with_edit("Map Texture", move |app| {
                    if let Some(slot) = app.materials_mut().materials.get_mut(index) {
                        *slot = material;
                    }
                });
            } else {
                if let Some(slot) = self.materials_mut().materials.get_mut(index) {
                    *slot = material;
                }
                self.dirty = true;
                self.modified = true;
            }
        }
        ui.horizontal(|ui| {
            if ui
                .button("Load Texture…")
                .on_hover_text("Import a PNG or JPEG into the library and map it onto this material")
                .clicked()
            {
                if let Some(path) = rfd_pick_texture() {
                    self.with_edit("Load Texture", |app| {
                        if let Some(texture) = app.load_texture(&path) {
                            app.map_texture_to_current(texture);
                        }
                    });
                }
            }
            if ui
                .button("Checker")
                .on_hover_text("Add a procedural checkerboard and map it onto this material")
                .clicked()
            {
                self.with_edit("Add Checker", |app| {
                    let texture = app.add_checker_texture();
                    app.map_texture_to_current(texture);
                });
            }
            if ui
                .checkbox(&mut self.uv_texture_background, "UV background")
                .on_hover_text("Paint this texture behind the UVs in the UV editor")
                .changed()
            {
                self.dirty = true;
            }
        });
    }

    fn properties_panel(&mut self, ui: &mut egui::Ui) {
        let ids: Vec<NodeId> = self.selection.selected_nodes().collect();
        if ids.is_empty() {
            ui.label("Nothing selected.");
            ui.label(format!("Nodes: {}", self.scene.node_count()));
            ui.label(format!("Mesh nodes: {}", self.scene.mesh_names().len()));
            let all: Vec<NodeId> = self.scene.iter().map(|n| n.id).collect();
            let report = self.lod_report(&all);
            ui.label(format!("Triangles: {}", report.triangles));
            if report.levels.iter().any(|(level, _, _)| level.is_some()) {
                ui.separator();
                ui.label("Model report");
                for line in report.lines() {
                    ui.label(line);
                }
            }
            return;
        }
        for &id in &ids {
            let Ok(node) = self.scene.get(id) else { continue };
            ui.label(format!("Node: {}", node.name));
            ui.label(format!("Id: {}", id.0));
            if let NodeKind::Mesh { mesh, .. } = &node.kind {
                ui.label(format!("Vertices: {}", mesh.vertex_count()));
                ui.label(format!("Faces: {}", mesh.face_count()));
                ui.label(format!("Triangles: {}", mesh.triangulated_count()));
                let slot = node.face_material_slot(0);
                ui.label(format!("Material: {} (slot {slot})", self.materials.resolve(slot).name));
            }
            if let Some(level) = node.lod {
                ui.label(format!("LOD {level}"));
            }
            ui.separator();
        }

        // The model report over the selection — worth the lines once it is
        // more than the one node's own row above, or once anything is tagged.
        let report = self.lod_report(&ids);
        if report.nodes > 1 || report.levels.iter().any(|(level, _, _)| level.is_some()) {
            ui.label("Model report");
            for line in report.lines() {
                ui.label(line);
            }
            ui.separator();
        }

        // Edit the transform of a single selected node.
        if ids.len() == 1 {
            let id = ids[0];
            let mut name = self.scene.get(id).map(|n| n.name.clone()).unwrap_or_default();
            ui.horizontal(|ui| {
                ui.label("Name");
                let response = ui.text_edit_singleline(&mut name);
                // One undo entry for the whole rename, snapshotted when the
                // field took focus — not one entry per keystroke.
                if response.gained_focus() && self.rename_before.is_none() {
                    self.rename_before = Some(self.scene.clone());
                }
                if response.changed() {
                    if let Ok(node) = self.scene.get_mut(id) {
                        node.name = name.clone();
                    }
                    self.dirty = true;
                }
                if response.lost_focus() {
                    if let Some(before) = self.rename_before.take() {
                        if !self.scene.content_eq(&before) {
                            self.push_scene_edit("Rename", before);
                        }
                    }
                }
            });
            let before = self.scene.clone();
            let mut moved = false;
            let mut turned = false;
            let mut scaled = false;
            if let Ok(node) = self.scene.get_mut(id) {
                ui.label("Transform");
                ui.horizontal(|ui| {
                    let mut t = node.transform.translation;
                    moved |= ui.add(egui::DragValue::new(&mut t.x).prefix("X ").speed(0.05)).changed();
                    moved |= ui.add(egui::DragValue::new(&mut t.y).prefix("Y ").speed(0.05)).changed();
                    moved |= ui.add(egui::DragValue::new(&mut t.z).prefix("Z ").speed(0.05)).changed();
                    if moved {
                        node.transform.translation = t;
                    }
                });
                // The rotation is edited as XYZ Euler degrees, the same numbers
                // the gizmo's rotation rings read out, and turned back into the
                // quaternion only when one of them actually changed.
                ui.horizontal(|ui| {
                    let [mut dx, mut dy, mut dz] = node.transform.euler_degrees();
                    turned |=
                        ui.add(egui::DragValue::new(&mut dx).prefix("X ").suffix("°").speed(1.0))
                            .changed();
                    turned |=
                        ui.add(egui::DragValue::new(&mut dy).prefix("Y ").suffix("°").speed(1.0))
                            .changed();
                    turned |=
                        ui.add(egui::DragValue::new(&mut dz).prefix("Z ").suffix("°").speed(1.0))
                            .changed();
                    if turned {
                        node.transform.set_euler_degrees([dx, dy, dz]);
                    }
                });
                ui.horizontal(|ui| {
                    let mut s = node.transform.scale;
                    scaled |= ui.add(egui::DragValue::new(&mut s.x).prefix("X ").speed(0.01)).changed();
                    scaled |= ui.add(egui::DragValue::new(&mut s.y).prefix("Y ").speed(0.01)).changed();
                    scaled |= ui.add(egui::DragValue::new(&mut s.z).prefix("Z ").speed(0.01)).changed();
                    if scaled {
                        node.transform.scale = s;
                    }
                });
            }
            if moved || turned || scaled {
                // One undo entry for the whole edit, named for what it was —
                // and only one, even when a frame changes several fields.
                let label = match (moved, turned, scaled) {
                    (true, false, false) => "Move",
                    (false, true, false) => "Rotate",
                    (false, false, true) => "Scale",
                    _ => "Transform",
                };
                self.push_scene_edit(label, before);
                self.dirty = true;
            }
        }
    }

    fn handle_central_viewport(&mut self, ctx: &egui::Context, render_state: Option<&RenderState>) {
        egui::CentralPanel::default()
            .frame(egui::Frame::none())
            .show(ctx, |ui| {
                let area = ui.available_rect_before_wrap();
                if area.width() < 1.0 || area.height() < 1.0 {
                    return;
                }
                // The viewport area, split into panes. Each pane has its own
                // camera, so the views are independent.
                let rects = viewport::pane_rects(area, self.layout, self.maximized, self.active_pane);
                // The pane the pointer is in is the one the tools work
                // through.
                if let Some(pos) = ui.input(|i| i.pointer.hover_pos()) {
                    if let Some(pane) = viewport::pane_at(&rects, pos) {
                        if pane != self.active_pane {
                            self.active_pane = pane;
                            self.dirty = true;
                        }
                    }
                }
                let active_rect = rects
                    .iter()
                    .find(|(pane, _)| *pane == self.active_pane)
                    .map(|(_, rect)| *rect)
                    .unwrap_or(area);
                self.handle_viewport_input(ui, active_rect, render_state);

                // Every pane is painted, each through its own camera.
                for (pane, rect) in &rects {
                    self.paint_pane(ui, *rect, *pane, render_state);
                }
            });
    }

    /// Paint one viewport pane: the scene through that pane's own camera.
    ///
    /// Render offscreen with wgpu when a device is available, and fall back
    /// to the CPU painter when it is not. Both paths show the same scene
    /// through the same camera state, so the only difference is shading
    /// quality and depth correctness.
    fn paint_pane(
        &mut self,
        ui: &mut egui::Ui,
        rect: egui::Rect,
        pane: usize,
        render_state: Option<&RenderState>,
    ) {
        // The per-face colours have to be resolved before `gpu` is borrowed
        // mutably, and only the GPU path needs them. Textures upload on the
        // library's revision, not per frame.
        if let Some(state) = render_state {
            self.sync_gpu_textures(state);
        }
        let colors = match (render_state, self.gpu.is_some()) {
            (Some(_), true) => self.node_materials(),
            _ => NodeMaterials::new(),
        };
        // Read the shading choices before borrowing the GPU mutably.
        let shading = (
            self.settings.shading_mode.as_u32(),
            [
                self.settings.ambient,
                self.settings.ao_strength,
                self.settings.shadow_strength,
                self.settings.contact_radius,
            ],
        );
        let rendered = match (render_state, self.gpu.as_mut()) {
            (Some(state), Some(gpu)) => {
                gpu.set_shading(shading.0, shading.1);
                let scale = ui.ctx().pixels_per_point();
                let size = [rect.width() * scale, rect.height() * scale];
                let camera = gpu_viewport::orbit_camera(&self.cameras[pane]);
                let time = ui.input(|i| i.time) as f32;
                // The edge overlay is part of the GPU frame itself: the
                // renderer draws it as depth-tested lines, so the app does
                // not repaint it on top (the CPU fallback below still does).
                let mode = overlay_mode(self.selection.level, self.wireframe);
                let edge_vertices = if mode == viewport::Wireframe::Off {
                    Vec::new()
                } else {
                    let eye = self.cameras[pane].eye();
                    let edges =
                        viewport::collect_edges(&mut self.scene, &self.selection, mode, eye);
                    gpu_viewport::edge_vertices(&edges)
                };
                Some(gpu.render(
                    state,
                    pane,
                    size,
                    &mut self.scene,
                    &self.selection,
                    &colors,
                    &camera,
                    time,
                    &edge_vertices,
                ))
            }
            _ => None,
        };

        match rendered {
            Some((texture_id, stats)) => {
                self.paint_gpu_viewport(ui, rect, pane, texture_id, stats)
            }
            None => self.paint_viewport(ui, rect, pane),
        }
    }

    /// Present the wgpu-rendered image and draw the CPU overlays on top of it:
    /// the vertex-level dots, the transform gizmo and the stats label. The
    /// wireframe / selection outline is not repainted here — the renderer
    /// already drew it as depth-tested line geometry inside the image.
    fn paint_gpu_viewport(
        &mut self,
        ui: &mut egui::Ui,
        rect: egui::Rect,
        pane: usize,
        texture_id: egui::TextureId,
        stats: FrameStats,
    ) {
        let painter = ui.painter_at(rect);
        // The offscreen image covers the whole viewport. egui samples user
        // textures with normalized uv and a top-left origin, which is exactly
        // how wgpu's targets are laid out, so no flip is needed.
        let uv = egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0));
        painter.image(texture_id, rect, uv, egui::Color32::WHITE);

        self.paint_vertex_dots(&painter, rect, pane);
        self.paint_selected_edges(&painter, rect, pane);
        self.paint_seams(&painter, rect, pane);
        self.paint_bones(&painter, rect, pane);
        // The gizmo and the marquee belong to the pane the tools work
        // through.
        if pane == self.active_pane {
            self.paint_gizmo(&painter, rect);
            self.paint_marquee(&painter);
        }

        let label = format!(
            "{}  |  wgpu  |  {} tris  |  {} draws  |  {} selected",
            self.cameras[pane].view.label(),
            stats.indices / 3,
            stats.draws,
            self.selection.node_count()
        );
        painter.text(
            rect.left_top() + egui::vec2(8.0, 8.0),
            egui::Align2::LEFT_TOP,
            label,
            egui::FontId::monospace(12.0),
            egui::Color32::from_gray(200),
        );
    }

    /// The rig, drawn over the shading: a joint per bone and a line from each
    /// joint to its parent's, so the chain the weights follow is visible while
    /// posing — the same three points the weight brush paints through.
    ///
    /// Shared by both viewports, like the other editing aids: each projects to
    /// the same normalized device coordinates, so the bones land in the same
    /// place either way.
    fn paint_bones(&self, painter: &egui::Painter, rect: egui::Rect, pane: usize) {
        let Some(skeleton) = self.rig_skeleton.as_ref() else {
            return;
        };
        let shapes = viewport::bone_shapes(skeleton);
        if shapes.is_empty() {
            return;
        }
        let size = [rect.width(), rect.height()];
        let aspect = size[0] / size[1].max(1.0);
        let vp = self.cameras[pane].view_proj(aspect);
        let project = |point: Vec3| {
            viewport::project(vp, point, size)
                .map(|(x, y, _)| egui::pos2(rect.left() + x, rect.top() + y))
        };
        for shape in &shapes {
            let Some([head, tail]) = shape.segment else { continue };
            let (Some(a), Some(b)) = (project(head), project(tail)) else {
                continue;
            };
            painter.line_segment([a, b], egui::Stroke::new(2.0_f32, viewport::BONE_COLOR));
        }
        for shape in &shapes {
            let Some(joint) = project(shape.joint) else { continue };
            painter.circle(
                joint,
                4.0,
                viewport::BONE_COLOR,
                egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(10, 40, 30)),
            );
        }
    }

    /// Vertex-level editing aid: a dot per vertex of each selected mesh,
    /// highlighted when that vertex is part of the selection.
    ///
    /// Shared by both viewports — each projects to the same normalized device
    /// coordinates, so the dots land in the same place either way.
    fn paint_vertex_dots(&mut self, painter: &egui::Painter, rect: egui::Rect, pane: usize) {
        if self.selection.level != SelectLevel::Vertex {
            return;
        }
        let dot = 3.0f32;
        let size = [rect.width(), rect.height()];
        let aspect = size[0] / size[1].max(1.0);
        let vp = self.cameras[pane].view_proj(aspect);
        for id in self.selection.selected_nodes() {
            let Ok(world) = self.scene.world_matrix(id) else { continue };
            let selected = self.selection.selected_elements(id).cloned();
            let Ok(node) = self.scene.get(id) else { continue };
            let Some(mesh) = node.mesh() else { continue };
            for (vi, p) in mesh.positions.iter().enumerate() {
                let wp = world.transform_point3(*p);
                let Some((x, y, _)) = viewport::project(vp, wp, size) else { continue };
                let is_sel = selected
                    .as_ref()
                    .map(|s| s.contains(&(vi as u32)))
                    .unwrap_or(false);
                let center = egui::pos2(rect.left() + x, rect.top() + y);
                let (rad, color) = if is_sel {
                    (dot + 1.0, element_selected_color())
                } else {
                    (dot, egui::Color32::from_rgb(120, 200, 255))
                };
                painter.circle_filled(center, rad, color);
            }
        }
    }

    /// Edge-level editing aid: a bold line over every edge in the selection.
    ///
    /// Shared by both viewports, like the vertex dots: each projects to the
    /// same normalized device coordinates, so the line lands in the same place
    /// either way. It is drawn over the shading, unoccluded — an editing aid
    /// rather than part of the shaded image, exactly like the dots.
    fn paint_selected_edges(&mut self, painter: &egui::Painter, rect: egui::Rect, pane: usize) {
        if self.selection.level != SelectLevel::Edge {
            return;
        }
        let size = [rect.width(), rect.height()];
        let aspect = size[0] / size[1].max(1.0);
        let vp = self.cameras[pane].view_proj(aspect);
        for id in self.selection.selected_nodes() {
            let selected = self.selection.selected_elements(id).cloned();
            let Some(selected) = selected else { continue };
            let Ok(world) = self.scene.world_matrix(id) else { continue };
            let Ok(node) = self.scene.get(id) else { continue };
            let Some(mesh) = node.mesh() else { continue };
            for index in selected {
                let Some([a, b]) = mesh.edges().get(index as usize).copied() else {
                    continue;
                };
                let (Some(pa), Some(pb)) = (
                    mesh.positions.get(a as usize),
                    mesh.positions.get(b as usize),
                ) else {
                    continue;
                };
                let (Some(pa), Some(pb)) = (
                    viewport::project(vp, world.transform_point3(*pa), size),
                    viewport::project(vp, world.transform_point3(*pb), size),
                ) else {
                    continue;
                };
                painter.line_segment(
                    [
                        egui::pos2(rect.left() + pa.0, rect.top() + pa.1),
                        egui::pos2(rect.left() + pb.0, rect.top() + pb.1),
                    ],
                    egui::Stroke::new(3.0_f32, element_selected_color()),
                );
            }
        }
    }

    /// Every marked UV seam of the visible meshes, drawn as a warm line over
    /// whichever backend painted the frame.
    ///
    /// A seam is a cut rather than a selection, so it is drawn at every level.
    /// Like the selected-edge aid the lines sit on top of the shading,
    /// unoccluded: they are an editing aid, not part of the shaded image.
    fn paint_seams(&mut self, painter: &egui::Painter, rect: egui::Rect, pane: usize) {
        let ids: Vec<NodeId> = self
            .scene
            .iter()
            .filter(|n| {
                n.is_mesh() && n.visible && n.mesh().is_some_and(|m| !m.seams.is_empty())
            })
            .map(|n| n.id)
            .collect();
        if ids.is_empty() {
            return;
        }
        let size = [rect.width(), rect.height()];
        let aspect = size[0] / size[1].max(1.0);
        let vp = self.cameras[pane].view_proj(aspect);
        for id in ids {
            let Ok(world) = self.scene.world_matrix(id) else { continue };
            let Ok(node) = self.scene.get(id) else { continue };
            let Some(mesh) = node.mesh() else { continue };
            for &[a, b] in &mesh.seams {
                let (Some(pa), Some(pb)) = (
                    mesh.positions.get(a as usize),
                    mesh.positions.get(b as usize),
                ) else {
                    continue;
                };
                let (Some(pa), Some(pb)) = (
                    viewport::project(vp, world.transform_point3(*pa), size),
                    viewport::project(vp, world.transform_point3(*pb), size),
                ) else {
                    continue;
                };
                painter.line_segment(
                    [
                        egui::pos2(rect.left() + pa.0, rect.top() + pa.1),
                        egui::pos2(rect.left() + pb.0, rect.top() + pb.1),
                    ],
                    egui::Stroke::new(2.0_f32, egui::Color32::from_rgb(255, 150, 70)),
                );
            }
        }
    }

    /// Draw the edge overlay (wireframe and/or selection outline) on the CPU
    /// path.
    ///
    /// Edges are built from the scene in world space and projected through the
    /// same camera the GPU path uses. They are drawn on top of the shading —
    /// the CPU path has no depth buffer to consult — which is why
    /// `collect_edges` drops the ones only ever seen from behind. The GPU path
    /// draws the same collected edges as depth-tested line geometry instead
    /// (see `gpu_viewport::edge_vertices`).
    fn paint_wireframe(&mut self, painter: &egui::Painter, rect: egui::Rect) {
        let mode = overlay_mode(self.selection.level, self.wireframe);
        if mode == viewport::Wireframe::Off {
            return;
        }
        let size = [rect.width(), rect.height()];
        let aspect = size[0] / size[1].max(1.0);
        let vp = self.camera().view_proj(aspect);
        let eye = self.camera().eye();
        let edges = viewport::collect_edges(&mut self.scene, &self.selection, mode, eye);
        for edge in edges {
            let (Some(a), Some(b)) = (
                viewport::project(vp, edge.a, size),
                viewport::project(vp, edge.b, size),
            ) else {
                continue;
            };
            let (width, color) = if edge.face_selected {
                (2.0_f32, egui::Color32::from_rgb(
                    viewport::EDGE_FACE_SELECTED_SRGB[0],
                    viewport::EDGE_FACE_SELECTED_SRGB[1],
                    viewport::EDGE_FACE_SELECTED_SRGB[2],
                ))
            } else if edge.node_selected {
                (1.6_f32, egui::Color32::from_rgb(
                    viewport::EDGE_NODE_SELECTED_SRGB[0],
                    viewport::EDGE_NODE_SELECTED_SRGB[1],
                    viewport::EDGE_NODE_SELECTED_SRGB[2],
                ))
            } else {
                (1.0_f32, egui::Color32::from_rgba_unmultiplied(
                    viewport::EDGE_PLAIN_SRGB[0],
                    viewport::EDGE_PLAIN_SRGB[1],
                    viewport::EDGE_PLAIN_SRGB[2],
                    viewport::EDGE_PLAIN_ALPHA,
                ))
            };
            painter.line_segment(
                [
                    egui::pos2(rect.left() + a.0, rect.top() + a.1),
                    egui::pos2(rect.left() + b.0, rect.top() + b.1),
                ],
                egui::Stroke::new(width, color),
            );
        }
    }

    /// Draw the transform gizmo over the viewport.
    ///
    /// Shared by both viewport backends: the handle layout was computed in
    /// screen space by the input pass, so what is drawn here is exactly what
    /// can be grabbed.
    fn paint_gizmo(&self, painter: &egui::Painter, rect: egui::Rect) {
        // The pivot, when the user placed one: a mark where the gizmo sits and
        // what a rotation or a scale turns about.
        if let Some(pivot) = self.pivot {
            let size = [rect.width(), rect.height()];
            let aspect = size[0] / size[1].max(1.0);
            let vp = self.camera().view_proj(aspect);
            if let Some((x, y, _)) = viewport::project(vp, pivot, size) {
                let p = rect.min + egui::vec2(x, y);
                let color = egui::Color32::from_rgb(190, 120, 255);
                painter.circle_stroke(p, 6.0, egui::Stroke::new(1.4_f32, color));
                painter.line_segment(
                    [p - egui::vec2(10.0, 0.0), p + egui::vec2(10.0, 0.0)],
                    egui::Stroke::new(1.0_f32, color),
                );
                painter.line_segment(
                    [p - egui::vec2(0.0, 10.0), p + egui::vec2(0.0, 10.0)],
                    egui::Stroke::new(1.0_f32, color),
                );
            }
        }
        // A live snapped drag shows exactly where it is landing, above the
        // handles that are being dragged.
        if let Some(p) = self.snap_marker {
            let color = egui::Color32::from_rgb(255, 210, 90);
            painter.circle_stroke(p, 5.0, egui::Stroke::new(1.6_f32, color));
            painter.line_segment(
                [p - egui::vec2(9.0, 0.0), p + egui::vec2(9.0, 0.0)],
                egui::Stroke::new(1.2_f32, color),
            );
            painter.line_segment(
                [p - egui::vec2(0.0, 9.0), p + egui::vec2(0.0, 9.0)],
                egui::Stroke::new(1.2_f32, color),
            );
        }
        let Some(layout) = self.gizmo.layout.as_ref() else { return };
        let mode = match self.tool {
            ActiveTool::Select => return,
            ActiveTool::Move => TransformMode::Move,
            ActiveTool::Scale => TransformMode::Scale,
            ActiveTool::Rotate => TransformMode::Rotate,
        };
        let hot = self.gizmo.highlight();

        if mode == TransformMode::Rotate {
            for (axis, pts) in &layout.rings {
                if pts.len() < 2 {
                    continue;
                }
                let on = Some(gizmo::Handle::Axis(*axis)) == hot;
                let mut closed = pts.clone();
                closed.push(pts[0]);
                painter.add(egui::Shape::line(
                    closed,
                    egui::Stroke::new(if on { 3.0_f32 } else { 1.6_f32 }, axis.color(on)),
                ));
            }
            return;
        }

        // The plane squares, under the arms: a filled quad in the two axis
        // colours of the plane it spans.
        for (plane, quad) in &layout.planes {
            let on = Some(gizmo::Handle::Plane(*plane)) == hot;
            let color = plane.color(on);
            painter.add(egui::Shape::convex_polygon(
                quad.to_vec(),
                if on {
                    color.gamma_multiply(0.55)
                } else {
                    color.gamma_multiply(0.25)
                },
                egui::Stroke::new(if on { 2.0_f32 } else { 1.0_f32 }, color),
            ));
            if on {
                let centre = egui::pos2(
                    (quad[0].x + quad[1].x + quad[2].x + quad[3].x) / 4.0,
                    (quad[0].y + quad[1].y + quad[2].y + quad[3].y) / 4.0,
                );
                painter.text(
                    centre + egui::vec2(0.0, -10.0),
                    egui::Align2::CENTER_BOTTOM,
                    plane.label(),
                    egui::FontId::monospace(11.0),
                    egui::Color32::WHITE,
                );
            }
        }

        for (axis, tip) in &layout.arms {
            let on = Some(gizmo::Handle::Axis(*axis)) == hot;
            let color = axis.color(on);
            painter.line_segment(
                [layout.origin, *tip],
                egui::Stroke::new(if on { 4.0_f32 } else { 2.4_f32 }, color),
            );
            if mode == TransformMode::Scale {
                // A square cap reads as "scale" at a glance, a round one as
                // "move".
                painter.rect_filled(
                    egui::Rect::from_center_size(*tip, egui::vec2(9.0, 9.0)),
                    1.0,
                    color,
                );
            } else {
                painter.circle_filled(*tip, if on { 5.0_f32 } else { 4.0_f32 }, color);
            }
            if on {
                painter.text(
                    *tip + egui::vec2(9.0, -9.0),
                    egui::Align2::LEFT_BOTTOM,
                    axis.label(),
                    egui::FontId::monospace(11.0),
                    egui::Color32::WHITE,
                );
            }
        }

        // The centre handle, over everything: it faces the camera, so it stays
        // the same size on screen however far away the gizmo is.
        let on = hot == Some(gizmo::Handle::Centre);
        let reach = gizmo::CENTRE_PIXELS;
        let rect = egui::Rect::from_center_size(layout.origin, egui::vec2(reach, reach) * 2.0);
        let (fill, stroke) = if on {
            (egui::Color32::from_rgb(255, 214, 102), egui::Color32::WHITE)
        } else {
            (egui::Color32::from_gray(235), egui::Color32::from_gray(120))
        };
        painter.rect_filled(rect, 1.0, fill);
        painter.rect_stroke(rect, 1.0, egui::Stroke::new(1.4_f32, stroke));
        if on {
            painter.text(
                layout.origin + egui::vec2(reach + 6.0, -reach - 2.0),
                egui::Align2::LEFT_BOTTOM,
                gizmo::Handle::Centre.label(),
                egui::FontId::monospace(11.0),
                egui::Color32::WHITE,
            );
        }
    }

    fn handle_status_bar(&self, ctx: &egui::Context) {
        egui::TopBottomPanel::bottom("status").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.label(&self.status);
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let file = self
                        .current_file
                        .as_ref()
                        .map(|p| p.display().to_string())
                        .unwrap_or_else(|| "untitled".into());
                    ui.label(file);
                });
            });
        });
    }

    // --- Animation --------------------------------------------------------------

    /// Build a spin clip for the selected nodes: one full turn about Y over
    /// [`SPIN_SECONDS`], in quarter-turn keys starting from each node's own
    /// rotation.
    ///
    /// The clip is named around "spin" without colliding with the clips the
    /// transport already holds, selected for playback and shown in the
    /// timeline; the nodes themselves are untouched until it runs.
    fn add_spin_clip(&mut self) {
        let ids: Vec<NodeId> = self.selection.selected_nodes().collect();
        if ids.is_empty() {
            self.status = "Select a node to animate.".into();
            return;
        }
        let name = self.unique_clip_name("spin");
        let mut clip = Clip::new(name.clone());
        for id in &ids {
            let start = self
                .scene
                .get(*id)
                .map(|n| n.transform.rotation)
                .unwrap_or(Quat::IDENTITY);
            let mut track = TransformTrack::targeting(*id);
            for step in 0..=SPIN_STEPS {
                let time = f64::from(step) * SPIN_SECONDS / f64::from(SPIN_STEPS);
                let turn = Quat::from_rotation_y(
                    std::f32::consts::TAU * step as f32 / SPIN_STEPS as f32,
                );
                track.add_rotation_key(time, turn * start, Interp::Linear);
            }
            clip.add_track(track);
        }
        self.anim.library_mut().add_clip(clip);
        self.anim.select_clip(&name);
        self.anim_open = true;
        self.status = format!(
            "Created {name} — {SPIN_SECONDS:.2} s over {} node(s).",
            ids.len()
        );
    }

    /// A clip name around `base` that the transport does not hold yet.
    fn unique_clip_name(&self, base: &str) -> String {
        let mut name = base.to_string();
        let mut n = 2;
        while self.anim.library().clip(&name).is_some() {
            name = format!("{base} {n}");
            n += 1;
        }
        name
    }

    /// Every key time in the selected clip, sorted and deduplicated — what the
    /// timeline draws its ticks from.
    fn clip_key_times(&self) -> Vec<f32> {
        let Some(clip) = self.anim.current_clip() else {
            return Vec::new();
        };
        let mut times: Vec<f32> = clip
            .tracks()
            .iter()
            .flat_map(|track| {
                track
                    .position
                    .keys()
                    .iter()
                    .map(|key| key.time)
                    .chain(track.rotation.keys().iter().map(|key| key.time))
                    .chain(track.scale.keys().iter().map(|key| key.time))
            })
            .map(|time| time as f32)
            .collect();
        times.sort_by(f32::total_cmp);
        times.dedup();
        times
    }

    /// Start or pause the transport.
    fn toggle_playback(&mut self) {
        let Some(name) = self.anim.current_clip_name().map(str::to_string) else {
            self.status = "No clip — Animate ▸ Spin Selected to make one.".into();
            return;
        };
        if self.anim.playing {
            self.anim.pause();
            self.status = format!("Paused at {:.2} s.", self.anim.time);
        } else {
            self.anim.play();
            self.status = format!("Playing {name}.");
        }
    }

    /// Stop the transport, rewind, and put the scene back at the clip's start.
    fn stop_playback(&mut self) {
        self.anim.stop();
        self.pose_current();
        self.status = "Stopped.".into();
    }

    /// Seek the transport and leave the scene posed there.
    fn scrub_to(&mut self, time: f64) {
        self.anim.seek(time);
        self.pose_current();
        self.status = self.transport_readout();
    }

    /// What a scrub or a stop reports: where the transport now stands.
    fn transport_readout(&self) -> String {
        match self.anim.current_clip_name() {
            Some(name) => format!(
                "{name} — {:.2} s of {:.2} s.",
                self.anim.time,
                self.anim.duration()
            ),
            None => "No clip to scrub.".into(),
        }
    }

    /// Advance the transport by one frame and pose the scene with the result.
    ///
    /// Playback is a view over the clip, not an edit: it writes node
    /// transforms so the frame shows the animation, and it leaves no undo
    /// entry — whatever pose it stops at is simply where the scene stands.
    fn advance_animation(&mut self, delta: f64) {
        let poses = self.anim.step(delta);
        if poses.is_empty() {
            return;
        }
        self.apply_poses(&poses);
    }

    /// Pose the scene at the transport's current time without running the
    /// clock.
    fn pose_current(&mut self) {
        let Some(poses) = self
            .anim
            .current_clip()
            .map(|clip| clip.sample_all(self.anim.time))
        else {
            return;
        };
        self.apply_poses(&poses);
    }

    /// Write sampled transforms onto their nodes.
    ///
    /// A node the clip names may be gone; its pose is skipped.
    fn apply_poses(&mut self, poses: &[(NodeId, Transform)]) {
        for (id, transform) in poses {
            if let Ok(node) = self.scene.get_mut(*id) {
                node.transform = *transform;
            }
        }
        self.dirty = true;
    }

    /// The clip and node the timeline's key commands work on: the current
    /// clip, the one selected node, and a track in the clip that drives it.
    ///
    /// Every refusal says which of the three is missing.
    fn key_edit_target(&self) -> Result<(String, NodeId), String> {
        let Some(clip_name) = self.anim.current_clip_name().map(str::to_string) else {
            return Err("No clip — Animate ▸ Spin Selected to make one.".into());
        };
        let ids: Vec<NodeId> = self.selection.selected_nodes().collect();
        if ids.len() != 1 {
            return Err("Select one node to edit its keys.".into());
        }
        let id = ids[0];
        let driven = self
            .anim
            .current_clip()
            .map(|clip| clip.tracks().iter().any(|t| t.target == Some(id)))
            .unwrap_or(false);
        if !driven {
            return Err("The clip does not drive the selected node — key it first.".into());
        }
        Ok((clip_name, id))
    }

    /// Key the selected node's current transform at the playhead: records
    /// position, rotation and scale into its track, making the track when the
    /// clip does not drive the node yet.
    ///
    /// A key already sitting at that exact time is overwritten, the rule
    /// `Track::add_key` always applies. One undo step.
    fn key_transform(&mut self) {
        let Some(clip_name) = self.anim.current_clip_name().map(str::to_string) else {
            self.status = "No clip — Animate ▸ Spin Selected to make one.".into();
            return;
        };
        let ids: Vec<NodeId> = self.selection.selected_nodes().collect();
        if ids.len() != 1 {
            self.status = "Select one node to key.".into();
            return;
        }
        let id = ids[0];
        let Ok(node) = self.scene.get(id) else {
            self.status = "Select one node to key.".into();
            return;
        };
        let transform = node.transform;
        let name = node.name.clone();
        let time = self.anim.time;
        let mut made_track = false;
        self.with_edit("Key Transform", |app| {
            let Some(clip) = app.anim.library_mut().clip_mut(&clip_name) else {
                return;
            };
            let index = match clip.tracks().iter().position(|t| t.target == Some(id)) {
                Some(index) => index,
                None => {
                    made_track = true;
                    clip.add_track(TransformTrack::targeting(id));
                    clip.tracks().len() - 1
                }
            };
            if let Some(track) = clip.track_mut(index) {
                track.add_position_key(time, transform.translation, Interp::Linear);
                track.add_rotation_key(time, transform.rotation, Interp::Linear);
                track.add_scale_key(time, transform.scale, Interp::Linear);
            }
        });
        self.status = format!(
            "Keyed {name} at {time:.2} s — 3 component(s){}.",
            if made_track { ", new track" } else { "" }
        );
    }

    /// Move the selected node's key column from `from` to `to`. One undo
    /// step; a time with no key is refused by name.
    fn retime_key_column(&mut self, from: f64, to: f64) {
        let (clip_name, id) = match self.key_edit_target() {
            Ok(target) => target,
            Err(message) => {
                self.status = message;
                return;
            }
        };
        if from == to {
            self.status = format!("Key already sits at {to:.2} s.");
            return;
        }
        let mut moved = 0usize;
        self.with_edit("Retime Key", |app| {
            let Some(clip) = app.anim.library_mut().clip_mut(&clip_name) else {
                return;
            };
            let index = clip.tracks().iter().position(|t| t.target == Some(id));
            if let Some(index) = index {
                if let Some(track) = clip.track_mut(index) {
                    moved = track.retime_keys(from, to);
                }
            }
        });
        if moved == 0 {
            self.status = format!("No key at {from:.2} s.");
            return;
        }
        self.key_selected = Some(to);
        self.status = format!("Key retimed {from:.2} s → {to:.2} s ({moved} component(s)).");
    }

    /// Remove the selected node's key column at `time`. One undo step; a time
    /// with no key is refused by name.
    fn delete_key_at(&mut self, time: f64) {
        let (clip_name, id) = match self.key_edit_target() {
            Ok(target) => target,
            Err(message) => {
                self.status = message;
                return;
            }
        };
        let mut removed = 0usize;
        self.with_edit("Delete Key", |app| {
            let Some(clip) = app.anim.library_mut().clip_mut(&clip_name) else {
                return;
            };
            let index = clip.tracks().iter().position(|t| t.target == Some(id));
            if let Some(index) = index {
                if let Some(track) = clip.track_mut(index) {
                    removed = track.remove_keys_at(time);
                }
            }
        });
        if removed == 0 {
            self.status = format!("No key at {time:.2} s.");
            return;
        }
        self.key_selected = None;
        self.status = format!("Deleted the key at {time:.2} s ({removed} component(s)).");
    }

    /// Slide the selected clip's whole key set by `delta` seconds, posing the
    /// scene at the playhead again. One undo step; a clip with no keys or a
    /// shift of nothing is refused by name and leaves the stack alone.
    fn shift_clip(&mut self, delta: f64) {
        let Some(name) = self.anim.current_clip_name().map(str::to_string) else {
            self.status = "No clip to shift.".into();
            return;
        };
        if delta == 0.0 {
            self.status = "A shift of 0 s changes nothing.".into();
            return;
        }
        let mut moved = 0usize;
        self.with_edit("Shift Clip", |app| {
            if let Some(clip) = app.anim.library_mut().clip_mut(&name) {
                moved = clip.shift(delta);
            }
            if moved > 0 {
                app.pose_current();
            }
        });
        if moved == 0 {
            self.status = "The clip has no keys to shift.".into();
            return;
        }
        self.status = format!("Clip shifted {delta:+.2} s ({moved} component(s)).");
        self.key_selected = None;
    }

    /// Scale every key time of the selected clip by `factor` — a slow-down or
    /// speed-up about time zero — and pose the scene again. One undo step; a
    /// factor that would change nothing (or is not positive) is refused.
    fn stretch_clip(&mut self, factor: f64) {
        let Some(name) = self.anim.current_clip_name().map(str::to_string) else {
            self.status = "No clip to stretch.".into();
            return;
        };
        if !(factor.is_finite() && factor > 0.0) || factor == 1.0 {
            self.status = "A stretch needs a positive factor other than 1.".into();
            return;
        }
        let mut moved = 0usize;
        let mut duration = 0.0f64;
        self.with_edit("Stretch Clip", |app| {
            if let Some(clip) = app.anim.library_mut().clip_mut(&name) {
                moved = clip.scale_time(factor);
                duration = clip.duration();
            }
            if moved > 0 {
                app.anim.seek(app.anim.time.min(duration));
                app.pose_current();
            }
        });
        if moved == 0 {
            self.status = "The clip has no keys to stretch.".into();
            return;
        }
        self.status = format!(
            "Clip stretched ×{factor:.2} — now {duration:.2} s ({moved} component(s))."
        );
        self.key_selected = None;
    }

    /// Cut the selected clip to `[start, end]`: keys outside the range go and
    /// the survivors slide so the cut's start becomes time zero. One undo
    /// step; a range with no length, or one that holds no keys, is refused.
    fn crop_clip(&mut self, start: f64, end: f64) {
        let Some(name) = self.anim.current_clip_name().map(str::to_string) else {
            self.status = "No clip to trim.".into();
            return;
        };
        if !(start.is_finite() && end.is_finite()) || start >= end {
            self.status = "Trim needs a range with some length inside the clip.".into();
            return;
        }
        let mut removed = 0usize;
        let mut duration = 0.0f64;
        self.with_edit("Trim Clip", |app| {
            if let Some(clip) = app.anim.library_mut().clip_mut(&name) {
                removed = clip.crop(start, end);
                duration = clip.duration();
            }
            if removed > 0 {
                app.anim.seek(0.0);
                app.pose_current();
            }
        });
        if removed == 0 {
            self.status = "No keys inside that range.".into();
            return;
        }
        self.key_selected = None;
        self.status = format!(
            "Trimmed {removed} key(s) — the clip is now {duration:.2} s from {start:.2} s."
        );
    }

    /// The timeline panel: the clip picker, the transport buttons, and the
    /// scrub slider with the selected clip's key times under it.
    fn handle_timeline(&mut self, ctx: &egui::Context) {
        if !self.anim_open {
            return;
        }
        egui::TopBottomPanel::bottom("timeline").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.heading("Timeline");
                if ui.button("Close").clicked() {
                    self.anim_open = false;
                }
                ui.separator();

                let names: Vec<String> = self
                    .anim
                    .library()
                    .clip_names()
                    .iter()
                    .map(|name| name.to_string())
                    .collect();
                let current = self
                    .anim
                    .current_clip_name()
                    .unwrap_or("(no clip)")
                    .to_string();
                egui::ComboBox::from_label("Clip")
                    .selected_text(current)
                    .show_ui(ui, |ui| {
                        for name in &names {
                            if ui.selectable_label(false, name).clicked() {
                                self.anim.select_clip(name);
                                self.pose_current();
                            }
                        }
                    });
                ui.separator();

                let playing = self.anim.playing;
                if ui.button(if playing { "Pause" } else { "Play" }).clicked() {
                    self.toggle_playback();
                }
                if ui.button("Stop").clicked() {
                    self.stop_playback();
                }
                let mut looping = self.anim.looping;
                if ui.checkbox(&mut looping, "Loop").changed() {
                    self.anim.looping = looping;
                }
                ui.separator();
                if ui
                    .button("Key")
                    .on_hover_text("Record the selected node's transform at the playhead")
                    .clicked()
                {
                    self.key_transform();
                }
                let picked = self.key_selected;
                if ui
                    .add_enabled(picked.is_some(), egui::Button::new("Delete Key"))
                    .on_hover_text("Remove the key column picked in the row below")
                    .clicked()
                {
                    if let Some(time) = picked {
                        self.delete_key_at(time);
                    }
                }
                ui.separator();
                ui.label(self.transport_readout());
            });

            // Clip-time tools: a whole-clip slide, a stretch about zero, and
            // trims at the playhead — each one undoable.
            ui.horizontal(|ui| {
                ui.label("Clip time:");
                ui.add(
                    egui::DragValue::new(&mut self.clip_shift)
                        .speed(0.05)
                        .suffix(" s"),
                )
                .on_hover_text("Seconds to move the whole clip by");
                if ui
                    .button("Shift")
                    .on_hover_text("Move every key of the clip by that many seconds")
                    .clicked()
                {
                    self.shift_clip(f64::from(self.clip_shift));
                }
                ui.separator();
                ui.add(
                    egui::DragValue::new(&mut self.clip_stretch)
                        .speed(0.05)
                        .range(0.1..=10.0)
                        .suffix(" ×"),
                )
                .on_hover_text("Factor to scale every key time by, about zero");
                if ui
                    .button("Stretch")
                    .on_hover_text("Scale the clip's key times by that factor")
                    .clicked()
                {
                    self.stretch_clip(f64::from(self.clip_stretch));
                }
                ui.separator();
                if ui
                    .button("Trim Start")
                    .on_hover_text("Cut everything before the playhead and start the clip there")
                    .clicked()
                {
                    let start = self.anim.time;
                    let end = self.anim.duration();
                    self.crop_clip(start, end);
                }
                if ui
                    .button("Trim End")
                    .on_hover_text("Cut everything after the playhead")
                    .clicked()
                {
                    let end = self.anim.time;
                    self.crop_clip(0.0, end);
                }
            });

            let duration = self.anim.duration() as f32;
            let mut time = self.anim.time as f32;
            let changed = ui
                .add_enabled(
                    duration > 0.0,
                    egui::Slider::new(&mut time, 0.0..=duration.max(0.001)).suffix(" s"),
                )
                .changed();
            if changed {
                self.scrub_to(time as f64);
            }
            self.handle_key_row(ui, duration);
            if self.key_selected.is_some() {
                self.handle_key_easing(ui);
            }
            self.handle_curve_strip(ui);
        });
    }

    /// The curve strip under the key row: the picked node's chosen channel
    /// drawn across the current clip, its keys ticked along the bottom edge and
    /// the playhead marked. A click or drag on the strip scrubs.
    fn handle_curve_strip(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.label("Curve:");
            egui::ComboBox::from_id_salt("curve_channel")
                .selected_text(self.curve_channel.label())
                .show_ui(ui, |ui| {
                    for channel in CurveChannel::ALL {
                        if ui
                            .selectable_label(self.curve_channel == channel, channel.label())
                            .clicked()
                        {
                            self.curve_channel = channel;
                        }
                    }
                });
            ui.label(
                "Position Px/Py/Pz, rotation Rx/Ry/Rz in degrees, scale Sx/Sy/Sz",
            )
            .on_hover_text("The channel the strip plots for the selected node");
        });

        let samples = self.curve_samples();
        let keys = self.curve_key_times();
        let width = ui.available_width().max(120.0);
        let (rect, response) =
            ui.allocate_exact_size(egui::vec2(width, 84.0), egui::Sense::click_and_drag());
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 3.0, ui.visuals().extreme_bg_color);
        let Some(bounds) = curve_view::bounds(&samples) else {
            painter.text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                "select one node the clip drives to plot its curve",
                egui::FontId::proportional(11.0),
                ui.visuals().weak_text_color(),
            );
            return;
        };
        // Zero in view: a flat channel reads as a line through the middle and
        // the zero line is what tells a rise from a fall.
        if bounds.min_value <= 0.0 && bounds.max_value >= 0.0 {
            let y = curve_view::to_screen(
                rect,
                &bounds,
                &CurveSample {
                    time: bounds.min_time,
                    value: 0.0,
                },
            )
            .y;
            painter.line_segment(
                [egui::pos2(rect.left(), y), egui::pos2(rect.right(), y)],
                egui::Stroke::new(1.0_f32, ui.visuals().weak_text_color().gamma_multiply(0.4)),
            );
        }
        let points: Vec<egui::Pos2> = samples
            .iter()
            .map(|sample| curve_view::to_screen(rect, &bounds, sample))
            .collect();
        if points.len() >= 2 {
            painter.add(egui::Shape::line(
                points,
                egui::Stroke::new(1.5_f32, ui.visuals().hyperlink_color),
            ));
        }
        // Keys tick along the bottom edge, where they cannot hide the curve.
        for time in keys {
            let x = curve_view::x_at_time(rect, &bounds, time);
            painter.line_segment(
                [
                    egui::pos2(x, rect.bottom()),
                    egui::pos2(x, rect.bottom() - 6.0),
                ],
                egui::Stroke::new(1.0_f32, ui.visuals().strong_text_color()),
            );
        }
        let time = self.anim.time;
        if time >= bounds.min_time && time <= bounds.max_time {
            let x = curve_view::x_at_time(rect, &bounds, time);
            painter.line_segment(
                [egui::pos2(x, rect.top()), egui::pos2(x, rect.bottom())],
                egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(255, 170, 60)),
            );
        }
        if let Some(pos) = response.interact_pointer_pos() {
            self.scrub_to(curve_view::time_at_x(rect, &bounds, pos.x));
        }
    }

    /// The curve strip's samples: the selected node's plotted channel over the
    /// current clip. Empty when no clip drives the one selected node.
    fn curve_samples(&self) -> Vec<CurveSample> {
        // A smooth line across any clip length; the strip is ~1000 px wide.
        const CURVE_STEPS: usize = 200;
        let Ok((clip_name, id)) = self.key_edit_target() else {
            return Vec::new();
        };
        let Some(clip) = self.anim.library().clip(&clip_name) else {
            return Vec::new();
        };
        let duration = clip.duration();
        if duration <= 0.0 {
            return Vec::new();
        }
        plot_clip(clip, id, self.curve_channel, 0.0, duration, CURVE_STEPS)
    }

    /// The times the plotted node's clip holds keys at, for the strip's ticks.
    fn curve_key_times(&self) -> Vec<f64> {
        let Ok((clip_name, id)) = self.key_edit_target() else {
            return Vec::new();
        };
        self.anim
            .library()
            .clip(&clip_name)
            .and_then(|clip| {
                clip.tracks()
                    .iter()
                    .rev()
                    .find(|track| track.target == Some(id))
            })
            .map(|track| track.key_times())
            .unwrap_or_default()
    }

    /// The easing picker under the key row: the four modes, with the picked
    /// key column's own highlighted. A click is one undo step.
    fn handle_key_easing(&mut self, ui: &mut egui::Ui) {
        let current = self.selected_key_interp();
        ui.horizontal(|ui| {
            ui.label("Easing:");
            for mode in Interp::ALL {
                let hover = match mode {
                    Interp::Step => "Hold this key's value until the next key",
                    Interp::Linear => "Constant speed into the next key",
                    Interp::Smooth => "Ease out of this key and into the next",
                    Interp::Ease => "Gentle at both ends, fastest in the middle",
                };
                if ui
                    .selectable_label(current == Some(mode), mode.label())
                    .on_hover_text(hover)
                    .clicked()
                {
                    self.set_key_easing(mode);
                }
            }
        });
    }

    /// The mode of the key column picked in the timeline, taken from the first
    /// component that holds a key there. `None` when nothing is picked.
    fn selected_key_interp(&self) -> Option<Interp> {
        let (clip_name, id) = self.key_edit_target().ok()?;
        let time = self.key_selected?;
        let clip = self.anim.library().clip(&clip_name)?;
        let track = clip.tracks().iter().find(|t| t.target == Some(id))?;
        track
            .position
            .keys()
            .iter()
            .find(|k| k.time == time)
            .map(|k| k.interp)
            .or_else(|| {
                track
                    .rotation
                    .keys()
                    .iter()
                    .find(|k| k.time == time)
                    .map(|k| k.interp)
            })
            .or_else(|| {
                track
                    .scale
                    .keys()
                    .iter()
                    .find(|k| k.time == time)
                    .map(|k| k.interp)
            })
    }

    /// Set the easing of the key column picked in the timeline. One undo step;
    /// a time with no key is refused by name.
    fn set_key_easing(&mut self, interp: Interp) {
        let (clip_name, id) = match self.key_edit_target() {
            Ok(target) => target,
            Err(message) => {
                self.status = message;
                return;
            }
        };
        let Some(time) = self.key_selected else {
            self.status = "Pick a key in the row first.".into();
            return;
        };
        let mut changed = 0usize;
        self.with_edit("Key Easing", |app| {
            let Some(clip) = app.anim.library_mut().clip_mut(&clip_name) else {
                return;
            };
            let index = clip.tracks().iter().position(|t| t.target == Some(id));
            if let Some(index) = index {
                if let Some(track) = clip.track_mut(index) {
                    changed = track.set_interp_at(time, interp);
                }
            }
        });
        if changed == 0 {
            self.status = format!("No key at {time:.2} s.");
            return;
        }
        self.status = format!("Key at {time:.2} s: {}.", interp.label());
    }

    /// The timeline's key row: one diamond per key time of the selected
    /// node's track in the current clip — the clip's own times, dimmed and
    /// inert, when no single driven node is selected.
    ///
    /// Click a diamond to pick it and scrub there; drag one to slide its whole
    /// position/rotation/scale column, the release committing one undo step. A
    /// landing under 5 ms from where the key sits reads as picking it, not as
    /// a move.
    fn handle_key_row(&mut self, ui: &mut egui::Ui, duration: f32) {
        if duration <= 0.0 {
            self.key_selected = None;
            self.key_drag = None;
            return;
        }
        let (times, editable) = match self.key_edit_target() {
            Ok((_, id)) => (
                self.anim
                    .current_clip()
                    .and_then(|clip| clip.tracks().iter().find(|t| t.target == Some(id)))
                    .map(|track| track.key_times())
                    .unwrap_or_default(),
                true,
            ),
            Err(_) => (
                self.clip_key_times().into_iter().map(f64::from).collect(),
                false,
            ),
        };
        if times.is_empty() && !editable {
            return;
        }
        let (rect, response) = ui.allocate_exact_size(
            egui::vec2(ui.available_width(), 24.0),
            egui::Sense::click_and_drag(),
        );
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 0.0, ui.visuals().extreme_bg_color);
        let x_of = |t: f64| rect.left() + (t as f32 / duration) * rect.width();
        let time_at = |x: f32| {
            (((x - rect.left()) / rect.width()).clamp(0.0, 1.0) as f64) * f64::from(duration)
        };

        // The playhead over the row, then the keys: the dragged one fades at
        // its old time while the accent diamond previews where it will land.
        let head = x_of(self.anim.time);
        painter.line_segment(
            [
                egui::pos2(head, rect.top()),
                egui::pos2(head, rect.bottom()),
            ],
            egui::Stroke::new(1.0_f32, ui.visuals().weak_text_color()),
        );
        let accent = ui.visuals().selection.bg_fill;
        let normal = ui.visuals().strong_text_color();
        let dim = ui.visuals().weak_text_color();
        let landed = self.key_drag.map(|(_, to)| to);
        let diamond = |painter: &egui::Painter, x: f32, color: egui::Color32| {
            let r = 4.5;
            let centre = egui::pos2(x, rect.center().y);
            painter.add(egui::Shape::convex_polygon(
                vec![
                    egui::pos2(centre.x, centre.y - r),
                    egui::pos2(centre.x + r, centre.y),
                    egui::pos2(centre.x, centre.y + r),
                    egui::pos2(centre.x - r, centre.y),
                ],
                color,
                egui::Stroke::new(0.5_f32, color.gamma_multiply(0.6)),
            ));
        };
        for &t in &times {
            let lifted = self.key_drag.map(|(from, _)| from == t).unwrap_or(false);
            let color = if lifted {
                dim
            } else if self.key_selected == Some(t) {
                accent
            } else {
                normal
            };
            diamond(&painter, x_of(t), color);
        }
        if let Some(to) = landed {
            diamond(&painter, x_of(to), accent);
        }
        if !editable {
            self.key_selected = None;
            self.key_drag = None;
            return;
        }

        let grab = |x: f32| {
            times
                .iter()
                .copied()
                .find(|&t| (x_of(t) - x).abs() <= 6.0)
        };
        if response.drag_started() {
            if let Some(pos) = response.interact_pointer_pos() {
                if let Some(t) = grab(pos.x) {
                    self.key_drag = Some((t, t));
                    self.key_selected = Some(t);
                }
            }
        } else if response.dragged() {
            if let (Some(pos), Some((from, _))) = (response.interact_pointer_pos(), self.key_drag)
            {
                self.key_drag = Some((from, time_at(pos.x)));
                self.dirty = true;
            }
        } else if response.drag_stopped() {
            if let Some((from, to)) = self.key_drag.take() {
                if (to - from).abs() < 0.005 {
                    self.scrub_to(from);
                } else {
                    self.retime_key_column(from, to);
                }
            }
        } else if response.clicked() {
            if let Some(pos) = response.interact_pointer_pos() {
                match grab(pos.x) {
                    Some(t) => {
                        self.key_selected = Some(t);
                        self.scrub_to(t);
                    }
                    None => self.key_selected = None,
                }
            }
        }
    }

    // --- Game asset prep --------------------------------------------------------

    /// Create a dummy node at the selection's centre — a gameplay attach point,
    /// the kind of node game formats carry beside their geometry.
    ///
    /// With nothing selected it lands on the origin. One undo step, and the
    /// dummy comes up selected so it can be dragged at once.
    /// Game ▸ Generate LODs: cluster-decimated copies of the active mesh,
    /// tagged LOD 1–3 and hidden until isolated, in one undo step.
    ///
    /// Each copy carries the source's transform and a `{name}_LOD{n}` name; a
    /// level whose decimation removed no face is skipped rather than landing
    /// as a duplicate, and with nothing left to remove the scene is untouched.
    fn generate_lods(&mut self) {
        let Some(id) = self.active_mesh_node() else {
            self.status = "Select a mesh first.".into();
            return;
        };
        let Some(source) = self.mesh_copy(id) else {
            self.status = "Selected node has no mesh.".into();
            return;
        };
        let (name, transform) = match self.scene.get(id) {
            Ok(node) => (node.name.clone(), node.transform),
            Err(_) => ("mesh".to_string(), Transform::default()),
        };
        let mut made: Vec<(u8, usize)> = Vec::new();
        self.with_edit("Generate LODs", |app| {
            for (level, resolution) in [(1u8, 6u32), (2, 4), (3, 3)] {
                let Some(copy) = source.decimate_clustered(resolution) else {
                    continue;
                };
                if copy.faces.len() >= source.faces.len() {
                    continue;
                }
                let faces = copy.faces.len();
                let lid = app.scene.create_mesh(format!("{name}_LOD{level}"), copy);
                if let Ok(node) = app.scene.get_mut(lid) {
                    node.transform = transform;
                    node.lod = Some(level);
                    node.visible = false;
                }
                made.push((level, faces));
            }
        });
        if made.is_empty() {
            self.status =
                format!("Nothing to decimate — {name} is already at grid resolution.");
            return;
        }
        let counts = made
            .iter()
            .map(|(level, faces)| format!("LOD{level}: {faces}"))
            .collect::<Vec<_>>()
            .join(", ");
        self.status = format!(
            "Generated {} LOD(s) for {name} — {counts} face(s), hidden until Game ▸ Isolate LOD n.",
            made.len()
        );
    }

    /// The non-rendered attach point a game format carries beside its
    /// geometry, placed at the selection's centre (the origin when nothing is
    /// selected) and selected on arrival. One undo step.
    fn add_dummy(&mut self) {
        let ids: Vec<NodeId> = self.selection.selected_nodes().collect();
        let mut centre = Vec3::ZERO;
        if !ids.is_empty() {
            let mut sum = Vec3::ZERO;
            for id in &ids {
                if let Ok(world) = self.scene.world_transform(*id) {
                    sum += world.translation;
                }
            }
            centre = sum / ids.len() as f32;
        }
        let name = format!("dummy {}", self.scene.node_count() + 1);
        let status = format!("Added {name} — a non-rendered attach point.");
        self.with_edit("Add Dummy", |app| {
            let id = app.scene.create_dummy(name);
            if let Ok(node) = app.scene.get_mut(id) {
                node.transform.translation = centre;
            }
            app.selection.clear();
            app.selection.select_node(id);
        });
        self.status = status;
    }

    /// Tag the selected nodes with an LOD level (0 = highest detail), or clear
    /// the tag. One undo step; geometry and pose stay untouched.
    fn set_lod(&mut self, level: Option<u8>) {
        let ids: Vec<NodeId> = self.selection.selected_nodes().collect();
        if ids.is_empty() {
            self.status = "Select a node to tag.".into();
            return;
        }
        let label = match level {
            Some(n) => format!("Set LOD {n}"),
            None => "Clear LOD".into(),
        };
        self.with_edit(&label, |app| {
            for id in &ids {
                if let Ok(node) = app.scene.get_mut(*id) {
                    node.lod = level;
                }
            }
        });
        self.status = match level {
            Some(n) => format!("LOD {n} — {} node(s) tagged.", ids.len()),
            None => format!("LOD cleared — {} node(s).", ids.len()),
        };
    }

    /// Show only the nodes tagged `level`, hiding everything else — the
    /// preview a game model needs while one detail level is being worked on.
    /// One undo step, exactly like Isolate; U shows everything again.
    fn isolate_lod(&mut self, level: u8) {
        let all: Vec<NodeId> = self.scene.iter().map(|n| n.id).collect();
        let keep: Vec<NodeId> = self
            .scene
            .iter()
            .filter(|n| n.lod == Some(level))
            .map(|n| n.id)
            .collect();
        if keep.is_empty() {
            self.status = format!("Nothing is tagged LOD {level} — set it first.");
            return;
        }
        self.with_edit(&format!("Isolate LOD {level}"), |app| {
            for id in &all {
                if let Ok(node) = app.scene.get_mut(*id) {
                    node.visible = keep.contains(id);
                }
            }
        });
        let hidden = all.len() - keep.len();
        self.status = format!(
            "LOD {level} — {} node(s) visible, {hidden} hidden.",
            keep.len()
        );
    }

    /// The game-model report over a set of nodes: triangles per LOD level.
    fn lod_report(&self, ids: &[NodeId]) -> LodReport {
        let mut report = LodReport::default();
        for id in ids {
            let Ok(node) = self.scene.get(*id) else { continue };
            if let NodeKind::Mesh { mesh, .. } = &node.kind {
                report.add(node.lod, mesh.triangulated_count());
            }
        }
        report
    }

    // --- UV editor --------------------------------------------------------------

    /// Number of UV entries in a node's mesh (0 when it has no mesh).
    fn uv_count(&self, id: NodeId) -> usize {
        self.scene
            .get(id)
            .ok()
            .and_then(|n| n.mesh().map(|m| m.uvs.len()))
            .unwrap_or(0)
    }

    /// Whether a node has genuinely projected UVs.
    ///
    /// A mesh that has never been projected still carries a single placeholder
    /// UV slot (core's `Mesh::ensure_attributes` installs one so corner indices
    /// stay valid), so "more than one entry" is what separates real UVs from
    /// that placeholder.
    fn uv_has_real_uvs(&self, id: NodeId) -> bool {
        self.uv_count(id) > 1
    }

    fn handle_uv_editor(&mut self, ctx: &egui::Context) {
        if !self.uv.open {
            return;
        }
        egui::TopBottomPanel::bottom("uv_editor")
            .resizable(true)
            .default_height(420.0)
            .min_height(200.0)
            .show(ctx, |ui| self.uv_panel(ui));
    }

    fn uv_panel(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.heading("UV Editor");
            if ui.button("Close").clicked() {
                self.uv.open = false;
            }
        });
        ui.separator();

        let Some(id) = self.active_mesh_node() else {
            self.uv.retarget(None, 0);
            ui.label("Select a mesh to edit its UVs.");
            return;
        };
        self.uv.retarget(Some(id), self.uv_count(id));
        // The 3D view and the UV canvas look at the same thing: a face-level
        // selection in the viewport is what the canvas highlights.
        self.uv_sync_from_selection(id);

        self.uv_controls(ui, id);
        ui.separator();
        self.uv_canvas(ui, id);

        let selected = self.uv.selected.len();
        let status = if self.uv_has_real_uvs(id) {
            let bounds = match self
                .scene
                .get(id)
                .ok()
                .and_then(|n| n.mesh())
                .and_then(|m| m.uv_bounds())
            {
                Some(b) => format!(
                    "u {:.2}..{:.2}   v {:.2}..{:.2}",
                    b.min.x, b.max.x, b.min.y, b.max.y
                ),
                None => "no finite UVs".to_string(),
            };
            format!("{} UV(s)   {selected} selected   {bounds}", self.uv_count(id))
        } else {
            format!("not projected yet   {selected} selected   (use a Project button)")
        };
        ui.label(status);
    }

    /// The UV editor's button rows: selection, projection and editing.
    fn uv_controls(&mut self, ui: &mut egui::Ui, id: NodeId) {
        let uv_count = self.uv_count(id);
        // Projections need geometry, not UVs; every other edit needs real UVs.
        let has_uvs = self.uv_has_real_uvs(id);
        let has_faces = self
            .scene
            .get(id)
            .ok()
            .and_then(|n| n.mesh())
            .map(|m| !m.faces.is_empty())
            .unwrap_or(false);
        let selected = self.uv.selected.len();
        let faces_selected = self.selection.level == SelectLevel::Face
            && self
                .selection
                .selected_elements(id)
                .map(|s| !s.is_empty())
                .unwrap_or(false);

        ui.horizontal(|ui| {
            ui.label("Selection:");
            if ui
                .add_enabled(has_uvs, egui::Button::new("All"))
                .on_hover_text("Select every UV")
                .clicked()
            {
                self.uv.select_only(0..uv_count as u32);
            }
            if ui
                .add_enabled(selected > 0, egui::Button::new("None"))
                .clicked()
            {
                self.uv.deselect_all();
            }
            if ui
                .add_enabled(faces_selected, egui::Button::new("From Faces"))
                .on_hover_text("Select the UVs of the faces selected in the viewport")
                .clicked()
            {
                self.uv_select_from_faces(id);
            }
            if ui
                .add_enabled(selected > 0, egui::Button::new("Island"))
                .on_hover_text("Select every UV of the islands the selection touches")
                .clicked()
            {
                self.uv_select_island(id);
            }
        });

        // A face's material can be set from the canvas, the way it can from
        // the materials panel: the selected faces take the chosen material.
        ui.horizontal(|ui| {
            ui.label("Material:");
            let names: Vec<String> = self
                .materials
                .materials
                .iter()
                .map(|m| m.name.clone())
                .collect();
            egui::ComboBox::from_id_salt("uv_material")
                .selected_text(
                    names
                        .get(self.current_material)
                        .cloned()
                        .unwrap_or_else(|| "none".into()),
                )
                .show_ui(ui, |ui| {
                    for (index, name) in names.iter().enumerate() {
                        if ui
                            .selectable_label(self.current_material == index, name)
                            .clicked()
                        {
                            self.current_material = index;
                        }
                    }
                });
            if ui
                .add_enabled(faces_selected, egui::Button::new("Assign to Faces"))
                .on_hover_text("Give the faces the canvas selected this material")
                .clicked()
            {
                self.assign_material_to_faces(self.current_material as u32);
            }
        });

        ui.horizontal(|ui| {
            ui.label("Project:");
            for (label, axis) in [
                ("Planar X", Vec3::X),
                ("Planar Y", Vec3::Y),
                ("Planar Z", Vec3::Z),
            ] {
                if ui
                    .add_enabled(has_faces, egui::Button::new(label))
                    .on_hover_text("Project the mesh along this axis (replaces every UV)")
                    .clicked()
                {
                    self.uv_apply(id, label, move |m| m.uv_project_planar(axis));
                }
            }
            if ui
                .add_enabled(has_faces, egui::Button::new("Cylindrical"))
                .clicked()
            {
                self.uv_apply(id, "UV Cylindrical", |m| m.uv_project_cylindrical(Vec3::Y));
            }
            if ui.add_enabled(has_faces, egui::Button::new("Spherical")).clicked() {
                self.uv_apply(id, "UV Spherical", |m| m.uv_project_spherical(Vec3::Y));
            }
            if ui.add_enabled(has_faces, egui::Button::new("Box")).clicked() {
                self.uv_apply(id, "UV Box", |m| m.uv_project_box());
            }
        });

        ui.horizontal(|ui| {
            ui.label("Unwrap:");
            ui.add(
                egui::DragValue::new(&mut self.uv.seam_angle)
                    .range(0.0..=180.0)
                    .suffix("°")
                    .prefix("seam "),
            )
            .on_hover_text(
                "Creases sharper than this become chart seams; 180 leaves only boundaries",
            );
            // A real unwrap rather than a projection: every chart is flattened
            // by a least-squares conformal map, then the charts are laid out in
            // their own atlas cells.
            if ui
                .add_enabled(has_faces, egui::Button::new("Unwrap"))
                .on_hover_text(
                    "Cut at the seam angle and flatten each chart with a least-squares conformal map",
                )
                .clicked()
            {
                let angle = self.uv.seam_angle;
                self.uv_apply(id, "UV Unwrap", move |m| {
                    m.uv_unwrap_lscm(angle);
                });
            }
            ui.separator();
            let edges_selected = self.selection.level == SelectLevel::Edge
                && self.selection.total_element_count() > 0;
            if ui
                .add_enabled(edges_selected, egui::Button::new("Mark Seam"))
                .on_hover_text("Cut the unwrap along the selected edges")
                .clicked()
            {
                self.mark_seam_selected();
            }
            if ui
                .add_enabled(has_faces, egui::Button::new("Clear Seams"))
                .on_hover_text("Remove every marked seam from the selected meshes")
                .clicked()
            {
                self.clear_seams_selected();
            }
        });

        ui.horizontal(|ui| {
            ui.label("Bake:");
            ui.add(
                egui::DragValue::new(&mut self.uv.bake_size)
                    .range(16..=4096)
                    .suffix(" px"),
            )
            .on_hover_text("Texels per side of the baked texture");
            if ui
                .add_enabled(has_faces && has_uvs, egui::Button::new("Bake Material"))
                .on_hover_text(
                    "Flatten the current material's shading into this mesh's UV layout, then \
                     use the baked texture as its base-colour map",
                )
                .clicked()
            {
                let size = self.uv.bake_size;
                self.bake_material(id, size);
            }
            // A bake is only useful once it can leave the app: the material's
            // base-colour texture — the bake, or any loaded map — goes out as
            // a plain PNG.
            let base_map = self.materials.resolve(self.current_material as u32).diffuse_map;
            if ui
                .add_enabled(base_map.is_some(), egui::Button::new("Save Map…"))
                .on_hover_text("Write the material's base-colour texture to a PNG file")
                .clicked()
            {
                if let Some(texture) = base_map {
                    let name = self
                        .materials
                        .textures
                        .get(texture)
                        .map(|t| t.name.clone())
                        .unwrap_or_else(|| "texture".to_string());
                    if let Some(path) = rfd_save_file("PNG", &["png".to_string()], &format!("{name}.png"))
                    {
                        self.save_texture(texture, &path);
                    }
                }
            }
        });

        ui.horizontal(|ui| {
            ui.label("Edit:");
            if ui.add_enabled(has_uvs, egui::Button::new("Normalize")).clicked() {
                self.uv_apply(id, "UV Normalize", |m| m.uv_normalize());
            }
            if ui.add_enabled(has_uvs, egui::Button::new("Flip V")).clicked() {
                self.uv_apply(id, "UV Flip V", |m| m.uv_flip_v());
            }
            ui.add(
                egui::DragValue::new(&mut self.uv.grid)
                    .range(1..=8)
                    .prefix("grid "),
            );
            // The two packers share this grid but group differently: "Pack"
            // welds faces by coincident positions (uv_repack), "Pack Islands"
            // by UV continuity across shared mesh edges (uv_pack_islands).
            if ui
                .add_enabled(has_uvs, egui::Button::new("Pack"))
                .on_hover_text("Copy-position grid repack")
                .clicked()
            {
                let grid = self.uv.grid;
                self.uv_apply(id, "UV Pack", move |m| m.uv_repack(grid));
            }
            if ui
                .add_enabled(has_uvs, egui::Button::new("Pack Islands"))
                .on_hover_text("Pack each UV island into its own atlas cell, preserving its layout")
                .clicked()
            {
                let grid = self.uv.grid.max(1);
                let preserve = self.uv.preserve_scale;
                self.uv_apply(id, "UV Pack Islands", move |m| {
                    if preserve {
                        m.uv_pack_islands_preserving_scale(grid, uv_editor::ISLAND_MARGIN);
                    } else {
                        m.uv_pack_islands(grid, uv_editor::ISLAND_MARGIN);
                    }
                });
            }
            ui.checkbox(
                &mut self.uv.preserve_scale,
                "Keep island sizes relative",
            )
            .on_hover_text("Use one shared scale, so a small island stays small next to a large one");
            ui.separator();
            let can_transform = selected > 0;
            ui.add_enabled(
                can_transform,
                egui::Slider::new(&mut self.uv.scale, 0.1..=4.0).text("Scale"),
            );
            ui.add_enabled(
                can_transform,
                egui::Slider::new(&mut self.uv.rotate_deg, -180.0..=180.0).text("Rotate"),
            );
            if ui
                .add_enabled(can_transform, egui::Button::new("Apply"))
                .on_hover_text("Scale then rotate the selection about its centre")
                .clicked()
            {
                let scale = Vec2::splat(self.uv.scale);
                let rotate = self.uv.rotate_deg.to_radians();
                self.uv_transform(id, scale, rotate);
            }
            if ui
                .add_enabled(can_transform, egui::Button::new("Reset"))
                .clicked()
            {
                self.uv.scale = 1.0;
                self.uv.rotate_deg = 0.0;
            }
        });

        ui.horizontal(|ui| {
            ui.label("Tools:");
            if ui
                .add_enabled(selected > 1, egui::Button::new("Weld"))
                .on_hover_text("Pull the selected UVs closer than 0.005 to their cluster average")
                .clicked()
            {
                self.uv_weld_selected(id);
            }
            if ui
                .add_enabled(faces_selected, egui::Button::new("Split"))
                .on_hover_text("Give the viewport-selected faces their own UV corners")
                .clicked()
            {
                self.uv_split_selected();
            }
            if ui
                .add_enabled(selected > 0, egui::Button::new("Mirror U"))
                .on_hover_text("Reflect the selection in u about its bounds centre")
                .clicked()
            {
                self.uv_mirror_selected(id, true);
            }
            if ui
                .add_enabled(selected > 0, egui::Button::new("Mirror V"))
                .on_hover_text("Reflect the selection in v about its bounds centre")
                .clicked()
            {
                self.uv_mirror_selected(id, false);
            }
            ui.separator();
            ui.checkbox(&mut self.uv.snap, "Snap")
                .on_hover_text("Drag translations land on a 0.05 grid");
        });
    }

    /// The UV canvas: draw the mesh's UVs, then handle pick/drag/band input.
    fn uv_canvas(&mut self, ui: &mut egui::Ui, id: NodeId) {
        let avail = ui.available_size();
        let side = uv_editor::CANVAS_SIZE.min(avail.x).min(avail.y).max(80.0);
        let (rect, response) =
            ui.allocate_exact_size(egui::vec2(side, side), egui::Sense::click_and_drag());
        let painter = ui.painter_at(rect);

        let hovered = match (response.hover_pos(), self.uv_mesh_uvs(id)) {
            (Some(pos), Some(mesh)) => uv_editor::pick_uv(mesh, pos, rect),
            _ => None,
        };
        let background = if self.uv_texture_background {
            self.uv_background_texture()
                .and_then(|index| self.cpu_texture(ui.ctx(), index))
        } else {
            None
        };
        if let Ok(node) = self.scene.get(id) {
            if let Some(mesh) = node.mesh() {
                uv_editor::draw_canvas(&painter, rect, mesh, &self.uv, hovered, background);
            }
        }

        let shift = ui.input(|i| i.modifiers.shift);
        let pointer = response.interact_pointer_pos();
        if response.drag_started() {
            if let Some(pos) = pointer {
                match self.uv_pick(id, pos, rect) {
                    Some(uv) => {
                        if shift {
                            self.uv.selected.insert(uv);
                        } else if !self.uv.selected.contains(&uv) {
                            self.uv.select_only([uv]);
                        }
                        self.uv.drag = Some(uv_editor::UvDrag {
                            before: self.scene.clone(),
                            last: pos,
                            total: Vec2::ZERO,
                        });
                    }
                    None => {
                        if !shift {
                            self.uv.deselect_all();
                        }
                        self.uv.band = Some((pos, pos));
                    }
                }
            }
        } else if response.dragged() {
            if let Some(pos) = pointer {
                if self.uv.drag.is_some() {
                    let snap = self.uv.snap;
                    // Scope the mutable borrow so the mesh can be edited below.
                    let step = {
                        let drag = self.uv.drag.as_mut().expect("checked above");
                        let last = drag.last;
                        drag.last = pos;
                        let delta = uv_editor::canvas_to_uv(pos, rect)
                            - uv_editor::canvas_to_uv(last, rect);
                        let before = drag.total;
                        drag.total += delta;
                        // Snap the *total*, not the frame's step: rounding each
                        // step would stall a slow drag before it ever moved.
                        if snap {
                            uv_editor::snap_uv(drag.total, uv_editor::SNAP_STEP)
                                - uv_editor::snap_uv(before, uv_editor::SNAP_STEP)
                        } else {
                            delta
                        }
                    };
                    self.uv_apply_delta(id, step);
                } else if let Some(band) = self.uv.band.as_mut() {
                    band.1 = pos;
                }
            }
        } else if response.drag_stopped() {
            // A finished move becomes exactly one undo entry.
            if let Some(drag) = self.uv.drag.take() {
                if !self.scene.content_eq(&drag.before) {
                    self.push_scene_edit("UV Move", drag.before);
                    self.dirty = true;
                    self.status = "Moved UVs.".to_string();
                }
            }
            if let Some((a, b)) = self.uv.band.take() {
                let picked = self
                    .uv_mesh_uvs(id)
                    .map(|m| uv_editor::band_select(m, rect, a, b))
                    .unwrap_or_default();
                let count = picked.len();
                if shift {
                    self.uv.select_more(picked);
                } else {
                    self.uv.select_only(picked);
                }
                // The faces those UVs belong to are selected in the 3D view too.
                self.uv_push_selection_to_faces(id);
                self.status = format!("{} UV(s) in the band.", count);
            }
        } else if response.clicked() {
            if let Some(pos) = pointer {
                match self.uv_pick(id, pos, rect) {
                    Some(uv) => {
                        if shift {
                            self.uv.selected.insert(uv);
                        } else {
                            self.uv.select_only([uv]);
                        }
                    }
                    None => {
                        if !shift {
                            self.uv.deselect_all();
                        }
                    }
                }
                // The face that UV belongs to is selected in the 3D view too.
                self.uv_push_selection_to_faces(id);
            }
        }

        // Drawn after the update so the band tracks the pointer in-frame.
        if let Some((a, b)) = self.uv.band {
            let band = egui::Rect::from_two_pos(a, b);
            painter.rect_filled(
                band,
                0.0,
                egui::Color32::from_rgba_unmultiplied(90, 140, 220, 40),
            );
            painter.rect_stroke(
                band,
                0.0,
                egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(120, 170, 240)),
            );
        }
        if !self.uv_has_real_uvs(id) {
            painter.text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                "No UVs yet — pick a projection above",
                egui::FontId::proportional(13.0),
                egui::Color32::from_gray(170),
            );
        }
    }

    /// The active mesh's UVs, if it has a mesh.
    fn uv_mesh_uvs(&self, id: NodeId) -> Option<&Mesh> {
        self.scene.get(id).ok().and_then(|n| n.mesh())
    }

    /// Show the 3D view's face selection in the UV canvas: the entries those
    /// faces use are the ones the canvas highlights.
    ///
    /// Only at the face level — at any other level the canvas picks its own
    /// UVs, and a vertex selection has no faces to show.
    fn uv_sync_from_selection(&mut self, id: NodeId) {
        if self.selection.level != SelectLevel::Face {
            return;
        }
        let uvs = {
            let Some(faces) = self.selection.selected_faces(id) else {
                return;
            };
            let faces: Vec<u32> = faces.iter().copied().collect();
            let Some(mesh) = self.uv_mesh_uvs(id) else {
                return;
            };
            uv_editor::face_uv_indices(mesh, &faces)
        };
        self.uv.select_only(uvs);
    }

    /// The other way round: the faces the canvas's own selection points at
    /// become the selected faces, so a pick in the canvas is a pick in the 3D
    /// view too.
    ///
    /// Again only at the face level, where the two selections mean the same
    /// thing; below it the canvas keeps its own UV selection.
    fn uv_push_selection_to_faces(&mut self, id: NodeId) {
        if self.selection.level != SelectLevel::Face {
            return;
        }
        let faces = {
            let Some(mesh) = self.uv_mesh_uvs(id) else {
                return;
            };
            let uvs = self.uv.indices();
            uv_editor::uv_face_indices(mesh, &uvs)
        };
        self.selection.set_elements(id, faces);
    }

    /// The UV entry under `pos`, if any.
    fn uv_pick(&self, id: NodeId, pos: egui::Pos2, canvas: egui::Rect) -> Option<u32> {
        self.uv_mesh_uvs(id)
            .and_then(|m| uv_editor::pick_uv(m, pos, canvas))
    }

    /// The pivot for selection transforms: the selection's UV centre, or the
    /// middle of the tile when nothing is selected.
    fn uv_pivot(&self, id: NodeId) -> Vec2 {
        self.uv_mesh_uvs(id)
            .map(|m| self.uv.pivot(m))
            .unwrap_or_else(|| Vec2::splat(0.5))
    }

    /// Run a committed UV operation on the active mesh as one undo entry.
    fn uv_apply(&mut self, id: NodeId, label: &str, f: impl FnOnce(&mut Mesh)) {
        let mut ran = false;
        self.with_edit(label, |app| {
            if let Ok(node) = app.scene.get_mut(id) {
                if let Some(mesh) = node.mesh_mut() {
                    f(mesh);
                    ran = true;
                }
            }
        });
        self.status = if ran {
            format!("{}: {} UV(s).", label, self.uv_count(id))
        } else {
            "That node has no mesh.".to_string()
        };
    }

    /// Flatten the current material's shading into the mesh's UV layout and
    /// make the result the material's base-colour map.
    ///
    /// The bake reads the material as it is and writes a texture in the
    /// layout the UVs already use; the new texture is appended to the library
    /// and pointed at by the material's diffuse map, so the model shows what
    /// was baked. The library is part of the undo snapshot, so the texture and
    /// the map that points at it are one step.
    fn bake_material(&mut self, id: NodeId, size: u32) {
        let Some(mesh) = self.scene.get(id).ok().and_then(|n| n.mesh()).cloned() else {
            self.status = "That node has no mesh.".to_string();
            return;
        };
        if mesh.faces.is_empty() {
            self.status = "That mesh has no faces to bake.".to_string();
            return;
        }
        let index = self.current_material;
        let material = self.materials.resolve(index as u32).clone();
        let size = size.clamp(16, 4096);
        let mut texture_index = 0;
        self.with_edit("Bake Material", |app| {
            let opts = openforge_materials::BakeOptions {
                size,
                shading: app.settings.shading_mode,
                shade: app.settings.shade_options(),
                ..openforge_materials::BakeOptions::default()
            };
            let texture = openforge_materials::bake_mesh(
                &mesh,
                &material,
                &app.materials,
                format!("Baked {}", material.name),
                &opts,
            );
            let library = app.materials_mut();
            texture_index = library.add_texture(texture);
            if let Some(slot) = library.materials.get_mut(index) {
                slot.diffuse_map = Some(texture_index);
            }
            app.texture_epoch += 1;
        });
        self.status = format!(
            "Baked {} face(s) into texture {texture_index} ({size} px), now `{}`'s base colour.",
            mesh.face_count(),
            material.name
        );
    }

    /// Write one library texture to `path` as a PNG and say what happened.
    fn save_texture(&mut self, index: usize, path: &Path) {
        match self.materials.try_save_texture_to_file(index, path) {
            Ok(()) => self.status = format!("Saved texture {index} to {}.", path.display()),
            Err(err) => self.status = format!("Could not save the texture: {err}"),
        }
    }

    /// Scale then rotate the selected UVs about their centre, as one undo entry.
    fn uv_transform(&mut self, id: NodeId, scale: Vec2, rotate: f32) {
        let indices = self.uv.indices();
        if indices.is_empty() {
            self.status = "Select UVs first (click the canvas or use a band).".to_string();
            return;
        }
        let count = indices.len();
        let pivot = self.uv_pivot(id);
        self.with_edit("UV Transform", move |app| {
            if let Ok(node) = app.scene.get_mut(id) {
                if let Some(mesh) = node.mesh_mut() {
                    mesh.uv_transform_selected(&indices, Vec2::ZERO, scale, rotate, pivot);
                }
            }
        });
        self.status = format!(
            "Transformed {} UV(s): scale {:.2}, {:+.0} deg.",
            count,
            scale.x,
            rotate.to_degrees()
        );
    }

    /// Apply a live drag delta to the selected UVs.
    ///
    /// Deliberately bypasses `with_edit`: the drag pushes a single undo entry
    /// when the pointer is released, so the stack is not flooded per frame.
    fn uv_apply_delta(&mut self, id: NodeId, delta: Vec2) {
        let indices = self.uv.indices();
        if indices.is_empty() || delta == Vec2::ZERO {
            return;
        }
        if let Ok(node) = self.scene.get_mut(id) {
            if let Some(mesh) = node.mesh_mut() {
                mesh.uv_transform_selected(&indices, delta, Vec2::ONE, 0.0, Vec2::ZERO);
                self.dirty = true;
            }
        }
    }

    /// Weld the UV selection: entries closer than [`uv_editor::WELD_TOLERANCE`]
    /// take their cluster's average, as one undo entry.
    fn uv_weld_selected(&mut self, id: NodeId) {
        let indices = self.uv.indices();
        if indices.len() < 2 {
            self.status = "Select at least two UVs to weld.".to_string();
            return;
        }
        let mut welded = 0;
        self.with_edit("UV Weld", |app| {
            if let Ok(node) = app.scene.get_mut(id) {
                if let Some(mesh) = node.mesh_mut() {
                    welded = mesh.uv_weld(&indices, uv_editor::WELD_TOLERANCE);
                }
            }
        });
        self.status = if welded == 0 {
            format!(
                "Nothing to weld — the selection is further apart than {:.3}.",
                uv_editor::WELD_TOLERANCE
            )
        } else {
            format!("Welded {welded} cluster(s) of UVs.")
        };
    }

    /// Mark every selected edge as a UV seam, as one undo entry.
    fn mark_seam_selected(&mut self) {
        self.edit_seams("Mark Seam", true);
    }

    /// Drop every marked seam of the selected meshes, as one undo entry.
    fn clear_seams_selected(&mut self) {
        self.edit_seams("Clear Seams", false);
    }

    /// Mark (or clear) seams on the selected meshes.
    ///
    /// Seams are position-index pairs, so the edge *indices* the edge level
    /// selected are resolved through `Mesh::edges` first — the one edge list
    /// the whole app numbers edges by. Clearing needs no selection: every seam
    /// on the selected meshes goes.
    fn edit_seams(&mut self, label: &str, mark: bool) {
        if mark && self.selection.level != SelectLevel::Edge {
            self.status = "Mark Seam is an edge-level command — switch to the edge level first."
                .to_string();
            return;
        }
        let ids: Vec<NodeId> = self.selection.selected_nodes().collect();
        let mut affected = 0usize;
        self.with_edit(label, |app| {
            for id in ids {
                let selected: Vec<u32> = app
                    .selection
                    .selected_elements(id)
                    .map(|s| s.iter().copied().collect())
                    .unwrap_or_default();
                let Ok(node) = app.scene.get_mut(id) else { continue };
                let Some(mesh) = node.mesh_mut() else { continue };
                if mark {
                    let edges = mesh.edges();
                    for index in selected {
                        if let Some([a, b]) = edges.get(index as usize).copied() {
                            if mesh.mark_seam(a, b) {
                                affected += 1;
                            }
                        }
                    }
                } else {
                    affected += mesh.clear_seams();
                }
            }
        });
        self.status = if mark {
            if affected == 0 {
                "No new seams — select edges at the edge level first.".to_string()
            } else {
                format!("Marked {affected} seam edge(s).")
            }
        } else if affected == 0 {
            "No seams to clear.".to_string()
        } else {
            format!("Cleared {affected} seam(s).")
        };
    }

    /// Give the viewport-selected faces private copies of their shared UV
    /// corners, as one undo entry.
    fn uv_split_selected(&mut self) {
        self.with_mesh_faces("UV Split", true, |mesh, faces| {
            let faces: Vec<u32> = faces.iter().map(|&f| f as u32).collect();
            let split = mesh.uv_split_faces(&faces);
            if split == 0 {
                "Nothing to split — no selected corner is shared with another face.".to_string()
            } else {
                format!("Split {split} UV corner(s) to their own entries.")
            }
        });
    }

    /// Mirror the UV selection about its bounds centre, as one undo entry.
    fn uv_mirror_selected(&mut self, id: NodeId, horizontal: bool) {
        let indices = self.uv.indices();
        if indices.is_empty() {
            self.status = "Select UVs to mirror.".to_string();
            return;
        }
        let mut moved = 0;
        self.with_edit("UV Mirror", |app| {
            if let Ok(node) = app.scene.get_mut(id) {
                if let Some(mesh) = node.mesh_mut() {
                    moved = mesh.uv_mirror(&indices, horizontal);
                }
            }
        });
        self.status = format!(
            "Mirrored {moved} UV(s) in {}.",
            if horizontal { "u" } else { "v" }
        );
    }

    /// Select the UVs of the faces selected in the viewport.
    fn uv_select_from_faces(&mut self, id: NodeId) {
        let faces = self.selected_faces(id);
        let mut uvs: Vec<u32> = Vec::new();
        if let Ok(node) = self.scene.get(id) {
            if let Some(mesh) = node.mesh() {
                for f in &faces {
                    for (uv, _) in mesh.uv_face_uvs(*f) {
                        if !uvs.contains(&uv) {
                            uvs.push(uv);
                        }
                    }
                }
            }
        }
        if uvs.is_empty() {
            self.status = "The selected faces have no UVs.".to_string();
            return;
        }
        self.status = format!(
            "Selected {} UV(s) from {} face(s).",
            uvs.len(),
            faces.len()
        );
        self.uv.select_only(uvs);
    }

    /// Grow the UV selection to the whole islands the current entries sit in.
    ///
    /// Selection only: no undo entry, because nothing in the mesh changes.
    fn uv_select_island(&mut self, id: NodeId) {
        let indices = self.uv.indices();
        let Some(mesh) = self.uv_mesh_uvs(id) else { return };
        let island = uv_editor::island_selection(mesh, &indices, uv_editor::ISLAND_TOLERANCE);
        if island.is_empty() {
            self.status = "Select a UV to grow into its island.".into();
            return;
        }
        self.status = format!("{} UVs in the selected island(s).", island.len());
        self.uv.select_only(island);
    }

    fn frame_all(&mut self) {
        let ids = self.scene.all_ids();
        let b = self.scene.world_bounds(&ids);
        if !b.is_empty() {
            self.camera_mut().target = b.center();
            let radius = b.size().length() * 0.5;
            self.camera_mut().distance = (radius * 2.5).clamp(1.0, 500.0);
            self.dirty = true;
        }
    }
}

// --- Primitive builders ---------------------------------------------------------

fn primitive_box(size: f32) -> Mesh {
    let h = size * 0.5;
    let mut m = Mesh::new();
    // 8 corners.
    let v = [
        Vec3::new(-h, -h, -h),
        Vec3::new(h, -h, -h),
        Vec3::new(h, h, -h),
        Vec3::new(-h, h, -h),
        Vec3::new(-h, -h, h),
        Vec3::new(h, -h, h),
        Vec3::new(h, h, h),
        Vec3::new(-h, h, h),
    ];
    for p in v {
        m.add_vertex(p);
    }
    let quads = [
        [0, 1, 2, 3], // back
        [4, 7, 6, 5], // front
        [0, 4, 5, 1], // bottom
        [3, 2, 6, 7], // top
        [0, 3, 7, 4], // left
        [1, 5, 6, 2], // right
    ];
    for q in quads {
        m.add_face(&q);
    }
    m.compute_flat_normals();
    m
}

fn primitive_plane(w: f32, d: f32) -> Mesh {
    let mut m = Mesh::new();
    m.add_vertex(Vec3::new(-w * 0.5, 0.0, -d * 0.5));
    m.add_vertex(Vec3::new(w * 0.5, 0.0, -d * 0.5));
    m.add_vertex(Vec3::new(w * 0.5, 0.0, d * 0.5));
    m.add_vertex(Vec3::new(-w * 0.5, 0.0, d * 0.5));
    m.add_face(&[0, 1, 2, 3]);
    m.compute_flat_normals();
    m
}

fn primitive_cylinder(radius: f32, height: f32, segments: u32) -> Mesh {
    let mut m = Mesh::new();
    let segments = segments.max(3);
    let h = height * 0.5;
    // Side vertices (two rings).
    for ring_y in [-h, h] {
        for s in 0..segments {
            let a = (s as f32 / segments as f32) * std::f32::consts::TAU;
            m.add_vertex(Vec3::new(a.cos() * radius, ring_y, a.sin() * radius));
        }
    }
    // Side quads.
    for s in 0..segments {
        let s2 = (s + 1) % segments;
        let a = s;
        let b = s2;
        let c = segments + s2;
        let d = segments + s;
        m.add_face(&[a, b, c, d]);
    }
    // Caps as triangle fans.
    let top_center = m.add_vertex(Vec3::new(0.0, h, 0.0));
    let bot_center = m.add_vertex(Vec3::new(0.0, -h, 0.0));
    for s in 0..segments {
        let s2 = (s + 1) % segments;
        m.add_face(&[top_center, segments + s, segments + s2]);
        m.add_face(&[bot_center, s2, s]);
    }
    m.compute_flat_normals();
    m
}

fn primitive_cone(radius: f32, height: f32, segments: u32) -> Mesh {
    let mut m = Mesh::new();
    let segments = segments.max(3);
    let h = height * 0.5;
    let apex = m.add_vertex(Vec3::new(0.0, h, 0.0));
    let base_start = m.vertex_count() as u32;
    for s in 0..segments {
        let a = (s as f32 / segments as f32) * std::f32::consts::TAU;
        m.add_vertex(Vec3::new(a.cos() * radius, -h, a.sin() * radius));
    }
    let base_center = m.add_vertex(Vec3::new(0.0, -h, 0.0));
    for s in 0..segments {
        let s2 = (s + 1) % segments;
        m.add_face(&[apex, base_start + s, base_start + s2]);
        m.add_face(&[base_center, base_start + s2, base_start + s]);
    }
    m.compute_flat_normals();
    m
}

// --- File dialogs (rfd) ---------------------------------------------------------

/// The open dialog: one filter group per registered format.
fn rfd_pick_file(groups: Vec<(String, Vec<String>)>) -> Option<PathBuf> {
    let mut dialog = rfd::FileDialog::new();
    for (label, extensions) in groups {
        let exts: Vec<&str> = extensions.iter().map(|e| e.as_str()).collect();
        dialog = dialog.add_filter(label, &exts);
    }
    dialog.pick_file()
}

/// The save dialog for one format: its own filter and the default file name
/// the caller passes, so the file the user picks carries the format they
/// chose.
fn rfd_save_file(label: &str, extensions: &[String], file_name: &str) -> Option<PathBuf> {
    let exts: Vec<&str> = extensions.iter().map(|e| e.as_str()).collect();
    rfd::FileDialog::new()
        .add_filter(label, &exts)
        .set_file_name(file_name)
        .save_file()
}

fn rfd_pick_texture() -> Option<PathBuf> {
    rfd::FileDialog::new()
        .add_filter("Images", &["png", "jpg", "jpeg"])
        .pick_file()
}

#[cfg(test)]
mod tests {
    use super::*;
    use openforge_io::{IoResult, LoadedScene, MeshData};
    use openforge_plugin::{FormatFilter, Plugin, PluginError};
    use openforge_rig::Influence;

    const SCREEN: [f32; 2] = [1000.0, 700.0];

    /// One frame of raw input: where the pointer is, and whether the primary
    /// button went down or up on this frame.
    fn frame(time: f64, pointer: egui::Pos2, click: Option<bool>) -> egui::RawInput {
        let mut input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(SCREEN[0], SCREEN[1]),
            )),
            time: Some(time),
            ..Default::default()
        };
        input.events.push(egui::Event::PointerMoved(pointer));
        if let Some(pressed) = click {
            input.events.push(egui::Event::PointerButton {
                pos: pointer,
                button: egui::PointerButton::Primary,
                pressed,
                modifiers: egui::Modifiers::NONE,
            });
        }
        input
    }

    /// A frame carrying one key press.
    fn key_frame(time: f64, key: egui::Key) -> egui::RawInput {
        let mut input = frame(time, egui::pos2(500.0, 350.0), None);
        input.events.push(egui::Event::Key {
            key,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        });
        input
    }

    /// A frame carrying one key press with modifiers (egui's `consume_key`
    /// matches modifiers exactly, so Ctrl+A and Ctrl+Shift+A arrive apart).
    fn key_frame_mods(time: f64, key: egui::Key, modifiers: egui::Modifiers) -> egui::RawInput {
        let mut input = frame(time, egui::pos2(500.0, 350.0), None);
        input.modifiers = modifiers;
        input.events.push(egui::Event::Key {
            key,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers,
        });
        input
    }

    /// A frame with Ctrl held down, for the snapping tests.
    fn ctrl_frame(time: f64, pointer: egui::Pos2, click: Option<bool>) -> egui::RawInput {
        let mut input = frame(time, pointer, click);
        input.modifiers = egui::Modifiers::CTRL;
        input
    }

    /// Drive one frame including the global shortcuts, the way `update` does.
    fn step_with_keys(ctx: &egui::Context, app: &mut OpenForgeApp, input: egui::RawInput) {
        let _ = ctx.run(input, |ctx| {
            app.handle_shortcuts(ctx);
            app.handle_central_viewport(ctx, None);
        });
    }

    /// Drive one frame of the app's viewport path (input + paint), headlessly,
    /// returning the shapes the frame painted.
    fn paint_once(
        ctx: &egui::Context,
        app: &mut OpenForgeApp,
        input: egui::RawInput,
    ) -> Vec<egui::epaint::ClippedShape> {
        ctx.run(input, |ctx| app.handle_central_viewport(ctx, None))
            .shapes
    }

    /// Drive one frame and discard its output.
    fn step(ctx: &egui::Context, app: &mut OpenForgeApp, input: egui::RawInput) {
        let _ = paint_once(ctx, app, input);
    }

    /// How many stroked segments and filled paths a frame's shapes contain.
    ///
    /// The gizmo's axis arms are segments and its rotation rings are paths, so
    /// counting them is how the tests see what was actually drawn.
    fn stroked(shapes: &[egui::epaint::ClippedShape]) -> (usize, usize) {
        fn walk(shape: &egui::Shape, lines: &mut usize, paths: &mut usize) {
            match shape {
                egui::Shape::LineSegment { .. } => *lines += 1,
                egui::Shape::Path(_) => *paths += 1,
                egui::Shape::Vec(inner) => {
                    for s in inner {
                        walk(s, lines, paths);
                    }
                }
                _ => {}
            }
        }
        let (mut lines, mut paths) = (0, 0);
        for clipped in shapes {
            walk(&clipped.shape, &mut lines, &mut paths);
        }
        (lines, paths)
    }

    /// The app as it starts up, with the seed sphere selected and the Move tool
    /// active — the state a user lands in after clicking the sphere and
    /// pressing W.
    fn app_ready_to_move() -> (OpenForgeApp, NodeId) {
        let mut app = OpenForgeApp::with_gpu(None);
        let id = app
            .scene
            .iter()
            .find(|n| n.is_mesh())
            .map(|n| n.id)
            .expect("the seed sphere exists");
        app.selection.select_node(id);
        app.tool = ActiveTool::Move;
        (app, id)
    }

    /// Where an axis arm ends on screen, as the app laid it out this frame.
    fn arm_tip(app: &OpenForgeApp, axis: gizmo::Axis) -> egui::Pos2 {
        app.gizmo
            .layout
            .as_ref()
            .expect("a transform tool with a selection lays the handles out")
            .arms
            .iter()
            .find(|(a, _)| *a == axis)
            .map(|(_, p)| *p)
            .expect("the axis projects on screen")
    }

    /// A grab on one axis handle, the way the gizmo records it.
    fn on_axis(axis: gizmo::Axis) -> Option<gizmo::Handle> {
        Some(gizmo::Handle::Axis(axis))
    }

    /// The middle of a plane handle's square on screen, as laid out this frame.
    fn plane_centre(app: &OpenForgeApp, plane: gizmo::Plane) -> egui::Pos2 {
        let quad = app
            .gizmo
            .layout
            .as_ref()
            .expect("a transform tool with a selection lays the handles out")
            .planes
            .iter()
            .find(|(p, _)| *p == plane)
            .map(|(_, q)| *q)
            .expect("the plane square projects on screen");
        egui::pos2(
            (quad[0].x + quad[1].x + quad[2].x + quad[3].x) / 4.0,
            (quad[0].y + quad[1].y + quad[2].y + quad[3].y) / 4.0,
        )
    }

    /// The gizmo's own origin on screen this frame.
    fn laid_out_pivot(app: &OpenForgeApp) -> egui::Pos2 {
        app.gizmo
            .layout
            .as_ref()
            .expect("a transform tool with a selection lays the handles out")
            .origin
    }

    #[test]
    fn the_gizmo_appears_only_for_a_transform_tool_over_a_selection() {
        let ctx = egui::Context::default();
        let (mut app, _id) = app_ready_to_move();
        step(&ctx, &mut app, frame(0.0, egui::pos2(500.0, 350.0), None));
        assert!(app.gizmo.layout.is_some(), "Move tool + selection draws handles");

        app.tool = ActiveTool::Select;
        step(&ctx, &mut app, frame(1.0, egui::pos2(500.0, 350.0), None));
        assert!(app.gizmo.layout.is_none(), "the Select tool has no handles");

        app.tool = ActiveTool::Move;
        app.selection.clear();
        step(&ctx, &mut app, frame(2.0, egui::pos2(500.0, 350.0), None));
        assert!(app.gizmo.layout.is_none(), "nothing selected means nothing to move");
    }

    #[test]
    fn hovering_an_arm_highlights_it_and_only_it() {
        let ctx = egui::Context::default();
        let (mut app, _id) = app_ready_to_move();
        step(&ctx, &mut app, frame(0.0, egui::pos2(500.0, 350.0), None));

        let tip = arm_tip(&app, gizmo::Axis::X);
        step(&ctx, &mut app, frame(1.0, tip, None));
        assert_eq!(app.gizmo.hovered, on_axis(gizmo::Axis::X));

        // A corner of the viewport is nowhere near a handle.
        step(&ctx, &mut app, frame(2.0, egui::pos2(20.0, 660.0), None));
        assert_eq!(app.gizmo.hovered, None);
    }

    #[test]
    fn dragging_an_arm_moves_along_that_axis_and_undoes_in_one_step() {
        let ctx = egui::Context::default();
        let (mut app, id) = app_ready_to_move();
        step(&ctx, &mut app, frame(0.0, egui::pos2(500.0, 350.0), None));

        let tip = arm_tip(&app, gizmo::Axis::X);
        let before = app.scene.get(id).unwrap().transform;

        // Press on the handle: the grab has to be taken here, because by the
        // time the pointer has moved egui calls it a drag, not a hover.
        step(&ctx, &mut app, frame(1.0, tip, Some(true)));
        assert!(app.gizmo.is_dragging(), "pressing a handle starts a drag");
        assert_eq!(app.gizmo.active, on_axis(gizmo::Axis::X));

        // Drag clear of the handle and the selection follows the axis.
        let dragged = tip + egui::vec2(140.0, 0.0);
        step(&ctx, &mut app, frame(2.0, dragged, None));
        let mid = app.scene.get(id).unwrap().transform;
        assert!(app.gizmo.is_dragging());

        // Release.
        step(&ctx, &mut app, frame(3.0, dragged, Some(false)));
        assert!(!app.gizmo.is_dragging(), "releasing ends the gesture");
        assert_eq!(app.gizmo.active, None);

        let after = app.scene.get(id).unwrap().transform;
        assert!(
            after.translation.x > before.translation.x + 0.05,
            "moved along +X: {:?} -> {:?}",
            before.translation,
            after.translation
        );
        assert!((after.translation.y - before.translation.y).abs() < 1e-5, "Y is untouched");
        assert!((after.translation.z - before.translation.z).abs() < 1e-5, "Z is untouched");
        assert!(
            (after.translation.x - mid.translation.x).abs() < 1e-5,
            "the released position is the one that sticks"
        );

        // One undo step restores the whole gesture.
        assert!(app.undo.can_undo(), "the gesture left an undo entry");
        app.undo_edit();
        let restored = app.scene.get(id).unwrap().transform;
        assert!(
            (restored.translation - before.translation).length() < 1e-5,
            "undo restored the start: {:?}",
            restored.translation
        );
    }

    /// One frame of raw input with Shift held, for the additive-rectangle test.
    fn shift_frame(time: f64, pointer: egui::Pos2, click: Option<bool>) -> egui::RawInput {
        let mut input = frame(time, pointer, click);
        input.modifiers = egui::Modifiers::SHIFT;
        input
    }

    /// Drag a rectangle from `a` to `b` with the Select tool, then let go.
    ///
    /// A hover to settle, a press, a move past egui's click threshold, a move
    /// to the far corner, a release: the frames a user's drag is made of.
    /// `shift` holds the additive modifier for the whole gesture.
    fn drag_rectangle(
        ctx: &egui::Context,
        app: &mut OpenForgeApp,
        t: f64,
        a: egui::Pos2,
        b: egui::Pos2,
        shift: bool,
    ) {
        let at = |time: f64, pointer: egui::Pos2, click: Option<bool>| {
            if shift {
                shift_frame(time, pointer, click)
            } else {
                frame(time, pointer, click)
            }
        };
        step(ctx, app, at(t, a, None));
        step(ctx, app, at(t + 0.1, a, Some(true)));
        let mid = egui::pos2((a.x + b.x) / 2.0, (a.y + b.y) / 2.0);
        step(ctx, app, at(t + 0.2, mid, None));
        step(ctx, app, at(t + 0.3, b, None));
        step(ctx, app, at(t + 0.4, b, Some(false)));
    }

    /// Where the selection's gizmo sits on screen: the app's own projection of
    /// the mesh's centre, which is what a test needs to aim a rectangle at
    /// geometry it cannot see.
    fn gizmo_origin(ctx: &egui::Context, app: &mut OpenForgeApp, id: NodeId, t: f64) -> egui::Pos2 {
        let tool = app.tool;
        app.selection.select_node(id);
        app.tool = ActiveTool::Move;
        step(ctx, app, frame(t, egui::pos2(500.0, 350.0), None));
        let origin = app
            .gizmo
            .layout
            .as_ref()
            .expect("a selection lays the gizmo out")
            .origin;
        app.tool = tool;
        app.selection.clear();
        origin
    }

    /// How many elements of `id` the selection holds.
    fn selected_elements(app: &OpenForgeApp, id: NodeId) -> usize {
        app.selection.selected_elements(id).map(|s| s.len()).unwrap_or(0)
    }

    /// The selected element indices of `id`, ascending.
    fn selected_indices(app: &OpenForgeApp, id: NodeId) -> Vec<u32> {
        app.selection
            .selected_elements(id)
            .map(|s| s.iter().copied().collect())
            .unwrap_or_default()
    }

    /// A 2×2 quad flat on the XY plane, centred on the origin and facing +Z.
    ///
    /// With the camera turned to look straight down -Z it projects as an
    /// axis-aligned square around the gizmo origin: its bottom edge runs
    /// below the centre, its top edge above it, its left and right edges to
    /// the sides, which makes every edge's screen position predictable. Its
    /// four edges walk the corners in order, so the bottom edge is edge 0,
    /// the right 1, the top 2 and the left 3.
    fn centred_quad() -> Mesh {
        let mut m = Mesh::new();
        m.add_vertex(Vec3::new(-1.0, -1.0, 0.0));
        m.add_vertex(Vec3::new(1.0, -1.0, 0.0));
        m.add_vertex(Vec3::new(1.0, 1.0, 0.0));
        m.add_vertex(Vec3::new(-1.0, 1.0, 0.0));
        m.add_face(&[0, 1, 2, 3]);
        m
    }

    /// A 2×2 grid of quads on the XY plane: 9 vertices and four faces — 0
    /// lower left, 1 lower right, 2 upper left, 3 upper right — so face 0's
    /// edge neighbours are 1 and 2 while 3 touches it only at a corner.
    fn face_grid() -> Mesh {
        let mut m = Mesh::new();
        for y in 0..3 {
            for x in 0..3 {
                m.add_vertex(Vec3::new(x as f32, y as f32, 0.0));
            }
        }
        m.add_face(&[0, 1, 4, 3]);
        m.add_face(&[1, 2, 5, 4]);
        m.add_face(&[3, 4, 7, 6]);
        m.add_face(&[4, 5, 8, 7]);
        m
    }

    /// Point the camera straight down -Z at the origin and return where the
    /// quad's centre lands on screen.
    fn face_quad(ctx: &egui::Context, app: &mut OpenForgeApp, id: NodeId) -> egui::Pos2 {
        app.camera_mut().yaw = std::f32::consts::FRAC_PI_2;
        app.camera_mut().pitch = 0.0;
        gizmo_origin(ctx, app, id, 0.0)
    }

    /// Whether a frame painted a rectangle with exactly this rect.
    fn paints_rect(shapes: &[egui::epaint::ClippedShape], rect: egui::Rect) -> bool {
        fn walk(shape: &egui::Shape, rect: egui::Rect) -> bool {
            match shape {
                egui::Shape::Rect(r) => r.rect == rect,
                egui::Shape::Vec(inner) => inner.iter().any(|s| walk(s, rect)),
                _ => false,
            }
        }
        shapes.iter().any(|clipped| walk(&clipped.shape, rect))
    }

    #[test]
    fn a_dragged_rectangle_selects_the_faces_inside_it() {
        let ctx = egui::Context::default();
        let mut app = OpenForgeApp::with_gpu(None);
        let id = app
            .scene
            .iter()
            .find(|n| n.is_mesh())
            .map(|n| n.id)
            .expect("the seed sphere exists");
        let faces = app.scene.get(id).unwrap().mesh().unwrap().faces.len();
        let centre = gizmo_origin(&ctx, &mut app, id, 0.0);
        app.tool = ActiveTool::Select;
        app.selection.level = SelectLevel::Face;

        // A rectangle over the middle of the sphere: what the frame shows
        // there is what a drag there selects.
        let a = centre + egui::vec2(-70.0, -50.0);
        let b = centre + egui::vec2(70.0, 50.0);
        step(&ctx, &mut app, frame(1.0, a, None));
        step(&ctx, &mut app, frame(1.1, a, Some(true)));
        let shapes = paint_once(&ctx, &mut app, frame(1.2, b, None));

        let live = app.marquee.expect("a drag draws a rectangle");
        assert_eq!(live.0, a, "the rectangle starts where the button went down");
        assert_eq!(live.1, b, "and follows the pointer while it drags");
        let box_ = egui::Rect::from_two_pos(a, b);
        assert!(paints_rect(&shapes, box_), "the live rectangle is painted");

        step(&ctx, &mut app, frame(1.3, b, Some(false)));
        assert!(app.marquee.is_none(), "letting go takes the rectangle down");
        let selected = selected_elements(&app, id);
        assert!(selected > 0, "the rectangle selected faces");
        assert!(
            selected < faces,
            "and left the faces outside it alone: {selected} of {faces}"
        );
        assert!(app.selection.is_node_selected(id), "the node comes with its faces");
    }

    #[test]
    fn shift_extends_the_selection_a_rectangle_found_and_a_plain_one_replaces_it() {
        let ctx = egui::Context::default();
        let mut app = OpenForgeApp::with_gpu(None);
        let id = app
            .scene
            .iter()
            .find(|n| n.is_mesh())
            .map(|n| n.id)
            .expect("the seed sphere exists");
        let centre = gizmo_origin(&ctx, &mut app, id, 0.0);
        app.tool = ActiveTool::Select;
        app.selection.level = SelectLevel::Face;

        let near = (
            centre + egui::vec2(-70.0, -50.0),
            centre + egui::vec2(70.0, 50.0),
        );
        let wide = (
            centre + egui::vec2(-130.0, -130.0),
            centre + egui::vec2(130.0, 130.0),
        );

        drag_rectangle(&ctx, &mut app, 1.0, near.0, near.1, false);
        let first = selected_elements(&app, id);
        assert!(first > 0, "the first rectangle found faces");

        // Shift keeps what was there and adds what the wider rectangle found.
        drag_rectangle(&ctx, &mut app, 2.0, wide.0, wide.1, true);
        let extended = selected_elements(&app, id);
        assert!(
            extended > first,
            "shift extended the selection: {first} -> {extended}"
        );

        // Without Shift the same rectangle replaces it instead.
        drag_rectangle(&ctx, &mut app, 3.0, near.0, near.1, false);
        assert_eq!(
            selected_elements(&app, id),
            first,
            "a plain rectangle replaces the selection with its own faces"
        );
    }

    #[test]
    fn an_object_rectangle_selects_the_nodes_it_holds_and_nothing_else() {
        let ctx = egui::Context::default();
        let mut app = OpenForgeApp::with_gpu(None);
        // A second node off to the side, so a rectangle can tell the two apart.
        let far = app.scene.create_mesh("Far", mesh::uv_sphere(0.2, 8, 6));
        app.scene.get_mut(far).unwrap().transform.translation = Vec3::new(6.0, 0.0, 0.0);
        let near = app
            .scene
            .iter()
            .find(|n| n.is_mesh() && n.id != far)
            .map(|n| n.id)
            .expect("the seed sphere exists");
        let centre = gizmo_origin(&ctx, &mut app, near, 0.0);
        app.tool = ActiveTool::Select;
        app.selection.level = SelectLevel::Object;

        // A rectangle over the seed sphere takes its node.
        drag_rectangle(
            &ctx,
            &mut app,
            1.0,
            centre + egui::vec2(-20.0, -20.0),
            centre + egui::vec2(20.0, 20.0),
            false,
        );
        let selected: Vec<NodeId> = app.selection.selected_nodes().collect();
        assert_eq!(selected, vec![near], "only the node under the rectangle");

        // A rectangle over empty space takes nothing, and lets go of what was
        // selected before.
        drag_rectangle(
            &ctx,
            &mut app,
            2.0,
            egui::pos2(20.0, 640.0),
            egui::pos2(60.0, 672.0),
            false,
        );
        assert_eq!(app.selection.node_count(), 0, "empty space selects nothing");
    }

    #[test]
    fn an_edge_click_selects_the_edge_under_the_pointer() {
        let ctx = egui::Context::default();
        let mut app = OpenForgeApp::with_gpu(None);
        app.scene = Scene::new();
        let id = app.scene.create_mesh("Quad", centred_quad());
        let centre = face_quad(&ctx, &mut app, id);
        app.tool = ActiveTool::Select;
        app.selection.level = SelectLevel::Edge;

        // The screen position of the quad's bottom edge, from the same
        // projection the app picks with — confirmed, like the snapping tests
        // do, against the gizmo the frame drew.
        let size = [SCREEN[0], SCREEN[1]];
        let vp = app.camera().view_proj(size[0] / size[1]);
        let (ex, ey, _) = viewport::project(vp, Vec3::new(0.0, -1.0, 0.0), size)
            .expect("the edge midpoint is in front");
        let (cx, cy, _) = viewport::project(vp, Vec3::ZERO, size).expect("the centre is in front");
        assert!(
            (egui::pos2(cx, cy) - centre).length() < 1.0,
            "the projection and the gizmo agree: ({cx}, {cy}) vs {centre:?}"
        );

        let on_edge = egui::pos2(ex, ey);
        step(&ctx, &mut app, frame(1.0, on_edge, None));
        step(&ctx, &mut app, frame(1.1, on_edge, Some(true)));
        step(&ctx, &mut app, frame(1.2, on_edge, Some(false)));
        assert_eq!(
            selected_indices(&app, id),
            vec![0],
            "the click must take the edge under it"
        );
        assert!(app.selection.is_node_selected(id), "the node comes with its edge");

        // The middle of the face is most of a world unit clear of every edge:
        // a click there takes no edge, and an edge level has nothing else.
        app.selection.clear();
        let inside = egui::pos2(cx, cy);
        step(&ctx, &mut app, frame(2.0, inside, None));
        step(&ctx, &mut app, frame(2.1, inside, Some(true)));
        step(&ctx, &mut app, frame(2.2, inside, Some(false)));
        assert_eq!(
            app.selection.total_element_count(),
            0,
            "no edge runs under the middle of the face"
        );
    }

    #[test]
    fn an_edge_rectangle_selects_the_edges_it_covers() {
        let ctx = egui::Context::default();
        let mut app = OpenForgeApp::with_gpu(None);
        app.scene = Scene::new();
        let id = app.scene.create_mesh("Quad", centred_quad());
        let centre = face_quad(&ctx, &mut app, id);
        app.tool = ActiveTool::Select;
        app.selection.level = SelectLevel::Edge;

        // The quad's sides sit about 84 px from its centre at the default
        // distance, so a rectangle over the upper-left corner covers the top
        // edge (2 → 3) and the left edge (0 → 3) and neither of the other two.
        drag_rectangle(
            &ctx,
            &mut app,
            1.0,
            centre + egui::vec2(-110.0, -110.0),
            centre + egui::vec2(-10.0, -10.0),
            false,
        );
        assert_eq!(
            selected_indices(&app, id),
            vec![2, 3],
            "only the edges the rectangle covers"
        );
        assert!(app.selection.is_node_selected(id), "the node comes with its edges");

        // A rectangle over the whole quad takes all four edges.
        drag_rectangle(
            &ctx,
            &mut app,
            2.0,
            centre + egui::vec2(-110.0, -110.0),
            centre + egui::vec2(110.0, 110.0),
            false,
        );
        assert_eq!(
            selected_indices(&app, id),
            vec![0, 1, 2, 3],
            "the whole quad is all four edges"
        );
        assert_eq!(app.status, "Select — 4 edge(s) selected.", "the status counts them");
    }

    #[test]
    fn the_overlay_falls_back_to_the_outline_only_at_the_edge_level() {
        use viewport::Wireframe;
        assert_eq!(
            overlay_mode(SelectLevel::Edge, Wireframe::Off),
            Wireframe::Selection,
            "an off overlay still shows what an edge pick aims at"
        );
        assert_eq!(overlay_mode(SelectLevel::Face, Wireframe::Off), Wireframe::Off);
        assert_eq!(overlay_mode(SelectLevel::Vertex, Wireframe::Off), Wireframe::Off);
        assert_eq!(
            overlay_mode(SelectLevel::Edge, Wireframe::All),
            Wireframe::All,
            "a chosen mode is drawn as chosen"
        );
        assert_eq!(
            overlay_mode(SelectLevel::Edge, Wireframe::Selection),
            Wireframe::Selection
        );
    }

    #[test]
    fn edge_level_draws_the_outline_and_marks_the_picked_edges() {
        let ctx = egui::Context::default();
        let mut app = OpenForgeApp::with_gpu(None);
        app.scene = Scene::new();
        let id = app.scene.create_mesh("Quad", centred_quad());
        let centre = face_quad(&ctx, &mut app, id);
        app.tool = ActiveTool::Select;
        app.selection.level = SelectLevel::Edge;
        let highlight = egui::Color32::from_rgb(
            viewport::ELEMENT_SELECTED_SRGB[0],
            viewport::ELEMENT_SELECTED_SRGB[1],
            viewport::ELEMENT_SELECTED_SRGB[2],
        );
        let outline = egui::Color32::from_rgb(
            viewport::EDGE_NODE_SELECTED_SRGB[0],
            viewport::EDGE_NODE_SELECTED_SRGB[1],
            viewport::EDGE_NODE_SELECTED_SRGB[2],
        );

        // Nothing picked yet: no node is being edited, so the fallback
        // outline has nothing to outline and nothing is highlighted.
        let shapes = paint_once(&ctx, &mut app, frame(0.0, egui::pos2(60.0, 60.0), None));
        assert!(painted_strokes(&shapes, highlight).is_empty());
        assert!(painted_strokes(&shapes, outline).is_empty());

        // A rectangle over the upper-left corner takes the top and left edges.
        drag_rectangle(
            &ctx,
            &mut app,
            1.0,
            centre + egui::vec2(-110.0, -110.0),
            centre + egui::vec2(-10.0, -10.0),
            false,
        );
        assert_eq!(selected_indices(&app, id), vec![2, 3]);
        assert_eq!(
            app.wireframe,
            viewport::Wireframe::Off,
            "the fallback is the frame's, not the setting's"
        );

        let shapes = paint_once(&ctx, &mut app, frame(2.0, egui::pos2(60.0, 60.0), None));
        assert_eq!(
            painted_strokes(&shapes, outline).len(),
            4,
            "the quad's edges, outlined through the off overlay"
        );
        let picked = painted_strokes(&shapes, highlight);
        assert_eq!(picked.len(), 2, "the two picked edges are marked");
        assert!(picked.iter().all(|(_, width)| *width == 3.0), "boldly: {picked:?}");

        // And the marks land on the edges themselves: the top edge joins the
        // corners (1,1,0) and (-1,1,0), the left edge (-1,-1,0) and (-1,1,0).
        let size = [SCREEN[0], SCREEN[1]];
        let vp = app.camera().view_proj(size[0] / size[1]);
        let at = |p: Vec3| {
            let (x, y, _) = viewport::project(vp, p, size).expect("the quad faces the camera");
            egui::pos2(x, y)
        };
        let fits = |seg: &[egui::Pos2; 2], want: [egui::Pos2; 2]| {
            (seg[0].distance(want[0]) < 1.5 && seg[1].distance(want[1]) < 1.5)
                || (seg[0].distance(want[1]) < 1.5 && seg[1].distance(want[0]) < 1.5)
        };
        let top = [at(Vec3::new(1.0, 1.0, 0.0)), at(Vec3::new(-1.0, 1.0, 0.0))];
        let left = [at(Vec3::new(-1.0, -1.0, 0.0)), at(Vec3::new(-1.0, 1.0, 0.0))];
        assert!(
            picked.iter().any(|(seg, _)| fits(seg, top)),
            "the top edge is marked: {picked:?}"
        );
        assert!(
            picked.iter().any(|(seg, _)| fits(seg, left)),
            "the left edge is marked: {picked:?}"
        );

        // Face level has no edge highlight to draw: the aid belongs to the
        // level that picked the edges.
        app.selection.level = SelectLevel::Face;
        let shapes = paint_once(&ctx, &mut app, frame(3.0, egui::pos2(60.0, 60.0), None));
        assert!(
            painted_strokes(&shapes, highlight).is_empty(),
            "no edge highlight away from the edge level"
        );
    }

    #[test]
    fn grid_snapping_lands_a_move_on_a_grid_value() {
        let ctx = egui::Context::default();

        // The same drag twice: once free, to learn where it would have landed,
        // and once snapped, to see it land on the grid instead.
        let drag = egui::vec2(163.0, 0.0);
        let free = {
            let (mut app, id) = app_ready_to_move();
            step(&ctx, &mut app, frame(0.0, egui::pos2(500.0, 350.0), None));
            let tip = arm_tip(&app, gizmo::Axis::X);
            step(&ctx, &mut app, frame(1.0, tip, Some(true)));
            step(&ctx, &mut app, frame(2.0, tip + drag, None));
            step(&ctx, &mut app, frame(3.0, tip + drag, Some(false)));
            app.scene.get(id).unwrap().transform.translation.x
        };
        assert!(free > 0.05, "the free drag moved ({free})");
        assert!(
            (free / 0.25 - (free / 0.25).round()).abs() > 1e-3,
            "and did not land on a grid value by luck ({free})"
        );

        let (mut app, id) = app_ready_to_move();
        app.snap = snap::Snap { mode: SnapMode::Grid, grid: 0.25, ..app.snap };
        step(&ctx, &mut app, frame(4.0, egui::pos2(500.0, 350.0), None));
        let tip = arm_tip(&app, gizmo::Axis::X);
        step(&ctx, &mut app, frame(5.0, tip, Some(true)));
        step(&ctx, &mut app, frame(6.0, tip + drag, None));
        assert!(
            app.status.contains("snap grid 0.25") && app.status.contains("Move"),
            "the readout says what it snapped to: {}",
            app.status
        );
        step(&ctx, &mut app, frame(7.0, tip + drag, Some(false)));

        let x = app.scene.get(id).unwrap().transform.translation.x;
        assert!(
            (x - snap::snap_to_step(free, 0.25)).abs() < 1e-3,
            "the same drag came to rest on the nearest grid value: {free} -> {x}"
        );
        assert!((x / 0.25 - (x / 0.25).round()).abs() < 1e-4, "x = {x} sits exactly on the grid");

        // One undo entry covers the whole snapped gesture.
        assert!(app.undo.can_undo());
        app.undo_edit();
        assert_eq!(app.scene.get(id).unwrap().transform.translation.x, 0.0);
    }

    #[test]
    fn a_free_drag_reports_its_own_measure() {
        let ctx = egui::Context::default();
        let (mut app, _id) = app_ready_to_move();
        step(&ctx, &mut app, frame(0.0, egui::pos2(500.0, 350.0), None));
        let tip = arm_tip(&app, gizmo::Axis::X);
        step(&ctx, &mut app, frame(1.0, tip, Some(true)));
        let at = tip + egui::vec2(120.0, 0.0);
        step(&ctx, &mut app, frame(2.0, at, None));
        assert!(
            app.status.contains("Move X")
                && app.status.contains("Δ X")
                && !app.status.contains("snap"),
            "an unsnapped drag still reports its measure: {}",
            app.status
        );
        step(&ctx, &mut app, frame(3.0, at, Some(false)));
    }

    #[test]
    fn holding_ctrl_inverts_snapping() {
        let ctx = egui::Context::default();
        let drag = egui::vec2(150.0, 0.0);

        // Snapping off + Ctrl: the drag snaps to the grid.
        let (mut app, id) = app_ready_to_move();
        assert_eq!(app.snap.mode, SnapMode::Off);
        step(&ctx, &mut app, frame(0.0, egui::pos2(500.0, 350.0), None));
        let tip = arm_tip(&app, gizmo::Axis::X);
        step(&ctx, &mut app, ctrl_frame(1.0, tip, Some(true)));
        step(&ctx, &mut app, ctrl_frame(2.0, tip + drag, None));
        assert!(app.status.contains("snap grid"), "{}", app.status);
        step(&ctx, &mut app, ctrl_frame(3.0, tip + drag, Some(false)));
        let x = app.scene.get(id).unwrap().transform.translation.x;
        let steps = x / app.snap.grid;
        assert!((steps - steps.round()).abs() < 1e-4, "x = {x} landed on the grid");

        // Snapping on + Ctrl: the drag is free again.
        let (mut app, id) = app_ready_to_move();
        app.snap = snap::Snap { mode: SnapMode::Grid, grid: 0.5, ..app.snap };
        step(&ctx, &mut app, frame(4.0, egui::pos2(500.0, 350.0), None));
        let tip = arm_tip(&app, gizmo::Axis::X);
        step(&ctx, &mut app, ctrl_frame(5.0, tip, Some(true)));
        step(&ctx, &mut app, ctrl_frame(6.0, tip + drag, None));
        assert!(!app.status.contains("snap"), "no readout while inverted: {}", app.status);
        step(&ctx, &mut app, ctrl_frame(7.0, tip + drag, Some(false)));
        let x = app.scene.get(id).unwrap().transform.translation.x;
        assert!(x > 0.05, "it still moved ({x})");
        let steps = x / 0.5;
        assert!((steps - steps.round()).abs() > 1e-3, "x = {x} is off the grid when inverted");
    }

    #[test]
    fn vertex_snapping_lands_the_grab_point_on_the_vertex_under_the_cursor() {
        let ctx = egui::Context::default();
        let (mut app, id) = app_ready_to_move();

        // A marker mesh with a lone vertex out at +X, and nothing else near it.
        let mut marker = Mesh::new();
        marker.add_vertex(Vec3::new(3.0, 0.0, 0.0));
        marker.add_vertex(Vec3::new(3.0, 1.0, 0.0));
        marker.add_vertex(Vec3::new(3.0, 0.0, 1.0));
        marker.add_face(&[0, 1, 2]);
        app.scene.create_mesh("Marker", marker);
        app.snap.mode = SnapMode::Vertex;

        step(&ctx, &mut app, frame(0.0, egui::pos2(500.0, 350.0), None));

        // The world -> screen mapping, confirmed against the gizmo itself: the
        // handles sit on the projected bounds centre.
        let size = [SCREEN[0], SCREEN[1]];
        let vp = app.camera().view_proj(size[0] / size[1]);
        let ids: Vec<NodeId> = app.selection.selected_nodes().collect();
        let centre = app.scene.world_bounds(&ids).center();
        let layout_origin = app.gizmo.layout.as_ref().expect("handles are laid out").origin;
        let (cx, cy, _) = viewport::project(vp, centre, size).expect("the centre is in front");
        assert!(
            (layout_origin - egui::pos2(cx, cy)).length() < 1.0,
            "the gizmo sits on the projected centre: {layout_origin:?} vs ({cx}, {cy})"
        );

        let target = Vec3::new(3.0, 0.0, 0.0);
        let (vx, vy, _) = viewport::project(vp, target, size).expect("the marker is in front");
        let tip = arm_tip(&app, gizmo::Axis::X);
        step(&ctx, &mut app, frame(1.0, tip, Some(true)));
        assert_eq!(app.gizmo.active, on_axis(gizmo::Axis::X));

        // Drag with the cursor over the marker's vertex.
        let over = egui::pos2(vx, vy);
        step(&ctx, &mut app, frame(2.0, over, None));
        assert!(app.snap_marker.is_some(), "the target is marked while the drag runs");
        assert!(app.status.contains("snap vertex"), "{}", app.status);
        step(&ctx, &mut app, frame(3.0, over, Some(false)));
        assert!(app.snap_marker.is_none(), "the marker goes when the drag does");

        // The grabbed point — the selection's centre — landed on the vertex.
        let moved = app.scene.world_bounds(&ids).center();
        assert!(
            (moved.x - target.x).abs() < 1e-3,
            "the grab point landed on the vertex: {} vs {}",
            moved.x,
            target.x
        );
        assert!((moved.y - centre.y).abs() < 1e-4, "nothing moved off the dragged axis");
        assert!(
            app.scene.get(id).unwrap().transform.translation.x > 1.5,
            "and the node went with the grab point"
        );
    }

    #[test]
    fn the_g_key_cycles_the_snap_mode() {
        let ctx = egui::Context::default();
        let (mut app, _id) = app_ready_to_move();
        assert_eq!(app.snap.mode, SnapMode::Off);

        step_with_keys(&ctx, &mut app, key_frame(0.0, egui::Key::G));
        assert_eq!(app.snap.mode, SnapMode::Grid);
        step_with_keys(&ctx, &mut app, key_frame(1.0, egui::Key::G));
        assert_eq!(app.snap.mode, SnapMode::Vertex);
        step_with_keys(&ctx, &mut app, key_frame(2.0, egui::Key::G));
        assert_eq!(app.snap.mode, SnapMode::Edge);
        step_with_keys(&ctx, &mut app, key_frame(3.0, egui::Key::G));
        assert_eq!(app.snap.mode, SnapMode::Midpoint);
        step_with_keys(&ctx, &mut app, key_frame(4.0, egui::Key::G));
        assert_eq!(app.snap.mode, SnapMode::Face);
        step_with_keys(&ctx, &mut app, key_frame(5.0, egui::Key::G));
        assert_eq!(app.snap.mode, SnapMode::Off, "the cycle comes round again");
    }

    #[test]
    fn a_vertex_level_drag_moves_only_the_selected_vertex() {
        let ctx = egui::Context::default();
        let (mut app, id) = app_ready_to_move();

        // Pick a vertex that faces the camera, so its axis arm is grabbable.
        let eye = app.camera().eye();
        let mesh = app.scene.get(id).unwrap().mesh().unwrap().clone();
        let front = (0..mesh.positions.len())
            .max_by(|a, b| {
                mesh.positions[*a].dot(eye).partial_cmp(&mesh.positions[*b].dot(eye)).unwrap()
            })
            .unwrap();
        app.selection.level = SelectLevel::Vertex;
        app.selection.select_node(id);
        app.selection.select_elements(id, [front as u32]);

        let before: Vec<Vec3> = mesh.positions.clone();
        let start = app.scene.get(id).unwrap().transform;
        step(&ctx, &mut app, frame(0.0, egui::pos2(500.0, 350.0), None));

        // The gizmo sits on the vertex itself, not on the whole node.
        let pivot = app.gizmo.layout.as_ref().expect("handles are laid out").origin;
        let tip = arm_tip(&app, gizmo::Axis::X);
        assert!(
            (tip - pivot).length() > 20.0,
            "the X arm runs away from the pivot"
        );

        step(&ctx, &mut app, frame(1.0, tip, Some(true)));
        assert_eq!(app.gizmo.active, on_axis(gizmo::Axis::X), "the arm was grabbed");
        step(&ctx, &mut app, frame(2.0, tip + egui::vec2(120.0, 0.0), None));
        step(&ctx, &mut app, frame(3.0, tip + egui::vec2(120.0, 0.0), Some(false)));
        assert!(!app.gizmo.is_dragging());

        let after: Vec<Vec3> = app.scene.get(id).unwrap().mesh().unwrap().positions.clone();
        assert_eq!(after.len(), before.len());
        let moved = after[front] - before[front];
        assert!(moved.length() > 0.05, "the picked vertex moved: {moved:?}");
        for (i, (a, b)) in after.iter().zip(&before).enumerate() {
            if i == front {
                continue;
            }
            assert!(
                (*a - *b).length() < 1e-5,
                "vertex {i} should not have moved: {:?} -> {:?}",
                b,
                a
            );
        }
        // Sub-object editing never touches the node's own transform.
        assert_eq!(app.scene.get(id).unwrap().transform, start);
        assert!(app.undo.can_undo(), "the vertex drag is undoable");
    }

    #[test]
    fn a_press_that_misses_the_handles_falls_through_to_the_free_drag() {
        let ctx = egui::Context::default();
        let (mut app, id) = app_ready_to_move();
        step(&ctx, &mut app, frame(0.0, egui::pos2(500.0, 350.0), None));
        let before = app.scene.get(id).unwrap().transform;

        // Press in an empty corner, well away from the gizmo, and drag away.
        let empty = egui::pos2(940.0, 40.0);
        let moved = empty + egui::vec2(-120.0, 90.0);
        step(&ctx, &mut app, frame(1.0, empty, Some(true)));
        assert!(!app.gizmo.is_dragging(), "the handles were not grabbed");
        step(&ctx, &mut app, frame(2.0, moved, None));
        step(&ctx, &mut app, frame(3.0, moved + egui::vec2(-20.0, 20.0), None));
        step(&ctx, &mut app, frame(4.0, moved + egui::vec2(-20.0, 20.0), Some(false)));

        // The gizmo never claimed the gesture, so no axis state is left behind.
        assert_eq!(app.gizmo.active, None);
        assert!(!app.gizmo.is_dragging());

        // The gesture went to the free-form tool instead, which slides the
        // selection through the view plane: moved, but not off the ground.
        let delta = app.scene.get(id).unwrap().transform.translation - before.translation;
        assert!(delta.length() > 0.05, "the free drag moved the node: {delta:?}");
        assert!(delta.y.abs() < 1e-4, "view-plane motion keeps the height: {delta:?}");
        assert!(app.undo.can_undo(), "the free drag is undoable too");
    }

    #[test]
    fn the_rotate_tool_uses_rings_instead_of_arms() {
        let ctx = egui::Context::default();
        let (mut app, _id) = app_ready_to_move();
        app.tool = ActiveTool::Rotate;
        step(&ctx, &mut app, frame(0.0, egui::pos2(500.0, 350.0), None));

        // A point on the Z ring is grabbed as the Z axis, not as an arm tip.
        let ring: Vec<egui::Pos2> = app
            .gizmo
            .layout
            .as_ref()
            .expect("rings are laid out")
            .rings
            .iter()
            .find(|(a, pts)| *a == gizmo::Axis::Z && pts.len() > 4)
            .map(|(_, pts)| pts.clone())
            .expect("the Z ring projects");
        let on_ring = ring[2];
        step(&ctx, &mut app, frame(1.0, on_ring, None));
        assert_eq!(app.gizmo.hovered, on_axis(gizmo::Axis::Z));

        let before = app.scene.get(_id).unwrap().transform;
        step(&ctx, &mut app, frame(2.0, on_ring, Some(true)));
        assert_eq!(app.gizmo.active, on_axis(gizmo::Axis::Z));
        // Sweep a quarter of the way round the ring and release.
        let quarter = ring[ring.len() / 4];
        step(&ctx, &mut app, frame(3.0, quarter, None));
        step(&ctx, &mut app, frame(4.0, quarter, Some(false)));

        let after = app.scene.get(_id).unwrap().transform;
        assert!(
            before.rotation.angle_between(after.rotation) > 0.05,
            "the node spun: {:?} -> {:?}",
            before.rotation,
            after.rotation
        );
        assert!(
            (after.translation - before.translation).length() < 1e-5,
            "rotating does not move the node"
        );
    }

    #[test]
    fn scaling_an_arm_scales_the_selection() {
        let ctx = egui::Context::default();
        let (mut app, id) = app_ready_to_move();
        app.tool = ActiveTool::Scale;
        step(&ctx, &mut app, frame(0.0, egui::pos2(500.0, 350.0), None));

        let tip = arm_tip(&app, gizmo::Axis::Y);
        let before = app.scene.get(id).unwrap().transform;
        step(&ctx, &mut app, frame(1.0, tip, Some(true)));
        assert_eq!(app.gizmo.active, on_axis(gizmo::Axis::Y));
        // Push the handle further from the gizmo origin.
        let out = tip + (tip - app.gizmo.layout.as_ref().unwrap().origin) * 0.5;
        step(&ctx, &mut app, frame(2.0, out, None));
        step(&ctx, &mut app, frame(3.0, out, Some(false)));

        let after = app.scene.get(id).unwrap().transform;
        assert!(
            after.scale.y > before.scale.y * 1.05,
            "scaled up: {:?} -> {:?}",
            before.scale,
            after.scale
        );
        assert!(
            (after.translation - before.translation).length() < 1e-5,
            "scaling does not move the node"
        );
    }

    #[test]
    fn a_plane_handle_moves_the_selection_inside_its_own_plane() {
        let ctx = egui::Context::default();
        let (mut app, id) = app_ready_to_move();
        step(&ctx, &mut app, frame(0.0, egui::pos2(500.0, 350.0), None));

        let grab = plane_centre(&app, gizmo::Plane::XY);
        let origin = laid_out_pivot(&app);
        let tip_x = arm_tip(&app, gizmo::Axis::X);
        let tip_y = arm_tip(&app, gizmo::Axis::Y);

        // The square, not the arms threading through it, is what the cursor is
        // over — and the press grabs it for the whole gesture.
        step(&ctx, &mut app, frame(1.0, grab, None));
        assert_eq!(
            app.gizmo.hovered,
            Some(gizmo::Handle::Plane(gizmo::Plane::XY)),
            "the square wins over the arms"
        );
        let before = app.scene.get(id).unwrap().transform;
        step(&ctx, &mut app, frame(2.0, grab, Some(true)));
        assert_eq!(app.gizmo.active, Some(gizmo::Handle::Plane(gizmo::Plane::XY)));

        // Drag out along both of the plane's arms at once.
        let out = grab + (tip_x - origin) + (tip_y - origin);
        step(&ctx, &mut app, frame(3.0, out, None));
        step(&ctx, &mut app, frame(4.0, out, Some(false)));
        assert!(!app.gizmo.is_dragging());

        let d = app.scene.get(id).unwrap().transform.translation - before.translation;
        assert!(d.length() > 0.05, "the square moved the node: {d:?}");
        assert!(d.z.abs() < 1e-3, "an XY drag leaves Z alone: {d:?}");
        assert!(
            d.x > 0.02 && d.y > 0.02,
            "and travels along both of the plane's axes: {d:?}"
        );

        // The whole gesture is one undo entry, and it puts the node back.
        app.undo_edit();
        assert!(
            (app.scene.get(id).unwrap().transform.translation - before.translation).length()
                < 1e-6
        );
    }

    #[test]
    fn the_centre_handle_moves_the_selection_across_the_screen() {
        let ctx = egui::Context::default();
        let (mut app, id) = app_ready_to_move();
        step(&ctx, &mut app, frame(0.0, egui::pos2(500.0, 350.0), None));

        let origin = laid_out_pivot(&app);
        let before = app.scene.get(id).unwrap().transform;
        step(&ctx, &mut app, frame(1.0, origin, None));
        assert_eq!(app.gizmo.hovered, Some(gizmo::Handle::Centre));
        step(&ctx, &mut app, frame(2.0, origin, Some(true)));
        assert_eq!(app.gizmo.active, Some(gizmo::Handle::Centre));

        let out = origin + egui::vec2(90.0, -50.0);
        step(&ctx, &mut app, frame(3.0, out, None));
        step(&ctx, &mut app, frame(4.0, out, Some(false)));

        let d = app.scene.get(id).unwrap().transform.translation - before.translation;
        assert!(d.length() > 0.05, "the centre handle moved the node: {d:?}");
        // It works in the plane facing the camera: nothing goes towards or
        // away from the eye, however the view is orbited.
        let forward = app.camera().forward();
        assert!(d.dot(forward).abs() < 0.02, "stays in the view plane: {d:?}");
        // A view plane is not a world plane, so the motion has a share of at
        // least two world axes.
        let busy = [d.x, d.y, d.z].iter().filter(|v| v.abs() > 1e-3).count();
        assert!(busy >= 2, "the drag is not along one world axis: {d:?}");
        // And it follows the screen: right and down does not undo itself.
        assert!(d.length() > 0.2, "the drag went a distance: {d:?}");
    }

    #[test]
    fn the_scale_gizmo_scales_in_a_plane_and_uniformly_from_its_centre() {
        let ctx = egui::Context::default();

        // A plane square scales its own two axes and leaves the third at 1.
        let (mut app, id) = app_ready_to_move();
        app.tool = ActiveTool::Scale;
        step(&ctx, &mut app, frame(0.0, egui::pos2(500.0, 350.0), None));
        let grab = plane_centre(&app, gizmo::Plane::XY);
        step(&ctx, &mut app, frame(1.0, grab, Some(true)));
        assert_eq!(app.gizmo.active, Some(gizmo::Handle::Plane(gizmo::Plane::XY)));
        // Push the square away from the gizmo origin, so the ratio grows.
        let origin = laid_out_pivot(&app);
        let out = grab + (grab - origin) * 0.6;
        step(&ctx, &mut app, frame(2.0, out, None));
        step(&ctx, &mut app, frame(3.0, out, Some(false)));

        let scaled = app.scene.get(id).unwrap().transform.scale;
        let before = app.scene.get(id).unwrap().transform.translation;
        assert!(scaled.x > 1.05 && scaled.y > 1.05, "both of its axes grew: {scaled:?}");
        assert!((scaled.x - scaled.y).abs() < 1e-3, "by the same factor: {scaled:?}");
        assert!((scaled.z - 1.0).abs() < 1e-4, "the third axis is untouched: {scaled:?}");
        assert!(
            (app.scene.get(id).unwrap().transform.translation - before).length() < 1e-5,
            "scaling does not move the node"
        );

        // The centre handle scales all three at once.
        let (mut app, id) = app_ready_to_move();
        app.tool = ActiveTool::Scale;
        step(&ctx, &mut app, frame(4.0, egui::pos2(500.0, 350.0), None));
        let origin = laid_out_pivot(&app);
        // Grab just off the middle — right on it there is no ratio to measure.
        let grab = origin + egui::vec2(7.0, 7.0);
        step(&ctx, &mut app, frame(5.0, grab, Some(true)));
        assert_eq!(app.gizmo.active, Some(gizmo::Handle::Centre), "the centre wins");
        let out = origin + egui::vec2(70.0, 70.0);
        step(&ctx, &mut app, frame(6.0, out, None));
        step(&ctx, &mut app, frame(7.0, out, Some(false)));

        let scaled = app.scene.get(id).unwrap().transform.scale;
        assert!(scaled.x > 1.2, "the centre scaled the node up: {scaled:?}");
        assert!(
            (scaled.x - scaled.y).abs() < 1e-3 && (scaled.y - scaled.z).abs() < 1e-3,
            "uniformly, in all three axes: {scaled:?}"
        );
    }


    #[test]
    fn a_digit_key_switches_the_viewport_projection() {
        let ctx = egui::Context::default();
        let (mut app, _id) = app_ready_to_move();
        step(&ctx, &mut app, frame(0.0, egui::pos2(500.0, 350.0), None));
        assert_eq!(app.camera().view, ViewKind::Perspective, "and it starts free");

        step_with_keys(&ctx, &mut app, key_frame(1.0, ViewKind::Front.hotkey()));
        assert_eq!(app.camera().view, ViewKind::Front);

        // The corner label says which projection is showing, and the frame is
        // laid out along the view: the X arm is level with the middle and the
        // Z arm — which points at the camera — collapses to a point.
        let shapes = paint_once(&ctx, &mut app, frame(2.0, egui::pos2(500.0, 350.0), None));
        let labels = painted_labels(&shapes);
        assert!(
            labels.iter().any(|label| label.starts_with("Front  |")),
            "the viewport names its projection: {labels:?}"
        );
        let origin = laid_out_pivot(&app);
        let x = arm_tip(&app, gizmo::Axis::X);
        let z = arm_tip(&app, gizmo::Axis::Z);
        assert!((x.y - origin.y).abs() < 1.0, "the X arm runs level: {x:?} vs {origin:?}");
        assert!(x.x > origin.x + 20.0, "and to the right");
        assert!(
            (z - origin).length() < 1.0,
            "the Z arm points at the camera, so it projects to a point: {z:?}"
        );

        // Back to the free camera with 0, and the orbit resumes from there.
        step_with_keys(&ctx, &mut app, key_frame(3.0, ViewKind::Perspective.hotkey()));
        assert_eq!(app.camera().view, ViewKind::Perspective);
        app.drag_camera(egui::vec2(15.0, 0.0), false);
        assert_eq!(app.camera().view, ViewKind::Perspective, "still free after an orbit");

        // Orbiting out of a fixed view does the same thing.
        app.set_view(ViewKind::Top);
        app.drag_camera(egui::vec2(0.0, 15.0), false);
        assert_eq!(app.camera().view, ViewKind::Perspective, "orbiting leaves the fixed view");
    }

    #[test]
    fn an_orthographic_view_picks_and_zooms_without_perspective() {
        let ctx = egui::Context::default();
        let (mut app, id) = app_ready_to_move();
        app.set_view(ViewKind::Front);
        step(&ctx, &mut app, frame(0.0, egui::pos2(500.0, 350.0), None));

        // The click answers with the sphere it is drawn over: the picking ray
        // is parallel to the view, so what is drawn is what is picked, exactly
        // as in perspective.
        let centre = laid_out_pivot(&app);
        let ray = app.camera().ray_from_ndc(0.0, 0.0, 1.6);
        assert!(
            (ray.direction - app.camera().forward()).length() < 1e-3,
            "the ray runs along the view: {:?}",
            ray.direction
        );

        app.selection.clear();
        app.tool = ActiveTool::Select;
        // Press and release inside egui's click window, or the gesture reads as
        // a long press.
        step(&ctx, &mut app, frame(1.0, centre, Some(true)));
        step(&ctx, &mut app, frame(1.05, centre, Some(false)));
        assert!(
            app.selection.is_node_selected(id),
            "the sphere under the cursor is selected"
        );

        // Zooming moves the eye nowhere; it narrows what the eye can see.
        let before = app.camera().eye();
        app.scroll_camera(30.0);
        assert!((app.camera().eye() - before).length() < 1e-3, "the eye stays put in an axis view");
        assert!(app.camera().distance < 8.0, "zooming in got closer: {}", app.camera().distance);
    }

    #[test]
    fn the_move_gizmo_paints_one_stroke_per_axis() {
        let ctx = egui::Context::default();
        let (mut app, _id) = app_ready_to_move();

        // With no gizmo drawn, the frame is just the grid and the mesh.
        app.tool = ActiveTool::Select;
        let (plain, plain_paths) =
            stroked(&paint_once(&ctx, &mut app, frame(0.0, egui::pos2(500.0, 350.0), None)));

        app.tool = ActiveTool::Move;
        let (armed, armed_paths) =
            stroked(&paint_once(&ctx, &mut app, frame(1.0, egui::pos2(500.0, 350.0), None)));
        assert_eq!(
            armed,
            plain + 3,
            "the Move gizmo adds exactly three axis arms"
        );
        assert_eq!(
            armed_paths,
            plain_paths + 3,
            "and exactly the three plane squares the cursor can grab"
        );

        // Every plane square the layout hit-tests is also one that gets painted,
        // so a square can never be grabbed where it is not drawn.
        let layout = app.gizmo.layout.as_ref().expect("handles are laid out");
        assert_eq!(layout.planes.len(), 3, "one square per coordinate plane");
        for plane in gizmo::Plane::ALL {
            assert!(layout.planes.iter().any(|(p, _)| *p == plane), "{plane:?} is drawn");
        }
    }

    #[test]
    fn the_rotate_gizmo_paints_rings_instead_of_arms() {
        let ctx = egui::Context::default();
        let (mut app, _id) = app_ready_to_move();

        app.tool = ActiveTool::Move;
        let (move_lines, _) = stroked(&paint_once(&ctx, &mut app, frame(0.0, egui::pos2(500.0, 350.0), None)));

        app.tool = ActiveTool::Rotate;
        let (rotate_lines, rotate_paths) =
            stroked(&paint_once(&ctx, &mut app, frame(1.0, egui::pos2(500.0, 350.0), None)));

        assert!(
            rotate_paths >= 3,
            "one closed ring per axis, got {rotate_paths}"
        );
        assert_eq!(
            rotate_lines + 3,
            move_lines,
            "the arms are replaced by rings, not drawn as well"
        );
    }

    #[test]
    fn the_wireframe_cycles_from_the_keyboard() {
        let ctx = egui::Context::default();
        let (mut app, _id) = app_ready_to_move();
        assert_eq!(app.wireframe, viewport::Wireframe::Off, "shaded only by default");

        step_with_keys(&ctx, &mut app, key_frame(0.0, egui::Key::Z));
        assert_eq!(app.wireframe, viewport::Wireframe::Selection);
        step_with_keys(&ctx, &mut app, key_frame(1.0, egui::Key::Z));
        assert_eq!(app.wireframe, viewport::Wireframe::All);
        step_with_keys(&ctx, &mut app, key_frame(2.0, egui::Key::Z));
        assert_eq!(app.wireframe, viewport::Wireframe::Off, "the cycle closes");
    }

    #[test]
    fn the_wireframe_overlay_adds_edges_for_the_selection_and_then_the_rest() {
        let ctx = egui::Context::default();
        let (mut app, _id) = app_ready_to_move();
        // A second, *unselected* mesh, so Selection and All have to differ.
        app.scene.create_mesh("Box", primitive_box(1.0));

        let stroke_count = |app: &mut OpenForgeApp, ctx: &egui::Context, mode: viewport::Wireframe| {
            app.wireframe = mode;
            let shapes = paint_once(ctx, app, frame(0.0, egui::pos2(500.0, 350.0), None));
            stroked(&shapes).0
        };

        let off = stroke_count(&mut app, &ctx, viewport::Wireframe::Off);
        let selection = stroke_count(&mut app, &ctx, viewport::Wireframe::Selection);
        let all = stroke_count(&mut app, &ctx, viewport::Wireframe::All);

        assert!(selection > off, "the outline strokes the sphere's edges: {off} -> {selection}");
        // From this camera three of the box's six faces look at it, so nine of
        // its twelve edges survive the facing test — and only All reaches them.
        assert_eq!(
            all - selection,
            9,
            "All adds the unselected box's visible edges: {selection} -> {all}"
        );
    }

    #[test]
    fn select_all_fills_every_level_and_none_empties_it() {
        let (mut app, id) = app_ready_to_move();
        let mesh = app.scene.get(id).unwrap().mesh().unwrap().clone();
        for (level, count) in [
            (SelectLevel::Vertex, mesh.positions.len() as u32),
            (SelectLevel::Edge, mesh.edges().len() as u32),
            (SelectLevel::Face, mesh.faces.len() as u32),
        ] {
            app.selection.level = level;
            app.selection.clear_elements();
            app.select_all_elements();
            assert_eq!(
                app.selection.total_element_count(),
                count as usize,
                "{level:?} level takes every one of its own elements"
            );
            assert_eq!(
                app.status,
                format!(
                    "Select All — {count} {}(s) selected.",
                    OpenForgeApp::element_word(level)
                )
            );
            assert!(app.selection.is_node_selected(id), "the node stays the one edited");

            app.clear_element_selection();
            assert_eq!(app.selection.total_element_count(), 0, "{level:?} cleared");
            assert!(app.selection.is_node_selected(id), "clearing elements keeps the node");
        }

        // The object level selects every visible node, and clears them too.
        app.selection.level = SelectLevel::Object;
        app.selection.clear();
        app.scene.create_mesh("Box", primitive_box(1.0));
        app.select_all_elements();
        assert_eq!(app.selection.node_count(), 2, "both meshes");
        app.clear_element_selection();
        assert_eq!(app.selection.node_count(), 0, "and none clears the nodes");
        assert_eq!(app.status, "Select None — nothing selected.");
    }

    #[test]
    fn the_select_tools_ask_for_a_mesh_and_the_level() {
        let mut app = OpenForgeApp::with_gpu(None);
        app.selection.level = SelectLevel::Face;
        app.selection.clear();
        app.select_all_elements();
        assert_eq!(app.status, "Select a mesh first.");
        assert_eq!(app.selection.total_element_count(), 0);
        app.invert_element_selection();
        assert_eq!(app.status, "Select a mesh first.");
        app.grow_element_selection();
        assert_eq!(app.status, "Select a mesh first.");
        app.hide_selected_nodes();
        assert_eq!(app.status, "Select a node to hide.");
        app.isolate_selected_nodes();
        assert_eq!(app.status, "Select a node to isolate.");
        app.unhide_all_nodes();
        assert_eq!(app.status, "Every node is already visible.");

        // Growing works at the sub-object levels only: there is no topology
        // between nodes.
        let (mut app, _id) = app_ready_to_move();
        app.selection.level = SelectLevel::Object;
        app.grow_element_selection();
        assert!(
            app.status.contains("vertex, edge and face"),
            "the object level is told where growing works: {}",
            app.status
        );
    }

    #[test]
    fn invert_flips_the_element_selection() {
        let mut app = OpenForgeApp::with_gpu(None);
        app.scene = Scene::new();
        let id = app.scene.create_mesh("Grid", face_grid());
        app.selection.level = SelectLevel::Face;
        app.selection.select_node(id);
        app.selection.set_elements(id, [0u32]);

        app.invert_element_selection();
        assert_eq!(selected_indices(&app, id), vec![1, 2, 3]);
        assert_eq!(app.status, "Invert — 3 face(s) selected.");
        app.invert_element_selection();
        assert_eq!(selected_indices(&app, id), vec![0], "inverting twice is where it began");
    }

    #[test]
    fn grow_and_shrink_step_the_face_selection_on_the_edited_mesh() {
        let mut app = OpenForgeApp::with_gpu(None);
        app.scene = Scene::new();
        let id = app.scene.create_mesh("Grid", face_grid());
        app.selection.level = SelectLevel::Face;
        app.selection.select_node(id);
        app.selection.set_elements(id, [0u32]);

        app.grow_element_selection();
        assert_eq!(
            selected_indices(&app, id),
            vec![0, 1, 2],
            "the edge neighbours join; the corner one does not"
        );
        assert_eq!(app.status, "Grow — 3 face(s) selected.");

        app.shrink_element_selection();
        assert_eq!(selected_indices(&app, id), vec![0], "shrink gives the seed back");
        assert_eq!(app.status, "Shrink — 1 face(s) selected.");

        // Two neighbours of each other still touch unselected faces, so one
        // step cuts both away.
        app.selection.set_elements(id, [0u32, 1]);
        app.shrink_element_selection();
        assert_eq!(app.selection.total_element_count(), 0);
    }

    #[test]
    fn the_edge_walks_extend_the_selection_to_the_loop_and_the_ring() {
        let ctx = egui::Context::default();
        let mut app = OpenForgeApp::with_gpu(None);
        app.scene = Scene::new();
        let id = app.scene.create_mesh("Grid", face_grid());
        app.selection.level = SelectLevel::Edge;
        app.selection.select_node(id);
        app.selection.set_elements(id, [1u32]);

        // The loop carries on straight through four-edge vertices, so from the
        // middle vertical it is the middle column.
        app.select_edge_loops();
        assert_eq!(selected_indices(&app, id), vec![1, 7]);
        assert_eq!(app.status, "Loop — 2 edge(s) selected.");
        app.select_edge_loops();
        assert_eq!(selected_indices(&app, id), vec![1, 7], "a second press changes nothing");

        // The ring is the parallel band the walk crosses quads into.
        app.selection.set_elements(id, [1u32]);
        app.select_edge_rings();
        assert_eq!(selected_indices(&app, id), vec![1, 3, 5]);
        assert_eq!(app.status, "Ring — 3 edge(s) selected.");

        // Two edges contribute both bands.
        app.selection.set_elements(id, [1u32, 7]);
        app.select_edge_rings();
        assert_eq!(selected_indices(&app, id), vec![1, 3, 5, 7, 9, 10]);

        // The hotkeys drive the same walks.
        app.selection.set_elements(id, [1u32]);
        step_with_keys(&ctx, &mut app, key_frame_mods(0.0, egui::Key::L, egui::Modifiers::NONE));
        assert_eq!(selected_indices(&app, id), vec![1, 7], "L takes the loop");
        step_with_keys(&ctx, &mut app, key_frame_mods(1.0, egui::Key::L, egui::Modifiers::SHIFT));
        assert_eq!(
            selected_indices(&app, id),
            vec![1, 3, 5, 7, 9, 10],
            "Shift+L adds the rings of everything picked"
        );

        // It is an edge-level walk, and it needs an edge to walk from.
        app.selection.level = SelectLevel::Face;
        app.select_edge_loops();
        assert!(app.status.contains("edge-level"), "{}", app.status);
        app.selection.level = SelectLevel::Edge;
        app.selection.clear_elements();
        app.select_edge_rings();
        assert_eq!(app.status, "Select an edge to walk from.");
    }

    #[test]
    fn marking_selected_edges_records_seams_and_clearing_drops_them() {
        let mut app = OpenForgeApp::with_gpu(None);
        app.scene = Scene::new();
        let id = app.scene.create_mesh("Grid", face_grid());
        app.selection.level = SelectLevel::Edge;
        app.selection.select_node(id);
        app.selection.set_elements(id, [0u32, 1]);

        app.mark_seam_selected();
        let (edges, seams) = {
            let mesh = app.scene.get(id).unwrap().mesh().unwrap();
            (mesh.edges(), mesh.seams.clone())
        };
        assert_eq!(seams, vec![edges[0], edges[1]], "the picked edges became seams");
        assert_eq!(app.status, "Marked 2 seam edge(s).");

        // The same edges again change nothing and say so.
        app.mark_seam_selected();
        assert_eq!(app.scene.get(id).unwrap().mesh().unwrap().seams, seams);
        assert_eq!(app.status, "No new seams — select edges at the edge level first.");

        // Clearing takes every seam on the selected mesh, at any level.
        app.selection.level = SelectLevel::Face;
        app.clear_seams_selected();
        assert!(app.scene.get(id).unwrap().mesh().unwrap().seams.is_empty());
        assert_eq!(app.status, "Cleared 2 seam(s).");
        app.clear_seams_selected();
        assert_eq!(app.status, "No seams to clear.");

        // Marking itself is an edge-level command.
        app.mark_seam_selected();
        assert!(app.status.contains("edge level"), "{}", app.status);
        assert!(app.scene.get(id).unwrap().mesh().unwrap().seams.is_empty());
    }

    #[test]
    fn soft_selection_carries_nearby_vertices_with_a_falloff() {
        let mut app = OpenForgeApp::with_gpu(None);
        app.scene = Scene::new();
        let id = app.scene.create_mesh("Grid", face_grid());
        app.selection.level = SelectLevel::Vertex;
        app.selection.select_node(id);
        app.selection.select_elements(id, [0u32]);

        let targets = |app: &mut OpenForgeApp| match app.gizmo_targets(&[id]) {
            gizmo::Targets::Vertices(targets) => targets,
            other => panic!("a vertex selection drags vertices: {other:?}"),
        };
        assert!(targets(&mut app)[0].soft.is_empty(), "soft selection is off by default");

        app.soft_selection = true;
        app.soft_radius = 2.0;
        let targets = targets(&mut app);
        let target = &targets[0];
        assert_eq!(target.positions, vec![(0, Vec3::ZERO)]);
        let weight = |vi: u32| target.soft.iter().find(|(i, _, _)| *i == vi).map(|(_, _, w)| *w);
        assert!((weight(1).unwrap() - 0.5).abs() < 1e-5, "one unit out at r 2");
        assert!((weight(3).unwrap() - 0.5).abs() < 1e-5);
        let diagonal = weight(4).unwrap();
        assert!(diagonal > 0.1 && diagonal < 0.3, "the diagonal fades further: {diagonal}");
        assert_eq!(weight(2), None, "two units out, on the radius");
    }

    #[test]
    fn select_through_makes_the_picks_ignore_occlusion() {
        // The gate first: the occluding pass serves only when there is a
        // backend that has one, and only while Select Through is off.
        assert!(OpenForgeApp::occluding_picks(false, true));
        assert!(!OpenForgeApp::occluding_picks(true, true));
        assert!(!OpenForgeApp::occluding_picks(false, false));
        assert!(!OpenForgeApp::occluding_picks(true, false));

        let ctx = egui::Context::default();
        let mut app = OpenForgeApp::with_gpu(None);
        assert!(!app.select_through, "off by default");
        step_with_keys(&ctx, &mut app, key_frame(0.0, egui::Key::P));
        assert!(app.select_through, "P turns Select Through on");
        step_with_keys(&ctx, &mut app, key_frame(1.0, egui::Key::P));
        assert!(!app.select_through, "and P turns it off again");
        // The viewport rewrites the status line every frame, so the messages
        // are pinned on the action itself, like the Select menu's.
        app.toggle_select_through();
        assert_eq!(app.status, "Select Through on — picks ignore occlusion (P).");
        app.toggle_select_through();
        assert_eq!(app.status, "Select Through off — picks follow the drawn frame (P).");

        // This machine has no ID pass, so the picks answer from the projection
        // either way — the fallback the mode asks for on machines that have
        // one. A vertex behind a surface takes the click that lands on it.
        app.scene = Scene::new();
        let mut m = Mesh::new();
        for (x, y) in [(-1.0f32, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            m.add_vertex(Vec3::new(x, y, 0.0));
        }
        let hidden = m.add_vertex(Vec3::new(0.0, 0.0, -1.0));
        m.add_face(&[0, 1, 2, 3]);
        let id = app.scene.create_mesh("Quad", m);
        app.selection.level = SelectLevel::Vertex;
        app.select_through = true;

        let size = [SCREEN[0], SCREEN[1]];
        let vp = app.camera().view_proj(size[0] / size[1]);
        let (x, y, _) = viewport::project(vp, Vec3::new(0.0, 0.0, -1.0), size)
            .expect("behind the quad, still in front of the camera");
        let pos = egui::pos2(x, y);
        step(&ctx, &mut app, frame(2.0, pos, None));
        step(&ctx, &mut app, frame(2.1, pos, Some(true)));
        step(&ctx, &mut app, frame(2.2, pos, Some(false)));
        assert_eq!(
            selected_indices(&app, id),
            vec![hidden],
            "the occluded vertex takes the click"
        );
        assert!(app.selection.is_node_selected(id), "and the node comes with it");
    }

    #[test]
    fn the_outliner_visibility_toggle_is_an_undoable_edit() {
        let mut app = OpenForgeApp::with_gpu(None);
        app.scene = Scene::new();
        let id = app.scene.create_mesh("Grid", face_grid());
        app.selection.select_node(id);

        app.set_node_visible(id, false);
        assert!(!app.scene.get(id).unwrap().visible, "the box hid the node");
        assert_eq!(app.status, "Hidden Grid.");
        assert!(!app.selection.is_node_selected(id), "hiding drops the selection");
        app.undo_edit();
        assert!(app.scene.get(id).unwrap().visible, "and it is one undo step");

        app.set_node_visible(id, false);
        app.set_node_visible(id, true);
        assert!(app.scene.get(id).unwrap().visible, "the box shows it again");
        assert_eq!(app.status, "Shown Grid.");
    }

    #[test]
    fn the_selection_hotkeys_drive_the_same_actions() {
        let ctx = egui::Context::default();
        let (mut app, id) = app_ready_to_move();
        let faces = app.scene.get(id).unwrap().mesh().unwrap().faces.len() as u32;
        app.selection.level = SelectLevel::Face;
        app.selection.clear_elements();

        step_with_keys(&ctx, &mut app, key_frame_mods(0.0, egui::Key::A, egui::Modifiers::COMMAND));
        assert_eq!(app.selection.total_element_count(), faces as usize, "Ctrl+A selects all");

        step_with_keys(
            &ctx,
            &mut app,
            key_frame_mods(1.0, egui::Key::A, egui::Modifiers::COMMAND | egui::Modifiers::SHIFT),
        );
        assert_eq!(app.selection.total_element_count(), 0, "Ctrl+Shift+A clears");

        step_with_keys(&ctx, &mut app, key_frame_mods(2.0, egui::Key::I, egui::Modifiers::COMMAND));
        assert_eq!(
            app.selection.total_element_count(),
            faces as usize,
            "Ctrl+I flips the empty set into the whole mesh"
        );

        // One face, grown and shrunk by key.
        app.selection.set_elements(id, [0u32]);
        step_with_keys(&ctx, &mut app, key_frame_mods(3.0, egui::Key::Plus, egui::Modifiers::COMMAND));
        let grown = app.selection.total_element_count();
        assert!(grown > 1, "Ctrl+Plus adds the neighbours ({grown})");
        step_with_keys(&ctx, &mut app, key_frame_mods(4.0, egui::Key::Minus, egui::Modifiers::COMMAND));
        assert_eq!(selected_indices(&app, id), vec![0], "Ctrl+Minus gives the seed back");
    }

    #[test]
    fn hiding_drops_the_node_from_the_selection_and_undo_brings_it_back() {
        let ctx = egui::Context::default();
        let (mut app, _id) = app_ready_to_move();
        let box_id = app
            .scene
            .create_mesh("Box", primitive_box(1.0));
        app.selection.clear();
        app.selection.select_node(box_id);
        app.wireframe = viewport::Wireframe::All;
        let before = stroked(&paint_once(&ctx, &mut app, frame(0.0, egui::pos2(60.0, 60.0), None))).0;

        app.hide_selected_nodes();
        assert!(!app.scene.get(box_id).unwrap().visible, "the box is hidden");
        assert!(!app.selection.is_node_selected(box_id), "and out of the selection");
        assert_eq!(app.status, "Hidden 1 node(s).");
        let after = stroked(&paint_once(&ctx, &mut app, frame(1.0, egui::pos2(60.0, 60.0), None))).0;
        assert!(
            after < before,
            "the frame stops drawing its edges: {before} -> {after}"
        );

        app.undo_edit();
        assert!(app.scene.get(box_id).unwrap().visible, "undo shows it again");
        // Hiding took the node out of the selection (and with it the gizmo);
        // select it again so the two frames differ in nothing else.
        app.selection.select_node(box_id);
        let restored = stroked(&paint_once(&ctx, &mut app, frame(2.0, egui::pos2(60.0, 60.0), None))).0;
        assert_eq!(restored, before, "and draws it exactly as before");
    }

    #[test]
    fn isolate_shows_only_the_selection_and_unhide_restores_everything() {
        let (mut app, id) = app_ready_to_move();
        let box_id = app.scene.create_mesh("Box", primitive_box(1.0));
        app.selection.clear();
        app.selection.select_node(id);

        app.isolate_selected_nodes();
        assert!(app.scene.get(id).unwrap().visible, "the selection stays shown");
        assert!(!app.scene.get(box_id).unwrap().visible, "everything else hides");
        assert_eq!(app.status, "Isolate — 1 node(s) visible, 1 hidden.");

        app.unhide_all_nodes();
        assert!(app.scene.get(box_id).unwrap().visible);
        assert_eq!(app.status, "Unhidden 1 node(s).");

        // Both steps are undoable scene edits.
        app.undo_edit();
        assert!(
            !app.scene.get(box_id).unwrap().visible,
            "undo puts the isolation back"
        );
        app.undo_edit();
        assert!(app.scene.get(box_id).unwrap().visible, "and undo shows it again");
    }

    #[test]
    fn the_face_selection_colours_the_edges_around_the_selected_face() {
        let ctx = egui::Context::default();
        let (mut app, id) = app_ready_to_move();
        app.selection.level = SelectLevel::Face;
        app.wireframe = viewport::Wireframe::Selection;

        // Rank the sphere's faces by how squarely they look at the camera: the
        // facing one's edges all survive, the one turned furthest away keeps
        // none of them.
        let eye = app.camera().eye();
        let mesh = app.scene.get(id).unwrap().mesh().unwrap().clone();
        let facing = |i: usize| {
            let face = &mesh.faces[i];
            let n = mesh.normals[face.corners[0].normal as usize];
            let mut centre = Vec3::ZERO;
            for c in &face.corners {
                centre += mesh.positions[c.position as usize];
            }
            n.dot(eye - centre / face.corners.len() as f32)
        };
        let toward = (0..mesh.faces.len()).max_by(|a, b| facing(*a).partial_cmp(&facing(*b)).unwrap()).unwrap();
        let away = (0..mesh.faces.len()).min_by(|a, b| facing(*a).partial_cmp(&facing(*b)).unwrap()).unwrap();
        let corners = mesh.faces[toward].corners.len();
        assert!(facing(away) < 0.0, "the sphere has faces turned away");

        let select_only = |app: &mut OpenForgeApp, face: usize| {
            app.selection.clear();
            app.selection.select_node(id);
            app.selection.select_elements(id, [face as u32]);
        };

        select_only(&mut app, toward);
        assert_eq!(
            painted_face_edge_count(&ctx, &mut app),
            corners,
            "every edge of the facing face is stroked in the highlight colour"
        );

        select_only(&mut app, away);
        assert_eq!(
            painted_face_edge_count(&ctx, &mut app),
            0,
            "a face turned away keeps its edges hidden"
        );
    }

    /// Drive one frame of the *whole* UI the way `update` does (minus the eframe
    /// frame): menu bar, shortcuts, toolbars, side panels, status bar, viewport.
    fn step_full(ctx: &egui::Context, app: &mut OpenForgeApp, input: egui::RawInput) {
        let _ = ctx.run(input, |ctx| {
            app.handle_menu(ctx);
            app.handle_shortcuts(ctx);
            app.handle_top_toolbar(ctx);
            app.handle_status_bar(ctx);
            app.handle_uv_editor(ctx);
            app.handle_side_panels(ctx);
            app.handle_central_viewport(ctx, None);
        });
    }

    /// Every text label the frame painted, in paint order.
    ///
    /// A panel's rows are text, so reading the galleys back is how a test sees
    /// what a panel offered without driving its widgets.
    fn painted_labels(shapes: &[egui::epaint::ClippedShape]) -> Vec<String> {
        fn walk(shape: &egui::Shape, out: &mut Vec<String>) {
            match shape {
                egui::Shape::Text(t) => out.push(t.galley.text().to_owned()),
                egui::Shape::Vec(inner) => {
                    for s in inner {
                        walk(s, out);
                    }
                }
                _ => {}
            }
        }
        let mut out = Vec::new();
        for clipped in shapes {
            walk(&clipped.shape, &mut out);
        }
        out
    }

    /// Every fill colour the frame painted.
    fn painted_fills(shapes: &[egui::epaint::ClippedShape]) -> Vec<egui::Color32> {
        fn walk(shape: &egui::Shape, out: &mut Vec<egui::Color32>) {
            match shape {
                egui::Shape::Path(p) => out.push(p.fill),
                egui::Shape::Vec(inner) => {
                    for s in inner {
                        walk(s, out);
                    }
                }
                _ => {}
            }
        }
        let mut out = Vec::new();
        for clipped in shapes {
            walk(&clipped.shape, &mut out);
        }
        out
    }

    /// The stroked segments of one colour a frame painted, with their widths.
    #[test]
    fn the_ik_command_swings_the_chain_to_its_target_as_one_edit() {
        let mut app = OpenForgeApp::with_gpu(None);
        app.scene = Scene::new();
        let mut mesh = Mesh::new();
        for (x, y) in [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)] {
            mesh.add_vertex(Vec3::new(x, y, 0.0));
        }
        mesh.add_face(&[0, 1, 2, 3]);
        let id = app.scene.create_mesh("Tall", mesh);
        app.selection.select_node(id);
        app.rig_bones = 3;
        app.rig_create();
        assert!(app.rig_skeleton.is_some(), "{}", app.status);

        // Aim the chain's tip a little to the side of where it stands.
        app.rig_bone = 2;
        let rest_tip = app
            .rig_skeleton
            .as_ref()
            .unwrap()
            .world_matrix(2)
            .unwrap()
            .transform_point3(Vec3::ZERO);
        // Inside the chain's reach (the root sits at the mesh's base, and the
        // two links together span one unit), so the solve must land on it.
        app.ik_target = Vec3::new(0.5, 0.8, 0.0);
        app.rig_solve_ik();
        assert!(app.status.starts_with("IK: "), "{}", app.status);
        assert!(app.status.ends_with("(reached)."), "{}", app.status);
        let posed_tip = app
            .rig_skeleton
            .as_ref()
            .unwrap()
            .world_matrix(2)
            .unwrap()
            .transform_point3(Vec3::ZERO);
        assert!(
            posed_tip.distance(app.ik_target) < 0.02,
            "tip {posed_tip:?} vs {:?}",
            app.ik_target
        );
        assert!(app.undo.can_undo(), "an IK solve is one undo step");

        // The skinned mesh followed the pose, and undo puts both back: the
        // tip to where it stood and the vertices to their bind positions.
        let moved = app
            .scene
            .get(id)
            .unwrap()
            .mesh()
            .unwrap()
            .positions
            .iter()
            .zip(&app.rig_bind)
            .any(|(now, bind)| now.distance(*bind) > 1e-4);
        assert!(moved, "the skinned mesh followed the pose");
        app.undo_edit();
        app.selection.select_node(id);
        let restored = app
            .rig_skeleton
            .as_ref()
            .unwrap()
            .world_matrix(2)
            .unwrap()
            .transform_point3(Vec3::ZERO);
        assert!(restored.distance(rest_tip) < 1e-4, "one step back to rest");
        let back_home = app
            .scene
            .get(id)
            .unwrap()
            .mesh()
            .unwrap()
            .positions
            .iter()
            .zip(&app.rig_bind)
            .all(|(now, bind)| now.distance(*bind) < 1e-4);
        assert!(back_home, "the mesh came back with the undo");
    }

    #[test]
    fn a_joint_limit_is_one_edit_and_holds_an_ik_solve_back() {
        let mut app = OpenForgeApp::with_gpu(None);
        app.scene = Scene::new();
        let mut mesh = Mesh::new();
        for (x, y) in [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)] {
            mesh.add_vertex(Vec3::new(x, y, 0.0));
        }
        mesh.add_face(&[0, 1, 2, 3]);
        let id = app.scene.create_mesh("Tall", mesh);
        app.selection.select_node(id);
        app.rig_bones = 3;
        app.rig_create();
        assert!(app.rig_skeleton.is_some(), "{}", app.status);

        // A tight elbow hinge in the plane the chain bends in.
        app.rig_bone = 1;
        let limit = JointLimit::new(Vec3::Z, -5.0, 5.0);
        app.rig_set_limit(Some(limit));
        assert!(app.status.contains("limited"), "{}", app.status);
        assert_eq!(
            app.rig_skeleton.as_ref().unwrap().bones()[1].limit,
            Some(limit)
        );
        assert!(app.undo.can_undo(), "a limit is one undo step");

        // Solve the whole chain (the tip is the third bone's joint) to a point
        // well inside its reach: the elbow would have to fold far more than
        // 5° to get there, and must not, whatever the solver does manage.
        app.rig_bone = 2;
        app.ik_target = Vec3::new(0.35, 0.35, 0.0);
        app.rig_solve_ik();
        assert!(app.status.starts_with("IK: "), "{}", app.status);
        let skeleton = app.rig_skeleton.as_ref().unwrap();
        let swing = limit.swing_degrees(
            Quat::IDENTITY,
            skeleton.pose_local(1).unwrap().rotation,
        );
        assert!(
            (-5.0 - 1e-3..=5.0 + 1e-3).contains(&swing),
            "elbow swung {swing}° past its limit"
        );
        // Rotations only still holds: the links kept their length.
        let at = |index: usize| {
            skeleton
                .world_matrix(index)
                .unwrap()
                .transform_point3(Vec3::ZERO)
        };
        assert!((at(0).distance(at(1)) - 0.5).abs() < 1e-4);
        assert!((at(1).distance(at(2)) - 0.5).abs() < 1e-4);

        // Undo the solve (the limit stays), then the limit itself.
        app.undo_edit();
        assert!(app
            .rig_skeleton
            .as_ref()
            .unwrap()
            .bones()[1]
            .limit
            .is_some());
        app.undo_edit();
        assert!(app.rig_skeleton.as_ref().unwrap().bones()[1].limit.is_none());
    }

    #[test]
    fn the_rig_overlay_draws_a_joint_per_bone_and_a_segment_per_link() {
        let ctx = egui::Context::default();
        let mut app = OpenForgeApp::with_gpu(None);
        // The chain stands up the Y axis at the origin, in front of the
        // default camera, so every bone projects onto the viewport.
        app.rig_skeleton = Some(Skeleton::chain("bone", 3, Vec3::new(0.0, 1.0, 0.0)));
        let shapes = paint_once(&ctx, &mut app, frame(0.0, egui::pos2(500.0, 350.0), None));
        assert_eq!(
            painted_strokes(&shapes, viewport::BONE_COLOR).len(),
            2,
            "one segment per bone past the root"
        );
        assert_eq!(
            painted_circles(&shapes, viewport::BONE_COLOR).len(),
            3,
            "a joint per bone"
        );

        // Posing a bone moves where the overlay is drawn.
        let before = painted_circles(&shapes, viewport::BONE_COLOR);
        if let Some(skeleton) = app.rig_skeleton.as_mut() {
            skeleton
                .set_pose_rotation(1, Quat::from_rotation_z(0.7))
                .unwrap();
        }
        let shapes = paint_once(&ctx, &mut app, frame(0.0, egui::pos2(500.0, 350.0), None));
        let after = painted_circles(&shapes, viewport::BONE_COLOR);
        assert_eq!(after.len(), before.len());
        assert!(
            after.iter().zip(&before).any(|(a, b)| (a.0 - b.0).length() > 1.0),
            "the posed joints moved"
        );

        // No rig, nothing drawn (a stale overlay would outlive the rig).
        app.rig_skeleton = None;
        let shapes = paint_once(&ctx, &mut app, frame(0.0, egui::pos2(500.0, 350.0), None));
        assert!(painted_strokes(&shapes, viewport::BONE_COLOR).is_empty());
        assert!(painted_circles(&shapes, viewport::BONE_COLOR).is_empty());
    }

    fn painted_strokes(
        shapes: &[egui::epaint::ClippedShape],
        color: egui::Color32,
    ) -> Vec<([egui::Pos2; 2], f32)> {
        fn walk(
            shape: &egui::Shape,
            color: egui::Color32,
            out: &mut Vec<([egui::Pos2; 2], f32)>,
        ) {
            match shape {
                egui::Shape::LineSegment { points, stroke } => {
                    if stroke.color == egui::epaint::ColorMode::Solid(color) {
                        out.push((*points, stroke.width));
                    }
                }
                egui::Shape::Vec(inner) => {
                    for s in inner {
                        walk(s, color, out);
                    }
                }
                _ => {}
            }
        }
        let mut out = Vec::new();
        for clipped in shapes {
            walk(&clipped.shape, color, &mut out);
        }
        out
    }

    /// The filled circles a frame drew in `color`, as `(centre, radius)`.
    fn painted_circles(
        shapes: &[egui::epaint::ClippedShape],
        color: egui::Color32,
    ) -> Vec<(egui::Pos2, f32)> {
        fn walk(
            shape: &egui::Shape,
            color: egui::Color32,
            out: &mut Vec<(egui::Pos2, f32)>,
        ) {
            match shape {
                egui::Shape::Circle(circle) => {
                    if circle.fill == color {
                        out.push((circle.center, circle.radius));
                    }
                }
                egui::Shape::Vec(inner) => {
                    for shape in inner {
                        walk(shape, color, out);
                    }
                }
                _ => {}
            }
        }
        let mut out = Vec::new();
        for clipped in shapes {
            walk(&clipped.shape, color, &mut out);
        }
        out
    }

    /// How many stroked segments the frame drew in the face-highlight colour.
    fn painted_face_edge_count(ctx: &egui::Context, app: &mut OpenForgeApp) -> usize {
        let highlight = egui::Color32::from_rgb(255, 170, 60);
        let shapes = paint_once(ctx, app, frame(0.0, egui::pos2(500.0, 350.0), None));
        let mut count = 0;
        fn walk(shape: &egui::Shape, highlight: egui::Color32, count: &mut usize) {
            match shape {
                egui::Shape::LineSegment { stroke, .. } => {
                    if stroke.color == egui::epaint::ColorMode::Solid(highlight) {
                        *count += 1;
                    }
                }
                egui::Shape::Vec(inner) => {
                    for s in inner {
                        walk(s, highlight, count);
                    }
                }
                _ => {}
            }
        }
        for clipped in &shapes {
            walk(&clipped.shape, highlight, &mut count);
        }
        count
    }

    #[test]
    fn the_whole_ui_paints_a_frame() {
        let ctx = egui::Context::default();
        let (mut app, _id) = app_ready_to_move();
        // With a selection...
        step_full(&ctx, &mut app, frame(0.0, egui::pos2(500.0, 350.0), None));
        // ...and with none, which takes a different branch in the panels.
        app.selection.clear();
        step_full(&ctx, &mut app, frame(1.0, egui::pos2(500.0, 350.0), None));
        assert_eq!(app.scene.node_count(), 1, "nothing was changed by painting");
    }

    #[test]
    fn the_material_library_starts_with_the_default_and_the_presets() {
        let library = default_materials();
        assert_eq!(library.material_count(), 6);
        // Slot 0 stays the default: it is what an unassigned face resolves to.
        assert_eq!(library.resolve(0).name, "Default");
        assert_eq!(library.resolve(2).name, "Painted Red");
        assert_eq!(library.resolve(4).name, "Gold");
        assert!(library.resolve(99).name == "Default", "out of range falls back");
        // One preset carries a procedural checkerboard, so texturing can be
        // seen without importing anything.
        assert_eq!(library.texture_count(), 1);
        assert_eq!(library.resolve_texture(Some(0)).unwrap().name, "Checker");
        assert_eq!(library.resolve(5).name, "Checker Test");
        assert_eq!(library.resolve(5).diffuse_map, Some(0));
        // The default material stays untextured.
        assert_eq!(library.resolve(0).diffuse_map, None);
    }

    /// Every mesh shape a frame painted, in paint order.
    fn painted_meshes(shapes: &[egui::epaint::ClippedShape]) -> Vec<egui::Mesh> {
        fn walk(shape: &egui::Shape, out: &mut Vec<egui::Mesh>) {
            match shape {
                egui::Shape::Mesh(mesh) => out.push(mesh.clone()),
                egui::Shape::Vec(inner) => {
                    for s in inner {
                        walk(s, out);
                    }
                }
                _ => {}
            }
        }
        let mut out = Vec::new();
        for clipped in shapes {
            walk(&clipped.shape, &mut out);
        }
        out
    }

    #[test]
    fn a_textured_material_reaches_the_cpu_and_gpu_paths() {
        let ctx = egui::Context::default();
        let (mut app, id) = app_ready_to_move();
        app.selection.clear();

        // Untextured: the painter draws shaded polygons, no textured meshes.
        let shapes = paint_once(&ctx, &mut app, frame(0.0, egui::pos2(500.0, 350.0), None));
        assert!(painted_meshes(&shapes).is_empty(), "nothing is textured yet");
        assert!(!painted_fills(&shapes).is_empty(), "the mesh still shades");

        // Assign the checker preset, and deselect so the tints stay out of it.
        app.selection.select_node(id);
        app.assign_material_to_selection(5);
        app.selection.deselect_node(id);

        // The GPU path names the library texture per face.
        let layers: Vec<Option<usize>> = app
            .node_materials()
            .faces(id)
            .expect("the node's faces")
            .iter()
            .map(|shading| shading.layer)
            .collect();
        assert!(!layers.is_empty());
        assert!(layers.iter().all(|layer| *layer == Some(0)), "{layers:?}");

        // The CPU path paints each textured face as a mesh over the library
        // texture, with the mesh's own UVs.
        let shapes = paint_once(&ctx, &mut app, frame(1.0, egui::pos2(500.0, 350.0), None));
        let meshes = painted_meshes(&shapes);
        assert!(!meshes.is_empty(), "no textured triangle was painted");
        let texture = app.cpu_texture(&ctx, 0).expect("the checker is in the library");
        assert!(meshes.iter().all(|m| m.texture_id == texture));
        assert!(meshes.iter().all(|m| m.vertices.len() == 3 && m.indices == [0, 1, 2]));
        assert!(
            meshes
                .iter()
                .any(|m| m.vertices.iter().any(|v| v.uv != egui::pos2(0.0, 0.0))),
            "the UVs never left the mesh"
        );
    }

    #[test]
    fn adding_textures_bumps_the_epoch_and_keeps_the_gpu_layers_uniform() {
        let (mut app, _id) = app_ready_to_move();
        assert_eq!(app.texture_epoch, 0, "the seeded library is the first revision");
        assert_eq!(app.materials.texture_count(), 1);

        let index = app.add_checker_texture();
        assert_eq!(index, 1, "it lands after the seeded checker");
        assert_eq!(app.texture_epoch, 1);

        // A small texture still reaches the GPU at the array's one size.
        app.materials_mut().add_texture(Texture::checkerboard("tiny", 8, 2, [255, 0, 0, 255], [0, 0, 255, 255]));
        app.texture_epoch += 1;
        let layers = app.texture_layers();
        assert_eq!(layers.len(), 3);
        assert!(layers.iter().all(|layer| {
            layer.width == gpu_viewport::TEXTURE_LAYER_SIZE
                && layer.height == gpu_viewport::TEXTURE_LAYER_SIZE
                && layer.is_complete()
        }));
        // The resample kept the pattern: both of the tiny checker's colours are
        // in the resized layer.
        let tiny = &layers[2];
        let has = |rgb: [u8; 3]| {
            tiny.rgba
                .chunks_exact(4)
                .any(|t| t[0] == rgb[0] && t[1] == rgb[1] && t[2] == rgb[2])
        };
        assert!(has([255, 0, 0]) && has([0, 0, 255]), "the resize lost the checker");
    }

    #[test]
    fn a_failed_texture_load_is_reported_and_changes_nothing() {
        let (mut app, _id) = app_ready_to_move();
        assert!(app.load_texture(std::path::Path::new("/no/such/texture.png")).is_none());
        assert!(app.status.contains("Could not load"), "status: {}", app.status);
        assert_eq!(app.materials.texture_count(), 1);
        assert_eq!(app.texture_epoch, 0, "a failed load is not a new revision");
    }

    #[test]
    fn mapping_a_texture_onto_a_material_feeds_the_uv_editor() {
        let (mut app, id) = app_ready_to_move();
        app.current_material = 1;
        assert_eq!(app.uv_background_texture(), None, "clay has no map");

        let index = app.add_checker_texture();
        app.map_texture_to_current(index);
        assert_eq!(app.materials.resolve(1).diffuse_map, Some(index));
        assert!(app.status.contains("Mapped"), "status: {}", app.status);

        // The UV editor follows the selected mesh's material when there is one.
        app.selection.select_node(id);
        assert_eq!(app.uv_background_texture(), None, "the node is on the default slot");
        app.assign_material_to_selection(1);
        assert_eq!(app.uv_background_texture(), Some(index));
        // With nothing selected it falls back to the material the panel edits.
        app.selection.clear();
        assert_eq!(app.uv_background_texture(), Some(index));
    }

    #[test]
    fn the_properties_panel_shows_rotation_and_scale_as_editable_numbers() {
        let ctx = egui::Context::default();
        let (mut app, id) = app_ready_to_move();
        // Turn the node a quarter turn about Y and stretch it unevenly, so the
        // fields under test cannot be reading a default.
        {
            let node = app.scene.get_mut(id).unwrap();
            node.transform.set_euler_degrees([0.0, 45.0, 0.0]);
            node.transform.scale = Vec3::new(2.0, 3.0, 4.0);
        }

        // The panel on its own, so the labels read back are its own.
        let output = ctx.run(frame(0.0, egui::pos2(500.0, 350.0), None), |ctx| {
            app.handle_side_panels(ctx);
        });
        let labels = painted_labels(&output.shapes);

        // One rotation field per axis, in degrees, reading the node's own
        // rotation back as the Euler triple that wrote it.
        let degree_fields: Vec<&String> =
            labels.iter().filter(|label| label.ends_with('°')).collect();
        assert_eq!(degree_fields.len(), 3, "a degree field per axis: {labels:?}");
        assert!(
            degree_fields.iter().any(|label| label.contains("45")),
            "the rotation reads 45 degrees about Y: {degree_fields:?}"
        );
        // And one scale field per axis, showing the node's own scale.
        assert!(
            labels.iter().filter(|label| label.contains("3.0")).count() >= 1,
            "the scale row shows the node's scale: {labels:?}"
        );
    }

    #[test]
    fn the_material_panel_offers_a_row_for_every_map_kind() {
        let ctx = egui::Context::default();
        let mut app = OpenForgeApp::with_gpu(None);
        let index = app.add_checker_texture();
        app.current_material = 1;
        app.map_texture_to_current(index);

        // The panel on its own, so the labels read back are its own.
        let output = ctx.run(frame(0.0, egui::pos2(500.0, 350.0), None), |ctx| {
            app.handle_side_panels(ctx);
        });
        let labels = painted_labels(&output.shapes);
        for kind in MapKind::ALL {
            assert!(
                labels.iter().any(|label| label == kind.label()),
                "no {kind:?} row was drawn: {labels:?}"
            );
        }
        // The row the shortcut just filled is the diffuse one.
        assert_eq!(app.materials.resolve(1).diffuse_map, Some(index));
    }

    #[test]
    fn the_gpu_face_data_carries_every_map_of_its_material() {
        let (mut app, id) = app_ready_to_move();
        let index = app.add_checker_texture();
        app.current_material = 1;
        app.map_texture_to_current(index);
        // The same texture stands in for each of the other kinds, so every
        // layer slot is filled from the field its kind reads.
        let material = &mut app.materials_mut().materials[1];
        material.normal_map = Some(index);
        material.specular_map = Some(index);
        material.emissive_map = Some(index);
        material.specular = Vec3::new(0.25, 0.5, 0.75);
        material.shininess = 64.0;
        material.emissive = Vec3::new(0.1, 0.2, 0.3);
        app.selection.select_node(id);
        app.assign_material_to_selection(1);
        app.selection.clear();

        let faces = app.node_materials();
        let shading = faces.faces(id).expect("the mesh's faces are uploaded")[0];
        assert_eq!(shading.layer, Some(index), "the diffuse map is layer 0");
        assert_eq!(shading.normal_layer, Some(index));
        assert_eq!(shading.specular_layer, Some(index));
        assert_eq!(shading.emissive_layer, Some(index));
        assert_eq!(shading.specular, [0.25, 0.5, 0.75, 64.0]);
        assert_eq!(shading.emissive, [0.1, 0.2, 0.3]);
    }

    #[test]
    fn the_cpu_preview_paints_a_diffuse_map_and_adds_an_emissive_one() {
        let ctx = egui::Context::default();
        let (mut app, id) = app_ready_to_move();
        app.selection.select_node(id);
        app.assign_material_to_selection(1);
        app.selection.clear();
        let pos = egui::pos2(500.0, 350.0);

        // The material's own shading, with no map at all.
        let plain = painted_fills(&paint_once(&ctx, &mut app, frame(0.0, pos, None)));
        assert!(!plain.is_empty(), "the sphere painted faces");

        // A checkerboard emissive map adds its texel to every painted face, so
        // the picture warms towards the checker's own colours.
        let index = app.add_checker_texture();
        app.materials_mut().materials[1].emissive_map = Some(index);
        let glowing = painted_fills(&paint_once(&ctx, &mut app, frame(1.0, pos, None)));
        let warmth = |fills: &[egui::Color32]| {
            fills
                .iter()
                .map(|c| c.r() as i32 - c.b() as i32)
                .max()
                .unwrap_or(0)
        };
        assert!(
            warmth(&glowing) > warmth(&plain),
            "the emissive map should have warmed the faces ({} -> {})",
            warmth(&plain),
            warmth(&glowing)
        );

        // Taking the emissive map off and putting it on the diffuse slot
        // instead turns the faces into texture-painted meshes, which egui
        // draws as mesh shapes rather than flat fills.
        let material = &mut app.materials_mut().materials[1];
        material.emissive_map = None;
        material.diffuse_map = Some(index);
        let mapped = paint_once(&ctx, &mut app, frame(2.0, pos, None));
        assert!(
            painted_fills(&mapped).len() < plain.len(),
            "a textured face is painted from the texture, not as a flat fill"
        );
        let texel = app
            .cpu_texture(&ctx, index)
            .expect("the checker has a handle");
        assert!(
            painted_textured_meshes(&mapped, texel) > 0,
            "the face should be painted from the checker"
        );
    }

    /// How many mesh shapes a frame painted from one texture handle.
    fn painted_textured_meshes(
        shapes: &[egui::epaint::ClippedShape],
        texture: egui::TextureId,
    ) -> usize {
        fn walk(
            shape: &egui::Shape,
            texture: egui::TextureId,
            out: &mut usize,
        ) {
            match shape {
                egui::Shape::Mesh(m) if m.texture_id == texture => *out += 1,
                egui::Shape::Vec(inner) => {
                    for s in inner {
                        walk(s, texture, out);
                    }
                }
                _ => {}
            }
        }
        let mut out = 0;
        for clipped in shapes {
            walk(&clipped.shape, texture, &mut out);
        }
        out
    }

    /// Two quads sharing the position edge `{1, 2}` whose shared-edge UVs
    /// differ, so they are two separate UV islands: entries `0..4` and `4..8`.
    fn two_island_quads() -> Mesh {
        let mut m = Mesh::new();
        for p in [
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0), // shared
            (1.0, 1.0, 0.0), // shared
            (0.0, 1.0, 0.0),
            (2.0, 0.0, 0.0),
            (2.0, 1.0, 0.0),
        ] {
            m.add_vertex(Vec3::new(p.0, p.1, p.2));
        }
        m.uvs = vec![
            Vec2::new(0.0, 0.0), // 0
            Vec2::new(1.0, 0.0), // 1
            Vec2::new(1.0, 1.0), // 2
            Vec2::new(0.0, 1.0), // 3
            Vec2::new(0.8, 0.0), // 4: shifted off face 0's (1, 0)
            Vec2::new(2.0, 0.0), // 5
            Vec2::new(2.0, 1.0), // 6
            Vec2::new(0.8, 1.0), // 7: shifted off face 0's (1, 1)
        ];
        m.add_face(&[0, 1, 2, 3]);
        m.add_face(&[1, 4, 5, 2]);
        for (i, c) in m.faces[0].corners.iter_mut().enumerate() {
            c.uv = i as u32;
        }
        for (i, c) in m.faces[1].corners.iter_mut().enumerate() {
            c.uv = 4 + i as u32;
        }
        m
    }

    #[test]
    fn the_island_button_grows_the_selection_to_the_whole_island() {
        let mut app = OpenForgeApp::with_gpu(None);
        let id = app.scene.create_mesh("Two Island Quads", two_island_quads());
        // One entry of the first island selected, as a canvas click leaves it.
        app.uv.select_only([2]);
        app.uv_select_island(id);
        // The whole first island, and nothing of the second.
        assert_eq!(app.uv.indices(), vec![0, 1, 2, 3]);
        assert!(app.status.contains("4 UVs in the selected island"), "status: {}", app.status);
        assert!(!app.undo.can_undo(), "a selection change is no undo entry");
    }

    #[test]
    fn a_textured_triangle_maps_uvs_to_the_texture_and_keeps_the_colour() {
        let color = egui::Color32::from_rgb(10, 20, 30);
        let id = egui::TextureId::Managed(7);
        let shape = textured_triangle(
            [egui::pos2(1.0, 2.0), egui::pos2(3.0, 4.0), egui::pos2(5.0, 6.0)],
            [
                Vec2::new(0.0, 0.0),
                Vec2::new(1.0, 0.5),
                Vec2::new(0.25, 1.0),
            ],
            color,
            id,
        );
        let egui::Shape::Mesh(mesh) = shape else {
            panic!("a textured triangle is a mesh shape");
        };
        assert_eq!(mesh.texture_id, id);
        assert_eq!(mesh.indices, vec![0, 1, 2]);
        assert_eq!(mesh.vertices[0].pos, egui::pos2(1.0, 2.0));
        assert_eq!(mesh.vertices[1].uv, egui::pos2(1.0, 0.5));
        assert_eq!(mesh.vertices[2].uv, egui::pos2(0.25, 1.0));
        assert!(mesh.vertices.iter().all(|v| v.color == color));
    }

    #[test]
    fn assigning_a_material_shades_the_mesh_with_it() {
        let ctx = egui::Context::default();
        let (mut app, id) = app_ready_to_move();
        let pos = egui::pos2(500.0, 350.0);
        // Unselected, so the painted colour is the material's own.
        app.selection.clear();
        let grey = painted_fills(&paint_once(&ctx, &mut app, frame(0.0, pos, None)));
        assert!(
            !grey.iter().any(|c| c.r() as i32 > c.b() as i32 + 30),
            "the default material is neutral"
        );

        app.selection.select_node(id);
        app.assign_material_to_selection(2);
        assert_eq!(app.scene.get(id).unwrap().face_material_slot(0), 2);
        app.selection.clear();
        let red = painted_fills(&paint_once(&ctx, &mut app, frame(1.0, pos, None)));
        assert!(
            red.iter().any(|c| c.r() as i32 > c.b() as i32 + 30),
            "\"Painted Red\" should read red"
        );

        // The assignment is one undo step.
        assert!(app.undo.can_undo());
        app.undo_edit();
        assert_eq!(app.scene.get(id).unwrap().face_material_slot(0), 0);
    }

    #[test]
    fn an_edge_selection_does_not_shade_a_face_as_selected() {
        // Element indices are per level. At the edge level the whole-node tint
        // is the strongest the mesh may take, however its edges are numbered;
        // at the face level the same index really does tint.
        let (mut app, id) = app_ready_to_move();
        let node_only = viewport::material_base(app.materials.resolve(0), true, false);
        let face_too = viewport::material_base(app.materials.resolve(0), true, true);
        assert_ne!(node_only, face_too, "the two tints must differ to be told apart");

        let expected = openforge_render::gpu::linear_from_srgb_u8([
            node_only[0],
            node_only[1],
            node_only[2],
        ]);
        app.selection.level = SelectLevel::Edge;
        app.selection.select_node(id);
        app.selection.select_elements(id, [0u32]);
        for shading in app.node_materials().faces(id).expect("the node's colours") {
            for (a, b) in shading.color.iter().zip(&expected) {
                assert!((a - b).abs() < 1e-6, "edge 0 shaded face 0: {shading:?}");
            }
        }

        app.selection.level = SelectLevel::Face;
        let face_tint = openforge_render::gpu::linear_from_srgb_u8([
            face_too[0],
            face_too[1],
            face_too[2],
        ]);
        assert_eq!(
            app.node_materials().faces(id).expect("the node's colours")[0].color,
            face_tint,
            "face 0 at the face level carries the face tint"
        );
    }

    #[test]
    fn node_colors_go_to_the_renderer_in_linear_space() {
        let (mut app, id) = app_ready_to_move();
        app.selection.select_node(id);
        app.assign_material_to_selection(2);
        let srgba = viewport::material_base(app.materials.resolve(2), true, false);
        let expected = openforge_render::gpu::linear_from_srgb_u8([srgba[0], srgba[1], srgba[2]]);
        let materials = app.node_materials();
        assert_eq!(materials.len(), 1, "one entry per mesh node");
        let got = materials.faces(id).expect("the node's colours");
        assert!(!got.is_empty(), "one colour per face");
        for shading in got {
            for (a, b) in shading.color.iter().zip(&expected) {
                assert!((a - b).abs() < 1e-6, "{shading:?} vs {expected:?}");
            }
        }
    }

    /// The GPU path's linear colour for a library slot, untinted.
    fn slot_linear(app: &OpenForgeApp, slot: u32) -> [f32; 4] {
        let srgb = viewport::material_base(app.materials.resolve(slot), false, false);
        openforge_render::gpu::linear_from_srgb_u8([srgb[0], srgb[1], srgb[2]])
    }

    #[test]
    fn a_new_material_is_one_undo_step() {
        let (mut app, _id) = app_ready_to_move();
        let before = app.materials.material_count();
        assert_eq!(app.current_material, 0);

        let slot = app.duplicate_current_material();
        assert_eq!(app.materials.material_count(), before + 1);
        assert_eq!(app.current_material, slot);
        assert_eq!(app.materials.resolve(slot as u32).name, "Default copy");
        assert_eq!(app.undo.undo_label(), Some("New Material"));

        app.undo_edit();
        assert_eq!(app.materials.material_count(), before, "undo removes the copy");
        assert_eq!(app.current_material, 0, "and puts the panel back on the default");

        app.redo_edit();
        assert_eq!(app.materials.material_count(), before + 1);
        assert_eq!(app.current_material, slot);
    }

    #[test]
    fn deleting_a_material_comes_back_with_the_panels_selection() {
        let (mut app, _id) = app_ready_to_move();
        let before = app.materials.material_count();
        let slot = app.duplicate_current_material();
        let epoch = app.texture_epoch;

        app.delete_current_material();
        assert_eq!(app.materials.material_count(), before);
        assert_eq!(app.undo.undo_label(), Some("Delete Material"));

        app.undo_edit();
        assert_eq!(app.materials.material_count(), before + 1, "the entry is back");
        assert_eq!(app.current_material, slot, "and so is the panel's selection");
        assert!(app.texture_epoch > epoch, "the viewports re-read the library");
    }

    #[test]
    fn a_texture_and_the_map_that_wears_it_undo_together() {
        let (mut app, _id) = app_ready_to_move();
        let before = app.materials.texture_count();
        // The Checker button's two halves, in one edit.
        app.with_edit("Add Checker", |app| {
            let texture = app.add_checker_texture();
            app.map_texture_to_current(texture);
        });
        assert_eq!(app.materials.texture_count(), before + 1);
        assert_eq!(app.materials.resolve(0).diffuse_map, Some(before));

        let epoch = app.texture_epoch;
        app.undo_edit();
        assert_eq!(app.materials.texture_count(), before);
        assert_eq!(app.materials.resolve(0).diffuse_map, None);
        assert!(app.texture_epoch > epoch);
    }

    #[test]
    fn per_face_materials_reach_the_gpu_path_per_face() {
        let (mut app, id) = app_ready_to_move();
        let face_count = app.scene.get(id).unwrap().mesh().unwrap().faces.len();
        assert!(face_count >= 2, "the seed mesh has several faces");
        // A whole-node assignment, then one face overridden with another slot.
        app.selection.select_node(id);
        app.assign_material_to_selection(1);
        app.selection.level = SelectLevel::Face;
        app.selection.select_elements(id, [1u32]);
        app.assign_material_to_faces(3);
        // Drop the selection so the colours below are the plain materials (a
        // selected node is tinted towards the blue highlight).
        app.selection.deselect_node(id);

        let clay = slot_linear(&app, 1);
        let steel = slot_linear(&app, 3);
        assert_ne!(clay, steel, "the two slots must be visibly different");

        let materials = app.node_materials();
        let colors: Vec<[f32; 4]> = materials
            .faces(id)
            .expect("the node's colours")
            .iter()
            .map(|shading| shading.color)
            .collect();
        assert_eq!(colors.len(), face_count);
        assert_eq!(colors[0], clay);
        assert_eq!(colors[1], steel);
        assert_eq!(colors[2], clay);
        // The override left a per-face slot on the node, not a whole-node one.
        assert_eq!(app.scene.get(id).unwrap().face_material_slot(0), 1);
        assert_eq!(app.scene.get(id).unwrap().face_material_slot(1), 3);

        // Undo puts the node back on the single slot.
        app.undo_edit();
        assert_eq!(app.scene.get(id).unwrap().face_material_slot(1), 1);
        assert_eq!(app.node_materials().faces(id).unwrap()[1].color, clay);
    }

    #[test]
    fn assigning_a_face_material_needs_faces_and_skips_no_ops() {
        let (mut app, id) = app_ready_to_move();
        app.selection.select_node(id);
        app.assign_material_to_selection(2);
        let undo_len = app.undo.len();

        // Object level: the element indices are vertices, not faces, so refuse.
        app.selection.level = SelectLevel::Object;
        app.selection.select_elements(id, [0u32]);
        app.assign_material_to_faces(4);
        assert_eq!(app.scene.get(id).unwrap().face_material_slot(0), 2);
        assert!(app.status.contains("Face level"), "{}", app.status);

        // Face level, but the faces already carry that material: no undo entry.
        app.selection.level = SelectLevel::Face;
        app.assign_material_to_faces(2);
        assert_eq!(app.undo.len(), undo_len, "a no-op must not push undo");
        assert_eq!(app.undo.undo_label(), Some("Assign Material"));
        assert!(app.status.contains("already use"), "{}", app.status);
    }

    #[test]
    fn a_material_that_is_in_use_cannot_be_removed() {
        let (mut app, id) = app_ready_to_move();
        app.selection.select_node(id);
        app.assign_material_to_selection(5);
        assert!(app.material_in_use(5));
        assert!(!app.material_in_use(3));

        app.current_material = 5;
        app.delete_current_material();
        assert_eq!(app.materials.material_count(), 6, "refused while assigned");

        // Unassign it and the last entry can go.
        app.assign_material_to_selection(0);
        app.current_material = 5;
        app.delete_current_material();
        assert_eq!(app.materials.material_count(), 5);
        assert_eq!(app.current_material, 0, "the selection falls back to the default");
    }

    #[test]
    fn a_material_in_the_middle_of_the_library_cannot_be_removed() {
        let (mut app, _id) = app_ready_to_move();
        app.current_material = 2;
        app.delete_current_material();
        assert_eq!(app.materials.material_count(), 6, "removing it would renumber slots");
        assert!(app.status.contains("last material"), "status: {}", app.status);
    }

    #[test]
    fn duplicating_a_node_leaves_an_independent_copy() {
        let ctx = egui::Context::default();
        let (mut app, id) = app_ready_to_move();
        let original = app.scene.get(id).unwrap().mesh().unwrap().vertex_count();

        step_full(&ctx, &mut app, frame(0.0, egui::pos2(500.0, 350.0), None));
        app.duplicate_selected();

        assert_eq!(app.scene.node_count(), 2);
        let copy = app.selection.selected_nodes().next().expect("the copy is selected");
        assert_ne!(copy, id, "the copy has its own id");
        assert!(app.scene.get(copy).unwrap().name.ends_with(" copy"));
        assert_eq!(app.scene.get(copy).unwrap().mesh().unwrap().vertex_count(), original);

        // Editing the copy must not touch the node it came from.
        app.scene.get_mut(copy).unwrap().mesh_mut().unwrap().positions[0] = Vec3::new(9.0, 9.0, 9.0);
        assert_ne!(app.scene.get(id).unwrap().mesh().unwrap().positions[0], Vec3::new(9.0, 9.0, 9.0));

        assert!(app.undo.can_undo(), "one entry for the duplicate");
        app.undo_edit();
        assert_eq!(app.scene.node_count(), 1);
    }

    #[test]
    fn the_handles_stay_a_constant_size_on_screen() {
        let ctx = egui::Context::default();
        let (mut app, _id) = app_ready_to_move();
        step(&ctx, &mut app, frame(0.0, egui::pos2(500.0, 350.0), None));

        let span = |app: &OpenForgeApp, axis: gizmo::Axis| {
            let layout = app.gizmo.layout.as_ref().unwrap();
            let tip = arm_tip(app, axis);
            (tip - layout.origin).length()
        };
        let near = span(&app, gizmo::Axis::X);

        // Pull the camera back and the handle keeps its pixel length.
        app.camera_mut().distance *= 4.0;
        step(&ctx, &mut app, frame(1.0, egui::pos2(500.0, 350.0), None));
        let far = span(&app, gizmo::Axis::X);
        assert!(
            (near - far).abs() < 0.02 * near.max(1.0),
            "the arm keeps its screen length: {near} vs {far}"
        );
    }

    // --- the plugin host --------------------------------------------------------

    /// A unique temp path, so parallel tests do not collide.
    fn temp_path(extension: &str) -> PathBuf {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!("openforge-app-{}-{n}.{extension}", std::process::id()))
    }

    /// A format the engine does not ship: a fixed triangle in, a marker out.
    struct DotFilter;

    impl FormatFilter for DotFilter {
        fn id(&self) -> &str {
            "dot"
        }

        fn label(&self) -> &str {
            "Triangle dot file"
        }

        fn extensions(&self) -> &[&str] {
            &["dot"]
        }

        fn import(&self, _path: &std::path::Path) -> IoResult<LoadedScene> {
            let mut mesh = Mesh::new();
            mesh.add_vertex(Vec3::ZERO);
            mesh.add_vertex(Vec3::X);
            mesh.add_vertex(Vec3::Y);
            mesh.add_face(&[0, 1, 2]);
            mesh.compute_flat_normals();
            Ok(LoadedScene {
                meshes: vec![MeshData { name: "Dot".into(), mesh, material: None }],
                materials: Vec::new(),
            })
        }

        fn export(&self, path: &std::path::Path, _data: &MeshData) -> IoResult<()> {
            std::fs::write(path, b"dot")?;
            Ok(())
        }
    }

    /// The plugin that registers [`DotFilter`].
    struct DotPlugin;

    impl Plugin for DotPlugin {
        fn name(&self) -> &str {
            "test.dot-format"
        }

        fn description(&self) -> &str {
            "imports .dot files"
        }

        fn register(&self, host: &mut PluginHost) -> Result<(), PluginError> {
            host.filters.insert(Box::new(DotFilter))
        }
    }

    #[test]
    fn the_plugins_panel_reports_what_the_host_loaded() {
        let app = OpenForgeApp::with_gpu(None);
        let report = app.plugin_report().join("\n");
        assert!(report.contains("openforge.core-tools"), "{report}");
        assert!(report.contains("openforge.interchange"), "{report}");
        assert!(report.contains("Services (3)"), "{report}");
        assert!(report.contains("Tools (4)"), "{report}");
        assert!(report.contains("Formats (7)"), "{report}");
        for tool in ["Select", "Move", "Scale", "Rotate"] {
            assert!(report.contains(tool), "`{tool}` is missing from:\n{report}");
        }
        for format in ["obj", "glb", "ply", "stl", "dae", "off", "fbx"] {
            assert!(report.contains(format), "`{format}` is missing from:\n{report}");
        }
    }

    #[test]
    fn the_side_panels_draw_without_a_display() {
        let ctx = egui::Context::default();
        let mut app = OpenForgeApp::with_gpu(None);
        let output = ctx.run(frame(0.0, egui::pos2(500.0, 350.0), None), |ctx| {
            app.handle_side_panels(ctx);
        });
        assert!(!output.shapes.is_empty(), "the panels painted something");
    }

    #[test]
    fn import_and_export_run_through_the_plugin_host() {
        let mut app = OpenForgeApp::with_gpu(None);
        let id = app.scene.iter().find(|n| n.is_mesh()).map(|n| n.id).expect("a seed mesh");
        app.selection.select_node(id);

        let path = temp_path("obj");
        app.export_selected_with(path.clone(), FileOptions::default());
        assert!(app.status.contains("Exported"), "status: {}", app.status);
        assert!(path.exists(), "the host filter wrote the file");

        let before = app.scene.node_count();
        app.import_file(path.clone());
        assert!(app.status.contains("Imported"), "status: {}", app.status);
        assert_eq!(app.scene.node_count(), before + 1, "the file came back as a node");
        assert!(app.undo.can_undo(), "an import is undoable");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn projects_round_trip_through_a_real_file() {
        let mut app = OpenForgeApp::with_gpu(None);
        app.new_scene();
        app.create_primitive("Box");
        let node = app.scene.all_ids()[0];
        {
            let n = app.scene.get_mut(node).unwrap();
            n.name = "Hull".into();
            n.transform.translation = Vec3::new(1.0, 2.0, 3.0);
            n.lod = Some(2);
        }
        app.materials_mut().materials[1].diffuse = Vec4::new(0.1, 0.2, 0.3, 1.0);
        app.materials_mut()
            .textures
            .push(Texture::solid("checker", 2, 2, [255, 0, 255, 255]));
        app.materials_mut().materials[1].diffuse_map = Some(0);
        let mut clip = Clip::new("Spin");
        let mut track = TransformTrack::targeting(node);
        track.add_rotation_key(0.0, Quat::IDENTITY, Interp::Linear);
        track.add_rotation_key(1.0, Quat::from_rotation_z(1.0), Interp::Ease);
        clip.add_track(track);
        app.anim.library_mut().add_clip(clip);

        let path = temp_path("ofproj");
        app.save_project_to(path.clone());
        assert!(app.status.starts_with("Saved project to"), "status: {}", app.status);
        assert!(app.status.contains("1 node(s), 6 material(s), 1 clip(s)"), "status: {}", app.status);
        assert_eq!(app.current_file.as_ref(), Some(&path));
        // The file on disk is a real project document.
        let saved = Project::load(&path).expect("the file loads");
        assert_eq!(saved.summary().nodes, 1);
        assert_eq!(saved.summary().clips, 1);

        // Saving again goes to the remembered path without a dialog.
        app.create_primitive("Sphere");
        app.save_project();
        assert!(app.status.starts_with("Saved project to"), "status: {}", app.status);
        assert_eq!(Project::load(&path).unwrap().summary().nodes, 2);

        // Wreck the document (and leave a stale rig pointing at old ids),
        // then open the file back.
        app.new_scene();
        app.materials = Arc::new(MaterialLibrary::new());
        app.anim = Player::new();
        app.rig_node = Some(node);
        app.rig_bind = vec![Vec3::ZERO];
        app.key_selected = Some(0.5);
        assert_eq!(app.scene.node_count(), 0);

        app.open_project_from(path.clone());
        assert!(app.status.starts_with("Opened project"), "status: {}", app.status);
        assert_eq!(app.current_file.as_ref(), Some(&path));
        assert_eq!(app.scene.node_count(), 2);
        let hull = app
            .scene
            .iter()
            .find(|n| n.name == "Hull")
            .expect("the named node came back");
        assert_eq!(hull.transform.translation, Vec3::new(1.0, 2.0, 3.0));
        assert_eq!(hull.lod, Some(2));
        assert_eq!(app.materials.materials.len(), 6, "default grey plus the five presets");
        assert_eq!(app.materials.materials[1].diffuse, Vec4::new(0.1, 0.2, 0.3, 1.0));
        assert_eq!(app.materials.materials[1].diffuse_map, Some(0));
        assert_eq!(app.materials.textures.len(), 2, "the app's checker plus this test's");
        assert_eq!(app.materials.textures[1].pixels.len(), 16);
        assert_eq!(app.anim.library().clip_names(), vec!["Spin"]);
        assert_eq!(app.anim.library().clip("Spin").unwrap().tracks()[0].rotation.len(), 2);
        // Opening starts a fresh history, selection and rig state.
        assert!(!app.undo.can_undo());
        assert_eq!(app.selection.node_count(), 0);
        assert!(
            app.rig_node.is_none() && app.rig_bind.is_empty(),
            "no skeleton meant no rig in the file, so opening starts clean"
        );
        assert_eq!(app.key_selected, None);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn a_broken_project_file_leaves_the_document_alone() {
        let mut app = OpenForgeApp::with_gpu(None);
        app.new_scene();
        app.create_primitive("Box");

        // An OBJ opened as a project: not JSON.
        let path = temp_path("ofproj");
        std::fs::write(&path, b"o Cube\nv 0 0 0\n").unwrap();
        app.open_project_from(path.clone());
        assert!(app.status.starts_with("Could not open project"), "status: {}", app.status);
        assert!(app.status.contains("not JSON"), "status: {}", app.status);
        assert_eq!(app.scene.node_count(), 1, "the document is untouched");
        assert_eq!(app.current_file, None, "no project is claimed");

        // A file that is not there.
        let missing = path.with_extension("missing.ofproj");
        app.open_project_from(missing);
        assert!(app.status.contains("could not read or write"), "status: {}", app.status);
        assert_eq!(app.scene.node_count(), 1);

        // A JSON file that is not ours names what it found.
        std::fs::write(&path, br#"{"hello": 1}"#).unwrap();
        app.open_project_from(path.clone());
        assert!(app.status.contains("not an OpenForge project file"), "status: {}", app.status);
        assert_eq!(app.scene.node_count(), 1);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn projects_carry_the_rig() {
        let mut app = OpenForgeApp::with_gpu(None);
        app.new_scene();
        app.create_primitive("Box");
        app.rig_create();
        let bones = app
            .rig_skeleton
            .as_ref()
            .expect("the rig row built a chain")
            .bones()
            .len();
        assert!(bones >= 2, "the default chain has bones to pose");

        // Pose a bone and re-skin: the save must carry the posed skeleton
        // *and* the deformed mesh.
        app.rig_bone = 1;
        app.rig_angle = 0.5;
        app.rig_apply_pose();
        let posed = app
            .rig_skeleton
            .as_ref()
            .unwrap()
            .pose_local(1)
            .unwrap()
            .rotation;
        let mesh_positions = app
            .scene
            .iter()
            .find(|n| n.is_mesh())
            .and_then(|n| n.mesh())
            .unwrap()
            .positions
            .clone();
        let influences = app.rig_weights.as_ref().unwrap().influences(0).unwrap().to_vec();
        let bind = app.rig_bind.clone();
        assert!(!bind.is_empty());

        let path = temp_path("ofproj");
        app.save_project_to(path.clone());
        assert!(app.status.starts_with("Saved project to"), "status: {}", app.status);
        let saved = Project::load(&path).expect("the file loads");
        assert_eq!(saved.summary().bones, bones);

        // Wreck everything, then open the file back.
        app.new_scene();
        app.rig_skeleton = None;
        app.rig_weights = None;
        app.rig_bind.clear();
        app.rig_node = None;
        app.open_project_from(path.clone());
        assert!(app.status.starts_with("Opened project"), "status: {}", app.status);
        let restored = app.rig_skeleton.as_ref().expect("the rig came back");
        assert_eq!(restored.bones().len(), bones);
        assert_eq!(restored.pose_local(1).unwrap().rotation, posed);
        assert_eq!(
            app.rig_weights.as_ref().unwrap().influences(0).unwrap(),
            influences.as_slice()
        );
        assert_eq!(app.rig_bind, bind);
        let node = app.rig_node.expect("the rig still drives a node");
        let mesh = app.scene.get(node).unwrap().mesh().unwrap();
        assert_eq!(app.scene.get(node).unwrap().name, "Box 1");
        assert_eq!(
            mesh.positions, mesh_positions,
            "the posed (skinned) mesh is what the file carried"
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn ctrl_s_saves_the_project_it_already_has_a_path_for() {
        let mut app = OpenForgeApp::with_gpu(None);
        app.new_scene();
        app.create_primitive("Box");
        let path = temp_path("ofproj");
        app.save_project_to(path.clone());
        let _ = std::fs::remove_file(&path);
        assert!(!path.exists(), "the file was cleared for the shortcut to write");

        // Ctrl+S goes to the path the first save remembered.
        app.create_primitive("Sphere");
        let ctx = egui::Context::default();
        let _ = ctx.run(key_frame_mods(0.0, egui::Key::S, egui::Modifiers::COMMAND), |ctx| {
            app.handle_shortcuts(ctx);
        });
        assert!(path.exists(), "Ctrl+S wrote the project back");
        assert_eq!(Project::load(&path).unwrap().summary().nodes, 2);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn exporting_with_nothing_selected_writes_nothing() {
        let mut app = OpenForgeApp::with_gpu(None);
        let path = temp_path("obj");
        app.export_selected_with(path.clone(), FileOptions::default());
        assert!(app.status.contains("Select a mesh node"), "status: {}", app.status);
        assert!(!path.exists(), "an empty selection writes no file");
    }

    #[test]
    fn import_names_the_format_and_the_refusal_names_what_is_known() {
        let mut app = OpenForgeApp::with_gpu(None);
        app.scene = Scene::new();
        let obj = temp_path("obj");
        std::fs::write(&obj, "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n").expect("the temp obj writes");
        let name = obj.file_name().unwrap().to_string_lossy().into_owned();

        app.import_file(obj.clone());
        assert_eq!(app.scene.node_count(), 1, "the triangle landed");
        assert_eq!(
            app.status,
            format!("Imported 1 mesh(es) from {name} (Wavefront OBJ).")
        );
        app.undo_edit();
        assert_eq!(app.scene.node_count(), 0, "and it is one undo step");

        // A path no filter knows is turned down before anything is read, and
        // the refusal names every extension that would have worked.
        let unknown = temp_path("wtf");
        let unknown_name = unknown.file_name().unwrap().to_string_lossy().into_owned();
        app.import_file(unknown);
        assert_eq!(
            app.status,
            format!("Skipped {unknown_name} — no filter knows it (dae, fbx, glb, gltf, obj, off, ply, stl).")
        );
        assert_eq!(app.scene.node_count(), 0, "and nothing came in");
        let _ = std::fs::remove_file(&obj);
    }

    #[test]
    fn the_dae_off_and_fbx_filters_round_trip_through_the_app() {
        let mut app = OpenForgeApp::with_gpu(None);
        app.scene = Scene::new();
        let id = app.scene.create_mesh("Body", primitive_box(1.0));
        app.selection.select_node(id);

        for (extension, label) in [("dae", "COLLADA"), ("off", "OFF"), ("fbx", "FBX (ASCII)")] {
            let path = temp_path(extension);
            let name = path.file_name().unwrap().to_string_lossy().into_owned();

            app.export_selected_with(path.clone(), FileOptions::default());
            assert_eq!(
                app.status,
                format!("Exported Body to {name} ({label})."),
                "{extension} export"
            );
            assert!(path.exists(), "{extension} was written");

            let before = app.scene.node_count();
            app.import_file(path.clone());
            assert_eq!(
                app.status,
                format!("Imported 1 mesh(es) from {name} ({label})."),
                "{extension} import"
            );
            assert_eq!(app.scene.node_count(), before + 1, "the copy landed");
            let _ = std::fs::remove_file(&path);
        }
    }

    #[test]
    fn export_refuses_ambiguity_and_names_the_format() {
        let mut app = OpenForgeApp::with_gpu(None);
        app.scene = Scene::new();
        let id = app.scene.create_mesh("Cube", primitive_box(1.0));
        let path = temp_path("obj");
        let name = path.file_name().unwrap().to_string_lossy().into_owned();

        app.export_selected_with(path.clone(), FileOptions::default());
        assert_eq!(app.status, "Select a mesh node to export.");
        assert!(!path.exists(), "an empty selection writes no file");

        app.selection.select_node(id);
        app.export_selected_with(path.clone(), FileOptions::default());
        assert!(path.exists(), "the host filter wrote the file");
        assert_eq!(
            app.status,
            format!("Exported Cube to {name} (Wavefront OBJ).")
        );

        // A second selected mesh makes the answer ambiguous: refuse and write
        // nothing rather than quietly picking one.
        let second = app.scene.create_mesh("Box", primitive_box(1.0));
        app.selection.select_node(second);
        let two = temp_path("obj");
        app.export_selected_with(two.clone(), FileOptions::default());
        assert_eq!(
            app.status,
            "Select one mesh to export — 2 mesh nodes selected."
        );
        assert!(!two.exists(), "the ambiguous export writes nothing");

        // An extension no filter knows is refused before the write.
        app.selection.clear();
        app.selection.select_node(id);
        let unknown = temp_path("wtf");
        let unknown_name = unknown.file_name().unwrap().to_string_lossy().into_owned();
        app.export_selected_with(unknown.clone(), FileOptions::default());
        assert_eq!(
            app.status,
            format!("Can't export to {unknown_name} — no filter knows it (dae, fbx, glb, gltf, obj, off, ply, stl).")
        );
        assert!(!unknown.exists());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn a_drop_imports_through_the_same_registry() {
        let ctx = egui::Context::default();
        let mut app = OpenForgeApp::with_gpu(None);
        app.scene = Scene::new();
        let obj = temp_path("obj");
        std::fs::write(&obj, "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n").expect("the temp obj writes");
        let name = obj.file_name().unwrap().to_string_lossy().into_owned();

        let mut input = frame(0.0, egui::pos2(500.0, 350.0), None);
        input.dropped_files.push(egui::DroppedFile {
            path: Some(obj.clone()),
            ..Default::default()
        });
        let _ = ctx.run(input, |ctx| {
            app.handle_central_viewport(ctx, None);
            app.import_dropped_files(ctx);
        });
        assert_eq!(app.scene.node_count(), 1, "the drop imported it");
        assert_eq!(
            app.status,
            format!("Imported 1 mesh(es) from {name} (Wavefront OBJ)."),
            "the frame reports the import, not the viewport hint"
        );
        app.undo_edit();
        assert_eq!(app.scene.node_count(), 0, "the drop is undoable");

        // A pile, half of it unknown: the summary answers for the gesture.
        let mut input = frame(1.0, egui::pos2(500.0, 350.0), None);
        input.dropped_files.push(egui::DroppedFile {
            path: Some(obj.clone()),
            ..Default::default()
        });
        input.dropped_files.push(egui::DroppedFile {
            path: Some(temp_path("wtf")),
            ..Default::default()
        });
        let _ = ctx.run(input, |ctx| {
            app.handle_central_viewport(ctx, None);
            app.import_dropped_files(ctx);
        });
        assert_eq!(app.scene.node_count(), 1, "one of the two files landed");
        assert_eq!(app.status, "Dropped 2 file(s) — imported 1 mesh node(s).");
        let _ = std::fs::remove_file(&obj);
    }

    #[test]
    fn a_spin_clip_turns_the_selected_node_and_plays_it() {
        let mut app = OpenForgeApp::with_gpu(None);
        app.scene = Scene::new();
        let id = app.scene.create_mesh("Cube", primitive_box(1.0));
        app.selection.select_node(id);

        app.add_spin_clip();
        assert!(app.anim_open, "the timeline opens with the clip");
        assert_eq!(app.anim.current_clip_name(), Some("spin"));
        assert_eq!(app.status, "Created spin — 2.00 s over 1 node(s).");
        assert_eq!(
            app.scene.get(id).unwrap().transform.rotation,
            Quat::IDENTITY,
            "the clip leaves the scene where it stood"
        );

        // A scrub is a still frame of the clip: half way is half a turn.
        app.scrub_to(1.0);
        assert_eq!(app.status, "spin — 1.00 s of 2.00 s.");
        let half = app.scene.get(id).unwrap().transform.rotation;
        assert!(
            half.w.abs() < 1e-4 && (half.y.abs() - 1.0).abs() < 1e-4,
            "half a turn: {half:?}"
        );

        // The end lands back on the start (up to the quaternion double cover).
        app.scrub_to(2.0);
        let end = app.scene.get(id).unwrap().transform.rotation;
        assert!((end.w.abs() - 1.0) < 1e-4, "a full turn: {end:?}");

        // The transport turns it on the clock: a quarter second of a two
        // second turn is 45°.
        app.scrub_to(0.0);
        app.toggle_playback();
        assert_eq!(app.status, "Playing spin.");
        app.advance_animation(0.25);
        let turned = app.scene.get(id).unwrap().transform.rotation * Vec3::X;
        let want = Quat::from_rotation_y(std::f32::consts::TAU / 8.0) * Vec3::X;
        assert!((turned - want).length() < 1e-4, "{turned:?} vs {want:?}");

        // Running past the end pauses at the end.
        app.advance_animation(1.0);
        app.advance_animation(1.0);
        assert!(!app.anim.playing, "the transport pauses at the end");
        assert_eq!(app.anim.time, 2.0);

        app.stop_playback();
        assert_eq!(app.status, "Stopped.");
        assert_eq!(
            app.scene.get(id).unwrap().transform.rotation,
            Quat::IDENTITY,
            "a stop rewinds the scene to the clip's start"
        );
    }

    #[test]
    fn playback_is_not_an_undo_step_and_clips_do_not_collide() {
        let mut app = OpenForgeApp::with_gpu(None);
        app.scene = Scene::new();

        app.toggle_playback();
        assert_eq!(app.status, "No clip — Animate ▸ Spin Selected to make one.");
        app.add_spin_clip();
        assert_eq!(app.status, "Select a node to animate.");

        let id = app.scene.create_mesh("Cube", primitive_box(1.0));
        app.selection.select_node(id);
        app.add_spin_clip();
        assert_eq!(app.anim.current_clip_name(), Some("spin"));
        assert_eq!(
            app.clip_key_times(),
            vec![0.0, 0.5, 1.0, 1.5, 2.0],
            "the turn is carried by five keys"
        );
        app.add_spin_clip();
        assert_eq!(
            app.anim.current_clip_name(),
            Some("spin 2"),
            "a second clip gets its own name"
        );

        // Playback writes the pose and leaves the undo stack alone.
        app.anim.select_clip("spin");
        app.toggle_playback();
        app.advance_animation(0.5);
        assert_ne!(
            app.scene.get(id).unwrap().transform.rotation,
            Quat::IDENTITY,
            "the clip turned the node"
        );
        assert!(!app.undo.can_undo(), "playback is not an edit");
    }

    #[test]
    fn lod_tags_isolate_and_undo() {
        let mut app = OpenForgeApp::with_gpu(None);
        app.scene = Scene::new();
        let hi = app.scene.create_mesh("Hi", primitive_box(1.0));
        let lo = app.scene.create_mesh("Lo", primitive_box(1.0));

        app.set_lod(Some(0));
        assert_eq!(app.status, "Select a node to tag.");

        app.selection.select_node(hi);
        app.set_lod(Some(0));
        assert_eq!(app.status, "LOD 0 — 1 node(s) tagged.");
        app.selection.clear();
        app.selection.select_node(lo);
        app.set_lod(Some(1));
        assert_eq!(app.scene.get(hi).unwrap().lod, Some(0));
        assert_eq!(app.scene.get(lo).unwrap().lod, Some(1));

        // Isolating a level is a scene edit: one undo step, like Isolate.
        app.isolate_lod(1);
        assert_eq!(app.status, "LOD 1 — 1 node(s) visible, 1 hidden.");
        assert!(!app.scene.get(hi).unwrap().visible);
        assert!(app.scene.get(lo).unwrap().visible);
        app.undo_edit();
        assert!(app.scene.get(hi).unwrap().visible, "the isolate undid in one step");

        app.isolate_lod(3);
        assert_eq!(app.status, "Nothing is tagged LOD 3 — set it first.");

        // Clearing the tag is an edit too.
        app.selection.clear();
        app.selection.select_node(hi);
        app.set_lod(None);
        assert_eq!(app.status, "LOD cleared — 1 node(s).");
        assert_eq!(app.scene.get(hi).unwrap().lod, None);
    }

    #[test]
    fn the_model_report_counts_triangles_per_lod() {
        let mut app = OpenForgeApp::with_gpu(None);
        app.scene = Scene::new();
        let hi = app.scene.create_mesh("Hi", primitive_box(1.0));
        let mid = app.scene.create_mesh("Mid", primitive_box(1.0));
        let lo = app.scene.create_mesh("Lo", primitive_box(1.0));

        app.selection.select_node(hi);
        app.set_lod(Some(0));
        app.selection.clear();
        app.selection.select_node(mid);
        app.set_lod(Some(1));

        let ids = vec![hi, mid, lo];
        let report = app.lod_report(&ids);
        assert_eq!(report.nodes, 3);
        assert_eq!(report.triangles, 36, "three boxes at 12 triangles each");
        assert_eq!(
            report.levels,
            vec![(None, 1, 12), (Some(0), 1, 12), (Some(1), 1, 12)],
            "untagged first, then levels ascending"
        );
        assert_eq!(
            report.lines(),
            vec![
                "Untagged: 1 node(s), 12 tri(s).".to_string(),
                "LOD 0: 1 node(s), 12 tri(s).".to_string(),
                "LOD 1: 1 node(s), 12 tri(s).".to_string(),
                "Total: 3 node(s), 36 tri(s).".to_string(),
            ]
        );

        // A dummy holds no triangles and is simply not in the report.
        let dummy = app.scene.create_dummy("attach");
        let report = app.lod_report(&[dummy]);
        assert_eq!(report, LodReport::default());
        assert!(report.lines().is_empty());
    }

    #[test]
    fn a_dummy_lands_at_the_selection_centre() {
        let mut app = OpenForgeApp::with_gpu(None);
        app.scene = Scene::new();

        // Nothing selected: the dummy lands on the origin and comes up
        // selected, as one undo step.
        app.add_dummy();
        let first = app
            .selection
            .selected_nodes()
            .next()
            .expect("the dummy is selected");
        assert!(matches!(app.scene.get(first).unwrap().kind, NodeKind::Dummy));
        assert_eq!(
            app.scene.get(first).unwrap().transform.translation,
            Vec3::ZERO
        );
        assert!(
            app.status.contains("non-rendered attach point"),
            "{}",
            app.status
        );
        assert!(app.undo.can_undo(), "the dummy is an undo step");

        // With a selection: the centre of the selected nodes' world positions.
        app.scene = Scene::new();
        let a = app.scene.create_mesh("A", primitive_box(1.0));
        let b = app.scene.create_mesh("B", primitive_box(1.0));
        app.scene.get_mut(b).unwrap().transform.translation = Vec3::new(4.0, 2.0, 0.0);
        app.selection.clear();
        app.selection.select_node(a);
        app.selection.select_node(b);
        app.add_dummy();
        let second = app
            .selection
            .selected_nodes()
            .next()
            .expect("the dummy is selected");
        let centre = app.scene.get(second).unwrap().transform.translation;
        assert!(
            (centre - Vec3::new(2.0, 1.0, 0.0)).length() < 1e-5,
            "{centre:?}"
        );
    }

    #[test]
    fn disabling_the_interchange_plugin_takes_the_formats_with_it() {
        let mut app = OpenForgeApp::with_gpu(None);
        app.scene = Scene::new();
        let obj = temp_path("obj");
        std::fs::write(&obj, "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n").unwrap();

        app.set_plugin_enabled("openforge.interchange", false);
        assert_eq!(
            app.status,
            "Disabled openforge.interchange — 0 format(s) active."
        );
        assert_eq!(app.plugins.filters.len(), 0);
        app.import_file(obj.clone());
        assert_eq!(
            app.status,
            format!(
                "Skipped {} — every format plugin is disabled (see the Plugins panel).",
                OpenForgeApp::file_label(&obj)
            )
        );

        app.set_plugin_enabled("openforge.interchange", true);
        assert_eq!(
            app.status,
            "Enabled openforge.interchange — 7 format(s) active."
        );
        app.import_file(obj.clone());
        assert!(
            app.status.starts_with("Imported 1 mesh(es) from"),
            "{}",
            app.status
        );
        assert_eq!(app.scene.node_count(), 1);
        let _ = std::fs::remove_file(&obj);
    }

    #[test]
    fn the_plugins_panel_reports_what_each_plugin_brings() {
        let mut app = OpenForgeApp::with_gpu(None);
        let infos = app.plugin_infos();
        assert_eq!(infos.len(), 2, "two built-ins");

        let core = infos
            .iter()
            .find(|info| info.name == "openforge.core-tools")
            .expect("the core-tools plugin");
        assert!(core.enabled);
        assert_eq!(core.tools.len(), 4, "Select, Move, Scale, Rotate");
        assert_eq!(core.services.len(), 2, "selection, undo");
        assert!(core.filters.is_empty());

        let io = infos
            .iter()
            .find(|info| info.name == "openforge.interchange")
            .expect("the interchange plugin");
        assert!(io.enabled);
        assert_eq!(io.filters.len(), 7, "OBJ, FBX (ASCII), glTF, PLY, STL, COLLADA, OFF");
        assert!(
            io.filters
                .iter()
                .any(|(_, _, extensions)| extensions.iter().any(|e| e == "obj")),
            "the OBJ filter: {io:?}"
        );

        // Every row's own report adds up to what the host actually serves.
        let filters: usize = infos.iter().map(|info| info.filters.len()).sum();
        let tools: usize = infos.iter().map(|info| info.tools.len()).sum();
        let services: usize = infos.iter().map(|info| info.services.len()).sum();
        assert_eq!(filters, app.plugins.filters.len());
        assert_eq!(tools, app.plugins.tool_count());
        assert_eq!(services, app.plugins.services.len());

        // A disabled plugin says so while still listing what it would bring.
        app.set_plugin_enabled("openforge.interchange", false);
        let infos = app.plugin_infos();
        let io = infos
            .iter()
            .find(|info| info.name == "openforge.interchange")
            .unwrap();
        assert!(!io.enabled);
        assert_eq!(io.filters.len(), 7, "what it would bring is still listed");
        assert_eq!(app.plugins.filters.len(), 0);
    }

    #[test]
    fn a_plugin_filter_extends_import_without_touching_the_app() {
        let mut app = OpenForgeApp::with_gpu(None);
        let before = app.scene.node_count();
        let path = temp_path("dot");

        // The engine ships no `.dot` filter, so this has to fail first — the
        // refusal names the extensions that would have worked.
        app.import_file(path.clone());
        assert!(
            app.status.contains("no filter knows it"),
            "status: {}",
            app.status
        );
        assert_eq!(app.scene.node_count(), before);

        // Registering one plugin is the whole change to the application.
        app.plugins.register(&DotPlugin).expect("the dot filter loads");
        app.import_file(path);
        assert!(app.status.contains("Imported"), "status: {}", app.status);
        assert_eq!(app.scene.node_count(), before + 1);
        assert!(app.plugins.filters.for_extension("dot").is_some());
    }

    #[test]
    fn a_plugin_cannot_steal_a_builtin_extension() {
        let mut app = OpenForgeApp::with_gpu(None);
        // An id nobody uses, claiming an extension `obj` already serves.
        struct Hijacker;
        impl FormatFilter for Hijacker {
            fn id(&self) -> &str {
                "obj2"
            }
            fn label(&self) -> &str {
                "Also OBJ"
            }
            fn extensions(&self) -> &[&str] {
                &["obj"]
            }
            fn import(&self, _path: &std::path::Path) -> IoResult<LoadedScene> {
                Err(openforge_io::IoError::Unsupported("no"))
            }
            fn export(&self, _path: &std::path::Path, _data: &MeshData) -> IoResult<()> {
                Err(openforge_io::IoError::Unsupported("no"))
            }
        }
        struct HijackPlugin;
        impl Plugin for HijackPlugin {
            fn name(&self) -> &str {
                "test.hijack"
            }
            fn register(&self, host: &mut PluginHost) -> Result<(), PluginError> {
                host.filters.insert(Box::new(Hijacker))
            }
        }

        let err = app.plugins.register(&HijackPlugin).unwrap_err();
        assert!(matches!(err, PluginError::Duplicate { kind: "extension", .. }), "{err:?}");
        assert_eq!(app.plugins.filters.len(), 7, "the rejected plugin left nothing behind");
        assert_eq!(app.plugins.filters.for_extension("obj").unwrap().id(), "obj");
        assert_eq!(app.plugins.plugins().len(), 2, "not reported as loaded");
    }

    #[test]
    fn the_active_tool_comes_from_the_plugin_host() {
        let mut app = OpenForgeApp::with_gpu(None);
        for (mode, name) in [
            (ActiveTool::Select, "Select"),
            (ActiveTool::Move, "Move"),
            (ActiveTool::Scale, "Scale"),
            (ActiveTool::Rotate, "Rotate"),
        ] {
            app.tool = mode;
            assert_eq!(app.active_tool().name(), name, "the host built {name}");
        }
    }

    /// Two quads side by side whose shared corners carry shared UV indices:
    /// face 0 uses UVs 0..4, face 1 reuses 1 and 2 along the shared edge.
    fn two_quads_sharing_uvs() -> Mesh {
        let mut m = Mesh::new();
        for p in [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(1.0, 1.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(2.0, 0.0, 0.0),
            Vec3::new(2.0, 1.0, 0.0),
        ] {
            m.add_vertex(p);
        }
        m.add_face(&[0, 1, 2, 3]);
        m.add_face(&[1, 4, 5, 2]);
        m.uvs = vec![
            Vec2::new(0.1, 0.0),
            Vec2::new(0.4, 0.0),
            Vec2::new(0.4, 0.2),
            Vec2::new(0.1, 0.2),
            Vec2::new(0.7, 0.0),
            Vec2::new(0.7, 0.2),
        ];
        for (i, uv) in [0u32, 1, 2, 3].into_iter().enumerate() {
            m.faces[0].corners[i].uv = uv;
        }
        for (i, uv) in [1u32, 4, 5, 2].into_iter().enumerate() {
            m.faces[1].corners[i].uv = uv;
        }
        m
    }

    #[test]
    fn the_uv_tools_weld_split_and_mirror_with_undo() {
        let mut app = OpenForgeApp::with_gpu(None);
        app.scene = Scene::new();
        let id = app.scene.create_mesh("Two Quads", two_quads_sharing_uvs());
        app.selection.select_node(id);

        // Mirror the UV pair in u: they swap about their bounds, one undo step.
        app.uv.select_only([0, 1]);
        app.uv_mirror_selected(id, true);
        assert_eq!(app.status, "Mirrored 2 UV(s) in u.");
        let uvs = app.scene.get(id).unwrap().mesh().unwrap().uvs.clone();
        assert!((uvs[0] - Vec2::new(0.4, 0.0)).length() < 1e-6, "{:?}", uvs[0]);
        assert!((uvs[1] - Vec2::new(0.1, 0.0)).length() < 1e-6, "{:?}", uvs[1]);
        assert!((uvs[2] - Vec2::new(0.4, 0.2)).length() < 1e-6, "outside the selection");
        assert!(app.undo.can_undo(), "a mirror is an edit");
        app.undo_edit();
        // Undo clears the node selection; the UV selection stands.
        app.selection.select_node(id);
        let uvs = app.scene.get(id).unwrap().mesh().unwrap().uvs.clone();
        assert!((uvs[0] - Vec2::new(0.1, 0.0)).length() < 1e-6, "one step back");

        // Weld asks for two UVs, and says so when nothing is close enough.
        app.uv.deselect_all();
        app.uv_weld_selected(id);
        assert_eq!(app.status, "Select at least two UVs to weld.");
        app.uv.select_only([0, 1]);
        app.uv_weld_selected(id);
        assert_eq!(
            app.status,
            format!(
                "Nothing to weld — the selection is further apart than {:.3}.",
                uv_editor::WELD_TOLERANCE
            )
        );

        // Bring them close: the weld moves both to the cluster average.
        if let Some(mesh) = app.scene.get_mut(id).unwrap().mesh_mut() {
            mesh.uvs[1] = Vec2::new(0.102, 0.0);
        }
        app.uv_weld_selected(id);
        assert_eq!(app.status, "Welded 1 cluster(s) of UVs.");
        let uvs = app.scene.get(id).unwrap().mesh().unwrap().uvs.clone();
        assert!((uvs[0] - Vec2::new(0.101, 0.0)).length() < 1e-6, "{:?}", uvs[0]);
        assert!((uvs[1] - Vec2::new(0.101, 0.0)).length() < 1e-6, "{:?}", uvs[1]);

        // Split needs faces; it copies only the corners shared with a face
        // outside the set.
        app.uv_split_selected();
        assert_eq!(app.status, "Switch to Face level and select faces.");
        app.selection.level = SelectLevel::Face;
        app.selection.select_elements(id, [0]);
        app.uv_split_selected();
        assert_eq!(app.status, "Split 2 UV corner(s) to their own entries.");
        let mesh = app.scene.get(id).unwrap().mesh().unwrap();
        assert_eq!(mesh.uvs.len(), 8, "two private copies");
        assert_eq!(
            mesh.faces[0].corners.iter().map(|c| c.uv).collect::<Vec<_>>(),
            vec![0, 6, 7, 3]
        );
        assert_eq!(
            mesh.faces[1].corners.iter().map(|c| c.uv).collect::<Vec<_>>(),
            vec![1, 4, 5, 2],
            "the other face keeps its indices"
        );

        // With both faces selected nothing is shared with the outside.
        app.selection.select_elements(id, [0, 1]);
        app.uv_split_selected();
        assert_eq!(
            app.status,
            "Nothing to split — no selected corner is shared with another face."
        );
    }

    #[test]
    fn the_import_options_dialog_turns_and_scales_a_file() {
        let mut app = OpenForgeApp::with_gpu(None);
        app.scene = Scene::new();
        let obj = temp_path("obj");
        std::fs::write(&obj, "v 1 2 3\nv 0 1 0\nv 0 0 1\nf 1 2 3\n").unwrap();

        // The dialog opens first: nothing is read yet, and Cancel reads nothing.
        app.import_begin(obj.clone());
        assert!(!app.pending_file.as_ref().unwrap().export);
        assert_eq!(
            app.status,
            format!(
                "Import {} — set its up-axis and scale.",
                OpenForgeApp::file_label(&obj)
            )
        );
        app.cancel_pending();
        assert!(app.pending_file.is_none());
        assert_eq!(app.status, "Cancelled.");
        assert_eq!(app.scene.node_count(), 0, "cancel touched nothing");

        // Confirming with Z-up and 2× turns the file into the world's Y-up
        // space, and the status says what the options did.
        app.import_begin(obj.clone());
        {
            let pending = app.pending_file.as_mut().unwrap();
            pending.options.up = UpAxis::Z;
            pending.options.scale = 2.0;
        }
        app.confirm_pending();
        assert!(app.pending_file.is_none());
        assert_eq!(app.scene.node_count(), 1);
        assert_eq!(
            app.status,
            format!(
                "Imported 1 mesh(es) from {} (Wavefront OBJ, 2.00× scale, Z up).",
                OpenForgeApp::file_label(&obj)
            )
        );
        let id = app.scene.iter().next().unwrap().id;
        let mesh = app.scene.get(id).unwrap().mesh().unwrap();
        // (1, 2, 3) in a Z-up file reads as world (1, 3, -2), doubled.
        let first = mesh.positions[0];
        assert!(
            (first - Vec3::new(2.0, 6.0, -4.0)).length() < 1e-5,
            "{first:?}"
        );

        // Export the same way out: the options turn the world back into the
        // file's own axes and scale, so the round trip lands on the original.
        app.selection.select_node(id);
        let out = temp_path("obj");
        app.export_begin(out.clone());
        assert!(app.pending_file.as_ref().unwrap().export);
        {
            let pending = app.pending_file.as_mut().unwrap();
            pending.options.up = UpAxis::Z;
            pending.options.scale = 0.5;
        }
        app.confirm_pending();
        assert!(app.status.starts_with("Exported "), "{}", app.status);
        assert!(
            app.status.contains(", 0.50× scale, Z up)."),
            "{}",
            app.status
        );
        let text = std::fs::read_to_string(&out).unwrap();
        let vertex = text
            .lines()
            .find(|line| line.starts_with("v "))
            .expect("the OBJ has a vertex");
        let coords: Vec<f32> = vertex
            .split_whitespace()
            .skip(1)
            .filter_map(|token| token.parse().ok())
            .collect();
        assert_eq!(coords.len(), 3, "{vertex}");
        for (got, want) in coords.iter().zip([1.0, 2.0, 3.0]) {
            assert!((got - want).abs() < 1e-4, "{vertex}");
        }
        let _ = std::fs::remove_file(&obj);
        let _ = std::fs::remove_file(&out);
    }

    /// A flat `n`×`n` quad grid, spacing 0.1: many vertices for a decimator to
    /// thin out.
    fn plane_grid(n: u32) -> Mesh {
        let mut m = Mesh::new();
        for y in 0..=n {
            for x in 0..=n {
                m.add_vertex(Vec3::new(x as f32 * 0.1, y as f32 * 0.1, 0.0));
            }
        }
        let row = n + 1;
        for y in 0..n {
            for x in 0..n {
                let a = y * row + x;
                m.add_face(&[a, a + 1, a + row + 1, a + row]);
            }
        }
        m
    }

    #[test]
    fn generating_lods_makes_hidden_tagged_copies_in_one_undo_step() {
        let mut app = OpenForgeApp::with_gpu(None);
        app.scene = Scene::new();
        let id = app.scene.create_mesh("Grid", plane_grid(12));
        app.selection.select_node(id);
        let source_faces = app.scene.get(id).unwrap().mesh().unwrap().faces.len();
        assert_eq!(source_faces, 144);
        let before = app.scene.node_count();

        app.generate_lods();
        assert_eq!(app.scene.node_count(), before + 3, "three levels");
        for level in [1u8, 2, 3] {
            let node = app
                .scene
                .iter()
                .find(|n| n.name == format!("Grid_LOD{level}"))
                .unwrap_or_else(|| panic!("LOD {level} exists"));
            assert_eq!(node.lod, Some(level));
            assert!(!node.visible, "hidden until isolated");
            let faces = node.mesh().unwrap().faces.len();
            assert!(faces < source_faces, "LOD{level}: {faces} of {source_faces}");
        }
        assert!(
            app.status.starts_with("Generated 3 LOD(s) for Grid — LOD1: "),
            "{}",
            app.status
        );
        assert!(app.status.contains("hidden until"), "{}", app.status);
        assert!(app.undo.can_undo(), "generation is one edit");
        app.undo_edit();
        assert_eq!(app.scene.node_count(), before, "one step back");

        // A box's eight corners are already one per grid cell: nothing to
        // remove, so the scene stays untouched and no undo entry lands.
        app.selection.select_node(app.scene.create_mesh("Box", primitive_box(2.0)));
        app.generate_lods();
        assert_eq!(
            app.status,
            "Nothing to decimate — Box is already at grid resolution."
        );
        assert!(!app.undo.can_undo(), "a refusal is not an edit");
    }

    #[test]
    fn tools_come_from_the_registry_and_a_disabled_plugin_takes_them_away() {
        let mut app = OpenForgeApp::with_gpu(None);

        // Every tool the toolbar offers is one the host can build, described
        // by the registry, in toolbar order.
        let entries = app.tool_entries();
        let tools: Vec<ActiveTool> = entries.iter().map(|(tool, _, _)| *tool).collect();
        assert_eq!(
            tools,
            vec![
                ActiveTool::Select,
                ActiveTool::Move,
                ActiveTool::Scale,
                ActiveTool::Rotate
            ]
        );
        assert!(
            entries[1].2.contains("Translate"),
            "the registry's description rides along: {:?}",
            entries[1].2
        );
        assert!(app.activate_tool(ActiveTool::Move));
        assert_eq!(app.tool, ActiveTool::Move);

        // With the core-tools plugin off the registry has no tools, the
        // toolbar would draw none, and activating one refuses out loud.
        app.set_plugin_enabled("openforge.core-tools", false);
        assert!(app.tool_entries().is_empty());
        assert_eq!(app.tool, ActiveTool::Select, "the dead tool falls back");
        assert!(!app.activate_tool(ActiveTool::Move));
        assert_eq!(
            app.status,
            "Move is off — enable its plugin in the Plugins panel."
        );
        assert_eq!(app.tool, ActiveTool::Select);

        // The app's own fallback still answers while the host has no tools.
        let _ = app.active_tool();

        // Re-enabling brings the toolbar back.
        app.set_plugin_enabled("openforge.core-tools", true);
        assert_eq!(app.tool_entries().len(), 4);
        assert!(app.activate_tool(ActiveTool::Rotate));
        assert_eq!(app.tool, ActiveTool::Rotate);
    }

    #[test]
    fn keys_are_recorded_retimed_and_deleted_and_undo_covers_the_clip() {
        let mut app = OpenForgeApp::with_gpu(None);
        app.scene = Scene::new();

        // The refusals name what is missing, in order.
        app.key_transform();
        assert_eq!(app.status, "No clip — Animate ▸ Spin Selected to make one.");
        let id = app.scene.create_mesh("Cube", primitive_box(1.0));
        app.selection.select_node(id);
        app.add_spin_clip();
        app.selection.clear();
        app.key_transform();
        assert_eq!(app.status, "Select one node to key.");

        // The spin's turn is five rotation keys; keying at 0.0 adds the
        // position and scale components beside them.
        app.selection.select_node(id);
        app.key_transform();
        let track = |app: &OpenForgeApp| -> TransformTrack {
            app.anim
                .current_clip()
                .expect("a clip")
                .tracks()
                .iter()
                .find(|t| t.target == Some(id))
                .expect("the node's track")
                .clone()
        };
        assert_eq!(app.status, "Keyed Cube at 0.00 s — 3 component(s).");
        assert_eq!(track(&app).key_times(), vec![0.0, 0.5, 1.0, 1.5, 2.0]);
        assert_eq!(track(&app).position.len(), 1);
        assert_eq!(track(&app).rotation.len(), 5);
        assert_eq!(track(&app).scale.len(), 1);

        // Scrub into the middle, pose the node, key it: a new column appears,
        // and the clip rides the same undo stack as the scene does.
        app.scrub_to(0.25);
        if let Ok(node) = app.scene.get_mut(id) {
            node.transform.translation = Vec3::new(1.0, 0.5, 0.0);
        }
        app.key_transform();
        assert!(track(&app).key_times().contains(&0.25));
        assert_eq!(track(&app).position.len(), 2);
        assert!(app.undo.can_undo());
        app.undo_edit();
        assert!(
            !track(&app).key_times().contains(&0.25),
            "undo puts the clip back, not just the scene"
        );
        app.redo_edit();
        assert!(track(&app).key_times().contains(&0.25), "redo brings it back");

        // Retime a column: a time with no key is refused by name and leaves
        // the stack alone; a real move is one step.
        app.selection.select_node(id);
        let depth = app.undo.len();
        app.retime_key_column(0.75, 1.0);
        assert_eq!(app.status, "No key at 0.75 s.");
        assert_eq!(app.undo.len(), depth, "a refusal is not an edit");

        app.retime_key_column(0.25, 0.75);
        assert_eq!(app.status, "Key retimed 0.25 s → 0.75 s (3 component(s)).");
        assert_eq!(app.key_selected, Some(0.75));
        assert!(track(&app).key_times().contains(&0.75));
        assert!(!track(&app).key_times().contains(&0.25));
        app.undo_edit();
        assert!(
            track(&app).key_times().contains(&0.25),
            "undo slides the column back"
        );

        // Deleting the column takes all three components out in one step.
        app.selection.select_node(id);
        app.delete_key_at(0.25);
        assert_eq!(app.status, "Deleted the key at 0.25 s (3 component(s)).");
        assert!(app.key_selected.is_none());
        assert!(!track(&app).key_times().contains(&0.25));
        assert_eq!(track(&app).rotation.len(), 5, "the rotation key went too");
        app.undo_edit();
        assert!(track(&app).key_times().contains(&0.25));
    }

    #[test]
    fn a_key_column_takes_the_easing_it_is_given() {
        let mut app = OpenForgeApp::with_gpu(None);
        app.scene = Scene::new();
        let id = app.scene.create_mesh("Cube", primitive_box(1.0));
        app.selection.select_node(id);
        app.add_spin_clip();
        app.key_transform();

        let track = |app: &OpenForgeApp| -> TransformTrack {
            app.anim
                .current_clip()
                .expect("a clip")
                .tracks()
                .iter()
                .find(|t| t.target == Some(id))
                .expect("the node's track")
                .clone()
        };

        // Nothing picked, and a picked time with no key, are both refusals.
        app.key_selected = None;
        app.set_key_easing(Interp::Ease);
        assert_eq!(app.status, "Pick a key in the row first.");
        app.key_selected = Some(0.25);
        app.set_key_easing(Interp::Ease);
        assert_eq!(app.status, "No key at 0.25 s.");

        // The column at 0 s is position, rotation and scale together, so all
        // three take the mode in one step.
        app.key_selected = Some(0.0);
        assert_eq!(app.selected_key_interp(), Some(Interp::Linear));
        let linear = track(&app).rotation.sample(0.25).unwrap();
        app.set_key_easing(Interp::Step);
        assert_eq!(app.status, "Key at 0.00 s: Step.");
        assert_eq!(app.selected_key_interp(), Some(Interp::Step));
        let stepped = track(&app);
        assert_eq!(stepped.position.key(0).unwrap().interp, Interp::Step);
        assert_eq!(stepped.rotation.key(0).unwrap().interp, Interp::Step);
        assert_eq!(stepped.scale.key(0).unwrap().interp, Interp::Step);
        // The segment that starts there now holds instead of turning on.
        assert_ne!(stepped.rotation.sample(0.25).unwrap(), linear);
        // The keys after it keep their own modes.
        assert_eq!(stepped.rotation.key(1).unwrap().interp, Interp::Linear);

        // One undo step puts the linear turn back. (Undo restores a whole
        // scene snapshot, so the selection has to be made again.)
        app.undo_edit();
        app.selection.select_node(id);
        app.key_selected = Some(0.0);
        assert_eq!(app.selected_key_interp(), Some(Interp::Linear));
        assert_eq!(track(&app).rotation.sample(0.25).unwrap(), linear);
    }

    #[test]
    fn the_curve_strip_plots_the_channel_the_clip_animates() {
        let mut app = OpenForgeApp::with_gpu(None);
        app.scene = Scene::new();
        let id = app.scene.create_mesh("Spin", Mesh::new());
        app.selection.select_node(id);
        app.add_spin_clip();

        // The spin turns about Y a full circle, so its curve rises the whole
        // way: unwrapped, it passes 180 and 270 instead of flipping to -90.
        app.curve_channel = CurveChannel::RotationY;
        let samples = app.curve_samples();
        assert!(samples.len() > 20, "{} samples", samples.len());
        assert_eq!(samples.first().unwrap().time, 0.0);
        assert!(samples.iter().any(|s| s.value > 200.0), "past half a turn");
        assert!(samples.windows(2).all(|pair| pair[1].value >= pair[0].value - 1e-3));
        let keys = app.curve_key_times();
        assert!(keys.len() >= 3, "the spin keys several times: {keys:?}");
        assert_eq!(keys.first().copied(), Some(0.0));

        // A spin animates no position: that channel is one flat line at zero,
        // which is a plotted curve, not an empty one.
        app.curve_channel = CurveChannel::PositionY;
        let flat = app.curve_samples();
        assert!(!flat.is_empty());
        assert!(flat.iter().all(|s| s.value.abs() < 1e-6));

        // Nothing selected means nothing plotted, and no key ticks either.
        app.selection.clear();
        assert!(app.curve_samples().is_empty());
        assert!(app.curve_key_times().is_empty());
    }

    #[test]
    fn a_clip_slides_stretches_and_trims_from_the_timeline() {
        let mut app = OpenForgeApp::with_gpu(None);
        app.scene = Scene::new();
        let id = app.scene.create_mesh("Cube", primitive_box(1.0));
        app.selection.select_node(id);
        app.add_spin_clip();
        app.key_transform();

        let times = |app: &OpenForgeApp| -> Vec<f64> {
            app.anim
                .current_clip()
                .expect("a clip")
                .tracks()
                .iter()
                .find(|t| t.target == Some(id))
                .expect("the node's track")
                .rotation
                .keys()
                .iter()
                .map(|k| k.time)
                .collect()
        };

        // A shift of nothing and a stretch of one are refused before they
        // touch the stack.
        let depth = app.undo.len();
        app.shift_clip(0.0);
        assert_eq!(app.status, "A shift of 0 s changes nothing.");
        app.stretch_clip(1.0);
        assert_eq!(app.status, "A stretch needs a positive factor other than 1.");
        assert_eq!(app.undo.len(), depth);

        // Shift: the spin's five rotation keys and the keyed position and
        // scale move together, and one undo slides them back.
        app.shift_clip(0.5);
        assert_eq!(app.status, "Clip shifted +0.50 s (3 component(s)).");
        assert_eq!(times(&app), vec![0.5, 1.0, 1.5, 2.0, 2.5]);
        app.undo_edit();
        app.selection.select_node(id);
        assert_eq!(times(&app), vec![0.0, 0.5, 1.0, 1.5, 2.0]);

        // Stretch doubles every time, so the clip is twice as long.
        app.stretch_clip(2.0);
        assert_eq!(
            app.status,
            "Clip stretched ×2.00 — now 4.00 s (3 component(s))."
        );
        assert_eq!(times(&app), vec![0.0, 1.0, 2.0, 3.0, 4.0]);
        assert_eq!(app.anim.duration(), 4.0);

        // Trim End at the playhead cuts the keys after it and rewinds.
        app.scrub_to(3.0);
        let head = app.anim.time;
        app.crop_clip(0.0, head);
        assert_eq!(
            app.status,
            "Trimmed 1 key(s) — the clip is now 3.00 s from 0.00 s."
        );
        assert_eq!(times(&app), vec![0.0, 1.0, 2.0, 3.0]);
        assert_eq!(app.anim.time, 0.0, "a trim rewinds to the new start");

        // Trim Start cuts everything before the playhead and slides the rest
        // back to zero; a range with no length is refused by name.
        app.scrub_to(1.0);
        let head = app.anim.time;
        let end = app.anim.duration();
        app.crop_clip(head, end);
        assert_eq!(
            app.status,
            "Trimmed 3 key(s) — the clip is now 2.00 s from 1.00 s."
        );
        assert_eq!(times(&app), vec![0.0, 1.0, 2.0]);
        let depth = app.undo.len();
        app.crop_clip(2.0, 2.0);
        assert_eq!(app.status, "Trim needs a range with some length inside the clip.");
        assert_eq!(app.undo.len(), depth);
    }

    #[test]
    fn skin_weights_assign_blend_and_smooth_through_the_rig() {
        let mut app = OpenForgeApp::with_gpu(None);
        app.scene = Scene::new();
        let id = app.scene.create_mesh("Body", primitive_box(1.0));

        // No rig yet: the weight tools refuse the same way.
        app.rig_assign_weights();
        assert_eq!(app.status, "Create a rig first.");
        app.rig_blend_weights();
        assert_eq!(app.status, "Create a rig first.");
        app.rig_smooth_weights();
        assert_eq!(app.status, "Create a rig first.");

        app.selection.select_node(id);
        app.rig_bones = 2;
        app.rig_create();
        assert_eq!(app.status, "Rig created: 2 bones, auto-weighted.");

        // Face level is not where weights live, and an empty vertex set is
        // its own refusal.
        app.rig_assign_weights();
        assert_eq!(app.status, "Switch to vertex level to weigh.");
        app.selection.level = SelectLevel::Vertex;
        app.rig_assign_weights();
        assert_eq!(app.status, "Select vertices to weigh.");

        // The auto-weight put every box corner squarely on one bone; pick the
        // ones that are not already on bone 0 and bind them to it outright.
        let influences = |app: &OpenForgeApp, vertex: u32| {
            app.rig_weights
                .as_ref()
                .unwrap()
                .influences(vertex as usize)
                .unwrap()
                .to_vec()
        };
        let candidates: Vec<u32> = (0..8)
            .filter(|&vertex| influences(&app, vertex) != vec![Influence { bone: 0, weight: 1.0 }])
            .collect();
        assert!(!candidates.is_empty(), "the box has corners off bone 0");

        app.selection.set_elements(id, candidates.iter().copied());
        app.rig_bone = 0;
        app.rig_assign_weights();
        assert_eq!(
            app.status,
            format!("Bound {} vertex(es) to bone_0.", candidates.len())
        );
        for &vertex in &candidates {
            assert_eq!(influences(&app, vertex), vec![Influence { bone: 0, weight: 1.0 }]);
        }

        // A repeat changes nothing and leaves the stack alone.
        let depth = app.undo.len();
        app.rig_assign_weights();
        assert_eq!(app.status, "bone_0 already binds the selected vertices.");
        assert_eq!(app.undo.len(), depth, "a no-op is not an edit");

        // Blend half of one vertex's influence onto bone 1.
        let target = candidates[0];
        app.rig_bone = 1;
        app.rig_weight = 0.5;
        app.selection.set_elements(id, [target]);
        app.rig_blend_weights();
        assert_eq!(app.status, "Blended 0.50 onto bone_1 (1 vertex(es)).");
        let inf = influences(&app, target);
        assert_eq!(inf.len(), 2);
        assert!((inf.iter().find(|i| i.bone == 0).unwrap().weight - 0.5).abs() < 1e-6);
        assert!((inf.iter().find(|i| i.bone == 1).unwrap().weight - 0.5).abs() < 1e-6);

        // Smooth a neighbour of the blended vertex: the pass changes its
        // influences, leaves the blended vertex where it was, and undo puts
        // the weights back.
        let edges = app.scene.get(id).unwrap().mesh().unwrap().edges();
        let neighbour = edges
            .iter()
            .find_map(|[a, b]| match (*a, *b) {
                _ if *a == target && *b != target => Some(*b),
                _ if *b == target && *a != target => Some(*a),
                _ => None,
            })
            .expect("the blended vertex has a neighbour");
        let neighbour_before = influences(&app, neighbour);
        let target_before = influences(&app, target);
        app.selection.set_elements(id, [neighbour]);
        app.rig_smooth_passes = 1;
        app.rig_smooth_weights();
        assert_eq!(app.status, "Smoothed weights over 1 vertex(es) (1 pass).");
        assert_ne!(
            influences(&app, neighbour),
            neighbour_before,
            "the pass pulled the blend in"
        );
        assert_eq!(
            influences(&app, target),
            target_before,
            "an unselected vertex keeps its weights"
        );
        app.undo_edit();
        assert_eq!(
            influences(&app, neighbour),
            neighbour_before,
            "undo restores the weights"
        );
        assert_eq!(influences(&app, target), target_before, "and the blend stays");
    }

    #[test]
    fn the_theme_and_the_grid_settings_reach_the_frame() {
        let ctx = egui::Context::default();
        let mut app = OpenForgeApp::with_gpu(None);

        // The theme lands on the context, once per change.
        app.apply_settings(&ctx);
        assert!(ctx.style().visuals.dark_mode, "dark by default");
        app.settings.theme = Theme::Light;
        app.apply_settings(&ctx);
        assert!(!ctx.style().visuals.dark_mode, "Light is applied");
        app.settings.theme = Theme::Dark;
        app.apply_settings(&ctx);
        assert!(ctx.style().visuals.dark_mode, "and Dark comes back");

        // The ground grid follows the settings: count the lines the painter
        // actually draws through a real view-projection.
        app.settings.grid_half = 2;
        let vp = app.camera().view_proj(800.0 / 600.0);
        let rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(800.0, 600.0));
        let mut drawn = 0;
        let _ = ctx.run(frame(0.0, egui::pos2(10.0, 10.0), None), |ctx| {
            let painter = ctx.layer_painter(egui::LayerId::new(
                egui::Order::Background,
                egui::Id::new("grid-test"),
            ));
            drawn = app.paint_grid(&painter, vp, rect);
        });
        assert_eq!(drawn, 10, "five lines each way");

        app.settings.show_grid = false;
        let mut off = 1;
        let _ = ctx.run(frame(0.1, egui::pos2(10.0, 10.0), None), |ctx| {
            let painter = ctx.layer_painter(egui::LayerId::new(
                egui::Order::Background,
                egui::Id::new("grid-test"),
            ));
            off = app.paint_grid(&painter, vp, rect);
        });
        assert_eq!(off, 0, "turned off, nothing is drawn");
    }

    #[test]
    fn the_camera_speed_multipliers_scale_the_drag() {
        let mut app = OpenForgeApp::with_gpu(None);
        let base = app.camera().clone();

        app.drag_camera(egui::vec2(10.0, 0.0), false);
        let single = app.camera().yaw - base.yaw;
        assert!(single > 0.0, "the drag orbited");

        *app.camera_mut() = base.clone();
        app.settings.orbit_speed = 2.0;
        app.drag_camera(egui::vec2(10.0, 0.0), false);
        let doubled = app.camera().yaw - base.yaw;
        assert!((doubled - single * 2.0).abs() < 1e-5, "{doubled} vs {single}");

        // Pan moves the target, through its own multiplier.
        *app.camera_mut() = base.clone();
        app.settings.orbit_speed = 1.0;
        app.drag_camera(egui::vec2(0.0, 8.0), true);
        let slow = (app.camera().target - base.target).length();
        *app.camera_mut() = base.clone();
        app.settings.pan_speed = 3.0;
        app.drag_camera(egui::vec2(0.0, 8.0), true);
        let fast = (app.camera().target - base.target).length();
        assert!((fast - slow * 3.0).abs() < 1e-4, "{fast} vs {slow}");

        // Zoom: the faster wheel takes a bigger step, and silly values are
        // ignored rather than stranding the camera.
        app.settings.pan_speed = 1.0;
        *app.camera_mut() = base.clone();
        app.scroll_camera(1.0);
        let slow_step = base.distance - app.camera().distance;
        *app.camera_mut() = base.clone();
        app.settings.zoom_speed = 2.0;
        app.scroll_camera(1.0);
        let fast_step = base.distance - app.camera().distance;
        assert!(fast_step > slow_step, "{fast_step} vs {slow_step}");
        app.settings.zoom_speed = 0.0;
        assert_eq!(app.settings.zoom_step(), 1.0, "a zero speed reads as the default");
        assert!(app.dirty, "a camera move asks for another frame");
    }

    #[test]
    fn the_shortcut_rows_come_from_the_table_and_the_tool_hotkeys() {
        let app = OpenForgeApp::with_gpu(None);
        let rows = app.shortcut_rows();
        assert_eq!(
            rows.len(),
            SHORTCUTS.len() + ActiveTool::all().len() + ViewKind::ALL.len()
        );
        for (keys, action) in SHORTCUTS {
            let row = rows.iter().find(|(row_keys, _)| row_keys == keys).expect("a table row");
            assert_eq!(&row.1, action);
        }
        for tool in ActiveTool::all() {
            let key = format!("{:?}", tool.hotkey());
            let action = format!("{} tool", tool.registry_name());
            assert!(
                rows.iter().any(|(row_keys, row_action)| *row_keys == key && *row_action == action),
                "{key} / {action} is missing"
            );
        }
        let tool_keys: Vec<String> =
            ActiveTool::all().iter().map(|tool| format!("{:?}", tool.hotkey())).collect();
        assert_eq!(tool_keys, vec!["Q", "W", "E", "R"], "the hotkeys the frame reads");
        // And they are the keys the frame reads for the projections, which no
        // tool hotkey uses.
        for view in ViewKind::ALL {
            let key = format!("{:?}", view.hotkey());
            let action = format!("{} viewport", view.label());
            assert!(
                rows.iter().any(|(row_keys, row_action)| *row_keys == key && *row_action == action),
                "{key} / {action} is missing"
            );
            assert!(!tool_keys.contains(&key), "{key} is free for the viewport");
        }
    }

    #[test]
    fn the_help_windows_paint_without_a_display() {
        let ctx = egui::Context::default();
        let mut app = OpenForgeApp::with_gpu(None);
        app.open_preferences();
        app.open_shortcuts();
        app.open_about();
        let output = ctx.run(frame(0.0, egui::pos2(500.0, 350.0), None), |ctx| {
            app.handle_preferences(ctx);
            app.handle_shortcuts_window(ctx);
            app.handle_find_window(ctx);
            app.handle_about_window(ctx);
        });
        assert!(!output.shapes.is_empty(), "the three windows painted");

        let lines = app.about_lines();
        assert_eq!(
            lines[0],
            format!("OpenForge {}", env!("CARGO_PKG_VERSION")),
            "{lines:?}"
        );
        assert!(lines.iter().any(|line| line.contains("MIT OR Apache-2.0")));
        assert!(lines.iter().any(|line| line.contains("no proprietary")));
    }

    #[test]
    fn the_preferences_reach_the_settings_file_and_come_back() {
        let path = temp_path("prefs.json");
        let _ = std::fs::remove_file(&path);

        let mut app = OpenForgeApp::with_gpu(None);
        app.settings_path = Some(path.clone());
        app.settings.theme = Theme::Light;
        app.settings.grid_step = 2.5;
        app.settings.show_grid = false;
        app.settings.orbit_speed = 1.75;
        assert!(app.save_settings(), "the file is written");
        assert!(path.exists());
        assert!(app.status.contains("Preferences saved"), "{}", app.status);

        let mut reopened = OpenForgeApp::with_gpu(None);
        reopened.settings_path = Some(path.clone());
        assert!(reopened.load_settings(), "the file is read back");
        assert_eq!(reopened.settings, app.settings, "the choices survive the trip");
        assert!(reopened.status.contains("Loaded preferences"), "{}", reopened.status);

        std::fs::write(&path, "not a settings file").unwrap();
        let mut confused = OpenForgeApp::with_gpu(None);
        confused.settings_path = Some(path.clone());
        assert!(!confused.load_settings(), "a corrupt file is refused, not guessed");
        assert_eq!(confused.settings, Settings::default(), "the defaults survive the refusal");
        let _ = std::fs::remove_file(&path);

        // No path: the choices stay in the session, and nothing panics.
        let mut homeless = OpenForgeApp::with_gpu(None);
        homeless.settings.theme = Theme::Light;
        assert!(!homeless.save_settings());
        assert!(homeless.status.contains("session only"), "{}", homeless.status);
        assert!(!homeless.load_settings());
    }

    #[test]
    fn closing_the_preferences_window_files_the_choices_away() {
        let path = temp_path("prefs-close.json");
        let _ = std::fs::remove_file(&path);
        let ctx = egui::Context::default();

        let mut app = OpenForgeApp::with_gpu(None);
        app.settings_path = Some(path.clone());
        app.open_preferences();
        app.settings.theme = Theme::Light;
        app.settings.grid_step = 2.5;
        let _ = ctx.run(frame(0.0, egui::pos2(500.0, 350.0), None), |ctx| app.handle_preferences(ctx));
        assert!(app.preferences_open, "the window is still up");
        assert!(!path.exists(), "an open window writes nothing yet");

        app.close_preferences(); // what the Close button and the X both call
        assert!(!app.preferences_open);
        assert!(path.exists(), "closing the window is what files the choices away");
        let filed = Settings::load(&path).expect("the file parses back");
        assert_eq!(filed.theme, Theme::Light);
        assert_eq!(filed.grid_step, 2.5);
        let _ = std::fs::remove_file(&path);
    }

    /// One whole frame, driven the way the window drives it.
    fn run_frame(
        app: &mut OpenForgeApp,
        ctx: &egui::Context,
        input: egui::RawInput,
    ) -> egui::FullOutput {
        ctx.run(input, |ctx| app.draw(ctx, None))
    }

    /// The commands one whole frame sent to the window.
    fn window_commands(output: &egui::FullOutput) -> Vec<egui::ViewportCommand> {
        output
            .viewport_output
            .get(&egui::ViewportId::ROOT)
            .map(|viewport| viewport.commands.clone())
            .unwrap_or_default()
    }

    /// A frame whose window was asked to close (the title bar's X).
    fn close_frame(time: f64) -> egui::RawInput {
        let mut input = frame(time, egui::pos2(500.0, 350.0), None);
        input.viewports.insert(
            egui::ViewportId::ROOT,
            egui::ViewportInfo {
                events: vec![egui::ViewportEvent::Close],
                ..Default::default()
            },
        );
        input
    }

    #[test]
    fn unsaved_edits_are_autosaved_beside_the_project_once_an_interval_passes() {
        let project = temp_path("ofproj");
        let autosave = openforge_project::autosave_path(&project);
        let _ = std::fs::remove_file(&project);
        let _ = std::fs::remove_file(&autosave);

        let mut app = OpenForgeApp::with_gpu(None);
        app.save_project_to(project.clone());
        app.create_primitive("Box");
        let nodes = app.scene.node_count();

        // The first look at unsaved work only starts the clock, so a quick
        // save is never preceded by a stray autosave.
        app.tick_autosave(100.0);
        assert!(!autosave.exists(), "nothing is written before the interval");
        app.tick_autosave(100.0 + AUTOSAVE_INTERVAL_SECS - 1.0);
        assert!(!autosave.exists(), "the interval has not passed yet");

        app.tick_autosave(100.0 + AUTOSAVE_INTERVAL_SECS);
        assert!(autosave.exists(), "the interval writes the autosave");
        let saved = Project::load_autosave(&project).unwrap().unwrap();
        assert_eq!(saved.scene.node_count(), nodes);
        assert!(
            saved.scene.content_eq(&app.scene),
            "the autosave is the document as it stands"
        );

        // Saving is the end of it: the file holds the work and the autosave
        // goes away, so the next open does not resurrect anything.
        app.save_project_to(project.clone());
        assert!(!autosave.exists(), "saving takes the autosave with it");
        assert!(app.autosave_due.is_infinite(), "and stops the clock");
        let _ = std::fs::remove_file(&project);
    }

    #[test]
    fn a_document_with_no_file_or_no_edits_is_never_autosaved() {
        let project = temp_path("ofproj");
        let autosave = openforge_project::autosave_path(&project);
        let _ = std::fs::remove_file(&autosave);

        // Never saved: there is no file to sit beside, so no autosave either.
        let mut app = OpenForgeApp::with_gpu(None);
        app.create_primitive("Box");
        app.tick_autosave(1000.0);
        app.tick_autosave(2000.0);
        assert!(!app.autosave_due.is_finite(), "nothing is scheduled");

        // Saved and clean: a document with nothing unsaved has nothing to
        // rescue.
        app.save_project_to(project.clone());
        app.tick_autosave(3000.0);
        app.tick_autosave(4000.0);
        assert!(!autosave.exists());
        let _ = std::fs::remove_file(&project);
    }

    #[test]
    fn opening_a_project_recovers_the_unsaved_work_beside_it() {
        let project = temp_path("ofproj");
        let autosave = openforge_project::autosave_path(&project);
        let _ = std::fs::remove_file(&autosave);

        let mut app = OpenForgeApp::with_gpu(None);
        app.save_project_to(project.clone());
        let saved_nodes = app.scene.node_count();
        // A later session crashed with one more box, unsaved.
        app.create_primitive("Box");
        let recovered_nodes = app.scene.node_count();
        assert!(recovered_nodes > saved_nodes);
        app.project_snapshot().save_autosave(&project).unwrap();

        let mut reopened = OpenForgeApp::with_gpu(None);
        reopened.open_project_from(project.clone());
        assert!(reopened.modified, "recovered work is unsaved work");
        assert_eq!(reopened.scene.node_count(), recovered_nodes);
        assert!(
            reopened.status.starts_with("Recovered"),
            "{}",
            reopened.status
        );

        // Saving puts the recovered work in the file and takes the autosave
        // away with it.
        reopened.save_project_to(project.clone());
        assert!(!autosave.exists());
        assert!(!reopened.modified);
        let file = Project::load(&project).unwrap();
        assert_eq!(file.scene.node_count(), recovered_nodes);
        let _ = std::fs::remove_file(&project);
    }

    #[test]
    fn a_broken_autosave_does_not_keep_the_project_from_opening() {
        let project = temp_path("ofproj");
        let autosave = openforge_project::autosave_path(&project);

        let mut app = OpenForgeApp::with_gpu(None);
        app.save_project_to(project.clone());
        let saved_nodes = app.scene.node_count();
        std::fs::write(&autosave, "{ not a project").unwrap();

        let mut reopened = OpenForgeApp::with_gpu(None);
        reopened.open_project_from(project.clone());
        assert_eq!(
            reopened.scene.node_count(),
            saved_nodes,
            "the project itself still opens"
        );
        assert!(!reopened.modified);
        assert!(
            reopened.status.contains("autosave could not be read"),
            "{}",
            reopened.status
        );
        assert!(
            autosave.exists(),
            "an unreadable autosave is left where it is"
        );
        let _ = std::fs::remove_file(&autosave);
        let _ = std::fs::remove_file(&project);
    }

    #[test]
    fn the_title_names_the_document_and_stars_unsaved_edits() {
        let ctx = egui::Context::default();
        let mut app = OpenForgeApp::with_gpu(None);
        assert_eq!(app.title(), "OpenForge — Untitled");
        assert!(!app.modified, "the seeded scene is not unsaved work");

        // The first frame hands the window its title; a frame that changes
        // nothing does not repeat itself.
        let first = run_frame(&mut app, &ctx, frame(0.0, egui::pos2(500.0, 350.0), None));
        assert!(
            window_commands(&first)
                .contains(&egui::ViewportCommand::Title("OpenForge — Untitled".into())),
            "{:?}",
            window_commands(&first)
        );
        let quiet = run_frame(&mut app, &ctx, frame(0.1, egui::pos2(500.0, 350.0), None));
        assert!(
            !window_commands(&quiet)
                .iter()
                .any(|command| matches!(command, egui::ViewportCommand::Title(_))),
            "a still frame sends nothing: {:?}",
            window_commands(&quiet)
        );

        // An edit puts the star on, and the next frame carries it.
        app.create_primitive("Box");
        assert!(app.modified, "a primitive is an edit");
        let starred = run_frame(&mut app, &ctx, frame(0.2, egui::pos2(500.0, 350.0), None));
        assert!(
            window_commands(&starred)
                .contains(&egui::ViewportCommand::Title("OpenForge — Untitled *".into())),
            "{:?}",
            window_commands(&starred)
        );

        // Saving names the document and clears the star; the next edit brings
        // the star back, against the file's own name.
        let path = temp_path("ofproj");
        app.save_project_to(path.clone());
        assert!(!app.modified, "the edits are in the file now");
        assert!(
            app.status.starts_with("Saved project"),
            "{}",
            app.status
        );
        let name = OpenForgeApp::file_label(&path);
        assert_eq!(app.title(), format!("OpenForge — {name}"));
        app.create_primitive("Sphere");
        assert_eq!(app.title(), format!("OpenForge — {name} *"));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn a_saved_project_lands_on_the_recent_list_and_a_missing_one_drops_off() {
        let settings_path = temp_path("recent-settings.json");
        let _ = std::fs::remove_file(&settings_path);
        let project = temp_path("ofproj");

        let mut app = OpenForgeApp::with_gpu(None);
        app.settings_path = Some(settings_path.clone());
        assert!(app.settings.recent_files.is_empty(), "a fresh list is empty");
        let nodes = app.scene.node_count();

        app.save_project_to(project.clone());
        assert_eq!(
            app.settings.recent_paths(),
            vec![project.clone()],
            "the save lands on the list"
        );
        assert!(
            settings_path.exists(),
            "and the list is filed away between runs"
        );
        assert!(
            app.status.starts_with("Saved project"),
            "the recent note does not steal the status: {}",
            app.status
        );

        // Another run reads the list back.
        let mut reopened = OpenForgeApp::with_gpu(None);
        reopened.settings_path = Some(settings_path.clone());
        assert!(reopened.load_settings());
        assert_eq!(reopened.settings.recent_paths(), vec![project.clone()]);

        // Opening it from the list replaces the document, and re-notes it.
        reopened.scene = Scene::new();
        reopened.open_recent(project.clone());
        assert!(
            reopened.status.starts_with("Opened project"),
            "{}",
            reopened.status
        );
        assert_eq!(reopened.scene.node_count(), nodes, "the saved scene is back");
        assert!(!reopened.modified, "and the document is not unsaved work");
        assert_eq!(reopened.settings.recent_paths(), vec![project.clone()]);

        // A file that is gone is refused and forgotten.
        std::fs::remove_file(&project).expect("the project was written");
        reopened.open_recent(project.clone());
        assert!(
            reopened.status.contains("no longer there"),
            "{}",
            reopened.status
        );
        assert!(
            reopened.settings.recent_files.is_empty(),
            "it drops off the list"
        );

        reopened.clear_recent();
        let _ = std::fs::remove_file(&settings_path);
    }

    #[test]
    fn unsaved_edits_are_guarded_before_new_open_and_quit() {
        let ctx = egui::Context::default();
        let project = temp_path("ofproj");
        let mut app = OpenForgeApp::with_gpu(None);
        app.save_project_to(project.clone());
        assert!(!app.modified, "a saved document is clean");

        // Clean: the chosen project opens straight away, with no question.
        app.open_or_guard(project.clone());
        assert!(app.pending_guard.is_none(), "no question for a clean document");
        assert!(app.status.starts_with("Opened project"), "{}", app.status);

        // Edited: the next New is parked behind the guard, and the modal
        // paints while it waits.
        let nodes = app.scene.node_count();
        app.create_primitive("Box");
        assert!(app.modified);
        app.pending_guard = Some(Guard::New);
        let output = ctx.run(frame(0.0, egui::pos2(500.0, 350.0), None), |ctx| {
            app.handle_guard(ctx)
        });
        assert!(!output.shapes.is_empty(), "the guard painted");
        assert_eq!(app.pending_guard, Some(Guard::New), "and is still asking");

        // Cancel keeps the document and says so.
        app.cancel_guard();
        assert!(app.pending_guard.is_none());
        assert!(
            app.status.contains("Kept the unsaved changes"),
            "{}",
            app.status
        );
        assert_eq!(app.scene.node_count(), nodes + 1, "the Box is still there");

        // Discard runs the action: New empties the scene and the star goes.
        app.pending_guard = Some(Guard::New);
        app.discard_guard(&ctx);
        assert_eq!(app.scene.node_count(), 0);
        assert!(!app.modified);

        // A close request with edits is held back rather than closing.
        app.create_primitive("Box");
        let output = run_frame(&mut app, &ctx, close_frame(0.1));
        let commands = window_commands(&output);
        assert!(
            commands.contains(&egui::ViewportCommand::CancelClose),
            "{commands:?}"
        );
        assert_eq!(app.pending_guard, Some(Guard::Quit));
        assert!(
            !commands.contains(&egui::ViewportCommand::Close),
            "the window stayed open: {commands:?}"
        );
        assert!(app.title().ends_with(" *"), "{}", app.title());

        // Discarding the quit closes the window.
        app.discard_guard(&ctx);
        let output = run_frame(&mut app, &ctx, frame(0.2, egui::pos2(500.0, 350.0), None));
        assert!(
            window_commands(&output).contains(&egui::ViewportCommand::Close),
            "{:?}",
            window_commands(&output)
        );

        // A clean document is not held back at all: the close is simply left
        // to the window.
        let mut clean = OpenForgeApp::with_gpu(None);
        let output = run_frame(&mut clean, &ctx, close_frame(0.3));
        assert!(
            !window_commands(&output).contains(&egui::ViewportCommand::CancelClose),
            "a clean close is not cancelled: {:?}",
            window_commands(&output)
        );
        assert!(clean.pending_guard.is_none(), "and asks nothing");
        let _ = std::fs::remove_file(&project);
    }
    #[test]
    fn a_local_gizmo_points_the_way_its_object_does() {
        let ctx = egui::Context::default();
        let (mut app, id) = app_ready_to_move();
        // A quarter turn about Y: the node's own X runs along world Z, which a
        // front view looks straight down.
        app.scene.get_mut(id).unwrap().transform.rotation =
            glam::Quat::from_rotation_y(std::f32::consts::FRAC_PI_2);
        app.set_view(ViewKind::Front);
        step(&ctx, &mut app, frame(0.0, egui::pos2(500.0, 350.0), None));

        // The world's arms: X across the screen, Z at the eye and collapsed.
        let origin = laid_out_pivot(&app);
        let world_x = arm_tip(&app, gizmo::Axis::X);
        let world_z = arm_tip(&app, gizmo::Axis::Z);
        assert!(world_x.x > origin.x + 20.0, "the world X arm runs right: {world_x:?}");
        assert!((world_x.y - origin.y).abs() < 2.0, "and level with the origin");
        assert!(
            (world_z - origin).length() < 2.0,
            "the world Z arm looks at the eye and collapses: {world_z:?}"
        );

        // Local axes: the node's own X takes the world Z arm's place, because
        // that is the way the node is turned.
        app.set_axes(gizmo::Axes::Local);
        step(&ctx, &mut app, frame(1.0, egui::pos2(500.0, 350.0), None));
        let origin = laid_out_pivot(&app);
        let local_x = arm_tip(&app, gizmo::Axis::X);
        let local_y = arm_tip(&app, gizmo::Axis::Y);
        let local_z = arm_tip(&app, gizmo::Axis::Z);
        assert!(
            (local_x - origin).length() < 2.0,
            "the local X arm points at the eye now: {local_x:?}"
        );
        assert!(local_z.x > origin.x + 20.0, "the local Z arm runs right: {local_z:?}");
        assert!((local_z.y - origin.y).abs() < 2.0, "and level: {local_z:?}");
        assert!(local_y.y < origin.y - 20.0, "the local Y arm still runs up: {local_y:?}");
    }

    #[test]
    fn a_screen_gizmo_lays_its_arms_across_the_screen() {
        let ctx = egui::Context::default();
        let (mut app, _id) = app_ready_to_move();
        step(&ctx, &mut app, frame(0.0, egui::pos2(500.0, 350.0), None));
        // From this camera the world's arms are neither level nor upright.
        let world_origin = laid_out_pivot(&app);
        let world_x = arm_tip(&app, gizmo::Axis::X);
        assert!(
            (world_x.y - world_origin.y).abs() > 5.0,
            "the world X arm is tilted by the view: {world_x:?}"
        );

        app.set_axes(gizmo::Axes::Screen);
        step(&ctx, &mut app, frame(1.0, egui::pos2(500.0, 350.0), None));
        let origin = laid_out_pivot(&app);
        let x = arm_tip(&app, gizmo::Axis::X);
        let y = arm_tip(&app, gizmo::Axis::Y);
        let z = arm_tip(&app, gizmo::Axis::Z);
        // Right, up, and straight at the eye, whatever the camera is doing —
        // which is the whole point of a screen gizmo.
        assert!(x.x > origin.x + 20.0, "X runs along the screen's right: {x:?}");
        assert!((x.y - origin.y).abs() < 2.0, "and level: {x:?}");
        assert!(y.y < origin.y - 20.0, "Y runs up the screen: {y:?}");
        assert!((y.x - origin.x).abs() < 2.0, "and upright: {y:?}");
        assert!((z - origin).length() < 2.0, "Z points at the eye and collapses: {z:?}");
        assert!(
            (x - world_x).length() > 5.0,
            "which is not where the world's X arm was: {x:?} vs {world_x:?}"
        );
    }

    #[test]
    fn an_axes_mode_cannot_change_under_a_live_drag() {
        let ctx = egui::Context::default();
        let (mut app, _id) = app_ready_to_move();
        step(&ctx, &mut app, frame(0.0, egui::pos2(500.0, 350.0), None));

        let tip = arm_tip(&app, gizmo::Axis::X);
        step(&ctx, &mut app, frame(1.0, tip, Some(true)));
        assert!(app.gizmo.is_dragging());
        assert_eq!(app.gizmo.drag.as_ref().unwrap().anchor.basis, gizmo::Basis::WORLD);

        // Asking for another mode mid-gesture is ignored: the handles are where
        // the drag says they are, and moving them would snap the selection.
        app.set_axes(gizmo::Axes::Screen);
        assert_eq!(app.axes, gizmo::Axes::World, "the mode held still");

        step(&ctx, &mut app, frame(2.0, tip, Some(false)));
        app.set_axes(gizmo::Axes::Screen);
        assert_eq!(app.axes, gizmo::Axes::Screen, "and changes once the drag is over");
    }

    #[test]
    fn a_local_drag_moves_the_node_along_its_own_axis() {
        let ctx = egui::Context::default();
        let (mut app, id) = app_ready_to_move();
        app.scene.get_mut(id).unwrap().transform.rotation =
            glam::Quat::from_rotation_y(std::f32::consts::FRAC_PI_2);
        app.set_axes(gizmo::Axes::Local);
        step(&ctx, &mut app, frame(0.0, egui::pos2(500.0, 350.0), None));

        let tip = arm_tip(&app, gizmo::Axis::X);
        let before = app.scene.get(id).unwrap().transform.translation;
        step(&ctx, &mut app, frame(1.0, tip, Some(true)));
        assert_eq!(app.gizmo.active, on_axis(gizmo::Axis::X), "the arm is grabbed");

        let dragged = tip + egui::vec2(0.0, -140.0);
        step(&ctx, &mut app, frame(2.0, dragged, None));
        step(&ctx, &mut app, frame(3.0, dragged, Some(false)));
        assert!(!app.gizmo.is_dragging());

        // The node follows its own X — world Z, the way the object faces — and
        // not a thousandth of the drag crosses the other two world axes.
        let after = app.scene.get(id).unwrap().transform.translation;
        let d = after - before;
        assert!(d.length() > 0.05, "the drag moved the node: {d:?}");
        assert!(d.z.abs() > 20.0 * d.x.abs(), "{d:?}");
        assert!(d.z.abs() > 20.0 * d.y.abs(), "{d:?}");
        assert!(d.x.abs() < 1e-3 && d.y.abs() < 1e-3, "nothing across: {d:?}");
        // The node keeps the quarter turn it had: a move does not spin it.
        let want = glam::Quat::from_rotation_y(std::f32::consts::FRAC_PI_2);
        assert!(
            app.scene.get(id).unwrap().transform.rotation.dot(want).abs() > 1.0 - 1e-6,
            "the node keeps the quarter turn it had: {:?}",
            app.scene.get(id).unwrap().transform.rotation
        );
    }

    #[test]
    fn a_placed_pivot_takes_the_gizmo_and_turns_the_selection_about_it() {
        let ctx = egui::Context::default();
        let (mut app, id) = app_ready_to_move();
        app.set_view(ViewKind::Front);
        // Park the node two units to the right and let the app paint.
        app.scene.get_mut(id).unwrap().transform.translation = Vec3::new(2.0, 0.0, 0.0);
        let without = stroked(&paint_once(&ctx, &mut app, frame(0.0, egui::pos2(500.0, 350.0), None))).0;

        // With no pivot the gizmo follows the selection, out to the right.
        let followed = laid_out_pivot(&app);
        assert!(followed.x > 520.0, "the gizmo sits on the selection: {followed:?}");

        // Placed at the origin the gizmo stays there, and is drawn there.
        app.set_pivot(Vec3::ZERO, "at the origin");
        let with = stroked(&paint_once(&ctx, &mut app, frame(1.0, egui::pos2(500.0, 350.0), None))).0;
        assert_eq!(with, without + 2, "the pivot is two strokes where it was put");
        let placed = laid_out_pivot(&app);
        assert!((placed.x - 500.0).abs() < 2.0, "the gizmo sits at the origin: {placed:?}");
        assert!((placed.y - 350.0).abs() < 2.0, "and on the target's line: {placed:?}");

        // A turn about the pivot swings the node round it, instead of spinning
        // it where it stands.
        app.tool = ActiveTool::Rotate;
        step(&ctx, &mut app, frame(2.0, egui::pos2(500.0, 350.0), None));
        let ring: Vec<egui::Pos2> = app
            .gizmo
            .layout
            .as_ref()
            .expect("rings are laid out")
            .rings
            .iter()
            .find(|(a, pts)| *a == gizmo::Axis::Z && pts.len() > 4)
            .map(|(_, pts)| pts.clone())
            .expect("the Z ring faces a front view");
        let before = app.scene.get(id).unwrap().transform;
        step(&ctx, &mut app, frame(3.0, ring[2], Some(true)));
        assert_eq!(app.gizmo.active, on_axis(gizmo::Axis::Z), "the ring is grabbed");
        let quarter = ring[ring.len() / 4];
        step(&ctx, &mut app, frame(4.0, quarter, None));
        step(&ctx, &mut app, frame(5.0, quarter, Some(false)));

        let after = app.scene.get(id).unwrap().transform;
        assert!(
            before.rotation.angle_between(after.rotation) > 0.05,
            "the node turned: {:?} -> {:?}",
            before.rotation,
            after.rotation
        );
        let swung = (after.translation - before.translation).length();
        assert!(swung > 0.5, "the node swung round the pivot rather than in place: {swung}");
        assert!(
            (after.translation.length() - 2.0).abs() < 0.3,
            "and is still two from it: {:?}",
            after.translation
        );
        // One undo entry puts the whole thing back, position and all.
        app.undo_edit();
        let restored = app.scene.get(id).unwrap().transform;
        assert!((restored.translation - before.translation).length() < 1e-6);
        assert!(restored.rotation.dot(before.rotation).abs() > 1.0 - 1e-6);

        app.clear_pivot();
        assert!(app.pivot.is_none(), "clearing the pivot lets the gizmo follow again");
    }

    #[test]
    fn placing_the_pivot_at_the_cursor_lands_it_on_the_ground_plane() {
        let ctx = egui::Context::default();
        let (mut app, _id) = app_ready_to_move();
        // A top view looks straight down the ground plane's normal, so the
        // cursor's ray meets it, and the middle of the screen is the target.
        app.set_view(ViewKind::Top);
        step(&ctx, &mut app, frame(0.0, egui::pos2(500.0, 350.0), None));
        app.place_pivot_at_cursor();
        let middle = app.pivot.expect("the ray met the ground plane");
        assert!(middle.length() < 0.05, "the middle of the screen is the target: {middle:?}");

        // Off to one side it lands off the target, still in the plane of the
        // grid, and further out the further the cursor goes.
        step(&ctx, &mut app, frame(1.0, egui::pos2(600.0, 350.0), None));
        app.place_pivot_at_cursor();
        let right = app.pivot.unwrap();
        assert!(right.x > 0.05, "off to one side: {right:?}");
        assert!(right.y.abs() < 0.05, "and still on the ground plane: {right:?}");
        assert!(right.z.abs() < 0.05, "{right:?}");

        // A front view looks *along* the ground plane, which its rays never
        // meet: the command says so and leaves the pivot alone.
        app.set_view(ViewKind::Front);
        step(&ctx, &mut app, frame(2.0, egui::pos2(500.0, 350.0), None));
        app.place_pivot_at_cursor();
        assert_eq!(app.pivot, Some(right), "the pivot is where it was");
        assert!(
            app.status.contains("ground plane"),
            "and the status says why: {}",
            app.status
        );
        app.clear_pivot();
        assert!(app.pivot.is_none(), "the gizmo follows the selection again");
    }

    #[test]
    fn a_boolean_of_two_meshes_says_whether_the_result_is_closed() {
        let mut app = OpenForgeApp::with_gpu(None);
        // Two boxes that overlap, with the offset baked into the mesh: the
        // boolean works on the meshes themselves.
        let mut second = primitive_box(2.0);
        for p in &mut second.positions {
            *p += Vec3::new(1.0, 0.0, 0.0);
        }
        let a = app.scene.create_mesh("a", primitive_box(2.0));
        let b = app.scene.create_mesh("b", second);
        app.selection.clear();
        app.selection.select_node(a);
        app.selection.select_node(b);
        app.boolean_selected("Union");
        assert!(app.status.contains("Union"), "{}", app.status);
        assert!(
            app.status.contains("closed"),
            "the result should say whether it is a closed solid: {}",
            app.status
        );
        // The result went into the first node, and the second was consumed.
        assert!(app.scene.get(a).unwrap().is_mesh());
        assert!(app.scene.get(b).is_err(), "the second mesh is gone");
        // And it is one undo step back.
        app.undo_edit();
        assert!(app.scene.get(b).is_ok(), "and comes back with undo");
    }

    #[test]
    fn a_boolean_keeps_both_meshes_materials() {
        let mut app = OpenForgeApp::with_gpu(None);
        let mut second = primitive_box(2.0);
        for p in &mut second.positions {
            *p += Vec3::new(1.0, 0.0, 0.0);
        }
        let a = app.scene.create_mesh("a", primitive_box(2.0));
        let b = app.scene.create_mesh("b", second);
        // The first mesh shows library slot 3, the second slot 5.
        for (id, slot) in [(a, 3u32), (b, 5)] {
            if let NodeKind::Mesh { material_slots, .. } =
                &mut app.scene.get_mut(id).unwrap().kind
            {
                *material_slots = vec![slot];
            }
        }
        app.selection.clear();
        app.selection.select_node(a);
        app.selection.select_node(b);
        app.boolean_selected("Union");

        // The result carries both library slots, and each solid's faces point
        // at the one it had.
        let node = app.scene.get(a).unwrap();
        let NodeKind::Mesh {
            material_slots,
            mesh,
            ..
        } = &node.kind
        else {
            panic!("the result is a mesh");
        };
        assert_eq!(material_slots, &vec![3, 5], "both slots survived");
        assert!(
            mesh.faces.iter().any(|f| f.material == 0),
            "the first solid's faces still point at its own slot"
        );
        assert!(
            mesh.faces.iter().any(|f| f.material == 1),
            "and the second's moved past it"
        );
    }

    #[test]
    fn the_bake_button_turns_the_current_material_into_a_texture_in_the_layout() {
        let mut mesh = Mesh::new();
        for p in [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 1.0),
            Vec3::new(0.0, 0.0, 1.0),
        ] {
            mesh.add_vertex(p);
        }
        mesh.add_face(&[0, 1, 2, 3]);
        mesh.uvs = vec![
            Vec2::ZERO,
            Vec2::new(1.0, 0.0),
            Vec2::new(1.0, 1.0),
            Vec2::new(0.0, 1.0),
        ];
        for (i, uv) in [0u32, 1, 2, 3].into_iter().enumerate() {
            mesh.faces[0].corners[i].uv = uv;
        }

        let mut app = OpenForgeApp::with_gpu(None);
        app.scene = Scene::new();
        let id = app.scene.create_mesh("Quad", mesh);
        app.selection.select_node(id);
        app.materials_mut().materials[0].diffuse = glam::Vec4::ONE;

        let before = app.materials.texture_count();
        app.bake_material(id, 32);
        assert_eq!(app.materials.texture_count(), before + 1, "the bake is a new texture");
        let texture = &app.materials.textures[before];
        assert_eq!(texture.name, "Baked Default");
        assert_eq!((texture.width, texture.height), (32, 32));
        assert_eq!(
            app.materials.resolve(0).diffuse_map,
            Some(before),
            "the material now wears its own bake"
        );
        assert_eq!(
            app.status,
            format!(
                "Baked 1 face(s) into texture {before} (32 px), now `Default`'s base colour."
            )
        );
        assert!(app.dirty);
        // The quad covers the whole layout, so every texel is written and
        // opaque; the lighting varies across the surface.
        assert!(texture.pixels.chunks_exact(4).all(|p| p[3] == 255));

        // The size is clamped to something a texture can actually be.
        app.bake_material(id, 4);
        assert_eq!(app.materials.textures[before + 1].width, 16);

        // A node with no mesh is refused rather than panicking.
        let empty = app.scene.create_group("Empty");
        app.selection.select_node(empty);
        app.bake_material(empty, 32);
        assert_eq!(app.status, "That node has no mesh.");
        assert_eq!(app.materials.texture_count(), before + 2);

        // A bake is one undo step: the texture and the map go back together.
        app.undo_edit();
        assert_eq!(app.materials.texture_count(), before + 1);
        app.undo_edit();
        assert_eq!(app.materials.texture_count(), before);
        assert_eq!(app.materials.resolve(0).diffuse_map, None);
        app.redo_edit();
        assert_eq!(app.materials.resolve(0).diffuse_map, Some(before));
    }

    #[test]
    fn a_library_texture_saves_to_a_png_file() {
        let mut app = OpenForgeApp::with_gpu(None);
        let index = app.materials_mut().add_texture(Texture::checkerboard(
            "bake",
            4,
            2,
            [200, 100, 0, 255],
            [0, 50, 250, 128],
        ));
        let path = std::env::temp_dir().join(format!(
            "openforge-app-save-test-{}-{}.png",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        app.save_texture(index, &path);
        assert_eq!(
            app.status,
            format!("Saved texture {index} to {}.", path.display())
        );
        let bytes = std::fs::read(&path).expect("the file is there");
        let back = Texture::from_encoded("back", &bytes).expect("a real PNG");
        assert_eq!(back.pixels, app.materials.textures[index].pixels);

        app.save_texture(99, &path);
        assert!(
            app.status.starts_with("Could not save the texture:"),
            "a missing texture is reported: {}",
            app.status
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn the_uv_editor_and_the_3d_face_selection_show_the_same_thing() {
        let mut app = OpenForgeApp::with_gpu(None);
        let id = app
            .scene
            .iter()
            .find(|n| n.is_mesh())
            .map(|n| n.id)
            .expect("the seed sphere");
        app.selection.select_node(id);
        let id = app.active_mesh_node().expect("the selected sphere");
        let mesh = app.scene.get(id).unwrap().mesh().unwrap().clone();
        let face = 0u32;
        let uvs = uv_editor::face_uv_indices(&mesh, &[face]);
        assert!(!uvs.is_empty(), "the sphere's first face has UVs");

        // The 3D view's face selection is what the canvas highlights.
        app.selection.level = SelectLevel::Face;
        app.selection.set_elements(id, [face]);
        app.uv_sync_from_selection(id);
        assert_eq!(app.uv.indices(), uvs, "the canvas shows the selected face");

        // And a pick in the canvas selects the face in the 3D view.
        app.uv.select_only([uvs[0]]);
        app.uv_push_selection_to_faces(id);
        let faces = app
            .selection
            .selected_faces(id)
            .cloned()
            .unwrap_or_default();
        assert!(
            faces.contains(&face),
            "the face that UV belongs to is selected: {faces:?}"
        );

        // Below the face level the two keep their own selections.
        app.selection.level = SelectLevel::Vertex;
        app.uv.select_only([uvs[0]]);
        app.uv_sync_from_selection(id);
        assert_eq!(app.uv.indices(), vec![uvs[0]], "the canvas keeps its own picks");
    }

    #[test]
    fn the_workspace_comes_back_the_way_it_was_left() {
        let ctx = egui::Context::default();
        let mut app = OpenForgeApp::with_gpu(None);
        // The workspace as the user left it: the UV editor open, the outliner
        // hidden, and a window of a particular size.
        app.uv.open = true;
        app.show_outliner = false;
        app.window_size = [1024.0, 768.0];
        app.remember_workspace();
        assert!(app.settings.panels.uv_editor, "the UV editor is recorded");
        assert!(!app.settings.panels.outliner, "and the outliner's absence");
        assert_eq!(app.settings.window_size, [1024.0, 768.0]);

        // A frame notices the window's own size.
        step(&ctx, &mut app, frame(0.0, egui::pos2(500.0, 350.0), None));
        assert!(app.window_size[0] > 0.0 && app.window_size[1] > 0.0);

        // And a fresh app with that file comes back to the same workspace.
        let dir = std::env::temp_dir().join(format!("openforge-workspace-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("settings.json");
        app.settings.save(&path).expect("the settings write");
        let mut fresh = OpenForgeApp::with_gpu(None);
        fresh.settings_path = Some(path);
        assert!(fresh.load_settings(), "the file reads back");
        assert!(fresh.uv.open, "the UV editor is where it was left");
        assert!(!fresh.show_outliner, "and the outliner is still hidden");
        assert_eq!(fresh.settings.window_size, [1024.0, 768.0]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_split_layout_paints_a_viewport_in_each_pane() {
        let ctx = egui::Context::default();
        let mut app = OpenForgeApp::with_gpu(None);
        step(&ctx, &mut app, frame(0.0, egui::pos2(500.0, 350.0), None));
        let one = painted_labels(&paint_once(&ctx, &mut app, frame(1.0, egui::pos2(500.0, 350.0), None)));
        let one_viewports = one.iter().filter(|l| l.contains("tris")).count();
        assert_eq!(one_viewports, 1, "one pane, one viewport: {one:?}");

        // Two panes: two viewports, each naming the projection it shows.
        app.set_layout(viewport::LayoutKind::Two);
        let two = painted_labels(&paint_once(&ctx, &mut app, frame(2.0, egui::pos2(500.0, 350.0), None)));
        let two_viewports = two.iter().filter(|l| l.contains("tris")).count();
        assert_eq!(two_viewports, 2, "two panes, two viewports: {two:?}");

        // And four.
        app.set_layout(viewport::LayoutKind::Four);
        let four = painted_labels(&paint_once(&ctx, &mut app, frame(3.0, egui::pos2(500.0, 350.0), None)));
        let four_viewports = four.iter().filter(|l| l.contains("tris")).count();
        assert_eq!(four_viewports, 4, "four panes, four viewports: {four:?}");
    }

    #[test]
    fn the_pane_the_pointer_is_in_is_the_one_the_tools_work_through() {
        let ctx = egui::Context::default();
        let mut app = OpenForgeApp::with_gpu(None);
        app.set_layout(viewport::LayoutKind::Two);
        step(&ctx, &mut app, frame(0.0, egui::pos2(500.0, 350.0), None));
        assert_eq!(app.active_pane, 0, "the left pane is the one at first");

        // The pointer moves into the right-hand pane, and that is the pane
        // the tools work through.
        step(&ctx, &mut app, frame(1.0, egui::pos2(900.0, 350.0), None));
        assert_eq!(app.active_pane, 1, "the pane under the pointer is active");

        // A view change lands in that pane alone: each pane keeps its own
        // camera.
        app.set_view(ViewKind::Front);
        assert_eq!(app.cameras[1].view, ViewKind::Front);
        assert_eq!(app.cameras[0].view, ViewKind::Perspective);
    }

    #[test]
    fn maximizing_gives_the_active_pane_the_whole_area() {
        let ctx = egui::Context::default();
        let mut app = OpenForgeApp::with_gpu(None);
        app.set_layout(viewport::LayoutKind::Four);
        step(&ctx, &mut app, frame(0.0, egui::pos2(500.0, 350.0), None));
        let four = painted_labels(&paint_once(&ctx, &mut app, frame(1.0, egui::pos2(500.0, 350.0), None)));
        assert_eq!(four.iter().filter(|l| l.contains("tris")).count(), 4);

        app.set_maximized(true);
        let one = painted_labels(&paint_once(&ctx, &mut app, frame(2.0, egui::pos2(500.0, 350.0), None)));
        assert_eq!(
            one.iter().filter(|l| l.contains("tris")).count(),
            1,
            "a maximized layout shows one pane: {one:?}"
        );
        app.set_maximized(false);
        let back = painted_labels(&paint_once(&ctx, &mut app, frame(3.0, egui::pos2(500.0, 350.0), None)));
        assert_eq!(back.iter().filter(|l| l.contains("tris")).count(), 4);
    }

    #[test]
    fn find_and_replace_walks_the_objects_by_name() {
        let mut app = OpenForgeApp::with_gpu(None);
        let a = app.scene.create_mesh("Wheel_Left", primitive_box(1.0));
        let b = app.scene.create_mesh("Wheel_Right", primitive_box(1.0));
        let c = app.scene.create_mesh("Body", primitive_box(1.0));

        // The search is a case-insensitive substring, and it finds both
        // wheels and not the body.
        app.find_text = "wheel".into();
        let matches = app.find_matches();
        assert_eq!(matches.len(), 2, "both wheels match");
        assert!(matches.contains(&a) && matches.contains(&b));
        assert!(!matches.contains(&c));

        // Find next walks them, and wraps around.
        app.find_next(true);
        let first = app.selection.selected_nodes().next();
        assert!(first.is_some(), "a match is selected");
        app.find_next(true);
        let second = app.selection.selected_nodes().next();
        assert_ne!(first, second, "the next match is a different object");
        app.find_next(true);
        assert_eq!(
            app.selection.selected_nodes().next(),
            first,
            "and it wraps around"
        );
        // Find previous goes the other way.
        app.find_next(false);
        assert_eq!(app.selection.selected_nodes().next(), second);

        // Replace current renames the object the search landed on — the one
        // the last search found — keeping the rest of the name.
        app.find_replace = "Rim".into();
        let before = app.scene.get(second.unwrap()).unwrap().name.clone();
        app.replace_current();
        assert_eq!(app.scene.get(second.unwrap()).unwrap().name, "Rim_Right");
        // And undo puts the name back.
        app.undo_edit();
        assert_eq!(app.scene.get(second.unwrap()).unwrap().name, before);
    }

    #[test]
    fn replace_all_renames_every_match_and_leaves_the_rest() {
        let mut app = OpenForgeApp::with_gpu(None);
        app.scene.create_mesh("Wheel_Left", primitive_box(1.0));
        app.scene.create_mesh("Wheel_Right", primitive_box(1.0));
        let body = app.scene.create_mesh("Body", primitive_box(1.0));
        app.find_text = "wheel".into();
        app.find_replace = "Rim".into();
        app.replace_all();

        let names: Vec<String> = app.scene.iter().map(|n| n.name.clone()).collect();
        assert!(names.contains(&"Rim_Left".to_string()), "{names:?}");
        assert!(names.contains(&"Rim_Right".to_string()), "{names:?}");
        assert!(names.contains(&"Body".to_string()), "the rest is alone: {names:?}");
        assert_eq!(app.scene.get(body).unwrap().name, "Body");
        // One undo step puts every name back.
        app.undo_edit();
        let names: Vec<String> = app.scene.iter().map(|n| n.name.clone()).collect();
        assert!(names.contains(&"Wheel_Left".to_string()), "{names:?}");
    }

    #[test]
    fn a_search_that_matches_nothing_says_so() {
        let mut app = OpenForgeApp::with_gpu(None);
        app.scene.create_mesh("Body", primitive_box(1.0));
        app.find_text = "nothing called this".into();
        assert!(app.find_matches().is_empty());
        app.find_next(true);
        assert!(
            app.status.contains("No object"),
            "the status says so: {}",
            app.status
        );
        app.replace_all();
        assert!(app.status.contains("Nothing"), "and nothing to replace");
    }

    #[test]
    fn the_weight_brush_paints_the_bone_under_the_cursor() {
        let mut app = OpenForgeApp::with_gpu(None);
        app.scene = Scene::new();
        let id = app.scene.create_mesh("Body", primitive_box(1.0));
        app.selection.select_node(id);
        app.rig_bones = 2;
        app.rig_create();
        let node = app.rig_node.expect("the rig is on a node");
        let mesh = app.scene.get(node).unwrap().mesh().unwrap().clone();
        let world = app.scene.world_matrix(node).unwrap();
        let centre = world.transform_point3(mesh.positions[0]);

        // The brush covers the vertices under it, at full strength, and fades
        // out with the distance.
        app.rig_brush_radius = 0.6;
        app.rig_weight = 0.4;
        let amounts = app.rig_brush_amounts(centre, &mesh, world);
        assert!(!amounts.is_empty(), "the brush covers the vertex under it");
        assert_eq!(amounts[0].0, 0, "the vertex itself is first");
        assert!((amounts[0].1 - 0.4).abs() < 1e-5, "at full strength: {:?}", amounts[0]);
        // Every covered amount is smaller than the first, and no further than
        // the radius away.
        for (vertex, amount) in &amounts {
            assert!(*amount <= 1.0 + 1e-5, "no more than the strength");
            let d = (world.transform_point3(mesh.positions[*vertex as usize]) - centre).length();
            assert!(d <= app.rig_brush_radius + 1e-5, "within the radius");
        }

        // The stroke moves the weight onto the active bone.
        app.rig_bone = 1;
        let before: f32 = app
            .rig_weights
            .as_ref()
            .unwrap()
            .influences(0)
            .unwrap()
            .iter()
            .find(|i| i.bone == 1)
            .map(|i| i.weight)
            .unwrap_or(0.0);
        let changed = app.rig_paint_weights(&amounts);
        assert!(changed > 0, "the stroke moved something");
        let after: f32 = app
            .rig_weights
            .as_ref()
            .unwrap()
            .influences(0)
            .unwrap()
            .iter()
            .find(|i| i.bone == 1)
            .map(|i| i.weight)
            .unwrap_or(0.0);
        assert!(after > before, "the bone took the weight: {before} -> {after}");

        // And a subtracting stroke takes it back.
        app.rig_brush_subtract = true;
        let amounts = app.rig_brush_amounts(centre, &mesh, world);
        app.rig_paint_weights(&amounts);
        let back: f32 = app
            .rig_weights
            .as_ref()
            .unwrap()
            .influences(0)
            .unwrap()
            .iter()
            .find(|i| i.bone == 1)
            .map(|i| i.weight)
            .unwrap_or(0.0);
        assert!(back < after, "and the stroke took it away again: {after} -> {back}");
    }

    /// The lowest corner of an OBJ file's vertices.
    fn obj_min(path: &std::path::Path) -> Vec3 {
        let text = std::fs::read_to_string(path).expect("the obj reads back");
        let mut min = Vec3::splat(f32::INFINITY);
        for line in text.lines() {
            let Some(rest) = line.strip_prefix("v ") else {
                continue;
            };
            let n: Vec<f32> = rest
                .split_whitespace()
                .filter_map(|t| t.parse().ok())
                .collect();
            if n.len() >= 3 {
                min = min.min(Vec3::new(n[0], n[1], n[2]));
            }
        }
        min
    }

    #[test]
    fn an_export_writes_the_object_where_it_stands() {
        // The same box twice: once at the origin, once five units along X.
        let mut reference = OpenForgeApp::with_gpu(None);
        reference.scene = Scene::new();
        let id = reference.scene.create_mesh("Cube", primitive_box(2.0));
        reference.selection.select_node(id);
        let reference_path = temp_path("obj");
        reference.export_selected_with(reference_path.clone(), FileOptions::default());
        assert!(reference_path.exists(), "the host filter wrote the file");
        let reference_min = obj_min(&reference_path);

        let mut app = OpenForgeApp::with_gpu(None);
        app.scene = Scene::new();
        let id = app.scene.create_mesh("Cube", primitive_box(2.0));
        if let Ok(node) = app.scene.get_mut(id) {
            node.transform.translation = Vec3::new(5.0, 0.0, 0.0);
        }
        app.selection.select_node(id);
        let path = temp_path("obj");
        app.export_selected_with(path.clone(), FileOptions::default());
        assert!(path.exists(), "the host filter wrote the file");

        // The cube landed where it stands, and only along X.
        let min = obj_min(&path);
        assert!(
            (min.x - reference_min.x - 5.0).abs() < 1e-4,
            "the cube moved along X: {min:?} vs {reference_min:?}"
        );
        assert!((min.y - reference_min.y).abs() < 1e-4, "and nowhere else: {min:?}");
        assert!((min.z - reference_min.z).abs() < 1e-4, "and nowhere else: {min:?}");

        // A turned and stretched object turns with it: the box's long axis,
        // which lay along X, now lies along Z.
        if let Ok(node) = app.scene.get_mut(id) {
            node.transform.scale = Vec3::new(2.0, 1.0, 1.0);
            node.transform.rotation = glam::Quat::from_rotation_y(std::f32::consts::FRAC_PI_2);
        }
        let turned_path = temp_path("obj");
        app.export_selected_with(turned_path.clone(), FileOptions::default());
        let turned = obj_min(&turned_path);
        assert!(
            (turned.z - (reference_min.z - 1.0)).abs() < 1e-4,
            "the long axis lies along Z now: {turned:?} vs {reference_min:?}"
        );
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(&reference_path);
        let _ = std::fs::remove_file(&turned_path);
    }

    #[test]
    fn shaving_a_selected_face_shrinks_the_solid_in_one_undo_step() {
        let (mut app, _seed) = app_ready_to_move();
        // The boolean engine needs an outward-wound closed solid. The app's
        // primitive_box fixture winds its faces inward, so flip them here and
        // recompute the flat normals before handing it to the CSG.
        let mut box_mesh = primitive_box(2.0);
        for f in &mut box_mesh.faces {
            f.corners.reverse();
        }
        box_mesh.compute_flat_normals();
        let id = app.scene.create_mesh("Shave box", box_mesh);
        let before = app.scene.get(id).unwrap().mesh().unwrap().clone();
        let volume_before = openforge_boolean::mesh_volume(&before);
        // The box's upward face shaves cleanly; any face index with an outward
        // normal works, so pick the one the test mesh actually has at the top.
        let top = before
            .faces
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| {
                let ny = |f: &openforge_core::mesh::Face| {
                    let p: Vec<Vec3> = f
                        .corners
                        .iter()
                        .map(|c| before.positions[c.position as usize])
                        .collect();
                    (p[1] - p[0]).cross(p[2] - p[0]).normalize_or_zero().y
                };
                ny(a).partial_cmp(&ny(b)).unwrap_or(std::cmp::Ordering::Equal)
            })
            .map(|(i, _)| i as u32)
            .expect("the box has faces");
        app.selection.level = SelectLevel::Face;
        app.selection.set_elements(id, [top]);
        app.shave_depth = 0.25;

        app.shave_selected_face();
        assert!(app.status.contains("Shaved face"), "{}", app.status);
        let after = app.scene.get(id).unwrap().mesh().unwrap().clone();
        let volume_after = openforge_boolean::mesh_volume(&after);
        assert!(
            volume_after < volume_before - 0.1,
            "{volume_after} should be less than {volume_before}"
        );
        assert!(openforge_boolean::is_watertight(&after), "the shaved solid is closed");

        app.undo_edit();
        let restored = app.scene.get(id).unwrap().mesh().unwrap().clone();
        assert!(
            (openforge_boolean::mesh_volume(&restored) - volume_before).abs() < 1e-3,
            "one undo restores the original solid"
        );
    }

}
