# Geometry Formats and the Blender-to-Python Workflow

How Cardio-Env stores vessel geometry, why each format is used where it is, and the workflow
that takes the anatomy from Blender into the Python simulation. Every number below was measured
on the files in `exported_assets/` (procedural tree, Blender 5.3.0 export).

---

## 1. The formats at a glance

| | **STL** | **OBJ** (+ MTL) | **VTK / VTP** | **Topology JSON** |
|---|---|---|---|---|
| **What it stores** | Triangles only: 3 corners + 1 normal each | Vertices, faces (any polygon), normals, texture coords; materials in a side `.mtl` file | Points, cells **and data arrays on them** (scalars, vectors) | Graph of nodes and vessel segments; each segment's centreline points and local radii |
| **Encoding here** | Binary | Text | XML with compressed binary blocks | Text (JSON) |
| **Shared vertices** | No: every triangle repeats its corners | Yes: faces index a vertex list | Yes | n/a |
| **Units** | None recorded | None recorded | None recorded | `"units": "meters"` written in the file |
| **File in this repo** | `coronary_lumen.stl`, `heart_myocardium.stl` | `coronary_lumen.obj` + `.mtl` | `coronary_lumen_flow.vtp` | `coronary_topology.json` |
| **Measured size** | 6.82 MB (lumen) | 7.40 MB | 1.92 MB | 31 KB |
| **Measured content** | 136,372 triangles, watertight, 1 body | 68,188 vertices, 67,658 normals, 68,186 quads, no texture coords; the `.mtl` holds no materials | Same 68,188-point surface + `velocity_m_s` (3-vector) and `speed_m_s` per point | 10 nodes, 9 segments, Murray-law error per bifurcation |
| **Read with** | `trimesh`, `pyvista`, Blender, slicers | `trimesh`, `pyvista`, Blender, most 3D tools | `pyvista` / VTK, ParaView | `json` + `networkx` |
| **Role in Cardio-Env** | Lumen inside/outside test (optional); 3D renders; 3D printing | Interchange copy of the lumen | Flow-field visualisation | **The geometry the physics runs on** |

The STL size checks out by hand: a binary STL is an 80-byte header, a 4-byte triangle count and
50 bytes per triangle, so 84 + 50 × 136,372 = 6,818,684 bytes, which is exactly the file size.

## 2. Strengths and weaknesses for this project

**STL**
- Good: the simplest format, readable by everything, and the standard for 3D printing (vessel
  phantoms). Easy to check that a lumen is closed (watertight) and in one piece.
- Bad: surface only. No units, no colour, no data, no topology (it does not know which triangles
  belong to which branch). Repeated corners make it larger than it needs to be.

**OBJ**
- Good: shared vertices and normals, so smooth shading survives; keeps Blender's quads; text, so it
  can be inspected by eye; materials and textures available for rendering.
- Bad: text is slow and large (7.40 MB, the biggest file here); still no units and no
  per-point simulation data. Here it adds nothing the STL lacks for physics.

**VTK / VTP**
- Good: the only one of the three that carries **data on the geometry**: here the velocity
  vector and speed at every surface point, which ParaView can colour and draw as arrows. Compressed,
  so the smallest mesh file (1.92 MB for the same surface plus two data arrays).
- Bad: tied to the VTK ecosystem; not used by Blender or 3D printers; regenerated, not kept
  in git (`exported_assets/*.vtp` is ignored).

**Topology JSON (centreline graph)**
- Good: tiny (31 KB), human-readable, records units, and holds exactly what the physics needs:
  which vessel joins which, the centreline and the radius at each point.
- Bad: assumes vessels are tubes with a circular cross-section; it cannot describe a lumen whose
  shape is irregular (for example an eccentric plaque).

## 3. Why the physics uses the centreline graph, not a mesh

Every simulation step asks three questions about the robot's position: *which vessel am I in,
how far am I from its centreline, and what is the radius here?* With the centreline graph each
answer comes from one vectorised projection onto all 252 short centreline pieces plus a radius
interpolation (`DigitalVascularEnv.query_geometry`). The same graph gives the bifurcation structure that the
flow split and the Graph-Guided planner need.

A mesh can answer only "inside or outside", and that answer means ray casting against 136,372
triangles. The voxel remesh is also 0.20 mm coarse, while the robot is 5 µm in radius, so the
mesh surface is far too rough to resolve wall contact at the robot's scale. Wall contact is
therefore computed from the centreline radius. The STL is loaded only when asked
(`load_trimesh=True`), as an independent cross-check that a point is inside the lumen.

**Rule of thumb:**
- physics and planning → topology JSON;
- inside/outside check, 3D printing, quick renders → STL;
- moving the model between 3D tools → OBJ;
- results with data on the surface (velocity, pressure, shear) → VTP.

## 4. The Blender-to-Python workflow

```mermaid
flowchart LR
    A["smoke_blender_export.py<br/>(runs inside Blender)"] -->|"bpy: NURBS curves,<br/>bevel to tubes"| B["Branch meshes"]
    B -->|"join + 0.20 mm voxel remesh<br/>+ corrective smooth<br/>+ drop stray islands"| C["One watertight lumen"]
    A -->|"centrelines + radii<br/>sampled from the same curves"| D["coronary_topology.json"]
    C --> E["coronary_lumen.stl / .obj<br/>heart_myocardium.stl"]
    D --> F["cardio_env.DigitalVascularEnv<br/>(physics, hydraulics, planners)"]
    E --> G["smoke_python_verify.py<br/>checks + flow-field VTP + render"]
    F --> G
    F --> H["Benchmarks, RL training,<br/>scripts/render_figures.py"]
```

**Step 1: build the anatomy in Blender** (Blender is used for modelling only, never for physics)

```powershell
D:\Blender\blender.exe --background --python smoke_blender_export.py
```

- Sculpts the heart and aortic root, then draws each coronary branch as a NURBS curve on the
  heart surface (LMCA → LAD + LCx → D1, D2, OM1, with a stenosis on the distal LAD).
- Gives each curve a radius (bevel) and converts it to a tube mesh.
- Joins all tubes and **voxel-remeshes** them at 0.20 mm into one closed surface, smooths it,
  and deletes any detached fragments, so the lumen is a single watertight body.
- Samples each branch's centreline and local radius **from the same curves** and writes them,
  with the branch graph and the Murray-law error at each bifurcation, to `coronary_topology.json`
  in metres.
- Exports `coronary_lumen.stl`, `coronary_lumen.obj` and `heart_myocardium.stl`.

**Step 2: check the export in Python**

```powershell
.venv\Scripts\python.exe smoke_python_verify.py
```

- Loads the graph and prints whether it is a directed acyclic graph, plus the branch path from
  the root to each outlet.
- Loads the STL with `trimesh` and asserts it is **watertight and a single body**.
- Containment test: a point on the LMCA centreline must be inside the lumen, and a point far
  away must be outside.
- Writes `coronary_lumen_flow.vtp` (the lumen surface with a sample velocity field) and a
  3D render, `demo_bifurcation.png`.

**Step 3: simulate.** `DigitalVascularEnv` reads `coronary_topology.json`, builds the hydraulic
network (Poiseuille resistance per segment, flow split at each bifurcation) and serves geometry
queries to the robot physics, the Gym environment and the planners.

**Rules that keep it reproducible**
- The JSON and the meshes come from **one** Blender run, so they always match; regenerate both
  together and never hand-edit either (see `AGENTS.md`).
- Everything is in metres. STL and OBJ do not store units, so the convention lives in the
  JSON's `units` field and in this document.
- STL and OBJ are tracked with Git LFS (`.gitattributes`); generated VTP and PNG files are ignored.

## 4a. End-to-end run (11 Dec 2026)

The full route was re-run from scratch in a separate folder, so the tracked files were not touched:

| Step | Result |
|---|---|
| Blender 5.3.0 export (`--background --factory-startup`) | Finished in 4 s; Murray errors 2.8 / 4.5 / 5.3 / 4.2 % at the four bifurcations |
| Compare with the committed files (SHA-256) | `coronary_topology.json`, `coronary_lumen.stl`, `coronary_lumen.obj`, `heart_myocardium.stl` all **bit-identical** |
| `smoke_python_verify.py` | Pass: 10 nodes, 9 edges, DAG; STL watertight, 1 body, 136,372 faces; containment correct; VTP written (1,918,620 B) |
| Simulation on the fresh geometry | 100 episodes (Passive Drift and Graph-Guided × 5 outlets × seeds 1000–1004 × Resting and Balloon 2 %) gave **identical outcomes and trajectories** to the same 100 episodes on the committed geometry |

This shows that the export is deterministic and that the committed assets are exactly what the
script produces. The 100 episodes check the pipeline only; benchmark numbers come from
`results/phase4_benchmark.md`.

## 5. The second route: patient trees without Blender

The 9 patient trees (SimVascular Vascular Model Repository) skip Blender completely.
`scripts/import_vmr_cohort.py` reads each project's `.svproj` and `.ctgr` segmentation contours
(as XML) and turns each contour stack into a centreline with radii. It cleans the data (removing a
stray out-and-back contour, for example) and writes the same topology-JSON format to
`exported_assets/vmr_cohort/`. No mesh is involved: the simulation needs only the graph, and
`scripts/render_figures.py` draws these trees as tubes rebuilt from the centreline and radii.
Because both routes produce the same JSON, Blender-made and patient anatomies run through
identical physics.

## 6. Known limitations

- Circular cross-sections only: the JSON cannot represent irregular lumen shapes.
- The 0.20 mm voxel remesh smooths sharp features at bifurcations; the mesh is for visuals and
  inside/outside checks, not for resolving the wall at the robot's 5 µm scale.
- The VTP velocity field is a visualisation sample written by `smoke_python_verify.py`; the
  simulation evaluates flow analytically at each step and does not read it.
- None of the mesh formats store units, so files from outside tools must be checked for mm vs m
  before use.
