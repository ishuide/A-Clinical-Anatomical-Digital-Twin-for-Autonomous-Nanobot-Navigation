
## Reproduce the resting-flow close-up

The film follows a selected successful joint position-and-phase run in VMR 0073, seed 1000. The run uses Graph-Guided steering and resting flow. The camera tracks substeps through the LCx. Its 0.60 s trajectory is shown with nonuniform slow motion. The surface is reconstructed from the centreline and radii, with 0.11 mm raster spacing and smoothing for display. The texture, surface bands, orientation, lighting and red-cell motion are artistic. The metallic sphere is a visual proxy. The simulation computes translation of a 5 µm-radius sphere. It does not model cell interactions, robot fabrication, a contracting patient heart or physical imaging.

Run the following commands from the project root with the project Python and Blender 5.3. The compositor expects Windows Segoe UI and an FFmpeg path.

1. Run `scripts/release_study.py` for the six designs. Use a clean results/release directory for a new protocol because complete batches are reused by filename.
2. Run `scripts/release_control.py` for passive drift at matched release, followed by `scripts/release_report.py`. Existing controls require the nine original cohort cache files.
3. Run `scripts/capture_lcx.py` to export the path and reconstruct the lumen.
4. Run Blender with `-b -P scripts/lcx_scene.py -- --video` to build the editable scene and render 264 PNG frames. The script targets an OptiX GPU.
5. Run `scripts/finish_lcx.py` with the FFmpeg executable path to add the projected locator and telemetry. The Blender scene contains the underlying shots. The captions and route map are added during compositing.
