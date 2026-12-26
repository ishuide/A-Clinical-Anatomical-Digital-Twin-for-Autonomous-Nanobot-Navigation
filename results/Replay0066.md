# Moving arteries and VMR 0066 replay

## Scope

The patient scan provides one anatomical snapshot. The render combines a coronary surface from the VMR 0066 model and a CT-derived tissue envelope. The envelope uses a manually bounded volume, thresholding, smoothing and an interpolated support surface. Some distal branches remain exposed. The contrast-filled blood pool is an optional hidden mesh. Valve leaflets and individual chambers have no verified segmentation. Motion uses a prescribed contraction and twist in Blender. There is no measured cardiac motion, tissue mechanics or interaction between robots.

The simulation now uses changing luminal radii during sensing, both stages of near-wall integration and collision projection. Velocity includes radial expansion and contraction from the network area ratio. Arterial centreline locations, hydraulic resistance and branch association remain based on the reference tree. This reduced model has no resolved three-dimensional junction flow. Enabling both network_enabled and moving_walls on an environment before reset activates this model. Both remain off in the reference benchmark.

## Replay check

At rest with seed 1000, the first recorded successful LAD trajectory had 71 of 1,376 centre samples outside the archived surface. Maximum excursion was 0.2143 mm. A separate constrained rerun used identical settings and applied the archived static lumen as an additional projection constraint. It reached the target with 0 of 1,401 centres outside. Minimum centre-to-wall distance was 0.0050006 mm, essentially the robot radius. A centre inside the mesh does not establish contact-free travel. This comparison tests geometric consistency against the same source anatomy. It cannot establish accuracy against an independently tracked device. The mesh projection applies only to the replay.

The film shows 700 ms of simulated time over 121 frames at 24 fps. The cyan point is an enlarged on-screen locator projected from the simulated trajectory through the deformed surface. Its position was verified in all decoded frames. No still photos or clips from another patient are interleaved.

## Reproduction

From the project root, use the existing virtual environment. Run scripts/heart66.py with the archived VMR 0066 ZIP and source contours, followed by scripts/constrain66.py. Run Blender 5.3 in background with scripts/render66.py and the argument --movie after --. Use an empty frames folder for a changed scene. Open results/ct66/Heart0066.blend in background with scripts/check66.py to verify projection. Encode frames f0001.png through f0121.png sequentially at 24 fps with FFmpeg H.264 and yuv420p.

Run scripts/moving_cohort.py to resume the 34,320-episode comparison and scripts/offset_trial.py for the separate 4,160-episode trial. Preserve the cache directories for a resume and use new directories if inputs change. Run scripts/moving_report.py to regenerate MovingWalls.md and Offset.md. The reports show only methods with all 1,040 episodes in the corresponding condition. The fresh offset trial uses 20 different seeds on the same nine anatomies. The original Graph-Guided controller remains the default.

## Evidence still missing

An independent tracked trajectory with image registration and timing, a measured patient flow waveform and time-resolved cardiac images are needed to quantify physical error and validate motion. The archived flow files are simulation boundary inputs. No patient-specific valve movement or experimental microrobot performance is inferred from those files. The incomplete inlet and unmodelled grafts in 0076 remain unchanged.
