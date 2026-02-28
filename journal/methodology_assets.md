# Methodology Assets: Cardiovascular Digital Twin

This document contains the structural elements (tables, descriptions for diagrams) that will be integrated into the research paper and PROJECT_BOOK.md.

## 📊 Table 1: Simulation Parameters
| Parameter | Value | Description |
| :--- | :--- | :--- |
| **Time Step ($\Delta t$)** | 0.1 s | Granularity of physics calculation |
| **Engine Force ($\alpha$)** | 40.0 N | Max thrust capacity of the nanobot |
| **Biomarker Decay ($\lambda$)** | 0.05 | Rate of signal dissipation over distance |
| **Pulse Frequency ($f$)** | 1.2 Hz | Equivalent to 72 BPM heart rate |
| **Search Space** | 100x100x100 mm | External 3D volume around the heart |

## 📐 Diagram 1: Quadratic Bezier Geometry
**Concept:** A Quadratic Bezier curve is defined by three points: $P_0$ (Start), $P_1$ (Control), and $P_2$ (End).
- **Layman Term:** It's like a "magnetic curve". The path starts at $P_0$, heads toward $P_1$, but eventually lands at $P_2$.
- **Use Case:** We use these to generate "Spline Tubes". By sweeping a circle along this curve, we create smooth, organic-looking blood vessels like the Aorta and Coronary Arteries.

## 🐚 Diagram 2: Ellipsoid-Shell Chambers
**Concept:** The chambers (RA, RV, LA, LV) are modeled as hollow, stretched spheres.
- **Layman Term:** Imagine a deflated, stretched football. 
- **Non-linear Boundary:** The surface is defined by $(x/a)^2 + (y/b)^2 + (z/c)^2 = 1$. The nanobot navigates the "Outer Space" (where the formula > 1) searching for a biomarker resting on the shell itself.

## 🔄 Flowchart: System Architecture
```mermaid
graph TD
    A[Reset Simulation] --> B[Place Biomarker on Chamber Surface]
    B --> C[Initialize Nanobot in Outer Pool]
    C --> D{Simulation Step}
    D --> E[Calculate Pulsatile Flow Force]
    D --> F[Sense Biomarker Gradient]
    D --> G[Apply Engine Thrust]
    E & F & G --> H[Update Newtonian Position]
    H --> I{Arrived at Target?}
    I -- No --> D
    I -- Yes --> J[Diffuse Biomarker & Disintegrate]
    J --> K[Log Results to CSV]
```
