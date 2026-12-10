"""
Ingest a multi-patient cohort of human left coronary trees from the NIH SimVascular VMR
(https://www.vascularmodel.com/) into exported_assets/vmr_cohort/<model_id>.json.

Strict patient-level split:
  - PATIENT_EVAL_MODELS:  ("0066_H_CORO_H", "0076_H_CORO_CAD")  [held out for evaluation only]
  - PATIENT_TRAIN_MODELS: ("0073_H_CORO_H", "0075_H_CORO_CAD", "0068_H_CORO_KD",
                           "0070_H_CORO_KD", "0147_H_CORO_SVGD", "0169_H_CORO_KD",
                           "0170_H_CORO_KD")
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import time
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree as ET

import networkx as nx
import numpy as np

from cardio_env.digital_env import DigitalVascularEnv

VMR_CSV_URL = "https://www.vascularmodel.com/dataset/dataset-svprojects.csv"

PATIENT_EVAL_MODELS: tuple[str, ...] = ("0066_H_CORO_H", "0076_H_CORO_CAD")
PATIENT_TRAIN_MODELS: tuple[str, ...] = (
    "0073_H_CORO_H",
    "0075_H_CORO_CAD",
    "0068_H_CORO_KD",
    "0070_H_CORO_KD",
    "0147_H_CORO_SVGD",
    "0169_H_CORO_KD",
    "0170_H_CORO_KD",
)


@dataclass(frozen=True)
class BranchSpec:
    """One raw or concatenated branch in a SimVascular VMR left coronary tree."""

    ctgr_parts: tuple[str, ...]  # 1 or 2 .ctgr stems concatenated proximally -> distally
    parent_ctgr: str | None      # ctgr_parts[0] name of parent branch, or None for root trunk
    edge_prefix: str             # clean edge name prefix (e.g. 'D1', 'LCx')
    tip_name: str                # outlet node name if terminal, else downstream tip label


# Verified left-coronary branch maps for each VMR model (cm -> m).
COHORT_SPECS: dict[str, list[BranchSpec]] = {
    "0066_H_CORO_H": [
        BranchSpec(("LAD",), None, "LAD", "lad_dist_tip"),
        BranchSpec(("LCX",), "LAD", "LCx", "lcx_dist_tip"),
        BranchSpec(("LAD_b1",), "LAD", "D1", "d1_tip"),
        BranchSpec(("LAD_b3",), "LAD", "D2", "d2_tip"),
        BranchSpec(("LCX_b2",), "LCX", "OM1", "om1_tip"),
        BranchSpec(("LCX_b4",), "LCX", "OM2", "om2_tip"),
    ],
    "0073_H_CORO_H": [
        BranchSpec(("lc1_dest",), None, "LAD", "lad_dist_tip"),
        BranchSpec(("lc2_dest",), "lc1_dest", "LCx", "lcx_dist_tip"),
        BranchSpec(("lc1_sub1_dest",), "lc1_dest", "D1", "d1_tip"),
        BranchSpec(("lc1_sub2_dest",), "lc1_dest", "D2", "d2_tip"),
        BranchSpec(("lc1_sub3_dest",), "lc1_dest", "D3", "d3_tip"),
        BranchSpec(("lc2_sub1_dest",), "lc2_dest", "OM1", "om1_tip"),
    ],
    "0075_H_CORO_CAD": [
        BranchSpec(("lc1_fix",), None, "LAD", "lad_dist_tip"),
        BranchSpec(("lc2",), "lc1_fix", "LCx", "lcx_dist_tip"),
        BranchSpec(("lc1_sub2",), "lc1_fix", "D1", "d1_tip"),
        BranchSpec(("lc1_sub3",), "lc1_fix", "D2", "d2_tip"),
        BranchSpec(("lc1_sub3_sub1",), "lc1_sub3", "D2_b1", "d2_b1_tip"),
        BranchSpec(("lc2_sub1",), "lc2", "OM1", "om1_tip"),
        BranchSpec(("lc2_sub2",), "lc2", "OM2", "om2_tip"),
    ],
    "0076_H_CORO_CAD": [
        BranchSpec(("lc1_segment", "lc1"), None, "LAD", "lad_dist_tip"),
        BranchSpec(("lc1_sub1",), "lc1_segment", "LCx", "lcx_dist_tip"),
        BranchSpec(("lc1_sub1_sub1",), "lc1_sub1", "OM1", "om1_tip"),
        BranchSpec(("lc1_sub2",), "lc1_segment", "D1", "d1_tip"),
        BranchSpec(("lc1_sub3",), "lc1_segment", "D2", "d2_tip"),
        BranchSpec(("lc1_sub4",), "lc1_segment", "D3", "d3_tip"),
    ],
    "0068_H_CORO_KD": [
        BranchSpec(("left(11)",), None, "LAD", "lad_dist_tip"),
        BranchSpec(("left(13)",), "left(11)", "LCx", "lcx_dist_tip"),
        BranchSpec(("left(12)",), "left(11)", "D1", "d1_tip"),
        BranchSpec(("left(14)",), "left(11)", "D2", "d2_tip"),
        BranchSpec(("left(16)",), "left(13)", "OM1", "om1_tip"),
        BranchSpec(("left(17)",), "left(13)", "OM2", "om2_tip"),
    ],
    "0070_H_CORO_KD": [
        BranchSpec(("left_coronary",), None, "LAD", "lad_dist_tip"),
        BranchSpec(("left(2)",), "left_coronary", "LCx", "lcx_dist_tip"),
        BranchSpec(("left(4)",), "left_coronary", "D1", "d1_tip"),
        BranchSpec(("left(5)",), "left_coronary", "D2", "d2_tip"),
        BranchSpec(("left(11)",), "left(2)", "OM1", "om1_tip"),
        BranchSpec(("left(12)",), "left(2)", "OM2", "om2_tip"),
    ],
    "0147_H_CORO_SVGD": [
        BranchSpec(("lca_1", "lca_1b"), None, "LAD", "lad_dist_tip"),
        BranchSpec(("lca_3",), "lca_1", "LCx", "lcx_dist_tip"),
        BranchSpec(("lca_2",), "lca_1", "D1", "d1_tip"),
        BranchSpec(("lca_2a",), "lca_3", "OM1", "om1_tip"),
        BranchSpec(("lca_2a_2",), "lca_2a", "OM1_b1", "om1_b1_tip"),
    ],
    "0169_H_CORO_KD": [
        BranchSpec(("left1",), None, "LAD", "lad_dist_tip"),
        BranchSpec(("left2",), "left1", "LCx", "lcx_dist_tip"),
        BranchSpec(("left4",), "left1", "D1", "d1_tip"),
        BranchSpec(("left5",), "left1", "D2", "d2_tip"),
        BranchSpec(("left3",), "left2", "OM1", "om1_tip"),
    ],
    "0170_H_CORO_KD": [
        BranchSpec(("lca1",), None, "LAD", "lad_dist_tip"),
        BranchSpec(("lca2",), "lca1", "LCx", "lcx_dist_tip"),
        BranchSpec(("lca5",), "lca1", "D1", "d1_tip"),
        BranchSpec(("lca3",), "lca2", "OM1", "om1_tip"),
        BranchSpec(("lca4",), "lca2", "OM2", "om2_tip"),
    ],
}


class _HttpRangeFile(io.RawIOBase):
    """Seekable HTTP Range reader so only .svproj and .ctgr files are fetched from large VMR zips."""

    def __init__(self, url: str) -> None:
        self.url = url
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            self.size = int(resp.headers["Content-Length"])
        self.pos = 0

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def seek(self, off: int, whence: int = 0) -> int:
        if whence == 0:
            self.pos = off
        elif whence == 1:
            self.pos += off
        else:
            self.pos = self.size + off
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if n == 0 or self.pos >= self.size:
            return b""
        end = min(self.size - 1, self.pos + n - 1) if n > 0 else self.size - 1
        for attempt in range(3):
            try:
                req = urllib.request.Request(
                    self.url,
                    headers={"User-Agent": "Mozilla/5.0", "Range": f"bytes={self.pos}-{end}"},
                )
                with urllib.request.urlopen(req, timeout=45) as resp:
                    data = resp.read()
                self.pos += len(data)
                return data
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(1.5)
        return b""


def _parse_sv_xml(raw_bytes: bytes) -> ET.Element:
    txt = re.sub(r"<\?xml[^>]*\?>", "", raw_bytes.decode("utf-8", "ignore"))
    return ET.fromstring(f"<svroot>{txt}</svroot>")


def _load_ctgr_file(ctgr_path: Path) -> tuple[np.ndarray, np.ndarray]:
    root = _parse_sv_xml(ctgr_path.read_bytes())
    pts, rads = [], []
    for ctr in root.findall(".//contour"):
        cpts = np.array(
            [
                [float(p.attrib["x"]), float(p.attrib["y"]), float(p.attrib["z"])]
                for p in ctr.findall("./contour_points/point")
            ],
            dtype=np.float64,
        )
        if len(cpts) >= 3:
            center = cpts.mean(axis=0)
            radius_cm = float(np.mean(np.linalg.norm(cpts - center[None, :], axis=1)))
            pts.append(center * 0.01)  # cm -> m
            rads.append(radius_cm * 0.01)
    if len(pts) < 2:
        raise ValueError(f"{ctgr_path.name} has fewer than 2 contours")
    return np.asarray(pts, dtype=np.float64), np.asarray(rads, dtype=np.float64)


def _drop_spike_contours(
    pts: np.ndarray, rads: np.ndarray, label: str = "", jump_factor: float = 5.0
) -> tuple[np.ndarray, np.ndarray]:
    """
    Remove interior contours that jump out and straight back (a stray contour from another path).

    Contour i is a spike when both of its gaps exceed `jump_factor` x the branch's median contour
    spacing and its two neighbours are closer to each other than half the shorter gap. In the VMR
    cohort this matches exactly one contour: 0075_H_CORO_CAD lc1_fix index 1, which sits on the
    unrelated `lc1_test` path 93 mm away.
    """
    if len(pts) < 3:
        return pts, rads
    gaps = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    med = float(np.median(gaps))
    keep = np.ones(len(pts), dtype=bool)
    for i in range(1, len(pts) - 1):
        a, b = float(gaps[i - 1]), float(gaps[i])
        across = float(np.linalg.norm(pts[i + 1] - pts[i - 1]))
        if a > jump_factor * med and b > jump_factor * med and across < 0.5 * min(a, b):
            keep[i] = False
            print(f"[spike] {label} contour {i}: jumps {a * 1e3:.1f} / {b * 1e3:.1f} mm (median {med * 1e3:.2f} mm)")
    return pts[keep], rads[keep]


def _resample_polyline(
    pts: np.ndarray, rads: np.ndarray, max_step_m: float = 2.5e-3, min_pts: int = 8
) -> tuple[np.ndarray, np.ndarray]:
    diffs = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(diffs)])
    total = float(arc[-1])
    if total <= 1e-9:
        raise ValueError("Zero-length polyline")
    n_pts = max(min_pts, int(np.ceil(total / max_step_m)) + 1)
    s_new = np.linspace(0.0, total, n_pts)
    new_pts = np.column_stack([np.interp(s_new, arc, pts[:, k]) for k in range(3)])
    new_rads = np.interp(s_new, arc, rads)
    return new_pts, new_rads


def _trim_and_prepend_junction(
    par_pts: np.ndarray, j_idx: int, pts: np.ndarray, rads: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    j_pt = par_pts[j_idx]
    t_par = par_pts[j_idx] - par_pts[max(0, j_idx - 1)]
    t_par = t_par / max(float(np.linalg.norm(t_par)), 1e-12)
    d_distal = pts[min(4, len(pts) - 1)] - j_pt
    d_distal = d_distal / max(float(np.linalg.norm(d_distal)), 1e-12)

    start_k = 0
    for k in range(len(pts) - 1):
        v = pts[k] - j_pt
        if float(np.dot(v, d_distal)) > 0.0 and float(np.dot(v, t_par)) > 0.0:
            start_k = k
            break
    else:
        for k in range(len(pts) - 1):
            if float(np.dot(pts[k] - j_pt, d_distal)) > 0.0:
                start_k = k
                break

    tp = pts[start_k:]
    tr = rads[start_k:]
    if float(np.linalg.norm(tp[0] - j_pt)) <= 1e-6:
        return tp, tr
    return np.vstack([j_pt[None, :], tp]), np.concatenate([[tr[0]], tr])


def _ensure_model_ctgrs(model_id: str, raw_root: Path) -> Path:
    model_dir = raw_root / model_id
    seg_dir = model_dir / "Segmentations"
    if seg_dir.exists() and any(seg_dir.glob("*.ctgr")):
        return model_dir
    zip_path = raw_root / f"{model_id}.zip"
    if zip_path.exists():
        with zipfile.ZipFile(zip_path) as zf:
            for name in zf.namelist():
                if name.endswith(".svproj") or name.endswith(".ctgr"):
                    rel = name.split("/", 1)[-1] if "/" in name else name
                    out = model_dir / rel
                    out.parent.mkdir(parents=True, exist_ok=True)
                    out.write_bytes(zf.read(name))
        return model_dir

    url = f"https://www.vascularmodel.com/svprojects/{model_id}.zip"
    print(f"Fetching {url} (.svproj/.ctgr via HTTP Range)...", flush=True)
    hf = _HttpRangeFile(url)
    with zipfile.ZipFile(hf) as zf:
        for name in zf.namelist():
            if name.endswith(".svproj") or name.endswith(".ctgr"):
                rel = name.split("/", 1)[-1] if "/" in name else name
                out = model_dir / rel
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(zf.read(name))
    return model_dir


def build_model_topology(model_id: str, specs: list[BranchSpec], raw_root: Path, out_dir: Path) -> dict:
    """Convert one VMR patient's left coronary segmentations into a validated Cardio-Env DAG JSON."""
    model_dir = _ensure_model_ctgrs(model_id, raw_root)
    seg_dir = model_dir / "Segmentations"

    raw_branches: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    spec_by_key: dict[str, BranchSpec] = {}
    for sp in specs:
        pts_list, rads_list = [], []
        for part in sp.ctgr_parts:
            p, r = _load_ctgr_file(seg_dir / f"{part}.ctgr")
            p, r = _drop_spike_contours(p, r, label=f"{model_id}/{part}")
            pts_list.append(p)
            rads_list.append(r)
        key = sp.ctgr_parts[0]
        raw_branches[key] = (np.vstack(pts_list), np.concatenate(rads_list))
        spec_by_key[key] = sp

    root_key = next(sp.ctgr_parts[0] for sp in specs if sp.parent_ctgr is None)
    origin = raw_branches[root_key][0][0].copy()
    for key in list(raw_branches):
        p, r = raw_branches[key]
        raw_branches[key] = (p - origin, r)

    # Trim and snap each child branch onto its parent branch's closest interior contour index.
    children_of: dict[str, list[tuple[int, str]]] = {k: [] for k in raw_branches}
    split_indices: dict[str, dict[str, int]] = {k: {} for k in raw_branches}

    # Process topologically (parents before children) so parent arrays have stable indices.
    order = [sp.ctgr_parts[0] for sp in specs]
    for key in order:
        sp = spec_by_key[key]
        if sp.parent_ctgr is None:
            continue
        pp, _ = raw_branches[sp.parent_ctgr]
        cp, cr = raw_branches[key]
        # Attach at an interior parent index [1, len(pp)-2] unused by existing splits
        dists = np.linalg.norm(pp[1:-1] - cp[0][None, :], axis=1)
        idx = int(np.argmin(dists)) + 1
        used = set(split_indices[sp.parent_ctgr].values())
        if idx in used:
            candidates = sorted(range(1, len(pp) - 1), key=lambda i: float(np.linalg.norm(pp[i] - cp[0])))
            idx = next(c for c in candidates if c not in used)
        split_indices[sp.parent_ctgr][key] = idx
        children_of[sp.parent_ctgr].append((idx, key))

    for key in order:
        sp = spec_by_key[key]
        if sp.parent_ctgr is None:
            continue
        pp, _ = raw_branches[sp.parent_ctgr]
        idx = split_indices[sp.parent_ctgr][key]
        cp, cr = raw_branches[key]
        old_p1 = cp[1] if len(cp) > 1 else cp[0]
        new_p, new_r = _trim_and_prepend_junction(pp, idx, cp, cr)
        raw_branches[key] = (new_p, new_r)
        # Re-anchor any children of `key` to `new_p` indices
        if children_of[key]:
            _ = old_p1
            recomputed: list[tuple[int, str]] = []
            used_child: set[int] = set()
            for _, gchild in sorted(children_of[key]):
                gp, _ = raw_branches[gchild]
                cands = sorted(range(1, len(new_p) - 1), key=lambda i: float(np.linalg.norm(new_p[i] - gp[0])))
                gidx = next(c for c in cands if c not in used_child)
                used_child.add(gidx)
                split_indices[key][gchild] = gidx
                recomputed.append((gidx, gchild))
            children_of[key] = recomputed

    nodes: dict[str, dict] = {
        "root": {"pos": raw_branches[root_key][0][0].tolist(), "type": "inlet"}
    }
    edges: list[dict] = []

    def _emit_branch(key: str, start_node: str) -> None:
        sp = spec_by_key[key]
        bp, br = raw_branches[key]
        splits = sorted(children_of[key], key=lambda pair: pair[0])
        if not splits:
            nodes[sp.tip_name] = {"pos": bp[-1].tolist(), "type": "outlet"}
            rp, rr = _resample_polyline(bp, br)
            edges.append(
                {
                    "id": sp.edge_prefix,
                    "u": start_node,
                    "v": sp.tip_name,
                    "centerline": rp.tolist(),
                    "local_radii": rr.tolist(),
                    "radius": float(np.mean(rr)),
                    "has_stenosis": False,
                }
            )
            return

        prev_idx = 0
        prev_node = start_node
        for s_num, (s_idx, child_key) in enumerate(splits):
            j_node = f"bif_{sp.edge_prefix.lower()}_{s_num + 1}"
            nodes[j_node] = {"pos": bp[s_idx].tolist(), "type": "junction"}
            seg_p = bp[prev_idx : s_idx + 1]
            seg_r = br[prev_idx : s_idx + 1]
            rp, rr = _resample_polyline(seg_p, seg_r)
            seg_name = f"{sp.edge_prefix}_seg{s_num + 1}"
            edges.append(
                {
                    "id": seg_name,
                    "u": prev_node,
                    "v": j_node,
                    "centerline": rp.tolist(),
                    "local_radii": rr.tolist(),
                    "radius": float(np.mean(rr)),
                    "has_stenosis": False,
                }
            )
            _emit_branch(child_key, j_node)
            prev_idx = s_idx
            prev_node = j_node

        # Distal tail after last bifurcation
        nodes[sp.tip_name] = {"pos": bp[-1].tolist(), "type": "outlet"}
        rp, rr = _resample_polyline(bp[prev_idx:], br[prev_idx:])
        edges.append(
            {
                "id": f"{sp.edge_prefix}_dist",
                "u": prev_node,
                "v": sp.tip_name,
                "centerline": rp.tolist(),
                "local_radii": rr.tolist(),
                "radius": float(np.mean(rr)),
                "has_stenosis": False,
            }
        )

    _emit_branch(root_key, "root")

    split_role = "eval" if model_id in PATIENT_EVAL_MODELS else "train"
    topo = {
        "units": "meters",
        "model_id": model_id,
        "split": split_role,
        "source": f"NIH SimVascular VMR {model_id}",
        "nodes": nodes,
        "edges": edges,
    }
    out_path = out_dir / f"{model_id}.json"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(topo, indent=2), encoding="utf-8")

    # Immediate oracle verification via DigitalVascularEnv
    env = DigitalVascularEnv(assets_dir="exported_assets", topology_path=out_path, load_trimesh=False)
    assert nx.is_directed_acyclic_graph(env.graph)
    assert [n for n in env.graph.nodes if env.graph.in_degree(n) == 0] == ["root"]
    for _u, _v, d in env.graph.edges(data=True):
        seg = env.segments[d["id"]]
        assert float(np.min(seg.local_radii)) >= 0.3e-3
        assert float(np.max(seg.local_radii)) <= 4.5e-3
        assert seg.length > 0.0
    return topo


def _fetch_vmr_metadata() -> dict[str, dict[str, str]]:
    req = urllib.request.Request(VMR_CSV_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        rows = list(csv.DictReader(io.StringIO(resp.read().decode("utf-8", "ignore"))))
    return {r["Name"]: r for r in rows}


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest multi-patient SimVascular VMR cohort.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw_vmr"))
    parser.add_argument("--out-dir", type=Path, default=Path("exported_assets/vmr_cohort"))
    args = parser.parse_args()

    assert set(PATIENT_TRAIN_MODELS).isdisjoint(set(PATIENT_EVAL_MODELS))
    meta_by_id = _fetch_vmr_metadata()
    manifest_entries: list[dict] = []

    print(f"\n{'Model ID':<18} {'Split':<6} {'Disease':<24} {'Nodes':>5} {'Edges':>5} {'Outlets':>7} {'R range (mm)':<15}")
    print("-" * 88)
    for model_id in PATIENT_TRAIN_MODELS + PATIENT_EVAL_MODELS:
        topo = build_model_topology(model_id, COHORT_SPECS[model_id], args.raw_dir, args.out_dir)
        radii_mm = [r * 1e3 for e in topo["edges"] for r in e["local_radii"]]
        n_out = sum(1 for n in topo["nodes"].values() if n["type"] == "outlet")
        m_row = meta_by_id.get(model_id, {})
        disease = m_row.get("Disease", "Unknown")
        print(
            f"{model_id:<18} {topo['split']:<6} {disease:<24} "
            f"{len(topo['nodes']):5d} {len(topo['edges']):5d} {n_out:7d} "
            f"[{min(radii_mm):.2f}, {max(radii_mm):.2f}]"
        )
        manifest_entries.append(
            {
                "model_id": model_id,
                "split": topo["split"],
                "disease": disease,
                "sex": m_row.get("Sex", "-"),
                "age": m_row.get("Age", "-"),
                "modality": m_row.get("Image Modality", "-"),
                "url": f"https://www.vascularmodel.com/svprojects/{model_id}.zip",
                "file": f"{model_id}.json",
                "num_nodes": len(topo["nodes"]),
                "num_edges": len(topo["edges"]),
                "num_outlets": n_out,
                "r_min_mm": round(min(radii_mm), 3),
                "r_max_mm": round(max(radii_mm), 3),
            }
        )

    manifest = {
        "patient_train_models": list(PATIENT_TRAIN_MODELS),
        "patient_eval_models": list(PATIENT_EVAL_MODELS),
        "models": manifest_entries,
    }
    manifest_path = args.out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nWrote {manifest_path} ({len(manifest_entries)} models)")


if __name__ == "__main__":
    main()
