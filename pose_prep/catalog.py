"""Organize per-video OpenPose output into a gloss -> pose lookup.

What the data is
-------------------------
* data/pose_per_individual_videos/<video_id>/image_XXXXX_keypoints.json
  WLASL's OpenPose (BODY_25 + hands) output, one folder per trimmed clip.
  Video ids are mapped to glosses with data/WLASL/WLASL_v0.3.json (the official
  WLASL index, downloaded from github.com/dxli94/WLASL).
* data/MS-ASL/*.json contains only YouTube URLs + timestamps, no poses. Glosses
  that MS-ASL has but WLASL doesn't are written to msasl_todo.json so those
  clips can be downloaded and pose-estimated. If you later produce OpenPose
  folders named by the todo "clip_id", pass --msasl-pose-dir and they are added
  (only for glosses WLASL didn't cover).

Outputs (default data/poses/)
-----------------------------
* <source>/<clip_id>.npy  float32 array (T, 67, 3) of [x, y, confidence] in
  pixels, motionless lead-in/lead-out frames removed. Keypoint layout:
  0-24 BODY_25, 25-45 left hand, 46-66 right hand. confidence == 0 means the
  keypoint was not detected (x, y are 0 in that case).
* catalog.json  {"glosses": {gloss: [clip, ...]}, "aliases": {alias: gloss}, ...}
  Clips for each gloss are sorted best first (highest hand-keypoint confidence).
* msasl_todo.json  MS-ASL clips for glosses missing from the catalog.

Usage
-----
    python pose_prep/catalog.py build            # build everything
    python pose_prep/catalog.py show hello       # inspect a gloss

    from pose_prep.catalog import PoseCatalog
    cat = PoseCatalog()                 # loads data/poses/catalog.json
    pose = cat.load("HELLO")            # (T, 67, 3) of best clip
    poses = cat.load_all("father")      # every clip for the gloss
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "data"
DEFAULT_OUT = DATA / "poses"

N_BODY, N_HAND = 25, 21
N_KP = N_BODY + 2 * N_HAND  # 67
LAYOUT = {"body_25": [0, 25], "hand_left": [25, 46], "hand_right": [46, 67]}

# BODY_25 indices
NECK, R_SHOULDER, R_ELBOW, R_WRIST, L_SHOULDER, L_ELBOW, L_WRIST = 1, 2, 3, 4, 5, 6, 7
ARM_KPS = [R_ELBOW, R_WRIST, L_ELBOW, L_WRIST]

# Trimming parameters
CONF_MIN = 0.2         # keypoints below this confidence are ignored for motion
MOTION_THRESH = 0.15   # deviation from rest pose, in shoulder widths
MARGIN = 2             # frames of stillness kept on each side of the motion
MIN_KEEP = 8           # never trim a clip to fewer frames than this
SUSTAIN = 3            # consecutive frames of motion needed to count as signing


# --------------------------------------------------------------------------- #
# Gloss normalization
# --------------------------------------------------------------------------- #
def normalize_gloss(g: str) -> str:
    """Lowercase, trim, collapse whitespace. 'HELLO ' -> 'hello'."""
    return re.sub(r"\s+", " ", g.strip().lower())


# --------------------------------------------------------------------------- #
# Reading OpenPose folders
# --------------------------------------------------------------------------- #
def _frame_index(name: str) -> int:
    m = re.search(r"(\d+)_keypoints\.json$", name)
    return int(m.group(1)) if m else -1


def _person_array(person: dict) -> np.ndarray:
    out = np.zeros((N_KP, 3), np.float32)
    for key, (a, b) in (("pose_keypoints_2d", LAYOUT["body_25"]),
                        ("hand_left_keypoints_2d", LAYOUT["hand_left"]),
                        ("hand_right_keypoints_2d", LAYOUT["hand_right"])):
        vals = person.get(key) or []
        if len(vals) == (b - a) * 3:
            out[a:b] = np.asarray(vals, np.float32).reshape(-1, 3)
    return out


def read_openpose_dir(path: Path) -> np.ndarray | None:
    """Return (T, 67, 3) for an OpenPose output folder, or None if empty.

    If a frame has several people, the one with highest body confidence is
    used. Frames with nobody detected are filled by linear interpolation from
    neighbouring frames (confidence left at 0 so they can be told apart).
    """
    files = sorted((f for f in os.listdir(path) if f.endswith("_keypoints.json")),
                   key=_frame_index)
    if not files:
        return None
    frames = np.zeros((len(files), N_KP, 3), np.float32)
    valid = np.zeros(len(files), bool)
    for t, f in enumerate(files):
        try:
            with open(path / f) as fh:
                people = json.load(fh).get("people", [])
        except (OSError, json.JSONDecodeError):
            continue
        if not people:
            continue
        arrs = [_person_array(p) for p in people]
        frames[t] = max(arrs, key=lambda a: a[:N_BODY, 2].sum())
        valid[t] = True
    if not valid.any():
        return None
    if not valid.all():
        t_ok = np.flatnonzero(valid)
        t_all = np.arange(len(files))
        for k in range(N_KP):
            for c in (0, 1):
                frames[~valid, k, c] = np.interp(t_all[~valid], t_ok, frames[t_ok, k, c])
    return frames


# --------------------------------------------------------------------------- #
# Trimming motionless frames
# --------------------------------------------------------------------------- #
def _shoulder_width(p: np.ndarray) -> float:
    ok = (p[:, R_SHOULDER, 2] > CONF_MIN) & (p[:, L_SHOULDER, 2] > CONF_MIN)
    if ok.any():
        w = np.linalg.norm(p[ok, R_SHOULDER, :2] - p[ok, L_SHOULDER, :2], axis=1)
        w = float(np.median(w))
        if w > 1:
            return w
    # fallback: overall spread of the body
    body = p[:, :N_BODY]
    xs = body[..., 0][body[..., 2] > CONF_MIN]
    return float(np.ptp(xs)) / 2 if xs.size else 100.0


def _arm_features(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame positions of elbows, wrists and hand centroids, with mask."""
    pts = [p[:, ARM_KPS, :]]
    for a, b in (LAYOUT["hand_left"], LAYOUT["hand_right"]):
        h = p[:, a:b]
        w = (h[..., 2] > CONF_MIN).astype(np.float32)
        n = w.sum(1, keepdims=True)
        cen = (h[..., :2] * w[..., None]).sum(1) / np.maximum(n, 1)
        conf = (n[:, 0] >= 5).astype(np.float32)  # need several confident points
        pts.append(np.concatenate([cen, conf[:, None]], 1)[:, None])
    pts = np.concatenate(pts, 1)  # (T, 6, 3)
    return pts[..., :2], pts[..., 2] > CONF_MIN


def find_motion_range(p: np.ndarray) -> tuple[int, int]:
    """Return [start, end) of the signing motion.

    The rest pose is the median of the first (last) few frames; the clip starts
    at the first frame whose arms/hands deviate from the opening rest pose by
    more than MOTION_THRESH shoulder widths and ends after the last frame that
    deviates from the closing rest pose.
    """
    T = len(p)
    if T <= MIN_KEEP:
        return 0, T
    scale = _shoulder_width(p)
    pos, ok = _arm_features(p)
    k = max(2, min(5, T // 10))

    def moving(ref_slice: slice) -> np.ndarray:
        ref_ok = ok[ref_slice].mean(0) > 0.5
        ref = np.median(pos[ref_slice], axis=0)
        d = np.linalg.norm(pos - ref, axis=-1) / scale  # (T, 6)
        d = np.where(ok & ref_ok, d, 0.0)
        # a hand/arm that was not visible at rest but is visible now (e.g. it
        # rose into frame) counts as motion
        d = np.where(ok & ~ref_ok, 1.0, d)
        m = d.max(1) > MOTION_THRESH
        # require SUSTAIN consecutive moving frames to ignore detection flicker
        run = np.convolve(m.astype(int), np.ones(SUSTAIN, int), mode="valid") == SUSTAIN
        return np.flatnonzero(run)  # indices where a sustained run begins

    runs_s = moving(slice(0, k))
    runs_e = moving(slice(T - k, T))
    if not runs_s.size or not runs_e.size:
        return 0, T
    s = max(0, runs_s[0] - MARGIN)
    e = min(T, runs_e[-1] + SUSTAIN + MARGIN)
    if e - s < MIN_KEEP:
        return 0, T
    return int(s), int(e)


def hand_quality(p: np.ndarray) -> float:
    a, b = LAYOUT["hand_left"][0], LAYOUT["hand_right"][1]
    return float(p[:, a:b, 2].mean())


# --------------------------------------------------------------------------- #
# Per-clip worker
# --------------------------------------------------------------------------- #
def process_clip(job: tuple[str, str, str]) -> dict | None:
    """job = (src_dir, out_file, clip_id) -> metadata or None."""
    src, out, clip_id = job
    p = read_openpose_dir(Path(src))
    if p is None:
        return None
    s, e = find_motion_range(p)
    trimmed = np.ascontiguousarray(p[s:e])
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.save(out, trimmed)
    return {"clip_id": clip_id, "n_frames_raw": int(len(p)), "trim": [s, e],
            "n_frames": int(e - s), "hand_conf": round(hand_quality(trimmed), 4)}


def run_jobs(jobs, workers: int, label: str) -> dict[str, dict]:
    results = {}
    try:
        from tqdm import tqdm
    except ImportError:
        tqdm = None
    with Pool(workers) as pool:
        it = pool.imap_unordered(process_clip, jobs, chunksize=16)
        if tqdm:
            it = tqdm(it, total=len(jobs), desc=label)
        for r in it:
            if r:
                results[r["clip_id"]] = r
    return results


# --------------------------------------------------------------------------- #
# Dataset builders
# --------------------------------------------------------------------------- #
def build_wlasl(pose_root: Path, index_file: Path, out: Path, workers: int,
                limit: int | None) -> dict[str, list]:
    index = json.load(open(index_file))
    vid_meta = {}
    for entry in index:
        g = normalize_gloss(entry["gloss"])
        for inst in entry["instances"]:
            vid_meta[inst["video_id"]] = (g, inst)

    present = sorted(d for d in os.listdir(pose_root) if d in vid_meta)
    if limit:
        present = present[:limit]
    jobs = [(str(pose_root / v), str(out / "wlasl" / f"{v}.npy"), v) for v in present]
    results = run_jobs(jobs, workers, "WLASL")

    glosses = defaultdict(list)
    for v, r in results.items():
        g, inst = vid_meta[v]
        glosses[g].append({
            **r, "source": "wlasl", "file": f"wlasl/{v}.npy",
            "fps": inst.get("fps"), "signer_id": inst.get("signer_id"),
            "split": inst.get("split"), "variation_id": inst.get("variation_id"),
            "bbox": inst.get("bbox"),
        })
    return glosses


def load_msasl(msasl_dir: Path) -> tuple[list[dict], dict[str, str]]:
    """Return all MS-ASL clips (with a stable clip_id) and synonym aliases."""
    clips = []
    for split in ("train", "val", "test"):
        f = msasl_dir / f"MSASL_{split}.json"
        if not f.exists():
            continue
        for i, c in enumerate(json.load(open(f))):
            clips.append({**c, "split": split, "clip_id": f"msasl_{split}_{i:05d}",
                          "gloss": normalize_gloss(c.get("clean_text") or c["text"])})
    aliases = {}
    syn = msasl_dir / "MSASL_synonym.json"
    if syn.exists():
        for group in json.load(open(syn)):
            group = [normalize_gloss(g) for g in group]
            for g in group:
                aliases[g] = group  # resolved against the catalog later
    return clips, aliases


def build_msasl(clips: list[dict], covered: set[str], aliases: dict[str, list],
                pose_dir: Path | None, out: Path, workers: int):
    """Add MS-ASL glosses not already covered. Returns (glosses, todo)."""

    def is_covered(g: str) -> bool:
        return g in covered or any(s in covered for s in aliases.get(g, []))

    needed = [c for c in clips if not is_covered(c["gloss"])]
    glosses = defaultdict(list)
    if pose_dir and pose_dir.is_dir():
        avail = set(os.listdir(pose_dir))
        jobs = [(str(pose_dir / c["clip_id"]), str(out / "msasl" / f"{c['clip_id']}.npy"),
                 c["clip_id"]) for c in needed if c["clip_id"] in avail]
        results = run_jobs(jobs, workers, "MS-ASL") if jobs else {}
        for c in needed:
            r = results.get(c["clip_id"])
            if r:
                glosses[c["gloss"]].append({
                    **r, "source": "msasl", "file": f"msasl/{c['clip_id']}.npy",
                    "fps": c.get("fps"), "signer_id": c.get("signer_id"),
                    "split": c["split"], "url": c.get("url"),
                })
    todo = [{k: c.get(k) for k in ("clip_id", "gloss", "url", "start_time", "end_time",
                                   "fps", "box", "width", "height", "split")}
            for c in needed if c["gloss"] not in glosses]
    return glosses, todo


def build(args) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    glosses = build_wlasl(Path(args.wlasl_poses), Path(args.wlasl_index), out,
                          args.workers, args.limit)
    print(f"WLASL: {sum(map(len, glosses.values()))} clips, {len(glosses)} glosses")

    clips, syn_groups = load_msasl(Path(args.msasl_dir))
    ms_glosses, todo = build_msasl(
        clips, set(glosses), syn_groups,
        Path(args.msasl_pose_dir) if args.msasl_pose_dir else None, out, args.workers)
    for g, v in ms_glosses.items():
        glosses[g].extend(v)
    print(f"MS-ASL: added {len(ms_glosses)} new glosses; "
          f"{len({t['gloss'] for t in todo})} glosses ({len(todo)} clips) still need poses")

    for v in glosses.values():
        v.sort(key=lambda c: -c["hand_conf"])

    # Aliases: every synonym points at a member of its group that has poses.
    aliases = {}
    for g, group in syn_groups.items():
        if g in glosses:
            continue
        target = next((s for s in group if s in glosses), None)
        if target:
            aliases[g] = target

    catalog = {
        "keypoint_layout": LAYOUT,
        "array_format": "float32 (T, 67, 3): x, y, confidence (pixels)",
        "trim_params": {"conf_min": CONF_MIN, "motion_thresh": MOTION_THRESH,
                        "margin": MARGIN, "min_keep": MIN_KEEP, "sustain": SUSTAIN},
        "glosses": dict(sorted(glosses.items())),
        "aliases": dict(sorted(aliases.items())),
    }
    with open(out / "catalog.json", "w") as f:
        json.dump(catalog, f, indent=1)
    with open(out / "msasl_todo.json", "w") as f:
        json.dump(todo, f, indent=1)
    print(f"wrote {out/'catalog.json'} and {out/'msasl_todo.json'}")


# --------------------------------------------------------------------------- #
# Loader
# --------------------------------------------------------------------------- #
class PoseCatalog:
    def __init__(self, root: str | Path = DEFAULT_OUT):
        self.root = Path(root)
        with open(self.root / "catalog.json") as f:
            c = json.load(f)
        self.glosses: dict[str, list[dict]] = c["glosses"]
        self.aliases: dict[str, str] = c["aliases"]
        self.layout = c["keypoint_layout"]

    def resolve(self, gloss: str) -> str | None:
        g = normalize_gloss(gloss)
        candidates = [g, g.replace("-", " "), g.replace("_", " ")]
        for c in candidates:
            if c in self.glosses:
                return c
            if c in self.aliases:
                return self.aliases[c]
        return None

    def __contains__(self, gloss: str) -> bool:
        return self.resolve(gloss) is not None

    def clips(self, gloss: str) -> list[dict]:
        g = self.resolve(gloss)
        return self.glosses[g] if g else []

    def load(self, gloss: str, index: int = 0) -> np.ndarray | None:
        """Pose array (T, 67, 3) for a gloss; index 0 is the best clip."""
        c = self.clips(gloss)
        if not c:
            return None
        return np.load(self.root / c[min(index, len(c) - 1)]["file"])

    def load_all(self, gloss: str) -> list[np.ndarray]:
        return [np.load(self.root / c["file"]) for c in self.clips(gloss)]


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="convert poses and write catalog.json")
    b.add_argument("--wlasl-poses", default=DATA / "pose_per_individual_videos")
    b.add_argument("--wlasl-index", default=DATA / "WLASL" / "WLASL_v0.3.json")
    b.add_argument("--msasl-dir", default=DATA / "MS-ASL")
    b.add_argument("--msasl-pose-dir", default=None,
                   help="OpenPose folders named by msasl_todo.json clip_id")
    b.add_argument("--out", default=DEFAULT_OUT)
    b.add_argument("--workers", type=int, default=os.cpu_count())
    b.add_argument("--limit", type=int, default=None, help="only N WLASL videos (testing)")

    s = sub.add_parser("show", help="print clips for a gloss")
    s.add_argument("gloss")
    s.add_argument("--out", default=DEFAULT_OUT)

    args = ap.parse_args(argv)
    if args.cmd == "build":
        build(args)
    else:
        cat = PoseCatalog(args.out)
        g = cat.resolve(args.gloss)
        if not g:
            sys.exit(f"'{args.gloss}' not in catalog")
        print(f"{args.gloss} -> {g}")
        for c in cat.clips(g):
            print(f"  {c['file']:28s} frames {c['n_frames_raw']:4d} -> {c['n_frames']:4d} "
                  f"trim {c['trim']}  hand_conf {c['hand_conf']}")


if __name__ == "__main__":
    main()
