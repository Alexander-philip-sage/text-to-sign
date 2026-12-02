"""English text -> ASL gloss (T5) -> stick-figure video of ASL keypoints.

Pipeline
--------
1. T5 (t5/models/t5-aslg) translates English into ASL gloss, e.g.
   "My dog is very cute." -> "X-MY DOG BE VERY CUTE ."
2. Each gloss token is looked up in the pose catalog (data/poses/catalog.json,
   built by pose_prep/catalog.py). Unknown words are fingerspelled from the
   letter clips the catalog has; words that cannot be signed are skipped.
3. Each clip is normalized (neck at the origin, shoulder width = 1) so clips
   from different signers line up, missing keypoints are filled in over time,
   and eased interpolation frames are inserted between clips so the motion is
   smooth.
4. The sequence is drawn as a stick figure with the current gloss written
   under it and saved as an H.264 mp4 (via ffmpeg, falling back to OpenCV).

Usage
-----
    python text_to_video.py "My dog is very cute." -o dog.mp4
    python text_to_video.py --gloss "X-MY DOG BE VERY CUTE" -o dog.mp4   # skip T5
    python text_to_video.py "Hello" -o hi.mp4 --json hi.json --speed 1.2

    result = t2v.text_to_video("Hello, how are you?", "out.mp4")
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
from pose_prep.catalog import (DEFAULT_OUT, L_SHOULDER, LAYOUT, N_BODY, N_KP,  # noqa: E402
                               NECK, R_SHOULDER, PoseCatalog)

MODEL_DIR = REPO / "t5" / "models" / "t5-aslg"
PREFIX = "translate English to ASL Gloss: "   # must match t5/train_t5.py
FPS = 25                                      # every WLASL clip in the catalog is 25 fps

HAND_MIN_POINTS = 5   # a hand with fewer confident keypoints in a frame is treated as missing
CONF_MIN = 0.05       # keypoints below this confidence are treated as missing
# English words ASL drops; if T5 leaves them in they are skipped, not fingerspelled
DROP_WORDS = {"be", "is", "am", "are", "was", "were", "the", "a", "an", "of"}

# --------------------------------------------------------------------------- #
# Skeleton definition (OpenPose BODY_25 + 2 x 21-point hands)
# --------------------------------------------------------------------------- #
HL, HR = LAYOUT["hand_left"][0], LAYOUT["hand_right"][0]
BODY_EDGES = [  # (a, b, BGR colour)
    (1, 8, (200, 200, 200)),                                       # spine
    (8, 9, (160, 160, 160)), (8, 12, (160, 160, 160)),             # hips
    (1, 2, (60, 120, 255)), (2, 3, (60, 120, 255)), (3, 4, (60, 120, 255)),    # right arm
    (1, 5, (255, 160, 60)), (5, 6, (255, 160, 60)), (6, 7, (255, 160, 60)),    # left arm
    (1, 0, (200, 200, 200)),                                       # neck
]
FINGER_COLOURS = [(80, 80, 255), (80, 200, 255), (80, 255, 120), (255, 200, 80), (255, 80, 200)]
HAND_EDGES = []
for f in range(5):
    chain = [0] + [1 + 4 * f + j for j in range(4)]
    HAND_EDGES += [(a, b, FINGER_COLOURS[f]) for a, b in zip(chain, chain[1:])]


# --------------------------------------------------------------------------- #
# 1. English -> gloss
# --------------------------------------------------------------------------- #
_T5 = None


def text_to_gloss(text: str, model_dir: str | Path = MODEL_DIR, num_beams: int = 4) -> str:
    """Translate English to ASL gloss with the fine-tuned T5 (loaded once)."""
    global _T5
    if _T5 is None:
        os.environ.setdefault("USE_TF", "0")  # container's Keras 3 breaks transformers' TF import
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        device = "cuda" if torch.cuda.is_available() else "cpu"
        tok = AutoTokenizer.from_pretrained(str(model_dir))
        model = AutoModelForSeq2SeqLM.from_pretrained(str(model_dir)).to(device).eval()
        _T5 = (tok, model, device)
    tok, model, device = _T5
    import torch
    x = tok(PREFIX + text, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(**x, max_new_tokens=64, num_beams=num_beams)
    return tok.decode(out[0], skip_special_tokens=True).strip()


# --------------------------------------------------------------------------- #
# 2. Gloss -> list of clips
# --------------------------------------------------------------------------- #
@dataclass
class Segment:
    label: str            # text drawn under the figure
    gloss: str            # catalog entry used
    pose: np.ndarray      # (T, 67, 3) raw catalog array
    fingerspelled: bool = False


@dataclass
class Plan:
    gloss: str
    segments: list[Segment] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)


def clean_gloss_tokens(gloss: str) -> list[str]:
    """'X-I LOVE DESC-GOOD BOOK .' -> ['i', 'love', 'good', 'book']"""
    toks = []
    for t in gloss.split():
        t = re.sub(r"^(X-|DESC-)", "", t, flags=re.I)
        t = t.strip(".,!?;:\"'()[]")
        if re.search(r"[a-zA-Z0-9]", t) and t.lower() not in DROP_WORDS:
            toks.append(t.lower())
    return toks


def _lookup(cat: PoseCatalog, word: str) -> str | None:
    g = cat.resolve(word)
    if g:
        return g
    # crude morphology for words the T5 left inflected
    for suf, rep in (("ies", "y"), ("es", ""), ("s", ""), ("ing", ""), ("ing", "e"),
                     ("ed", ""), ("ed", "e"), ("ly", "")):
        if word.endswith(suf) and len(word) - len(suf) >= 3:
            g = cat.resolve(word[: -len(suf)] + rep)
            if g:
                return g
    return None


def plan_from_gloss(gloss: str, cat: PoseCatalog, fingerspell: bool = True) -> Plan:
    plan = Plan(gloss=gloss)
    toks = clean_gloss_tokens(gloss)
    i = 0
    while i < len(toks):
        # catalog has multi-word glosses ("a lot", "thank you"): try the longest match
        for n in (3, 2, 1):
            if i + n > len(toks):
                continue
            phrase = " ".join(toks[i:i + n])
            g = cat.resolve(phrase) if n > 1 else _lookup(cat, phrase)
            if g:
                plan.segments.append(Segment(phrase.upper(), g, cat.load(g)))
                i += n
                break
        else:
            word = toks[i]
            letters = [c for c in word if c.isalpha()]
            spelled = [c for c in letters if c in cat] if fingerspell else []
            if spelled:
                for c in spelled:
                    plan.segments.append(Segment(f"{word.upper()} ({c.upper()})", cat.resolve(c),
                                                 cat.load(c), fingerspelled=True))
                missing = [c for c in letters if c not in cat]
                if missing:
                    plan.skipped.append(f"{word} (letters {''.join(missing)})")
            else:
                plan.skipped.append(word)
            i += 1
    return plan


# --------------------------------------------------------------------------- #
# 3. Normalize, fill, resample and join clips
# --------------------------------------------------------------------------- #
def _fill_over_time(xy: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """xy (T, K, 2), ok (T, K) -> gaps interpolated; never-seen keypoints become NaN."""
    T, K, _ = xy.shape
    out = np.full_like(xy, np.nan)
    t = np.arange(T)
    for k in range(K):
        good = ok[:, k]
        if not good.any():
            continue
        for c in (0, 1):
            out[:, k, c] = np.interp(t, t[good], xy[good, k, c])
    return out


def normalize_clip(p: np.ndarray) -> np.ndarray:
    """(T, 67, 3) pixels -> (T, 67, 2) with neck at 0 and shoulder width 1; NaN = never seen."""
    xy, conf = p[..., :2].astype(np.float64), p[..., 2]
    ok = conf > CONF_MIN
    for a, b in (LAYOUT["hand_left"], LAYOUT["hand_right"]):
        hand_ok = ok[:, a:b].sum(1) >= HAND_MIN_POINTS     # drop half-detected hands
        ok[:, a:b] &= hand_ok[:, None]
    xy = _fill_over_time(xy, ok)

    sh_ok = ok[:, R_SHOULDER] & ok[:, L_SHOULDER]
    if sh_ok.any():
        scale = np.median(np.linalg.norm(xy[sh_ok, R_SHOULDER] - xy[sh_ok, L_SHOULDER], axis=1))
    else:
        body = xy[:, :N_BODY][ok[:, :N_BODY]]
        scale = np.ptp(body[:, 0]) / 2 if len(body) else 1.0
    scale = max(float(scale), 1e-3)

    if ok[:, NECK].any():
        centre = np.median(xy[ok[:, NECK], NECK], axis=0)
    elif sh_ok.any():
        centre = np.median((xy[sh_ok, R_SHOULDER] + xy[sh_ok, L_SHOULDER]) / 2, axis=0)
    else:
        centre = np.nanmedian(xy.reshape(-1, 2), axis=0)
    return (xy - centre) / scale


def resample(x: np.ndarray, speed: float) -> np.ndarray:
    """Time-stretch (T, K, 2) by 1/speed with linear interpolation."""
    if abs(speed - 1.0) < 1e-6 or len(x) < 2:
        return x
    T = len(x)
    n = max(2, int(round(T / speed)))
    src = np.linspace(0, T - 1, n)
    i0 = np.floor(src).astype(int)
    i1 = np.minimum(i0 + 1, T - 1)
    w = (src - i0)[:, None, None]
    return x[i0] * (1 - w) + x[i1] * w


def _blend(a: np.ndarray, b: np.ndarray, w: float) -> np.ndarray:
    """Interpolate two (67, 2) poses; a keypoint missing on one side takes the other side."""
    out = a * (1 - w) + b * w
    out = np.where(np.isnan(a), b, out)
    return np.where(np.isnan(b), a, out)


def transition(a: np.ndarray, b: np.ndarray, n: int) -> np.ndarray:
    """n eased frames strictly between poses a and b."""
    ts = (np.arange(1, n + 1) / (n + 1))
    ease = 0.5 - 0.5 * np.cos(np.pi * ts)
    return np.stack([_blend(a, b, w) for w in ease]) if n else np.empty((0, N_KP, 2))


def smooth(x: np.ndarray, radius: int) -> np.ndarray:
    """NaN-aware moving average over time."""
    if radius <= 0 or len(x) < 3:
        return x
    k = np.ones(2 * radius + 1)
    valid = ~np.isnan(x)
    num = np.apply_along_axis(lambda v: np.convolve(v, k, "same"), 0, np.where(valid, x, 0))
    den = np.apply_along_axis(lambda v: np.convolve(v, k, "same"), 0, valid.astype(float))
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / den
    return np.where(valid, out, np.nan)


def build_sequence(plan: Plan, speed: float = 1.0, trans_frames: int = 8,
                   letter_trans_frames: int = 4, hold_frames: int = 6,
                   smooth_radius: int = 1):
    """Return (frames (N, 67, 2), labels list[str], segments [(label, start, end)])."""
    frames, labels, spans = [], [], []
    prev = None
    for seg in plan.segments:
        clip = resample(normalize_clip(seg.pose), speed)
        if prev is not None:
            both_letters = prev[1] and seg.fingerspelled
            n = letter_trans_frames if both_letters else trans_frames
            tr = transition(prev[0][-1], clip[0], n)
            frames.extend(tr)
            labels.extend([""] * len(tr))
        start = len(frames)
        frames.extend(clip)
        labels.extend([seg.label] * len(clip))
        spans.append((seg.label, start, len(frames)))
        prev = (clip, seg.fingerspelled)
    if not frames:
        return np.empty((0, N_KP, 2)), [], []
    # brief hold at both ends so the first/last sign is not cut off
    frames = [frames[0]] * hold_frames + frames + [frames[-1]] * hold_frames
    labels = [""] * hold_frames + labels + [""] * hold_frames
    spans = [(l, s + hold_frames, e + hold_frames) for l, s, e in spans]
    return smooth(np.stack(frames), smooth_radius), labels, spans


# --------------------------------------------------------------------------- #
# 4. Rendering
# --------------------------------------------------------------------------- #
UNITS_PER_HEIGHT = 4.6  # canvas height in shoulder widths


def _to_px(pose: np.ndarray, w: int, h: int) -> np.ndarray:
    unit = h / UNITS_PER_HEIGHT           # pixels per shoulder width
    origin = np.array([w / 2, h * 0.32])  # where the neck sits
    return pose * unit + origin


def _put_centered(img, text, y, scale, colour, thickness):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    while tw > img.shape[1] - 20 and scale > 0.3:
        scale *= 0.9
        (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    cv2.putText(img, text, ((img.shape[1] - tw) // 2, y), font, scale, colour, thickness, cv2.LINE_AA)


def draw_frame(pose: np.ndarray, label: str, caption: str, w: int, h: int) -> np.ndarray:
    img = np.full((h, w, 3), 24, np.uint8)
    pts = _to_px(pose, w, h)
    lw = max(2, h // 120)

    def line(a, b, col, t):
        if not (np.isnan(pts[a]).any() or np.isnan(pts[b]).any()):
            cv2.line(img, tuple(np.round(pts[a]).astype(int)), tuple(np.round(pts[b]).astype(int)),
                     col, t, cv2.LINE_AA)

    for a, b, col in BODY_EDGES:
        line(a, b, col, lw + 1)
    if not np.isnan(pts[0]).any():  # head drawn over the neck line, under the hands
        c, r = tuple(np.round(pts[0]).astype(int)), int(h / UNITS_PER_HEIGHT * 0.42)
        cv2.circle(img, c, r, (24, 24, 24), -1, cv2.LINE_AA)
        cv2.circle(img, c, r, (120, 120, 120), lw, cv2.LINE_AA)
    for off in (HL, HR):
        for a, b, col in HAND_EDGES:
            line(off + a, off + b, col, max(1, lw - 1))
        for k in range(21):
            if not np.isnan(pts[off + k]).any():
                cv2.circle(img, tuple(np.round(pts[off + k]).astype(int)), max(1, lw - 1),
                           (240, 240, 240), -1, cv2.LINE_AA)

    if caption:
        for i, ln in enumerate(textwrap.wrap(caption, 48)[:2]):
            _put_centered(img, ln, 26 + 22 * i, 0.55, (180, 180, 180), 1)
    if label:
        _put_centered(img, label, h - 24, 1.1, (255, 255, 255), 2)
    return img


class _Writer:
    """Pipe frames to ffmpeg (H.264, browser-playable); fall back to OpenCV mp4v."""

    def __init__(self, path: str, w: int, h: int, fps: int):
        self.proc = self.vw = None
        if shutil.which("ffmpeg"):
            self.proc = subprocess.Popen(
                ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                 "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "libx264",
                 "-pix_fmt", "yuv420p", "-movflags", "+faststart", path],
                stdin=subprocess.PIPE)
        else:
            self.vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    def write(self, img):
        if self.proc:
            self.proc.stdin.write(img.tobytes())
        else:
            self.vw.write(img)

    def close(self):
        if self.proc:
            self.proc.stdin.close()
            if self.proc.wait() != 0:
                raise RuntimeError("ffmpeg failed to encode the video")
        else:
            self.vw.release()


def render_video(frames: np.ndarray, labels: list[str], out_path: str | Path,
                 caption: str = "", size: tuple[int, int] = (512, 512), fps: int = FPS) -> None:
    w, h = size
    w, h = w - w % 2, h - h % 2  # yuv420p needs even dimensions
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    writer = _Writer(str(out_path), w, h, fps)
    try:
        for pose, label in zip(frames, labels):
            writer.write(draw_frame(pose, label, caption, w, h))
    finally:
        writer.close()


# --------------------------------------------------------------------------- #
# End to end
# --------------------------------------------------------------------------- #
_CATALOG: PoseCatalog | None = None


def get_catalog(root: str | Path = DEFAULT_OUT) -> PoseCatalog:
    global _CATALOG
    if _CATALOG is None or _CATALOG.root != Path(root):
        _CATALOG = PoseCatalog(root)
    return _CATALOG


def text_to_video(text: str | None, out_path: str | Path, gloss: str | None = None,
                  catalog_dir: str | Path = DEFAULT_OUT, speed: float = 1.0,
                  trans_frames: int = 8, size: tuple[int, int] = (512, 512),
                  fingerspell: bool = True, json_path: str | Path | None = None) -> dict:
    """Run the whole pipeline. Pass `gloss` to skip the T5 step."""
    if gloss is None:
        if not text:
            raise ValueError("need text or gloss")
        gloss = text_to_gloss(text)
    plan = plan_from_gloss(gloss, get_catalog(catalog_dir), fingerspell=fingerspell)
    if not plan.segments:
        raise ValueError(f"no gloss in {gloss!r} could be found in the pose catalog")
    frames, labels, spans = build_sequence(plan, speed=speed, trans_frames=trans_frames)
    render_video(frames, labels, out_path, caption=text or gloss, size=size)

    result = {
        "text": text, "gloss": gloss, "video": str(out_path), "fps": FPS,
        "n_frames": int(len(frames)), "duration_s": round(len(frames) / FPS, 2),
        "segments": [{"label": l, "start": s, "end": e} for l, s, e in spans],
        "skipped": plan.skipped,
    }
    if json_path:
        kp = np.round(frames, 4)
        result_json = {**result, "keypoint_layout": LAYOUT,
                       "keypoint_format": "normalized x, y (neck = 0, shoulder width = 1); null = not visible",
                       "keypoints": [[None if np.isnan(v).any() else v.tolist() for v in f]
                                     for f in kp]}
        with open(json_path, "w") as f:
            json.dump(result_json, f)
    return result


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="English text -> ASL stick-figure video")
    ap.add_argument("text", nargs="?", help="English sentence")
    ap.add_argument("-o", "--out", default="output.mp4")
    ap.add_argument("--gloss", help="use this ASL gloss instead of running T5")
    ap.add_argument("--json", help="also write keypoints + timing to this JSON file")
    ap.add_argument("--catalog", default=str(DEFAULT_OUT), help="dir with catalog.json")
    ap.add_argument("--speed", type=float, default=1.0, help=">1 signs faster")
    ap.add_argument("--transition", type=int, default=8, help="interpolated frames between signs")
    ap.add_argument("--size", type=int, nargs=2, default=(512, 512), metavar=("W", "H"))
    ap.add_argument("--no-fingerspell", action="store_true", help="skip unknown words")
    args = ap.parse_args(argv)
    if not args.text and not args.gloss:
        ap.error("give English text or --gloss")

    r = text_to_video(args.text, args.out, gloss=args.gloss, catalog_dir=args.catalog,
                      speed=args.speed, trans_frames=args.transition, size=tuple(args.size),
                      fingerspell=not args.no_fingerspell, json_path=args.json)
    print(f"gloss:   {r['gloss']}")
    print(f"signs:   {' | '.join(s['label'] for s in r['segments'])}")
    if r["skipped"]:
        print(f"skipped: {', '.join(r['skipped'])}")
    print(f"wrote {r['video']} ({r['n_frames']} frames, {r['duration_s']} s)")


if __name__ == "__main__":
    main()
