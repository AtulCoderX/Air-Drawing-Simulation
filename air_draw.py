"""
AIR DRAW - draw in the air with your fingers. Two hands, neon glow, real-time, webcam only.

Each hand works on its own, so one hand can draw while the other erases or undoes.

Hand signs (either hand)
  1 finger  (index)            DRAW
  2 fingers (index + middle)   SELECT  - hold over a top-bar button for ~0.6 s to press it
  Open palm (4 fingers up)     ERASE   - the palm is a big eraser, bigger when closer to the camera
  Fist, thumb DOWN             UNDO    - hold ~0.5 s (keep holding to undo more)
  Fist, thumb UP               REDO    - hold ~0.5 s (keep holding to redo more)
  Fist / anything else         pen up

Keys
  q / Esc quit | u undo | r redo | c clear | s save PNG | e eraser | b background
  f fullscreen | h help | + / - brush size

Run:  python air_draw.py            (add  --camera 1  to use a different webcam)
"""

import argparse
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

TITLE = "Air Draw"
FONT = cv2.FONT_HERSHEY_SIMPLEX
AA = cv2.LINE_AA

# ---- tuning --------------------------------------------------------------------------
BAR_H = 104            # top toolbar height (px)
DWELL = 0.6            # seconds to hold over a button to press it
REPEAT = 0.25          # seconds between repeats for the size buttons
SIGN_HOLD = 0.5        # seconds a thumb sign must be held to trigger undo / redo
SIGN_REPEAT = 0.9      # while still holding, trigger again after this many seconds
THUMB_DY = 0.5         # how far the thumb must point up / down (in hand lengths)
GLOW = 1.0             # neon glow strength (0 = off, 1.5 = intense)
MIN_CUTOFF = 1.0       # smoothing when the hand is slow (lower = steadier, more lag)
BETA = 0.010           # smoothing release when the hand is fast (higher = less lag)
LOST_GRACE = 4         # frames the tracker may lose a hand before its stroke is cut
MIN_STEP = 1.5         # ignore point movements smaller than this (px)
JUMP_FRAC = 0.2        # a jump bigger than this fraction of the width starts a new stroke
ERASE_MIN, ERASE_MAX = 36, 260    # palm-eraser diameter limits (px)
CONFIRM = {"DRAW": 2}  # frames a gesture must hold before it switches (default 3)

# (name, BGR colour)
PALETTE = [
    ("Cyan", (255, 230, 0)),
    ("Magenta", (255, 0, 255)),
    ("Lime", (90, 255, 120)),
    ("Orange", (0, 150, 255)),
    ("Violet", (255, 90, 170)),
    ("White", (255, 255, 255)),
]
BUTTONS = [("color", i) for i in range(len(PALETTE))] + [
    ("eraser", None), ("undo", None), ("redo", None), ("clear", None),
    ("size_down", None), ("size_up", None),
]
LABELS = {"eraser": "Erase", "undo": "Undo", "redo": "Redo", "clear": "Clear",
          "size_down": "Smaller", "size_up": "Bigger"}
BG_MODES = [("Camera", 0.85), ("Dimmed", 0.40), ("Black", 0.0)]
SKELETON = [(255, 215, 120), (200, 150, 255)]      # one colour per hand

HAND_CONNECTIONS = mp.solutions.hands.HAND_CONNECTIONS
TIPS = (8, 12, 16, 20)
PIPS = (6, 10, 14, 18)


# ---- camera (threaded, always returns the newest frame = low latency) ------------------
class Camera:
    def __init__(self, index, width, height):
        self.cap = None
        backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if sys.platform.startswith("win") else [cv2.CAP_ANY]
        for backend in backends:
            cap = cv2.VideoCapture(index, backend)
            if not cap.isOpened():
                cap.release()
                continue
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            cap.set(cv2.CAP_PROP_FPS, 30)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if any(cap.read()[0] for _ in range(10)):
                self.cap = cap
                break
            cap.release()
        self.frame = None
        self.event = threading.Event()
        self.running = self.cap is not None
        if self.running:
            self.thread = threading.Thread(target=self._loop, daemon=True)
            self.thread.start()

    def _loop(self):
        while self.running:
            ok, frame = self.cap.read()
            if ok:
                self.frame = frame
                self.event.set()
            else:
                time.sleep(0.01)

    def read(self):
        if not self.running or not self.event.wait(1.0):
            return None
        self.event.clear()
        return self.frame

    def release(self):
        self.running = False
        if self.cap is not None:
            self.thread.join(timeout=1.0)
            self.cap.release()


# ---- accuracy helpers --------------------------------------------------------------------
class OneEuro:
    """Adaptive smoothing: very steady when you hold still, almost no lag when you move fast."""

    def __init__(self, min_cutoff=MIN_CUTOFF, beta=BETA, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.reset()

    def reset(self):
        self.t = self.x = self.dx = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2.0 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t):
        x = np.asarray(x, dtype=float)
        if self.t is None:
            self.t, self.x, self.dx = t, x, np.zeros_like(x)
            return x
        dt = max(t - self.t, 1e-3)
        dx = (x - self.x) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self.dx = a_d * dx + (1 - a_d) * self.dx
        cutoff = self.min_cutoff + self.beta * np.linalg.norm(self.dx)
        a = self._alpha(cutoff, dt)
        self.x = a * x + (1 - a) * self.x
        self.t = t
        return self.x


class GestureTracker:
    """Rotation-independent hand-sign detection with hysteresis and frame debouncing."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.state, self.cand, self.count = "NO HAND", None, 0
        self.fingers, self.thumb = [False] * 4, False

    def classify(self, p):
        wrist = p[0]
        hand_len = max(float(np.linalg.norm(p[9] - wrist)), 1e-6)
        for i, (tip, pip) in enumerate(zip(TIPS, PIPS)):
            ratio = np.linalg.norm(p[tip] - wrist) / max(np.linalg.norm(p[pip] - wrist), 1e-6)
            self.fingers[i] = ratio > (1.0 if self.fingers[i] else 1.12)   # hysteresis
        # thumb counts as "out" when its tip is far from the base of the index finger
        t = np.linalg.norm(p[4] - p[5]) / hand_len
        self.thumb = t > (0.50 if self.thumb else 0.62)

        index, middle, ring, pinky = self.fingers
        if index and not middle and not ring and not pinky:
            return "DRAW"
        if index and middle and not ring and not pinky:
            return "SELECT"
        if index and middle and ring and pinky:
            return "ERASE"
        if not (index or middle or ring or pinky) and self.thumb:
            dy = (p[4][1] - wrist[1]) / hand_len
            if dy < -THUMB_DY:
                return "REDO"
            if dy > THUMB_DY:
                return "UNDO"
        return "PEN UP"

    def update(self, raw):
        if raw == self.state:
            self.cand, self.count = None, 0
        else:
            self.count = self.count + 1 if raw == self.cand else 1
            self.cand = raw
            if self.count >= CONFIRM.get(raw, 3):
                self.state, self.cand, self.count = raw, None, 0
        return self.state


class HandSlot:
    """Everything we track for one hand (two slots, so two hands work at the same time)."""

    def __init__(self):
        self.tip_f, self.palm_f, self.gesture = OneEuro(), OneEuro(), GestureTracker()
        self.reset()

    def reset(self):
        self.tip_f.reset()
        self.palm_f.reset()
        self.gesture.reset()
        self.pts, self.wrist, self.lost = None, None, 0
        self.mode, self.cursor = "NO HAND", None
        self.erase_r, self.palm_w = 0.0, None
        self.current = None
        self.hover, self.hover_t = None, float("inf")
        self.sign, self.sign_t = None, 0.0


# ---- stroke rendering (smooth Catmull-Rom curves, neon core + colour) ----------------------
def lighten(color, k=0.6):
    return tuple(int(v * (1 - k) + 255 * k) for v in color)


def catmull(p0, p1, p2, p3, n=8):
    t = np.linspace(0.0, 1.0, n + 1)[:, None]
    return 0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2
                  + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3)


def seg_curve(pts, i):
    p1, p2 = pts[i], pts[i + 1]
    p0 = pts[i - 1] if i > 0 else p1
    p3 = pts[i + 2] if i + 2 < len(pts) else p2
    return catmull(p0, p1, p2, p3)


def stamp(ink, core, curve, s):
    poly = np.round(curve).astype(np.int32).reshape(-1, 1, 2)
    end = (int(poly[-1, 0, 0]), int(poly[-1, 0, 1]))
    col, size = s["color"], s["size"]
    cv2.polylines(ink, [poly], False, col, size, AA)
    cv2.circle(ink, end, max(1, size // 2), col, -1, AA)
    thin, hot = max(1, size // 3), lighten(col)
    cv2.polylines(core, [poly], False, hot, thin, AA)
    cv2.circle(core, end, max(1, thin // 2), hot, -1, AA)


def erase_line(ink, core, a, b, size):
    a = (int(a[0]), int(a[1]))
    b = (int(b[0]), int(b[1]))
    size = max(2, int(size))
    for layer in (ink, core):
        cv2.line(layer, a, b, (0, 0, 0), size, cv2.LINE_8)
        cv2.circle(layer, b, size // 2, (0, 0, 0), -1, cv2.LINE_8)


def advance(ink, core, s):
    """Permanently draw every segment whose shape is final (needs one point of look-ahead)."""
    pts = s["pts"]
    while s["drawn"] + 2 < len(pts):
        stamp(ink, core, seg_curve(pts, s["drawn"]), s)
        s["drawn"] += 1


def finalize(ink, core, s):
    pts = s["pts"]
    if s["erase"]:
        return
    if len(pts) == 1:
        stamp(ink, core, np.array([pts[0], pts[0]]), s)
        return
    while s["drawn"] + 1 < len(pts):
        stamp(ink, core, seg_curve(pts, s["drawn"]), s)
        s["drawn"] += 1


def draw_full(ink, core, s):
    pts = s["pts"]
    if s["erase"]:
        for i, p in enumerate(pts):
            erase_line(ink, core, pts[i - 1] if i else p, p, s["sizes"][i])
    elif len(pts) == 1:
        stamp(ink, core, np.array([pts[0], pts[0]]), s)
    else:
        for i in range(len(pts) - 1):
            stamp(ink, core, seg_curve(pts, i), s)
    s["drawn"] = max(0, len(pts) - 1)


# ---- UI helpers -------------------------------------------------------------------------
def rrect(img, p1, p2, r, color):
    (x1, y1), (x2, y2) = p1, p2
    cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, -1)
    cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, -1)
    for c in ((x1 + r, y1 + r), (x2 - r, y1 + r), (x1 + r, y2 - r), (x2 - r, y2 - r)):
        cv2.circle(img, c, r, color, -1, AA)


def draw_icon(img, kind, cx, cy, r):
    c, k = (240, 240, 240), int(r * 0.5)
    if kind == "eraser":
        cv2.rectangle(img, (cx - k, cy - int(k * .65)), (cx + k, cy + int(k * .65)), c, 2, AA)
        cv2.line(img, (cx - int(k * .2), cy - int(k * .65)), (cx - int(k * .2), cy + int(k * .65)), c, 2, AA)
    elif kind == "undo":
        cv2.line(img, (cx + k, cy + int(k * .7)), (cx + k, cy - int(k * .2)), c, 2, AA)
        cv2.arrowedLine(img, (cx + k, cy - int(k * .2)), (cx - k, cy - int(k * .2)), c, 2, AA, tipLength=0.45)
    elif kind == "redo":
        cv2.line(img, (cx - k, cy + int(k * .7)), (cx - k, cy - int(k * .2)), c, 2, AA)
        cv2.arrowedLine(img, (cx - k, cy - int(k * .2)), (cx + k, cy - int(k * .2)), c, 2, AA, tipLength=0.45)
    elif kind == "clear":
        cv2.line(img, (cx - k, cy - k), (cx + k, cy + k), c, 2, AA)
        cv2.line(img, (cx - k, cy + k), (cx + k, cy - k), c, 2, AA)
    else:  # size_down / size_up
        cv2.line(img, (cx - k, cy), (cx + k, cy), c, 3, AA)
        if kind == "size_up":
            cv2.line(img, (cx, cy - k), (cx, cy + k), c, 3, AA)


def make_layout(w):
    n = len(BUTTONS)
    step = min(88.0, (w - 60) / n)
    r = int(step * 0.32)
    x0 = (w - step * n) / 2 + step / 2
    return [(int(x0 + i * step), 42, r) for i in range(n)], step


HELP_LINES = [
    ("1 finger", "DRAW", (90, 255, 120)),
    ("2 fingers", "SELECT - hover a button", (0, 220, 255)),
    ("Open palm", "ERASE - palm is a big eraser", (255, 200, 90)),
    ("Fist, thumb down", "UNDO - hold 0.5 s", (120, 120, 255)),
    ("Fist, thumb up", "REDO - hold 0.5 s", (255, 150, 230)),
    ("Fist / other", "pen up", (170, 170, 170)),
]


# ---- the app -----------------------------------------------------------------------------
class AirDraw:
    def __init__(self, w, h):
        self.w, self.h = w, h
        shape = (h, w, 3)
        self.ink, self.core = np.zeros(shape, np.uint8), np.zeros(shape, np.uint8)
        self.live, self.live_core = np.zeros(shape, np.uint8), np.zeros(shape, np.uint8)
        self.strokes, self.redo_stack = [], []
        self.slots = [HandSlot(), HandSlot()]
        self.color_idx, self.tool, self.size = 0, "pen", 8
        self.msg, self.msg_until = "", 0.0
        self.bg_mode, self.fps, self.art = 1, 0.0, None
        self.show_help, self.help_until = False, time.perf_counter() + 9.0
        self.layout = make_layout(w)

    # -- hand bookkeeping --
    def assign(self, hands):
        """Give each detected hand to a slot, keeping every hand in the same slot over time."""
        out = [None, None]
        if not hands:
            return out
        free = 0.3 * self.w

        def cost(h, s):
            return free if s.wrist is None else float(np.linalg.norm(h[0] - s.wrist))

        if len(hands) == 1:
            out[int(np.argmin([cost(hands[0], s) for s in self.slots]))] = hands[0]
            return out
        a, b = sorted(hands[:2], key=lambda h: h[0][0])      # left-to-right on screen
        straight = cost(a, self.slots[0]) + cost(b, self.slots[1])
        swapped = cost(a, self.slots[1]) + cost(b, self.slots[0])
        return [a, b] if straight <= swapped else [b, a]

    def update(self, hands, now):
        for slot, hand in zip(self.slots, self.assign(hands)):
            self.update_slot(slot, hand, now)

    def clamp(self, p):
        return float(np.clip(p[0], 0, self.w - 1)), float(np.clip(p[1], 0, self.h - 1))

    def update_slot(self, slot, hand, now):
        if hand is None:
            slot.lost += 1
            if slot.lost > LOST_GRACE:
                self.end_stroke(slot)
                slot.reset()
            return
        slot.lost, slot.pts, slot.wrist = 0, hand, hand[0]
        slot.mode = mode = slot.gesture.update(slot.gesture.classify(hand))

        tip = slot.tip_f(hand[8], now)
        palm = slot.palm_f(hand[[0, 5, 9, 13, 17]].mean(axis=0), now)
        pw = float(np.linalg.norm(hand[5] - hand[17]))
        slot.palm_w = pw if slot.palm_w is None else 0.8 * slot.palm_w + 0.2 * pw
        diameter = float(np.clip(slot.palm_w * 1.5, ERASE_MIN, ERASE_MAX))
        slot.erase_r = diameter / 2
        tx, ty = self.clamp(tip)
        px, py = self.clamp(palm)
        slot.cursor = (int(tx), int(ty)) if mode in ("DRAW", "SELECT") else (int(px), int(py))

        sign = mode if mode in ("UNDO", "REDO") else None
        if sign != slot.sign:
            slot.sign, slot.sign_t = sign, now

        if mode == "DRAW" and ty > BAR_H:
            slot.hover, slot.hover_t = None, float("inf")
            erasing = self.tool == "eraser"
            self.add_point(slot, np.array([tx, ty]), erasing, self.size * 3 if erasing else self.size)
        elif mode == "ERASE" and py > BAR_H:
            slot.hover, slot.hover_t = None, float("inf")
            self.add_point(slot, np.array([px, py]), True, int(diameter))
        elif mode == "SELECT":
            self.end_stroke(slot)
            self.handle_hover(slot, tx, ty, now)
        else:
            self.end_stroke(slot)
            slot.hover, slot.hover_t = None, float("inf")
            if sign and now - slot.sign_t >= SIGN_HOLD:
                self.undo() if sign == "UNDO" else self.redo()
                slot.sign_t = now - SIGN_HOLD + SIGN_REPEAT

    # -- strokes --
    def add_point(self, slot, p, erase, size):
        cur = slot.current
        if cur is not None and (cur["erase"] != erase
                                or np.linalg.norm(cur["pts"][-1] - p) > JUMP_FRAC * self.w):
            self.end_stroke(slot)
            cur = None
        if cur is None:
            cur = {"pts": [], "sizes": [], "color": PALETTE[self.color_idx][1],
                   "erase": erase, "size": size, "drawn": 0}
            self.strokes.append(cur)
            self.redo_stack.clear()            # drawing something new ends the redo history
            slot.current = cur
        pts = cur["pts"]
        if pts and np.linalg.norm(pts[-1] - p) < MIN_STEP:
            return
        pts.append(p)
        cur["sizes"].append(size)
        if erase:
            erase_line(self.ink, self.core, pts[-2] if len(pts) > 1 else p, p, size)
        else:
            advance(self.ink, self.core, cur)

    def end_stroke(self, slot):
        if slot.current is not None:
            finalize(self.ink, self.core, slot.current)
            slot.current = None

    def end_all(self):
        for slot in self.slots:
            self.end_stroke(slot)

    # -- toolbar --
    def handle_hover(self, slot, x, y, now):
        idx = None
        if y < BAR_H:
            dists = [np.hypot(x - cx, y - cy) for cx, cy, _ in self.layout[0]]
            best = int(np.argmin(dists))
            if dists[best] <= self.layout[0][best][2] * 1.7:
                idx = best
        if idx is None:
            slot.hover, slot.hover_t = None, float("inf")
        elif idx != slot.hover:
            slot.hover, slot.hover_t = idx, now
        elif now - slot.hover_t >= DWELL:
            self.press(slot, idx, now)

    def press(self, slot, idx, now):
        kind, arg = BUTTONS[idx]
        if kind == "color":
            self.color_idx, self.tool = arg, "pen"
        elif kind == "eraser":
            self.tool = "eraser"
        elif kind == "undo":
            self.undo()
        elif kind == "redo":
            self.redo()
        elif kind == "clear":
            self.clear()
        elif kind == "size_down":
            self.size = max(2, self.size - 2)
        elif kind == "size_up":
            self.size = min(40, self.size + 2)
        slot.hover_t = now - DWELL + REPEAT if kind.startswith("size") else float("inf")

    # -- history --
    def rebuild(self):
        self.ink.fill(0)
        self.core.fill(0)
        for s in self.strokes:
            draw_full(self.ink, self.core, s)

    def undo(self):
        self.end_all()
        if not self.strokes:
            self.flash("Nothing to undo")
            return
        self.redo_stack.append(self.strokes.pop())
        self.rebuild()
        self.flash("Undo")

    def redo(self):
        self.end_all()
        if not self.redo_stack:
            self.flash("Nothing to redo")
            return
        s = self.redo_stack.pop()
        self.strokes.append(s)
        draw_full(self.ink, self.core, s)
        self.flash("Redo")

    def clear(self):
        self.end_all()
        self.strokes.clear()
        self.redo_stack.clear()
        self.ink.fill(0)
        self.core.fill(0)
        self.flash("Cleared")

    def flash(self, text, secs=1.2):
        self.msg, self.msg_until = text, time.perf_counter() + secs

    def save(self):
        folder = Path(__file__).resolve().parent / "drawings"
        folder.mkdir(exist_ok=True)
        name = datetime.now().strftime("drawing_%Y%m%d_%H%M%S.png")
        if self.art is not None:
            cv2.imwrite(str(folder / name), self.art)
        self.flash(f"Saved drawings/{name}", 2.5)

    # -- drawing the frame --
    def render(self, frame, now):
        h, w = self.h, self.w
        self.live.fill(0)
        self.live_core.fill(0)
        for slot in self.slots:                   # not-yet-final tip of each live stroke
            cur = slot.current
            if cur is not None and not cur["erase"]:
                if len(cur["pts"]) >= 2:
                    stamp(self.live, self.live_core, seg_curve(cur["pts"], len(cur["pts"]) - 2), cur)
                elif len(cur["pts"]) == 1:
                    stamp(self.live, self.live_core, np.array([cur["pts"][0]] * 2), cur)

        layers = cv2.add(cv2.add(self.ink, self.core), cv2.add(self.live, self.live_core))
        small = cv2.resize(layers, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA)
        glow = cv2.addWeighted(cv2.GaussianBlur(small, (0, 0), 4), 1.1 * GLOW,
                               cv2.GaussianBlur(small, (0, 0), 11), 1.0 * GLOW, 0)
        glow = cv2.resize(glow, (w, h), interpolation=cv2.INTER_LINEAR)
        self.art = cv2.add(layers, glow)

        alpha = BG_MODES[self.bg_mode][1]
        bg = cv2.convertScaleAbs(frame, alpha=alpha) if alpha > 0 else np.zeros_like(frame)
        out = cv2.add(bg, self.art)

        for i, slot in enumerate(self.slots):
            self.draw_hand(out, slot, SKELETON[i])
        self.draw_toolbar(out, now)
        for slot in self.slots:
            self.draw_cursor(out, slot, now)
        self.draw_status(out, now)
        if self.show_help or now < self.help_until:
            self.draw_help(out)
        return out

    def draw_hand(self, out, slot, color):
        if slot.pts is None or slot.lost:
            return
        pts = [(int(x), int(y)) for x, y in slot.pts]
        for a, b in HAND_CONNECTIONS:
            cv2.line(out, pts[a], pts[b], color, 1, AA)
        for i, p in enumerate(pts):
            cv2.circle(out, p, 5 if i in TIPS or i == 4 else 3, (255, 255, 255), -1, AA)

    def draw_toolbar(self, out, now):
        centers, step = self.layout
        x1, x2 = centers[0][0] - int(step / 2) - 12, centers[-1][0] + int(step / 2) + 12
        roi = out[0:BAR_H]
        over = roi.copy()
        rrect(over, (x1, 8), (x2, BAR_H - 6), 22, (28, 22, 22))
        cv2.addWeighted(over, 0.62, roi, 0.38, 0, roi)

        for i, ((kind, arg), (cx, cy, r)) in enumerate(zip(BUTTONS, centers)):
            active = (kind == "color" and self.tool == "pen" and arg == self.color_idx) or \
                     (kind == "eraser" and self.tool == "eraser")
            if kind == "color":
                cv2.circle(out, (cx, cy), r, PALETTE[arg][1], -1, AA)
            else:
                cv2.circle(out, (cx, cy), r, (75, 66, 66), -1, AA)
                draw_icon(out, kind, cx, cy, r)
                label = LABELS[kind]
                tw = cv2.getTextSize(label, FONT, 0.4, 1)[0][0]
                cv2.putText(out, label, (cx - tw // 2, cy + r + 20), FONT, 0.4, (200, 200, 200), 1, AA)
            if active:
                cv2.circle(out, (cx, cy), r + 6, (255, 255, 255), 2, AA)
            for slot in self.slots:
                if slot.hover == i:
                    cv2.circle(out, (cx, cy), r + 10, (130, 130, 130), 1, AA)
                    if np.isfinite(slot.hover_t):
                        prog = float(np.clip((now - slot.hover_t) / DWELL, 0, 1))
                        cv2.ellipse(out, (cx, cy), (r + 10, r + 10), -90, 0, int(360 * prog),
                                    (255, 255, 255), 3, AA)

    def draw_cursor(self, out, slot, now):
        if slot.cursor is None or slot.lost:
            return
        cx, cy = slot.cursor
        mode = slot.mode
        erasing = self.tool == "eraser"
        col = PALETTE[self.color_idx][1]
        if mode == "DRAW" and cy > BAR_H:
            if erasing:
                cv2.circle(out, slot.cursor, max(6, self.size * 3 // 2), (170, 170, 170), 2, AA)
            else:
                r = max(4, self.size // 2)
                cv2.circle(out, slot.cursor, r, col, -1, AA)
                cv2.circle(out, slot.cursor, r + 7, (255, 255, 255), 1, AA)
        elif mode == "ERASE":
            r = int(slot.erase_r)
            over = out.copy()
            cv2.circle(over, slot.cursor, r, (200, 200, 200), -1, AA)
            cv2.addWeighted(over, 0.18, out, 0.82, 0, out)
            cv2.circle(out, slot.cursor, r, (255, 255, 255), 2, AA)
            cv2.putText(out, "ERASE", (cx - 26, cy + 5), FONT, 0.5, (255, 255, 255), 1, AA)
        elif mode in ("UNDO", "REDO"):
            r = 40
            cv2.circle(out, slot.cursor, r, (90, 90, 90), 2, AA)
            prog = float(np.clip((now - slot.sign_t) / SIGN_HOLD, 0, 1)) if slot.sign == mode else 0.0
            ring = (120, 120, 255) if mode == "UNDO" else (255, 150, 230)
            if prog > 0:
                cv2.ellipse(out, slot.cursor, (r, r), -90, 0, int(360 * prog), ring, 4, AA)
            tw = cv2.getTextSize(mode, FONT, 0.6, 2)[0][0]
            cv2.putText(out, mode, (cx - tw // 2, cy - r - 12), FONT, 0.6, ring, 2, AA)
        else:
            cv2.circle(out, slot.cursor, 14, (255, 255, 255), 2, AA)
            cv2.circle(out, slot.cursor, 3, col, -1, AA)

    def draw_status(self, out, now):
        h, w = self.h, self.w
        roi = out[h - 44:h]
        over = roi.copy()
        over[:] = (24, 20, 20)
        cv2.addWeighted(over, 0.65, roi, 0.35, 0, roi)
        dots = {"DRAW": (90, 255, 120), "SELECT": (0, 220, 255), "ERASE": (255, 200, 90),
                "UNDO": (120, 120, 255), "REDO": (255, 150, 230), "PEN UP": (170, 170, 170)}
        x = 24
        active = [(i, s) for i, s in enumerate(self.slots) if s.mode != "NO HAND" and not s.lost]
        if not active:
            cv2.circle(out, (x, h - 22), 7, (60, 60, 255), -1, AA)
            cv2.putText(out, "NO HAND", (x + 18, h - 16), FONT, 0.55, (235, 235, 235), 1, AA)
            x += 140
        for i, s in active:
            cv2.circle(out, (x, h - 22), 7, dots.get(s.mode, (170, 170, 170)), -1, AA)
            text = f"Hand {i + 1}: {s.mode}"
            cv2.putText(out, text, (x + 16, h - 16), FONT, 0.55, (235, 235, 235), 1, AA)
            x += cv2.getTextSize(text, FONT, 0.55, 1)[0][0] + 40
        info = f"Brush {self.size}px    {self.fps:.0f} FPS    BG: {BG_MODES[self.bg_mode][0]}"
        cv2.putText(out, info, (x + 10, h - 16), FONT, 0.55, (200, 200, 200), 1, AA)
        hint = "H help | Q quit | U undo | R redo | C clear | S save | B bg | F fullscreen"
        tw = cv2.getTextSize(hint, FONT, 0.45, 1)[0][0]
        if w - tw - 20 > x + 330:
            cv2.putText(out, hint, (w - tw - 20, h - 17), FONT, 0.45, (160, 160, 160), 1, AA)
        if now < self.msg_until:
            tw = cv2.getTextSize(self.msg, FONT, 1.0, 2)[0][0]
            cv2.putText(out, self.msg, ((w - tw) // 2, h // 2), FONT, 1.0, (255, 255, 255), 2, AA)

    def draw_help(self, out):
        w, h = self.w, self.h
        pw, ph = 560, 356
        x1, y1 = (w - pw) // 2, (h - ph) // 2 + 20
        over = out.copy()
        rrect(over, (x1, y1), (x1 + pw, y1 + ph), 24, (20, 16, 16))
        cv2.addWeighted(over, 0.8, out, 0.2, 0, out)
        cv2.putText(out, "HAND SIGNS  (either hand - or use both!)", (x1 + 28, y1 + 46),
                    FONT, 0.7, (255, 255, 255), 2, AA)
        for i, (sign, action, col) in enumerate(HELP_LINES):
            y = y1 + 96 + i * 38
            cv2.circle(out, (x1 + 36, y - 6), 7, col, -1, AA)
            cv2.putText(out, sign, (x1 + 56, y), FONT, 0.6, (240, 240, 240), 1, AA)
            cv2.putText(out, action, (x1 + 250, y), FONT, 0.6, col, 1, AA)
        cv2.putText(out, "Press H to show / hide this panel", (x1 + 28, y1 + ph - 22),
                    FONT, 0.5, (160, 160, 160), 1, AA)


# ---- main ----------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0, help="camera index (try 1 if 0 fails)")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--lite", action="store_true", help="faster hand model if your PC is slow")
    args = ap.parse_args()

    cam = Camera(args.camera, args.width, args.height)
    first = cam.read()
    if first is None:
        print("Could not read from the camera. Close apps using it (Zoom, Teams) or try --camera 1")
        cam.release()
        return
    h, w = first.shape[:2]
    app = AirDraw(w, h)

    hands = mp.solutions.hands.Hands(
        max_num_hands=2, model_complexity=0 if args.lite else 1,
        min_detection_confidence=0.7, min_tracking_confidence=0.7,
    )
    cv2.namedWindow(TITLE, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(TITLE, min(w, 1280), min(h, 720))
    fullscreen, last = False, time.perf_counter()

    while True:
        frame = cam.read()
        if frame is None:
            continue
        frame = cv2.flip(frame, 1)
        now = time.perf_counter()
        app.fps = 0.9 * app.fps + 0.1 * (1.0 / max(now - last, 1e-3))
        last = now

        small = cv2.resize(frame, (640, int(640 * h / w))) if w > 640 else frame
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        res = hands.process(rgb)
        found = []
        if res.multi_hand_landmarks:
            for hl in res.multi_hand_landmarks:
                found.append(np.array([[p.x * w, p.y * h] for p in hl.landmark]))

        app.update(found, now)
        cv2.imshow(TITLE, app.render(frame, now))

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27) or cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1:
            break
        elif key == ord("u"):
            app.undo()
        elif key == ord("r"):
            app.redo()
        elif key == ord("c"):
            app.clear()
        elif key == ord("s"):
            app.save()
        elif key == ord("e"):
            app.tool = "pen" if app.tool == "eraser" else "eraser"
        elif key == ord("b"):
            app.bg_mode = (app.bg_mode + 1) % len(BG_MODES)
        elif key == ord("h"):
            app.show_help, app.help_until = not (app.show_help or now < app.help_until), 0.0
        elif key == ord("f"):
            fullscreen = not fullscreen
            cv2.setWindowProperty(TITLE, cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
        elif key in (ord("+"), ord("=")):
            app.size = min(40, app.size + 2)
        elif key in (ord("-"), ord("_")):
            app.size = max(2, app.size - 2)

    cam.release()
    hands.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()