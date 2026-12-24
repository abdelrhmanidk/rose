"""
code-rose: a love letter that opens and turns into a 3D rose,
drawn entirely with characters.
Pure Python and math. No Blender, no After Effects.

    pip install numpy pillow          (plus ffmpeg on your PATH,
                                       or: pip install imageio-ffmpeg)
    python rose.py                    render rose.mp4
    python rose.py --frame 14         save a single still at second 14
    python rose.py --preview          quick half-size render
"""
import argparse
import math
import multiprocessing as mp
import os
import shutil
import subprocess
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# ------------------------------------------------------------------ settings
INTRO = ""                               # small text above the envelope ("" for none)
MUSIC = "song.mp3"                       # any song file next to this script ("" for none)
MUSIC_START = 135.6                      # song comes in at 2:17, as the heart splits
LETTER = [                               # one string per line, the last one is red
    "If I could give you one thing,",
    "I'd let you see yourself",
    "the way I do.",
]
ROSE_COLOR = (235, 32, 82)
ROSE_DEEP = (120, 4, 24)                 # colour in the folds
LEAF_COLOR = (52, 150, 92)
GLYPHS = "01{}[]()<>=+*#%&@$rose"        # characters the rose is made of
LETTER_GLYPHS = "iloveyou"               # characters the envelope is made of

WIDTH, HEIGHT, FPS = 1080, 1920, 30
ROSE_TIME = 12.0                         # seconds for the rose to grow and open
HOLD_TIME = 11.3                         # extra seconds of spinning, ends on a pause in the song
READ_TIME = 1.2                          # pause after the letter is written
SPIN = 200.0                             # degrees turned during ROSE_TIME
PETALS = 34
FALLING = 20
SEED = 42

# ------------------------------------------------------------------- helpers
UNIT = 250.0                             # pixels per 3D unit at 1080 wide
CAM_DIST = 9.0
CAM_TILT = math.radians(27)
CENTER = (0.5, 0.355)                    # flower position on screen
STEP = 0.029                             # distance between characters
GOLDEN = math.pi * (3 - math.sqrt(5))
LIGHT = np.array([-0.45, 0.75, 0.55])
LIGHT = LIGHT / np.linalg.norm(LIGHT)


def smooth(x, a=0.0, b=1.0):
    """0 before a, 1 after b, eased in between."""
    x = np.clip((x - a) / (b - a), 0.0, 1.0)
    return x * x * (3 - 2 * x)


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def grid(nu, nv):
    """u runs across a surface (-1..1), v runs along it (0..1)."""
    return np.meshgrid(np.linspace(-1, 1, nu), np.linspace(0, 1, nv), indexing="ij")


def surface(x, y, z, color, shade):
    """Turn a parametric grid into points, normals, colours and shading."""
    p = np.stack([x, y, z], -1)
    n = np.cross(np.gradient(p, axis=0), np.gradient(p, axis=1))
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
    color = np.broadcast_to(np.asarray(color, float), p.shape)
    shade = np.broadcast_to(shade, x.shape)
    return p.reshape(-1, 3), n.reshape(-1, 3), color.reshape(-1, 3), shade.reshape(-1)


def moved(part, matrix, offset):
    p, n, c, s = part
    return p @ matrix.T + offset, n @ matrix.T, c, s


# ------------------------------------------------------------------ geometry
def rose_petal(i, bloom):
    """One petal. Inner ones hug the core, outer ones open and curl down."""
    t = i / (PETALS - 1)
    rng = np.random.default_rng(SEED + i)
    jitter = rng.uniform(-1, 1, 4)
    opened = t ** 0.8 * bloom

    length = 0.66 + 0.36 * t
    tilt = math.radians(80 * opened + 5 * jitter[0])
    curl = math.radians(75 * opened ** 1.6 + 8 * jitter[1])
    cup = math.radians(34) * (1 - opened) ** 1.5     # closed petals bulge, then lean in
    half = 1.45 - 0.80 * t ** 0.7                    # half width, radians
    r0 = 0.02 + 0.16 * t * (0.55 + 0.45 * bloom)

    # Size the grid for the open flower, so characters stay put while it blooms.
    reach = max(0.02 + 0.16 * t + length * math.sin(math.radians(80 * t ** 0.8)) * 0.8, 0.10 + 0.14 * t)
    nu = max(int(2 * half * reach / STEP), 14)
    nv = int(length / STEP)
    u, v = grid(nu, nv)

    # Petal outline: rounded shoulders with a slight point in the middle.
    edge = 1 - 0.24 * np.abs(u) ** 2.6 + 0.07 * t * (1 - np.abs(u)) ** 2
    s = v * edge

    # Walk along the bending mid-line to get radius and height.
    k = np.linspace(0, 1.1, 80)
    a = tilt * smooth(k, 0.0, 0.7) + curl * k ** 4 + cup * np.cos(math.pi * np.clip(k * 1.15, 0, 1))
    r_line = r0 + length * np.cumsum(np.sin(a)) * (k[1] - k[0])
    y_line = length * np.cumsum(np.cos(a)) * (k[1] - k[0])
    r = np.interp(s, k, r_line)
    y = np.interp(s, k, y_line)

    ripple = np.sin(4.5 * u + 6 * jitter[2]) * s ** 3
    r = np.maximum(r + 0.035 * u * (1 - 0.4 * t) + 0.02 * ripple * t, 0.01)
    y = y - 0.22 - 0.20 * t + 0.035 * ripple * t
    theta = i * GOLDEN + 0.15 * jitter[3] + u * half * (0.72 + 0.28 * np.sin(math.pi * s))

    depth = np.clip(s, 0, 1) ** 1.3                  # dark at base, bright at rim
    mix = (depth * (0.25 + 0.75 * t))[..., None]
    color = np.array(ROSE_DEEP) * (1 - mix) + np.array(ROSE_COLOR) * mix
    rim = smooth(v, 0.90, 1.0)
    color = color + rim[..., None] * (np.array(ROSE_COLOR) - color) * 0.7
    shade = (0.10 + 0.80 * depth ** 1.4) * (0.55 + 0.45 * t ** 0.6) + 0.42 * rim
    return surface(r * np.sin(theta), y, r * np.cos(theta), color, shade)


def leaf(length, width, droop=0.25, fold=0.35):
    """A serrated leaf growing along +x from the origin."""
    u, v = grid(max(int(2 * width / STEP), 5), max(int(length / STEP), 6))
    teeth = 1 + 0.07 * np.abs((v * 9) % 1 - 0.5) * np.abs(u)
    w = width * np.sin(math.pi * np.clip(v, 0.02, 0.985) ** 0.8) ** 0.75 * teeth
    y = fold * np.abs(u) * w - droop * length * v ** 2
    vein = np.maximum(np.exp(-(u * 7) ** 2), 0.5 * (np.abs((v * 7 - np.abs(u) * 1.6) % 1 - 0.5) < 0.1))
    return surface(length * v, y, u * w, LEAF_COLOR, 0.62 + 0.45 * vein)


def stem_line(s):
    """Centre of the stem; s=0 under the flower, s=1 at the bottom."""
    return np.stack([0.10 * np.sin(2.6 * s) - 0.05 * s, -0.30 - 2.75 * s, 0.05 * np.sin(3 * s)], -1)


def tube(points, radius, around, color, shade):
    ang = np.linspace(0, 2 * math.pi, around, endpoint=False)[:, None]
    ring = np.stack([np.cos(ang), 0 * ang, np.sin(ang)], -1)
    p = points[None] + ring * np.asarray(radius).reshape(1, -1, 1)
    n = np.broadcast_to(ring, p.shape)
    m = p.shape[0] * p.shape[1]
    return (p.reshape(-1, 3), n.reshape(-1, 3),
            np.broadcast_to(np.asarray(color, float), (m, 3)), np.full(m, shade))


def stem_and_leaves(grow):
    """The stem rises from the bottom, then leaves unfold."""
    parts = []
    top = 1 - smooth(grow, 0.0, 0.6)
    s = np.arange(top, 1.0, STEP / 2.75)
    if len(s) > 1:
        parts.append(tube(stem_line(s), 0.060 + 0.016 * s, 16, LEAF_COLOR, 0.72))

    for k, at in enumerate([0.14, 0.27, 0.40, 0.55, 0.68, 0.82]):       # thorns
        if at > top:
            h = np.linspace(0, 1, 6)
            line = np.stack([0.06 + 0.12 * h, 0.05 * h, 0 * h], -1)
            thorn = tube(line, 0.03 * (1 - h), 6, LEAF_COLOR, 0.6)
            parts.append(moved(thorn, rot_y(k * 2.1), stem_line(at)))

    for at, turn, start in [(0.40, math.pi * 0.95, 0.45), (0.62, 0.1, 0.60)]:
        size = float(smooth(grow, start, start + 0.38))
        if size < 0.05:
            continue
        base, m = stem_line(at), rot_y(turn)
        h = np.arange(0, 0.55 * size, STEP * 0.8)
        twig = np.stack([h, 0.16 * h, 0 * h], -1)
        parts.append(moved(tube(twig, np.full(len(h), 0.022), 6, LEAF_COLOR, 0.65), m, base))
        tip = np.array([0.55, 0.09, 0]) * size
        for spin, dist, scale in [(0.0, 1.0, 1.0), (1.15, 0.72, 0.78), (-1.15, 0.72, 0.78)]:
            blade = leaf(0.68 * scale * size, 0.23 * scale * size)
            # Lean each leaf toward the camera side so its face is visible.
            parts.append(moved(blade, m @ rot_y(spin) @ rot_x(0.35), base + m @ (tip * dist)))
    return parts


def sepals(bloom):
    h = np.linspace(0, 1, 9)                         # the green cup under the petals
    cup = np.stack([0 * h, -0.42 + 0.22 * h, 0 * h], -1)
    parts = [tube(cup, 0.06 + 0.11 * np.sin(h * 1.6), 26, LEAF_COLOR, 0.7)]
    for k in range(5):
        blade = leaf(0.34, 0.075, droop=-0.5 + 0.9 * bloom, fold=0.2)
        parts.append(moved(blade, rot_y(k * 2 * math.pi / 5 + 0.3), np.array([0.05, -0.36, 0.0])))
    return parts


def falling_petals(t, start):
    """Loose petals drifting down around the rose (not turning with it)."""
    parts = []
    rng = np.random.default_rng(SEED + 1000)
    for _ in range(FALLING):
        ang, dist, y0, speed, size, phase = rng.uniform(
            [0, 0.9, 0, 0.25, 0.065, 0], [2 * math.pi, 1.9, 5.6, 0.55, 0.13, 6.28])
        fade = float(smooth(t, start + phase * 0.25, start + phase * 0.25 + 1.0))
        if fade <= 0.02:
            continue
        drop = (y0 + speed * t) % 5.6                # loops from top to bottom
        fade *= float(smooth(drop, 0, 0.5) * (1 - smooth(drop, 5.0, 5.6)))
        y = 2.2 - drop
        u, v = grid(max(int(2 * size / STEP), 7), max(int(2 * size / STEP), 7))
        w = size * np.sin(math.pi * np.clip(v, 0.03, 0.97) ** 0.65) ** 0.6
        shape = surface(u * w, size * (0.5 * u ** 2 + 0.7 * (v - 0.5) ** 2),
                        size * 2 * (v - 0.5), ROSE_COLOR, (0.45 + 0.4 * v) * fade)
        m = rot_y(phase + 0.9 * t) @ rot_x(0.9 * math.sin(1.3 * t + phase) + phase)
        sway = 0.18 * math.sin(1.1 * t + phase)
        parts.append(moved(shape, m, np.array(
            [dist * math.cos(ang) + sway, y, 0.8 * dist * math.sin(ang)])))
    return parts


# ----------------------------------------------------------------- rendering
FONT_PATHS = [
    "DejaVuSansMono.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    "/System/Library/Fonts/Menlo.ttc", "C:/Windows/Fonts/consola.ttf", "consola.ttf",
]


def load_font(size):
    for path in FONT_PATHS:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def glyph_atlas(cell_w, cell_h):
    """Every character as a small brightness mask."""
    big = 4
    font = load_font(int(cell_h * big * 1.02))
    masks = []
    for ch in GLYPHS + LETTER_GLYPHS:
        img = Image.new("L", (cell_w * big, cell_h * big))
        ImageDraw.Draw(img).text((cell_w * big / 2, cell_h * big / 2), ch, 255, font=font, anchor="mm")
        masks.append(np.asarray(img.resize((cell_w, cell_h), Image.LANCZOS), np.float32) / 255)
    return np.clip(np.stack(masks) * 1.35, 0, 1)


def draw_points(canvas, parts, scale, atlas):
    """Project points and stamp characters from far to near."""
    p = np.concatenate([q[0] for q in parts])
    n = np.concatenate([q[1] for q in parts])
    color = np.concatenate([q[2] for q in parts])
    shade = np.concatenate([q[3] for q in parts])
    # A fixed random character per point, so the texture does not flicker.
    glyph = np.concatenate([np.arange(len(q[0])) * 7919 % 10007 for q in parts]) % len(GLYPHS)

    cam = rot_x(CAM_TILT)
    p, n = p @ cam.T, n @ cam.T
    n = np.where(n[:, 2:3] < 0, -n, n)               # two-sided surfaces
    light = 0.30 + 0.80 * np.clip(n @ LIGHT, 0, 1) + 0.25 * (1 - n[:, 2]) ** 3
    fog = np.clip(1.0 + 0.16 * p[:, 2], 0.55, 1.2)
    rgb = np.clip(color * (light * shade * fog * 1.25)[:, None], 0, 255)

    persp = CAM_DIST / (CAM_DIST - p[:, 2]) * UNIT * scale
    h, w = canvas.shape[:2]
    stamp(canvas, CENTER[0] * w + p[:, 0] * persp, CENTER[1] * h - p[:, 1] * persp,
          p[:, 2], rgb, glyph, atlas)


def stamp(canvas, px, py, depth, rgb, glyph, atlas, back=0.16):
    """Draw characters centred on (px, py); higher depth lands on top."""
    h, w = canvas.shape[:2]
    gh, gw = atlas.shape[1:]
    x = np.floor(px - gw / 2).astype(int)
    y = np.floor(py - gh / 2).astype(int)
    keep = (x >= 0) & (y >= 0) & (x < w - gw) & (y < h - gh)
    order = np.flatnonzero(keep)
    order = order[np.argsort(depth[order], kind="stable")]

    yy, xx = np.mgrid[:gh, :gw]
    where = (y[order, None, None] + yy) * w + x[order, None, None] + xx
    # Later writes win. The dim cell background hides whatever is behind it.
    owner = np.full(h * w, -1, np.int64)
    owner[where.ravel()] = np.arange(where.size)
    hit = np.flatnonzero(owner >= 0)
    src = owner[hit]
    point = order[src // (gh * gw)]
    ink = atlas.reshape(len(atlas), -1)[glyph[point], src % (gh * gw)]
    canvas.reshape(-1, 3)[hit] = rgb[point] * (back + (1 - back) * ink)[:, None]


def fireflies(canvas, t, scale):
    rng = np.random.default_rng(SEED + 5)
    h, w = canvas.shape[:2]
    for _ in range(46):
        fx, fy, sp, ph, size = rng.uniform([0, 0.05, 0.003, 0, 1.0], [1, 0.95, 0.012, 6.28, 2.6])
        x = int((fx + 0.012 * math.sin(0.6 * t + ph)) % 1 * (w - 20)) + 10
        y = int((0.05 + (fy - sp * t) % 0.90) * h)
        glow = (0.35 + 0.65 * math.sin(1.7 * t + ph) ** 2) * min(t, 1)
        r = max(size * scale, 0.8)
        k = int(3 * r) + 1
        yy, xx = np.mgrid[-k:k + 1, -k:k + 1]
        dot = np.exp(-(xx ** 2 + yy ** 2) / (r * r))[..., None] * glow
        y0, x0 = max(y - k, 0), max(x - k, 0)
        patch = canvas[y0:y + k + 1, x0:x + k + 1]
        dot = dot[y0 - y + k:, x0 - x + k:][:patch.shape[0], :patch.shape[1]]
        patch += dot * np.array([205, 200, 140])


# --------------------------------------------------------------- love letter
# Timeline of the opening scene, in seconds. Longer letters take longer to type.
T_SPLIT, T_FLAP, T_RISE, T_TYPE = 1.4, 2.0, 2.6, 3.5
TYPE_SPEED = 22                          # characters per second
T_DISSOLVE = T_TYPE + sum(map(len, LETTER)) / TYPE_SPEED + READ_TIME
T_ROSE = T_DISSOLVE - 0.2                # the stem starts growing here
DURATION = T_ROSE + ROSE_TIME + HOLD_TIME

ENV_W, ENV_H = 620, 400                  # envelope size in pixels at 1080 wide
PAPER_W, LINE_H = 530, 62
PAPER_H = 116 + LINE_H * len(LETTER)
CELL = np.array([8.0, 9.0])              # spacing of the letter's characters
CREAM = np.array([200, 192, 176.0])
PAPER = np.array([226, 216, 190.0])


def cells(width, height, top):
    """A sheet of character positions, centred on x=0."""
    x, y = np.meshgrid(np.arange(-width / 2, width / 2 + 1, CELL[0]),
                       np.arange(top, top + height + 1, CELL[1]))
    return x.ravel(), y.ravel()


def envelope_body():
    x, y = cells(ENV_W, ENV_H, 0)
    a, b = np.abs(x) / (ENV_W / 2), y / ENV_H
    seam = 0.47 + 0.53 * np.sqrt(a ** 2 + 0.012)     # bottom flap edge, rounded tip
    lower = b > seam
    shade = np.where(lower, 1.02, 0.84 + 0.10 * b)
    shade = shade * (1 - 0.60 * np.exp(-((b - seam) / 0.018) ** 2))
    return x, y, CREAM * shade[:, None]


def envelope_flap(opened):
    """The triangular flap: opened runs from 0 (closed) to 1 (standing up)."""
    x, y = cells(ENV_W, ENV_H * 0.58, 0)
    b = y / (ENV_H * 0.58)
    a = np.abs(x) / (ENV_W / 2)
    inside = a <= 1.0 - b + 0.02
    x, y, a, b = x[inside], y[inside], a[inside], b[inside]
    turn = math.cos(math.pi * opened)
    shade = np.where(1 - b - a < 0.05, 0.62, 1.0)    # darker folded edge
    shade = shade * (0.35 + 0.65 * abs(turn)) * (1.0 if turn > 0 else 0.62)
    return x, y * turn, CREAM * shade[:, None]


def paper_sheet():
    x, y = cells(PAPER_W, PAPER_H, 0)
    return x, y, np.broadcast_to(PAPER, (len(x), 3))


def letter_glyphs(n):
    return len(GLYPHS) + np.random.default_rng(SEED).integers(0, len(LETTER_GLYPHS), n)


def draw_heart(canvas, cx, cy, size, split, alpha):
    """A glossy heart seal. split pulls the two halves apart."""
    if alpha <= 0:
        return
    k = int(size * 1.35)
    yy, xx = np.mgrid[-k:k + 1, -k:k + 1] / size
    X, Y = xx * 1.12, -yy * 1.12 + 0.20
    f = X ** 2 + (Y - 0.68 * np.sqrt(np.abs(X))) ** 2 - 1    # negative inside
    dome = np.sqrt(np.clip(-f, 0, 1))
    light = np.clip(0.28 + 0.62 * dome + 0.16 * (Y - 0.3) - 0.10 * X, 0.12, 1.15)
    shine = 0.8 * np.exp(-((X + 0.50) ** 2 + (Y - 0.75) ** 2) / 0.04)
    grain = np.random.default_rng(SEED).uniform(0.78, 1.12, f.shape)
    rgb = np.array([190, 22, 42]) * (light * grain)[..., None] + 70 * shine[..., None]
    mask = np.clip(-f * 12, 0, 1)
    shadow = np.clip(1 - np.clip(f, 0, None) / 0.9, 0, 1) * 0.55
    crack = 0.07 * np.sign(np.sin(Y * 17)) * np.abs(np.sin(Y * 17)) ** 0.5
    sides = [(np.ones_like(f), 0)] if split <= 0 else [(xx < crack, -1), (xx >= crack, 1)]
    for part, side in sides:
        x0 = int(cx + side * split * size * 1.7) - k
        y0 = int(cy + abs(side) * split ** 2 * size * 0.8) - k
        patch = canvas[y0:y0 + 2 * k + 1, x0:x0 + 2 * k + 1]
        dark = (shadow * part * alpha)[..., None]
        ink = (mask * part * alpha)[..., None]
        patch *= 1 - dark
        patch *= 1 - ink
        patch += rgb * ink


def draw_text(canvas, text, cx, cy, size, color, alpha=1.0, typed=None, cursor=False):
    """Centred text; typed limits how many characters are visible."""
    if not text or alpha <= 0:
        return
    font = load_font(max(int(size), 6))
    h, w = canvas.shape[:2]
    left = cx - font.getlength(text) / 2
    shown = text if typed is None else text[:typed]
    mask = Image.new("L", (w, int(size * 2)))
    d = ImageDraw.Draw(mask)
    d.text((left, size), shown, 255, font=font, anchor="lm")
    if cursor:
        x = left + font.getlength(shown) + size * 0.1
        d.rectangle([x, size * 0.45, x + max(size * 0.07, 1), size * 1.55], fill=255)
    m = np.asarray(mask, np.float32)[..., None] / 255 * alpha
    y0 = int(cy - size)
    canvas[y0:y0 + m.shape[0]] = canvas[y0:y0 + m.shape[0]] * (1 - m) + np.array(color) * m


def letter_layout(t):
    """Screen position (1080-wide pixels) of the envelope top and paper top."""
    slide = float(smooth(t, T_FLAP, T_RISE + 0.8))
    rise = float(smooth(t, T_RISE, T_TYPE - 0.1))
    env_top = HEIGHT * 0.5 - ENV_H / 2 + slide * PAPER_H * 0.45
    return env_top, env_top + 14 - rise * (PAPER_H - 6), rise


def draw_letter(canvas, t, scale, atlas):
    env_top, paper_top, rise = letter_layout(t)
    cx = WIDTH / 2

    def put(x, y, rgb, top, back=0.16):
        stamp(canvas, (cx + x) * scale, (top + y) * scale, np.arange(len(x)), rgb,
              letter_glyphs(len(x)), atlas, back)

    opened = float(smooth(t, T_FLAP, T_FLAP + 0.7))
    if opened >= 0.5:
        put(*envelope_flap(opened), env_top)
    if rise > 0:
        x, y, rgb = paper_sheet()
        # Only the part that has left the envelope, so nothing pokes out below.
        put(x, y, rgb, paper_top, back=0.90)
        x0, x1 = (int((cx + e * (PAPER_W / 2 - 14)) * scale) for e in (-1, 1))
        y0 = int((paper_top + 14) * scale)
        y1 = int((paper_top + PAPER_H) * scale)
        line = max(int(1.5 * scale), 1)
        canvas[y0:y0 + line, x0:x1] *= 0.72
        canvas[y0:y1, x0:x0 + line] *= 0.72
        canvas[y0:y1, x1 - line:x1] *= 0.72

        longest = max(map(len, LETTER))
        size = min(27.0, (PAPER_W - 50) / max(longest, 1) / 0.61)
        left = int(max(t - T_TYPE, 0) * TYPE_SPEED)
        for i, text in enumerate(LETTER):
            last = i == len(LETTER) - 1
            here = 0 <= left and (left < len(text) or last)
            blink = left < len(text) or int(t * 2.5) % 2 == 0
            color = (165, 30, 40) if last else (62, 54, 48)
            draw_text(canvas, text, cx * scale, (paper_top + 72 + i * LINE_H) * scale, size * scale,
                      color, typed=left, cursor=here and blink and t >= T_TYPE)
            left -= len(text)
            if left < 0:
                break
    put(*envelope_body(), env_top)
    if opened < 0.5:
        x, y, rgb = envelope_flap(opened)
        put(x, y + 9, rgb * 0.25, env_top)            # soft shadow under the flap
        put(x, y, rgb, env_top)

    beat = 0.05 * max(math.sin(t * 2 * math.pi / 0.9), 0) ** 3
    split = float(smooth(t, T_SPLIT, T_SPLIT + 0.75))
    draw_heart(canvas, cx * scale, (env_top + ENV_H * 0.55) * scale, 66 * (1 + beat) * scale, split,
               float(1 - smooth(t, T_SPLIT + 0.35, T_SPLIT + 0.8)))
    draw_text(canvas, INTRO, cx * scale, HEIGHT * 0.2 * scale, 28 * scale, (170, 170, 168),
              float(smooth(t, 0.1, 0.5) * (1 - smooth(t, T_SPLIT, T_SPLIT + 0.6))))


def draw_swirl(canvas, t, scale, atlas):
    """The letter breaks into characters that spin together into a rosebud."""
    env_top, paper_top, _ = letter_layout(T_DISSOLVE)
    sheets = [(envelope_flap(1.0), env_top), (paper_sheet(), paper_top), (envelope_body(), env_top)]
    x = np.concatenate([s[0][0] for s in sheets])
    y = np.concatenate([s[1] + top for s, top in sheets])
    rgb = np.concatenate([s[0][2] for s in sheets])
    solid = np.concatenate([np.full(len(s[0][0]), i == 1) for i, s in enumerate(sheets)])
    n = len(x)
    rng = np.random.default_rng(SEED + 9)
    e = rng.uniform(0, 1, (n, 5))

    # Breaks up from the line where paper meets envelope, spreading outward.
    away = np.abs(y - env_top) / (ENV_H + 20)
    begin = 0.45 * away + 0.25 * e[:, 0]
    p = np.clip((t - T_DISSOLVE - begin) / 2.3, 0, 1)
    ease = p * p * (3 - 2 * p)

    # Destinations: two thirds become the bud, the rest runs down the stem.
    bx, by = CENTER[0] * WIDTH, CENTER[1] * HEIGHT
    bud = e[:, 1] < 0.66
    line = stem_line(e[:, 2])
    end_r = np.where(bud, 66 * np.sqrt(np.sin(math.pi * (0.1 + 0.85 * e[:, 2]))), 17)
    end_y = np.where(bud, by + 75 - 185 * e[:, 2], by - line[:, 1] * UNIT * math.cos(CAM_TILT))
    end_x = np.where(bud, bx, bx + line[:, 0] * UNIT)

    # Turn around a vertical axis while the radius shrinks.
    puff = np.sin(math.pi * p) * (30 + 190 * e[:, 3] ** 3)
    start_z = (e[:, 4] - 0.5) * 60 * np.minimum(p * 6, 1)
    radius = np.hypot(x, start_z) * (1 - ease) + end_r * ease + puff
    angle = np.arctan2(start_z, x) + ease * (5.0 + 1.6 * e[:, 0])
    sx = bx + (end_x - bx) * ease + radius * np.cos(angle)
    sz = radius * np.sin(angle)
    sy = y * (1 - ease) + end_y * ease + np.sin(math.pi * p) * (e[:, 2] - 0.5) * 90 + 0.12 * sz * ease

    target = np.where(bud[:, None], np.array(ROSE_COLOR), np.array(LEAF_COLOR))
    flash = np.array([255, 205, 205.0])
    a = np.clip(p / 0.35, 0, 1)[:, None]
    b = np.clip((p - 0.35) / 0.4, 0, 1)[:, None]
    color = (rgb * (1 - a) + flash * a) * (1 - b) + target * b
    color = color * np.where(p > 0, 1.05 + 0.30 * sz / (np.abs(radius) + 40), 1.0)[:, None]
    fade = 1 - np.clip((p - 0.80) / 0.20, 0, 1)

    glyph = np.concatenate([letter_glyphs(len(s[0][0])) for s in sheets])
    still = p <= 0
    order = np.arange(n)
    for group, back in [(still & ~solid & (order < len(sheets[0][0][0])), 0.16), (still & solid, 0.90),
                        (still & ~solid & (order >= len(sheets[0][0][0])), 0.16)]:
        if group.any():
            stamp(canvas, sx[group] * scale, sy[group] * scale, order[group], color[group],
                  glyph[group], atlas, back)

    # Text goes with the paper.
    ink = float(1 - smooth(t, T_DISSOLVE, T_DISSOLVE + 0.35))
    size = min(27.0, (PAPER_W - 50) / max(max(map(len, LETTER)), 1) / 0.61)
    for i, text in enumerate(LETTER):
        draw_text(canvas, text, bx * scale, (paper_top + 72 + i * LINE_H) * scale, size * scale,
                  (165, 30, 40) if i == len(LETTER) - 1 else (62, 54, 48), ink)

    # Moving characters are added as light, so they never cut black holes.
    move = (p > 0) & (fade > 0)
    if move.any():
        layer = np.zeros_like(canvas)
        stamp(layer, sx[move] * scale, sy[move] * scale, sz[move], (color * fade[:, None])[move],
              glyph[move], atlas, 0.0)
        np.maximum(canvas, layer, out=canvas)


# -------------------------------------------------------------------- frames
STATE = {}


def init_worker(scale):
    STATE.update(scale=scale, atlas=glyph_atlas(max(int(9 * scale), 4), max(int(11 * scale), 5)))


def rose_parts(t):
    """The rose at t seconds after it starts growing."""
    k = min(t / ROSE_TIME, 1.0)                      # 0..1 through the rose part
    grow = float(smooth(k, 0.0, 0.34))
    appear = float(smooth(k, 0.12, 0.27))
    bloom = float(smooth(k, 0.20, 0.62))

    parts = stem_and_leaves(grow)
    if appear > 0.02:
        head = [rose_petal(i, bloom) for i in range(PETALS)] + sepals(bloom)
        neck = np.array([0, -0.36, 0])
        parts += [((p - neck) * appear + neck, n, c, s) for p, n, c, s in head]
    turn = rot_y(math.radians(SPIN * (t / ROSE_TIME - 1)) + 0.12)
    sway = rot_x(0.02 * math.sin(1.2 * t))
    return [moved(q, sway @ turn, 0) for q in parts]


def render_frame(t):
    scale = STATE["scale"]
    w, h = int(WIDTH * scale) // 2 * 2, int(HEIGHT * scale) // 2 * 2
    canvas = np.zeros((h, w, 3), np.float32)

    parts = rose_parts(t - T_ROSE) if t > T_ROSE else []
    parts += falling_petals(t, T_SPLIT)
    if parts:
        draw_points(canvas, parts, scale, STATE["atlas"])
    fireflies(canvas, t, scale)
    if t < T_DISSOLVE:
        draw_letter(canvas, t, scale, STATE["atlas"])
    elif t < T_DISSOLVE + 3.1:
        draw_swirl(canvas, t, scale, STATE["atlas"])

    # Soft glow: blur a small copy and add it back. The pale letter glows less.
    img = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8))
    small = img.resize((w // 4, h // 4), Image.BILINEAR).filter(ImageFilter.GaussianBlur(9 * scale))
    glow = 0.08 + 0.37 * float(smooth(t, T_DISSOLVE + 0.5, T_DISSOLVE + 1.3))
    canvas += glow * np.asarray(small.resize((w, h), Image.BILINEAR), np.float32)
    canvas *= min(1.0, 0.2 + 2 * t)
    return Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8))


def render_bytes(index):
    return render_frame(index / FPS).tobytes()


def find_ffmpeg():
    path = shutil.which("ffmpeg")
    if path:
        return path
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        raise SystemExit("ffmpeg not found. Install it, or run: pip install imageio-ffmpeg")


def music_options():
    """ffmpeg settings that add the song and fade it out at the end."""
    song = os.path.join(os.path.dirname(os.path.abspath(__file__)), MUSIC)
    if not MUSIC:
        return []
    if not os.path.exists(song):
        print(f"No {MUSIC} next to rose.py, so the video will be silent")
        return []
    fade = f"afade=t=in:d=0.3,volume=0.85,apad,afade=t=out:st={DURATION - 1.3:.2f}:d=1.3"
    return ["-ss", str(MUSIC_START), "-i", song, "-map", "0:v", "-map", "1:a", "-af", fade,
            "-c:a", "aac", "-b:a", "192k", "-t", f"{int(DURATION * FPS) / FPS:.3f}"]


def main():
    ap = argparse.ArgumentParser(description="Render a rose made of code characters.")
    ap.add_argument("-o", "--out", default="rose.mp4")
    ap.add_argument("--frame", type=float, metavar="SECOND", help="save one still image instead")
    ap.add_argument("--preview", action="store_true", help="half-size, faster")
    ap.add_argument("--workers", type=int, default=max(os.cpu_count() - 1, 1))
    args = ap.parse_args()
    scale = 0.5 if args.preview else 1.0

    if args.frame is not None:
        init_worker(scale)
        out = os.path.splitext(args.out)[0] + ".png"
        render_frame(args.frame).save(out)
        print("Saved", out)
        return

    w, h = int(WIDTH * scale) // 2 * 2, int(HEIGHT * scale) // 2 * 2
    total = int(DURATION * FPS)
    cmd = [find_ffmpeg(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-", *music_options(), "-c:v", "libx264", "-crf", "17",
           "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart", args.out]
    start = time.time()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        with mp.Pool(args.workers, init_worker, (scale,)) as pool:
            for i, frame in enumerate(pool.imap(render_bytes, range(total)), 1):
                proc.stdin.write(frame)
                if i % FPS == 0 or i == total:
                    print(f"  frame {i}/{total}  ({time.time() - start:.0f}s)", flush=True)
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError("ffmpeg failed, see the message above")
    except BaseException:
        proc.kill()
        raise
    print(f"Finished: {args.out} ({time.time() - start:.0f}s)")


if __name__ == "__main__":
    main()
