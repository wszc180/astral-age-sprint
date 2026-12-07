#!/usr/bin/env python3
"""Astral Age Sprint — generate video.mp4 (30s vertical 540x960, 24fps)
+ synth-pad audio, all original, all procedural (numpy + PIL only).

8 shots x 3.75s, 80s New Age space-magic fantasy:
  1 hooded traveller on a ridge under a nebula sky (opening grab)
  2 chrome portal rings + glowing sigil
  3 crystal field under twin moons
  4 traveller walking a star-road (comet drift)
  5 spell sigil circle, rune rings, light burst
  6 spiral galaxy vortex, chrome shards
  7 chrome monoliths under aurora bands
  8 traveller returns holding a glowing orb, nebula dawn (bookend)

Run: python3 gen_video.py  -> video.mp4 + audio.wav (+ frames via ffmpeg pipe)
"""
import math
import os
import random
import subprocess
import sys
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

W, H = 540, 960          # output size (vertical)
BW, BH = 648, 1152       # oversized base for slow zoom/pan
FPS = 24
DUR = 30.0
NFRAMES = int(FPS * DUR)
NSHOTS = 8
SHOT_LEN = DUR / NSHOTS  # 3.75 s

OUT = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------- palette
def lerp(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


PALETTES = [
    [(8, 6, 32), (46, 16, 90), (128, 40, 140), (232, 110, 160)],   # violet/magenta
    [(6, 10, 40), (16, 60, 110), (40, 140, 160), (150, 230, 220)],  # teal/blue
    [(10, 6, 36), (70, 20, 100), (170, 60, 120), (250, 180, 110)],  # dusk gold
    [(6, 8, 34), (30, 30, 110), (90, 60, 170), (200, 120, 220)],   # indigo
]


def nebula_base(seed, palette_idx=0):
    """Smooth multi-octave nebula gradient -> PIL Image (BW x BH)."""
    rng = np.random.default_rng(seed)
    pal = PALETTES[palette_idx % len(PALETTES)]
    # low-res value noise, several octaves
    field = np.zeros((BH // 8, BW // 8), dtype=np.float64)
    amp, total = 1.0, 0.0
    for octv in range(4):
        gh, gw = BH // 8 // (2 ** octv) + 2, BW // 8 // (2 ** octv) + 2
        g = rng.random((gh, gw))
        gi = np.array(Image.fromarray((g * 255).astype(np.uint8)).resize(
            (BW // 8, BH // 8), Image.BICUBIC), dtype=np.float64) / 255.0
        field += amp * gi
        total += amp
        amp *= 0.55
    field /= total
    # vertical gradient bias (darker top, glow band low)
    yy = np.linspace(0, 1, BH // 8)[:, None]
    field = field * 0.75 + 0.25 * (1 - np.abs(yy - 0.35))
    field = np.clip(field, 0, 1)
    # palette lookup
    stops = np.linspace(0, 1, len(pal))
    img = np.zeros((BH // 8, BW // 8, 3), dtype=np.uint8)
    for c in range(3):
        chan = np.interp(field, stops, [p[c] for p in pal])
        img[:, :, c] = chan.astype(np.uint8)
    im = Image.fromarray(img, "RGB").resize((BW, BH), Image.BICUBIC)
    return im


def add_stars(im, seed, n=260, bright=1.0):
    rng = random.Random(seed)
    d = ImageDraw.Draw(im, "RGBA")
    for _ in range(n):
        x = rng.uniform(0, BW)
        y = rng.uniform(0, BH * 0.92)
        r = rng.choice([0.6, 0.8, 1.0, 1.2, 1.6, 2.2])
        b = int(rng.uniform(90, 255) * bright)
        col = rng.choice([(255, 255, 255), (200, 220, 255), (255, 220, 240),
                          (180, 240, 255)])
        d.ellipse([x - r, y - r, x + r, y + r], fill=col + (b,))
        if r >= 1.6:  # cross sparkle
            d.line([x - r * 3, y, x + r * 3, y], fill=col + (b // 2,), width=1)
            d.line([x, y - r * 3, x, y + r * 3], fill=col + (b // 2,), width=1)
    return im


def vignette(im, strength=90):
    yy, xx = np.mgrid[0:BH, 0:BW]
    cx, cy = BW / 2, BH / 2
    dist = np.sqrt(((xx - cx) / (BW * 0.62)) ** 2 + ((yy - cy) / (BH * 0.62)) ** 2)
    mask = np.clip(1 - np.maximum(0, dist - 0.55) * 1.4, 0.35, 1.0)
    arr = np.asarray(im).astype(np.float64) * mask[:, :, None]
    return Image.fromarray(arr.astype(np.uint8), "RGB")


def glow_sprite(color, size=160):
    """Radial glow sprite (RGBA) for pasting with screen-ish alpha."""
    s = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(s)
    for i in range(size // 2, 0, -2):
        a = int(120 * (1 - i / (size / 2)) ** 2)
        d.ellipse([size // 2 - i, size // 2 - i, size // 2 + i, size // 2 + i],
                  fill=color + (a,))
    return s.filter(ImageFilter.GaussianBlur(6))


GLOW = glow_sprite((150, 200, 255))
GOLD = glow_sprite((255, 190, 90))
PINK = glow_sprite((255, 120, 200))


def paste_glow(im, sprite, cx, cy, scale=1.0, alpha=255):
    w, h = sprite.size
    s = sprite.resize((int(w * scale), int(h * scale)))
    if alpha < 255:
        a = s.split()[3].point(lambda v: v * alpha // 255)
        s.putalpha(a)
    im.paste(s, (int(cx - s.width / 2), int(cy - s.height / 2)), s)


# ---------------------------------------------------------------- figures
def draw_traveller(d, x, y, s, rim=(140, 220, 255)):
    """Hooded traveller silhouette, standing, staff with glowing orb.
    (x, y) = ground point, s = height in px."""
    # cloak: shoulders -> flared hem with wavy bottom
    w_top, w_bot = 0.16 * s, 0.30 * s
    hem_y = y
    pts = [(x - w_top, y - 0.92 * s), (x + w_top, y - 0.92 * s),
           (x + w_bot, hem_y - 0.02 * s), (x + w_bot * 0.6, hem_y),
           (x + w_bot * 0.2, hem_y - 0.03 * s), (x - w_bot * 0.2, hem_y - 0.01 * s),
           (x - w_bot * 0.6, hem_y), (x - w_bot, hem_y - 0.02 * s)]
    d.polygon(pts, fill=(10, 8, 26, 255))
    # hood
    r = 0.13 * s
    hx, hy = x, y - 0.98 * s
    d.ellipse([hx - r, hy - r, hx + r, hy + r], fill=(10, 8, 26, 255))
    d.polygon([(hx - r * 0.9, hy), (hx + r * 0.9, hy), (hx, hy + r * 1.15)],
              fill=(10, 8, 26, 255))
    # face shadow + two ember eyes
    d.ellipse([hx - r * 0.55, hy - r * 0.35, hx + r * 0.55, hy + r * 0.45],
              fill=(4, 3, 12, 255))
    d.ellipse([hx - r * 0.32, hy - r * 0.05, hx - r * 0.12, hy + r * 0.12],
              fill=(255, 190, 90, 255))
    d.ellipse([hx + r * 0.12, hy - r * 0.05, hx + r * 0.32, hy + r * 0.12],
              fill=(255, 190, 90, 255))
    # rim light on the cloak's lit side
    d.line([x + w_top, y - 0.92 * s, x + w_bot, hem_y - 0.02 * s],
           fill=rim + (200,), width=3)
    d.arc([hx - r, hy - r, hx + r, hy + r], -60, 80, fill=rim + (220,), width=3)
    # staff + orb
    sx = x + w_top + 0.10 * s
    d.line([sx, y - 1.02 * s, sx, y], fill=(40, 30, 60, 255), width=4)
    return (sx, y - 1.02 * s)  # orb position


def draw_sigil(d, cx, cy, r, color=(255, 200, 120), seed=7):
    rng = random.Random(seed)
    for rr, wdt in ((r, 3), (r * 0.78, 2), (r * 0.55, 2)):
        d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], outline=color + (230,), width=wdt)
    for k in range(24):
        a = k * math.pi / 12
        x1, y1 = cx + r * 0.88 * math.cos(a), cy + r * 0.88 * math.sin(a)
        x2, y2 = cx + r * 1.0 * math.cos(a), cy + r * 1.0 * math.sin(a)
        d.line([x1, y1, x2, y2], fill=color + (200,), width=2)
    # inner hexagram
    for k in range(6):
        a1, a2 = k * math.pi / 3, (k + 2) * math.pi / 3
        d.line([cx + r * 0.55 * math.cos(a1), cy + r * 0.55 * math.sin(a1),
                cx + r * 0.55 * math.cos(a2), cy + r * 0.55 * math.sin(a2)],
               fill=color + (200,), width=2)
    # rune ticks
    for k in range(12):
        a = k * math.pi / 6 + 0.13
        rr = r * 0.66
        x, y = cx + rr * math.cos(a), cy + rr * math.sin(a)
        ln = rng.uniform(6, 16)
        d.line([x, y, x + ln * math.cos(a + 1.2), y + ln * math.sin(a + 1.2)],
               fill=color + (180,), width=2)


def draw_crystal(d, x, y, w, h, c1, c2):
    pts = [(x, y - h), (x + w * 0.5, y - h * 0.25), (x + w * 0.32, y),
           (x - w * 0.32, y), (x - w * 0.5, y - h * 0.25)]
    d.polygon(pts, fill=c1)
    d.polygon([(x, y - h), (x + w * 0.5, y - h * 0.25), (x, y - h * 0.1)],
              fill=c2)
    d.line([x, y - h, x, y], fill=(255, 255, 255, 160), width=2)


def draw_moon(d, cx, cy, r, color=(235, 240, 255)):
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=color + (255,))
    d.ellipse([cx - r * 0.55, cy - r * 0.3, cx - r * 0.1, cy + r * 0.2],
              fill=(200, 205, 225, 255))
    d.ellipse([cx + r * 0.1, cy + r * 0.35, cx + r * 0.5, cy + r * 0.7],
              fill=(205, 210, 230, 255))


# ---------------------------------------------------------------- shots
class Shot:
    def __init__(self, idx):
        self.idx = idx
        self.rng = random.Random(1000 + idx)
        self.base = self.build()
        # twinkle stars for this shot
        self.tw = [(self.rng.uniform(0, BW), self.rng.uniform(0, BH),
                    self.rng.uniform(1.0, 2.6), self.rng.uniform(0, 6.28),
                    self.rng.uniform(0.6, 2.2)) for _ in range(70)]
        self.orbs = [(self.rng.uniform(60, BW - 60), self.rng.uniform(80, BH - 200),
                      self.rng.uniform(0.4, 1.1), self.rng.choice([GLOW, GOLD, PINK]),
                      self.rng.uniform(0, 6.28)) for _ in range(5)]

    def build(self):
        i = self.idx
        im = nebula_base(2000 + i, palette_idx=i % 4)
        im = add_stars(im, 3000 + i, n=240)
        d = ImageDraw.Draw(im, "RGBA")
        if i == 0:  # traveller on ridge, twin moons
            draw_moon(d, BW * 0.78, BH * 0.16, 52)
            draw_moon(d, BW * 0.20, BH * 0.10, 30, color=(255, 220, 180))
            # ridge
            ridge = [(0, BH), (0, BH * 0.86), (BW * 0.3, BH * 0.80),
                     (BW * 0.62, BH * 0.85), (BW, BH * 0.78), (BW, BH)]
            d.polygon(ridge, fill=(12, 8, 30, 255))
            orb = draw_traveller(d, BW * 0.5, BH * 0.83, 300)
            paste_glow(im, GOLD, orb[0], orb[1], scale=1.1)
            d.ellipse([orb[0] - 9, orb[1] - 9, orb[0] + 9, orb[1] + 9],
                      fill=(255, 220, 140, 255))
        elif i == 1:  # chrome portal rings + sigil
            cx, cy = BW * 0.5, BH * 0.44
            for rr, col in ((250, (200, 210, 230)), (210, (140, 160, 190)),
                            (170, (90, 110, 150))):
                d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr],
                          outline=col + (255,), width=10)
                d.arc([cx - rr, cy - rr, cx + rr, cy + rr], 200, 320,
                      fill=(255, 255, 255, 255), width=12)
            glow = im.filter(ImageFilter.GaussianBlur(2))
            im = Image.blend(im, glow, 0.25)
            d = ImageDraw.Draw(im, "RGBA")
            draw_sigil(d, cx, cy, 120, color=(255, 210, 130), seed=11)
            paste_glow(im, GOLD, cx, cy, scale=2.6, alpha=200)
        elif i == 2:  # crystal field, twin moons
            draw_moon(d, BW * 0.24, BH * 0.14, 44)
            draw_moon(d, BW * 0.80, BH * 0.20, 26, color=(255, 210, 170))
            ground = [(0, BH), (0, BH * 0.82), (BW, BH * 0.86), (BW, BH)]
            d.polygon(ground, fill=(10, 10, 34, 255))
            for (x, w, h, c1, c2) in [
                    (90, 70, 260, (90, 200, 230), (200, 250, 255)),
                    (210, 46, 170, (140, 120, 240), (220, 200, 255)),
                    (330, 84, 320, (80, 190, 220), (190, 245, 255)),
                    (470, 54, 200, (160, 110, 230), (230, 200, 255)),
                    (560, 40, 130, (90, 200, 230), (200, 250, 255))]:
                draw_crystal(d, x, BH * 0.88, w, h, c1 + (255,), c2 + (255,))
                paste_glow(im, GLOW, x, BH * 0.88 - h, scale=1.4, alpha=170)
        elif i == 3:  # star-road: traveller small, comet streaks
            for k in range(5):
                x0 = self.rng.uniform(40, BW - 40)
                y0 = self.rng.uniform(60, BH * 0.5)
                ln = self.rng.uniform(120, 260)
                d.line([x0, y0, x0 + ln * 0.7, y0 + ln * 0.35],
                       fill=(180, 230, 255, 220), width=3)
                d.ellipse([x0 - 4, y0 - 4, x0 + 4, y0 + 4], fill=(255, 255, 255, 255))
            # road of light
            d.polygon([(BW * 0.42, BH), (BW * 0.58, BH), (BW * 0.52, BH * 0.62),
                       (BW * 0.48, BH * 0.62)], fill=(120, 90, 200, 90))
            orb = draw_traveller(d, BW * 0.5, BH * 0.66, 190)
            paste_glow(im, GOLD, orb[0], orb[1], scale=0.9)
            d.ellipse([orb[0] - 7, orb[1] - 7, orb[0] + 7, orb[1] + 7],
                      fill=(255, 220, 140, 255))
        elif i == 4:  # spell sigil, big, low in frame
            cx, cy = BW * 0.5, BH * 0.52
            draw_sigil(d, cx, cy, 210, color=(150, 230, 255), seed=21)
            draw_sigil(d, cx, cy, 120, color=(255, 190, 120), seed=22)
            paste_glow(im, GLOW, cx, cy, scale=3.2, alpha=210)
            paste_glow(im, PINK, cx, cy - 60, scale=1.6, alpha=160)
            # hands of light: two glow orbs below
            paste_glow(im, GOLD, cx - 90, BH * 0.82, scale=1.0)
            paste_glow(im, GOLD, cx + 90, BH * 0.82, scale=1.0)
        elif i == 5:  # galaxy vortex (base only; arms drawn per-frame)
            paste_glow(im, PINK, BW * 0.5, BH * 0.45, scale=3.4, alpha=200)
            paste_glow(im, GLOW, BW * 0.5, BH * 0.45, scale=2.0, alpha=200)
        elif i == 6:  # chrome monoliths + aurora (bands drawn per-frame)
            for (x, w, h) in [(80, 60, 420), (200, 44, 300), (330, 70, 480),
                              (470, 50, 340), (570, 56, 400)]:
                d.polygon([(x, BH), (x, BH - h), (x + w, BH - h), (x + w, BH)],
                          fill=(16, 16, 40, 255))
                d.line([x + w, BH - h, x + w, BH], fill=(200, 220, 255, 220), width=3)
                d.line([x, BH - h, x + w, BH - h], fill=(150, 180, 230, 180), width=2)
                paste_glow(im, GLOW, x + w // 2, BH - h, scale=0.9, alpha=150)
            draw_moon(d, BW * 0.82, BH * 0.13, 36)
        elif i == 7:  # finale: traveller with orb, dawn horizon
            # dawn glow band
            for k in range(6):
                y = BH * (0.62 + k * 0.045)
                d.line([0, y, BW, y], fill=(255, 150 + k * 12, 120, 60), width=26)
            ridge = [(0, BH), (0, BH * 0.88), (BW * 0.35, BH * 0.82),
                     (BW * 0.7, BH * 0.87), (BW, BH * 0.80), (BW, BH)]
            d.polygon(ridge, fill=(14, 8, 32, 255))
            orb = draw_traveller(d, BW * 0.5, BH * 0.85, 310)
            paste_glow(im, GOLD, orb[0], orb[1], scale=1.6)
            d.ellipse([orb[0] - 13, orb[1] - 13, orb[0] + 13, orb[1] + 13],
                      fill=(255, 225, 150, 255))
            draw_moon(d, BW * 0.18, BH * 0.12, 34)
        return vignette(im)

    def frame(self, t):
        """t in [0,1] within the shot -> 540x960 frame."""
        # slow zoom 1.00 -> 1.09 + gentle pan
        z = 1.00 + 0.09 * t
        px = (math.sin(t * math.pi) * 14) if self.idx % 2 else (-math.sin(t * math.pi) * 10)
        py = -t * 18
        cw, ch = BW / z, BH / z
        x0 = (BW - cw) / 2 + px
        y0 = (BH - ch) / 2 + py
        x0 = max(0, min(BW - cw, x0))
        y0 = max(0, min(BH - ch, y0))
        fr = self.base.crop((x0, y0, x0 + cw, y0 + ch)).resize((W, H), Image.LANCZOS)
        fr = fr.convert("RGBA")
        d = ImageDraw.Draw(fr, "RGBA")
        # twinkling stars (in output coords, approx. same mapping)
        sx, sy = W / BW * z, H / BH * z
        for (tx, ty, r, ph, sp) in self.tw:
            a = 0.45 + 0.55 * (0.5 + 0.5 * math.sin(ph + t * sp * 6.28))
            x = (tx - x0) * sx
            y = (ty - y0) * sy
            if 0 <= x < W and 0 <= y < H:
                d.ellipse([x - r, y - r, x + r, y + r],
                          fill=(255, 255, 255, int(220 * a)))
        # drifting glow orbs
        for (ox, oy, sc, spr, ph) in self.orbs:
            x = (ox - x0 + math.sin(ph + t * 3.0) * 12) * sx
            y = (oy - y0 + math.cos(ph + t * 2.0) * 8) * sy
            if -40 < x < W + 40 and -40 < y < H + 40:
                paste_glow(fr, spr, x, y, scale=sc * 0.55, alpha=120)
        if self.idx == 5:  # rotating galaxy arms
            cx, cy = (BW * 0.5 - x0) * sx, (BH * 0.45 - y0) * sy
            ang0 = t * 0.9
            rng = random.Random(99)
            for k in range(650):
                a = rng.uniform(0, math.pi * 4)
                rr = 20 + (a / (math.pi * 4)) * 300
                aa = a + ang0
                x = cx + rr * math.cos(aa) * 0.62
                y = cy + rr * math.sin(aa) * 0.62
                if 0 <= x < W and 0 <= y < H:
                    b = int(230 * (1 - rr / 340) + 60)
                    col = rng.choice([(255, 255, 255), (255, 180, 220), (170, 220, 255)])
                    d.ellipse([x - 2.4, y - 2.4, x + 2.4, y + 2.4], fill=col + (b,))
        if self.idx == 6:  # aurora bands
            for band, col, amp, ph in [
                    (0.16, (90, 255, 190), 26, 0.0),
                    (0.24, (120, 140, 255), 34, 1.4),
                    (0.32, (255, 120, 220), 22, 2.6)]:
                pts = []
                for xx in range(0, W + 20, 20):
                    yy = H * band + amp * math.sin(xx / 90.0 + ph + t * 1.6)
                    pts.append((xx, yy))
                d.line(pts, fill=col + (70,), width=26, joint="curve")
        return fr.convert("RGB")


# ---------------------------------------------------------------- audio
def make_audio(path):
    sr = 44100
    n = int(sr * DUR)
    t = np.arange(n) / sr
    # chord progression: Am9 - Fmaj7 - Cmaj7 - G6 (each 7.5 s)
    chords = [
        [110.00, 164.81, 196.00, 246.94, 261.63],   # A2 E3 G3 B3 C4
        [87.31, 130.81, 174.61, 220.00, 261.63],    # F2 A2 F3 A3 C4
        [130.81, 164.81, 196.00, 246.94, 329.63],   # C3 E3 G3 B3 E4
        [98.00, 146.83, 196.00, 246.94, 293.66],    # G2 D3 G3 B3 D4
    ]
    y = np.zeros(n)
    for ci, ch in enumerate(chords):
        s0, s1 = int(ci * DUR / 4 * sr), int((ci + 1) * DUR / 4 * sr)
        tt = t[s0:s1]
        env = np.minimum(1, (tt - tt[0]) / 1.8) * np.minimum(
            1, (tt[-1] - tt) / 2.0 + 0.15)
        env = np.clip(env, 0, 1) ** 1.5
        for f in ch:
            y[s0:s1] += 0.11 * np.sin(2 * np.pi * f * tt)
            y[s0:s1] += 0.05 * np.sin(2 * np.pi * f * 1.003 * tt)  # detune shimmer
            y[s0:s1] += 0.03 * np.sin(2 * np.pi * f * 2.0 * tt)
    # sparkle plucks: A minor pentatonic, seeded
    rng = np.random.default_rng(42)
    penta = [440.0, 523.25, 587.33, 659.25, 783.99, 880.0, 1046.5]
    for _ in range(46):
        st = rng.uniform(0.5, DUR - 1.5)
        f = float(rng.choice(penta))
        i0 = int(st * sr)
        L = int(1.6 * sr)
        seg = np.exp(-np.arange(L) / (sr * 0.35)) * np.sin(
            2 * np.pi * f * np.arange(L) / sr)
        y[i0:i0 + L] += 0.10 * seg[:max(0, min(L, n - i0))]
    # soft wind: lowpassed noise, slow swell
    noise = rng.standard_normal(n)
    k = np.ones(400) / 400
    wind = np.convolve(noise, k, mode="same")
    wind *= (0.5 + 0.5 * np.sin(2 * np.pi * t / 15.0))
    y += 0.05 * wind
    y = np.tanh(y * 1.4)
    y = 0.9 * y / np.max(np.abs(y))
    stereo = np.stack([y, y * 0.96], axis=1)
    pcm = (stereo * 32767).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    print("audio:", path, "dur", DUR)


# ---------------------------------------------------------------- main
def main():
    shots = [Shot(i) for i in range(NSHOTS)]
    print("shots built")
    audio_path = os.path.join(OUT, "audio.wav")
    make_audio(audio_path)
    cmd = ["ffmpeg", "-v", "error", "-y",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
           "-i", "-",
           "-i", audio_path,
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "medium",
           "-c:a", "aac", "-b:a", "128k", "-shortest",
           os.path.join(OUT, "video.mp4")]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for fi in range(NFRAMES):
        shot = shots[int(fi / FPS // SHOT_LEN) % NSHOTS]
        lt = (fi / FPS % SHOT_LEN) / SHOT_LEN
        fr = shot.frame(lt)
        proc.stdin.write(fr.tobytes())
        if fi % 120 == 0:
            print(f"frame {fi}/{NFRAMES}", flush=True)
    proc.stdin.close()
    proc.wait()
    if proc.returncode != 0:
        sys.exit(f"ffmpeg failed rc={proc.returncode}")
    print("video.mp4 done")


if __name__ == "__main__":
    main()
