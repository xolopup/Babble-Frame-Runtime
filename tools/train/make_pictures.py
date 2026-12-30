#!/usr/bin/env python3
"""Draws the reference picture of every training step: runtime/resources/train_pictures/<step_id>.png, 320x320 RGBA
with a transparent background, meant for a dark card. A line-art lower face is built from a few parameters per step.

    python make_pictures.py [--out <dir>] [--only id,id] [--sheet <dir>]

The pictures are a mirror view: the user's left is on the left. --sheet also writes contact sheets for checking.
Needs Pillow. The output is the same on every run.
"""

import argparse
import math
import os

from PIL import Image, ImageChops, ImageDraw, ImageFont

SIZE = 320      # output size; all coordinates below are in these units
SS = 4          # drawn this much larger, then downsampled
CX, CY = 160.0, 168.0   # the middle of the mouth
ZOOM, ZOOM_Y = 1.2, 160.0

LINE = (232, 234, 240)
SOFT = (150, 158, 176)
FAINT = (104, 113, 133)
SKIN = (60, 68, 86)
LIP = (201, 112, 130)
LIP_DARK = (150, 78, 96)
TONGUE = (240, 138, 156)
TONGUE_DARK = (190, 92, 114)
TEETH = (246, 246, 242)
GAP = (178, 184, 196)
MOUTH = (24, 16, 24)
BLUE = (76, 155, 255)
CARD = (31, 36, 48)


# ---------------------------------------------------------------------------------------------- drawing helpers

def spline(pts, closed=False, n=14):
    """Catmull-Rom curve through the points."""
    if len(pts) < 3 and not closed:
        return list(pts)
    p = [pts[-1]] + list(pts) + [pts[0], pts[1]] if closed else [pts[0]] + list(pts) + [pts[-1]]
    out = []
    for i in range(1, len(p) - 2):
        a, b, c, d = p[i - 1], p[i], p[i + 1], p[i + 2]
        for k in range(n):
            t = k / float(n)
            out.append(tuple(0.5 * (2 * b[j] + (c[j] - a[j]) * t + (2 * a[j] - 5 * b[j] + 4 * c[j] - d[j]) * t * t
                                    + (3 * b[j] - a[j] - 3 * c[j] + d[j]) * t ** 3) for j in (0, 1)))
    out.append(p[-2])
    return out


def mix(a, b, t):
    return a + (b - a) * t


class Canvas:
    zoom = 1.0      # enlarges what is drawn after the face outline, about the middle of the mouth

    def __init__(self):
        self.im = Image.new("RGBA", (SIZE * SS, SIZE * SS), (0, 0, 0, 0))
        self.d = ImageDraw.Draw(self.im)

    def px(self, x, y):
        return ((x - CX) * self.zoom + CX) * SS, ((y - ZOOM_Y) * self.zoom + ZOOM_Y) * SS

    def fill(self, pts, color):
        self.d.polygon([self.px(x, y) for x, y in pts], fill=color + (255,))

    def oval(self, x, y, rx, ry, color):
        (x, y), kx, ky = self.px(x, y), rx * self.zoom * SS, ry * self.zoom * SS
        self.d.ellipse([x - kx, y - ky, x + kx, y + ky], fill=color + (255,))

    def line(self, pts, color=LINE, w=3.0, closed=False):
        """A stroke with round joints and ends."""
        if closed:
            pts = list(pts) + [pts[0]]
        h = w * SS / 2.0
        pts = [self.px(x, y) for x, y in pts]
        for a, b in zip(pts, pts[1:]):
            n = math.hypot(b[0] - a[0], b[1] - a[1])
            if n:
                nx, ny = (a[1] - b[1]) / n * h, (b[0] - a[0]) / n * h
                self.d.polygon([(a[0] + nx, a[1] + ny), (b[0] + nx, b[1] + ny), (b[0] - nx, b[1] - ny),
                                (a[0] - nx, a[1] - ny)], fill=color + (255,))
        for x, y in pts:
            self.d.ellipse([x - h, y - h, x + h, y + h], fill=color + (255,))

    def curve(self, pts, color=LINE, w=3.0):
        self.line(spline(pts), color, w)

    def dashes(self, pts, color=FAINT, w=2.5, on=7, off=7):
        run, seg, pen = 0.0, [pts[0]], True
        for a, b in zip(pts, pts[1:]):
            n = max(1, int(math.hypot(b[0] - a[0], b[1] - a[1])))
            for k in range(1, n + 1):
                q = (mix(a[0], b[0], k / float(n)), mix(a[1], b[1], k / float(n)))
                run += math.hypot(b[0] - a[0], b[1] - a[1]) / n
                if pen:
                    seg.append(q)
                if run >= (on if pen else off):
                    if pen:
                        self.line(seg, color, w)
                    pen, run, seg = not pen, 0.0, [q]
        if pen and len(seg) > 1:
            self.line(seg, color, w)

    def arrow(self, *pts, **kw):
        """A blue arrow along a curve through the points, with a dark rim so it stands out on lips and lines."""
        keep = self.zoom
        if kw.get("fixed"):     # placed on the picture, not on the enlarged mouth
            self.zoom = 1.0
        w = kw.get("w", 7.5)
        head = kw.get("head", 11.0)
        path = spline(pts, n=20)
        tip = path[-1]
        # the head points along the last stretch of the curve
        k = len(path) - 1
        while k > 0 and math.hypot(path[k][0] - tip[0], path[k][1] - tip[1]) < head * 1.3:
            k -= 1
        b = path[k]
        length = math.hypot(tip[0] - b[0], tip[1] - b[1])
        ux, uy = (tip[0] - b[0]) / length, (tip[1] - b[1]) / length
        base = (tip[0] - ux * head * 1.35, tip[1] - uy * head * 1.35)
        body = path[:k + 1] + [base]
        tri = [tip, (base[0] - uy * head, base[1] + ux * head), (base[0] + uy * head, base[1] - ux * head)]
        self.line(body, CARD, w + 5)
        self.line(tri, CARD, 6.5, closed=True)
        self.line(body, BLUE, w)
        self.fill(tri, BLUE)
        self.line(tri, BLUE, 1.5, closed=True)
        self.zoom = keep

    def masked(self, pts, draw):
        """Runs draw(canvas) and keeps only what falls inside the polygon."""
        layer = Canvas()
        layer.zoom = self.zoom
        layer.im.paste(self.im)
        draw(layer)
        mask = Image.new("L", self.im.size, 0)
        ImageDraw.Draw(mask).polygon([self.px(x, y) for x, y in pts], fill=255)
        self.im.paste(layer.im, (0, 0), mask)

    def done(self):
        # fewer colour levels on the soft edges, for smaller files
        im = self.im.resize((SIZE, SIZE), Image.BOX)
        return im.point([min(255, (v + 4) // 8 * 8) for v in range(256)] * 4)


# ---------------------------------------------------------------------------------------------- the front view

def outline(jaw_dx=0.0, jaw_dy=0.0, puff=0.0):
    """The face outline, open at the top. puff > 0 blows the cheeks out, < 0 sucks them in."""
    rows = [(118, -12, 0, 0), (117, 45, 0, 0), (113, 100, .05, .6), (102, 150, .3, 1), (83, 196, .75, .85),
            (48, 236, 1, .1), (17, 250, 1, 0)]

    def side(s):
        out = []
        for hw, y, j, p in rows:
            out.append((CX + s * (hw + puff * p) + jaw_dx * j, y + jaw_dy * j))
        return out
    return spline(side(-1) + side(1)[::-1])


def nose(c, lift=0.0, flare=0.0):
    """Nose tip, wings and nostrils; lift raises the wings and wrinkles the bridge, flare widens the nostrils."""
    for s in (-1, 1):
        def P(x, y):
            return (CX + s * x, y)
        c.curve([P(19, 4), P(17, 32 - lift * .3), P(20 + lift * .1, 58 - lift * .6)], FAINT, 2.5)
        c.curve([P(20 + flare * .3, 66 - lift), P(31 + lift * .2 + flare, 74 - lift - flare * .2),
                 P(32 + lift * .25 + flare * 1.2, 90 - lift), P(22 + flare * .9, 97 - lift + flare * .1)],
                LINE, 3)
        c.oval(CX + s * (13 + flare * .55), 95 - lift * .5 - flare * .25, 6 + flare * .5,
               3.6 + lift * .08 + flare * .3, MOUTH)
    c.curve([(CX - 9, 100), (CX, 104 - lift * .2), (CX + 9, 100)], LINE, 3)


def face(c, jaw_dx=0.0, jaw_dy=0.0, puff=0.0, lift=0.0, ghost=False, chin=True, flare=0.0):
    pts = outline(jaw_dx, jaw_dy, puff)
    c.fill(pts, SKIN)
    if ghost:
        c.dashes(outline(), SOFT)
    c.line(pts, LINE, 4)
    nose(c, lift, flare)
    if chin:
        x, y = CX + jaw_dx, 228 + jaw_dy
        c.curve([(x - 15, y + 2), (x, y - 2), (x + 15, y + 2)], FAINT, 3)
    c.zoom = ZOOM


def mouth(c, w=46.0, cx=CX, cy=CY, left=(0, 0), right=(0, 0), up=0.0, dn=0.0, tu=11.0, tl=14.0, power=2.0, bend=1.8,
          low_dx=0.0, teeth_u=0.0, teeth_l=0.0, bow=3.0, arch=0.0, square=.7, clench=False, lip_u=True,
          lip_l=True, seam=LINE, tongue_floor=False):
    """Lips, mouth interior and teeth. left / right move a corner (x outward, y down), up / dn open the lips from the
    corner line, tu / tl are the lip thicknesses (a smaller square = fuller
    toward the corners), arch lifts the middle of the closed line, a larger
    bend keeps a moved corner's rise or drop close to the corner."""
    N = 48
    iu, il, ou, ol = [], [], [], []
    for i in range(N + 1):
        t = -1 + 2.0 * i / N
        a = abs(t)
        dx, dy = left if t < 0 else right
        x = cx + t * w + (-dx if t < 0 else dx) * a ** 1.5
        base = cy + dy * a ** bend - arch * (1 - a ** 2)
        gape = max(0.0, 1 - a ** power) ** 0.5
        lip = max(0.0, 1 - a ** 2.4) ** square
        cupid = bow * (math.exp(-((a - .22) / .16) ** 2) - math.exp(-(a / .12) ** 2))
        lx = low_dx * (1 - a ** 3)
        yu, yl = base - up * gape, base + dn * gape
        iu.append((x, yu))
        il.append((x + lx, yl))
        ou.append((x, yu - tu * lip - cupid * lip))
        ol.append((x + lx, yl + tl * lip))
    hole = iu + il[::-1]
    if up + dn > 0:
        c.fill(hole, MOUTH)

        def inside(k):
            if tongue_floor:
                k.oval(cx + low_dx, cy + dn + 4, w * .74, dn * .62, TONGUE_DARK)
            for edge, h, s in ((iu, teeth_u, 1), (il, teeth_l, -1)):
                if not h:
                    continue
                shift = low_dx if s < 0 else 0
                mid = edge[N // 2][1]
                # a row of teeth that follows the lip loosely
                bot = [(x, mix(y, mid, .55) + s * h) for x, y in edge]
                k.fill(edge + bot[::-1], TEETH)
                k.line(bot, GAP, 2)
                for j in (-3, -2, -1, 0, 1, 2, 3):
                    x = cx + shift + j * 14.5
                    k.line([(x, mid - s * 30), (x, mid + s * (h - 1))], GAP, 1.6)
            if clench:
                k.line([((a[0] + b[0]) / 2, (a[1] + b[1]) / 2) for a, b in zip(iu, il)], SOFT, 2.6)
        c.masked(hole, inside)
    if lip_u:
        c.fill(ou + iu[::-1], LIP)
        c.line(ou, LINE, 2.6)
    if lip_l:
        c.fill(il + ol[::-1], LIP)
        c.line(ol, LINE, 2.6)
    if up + dn > 0:
        c.line(iu, LINE if not lip_u else LIP_DARK, 3.4 if not lip_u else 2.2)
        c.line(il, LINE if not lip_l else LIP_DARK, 3.4 if not lip_l else 2.2)
    else:
        c.line(iu, seam, 3.4)
    return iu, il


def both(f, sides=(-1, 1)):
    """Calls f(P) per side, where P(x, y) takes x as the distance outward from the middle of the face."""
    for s in sides:
        f(lambda x, y, s=s: (CX + s * x, y))


def crease(c, sides=(-1, 1), out=0.0, drop=0.0, color=SOFT):
    """The fold from the nose wing around the mouth corner."""
    both(lambda P: c.curve([P(42, 98), P(62 + out, 122 + drop * .4), P(72 + out, 152 + drop)], color, 3), sides)


# ---------------------------------------------------------------------------------------------- the tongue

def tongue(c, path, widths, groove=True, tip=TONGUE, root=TONGUE_DARK):
    """A tongue along a centre line; widths are half widths at evenly spaced places, the end is round."""
    p = spline(path, n=16)
    n = len(p) - 1
    a, b = [], []
    for i, (x, y) in enumerate(p):
        q0, q1 = p[max(0, i - 1)], p[min(n, i + 1)]
        L = math.hypot(q1[0] - q0[0], q1[1] - q0[1]) or 1.0
        nx, ny = -(q1[1] - q0[1]) / L, (q1[0] - q0[0]) / L
        f = i / float(n) * (len(widths) - 1)
        k = min(int(f), len(widths) - 2)
        g = f - k
        h = mix(widths[k], widths[k + 1], g * g * (3 - 2 * g))
        a.append((x + nx * h, y + ny * h))
        b.append((x - nx * h, y - ny * h))
    # the round end
    q0, q1 = p[n - 1], p[n]
    ang = math.atan2(q1[1] - q0[1], q1[0] - q0[0])
    r = widths[-1]
    cap = [(q1[0] + r * math.cos(ang + math.pi / 2 - math.pi * k / 16.0),
            q1[1] + r * math.sin(ang + math.pi / 2 - math.pi * k / 16.0)) for k in range(1, 16)]
    shape = a + cap + b[::-1]
    c.fill(shape, tip)
    # darker toward the throat
    m = max(2, int(n * .4))
    for i in range(m):
        col = tuple(int(mix(u, v, i / float(m))) for u, v in zip(root, tip))
        c.fill([a[i], b[i], b[i + 1], a[i + 1]], col)
    c.line(shape, LINE, 2.8)
    if groove:
        c.line(p[int(n * .2):int(n * .85)], TONGUE_DARK, 3)


def open_for_tongue(c, **kw):
    """The slightly open mouth every tongue-out picture shares."""
    k = dict(w=48, cy=150, up=13, dn=22, teeth_u=9, tu=10, tl=13)
    k.update(kw)
    face(c, jaw_dy=16, chin=False)
    return mouth(c, **k)


# ---------------------------------------------------------------------------------------------- the steps

def neutral(c):
    face(c)
    mouth(c)


def jaw_open(c):
    face(c, jaw_dy=58, chin=False)
    crease(c, out=-2, drop=20)
    mouth(c, w=45, cy=192, up=52, dn=60, tu=10, tl=13, teeth_u=13, teeth_l=11, tongue_floor=True)
    both(lambda P: c.arrow(P(138, 176), P(138, 262), fixed=True))


def jaw_wave(c):
    """The wide open jaw, with the closed one as a dashed line."""
    face(c, jaw_dy=58, chin=False, ghost=True)
    crease(c, out=-2, drop=20)
    mouth(c, w=45, cy=192, up=52, dn=60, tu=10, tl=13, teeth_u=13, teeth_l=11, tongue_floor=True)
    both(lambda P: (c.arrow(P(138, 200), P(138, 262), fixed=True), c.arrow(P(138, 200), P(138, 138), fixed=True)))


def talk(c):
    """A half open mouth and a speech bubble."""
    face(c, jaw_dy=18, chin=False)
    mouth(c, w=44, cy=152, up=14, dn=18, teeth_u=9, tu=10, tl=13)
    c.curve([(190, 80), (190, 50), (234, 46), (278, 50), (278, 80), (278, 110), (234, 114), (216, 112)], SOFT, 4)
    c.line([(216, 112), (194, 130), (200, 106)], SOFT, 4)
    c.curve([(200, 106), (190, 98), (190, 80)], SOFT, 4)
    for x in (214, 234, 254):
        c.line([(x, 80), (x + 1, 80)], SOFT, 9)


def jaw_left(c):
    face(c, jaw_dx=-42, jaw_dy=6, ghost=True)
    mouth(c, w=44, cx=CX - 9, up=3, dn=9, low_dx=-24, left=(8, 4), teeth_l=6, teeth_u=4)
    c.arrow((176, 290), (138, 297), (76, 286), w=9, head=13, fixed=True)


def jaw_forward(c):
    profile(c, jaw=30)
    c.arrow((150, 282), (62, 282), w=10, head=15)


def mouth_close(c):
    face(c, jaw_dy=52, ghost=True)
    both(lambda P: c.curve([P(66, 128), P(70, 165), P(62, 202)], FAINT, 3))
    mouth(c, cy=184, w=38, tu=14, tl=16)
    c.arrow((CX, 126), (CX, 156))
    c.arrow((CX, 246), (CX, 214))
    both(lambda P: c.arrow(P(138, 186), P(138, 262), fixed=True))


def smile(c, sides=(-1, 1)):
    face(c)
    up = (20, -30)
    crease(c, sides, out=6, drop=-16)
    mouth(c, w=48, cy=176, left=up if -1 in sides else (-2, 0), right=up if 1 in sides else (-2, 0), tu=10, tl=13)
    both(lambda P: c.arrow(P(106, 178), P(124, 156), P(130, 112), fixed=True), sides)


def smile_open(c):
    face(c, jaw_dy=26, chin=False)
    crease(c, (-1, 1), out=6, drop=-16)
    mouth(c, w=50, cy=180, left=(20, -30), right=(20, -30), up=6, dn=40, tu=10, tl=13, teeth_u=13, tongue_floor=True)
    both(lambda P: c.arrow(P(106, 178), P(124, 156), P(130, 112), fixed=True), (-1, 1))


def smile_left(c):
    smile(c, (-1,))


def frown(c, sides=(-1, 1)):
    face(c)
    down = (4, 30)
    mouth(c, w=46, cy=158, left=down if -1 in sides else (0, 4), right=down if 1 in sides else (0, 4), arch=2, tl=13)
    both(lambda P: c.curve([P(55, 180), P(60, 191), P(56, 203)], SOFT, 3), sides)
    both(lambda P: c.arrow(P(82, 142), P(84, 192)), sides)


def frown_left(c):
    frown(c, (-1,))


def dimple(c):
    face(c)
    mouth(c, w=50, tu=8, tl=10, left=(4, -4), right=(4, -4))
    both(lambda P: c.curve([P(59, 144), P(66, 161), P(59, 178)], LINE, 4))
    both(lambda P: c.curve([P(70, 149), P(75, 161), P(70, 173)], SOFT, 3))
    both(lambda P: c.arrow(P(100, 161), P(148, 161), fixed=True))


def stretch(c):
    face(c, jaw_dy=6)
    mouth(c, w=55, cy=160, left=(9, 22), right=(9, 22), up=14, dn=20, power=5, teeth_u=17, teeth_l=17, clench=True,
          tu=7, tl=8, bow=1)
    crease(c, out=6, drop=-2)
    both(lambda P: c.arrow(P(96, 206), P(140, 236), fixed=True))


def mouth_left(c):
    face(c)
    mouth(c, w=36, cx=CX - 32, left=(2, -5), right=(6, 4), tu=12, tl=14)
    both(lambda P: c.curve([P(71, 150), P(76, 161), P(72, 173)], SOFT, 3), (-1,))
    c.arrow((236, 168), (190, 168))
    c.dashes([(CX, 112), (CX, 214)], FAINT)


def pucker(c):
    face(c, puff=-5)
    x, y = CX, 168
    shape = [(x - 25, y), (x - 19, y - 16), (x - 8, y - 23), (x, y - 18), (x + 8, y - 23), (x + 19, y - 16),
             (x + 25, y), (x + 18, y + 18), (x, y + 25), (x - 18, y + 18)]
    pts = spline(shape, closed=True)
    c.fill(pts, LIP)
    c.line(pts, LINE, 3)
    # the lips meet in a small wrinkled point
    for k in range(10):
        a = math.pi * 2 * (k + .5) / 10
        u, v = math.cos(a), math.sin(a)
        c.line([(x + 8 * u, y + 6 * v), (x + 16 * u, y + 14 * v)], LIP_DARK, 2.6)
    c.oval(x, y, 5.5, 3, MOUTH)
    both(lambda P: c.arrow(P(86, 168), P(42, 168)))


def funnel(c):
    face(c, jaw_dy=14)
    x, y = CX, 172
    c.oval(x, y, 39, 45, LINE)
    c.oval(x, y, 36, 42, LIP)
    c.oval(x, y, 24, 29, LIP_DARK)
    c.oval(x, y, 21.5, 26.5, MOUTH)
    for k in range(4):
        a = math.pi / 4 + k * math.pi / 2
        u, v = math.cos(a), math.sin(a)
        c.arrow((x + 42 * u, y + 47 * v), (x + 72 * u, y + 77 * v), w=6, head=10)


def press(c):
    face(c)
    mouth(c, w=52, tu=3.5, tl=4, bow=0, seam=LIP_DARK)
    both(lambda P: c.curve([P(60, 158), P(65, 168), P(60, 178)], SOFT, 3))
    for x in (-26, 26):
        c.arrow((CX + x, 118), (CX + x, 154))
        c.arrow((CX + x, 220), (CX + x, 184))


def roll_upper(c):
    face(c)
    mouth(c, w=48, cy=164, up=3, dn=8, lip_u=False, tl=20)
    both(lambda P: c.curve([P(10, 147), P(26, 149), P(40, 156)], SOFT, 2.5))
    both(lambda P: c.arrow(P(58, 122), P(32, 122), P(20, 134), P(20, 168), w=6, head=10))


def roll_lower(c):
    face(c)
    mouth(c, w=48, cy=164, up=8, dn=3, lip_l=False, tu=17)
    both(lambda P: c.curve([P(8, 183), P(26, 181), P(40, 174)], SOFT, 2.5))
    both(lambda P: c.arrow(P(58, 212), P(32, 212), P(20, 200), P(20, 164), w=6, head=10))


def shrug_upper(c):
    face(c)
    mouth(c, w=42, cy=160, tu=27, tl=8, arch=5, left=(0, 4), right=(0, 4), bow=2, square=.4)
    crease(c, out=-4, drop=-8)
    both(lambda P: c.arrow(P(70, 172), P(70, 120)))


def shrug_lower(c):
    face(c, jaw_dy=-6, chin=False)
    mouth(c, w=44, cy=164, tu=6, tl=31, arch=13, left=(0, 8), right=(0, 8), bow=1, square=.42)
    for x, y in ((-14, 212), (0, 208), (14, 212), (-7, 220), (7, 220)):
        c.line([(CX + x - 2, y), (CX + x + 2, y + 1)], SOFT, 3)
    both(lambda P: c.arrow(P(68, 214), P(68, 164)))


def upper_up(c):
    face(c, lift=5)
    crease(c, out=2, drop=-14)
    mouth(c, w=50, cy=172, up=32, dn=3, power=3.2, teeth_u=26, tu=9, tl=13, bow=2)
    both(lambda P: c.arrow(P(82, 164), P(82, 108)))


def lower_down(c):
    face(c, jaw_dy=4, chin=False)
    mouth(c, w=50, cy=158, up=3, dn=34, power=3.2, teeth_l=27, tu=11, tl=10)
    both(lambda P: c.arrow(P(78, 164), P(78, 218)))


def cheek_puff(c):
    face(c, puff=30)
    mouth(c, w=30, tu=11, tl=12)
    both(lambda P: c.curve([P(56, 122), P(46, 156), P(58, 190)], SOFT, 3))
    both(lambda P: c.arrow(P(82, 150), P(128, 150), w=9, head=13, fixed=True))


def cheek_suck(c):
    face(c, puff=-32)

    def hollow(P):
        c.curve([P(66, 100), P(46, 136), P(43, 180)], SOFT, 3)
        c.curve([P(60, 128), P(51, 146), P(48, 168)], FAINT, 3)
    both(hollow)
    mouth(c, w=26, tu=13, tl=15)
    both(lambda P: c.arrow(P(146, 150), P(82, 150), w=9, head=13, fixed=True))


def sneer(c):
    face(c, lift=17)
    # wrinkles across the bridge and beside the wings
    c.zoom = 1.0
    for y, w in ((16, 11), (28, 13), (40, 12)):
        c.curve([(CX - w, y + 4), (CX, y - 2), (CX + w, y + 4)], LINE, 3)
    both(lambda P: c.curve([P(28, 18), P(38, 30), P(52, 36)], LINE, 3))
    both(lambda P: c.curve([P(30, 34), P(40, 44), P(54, 50)], LINE, 3))
    c.zoom = ZOOM
    crease(c, out=4, drop=-14, color=LINE)
    mouth(c, w=46, cy=164, up=12, dn=0, tu=10, tl=13, power=3, teeth_u=20, left=(2, 2), right=(2, 2))
    both(lambda P: c.arrow(P(98, 134), P(90, 62), fixed=True))


def tongue_out(c):
    open_for_tongue(c)
    tongue(c, [(CX, 160), (CX, 176), (CX, 190)], [27, 31, 27])
    # a front view cannot show "straight out", so a small side view goes next to it
    k = Canvas()
    profile(k, open_=24, inner=lambda: tongue(k, [(160, 160), (110, 162), (48, 163)], [10, 13, 10], groove=False))
    k.arrow((106, 198), (48, 198), w=11, head=16)
    inset(c, k)


def tongue_up(c):
    open_for_tongue(c, cy=168, teeth_u=0, teeth_l=8, up=14, dn=18)
    tongue(c, [(CX, 180), (CX, 146), (CX, 116)], [26, 24, 13])
    both(lambda P: c.arrow(P(58, 146), P(58, 92)))


def tongue_down(c):
    open_for_tongue(c, cy=142)
    tongue(c, [(CX, 150), (CX, 190), (CX, 226), (CX, 250)], [25, 26, 22, 15])
    both(lambda P: c.arrow(P(50, 206), P(50, 272)))


def tongue_left(c):
    open_for_tongue(c, teeth_u=8)
    tongue(c, [(CX + 22, 166), (CX - 14, 165), (CX - 50, 168), (CX - 80, 174)], [5, 17, 19, 13])
    c.arrow((CX - 24, 212), (CX - 100, 212))


def tongue_roll(c):
    open_for_tongue(c, up=20, dn=30, cy=152, teeth_u=0, w=50)
    x, y = CX, 176
    outer = spline([(x - 17, y - 32), (x - 33, y - 27), (x - 37, y - 2), (x - 26, y + 27), (x, y + 38),
                    (x + 26, y + 27), (x + 37, y - 2), (x + 33, y - 27), (x + 17, y - 32),
                    (x + 15, y - 20), (x + 20, y - 4), (x + 14, y + 12), (x, y + 18),
                    (x - 14, y + 12), (x - 20, y - 4), (x - 15, y - 20)], closed=True)
    inner = spline([(x - 16, y - 24), (x - 20, y - 4), (x - 14, y + 12), (x, y + 18), (x + 14, y + 12),
                    (x + 20, y - 4), (x + 16, y - 24)])
    c.fill(inner, TONGUE_DARK)
    c.fill(spline([(x - 9, y - 26), (x - 12, y - 6), (x, y + 6), (x + 12, y - 6), (x + 9, y - 26)]), MOUTH)
    c.fill(outer, TONGUE)
    c.line(outer, LINE, 2.8)
    both(lambda P: c.arrow(P(24, 238), P(62, 220), P(72, 176), P(50, 134)))


def tongue_flat(c):
    open_for_tongue(c, w=60, dn=20, power=3)
    e = spline([(CX - 46, 160), (CX - 52, 174), (CX - 55, 188), (CX - 44, 203), (CX, 208), (CX + 44, 203),
                (CX + 55, 188), (CX + 52, 174), (CX + 46, 160)])
    c.fill(e, TONGUE)
    c.fill([(CX - 46, 160), (CX - 50, 168), (CX + 50, 168), (CX + 46, 160)], TONGUE_DARK)
    c.line(e, LINE, 2.8)
    c.line([(CX, 176), (CX, 196)], TONGUE_DARK, 3)
    both(lambda P: c.arrow(P(78, 192), P(122, 192)))


def tongue_squish(c):
    open_for_tongue(c)
    tongue(c, [(CX, 160), (CX, 190), (CX, 216), (CX, 236)], [16, 17, 13, 4])
    both(lambda P: c.arrow(P(80, 200), P(28, 200)))


def tongue_twist_left(c):
    open_for_tongue(c, up=14, dn=26)
    # cross sections from flat in the mouth to turned on edge at the tip
    steps = 26
    left, right = [], []
    for i in range(steps + 1):
        t = i / float(steps)
        ang = math.radians(52) * t
        h = mix(30, 33, t)
        x, y = CX, mix(160, 196, t)
        left.append((x - h * math.cos(ang), y + h * math.sin(ang)))
        right.append((x + h * math.cos(ang), y - h * math.sin(ang)))
    for k in range(steps):
        t = k / float(steps)
        col = tuple(int(mix(a, b, min(1, t * 1.3))) for a, b in zip(TONGUE_DARK, TONGUE))
        c.fill([left[k], right[k], right[k + 1], left[k + 1]], col)
        c.line([left[k + 1], right[k + 1]], col, 5)
    c.line(left, LINE, 2.8)
    c.line(right, LINE, 2.8)
    # the turned tip seen from the front: a flat oval with the groove on its top side
    ux, uy = math.cos(ang), -math.sin(ang)
    end = []
    for k in range(48):
        a = math.pi * 2 * k / 48
        u = 40 * math.copysign(abs(math.cos(a)) ** .8, math.cos(a))
        v = 19 * math.copysign(abs(math.sin(a)) ** .8, math.sin(a))
        v += 7 * math.exp(-(u / 9.0) ** 2) if v < 0 else 0
        end.append((x + u * ux - v * uy, y + u * uy + v * ux))
    c.fill(end, TONGUE)
    c.line(end, LINE, 2.8, closed=True)
    c.line([(x + 10 * uy, y - 10 * ux), (x - 4 * uy, y + 4 * ux)], TONGUE_DARK, 3)
    c.arrow((CX + 72, 196), (CX + 58, 136), (CX, 114), (CX - 66, 150))


# ---------------------------------------------------------------------------------------------- the side view

def profile(c, jaw=0.0, open_=0.0, inner=None, upper_lip=None, lower_lip=None):
    """The face from the side, looking left. jaw pushes the lower jaw forward, open_ lowers it, inner() draws what
    comes out between the lips. upper_lip / lower_lip replace the front edge of a lip, from top to bottom."""
    top = [(132, -12), (124, 20), (98, 60), (90, 76), (102, 89), (122, 95), (121, 108), (114, 118)]

    def low(j, o):
        return [(121 - j, 184 + o), (118 - j, 206 + o), (128 - j, 232 + o), (156 - j * .8, 244 + o),
                (210 - j * .4, 226 + o * .8), (250, 200 + o * .4)]
    j, o = jaw, open_
    corner = (146 - j * .3, 152 + o * .4)
    if inner:
        c.fill([(116, 140), corner, (corner[0], corner[1] + 8), (118, 166 + o)], MOUTH)
        inner()
    upper, lower = spline(top), spline(low(j, o))
    c.fill(upper + [(120, 146), corner, (122 - j, 166 + o)] + lower + [(256, 250), (262, 332), (332, 332), (332, -12)],
           SKIN)
    if j:
        c.dashes(spline(low(0, 0)), SOFT)
    lips = [spline(upper_lip or [(114, 118), (105, 131), (107, 144), (118, 149)]) + [corner]
            + spline([corner, (132, 132), (114, 118)]),
            spline(lower_lip or [(118 - j, 153 + o), (107 - j, 158 + o), (107 - j, 172 + o), (121 - j, 184 + o)])
            + spline([(121 - j, 184 + o), (134 - j * .7, 170 + o * .9), corner])]
    for pts in lips:
        c.fill(pts, LIP)
        c.line(pts, LINE, 2.6, closed=True)
    c.line(upper, LINE, 4)
    c.line(lower, LINE, 4)
    c.curve([(256, 200 + o * .4), (256, 250), (264, 332)], LINE, 4)
    c.curve([(134, 60), (146, 72), (143, 87), (131, 90)], LINE, 3)
    c.oval(117, 90, 6, 3, MOUTH)
    c.curve([(256, 200 + o * .4), (268, 150), (270, 100)], FAINT, 3)


def inset(c, k, y=220):
    """Puts the mouth part of the side view k in a small circle on the right."""
    r = 55 * SS
    side = k.im.crop((22 * SS, 82 * SS, 162 * SS, 222 * SS)).resize((2 * r, 2 * r), Image.LANCZOS)
    x = 255
    c.zoom = 1.0
    c.oval(x, y, 58, 58, SOFT)
    c.oval(x, y, 55, 55, CARD)
    mask = Image.new("L", side.size, 0)
    ImageDraw.Draw(mask).ellipse([0, 0, 2 * r - 1, 2 * r - 1], fill=255)
    mask.paste(0, (0, 0), ImageChops.invert(side.split()[3]))
    c.im.paste(side.convert("RGB"), (x * SS - r, y * SS - r), mask)


def lip_inset(c, arrow, y=220, **lips):
    """The side view of a lip shape, see profile()."""
    k = Canvas()
    profile(k, open_=4, **lips)
    k.arrow(*arrow, w=10, head=15)
    inset(c, k, y)


def tongue_curl_up(c):
    profile(c, open_=26, inner=lambda: tongue(
        c, [(160, 164), (112, 168), (72, 164), (48, 138), (58, 112), (78, 116)], [10, 13, 12, 11, 9, 6], groove=False))
    c.arrow((46, 188), (18, 142), (38, 88), (80, 88), w=9, head=13)


def tongue_bend_down(c):
    profile(c, open_=26, inner=lambda: tongue(
        c, [(160, 164), (112, 158), (78, 158), (60, 182), (66, 214)], [10, 13, 13, 11, 6], groove=False))
    c.arrow((82, 124), (42, 138), (27, 180), (34, 236), w=9, head=13)


# ---------------------------------------------------------------------------------------------- finer steps

def jaw_clench(c):
    face(c)
    mouth(c, w=46, cy=166, up=15, dn=15, power=4, teeth_u=17, teeth_l=17, clench=True, tu=8, tl=9)
    # the tight jaw muscles
    both(lambda P: c.curve([P(70, 136), P(78, 152), P(74, 174)], LINE, 4))
    both(lambda P: c.curve([P(63, 144), P(68, 156), P(65, 170)], SOFT, 3))
    both(lambda P: c.arrow(P(134, 98), P(134, 152), fixed=True))
    both(lambda P: c.arrow(P(134, 238), P(134, 184), fixed=True))


def jaw_backward(c):
    profile(c, jaw=-24)
    c.arrow((74, 282), (162, 282), w=10, head=15)


def funnel_upper(c):
    face(c)
    mouth(c, w=42, cy=168, up=5, dn=5, tu=30, tl=11, bow=2, square=.42)
    # the inside of the lip, turned outward
    c.curve([(CX - 33, 159), (CX - 20, 148), (CX, 145), (CX + 20, 148), (CX + 33, 159)], LIP_DARK, 3)
    both(lambda P: c.arrow(P(30, 132), P(58, 106), w=6.5, head=10))
    lip_inset(c, [(66, 156), (44, 138), (44, 112), (66, 96)],
              upper_lip=[(114, 116), (100, 120), (86, 106), (78, 112), (86, 134), (118, 150)])


def funnel_lower(c):
    face(c, chin=False)
    mouth(c, w=42, cy=156, up=5, dn=5, tu=9, tl=32, square=.42)
    c.curve([(CX - 33, 165), (CX - 20, 177), (CX, 180), (CX + 20, 177), (CX + 33, 165)], LIP_DARK, 3)
    both(lambda P: c.arrow(P(30, 192), P(58, 216), w=6.5, head=10))
    lip_inset(c, [(66, 148), (44, 166), (44, 192), (66, 208)], y=66,
              lower_lip=[(118, 156), (86, 172), (78, 194), (86, 200), (100, 186), (121, 190)])


def half_pucker(c, upper):
    """One lip pushed forward to a small round point, the other relaxed."""
    face(c)
    s = 1 if upper else -1
    y = CY - 2
    mouth(c, w=42, cy=y, tu=6 if upper else 10, tl=13 if upper else 6)
    lip = spline([(CX - 25, y), (CX - 21, y - s * 17), (CX - 9, y - s * 26), (CX, y - s * (21 if upper else 27)),
                  (CX + 9, y - s * 26), (CX + 21, y - s * 17), (CX + 25, y), (CX, y + s * 5)], closed=True)
    c.fill(lip, LIP)
    c.line(lip, LINE, 3)
    for x in (-13, -5, 5, 13):
        c.line([(CX + x * .8, y - s * 3), (CX + x * 1.1, y - s * 14)], LIP_DARK, 2.6)


def pucker_upper(c):
    half_pucker(c, True)
    both(lambda P: c.arrow(P(80, 150), P(36, 150)))
    lip_inset(c, [(66, 134), (28, 134)], upper_lip=[(114, 114), (92, 122), (74, 131), (76, 140), (118, 150)])


def pucker_lower(c):
    half_pucker(c, False)
    both(lambda P: c.arrow(P(80, 182), P(36, 182)))
    lip_inset(c, [(66, 172), (28, 172)], y=66, lower_lip=[(118, 156), (76, 166), (74, 176), (92, 184), (121, 190)])


def mouth_upper_left(c):
    face(c)
    mouth(c, w=42, lip_u=False)
    mouth(c, w=42, cx=CX - 28, lip_l=False, tu=13)
    c.dashes([(CX, 112), (CX, 214)], FAINT)
    c.arrow((CX + 66, 152), (CX + 24, 152))


def mouth_lower_left(c):
    face(c)
    mouth(c, w=42, lip_l=False)
    mouth(c, w=42, cx=CX - 28, lip_u=False, tl=16)
    c.dashes([(CX, 112), (CX, 214)], FAINT)
    c.arrow((CX + 66, 182), (CX + 24, 182))


def corner_slant(c):
    face(c)
    mouth(c, w=44, cy=178, left=(-3, -31), right=(-3, -31), bend=3.4, tu=9, tl=12)
    both(lambda P: c.curve([P(50, 146), P(56, 154), P(54, 166)], SOFT, 3))
    both(lambda P: c.arrow(P(66, 172), P(66, 116)))


def tightener(c):
    face(c)
    mouth(c, w=25, tu=5, tl=6, bow=1)
    # tight skin around the lips
    for x in (-18, -6, 6, 18):
        c.line([(CX + x, 150), (CX + x * 1.15, 141)], SOFT, 2.6)
        c.line([(CX + x, 184), (CX + x * 1.15, 193)], SOFT, 2.6)
    both(lambda P: c.arrow(P(84, 168), P(38, 168)))


def corner_suck(c):
    face(c)
    mouth(c, w=36, tu=12, tl=14)
    # the corners disappear into a dark fold
    both(lambda P: c.fill(spline([P(24, 168), P(33, 157), P(42, 168), P(33, 180)], closed=True), MOUTH))
    both(lambda P: c.curve([P(35, 150), P(47, 168), P(35, 187)], LINE, 4))
    both(lambda P: c.curve([P(46, 146), P(57, 168), P(46, 191)], SOFT, 3))
    both(lambda P: c.arrow(P(88, 142), P(66, 146), P(36, 168), w=6.5, head=10))


def nose_flare(c):
    face(c, flare=15)
    mouth(c, w=40)
    c.arrow((CX - 64, 84), (CX - 104, 78), w=9, head=13, fixed=True)
    c.arrow((CX + 64, 84), (CX + 104, 78), w=9, head=13, fixed=True)


def follow(c, gape, jaw_dy):
    """The calm background of the follow-the-dot steps: the app draws a dot inside the circle. The mouth opening and
    the circle (radius 110) are both centred on (160, 160)."""
    c.zoom = 1.25
    face(c, jaw_dy=jaw_dy, chin=False)
    mouth(c, w=46, cy=160, up=gape, dn=gape, tu=10, tl=13, teeth_u=9)
    low = 160 + gape
    tongue(c, [(CX, low - gape * .75), (CX, low), (CX, low + 14)], [18, 27, 23])
    dim = Image.new("RGBA", c.im.size, CARD + (255,))
    dim.putalpha(c.im.split()[3])
    c.im = Image.blend(c.im, dim, .34)
    c.d = ImageDraw.Draw(c.im)
    c.zoom = 1.0
    # 48 even dashes
    for k in range(48):
        a = [math.radians(k * 7.5 + d) for d in (0, 1.3, 2.6, 3.9)]
        c.line([(160 + 110 * math.cos(v), 160 + 110 * math.sin(v)) for v in a], SOFT, 2.2)


def tongue_follow(c):
    follow(c, 18, 8)


def tongue_follow_wide(c):
    follow(c, 44, 30)


# ---------------------------------------------------------------------------------------------- output

STEPS = ["neutral", "jaw_open", "jaw_wave", "talk", "jaw_left", "jaw_right", "jaw_forward", "mouth_close", "smile", "smile_open", "smile_left",
         "smile_right", "frown", "frown_left", "frown_right", "dimple", "stretch", "mouth_left", "mouth_right",
         "pucker", "funnel", "press", "roll_upper", "roll_lower", "shrug_upper", "shrug_lower", "upper_up",
         "lower_down", "cheek_puff", "cheek_suck", "sneer", "tongue_out", "tongue_up", "tongue_down", "tongue_left",
         "tongue_right", "tongue_roll", "tongue_curl_up", "tongue_bend_down", "tongue_squish", "tongue_flat",
         "tongue_twist_left", "tongue_twist_right",
         "jaw_clench", "jaw_backward", "funnel_upper", "funnel_lower", "pucker_upper", "pucker_lower",
         "mouth_upper_left", "mouth_upper_right", "mouth_lower_left", "mouth_lower_right", "corner_slant",
         "tightener", "corner_suck", "nose_flare", "tongue_follow", "tongue_follow_wide"]
SIDE_VIEW = ("jaw_forward", "jaw_backward", "tongue_curl_up", "tongue_bend_down")


def letters():
    c = Canvas()
    c.line([(14, 288), (14, 308), (26, 308)], SOFT, 3.6)
    c.line([(294, 308), (294, 288)], SOFT, 3.6)
    c.curve([(294, 288), (302, 288), (307, 293), (302, 298), (294, 298)], SOFT, 3.6)
    c.line([(301, 298), (307, 308)], SOFT, 3.6)
    return c.done()


def picture(step):
    """A right step is its left step flipped, so the pair matches exactly."""
    flip = step.endswith("_right")
    c = Canvas()
    globals()[step[:-6] + "_left" if flip else step](c)
    im = c.done()
    if flip:
        im = im.transpose(Image.FLIP_LEFT_RIGHT)
    if step not in SIDE_VIEW:
        im = Image.alpha_composite(im, letters())
    return im


def sheets(pics, out, cols=5, rows=4, cell=250):
    os.makedirs(out, exist_ok=True)
    font = ImageFont.load_default()
    per = cols * rows
    for n in range(0, len(pics), per):
        sheet = Image.new("RGB", (cols * cell, rows * (cell + 18)), CARD)
        d = ImageDraw.Draw(sheet)
        for i, (name, im) in enumerate(pics[n:n + per]):
            x, y = i % cols * cell, i // cols * (cell + 18)
            small = im.resize((cell - 10, cell - 10), Image.LANCZOS)
            sheet.paste(small, (x + 5, y + 2), small)
            d.text((x + 8, y + cell - 4), name, fill=(255, 255, 255), font=font)
        path = os.path.join(out, "sheet_%d.png" % (n // per + 1))
        sheet.save(path)
        print(path)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=os.path.join(here, "..", "..", "runtime", "resources", "train_pictures"))
    ap.add_argument("--only", default="", help="comma separated step ids")
    ap.add_argument("--sheet", default="", help="also write contact sheets to this folder")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    pics = []
    for step in a.only.split(",") if a.only else STEPS:
        im = picture(step)
        im.save(os.path.join(a.out, step + ".png"), optimize=True)
        pics.append((step, im))
    print("%d pictures in %s" % (len(pics), os.path.normpath(a.out)))
    if a.sheet:
        sheets(pics, a.sheet)


if __name__ == "__main__":
    main()
