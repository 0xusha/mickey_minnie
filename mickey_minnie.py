import math
import sys
import time
from pathlib import Path

import numpy as np
import pygame

TAU = np.pi * 2
LOOP = 24.5

# Reveal & dance timeline (seconds)
T_BASE = (0.0, 0.85)
T_BOX = (0.55, 1.55)
T_SHOES = 1.45
T_LEGS = (1.65, 2.20)
T_LOWER = (2.05, 2.75)
T_BUTTONS = 2.65
T_TORSO = (2.60, 3.10)
T_SLEEVES = 2.95
T_OUT_ARMS = (2.95, 3.35)
T_OUT_GLOVES = 3.30
T_IN_ARMS = (3.10, 3.50)
T_CLASP = 3.48
T_HEAD = (3.25, 3.85)
T_EARS = 3.76
T_FACE = (3.85, 4.15)
T_FEATURES = (4.05, 4.35)
T_BOW = 4.25
T_DANCE = (4.70, 5.60)
T_LIFT_IN = (8.2, 9.4)
T_LIFT_OUT = (11.4, 12.6)
T_LEAN_IN = (13.8, 15.2)
T_LEAN_OUT = (19.0, 20.4)
T_HEARTS = 5.0

# Glass display box geometry (world coordinates)
BOX_FX = 0.69
BOX_BX = 0.61
BOX_Y0 = -0.57
BOX_Y0_B = -0.47
BOX_Y1 = 0.50
BOX_Y1_B = 0.58
BASE_Y1 = -0.83

C = lambda ch: ord(ch) - 32
SLOPE = np.array([C(c) for c in "-/|\\-"], dtype=np.int32)

# Vibrant studio palette
WHITE = np.array([1.00, 0.99, 0.98], np.float32)
FUR_COL = np.array([0.23, 0.25, 0.38], np.float32)
FUR_RIM = np.array([0.52, 0.60, 0.88], np.float32)
INK_DARK = np.array([0.04, 0.04, 0.08], np.float32)
PEACH = np.array([1.00, 0.87, 0.75], np.float32)
BLUSH = np.array([1.00, 0.50, 0.62], np.float32)
RED_COL = np.array([0.98, 0.15, 0.22], np.float32)
PINK_COL = np.array([1.00, 0.28, 0.62], np.float32)
BOW_KNOT = np.array([0.92, 0.14, 0.46], np.float32)
ROSE_COL = np.array([1.00, 0.50, 0.78], np.float32)
YELLOW_COL = np.array([1.00, 0.85, 0.16], np.float32)
GOLD = np.array([1.00, 0.86, 0.34], np.float32)
BRASS = np.array([0.92, 0.74, 0.30], np.float32)
WOOD_COL = np.array([0.46, 0.14, 0.16], np.float32)
GLASS_COL = np.array([0.62, 0.88, 1.00], np.float32)
SKY_COL = np.array([0.32, 0.86, 1.00], np.float32)
MINT_COL = np.array([0.28, 0.96, 0.68], np.float32)
VIOLET_COL = np.array([0.78, 0.42, 1.00], np.float32)
MOUTH_IN = np.array([0.34, 0.04, 0.10], np.float32)
TONGUE_COL = np.array([1.00, 0.42, 0.56], np.float32)
MOON_INK = np.array([1.00, 0.95, 0.78], np.float32)
SPARK_INK = np.array([RED_COL, PINK_COL, GOLD, SKY_COL, MINT_COL, VIOLET_COL, WHITE], np.float32)

KEY_L = np.array([-0.42, 0.68, 0.60], np.float32)
KEY_L /= np.linalg.norm(KEY_L)
HALF_L = KEY_L + np.array([0.0, 0.0, 1.0], np.float32)
HALF_L /= np.linalg.norm(HALF_L)


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def span(t, between):
    return float(smooth((t - between[0]) / max(between[1] - between[0], 1e-6)))


def pop_anim(t, t0, grow_dur=0.22, flash_dur=0.52):
    a = t - t0
    if a < 0.0:
        return 0.0, 0.0
    if a >= flash_dur:
        return 1.0, 0.0
    fl = float((1.0 - a / flash_dur) ** 2)
    sc = float(smooth(a / grow_dur)) * (1.0 + 0.28 * fl)
    return sc, fl


def slope_char(dx, dy):
    ang = np.degrees(np.arctan2(dy, dx)) % 180.0
    return SLOPE[np.digitize(ang, [25, 72, 108, 155])]


def outline_letter(gx, gy):
    ax, ay = np.abs(gx), np.abs(gy)
    c = np.where(
        ax > 2 * ay,
        C("|"),
        np.where(
            ay > 2 * ax,
            np.where(gy > 0, C("_"), C("-")),
            np.where(gx * gy > 0, C("/"), C("\\")),
        ),
    )
    return np.where(ax + ay == 0, C("+"), c)


class Canvas:
    def __init__(self, rows, cols, cw, ch):
        self.rows, self.cols = rows, cols
        self.aspect = (cols * cw) / (rows * ch)
        xs = (((np.arange(cols, dtype=np.float32) + 0.5) / cols) - 0.5) * 2.0 * self.aspect
        ys = (0.5 - ((np.arange(rows, dtype=np.float32) + 0.5) / rows)) * 2.0
        self.X, self.Y = np.meshgrid(xs, ys)

        self.col = np.zeros((rows, cols, 3), np.float32)
        self.tone = np.full((rows, cols), -1.0, np.float32)
        self.char = np.zeros((rows, cols), np.int32)
        self.rid = np.zeros((rows, cols), np.int16)
        self.glow = np.zeros((rows, cols), dtype=bool)
        self.steady = np.ones((rows, cols), dtype=bool)
        self.spark = np.zeros((rows, cols), dtype=bool)

    def clear(self):
        self.col.fill(0.0)
        self.tone.fill(-1.0)
        self.char.fill(0)
        self.rid.fill(0)
        self.glow.fill(False)
        self.steady.fill(True)
        self.spark.fill(False)

    def world_to_cell(self, x, y):
        c = (x / (2.0 * self.aspect) + 0.5) * self.cols
        r = (0.5 - y * 0.5) * self.rows
        return r, c

    def _bbox(self, x0, x1, y0, y1, pad=2):
        r_hi, c_lo = self.world_to_cell(x0, y0)
        r_lo, c_hi = self.world_to_cell(x1, y1)
        r0 = max(0, int(math.floor(min(r_lo, r_hi))) - pad)
        r1 = min(self.rows, int(math.ceil(max(r_lo, r_hi))) + pad)
        c0 = max(0, int(math.floor(min(c_lo, c_hi))) - pad)
        c1 = min(self.cols, int(math.ceil(max(c_lo, c_hi))) + pad)
        return r0, r1, c0, c1

    def paint_line(self, x0, y0, x1, y1, rgb, ch_override=None, glow=False, only_empty=False):
        r0, c0 = self.world_to_cell(x0, y0)
        r1, c1 = self.world_to_cell(x1, y1)
        steps = max(2, int(math.hypot(r1 - r0, c1 - c0) * 1.5))
        ch_code = C(ch_override) if ch_override else int(slope_char(x1 - x0, y1 - y0))
        rgb = np.asarray(rgb, np.float32)
        for i in range(steps + 1):
            u = i / steps
            ir = int(round(r0 + (r1 - r0) * u))
            ic = int(round(c0 + (c1 - c0) * u))
            if 0 <= ir < self.rows and 0 <= ic < self.cols:
                if only_empty and self.char[ir, ic] != 0:
                    continue
                self.char[ir, ic] = ch_code
                self.col[ir, ic] = np.clip(rgb, 0.0, 1.35)
                self.tone[ir, ic] = -1.0
                self.glow[ir, ic] = glow
                self.steady[ir, ic] = True

    def paint_ellipse(
        self,
        cx,
        cy,
        rx,
        ry,
        base_col,
        rid,
        angle=0.0,
        spec=0.25,
        rim=0.0,
        rim_col=FUR_RIM,
        min_tone=0.74,
        glow=False,
        y_cut=2.0,
        scale_pop=1.0,
        flash=0.0,
        spark_edge=False,
    ):
        if scale_pop <= 0.02:
            return
        rx = rx * scale_pop
        ry = ry * scale_pop
        rad = max(rx, ry)
        if rad <= 1e-4:
            return
        r0, r1, c0, c1 = self._bbox(cx - rad, cx + rad, cy - rad, cy + rad)
        if r0 >= r1 or c0 >= c1:
            return
        X = self.X[r0:r1, c0:c1]
        Y = self.Y[r0:r1, c0:c1]
        dx, dy = X - cx, Y - cy
        if angle != 0.0:
            ca, sa = math.cos(-angle), math.sin(-angle)
            ux, uy = dx * ca - dy * sa, dx * sa + dy * ca
        else:
            ux, uy = dx, dy
        nx, ny = ux / rx, uy / ry
        r2 = nx * nx + ny * ny
        m = (r2 <= 1.0) & (Y <= y_cut)
        if not m.any():
            return
        nz = np.sqrt(np.maximum(0.0, 1.0 - r2[m]))
        nxm, nym = nx[m], ny[m]
        diff = np.clip(nxm * KEY_L[0] + nym * KEY_L[1] + nz * KEY_L[2], 0.0, 1.0)
        sp = np.clip(nxm * HALF_L[0] + nym * HALF_L[1] + nz * HALF_L[2], 0.0, 1.0) ** 16
        rm = (1.0 - nz) ** 2.2

        lum = 0.54 + 0.48 * diff + spec * sp + rim * rm
        rgb = np.asarray(base_col, np.float32) * lum[:, None]
        if rim > 0.0:
            rgb = rgb + rim_col * (0.40 * rim * rm)[:, None]
        if flash > 0.01:
            rgb = rgb + (WHITE - np.clip(rgb, 0.0, 1.0)) * (0.80 * flash)
            lum = lum + 0.45 * flash

        sl = (slice(r0, r1), slice(c0, c1))
        self.col[sl][m] = np.clip(rgb, 0.0, 1.35)
        self.tone[sl][m] = np.clip(np.maximum(min_tone, lum), 0.25, 1.15)
        self.char[sl][m] = C("o")
        self.rid[sl][m] = rid
        self.glow[sl][m] = glow or (flash > 0.22)
        self.steady[sl][m] = True

        if spark_edge and y_cut < 1.9:
            sp_m = m & (Y >= y_cut - 0.026)
            if sp_m.any():
                self.spark[sl][sp_m] = True

    def paint_bezier_tube(
        self,
        p0,
        p1,
        p2,
        r_start,
        r_end,
        base_col,
        rid,
        rim=0.45,
        steps=10,
        grow_u=1.0,
        spark_tip=False,
    ):
        if grow_u <= 0.01:
            return
        grow_u = min(1.0, float(grow_u))
        u = np.linspace(0.0, grow_u, steps + 1, dtype=np.float32)
        om = 1.0 - u
        pts = (
            (om * om)[:, None] * np.asarray(p0, np.float32)
            + (2.0 * om * u)[:, None] * np.asarray(p1, np.float32)
            + (u * u)[:, None] * np.asarray(p2, np.float32)
        )
        rads = r_start + (r_end - r_start) * u
        pad_r = max(r_start, r_end) + 0.01
        r0, r1, c0, c1 = self._bbox(
            float(pts[:, 0].min()) - pad_r,
            float(pts[:, 0].max()) + pad_r,
            float(pts[:, 1].min()) - pad_r,
            float(pts[:, 1].max()) + pad_r,
        )
        if r0 >= r1 or c0 >= c1:
            return
        X = self.X[r0:r1, c0:c1]
        Y = self.Y[r0:r1, c0:c1]

        best_ratio = np.full(X.shape, 9.0, np.float32)
        best_nx = np.zeros(X.shape, np.float32)
        best_ny = np.zeros(X.shape, np.float32)

        for i in range(steps):
            ax, ay = float(pts[i, 0]), float(pts[i, 1])
            bx, by = float(pts[i + 1, 0]), float(pts[i + 1, 1])
            bax, bay = bx - ax, by - ay
            denom = max(bax * bax + bay * bay, 1e-8)
            h = np.clip(((X - ax) * bax + (Y - ay) * bay) / denom, 0.0, 1.0)
            dx = (X - ax) - bax * h
            dy = (Y - ay) - bay * h
            rad = float(rads[i]) + (float(rads[i + 1]) - float(rads[i])) * h
            ratio = np.hypot(dx, dy) / np.maximum(rad, 1e-6)
            closer = ratio < best_ratio
            if closer.any():
                best_ratio[closer] = ratio[closer]
                best_nx[closer] = dx[closer] / np.maximum(rad[closer], 1e-6)
                best_ny[closer] = dy[closer] / np.maximum(rad[closer], 1e-6)

        m = best_ratio <= 1.0
        if not m.any():
            return
        nz = np.sqrt(np.maximum(0.0, 1.0 - best_ratio[m] ** 2))
        nxm, nym = best_nx[m], best_ny[m]
        diff = np.clip(nxm * KEY_L[0] + nym * KEY_L[1] + nz * KEY_L[2], 0.0, 1.0)
        rm = (1.0 - nz) ** 2.0
        lum = 0.46 + 0.44 * diff + rim * rm
        rgb = np.asarray(base_col, np.float32) * lum[:, None] + FUR_RIM * (0.36 * rim * rm)[:, None]

        sl = (slice(r0, r1), slice(c0, c1))
        self.col[sl][m] = np.clip(rgb, 0.0, 1.25)
        self.tone[sl][m] = np.clip(np.maximum(0.68, lum), 0.25, 1.10)
        self.char[sl][m] = C("o")
        self.rid[sl][m] = rid
        self.glow[sl][m] = False
        self.steady[sl][m] = True

        if spark_tip and grow_u < 0.992:
            tr, tc = self.world_to_cell(float(pts[-1, 0]), float(pts[-1, 1]))
            ir, ic = int(round(tr)), int(round(tc))
            if 0 <= ir < self.rows and 0 <= ic < self.cols:
                self.spark[ir, ic] = True


def paint_head_and_face(cv: Canvas, hx, hy, R, tilt, is_minnie, rid, lean, t):
    head_q = span(t, T_HEAD)
    ear_l_sc, ear_l_fl = pop_anim(t, T_EARS)
    ear_r_sc, ear_r_fl = pop_anim(t, T_EARS + 0.10)
    face_q = span(t, T_FACE)
    feat_q = span(t, T_FEATURES)
    bow_sc, bow_fl = pop_anim(t, T_BOW) if is_minnie else (0.0, 0.0)

    if head_q <= 0.01 and ear_l_sc <= 0.01 and bow_sc <= 0.01:
        return

    # 1. Iconic round ears popping in behind the head
    ca, sa = math.cos(tilt), math.sin(tilt)
    for sgn, esc, efl in ((-1.0, ear_l_sc, ear_l_fl), (1.0, ear_r_sc, ear_r_fl)):
        if esc > 0.02:
            ex_loc, ey_loc = sgn * 0.80 * R, 0.84 * R
            ex = hx + ex_loc * ca - ey_loc * sa
            ey = hy + ex_loc * sa + ey_loc * ca
            cv.paint_ellipse(
                ex,
                ey,
                0.52 * R,
                0.50 * R,
                FUR_COL,
                rid,
                angle=tilt - sgn * 0.12,
                spec=0.30,
                rim=0.56,
                min_tone=0.68,
                scale_pop=esc,
                flash=efl,
            )

    # 2. Clean symmetrical local head space (u, v)
    pad = 1.70 * R
    r0, r1, c0, c1 = cv._bbox(hx - pad, hx + pad, hy - 1.15 * R, hy + 1.65 * R)
    if r0 >= r1 or c0 >= c1:
        return
    X = cv.X[r0:r1, c0:c1]
    Y = cv.Y[r0:r1, c0:c1]
    sl = (slice(r0, r1), slice(c0, c1))

    dx, dy = X - hx, Y - hy
    c_inv, s_inv = math.cos(-tilt), math.sin(-tilt)
    u = (dx * c_inv - dy * s_inv) / R
    v = (dx * s_inv + dy * c_inv) / R

    v_cut = -0.96 + 2.02 * head_q
    head_vis = v <= v_cut

    d_cran = np.hypot(u / 0.99, (v - 0.04) / 0.94)
    d_chk_l = np.hypot((u + 0.27) / 0.70, (v + 0.26) / 0.60)
    d_chk_r = np.hypot((u - 0.27) / 0.70, (v + 0.26) / 0.60)
    d_chin = np.hypot(u / 0.50, (v + 0.56) / 0.36)
    head_m = head_vis & ((d_cran <= 1.0) | (d_chk_l <= 1.0) | (d_chk_r <= 1.0) | (d_chin <= 1.0))

    if head_m.any():
        r_head = np.minimum(np.minimum(d_cran, np.minimum(d_chk_l, d_chk_r)), d_chin)
        nz_h = np.sqrt(np.maximum(0.0, 1.0 - np.minimum(1.0, r_head) ** 2))
        diff_h = np.clip(u * 0.7 * KEY_L[0] + v * 0.7 * KEY_L[1] + nz_h * KEY_L[2], 0.0, 1.0)
        rim_h = (1.0 - nz_h) ** 2.2
        fur_lum = 0.44 + 0.42 * diff_h + 0.54 * rim_h
        fur_rgb = FUR_COL * fur_lum[..., None] + FUR_RIM * (0.38 * rim_h)[..., None]

        cv.col[sl][head_m] = np.clip(fur_rgb[head_m], 0.0, 1.25)
        cv.tone[sl][head_m] = np.clip(np.maximum(0.68, fur_lum[head_m]), 0.30, 1.10)
        cv.char[sl][head_m] = C("o")
        cv.rid[sl][head_m] = rid
        cv.glow[sl][head_m] = False
        cv.steady[sl][head_m] = True

        if 0.02 < head_q < 0.992:
            h_sp = head_m & (v >= v_cut - 0.14)
            if h_sp.any():
                cv.spark[sl][h_sp] = True

        # 3. Classic symmetrical peach face mask sweeping cleanly upward
        if face_q > 0.02:
            fv_cut = -0.92 + 1.80 * face_q
            face_fl = float(max(0.0, 1.0 - (t - T_FACE[1]) / 0.40) ** 2) if t >= T_FACE[1] else 0.0
            lobe_l = ((u + 0.27) / 0.40) ** 2 + ((v - 0.22) / 0.55) ** 2 <= 1.0
            lobe_r = ((u - 0.27) / 0.40) ** 2 + ((v - 0.22) / 0.55) ** 2 <= 1.0
            cheeks = (u / 0.87) ** 2 + ((v + 0.22) / 0.53) ** 2 <= 1.0
            chin = (u / 0.49) ** 2 + ((v + 0.55) / 0.36) ** 2 <= 1.0
            face_m = head_m & (v <= fv_cut) & (lobe_l | lobe_r | cheeks | chin)

            if face_m.any():
                f_lum = np.clip(0.82 + 0.18 * (-0.30 * u + 0.42 * v + 0.80 * nz_h), 0.78, 1.04)
                f_rgb = PEACH * f_lum[..., None]

                bl_l = np.exp(-((((u + 0.54) / 0.20) ** 2) + (((v + 0.24) / 0.14) ** 2)))
                bl_r = np.exp(-((((u - 0.54) / 0.20) ** 2) + (((v + 0.24) / 0.14) ** 2)))
                bl_k = np.clip((bl_l + bl_r) * ((0.46 if is_minnie else 0.16) + 0.22 * lean), 0.0, 0.65)
                f_rgb = f_rgb * (1.0 - bl_k[..., None]) + BLUSH * bl_k[..., None]
                if face_fl > 0.01:
                    f_rgb = f_rgb + (WHITE - np.clip(f_rgb, 0.0, 1.0)) * (0.45 * face_fl)

                cv.col[sl][face_m] = np.clip(f_rgb[face_m], 0.0, 1.15)
                cv.tone[sl][face_m] = np.clip(np.maximum(0.94, f_lum[face_m]), 0.88, 1.12)
                cv.char[sl][face_m] = C("o")

                if 0.02 < face_q < 0.992:
                    f_sp = face_m & (v >= fv_cut - 0.13)
                    if f_sp.any():
                        cv.spark[sl][f_sp] = True

            # 4. Clean, static oval eyes, nose & happy smile scaling smoothly into crisp focus
            if feat_q > 0.06:
                fs = min(1.0, feat_q)
                for sgn in (-1.0, 1.0):
                    ex = sgn * 0.23
                    ey = 0.21
                    d_eye = np.hypot((u - ex) / (0.145 * fs), (v - ey) / (0.265 * fs))
                    eye_m = face_m & (d_eye <= 1.0)
                    if eye_m.any():
                        cv.col[sl][eye_m] = WHITE * 1.04
                        cv.tone[sl][eye_m] = 1.12
                        cv.char[sl][eye_m] = C("o")

                        px = ex * 0.94
                        py = ey - 0.085
                        d_pup = np.hypot((u - px) / (0.088 * fs), (v - py) / (0.155 * fs))
                        pup_m = eye_m & (d_pup <= 1.0)
                        if pup_m.any():
                            cv.col[sl][pup_m] = INK_DARK
                            cv.tone[sl][pup_m] = 1.12
                            cv.char[sl][pup_m] = C("o")

                # Clean happy smile & open mouth with pink tongue
                u_span = 0.44 * fs
                u_clamped = np.clip(u, -u_span, u_span)
                smile_top = -0.42 + 0.14 * ((u_clamped / max(u_span, 0.05)) ** 2)
                m_span = 0.25 * fs
                mouth_bot = -0.66 + 0.24 * ((np.clip(u, -m_span, m_span) / max(m_span, 0.05)) ** 2)

                mouth_m = face_m & (np.abs(u) <= m_span) & (v <= smile_top + 0.01) & (v >= mouth_bot)
                if mouth_m.any():
                    cv.col[sl][mouth_m] = MOUTH_IN
                    cv.tone[sl][mouth_m] = 1.05
                    cv.char[sl][mouth_m] = C("o")

                    d_tng = np.hypot(u / (0.165 * fs), (v + 0.65) / (0.115 * fs))
                    tng_m = mouth_m & (d_tng <= 1.0)
                    if tng_m.any():
                        cv.col[sl][tng_m] = TONGUE_COL
                        cv.tone[sl][tng_m] = 1.05
                        cv.char[sl][tng_m] = C("o")

                smile_line = face_m & (np.abs(u) <= 0.45 * fs) & (np.abs(v - smile_top) <= 0.038)
                if smile_line.any():
                    cv.col[sl][smile_line] = INK_DARK
                    cv.tone[sl][smile_line] = 1.10
                    cv.char[sl][smile_line] = C("o")

                # Clean solid oval button nose
                d_nose = np.hypot(u / (0.185 * fs), (v + 0.165) / (0.118 * fs))
                nose_m = face_m & (d_nose <= 1.0)
                if nose_m.any():
                    cv.col[sl][nose_m] = INK_DARK
                    cv.tone[sl][nose_m] = 1.12
                    cv.char[sl][nose_m] = C("o")

    # 5. Minnie's iconic polka-dot bow popping in white-hot above her forehead
    if is_minnie and bow_sc > 0.02:
        for sgn in (-1.0, 1.0):
            bu = (u - sgn * 0.40 * bow_sc) / bow_sc
            bv = (v - 0.99) / bow_sc
            ba = sgn * 0.18
            cb, sb = math.cos(-ba), math.sin(-ba)
            lu = bu * cb - bv * sb
            lv = bu * sb + bv * cb
            flare = 0.21 + 0.09 * np.clip(sgn * (lu + sgn * 0.24) / 0.56, 0.0, 1.0)
            d_loop = np.hypot(lu / 0.35, lv / flare)
            lm = d_loop <= 1.0
            if lm.any():
                nz_b = np.sqrt(np.maximum(0.0, 1.0 - d_loop[lm] ** 2))
                diff_b = np.clip(lu[lm] * KEY_L[0] + lv[lm] * KEY_L[1] + nz_b * KEY_L[2], 0.0, 1.0)
                sp_b = np.clip(lu[lm] * HALF_L[0] + lv[lm] * HALF_L[1] + nz_b * HALF_L[2], 0.0, 1.0) ** 14
                bl = 0.60 + 0.44 * diff_b + 0.28 * sp_b
                b_rgb = PINK_COL * bl[:, None]

                dot_centers = (
                    (sgn * 0.27, 1.05),
                    (sgn * 0.45, 0.93),
                    (sgn * 0.55, 1.09),
                )
                is_dot = np.zeros(lm.sum(), dtype=bool)
                u_lm = u[lm] / bow_sc
                v_lm = 0.99 + (v[lm] - 0.99) / bow_sc
                for dcx, dcy in dot_centers:
                    is_dot |= np.hypot(u_lm - dcx, v_lm - dcy) <= 0.070
                b_rgb[is_dot] = WHITE * np.maximum(0.95, bl[is_dot])[:, None]
                if bow_fl > 0.01:
                    b_rgb = b_rgb + (WHITE - np.clip(b_rgb, 0.0, 1.0)) * (0.82 * bow_fl)

                cv.col[sl][lm] = np.clip(b_rgb, 0.0, 1.35)
                cv.tone[sl][lm] = np.clip(np.maximum(0.88, bl + 0.35 * bow_fl), 0.72, 1.15)
                cv.char[sl][lm] = C("o")
                cv.rid[sl][lm] = rid
                cv.glow[sl][lm] = bow_fl > 0.20
                cv.steady[sl][lm] = True

        d_knot = np.hypot(u / (0.175 * bow_sc), (v - 0.96) / (0.155 * bow_sc))
        km = d_knot <= 1.0
        if km.any():
            nz_k = np.sqrt(np.maximum(0.0, 1.0 - d_knot[km] ** 2))
            kl = 0.62 + 0.46 * np.clip(u[km] * KEY_L[0] + (v[km] - 0.96) * KEY_L[1] + nz_k * KEY_L[2], 0.0, 1.0)
            k_rgb = BOW_KNOT * kl[:, None]
            if bow_fl > 0.01:
                k_rgb = k_rgb + (WHITE - np.clip(k_rgb, 0.0, 1.0)) * (0.85 * bow_fl)
            cv.col[sl][km] = np.clip(k_rgb, 0.0, 1.35)
            cv.tone[sl][km] = np.clip(np.maximum(0.90, kl + 0.35 * bow_fl), 0.75, 1.15)
            cv.char[sl][km] = C("o")
            cv.rid[sl][km] = rid
            cv.glow[sl][km] = bow_fl > 0.20
            cv.steady[sl][km] = True


def paint_minnie_skirt(cv: Canvas, cx, top_y, sc, sway, lift, rid, prog=1.0):
    if prog <= 0.01:
        return
    h = 0.275 * sc
    w_top = 0.112 * sc
    w_bot = (0.268 + 0.024 * lift) * sc
    bot_y = top_y - h * 1.12
    y_cut = bot_y + (top_y - bot_y + 0.02 * sc) * prog if prog < 0.995 else 2.0

    r0, r1, c0, c1 = cv._bbox(cx - w_bot - 0.05 * sc, cx + w_bot + 0.05 * sc, top_y - h - 0.04 * sc, top_y + 0.02 * sc)
    if r0 >= r1 or c0 >= c1:
        return
    X = cv.X[r0:r1, c0:c1]
    Y = cv.Y[r0:r1, c0:c1]
    sl = (slice(r0, r1), slice(c0, c1))

    s = (top_y - Y) / h
    center_x = cx + sway * (s ** 1.2)
    half_w = w_top + (w_bot - w_top) * (np.clip(s, 0.0, 1.15) ** 0.92)
    u = (X - center_x) / np.maximum(half_w, 1e-4)

    hem_wave = 0.030 * np.cos(u * math.pi * 4.0)
    in_petti = (Y <= y_cut) & (s >= 0.0) & (s <= 1.08 + hem_wave) & (np.abs(u) <= 1.03)
    in_skirt = (Y <= y_cut) & (s >= 0.0) & (s <= 0.96 + hem_wave) & (np.abs(u) <= 1.0)

    petti_only = in_petti & (~in_skirt)
    if petti_only.any():
        pu = u[petti_only]
        pnz = np.sqrt(np.maximum(0.0, 1.0 - np.minimum(1.0, pu * pu)))
        plum = 0.80 + 0.26 * pnz
        cv.col[sl][petti_only] = np.clip(WHITE * plum[:, None], 0.0, 1.20)
        cv.tone[sl][petti_only] = 0.98
        cv.char[sl][petti_only] = C("o")
        cv.rid[sl][petti_only] = rid
        cv.steady[sl][petti_only] = True

    if in_skirt.any():
        su = u[in_skirt]
        ss = s[in_skirt]
        nz = np.sqrt(np.maximum(0.0, 1.0 - np.minimum(1.0, su * su)))
        pleat = 0.07 * np.cos(su * math.pi * 4.0) * ss
        diff = np.clip(su * KEY_L[0] + 0.15 * KEY_L[1] + nz * KEY_L[2], 0.0, 1.0)
        lum = 0.58 + 0.46 * diff + pleat
        rgb = PINK_COL * lum[:, None]

        dot_centers = (
            (-0.46, 0.25), (0.00, 0.23), (0.46, 0.25),
            (-0.66, 0.53), (-0.22, 0.51), (0.24, 0.51), (0.66, 0.53),
            (-0.78, 0.79), (-0.36, 0.79), (0.04, 0.77), (0.42, 0.79), (0.78, 0.79),
        )
        is_dot = np.zeros(in_skirt.sum(), dtype=bool)
        for du, ds in dot_centers:
            w_at = w_top + (w_bot - w_top) * (ds ** 0.92)
            is_dot |= np.hypot((su - du) * w_at, (ss - ds) * h) <= 0.025 * sc
        rgb[is_dot] = WHITE * np.maximum(0.95, lum[is_dot])[:, None]

        cv.col[sl][in_skirt] = np.clip(rgb, 0.0, 1.28)
        cv.tone[sl][in_skirt] = np.clip(np.maximum(0.86, lum), 0.72, 1.15)
        cv.char[sl][in_skirt] = C("o")
        cv.rid[sl][in_skirt] = rid
        cv.glow[sl][in_skirt] = False
        cv.steady[sl][in_skirt] = True

    if 0.02 < prog < 0.992:
        sp_m = (in_petti | in_skirt) & (Y >= y_cut - 0.026)
        if sp_m.any():
            cv.spark[sl][sp_m] = True


def paint_heart(cv: Canvas, cx, cy, scale, base_col, alpha):
    if alpha < 0.06 or scale <= 1e-4:
        return
    rad = scale * 1.25
    r0, r1, c0, c1 = cv._bbox(cx - rad, cx + rad, cy - rad, cy + rad)
    if r0 >= r1 or c0 >= c1:
        return
    X = cv.X[r0:r1, c0:c1]
    Y = cv.Y[r0:r1, c0:c1]
    sl = (slice(r0, r1), slice(c0, c1))

    hx = (X - cx) / scale
    hy = (Y - cy) / scale
    lobe_l = np.hypot(hx + 0.46, hy - 0.28) <= 0.54
    lobe_r = np.hypot(hx - 0.46, hy - 0.28) <= 0.54
    v_body = (hy <= 0.28) & (hy >= -1.04) & (np.abs(hx) <= 0.98 * (np.clip((hy + 1.04) / 1.32, 0.0, 1.0) ** 0.84))
    m = lobe_l | lobe_r | v_body
    if not m.any():
        return
    hi = np.clip(0.84 - 0.18 * hx[m] + 0.20 * hy[m], 0.66, 1.20)
    cv.col[sl][m] = np.clip(base_col * (hi * alpha)[:, None], 0.0, 1.30)
    cv.tone[sl][m] = np.clip(hi * alpha, 0.45, 1.12)
    cv.char[sl][m] = C("o")
    cv.glow[sl][m] = True


# Stars, swirling assembly motes, inside fairy glitter & floating hearts
SKY = np.random.default_rng(7).random((130, 3))
HEART_RNG = np.random.default_rng(19).random((4, 4))
INSIDE_DUST = np.random.default_rng(31).random((42, 4))
BUILD_MOTES = np.random.default_rng(43).random((90, 5))
BUILD_LAND = T_SHOES + BUILD_MOTES[:, 0] * (T_BOW + 0.30 - T_SHOES)

# Celebratory fireworks bursting cleanly in the open sky ABOVE the glass display box
FIREWORK_SCHEDULE = [
    (5.4,  -0.56, 0.78, "radial", 0),
    (6.4,   0.48, 0.80, "heart",  1),
    (9.8,   0.00, 0.84, "heart",  2),
    (14.6, -0.58, 0.80, "radial", 3),
    (15.6,  0.02, 0.85, "heart",  4),
    (16.6,  0.54, 0.79, "radial", 5),
    (20.4, -0.42, 0.82, "heart",  6),
    (21.4,  0.42, 0.82, "heart",  7),
]


def make_firework(tb, bx, by, style, seed):
    rng = np.random.default_rng(100 + seed * 17)
    n = 52
    if style == "heart":
        u = np.linspace(0.0, TAU, n, endpoint=False, dtype=np.float32)
        vx = 16.0 * (np.sin(u) ** 3) / 16.0
        vy = (13.0 * np.cos(u) - 5.0 * np.cos(2.0 * u) - 2.0 * np.cos(3.0 * u) - np.cos(4.0 * u)) / 16.0
        speed = 0.28 * (0.86 + 0.22 * rng.random(n))
        vel = np.stack([vx, vy], 1) * speed[:, None]
        pal = np.array([RED_COL, PINK_COL, ROSE_COL, GOLD], np.float32)
    else:
        ang = np.linspace(0.0, TAU, n, endpoint=False, dtype=np.float32) + rng.uniform(-0.04, 0.04, n)
        ring = np.where(np.arange(n) % 2 == 0, 1.0, 0.56)
        speed = 0.32 * ring * (0.85 + 0.25 * rng.random(n))
        vel = np.stack([np.cos(ang), np.sin(ang)], 1) * speed[:, None]
        pal = SPARK_INK
    cols = pal[rng.integers(0, len(pal), n)]
    life = 1.55 + 0.42 * rng.random(n)
    phase = rng.random(n) * TAU
    return (
        tb,
        np.array([bx, by], np.float32),
        vel.astype(np.float32),
        cols.astype(np.float32),
        life.astype(np.float32),
        phase.astype(np.float32),
        seed,
    )


FIREWORKS = [make_firework(*spec) for spec in FIREWORK_SCHEDULE]


def put_particle(cv: Canvas, x, y, ch_code, rgb, strength, glow=True, only_empty=False):
    r, c = cv.world_to_cell(x, y)
    ir, ic = int(r), int(c)
    if 0 <= ir < cv.rows and 0 <= ic < cv.cols:
        if only_empty and cv.char[ir, ic] != 0:
            return
        cv.char[ir, ic] = ch_code
        cv.col[ir, ic] = np.clip(rgb * strength, 0.0, 1.35)
        cv.tone[ir, ic] = -1.0
        cv.glow[ir, ic] = glow
        cv.steady[ir, ic] = False


def draw_rays(cv: Canvas, cx, cy, reach, rgb, strength=1.0):
    rf, cf = cv.world_to_cell(cx, cy)
    r0, c0 = int(rf), int(cf)
    for dist in range(1, reach + 1):
        fade = (1.0 - dist / (reach + 1)) * strength
        arms = [(0, 1, "-"), (0, -1, "-"), (1, 0, "|"), (-1, 0, "|")]
        if dist <= reach // 2:
            arms += [(1, 1, "\\"), (-1, -1, "\\"), (1, -1, "/"), (-1, 1, "/")]
        for dy, dx, ch in arms:
            yy, xx = r0 + dy * dist, c0 + dx * dist
            k = fade * (0.7 if dx and dy else 1.0)
            if 0 <= yy < cv.rows and 0 <= xx < cv.cols and cv.col[yy, xx].max() < k:
                cv.char[yy, xx] = C(ch)
                cv.col[yy, xx] = rgb * k
                cv.tone[yy, xx] = -1.0
                cv.glow[yy, xx] = True
                cv.steady[yy, xx] = False
    if 0 <= r0 < cv.rows and 0 <= c0 < cv.cols:
        cv.char[r0, c0] = C("*")
        cv.col[r0, c0] = rgb * (1.25 * strength)
        cv.tone[r0, c0] = -1.0
        cv.glow[r0, c0] = True
        cv.steady[r0, c0] = False


def draw_sky_and_fireworks(cv: Canvas, t, extra_fireworks):
    fade = float(smooth(t / 0.7))

    # 1. Glowing crescent moon in upper-right corner above the glass box
    mx, my, mr = 0.72, 0.85, 0.105
    r0, r1, c0, c1 = cv._bbox(mx - mr, mx + mr, my - mr, my + mr)
    X, Y = cv.X[r0:r1, c0:c1], cv.Y[r0:r1, c0:c1]
    sl = (slice(r0, r1), slice(c0, c1))
    d = np.hypot(X - mx, Y - my) / mr
    d_cut = np.hypot(X - (mx - 0.44 * mr), Y - (my + 0.18 * mr)) / (mr * 0.90)
    cres = (d <= 1.0) & (d_cut >= 1.0)
    if cres.any():
        sh = np.clip(0.76 + 0.26 * ((X - mx) + (Y - my)) / mr, 0.60, 1.08) * fade
        cv.col[sl][cres] = MOON_INK * sh[cres, None]
        cv.tone[sl][cres] = sh[cres]
        cv.char[sl][cres] = C("o")
        cv.glow[sl][cres] = True

    # 2. Twinkling stars strictly outside the glass box footprint
    sk_x = -cv.aspect + 2.0 * cv.aspect * ((SKY[:, 0] + 0.004 * np.sin(t * 0.6 + SKY[:, 2] * 30.0)) % 1.0)
    sk_y = -0.80 + 1.76 * SKY[:, 1]
    outside_box = (np.abs(sk_x) > BOX_FX + 0.04) | (sk_y > BOX_Y1_B + 0.03) | (sk_y < BASE_Y1 - 0.04)
    sk_x, sk_y, s_sub = sk_x[outside_box], sk_y[outside_box], SKY[outside_box]
    rf, cf = cv.world_to_cell(sk_x, sk_y)
    ir, ic = np.clip(rf.astype(int), 0, cv.rows - 1), np.clip(cf.astype(int), 0, cv.cols - 1)
    free = cv.char[ir, ic] == 0
    ir, ic, s_sub = ir[free], ic[free], s_sub[free]
    tw = (0.20 + 0.66 * (np.clip(np.sin(t * (1.0 + 2.0 * s_sub[:, 2]) + s_sub[:, 2] * 50.0), 0.0, 1.0) ** 3)) * fade
    cv.char[ir, ic] = np.where(tw < 0.36, C("."), np.where(tw < 0.65, C("+"), C("*")))
    scol = np.where((s_sub[:, 2] > 0.62)[:, None], ROSE_COL, WHITE)
    cv.col[ir, ic] = scol * tw[:, None]
    cv.glow[ir, ic] = tw > 0.58

    # 3. Festive sky fireworks rising behind the box & blooming cleanly in the sky above it
    rise_dur = 0.72
    shell_n = 10
    shell_gap = 0.028
    drag = 1.75
    tails = 3
    tail_gap = 0.034

    for t0, center, vel, ink, life, seed_ph, sid in FIREWORKS + extra_fireworks:
        sa = t - (t0 - rise_dur)
        if 0.0 <= sa < rise_dur:
            bx, by = float(center[0]), float(center[1])
            y_start = BOX_Y1_B + 0.01
            for step in range(shell_n, 0, -1):
                a_b = sa - shell_gap * step
                if a_b < 0.0:
                    continue
                u = a_b / rise_dur
                sx = bx + 0.014 * math.sin(6.0 * u + sid)
                sy = by - (by - y_start) * ((1.0 - u) ** 2)
                f_sh = (1.0 - step / (shell_n + 1)) ** 0.85
                put_particle(cv, sx, sy, C("|") if step < 5 else C("."), GOLD, 1.05 * f_sh)
            u_h = sa / rise_dur
            hx = bx + 0.014 * math.sin(6.0 * u_h + sid)
            hy = by - (by - y_start) * ((1.0 - u_h) ** 2)
            put_particle(cv, hx, hy, C("*"), WHITE, 1.35)

        age = t - t0
        if not 0.0 <= age < 2.05:
            continue

        if age < 0.32:
            flash = (1.0 - age / 0.32) ** 2
            draw_rays(cv, float(center[0]), float(center[1]), 2 + int(3 * flash), WHITE, 1.20 * flash)

        def at(a):
            p = center + vel * (1.0 - math.exp(-drag * max(a, 0.0))) / drag
            p[:, 1] -= 0.055 * a * a
            return p

        head = at(age)
        back = at(age - tail_gap)
        stroke = slope_char(head[:, 0] - back[:, 0], head[:, 1] - back[:, 1])
        dying = age > life - 0.50
        flick = np.where(dying, np.sin(age * 34.0 + seed_ph) > -0.2, True)
        f_sp = np.clip((life - age) / 0.50, 0.0, 1.0) * flick
        rgb = ink + (WHITE - ink) * max(0.0, 1.0 - age / 0.28)

        for j in range(tails, 0, -1):
            if age - tail_gap * j > 0.0:
                pt = at(age - tail_gap * j)
                for i in range(len(pt)):
                    if f_sp[i] > 0.06 and pt[i, 1] > BOX_Y1_B - 0.02:
                        put_particle(
                            cv,
                            float(pt[i, 0]),
                            float(pt[i, 1]),
                            int(C(".") if dying[i] else stroke[i]),
                            rgb[i],
                            float(f_sp[i] * (0.78 - 0.18 * j)),
                        )
        for i in range(len(head)):
            if f_sp[i] > 0.06 and head[i, 1] > BOX_Y1_B - 0.02:
                put_particle(
                    cv,
                    float(head[i, 0]),
                    float(head[i, 1]),
                    int(C("+") if dying[i] else C("*")),
                    rgb[i],
                    float(f_sp[i] * 1.25),
                )


def draw_music_box_back_and_base(cv: Canvas, t, m_x, f_x, dance_env):
    base_q = span(t, T_BASE)
    box_q = span(t, T_BOX)

    # 1. Soft tabletop reflection pool underneath the wooden base
    if base_q > 0.02:
        r0, r1, c0, c1 = cv._bbox(-0.84, 0.84, -0.94, BASE_Y1 + 0.02)
        X, Y = cv.X[r0:r1, c0:c1], cv.Y[r0:r1, c0:c1]
        sl = (slice(r0, r1), slice(c0, c1))
        refl = np.exp(-(((X / 0.72) ** 2) + (((Y - (BASE_Y1 - 0.02)) / 0.055) ** 2)))
        m_r = (Y < BASE_Y1) & (refl > 0.14)
        if m_r.any():
            cv.col[sl][m_r] = np.array([0.46, 0.24, 0.34], np.float32) * (0.48 * refl[m_r] * base_q)[:, None]
            cv.tone[sl][m_r] = np.clip(0.45 * refl[m_r] * base_q, 0.15, 0.75)
            cv.char[sl][m_r] = C("o")

    # 2. Stepped Mahogany & Brushed-Brass Music-Box Base drawing smoothly bottom-to-top
    if base_q > 0.02:
        base_y_cut = BASE_Y1 + (BOX_Y0 - BASE_Y1) * base_q if base_q < 0.995 else 2.0
        r0, r1, c0, c1 = cv._bbox(-0.79, 0.79, BASE_Y1, BOX_Y0 + 0.02)
        X, Y = cv.X[r0:r1, c0:c1], cv.Y[r0:r1, c0:c1]
        sl = (slice(r0, r1), slice(c0, c1))

        u_y = (BOX_Y0 - Y) / max(BOX_Y0 - BASE_Y1, 1e-4)
        hw = np.where(u_y < 0.14, 0.725, np.where(u_y < 0.80, 0.710, 0.755))
        in_base = (u_y >= 0.0) & (u_y <= 1.0) & (np.abs(X) <= hw) & (Y <= base_y_cut)

        if in_base.any():
            nx = X / np.maximum(hw, 1e-4)
            nz = np.sqrt(np.maximum(0.0, 1.0 - np.minimum(1.0, (0.85 * nx) ** 2)))
            diff = np.clip(-0.35 * nx + 0.25 + 0.65 * nz, 0.25, 1.15)
            grain = 0.90 + 0.10 * np.sin(Y * 140.0 + 1.6 * np.sin(X * 8.0))

            is_brass = (u_y < 0.12) | ((u_y > 0.77) & (u_y < 0.86)) | (u_y > 0.94)
            in_plaque = (np.abs(X) <= 0.175) & (u_y >= 0.28) & (u_y <= 0.66)
            plaque_rim = in_plaque & ((np.abs(X) >= 0.152) | (u_y <= 0.34) | (u_y >= 0.60))

            rgb = WOOD_COL * (diff * grain)[..., None]
            rgb = np.where(is_brass[..., None], BRASS * (0.72 + 0.45 * nz)[..., None], rgb)
            rgb = np.where(in_plaque[..., None], np.array([0.82, 0.64, 0.24], np.float32) * (0.78 + 0.30 * nz)[..., None], rgb)
            rgb = np.where(plaque_rim[..., None], GOLD * 1.12, rgb)

            cv.col[sl][in_base] = np.clip(rgb[in_base], 0.0, 1.30)
            cv.tone[sl][in_base] = np.clip(0.76 + 0.32 * diff[in_base], 0.30, 1.12)
            cv.char[sl][in_base] = C("o")
            cv.glow[sl][in_base] = (is_brass | plaque_rim)[in_base]

            if base_q < 0.99:
                top_sp = in_base & (Y >= base_y_cut - 0.022)
                if top_sp.any():
                    cv.char[sl][top_sp] = C("*")
                    cv.col[sl][top_sp] = GOLD * 1.25
                    cv.tone[sl][top_sp] = -1.0
                    cv.glow[sl][top_sp] = True

        # Heart emblem & brass wind-up key pop on once base is ready
        key_sc, key_fl = pop_anim(t, T_BASE[1] - 0.12)
        if key_sc > 0.05:
            paint_heart(cv, 0.0, -0.692, 0.028 * min(key_sc, 1.15), RED_COL, min(1.0, key_sc))

            ky = -0.695
            kx_base = 0.725
            key_ang = max(0.0, t - T_DANCE[0]) * 2.4 * dance_env
            loop_ry = (0.014 + 0.044 * abs(math.cos(key_ang))) * key_sc
            cv.paint_line(kx_base, ky, kx_base + 0.065 * min(key_sc, 1.0), ky, BRASS, ch_override="=", glow=(key_fl > 0.2))
            cv.paint_ellipse(
                kx_base + 0.088 * min(key_sc, 1.05),
                ky + loop_ry * 0.62,
                0.030 * key_sc,
                loop_ry * 0.68,
                GOLD,
                0,
                spec=0.45,
                min_tone=0.88,
                glow=True,
                flash=key_fl,
            )
            cv.paint_ellipse(
                kx_base + 0.088 * min(key_sc, 1.05),
                ky - loop_ry * 0.62,
                0.030 * key_sc,
                loop_ry * 0.68,
                GOLD,
                0,
                spec=0.45,
                min_tone=0.88,
                glow=True,
                flash=key_fl,
            )

    # 3. Interior Velvet Stage Floor inside the Glass Container
    floor_q = span(t, (T_BASE[1] - 0.25, T_BASE[1] + 0.25))
    if floor_q > 0.02:
        r0, r1, c0, c1 = cv._bbox(-BOX_FX - 0.02, BOX_FX + 0.02, BOX_Y0 - 0.02, BOX_Y0_B + 0.02)
        X, Y = cv.X[r0:r1, c0:c1], cv.Y[r0:r1, c0:c1]
        sl = (slice(r0, r1), slice(c0, c1))
        u_f = (BOX_Y0_B - Y) / max(BOX_Y0_B - BOX_Y0, 1e-4)
        hw_f = BOX_BX + (BOX_FX - BOX_BX) * np.clip(u_f, 0.0, 1.0)
        in_fl = (u_f >= 0.0) & (u_f <= 1.0) & (np.abs(X) <= hw_f)
        if in_fl.any():
            spot = np.exp(-(((X / 0.48) ** 2) + (((Y - (BOX_Y0 + 0.05)) / 0.08) ** 2)))
            sh_on = span(t, (T_SHOES, T_SHOES + 0.5))
            sh_m = 1.0 - 0.56 * sh_on * np.exp(-(((X - m_x) / 0.14) ** 2 + ((Y - (BOX_Y0 + 0.045)) / 0.038) ** 2))
            sh_f = 1.0 - 0.56 * sh_on * np.exp(-(((X - f_x) / 0.14) ** 2 + ((Y - (BOX_Y0 + 0.045)) / 0.038) ** 2))
            fl_col = np.array([0.32, 0.18, 0.48], np.float32) * (0.50 + 0.62 * spot)[..., None] + GOLD * (0.18 * spot)[..., None]
            fl_lum = (0.42 + 0.45 * spot) * sh_m * sh_f * floor_q
            cv.col[sl][in_fl] = np.clip(fl_col[in_fl] * fl_lum[in_fl, None], 0.0, 1.20)
            cv.tone[sl][in_fl] = np.clip(fl_lum[in_fl], 0.25, 1.05)
            cv.char[sl][in_fl] = C("o")

    # 4. Recessed Back Glass Frame of the Display Box
    if box_q > 0.02:
        y_cur_b = BOX_Y0_B + (BOX_Y1_B - BOX_Y0_B) * box_q
        back_col = GLASS_COL * (0.36 * box_q)
        cv.paint_line(-BOX_BX, BOX_Y0_B, -BOX_BX, y_cur_b, back_col, ch_override=":")
        cv.paint_line(BOX_BX, BOX_Y0_B, BOX_BX, y_cur_b, back_col, ch_override=":")
        cv.paint_line(-BOX_BX, BOX_Y0_B, BOX_BX, BOX_Y0_B, back_col, ch_override=".")
        if box_q > 0.94:
            cv.paint_line(-BOX_BX, BOX_Y1_B, BOX_BX, BOX_Y1_B, GLASS_COL * (0.48 * box_q), ch_override="-")
        cv.paint_line(-BOX_FX, BOX_Y0, -BOX_BX, BOX_Y0_B, BRASS * (0.65 * box_q))
        cv.paint_line(BOX_FX, BOX_Y0, BOX_BX, BOX_Y0_B, BRASS * (0.65 * box_q))


def draw_glass_container_front(cv: Canvas, t):
    box_q = span(t, T_BOX)
    if box_q <= 0.02:
        return
    y_cur = BOX_Y0 + (BOX_Y1 - BOX_Y0) * box_q
    rim_flash = float(np.clip(1.0 - (t - T_BOX[1]) / 0.45, 0.0, 1.0) ** 2) if t >= T_BOX[1] else 0.0

    if box_q > 0.35:
        r0, r1, c0, c1 = cv._bbox(-BOX_FX, BOX_FX, BOX_Y0, y_cur)
        X, Y = cv.X[r0:r1, c0:c1], cv.Y[r0:r1, c0:c1]
        sl = (slice(r0, r1), slice(c0, c1))
        near_wall = (Y >= BOX_Y0 + 0.02) & (Y <= y_cur - 0.02) & (np.abs(X) <= BOX_FX - 0.01) & (np.abs(X) >= BOX_FX - 0.05)
        empty_wall = near_wall & (cv.char[sl] == 0)
        if empty_wall.any():
            cv.char[sl][empty_wall] = C(".")
            cv.col[sl][empty_wall] = GLASS_COL * (0.28 * box_q)
            cv.tone[sl][empty_wall] = -1.0

    if box_q > 0.85:
        sheen_k = float(smooth((box_q - 0.85) / 0.15)) * (0.88 + 0.25 * math.sin(t * 1.4))
        cv.paint_line(-0.65, 0.36, -0.53, 0.47, WHITE * (0.85 * sheen_k), ch_override="/", glow=True, only_empty=True)
        cv.paint_line(-0.65, 0.29, -0.58, 0.36, GLASS_COL * (0.65 * sheen_k), ch_override="/", glow=False, only_empty=True)
        cv.paint_line(0.56, -0.53, 0.65, -0.44, GLASS_COL * (0.72 * sheen_k), ch_override="/", glow=False, only_empty=True)

    edge_col = GLASS_COL * (0.92 + 0.30 * rim_flash) + WHITE * (0.35 * rim_flash)
    brass_col = GOLD * (0.88 + 0.30 * rim_flash)

    cv.paint_line(-BOX_FX, BOX_Y0, -BOX_FX, y_cur, edge_col, ch_override="|", glow=(rim_flash > 0.1))
    cv.paint_line(BOX_FX, BOX_Y0, BOX_FX, y_cur, edge_col, ch_override="|", glow=(rim_flash > 0.1))
    cv.paint_line(-BOX_FX, BOX_Y0, BOX_FX, BOX_Y0, brass_col, ch_override="=", glow=False)

    if box_q < 0.99:
        cv.paint_line(-BOX_FX, y_cur, BOX_FX, y_cur, WHITE * 1.15, ch_override="~", glow=True)
    else:
        cv.paint_line(-BOX_FX, BOX_Y1, BOX_FX, BOX_Y1, edge_col, ch_override="=", glow=(rim_flash > 0.1))
        cv.paint_line(-BOX_FX, BOX_Y1, -BOX_BX, BOX_Y1_B, edge_col * 0.92, ch_override="/")
        cv.paint_line(BOX_FX, BOX_Y1, BOX_BX, BOX_Y1_B, edge_col * 0.92, ch_override="\\")

        for cx_c, cy_c in ((-BOX_FX, BOX_Y1), (BOX_FX, BOX_Y1), (-BOX_FX, BOX_Y0), (BOX_FX, BOX_Y0)):
            rf, cf = cv.world_to_cell(cx_c, cy_c)
            ir, ic = int(round(rf)), int(round(cf))
            if 0 <= ir < cv.rows and 0 <= ic < cv.cols:
                cv.char[ir, ic] = C("+")
                cv.col[ir, ic] = GOLD * 1.18
                cv.tone[ir, ic] = -1.0
                cv.glow[ir, ic] = True


def apply_outer_silhouettes(cv: Canvas):
    rid = cv.rid
    body = rid > 0
    if not body.any():
        return
    pr = np.pad(rid, 1, constant_values=0)
    edge = np.zeros_like(body)
    gx = np.zeros(rid.shape, np.float32)
    gy = np.zeros(rid.shape, np.float32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == dy == 0:
                continue
            nb = pr[1 + dy : cv.rows + 1 + dy, 1 + dx : cv.cols + 1 + dx]
            out = body & (nb == 0)
            gx += dx * out
            gy += dy * out
            if dx == 0 or dy == 0:
                edge |= out
    if edge.any():
        cv.char[edge] = outline_letter(gx, gy)[edge]
        cv.tone[edge] = -1.0
        cv.col[edge] = np.clip(cv.col[edge] * 1.15 + np.array([0.08, 0.09, 0.14], np.float32), 0.0, 1.25)

    # Stamp bright gold/white sparks along any currently growing edges
    if cv.spark.any():
        cv.char[cv.spark] = C("*")
        cv.col[cv.spark] = GOLD * 1.32
        cv.tone[cv.spark] = -1.0
        cv.glow[cv.spark] = True
        cv.steady[cv.spark] = False


def draw_scene(cv: Canvas, t, extra_fireworks):
    cv.clear()

    env = span(t, T_DANCE)
    lift = span(t, T_LIFT_IN) * (1.0 - span(t, T_LIFT_OUT))
    lean = span(t, T_LEAN_IN) * (1.0 - span(t, T_LEAN_OUT))

    # Fixed full scale inside the crystal display box
    sc = 0.90
    ground_y = BOX_Y0 + 0.042

    # Gentle, lovable, in-place musical dance (starts cleanly once fully drawn)
    dt_dance = max(0.0, t - T_DANCE[0])
    sway_x = 0.022 * math.sin(2.1 * dt_dance) * env * (1.0 - 0.65 * lean)
    bounce = 0.018 * abs(math.sin(4.2 * dt_dance)) * env * (1.0 - 0.70 * lean)
    sep = (0.335 - 0.032 * lean) * sc

    m_x = sway_x - sep
    f_x = sway_x + sep
    oy = ground_y + (0.63 + bounce) * sc

    m_tilt = 0.022 * math.sin(2.1 * dt_dance) * env * (1.0 - lean) - 0.055 * lean
    f_tilt = 0.022 * math.sin(2.1 * dt_dance) * env * (1.0 - lean) + 0.055 * lean

    # 1. Night sky, moon & festive fireworks above the glass box
    draw_sky_and_fireworks(cv, t, extra_fireworks)

    # 2. Stepped mahogany/brass music-box base, rotating wind-up key & back glass box
    draw_music_box_back_and_base(cv, t, m_x, f_x, env)

    # 3. Mickey & Minnie progressively forming piece-by-piece, then dancing happily inside
    if t >= T_SHOES:
        step = math.sin(4.2 * dt_dance) * env * (1.0 - 0.75 * lean)
        kick = max(0.0, math.sin(4.2 * dt_dance)) * lift

        leg_q = span(t, T_LEGS)
        lower_q = span(t, T_LOWER)
        torso_q = span(t, T_TORSO)
        out_arm_q = span(t, T_OUT_ARMS)
        in_arm_q = span(t, T_IN_ARMS)

        # ===================== MICKEY (Left, rid=1) =====================
        m_hip_y = oy - 0.34 * sc
        m_sh_y = oy - 0.07 * sc
        m_l_foot = (
            m_x - (0.074 + 0.032 * kick) * sc,
            ground_y + (0.025 + max(0.0, -step) * 0.024 + 0.042 * kick) * sc,
        )
        m_r_foot = (
            m_x + 0.070 * sc,
            ground_y + (0.025 + max(0.0, step) * 0.024) * sc,
        )

        # Legs grow upward from the shoes to the shorts
        if leg_q > 0.01:
            cv.paint_bezier_tube(m_l_foot, (m_x - 0.074 * sc, oy - 0.49 * sc), (m_x - 0.060 * sc, m_hip_y), 0.030 * sc, 0.036 * sc, FUR_COL, 1, grow_u=leg_q, spark_tip=True)
            cv.paint_bezier_tube(m_r_foot, (m_x + 0.068 * sc, oy - 0.49 * sc), (m_x + 0.060 * sc, m_hip_y), 0.030 * sc, 0.036 * sc, FUR_COL, 1, grow_u=leg_q, spark_tip=True)

        # Yellow shoes pop onto the stage first
        s1_sc, s1_fl = pop_anim(t, T_SHOES)
        s2_sc, s2_fl = pop_anim(t, T_SHOES + 0.08)
        cv.paint_ellipse(m_l_foot[0] - 0.024 * sc, m_l_foot[1] - 0.024 * sc, 0.086 * sc, 0.046 * sc, YELLOW_COL, 1, angle=0.05, spec=0.42, min_tone=0.88, scale_pop=s1_sc, flash=s1_fl)
        cv.paint_ellipse(m_r_foot[0] + 0.020 * sc, m_r_foot[1] - 0.024 * sc, 0.086 * sc, 0.046 * sc, YELLOW_COL, 1, angle=-0.05, spec=0.42, min_tone=0.88, scale_pop=s2_sc, flash=s2_fl)

        # Outer waving arm grows out from shoulder, then white glove pops on
        m_wave_y = -0.04 + 0.085 * math.sin(4.2 * dt_dance + math.pi) * env + 0.12 * lift + 0.07 * lean
        m_out_hand = (m_x - 0.242 * sc, oy + m_wave_y * sc)
        if out_arm_q > 0.01:
            cv.paint_bezier_tube((m_x - 0.106 * sc, m_sh_y), (m_x - 0.185 * sc, oy - 0.12 * sc + 0.04 * lift * sc), m_out_hand, 0.032 * sc, 0.027 * sc, FUR_COL, 1, grow_u=out_arm_q, spark_tip=True)
        og1_sc, og1_fl = pop_anim(t, T_OUT_GLOVES)
        cv.paint_ellipse(m_out_hand[0], m_out_hand[1], 0.054 * sc, 0.050 * sc, WHITE, 1, spec=0.22, min_tone=0.96, scale_pop=og1_sc, flash=og1_fl)

        # Torso draws bottom-to-top
        if torso_q > 0.01:
            t_bot = oy - 0.26 * sc
            t_cut = t_bot + (0.29 * sc) * torso_q if torso_q < 0.995 else 2.0
            cv.paint_ellipse(m_x, oy - 0.12 * sc, 0.130 * sc, 0.136 * sc, FUR_COL, 1, spec=0.28, rim=0.55, min_tone=0.68, y_cut=t_cut, spark_edge=(torso_q < 0.99))

        # Crimson shorts draw bottom-to-top, then buttons pop on
        if lower_q > 0.01:
            sh_bot = oy - 0.39 * sc
            sh_cut = sh_bot + (0.25 * sc) * lower_q if lower_q < 0.995 else 2.0
            cv.paint_ellipse(m_x, oy - 0.27 * sc, 0.158 * sc, 0.118 * sc, RED_COL, 1, spec=0.32, min_tone=0.88, y_cut=sh_cut, spark_edge=(lower_q < 0.99))
        b1_sc, b1_fl = pop_anim(t, T_BUTTONS)
        b2_sc, b2_fl = pop_anim(t, T_BUTTONS + 0.08)
        cv.paint_ellipse(m_x - 0.048 * sc, oy - 0.25 * sc, 0.026 * sc, 0.038 * sc, WHITE, 1, min_tone=0.98, scale_pop=b1_sc, flash=b1_fl)
        cv.paint_ellipse(m_x + 0.048 * sc, oy - 0.25 * sc, 0.026 * sc, 0.038 * sc, WHITE, 1, min_tone=0.98, scale_pop=b2_sc, flash=b2_fl)

        # Mickey's head, ears & face
        paint_head_and_face(cv, m_x - 0.012 * lean * sc, oy + 0.172 * sc, 0.212 * sc, m_tilt, False, 1, lean, t)

        # ===================== MINNIE (Right, rid=2) =====================
        f_hip_y = oy - 0.34 * sc
        f_sh_y = oy - 0.07 * sc
        f_l_foot = (
            f_x - 0.066 * sc,
            ground_y + (0.025 + max(0.0, step) * 0.024) * sc,
        )
        f_r_foot = (
            f_x + (0.070 + 0.032 * kick + 0.040 * lean) * sc,
            ground_y + (0.025 + max(0.0, -step) * 0.024 + 0.042 * kick + 0.052 * lean) * sc,
        )

        # Legs grow upward from pink shoes
        if leg_q > 0.01:
            cv.paint_bezier_tube(f_l_foot, (f_x - 0.066 * sc, oy - 0.49 * sc), (f_x - 0.055 * sc, f_hip_y), 0.027 * sc, 0.032 * sc, FUR_COL, 2, grow_u=leg_q, spark_tip=True)
            cv.paint_bezier_tube(f_r_foot, (f_x + 0.068 * sc, oy - 0.49 * sc), (f_x + 0.055 * sc, f_hip_y), 0.027 * sc, 0.032 * sc, FUR_COL, 2, grow_u=leg_q, spark_tip=True)

        # Pink shoes & white shoe bows pop on
        s3_sc, s3_fl = pop_anim(t, T_SHOES + 0.14)
        s4_sc, s4_fl = pop_anim(t, T_SHOES + 0.22)
        cv.paint_ellipse(f_l_foot[0] - 0.018 * sc, f_l_foot[1] - 0.024 * sc, 0.078 * sc, 0.043 * sc, PINK_COL, 2, angle=0.05, spec=0.42, min_tone=0.88, scale_pop=s3_sc, flash=s3_fl)
        cv.paint_ellipse(f_r_foot[0] + 0.022 * sc, f_r_foot[1] - 0.024 * sc, 0.078 * sc, 0.043 * sc, PINK_COL, 2, angle=-0.05 + 0.10 * lean, spec=0.42, min_tone=0.88, scale_pop=s4_sc, flash=s4_fl)
        cv.paint_ellipse(f_l_foot[0] - 0.030 * sc, f_l_foot[1] + 0.014 * sc, 0.024 * sc, 0.014 * sc, WHITE, 2, min_tone=0.96, scale_pop=s3_sc, flash=s3_fl)
        cv.paint_ellipse(f_r_foot[0] + 0.036 * sc, f_r_foot[1] + 0.014 * sc, 0.024 * sc, 0.014 * sc, WHITE, 2, min_tone=0.96, scale_pop=s4_sc, flash=s4_fl)

        # Outer waving arm grows out from shoulder, then white glove pops on
        f_wave_y = -0.04 + 0.085 * math.sin(4.2 * dt_dance) * env + 0.12 * lift + 0.07 * lean
        f_out_hand = (f_x + 0.242 * sc, oy + f_wave_y * sc)
        if out_arm_q > 0.01:
            cv.paint_bezier_tube((f_x + 0.100 * sc, f_sh_y), (f_x + 0.185 * sc, oy - 0.12 * sc + 0.04 * lift * sc), f_out_hand, 0.030 * sc, 0.025 * sc, FUR_COL, 2, grow_u=out_arm_q, spark_tip=True)
        og2_sc, og2_fl = pop_anim(t, T_OUT_GLOVES + 0.06)
        cv.paint_ellipse(f_out_hand[0], f_out_hand[1], 0.052 * sc, 0.048 * sc, WHITE, 2, spec=0.22, min_tone=0.96, scale_pop=og2_sc, flash=og2_fl)

        # Bodice & flared polka-dot skirt draw bottom-to-top
        if torso_q > 0.01:
            ft_bot = oy - 0.24 * sc
            ft_cut = ft_bot + (0.27 * sc) * torso_q if torso_q < 0.995 else 2.0
            cv.paint_ellipse(f_x, oy - 0.11 * sc, 0.118 * sc, 0.126 * sc, FUR_COL, 2, spec=0.28, rim=0.55, min_tone=0.68, y_cut=ft_cut, spark_edge=(torso_q < 0.99))

        skirt_sway = 0.030 * math.sin(4.2 * dt_dance) * env
        paint_minnie_skirt(cv, f_x, oy - 0.16 * sc, sc, skirt_sway * sc, lift, 2, prog=lower_q)

        # ===================== CONNECTED CLASPED HANDS =====================
        m_in_sh = (m_x + 0.106 * sc, m_sh_y)
        f_in_sh = (f_x - 0.100 * sc, f_sh_y)
        clasp_x = 0.5 * (m_in_sh[0] + f_in_sh[0])
        clasp_y = 0.5 * (m_in_sh[1] + f_in_sh[1]) - (0.045 - 0.032 * math.sin(4.2 * dt_dance) * env - 0.24 * lift - 0.03 * lean) * sc
        drop = (-0.062 * (1.0 - lift) + 0.020 * lift) * sc

        if in_arm_q > 0.01:
            cv.paint_bezier_tube(
                m_in_sh,
                (0.5 * (m_in_sh[0] + clasp_x) - 0.02 * sc, 0.5 * (m_in_sh[1] + clasp_y) + drop),
                (clasp_x - 0.016 * sc, clasp_y),
                0.031 * sc,
                0.026 * sc,
                FUR_COL,
                3,
                grow_u=in_arm_q,
                spark_tip=True,
            )
            cv.paint_bezier_tube(
                f_in_sh,
                (0.5 * (f_in_sh[0] + clasp_x) + 0.02 * sc, 0.5 * (f_in_sh[1] + clasp_y) + drop),
                (clasp_x + 0.016 * sc, clasp_y),
                0.029 * sc,
                0.025 * sc,
                FUR_COL,
                3,
                grow_u=in_arm_q,
                spark_tip=True,
            )
        cl_sc, cl_fl = pop_anim(t, T_CLASP)
        cv.paint_ellipse(clasp_x - 0.020 * sc, clasp_y, 0.052 * sc, 0.046 * sc, WHITE, 3, spec=0.22, min_tone=0.96, scale_pop=cl_sc, flash=cl_fl)
        cv.paint_ellipse(clasp_x + 0.020 * sc, clasp_y + 0.004 * sc, 0.050 * sc, 0.044 * sc, WHITE, 3, spec=0.22, min_tone=0.96, scale_pop=cl_sc, flash=cl_fl)

        # Symmetrical pink puff sleeves pop neatly over both of Minnie's shoulders
        sl_sc, sl_fl = pop_anim(t, T_SLEEVES)
        cv.paint_ellipse(f_x - 0.104 * sc, f_sh_y + 0.008 * sc, 0.052 * sc, 0.048 * sc, PINK_COL, 2, spec=0.30, min_tone=0.88, scale_pop=sl_sc, flash=sl_fl)
        cv.paint_ellipse(f_x + 0.104 * sc, f_sh_y + 0.008 * sc, 0.052 * sc, 0.048 * sc, PINK_COL, 2, spec=0.30, min_tone=0.88, scale_pop=sl_sc, flash=sl_fl)

        # Minnie's head, ears, face & polka-dot bow
        paint_head_and_face(cv, f_x + 0.012 * lean * sc, oy + 0.162 * sc, 0.205 * sc, f_tilt, True, 2, lean, t)

        # Crisp outer silhouettes + sparkling growing-edge stars
        apply_outer_silhouettes(cv)

        # Pop starburst flares: clasped hands snapping together, Minnie's bow completing, and gentle dance sparkle
        if T_CLASP <= t < T_CLASP + 0.55:
            g = (1.0 - (t - T_CLASP) / 0.55) ** 2
            draw_rays(cv, clasp_x, clasp_y + 0.01, 2 + int(3 * g), WHITE, 1.25 * g)
        if T_BOW <= t < T_BOW + 0.60:
            g = (1.0 - (t - T_BOW) / 0.60) ** 2
            bow_y = oy + 0.162 * sc + 0.96 * 0.205 * sc
            draw_rays(cv, f_x, bow_y, 2 + int(3 * g), GOLD + (WHITE - GOLD) * g, 1.30 * g)
        if env > 0.35:
            pulse = 0.46 + 0.24 * math.sin(4.2 * dt_dance) + 0.32 * lift
            draw_rays(cv, clasp_x, clasp_y + 0.01, 2 + int(lift > 0.55), GOLD, pulse)

    # Swirling golden & rose magic dust inside the box while Mickey & Minnie are forming
    if 0.6 < t < T_DANCE[1]:
        q = (t - (BUILD_LAND - 0.95)) / 0.95
        live = np.flatnonzero((q > 0.0) & (q < 1.0))
        for idx in live:
            qi = float(q[idx])
            r = BUILD_MOTES[idx]
            far = (1.0 - qi) ** 1.35
            th = TAU * r[1] + 3.6 * ((1.0 - qi) ** 1.5)
            side_x = m_x if r[4] < 0.5 else f_x
            mx = side_x + (0.28 + 0.24 * r[2]) * far * math.cos(th)
            my = BOX_Y0 + 0.08 + 0.88 * r[0] + (r[3] - 0.5) * 0.10 * far
            if abs(mx) < BOX_FX - 0.03 and BOX_Y0 + 0.03 < my < BOX_Y1 - 0.03:
                col_m = ROSE_COL if r[4] > 0.5 else GOLD
                col_m = col_m + (WHITE - col_m) * qi
                ch_m = C("*") if qi > 0.65 else (C("+") if qi > 0.30 else C("."))
                put_particle(cv, mx, my, ch_m, col_m, (0.50 + 0.80 * qi) * float(smooth(qi / 0.15)), only_empty=True)

    # 4. Warm golden fairy dust & crisp floating hearts inside the glass container
    if t > T_CLASP:
        dust_a = float(smooth((t - T_CLASP) / 0.9))
        for i in range(len(INSIDE_DUST)):
            d = INSIDE_DUST[i]
            dy = BOX_Y0 + 0.05 + ((d[1] + t * (0.045 + 0.040 * d[2])) % (BOX_Y1 - BOX_Y0 - 0.10))
            dx = -BOX_FX + 0.06 + (2.0 * BOX_FX - 0.12) * d[0] + 0.03 * math.sin(t * 1.4 + d[3] * TAU)
            tw = 0.35 + 0.65 * (0.5 + 0.5 * math.sin(t * (2.2 + 2.0 * d[2]) + d[3] * TAU)) ** 2
            ch_d = C("*") if tw > 0.80 else (C("+") if tw > 0.52 else C("."))
            col_d = GOLD if i % 3 != 0 else ROSE_COL
            put_particle(cv, dx, dy, ch_d, col_d, tw * 0.90 * dust_a, glow=(tw > 0.72), only_empty=True)

    if t >= T_HEARTS:
        for i in range(len(HEART_RNG)):
            r = HEART_RNG[i]
            age = (t - T_HEARTS + r[0] * 4.0) % 4.0
            fade = float(smooth(age / 0.45) * (1.0 - smooth((age - 2.8) / 1.2)))
            if fade < 0.06:
                continue
            hx = sway_x + 0.075 * math.sin(1.6 * age + r[1] * TAU) + (r[1] - 0.5) * 0.16
            hy = 0.24 + 0.065 * age
            if hy < BOX_Y1 - 0.04:
                sc_h = 0.038 * (0.82 + 0.24 * r[2]) * fade * (1.0 + 0.22 * lean)
                paint_heart(cv, hx, hy, sc_h, PINK_COL if i % 2 else RED_COL, fade)

    # 5. Front Crystal Glass Container Walls, Corner Studs & Corner Reflections
    draw_glass_container_front(cv, t)


TITLE = "Mickey & Minnie Glass Music Box"
CW, CH, FONT_PX = 6, 8, 10
COLS, ROWS = 152, 132
W, H = COLS * CW, ROWS * CH
MONO = "consolas,menlo,dejavusansmono,couriernew,monospace"
TRAIL = 0.34

N_DOTS = 16
DOT0 = 95
DOT_MAX = 0.58


class Renderer:
    def __init__(self, cols=COLS, rows=ROWS, cw=CW, ch=CH, font_px=FONT_PX):
        self.cols, self.rows, self.cw, self.ch = cols, rows, cw, ch
        self.w, self.h = cols * cw, rows * ch
        self.cv = Canvas(rows, cols, cw, ch)

        font = pygame.font.SysFont(MONO, font_px, bold=True)
        atlas = []
        for code in range(32, 127):
            s = pygame.Surface((cw, ch))
            g = font.render(chr(code), True, (255, 255, 255))
            s.blit(g, ((cw - g.get_width()) // 2, (ch - g.get_height()) // 2))
            atlas.append(pygame.surfarray.array3d(s).transpose(1, 0, 2))
        for k in range(N_DOTS):
            big = pygame.Surface((cw * 4, ch * 4))
            s = math.sqrt((k + 1) / N_DOTS)
            rx, ry = DOT_MAX * cw * 4 * s, DOT_MAX * ch * 4 * 0.90 * s
            pygame.draw.ellipse(big, (255, 255, 255), (cw * 2 - rx, ch * 2 - ry, 2 * rx, 2 * ry))
            atlas.append(pygame.surfarray.array3d(pygame.transform.smoothscale(big, (cw, ch))).transpose(1, 0, 2))
        self.atlas = np.stack(atlas)

        self.art = pygame.Surface((self.w, self.h))
        self.trail = pygame.Surface((self.w, self.h))
        self.out = pygame.Surface((self.w, self.h))
        self.tint = pygame.Surface((cols, rows))
        self.mask_small = pygame.Surface((cols, rows))
        self.mask_full = pygame.Surface((self.w, self.h))
        self.moving = pygame.Surface((self.w, self.h))
        self.still = pygame.Surface((self.w, self.h))
        self.glow_src = pygame.Surface((self.w, self.h))
        self.backdrop = self._make_backdrop()
        self.last_t = None

    def _make_backdrop(self):
        xs = np.linspace(-1.0, 1.0, self.w)[:, None]
        ys = np.linspace(-1.0, 1.0, self.h)[None, :]
        aura = np.exp(-(xs * xs + (ys + 0.08) ** 2) / 0.72)
        arr = np.empty((self.w, self.h, 3), np.uint8)
        arr[:, :, 0] = np.clip(6 + 12 * aura, 0, 255)
        arr[:, :, 1] = np.clip(7 + 10 * aura, 0, 255)
        arr[:, :, 2] = np.clip(18 + 26 * aura, 0, 255)
        return pygame.surfarray.make_surface(arr)

    @staticmethod
    def blur(src, size, radius):
        small = pygame.transform.smoothscale(src, size)
        if hasattr(pygame.transform, "gaussian_blur"):
            small = pygame.transform.gaussian_blur(small, max(1, radius))
        return small

    def selective_glow(self, col, glow_mask):
        if not glow_mask.any():
            return
        w, h = self.w, self.h
        self.tinted(col * glow_mask[..., None], self.glow_src)
        tight = self.blur(self.glow_src, (w // 5, h // 5), 1)
        wide = self.blur(tight, (w // 10, h // 10), 2)
        for layer, amount in ((tight, 0.72), (wide, 0.42)):
            layer = pygame.transform.smoothscale(layer, (w, h))
            layer.fill((int(255 * amount),) * 3, special_flags=pygame.BLEND_MULT)
            self.out.blit(layer, (0, 0), special_flags=pygame.BLEND_ADD)

    def tinted(self, col, into):
        pygame.surfarray.blit_array(self.tint, (np.clip(col, 0.0, 1.0) * 255).astype(np.uint8).transpose(1, 0, 2))
        pygame.transform.scale(self.tint, (self.w, self.h), into)
        into.blit(self.art, (0, 0), special_flags=pygame.BLEND_MULT)
        return into

    def draw(self, t, extra_fireworks):
        w, h = self.w, self.h
        draw_scene(self.cv, t, extra_fireworks)
        char, col, tone, steady, glow_m = self.cv.char, self.cv.col, self.cv.tone, self.cv.steady, self.cv.glow

        dot = (tone >= 0.0) & (char > 0)
        k = np.clip((tone / 1.15 * N_DOTS).astype(int), 0, N_DOTS - 1)
        glyphs = np.where(dot, DOT0 + k, char)

        pygame.surfarray.blit_array(self.art, self.atlas[glyphs].transpose(1, 3, 0, 2, 4).reshape(w, h, 3))

        if self.last_t is None or t < self.last_t:
            self.trail.fill((0, 0, 0))
        self.last_t = t

        self.trail.fill((int(TRAIL * 255),) * 3, special_flags=pygame.BLEND_MULT)
        self.trail.blit(self.tinted(col * (~steady)[..., None], self.moving), (0, 0), special_flags=pygame.BLEND_MAX)

        self.out.blit(self.backdrop, (0, 0))
        self.out.blit(self.trail, (0, 0), special_flags=pygame.BLEND_ADD)

        # Mask occupied solid cells to black so dark eyes/noses stay deep velvety black
        occ_steady = steady & (char > 0)
        inv = np.where(occ_steady[..., None], np.uint8(0), np.uint8(255))
        pygame.surfarray.blit_array(self.mask_small, np.repeat(inv, 3, axis=2).transpose(1, 0, 2))
        pygame.transform.scale(self.mask_small, (w, h), self.mask_full)
        self.out.blit(self.mask_full, (0, 0), special_flags=pygame.BLEND_MULT)
        self.out.blit(self.tinted(col * occ_steady[..., None], self.still), (0, 0), special_flags=pygame.BLEND_ADD)

        self.selective_glow(col, glow_m)
        return self.out


def window_size():
    info = pygame.display.Info()
    k = 1.0
    if info.current_w > 0 and info.current_h > 0:
        k = min(1.0, 0.88 * info.current_h / H, 0.95 * info.current_w / W)
    return int(W * k), int(H * k)


def main():
    pygame.init()
    size = window_size()
    window = pygame.display.set_mode(size)
    pygame.display.set_caption(TITLE)
    renderer, clock = Renderer(), pygame.time.Clock()
    t, paused = 0.0, False
    extra_fireworks = []
    extra_seed = 40
    screen = renderer.draw(t, extra_fireworks)

    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                pygame.quit()
                return 0
            if e.type == pygame.KEYDOWN:
                if e.key == pygame.K_SPACE:
                    paused = not paused
                elif e.key == pygame.K_r:
                    t = 0.0
                    extra_fireworks.clear()
                elif e.key == pygame.K_f:
                    rng = np.random.default_rng(extra_seed)
                    extra_seed += 1
                    bx = float(rng.uniform(-0.62, 0.62))
                    by = float(rng.uniform(0.76, 0.86))
                    style = "heart" if extra_seed % 2 == 0 else "radial"
                    extra_fireworks.append(make_firework(t + 0.72, bx, by, style, extra_seed))
                elif e.key == pygame.K_s:
                    pygame.image.save(screen, str(Path(__file__).with_name(f"mickey_minnie_box_{int(time.time())}.png")))
        dt = clock.tick(30) / 1000.0
        if not paused:
            t += min(dt, 1.0 / 15.0)
            if t > LOOP:
                t = 0.0
                extra_fireworks.clear()
            extra_fireworks = [fw for fw in extra_fireworks if t < fw[0] + 2.2]
            screen = renderer.draw(t, extra_fireworks)
        window.blit(screen if size == (W, H) else pygame.transform.smoothscale(screen, size), (0, 0))
        pygame.display.flip()


if __name__ == "__main__":
    sys.exit(main())