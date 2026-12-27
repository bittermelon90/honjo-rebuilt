"""Small BC1/BC3 (DXT1/DXT5) DDS writer in numpy, with full mip chains. 2026-12-23

Mips are averaged in linear light. Alpha textures are averaged premultiplied and their alpha is
rescaled per level, so leaves and grass do not thin out with distance (coverage-preserving mips).
"""
import struct
from pathlib import Path
import numpy as np


def _blocks(a):
    h, w, c = a.shape
    if h % 4 or w % 4:
        a = np.pad(a, ((0, -h % 4), (0, -w % 4), (0, 0)), mode='edge'); h, w, c = a.shape
    return a.reshape(h // 4, 4, w // 4, 4, c).swapaxes(1, 2).reshape(-1, 16, c)


_LEVELS = [np.array([(v << 3 | v >> 2) for v in range(32)], np.float32), np.array([(v << 2 | v >> 4) for v in range(64)], np.float32)]
_RNG = np.random.default_rng(565)


def _fit(x, w, mean_weight, soft):
    """Best quantised end points per channel for given weights w. The block mean counts extra: independent rounding of
    red, green and blue otherwise tints smooth greys in large red/green/blue blotches (seen on the road, 2026-12-24)."""
    v = 1 - w; Sw, Sv, Sww, Svv, Swv = w.sum(1), v.sum(1), (w * w).sum(1), (v * v).sum(1), (w * v).sum(1); det = Sww * Svv - Swv ** 2; ok = det > .05; inv = np.where(ok, 1 / np.maximum(det, .05), 0); q = np.empty((len(x), 2, 3), np.int64); cost = np.zeros(len(x), np.float32)
    for c in range(3):
        T = _LEVELS[c == 1]; n = len(T) - 1; y = x[..., c] + soft[:, None] * _RNG.uniform(-1, 1, (len(x), 1)).astype(np.float32) * (255 / n / 6); Sx, Sxw, Sxv, Sxx = y.sum(1), (y * w).sum(1), (y * v).sum(1), (y * y).sum(1); mean = Sx / 16
        A = np.where(ok, (Sxw * Svv - Sxv * Swv) * inv, mean); B = np.where(ok, (Sxv * Sww - Sxw * Swv) * inv, mean); ia, ib = np.rint(np.clip(A, 0, 255) * n / 255).astype(np.int64), np.rint(np.clip(B, 0, 255) * n / 255).astype(np.int64); best = np.full(len(x), np.inf, np.float32)
        for da in (0, -1, 1, -2, 2):
            for db in (0, -1, 1, -2, 2):
                qa, qb = np.clip(ia + da, 0, n), np.clip(ib + db, 0, n); a, b = T[qa], T[qb]; e = a * a * Sww + b * b * Svv + 2 * a * b * Swv - 2 * a * Sxw - 2 * b * Sxv + Sxx + mean_weight * 16 * ((a * Sw + b * Sv) / 16 - mean) ** 2 + .02 * (a - b) ** 2 * ~ok
                m = e < best; best[m] = e[m]; q[m, 0, c], q[m, 1, c] = qa[m], qb[m]
        cost += best
    return q, cost


def _bc1_chunk(x, dither=False):
    x = x.astype(np.float32); m = x.mean(1); d = x - m[:, None]
    cov = np.einsum('nij,nik->njk', d, d); v = cov[np.arange(len(x)), cov.diagonal(axis1=1, axis2=2).argmax(1)] + 1e-3
    for _ in range(4):
        v = np.einsum('njk,nk->nj', cov, v); v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6)
    t = (d * v[:, None]).sum(-1); lo, hi = t.min(1), t.max(1); w = np.clip(np.rint((t - lo[:, None]) / np.maximum(hi - lo, 1e-3)[:, None] * 3), 0, 3) / 3; w[hi - lo < .5] = 2 / 3; soft = (hi - lo < 14).astype(np.float32) * float(dither)
    q, cost = _fit(x, w, 6., soft); i = np.nonzero(hi - lo < 14)[0]
    if len(i):                                            # nearly flat blocks: one shared mixed colour may be closer
        f = np.full((len(i), 16), 2 / 3, np.float32); q2, c2 = _fit(x[i], f, 6., soft[i]); j = c2 < cost[i]; q[i[j]] = q2[j]; w[i[j]] = 2 / 3
    c = [(q[:, k, 0] << 11 | q[:, k, 1] << 5 | q[:, k, 2]).astype(np.uint16) for k in (0, 1)]; swap = c[0] < c[1]; q0, q1 = np.where(swap, c[1], c[0]), np.where(swap, c[0], c[1]); w = np.where(swap[:, None], 1 - w, w)
    k = np.rint(w * 3).astype(np.int64); idx = np.array([1, 3, 2, 0], np.uint32)[k]; idx[q0 == q1] = 0
    out = np.zeros(len(x), dtype=[('a', '<u2'), ('b', '<u2'), ('i', '<u4')]); out['a'], out['b'] = q0, q1
    out['i'] = (idx << (2 * np.arange(16, dtype=np.uint32))).sum(1, dtype=np.uint32)
    return out


def _bc3_alpha(a):
    a = a.astype(np.float32); hi, lo = np.rint(a.max(1)), np.rint(a.min(1)); r = np.clip(np.rint((a - lo[:, None]) / np.maximum(hi - lo, 1)[:, None] * 7), 0, 7).astype(np.uint64)
    idx = np.where(r == 7, 0, np.where(r == 0, 1, 8 - r)).astype(np.uint64); idx[hi == lo] = 0
    bits = (idx << (3 * np.arange(16, dtype=np.uint64))).sum(1, dtype=np.uint64)
    out = np.zeros((len(a), 8), np.uint8); out[:, 0], out[:, 1] = hi, lo; out[:, 2:] = bits.astype('<u8').view(np.uint8).reshape(-1, 8)[:, :6]
    return out


def _encode(im, alpha, dither=False):
    b = _blocks(im); parts = []
    for i in range(0, len(b), 131072):
        c = b[i:i + 131072]; col = _bc1_chunk(c[..., :3], dither)
        parts.append(np.hstack((_bc3_alpha(c[..., 3]), col.view(np.uint8).reshape(-1, 8))).tobytes() if alpha else col.tobytes())
    return b''.join(parts)


def _half(a):
    h, w = a.shape[:2]; a = a[:h - h % 2 or 1, :w - w % 2 or 1]; h, w = a.shape[:2]
    if h > 1: a = (a[0::2] + a[1::2]) / 2
    if w > 1: a = (a[:, 0::2] + a[:, 1::2]) / 2
    return a


def write(path, image, coverage_ref=None, linear=True):
    """image: uint8 HxWx3 (BC1) or HxWx4 (BC3). coverage_ref: alpha value whose coverage each mip keeps.
    linear=False keeps plain averages (masks, normal maps)."""
    im = np.asarray(image).astype(np.float32); alpha = im.shape[2] == 4; f = im.copy(); g = 2.0 if linear else 1.0
    f[..., :3] = (f[..., :3] / 255) ** g
    leafy = alpha and coverage_ref is not None
    if leafy:
        f[..., 3] /= 255; f[..., :3] *= f[..., 3:]; full = float((f[..., 3] > coverage_ref).mean())
    elif alpha: f[..., 3] /= 255
    data, level, last = [], 0, im[..., :3].reshape(-1, 3).mean(0)
    while True:
        if leafy:
            a = f[..., 3]; rgb = np.where(a[..., None] > 1e-3, f[..., :3] / np.maximum(a, 1e-3)[..., None], (last / 255) ** g); s = 1.0
            if level:
                lo, hi = .5, 4.0
                for _ in range(12):
                    s = (lo + hi) / 2
                    if (a * s > coverage_ref).mean() < full: lo = s
                    else: hi = s
                s = min(max(s, 1.0), 2.2)
            out = np.dstack((rgb ** (1 / g) * 255, np.clip(a * s, 0, 1) * 255))
        else:
            out = f.copy(); out[..., :3] = f[..., :3] ** (1 / g) * 255
            if alpha: out[..., 3] *= 255
        data.append(_encode(np.clip(out, 0, 255), alpha, linear and not alpha))
        if max(f.shape[:2]) == 1: break
        f = _half(f); level += 1
    h, w = im.shape[:2]; bs = 16 if alpha else 8
    head = struct.pack('<4s7I44x', b'DDS ', 124, 0xA1007, h, w, max(1, (w + 3) // 4) * max(1, (h + 3) // 4) * bs, 0, len(data))
    head += struct.pack('<2I4s5I', 32, 4, b'DXT5' if alpha else b'DXT1', 0, 0, 0, 0, 0) + struct.pack('<5I', 0x401008, 0, 0, 0, 0)
    assert len(head) == 128
    Path(path).write_bytes(head + b''.join(data))
    return len(data)


def bleed(rgba, passes=24):
    """Spread leaf colours into the transparent area so filtering never pulls in black."""
    from scipy.ndimage import distance_transform_edt
    a = np.asarray(rgba).copy(); solid = a[..., 3] > 40
    if solid.all() or not solid.any(): return a
    i = distance_transform_edt(~solid, return_distances=False, return_indices=True); a[..., :3] = a[i[0], i[1], :3]
    return a
