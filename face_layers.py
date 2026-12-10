"""Face layers: splits a character image into a layered PSD.

Layers (bottom to top):
  Original (hidden)   the untouched image, for reference / manual touch-ups
  Character           the character with a blank face (eyes, brows and mouth painted over with skin)
  Mouth, Eye L/R, Brow L/R
                      each facial part on its own layer with soft, clean edges, so it can be moved,
                      scaled or swapped for the same part of another expression

How it works:
1. MediaPipe face landmarks give the rough position of eyes, brows and mouth.
2. A smooth skin colour field is estimated from the face around them.
3. Each part is cut out where the image clearly differs from the skin (outlines are closed and
   filled, so eye whites and lips are included); edge pixels are unmixed from the skin colour.
4. The parts are painted over on the Character layer by filling them in from the surrounding skin.
"""
import os
import urllib.request

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.spatial import ConvexHull

MODEL_URL = ('https://storage.googleapis.com/mediapipe-models/face_landmarker/'
             'face_landmarker/float16/latest/face_landmarker.task')
MODEL_PATH = os.path.join(os.path.expanduser('~'), '.transparentize', 'face_landmarker.task')

# MediaPipe face mesh indices
PARTS = {
    'Brow R': [46, 53, 52, 65, 55, 70, 63, 105, 66, 107],
    'Brow L': [276, 283, 282, 295, 285, 300, 293, 334, 296, 336],
    'Eye R': [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246],
    'Eye L': [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466],
    'Mouth': [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185],
}
OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152,
        148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
# search radius around each part's landmarks, relative to face width (drawn faces have bigger
# eyes and brows than the landmark model expects)
REACH = {'Brow R': 0.07, 'Brow L': 0.07, 'Eye R': 0.15, 'Eye L': 0.15, 'Mouth': 0.08}
# layer order in the PSD (bottom to top)
ORDER = ['Mouth', 'Eye R', 'Eye L', 'Brow R', 'Brow L']

# landmarks on plain skin (cheeks, forehead, nose bridge, chin) -> skin colour reference (median,
# so blush or a shadow on some of them doesn't matter)
SKIN_SPOTS = [50, 280, 101, 330, 205, 425, 117, 346, 151, 6, 199, 175]
SKIN_HUE = 0.15  # max. chromaticity distance to the cheek colour that still counts as skin

LO, HI = 16, 42   # difference to skin: <=LO is skin, >=HI is surely part of a feature

_landmarker = None


def get_landmarker(log=print):
    """Loads the face landmark model (downloaded once on first use, approx. 4 MB)."""
    global _landmarker
    if _landmarker is None:
        if not os.path.isfile(MODEL_PATH):
            log('Downloading face model (approx. 4 MB, only once) …')
            os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
            tmp = MODEL_PATH + '.part'
            urllib.request.urlretrieve(MODEL_URL, tmp)
            os.replace(tmp, MODEL_PATH)
        from mediapipe.tasks.python import BaseOptions, vision
        opts = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=MODEL_PATH), num_faces=1,
            min_face_detection_confidence=0.3, min_face_presence_confidence=0.3)
        _landmarker = vision.FaceLandmarker.create_from_options(opts)
    return _landmarker


# ---------------------------------------------------------------- landmarks

def _detect(lm, img):
    import mediapipe as mp
    a = np.ascontiguousarray(np.asarray(img.convert('RGB')))
    r = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=a))
    if not r.face_landmarks:
        return None
    return np.array([(p.x, p.y) for p in r.face_landmarks[0]], np.float64)


def _square(rgb, x, y, t, size):
    """Square crop (padded with white outside the image), resized to size x size."""
    canvas = Image.new('RGB', (t, t), (255, 255, 255))
    canvas.paste(rgb.crop((max(0, x), max(0, y), min(rgb.width, x + t), min(rgb.height, y + t))),
                 (max(0, -x), max(0, -y)))
    return canvas.resize((size, size), Image.LANCZOS)


def find_landmarks(rgb, lm):
    """Finds the face and returns its landmarks in image pixels (N x 2), or None."""
    W, H = rgb.size
    found = None
    for frac in (1.0, 0.5, 0.33, 0.22):
        t = int(min(W, H) * frac)
        step = max(1, t // 2)
        for y in range(0, max(1, H - t + 1), step):
            for x in range(0, max(1, W - t + 1), step):
                p = _detect(lm, _square(rgb, x, y, t, 512))
                if p is not None:
                    found = p * t + (x, y)
                    break
            if found is not None:
                break
        if found is not None:
            break
    if found is None:
        return None
    # refine on a tight crop around the face
    for _ in range(2):
        lo, hi = found.min(0), found.max(0)
        t = int(max(hi - lo) * 2.0)
        c = (lo + hi) / 2
        x, y = int(c[0] - t / 2), int(c[1] - t / 2)
        p = _detect(lm, _square(rgb, x, y, t, 768))
        if p is None:
            break
        found = p * t + (x, y)
    return found


# ---------------------------------------------------------------- helpers

def _poly_mask(shape, pts):
    """Filled convex hull of pts (already in crop coordinates)."""
    hull = pts[ConvexHull(pts).vertices]
    m = Image.new('L', (shape[1], shape[0]), 0)
    ImageDraw.Draw(m).polygon([tuple(p) for p in hull], fill=1)
    return np.asarray(m, bool)


def pull_push(V, Wt):
    """Fills gaps: V (H,W,C) known where weight Wt (H,W) > 0, smooth interpolation elsewhere."""
    levels = [(V * Wt[..., None], Wt.copy())]
    while min(levels[-1][1].shape) > 2:
        vw, w = levels[-1]
        h2, w2 = (w.shape[0] + 1) // 2, (w.shape[1] + 1) // 2
        pv = np.zeros((h2 * 2, w2 * 2, V.shape[2]), np.float32)
        pw = np.zeros((h2 * 2, w2 * 2), np.float32)
        pv[:vw.shape[0], :vw.shape[1]] = vw
        pw[:w.shape[0], :w.shape[1]] = w
        vw2 = pv.reshape(h2, 2, w2, 2, -1).sum((1, 3))
        w2_ = pw.reshape(h2, 2, w2, 2).sum((1, 3))
        levels.append((vw2, w2_))
    vw, w = levels[-1]
    est = vw / np.maximum(w, 1e-6)[..., None]
    for vw, w in reversed(levels[:-1]):
        up = ndimage.zoom(est, (w.shape[0] / est.shape[0], w.shape[1] / est.shape[1], 1), order=1)
        up = up[:w.shape[0], :w.shape[1]]
        k = np.minimum(w, 1.0)[..., None]
        est = (vw / np.maximum(w, 1e-6)[..., None]) * k + up * (1 - k)
    return est.astype(np.float32)


def skin_field(I, sample, F):
    """Smooth estimate of the bare skin colour everywhere in the crop, from the pixels in sample.
    Outliers (outlines, freckles, hair strands, nostrils) are dropped step by step.
    Computed at a reduced size (face approx. 300 px) - it is smooth anyway."""
    s = min(1.0, 300.0 / F)
    h, w = sample.shape
    hs, ws = max(1, round(h * s)), max(1, round(w * s))
    Is = np.dstack([np.asarray(Image.fromarray(I[..., c]).resize((ws, hs), Image.BOX)) for c in range(3)])
    ws_ = np.asarray(Image.fromarray(sample.astype(np.float32)).resize((ws, hs), Image.BOX)) > 0.9
    Fs = F * s
    fallback = np.median(Is[ws_], 0) if ws_.any() else Is.reshape(-1, 3).mean(0)

    def smooth(mask, sigma):
        # normalized convolution: local weighted mean of the samples (many samples per estimate,
        # so a few bad ones can't dominate); far from any sample it falls back to the median skin
        w = mask.astype(np.float32)
        num = ndimage.gaussian_filter(Is * w[..., None], (sigma, sigma, 0))
        den = ndimage.gaussian_filter(w, sigma)[..., None]
        k = np.clip(den * 20, 0, 1)
        return num / np.maximum(den, 1e-6) * k + fallback * (1 - k)

    for sigma, tol in ((0.08, 60), (0.05, 40), (0.035, 30), (0.025, 24), (0.02, 22)):
        Sf = smooth(ws_, Fs * sigma)
        ws_ &= _diff(Is, Sf) < tol
    Sf = smooth(ws_, Fs * 0.015)
    return np.dstack([np.asarray(Image.fromarray(Sf[..., c]).resize((w, h), Image.BILINEAR))
                      for c in range(3)]).astype(np.float32)


def _diff(I, S):
    """Perceptual-ish difference between image and skin: brightness counts fully, hue a bit less
    (so blush and soft shading stay skin)."""
    li = I @ np.float32([0.3, 0.59, 0.11])
    ls = S @ np.float32([0.3, 0.59, 0.11])
    ci = I - li[..., None]
    cs = S - ls[..., None]
    return np.sqrt((li - ls) ** 2 + 0.35 * ((ci - cs) ** 2).sum(-1))


def _disk(r):
    r = max(1, int(round(r)))
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return x * x + y * y <= r * r


# ---------------------------------------------------------------- main

def _prune_strands(m, reg, hair, use_rim=True):
    """Cuts hair strands off a brow: thin lines that run out of the brow's search region.
    (A brow stroke is thick in its middle; a crossing strand stays thin all the way out.)"""
    if not m.any():
        return m
    edt = ndimage.distance_transform_edt(m)
    t = float(np.percentile(edt[edt > 0], 95))          # half thickness of the brow body
    if t < 2:
        return m
    # local stroke thickness: the largest inscribed radius nearby
    local = ndimage.grey_dilation(edt, footprint=_disk(t * 0.7))
    thin = m & (local < t * 0.5)
    border = ndimage.binary_dilation(hair, iterations=max(3, int(t)) if use_rim else 3)
    if use_rim:
        border |= reg & ~ndimage.binary_erosion(reg, iterations=3)
    tl, _ = ndimage.label(thin, structure=np.ones((3, 3)))
    out = np.unique(tl[thin & border])
    return m & ~np.isin(tl, out[out > 0])


def _part_alpha(I, S, solid, strong, reg, F):
    """Alpha and colour of a part. Inside it is opaque; at its edge each pixel is unmixed into
    'part colour' (from the nearest sure part pixel) and 'skin colour' S, so no skin fringe stays
    on the layer and no dark rim stays on the face."""
    sure = (solid & strong) | ndimage.binary_erosion(solid, iterations=2)
    if not sure.any():
        sure = solid
    zone = (ndimage.binary_dilation(solid, iterations=2) & reg) | solid
    edge = zone & ~sure
    _, (iy, ix) = ndimage.distance_transform_edt(~sure, return_indices=True)
    ey, ex = np.nonzero(edge)
    Fc = I[iy[ey, ex], ix[ey, ex]]
    Sk = S[ey, ex]
    v = Fc - Sk
    u = I[ey, ex] - Sk
    vv = (v * v).sum(1)
    proj = np.clip((u * v).sum(1) / np.maximum(vv, 1), 0, 1)
    proj = np.where(vv > 25 ** 2, proj, solid[ey, ex].astype(np.float32))
    a = sure.astype(np.float32)
    a[ey, ex] = proj
    a[a < 0.04] = 0
    C = I.copy()
    C[ey, ex] = Fc
    return a, C


def split_face(rgba, lm, log=print):
    """Splits an RGBA image into a blank-face character and facial part layers.

    Returns (character RGBA, [(name, RGBA crop, left, top), ...]) or None if no face was found.
    """
    rgba = rgba.convert('RGBA')
    full = np.asarray(rgba, np.float32)
    alpha = full[..., 3] / 255.0
    rgb_white = Image.fromarray((full[..., :3] * alpha[..., None] + 255 * (1 - alpha[..., None]))
                                .round().astype(np.uint8))
    P = find_landmarks(rgb_white, lm)
    if P is None:
        return None

    # work on a crop around the face
    oval = P[OVAL]
    F = float(max(np.ptp(oval[:, 0]), np.ptp(oval[:, 1])))   # face size in px
    lo = np.floor(oval.min(0) - 0.15 * F).astype(int)
    hi = np.ceil(oval.max(0) + 0.15 * F).astype(int)
    x0, y0 = max(0, lo[0]), max(0, lo[1])
    x1, y1 = min(rgba.width, hi[0]), min(rgba.height, hi[1])
    I = full[y0:y1, x0:x1, :3].copy()
    A = alpha[y0:y1, x0:x1]
    shape = I.shape[:2]
    P = P - (x0, y0)

    face = ndimage.binary_dilation(_poly_mask(shape, P[OVAL]), structure=_disk(F * 0.05)) & (A > 0.98)

    # skin: same hue as the face's plain areas (independent of shading), not too dark
    # -> excludes hair, hats, eye whites, dark outlines
    r = max(2, int(F * 0.01))
    ref = np.median(np.stack([np.median(I[max(0, int(y) - r):int(y) + r + 1, max(0, int(x) - r):int(x) + r + 1]
                                        .reshape(-1, 3), 0) for x, y in P[SKIN_SPOTS]]), 0)
    chroma = I / np.maximum(I.sum(-1, keepdims=True), 1)
    hue_d = np.abs(chroma - ref / max(ref.sum(), 1)).sum(-1)
    skin = ((hue_d < SKIN_HUE)
            & (I.mean(-1) > 0.5 * ref.mean()) & (A > 0.98))

    # per part: core (landmark hull) and search region; overlapping regions go to the nearest core.
    # Drawn brows usually sit higher than the landmark model expects: extend them upwards.
    # Eyes win the space between eye and brow: for splitting the space, brows count from a bit higher
    # up, and the eyes are cut out first.
    names = list(PARTS)
    cores = {n: _poly_mask(shape, P[PARTS[n]]) for n in names}
    split = dict(cores)
    for side in 'RL':
        v = P[PARTS['Brow ' + side]].mean(0) - P[PARTS['Eye ' + side]].mean(0)
        pts = P[PARTS['Brow ' + side]]
        cores['Brow ' + side] = _poly_mask(shape, np.concatenate([pts, pts + 1.4 * v]))
        split['Brow ' + side] = _poly_mask(shape, np.concatenate([pts + 0.5 * v, pts + 0.9 * v]))
    dists = np.stack([ndimage.distance_transform_edt(~cores[n]) for n in names])
    owner = np.stack([ndimage.distance_transform_edt(~split[n]) for n in names]).argmin(0)
    regions = {n: (dists[i] <= REACH[n] * F) & (owner == i) & (A > 0.5) for i, n in enumerate(names)}
    # eyes are cut out first and claim what they take; towards the brows they may reach past the
    # split line (drawn eyes are often much bigger than the landmark model's)
    brow_idx = [i for i, n in enumerate(names) if n.startswith('Brow')]
    for i, n in enumerate(names):
        if n.startswith('Eye'):
            regions[n] |= (dists[i] <= REACH[n] * F) & np.isin(owner, brow_idx) & (A > 0.5)
    any_region = np.any([regions[n] for n in names], 0)
    del dists, owner, split

    # smooth skin field (what the face looks like without eyes, brows and mouth)
    bright = skin & (I.mean(-1) > 0.7 * ref.mean())
    # (inside the eye and brow regions only bright skin counts - irises can be skin-coloured)
    S = skin_field(I, face & skin & ~regions['Mouth'] & (~any_region | bright), F)

    D = _diff(I, S)
    soft = np.clip((D - LO) / (HI - LO), 0, 1).astype(np.float32)
    strong = D >= HI

    # strokes that run on outside the parts' regions (hair strands, hat brim) only count close to
    # the landmarks
    # (grown from outside a short way into the regions, so a strand touching lashes doesn't take
    # the whole eye with it)
    hairy = strong & ~ndimage.binary_dilation(any_region, structure=_disk(F * 0.02))
    step = 2 if hairy.size > 4e6 else 1   # bigger steps on very large faces (speed)
    for _ in range(max(1, int(F * 0.045 / step))):
        hairy = ndimage.binary_dilation(hairy, iterations=step) & strong
    # thick dark masses (hair, hat brim) - brows are thin strokes, so these never belong to a brow
    rm = F * 0.035
    mass = ndimage.distance_transform_edt(~(ndimage.distance_transform_edt(strong) > rm)) <= rm + 1
    lum = np.float32([0.3, 0.59, 0.11])
    darker = I @ lum < S @ lum - 12
    lighter = I @ lum > S @ lum + 8
    plain_skin = skin & ~darker          # skin-coloured and not a dark stroke

    def mostly_not_skin_holes(m, skinlike=None):
        """The holes of m (areas its outline encloses) that are mostly not plain skin."""
        if skinlike is None:
            skinlike = plain_skin & (D < HI)
        holes = ndimage.binary_fill_holes(m) & ~m
        hl, hk = ndimage.label(holes)
        if not hk:
            return holes
        idx = np.arange(1, hk + 1)
        frac = ndimage.mean(skinlike, hl, idx)
        size = ndimage.sum(np.ones(shape), hl, idx)
        ok = idx[(frac < 0.5) | (size <= small_hole)]
        return np.isin(hl, ok)

    strong0 = strong & ~skin
    # thick dark masses that are hair (connected to strokes outside the parts); a pupil is a
    # thick dark mass too, but stands alone
    sd = strong & darker
    dmass = ndimage.distance_transform_edt(~(ndimage.distance_transform_edt(sd) > rm)) <= rm + 1
    del sd
    ml, mk = ndimage.label(dmass)
    hair_mass = np.isin(ml, np.unique(ml[dmass & hairy & ~ndimage.binary_dilation(any_region,
                                                                              structure=_disk(F * 0.02))]))
    hair_mass &= ml > 0
    del ml

    def strong_dark_line(m):
        return strong0 & m

    total = np.zeros(shape, np.float32)
    parts = []
    small_hole = np.pi * (F * 0.008) ** 2
    claimed = np.zeros(shape, bool)
    for n in ['Eye R', 'Eye L', 'Mouth', 'Brow R', 'Brow L']:
        reg = regions[n] & ~claimed
        # (drawn eyes can be much bigger than the landmark model's eyes)
        near = ndimage.binary_dilation(cores[n], structure=_disk(F * (0.07 if n.startswith('Eye') else 0.035)))
        if n.startswith('Eye'):
            # eyes: lashes, outlines, iris, eye white - not hair coming in from outside, not
            # shaded lid skin (skin-coloured pixels only count when really dark)
            very_dark = I @ lum < S @ lum - 45
            # the outline: dark strokes only (light hair strands crossing the eye are not part of it;
            # the eye white comes in as what the outline encloses)
            m = strong & reg & (~hairy | near) & darker & (~skin | very_dark)
            # light non-skin areas (eye white) too, unless they run out of the region (hair strands)
            sat = (I.max(-1) - I.min(-1)) / np.maximum(I.max(-1), 1)
            light = (D >= LO) & reg & (~hairy | near) & ~darker & ~skin & (sat < 0.22)   # whitish, not skin
            ll, lk = ndimage.label(light)
            if lk:
                rim_reg = reg & ~ndimage.binary_erosion(reg, iterations=3)
                out = np.unique(ll[light & rim_reg])
                m |= light & ~np.isin(ll, out[out > 0])
        else:
            m = strong & reg & (~hairy | near)
        if n == 'Mouth':
            # lips can be close to skin colour: grow a short way into weaker, darker differences
            weak = (D >= (LO + HI) / 2) & reg & darker
            for _ in range(max(1, int(F * 0.02))):
                m = m | (ndimage.binary_dilation(m) & weak)
        if n.startswith('Brow'):
            # brows are dark strokes (not light hair, not a hat brim)
            m &= darker & ~bright & ~mass
            m |= mostly_not_skin_holes(m) & reg
            m = _prune_strands(m, reg, mass | (hairy & ~m))
        else:
            # eyes and mouth: what the outline encloses belongs to them (eye white, iris, teeth,
            # lips) unless it is plain skin (lids, skin between lashes). The outline is closed
            # first only to find those areas; the skin in the closing gaps stays on the face.
            closed = ndimage.binary_closing(m, structure=_disk(F * 0.006)) & reg
            # (for eyes shaded lid skin counts as skin too)
            m = m | (mostly_not_skin_holes(closed, skin if n.startswith('Eye') else None) & reg)
            if n.startswith('Eye'):
                # a hole can join the eye white with a wedge of skin: the skin stays on the face
                m &= ~hair_mass & ~(skin & ~darker & ~strong_dark_line(m))
                # light parts of an eye are whitish (eye white, highlights) - light warm pixels are skin
                # (outside the eye's landmark outline; inside it a shaded eye white can look the same)
                inner = ndimage.binary_dilation(cores[n], structure=_disk(F * 0.01))
                m &= ~(~darker & (sat >= 0.22) & ~inner)
                # thin lines coming from the hair are hair outlines, not lashes
                m = _prune_strands(m, reg, hair_mass | (hairy & ~m), use_rim=False)
                hl, hk = ndimage.label(ndimage.binary_fill_holes(m) & ~m)
                if hk:
                    hs = ndimage.sum(np.ones(shape), hl, np.arange(1, hk + 1))
                    m |= np.isin(hl, np.nonzero(hs <= small_hole)[0] + 1)
            if n == 'Mouth':
                m &= ~(skin & lighter)       # light skin rims around the lips stay on the face
                # light pixels along the outside of the lips (rim light) stay on the face too;
                # teeth and the inside of the mouth are not affected
                rim = m & ~ndimage.binary_erosion(m, structure=_disk(max(2, F * 0.012)))
                m &= ~(rim & (lighter | ~darker & ~(D >= HI)))
                # even out the ragged outer edge of the lips
                m = ndimage.binary_opening(m, structure=_disk(max(1, F * 0.004)))
                m = ndimage.binary_closing(m, structure=_disk(max(1, F * 0.004))) & reg
                m |= mostly_not_skin_holes(m) & reg     # teeth touched by the trimming
        lab, k = ndimage.label(m, structure=np.ones((3, 3)))
        if k == 0:
            log(f'  {n}: nothing found')
            continue
        core_near = ndimage.binary_dilation(cores[n], structure=_disk(F * 0.015))
        idx = np.arange(1, k + 1)
        hit = ndimage.maximum(core_near, lab, idx) > 0
        size = ndimage.sum(np.ones(shape), lab, idx)
        big = size >= (0.004 * F) ** 2 * 4
        # fine strokes next to the part (single lashes) belong to it as well
        close_by = ndimage.maximum(ndimage.binary_dilation(np.isin(lab, idx[hit & big]),
                                                           structure=_disk(F * 0.01)), lab, idx) > 0
        dark_frac = ndimage.mean(darker, lab, idx)
        keep = idx[(hit & big) | (close_by & (size >= 4) & (dark_frac > 0.6))]
        if n.startswith('Brow'):
            # a brow is one stroke: the biggest piece near the landmarks (others are hair tips);
            # drawn brows can sit well above the landmark model's brows
            wide = ndimage.binary_dilation(cores[n], structure=_disk(F * 0.06))
            whit = (ndimage.maximum(wide, lab, idx) > 0) & big
            if whit.any():
                keep = idx[whit][[np.argmax(size[whit])]]
        solid = np.isin(lab, keep)
        if not solid.any():
            log(f'  {n}: nothing found')
            continue
        a, C = _part_alpha(I, S, solid, strong, reg, F)
        total = np.maximum(total, a)
        claimed |= ndimage.binary_dilation(a > 0, iterations=2)
        ys, xs = np.nonzero(a > 0)
        by0, by1, bx0, bx1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        layer = np.dstack([C, a * 255])[by0:by1, bx0:bx1]
        parts.append((n, Image.fromarray(layer.round().clip(0, 255).astype(np.uint8), 'RGBA'),
                      int(x0 + bx0), int(y0 + by0)))

    if not parts:
        return None

    # blank face: paint the parts over (plus a pixel around them) with skin filled in from the
    # skin right around them
    part = total > 0.02
    cover = ndimage.binary_dilation(part, iterations=max(1, int(F * 0.002)))
    src = face & skin & ~ndimage.binary_dilation(cover, iterations=2) & (D < LO * 1.5)
    fill = pull_push(I, src.astype(np.float32))
    fill = ndimage.gaussian_filter(fill, (F * 0.003, F * 0.003, 0))
    k = np.maximum(ndimage.gaussian_filter(cover.astype(np.float32), 1.0), part)[..., None]
    base = full.copy()
    base[y0:y1, x0:x1, :3] = I * (1 - k) + fill * k
    character = Image.fromarray(base.round().clip(0, 255).astype(np.uint8), 'RGBA')

    parts.sort(key=lambda p: ORDER.index(p[0]))
    return character, parts


def save_psd(path, original, character, parts):
    """Writes a layered PSD (opens in Affinity, Photoshop, Krita, GIMP, Photopea)."""
    from psd_tools import PSDImage
    from psd_tools.api.layers import PixelLayer
    from psd_tools.constants import Compression
    original = original.convert('RGBA')
    psd = PSDImage.new('RGBA', original.size)
    # hidden reference: the untouched face (only the face area, keeps the file small)
    x0 = min(p[2] for p in parts)
    y0 = min(p[3] for p in parts)
    x1 = max(p[2] + p[1].width for p in parts)
    y1 = max(p[3] + p[1].height for p in parts)
    m = int(max(x1 - x0, y1 - y0) * 0.3)
    box = (max(0, x0 - m), max(0, y0 - m), min(original.width, x1 + m), min(original.height, y1 + m))
    orig = PixelLayer.frompil(original.crop(box), psd, 'Original face', box[1], box[0])
    orig.visible = False
    psd.append(orig)
    psd.append(PixelLayer.frompil(character, psd, 'Character', 0, 0))
    for name, img, left, top in parts:
        psd.append(PixelLayer.frompil(img, psd, name, top, left))
    # merged image (what simple viewers and thumbnails show) = the original look, compressed
    rec = psd._record
    rec.image_data.compression = Compression.RLE
    rec.image_data.set_data([original.getchannel(c).tobytes() for c in 'RGBA'], rec.header)
    psd.save(path)


def make_psd(png_path, psd_path, lm, log=print):
    """Reads a transparent PNG and writes the layered PSD next to it. Returns an info text."""
    im = Image.open(png_path)
    im.load()
    im = im.convert('RGBA')
    res = split_face(im, lm, log)
    if res is None:
        return 'no face found – no PSD'
    character, parts = res
    save_psd(psd_path, im, character, parts)
    return 'PSD: ' + ', '.join(p[0] for p in parts)


if __name__ == '__main__':
    import sys
    if len(sys.argv) < 2:
        print('Usage: python face_layers.py <image.png> [output.psd]')
        sys.exit(1)
    src = sys.argv[1]
    dst = sys.argv[2] if len(sys.argv) > 2 else os.path.splitext(src)[0] + '.psd'
    print(make_psd(src, dst, get_landmarker()))
