"""Face layers: splits a character image into a layered PSD.

Layers (bottom to top):
  Original (hidden)   the untouched image, for reference / manual touch-ups
  Character           the character with a blank face (eyes, brows and mouth painted over with skin)
  Mouth, Eye L/R, Brow L/R
                      each facial part on its own layer, cut out by a layer mask with soft, clean
                      edges, so it can be moved, scaled or swapped for the same part of another
                      expression - and fixed with a brush on the mask where the cut is not right

How it works:
1. MediaPipe face landmarks give the rough position of eyes, brows and mouth.
2. A smooth skin colour field is estimated from the face around them.
3. Each part is cut out where the image clearly differs from the skin (outlines are closed and
   filled, so eye whites and lips are included); edge pixels are unmixed from the skin colour.
   If available, Segment Anything 2 double-checks each part: only what it agrees on is kept
   (this cuts off hair tips and skin bits caught by the colour analysis).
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

EYE_INTO_BROW = True
SAM_PARTS = ('Mouth', 'Brow R', 'Brow L')   # eyes: see the eye step in split_face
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


SAM_MODEL = 'facebook/sam2.1-hiera-large'
_sam = None


def get_sam(log=print):
    """Loads Segment Anything 2 (downloaded once on first use, approx. 900 MB).
    Returns None if it is not available (then the parts are found without it)."""
    global _sam
    if _sam is None:
        try:
            # no progress bars / warnings: the app runs without a console
            os.environ.setdefault('HF_HUB_DISABLE_PROGRESS_BARS', '1')
            os.environ.setdefault('TRANSFORMERS_NO_ADVISORY_WARNINGS', '1')
            import torch
            import transformers
            from transformers import Sam2Model, Sam2Processor
            transformers.logging.set_verbosity_error()
            transformers.logging.disable_progress_bar()
            log('Loading Segment Anything (approx. 900 MB download on the very first run) …')
            _sam = (Sam2Processor.from_pretrained(SAM_MODEL),
                    Sam2Model.from_pretrained(SAM_MODEL).eval(), torch)
        except Exception as e:  # noqa
            log(f'Segment Anything not available ({e}) - continuing without it')
            _sam = False
    return _sam or None


# --- face parsing (AnimeSeg by suzukimain, https://huggingface.co/suzukimain/AnimeSeg) ---------
# labels every pixel of an anime face: hair, eyes, eyebrows, mouth, ... Used to tell hair from lashes
# and brows. Evaluation only: the model has no licence statement yet.
PARSER_REPO = 'suzukimain/AnimeSeg'
PARSER_FILE = 'models/anime_seg_mask2former_v4.safetensors'
PARSER_BASE = 'facebook/mask2former-swin-large-ade-semantic'
PARSER_SIZE = 768
PARSE = {'hair': [3], 'eye': [4, 5], 'brow': [6, 7]}
_parser = None


def _parser_key(k):
    """The checkpoint was saved with an older transformers version: map its Swin backbone names."""
    import re
    p = 'model.pixel_level_module.encoder.'
    if k.startswith(p) and not k.startswith(p + 'swin.'):
        r = k[len(p):]
        if not r.startswith('hidden_states_norms'):
            r = 'swin.' + r
        for a, b in (('attention.self.query', 'attention.q_proj'), ('attention.self.key', 'attention.k_proj'),
                     ('attention.self.value', 'attention.v_proj'), ('attention.output.dense', 'attention.o_proj'),
                     ('attention.self.relative_position_bias_table',
                      'attention.relative_position_bias.relative_position_bias_table'),
                     ('intermediate.dense', 'mlp.fc1')):
            r = r.replace(a, b)
        r = re.sub(r'(blocks\.\d+)\.output\.dense', r'\1.mlp.fc2', r)
        k = p + r
    return k


def get_parser(log=print):
    """Loads the anime face parser (downloaded once, approx. 870 MB). None if not available."""
    global _parser
    if _parser is None:
        try:
            os.environ.setdefault('HF_HUB_DISABLE_PROGRESS_BARS', '1')
            import torch
            from huggingface_hub import hf_hub_download
            from safetensors.torch import load_file
            from transformers import Mask2FormerConfig, Mask2FormerForUniversalSegmentation
            log('Loading the anime face parser (approx. 870 MB download on the very first run) …')
            cfg = Mask2FormerConfig.from_pretrained(PARSER_BASE)
            cfg.num_labels = 12
            model = Mask2FormerForUniversalSegmentation(cfg)
            model.class_predictor = torch.nn.Linear(int(cfg.hidden_dim), 13)
            sd = load_file(hf_hub_download(PARSER_REPO, PARSER_FILE))
            sd = {_parser_key(k): v for k, v in sd.items()
                  if 'relative_position_index' not in k and k != 'criterion.empty_weight'}
            missing, _ = model.load_state_dict(sd, strict=False)
            if len([m for m in missing if 'layernorm' not in m and 'criterion' not in m]) > 0:
                raise RuntimeError(f'{len(missing)} weights missing')
            _parser = (model.eval(), torch)
        except Exception as e:  # noqa
            log(f'Face parser not available ({e}) - continuing without it')
            _parser = False
    return _parser or None


def parse_face(parser, I):
    """Probability per label group (hair, eye, brow, mouth, face) for every pixel of I (H,W,3)."""
    model, torch = parser
    h, w = I.shape[:2]
    n = max(h, w)                       # the model works on squares: pad with white
    sq = np.full((n, n, 3), 255, np.uint8)
    sq[:h, :w] = I.round().clip(0, 255).astype(np.uint8)
    img = Image.fromarray(sq).resize((PARSER_SIZE, PARSER_SIZE), Image.BILINEAR)
    x = (np.asarray(img, np.float32) / 255 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    t = torch.from_numpy(x.transpose(2, 0, 1)[None].astype(np.float32))
    with torch.no_grad():
        out = model(pixel_values=t)
        cls = torch.softmax(out.class_queries_logits, -1)[..., :12]
        msk = torch.nn.functional.interpolate(out.masks_queries_logits, size=(PARSER_SIZE, PARSER_SIZE),
                                              mode='bilinear', align_corners=False).sigmoid()
        prob = torch.einsum('bqc,bqhw->bchw', cls, msk)[0]
        prob = (prob / prob.sum(0, keepdim=True).clamp(min=1e-6)).numpy()
    res = {}
    for g, ids in PARSE.items():
        pg = prob[ids].sum(0)
        res[g] = np.asarray(Image.fromarray(pg.astype(np.float32)).resize((n, n), Image.BILINEAR))[:h, :w]
    return res


def _spread_points(mask, k, rng):
    """k points spread over a mask (farthest-point sampling), as [x, y]."""
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return []
    sel = rng.choice(len(xs), min(4000, len(xs)), replace=False)
    X = np.stack([xs[sel], ys[sel]], 1).astype(float)
    pts = [X[len(X) // 2]]
    d = np.full(len(X), np.inf)
    for _ in range(k - 1):
        d = np.minimum(d, ((X - pts[-1]) ** 2).sum(1))
        pts.append(X[np.argmax(d)])
    return [[float(x), float(y)] for x, y in pts]


def _sam_mask(sam, I, solid, extra_pos=(), extra_neg=()):
    """Asks Segment Anything which area the part covers, prompted with points on the thick body of
    the part found so far ('this') and on the skin around it ('not this'). Returns a bool mask in
    the coordinates of I, or None."""
    proc, model, torch = sam
    ys, xs = np.nonzero(solid)
    bx0, bx1, by0, by1 = xs.min(), xs.max(), ys.min(), ys.max()
    m = max(bx1 - bx0, by1 - by0)
    cx0, cy0 = int(max(0, bx0 - 0.4 * m)), int(max(0, by0 - 0.4 * m))
    cx1, cy1 = int(min(I.shape[1], bx1 + 0.4 * m)), int(min(I.shape[0], by1 + 0.4 * m))
    sc = solid[cy0:cy1, cx0:cx1]
    # 'this' only on the thick body (a thin hair strand caught in the part must not be prompted)
    edt = ndimage.distance_transform_edt(sc)
    body = edt >= 0.5 * np.percentile(edt[sc], 95)
    ring = (ndimage.binary_dilation(sc, iterations=max(2, int(0.12 * m)))
            & ~ndimage.binary_dilation(sc, iterations=max(1, int(0.06 * m))))
    rng = np.random.default_rng(0)
    pos, neg = _spread_points(body, 6, rng), _spread_points(ring, 6, rng)
    # points from the face model (lip middles, iris), and the neighbouring parts as 'not this'
    inside = lambda q: cx0 <= q[0] < cx1 and cy0 <= q[1] < cy1
    pos += [[float(q[0] - cx0), float(q[1] - cy0)] for q in extra_pos if inside(q)]
    neg += [[float(q[0] - cx0), float(q[1] - cy0)] for q in extra_neg if inside(q)]
    if not pos:
        return None
    crop = Image.fromarray(I[cy0:cy1, cx0:cx1].round().clip(0, 255).astype(np.uint8))
    box = [[[bx0 - cx0 - 0.08 * m, by0 - cy0 - 0.08 * m, bx1 - cx0 + 0.08 * m, by1 - cy0 + 0.08 * m]]]
    inp = proc(images=crop, input_boxes=box, input_points=[[pos + neg]],
               input_labels=[[[1] * len(pos) + [0] * len(neg)]], return_tensors='pt')
    with torch.no_grad():
        out = model(**inp, multimask_output=False)
    # raw scores, smoothed before thresholding (SAM's mask grid is coarse: thresholding the
    # upscaled scores directly gives speckled edges)
    logits = proc.post_process_masks(out.pred_masks, inp['original_sizes'], binarize=False)[0][0].numpy()
    sig = max(1.0, max(crop.size) / 256)
    masks = np.stack([ndimage.gaussian_filter(l, sig) > 0 for l in logits])
    scores = out.iou_scores[0, 0].numpy()
    # of SAM's candidates, take the one that holds the fewest 'not this' and most 'this' points

    def hits(mk, pts):
        return sum(mk[min(mk.shape[0] - 1, int(y)), min(mk.shape[1] - 1, int(x))] for x, y in pts)
    best = max(range(len(masks)), key=lambda i: (-hits(masks[i], neg), hits(masks[i], pos), scores[i]))
    mk = masks[best]
    full = np.zeros(I.shape[:2], bool)
    full[cy0:cy1, cx0:cx1] = mk
    return full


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


def _inpaint(I, hole, F, smooth):
    """Fills the hole: near its edge by continuing what is around it (Navier-Stokes inpainting:
    outlines, shading), deeper inside with the smooth fill (inpainting smears over large areas)."""
    import cv2
    out = smooth.copy()
    ys, xs = np.nonzero(hole)
    if not len(ys):
        return out
    mg = int(F * 0.03) + 8
    y0, y1 = max(0, ys.min() - mg), min(I.shape[0], ys.max() + 1 + mg)
    x0, x1 = max(0, xs.min() - mg), min(I.shape[1], xs.max() + 1 + mg)
    crop = np.ascontiguousarray(I[y0:y1, x0:x1].round().clip(0, 255).astype(np.uint8))
    h = hole[y0:y1, x0:x1]
    f = cv2.inpaint(crop, h.astype(np.uint8) * 255, max(3, int(F * 0.008)), cv2.INPAINT_NS).astype(np.float32)
    depth = np.clip(ndimage.distance_transform_edt(h) / max(3.0, F * 0.02), 0, 1)[..., None]
    out[y0:y1, x0:x1] = f * (1 - depth) + smooth[y0:y1, x0:x1] * depth
    return out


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


def _sam_cleanup(sam, I, solid, n, F, reg, core, extra_pos, extra_neg, log):
    """Segment Anything double-checks a part: everything outside its area is cut off (hair tips,
    brows caught by an eye, skin bits); for mouth and eyes, areas inside its outline that the
    colour analysis missed are added (pale lips, shaded eye whites). The exact edge still comes
    from the colour analysis. If SAM clearly disagrees, the part is kept as it was."""
    try:
        sm = _sam_mask(sam, I, solid, extra_pos, extra_neg)
    except Exception as e:  # noqa
        log(f'  {n}: Segment Anything failed ({e})')
        return solid
    if sm is None:
        return solid
    sm = ndimage.binary_fill_holes(ndimage.binary_closing(sm, iterations=2)) & reg
    # some slack around SAM's outline: its edges are coarse, and lashes are fine strokes
    reach = ndimage.binary_dilation(sm, structure=_disk(F * (0.015 if n.startswith('Eye') else 0.006)))
    covered = (solid & reach).sum() / max(1, solid.sum())
    # (an eye that caught a touching brow is mostly not covered - but SAM then still sits on the
    # landmark eye: trust it if it does)
    on_core = (core & sm).sum() / max(1, core.sum())
    if not (covered >= 0.6 or (n.startswith('Eye') and on_core >= 0.6)) \
            or sm.sum() > 8 * solid.sum() + (F * 0.05) ** 2:
        log(f'  {n}: Segment Anything disagrees - not used')
        return solid
    # outside SAM's area only fine strokes (lashes) are kept, not pieces of a neighbouring brow
    extra = solid & reach & ~sm
    if n.startswith('Eye'):
        # ... for eyes only short strokes that touch SAM's area (single lashes), not a brow
        edt = ndimage.distance_transform_edt(solid)
        fine = ndimage.grey_dilation(edt, footprint=_disk(max(2, F * 0.006))) <= max(1.5, F * 0.004)
        extra &= fine
        lab, k = ndimage.label(extra, structure=np.ones((3, 3)))
        if k:
            idx = np.arange(1, k + 1)
            touch = ndimage.maximum(ndimage.binary_dilation(sm, iterations=2), lab, idx) > 0
            short = ndimage.sum(extra, lab, idx) <= (F * 0.03) ** 2
            extra = np.isin(lab, idx[touch & short])
    keep = (solid & sm) | extra
    if not n.startswith('Brow'):
        keep |= sm
    # crumbs left over where a cut went through
    lab, k = ndimage.label(keep, structure=np.ones((3, 3)))
    if k:
        size = ndimage.sum(keep, lab, np.arange(1, k + 1))
        keep = np.isin(lab, np.nonzero(size >= 6)[0] + 1)
    return keep if keep.any() else solid


def split_face(rgba, lm, log=print, sam=None, parser=None):
    """Splits an RGBA image into a blank-face character and facial part layers.

    Returns (character RGBA, [(name, RGBA crop, mask L, left, top), ...]) or None if no face was found.
    sam: Segment Anything (get_sam()) to clean up the parts, or None.
    parser: the anime face parser (get_parser()) to tell hair from lashes and brows, or None.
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
    eye_ext = {}
    for i, n in enumerate(names):
        if n.startswith('Eye') and EYE_INTO_BROW:
            eye_ext[n] = (dists[i] <= REACH[n] * F) & np.isin(owner, brow_idx) & (A > 0.5) & ~regions[n]
            regions[n] |= eye_ext[n]
    # ... and brows may look into the eye's area too (lowered, frowning brows): they only get
    # what the eye did not take, since the eyes are cut out first
    for i, n in enumerate(names):
        if n.startswith('Brow'):
            j = names.index('Eye ' + n[-1])
            regions[n] |= (dists[i] <= REACH[n] * F) & (owner == j) & (A > 0.5)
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

    # face parser: what is hair, eye, brow (coarse, but knows hair from lashes and brows)
    pl = None
    if parser is not None:
        try:
            pl = parse_face(parser, I)
        except Exception as e:  # noqa
            log(f'  face parser failed ({e})')
    if pl is not None:
        hair_lab = (pl['hair'] > 0.5) & (pl['eye'] < 0.3) & (pl['brow'] < 0.3)
        hair_mass |= hair_lab & strong & darker
        hairy |= hair_lab & strong

    total = np.zeros(shape, np.float32)
    found = []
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
        if sam is not None and n.startswith('Eye'):
            # eyes: SAM only adds eye white the search region cut off (big drawn eyes); it never
            # adds dark strokes, so a touching brow cannot come in this way
            own = P[PARTS[n]].mean(0)
            bp = P[PARTS['Brow ' + n[-1]]]
            neg = [q + 0.3 * (bp.mean(0) - own) for q in bp[::2]]
            iris = [min((P[468], P[473]), key=lambda q: np.hypot(*(q - own)))] if len(P) > 473 else []
            try:
                sm = _sam_mask(sam, I, solid, iris, neg)
            except Exception as e:  # noqa
                log(f'  {n}: Segment Anything failed ({e})')
                sm = None
            if sm is not None:
                sat = (I.max(-1) - I.min(-1)) / np.maximum(I.max(-1), 1)
                near_eye = (ndimage.distance_transform_edt(~cores[n]) <= REACH[n] * F) & ~claimed
                white = ndimage.binary_fill_holes(sm) & near_eye & ~darker & (sat < 0.22) & ~skin
                if white.sum() < solid.sum():          # sanity: not more than the eye itself
                    solid = solid | white
                # in the brow's area, keep only what SAM sees as part of the eye
                if n in eye_ext and sm.sum() >= 0.5 * solid.sum():
                    near_sm = ndimage.binary_dilation(sm, iterations=max(2, int(F * 0.01)))
                    solid = solid & ~(eye_ext[n] & ~near_sm)
        if pl is not None:
            key = 'eye' if n.startswith('Eye') else 'brow' if n.startswith('Brow') else None
            if key:
                zone = ndimage.binary_dilation(pl[key] > 0.35, structure=_disk(F * 0.008))
                # the parser's zone for this part (it may find the other side's part too: keep
                # the zone pieces that overlap what was found here)
                zl, zk = ndimage.label(zone)
                if zk:
                    zone = np.isin(zl, np.unique(zl[zone & solid])[1:])
                kept = solid & zone
                if key == 'eye':
                    # the parser's eye includes the lashes: what lies clearly outside it is brow,
                    # hair or skin
                    cut = solid & ~ndimage.binary_dilation(zone, structure=_disk(F * 0.012))
                else:
                    cut = solid & ~zone & (hair_lab | (pl['eye'] > 0.5))
                if kept.sum() >= 0.4 * solid.sum():
                    solid = solid & ~cut          # hair (and the neighbouring part) out
        if n.startswith('Eye'):
            # lashes: dark strokes connected to the eye, a short way out (also where they run
            # towards the hair), but not into thick dark masses (the hair itself) - unless the
            # face parser says they are part of the eye
            very_dark = I @ lum < S @ lum - 45
            lash = strong & darker & (A > 0.5) & ~claimed & (~skin | very_dark)
            if pl is not None:
                lash &= (~hair_mass & (pl['hair'] < pl['eye'] + 0.3)) | (pl['eye'] > 0.35)
                lash &= pl['brow'] < 0.5
            else:
                lash &= ~hair_mass
            lash &= ndimage.distance_transform_edt(~solid) <= F * 0.03
            solid = ndimage.binary_propagation(solid, mask=lash | solid)
        if sam is not None and n in SAM_PARTS:
            own = P[PARTS[n]].mean(0)
            others = [P[PARTS[o]].mean(0) for o in PARTS if o != n]
            if n.startswith('Eye'):
                # the brow above (drawn brows sit higher than the landmark brows)
                bp = P[PARTS['Brow ' + n[-1]]]
                up = bp.mean(0) - own
                others += [q + 0.3 * up for q in bp[::2]]
            extra = []
            if n == 'Mouth':
                extra = [(P[0] + P[13]) / 2, (P[14] + P[17]) / 2]      # upper and lower lip
            elif n.startswith('Eye') and len(P) > 473:
                extra = [min((P[468], P[473]), key=lambda q: np.hypot(*(q - own)))]  # iris
            solid = _sam_cleanup(sam, I, solid, n, F, regions[n] & ~claimed | solid, cores[n], extra, others, log)
        a, C = _part_alpha(I, S, solid, strong, reg, F)
        total = np.maximum(total, a)
        claimed |= ndimage.binary_dilation(a > 0, iterations=2)
        found.append((n, a > 0.02))

    if not found:
        return None

    # blank face: paint the parts over (plus a pixel around them), continuing what is right around
    # them (skin shading, the face outline, hair the part overlaps), so the face keeps its shape
    part = total > 0.02
    grow = max(1, int(F * 0.002))
    cover = ndimage.binary_dilation(part, iterations=grow)
    src = face & skin & ~ndimage.binary_dilation(cover, iterations=2) & (D < LO * 1.5)
    smooth = ndimage.gaussian_filter(pull_push(I, src.astype(np.float32)), (F * 0.003, F * 0.003, 0))
    fill = _inpaint(I, cover, F, smooth)
    k = np.maximum(ndimage.gaussian_filter(cover.astype(np.float32), 1.0), part)[..., None]
    base = full.copy()
    base[y0:y1, x0:x1, :3] = I * (1 - k) + fill * k
    character = Image.fromarray(base.round().clip(0, 255).astype(np.uint8), 'RGBA')

    # part layers: the original image, shown through a layer mask that covers everything painted
    # over for this part - so the layers always hide the repainted face completely, and put
    # together give exactly the original. The layer holds the image a bit further around the part
    # too (hidden by the mask), so a part can be extended by painting the mask white.
    parts = []
    for n, pm in found:
        m = ndimage.binary_dilation(pm, iterations=grow + 4)
        m = np.maximum(m, ndimage.gaussian_filter(m.astype(np.float32), 1.0))
        ys, xs = np.nonzero(m > 0.01)
        pad = int(F * 0.04) + 4
        by0, by1 = max(0, ys.min() - pad), min(shape[0], ys.max() + 1 + pad)
        bx0, bx1 = max(0, xs.min() - pad), min(shape[1], xs.max() + 1 + pad)
        parts.append((n, Image.fromarray(full[y0 + by0:y0 + by1, x0 + bx0:x0 + bx1].round().clip(0, 255).astype(np.uint8), 'RGBA'),
                      Image.fromarray((m[by0:by1, bx0:bx1] * 255).round().astype(np.uint8), 'L'),
                      int(x0 + bx0), int(y0 + by0)))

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
    x0 = min(p[3] for p in parts)
    y0 = min(p[4] for p in parts)
    x1 = max(p[3] + p[1].width for p in parts)
    y1 = max(p[4] + p[1].height for p in parts)
    m = int(max(x1 - x0, y1 - y0) * 0.3)
    box = (max(0, x0 - m), max(0, y0 - m), min(original.width, x1 + m), min(original.height, y1 + m))
    orig = PixelLayer.frompil(original.crop(box), psd, 'Original face', box[1], box[0])
    orig.visible = False
    psd.append(orig)
    psd.append(PixelLayer.frompil(character, psd, 'Character', 0, 0))
    for name, img, mask, left, top in parts:
        layer = PixelLayer.frompil(img.convert('RGBA'), psd, name, top, left)
        layer.create_mask(mask)          # the cut-out is a layer mask: fix it with a brush
        psd.append(layer)
    # merged image (what simple viewers and thumbnails show) = the original look, compressed
    rec = psd._record
    rec.image_data.compression = Compression.RLE
    rec.image_data.set_data([original.getchannel(c).tobytes() for c in 'RGBA'], rec.header)
    psd.save(path)


def make_psd(png_path, psd_path, lm, log=print, sam=None, parser=None):
    """Reads a transparent PNG and writes the layered PSD next to it. Returns an info text."""
    im = Image.open(png_path)
    im.load()
    im = im.convert('RGBA')
    res = split_face(im, lm, log, sam, parser)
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
    print(make_psd(src, dst, get_landmarker(), sam=get_sam(), parser=get_parser()))
