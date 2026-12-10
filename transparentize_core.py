"""Transparentize core: background removal for artwork on a plain background (light paper or a coloured
backdrop such as a green screen, e.g. Mage images).

Per image:
1. An AI mask (rembg, model isnet-anime) gives the rough shape of the character.
2. The actual edge is computed at full resolution from the colour distance to the background.
3. Background holes (e.g. between arm and body), ground shadows and paper remnants are removed.
4. The outer edge is peeled back to the dark outline, specks are removed, the edge is smoothed.
5. Edge pixels are unmixed into character colour + background share -> no light fringes.
"""
import gc
import os
import time

import numpy as np
from PIL import Image
from scipy import ndimage

Image.MAX_IMAGE_PIXELS = None

EXTENSIONS = ('.jpg', '.jpeg', '.png', '.webp', '.bmp', '.tif', '.tiff')

BAND = 45        # width of the uncertain zone around the AI edge (px)
LO, HI = 12, 40  # colour distance to background: <=LO transparent, >=HI opaque
PEEL = 80        # brightness above which edge pixels outside the outline are peeled off
EDGE = 4         # width of the edge zone (px) that gets unmixed

_session = None


def get_session(log=print):
    """Loads the AI model (downloaded once on first use, approx. 170 MB)."""
    global _session
    if _session is None:
        log('Loading AI model (downloaded on the very first run) …')
        from rembg import new_session
        _session = new_session('isnet-anime')
    return _session


def list_images(folder, out_dir=None):
    files = []
    for name in sorted(os.listdir(folder)):
        p = os.path.join(folder, name)
        if os.path.isfile(p) and name.lower().endswith(EXTENSIONS):
            files.append(p)
    return files


def _ai_mask(im, session):
    from rembg import remove
    small = im.copy()
    small.thumbnail((2048, 2048), Image.LANCZOS)
    m = remove(small, session=session, only_mask=True)
    return m.resize(im.size, Image.BILINEAR)


def cut_out(path, session):
    """Removes the background of one image. Returns (RGBA image, bounding box, info text)."""
    im = Image.open(path).convert('RGB')
    mask_img = _ai_mask(im, session)
    A = np.asarray(mask_img) > 127
    I = np.asarray(im, np.float32)
    border = np.concatenate([I[:40].reshape(-1, 3), I[-40:].reshape(-1, 3),
                             I[:, :40].reshape(-1, 3), I[:, -40:].reshape(-1, 3)])
    B = np.median(border, axis=0)
    bg_noise = float(np.abs(border - B).max(-1).mean())

    light = B.min() >= 170

    # background not plain -> use AI mask only (simple mode)
    if bg_noise > 15:
        a = np.asarray(mask_img, np.float32) / 255.0
        out = Image.fromarray(np.dstack([I, a * 255]).round().astype(np.uint8), 'RGBA')
        bb = Image.fromarray((a > 0.02).astype(np.uint8) * 255).getbbox()
        return out, bb, 'background not plain – simple AI mode'

    d = np.abs(I - B).max(-1)
    if light:
        # near-white but tinted pixels (cream rim lights on skin, highlights) are not paper:
        # count their tint as difference too
        tint_px = (I.max(-1) - I.min(-1)) - float(np.percentile(border.max(-1) - border.min(-1), 99))
        d = np.maximum(d, tint_px * 2)
        del tint_px
    din = ndimage.distance_transform_edt(A)
    dout = ndimage.distance_transform_edt(~A)
    lo, hi = LO, HI
    if not light:
        # coloured backdrop (e.g. green screen): adapt thresholds to its blotchiness
        far = d[dout > 2 * BAND]
        if far.size:
            lo = float(min(max(LO, np.percentile(far, 99.5) + 3), 35))
            hi = max(HI, lo + 25)
    key = np.clip((d - lo) / (hi - lo), 0, 1)
    sure = din > BAND
    possible = dout < BAND
    a = np.where(sure, 1.0, np.where(possible, key, 0.0)).astype(np.float32)
    del dout, key

    spread = I.max(-1) - I.min(-1)
    if not light:
        # pixels tinted like the backdrop (incl. its shadows): chroma points the same way
        Cp = I - I.mean(-1, keepdims=True)
        cb = B - B.mean()
        nb = float(np.sqrt((cb * cb).sum()))
        cos = (Cp * cb).sum(-1) / np.maximum(np.sqrt((Cp * Cp).sum(-1)) * nb, 1e-3)
        mag = (Cp * cb).sum(-1) / (nb * nb)
        tint = (cos > 0.9) & (mag > 0.5)
        faded = (cos > 0.85) & (mag > 0.3) & (d < 60)   # washed-out backdrop in small gaps
        del Cp, cos, mag

    # background holes inside the character
    if light:
        bglike = (d < LO) & (spread < 10) & (a > 0)
    else:
        bglike = ((d < max(lo, 30)) | faded) & (a > 0)
        del faded
    lab, n = ndimage.label(bglike)
    holes = 0
    seeds = np.zeros_like(bglike)
    if n:
        idx = np.arange(1, n + 1)
        sizes = ndimage.sum(bglike, lab, idx)
        mind = ndimage.minimum(din, lab, idx)
        sel = idx[(sizes >= 300) | ((sizes >= 60) & (mind < 60))]
        if len(sel):
            seeds = np.isin(lab, sel)
            holes = len(sel)
    del lab, bglike, din

    # ground shadows / paper remnants connected to the outside or to a hole
    if light:
        R = ((spread < 14) & (I.min(-1) > 140)) | ((spread < 40) & (I.min(-1) > 160))
        # thin light lines inside the character are rim lights / highlights, not paper
        thick = ndimage.binary_opening(R, structure=np.ones((5, 5), bool))
        R &= ~A | ndimage.binary_dilation(thick, iterations=2)
        del thick
    else:
        R = tint
    ext = ~possible | seeds | (~A & R)
    lab, n = ndimage.label(R | ext)
    touch = np.unique(lab[ext])
    touch = touch[touch > 0]
    rm = np.isin(lab, touch) & R
    a = np.where(rm | seeds, 0.0, a).astype(np.float32)
    del lab, rm, R, ext, seeds, sure, possible, spread

    # loose crumbs: keep only parts connected to the character
    lab, n = ndimage.label(a > 0.02)
    if n > 1:
        sizes = ndimage.sum(np.ones_like(a), lab, np.arange(1, n + 1))
        keep = np.nonzero(sizes >= 0.01 * sizes.max())[0] + 1
        a = np.where(np.isin(lab, keep), a, 0).astype(np.float32)
    del lab

    # thin see-through lines enclosed by the character (light rim lights along the outline) are
    # part of the drawing: make them opaque, so the peeling below can't start from them
    see = a < 0.98
    lab, n = ndimage.label(see)
    if n:
        idx = np.arange(1, n + 1)
        outside = ndimage.maximum(~A, lab, idx) > 0          # reaches the AI's background
        width = ndimage.maximum(ndimage.distance_transform_edt(see), lab, idx)
        enclosed = idx[~outside & (width <= 3)]
        if len(enclosed):
            a = np.where(np.isin(lab, enclosed), 1.0, a).astype(np.float32)
    del lab, see

    # peel back to the dark outline
    G = I.max(-1) > PEEL
    for _ in range(5):
        nearT = ndimage.binary_dilation(a < 0.02, iterations=1)
        a = np.where(nearT & G, 0.0, a).astype(np.float32)
    del G

    # remove protruding specks
    for _ in range(3):
        cnt = ndimage.uniform_filter((a > 0.5).astype(np.float32), 5) * 25
        nearT = ndimage.binary_dilation(a < 0.02, iterations=1)
        a = np.where(nearT & (cnt < 12), 0.0, a).astype(np.float32)
    del cnt, nearT

    # smooth the edge (only shrink, never grow)
    a = np.minimum(a, np.clip((ndimage.gaussian_filter(a, 1.6) - 0.5) * 2.5 + 0.5, 0, 1)).astype(np.float32)

    # unmix edge pixels
    C = I.copy()
    trans = a < 0.02
    solid = ndimage.distance_transform_edt(~trans) >= EDGE
    _, (iy, ix) = ndimage.distance_transform_edt(~solid, return_indices=True)
    edge = (~trans) & (~solid)
    ey, ex = np.nonzero(edge)
    F = I[iy[ey, ex], ix[ey, ex]]
    X = I[ey, ex]
    v = F - B
    u = X - B
    vv = (v * v).sum(1)
    proj = np.clip((u * v).sum(1) / np.maximum(vv, 1), 0, 1)
    ok = vv > 40 ** 2
    a[ey[ok], ex[ok]] = np.minimum(a[ey[ok], ex[ok]], proj[ok])
    C[ey[ok], ex[ok]] = F[ok]
    del F, X, v, u, ey, ex

    # close tiny notches in the edge (dotted / dithered outlines in the source), coloured like the
    # nearest solid pixel
    yy, xx = np.ogrid[-3:4, -3:4]
    closed = ndimage.grey_closing(a, footprint=(xx * xx + yy * yy) <= 9)
    closed = ndimage.gaussian_filter(closed, 0.8)        # smooth the closed edge a little
    gain = (closed > a + 0.05) & (ndimage.distance_transform_edt(~solid) <= EDGE + 3)
    gy, gx = np.nonzero(gain)
    a[gy, gx] = closed[gy, gx]
    C[gy, gx] = I[iy[gy, gx], ix[gy, gx]]
    edge |= gain
    del iy, ix, closed, gain, gy, gx
    # even out the remaining one-pixel wobble of the edge (the outline's colour is already
    # spread over the edge pixels, so this only reshapes the alpha)
    band = edge & (ndimage.distance_transform_edt(~solid) <= EDGE + 3)
    a = np.where(band, ndimage.gaussian_filter(a, 1.0), a).astype(np.float32)
    del band

    # decontaminate remaining semi-transparent pixels
    aa = a[..., None]
    rest = (aa > 0) & (aa < 1) & (~edge)[..., None]
    C = np.where(rest, np.clip((I - (1 - aa) * B) / np.maximum(aa, 1e-3), 0, 255), C)
    a[a < 0.03] = 0

    # paper-white specks left in the outline near the edge (dithered outlines): give them the
    # colour of the nearest drawn pixel
    near_edge = ndimage.distance_transform_edt(a >= 0.02) <= EDGE + 4
    lum = I.mean(-1)
    speck = near_edge & (a > 0) & ((d < lo) | (lum - ndimage.grey_opening(lum, size=(3, 3)) > 50))
    del lum
    if speck.any():
        _, (sy, sx) = ndimage.distance_transform_edt(speck | (a < 0.02), return_indices=True)
        py, px = np.nonzero(speck)
        C[py, px] = C[sy[py, px], sx[py, px]]
        del sy, sx, py, px
    del near_edge, speck

    out = Image.fromarray(np.dstack([C, a * 255]).round().astype(np.uint8), 'RGBA')
    bb = Image.fromarray((a > 0.02).astype(np.uint8) * 255).getbbox()
    info = f'background {tuple(int(x) for x in B)}, {holes} hole(s) removed'
    return out, bb, info


def process_folder(src, dst, same_crop=True, trim=True, pad=40, scale=1.0, psd=False,
                   log=print, progress=lambda i, n: None, cancelled=lambda: False):
    """Processes all images in src and saves PNGs to dst.

    same_crop: all images of the same size get the same crop (stay aligned)
    trim:      cut off empty transparent margins
    scale:     output size (1.0 = original, 0.5 = half size)
    psd:       also save a layered PSD per image with eyes, brows and mouth on their own layers
    """
    files = list_images(src)
    if not files:
        log('No images found in the folder.')
        return 0
    os.makedirs(dst, exist_ok=True)
    session = get_session(log)
    log(f'{len(files)} image(s) found.')
    done = []  # (target path, size, bbox)
    for i, f in enumerate(files):
        if cancelled():
            log('Cancelled.')
            break
        progress(i, len(files))
        t = time.time()
        name = os.path.splitext(os.path.basename(f))[0] + '.png'
        target = os.path.join(dst, name)
        try:
            out, bb, info = cut_out(f, session)
            out.save(target, compress_level=6)
            done.append((target, out.size, bb))
            log(f'✓ {os.path.basename(f)} – {info} ({time.time() - t:.0f}s)')
        except MemoryError:
            log(f'✗ {os.path.basename(f)} – not enough memory')
        except Exception as e:  # noqa
            log(f'✗ {os.path.basename(f)} – error: {e}')
        finally:
            out = None
            gc.collect()

    # crop + scale
    if done and (trim or scale != 1.0):
        log('Cropping …')
        groups = {}
        for target, size, bb in done:
            groups.setdefault(size if same_crop else target, []).append((target, size, bb))
        for items in groups.values():
            W, H = items[0][1]
            boxes = [b for _, _, b in items if b]
            if trim and boxes:
                U = (max(0, min(b[0] for b in boxes) - pad), max(0, min(b[1] for b in boxes) - pad),
                     min(W, max(b[2] for b in boxes) + pad), min(H, max(b[3] for b in boxes) + pad))
            else:
                U = (0, 0, W, H)
            for target, _, _ in items:
                im = Image.open(target)
                im.load()
                im = im.crop(U)
                if scale != 1.0:
                    im = im.resize((max(1, round(im.width * scale)), max(1, round(im.height * scale))),
                                   Image.LANCZOS)
                im.save(target, compress_level=6)
                im.close()

    # layered PSDs with separate facial parts
    if done and psd and not cancelled():
        log('Layered PSDs (face parts on their own layers) …')
        try:
            import face_layers
            lm = face_layers.get_landmarker(log)
            sam = face_layers.get_sam(log)
            parser = face_layers.get_parser(log)
        except Exception as e:  # noqa
            log(f'✗ PSD export not available: {e}')
            lm = None
        for k, (target, _, _) in enumerate(done if lm else []):
            if cancelled():
                log('Cancelled.')
                break
            progress(k, len(done))
            t = time.time()
            try:
                info = face_layers.make_psd(target, os.path.splitext(target)[0] + '.psd', lm,
                                            log=lambda s: None, sam=sam, parser=parser)
                log(f'✓ {os.path.basename(target)} – {info} ({time.time() - t:.0f}s)')
            except MemoryError:
                log(f'✗ {os.path.basename(target)} – PSD: not enough memory')
            except Exception as e:  # noqa
                log(f'✗ {os.path.basename(target)} – PSD error: {e}')
            gc.collect()
    progress(len(files), len(files))
    log(f'Done: {len(done)} of {len(files)} image(s) saved to\n{dst}')
    return len(done)


if __name__ == '__main__':
    import sys
    args = [a for a in sys.argv[1:] if a != '--psd']
    if not args:
        print('Usage: python transparentize_core.py <input folder> [output folder] [--psd]')
        sys.exit(1)
    src = args[0]
    dst = args[1] if len(args) > 1 else os.path.join(src, 'Transparent')
    process_folder(src, dst, psd='--psd' in sys.argv)
