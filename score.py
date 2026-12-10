"""Scores the face split against reference PSDs that show the right answer.

Test folder (default: "../Transparentize Tests", next to this repo):
    <name>.png        a cut-out test image (transparent PNG, the input of the face split)
    <name>.ref.psd    the reference, one of
                      - a PSD from this tool whose part masks were corrected by hand (layers
                        Eye R, Eye L, Brow R, Brow L, Mouth, each with a layer mask), or
                      - exact cut-outs without masks, layers Eyes, Brows, Mouth (both eyes on one
                        layer, both brows on one layer), as made by --import
Only faces with a reference are scored. Written by this script:
    <name>.draft.psd  with --drafts, the tool's PSD for faces without a reference: correct its
                      masks and export it as <name>.ref.psd
    <name>.diff.png   where the result differs from the reference (see below)
    scores.json       the last run; baseline.json (with --baseline) is what runs compare against

Per part it counts
    missed  reference pixels further than --tol px outside the tool's mask (part cut too small)
    extra   tool pixels further than --tol px outside the reference (took hair, skin, ...)
both in % of the reference area. error = missed + extra; lower is better, 0 is perfect.
The tolerance ignores small differences along the edge, which do not matter for the result.

diff.png colours: green = agreed, red = missed, blue = extra, pale = within the tolerance.

Importing hand-made layered PSDs (like Dom's for Unity: a "Pose" layer or group with the blank
face, and groups "Mouth", "Eyes", "Brows" whose layers are named "<group> <variant>"):
    python score.py [folder] --import "Gretel Stand Back Shirt.psd" [more.psd ...]
For every expression it writes <psd name> - <expression>.png (pose + that expression's layers put
together, the test input) and <psd name> - <expression>.ref.psd (those layers: the answer). Which
variants make up an expression comes from "<psd name> Moods.asset" next to the PSD, if there is
one; otherwise from variants with the same name in all three groups.

Usage:
    python score.py [folder] [--only Angry,Rosina] [--tol 3] [--baseline] [--drafts] [--no-sam] [--no-parser]
"""
import argparse
import glob
import json
import os
import re
import sys
import time

import numpy as np
from PIL import Image
from scipy import ndimage

import face_layers as fl

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DIR = os.path.join(os.path.dirname(HERE), 'Transparentize Tests')
PART_NAMES = list(fl.PARTS)
GROUPS = {'Eyes': ['Eye R', 'Eye L'], 'Brows': ['Brow R', 'Brow L'], 'Mouth': ['Mouth']}
CUT_PAD = 5   # the tool's masks cover the part plus a few px; exact cut-outs are grown by this much


def _place(shape, img, left, top):
    """Puts a 2-D array into a full-size zero array at (left, top), clipped to the image."""
    out = np.zeros(shape, img.dtype)
    h, w = img.shape
    x0, y0 = max(0, left), max(0, top)
    x1, y1 = min(shape[1], left + w), min(shape[0], top + h)
    if x1 > x0 and y1 > y0:
        out[y0:y1, x0:x1] = img[y0 - top:y1 - top, x0 - left:x1 - left]
    return out


def read_reference(path, shape):
    """Part masks (bool, full size) from a reference PSD, by layer name."""
    from psd_tools import PSDImage
    psd = PSDImage.open(path)
    refs = {}
    for layer in psd.descendants():
        if (layer.name not in PART_NAMES and layer.name not in GROUPS) or layer.is_group():
            continue
        l, t, r, b = layer.bbox
        if r <= l or b <= t:
            refs[layer.name] = np.zeros(shape, bool)
            continue
        box = np.zeros(shape, bool)
        box[max(0, t):b, max(0, l):r] = True          # a mask cannot show more than the layer has
        m = layer.mask
        if m is not None and not m.disabled and m.width > 0 and m.height > 0:
            full = np.full(shape, m.background_color, np.uint8)
            mi = np.asarray(m.topil().convert('L'))
            ml, mt = m.left, m.top
            inside = _place(shape, np.ones_like(mi, bool), ml, mt)
            full[inside] = _place(shape, mi, ml, mt)[inside]
            refs[layer.name] = (full >= 128) & box
        else:
            # no mask: an exact cut-out (or a mask applied on export). Grow it like the tool grows
            # its masks, so that only real differences count.
            a = np.asarray(layer.topil().convert('RGBA'))[..., 3]
            refs[layer.name] = ndimage.binary_dilation(_place(shape, a, l, t) >= 5, iterations=CUT_PAD)
    return refs


def same_parts(ours, refs):
    """Joins the tool's left and right parts where the reference has both on one layer."""
    ours = dict(ours)
    for g, members in GROUPS.items():
        if g in refs and g not in members:
            got = [ours.pop(m) for m in members if m in ours]
            if got:
                ours[g] = np.logical_or.reduce(got)
    return ours


def tool_masks(parts, shape):
    return {n: _place(shape, np.asarray(mask), left, top) >= 128 for n, img, mask, left, top in parts}


def composite_diff(original, character, parts):
    """Largest pixel difference between Character + part layers (mask x alpha, "over") and the original."""
    out = np.asarray(character, np.float32) / 255
    rgb, a = out[..., :3] * out[..., 3:], out[..., 3:].copy()     # premultiplied
    for n, img, mask, left, top in parts:
        im = np.asarray(img, np.float32) / 255
        h, w = im.shape[:2]
        sa = im[..., 3:] * np.asarray(mask, np.float32)[..., None] / 255
        sl = (slice(top, top + h), slice(left, left + w))
        rgb[sl] = im[..., :3] * sa + rgb[sl] * (1 - sa)
        a[sl] = sa + a[sl] * (1 - sa)
    res = np.concatenate([rgb / np.maximum(a, 1e-6), a], -1)
    res[..., :3] *= a > 0
    o = np.asarray(original, np.float32) / 255
    o[..., :3] *= o[..., 3:] > 0
    return int(np.abs(res * 255 - o * 255).round().max())


def score(ours, refs, tol):
    disk = fl._disk(tol) if tol > 0 else None
    rows = {}
    for n in [n for n in PART_NAMES + list(GROUPS) if n in refs or n in ours]:
        if n in rows:
            continue
        R = refs.get(n)
        O = ours.get(n)
        if R is None:
            rows[n] = {'note': 'not in reference'}
            continue
        if O is None:
            O = np.zeros_like(R)
        near_o = ndimage.binary_dilation(O, structure=disk) if disk is not None else O
        near_r = ndimage.binary_dilation(R, structure=disk) if disk is not None else R
        area = max(int(R.sum()), 1)
        missed = int((R & ~near_o).sum())
        extra = int((O & ~near_r).sum())
        rows[n] = {'area': area, 'missed': round(100 * missed / area, 1),
                   'extra': round(100 * extra / area, 1),
                   'error': round(100 * (missed + extra) / area, 1)}
    return rows


def diff_image(original, ours, refs, tol, path):
    """Crop around all parts: the face faded to grey, parts coloured by agreement."""
    shape = original.size[::-1]
    allm = np.zeros(shape, bool)
    for m in list(ours.values()) + list(refs.values()):
        allm |= m
    if not allm.any():
        return
    ys, xs = np.nonzero(allm)
    pad = int(0.15 * max(np.ptp(ys), np.ptp(xs))) + 10
    y0, y1 = max(0, ys.min() - pad), min(shape[0], ys.max() + pad + 1)
    x0, x1 = max(0, xs.min() - pad), min(shape[1], xs.max() + pad + 1)
    o = np.asarray(original.convert('RGBA'), np.float32)[y0:y1, x0:x1]
    grey = (o[..., :3] * o[..., 3:] / 255 + 255 * (1 - o[..., 3:] / 255)).mean(-1, keepdims=True)
    img = np.repeat(grey * 0.5 + 255 * 0.5, 3, -1)
    disk = fl._disk(tol) if tol > 0 else None
    colours = {'agree': (40, 170, 60), 'missed': (220, 30, 30), 'extra': (30, 80, 230)}
    for n in set(ours) | set(refs):
        O = ours.get(n, np.zeros(shape, bool))[y0:y1, x0:x1]
        R = refs.get(n, np.zeros(shape, bool))[y0:y1, x0:x1]
        near_o = ndimage.binary_dilation(O, structure=disk) if disk is not None else O
        near_r = ndimage.binary_dilation(R, structure=disk) if disk is not None else R
        for sel, c, k in [(O & R, 'agree', 0.55), (R & ~O & near_o, 'missed', 0.3), (O & ~R & near_r, 'extra', 0.3),
                          (R & ~near_o, 'missed', 0.85), (O & ~near_r, 'extra', 0.85)]:
            img[sel] = img[sel] * (1 - k) + np.array(colours[c], np.float32) * k
    Image.fromarray(img.round().clip(0, 255).astype(np.uint8)).save(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('folder', nargs='?', default=DEFAULT_DIR)
    ap.add_argument('--only', help='comma-separated names, e.g. Angry,Rosina')
    ap.add_argument('--tol', type=int, default=3, help='edge tolerance in px (default 3)')
    ap.add_argument('--baseline', action='store_true', help='save this run as the baseline to compare against')
    ap.add_argument('--drafts', action='store_true', help='also run faces without a reference and write draft PSDs')
    ap.add_argument('--import', dest='imports', nargs='+', metavar='PSD',
                    help='make test faces and references from hand-made layered PSDs, then stop')
    ap.add_argument('--no-sam', action='store_true')
    ap.add_argument('--no-parser', action='store_true')
    args = ap.parse_args()

    if args.imports:
        os.makedirs(args.folder, exist_ok=True)
        for p in args.imports:
            import_layered(p, args.folder)
        return

    names = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(args.folder, '*.png'))
                   if not p.endswith('.diff.png'))
    if not args.drafts:
        names = [n for n in names if os.path.exists(os.path.join(args.folder, n + '.ref.psd'))]
    if args.only:
        want = [s.strip() for s in args.only.split(',')]
        names = [n for n in names if n in want]
    if not names:
        sys.exit(f'No test faces with a reference (<name>.png + <name>.ref.psd) in {args.folder}')

    quiet = lambda *a, **k: None
    lm = fl.get_landmarker()
    sam = None if args.no_sam else fl.get_sam()
    parser = None if args.no_parser else fl.get_parser()

    results = {}
    for i, name in enumerate(names):
        print(f'Face {i + 1} of {len(names)}: {name} …', flush=True)
        t = time.time()
        src = os.path.join(args.folder, name + '.png')
        im = Image.open(src)
        im.load()
        im = im.convert('RGBA')
        res = fl.split_face(im, lm, quiet, sam, parser)
        if res is None:
            print(f'{name}: no face found')
            results[name] = {'error': 'no face'}
            continue
        character, parts = res
        shape = (im.height, im.width)
        entry = {'composite_diff': composite_diff(im, character, parts), 'seconds': round(time.time() - t)}
        ref_path = os.path.join(args.folder, name + '.ref.psd')
        ours = tool_masks(parts, shape)
        if os.path.exists(ref_path):
            refs = read_reference(ref_path, shape)
            ours = same_parts(ours, refs)
            entry['parts'] = score(ours, refs, args.tol)
            diff_image(im, ours, refs, args.tol, os.path.join(args.folder, name + '.diff.png'))
        else:
            fl.save_psd(os.path.join(args.folder, name + '.draft.psd'), im, character, parts)
            entry['note'] = 'no reference yet - wrote draft.psd'
        results[name] = entry
        print(f'  done in {entry["seconds"]} s', flush=True)

    base_path = os.path.join(args.folder, 'baseline.json')
    base = json.load(open(base_path, encoding='utf-8')) if os.path.exists(base_path) else {}
    report(results, base.get('results', {}))

    run = {'time': time.strftime('%Y-%m-%d %H:%M'), 'tol': args.tol, 'sam': sam is not None,
           'parser': parser is not None, 'results': results}
    with open(os.path.join(args.folder, 'scores.json'), 'w', encoding='utf-8') as f:
        json.dump(run, f, indent=1)
    if args.baseline:
        if os.path.exists(base_path):
            base_res = base.get('results', {})
            base_res.update(results)          # a partial run (--only) updates only its faces
            run['results'] = base_res
        with open(base_path, 'w', encoding='utf-8') as f:
            json.dump(run, f, indent=1)
        print('Saved as baseline.')


def _moods(path):
    """Expressions from a Unity moods file (CharacterFaceProfile): [{group: variant}, ...]."""
    text = open(path, encoding='utf-8').read()
    if '_moods:' not in text:
        return []
    out = []
    for block in text.split('_moods:', 1)[1].split('\n  - Name:')[1:]:
        m = dict(re.findall(r'- Group: (\S+)\s+Rest: ([^\n]*)', block))
        m = {g: v.strip() for g, v in m.items() if v.strip()}
        if m and m not in out:
            out.append(m)
    return out


def import_layered(psd_path, folder):
    """Test faces and exact references from a hand-made layered PSD (see the module text)."""
    from psd_tools import PSDImage
    from psd_tools.api.layers import PixelLayer
    psd = PSDImage.open(psd_path)
    stem = os.path.splitext(os.path.basename(psd_path))[0]
    view = (0, 0, psd.width, psd.height)

    def render(layer):
        im = layer.composite(viewport=view)
        return Image.new('RGBA', psd.size) if im is None else im.convert('RGBA')

    top = {l.name: l for l in psd}
    if 'Pose' not in top:
        print(f'{stem}: no "Pose" layer or group - skipped')
        return
    variants = {g: {l.name[len(g) + 1:]: l for l in top[g] if l.name.startswith(g + ' ')}
                for g in GROUPS if g in top and top[g].is_group()}
    moods_file = os.path.join(os.path.dirname(psd_path), stem + ' Moods.asset')
    moods = _moods(moods_file) if os.path.exists(moods_file) else []
    if not moods:
        common = set.intersection(*(set(v) for v in variants.values())) if variants else set()
        moods = [{g: v for g in variants} for v in sorted(common)]
    order = [l.name for l in psd if l.name in GROUPS]     # bottom to top, as in the PSD
    pose = render(top['Pose'])
    made = 0
    for mood in moods:
        mood = {g: mood.get(g, 'Idle') for g in order}      # a group left out stays at rest
        if any(g not in variants or mood.get(g) not in variants[g] for g in order):
            print(f'{stem}: skipped {mood} (a layer is missing)')
            continue
        vs = [mood[g] for g in order]
        label = vs[0] if len(set(vs)) == 1 else ', '.join(f'{g} {mood[g]}' for g in order)
        name = f'{stem} - {label}'
        img = pose.copy()
        ref = PSDImage.new('RGBA', psd.size)
        for g in order:
            part = render(variants[g][mood[g]])
            img.alpha_composite(part)
            bb = part.getchannel('A').getbbox()
            if bb:
                ref.append(PixelLayer.frompil(part.crop(bb), ref, g, bb[1], bb[0]))
        img.save(os.path.join(folder, name + '.png'))
        ref.save(os.path.join(folder, name + '.ref.psd'))
        made += 1
        print(f'{name}: test face and reference written')
    print(f'{stem}: {made} test faces')


def _fmt(v, b):
    s = f'{v:6.1f}'
    if b is None:
        return s + '       '
    d = v - b
    return s + (f' ({d:+.1f})' if abs(d) >= 0.05 else '       ')


def report(results, base):
    print()
    print(f'{"part":<11}{"error":>15}{"missed":>15}{"extra":>15}   (in % of the reference area; '
          f'change vs. baseline in brackets)')
    total, total_b, n_b = [], [], 0
    for name, e in results.items():
        print(name)
        if e.get('composite_diff', 0) != 0:
            print(f'  WARNING: layers do not reproduce the original (max diff {e["composite_diff"]})')
        if 'parts' not in e:
            print(f'  {e.get("note", e.get("error", ""))}')
            continue
        bparts = base.get(name, {}).get('parts', {})
        for part, r in e['parts'].items():
            if 'note' in r:
                print(f'  {part:<9}{r["note"]}')
                continue
            b = bparts.get(part)
            b = b if b and 'error' in b else None
            print(f'  {part:<9}{_fmt(r["error"], b and b["error"]):>15}'
                  f'{_fmt(r["missed"], b and b["missed"]):>15}{_fmt(r["extra"], b and b["extra"]):>15}')
            total.append(r['error'])
            if b is not None:
                total_b.append(b['error'])
    if total:
        line = f'\nMean error over {len(total)} parts: {np.mean(total):.1f} %'
        if len(total_b) == len(total):
            line += f'  (baseline {np.mean(total_b):.1f} %)'
        print(line)


if __name__ == '__main__':
    main()
