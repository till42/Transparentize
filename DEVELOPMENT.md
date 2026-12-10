# Transparentize – development notes

Status as of 2026-12-10. Written as a handover for developers and AI assistants. For user
instructions, see `README.txt`.

## Purpose

This is a Windows desktop tool for a 2D adult game project ("Gingerbread House"). It is used for
character art in a painted anime/cartoon style, with thin dark outlines and soft shading.

1. **Background removal:** it cuts characters out of their (mostly light, paper-like) background
   and saves transparent PNGs.
2. **Layered PSD (optional):** it splits the face into layers so expressions can be swapped or
   animated:
   - `Character`: the full figure with a *blank face* (eyes, brows and mouth painted over)
   - one layer each for `Mouth`, `Eye R`, `Eye L`, `Brow R`, `Brow L` (R/L = the character's side)
   - a hidden `Original face` layer for reference

The PSD must open in **Affinity** (Dom, a co-developer, has no Photoshop) as well as Photoshop.
The project is shared via a public GitHub repo (`till42/Transparentize`, no licence, on purpose).

## Files

| File | Role |
| --- | --- |
| `Start.bat` | Creates a venv in `%LOCALAPPDATA%\Transparentize\venv`, installs `requirements.txt` when it changes, and starts the GUI |
| `Transparentize.pyw` | tkinter GUI (folder in, folder out, options, a "Layered PSD" checkbox, a log) |
| `transparentize_core.py` | Background removal (`cut_out`) and the batch driver (`process_folder`) |
| `face_layers.py` | Face splitting and PSD writing (`split_face`, `save_psd`, `make_psd`); also runs as a CLI: `python face_layers.py in.png [out.psd]` |
| `README.txt` | User documentation |

Outputs go into a `Transparent/` subfolder next to the input images. Each run overwrites them.

## Pipeline

### 1. Background removal (`transparentize_core.cut_out`)

This part works well; the user is happy with it.

- An **AI mask** from rembg (`isnet-anime`) gives the rough cutout.
- **Colour keying** against the estimated paper colour in an uncertain band (`BAND` = 45 px)
  around the AI edge.
- **Peeling:** light paper pixels outside the outline are removed (`PEEL`).
- **Edge unmixing** (`EDGE` = 4 px) removes the paper colour from semi-transparent edge pixels.
- **Fixes from earlier feedback:**
  - tinted light backgrounds
  - thin remnants of paper
  - see-through gaps in closed thin lines
  - notch filling (grey closing with a 7×7 disk plus Gaussian blur)
  - alpha smoothing on the edge
  - white specks in dotted outlines recoloured from the nearest drawn pixel

### 2. Face split (`face_layers.split_face`)

All work happens on a crop around the face. `F` is the face size in pixels, and every distance
scales with it.

1. **Landmarks:** MediaPipe FaceLandmarker gives 478 points, including the iris centres 468 and
   473. `PARTS` maps each part to its landmark indices.
2. **Search regions:** each part gets a core (the landmark hull) and a region (`REACH` × F).
   - Brows are extended upwards, because drawn brows sit higher than the landmark model expects.
   - Eyes may reach into the brow area (`EYE_INTO_BROW`). Brows may also reach into the eye area,
     but eyes are cut first.
3. **Skin model:**
   - skin is anything near the hue of `SKIN_SPOTS` (cheeks, forehead and similar)
   - a smooth skin field `S` estimates what the face looks like without the parts
   - the difference `D` to `S` is measured with the thresholds `LO` = 16 and `HI` = 42
4. **Hair detection (rules):**
   - `hairy`: strong strokes outside the regions, grown a short way inward
   - `hair_mass`: thick dark masses connected to `hairy`
5. **Face parser (AnimeSeg, new):** gives per-pixel probabilities for hair, eye and brow.
   - Pixels it labels as hair are added to `hair_mass` and `hairy`.
   - Eyes are limited to the parser's eye area, dilated by 0.012 F.
   - Brows drop pixels the parser labels as hair or eye.
   - A guard skips this when it would remove more than 60 % of a part.
6. **Per part** (order: Eye R, Eye L, Mouth, Brow R, Brow L; each part claims its pixels):
   - **Eyes:**
     - start from dark strokes, then add whitish light areas (eye whites) the outline encloses
     - remove skin wedges and light warm pixels
     - prune thin hair strands (`_prune_strands`)
     - **lash growth:** propagate along connected dark strokes up to 0.03 F
   - **Mouth:**
     - strong strokes, grown into weaker, darker differences (lips)
     - plus enclosed areas (teeth, inside of the mouth)
     - trim the light rim, then open and close the mask
   - **Brows:** dark, thin strokes; not light pixels, not thick masses. Keep the biggest piece near
     the landmarks.
7. **SAM 2.1** (`facebook/sam2.1-hiera-large`, via transformers):
   - **Mouth and brows** (`SAM_PARTS`): SAM is prompted with points from the rule-based mask, the
     lip midpoints and the iris; the other parts' centres are "not this" points. The result is
     kept where both agree (`_sam_cleanup`).
   - **Eyes:** SAM only adds eye white that the region cut off, and limits how far the eye reaches
     into the brow area.
   - SAM's raw output is smoothed before thresholding, because its masks are grainy.
8. **Alpha:** `_part_alpha` computes per-pixel coverage of the part. A pixel counts as part of the
   layer where alpha > 0.02.
9. **Blank face:**
   - the cover area is the parts dilated by about 0.002 F
   - the fill uses OpenCV Navier-Stokes inpainting near the edge of the hole (it continues outlines
     and shading)
   - deeper inside it blends into a smooth skin fill (pull-push from plain skin)
10. **Layers:**
    - each part layer holds the **original RGBA pixels** of a padded box around the part
    - its **layer mask** covers the part's painted-over area plus 4 px, feathered outward
    - so `Character` plus all part layers reproduce the original **exactly**; this is checked in
      testing, with a max pixel difference of 0
    - users fix mistakes by painting the mask white or black

### 3. PSD writing (`save_psd`)

- Uses psd-tools 1.27: `PixelLayer.frompil` and `layer.create_mask`.
- The merged composite is RLE-compressed. A file is about 50 MB at 2349×6605.
- Verified with psd-tools. An earlier version without masks was verified in Affinity; the masked
  version was **not** opened in Affinity yet.

## Models (downloaded on first use)

| Model | Size | Where it is cached | Used for |
| --- | --- | --- | --- |
| rembg `isnet-anime` | ~170 MB | `%USERPROFILE%\.u2net` | background mask |
| MediaPipe FaceLandmarker | ~4 MB | `%USERPROFILE%\.transparentize` | landmarks |
| SAM 2.1 hiera-large | ~900 MB | `%USERPROFILE%\.cache\huggingface` | mouth and brow cleanup, eye white |
| AnimeSeg Mask2Former v4 (`suzukimain/AnimeSeg`) | ~870 MB | `%USERPROFILE%\.cache\huggingface` | hair, eye and brow labels |

**AnimeSeg notes**
- It has **no licence statement**. The user decided to use it for evaluation without asking the
  author. Before any production use, ask the author for permission.
- The checkpoint was saved with an older transformers version. `_parser_key` maps its Swin
  backbone weight names (`attention.self.query` → `attention.q_proj` and so on). The
  `anime_seg` pip package is not used, because its own loader fails with transformers 5.
- Its input is a 768×768 square (the face crop padded with white), so its labels are coarse. They
  are used only to decide which part a pixel belongs to, never for edges.
- Classes: 0 background, 1 skin, 2 face, 3 hair, 4 left eye, 5 right eye, 6 left brow, 7 right
  brow, 8 nose, 9 mouth, 10 clothes, 11 accessory.
  - The model mixes up left and right; the code merges both sides.
  - The mouth area often comes out as class 11.

## Performance (CPU, the user's PC)

| Step | Time |
| --- | --- |
| Cutout | ~50 s per 6K image |
| Face split + PSD | ~45–50 s per image (SAM ~6–7 s per part, parser ~5 s) |
| Model load, cached | ~10 s |

Peak memory for the face split with SAM was measured at ~3 GB on a 2349×6605 image.

## Test setup (not in the repo)

These files live in a session scratchpad and may be gone:
- **Test images:** six Gretel expressions (`Angry`, `Aroused`, `Happy`, `Sad`, `Shy`,
  `Surprised`), already cut out, plus `Rosina`, a different character with a hat, white hair and
  dark lips.
- **Comparison sheet script:** blank face, all layers together on magenta, and each layer. It also
  prints the pixel difference between the composite and the original, which must be 0.

To recreate this: run `split_face` on transparent PNGs, composite the layers with mask × alpha
over `Character`, and compare against the input.

## Known problems (open)

The user's verdict: the mouth is quite clean, but **lashes and brows are still a big problem**,
especially where they overlap hair or fade out.

1. **Angry (frowning brows that touch the eyes):**
   - the right brow mostly ends up on the `Eye R` layer
   - the parser itself labels that area as eye
   - `Brow R` is only a small chunk
   - the left brow is fine since the parser was added
2. **Brows that fade into the hair:** if the parser calls the brow hair, it stays on the base.
   - for example Aroused's right brow, which the parser labels as face and hair
   - Rosina's right brow is only a small triangle
3. **Lashes over hair:** they can't be separated, because the pixels are ambiguous. The blank face
   there is a guess, and a light smudge remains where Aroused's lashes cross the face outline.
4. **Blank face quality:**
   - it is plausible, but can look blurry or patchy on large holes
   - Surprised has a dark smudge beside the left eye (lash remains at the edge feed into the
     inpainting)
5. **Small hair spikes** still remain on some brow layers (Surprised, much less than before).
6. **Skin rim on layers:** viewed alone, every layer shows a thin rim of skin. This is by design,
   so the layers always fully cover the repaint.
7. **Low-resolution / cel-shaded art:** brows catch hair strands and the mouth comes out in pieces
   (tested once, earlier).
8. **Masked PSD not verified in Affinity yet.**

## Approaches tried and their outcome

| Approach | Result |
| --- | --- |
| Hand-tuned rules (colour difference, thickness, enclosure, pruning) | Good base, but each fix for one face broke another |
| SAM 2.1 as full replacement / with landmark-only prompts | Brows failed (the landmarks sit too low); eyes no better |
| SAM 2.1 as cleanup (kept where it agrees with the rules) | Helps mouth and brows; on eyes it cut off lashes |
| SAM multimask selection | Worse (picked bad candidates) |
| Layer masks with original pixels | Solved the seams for good; makes hand fixes easy |
| Pull-push skin fill only | Blurry, flat blobs that ignore outlines |
| Navier-Stokes inpainting only | Continues edges, but smears large holes |
| Inpainting at the edge + smooth fill inside | Current; clearly better |
| AnimeSeg face parser | Very good for hair and eyes; brows unreliable; current |

## Ideas not tried yet

- **Brows ordered before eyes, or joint assignment:** pixels that both eye and brow claim go by the
  parser's probability, with a fallback on stroke thickness and direction.
- **Use the parser's brow probability more** when it is confident. Today it only removes pixels;
  it could also add brow pixels the rules missed.
- **Hair as its own layer** (from the parser's hair label) for animation or for occluding the face.
- **Generative inpainting** (a diffusion model) for the blank face. It would look much better, but
  it is heavy and needs a GPU in practice. If the art is AI-generated, the blank face could be
  generated at the source instead.
- **Fine-tuning or another parser.** Photo-trained parsers (CelebAMask-HQ) don't fit this art
  style, and no other anime parser with brow classes was found.

## Collaboration

- **Repo:** `https://github.com/till42/Transparentize` (public, no licence, on purpose). Commits use
  the author's GitHub noreply address.
- **Dom** updates with `git pull` or a ZIP download. `Start.bat` installs changed requirements on
  the next start.
- **Workflow so far:** the user tests the results on real images (mostly `Aroused.psd`) and reports
  numbered issues; changes are checked on all seven test faces before committing. Push only when
  the user says so.
