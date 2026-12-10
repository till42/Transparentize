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
| `Transparentize.pyw` | tkinter GUI (folder in, folder out, options, a "Layered PSD" checkbox, scoring buttons, a log) |
| `transparentize_core.py` | Background removal (`cut_out`) and the batch driver (`process_folder`) |
| `face_layers.py` | Face splitting and PSD writing (`split_face`, `save_psd`, `make_psd`); also runs as a CLI: `python face_layers.py in.png [out.psd]` |
| `score.py` | Scores the face split against hand-corrected reference PSDs (see *Test setup and scoring*) |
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
- Verified with psd-tools, and the masked version opens fine in Affinity (checked by the user on
  2026-12-10).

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

## Test setup and scoring

`score.py` scores the face split against references that show the right answer, so a change can
be checked on all test faces at once and nothing gets worse unnoticed.

**Test folder:** `2D Art/Transparentize Tests/`, next to the repo (on Google Drive, not in the
public repo). A test face is `<name>.png` (the input) plus `<name>.ref.psd` (the answer). Only
faces with a reference are scored.

**References from Dom's Unity PSDs (current test set).** Dom cut the expressions by hand for the
game: `D:\Projects\Gingerbread Whorehouse\Gingerbread House\Assets\Scene Assets\Shared\Characters\2D\Gretel`.
- Each PSD holds one pose: a `Pose` layer or group with a blank face, and groups `Mouth`, `Eyes`,
  `Brows` with one layer per variant (`Eyes Angry`, `Brows Up`, ...). Both eyes are on one layer,
  and so are both brows. `<psd name> Moods.asset` says which variants make up an expression, e.g.
  Surprised = Brows Up + Eyes Surprised + Mouth Surprised.
- They are **not** the same drawings as the 6K dialog faces (the head was redrawn for each outfit),
  so they can't be laid over those.
- Instead, `score.py --import <psd>` (GUI: *Add test faces from a layered PSD*) puts the pose and
  one expression's layers together into a test image and keeps those layers as the exact answer.
- Imported so far: `Gretel Stand Back Shirt` (8 expressions) and `Gretel Kneel Side Undies` (7),
  15 test faces. Their faces are smaller (about 300 px) than the 6K dialog art.
- They are scored as `Eyes`, `Brows` and `Mouth` (the tool's left and right parts are joined). The
  exact cut-outs are grown by 5 px, because the tool's masks cover the part plus a few pixels.
- Dom's layers also hold some skin around the parts: eyelid shading on `Eyes`, frown wrinkles on
  `Brows`. That's part of the target.

**References corrected by hand** also work: `python score.py --drafts` writes `<name>.draft.psd`
for faces without a reference. Correct its layer masks in Affinity and export it as
`<name>.ref.psd`. The six 6K Gretel expressions and Rosina are in the folder without references.

**Running it:** in the GUI, the *Testing (face layers)* section has **Score**, **Score and save as
baseline**, **Add test faces from a layered PSD** and **Open test folder**. They run `score.py` in
its own process (Cancel stops it) and show its report in the log. From the command line, use the
venv's Python (`%LOCALAPPDATA%\Transparentize\venv\Scripts\python.exe`):
- `python score.py`: all faces with a reference. `--only <names>` for some faces; `--no-sam` and
  `--no-parser` to switch models off.
- `python score.py --baseline` saves the run as `baseline.json`. Later runs print the change
  against it in brackets.

**What it measures,** per part, in % of the reference area:
- `missed`: reference pixels more than `--tol` px (default 3) outside the tool's mask
- `extra`: tool pixels more than `--tol` px outside the reference
- `error` = missed + extra (0 is perfect)
- the tolerance ignores small differences along the edge
- it also checks that `Character` plus the layers reproduce the original exactly (max pixel
  difference 0) and warns if not.

**`<name>.diff.png`** shows the differences on the face: green = agreed, red = missed, blue =
extra; pale colours are within the tolerance.

**Baseline (2026-12-10):** mean error 15.6 % over 45 parts (15 faces × Eyes, Brows, Mouth).
- The worst parts are brows in frowning or raised expressions (Stand Back Angry 59 %, Kneel
  Surprised 67 %). There the tool misses the frown wrinkles and gives part of the brow to the eyes.
- The other large misses are the soft colour around the parts that Dom cuts too: eyeshadow and
  lids (Kneel Aroused eyes 34 %) and colour around the lips (Kneel Aroused mouth 46 %). The tool
  only takes the strokes. When expressions are swapped, that colour must go with the part.
- Errors are almost all `missed`; the tool rarely takes too much.

**Rule:** a change goes in only if the mean error goes down and no face gets clearly worse. The
blank face isn't scored; check it by eye.

## Goal: one PSD per pose with all expressions

The user's target is Dom's format (see above): **one PSD per pose**, with one blank face (`Pose`)
and groups `Mouth`, `Eyes`, `Brows` holding a variant layer per expression, named
`<group> <expression>`. Unity's PSD importer and sprite library swap the variants. Today the tool
writes one PSD per expression image, with separate left/right layers and layer masks. Still to
work out: one blank face for all expressions, both sides on one layer, and whether Unity needs
cut-out pixels instead of layer masks (Dom's variant layers have no masks).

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
