TRANSPARENTIZE – transparent backgrounds for whole folders
===========================================================

Start
-----
Double-click  Start.bat

On the very first start the app sets itself up (its own Python environment in
%LOCALAPPDATA%\Transparentize\venv, approx. 5 minutes). The environment is deliberately kept
outside the app folder, so the app can live in Google Drive / OneDrive / Dropbox.
On the first run the AI model (approx. 170 MB) is downloaded once to %USERPROFILE%\.rembg.
After that everything runs offline.

Requirement: Python 3.10 to 3.13 (python.org or Miniconda).

How to use
----------
1. Choose the input folder
2. Output folder: by default the subfolder "Transparent" inside the input folder
3. Options:
   - Trim empty margins
   - Same crop for images of the same size -> all expressions of a character stay aligned
     and can simply be swapped in Unity
   - Output size (100/75/50/25 %), e.g. 50 % saves a lot of GPU memory in Unity
   - Layered PSD (see below)
4. Click "Start"

Originals are never changed. The results are PNG files with transparency.

Layered PSD with face parts
---------------------------
With "Also save a layered PSD" ticked, every PNG also gets a .psd next to it
(opens in Affinity, Photoshop, Krita, GIMP, Photopea). Layers, bottom to top:
   Original face (hidden)   the untouched face, as a reference for touch-ups
   Character                the character with a blank face (eyes, brows, mouth painted over)
   Mouth, Eye R, Eye L, Brow R, Brow L
                            each facial part on its own layer, at its original position - move,
                            scale or swap them with the same part of another expression
                            (R/L = the character's right/left)
Each part is cut out by a LAYER MASK. If a cut is not right, fix it with a brush on the mask:
paint white to bring back something that was missed (e.g. a lash), black to remove something
that does not belong (e.g. a hair tip). The layer holds the picture around the part, so painting
white shows the original drawing. The mask always covers the whole painted-over area of the
Character layer (plus a thin rim of skin), so with all layers visible the picture looks exactly
like the original. If you paint the mask black near the part's edge, the painted-over skin
underneath shows - touch up the Character layer there too.

The face is found automatically (face model, approx. 4 MB, downloaded once to
%USERPROFILE%\.transparentize). Segment Anything 2 (by Meta) then double-checks every part and
cuts off hair tips and skin bits (model approx. 900 MB, downloaded once on the first PSD run to
%USERPROFILE%\.cache\huggingface; it adds roughly half a minute per image). Works best when the
face is clearly visible; with hats, hair strands across the eyes or strongly stylised faces some
parts may need a quick touch-up on the mask. If no face is found, only the PNG is saved.
An anime face parser (AnimeSeg by suzukimain, approx. 870 MB, downloaded once on the first PSD
run) tells hair from lashes and brows. It has no licence statement yet - it is used here for
evaluation only.
After updating the app, the first start installs the new packages once (a few minutes; the
Segment Anything packages are approx. 1 GB).

What it is for
--------------
Artwork with a dark outline on a plain background: light/white paper or a coloured
backdrop such as a green screen (the background colour is detected automatically).
Only on busy, non-plain backgrounds the app falls back to a simpler AI mode (shown in the
log); results are less clean then.

Tip: ask Mage for a simple, light, plain background right away.

Command line (no window)
------------------------
%LOCALAPPDATA%\Transparentize\venv\Scripts\python.exe transparentize_core.py "C:\path\to\folder" ["C:\output"] [--psd]

Troubleshooting
---------------
- "Python was not found": install Python and tick "Add python.exe to PATH".
- Redo the setup: delete the folder %LOCALAPPDATA%\Transparentize\venv, then run Start.bat again.
- Log for troubleshooting: %LOCALAPPDATA%\Transparentize\transparentize.log
- Very large images need a lot of memory (a 6K image needs approx. 4–6 GB for the cutout;
  making the PSD with Segment Anything took approx. 3 GB on a 2300 x 6600 image).
