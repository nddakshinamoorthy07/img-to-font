# Image-to-Font Site: Design (v1)

Date: 2026-12-16

## Intent and why
Graphic designers see lettering they love in an image and want to write their own text in that style. The site takes an uploaded image, builds a full-alphabet font in that style, extracts the colour palette, and lets the designer edit their own text in the site with that font and those colours.

## Goals
- Upload one image (PNG/JPG).
- Backend finds and traces the letters present in the image into vector glyphs.
- Backend produces a full alphabet (A-Z, a-z, 0-9, basic punctuation). Letters missing from the image are borrowed from the closest open-source font, adjusted to match stroke weight, slant and width. (builder's call: closest font chosen by comparing measured weight/slant/width of traced letters to a bundled set of open-source fonts, e.g. Google Fonts with OFL licences.)
- Backend extracts a colour palette (dominant colours, plus light/dark variants of each).
- Backend reports text settings: weight, slant, letter spacing, line height estimates.
- Frontend: text editor where the designer types text, rendered in the generated font and palette. Colour of text and background selectable from the palette.
- Similar-fonts browser: bundled open-source fonts are tagged by category (serif, sans, script, display, handwritten, etc.) and ranked by similarity to the uploaded image. Designer browses closest matches per category and can type their text in any of them.
- Export result as PNG or SVG. Copy palette (hex codes).
- If letter recognition fails (fewer than the minimum letters found), show a clear error and suggest a cleaner image. Manual letter fixing is out of v1 (assistant's call, marked for user check). The similar-fonts browser still works in this case.

## Phase 2 (planned, not v1): AI model
- Train or fine-tune a font style model on many fonts plus synthetic blends (mixing weights, widths, slants, interpolating between fonts) to get a "style space". Uploaded image maps to a point in that space; the model draws the full alphabet and can generate new original fonts per category near the image's style.
- Needs a GPU server; output is raster and gets traced to vectors. Prefer fine-tuning an existing open-source model over training from scratch.
- "Exact" is a goal, not a guarantee; unique hand-lettering will only be approximated.

## Non-goals (v1)
- User accounts, saved projects, history.
- Downloadable/installable font files (TTF/OTF).
- AI font-generation model and generating new original fonts (Phase 2, see above).
- Multiple-image upload, non-Latin scripts.

## Anti-goals
- Claiming "exact" for letters that were borrowed. The UI must mark which letters were traced from the image and which were borrowed.
- Output that looks broken for messy/ornate input; fail clearly instead (see Constraints).

## Constraints
- Uploaded images may show commercially licensed fonts. Site must show a short notice: generated fonts are for preview/inspiration; user is responsible for rights to the source lettering. Images are not stored after processing (nothing persisted in v1).
- Letter finding works best on clean, high-contrast lettering. If fewer than a minimum number of letters (builder's call: 5) are found, show a clear message and suggest a cleaner image.
- Upload limits: file type and size checked at the backend (builder's call: 10 MB max).
- Processing should finish in seconds on a normal CPU server (no GPU).

## Approaches considered
- **A. Trace and borrow.** Trace letters present; borrow and adjust closest open-source font for the rest. Cheap, fast, predictable; missing letters close, not exact.
- **B. AI font-generation model.** Best style match, but needs GPU, quality varies, output is raster, most work and cost.
- **C. Hybrid.** Start with A, add B later for missing letters.
- **Chosen: C, starting with A** (by the user). Tracing is needed by B anyway, so nothing is wasted.

## How it gets made (assistant's calls, not user-agreed)
- Web frontend with the text editor; Python backend for image work.
- Backend: OpenCV for finding letters, potrace-style tracing to vectors, k-means clustering for colours.
- Glyphs sent to frontend as SVG paths; frontend lays out text from them.
- Stateless: no database, no storage.

## Left to the builder
- Exact libraries, project layout, hosting.
- How letters are recognised (which character each traced shape is). Builder must pick and justify; this is the riskiest step (OCR on stylised letters).
- Thresholds (min letters, size limits), palette size.
- UI visual design.

## Success
A designer uploads a clean lettering image and within seconds types their own sentence in a convincingly similar style, with a usable palette, and exports it.
