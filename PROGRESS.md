# Progress

## Session 1: predict.py (25 Dec 2026)

### Done
- Read all 3 notebooks; corrected CLAUDE.md (tiling not zero pad, window cutting, val/test window rule,
  per-window power_to_db, float16 storage, clipping, SpecAugment cell number, EffNet param count).
- predict.py: get_windows, logmel, SpecAugment copied verbatim; energy filter (max 8 windows);
  4-model average per window, then average over windows; prints top 3.
- All 4 models in models/original/ load with compile=False. effnet_noaug has no SpecAugment layer.
- Ran predict.py on the 15 clips in samples/ (one per species): all 15 predicted correctly (user-reported run).
  The clips are probably mostly from the training split, so this is a sanity check, NOT an accuracy figure.

### Decisions
- Max 8 windows per clip, using the training energy filter.
- Clips under 5 s looped with np.tile, as in the notebook.
- float16 cast kept.
- Silent or empty file -> ValueError with a clear message.
- Models loaded from models/original/; no .keras files in git; no slim copies.
- Dropped: the Kaggle comparison cell and numeric slim-vs-original checks.

### Known issues
- Not checked against Kaggle outputs, so preprocessing parity on this Mac (librosa/audio decoder) is unverified.
- The 15/15 sample result likely includes training clips; test-split clips are needed for a fair check.
- Multi-window accuracy is not benchmarked. 87.3% is single-window test accuracy, not the app's.
- Full .keras files include optimizer state (~2/3 of size); fine for now, loads take a few seconds.

### Next
- Session 2: app.py (FastAPI), loading the models once via predict.load_models().
- Check samples/ filenames against split_assignment.csv to see which clips are from the test split.

## Session 2: web app (25 Dec 2026)

### Done
- app.py (FastAPI): models loaded once in lifespan; plain-def POST /predict saves the upload to a temp file,
  validates, predicts and always deletes it; returns top3, windows_used (loudest first), low_confidence
  (top < 0.5) and a base64 PNG spectrogram of the loudest window; static/ served at /.
- Errors: 415 wrong extension, 413 over 25 MB, 422 corrupt or undecodable, 422 silent.
- static/: index.html, style.css, app.js. Plain JS, no build step. Styled from design/ tokens
  (colours, Inter, cards, buttons, dropzone, progress bars, callouts).
  Files play locally from an object URL before upload; Classify per file; loading skeleton; errors; "not sure" note.
- README.md; design/ added to .gitignore. predict.py unchanged.
- curl results: ashpri1_XC592377 99.97% (100.0%), cohcuc1_XC649199 37.4% low_confidence true,
  houcro1_XC198765 81.6%; .txt renamed to .mp3 -> 422; silent wav -> 422; .txt -> 415; 27 MB -> 413.
  No temp files left behind.

### Decisions
- app.py calls predict.pick_windows itself to get the loudest window for the spectrogram, so predict.py stays
  unchanged. Cost: each upload is decoded twice.
- Spectrogram colour map: white -> page blue -> near-black, matching the page.
- File type is checked by extension; content is checked by trying to decode it.

### Known issues
- The page was not checked in a browser this session (Chrome extension not connected). JS syntax and static
  serving checked only. Drag and drop, playback and the result layout still need a manual check.
- Double decode per request (see Decisions).
- The 25 MB limit is checked after the upload is received, so a huge upload is still fully sent first.
- Inter font isn't bundled; falls back to the system font.

### Next
- Manually test the page in a browser, including several files and an error case.
- Session 3 leftovers: viva questions.

## Session 2b: "Try a sample" section (25 Dec 2026)

### Done
- app.py: GET /samples lists clips in samples/ whose filename starts with a species code (filename, code, name);
  samples/ mounted as static files at /samples (check_dir=False, so the app still starts without the folder).
  Both are registered before the / mount. /predict and predict.py unchanged.
- static/: "Try a sample" card below the upload area and file list. 15 small cards, each with play/pause,
  common name, code and Classify. Classify downloads the clip, wraps it as a File and goes through the same
  addFile -> classify -> POST /predict path as an upload. The result also shows "Actual: <name>" with a tick or cross.
  Only one <audio> plays at a time (a capture-phase 'play' listener pauses the others). Section hidden if
  /samples returns nothing.
- README.md updated.
- Checks run (curl, on port 8001): GET /samples -> 15 items; all 15 clips served as audio/ogg, byte counts
  match disk; ../ traversal -> 404; all 15, downloaded from /samples then posted to /predict -> 15/15 correct
  (sanity check only; clips probably include training data). Missing or empty samples dir -> [];
  the static mount with check_dir=False doesn't crash on a missing dir.

### Known issues
- Still no browser check (Chrome extension not connected): sample cards' layout, play/pause icons,
  one-at-a-time playback, scroll-to-result and the tick/cross are untested in a real page.
- Clips with an unknown or missing species prefix are silently left out of /samples.
