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
