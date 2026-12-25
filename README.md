# Bird Call ID: bird species from audio

Deep Learning AAT (24AM5PCDEL), BMSCE, AIML Sem 5.
Samith M S (1BM24AI143), Sujay S Kumar (1BM24AI170), Sumedh Singh Virk (1BM24AI172).

A web app that identifies 15 Indian bird species from a recording. You drop in an mp3, wav or ogg file,
listen to it, click Classify, and see the top 3 species with confidence bars and the spectrogram
the model looked at.

## Setup
Python 3.11 on macOS (CPU only). The 4 trained models are included in `models/original/`
(`crnn.keras`, `crnn_reg.keras`, `effnet_noaug.keras`, `effnet_specaug.keras`, about 120 MB in total),
so cloning is enough.
```
git clone https://github.com/xenia-creator/bird-call-crnn.git
cd bird-call-crnn
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Run
From the project folder:
```
.venv/bin/uvicorn app:app --port 8000
```
Open http://127.0.0.1:8000. Loading the models takes about 10–20 s at startup.

**Try a sample (optional):** `samples/` is not in git, and the app works without it. To use it, create a
`samples/` folder in the project and put clips in it named `<species code>_<anything>.ogg`, `.mp3` or `.wav`
(for example `houcro1_XC198765.ogg`; the codes are listed in `predict.py`). They show up under the upload
area in "Try a sample", where each one can be played and classified. A sample goes through exactly the same
path as an upload: the browser downloads the clip, sends it to `POST /predict`, and the result also shows the
actual species with a tick or cross. Files whose name does not start with a known code are ignored. If the
folder is missing or empty, the section is hidden.

Command line, without the web app: `.venv/bin/python predict.py path/to/clip.ogg [more files...]`

## How it works
1. **Load audio** with librosa: mono, 32 kHz. Clips under 5 s are looped to fill 5 s.
2. **Cut 5 s windows** (non-overlapping) and keep the loud ones: windows with RMS at least half of the
   loudest window, loudest first, at most 8. This is the same energy filter used to build the training set.
3. **Log-mel spectrogram per window:** 128 mel bands, 50 Hz to 14 kHz, n_fft 2048, hop 512, in dB relative
   to the window's own peak (-80 to 0 dB), giving shape (128, 313).
4. **Four models:** two CRNNs (CNN blocks, then a bidirectional GRU, then attention pooling), fed 0–1 input,
   and two fine-tuned EfficientNetB0s, fed 0–255 input.
5. **Ensemble:** the 4 models' softmax outputs are averaged for each window, then averaged across the windows.
   The app returns the top 3. If the top score is under 50%, it shows a "not sure" message.

Files: `predict.py` holds the preprocessing and the ensemble (functions copied from the Kaggle notebooks),
`app.py` is the FastAPI backend (`POST /predict`, `GET /samples`, the sample audio and the static frontend), and `static/` holds the HTML, CSS and JS.
`notebooks/` has the Kaggle training notebooks.

## Results (held-out test set, 449 recordings, one window per recording)
| Model | Test accuracy | Macro F1 |
|---|---|---|
| EfficientNetB0, no augmentation | 80.9% | 0.756 |
| EfficientNetB0 + SpecAugment | 82.2% | 0.779 |
| CRNN base | 83.7% | 0.806 |
| CRNN regularised | 85.1% | 0.820 |
| **All 4 models (final)** | **87.3%** | **0.850** |

Strongest species: Greenish Warbler (F1 0.97) and Rose-ringed Parakeet (0.96). Weakest: House Crow (0.74),
Rufous Treepie (0.75) and Common Iora (0.76).

These numbers come from one window per recording. The app averages up to 8 windows, and that setup
has **not** been benchmarked, so 87.3% is not the app's measured accuracy.

## Limitations
- The model always picks one of the 15 species, even for other birds, people or noise. A low confidence score is
  the only hint, and it is not reliable.
- Training labels are per recording, but a 5 s window may not contain the labelled bird.
- Small classes (11–15 test recordings for some species), one train/val/test split and one random seed.
- Trained on fairly clean xeno-canto recordings, not noisy field soundscapes.
- The EfficientNet baseline was not heavily tuned.
- On-device preprocessing was not compared number-for-number with the Kaggle notebooks.
