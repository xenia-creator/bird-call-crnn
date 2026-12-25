# PROJECT CONTEXT: Bird Species Identification from Audio (DL AAT)

## Team / course
- Course: Deep Learning AAT, 24AM5PCDEL, BMSCE (AIML, Sem 5)
- Team: Samith M S (1BM24AI143), Sujay S Kumar (1BM24AI170), Sumedh Singh Virk (1BM24AI172)
- Teacher: Dr. Shailashree K Sheshadri
- Submission: 26 Dec 2026. The teacher asks about code more than shapes, so every step must be explainable in the viva.

## Task
Identify bird species from audio recordings. Dataset: BirdCLEF 2024 (Kaggle, xeno-canto recordings), subset of 15 Indian species.
2,988 recordings. Stratified recording-level split 70/15/15, seed 42: train 2,091 / val 448 / test 449. Zero leakage between sets.

## Species: label index order
Verified: identical SPECIES list in bird-preprocessing, bird-crnn and bird-efficientnet.
0 comtai1  Common Tailorbird
1 asikoe2  Asian Koel
2 ruftre2  Rufous Treepie
3 blhori1  Black-hooded Oriole
4 putbab1  Puff-throated Babbler
5 ashpri1  Ashy Prinia
6 whtkin2  White-throated Kingfisher
7 revbul   Red-vented Bulbul
8 comior1  Common Iora
9 junbab2  Jungle Babbler
10 houcro1 House Crow
11 cohcuc1 Common Hawk-Cuckoo
12 rorpar  Rose-ringed Parakeet
13 tibfly3 Tickell's Blue Flycatcher
14 grewar3 Greenish Warbler

## Preprocessing (MUST match exactly at inference)
- librosa.load(path, sr=32000, mono=True)
- 5 s windows = 160,000 samples, non-overlapping: n = len(y) // WIN, a partial last window is dropped.
- Clips shorter than 5 s are LOOPED with np.tile to fill 5 s (not zero padded). See get_windows in bird-preprocessing cell 2.
- Window selection: train used an energy filter (RMS >= 0.5 x max RMS, loudest first, at most 8 per recording).
  Val/test used ONE window: argmax(rms[:3]), the loudest of the first 3 windows. Test results come from that window.
- Log-mel (per 5 s window, so ref=np.max is that window's own peak): n_fft=2048, hop_length=512, n_mels=128,
  fmin=50, fmax=14000, then librosa.power_to_db(S, ref=np.max). Default top_db=80, so range is -80 to 0 dB. Shape (128, 313).
- Log-mels were stored as float16, then cast to float32 when loaded. Inference repeats this cast.
- CRNN input: X = (dB + 80) / 80, then add a channel axis -> (128, 313, 1), range 0-1. Not clipped in bird-crnn
  (a no-op anyway, because of top_db=80).
- EfficientNet input: X = np.clip((dB + 80) / 80 * 255, 0, 255) -> (128, 313, 1), range 0-255. Training clipped;
  the final ensemble in bird-crnn used Xte * 255 unclipped (equivalent).
  The model concatenates the 1 channel to 3 internally and has built-in normalisation, with no Rescaling layer.

## Models (.keras files, Keras 3, originals in models/original/)
| File | Params | Size | Input scale |
|---|---|---|---|
| crnn.keras (CRNN base) | 1.13M | 13.7 MB | 0-1 |
| crnn_reg.keras (CRNN + SpatialDropout, Dropout, AdamW) | 1.13M | 13.7 MB | 0-1 |
| effnet_noaug.keras (EfficientNetB0 fine-tuned) | 4.07M | 47 MB | 0-255 |
| effnet_specaug.keras (EfficientNetB0 + SpecAugment) | 4.07M | 47 MB | 0-255 |

- Loading needs custom_objects={'SpecAugment': SpecAugment}. Copy the EXACT SpecAugment class from bird-crnn cell 1
  (0-indexed; custom keras layer, max_f=12, max_t=25, n=2, returns x unchanged when training=False).
- The training code for effnet_noaug is not in any notebook; only the SpecAugment version is.
- Files are about two-thirds Adam optimizer state. For inference: load_model(..., compile=False).

## CRNN architecture
Input (128,313,1) -> SpecAugment -> 4 conv blocks [Conv2D 3x3 same, BN, ReLU, MaxPool, (+SpatialDropout2D in reg)]
filters 32/64/128/128, pools (2,2),(2,2),(2,1),(2,1) -> Permute((2,1,3)) -> Reshape((78,1024))
-> (Dropout 0.3 in reg) -> Bidirectional(GRU(128, return_sequences=True))
-> attention pooling: Dense(1) -> Softmax(axis=1) -> Dot(axes=1) -> Reshape((256,))
-> Dropout (0.3 base / 0.5 reg) -> Dense(15, softmax)
Training: Adam/AdamW 1e-3, EarlyStopping(val_loss, patience 8, restore best), ReduceLROnPlateau(0.5, patience 3), batch 32, class weights.

## Final ensemble
Plain average of the softmax outputs of all 4 models (equal weights, decided before seeing test).

## Results (held-out TEST set, 449 clips, single window per recording)
| Model | Test acc | Macro F1 |
|---|---|---|
| EfficientNetB0 no aug | 80.9% | 0.756 |
| EfficientNetB0 + SpecAugment | 82.2% | 0.779 |
| EfficientNet ensemble | 83.3% | 0.786 |
| CRNN base | 83.7% | 0.806 |
| CRNN regularised | 85.1% | 0.820 |
| CRNN ensemble | 86.4% | 0.836 |
| FINAL: CRNN + EfficientNet (4 models) | 87.3% | 0.850 |

Final per-species F1: best grewar3 0.97, rorpar 0.96, cohcuc1 0.92; weakest houcro1 0.74 (low precision), ruftre2 0.75 (low recall), comior1 0.76.
The app averages several windows per clip, which has not been benchmarked. Never present 87.3% as the app's accuracy.

## Limitations (for the report)
Weak recording-level labels; single-window evaluation; small classes (11-15 test clips); one split and one seed;
EfficientNet baseline not heavily tuned; clean xeno-canto clips, not soundscapes.
The model always picks one of the 15 species, even for other birds or noise.

## Web app to build
- Drag and drop bird recordings (mp3/wav/ogg). Each becomes playable, then the user runs the model to classify it.
- Backend: FastAPI. Load the 4 models once at startup. POST /predict:
  same preprocessing -> loud 5 s windows -> ensemble -> AVERAGE over windows (multi-window inference)
  -> return top 3 species (code, common name, confidence) and a spectrogram image.
- Frontend: plain HTML, CSS and JS in static/, matching the template in design/.
  Drag and drop, audio player, spectrogram, top 3 with confidence bars.

## Environment
- M2 MacBook Air, Python 3.11, venv in .venv (already installed from requirements.txt).
- TensorFlow 2.21.0 and Keras 3.13.2, same as Kaggle. librosa 0.11.0.
- Plain tensorflow on CPU. Do NOT install tensorflow-metal, it failed earlier with a version mismatch.

## Folders
- models/original/  full .keras files, loaded directly by predict.py (no .keras file is committed to git)
- notebooks/        bird-preprocessing, bird-crnn, bird-efficientnet (read only, they run on Kaggle)
- samples/          test clips (not in git)
- design/           frontend template
- static/           the frontend

## Session plan
1. predict.py: audio file in, top 3 species out
   Decisions: up to 8 windows per clip via the training energy filter; clips under 5 s looped with np.tile;
   float16 cast kept; a fully silent file raises a clear error; models loaded from models/original/.
   Average the 4 models per window, then average across windows.
2. app.py: FastAPI backend
3. static/: frontend from the template, README, viva questions

## Working rules
- Work only on the current session's steps. Build the whole session in one go, then explain:
  what changed, why, how to check it, and viva lines.
- At anything marked DECISION, give me 2 or 3 options with your recommendation and wait.
- If the notebooks disagree with this file, the notebooks win. Tell me what differed.
- Never report a check as passed unless you ran it. Show the output.
- Minimal code, short functions. No extra features or libraries without asking.
- Commit only after I say ok.
- End each session by updating PROGRESS.md: done, decisions, known issues, next.
