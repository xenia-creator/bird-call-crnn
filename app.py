"""FastAPI backend: POST /predict takes one audio file, returns top 3 species and a spectrogram."""
import base64
import io
import os
import shutil
import tempfile
from contextlib import asynccontextmanager

import matplotlib
matplotlib.use('Agg')                       # draw to memory, no window
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import librosa.display
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles

import predict as P

ALLOWED = {'.mp3', '.wav', '.ogg'}
MAX_BYTES = 25 * 1024 * 1024
LOW_CONF = 0.5
SAMPLES_DIR = 'samples'
# white (quiet) -> page accent blue -> near-black (loud), to match the frontend colours
CMAP = LinearSegmentedColormap.from_list('page', ['#ffffff', '#eef2fd', '#b8c8f8', '#2f5bea', '#101828'])


@asynccontextmanager
async def lifespan(app):
    app.state.crnn, app.state.effnet = P.load_models()   # once, at startup
    yield


app = FastAPI(lifespan=lifespan)


def check_upload(file):
    """Reject wrong file types and files over 25 MB before doing any work."""
    ext = os.path.splitext(file.filename or '')[1].lower()
    if ext not in ALLOWED:
        raise HTTPException(415, 'Unsupported file type. Use mp3, wav or ogg.')
    if file.size is not None and file.size > MAX_BYTES:
        raise HTTPException(413, 'File is larger than 25 MB.')
    return ext


def spectrogram_png(window):
    """Plot the log-mel the model sees for one window, with time and frequency axes, as base64 PNG."""
    dB = P.logmel(window).astype(np.float32)
    fig, ax = plt.subplots(figsize=(8, 3), dpi=110)
    img = librosa.display.specshow(dB, sr=P.SR, hop_length=512, x_axis='time', y_axis='mel',
                                   fmin=50, fmax=14000, cmap=CMAP, ax=ax)
    cbar = fig.colorbar(img, ax=ax, format='%+.0f dB', pad=0.01)
    cbar.ax.tick_params(colors='#475467', labelsize=8)
    cbar.outline.set_edgecolor('#e4e7ec')
    for spine in ax.spines.values():
        spine.set_color('#e4e7ec')
    ax.tick_params(colors='#475467', labelsize=8)
    ax.set_xlabel('Time (s)', color='#475467', fontsize=9)
    ax.set_ylabel('Frequency (Hz)', color='#475467', fontsize=9)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format='png')
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


@app.post('/predict')
def predict_endpoint(file: UploadFile):
    """Save the upload to a temp file, validate it, run the ensemble, always delete the temp file."""
    ext = check_upload(file)
    fd, path = tempfile.mkstemp(suffix=ext)
    try:
        with os.fdopen(fd, 'wb') as out:
            shutil.copyfileobj(file.file, out)
        if os.path.getsize(path) > MAX_BYTES:
            raise HTTPException(413, 'File is larger than 25 MB.')
        try:
            wins, _ = P.pick_windows(path)             # decodes and checks for silence
        except ValueError as e:
            raise HTTPException(422, str(e).split(': ')[-1].capitalize() + '.')
        except Exception:
            raise HTTPException(422, 'Could not read this file as audio. It may be corrupt.')
        top3, keep = P.predict(path, app.state.crnn, app.state.effnet)
        return {
            'top3': [{'code': c, 'name': n, 'confidence': round(p, 4)} for c, n, p in top3],
            'windows_used': keep.tolist(),             # loudest first, 5 s each
            'low_confidence': top3[0][2] < LOW_CONF,
            'spectrogram': spectrogram_png(wins[0]),   # the loudest window
        }
    finally:
        os.remove(path)


@app.get('/samples')
def list_samples():
    """Sample clips in samples/ whose filename starts with a species code, e.g. houcro1_XC198765.ogg."""
    if not os.path.isdir(SAMPLES_DIR):
        return []
    out = []
    for f in sorted(os.listdir(SAMPLES_DIR)):
        code = f.split('_')[0]
        if os.path.splitext(f)[1].lower() in ALLOWED and code in P.SPECIES:
            out.append({'filename': f, 'code': code, 'name': P.NAMES[P.SPECIES.index(code)]})
    return out


# order matters: /predict and /samples first, then the audio files, then the page at /
app.mount('/samples', StaticFiles(directory=SAMPLES_DIR, check_dir=False), name='samples')
app.mount('/', StaticFiles(directory='static', html=True), name='static')
