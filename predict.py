"""Audio file in, top 3 bird species out. Usage: python predict.py file1.ogg [file2.mp3 ...]"""
import sys
import numpy as np
import librosa
import tensorflow as tf
import keras

SPECIES = ['comtai1', 'asikoe2', 'ruftre2', 'blhori1', 'putbab1', 'ashpri1', 'whtkin2', 'revbul',
           'comior1', 'junbab2', 'houcro1', 'cohcuc1', 'rorpar', 'tibfly3', 'grewar3']
NAMES = ['Common Tailorbird', 'Asian Koel', 'Rufous Treepie', 'Black-hooded Oriole',
         'Puff-throated Babbler', 'Ashy Prinia', 'White-throated Kingfisher', 'Red-vented Bulbul',
         'Common Iora', 'Jungle Babbler', 'House Crow', 'Common Hawk-Cuckoo',
         'Rose-ringed Parakeet', "Tickell's Blue Flycatcher", 'Greenish Warbler']
MODEL_DIR = 'models/original'
MAX_WINDOWS = 8

# ---- copied verbatim from bird-preprocessing cell 2 ----
SR = 32000                 # sample rate of the dataset: 32,000 samples per second
WIN_SEC = 5                # window length in seconds (change to 10 later for the experiment)
WIN = WIN_SEC * SR         # 160,000 samples per window

def get_windows(path):
    y, _ = librosa.load(path, sr=SR, mono=True)                       # decode .ogg to a waveform
    if len(y) < WIN:
        y = np.tile(y, int(np.ceil(WIN / len(y))))[:WIN]              # too short: repeat it to fill 5 s
    n = len(y) // WIN
    wins = [y[i * WIN:(i + 1) * WIN] for i in range(n)]               # cut into full 5 s windows
    rms = np.array([np.sqrt(np.mean(w ** 2)) for w in wins])          # loudness of each window
    return wins, rms

def logmel(w):
    S = librosa.feature.melspectrogram(y=w, sr=SR, n_fft=2048, hop_length=512,
                                       n_mels=128, fmin=50, fmax=14000)
    return librosa.power_to_db(S, ref=np.max).astype(np.float16)     # (128, 313) in dB

# ---- copied verbatim from bird-crnn cell 1 ----
class SpecAugment(keras.layers.Layer):
    def __init__(self, max_f=12, max_t=25, n=2, **kw):
        super().__init__(**kw)
        self.max_f, self.max_t, self.n = max_f, max_t, n

    def call(self, x, training=None):
        if not training:
            return x
        b, H, W = tf.shape(x)[0], tf.shape(x)[1], tf.shape(x)[2]
        rows = tf.reshape(tf.range(H), [1, -1, 1, 1])
        cols = tf.reshape(tf.range(W), [1, 1, -1, 1])
        mask = tf.ones_like(x)
        for _ in range(self.n):
            f = tf.random.uniform([b, 1, 1, 1], 0, self.max_f, dtype=tf.int32)
            f0 = tf.random.uniform([b, 1, 1, 1], 0, H - self.max_f, dtype=tf.int32)
            mask *= tf.cast((rows < f0) | (rows >= f0 + f), x.dtype)
            t = tf.random.uniform([b, 1, 1, 1], 0, self.max_t, dtype=tf.int32)
            t0 = tf.random.uniform([b, 1, 1, 1], 0, W - self.max_t, dtype=tf.int32)
            mask *= tf.cast((cols < t0) | (cols >= t0 + t), x.dtype)
        return x * mask


def load_models():
    """Load the 4 models once. compile=False skips the optimizer state we don't need."""
    load = lambda f: keras.models.load_model(f'{MODEL_DIR}/{f}', compile=False,
                                             custom_objects={'SpecAugment': SpecAugment})
    crnn = [load('crnn.keras'), load('crnn_reg.keras')]
    effnet = [load('effnet_noaug.keras'), load('effnet_specaug.keras')]
    return crnn, effnet


def pick_windows(path):
    """Same energy filter as training: windows with RMS >= 0.5 x max, loudest first, at most 8."""
    try:
        wins, rms = get_windows(path)
    except ZeroDivisionError:                     # np.tile on an empty waveform
        raise ValueError(f'{path}: file contains no audio')
    if rms.max() == 0:
        raise ValueError(f'{path}: file is completely silent')
    keep = np.where(rms >= 0.5 * rms.max())[0]
    keep = keep[np.argsort(-rms[keep])][:MAX_WINDOWS]
    return [wins[k] for k in keep], keep


def predict(path, crnn, effnet):
    """Return (top 3 as [(code, name, confidence)], window indices used)."""
    wins, keep = pick_windows(path)
    dB = np.stack([logmel(w) for w in wins]).astype(np.float32)          # (n, 128, 313), float16 cast kept
    x_crnn = ((dB + 80) / 80)[..., None]                                 # 0..1
    x_eff = np.clip((dB + 80) / 80 * 255, 0, 255)[..., None]             # 0..255
    probs = [m.predict(x_crnn, verbose=0) for m in crnn] + [m.predict(x_eff, verbose=0) for m in effnet]
    per_window = np.mean(probs, axis=0)                                  # average 4 models -> (n, 15)
    p = per_window.mean(axis=0)                                          # average windows  -> (15,)
    top = np.argsort(-p)[:3]
    return [(SPECIES[i], NAMES[i], float(p[i])) for i in top], keep


def true_label(path):
    """Species code found in the filename, if any (for checking samples/)."""
    return next((s for s in SPECIES if s in path.split('/')[-1]), '?')


if __name__ == '__main__':
    crnn, effnet = load_models()
    for path in sys.argv[1:]:
        try:
            top3, keep = predict(path, crnn, effnet)
        except ValueError as e:
            print('ERROR', e)
            continue
        print(f'\n{path}  (true: {true_label(path)}, windows used: {keep.tolist()})')
        for code, name, conf in top3:
            print(f'  {code:8s} {name:27s} {conf:6.1%}')
