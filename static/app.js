// Frontend: add files, play them locally, send one to POST /predict, show the result.
const SPECIES = [
  ['comtai1', 'Common Tailorbird'], ['asikoe2', 'Asian Koel'], ['ruftre2', 'Rufous Treepie'],
  ['blhori1', 'Black-hooded Oriole'], ['putbab1', 'Puff-throated Babbler'], ['ashpri1', 'Ashy Prinia'],
  ['whtkin2', 'White-throated Kingfisher'], ['revbul', 'Red-vented Bulbul'], ['comior1', 'Common Iora'],
  ['junbab2', 'Jungle Babbler'], ['houcro1', 'House Crow'], ['cohcuc1', 'Common Hawk-Cuckoo'],
  ['rorpar', 'Rose-ringed Parakeet'], ['tibfly3', "Tickell's Blue Flycatcher"], ['grewar3', 'Greenish Warbler'],
];

const dropzone = document.getElementById('dropzone');
const picker = document.getElementById('picker');
const list = document.getElementById('files');

// Small helper: make an element with a class and optional text (textContent, so file names can't inject HTML).
function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

function showSpecies() {
  const ul = document.getElementById('species');
  for (const [code, name] of SPECIES) {
    const li = el('li');
    li.append(el('span', '', name), el('code', '', code));
    ul.append(li);
  }
}

// One card per file. The audio plays from a local object URL, so nothing is uploaded until Classify.
// truth ({code, name}) is only given for sample clips, so the result can show the actual species.
function addFile(file, truth) {
  const card = document.getElementById('file-card').content.firstElementChild.cloneNode(true);
  const url = URL.createObjectURL(file);
  card.querySelector('.file-name').textContent = file.name;
  card.querySelector('.file-size').textContent = (file.size / 1024 / 1024).toFixed(2) + ' MB';
  card.querySelector('audio').src = url;
  card.querySelector('.classify').onclick = () => classify(file, card, truth);
  card.querySelector('.remove').onclick = () => { URL.revokeObjectURL(url); card.remove(); };
  list.prepend(card);
  return card;
}

function addFiles(files) {
  for (const f of files) addFile(f);
}

// Send the file to the backend. Loading state while waiting; then results or the backend's error message.
async function classify(file, card, truth) {
  const button = card.querySelector('.classify');
  const result = card.querySelector('.result');
  button.disabled = true;
  button.textContent = 'Classifying…';
  result.replaceChildren(loading());
  try {
    const form = new FormData();
    form.append('file', file);
    const res = await fetch('/predict', { method: 'POST', body: form });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || `Server error (${res.status})`);
    result.replaceChildren(showResult(data, truth));
    button.textContent = 'Classify again';
  } catch (err) {
    const msg = err instanceof TypeError ? 'Could not reach the server. Is it running?' : err.message;
    result.replaceChildren(el('div', 'callout error', msg));
    button.textContent = 'Try again';
  }
  button.disabled = false;
}

function loading() {
  const box = el('div', 'loading');
  const img = el('div', 'skeleton'); img.style.height = '160px';
  const line = el('div', 'skeleton'); line.style.cssText = 'height:12px;width:40%';
  box.append(el('div', 'xs muted', 'Running 4 models on the loudest windows… this takes a few seconds.'), img, line);
  return box;
}

// Spectrogram on the left, top 3 with confidence bars on the right, a "not sure" note if low_confidence.
function showResult(data, truth) {
  const wrap = el('div', 'stack-lg');
  if (data.low_confidence) {
    wrap.append(el('div', 'callout',
      'Not sure. The top guess is under 50%. The bird may not be one of the 15 species, ' +
      'or the recording may be noisy or have several birds.'));
  }
  const grid = el('div', 'result-grid');

  const left = el('div');
  const img = el('img', 'spectrogram');
  img.src = 'data:image/png;base64,' + data.spectrogram;
  img.alt = 'Log-mel spectrogram of the loudest 5-second window';
  const start = data.windows_used[0] * 5;
  left.append(el('div', 'section-label', `Spectrogram · loudest window (${start}–${start + 5} s)`), img);

  const right = el('div');
  right.append(el('div', 'section-label', 'Top 3 species'));
  if (truth) {
    const ok = data.top3[0].code === truth.code;
    right.append(el('div', ok ? 'truth ok' : 'truth bad', `${ok ? '✓' : '✗'} Actual: ${truth.name}`));
  }
  data.top3.forEach((s, i) => right.append(speciesRow(s, i === 0)));
  const n = data.windows_used.length;
  right.append(el('div', 'xs muted', `Averaged over ${n} window${n > 1 ? 's' : ''} of 5 s and 4 models.`));

  grid.append(left, right);
  wrap.append(grid);
  return wrap;
}

function speciesRow(s, isTop) {
  const pct = (s.confidence * 100).toFixed(1) + '%';
  const row = el('div', isTop ? 'species top' : 'species');
  const head = el('div', 'species-head');
  const name = el('div');
  name.append(el('span', 'species-name', s.name + ' '), el('span', 'badge', s.code));
  head.append(name, el('span', 'pct', pct));
  const bar = el('div', 'progress');
  const fill = el('span');
  fill.style.width = pct;
  bar.append(fill);
  row.append(head, bar);
  return row;
}

// Drop zone: click or Enter/Space opens the file picker; drag-and-drop adds files directly.
dropzone.onclick = () => picker.click();
dropzone.onkeydown = (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); picker.click(); } };
dropzone.ondragover = (e) => { e.preventDefault(); dropzone.classList.add('dragging'); };
dropzone.ondragleave = () => dropzone.classList.remove('dragging');
dropzone.ondrop = (e) => {
  e.preventDefault();
  dropzone.classList.remove('dragging');
  addFiles(e.dataTransfer.files);
};
picker.onchange = () => { addFiles(picker.files); picker.value = ''; };

// ---------------------------------------------------------------- sample clips
const PLAY = '<svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor"><path d="M8 5v14l11-7z"/></svg>';
const PAUSE = '<svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor"><path d="M7 5h4v14H7zM13 5h4v14h-4z"/></svg>';

// Ask the backend which sample clips exist; keep the section hidden if there are none.
async function loadSamples() {
  let samples = [];
  try {
    const res = await fetch('/samples');
    if (res.ok) samples = await res.json();
  } catch { /* server unreachable: leave the section hidden */ }
  if (!samples.length) return;
  const grid = document.getElementById('samples');
  for (const s of samples) grid.append(sampleCard(s));
  document.getElementById('samples-section').hidden = false;
}

// A small card: play/pause button, common name, code, and Classify.
function sampleCard(s) {
  const card = document.getElementById('sample-card').content.firstElementChild.cloneNode(true);
  const audio = card.querySelector('audio');
  const play = card.querySelector('.play-btn');
  audio.src = '/samples/' + encodeURIComponent(s.filename);
  card.querySelector('.sample-name').textContent = s.name;
  card.querySelector('.badge').textContent = s.code;
  play.innerHTML = PLAY;
  play.onclick = () => (audio.paused ? audio.play() : audio.pause());
  audio.onplay = () => { play.innerHTML = PAUSE; play.setAttribute('aria-label', 'Pause ' + s.name); };
  audio.onpause = () => { play.innerHTML = PLAY; play.setAttribute('aria-label', 'Play ' + s.name); };
  play.setAttribute('aria-label', 'Play ' + s.name);
  const button = card.querySelector('.classify-sample');
  button.onclick = () => classifySample(s, button);
  return card;
}

// Same flow as an upload: download the clip as a File, add a normal file card, call classify().
async function classifySample(s, button) {
  button.disabled = true;
  button.textContent = 'Loading…';
  try {
    const res = await fetch('/samples/' + encodeURIComponent(s.filename));
    if (!res.ok) throw new Error();
    const blob = await res.blob();
    const file = new File([blob], s.filename, { type: blob.type });
    const card = addFile(file, { code: s.code, name: s.name });
    card.scrollIntoView({ behavior: 'smooth', block: 'start' });
    classify(file, card, { code: s.code, name: s.name });
    button.textContent = 'Classify';
  } catch {
    button.textContent = 'Could not load';
  }
  button.disabled = false;
}

// Only one clip plays at a time: when any <audio> starts, pause all the others.
// 'play' doesn't bubble, so listen in the capture phase.
document.addEventListener('play', (e) => {
  for (const a of document.querySelectorAll('audio')) if (a !== e.target) a.pause();
}, true);

showSpecies();
loadSamples();
