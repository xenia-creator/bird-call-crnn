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
function addFile(file) {
  const card = document.getElementById('file-card').content.firstElementChild.cloneNode(true);
  const url = URL.createObjectURL(file);
  card.querySelector('.file-name').textContent = file.name;
  card.querySelector('.file-size').textContent = (file.size / 1024 / 1024).toFixed(2) + ' MB';
  card.querySelector('audio').src = url;
  card.querySelector('.classify').onclick = () => classify(file, card);
  card.querySelector('.remove').onclick = () => { URL.revokeObjectURL(url); card.remove(); };
  list.prepend(card);
}

function addFiles(files) {
  for (const f of files) addFile(f);
}

// Send the file to the backend. Loading state while waiting; then results or the backend's error message.
async function classify(file, card) {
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
    result.replaceChildren(showResult(data));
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
function showResult(data) {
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

showSpecies();
