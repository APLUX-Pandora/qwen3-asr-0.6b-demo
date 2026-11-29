'use strict';

const MAX_CLIP_S = 20.0;
const $ = id => document.getElementById(id);

const pillsBox = $('sample-pills');
const fileInput = $('multi-file');
const audioEl = $('multi-audio');
const clipTitle = $('clip-title');
const clipDuration = $('clip-duration');
const clipCredit = $('clip-credit');
const langSelect = $('multi-language');
const transcribeBtn = $('multi-transcribe');
const resetBtn = $('multi-reset');
const statusEl = $('multi-status');
const detectedBadge = $('detected-lang');
const copyBtn = $('multi-copy');
const metricLang = $('metric-lang');
const metricInfer = $('metric-infer');
const metricRtf = $('metric-rtf');
const resultBox = $('multi-result');

let catalog = [];
let selectedSample = null;
let selectedFile = null;
let objectURL = null;
let running = false;
let lastText = '';

function formatInferTime(seconds) {
  if (seconds == null || !Number.isFinite(seconds)) return '—';
  return seconds < 1 ? `${Math.round(seconds * 1000)} ms` : `${seconds.toFixed(2)} s`;
}

function link(text, href) {
  const a = document.createElement('a');
  a.textContent = text;
  a.href = href;
  a.target = '_blank';
  a.rel = 'noopener';
  return a;
}

function clearResult(message = 'Select a sample or upload audio, then click Transcribe.') {
  lastText = '';
  copyBtn.disabled = true;
  detectedBadge.hidden = true;
  metricLang.textContent = '—';
  metricInfer.textContent = '—';
  metricRtf.textContent = '—';
  const empty = document.createElement('div');
  empty.className = 'empty';
  empty.textContent = message;
  resultBox.replaceChildren(empty);
}

function updatePillSelection() {
  for (const btn of pillsBox.querySelectorAll('button[data-id]')) {
    const active = !!selectedSample && btn.dataset.id === selectedSample.id;
    btn.setAttribute('aria-pressed', String(active));
  }
}

function selectBuiltin(item) {
  if (running) return;
  if (objectURL) { URL.revokeObjectURL(objectURL); objectURL = null; }
  selectedFile = null;
  selectedSample = item;
  audioEl.pause();
  audioEl.src = item.url;
  clipTitle.textContent = `${item.label} (${item.native_label}) · ${item.dataset}`;
  clipDuration.textContent = `${item.duration_s.toFixed(2)} s`;
  clipCredit.replaceChildren(
    document.createTextNode(`${item.credit} · `),
    link('Source', item.source),
    document.createTextNode(' · '),
    link(item.license, item.license_url)
  );
  clipCredit.hidden = false;
  transcribeBtn.disabled = false;
  updatePillSelection();
  clearResult('Preview the audio if you like, then click Transcribe.');
  statusEl.textContent = `Loaded ${item.label} sample. Click Transcribe to run recognition.`;
}

function selectUploadedFile(file) {
  if (running) return;
  if (objectURL) URL.revokeObjectURL(objectURL);
  selectedSample = null;
  selectedFile = file;
  objectURL = URL.createObjectURL(file);
  audioEl.pause();
  audioEl.src = objectURL;
  clipTitle.textContent = file.name;
  clipDuration.textContent = 'Uploaded';
  clipCredit.replaceChildren();
  clipCredit.hidden = true;
  transcribeBtn.disabled = false;
  updatePillSelection();
  clearResult('Preview the audio if you like, then click Transcribe.');
  statusEl.textContent = `Loaded ${file.name}. Click Transcribe to run recognition.`;
}

audioEl.addEventListener('loadedmetadata', () => {
  if (selectedFile && Number.isFinite(audioEl.duration)) {
    clipDuration.textContent = `${audioEl.duration.toFixed(2)} s`;
    if (audioEl.duration > MAX_CLIP_S) {
      statusEl.textContent = `Audio is ${audioEl.duration.toFixed(1)} s; choose a clip up to ${MAX_CLIP_S} s.`;
      transcribeBtn.disabled = true;
    }
  }
});

fileInput.addEventListener('change', () => {
  const file = fileInput.files && fileInput.files[0];
  fileInput.value = '';
  if (!file) return;
  selectUploadedFile(file);
});

async function decodeFileToFloat32(file) {
  const pcm16 = await decodeAudioFileToPcm16(file, MAX_CLIP_S);
  const out = new Float32Array(pcm16.length);
  for (let i = 0; i < pcm16.length; i++) out[i] = pcm16[i] / 32768.0;
  return out;
}

transcribeBtn.addEventListener('click', async () => {
  if (running || (!selectedSample && !selectedFile)) return;
  running = true;
  transcribeBtn.disabled = true;
  resetBtn.disabled = true;
  fileInput.disabled = true;
  langSelect.disabled = true;
  for (const btn of pillsBox.querySelectorAll('button')) btn.disabled = true;

  try {
    const params = new URLSearchParams();
    const chosenLang = langSelect.value;
    if (chosenLang) params.set('language', chosenLang);

    let body;
    if (selectedSample) {
      params.set('sample', selectedSample.id);
      statusEl.textContent = `Transcribing ${selectedSample.label} sample…`;
      body = new Uint8Array(0);
    } else {
      statusEl.textContent = `Decoding ${selectedFile.name}…`;
      const pcm = await decodeFileToFloat32(selectedFile);
      statusEl.textContent = `Transcribing ${selectedFile.name}…`;
      body = pcm.buffer;
    }

    const query = params.toString();
    const response = await fetch(`/api/transcribe${query ? '?' + query : ''}`, {
      method: 'POST',
      body,
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || `Transcription failed (${response.status})`);

    lastText = (data.text || '').trim();
    const langLabel = data.language || chosenLang || 'Unknown';
    detectedBadge.textContent = langLabel;
    detectedBadge.hidden = false;
    metricLang.textContent = langLabel;
    metricInfer.textContent = formatInferTime(data.elapsed_s);
    metricRtf.textContent = Number.isFinite(data.rtf) ? data.rtf.toFixed(3) : '—';

    const card = document.createElement('div');
    card.className = 'segment multi-text-card';
    const meta = document.createElement('div');
    meta.className = 'stamp';
    meta.textContent = `${langLabel} · ${Number(data.audio_s || 0).toFixed(2)} s audio`;
    const p = document.createElement('p');
    p.textContent = lastText || 'No speech recognized.';
    card.append(meta, p);
    if (data.cap_hit) {
      const warn = document.createElement('div');
      warn.className = 'warning';
      warn.textContent = 'Generation limit reached · transcript may be incomplete';
      card.append(warn);
    }
    resultBox.replaceChildren(card);
    copyBtn.disabled = !lastText;
    statusEl.textContent = `Done · ${langLabel} · model inference ${formatInferTime(data.elapsed_s)} (RTF ${Number(data.rtf || 0).toFixed(3)})`;
  } catch (error) {
    statusEl.textContent = error.message || String(error);
  } finally {
    running = false;
    transcribeBtn.disabled = !selectedSample && !selectedFile;
    resetBtn.disabled = false;
    fileInput.disabled = false;
    langSelect.disabled = false;
    for (const btn of pillsBox.querySelectorAll('button')) btn.disabled = false;
  }
});

resetBtn.addEventListener('click', () => {
  if (running) return;
  audioEl.pause();
  audioEl.currentTime = 0;
  langSelect.value = '';
  if (selectedFile) {
    if (objectURL) { URL.revokeObjectURL(objectURL); objectURL = null; }
    selectedFile = null;
    if (catalog.length) selectBuiltin(catalog[0]);
  } else if (selectedSample) {
    clearResult('Preview the audio if you like, then click Transcribe.');
    statusEl.textContent = `Reset. ${selectedSample.label} sample ready.`;
  } else {
    clearResult();
    statusEl.textContent = 'Reset.';
  }
});

copyBtn.addEventListener('click', async () => {
  if (!lastText) return;
  try {
    await navigator.clipboard.writeText(lastText);
    statusEl.textContent = 'Transcript copied.';
  } catch (_) {
    const area = document.createElement('textarea');
    area.value = lastText;
    document.body.append(area);
    area.select();
    document.execCommand('copy');
    area.remove();
    statusEl.textContent = 'Transcript copied.';
  }
});

function populateLanguageOptions(items) {
  const autoOpt = document.createElement('option');
  autoOpt.value = '';
  autoOpt.textContent = 'Auto (detect language)';
  const seen = new Set();
  const options = [];
  for (const item of items) {
    if (item.language && !seen.has(item.language)) {
      seen.add(item.language);
      const opt = document.createElement('option');
      opt.value = item.language;
      opt.textContent = item.language;
      options.push(opt);
    }
  }
  langSelect.replaceChildren(autoOpt, ...options);
}

fetch('/api/multilingual').then(r => {
  if (!r.ok) throw new Error('Could not load built-in language samples');
  return r.json();
}).then(items => {
  catalog = items;
  populateLanguageOptions(items);
  pillsBox.replaceChildren(...items.map(item => {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'sample-pill';
    btn.dataset.id = item.id;
    btn.setAttribute('aria-pressed', 'false');
    btn.textContent = item.native_label && item.native_label !== item.label
      ? `${item.label} · ${item.native_label}`
      : item.label;
    btn.addEventListener('click', () => selectBuiltin(item));
    return btn;
  }));
  if (items.length) selectBuiltin(items[0]);
}).catch(error => {
  statusEl.textContent = error.message;
});
