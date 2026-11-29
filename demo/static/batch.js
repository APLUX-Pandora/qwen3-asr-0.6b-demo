'use strict';

const MAX_BATCH = 8;
const MAX_CLIP_S = 20.0;

const form = document.getElementById('batch-form');
const countRow = document.getElementById('count-row');
const countInput = document.getElementById('stream-count');
const fileInput = document.getElementById('batch-files');
const clearFilesBtn = document.getElementById('clear-files');
const fileList = document.getElementById('file-list');
const langSelect = document.getElementById('batch-language');
const start = document.getElementById('start-all');
const statusLine = document.getElementById('batch-status');
const metrics = document.getElementById('batch-metrics');
const rtfNote = document.getElementById('rtf-note');
const empty = document.getElementById('batch-empty');
const results = document.getElementById('batch-results');
const sample = document.getElementById('sample');
const sampleError = document.getElementById('sample-error');

let running = false;
let selectedFiles = [];

function link(text, href) {
  const anchor = document.createElement('a');
  anchor.textContent = text;
  anchor.href = href;
  anchor.target = '_blank';
  anchor.rel = 'noopener';
  return anchor;
}

function showSampleError() {
  sampleError.textContent = 'Sample audio is unavailable.';
  sampleError.hidden = false;
}

sample.addEventListener('error', showSampleError);
fetch('/api/media').then(response => {
  if (!response.ok) throw new Error('Media catalog unavailable');
  return response.json();
}).then(catalog => {
  const lecture = catalog.find(item => item.batch_audio);
  const clip = lecture.batch_audio;
  sample.src = clip.url;
  document.getElementById('sample-credit').append(
    link('Lorna Mitchell · FOSDEM 2025', lecture.source), ' · ',
    link(lecture.license, lecture.license_url),
    ' · 15 s audio excerpt, trimmed and converted to mono WAV'
  );
}).catch(showSampleError);

fetch('/api/health').then(response => response.json()).then(data => {
  if (Array.isArray(data.supported_languages)) {
    const autoOpt = document.createElement('option');
    autoOpt.value = '';
    autoOpt.textContent = 'Auto-detect per clip';
    langSelect.replaceChildren(autoOpt, ...data.supported_languages.map(lang => {
      const opt = document.createElement('option');
      opt.value = lang;
      opt.textContent = lang;
      return opt;
    }));
  }
}).catch(() => {});

function renderFileList() {
  if (!selectedFiles.length) {
    fileList.hidden = true;
    clearFilesBtn.hidden = true;
    countRow.hidden = false;
    return;
  }
  fileList.replaceChildren(...selectedFiles.map((file, idx) => {
    const li = document.createElement('li');
    li.textContent = `${idx + 1}. ${file.name}`;
    return li;
  }));
  fileList.hidden = false;
  clearFilesBtn.hidden = false;
  countRow.hidden = true;
}

fileInput.addEventListener('change', () => {
  const files = Array.from(fileInput.files || []);
  fileInput.value = '';
  if (!files.length) return;
  if (files.length > MAX_BATCH) {
    statusLine.textContent = `Select at most ${MAX_BATCH} audio files.`;
    selectedFiles = files.slice(0, MAX_BATCH);
  } else {
    selectedFiles = files;
    statusLine.textContent = `${selectedFiles.length} clip(s) selected (sequential execution).`;
  }
  renderFileList();
});

clearFilesBtn.addEventListener('click', () => {
  selectedFiles = [];
  renderFileList();
  statusLine.textContent = 'Using built-in 15 s sample.';
});

function bytesToBase64(bytes) {
  let binary = '';
  const step = 0x8000;
  for (let i = 0; i < bytes.length; i += step) {
    binary += String.fromCharCode(...bytes.subarray(i, i + step));
  }
  return btoa(binary);
}

async function decodeFileToPcm16B64(file) {
  const pcm16 = await decodeAudioFileToPcm16(file, MAX_CLIP_S);
  const bytes = new Uint8Array(pcm16.buffer, pcm16.byteOffset, pcm16.byteLength);
  return {name: file.name, pcm16_b64: bytesToBase64(bytes)};
}

async function readBatch(id) {
  const url = '/api/batch?job=' + encodeURIComponent(id);
  let networkFailures = 0;
  while (true) {
    await new Promise(resolve => setTimeout(resolve, 150));
    let response;
    try {
      response = await fetch(url);
      networkFailures = 0;
    } catch (error) {
      if (++networkFailures >= 3) throw error;
      continue;
    }
    if (response.status === 202) continue;
    const batch = await response.json();
    if (!response.ok) throw new Error(batch.error || 'Batch transcription failed. Try again.');
    return batch;
  }
}

countInput.addEventListener('invalid', () => {
  statusLine.textContent = `Choose a whole number from 1 to ${MAX_BATCH}.`;
});

form.addEventListener('submit', async event => {
  event.preventDefault();
  if (running) return;
  if (!selectedFiles.length && !countInput.reportValidity()) return;
  const count = selectedFiles.length || countInput.valueAsNumber;
  const language = langSelect.value || null;
  running = true;
  countInput.disabled = true;
  fileInput.disabled = true;
  clearFilesBtn.disabled = true;
  langSelect.disabled = true;
  start.disabled = true;
  metrics.hidden = true;
  rtfNote.hidden = true;
  empty.hidden = true;
  results.replaceChildren();

  try {
    let payload;
    if (selectedFiles.length) {
      statusLine.textContent = `Decoding ${count} audio file(s)…`;
      const clips = [];
      for (const file of selectedFiles) {
        clips.push(await decodeFileToPcm16B64(file));
      }
      payload = {clips, language};
    } else {
      payload = {count, language};
    }
    const started = performance.now();
    statusLine.textContent = `Transcribing ${count} clip(s) sequentially…`;
    const response = await fetch('/api/batch', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(payload)
    });
    const job = await response.json();
    if (!response.ok) throw new Error(job.error || 'Batch transcription failed. Try again.');
    const batch = await readBatch(job.id);
    const waitSeconds = (performance.now() - started) / 1000;
    if (!(batch.total_audio_s > 0) || batch.results.length !== count ||
        batch.results.some((row, i) => row.stream !== i + 1)) {
      throw new Error('Incomplete batch response. Try again.');
    }
    const avgAudioS = batch.total_audio_s / count;
    const waitRTF = (waitSeconds / avgAudioS).toFixed(3);
    const rows = document.createDocumentFragment();
    const template = document.getElementById('batch-result-template');
    for (const row of batch.results) {
      const card = template.content.cloneNode(true);
      const title = row.name ? `${row.stream}. ${row.name}` : `Clip ${row.stream}`;
      card.querySelector('h3').textContent = title;
      const pillText = row.finish_reason === 'length' ? 'Output limit reached' : (row.language || 'Complete');
      card.querySelector('.pill').textContent = pillText;
      card.querySelector('.batch-text').textContent = row.text || 'No speech recognized.';
      card.querySelector('.batch-wait').textContent = `${row.duration_s.toFixed(2)} s · Waiting RTF ${waitRTF}`;
      rows.append(card);
    }
    document.getElementById('sdk-time').textContent = batch.sdk_s.toFixed(3) + ' s';
    document.getElementById('throughput-rtf').textContent = batch.throughput_rtf.toFixed(3);
    document.getElementById('waiting-rtf').textContent = waitRTF;
    results.append(rows);
    metrics.hidden = false;
    rtfNote.hidden = false;
    statusLine.textContent = `${count} clip(s) finished sequentially in ${waitSeconds.toFixed(3)} s`;
  } catch (error) {
    statusLine.textContent = error.message;
    empty.hidden = false;
  } finally {
    running = false;
    countInput.disabled = false;
    fileInput.disabled = false;
    clearFilesBtn.disabled = false;
    langSelect.disabled = false;
    start.disabled = false;
  }
});
