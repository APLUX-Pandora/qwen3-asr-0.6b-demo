'use strict';
const $ = id => document.getElementById(id);
const player = $('player'), audioPlayer = $('audio-player');
let mediaMode = 'video', selectedFile = null, awaitingVideoMetadata = false;
let microphone = null, pendingMicrophone = null;
let mediaCatalog = [];
let builtinMedia = $('demo').dataset.src;
let selectedMedia = builtinMedia;
let audioContext, videoSource, audioSource, captureSource, captureNode, fallback, objectURL, sid = null, epoch = 0;
let active = false, paused = false, capturing = false, seq = 0, pipeline = Promise.resolve(), operations = Promise.resolve();
let ignorePause = 0, ignorePlay = 0, seekTimer, lastState, flushNumber = 0;
let seekingSession = false, seekResume = false;
let playBeganAt = null, firstVisibleS = null;
let inputRate = 0, maxWindowS = 8.0;
let sessionPreviewPolicy = null, failure = null, reconnectTimer, reloadTimer, modelStatus = 'ready', modelRecovered = false;
const pendingRequests = new Set();

function activeElement() {
  return mediaMode === 'audio' ? audioPlayer : player;
}

function clearReconnect() { clearTimeout(reconnectTimer); reconnectTimer = null; }
async function request(path, options = {}, timeoutMs = 15000) {
  const controller = new AbortController(); pendingRequests.add(controller);
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const response = await fetch(path, {...options, signal: controller.signal});
    let data;
    try { data = await response.json(); }
    catch (error) {
      if (controller.signal.aborted) throw error;
      throw Error(response.ok ? 'Invalid JSON response from server' : `Request failed (${response.status})`);
    }
    return {response, data};
  }
  finally { clearTimeout(timer); pendingRequests.delete(controller); }
}

const editedTiming = new Set();
for (const id of ['initial', 'refresh']) $(id).addEventListener('input', () => editedTiming.add(id));

function syncLanguageControl() {
  const langSelect = $('language');
  if (langSelect) langSelect.disabled = $('timing').disabled;
}
new MutationObserver(syncLanguageControl).observe($('timing'), {attributes: true, attributeFilter: ['disabled']});

function updateControls() {
  const canStart = modelStatus === 'ready' && !awaitingVideoMetadata;
  if (active && paused) {
    $('start').textContent = 'Resume';
    $('start').disabled = !canStart;
    $('pause').disabled = true;
    $('stop').disabled = false;
  } else if (active) {
    $('start').textContent = 'Transcribe';
    $('start').disabled = true;
    $('pause').disabled = false;
    $('stop').disabled = false;
  } else if (pendingMicrophone) {
    $('start').textContent = 'Transcribe';
    $('start').disabled = true;
    $('pause').disabled = true;
    $('stop').disabled = false;
  } else {
    $('start').textContent = 'Transcribe';
    $('start').disabled = !canStart;
    $('pause').disabled = true;
    $('stop').disabled = true;
  }
}

function updateLanguageBadge(state) {
  const badge = $('language-badge');
  if (!badge) return;
  if (!state) {
    const chosen = $('language')?.value || '';
    badge.textContent = chosen ? `Language: ${chosen}` : 'Language: Auto';
    return;
  }
  if (state.language_mode === 'manual' && state.selected_language) {
    badge.textContent = `Language: ${state.selected_language} (manual)`;
  } else if (state.locked_language) {
    badge.textContent = `Language: ${state.locked_language} (locked)`;
  } else if (state.detected_language) {
    badge.textContent = `Language: ${state.detected_language} (detecting)`;
  } else {
    badge.textContent = 'Language: Auto';
  }
}

$('language').addEventListener('change', () => {
  if (!active) updateLanguageBadge(null);
});

function readPreviewPolicy() {
  const policy = {};
  for (const [id, key] of [['initial', 'initial_s'], ['refresh', 'refresh_s']]) {
    const value = Number($(id).value);
    if (!Number.isFinite(value) || value < 0.32 || value > maxWindowS) {
      $(id).reportValidity();
      throw Error(`Transcription timing must be between 0.32 and ${maxWindowS} seconds.`);
    }
    policy[key] = value;
  }
  const lang = $('language')?.value || '';
  policy.language = lang || null;
  return policy;
}

const flushes = new Map();
const timeLabel = s => `${String(Math.floor(s / 60)).padStart(2, '0')}:${String(Math.floor(s % 60)).padStart(2, '0')}`;
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
function status(text) { $('status').textContent = text; }
function setStartReady() { updateControls(); }

function quietPause(el = activeElement()) {
  if (el && !el.paused) { ignorePause++; el.pause(); }
}
async function quietPlay(el = activeElement()) {
  ignorePlay++;
  try { await el.play(); }
  catch (error) { ignorePlay--; throw error; }
}
async function api(path, body) {
  const {response, data} = await request(path, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
  if (!response.ok) throw Error(data.error || `Request failed (${response.status})`);
  return data;
}

function fail(error) {
  clearTimeout(seekTimer); seekingSession = false;
  if (!failure) failure = {sid, message: error.message || String(error)};
  clearReconnect();
  for (const controller of pendingRequests) controller.abort();
  status(`Incomplete · ${failure.message}`);
  capturing = active = paused = false;
  quietPause(player);
  quietPause(audioPlayer);
  pendingMicrophone = null;
  releaseMicrophone();
  if (captureNode?.port) captureNode.port.postMessage({epoch: ++epoch, active: false});
  $('timing').disabled = false;
  syncLanguageControl();
  updateControls();
}

function updateModel(state) {
  const previous = modelStatus;
  modelStatus = state.model_status || 'ready';
  $('reload').hidden = modelStatus === 'ready';
  $('reload').disabled = modelStatus === 'loading';
  if (modelStatus !== 'loading') { clearTimeout(reloadTimer); reloadTimer = null; }
  else if (!reloadTimer) reloadTimer = setTimeout(() => {
    reloadTimer = null;
    if (modelStatus === 'loading') updateModel({model_status: 'unknown'});
  }, 45000);
  if (modelStatus !== 'ready') {
    modelRecovered = false;
    updateControls();
    if (modelStatus === 'failed' && (previous !== 'failed' || !failure)) fail(Error(state.model_error || 'Model inference failed. Reload the model to retry.'));
    if (modelStatus === 'loading') status('Reloading model…');
    if (modelStatus === 'unknown') status('Model reload status unavailable. Restore the connection, then retry reload.');
  } else if (previous === 'loading' || previous === 'unknown') {
    modelRecovered = true;
    updateControls();
    status('Model reloaded. Click Transcribe to start a new session.');
  }
}

$('reload').onclick = () => exclusive(async () => {
  $('reload').disabled = true;
  try { updateModel(await api('/api/model/reload', {})); }
  catch (error) { $('reload').disabled = false; throw error; }
});

function exclusive(task) {
  operations = operations.then(task).catch(fail);
  return operations;
}

function enqueue(buffer, generation = epoch) {
  if (!sid || generation !== epoch) return;
  const session = sid, sequence = seq++;
  const el = activeElement();
  const trace = mediaMode !== 'mic' && new URLSearchParams(location.search).has('trace')
    ? `&media_t=${el.currentTime.toFixed(6)}&context_rate=${audioContext.sampleRate}&input_rate=${inputRate}&context_t=${audioContext.currentTime.toFixed(6)}&play_elapsed=${((performance.now() - playBeganAt) / 1000).toFixed(6)}`
    : '';
  pipeline = pipeline.then(async () => {
    const deadline = performance.now() + 30000;
    for (let attempt = 0; ; attempt++) {
      if (performance.now() >= deadline) throw Error('Audio backlog did not recover within 30 seconds');
      if (session !== sid || generation !== epoch) return;
      let response, result;
      try {
        ({response, data: result} = await request(`/api/audio?sid=${encodeURIComponent(session)}&seq=${sequence}${trace}`, {method: 'POST', body: buffer}));
      } catch (error) {
        if (attempt >= 3) throw error;
        await sleep(200); continue;
      }
      if (session !== sid || generation !== epoch) return;
      if (response.status === 429) { status('Device is catching up; keeping queued audio…'); await sleep(250); continue; }
      if (!response.ok) throw Error(result.error || 'Audio transport failed');
      return;
    }
  });
  pipeline.catch(error => { if (session === sid && generation === epoch) fail(error); });
  return pipeline;
}

async function setupAudio() {
  if (audioContext) return audioContext.resume();
  const context = new AudioContext();
  try {
    const sink = context.createGain();
    sink.gain.value = 0;
    sink.connect(context.destination);
    if (context.audioWorklet && window.isSecureContext) {
      await context.audioWorklet.addModule('/static/pcm-worklet.js');
      captureNode = new AudioWorkletNode(context, 'pcm16-worklet', {processorOptions: {sourceSampleRate: context.sampleRate, chunkSamples: 1600}});
      captureNode.port.onmessage = event => {
        if (event.data.flushed !== undefined) { const resolve = flushes.get(event.data.flushed); if (resolve) resolve(); return; }
        enqueue(event.data.buffer, event.data.epoch);
      };
    } else {
      captureNode = context.createScriptProcessor(1024, 2, 1);
      fallback = new Pcm16Resampler(context.sampleRate, 16000, 1600, buffer => enqueue(buffer));
      captureNode.onaudioprocess = event => {
        const el = activeElement();
        if (!capturing || (mediaMode !== 'mic' && (el.paused || el.seeking ||
            el.readyState < HTMLMediaElement.HAVE_FUTURE_DATA))) return;
        const input = event.inputBuffer; inputRate = input.sampleRate;
        fallback.push(Array.from({length: input.numberOfChannels}, (_, i) => input.getChannelData(i)));
      };
    }
    captureNode.connect(sink);
    await context.resume();
    audioContext = context;
  } catch (error) {
    captureNode = fallback = null;
    await context.close();
    throw error;
  }
}

function connectCapture(input) {
  if (captureSource === input) return;
  if (captureSource) captureSource.disconnect(captureNode);
  captureSource = input;
  if (input) input.connect(captureNode);
}
function stopTracks(stream) { for (const track of stream.getTracks()) track.stop(); }
function setMicEnabled(enabled) {
  if (!microphone) return;
  for (const track of microphone.getAudioTracks()) track.enabled = enabled;
}
function releaseMicrophone() {
  if (!microphone) return;
  const stream = microphone;
  microphone = null;
  connectCapture(null);
  stopTracks(stream);
}
function beginCapture() {
  if (playBeganAt === null) playBeganAt = performance.now();
  if (fallback) fallback.reset();
  else if (captureNode?.port) captureNode.port.postMessage({epoch, active: true});
  capturing = true;
}
async function drainCapture() {
  if (!capturing) { await pipeline; return; }
  capturing = false;
  if (fallback) fallback.flush();
  else if (captureNode?.port) {
    const id = ++flushNumber;
    await new Promise((resolve, reject) => {
      const timer = setTimeout(() => { flushes.delete(id); reject(Error('Audio capture did not flush')); }, 3000);
      flushes.set(id, () => { clearTimeout(timer); flushes.delete(id); resolve(); });
      captureNode.port.postMessage({command: 'flush', id});
    });
  }
  await pipeline;
}

async function openSession(offset, policy) {
  capturing = false;
  ++epoch;
  if (captureNode && captureNode.port) captureNode.port.postMessage({epoch, active: false});
  playBeganAt = null; firstVisibleS = null;
  const result = await api('/api/session', {offset_s: offset, ...policy});
  sessionPreviewPolicy = {...result.preview_policy, language: result.selected_language || null};
  failure = null; modelRecovered = false; clearReconnect();
  sid = result.sid; seq = 0; pipeline = Promise.resolve(); active = true; paused = false;
  $('timing').disabled = true;
  syncLanguageControl();
  updateControls();
  render(result);
}

async function newSession(play = true, policy = sessionPreviewPolicy) {
  const el = activeElement();
  quietPause(el);
  await openSession(el.currentTime, policy);
  if (play) {
    paused = false;
    await quietPlay(el);
    beginCapture();
  } else {
    paused = true;
    await api('/api/control', {sid, action: 'pause'});
  }
  updateControls();
  status(play ? 'Playing · listening for speech…' : 'Paused at the current position.');
}

async function pausePlayback() {
  if (!active || paused) return;
  paused = true;
  if (mediaMode !== 'mic') quietPause();
  await drainCapture();
  if (mediaMode === 'mic') setMicEnabled(false);
  await api('/api/control', {sid, action: 'pause'});
  updateControls();
  status('Paused · confirming received speech…');
}

async function resumePlayback() {
  if (!active || !paused) return;
  paused = false;
  updateControls();
  await api('/api/control', {sid, action: 'resume'});
  if (mediaMode === 'mic') {
    setMicEnabled(true);
    beginCapture();
    status('Listening to the microphone…');
  } else {
    await quietPlay();
    beginCapture();
    status('Playing · transcribing…');
  }
}

function showMedia(mode) {
  mediaMode = mode;
  player.hidden = mode !== 'video';
  $('audio-media').hidden = mode !== 'audio';
  $('mic-media').hidden = mode !== 'mic';
  $('sample-picker').hidden = mode !== 'video';
  $('microphone').setAttribute('aria-pressed', String(mode === 'mic'));
  updateControls();
}

function clearTranscriptView() {
  const empty = document.createElement('div');
  empty.className = 'empty';
  empty.textContent = mediaMode === 'mic'
    ? 'Click Transcribe to start microphone recognition.'
    : 'Play to preview, then click Transcribe to start live recognition.';
  $('transcript').replaceChildren(empty);
  lastState = null;
  $('first').textContent = '—';
  $('lag').textContent = '0.0 s';
  $('vad').textContent = '—';
  $('infer-ms').textContent = '—';
  $('rtf').textContent = '—';
}

function chooseMedia(mode = 'video', file = null) {
  pendingMicrophone = null;
  clearTimeout(seekTimer); seekingSession = false;
  return exclusive(async () => {
    await stopPlayback();
    quietPause(player);
    quietPause(audioPlayer);
    active = paused = capturing = false; sid = null; failure = null; ++epoch;
    $('timing').disabled = false;
    syncLanguageControl();
    if (objectURL) URL.revokeObjectURL(objectURL);
    selectedFile = file;
    objectURL = file ? URL.createObjectURL(file) : null;
    const sample = mediaCatalog.find(item => item.id === $('sample').value) || mediaCatalog[0];
    builtinMedia = sample ? sample.url : builtinMedia;
    selectedMedia = objectURL || builtinMedia;
    awaitingVideoMetadata = mode === 'video' && !!file;
    showMedia(mode);
    for (const [element, kind] of [[player, 'video'], [audioPlayer, 'audio']]) {
      if (mode === kind) element.src = selectedMedia;
      else if (element.hasAttribute('src')) { element.removeAttribute('src'); element.load(); }
    }
    updateControls();
    player.poster = file ? '' : (sample?.poster || '');
    sessionPreviewPolicy = null;
    $('media-title').textContent = file?.name || (mode === 'mic' ? 'Microphone' : (sample?.title || 'Beyond the README · FOSDEM 2025'));
    $('media-title').title = $('media-title').textContent;
    if (sample) {
      const credit = $('sample-credit');
      credit.replaceChildren(document.createTextNode(sample.credit + ' · '));
      for (const [label, url] of [['Source', sample.source], [sample.license, sample.license_url]]) {
        const link = document.createElement('a'); link.textContent = label; link.href = url;
        link.target = '_blank'; link.rel = 'noopener';
        credit.append(link, document.createTextNode(' · '));
      }
      credit.append(document.createTextNode('Trimmed & transcoded'));
    }
    $('sample-credit').hidden = !!file || mode === 'mic';
    clearTranscriptView();
    $('position').textContent = '00:00';
    updateLanguageBadge(null);
    status(mode === 'mic'
      ? 'Ready. Click Transcribe to capture from your microphone.'
      : 'Ready. Play to preview or click Transcribe to begin.');
  });
}

$('file').onchange = () => {
  const input = $('file'), file = input.files[0];
  input.value = '';
  if (!file) return;
  const isAudio = file.type.startsWith('audio/') ||
    (!file.type.startsWith('video/') && /\.(aac|flac|m4a|mp3|oga|ogg|opus|wav|wave)$/i.test(file.name));
  chooseMedia(isAudio ? 'audio' : 'video', file);
};
$('demo').onclick = () => chooseMedia();
$('sample').onchange = () => chooseMedia();
$('microphone').onclick = () => chooseMedia('mic');

fetch('/api/media').then(response => {
  if (!response.ok) throw Error('Could not load built-in media');
  return response.json();
}).then(items => {
  mediaCatalog = items;
  $('sample').replaceChildren(...items.map(item => {
    const option = document.createElement('option'); option.value = item.id;
    option.textContent = item.title; return option;
  }));
  $('sample').disabled = false;
}).catch(error => status(error.message));

$('help-open').onclick = () => $('help').showModal();
$('help-close').onclick = () => $('help').close();
player.src = builtinMedia;
updateControls();
status('Ready. Play to preview or click Transcribe to begin.');

function requestMicrophone(policy) {
  if (!navigator.mediaDevices?.getUserMedia) {
    throw Error('Microphone access requires HTTPS or localhost.');
  }
  const attempt = {};
  pendingMicrophone = attempt;
  updateControls();
  status('Waiting for microphone permission…');
  navigator.mediaDevices.getUserMedia({audio: true}).then(stream => {
    if (pendingMicrophone !== attempt) { stopTracks(stream); return; }
    exclusive(async () => {
      if (pendingMicrophone !== attempt) { stopTracks(stream); return; }
      pendingMicrophone = null;
      await startMicrophone(stream, policy);
    });
  }, () => {
    if (pendingMicrophone === attempt) {
      fail(Error('Could not access the microphone. Check browser permissions and retry.'));
    }
  });
}

async function startMicrophone(stream, policy) {
  microphone = stream;
  await setupAudio();
  if (microphone !== stream) return;
  for (const track of stream.getAudioTracks()) {
    track.addEventListener('ended', () => exclusive(async () => {
      if (microphone === stream) await stopPlayback();
    }), {once: true});
  }
  connectCapture(audioContext.createMediaStreamSource(stream));
  await openSession(0, policy);
  if (microphone !== stream) { await stopPlayback(); return; }
  beginCapture();
  status('Listening to the microphone…');
}

$('start').onclick = () => exclusive(async () => {
  if (active && paused) return resumePlayback();
  const policy = readPreviewPolicy();
  $('timing').disabled = true;
  syncLanguageControl();
  if (mediaMode === 'mic') return requestMicrophone(policy);
  await setupAudio();
  const el = activeElement();
  if (mediaMode === 'audio') {
    if (!audioSource) {
      audioSource = audioContext.createMediaElementSource(audioPlayer);
      audioSource.connect(audioContext.destination);
    }
    connectCapture(audioSource);
  } else {
    if (!videoSource) {
      videoSource = audioContext.createMediaElementSource(player);
      videoSource.connect(audioContext.destination);
    }
    connectCapture(videoSource);
  }
  if (el.ended) el.currentTime = 0;
  await newSession(true, policy);
});

$('pause').onclick = () => exclusive(() => pausePlayback());

async function stopPlayback(action = 'stop') {
  pendingMicrophone = null;
  if (!active) {
    releaseMicrophone();
    updateControls();
    return;
  }
  try {
    if (mediaMode !== 'mic') quietPause();
    await drainCapture();
    await api('/api/control', {sid, action});
  } finally {
    releaseMicrophone();
  }
  active = false;
  paused = false;
  if (action === 'stop') {
    $('timing').disabled = false;
    syncLanguageControl();
  }
  updateControls();
  status('Finishing received speech…');
}

$('stop').onclick = () => {
  pendingMicrophone = null;
  clearTimeout(seekTimer); seekingSession = false;
  return exclusive(() => stopPlayback());
};

$('reset').onclick = () => {
  pendingMicrophone = null;
  clearTimeout(seekTimer); seekingSession = false;
  return exclusive(async () => {
    await stopPlayback();
    quietPause(player);
    quietPause(audioPlayer);
    if (mediaMode !== 'mic') {
      const el = activeElement();
      if (el) el.currentTime = 0;
    }
    sid = null; failure = null; sessionPreviewPolicy = null;
    $('timing').disabled = false;
    syncLanguageControl();
    updateControls();
    clearTranscriptView();
    $('position').textContent = '00:00';
    updateLanguageBadge(null);
    status(mediaMode === 'mic'
      ? 'Reset. Click Transcribe to capture from your microphone.'
      : 'Reset. Play to preview or click Transcribe to begin.');
  });
};

for (const navLink of document.querySelectorAll?.('.mode-switch a:not([aria-current="page"])') || []) {
  navLink.addEventListener('click', event => {
    if (event.button !== 0 || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
    event.preventDefault();
    pendingMicrophone = null;
    const target = event.currentTarget.href;
    clearTimeout(seekTimer); seekingSession = false;
    exclusive(async () => {
      await stopPlayback();
      location.assign(target);
    });
  });
}

for (const [element, mode] of [[player, 'video'], [audioPlayer, 'audio']]) {
  element.onpause = () => {
    if (ignorePause) { ignorePause--; return; }
    if (mediaMode !== mode || !active || paused || element.ended || element.seeking) return;
    exclusive(() => pausePlayback());
  };
  element.onplay = () => {
    if (ignorePlay) { ignorePlay--; return; }
    // Playback while idle is preview only — do not start transcription.
    if (mediaMode !== mode || seekingSession || !active || !paused) return;
    quietPause(element);
    exclusive(() => resumePlayback());
  };
  element.onseeking = () => {
    if (mediaMode !== mode || !active) return;
    if (!seekingSession) seekResume = !paused && !element.paused;
    seekingSession = true;
    quietPause(element);
    capturing = false;
    ++epoch;
    if (captureNode && captureNode.port) captureNode.port.postMessage({epoch, active: false});
    clearTimeout(seekTimer);
  };
  element.onseeked = () => {
    if (mediaMode !== mode || !active || !seekingSession) return;
    clearTimeout(seekTimer);
    const resume = seekResume;
    quietPause(element);
    seekTimer = setTimeout(() => exclusive(async () => {
      seekingSession = false;
      await newSession(resume);
    }), 180);
  };
  element.onended = () => { if (mediaMode === mode && active) exclusive(() => stopPlayback('end')); };
  element.onwaiting = () => { if (mediaMode === mode && captureNode?.port) captureNode.port.postMessage({active: false}); };
  element.onplaying = () => { if (mediaMode === mode && capturing && captureNode?.port) captureNode.port.postMessage({active: true}); };
  element.ontimeupdate = () => {
    if (mediaMode === mode) $('position').textContent = timeLabel(element.currentTime);
  };
}

player.onloadedmetadata = () => {
  if (mediaMode !== 'video' || !awaitingVideoMetadata) return;
  awaitingVideoMetadata = false;
  if (!player.videoWidth) {
    showMedia('audio');
    audioPlayer.src = selectedMedia;
    player.removeAttribute('src');
    player.load();
    status('Ready. Play to preview or click Transcribe to begin.');
  }
  updateControls();
};
player.onerror = () => {
  if (mediaMode !== 'video') return;
  if (active) fail(Error('This video could not be decoded. Try an H.264/AAC MP4.'));
  else status('This file could not be decoded. Choose a supported video or audio file and retry.');
};
audioPlayer.onerror = () => {
  if (mediaMode !== 'audio') return;
  if (active) fail(Error('This audio could not be decoded. Choose a supported audio file and retry.'));
  else status('This audio could not be played. Choose a supported audio file and retry.');
};

window.addEventListener?.('pagehide', () => {
  pendingMicrophone = null;
  clearTimeout(seekTimer); seekingSession = false;
  if (sid && active) {
    const body = JSON.stringify({sid, action: 'stop'});
    if (!navigator.sendBeacon?.('/api/control', body)) {
      fetch('/api/control', {method: 'POST', body, keepalive: true}).catch(() => {});
    }
  }
  if (mediaMode !== 'mic') quietPause();
  active = paused = capturing = false;
  ++epoch;
  releaseMicrophone();
  $('timing').disabled = false;
  syncLanguageControl();
  updateControls();
});

function formatInferTime(seconds) {
  if (seconds == null || !Number.isFinite(seconds)) return '—';
  return seconds < 1 ? `${Math.round(seconds * 1000)} ms` : `${seconds.toFixed(2)} s`;
}

function render(state) {
  lastState = state;
  updateLanguageBadge(state);
  const panel = $('transcript'), nearBottom = panel.scrollHeight - panel.scrollTop - panel.clientHeight < 90;
  const fragment = document.createDocumentFragment();
  for (const row of state.segments || []) {
    const item = document.createElement('div'); item.className = 'segment';
    const stamp = document.createElement('button'); stamp.className = 'stamp';
    const langTag = row.language ? ` · ${row.language}` : '';
    stamp.textContent = `${timeLabel(row.start)}–${timeLabel(row.end)}${langTag}`;
    stamp.disabled = mediaMode === 'mic';
    stamp.onclick = () => { activeElement().currentTime = row.start; };
    const text = document.createElement('p'); text.textContent = row.text; item.append(stamp, text);
    if (row.cap_hit) {
      const warning = document.createElement('div'); warning.className = 'warning';
      warning.textContent = 'Generation limit reached · this segment may be incomplete';
      item.append(warning);
    }
    fragment.append(item);
  }
  if (state.partial) {
    const item = document.createElement('div'); item.className = 'partial';
    const label = document.createElement('small');
    label.textContent = state.partial.language
      ? `Recognizing (${state.partial.language}) · text may change`
      : 'Recognizing · text may change';
    const text = document.createElement('p'); text.textContent = state.partial.text;
    item.append(label, text); fragment.append(item);
  }
  if (!fragment.childNodes.length) {
    const empty = document.createElement('div'); empty.className = 'empty';
    empty.textContent = 'Listening for speech…'; fragment.append(empty);
  }
  panel.replaceChildren(fragment); if (nearBottom) panel.scrollTop = panel.scrollHeight;
  if (firstVisibleS === null && playBeganAt !== null &&
      (state.partial?.text || (state.segments || []).some(row => row.text))) {
    firstVisibleS = (performance.now() - playBeganAt) / 1000;
  }
  if (mediaMode === 'mic') $('position').textContent = timeLabel(state.received_s);
  $('first').textContent = firstVisibleS === null ? '—' : `${firstVisibleS.toFixed(2)} s`;
  $('lag').textContent = `${Math.max(0, state.pending_s || 0).toFixed(1)} s`;
  $('vad').textContent = `${Math.round((state.speech_probability || 0) * 100)}%`;
  $('infer-ms').textContent = formatInferTime(state.last_compute_s);
  const rtfDenom = state.audio_compute_s || state.processed_s || 0;
  $('rtf').textContent = rtfDenom > 0 ? (state.compute_s / rtfDenom).toFixed(3) : '—';
  if (modelStatus === 'loading') status('Reloading model…');
  else if (modelStatus === 'unknown') status('Model reload status unavailable. Restore the connection, then retry reload.');
  else if (modelStatus === 'failed') status(`Incomplete · model unavailable: ${state.model_error || failure?.message || 'Reload the model to retry.'}`);
  else if (failure && failure.sid === sid) status(modelRecovered ? 'Model reloaded · previous transcript incomplete. Click Transcribe to retry.' : `Incomplete · ${failure.message}`);
  else if (state.error) fail(Error(state.error));
  else if (['done', 'stopped'].includes(state.state)) {
    active = false;
    paused = false;
    if (pendingMicrophone) return;
    $('timing').disabled = false;
    syncLanguageControl();
    updateControls();
    status(state.state === 'done' ? 'Complete · all received audio processed.' : 'Stopped · received speech confirmed.');
  }
  else if (state.state === 'running' && active) {
    paused = false;
    updateControls();
    if (mediaMode === 'mic') status('Listening to the microphone…');
    else status(state.partial ? 'Playing · updating temporary text…' : 'Playing · listening for speech…');
  }
  else if (state.state === 'paused') {
    if (active) { paused = true; updateControls(); }
    status('Paused · received speech confirmed.');
  }
}

const events = new EventSource('/api/events');
events.onmessage = event => { clearReconnect(); const state = JSON.parse(event.data); updateModel(state); if (state.sid === sid && sid) render(state); };
events.onerror = () => {
  if (((!active || failure) && modelStatus !== 'loading') || reconnectTimer) return;
  status('Connection interrupted · attempting to reconnect…');
  const session = sid;
  reconnectTimer = setTimeout(() => {
    reconnectTimer = null;
    if (modelStatus === 'loading') updateModel({model_status: 'unknown'});
    else if (active && sid === session) fail(Error('Server connection did not recover within 15 seconds'));
  }, 15000);
};

const confirmedText = () => {
  const incomplete = failure || (lastState?.segments || []).some(row => row.cap_hit);
  const header = incomplete ? `INCOMPLETE TRANSCRIPT${failure ? ': ' + failure.message : ': a generation limit was reached'}\n\n` : '';
  return header + (lastState?.segments || []).map(row => `[${timeLabel(row.start)}] ${row.text}`).join('\n\n');
};
$('copy').onclick = async () => {
  const text = confirmedText();
  try { await navigator.clipboard.writeText(text); status('Confirmed transcript copied.'); }
  catch (_) { const input = document.createElement('textarea'); input.value = text; document.body.append(input); input.select(); document.execCommand('copy'); input.remove(); status('Confirmed transcript copied.'); }
};
$('export').onclick = () => { const url = URL.createObjectURL(new Blob([confirmedText()], {type: 'text/plain;charset=utf-8'})); const a = document.createElement('a'); a.href = url; a.download = 'transcript.txt'; a.click(); setTimeout(() => URL.revokeObjectURL(url), 1000); };

fetch('/api/health').then(response => response.json()).then(data => {
  if (typeof data.max_window_s === 'number' && Number.isFinite(data.max_window_s)) {
    maxWindowS = data.max_window_s;
    for (const id of ['initial', 'refresh']) $(id).max = String(maxWindowS);
  }
  if (!active && !$('timing').disabled && data.preview_policy) {
    for (const [id, key] of [['initial', 'initial_s'], ['refresh', 'refresh_s']]) {
      if (!editedTiming.has(id)) $(id).value = data.preview_policy[key];
    }
  }
  if (Array.isArray(data.supported_languages) && $('language')) {
    const current = $('language').value;
    const autoOpt = document.createElement('option');
    autoOpt.value = '';
    autoOpt.textContent = 'Auto (lock after 1st segment)';
    const options = [autoOpt, ...data.supported_languages.map(lang => {
      const opt = document.createElement('option');
      opt.value = lang;
      opt.textContent = lang;
      return opt;
    })];
    $('language').replaceChildren(...options);
    $('language').value = current;
  }
}).catch(error => status(error.message));
