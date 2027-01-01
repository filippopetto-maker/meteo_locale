(function () {
  'use strict';

  // Radar della Protezione Civile (DPC), preparato da scripts/radar_sito.py a ogni aggiornamento del sito:
  // un'immagine per scansione, servita da noi (1/2027, prima RainViewer)
  const BASE     = 'data/radar/';
  const META_URL = BASE + 'radar.json';
  const ATTRIBUZIONE = 'Radar: <a href="https://dpc-radar.readthedocs.io/it/latest/" target="_blank" rel="noopener">' +
    'Protezione Civile, Radar-DPC</a>, elaborato, <a href="https://creativecommons.org/licenses/by-sa/4.0/deed.it" target="_blank" rel="noopener">CC BY-SA 4.0</a>';
  const FERMO_S   = 60 * 60;       // oltre un'ora la barra dice «Fermo alle»
  const SCADUTO_S = 3 * 60 * 60;   // oltre tre ore il radar non si mostra
  const OPACITY           = 0.6;
  const PLAY_INTERVAL_MS  = 500;
  const REFRESH_INTERVAL_MS = 10 * 60 * 1000;

  let map = null;
  let frames = [];        // [{ time, path, url, bounds }]
  let nowIndex = -1;      // indice dell'ultima scansione
  let currentIndex = -1;
  let tileLayer = null;
  let playTimer = null;
  let refreshTimer = null;
  let playing = false;
  let active = false;
  let updateCallback = null;

  // ─── DOM ──────────────────────────────────────────────────────────────
  let elTimeline, elPlayBtn, elSlider, elNowMarker,
      elLabelStart, elLabelNow, elLabelEnd, elUnavailable, elControls;

  const RADAR_DISCLAIMER = 'Pioggia osservata dai radar della Protezione Civile, non previsione e non allerta ufficiale. ' +
    'Dove il radar non vede, la mappa resta senza colori.';

  function buildDom() {
    elTimeline = document.createElement('div');
    elTimeline.id = 'radar-timeline';
    elTimeline.className = 'radar-timeline';
    elTimeline.style.display = 'none';
    // PWA e PC (dal 22/11): card compatta come la barra Ora/+48 h — play, cursore e ora del fotogramma su una riga,
    // sotto la scala colori (spostata qui da app.js). Fonte e licenza qui: sul telefono la card copre l'attribuzione della mappa.
    elTimeline.innerHTML =
      `<div class="radar-timeline-row" id="radar-controls">` +
      `<button id="radar-play" class="radar-play-btn" title="Play/Pausa" type="button">▶</button>` +
      `<div class="radar-track-wrap">` +
      `<input type="range" id="radar-slider" class="radar-slider" min="0" max="0" step="1" value="0" aria-label="Fotogramma radar">` +
      `<div id="radar-now-marker" class="radar-now-marker"></div>` +
      `</div>` +
      `<span id="radar-label-now" class="fc48-now radar-note" title="${RADAR_DISCLAIMER}"></span>` +
      `</div>` +
      `<div id="radar-labels-row" hidden><span id="radar-label-start"></span><span id="radar-label-end"></span></div>` +
      `<div class="radar-legend-slot"></div>` +
      `<div class="radar-credit" id="radar-credit">${ATTRIBUZIONE}</div>` +
      `<div id="radar-unavailable" class="radar-unavailable" style="display:none">⚠️ Radar non disponibile</div>`;
    document.body.appendChild(elTimeline);

    elControls    = document.getElementById('radar-controls');
    elPlayBtn     = document.getElementById('radar-play');
    elSlider      = document.getElementById('radar-slider');
    elNowMarker   = document.getElementById('radar-now-marker');
    elLabelStart  = document.getElementById('radar-label-start');
    elLabelNow    = document.getElementById('radar-label-now');
    elLabelEnd    = document.getElementById('radar-label-end');
    elUnavailable = document.getElementById('radar-unavailable');

    elPlayBtn.addEventListener('click', togglePlay);
    elSlider.addEventListener('input', (e) => {
      if (playing) pause();
      showFrame(parseInt(e.target.value, 10));
    });
  }

  // ─── Formattazione ────────────────────────────────────────────────────
  function formatEpoch(sec) {
    return new Date(sec * 1000).toLocaleTimeString('it-IT', {
      timeZone: 'Europe/Rome', hour: '2-digit', minute: '2-digit',
    });
  }

  function minutesLabel(min) {
    const abs = Math.abs(min);
    if (abs >= 60 && abs % 60 === 0) return `${abs / 60}h`;
    return `${abs}min`;
  }

  // ─── Fetch & costruzione frame ────────────────────────────────────────
  // Elenco dei fotogrammi: scaricato in anticipo all'avvio (prefetch) e tenuto 5 minuti, così il
  // passaggio al Radar non aspetta la rete (~0,8 s di mappa vuota, 8/11)
  const META_TTL_MS = 5 * 60 * 1000;
  let metaAt = 0, metaPromise = null;
  async function fetchRadarFrames() {
    if (metaPromise) return metaPromise;
    metaPromise = fetchRadarFramesNow().finally(() => { metaPromise = null; });
    return metaPromise;
  }
  async function fetchRadarFramesNow() {
    try {
      const res = await fetch(META_URL, { cache: 'no-store' });
      if (!res.ok) throw new Error(`radar.json: HTTP ${res.status}`);
      const data = await res.json();
      const limite = Date.now() / 1000 - SCADUTO_S;
      const newFrames = (data.scansioni || []).map(nome => {
        const [, a, m, g, h, min] = nome.match(/^(\d{4})(\d\d)(\d\d)T(\d\d)(\d\d)$/);
        return { time: Date.UTC(a, m - 1, g, h, min) / 1000, path: nome, url: `${BASE}${nome}.png`, bounds: data.confini };
      });
      if (!newFrames.length || newFrames[newFrames.length - 1].time < limite) throw new Error('nessuna scansione recente');
      metaAt = Date.now();

      const wasEmpty = frames.length === 0;
      const previousTime = (!wasEmpty && currentIndex >= 0 && frames[currentIndex])
        ? frames[currentIndex].time : null;
      const sullUltima = wasEmpty || currentIndex === nowIndex;   // chi guarda l'ultima passa alla nuova

      frames = newFrames;
      nowIndex = frames.length - 1;

      if (sullUltima) {
        currentIndex = nowIndex;
      } else if (previousTime != null) {
        const sameIdx = frames.findIndex(f => f.time === previousTime);
        currentIndex = sameIdx >= 0 ? sameIdx : Math.min(currentIndex, frames.length - 1);
      }
      return true;
    } catch (err) {
      console.error('Radar: fetch metadati fallito —', err);
      return false;
    }
  }

  function getLastObservedTime() {
    return (nowIndex >= 0 && frames[nowIndex]) ? frames[nowIndex].time : null;
  }

  // ─── Rendering frame ────────────────────────────────────────────────
  // Scorrimento fluido: un livello per fotogramma, caricato in anticipo (opacità 0); cambiare
  // fotogramma = cambiare quale livello è visibile, con una breve dissolvenza (.radar-frame in
  // index.html). Se il fotogramma scelto non ha ancora finito di caricare, quello di prima resta
  // visibile finché non arriva, così la mappa non resta vuota.
  // Per contenere rete e memoria sulla mappa stanno solo i fotogrammi vicini a quello mostrato
  // (±NEIGHBORS); durante il play tutti, perché l'animazione li attraversa in fila. I livelli
  // tolti liberano le immagini decodificate; i riquadri restano nella cache HTTP del browser.
  const frameLayers = new Map();   // path → { layer, loaded }
  let shownPath = null;            // fotogramma visibile adesso

  function layerFor(frame) {
    let entry = frameLayers.get(frame.path);
    if (entry) return entry;
    const layer = L.imageOverlay(frame.url, frame.bounds, {
      opacity: 0, className: 'radar-frame',
    });
    entry = { layer, loaded: false };
    layer.on('load', () => {
      entry.loaded = true;
      // era il fotogramma richiesto ma non ancora pronto: ora si può nascondere il precedente
      if (frames[currentIndex] && frames[currentIndex].path === frame.path) reveal(frame.path);
    });
    frameLayers.set(frame.path, entry);
    layer.addTo(map);
    return entry;
  }

  function reveal(path) {
    for (const [p, e] of frameLayers) e.layer.setOpacity(p === path ? OPACITY : 0);
    shownPath = path;
    tileLayer = frameLayers.get(path).layer;
  }

  const NEIGHBORS = 2;

  // Livelli per i fotogrammi da tenere pronti; via gli altri (mai quello ancora a schermo)
  function syncFrameLayers() {
    const wanted = playing
      ? frames
      : frames.filter((_, i) => Math.abs(i - currentIndex) <= NEIGHBORS);
    const keep = new Set(wanted.map(f => f.path));
    if (shownPath) keep.add(shownPath);
    for (const [p, e] of frameLayers) {
      if (!keep.has(p)) { map.removeLayer(e.layer); frameLayers.delete(p); }
    }
    // prima i più vicini al fotogramma corrente, così arrivano per primi
    wanted.slice()
      .sort((a, b) => Math.abs(frames.indexOf(a) - currentIndex) - Math.abs(frames.indexOf(b) - currentIndex))
      .forEach(layerFor);
  }

  function clearFrameLayers() {
    for (const e of frameLayers.values()) map.removeLayer(e.layer);
    frameLayers.clear();
    shownPath = null;
    tileLayer = null;
  }

  function showFrame(index) {
    if (!map || index < 0 || index >= frames.length) return;
    currentIndex = index;
    const frame = frames[index];
    const entry = layerFor(frame);
    // Non ancora pronto (e c'è già qualcosa a schermo): resta il precedente, il 'load' farà il cambio
    if (entry.loaded || !shownPath || !frameLayers.has(shownPath)) reveal(frame.path);
    syncFrameLayers();
    syncSliderPosition();
    updateNowLabel();
  }

  // ─── Timeline UI ────────────────────────────────────────────────────
  function renderTimelineStructure() {
    if (frames.length === 0) return;
    const total = frames.length;
    elSlider.max = String(total - 1);
    elSlider.value = String(currentIndex);

    const pastFrac = total > 1 ? (nowIndex / (total - 1)) * 100 : 100;
    elSlider.style.background =
      `linear-gradient(to right, rgba(255,255,255,0.25) 0%, rgba(255,255,255,0.25) ${pastFrac}%, ` +
      `var(--accent) ${pastFrac}%, var(--accent) 100%)`;
    elNowMarker.style.left = pastFrac + '%';

    const nowTime = getLastObservedTime();
    const startDiffMin = Math.round((frames[0].time - nowTime) / 60);
    elLabelStart.textContent = `${minutesLabel(startDiffMin)} fa`;
    updateNowLabel();

    if (nowIndex < total - 1) {
      const endDiffMin = Math.round((frames[total - 1].time - nowTime) / 60);
      elLabelEnd.textContent = `+${minutesLabel(endDiffMin)}`;
      elLabelEnd.style.visibility = 'visible';
    } else {
      elLabelEnd.textContent = '';
      elLabelEnd.style.visibility = 'hidden';
    }
  }

  // L'etichetta a destra del cursore dice l'ora della scansione mostrata, mai «adesso»: ha sempre qualche minuto
  function updateNowLabel() {
    if (!elLabelNow || currentIndex < 0 || !frames[currentIndex]) return;
    const t = formatEpoch(frames[currentIndex].time);
    const fermo = Date.now() / 1000 - frames[nowIndex].time > FERMO_S;
    elLabelNow.textContent = currentIndex !== nowIndex ? t : `${fermo ? 'Fermo alle' : 'Ultimo'} ${t}`;
  }

  function syncSliderPosition() {
    if (document.activeElement !== elSlider) {
      elSlider.value = String(currentIndex);
    }
  }

  function showUnavailable(show) {
    elUnavailable.style.display = show ? '' : 'none';
    elControls.style.display = show ? 'none' : '';
    document.getElementById('radar-credit').style.display = show ? 'none' : '';
    document.getElementById('radar-labels-row').style.display = show ? 'none' : '';
  }

  // ─── Play / pause ───────────────────────────────────────────────────
  function updatePlayButtonUI() {
    elPlayBtn.textContent = playing ? '⏸' : '▶';
  }

  function play() {
    if (playTimer || frames.length < 2) return;
    playing = true;
    updatePlayButtonUI();
    syncFrameLayers();   // in play servono tutti
    playTimer = setInterval(() => {
      let next = currentIndex + 1;
      if (next >= frames.length) next = 0;
      showFrame(next);
    }, PLAY_INTERVAL_MS);
  }

  function pause() {
    if (playTimer) { clearInterval(playTimer); playTimer = null; }
    playing = false;
    updatePlayButtonUI();
    if (map && active) syncFrameLayers();   // torna ai soli vicini
  }

  function togglePlay() { playing ? pause() : play(); }

  // ─── Auto refresh (ogni 10 min, senza resettare l'animazione) ──────────
  function startAutoRefresh() {
    stopAutoRefresh();
    refreshTimer = setInterval(async () => {
      const ok = await fetchRadarFrames();
      if (!active) return;
      if (ok) {
        showUnavailable(false);
        renderTimelineStructure();
        showFrame(currentIndex);
        if (updateCallback) updateCallback(getLastObservedTime());
      } else if (frames.length && Date.now() / 1000 - getLastObservedTime() > SCADUTO_S) {
        // pagina rimasta aperta con il radar fermo: meglio niente che pioggia di ore prima
        pause();
        clearFrameLayers();
        frames = []; currentIndex = nowIndex = -1;
        showUnavailable(true);
        if (updateCallback) updateCallback(null);
      }
    }, REFRESH_INTERVAL_MS);
  }

  function stopAutoRefresh() {
    if (refreshTimer) { clearInterval(refreshTimer); refreshTimer = null; }
  }

  // ─── API pubblica ───────────────────────────────────────────────────
  async function activate() {
    active = true;
    if (!elTimeline) buildDom();
    elTimeline.style.display = 'flex';

    const fresh = frames.length > 0 && Date.now() - metaAt < META_TTL_MS;
    const ok = fresh ? true : await fetchRadarFrames();
    if (!active) return;   // nel frattempo si è tornati a un altro livello
    if (!ok) {
      showUnavailable(true);
      if (updateCallback) updateCallback(null);
      return;
    }
    showUnavailable(false);
    renderTimelineStructure();
    showFrame(currentIndex);   // carica anche i vicini
    startAutoRefresh();
    if (updateCallback) updateCallback(getLastObservedTime());
  }

  function deactivate() {
    active = false;
    stopAutoRefresh();
    pause();
    if (map) clearFrameLayers();
    if (elTimeline) elTimeline.style.display = 'none';
  }

  function init(leafletMap) {
    map = leafletMap;
  }

  window.RadarLayer = {
    init,
    activate,
    deactivate,
    isActive: () => active,
    // Elenco dei fotogrammi in anticipo, senza disegnare niente
    prefetch: () => { if (!frames.length) fetchRadarFrames(); },
    onUpdate: (cb) => { updateCallback = cb; },
  };
})();
