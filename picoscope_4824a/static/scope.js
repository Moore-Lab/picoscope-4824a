/* PicoScope 4824A panel.
 *
 * Every control here calls the same /api/<command> route the CLI calls, so the
 * page has no capability the command line lacks. The command list at the
 * bottom of the sidebar is rendered from /describe, i.e. from the same
 * registry the CLI builds its subcommands from.
 *
 * Two modes, and the instrument runs one at a time:
 *   DAQ   — what the scope is for, and what the page opens on. Fixed-length
 *           acquisitions written as usphere-DAQ HDF5 files (daq-*). Each one
 *           that lands replaces the last on the plot; overlays — a pinned
 *           acquisition, a saved file, a run's averaged ASD — stay put while
 *           they do, so a benchmark can sit under the live updates.
 *   Scope — triggered sweeps (sweep-*): a repetitive signal stands still, and
 *           the trigger level and position are markers you can drag.
 * And one viewer, which never takes the instrument from anything:
 *   Files — the recordings library (files, file-waveform, file-spectrum):
 *           waveforms, ASD or PSD, several files at once, or one averaged
 *           curve over a whole run.
 * The page follows the instrument: a DAQ run or a sweep started elsewhere
 * brings its mode up. Streaming is still in the API but not on this page; a
 * stream started from the CLI shows as a banner, because it blocks both modes.
 *
 * URLs are RELATIVE (no leading slash) so the page works both standalone at /
 * and mounted under /scope by the xsphere-daq panel.
 */
'use strict';

const CHANNELS = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H'];
// SIX digits, not the shorter '#5cf' form, and that is load-bearing: the
// envelope band below is filled with `color + '38'` to get 22% alpha, and
// '#5cf38' is a 5-digit hex -- not a valid CSS colour. An invalid fillStyle
// is a SILENT no-op in Canvas2D, so the band kept whatever fillStyle the
// axis labels left behind ('#666') and painted flat opaque grey over the
// grid instead of a translucent channel-coloured band. Expanding to 6
// digits makes `color + '38'` a valid 8-digit hex. Same colours as before
// (3-digit hex expands by doubling each digit), so the traces are unchanged.
const COLORS = ['#55ccff', '#ffdd66', '#ff8866', '#88ff88',
                '#cc99ff', '#66cccc', '#ffaa88', '#aaaaff'];
const RANGES = ['R_10MV', 'R_20MV', 'R_50MV', 'R_100MV', 'R_200MV', 'R_500MV',
                'R_1V', 'R_2V', 'R_5V', 'R_10V', 'R_20V', 'R_50V'];
const RANGE_LABEL = { R_10MV: '±10 mV', R_20MV: '±20 mV', R_50MV: '±50 mV',
  R_100MV: '±100 mV', R_200MV: '±200 mV', R_500MV: '±500 mV', R_1V: '±1 V',
  R_2V: '±2 V', R_5V: '±5 V', R_10V: '±10 V', R_20V: '±20 V', R_50V: '±50 V' };

/** Graticule, as on a bench scope: 10 × 8 divisions. */
const DIV_X = 10;
const DIV_Y = 8;
/** Time/div steps offered, 1-2-5. The API accepts 10 ns .. 10 s. */
const TIME_PER_DIV = [100e-9, 200e-9, 500e-9, 1e-6, 2e-6, 5e-6, 10e-6, 20e-6,
  50e-6, 100e-6, 200e-6, 500e-6, 1e-3, 2e-3, 5e-3, 10e-3, 20e-3, 50e-3,
  100e-3, 200e-3, 500e-3, 1];
/** Corner status, as the server names it -> label and colours. */
const INDICATOR = {
  "trig'd":  { text: "Trig'd",   fg: '#8e8', bg: '#143a24', edge: '#2a6a40' },
  auto:      { text: 'Auto',     fg: '#fd8', bg: '#3a2e14', edge: '#7a5a20' },
  wait:      { text: 'Wait',     fg: '#fd8', bg: '#3a2e14', edge: '#7a5a20' },
  armed:     { text: 'Armed',    fg: '#bbb', bg: '#222',    edge: '#444' },
  'free-run':{ text: 'Free run', fg: '#bbb', bg: '#222',    edge: '#444' },
  stop:      { text: 'Stop',     fg: '#f99', bg: '#3a1414', edge: '#7a3030' },
  error:     { text: 'Error',    fg: '#f99', bg: '#3a1414', edge: '#7a3030' },
  // The page's own, not the server's: nothing has answered for a while.
  offline:   { text: 'Offline',  fg: '#fff', bg: '#5a1a1a', edge: '#a33' },
};

const $ = (id) => document.getElementById(id);
const state = {
  open: false, streaming: false, recording: false,
  online: true,             // false once polls stop getting answers
  misses: 0,                // polls in a row that got no answer
  lastContact: 0,           // when one last did (ms)
  channels: {},
  view: 'daq',
  viewPickedAt: 0,          // when the view last changed, for stale statuses
  sweepState: null,         // server: sweep-trace .state / status .sweep
  sweepCfg: null,           // current settings, with local edits applied
  cfgHoldUntil: 0,          // ignore server config briefly after a local edit (older servers)
  cfgSeq: 0,                // local edits sent; only the latest's reply settles
  cfgSettledAt: 0,          // when it did: config polled before then is older
  cfgPending: 0,            // sweep-sets in flight: the hold lasts while any is
  cfgAcked: -1,             // newest config_gen in replies to this page's own commands
  noSweepRun: false,        // the server answered sweep-run with a 404 (older)
  sweep: null,              // latest sweep payload
  sweepId: -1,
  sweepEpoch: null,         // the server session sweepId counts in
  saving: false,            // a sweep-save is in flight
  drag: null,               // { kind: 'level' | 'position', value } (+ start, grab, moved on the canvas)
  geom: null,               // last scope layout, for pointer hit-testing
  daqState: null,           // server: status .daq / daq-preview .state
  daqPreview: null,         // last acquisition, reduced for drawing
  daqId: -1,
  daqEpoch: null,           // the server session daqId counts in
  files: { dir: '', listing: null, selected: [], channels: [],
           waveform: null, spectrum: null, busy: false },
  overlays: [],             // DAQ view: references that survive each wipe
  picker: { dir: '', listing: null },
};

/** Overlays survive a reload: a benchmark is worth keeping across one. */
const OVERLAY_KEY = 'picoscope.overlays';
/** Overlays draw dashed, each in its own colour, so they never read as live. */
const OVERLAY_COLORS = ['#f2f2f2', '#ff6fcf', '#b6ff6a', '#ffb347', '#6fe7ff', '#b79bff'];
/** Distinguishes an overlay's channels from one another. */
const OVERLAY_DASH = [[6, 4], [2, 3], [10, 3, 2, 3], [4, 2], [8, 6]];

/* ------------------------------------------------------------------ api */

/** How long a poll waits for its answer to start, and then for each further
 *  piece of it: a server that hangs, rather than refusing the connection,
 *  must still count as gone, and so must a link that drops mid-answer. A big
 *  preview over a slow remote link keeps arriving, so it is not cut off.
 *  Commands get no limit — opening the unit, starting a run or averaging a
 *  folder can take longer. */
const POLL_TIMEOUT_MS = 3000;

async function api(name, params = {}, mutates = false, timeoutMs = 0) {
  const opts = mutates
    ? { method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(params) }
    : { method: 'GET' };
  const qs = !mutates && Object.keys(params).length
    ? '?' + new URLSearchParams(params) : '';
  const ctl = timeoutMs ? new AbortController() : null;
  let timer = null;
  const arm = () => { clearTimeout(timer); timer = setTimeout(() => ctl.abort(), timeoutMs); };
  if (ctl) { opts.signal = ctl.signal; arm(); }
  let resp = null;
  try {
    resp = await fetch(`api/${name}${qs}`, opts);
    let text = '';
    if (ctl && resp.body) {
      // Read it piece by piece, so the limit is on silence, not on the whole
      // answer. Aborting errors the read, which lands in the catch below.
      const reader = resp.body.getReader(), dec = new TextDecoder();
      for (;;) {
        arm();
        const { done, value } = await reader.read();
        if (done) break;
        text += dec.decode(value, { stream: true });
      }
      text += dec.decode();
    } else {
      text = await resp.text();
    }
    try {
      return JSON.parse(text);
    } catch (err) {
      // It answered, just not in JSON (a crash page): the server is there.
      // A gateway saying the server behind it does not answer counts as gone.
      return { ok: false, error: `HTTP ${resp.status} ${resp.statusText}`.trim(),
               error_type: 'HTTPError', unreachable: resp.status >= 502 && resp.status <= 504 };
    }
  } catch (err) {
    const error = !(ctl && ctl.signal.aborted) ? String(err)
      : resp ? 'the answer stopped arriving' : `no answer within ${timeoutMs / 1000} s`;
    // `unreachable`: no answer at all, as opposed to a command the server
    // refused. Only this counts towards Offline.
    return { ok: false, error, error_type: 'NetworkError', unreachable: true };
  } finally {
    clearTimeout(timer);
  }
}

let statusHeldUntil = 0;

/** Put a message in the header. An error is held for a few seconds, so the
 *  periodic status line (sayLive) cannot replace it before anyone reads it. */
function say(text, kind, holdMs = kind === 'err' ? 5000 : 0) {
  if (holdMs) statusHeldUntil = Date.now() + holdMs;
  const el = $('status');
  el.textContent = text;
  el.className = 'status' + (kind ? ' ' + kind : '');
}

function sayLive(text, kind) {
  if (Date.now() < statusHeldUntil) return;
  say(text, kind, 0);
}

/** Report a failed command where the user can see it, and return ok-ness. */
function check(result, what) {
  if (result && result.ok) {
    const warn = result.warning || (result.stream && result.stream.warning);
    if (warn) say(warn, 'busy');
    return true;
  }
  say(`${what}: ${(result && result.error) || 'failed'}`, 'err');
  return false;
}

/* -------------------------------------------------------------- contact */

/** Polls in a row with no answer, and how long with none, before the page
 *  says Offline: one miss can be a blip; two over 1.4 s is a server that is
 *  down, restarting or hung. The time matters while the scope runs: the
 *  sweep poll asks every 120 ms, so a blip of 250 ms can miss twice. */
const OFFLINE_AFTER = 2;
const OFFLINE_SILENCE_MS = 1400;

/** Count a poll's outcome. False when it got no answer at all. */
function noteContact(result) {
  if (!result.unreachable) {
    state.misses = 0;
    state.lastContact = Date.now();
    return true;
  }
  state.misses += 1;
  if (state.online && state.misses >= OFFLINE_AFTER
      && Date.now() - state.lastContact >= OFFLINE_SILENCE_MS) goOffline();
  return false;
}

function sayOffline() {
  say(state.lastContact
    ? `offline — no answer from the server since ${new Date(state.lastContact).toLocaleTimeString()}`
    : 'offline — the server does not answer', 'err');
}

/** A frozen trace must not look live: say so wherever it shows. */
function goOffline() {
  state.online = false;
  $('offline').hidden = false;
  $('daq-progress').textContent = 'offline';
  sayOffline();
  renderPlan();
  renderButtons();
  drawPlot();
}

/** The first good status after an outage. The server may be a new process
 *  whose sweep and acquisition ids started again, so ask for the latest of
 *  each rather than for "newer than" a cursor from before. Whether it is a
 *  new process, and so whether the picture held is stale, is checkEpoch's
 *  call; a server too old to send an epoch only gets this. */
function goOnline() {
  state.online = true;
  $('offline').hidden = true;
  state.sweepId = -1;
  state.daqId = -1;
  state.noSweepRun = false;               // it may be a newer server now
  say('reconnected');
  pollSweepSoon();
  pollDaqSoon();
}

/** Each server process numbers its sweeps and acquisitions from 1 again, and
 *  names itself with an epoch (one for sweeps, one for DAQ). A new one means
 *  the cursor and the picture belong to a process that is gone: drop both,
 *  even while the new one has nothing to show yet — an old trace, legend and
 *  measurements under a live indicator read as live. Then ask for its latest.
 *  `kind` is 'sweep' or 'daq'; `st` is that state from any answer. */
function checkEpoch(kind, st) {
  const epoch = st && st.epoch;
  const key = kind === 'sweep' ? 'sweepEpoch' : 'daqEpoch';
  if (!epoch || epoch === state[key]) return;     // an old server sends none
  const was = state[key];
  state[key] = epoch;
  // A run the old process was taking died with it. Nothing else says so: the
  // header still read 'run started', and a quick restart never shows Offline.
  const held = kind === 'sweep' ? state.sweepState : state.daqState;
  if (was && held && held.running) {
    say(kind === 'sweep' ? 'the server restarted — the scope was stopped'
                         : 'the server restarted — the DAQ run was interrupted', 'err');
  }
  if (kind === 'sweep') {
    state.cfgAcked = -1;                          // its config_gen starts at 0 again
    state.noSweepRun = false;                     // and it may know sweep-run
    if (!state.sweep && state.sweepId < 0) return;  // nothing held yet
    state.sweep = null;
    state.sweepId = -1;
    pollSweepSoon();
  } else {
    if (!state.daqPreview && state.daqId < 0) return;
    state.daqPreview = null;
    state.daqId = -1;
    pollDaqSoon();
  }
  renderLegend();
  renderMeasurementTable();
  renderButtons();
  drawPlot();
}

/* ------------------------------------------------------------- channels */

function buildChannels() {
  const host = $('channels');
  host.innerHTML = '';
  CHANNELS.forEach((ch, i) => {
    const row = document.createElement('div');
    row.className = 'chan';
    row.id = `chan-${ch}`;

    const box = document.createElement('input');
    box.type = 'checkbox';
    box.id = `en-${ch}`;
    box.addEventListener('change', () => pushChannel(ch));

    const swatch = document.createElement('span');
    swatch.className = 'swatch';
    swatch.style.background = COLORS[i];

    const name = document.createElement('span');
    name.className = 'name';
    name.textContent = ch;

    const range = document.createElement('select');
    range.id = `rng-${ch}`;
    RANGES.forEach((r) => {
      const opt = document.createElement('option');
      opt.value = r;
      opt.textContent = RANGE_LABEL[r];
      if (r === 'R_5V') opt.selected = true;
      range.appendChild(opt);
    });
    range.addEventListener('change', () => pushChannel(ch));

    const coupling = document.createElement('select');
    coupling.id = `cpl-${ch}`;
    ['DC', 'AC'].forEach((c) => {
      const opt = document.createElement('option');
      opt.value = c; opt.textContent = c;
      coupling.appendChild(opt);
    });
    coupling.addEventListener('change', () => pushChannel(ch));

    row.append(box, swatch, name, range, coupling);
    host.appendChild(row);
  });

  const src = $('t-source');
  CHANNELS.forEach((ch) => {
    const opt = document.createElement('option');
    opt.value = ch; opt.textContent = ch;
    src.appendChild(opt);
  });
}

async function pushChannel(ch) {
  const params = {
    channel: ch,
    enabled: $(`en-${ch}`).checked,
    range: $(`rng-${ch}`).value,
    coupling: $(`cpl-${ch}`).value,
  };
  // Keep an offset set from the CLI; the page has no offset control, and
  // leaving it out would reset it to zero.
  const known = state.channels[ch];
  if (known && known.analogue_offset) params.offset = known.analogue_offset;
  const result = await api('channel-set', params, true);
  if (check(result, `channel ${ch}`)) {
    say(`channel ${ch} updated`);
    refreshDaqPlan();
  }
  refresh();
}

function renderChannels(channels) {
  channels.forEach((c) => {
    state.channels[c.channel] = c;
    const box = $(`en-${c.channel}`);
    const rng = $(`rng-${c.channel}`);
    const cpl = $(`cpl-${c.channel}`);
    const row = $(`chan-${c.channel}`);
    if (!box) return;
    if (document.activeElement !== box) box.checked = c.enabled;
    if (document.activeElement !== rng) rng.value = c.range;
    if (document.activeElement !== cpl) cpl.value = c.coupling;
    row.classList.toggle('off', !c.enabled);
  });
  [...$('t-source').options].forEach((opt) => {
    const c = state.channels[opt.value];
    opt.textContent = opt.value + (c && !c.enabled ? ' (off)' : '');
  });
  renderLegend();
}

function enabledChannels() {
  return CHANNELS.filter((ch) => state.channels[ch] && state.channels[ch].enabled);
}

/* ------------------------------------------------------------ over range */

/** What the plot shows: the sweep in Scope, the last acquisition in DAQ. */
function shownData() {
  return state.view === 'scope' ? state.sweep
    : state.view === 'daq' ? state.daqPreview : null;
}

/** Did `ch` go past its range in `data`? The driver's over-range bit, as the
 *  sweep's or the acquisition's `overflow`, else the measurement's own flag.
 *  A server too old to send either reads as not clipped. */
function overRange(data, ch) {
  if (!data) return false;
  if (data.overflow && ch in data.overflow) return !!data.overflow[ch];
  const m = data.measurements && data.measurements[ch];
  return !!(m && m.overflow);
}

/** The range (volts) the data was taken on: its own, else the run's (an
 *  older server sends no ranges with an acquisition). */
function rangeOf(data, ch) {
  const plan = state.view === 'daq' && state.daqState && state.daqState.plan;
  return (data && data.ranges && data.ranges[ch]) || (plan && plan.ranges && plan.ranges[ch]) || 0;
}

/** The range the data was taken on, as a label; failing that, the one now. */
function takenOn(data, ch) {
  const v = rangeOf(data, ch);
  if (v) return `±${fmtSI(v, 'V')}`;
  return (state.channels[ch] && RANGE_LABEL[state.channels[ch].range]) || '';
}

/** The middle of the ADC's window when the data was taken, in the data's
 *  volts. A server that takes the analogue offset out of its volts sends the
 *  offset with them (or with the run's plan), and its rails then sit at
 *  ±range less the offset; an older one sends the ADC's own volts, about 0. */
function centreOf(data, ch) {
  const plan = state.view === 'daq' && state.daqState && state.daqState.plan;
  const off = data && data.offsets ? data.offsets : plan && plan.offsets;
  return off && off[ch] ? -off[ch] : 0;
}

/** A rail of the data's window as a label: +1 the top one, -1 the bottom. */
function railText(data, ch, rail) {
  const v = centreOf(data, ch) + rail * rangeOf(data, ch);
  return v ? `${v > 0 ? '+' : '−'}${fmtSI(Math.abs(v), 'V')}` : '0 V';
}

/** A record that stays this close to a rail (as a fraction of the range) sits on it. */
const AT_RAIL = 0.99;

/** +1 when every sample of a clipped record sits on its top rail, -1 on its
 *  bottom one, else 0. Its p-p then says nothing (it is about 0), and the
 *  signal was past that rail the whole time. */
function railed(data, ch) {
  const m = data && data.measurements && data.measurements[ch];
  const r = rangeOf(data, ch), c = centreOf(data, ch);
  if (!m || !r || !overRange(data, ch)) return 0;
  if (m.min != null && m.min - c >= AT_RAIL * r) return 1;
  if (m.max != null && m.max - c <= -AT_RAIL * r) return -1;
  return 0;
}

function overTitle(data, ch) {
  const rail = railed(data, ch);
  const what = rail
    ? `Every sample sits on its ${railText(data, ch, rail)} rail: `
      + `the signal was ${rail > 0 ? 'above' : 'below'} it the whole record, so the mean is a bound. `
    : `${state.view === 'daq' ? 'p-p and ac rms read' : 'p-p reads'} at least the value shown, `
      + 'the mean and rms are unreliable, the frequency is unaffected. ';
  // An analogue offset moves the window off ±range about 0 V: name the window,
  // and the offset as the other way out.
  const off = -centreOf(data, ch);
  const past = off
    ? `its ${railText(data, ch, -1)} to ${railText(data, ch, 1)} window (${takenOn(data, ch)} `
      + `with a ${off > 0 ? '+' : '−'}${fmtSI(Math.abs(off), 'V')} offset)`
    : `its ${takenOn(data, ch)} range`;
  return `${ch} went past ${past}: the trace is clipped at the rails. `
    + what + (off ? 'Choose a larger range or a different analogue offset.' : 'Choose a larger range.');
}

/** The red OVER tag a clipped channel gets in the legend. */
function overTag(data, ch) {
  const tag = document.createElement('b');
  tag.className = 'over';
  tag.textContent = 'OVER';
  tag.title = overTitle(data, ch);
  return tag;
}

/** Clipping only pulls samples in towards the range, so these can only come
 *  out low and read "at least". */
const AT_LEAST = new Set(['vpp', 'std']);

/** A measurement as the legend and the table show it. A clipped channel's
 *  amplitudes are marked, never plain: ≥ where the value is a bound, ⚠ on the
 *  mean and rms, which clipping changes by an amount the samples cannot tell.
 *  Frequency comes from level crossings, which clipping leaves where they
 *  were, so it stays as it is. A record sitting on one rail (`rail`, from
 *  railed()) has no p-p to speak of, and every sample was past that rail, so
 *  its mean is a bound too. */
function measText(key, val, clipped, rail = 0) {
  if (val == null) return '—';
  if (key === 'freq_hz') return fmtFreq(val);
  if (!clipped) return fmtVolts(val);
  if (rail && key === 'vpp') return 'at rail';
  const mark = AT_LEAST.has(key) ? '≥'
    : rail && key === 'mean' ? (rail > 0 ? '≥' : '≤') : '⚠';
  return `${mark} ${fmtVolts(val)}`;
}

function renderLegend() {
  if (state.view === 'files') return;          // drawFiles writes its own
  const host = $('legend');
  host.innerHTML = '';
  const data = shownData();
  const meas = (data && data.measurements) || {};
  enabledChannels().forEach((ch) => {
    const el = document.createElement('span');
    const dot = document.createElement('i');
    dot.style.background = COLORS[CHANNELS.indexOf(ch)];
    // DAQ names the range the acquisition shown was taken on: the setting may
    // have changed since. Scope names the one set now, which it draws on.
    const daq = state.view === 'daq' && data;
    let text = `${ch}  ${daq ? takenOn(data, ch) : RANGE_LABEL[state.channels[ch].range] || ''}`;
    // An analogue offset shifts the window the screen shows (the page cannot
    // set one, so it may come as a surprise): say so.
    const off = daq ? -centreOf(data, ch) : state.channels[ch].analogue_offset || 0;
    if (off) text += ` ${off > 0 ? '+' : '−'}${fmtSI(Math.abs(off), 'V')} offset`;
    // Scope view draws each channel on its own range: say its scale.
    if (state.view === 'scope') text += ` · ${fmtSI(chanRange(ch) / (DIV_Y / 2), 'V')}/div`;
    const m = meas[ch];
    const clip = overRange(data, ch);
    const rail = railed(data, ch);
    if (m) {
      text += rail ? ` · at the ${railText(data, ch, rail)} rail`
        : ` · ${measText('vpp', m.vpp, clip)} pp`;
      if (m.freq_hz) text += ` · ${fmtFreq(m.freq_hz)}`;
      else if (state.view === 'daq' && m.rms != null) text += ` · ${measText('rms', m.rms, clip)} rms`;
    }
    el.append(dot, document.createTextNode(text));
    if (clip) {
      const tag = overTag(data, ch);
      // A Scope trace still held from another range (stopped, or waiting on
      // a trigger): the label is the range now, so the tag names the one hit.
      const was = rangeOf(data, ch);
      if (!daq && was && Math.abs(was - chanRange(ch)) > 1e-6 * was) {
        tag.textContent += ` ${takenOn(data, ch)}`;
      }
      el.append(tag);
    }
    host.appendChild(el);
  });
  if (state.view === 'daq') {
    state.overlays.forEach((ov) => {
      const el = document.createElement('span');
      const key = document.createElement('i');
      key.className = 'ovkey';
      key.style.background = 'none';
      key.style.borderTop = `2px dashed ${ov.color}`;
      key.style.height = '0';
      el.append(key, document.createTextNode(ov.label));
      host.appendChild(el);
    });
  }
}

/* ------------------------------------------------------------ formatting */

function fmtVolts(v) {
  const a = Math.abs(v);
  if (a >= 1) return v.toFixed(2) + ' V';
  if (a >= 0.001) return (v * 1000).toFixed(1) + ' mV';
  if (a === 0) return '0 V';
  return (v * 1e6).toFixed(0) + ' µV';
}

function fmtTime(s) {
  if (s >= 60) return (s / 60).toFixed(s % 60 ? 1 : 0) + 'm';
  return s.toFixed(s < 10 ? 1 : 0) + 's';
}

/** 3 significant figures with an SI prefix: 2.5e-3 -> "2.5 m" + unit. */
function fmtSI(v, unit) {
  if (v === 0 || Math.abs(v) < 1e-15) return '0';
  const a = Math.abs(v);
  const steps = [[1e6, 'M'], [1e3, 'k'], [1, ''], [1e-3, 'm'], [1e-6, 'µ'], [1e-9, 'n']];
  for (const [scale, prefix] of steps) {
    if (a >= scale * 0.9995) {
      return `${Number((v / scale).toPrecision(3))} ${prefix}${unit}`;
    }
  }
  return `${Number((v / 1e-9).toPrecision(3))} n${unit}`;
}

function fmtFreq(hz) { return fmtSI(hz, 'Hz'); }

/** A size in bytes, in whatever unit keeps it readable. */
function fmtSize(bytes) {
  if (bytes >= 1e9) return `${(bytes / 1e9).toFixed(2)} GB`;
  if (bytes >= 1e6) return `${(bytes / 1e6).toFixed(1)} MB`;
  if (bytes >= 1e3) return `${(bytes / 1e3).toFixed(0)} kB`;
  return `${bytes} B`;
}

function fmtBytes(bps) {
  if (bps >= 1e6) return (bps / 1e6).toFixed(2) + ' MB/s';
  if (bps >= 1e3) return (bps / 1e3).toFixed(1) + ' kB/s';
  return bps.toFixed(0) + ' B/s';
}

/** A tidy step for the level: about 1/200 of the screen, on a 1-2-5 grid. */
function niceStep(span) {
  const raw = span / 200;
  const mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const r = raw / mag;
  return (r < 1.5 ? 1 : r < 3.5 ? 2 : 5) * mag;
}

function roundTo(v, step) {
  return Number((Math.round(v / step) * step).toPrecision(6));
}

/* ------------------------------------------------------------------ views */

function applyView() {
  document.querySelectorAll('[data-view]').forEach((el) => {
    el.hidden = !el.dataset.view.split(',').includes(state.view);
  });
  ['daq', 'scope'].forEach((v) => {
    $(`view-${v}`).setAttribute('aria-checked', String(state.view === v));
  });
  $('view-files').setAttribute('aria-pressed', String(state.view === 'files'));
  // DAQ and Files draw a waveform above a spectrum; Scope is one display.
  $('plot2').hidden = state.view === 'scope';
  $('plotnote').textContent = '';
  renderLegend();
  renderMeasurementTable();
  // Each visit lists afresh, so runs recorded since the last one show
  // without Refresh; the folder and the files still in it stay selected.
  if (state.view === 'files') loadFolder(state.files.listing ? state.files.dir : '', true);
  if (state.view === 'daq') refreshDaqPlan();
  drawPlot();
}

function daqRunning() {
  return !!(state.daqState && state.daqState.running);
}

/** The mode to return to when the Files viewer is closed. */
state.lastMode = 'daq';

/** Switch views. Going to DAQ stops a running scope (nothing is lost: a sweep
 *  is a display). Going to Scope never stops a DAQ run — that is a dataset —
 *  and says so instead. Files is a viewer and stops nothing. */
async function setView(view) {
  if (view === state.view) return;
  if (view === 'scope' && daqRunning()) {
    say('a DAQ run is in progress — stop it before switching to Scope', 'err');
    return;
  }
  if (view === 'daq' && sweepRunning()) {
    const r = await api('sweep-stop', {}, true);
    if (!check(r, 'stop scope')) return;
    noteOwnGen(r.sweep);
    renderSweepState(r.sweep);
    say('scope stopped — DAQ');
  }
  if (state.view === 'daq' || state.view === 'scope') state.lastMode = state.view;
  state.view = view;
  state.viewPickedAt = Date.now();
  applyView();
  refresh();
  if (view === 'daq') pollDaqSoon();
  if (view === 'scope') pollSweepSoon();
}

/* ------------------------------------------------------------- the scope */

function sweepRunning() {
  return !!(state.sweepState && state.sweepState.running);
}

/** `cfg` with this page's edits applied, as the server will have it: a
 *  standing mode is also the one Run goes back to. */
function withChanges(cfg, changes) {
  const out = { ...cfg, ...changes };
  if (changes.mode && changes.mode !== 'single' && cfg.run_mode) out.run_mode = changes.mode;
  return out;
}

/** Note the settings number (config_gen) on the answer to one of this page's
 *  own commands. An answer carrying an older one is stale, whenever it
 *  arrives (takesConfig). A server too old to number them sends none. */
function noteOwnGen(st) {
  if (!st) return;
  checkEpoch('sweep', st);                // a new server process counts from 0
  if (typeof st.config_gen === 'number') state.cfgAcked = Math.max(state.cfgAcked, st.config_gen);
}

/** Change scope settings. Applied locally at once so controls and markers do
 *  not snap back while the request is in flight. */
async function sweepSet(changes, what = 'setting') {
  if (state.sweepCfg) state.sweepCfg = withChanges(state.sweepCfg, changes);
  const seq = ++state.cfgSeq;
  state.cfgPending += 1;
  state.cfgHoldUntil = Date.now() + 2000;
  syncSweepControls(true);
  drawPlot();
  let result;
  try {
    result = await api('sweep-set', changes, true);
  } finally {
    state.cfgPending -= 1;
  }
  noteOwnGen(result.sweep);
  // Only the latest edit's reply settles the controls. An earlier one,
  // answered while a later edit is in flight (a held arrow key), would pull
  // the knob back, and the next step would start from there.
  if (seq !== state.cfgSeq) { if (!result.ok) check(result, what); return; }
  state.cfgHoldUntil = 0;
  state.cfgSettledAt = Date.now();
  if (check(result, what)) {
    renderSweepState(result.sweep);
  } else {
    refresh();                            // put the controls back as they are
  }
}

/** True for the 404 of a server that has no such command yet. */
function noRoute(result) {
  return result.ok === undefined && result.detail === 'Not Found';
}

/** Run and Single. sweep-run starts a stopped scope or re-arms a running one,
 *  and the server decides which: the page's idea, from a poll up to 120 ms
 *  old, can be wrong — a single may have landed and stopped the scope since,
 *  and a sweep-set would then only have stored the mode. */
async function runScope(mode) {
  say(mode === 'single' ? 'waiting for one trigger…' : 'starting scope…', 'busy');
  let result = state.noSweepRun ? null : await api('sweep-run', { mode }, true);
  if (!result || noRoute(result)) {
    state.noSweepRun = true;              // not asked again until a reconnect
    result = await runScopeOld(mode);
  }
  noteOwnGen(result.sweep);
  if (check(result, 'scope')) {
    state.sweepId = -1;                   // as in startDaq
    renderSweepState(result.sweep);
    // A single can land before this reply; one still waiting is watched in
    // renderSweepState, which replaces 'armed' once it lands or is stopped.
    const waiting = !!(result.sweep && result.sweep.running);
    state.singleArmed = mode === 'single' && waiting;
    say(mode !== 'single' ? 'scope running'
      : waiting ? 'single sweep armed' : 'single sweep captured');
  }
  pollSweepSoon();
}

/** The same against a server from before sweep-run: choose from the last
 *  poll, and if sweep-set finds the scope stopped after all, start it. */
async function runScopeOld(mode) {
  if (sweepRunning()) {
    const r = await api('sweep-set', { mode }, true);
    if (!r.ok || !r.sweep || r.sweep.running) return r;
  }
  return api('sweep-start', { mode }, true);
}

async function stopScope() {
  const result = await api('sweep-stop', {}, true);
  if (check(result, 'stop')) {
    noteOwnGen(result.sweep);
    renderSweepState(result.sweep);
    say('scope stopped');
  }
}

/** Save the sweep on screen. While the scope runs the server has usually
 *  moved on from it, so it is named by id (and the epoch the id counts in).
 *  A server too old to take them drops both and saves its latest: the
 *  reply's sweep_id then differs, and the page says so. */
async function saveSweep() {
  const shown = state.sweep;
  if (!shown || state.saving) return;
  state.saving = true;                    // one at a time: no double save
  renderButtons();
  say('saving sweep…', 'busy');
  let result;
  try {
    result = await api('sweep-save', { name: 'sweep', sweep_id: shown.id,
                                       epoch: shown.epoch }, true);
  } finally {
    state.saving = false;
    renderButtons();
  }
  if (check(result, 'save')) {
    const over = Object.keys(result.overflow || {}).filter((ch) => result.overflow[ch]);
    const other = result.sweep_id !== shown.id;
    say(`saved ${result.saved.split(/[\\/]/).pop()}`
      + (other ? ` — sweep ${result.sweep_id}, not the one on screen (${shown.id})` : '')
      + (over.length ? ` — ${over.join(' ')} over range, clipped` : ''),
      other || over.length ? 'busy' : '', other ? 5000 : 0);
  }
}

/** The mode Run uses: the server's standing mode, with this page's edits, so
 *  after a Single, a reload or on a second client Run still does what the
 *  operator chose. A server too old to send one: the trigger-mode control. */
function selectedMode() {
  const cfg = state.sweepCfg;
  if (cfg && cfg.run_mode) return cfg.run_mode;
  const on = document.querySelector('#t-mode .seg-btn[aria-checked="true"]');
  return on ? on.dataset.mode : 'auto';
}

/** Whether `st`'s settings may replace the page's. Never while one of this
 *  page's edits is in flight or a marker is held. A server that numbers its
 *  settings says which answer is newer, whichever arrives last: one older
 *  than the replies to this page's own commands is stale. Without numbers
 *  (an older server) it goes by time: `asked`, when a poll asked for `st`,
 *  must be after the last local edit settled — the server may not have
 *  applied it before then. */
function takesConfig(st, asked) {
  if (state.drag || state.cfgPending > 0) return false;
  if (typeof st.config_gen === 'number') return st.config_gen >= state.cfgAcked;
  return Date.now() >= state.cfgHoldUntil && asked >= state.cfgSettledAt;
}

function renderSweepState(st, asked = Infinity) {
  if (!st) return;
  checkEpoch('sweep', st);
  state.sweepState = st;
  if (state.singleArmed && !st.running) {
    // Nothing else replaces 'single sweep armed': the single landed (here, or
    // on another client's edit) or the scope was stopped.
    state.singleArmed = false;
    sayLive(st.stopped_reason && st.stopped_reason !== 'stopped'
      ? st.stopped_reason : 'scope stopped');
  }
  if (takesConfig(st, asked)) state.sweepCfg = { ...st.config };
  syncSweepControls(false);
  renderPlan();
  renderButtons();
}

/** Add a value another client set, which the menu lacks, where it sorts:
 *  appended, they piled up after the largest entry in arrival order. */
function addSorted(sel, value, text) {
  const next = [...sel.options].find((o) => Number(o.value) > value);
  sel.add(new Option(text, String(value)), next || null);
}

/** Mirror the settings into the controls, leaving alone whatever the user is
 *  touching. `local` is true when the change came from this page. */
function syncSweepControls(local) {
  const cfg = state.sweepCfg;
  if (!cfg) return;
  const active = document.activeElement;
  // Single is a one-shot, not a standing choice: show the mode that Run goes
  // back to. The server says which; an older one does not, and while it
  // holds 'single' the buttons are left as they were.
  const lit = cfg.run_mode || (cfg.mode !== 'single' ? cfg.mode : null);
  if (lit) {
    document.querySelectorAll('#t-mode .seg-btn').forEach((b) => {
      b.setAttribute('aria-checked', String(b.dataset.mode === lit));
    });
  }
  if (active !== $('t-source')) $('t-source').value = cfg.source;
  if (active !== $('t-dir')) $('t-dir').value = cfg.direction;
  const lvl = $('t-level');
  if (active !== lvl || local) {
    if (!(state.drag && state.drag.kind === 'level')) lvl.value = cfg.level;
  }
  const rng = state.channels[cfg.source];
  if (rng) lvl.step = String(niceStep(rng.range_volts));
  const auto = $('t-auto');
  if (active !== auto) {
    if (![...auto.options].some((o) => Number(o.value) === cfg.auto_ms)) {
      addSorted(auto, cfg.auto_ms, `${cfg.auto_ms} ms`);
    }
    auto.value = String(cfg.auto_ms);
  }
  const div = $('tb-div');
  if (active !== div) {
    const hit = [...div.options].find(
      (o) => Math.abs(Number(o.value) - cfg.time_per_div) <= cfg.time_per_div * 1e-6);
    if (!hit) {
      addSorted(div, cfg.time_per_div, `${fmtSI(cfg.time_per_div, 's')}/div`);
    }
    div.value = hit ? hit.value : String(cfg.time_per_div);
  }
  const smp = $('tb-samples');
  if (active !== smp) {
    if (![...smp.options].some((o) => Number(o.value) === cfg.samples)) {
      // Grouped as the menu's own entries are: '65 536', not '65,536'.
      addSorted(smp, cfg.samples, cfg.samples.toLocaleString('en-US').replace(/,/g, ' '));
    }
    smp.value = String(cfg.samples);
  }
  // The knob follows even while focused: a slider keeps focus after a drag,
  // and a stale knob would make the next arrow key step from the old value.
  // During a drag posNow is the drag's own value, so this cannot fight it;
  // between key presses replies older than the last edit never reach cfg.
  const posNow = state.drag && state.drag.kind === 'position' ? state.drag.value : cfg.position;
  $('tb-pos').value = posNow;
  $('tb-pos-val').textContent = `${Math.round(posNow)} %`;
}

function renderPlan() {
  const st = state.sweepState;
  const host = $('tb-plan');
  if (!st) { host.textContent = ''; return; }
  const cfg = st.config;
  const lines = [];
  if (st.plan) {
    const p = st.plan;
    lines.push(`<b>${p.n_samples.toLocaleString()}</b> samples at `
      + `<b>${fmtSI(p.rate_hz, 'S/s')}</b> · ${fmtSI(p.capture_s, 's')} per sweep`);
  } else {
    lines.push(`${fmtSI(cfg.sweep_s, 's')} per sweep`);
  }
  if (cfg.mode === 'auto') {
    lines.push(`auto fires after ${fmtSI(cfg.auto_ms_effective / 1000, 's')} without a trigger`
      + (cfg.auto_ms ? '' : ' (automatic)'));
  }
  if (!state.online) {
    // A rate from before the outage would read as live.
    lines.push('offline — the trace is the last sweep received');
  } else if (st.running) {
    lines.push(`${st.sweep_rate_hz.toFixed(1)} sweeps/s · ${st.sweeps.toLocaleString()} this run`);
  } else if (st.stopped_reason && st.stopped_reason !== 'stopped') {
    lines.push(st.stopped_reason);
  }
  const warns = (st.warnings || []).slice();
  if (st.error) warns.unshift(st.error);
  warns.forEach((w) => lines.push('⚠ ' + w));
  // What a stopped scope was failing on is history, not a warning about the
  // settings now: muted. (An older server sends it as error instead.)
  if (!st.running && st.last_error) {
    const text = String(st.last_error).replace(/[&<>]/g,
      (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' })[c]);
    lines.push(`<span class="muted">last error: ${text}</span>`);
  }
  host.innerHTML = lines.join('<br>');
  host.className = 'plan' + (warns.length ? ' bad' : '');
}

function renderButtons() {
  const open = state.open;
  const running = sweepRunning();
  const recording = daqRunning();
  const blocked = state.streaming;              // a stream from elsewhere
  // Offline, the running/stopped state is a guess. The DAQ run's Stop stays:
  // a recording is the one thing worth trying to end over a bad link.
  const off = !state.online;
  $('btn-run').disabled = off || !open || running || recording || blocked;
  $('btn-single').disabled = off || !open || recording || blocked;
  $('btn-halt').disabled = off || !running;
  $('btn-save-sweep').disabled = off || !state.sweep || state.saving;
  $('btn-siggen').disabled = !open || recording;
  $('btn-siggen-off').disabled = !open || recording;
  $('btn-daq').disabled = off || !open || recording || running || blocked;
  $('btn-daq-stop').disabled = !recording;
  $('btn-ov-pin').disabled = !state.daqPreview;
  $('btn-ov-clear').disabled = !state.overlays.length;
}

let sweepTimer = null;
let sweepFetchedAt = 0;

/** How often the sweep and acquisition polls fetch while the plot is not
 *  displayed. The xsphere-daq shell keeps this page in a display:none iframe
 *  while the operator looks at a camera, and document.hidden stays false
 *  there. They still look every UNSEEN_CHECK_MS, so they pick up again as
 *  soon as it is shown — without relying on the page being rendered. */
const UNSEEN_POLL_MS = 2000;
const UNSEEN_CHECK_MS = 200;

function plotShown() {
  return $('plot').clientWidth > 0;
}

/** True when a poll should not fetch yet: the plot is not displayed and it
 *  fetched less than UNSEEN_POLL_MS ago. */
function unseenWait(fetchedAt) {
  return !plotShown() && Date.now() - fetchedAt < UNSEEN_POLL_MS;
}

/** One int16 envelope (base64 of little-endian codes) back to volts:
 *  zero + code × scale, the server's own arithmetic, in doubles. */
function unpackCodes(b64, zero, scale) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  const view = new DataView(bytes.buffer);
  const out = new Float64Array(bytes.length >> 1);
  for (let i = 0; i < out.length; i++) out[i] = zero + view.getInt16(2 * i, true) * scale;
  return out;
}

/** A sweep's traces as volts. The poll asks for encoding=int16, about a
 *  quarter of the bytes of float JSON; it is decoded once here, not on
 *  every redraw. An older server drops the ask and sends floats, and so
 *  does a channel with nothing to scale by: those pass through as sent. */
function unpackSweep(sw) {
  Object.values(sw.traces || {}).forEach((tr) => {
    if (typeof tr.min === 'string') tr.min = unpackCodes(tr.min, tr.zero, tr.scale);
    if (typeof tr.max === 'string') tr.max = unpackCodes(tr.max, tr.zero, tr.scale);
  });
  return sw;
}

/** How often a running scope's sweep is fetched, at most. */
const SWEEP_POLL_MS = 120;

/** Fetch the newest sweep. Runs fast while the scope runs, slowly otherwise
 *  or while the plot is not displayed, and not at all while the tab is
 *  hidden or the server is not answering (the status poll notices it back). */
async function pollSweep() {
  clearTimeout(sweepTimer);
  if (unseenWait(sweepFetchedAt)) { sweepTimer = setTimeout(pollSweep, UNSEEN_CHECK_MS); return; }
  let paced = 0;
  if (state.view === 'scope' && state.open && state.online && !document.hidden) {
    const asked = Date.now();
    sweepFetchedAt = asked;
    const width = state.geom ? Math.round(state.geom.pw) : 900;
    const result = await api('sweep-trace', {
      since: state.sweepId, max_points: Math.max(100, Math.min(4000, width)),
      encoding: 'int16' }, false, POLL_TIMEOUT_MS);
    // The next one waits at least twice as long as this one took, so a slow
    // link carries sweeps a third of the time rather than all of it, and the
    // cameras sharing it keep their share. Never slower than an unseen plot.
    paced = Math.min(UNSEEN_POLL_MS, 2 * (Date.now() - asked));
    if (noteContact(result) && result.ok) {
      checkEpoch('sweep', result.state);       // before taking its sweep
      if (result.sweep) {
        state.sweep = unpackSweep(result.sweep);
        state.sweepId = result.sweep.id;
        renderLegend();
        renderMeasurementTable();
      }
      renderSweepState(result.state, asked);
      drawPlot();
    }
  }
  sweepTimer = setTimeout(pollSweep, !plotShown() ? UNSEEN_CHECK_MS
                                   : Math.max(sweepRunning() ? SWEEP_POLL_MS : 700, paced));
}

function pollSweepSoon() {
  clearTimeout(sweepTimer);
  sweepTimer = setTimeout(pollSweep, 30);
}

/* ------------------------------------------------------------------ plot */

function drawPlot() {
  if (state.view === 'scope') drawScope();
  else if (state.view === 'daq') drawDaq();
  else drawFiles();
}

function sizeCanvas(canvas) {
  const ratio = window.devicePixelRatio || 1;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== w * ratio || canvas.height !== h * ratio) {
    canvas.width = w * ratio; canvas.height = h * ratio;
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { ctx, w, h };
}

/** A channel's vertical scale in scope view: its own input range is the full
 *  height, as on a bench scope, so a ±50 mV channel next to a ±5 V one is as
 *  tall as it, and the axis never jumps with the signal. */
function chanRange(ch) {
  const c = state.channels[ch], sw = state.sweep;
  return (c && c.range_volts) || (sw && sw.ranges && sw.ranges[ch]) || 5;
}

/** The input volts at the middle of a channel's screen. The ADC sees the
 *  input plus the analogue offset, so its window at the input is ±range less
 *  the offset; a server whose volts are input volts says so with each
 *  channel's input_window. An older one sends the ADC's own volts, which sit
 *  on ±range about 0. */
function chanCentre(ch) {
  const c = state.channels[ch], sw = state.sweep;
  if (c && c.input_window) return (c.input_window[0] + c.input_window[1]) / 2;
  if (!c && sw && sw.offsets && sw.offsets[ch]) return -sw.offsets[ch];
  return 0;
}

/** The channel the left axis reads in: the trigger source, whose scale the
 *  level marker uses, or with no trigger the first channel on. */
function axisChannel(cfg) {
  if (cfg && cfg.mode !== 'none') return cfg.source;
  return enabledChannels()[0] || null;
}

function dragValue(kind, fallback) {
  return state.drag && state.drag.kind === kind ? state.drag.value : fallback;
}

function drawScope() {
  const canvas = $('plot');
  const { ctx, w, h } = sizeCanvas(canvas);
  const pad = { l: 60, r: 66, t: 18, b: 22 };
  const pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;
  if (pw <= 0 || ph <= 0) { state.geom = null; return; }

  const cfg = state.sweepCfg;
  const sw = state.sweep;
  const tdiv = cfg ? cfg.time_per_div : (sw ? sw.time_per_div : 1e-3);
  const sweepS = tdiv * DIV_X;
  const pos = dragValue('position', cfg ? cfg.position : 50);
  // The window comes from the current settings, not from the sweep, so a
  // stopped trace pans and zooms with the controls, as on a digital scope.
  const tLeft = -pos / 100 * sweepS;
  const x = (t) => pad.l + (t - tLeft) / sweepS * pw;
  const y = (v, range, mid) => pad.t + ph / 2 - ((v - mid) / range) * (ph / 2);
  // The trigger markers live on the source channel's scale.
  const srcRange = cfg ? chanRange(cfg.source) : 5;
  const srcCentre = cfg ? chanCentre(cfg.source) : 0;
  state.geom = { pad, pw, ph, srcRange, srcCentre };
  const axisCh = axisChannel(cfg);

  const seg = (x0, y0, x1, y1) => {
    ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
  };

  // graticule — centre lines brighter, with minor ticks, as on the bench
  ctx.lineWidth = 1;
  for (let i = 0; i <= DIV_X; i++) {
    const px = Math.round(pad.l + pw * i / DIV_X) + 0.5;
    ctx.strokeStyle = i === DIV_X / 2 ? '#3a3a3a' : '#1e1e1e';
    seg(px, pad.t, px, pad.t + ph);
  }
  for (let j = 0; j <= DIV_Y; j++) {
    const py = Math.round(pad.t + ph * j / DIV_Y) + 0.5;
    ctx.strokeStyle = j === DIV_Y / 2 ? '#3a3a3a' : '#1e1e1e';
    seg(pad.l, py, pad.l + pw, py);
  }
  ctx.strokeStyle = '#3a3a3a';
  const cx = Math.round(pad.l + pw / 2) + 0.5, cy = Math.round(pad.t + ph / 2) + 0.5;
  for (let i = 0; i <= DIV_X * 5; i++) {
    const px = Math.round(pad.l + pw * i / (DIV_X * 5)) + 0.5;
    seg(px, cy - 3, px, cy + 3);
  }
  for (let j = 0; j <= DIV_Y * 5; j++) {
    const py = Math.round(pad.t + ph * j / (DIV_Y * 5)) + 0.5;
    seg(cx - 3, py, cx + 3, py);
  }

  // axis labels: in the axis channel's volts and colour (every channel has
  // its own scale, listed in the legend), or in divisions with no channel
  ctx.font = '10px system-ui'; ctx.textAlign = 'right';
  ctx.fillStyle = axisCh ? COLORS[CHANNELS.indexOf(axisCh)] : '#666';
  ctx.globalAlpha = axisCh ? 0.75 : 1;
  for (let j = 0; j <= DIV_Y; j++) {
    const f = 1 - 2 * j / DIV_Y;
    ctx.fillText(axisCh ? fmtVolts(chanCentre(axisCh) + chanRange(axisCh) * f)
                        : `${f * DIV_Y / 2} div`,
                 pad.l - 6, pad.t + ph * j / DIV_Y + 3);
  }
  ctx.globalAlpha = 1;
  ctx.fillStyle = '#666'; ctx.textAlign = 'center';
  const every = pw / DIV_X < 58 ? 2 : 1;
  for (let i = 0; i <= DIV_X; i += every) {
    const t = tLeft + sweepS * i / DIV_X;
    ctx.fillText(fmtSI(Math.abs(t) < sweepS * 1e-9 ? 0 : t, 's'),
                 pad.l + pw * i / DIV_X, h - 6);
  }

  // traces, clipped to the graticule
  ctx.save();
  ctx.beginPath(); ctx.rect(pad.l, pad.t, pw, ph); ctx.clip();
  if (sw) {
    if (!state.online) ctx.globalAlpha = 0.3;     // stale: greyed, not live
    enabledChannels().filter((ch) => sw.traces[ch]).forEach((ch) => {
      const tr = sw.traces[ch];
      const n = tr.min.length;
      if (!n) return;
      const range = chanRange(ch), mid = chanCentre(ch);
      const step = n > 1 ? (sw.t_end_s - sw.t_start_s) / (n - 1) : 0;
      ctx.strokeStyle = COLORS[CHANNELS.indexOf(ch)];
      ctx.lineWidth = 1.3;
      ctx.lineJoin = 'round';
      ctx.beginPath();
      // One vertical stroke per bin from max to min, joined bin to bin: with
      // one sample per bin it is a plain line, with many it is the envelope,
      // and a one-sample glitch still reaches the screen either way.
      for (let i = 0; i < n; i++) {
        const px = x(sw.t_start_s + i * step);
        const hi = y(tr.max[i], range, mid), lo = y(tr.min[i], range, mid);
        if (i === 0) ctx.moveTo(px, hi); else ctx.lineTo(px, hi);
        if (lo !== hi) ctx.lineTo(px, lo);
      }
      ctx.stroke();
    });
  }
  ctx.restore();

  // trigger markers
  if (cfg && cfg.mode !== 'none') {
    const col = COLORS[CHANNELS.indexOf(cfg.source)] || '#ccc';
    const lvl = dragValue('level', cfg.level);
    const rawY = y(lvl, srcRange, srcCentre);
    const ly = Math.min(pad.t + ph, Math.max(pad.t, rawY));
    const off = rawY !== ly;
    if (!off) {
      ctx.save();
      ctx.strokeStyle = col; ctx.globalAlpha = state.drag ? 0.9 : 0.5;
      ctx.setLineDash([5, 4]);
      seg(pad.l, Math.round(ly) + 0.5, pad.l + pw, Math.round(ly) + 0.5);
      ctx.restore();
    }
    // level flag on the right edge, pointing at the level
    const fx = pad.l + pw + 3;
    ctx.fillStyle = col;
    ctx.beginPath();
    ctx.moveTo(fx, ly); ctx.lineTo(fx + 7, ly - 7); ctx.lineTo(fx + 21, ly - 7);
    ctx.lineTo(fx + 21, ly + 7); ctx.lineTo(fx + 7, ly + 7); ctx.closePath();
    ctx.fill();
    ctx.fillStyle = '#000'; ctx.font = 'bold 10px system-ui'; ctx.textAlign = 'center';
    ctx.fillText(off ? (rawY < ly ? '▲' : '▼') : 'T', fx + 14, ly + 4);
    ctx.fillStyle = col; ctx.font = '10px system-ui'; ctx.textAlign = 'left';
    ctx.fillText(fmtVolts(lvl), fx + 1, ly + (ly > pad.t + 20 ? -11 : 19));

    // trigger-position marker on the top edge
    const tx = Math.min(pad.l + pw, Math.max(pad.l, x(0)));
    ctx.fillStyle = col;
    ctx.beginPath();
    ctx.moveTo(tx, pad.t); ctx.lineTo(tx - 7, pad.t - 10); ctx.lineTo(tx + 7, pad.t - 10);
    ctx.closePath(); ctx.fill();
    ctx.fillStyle = '#000'; ctx.font = 'bold 8px system-ui'; ctx.textAlign = 'center';
    ctx.fillText('T', tx, pad.t - 3);
  }

  // corner status
  const key = !state.online ? 'offline'
    : state.sweepState ? state.sweepState.indicator : (state.open ? 'stop' : null);
  const ind = key && INDICATOR[key];
  let cornerX = pad.l + pw - 6;                 // the badges' right edge
  if (ind) {
    ctx.font = 'bold 11px system-ui';
    const tw = ctx.measureText(ind.text).width + 16;
    const bx = cornerX - tw, by = pad.t + 6;
    ctx.fillStyle = ind.bg; ctx.strokeStyle = ind.edge;
    ctx.fillRect(bx, by, tw, 18); ctx.strokeRect(bx + 0.5, by + 0.5, tw - 1, 17);
    const blink = key === 'wait' && Math.floor(Date.now() / 500) % 2;
    ctx.fillStyle = blink ? ind.bg : ind.fg; ctx.textAlign = 'center';
    ctx.fillText(ind.text, bx + tw / 2, by + 13);
    cornerX = bx - 6;
  }
  // Over range, beside it: a clipped channel's flat top is its range, not
  // its signal, and its measurements read low.
  const clipped = sw ? enabledChannels().filter((ch) => sw.traces[ch] && overRange(sw, ch)) : [];
  if (clipped.length) {
    ctx.font = 'bold 11px system-ui';
    let text = `${clipped.join(' ')} over range`;
    // Too narrow a plot for every name: say how many; the legend names them.
    if (cornerX - ctx.measureText(text).width - 16 < pad.l + 4) text = `${clipped.length} ch over range`;
    const ow = ctx.measureText(text).width + 16;
    const ox = cornerX - ow, oy = pad.t + 6;
    ctx.fillStyle = '#7a1414'; ctx.strokeStyle = '#e44';
    ctx.fillRect(ox, oy, ow, 18); ctx.strokeRect(ox + 0.5, oy + 0.5, ow - 1, 17);
    ctx.fillStyle = '#fff'; ctx.textAlign = 'center';
    ctx.fillText(text, ox + ow / 2, oy + 13);
  }

  // readout, bottom-left inside the graticule
  if (cfg) {
    const arrow = { RISING: '↑', FALLING: '↓', RISING_OR_FALLING: '↕',
                    ABOVE: '>', BELOW: '<' }[cfg.direction] || '';
    const parts = [`${fmtSI(tdiv, 's')}/div`];
    if (axisCh) parts.unshift(`${axisCh} ${fmtSI(chanRange(axisCh) / (DIV_Y / 2), 'V')}/div`);
    if (cfg.mode !== 'none') {
      parts.push(`${cfg.source} ${arrow} ${fmtVolts(dragValue('level', cfg.level))}`);
    }
    ctx.font = '11px system-ui'; ctx.textAlign = 'left'; ctx.fillStyle = '#9a9a9a';
    ctx.fillText(parts.join('   '), pad.l + 8, pad.t + ph - 8);
  }

  if (!state.online) {
    ctx.fillStyle = '#f99'; ctx.font = '13px system-ui'; ctx.textAlign = 'center';
    ctx.fillText(sw ? 'stale — the server has stopped answering'
                    : 'the server does not answer',
                 pad.l + pw / 2, pad.t + ph / 2 - 14);
  } else if (!sw) {
    // Running with nothing to show yet, e.g. normal mode before its first
    // trigger: "press Run" under a Wait indicator would contradict it.
    ctx.fillStyle = '#555'; ctx.font = '13px system-ui'; ctx.textAlign = 'center';
    ctx.fillText(sweepRunning() ? 'waiting for the first sweep'
                 : state.open ? 'press Run to start the scope'
                              : 'connect the scope to begin',
                 pad.l + pw / 2, pad.t + ph / 2 - 14);
  }
}

/* ------------------------------------------------- dragging the markers */

function pointerAt(ev) {
  const r = $('plot').getBoundingClientRect();
  return { px: ev.clientX - r.left, py: ev.clientY - r.top };
}

/** Pointer travel, along the marker's axis, below which a press is a click,
 *  not a drag: a click on a marker must not move it (and re-arm). */
const DRAG_SLOP_PX = 3;

/** The level (source channel volts) at a height, unclamped and unrounded. */
function levelAt(py, g) {
  return (g.pad.t + g.ph / 2 - py) / (g.ph / 2) * g.srcRange + g.srcCentre;
}

/** The trigger position (% of the screen) at an x, unclamped and unrounded. */
function positionAt(px, g) {
  return (px - g.pad.l) / g.pw * 100;
}

/** Where a marker is drawn: the level is pinned to the edge when it is off
 *  the source channel's window. */
function shownMarker(kind, value, g) {
  const c = g.srcCentre, r = g.srcRange;
  return kind === 'level' ? Math.max(c - r, Math.min(c + r, value)) : value;
}

function hitMarker(px, py) {
  const cfg = state.sweepCfg, g = state.geom;
  if (state.view !== 'scope' || !cfg || cfg.mode === 'none' || !g || !state.open) return null;
  const { pad, pw, ph, srcRange, srcCentre } = g;
  const tx = pad.l + pw * cfg.position / 100;
  if (Math.abs(px - tx) <= 9 && py >= pad.t - 14 && py <= pad.t + 6) return 'position';
  const ly = pad.t + ph / 2
    - ((shownMarker('level', cfg.level, g) - srcCentre) / srcRange) * (ph / 2);
  const onFlag = px >= pad.l + pw && px <= pad.l + pw + 28 && Math.abs(py - ly) <= 9;
  const onLine = px >= pad.l && px <= pad.l + pw && Math.abs(py - ly) <= 5;
  return onFlag || onLine ? 'level' : null;
}

/** Start a marker drag. Nothing moves yet: the marker keeps its offset from
 *  the pointer, so grabbing it a few pixels off does not make it jump. */
function dragStart(kind, px, py) {
  const g = state.geom, value = state.sweepCfg[kind];
  const at = kind === 'level' ? levelAt(py, g) : positionAt(px, g);
  state.drag = { kind, value, start: kind === 'level' ? py : px,
                 grab: at - shownMarker(kind, value, g), moved: false };
}

function dragTo(px, py) {
  const d = state.drag, g = state.geom;
  if (!g) return;
  if (!d.moved && Math.abs((d.kind === 'level' ? py : px) - d.start) <= DRAG_SLOP_PX) return;
  d.moved = true;
  if (d.kind === 'level') {
    // On the source's own scale, in the level box's step. One step inside
    // its window (±range less any offset): at its edge the trigger can
    // never fire.
    const r = g.srcRange, c = g.srcCentre, step = niceStep(r), lim = r - step;
    const v = levelAt(py, g) - d.grab;
    d.value = roundTo(Math.max(c - lim, Math.min(c + lim, v)), step);
    $('t-level').value = d.value;
  } else {
    const p = Math.max(0, Math.min(100, positionAt(px, g) - d.grab));
    d.value = Math.round(p);
    $('tb-pos').value = d.value;
    $('tb-pos-val').textContent = `${d.value} %`;
  }
  drawPlot();
}

function wirePlotDragging() {
  const canvas = $('plot');
  // The position slider also sets state.drag while it slides; only a drag
  // that began on the canvas (it has a start) belongs to these handlers.
  const onCanvas = () => state.drag && state.drag.start !== undefined;
  canvas.addEventListener('pointerdown', (ev) => {
    const { px, py } = pointerAt(ev);
    const kind = hitMarker(px, py);
    if (!kind) return;
    ev.preventDefault();
    canvas.setPointerCapture(ev.pointerId);
    dragStart(kind, px, py);
    drawPlot();
  });
  canvas.addEventListener('pointermove', (ev) => {
    const { px, py } = pointerAt(ev);
    if (onCanvas()) { dragTo(px, py); return; }
    const kind = hitMarker(px, py);
    canvas.style.cursor = kind === 'level' ? 'ns-resize'
      : kind === 'position' ? 'ew-resize' : '';
  });
  const finish = (commit) => {
    if (!onCanvas()) return;
    const { kind, value, moved } = state.drag;
    state.drag = null;
    if (commit && moved && state.sweepCfg && value !== state.sweepCfg[kind]) {
      sweepSet({ [kind]: value }, kind === 'level' ? 'trigger level' : 'trigger position');
    } else {
      syncSweepControls(true);
      drawPlot();
    }
  };
  canvas.addEventListener('pointerup', () => finish(true));
  canvas.addEventListener('pointercancel', () => finish(false));
}

/* ------------------------------------------------------- a foreign stream */

/** The only streaming control left on the page: stopping one started from the
 *  CLI, which would otherwise block DAQ and Scope with no way out from here.
 *  Not offered while it records — stopping would end someone's recording. */
async function stopStream() {
  say('stopping the stream…', 'busy');
  const result = await api('stream-stop', {}, true);
  if (check(result, 'stop stream')) say('stream stopped');
  refresh();
}

/* ------------------------------------------------------------- poll loop */

async function refresh() {
  const asked = Date.now();
  const st = await api('status', {}, false, POLL_TIMEOUT_MS);
  // One miss stays quiet (a blip); the second says Offline (noteContact).
  if (!noteContact(st)) { if (!state.online) sayOffline(); return; }
  // Any answer is contact, a failed status too: the server is there.
  if (!state.online) goOnline();
  if (!st.ok) { say(st.error || 'status failed', 'err'); return; }

  const wasOpen = state.open;
  state.open = !!st.open;
  const stream = st.stream || {};
  const rec = st.recorder || {};
  state.streaming = !!stream.running;
  state.recording = !!rec.recording;
  if (st.sweep) renderSweepState(st.sweep, asked);
  if (st.daq) renderDaqState(st.daq);

  // Follow the instrument: show the controls for the mode it is actually in.
  // Files is left alone — someone browsing is not in the way of anything.
  // A status asked for before the view last changed is older than that
  // choice (it can still say the scope runs, though going to DAQ just
  // stopped it) and must not overrule it.
  if (state.view !== 'files' && asked >= state.viewPickedAt) {
    if (sweepRunning() && state.view !== 'scope') {
      state.view = 'scope'; applyView();
    } else if (daqRunning() && state.view !== 'daq') {
      state.view = 'daq'; applyView();
    }
  }

  const banner = $('streambanner');
  banner.hidden = !state.streaming;
  if (state.streaming) {
    $('streamtext').textContent = state.recording
      ? 'A stream is recording (started from the CLI). DAQ and Scope are blocked '
        + 'until it is stopped there.'
      : 'A stream is running (started from the CLI). DAQ and Scope cannot start '
        + 'until it stops.';
    $('btn-stream-stop').hidden = state.recording;
  }

  const ident = st.identity;
  $('identity').textContent = ident
    ? `${ident.variant} · ${ident.serial} · driver ${ident.driver}`
    : (state.open ? 'connected' : 'not connected');

  const usb = $('usbwarn');
  if (ident && ident.on_usb2_port) {
    usb.hidden = false;
    usb.textContent = 'USB 2.0 port — streaming capped near 21 MS/s total';
    usb.title = 'This 4824A is a USB 3.0 device plugged into a USB 2.0 port. '
              + 'Moving it to a USB 3.0 port raises the sustainable rate.';
  } else { usb.hidden = true; }

  $('btn-open').disabled = state.open;
  $('btn-close').disabled = !state.open;
  renderButtons();

  if (st.device) renderChannels(st.device.channels || []);
  $('disk').textContent = `${st.free_gb} GB free`;

  const pill = $('recpill');
  pill.hidden = !state.recording;
  if (state.recording) {
    $('rectext').textContent =
      `recording · ${rec.mb_written || 0} MB · ${Math.round(rec.elapsed_s || 0)} s`
      + (rec.chunks_dropped ? ` · ${rec.chunks_dropped} dropped` : '');
  }

  renderMeasurementTable();
  drawPlot();
  // The plan depends on the connection: cost it again when that changes,
  // including the first status after load (the scope may already be open).
  // And on the channels, which another client (the dashboard) may change:
  // the size per file and the mixed-range warning follow them.
  const chans = JSON.stringify(((st.device && st.device.channels) || [])
    .map((c) => [c.channel, c.enabled, c.range, c.analogue_offset]));
  const chansChanged = chans !== state.planChannels;
  state.planChannels = chans;
  if ((state.open !== wasOpen || chansChanged) && state.view === 'daq') refreshDaqPlan();
}

function renderMeasurementTable() {
  const body = $('measure').querySelector('tbody');
  body.innerHTML = '';
  const scope = state.view === 'scope';
  const data = shownData();
  const m = (data && data.measurements) || {};
  // DAQ records noise as often as signals, so it reports the AC part (std)
  // where Scope reports a frequency.
  const cols = scope
    ? [['vpp', 'p-p'], ['mean', 'mean'], ['rms', 'rms'], ['freq_hz', 'freq']]
    : [['vpp', 'p-p'], ['mean', 'mean'], ['rms', 'rms'], ['std', 'ac rms']];
  const shown = enabledChannels();
  shown.forEach((ch) => {
    const v = m[ch];
    if (!v) return;
    const clip = overRange(data, ch);
    const rail = railed(data, ch);
    const tr = document.createElement('tr');
    tr.innerHTML = `<td style="color:${COLORS[CHANNELS.indexOf(ch)]}">${ch}`
      + `${clip ? '<span class="over-text">⚠</span>' : ''}</td>`
      + cols.map(([key]) => {
        const marked = clip && key !== 'freq_hz' && v[key] != null;
        return `<td class="num${marked ? ' clip' : ''}">${measText(key, v[key], clip, rail)}</td>`;
      }).join('');
    const tips = [];
    if (clip) tips.push(overTitle(data, ch));
    if (scope) {
      // Clipping keeps order, so the min shown is the true min, clipped. Above
      // the window's middle (0 V with no offset) only the top rail can have
      // moved it, so the true one is no lower; at or below it, no higher.
      // The max the other way round.
      const mid = centreOf(data, ch);
      const lo = clip ? (v.min > mid ? '≥ ' : '≤ ') : '';
      const hi = clip ? (v.max < mid ? '≤ ' : '≥ ') : '';
      tips.push(`min ${lo}${fmtVolts(v.min)} · max ${hi}${fmtVolts(v.max)}`
        + (v.period_s ? ` · period ${fmtSI(v.period_s, 's')}` : ''));
    }
    if (tips.length) tr.title = tips.join('\n');
    body.appendChild(tr);
  });
  if (body.children.length) {
    const head = document.createElement('tr');
    head.innerHTML = '<td></td>' + cols.map(([, label]) =>
      `<td class="num sub">${label}</td>`).join('');
    body.prepend(head);
  }
}

/* ------------------------------------------------------- command listing */

async function loadCommands() {
  try {
    const resp = await fetch('describe');
    const doc = await resp.json();
    const host = $('commands');
    host.innerHTML = '';
    Object.entries(doc.groups).forEach(([key, label]) => {
      const cmds = doc.commands.filter((c) => c.group === key);
      if (!cmds.length) return;
      const head = document.createElement('div');
      head.className = 'cgroup';
      head.textContent = label;
      host.appendChild(head);
      cmds.forEach((c) => {
        const el = document.createElement('div');
        el.className = 'cmd';
        el.innerHTML = `<code>pico ${c.name}</code> — ${c.summary}`;
        host.appendChild(el);
      });
    });
  } catch (err) { /* the reference list is optional */ }
}

/* ------------------------------------------------------- generic XY plot */
/* The DAQ and Files views need axes the scope display does not: a frequency
 * axis spanning five decades, an amplitude axis spanning ten. One plotter
 * handles both, linear or logarithmic, and draws every series as a min/max
 * band so a single-bin spectral line or a one-sample glitch survives the
 * reduction that got it here. */

function logSafe(v) { return v > 0 ? Math.log10(v) : null; }

function fmtSci(v) {
  const a = Math.abs(v);
  if (a === 0) return '0';
  if (a >= 1e-2 && a < 1e5) return Number(v.toPrecision(3)).toString();
  const e = Math.floor(Math.log10(a));
  const m = v / Math.pow(10, e);
  return `${Number(m.toPrecision(2))}e${e}`;
}

/** Ticks for a log axis: a label per decade, faint lines at 2..9 between. */
function logTicks(lo, hi) {
  const out = [];
  const first = Math.floor(lo), last = Math.ceil(hi);
  for (let e = first; e <= last; e++) {
    const base = Math.pow(10, e);
    out.push({ v: base, major: true });
    for (let m = 2; m <= 9; m++) {
      const v = m * base;
      if (Math.log10(v) >= lo && Math.log10(v) <= hi) out.push({ v, major: false });
    }
  }
  return out.filter((t) => Math.log10(t.v) >= lo - 1e-9 && Math.log10(t.v) <= hi + 1e-9);
}

function linTicks(lo, hi, count) {
  const out = [];
  for (let i = 0; i <= count; i++) out.push({ v: lo + (hi - lo) * i / count, major: true });
  return out;
}

/**
 * cfg: { series: [{label, color, x?[], x0?, dx?, min[], max[]}],
 *        logX, logY, fmtX, fmtY, xLabel, yLabel, empty }
 */
function drawXY(canvas, cfg) {
  const { ctx, w, h } = sizeCanvas(canvas);
  const pad = { l: 66, r: 14, t: 14, b: 26 };
  const pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;
  if (pw <= 0 || ph <= 0) return;

  const series = (cfg.series || []).filter((s) => s.max && s.max.length);
  const xOf = (s, i) => (s.x ? s.x[i] : s.x0 + s.dx * i);

  if (!series.length) {
    ctx.fillStyle = '#555'; ctx.font = '13px system-ui'; ctx.textAlign = 'center';
    ctx.fillText(cfg.empty || 'no data', pad.l + pw / 2, pad.t + ph / 2);
    return;
  }

  let xlo = Infinity, xhi = -Infinity, ylo = Infinity, yhi = -Infinity;
  series.forEach((s) => {
    for (let i = 0; i < s.max.length; i++) {
      const x = xOf(s, i);
      if (cfg.logX && !(x > 0)) continue;
      if (x < xlo) xlo = x;
      if (x > xhi) xhi = x;
      const a = s.min[i], b = s.max[i];
      if (cfg.logY) {
        if (a > 0 && a < ylo) ylo = a;
        if (b > 0 && b > yhi) yhi = b;
      } else {
        if (a < ylo) ylo = a;
        if (b > yhi) yhi = b;
      }
    }
  });
  if (!Number.isFinite(xlo) || !Number.isFinite(ylo)) {
    ctx.fillStyle = '#555'; ctx.font = '13px system-ui'; ctx.textAlign = 'center';
    ctx.fillText('nothing to show on these axes', pad.l + pw / 2, pad.t + ph / 2);
    return;
  }
  if (xhi === xlo) xhi = xlo + 1;
  if (yhi === ylo) { yhi = ylo + Math.abs(ylo || 1) * 0.1; ylo -= Math.abs(ylo || 1) * 0.1; }
  if (!cfg.logY) { const m = (yhi - ylo) * 0.06; ylo -= m; yhi += m; }

  const X0 = cfg.logX ? logSafe(xlo) : xlo, X1 = cfg.logX ? logSafe(xhi) : xhi;
  const Y0 = cfg.logY ? logSafe(ylo) : ylo, Y1 = cfg.logY ? logSafe(yhi) : yhi;
  const px = (x) => {
    const v = cfg.logX ? logSafe(x) : x;
    return pad.l + ((v - X0) / (X1 - X0)) * pw;
  };
  const py = (y) => {
    const v = cfg.logY ? logSafe(y) : y;
    return pad.t + ph - ((v - Y0) / (Y1 - Y0)) * ph;
  };

  // grid and labels
  ctx.font = '10px system-ui'; ctx.lineWidth = 1;
  const xticks = cfg.logX ? logTicks(X0, X1) : linTicks(X0, X1, 5);
  ctx.textAlign = 'center';
  xticks.forEach((t) => {
    const x = Math.round(px(t.v)) + 0.5;
    if (x < pad.l - 1 || x > pad.l + pw + 1) return;
    ctx.strokeStyle = t.major ? '#262626' : '#1a1a1a';
    ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, pad.t + ph); ctx.stroke();
    if (t.major) {
      ctx.fillStyle = '#777';
      ctx.fillText(cfg.fmtX ? cfg.fmtX(t.v) : fmtSci(t.v), x, h - 8);
    }
  });
  const yticks = cfg.logY ? logTicks(Y0, Y1) : linTicks(Y0, Y1, 5);
  ctx.textAlign = 'right';
  yticks.forEach((t) => {
    const y = Math.round(py(t.v)) + 0.5;
    if (y < pad.t - 1 || y > pad.t + ph + 1) return;
    ctx.strokeStyle = t.major ? '#262626' : '#1a1a1a';
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(pad.l + pw, y); ctx.stroke();
    if (t.major) {
      ctx.fillStyle = '#777';
      ctx.fillText(cfg.fmtY ? cfg.fmtY(t.v) : fmtSci(t.v), pad.l - 6, y + 3);
    }
  });

  // axis titles
  ctx.fillStyle = '#666';
  if (cfg.xLabel) { ctx.textAlign = 'right'; ctx.fillText(cfg.xLabel, pad.l + pw, pad.t - 4); }
  if (cfg.yLabel) { ctx.textAlign = 'left'; ctx.fillText(cfg.yLabel, pad.l - 60, pad.t - 4); }

  // series
  ctx.save();
  ctx.beginPath(); ctx.rect(pad.l, pad.t, pw, ph); ctx.clip();
  series.forEach((s) => {
    ctx.strokeStyle = s.color || '#8cf';
    ctx.lineWidth = s.width || 1.2;
    ctx.globalAlpha = s.alpha == null ? 1 : s.alpha;
    ctx.setLineDash(s.dash || []);
    ctx.beginPath();
    let started = false;
    for (let i = 0; i < s.max.length; i++) {
      const x = xOf(s, i);
      if (cfg.logX && !(x > 0)) continue;
      const hi = s.max[i], lo = s.min[i];
      if (cfg.logY && !(hi > 0)) { started = false; continue; }
      const X = px(x), YH = py(hi), YL = py(cfg.logY && !(lo > 0) ? hi : lo);
      if (!started) { ctx.moveTo(X, YH); started = true; } else { ctx.lineTo(X, YH); }
      if (YL !== YH) ctx.lineTo(X, YL);
    }
    ctx.stroke();
    ctx.globalAlpha = 1;
    ctx.setLineDash([]);
  });
  ctx.restore();
}

function seriesColor(label, index) {
  const ch = /(?:^|·\s*)([A-H])\b/.exec(label || '');
  if (ch) return COLORS[CHANNELS.indexOf(ch[1])];
  return COLORS[index % COLORS.length];
}

/* ------------------------------------------------------------------- DAQ */

/** The last number each DAQ box held. An empty or half-typed box ('', '-')
 *  reads as '' and Number('') is 0: a cleared Level armed the run at 0 V, and
 *  a cleared Acquisitions box ran until stopped. Such a box gets its last
 *  value back instead, as the Scope level box does. */
const daqLastGood = {};
const DAQ_NUMBER_BOXES = ['d-rate', 'd-bits', 'd-files', 'd-level', 'd-pre'];

/** A box's number, or its last good one. The box itself is rewritten only
 *  when `commit` (its own change event) or when the user is not in it: a
 *  background re-plan, after a status poll saw another client's
 *  channel-set, must not replace a '-' on its way to '-0.25'. */
function daqNumber(id, commit = false) {
  const box = $(id);
  const v = box.valueAsNumber;
  if (Number.isFinite(v)) { daqLastGood[id] = v; return v; }
  const keep = id in daqLastGood ? daqLastGood[id] : Number(box.defaultValue) || 0;
  if (commit || box !== document.activeElement) box.value = String(keep);
  return keep;
}

/** `commit` (a Start) shows in every box what is sent, focused or not. */
function daqParams(commit = false) {
  const trig = document.querySelector('#d-trigger .seg-btn[aria-checked="true"]');
  const p = {
    bits: daqNumber('d-bits', commit),
    rate: daqNumber('d-rate', commit),
    files: daqNumber('d-files', commit),
    name: $('d-name').value || 'run',
    trigger: trig ? trig.dataset.mode : 'off',
    source: $('d-source').value || 'A',
    direction: $('d-dir-edge').value,
    level: daqNumber('d-level', commit),
    pretrigger: daqNumber('d-pre', commit),
  };
  const dir = $('d-dir').value.trim();
  if (dir) p.directory = dir;
  return p;
}

async function refreshDaqPlan() {
  const p = daqParams();
  const n = Math.pow(2, p.bits);
  $('d-length').textContent = `${n.toLocaleString()} samples · `
    + `${fmtSI(p.rate ? n / p.rate : 0, 's')}`;
  if (!state.open) { $('d-plan').textContent = 'connect the scope to plan a run'; return; }
  const result = await api('daq-plan', p);
  const host = $('d-plan');
  if (!result.ok) { host.textContent = result.error || 'failed'; host.className = 'plan bad'; return; }
  const pr = result.projection;
  if (pr.error) { host.textContent = pr.error; host.className = 'plan bad'; return; }
  const lines = [
    `<b>${pr.plan.n_samples.toLocaleString()}</b> samples at `
      + `<b>${fmtSI(pr.plan.actual_rate_hz, 'S/s')}</b> = ${fmtSI(pr.plan.duration_s, 's')} per file`,
    `<b>${fmtSize(pr.bytes_per_file)}</b> per file`
      + (pr.total_bytes ? ` · run: <b>${fmtSize(pr.total_bytes)}</b>` : ' · until stopped')
      + (pr.total_seconds ? ` · ${fmtSI(pr.total_seconds, 's')} of data` : '')
      + ` · free: ${(pr.free_bytes / 1e9).toFixed(1)} GB`,
  ];
  (pr.warnings || []).forEach((wtext) => lines.push('⚠ ' + wtext));
  host.innerHTML = lines.join('<br>');
  host.className = 'plan' + ((pr.warnings || []).length ? ' bad' : '');
}

async function startDaq() {
  say('starting the run…', 'busy');
  // preview is a setting the server keeps between runs: after another
  // client's preview:false run, this page's runs drew nothing.
  const result = await api('daq-start', { ...daqParams(true), preview: true }, true);
  if (check(result, 'DAQ')) {
    // Count afresh from this run, in case the server restarted while this
    // tab was hidden (one too old to send an epoch cannot say so). The last
    // acquisition stays drawn until this run's first lands: the server holds
    // none for a new run, so "the latest" is nothing until then.
    state.daqId = -1;
    renderDaqState(result.daq);
    // An event, as 'run stopped' is. The run ends by itself, so
    // renderDaqState replaces it then with how it ended.
    state.daqStarted = !!(result.daq && result.daq.running);
    say('run started');
  }
  pollDaqSoon();
}

async function stopDaq() {
  const result = await api('daq-stop', {}, true);
  if (check(result, 'stop')) {
    renderDaqState(result.daq);
    say('run stopped');
  }
}

function renderDaqState(st) {
  if (!st) return;
  checkEpoch('daq', st);
  state.daqState = st;
  if (state.daqStarted && !st.running) {
    state.daqStarted = false;             // nothing else replaces 'run started'
    if (st.error) sayLive(`DAQ: ${st.error}`, 'err');
    else sayLive(st.stopped_reason || 'run finished');
  }
  const running = !!st.running;
  const target = st.files_target ? `/${st.files_target}` : '';
  let progress = '';
  if (running) {
    const cap = st.capture;
    const pct = cap && cap.fraction != null ? ` · ${(cap.fraction * 100).toFixed(0)}%` : '';
    const what = st.phase === 'waiting' ? 'waiting for a trigger'
      : st.phase === 'writing' ? 'writing' : 'recording';
    progress = `${what} ${st.files_written + 1}${target}${pct}`;
  } else if (st.stopped_reason) {
    progress = st.stopped_reason;
  } else if (st.files_written) {
    progress = `${st.files_written} file${st.files_written === 1 ? '' : 's'}`;
  }
  $('daq-progress').textContent = progress;

  const lines = [];
  if (st.directory) lines.push(`<b>${st.directory.split(/[\\/]/).pop()}</b>`);
  lines.push(`${st.files_written}${target} written`
    + (st.bytes_written ? ` · ${fmtSize(st.bytes_written)}` : '')
    + (st.average_n ? ` · ASD averaged over ${st.average_n}` : ''));
  if (running && st.capture) {
    lines.push(st.capture.fraction == null
      ? `armed ${fmtSI(st.capture.elapsed_s, 's')}`
      : `record ${fmtSI(st.capture.elapsed_s, 's')} of ${fmtSI(st.capture.expected_s, 's')}`
        + (st.gap_s ? ` · ${fmtSI(st.gap_s, 's')} between files` : ''));
  }
  lines.push(`${st.free_gb} GB free`);
  if (st.error) lines.push('⚠ ' + st.error);
  (st.warnings || []).forEach((wtext) => lines.push('⚠ ' + wtext));
  // The run's tally, per channel: the files say so too, but only one by one.
  const over = Object.entries(st.overflow_files || {}).filter(([, n]) => n > 0);
  if (over.length) {
    const of = ` of ${st.files_written} file${st.files_written === 1 ? '' : 's'}`;
    lines.push(`<b class="over">OVER</b> past its range, so clipped: `
      + over.map(([ch, n]) => `<b>${ch}</b> in ${n}${of}`).join(', ')
      + ' — choose a larger range');
  }
  const host = $('d-status');
  host.innerHTML = lines.join('<br>');
  host.className = 'plan' + (st.error || (st.warnings || []).length || over.length ? ' bad' : '');
  renderButtons();
}

let daqTimer = null;
let daqFetchedAt = 0;

async function pollDaq() {
  clearTimeout(daqTimer);
  if (unseenWait(daqFetchedAt)) { daqTimer = setTimeout(pollDaq, UNSEEN_CHECK_MS); return; }
  const running = !!(state.daqState && state.daqState.running);
  if (state.view === 'daq' && state.open && state.online && !document.hidden) {
    daqFetchedAt = Date.now();
    const result = await api('daq-preview', { since: state.daqId, max_points: 1200 },
                             false, POLL_TIMEOUT_MS);
    if (noteContact(result) && result.ok) {
      checkEpoch('daq', result.state);         // before taking its preview
      if (result.preview) {
        // The new acquisition replaces the last outright: this is the wipe.
        state.daqPreview = result.preview;
        state.daqId = result.preview.id;
        renderMeasurementTable();
        renderLegend();
      }
      renderDaqState(result.state);
      renderButtons();
      drawPlot();
    }
  }
  daqTimer = setTimeout(pollDaq, !plotShown() ? UNSEEN_CHECK_MS : running ? 400 : 1200);
}

function pollDaqSoon() { clearTimeout(daqTimer); daqTimer = setTimeout(pollDaq, 50); }

function drawDaq() {
  const pv = state.daqPreview;
  const shown = enabledChannels();
  const time = [], spec = [];

  // Overlays first, so the live acquisition draws on top of its benchmark.
  state.overlays.forEach((ov) => {
    (ov.channels || []).forEach((ch, j) => {
      const dash = OVERLAY_DASH[j % OVERLAY_DASH.length];
      const label = `${ov.label} · ${ch}`;
      const t = ov.time && ov.time[ch];
      if (t) time.push({ label, color: ov.color, dash, x0: 0, dx: t.dx,
                         min: t.min, max: t.max, alpha: 0.85 });
      const sp = ov.spectrum && ov.spectrum[ch];
      if (sp) spec.push({ label, color: ov.color, dash, x: sp.f,
                          min: sp.min, max: sp.max, alpha: 0.85 });
    });
  });

  if (pv) {
    // Offline, the last acquisition is stale: greyed, so it cannot read as live.
    const alpha = state.online ? 1 : 0.3;
    Object.keys(pv.time || {}).forEach((ch, i) => {
      if (shown.length && !shown.includes(ch)) return;
      const n = pv.time[ch].max.length;
      time.push({ label: ch, color: seriesColor(ch, i), x0: 0,
                  dx: n > 1 ? pv.duration_s / (n - 1) : 0,
                  min: pv.time[ch].min, max: pv.time[ch].max, alpha });
    });
    Object.keys(pv.spectrum || {}).forEach((ch, i) => {
      if (shown.length && !shown.includes(ch)) return;
      const sp = pv.spectrum[ch];
      spec.push({ label: ch, color: seriesColor(ch, i), x: sp.f,
                  min: sp.min, max: sp.max, alpha });
    });
    if ($('d-average').checked) {
      Object.keys(pv.average || {}).forEach((ch, i) => {
        if (shown.length && !shown.includes(ch)) return;
        const sp = pv.average[ch];
        spec.push({ label: `${ch} mean`, color: seriesColor(ch, i), x: sp.f,
                    min: sp.min, max: sp.max, width: 2, alpha: 0.55 * alpha });
      });
    }
  }
  drawXY($('plot'), {
    series: time, fmtX: (v) => fmtSI(v, 's'), fmtY: fmtVolts,
    xLabel: 'time', yLabel: 'V',
    empty: !state.online ? 'the server does not answer'
      : state.open ? 'press Start run — each acquisition replaces the last here'
                   : 'connect the scope to begin',
  });
  drawXY($('plot2'), {
    series: spec, logX: true, logY: true,
    fmtX: (v) => fmtSI(v, 'Hz'), fmtY: fmtSci,
    xLabel: 'frequency', yLabel: pv ? pv.units : 'V/√Hz',
    empty: 'the ASD of each acquisition appears here',
  });
  const notes = [];
  if (!state.online && pv) notes.push('<b>offline</b> — the last acquisition received, greyed');
  if (pv) {
    notes.push(`<b>${pv.file}</b> · ${pv.n_samples.toLocaleString()} samples at `
      + `${fmtSI(pv.fsamp, 'S/s')} · ${fmtSI(pv.duration_s, 's')} · `
      + `Welch 2^${Math.round(Math.log2(pv.nperseg))} = ${pv.nperseg.toLocaleString()} pts`
      + ($('d-average').checked && pv.average_n > 1
        ? ` · mean of ${pv.average_n} shown thicker` : ''));
  }
  if (state.overlays.length) {
    notes.push(`${state.overlays.length} overlay${state.overlays.length === 1 ? '' : 's'}, dashed`);
  }
  $('plotnote').innerHTML = notes.join(' · ');
}

/* ------------------------------------------------------------ overlays */

let overlaySeq = 0;
/* A benchmark under the live updates: each acquisition wipes the last, an
 * overlay stays until removed. Three kinds — a pinned acquisition (its reduced
 * curves, frozen), a saved file (read back through the library), and a saved
 * run's averaged ASD. All of them survive a reload. */

function saveOverlays() {
  try {
    // Five significant figures is far below what a plot can show, and keeps
    // a handful of 8-channel overlays inside the browser's storage quota.
    localStorage.setItem(OVERLAY_KEY, JSON.stringify(state.overlays,
      (k, v) => (typeof v === 'number' && Number.isFinite(v) ? Number(v.toPrecision(5)) : v)));
  } catch (err) { /* private mode, or full: they last for this page only */ }
}

function loadOverlays() {
  try {
    const raw = localStorage.getItem(OVERLAY_KEY);
    const list = raw ? JSON.parse(raw) : [];
    // Anything malformed is dropped rather than allowed to break the plot.
    state.overlays = Array.isArray(list)
      ? list.filter((o) => o && typeof o.label === 'string'
                     && Array.isArray(o.channels) && (o.time || o.spectrum))
      : [];
  } catch (err) { state.overlays = []; }
  // Fresh ids on every load, and the counter past them, so a new overlay can
  // never share an id with a stored one (✕ would remove both).
  state.overlays.forEach((o, i) => { o.id = `ov-${i + 1}`; });
  overlaySeq = state.overlays.length;
}

function nextOverlayColor() {
  const used = new Set(state.overlays.map((o) => o.color));
  return OVERLAY_COLORS.find((c) => !used.has(c))
    || OVERLAY_COLORS[state.overlays.length % OVERLAY_COLORS.length];
}

function addOverlay(ov) {
  overlaySeq += 1;
  ov.id = `ov-${overlaySeq}`;
  ov.color = nextOverlayColor();
  state.overlays.push(ov);
  saveOverlays();
  renderOverlayList();
  renderLegend();
  renderButtons();
  drawPlot();
  say(`overlay added: ${ov.label}`);
}

function removeOverlay(id) {
  state.overlays = state.overlays.filter((o) => o.id !== id);
  saveOverlays();
  renderOverlayList();
  renderLegend();
  renderButtons();
  drawPlot();
}

function clearOverlays() {
  state.overlays = [];
  saveOverlays();
  renderOverlayList();
  renderLegend();
  renderButtons();
  drawPlot();
}

/** Welch length for an overlay: the live preview's, so a benchmark and the
 *  acquisition it is compared with share a frequency resolution. */
function overlayBits() {
  const pv = state.daqPreview;
  const bits = pv && pv.nperseg ? Math.round(Math.log2(pv.nperseg)) : 14;
  return Math.max(6, Math.min(22, bits));
}

/** An overlay's name: its file, then the run folder that holds it. Every
 *  1-file run of the default root name writes run_0.h5, so by the file alone
 *  two benchmarks from different runs read the same in the legend. */
function overlayName(path, file) {
  const parts = String(path || '').split(/[\\/]/).filter(Boolean);
  const name = file || parts[parts.length - 1] || '';
  const folder = parts.length > 1 ? parts[parts.length - 2] : '';
  return folder ? `${name} · ${folder}` : name;
}

function pinCurrent() {
  const pv = state.daqPreview;
  if (!pv) return;
  const shown = enabledChannels();
  let use = Object.keys(pv.time || {}).filter((ch) => !shown.length || shown.includes(ch));
  if (!use.length) use = Object.keys(pv.time || {});
  const time = {}, spectrum = {};
  use.forEach((ch) => {
    const t = pv.time[ch];
    if (t) {
      time[ch] = { dx: t.max.length > 1 ? pv.duration_s / (t.max.length - 1) : 0,
                   min: t.min.slice(), max: t.max.slice() };
    }
    const sp = pv.spectrum && pv.spectrum[ch];
    if (sp) spectrum[ch] = { f: sp.f.slice(), min: sp.min.slice(), max: sp.max.slice() };
  });
  addOverlay({ kind: 'pin', label: `pinned ${overlayName(pv.path, pv.file)}`, source: pv.path,
               channels: use, time, spectrum });
}

/** Channels to read from a saved file: the live ones it has, else all of them. */
function overlayChannels(available) {
  const shown = enabledChannels();
  const both = available.filter((ch) => shown.includes(ch));
  return both.length ? both : available;
}

async function addFileOverlay(f) {
  const available = (f.channels || []).map((ai) => (f.labels || {})[ai] || ai);
  const channels = overlayChannels(available);
  say(`reading ${f.name}…`, 'busy');
  const common = { paths: f.path, channels: channels.join(','), max_points: 1200 };
  const wave = await api('file-waveform', common);
  const spec = await api('file-spectrum', { ...common, kind: 'asd',
                                            nperseg_bits: overlayBits() });
  if (!check(wave, 'overlay') || !check(spec, 'overlay')) return;
  const time = {}, spectrum = {};
  (wave.series || []).forEach((sr) => {
    time[sr.channel] = { dx: sr.max.length > 1 ? sr.duration_s / (sr.max.length - 1) : 0,
                         min: sr.min, max: sr.max };
  });
  (spec.series || []).forEach((sr) => {
    spectrum[sr.channel] = { f: sr.f, min: sr.min, max: sr.max };
  });
  addOverlay({ kind: 'file', label: overlayName(f.path, f.name), source: f.path,
               channels: Object.keys(spectrum).length ? Object.keys(spectrum) : channels,
               time, spectrum });
  $('ov-picker').hidden = true;
}

async function addRunOverlay(folder) {
  say(`averaging ${folder.name}…`, 'busy');
  const base = { dir: folder.path, kind: 'asd', nperseg_bits: overlayBits(),
                 average: true, max_points: 1200 };
  let spec = await api('file-spectrum', { ...base, channels: enabledChannels().join(',') });
  if (spec.ok && !(spec.series || []).length) spec = await api('file-spectrum', base);
  if (!check(spec, 'overlay')) return;
  if (!(spec.series || []).length) { say(`${folder.name} has nothing to average`, 'err'); return; }
  const spectrum = {};
  let n = 0;
  spec.series.forEach((sr) => {
    spectrum[sr.channel] = { f: sr.f, min: sr.min, max: sr.max };
    n = Math.max(n, sr.averaged || 0);
  });
  addOverlay({ kind: 'run', label: `${folder.name} · mean of ${n}`, source: folder.path,
               channels: Object.keys(spectrum), time: null, spectrum });
  $('ov-picker').hidden = true;
}

function renderOverlayList() {
  const host = $('ov-list');
  host.innerHTML = '';
  if (!state.overlays.length) {
    host.innerHTML = '<div class="empty">none — each acquisition replaces the last</div>';
    return;
  }
  state.overlays.forEach((ov) => {
    const row = document.createElement('div');
    row.className = 'ov';
    const key = document.createElement('span');
    key.className = 'key';
    key.style.borderTopColor = ov.color;
    const name = document.createElement('span');
    name.className = 'nm';
    name.textContent = `${ov.label} · ${ov.channels.join('')}`
      + (ov.kind === 'run' ? ' (ASD only)' : '');
    name.title = ov.source || '';
    const del = document.createElement('button');
    del.className = 'ghost small';
    del.textContent = '✕';
    del.title = 'remove this overlay';
    del.setAttribute('aria-label', `remove overlay ${ov.label}`);
    del.addEventListener('click', () => removeOverlay(ov.id));
    row.append(key, name, del);
    host.appendChild(row);
  });
}

async function openPicker(dir) {
  const result = await api('files', { dir: dir || '' });
  if (!check(result, 'files')) return;
  state.picker = { dir: result.dir, listing: result };
  $('ov-picker').hidden = false;
  renderPicker();
}

function renderPicker() {
  const lst = state.picker.listing;
  const folders = $('ov-folders');
  const files = $('ov-files');
  folders.innerHTML = '';
  files.innerHTML = '';
  if (!lst) return;
  $('ov-path').textContent = lst.dir ? `recordings / ${lst.dir}` : 'recordings';

  if (lst.parent !== null && lst.parent !== undefined) {
    const up = document.createElement('div');
    up.className = 'frow folder';
    up.innerHTML = '<span></span><span class="nm">..</span><span class="meta"></span>';
    up.addEventListener('click', () => openPicker(lst.parent));
    folders.appendChild(up);
  }
  (lst.folders || []).forEach((f) => {
    const row = document.createElement('div');
    row.className = 'frow folder';
    row.innerHTML = `<span></span><span class="nm">${f.name}</span>`;
    const avg = document.createElement('span');
    avg.className = 'add';
    avg.textContent = f.files ? `+ average of ${f.files}` : 'empty';
    avg.title = 'overlay this run\'s averaged ASD';
    if (f.files) {
      avg.addEventListener('click', (ev) => { ev.stopPropagation(); addRunOverlay(f); });
    }
    row.appendChild(avg);
    row.addEventListener('click', () => openPicker(f.path));
    folders.appendChild(row);
  });
  if (!(lst.files || []).length) {
    files.innerHTML = '<div class="empty">no HDF5 files here — open a run folder</div>';
  }
  (lst.files || []).forEach((f) => {
    const row = document.createElement('div');
    row.className = 'frow';
    row.innerHTML = `<span class="add">+</span><span class="nm">${f.name}</span>`
      + `<span class="meta">${fmtSI(f.fsamp, 'S/s')} · ${fmtSI(f.duration_s, 's')}</span>`;
    row.title = 'overlay this file';
    row.addEventListener('click', () => addFileOverlay(f));
    files.appendChild(row);
  });
}

function wireDaqControls() {
  $('btn-daq').addEventListener('click', startDaq);
  $('btn-daq-stop').addEventListener('click', stopDaq);
  $('btn-ov-pin').addEventListener('click', pinCurrent);
  $('btn-ov-file').addEventListener('click', () => openPicker(state.picker.dir || ''));
  $('btn-ov-close').addEventListener('click', () => { $('ov-picker').hidden = true; });
  $('btn-ov-clear').addEventListener('click', clearOverlays);
  ['d-name', 'd-dir'].forEach((id) => $(id).addEventListener('change', refreshDaqPlan));
  DAQ_NUMBER_BOXES.forEach((id) => $(id).addEventListener('change', () => {
    daqNumber(id, true);              // committed: an empty box gets its value back
    refreshDaqPlan();
  }));
  $('d-source').addEventListener('change', refreshDaqPlan);
  $('d-dir-edge').addEventListener('change', refreshDaqPlan);
  $('d-average').addEventListener('change', drawPlot);
  document.querySelectorAll('#d-trigger .seg-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('#d-trigger .seg-btn').forEach((b) =>
        b.setAttribute('aria-checked', String(b === btn)));
      refreshDaqPlan();
    });
  });
}

/* ----------------------------------------------------------------- files */

async function loadFolder(dir, keep = false) {
  const result = await api('files', { dir: dir || '' });
  if (!result.ok && keep && dir) return loadFolder('', true);  // that folder has gone
  if (!result.ok) { say(`files: ${result.error}`, 'err'); return; }
  const here = new Set((result.files || []).map((f) => f.path));
  state.files.dir = result.dir;
  state.files.listing = result;
  state.files.selected = keep ? state.files.selected.filter((p) => here.has(p)) : [];
  renderFolder();
  renderFileChannels();
}

function renderFolder() {
  const lst = state.files.listing;
  const path = $('f-path');
  const folders = $('f-folders');
  const files = $('f-files');
  folders.innerHTML = '';
  files.innerHTML = '';
  if (!lst) { path.textContent = ''; return; }
  path.textContent = lst.dir ? `recordings / ${lst.dir}` : 'recordings';

  if (lst.parent !== null && lst.parent !== undefined) {
    const up = document.createElement('div');
    up.className = 'frow folder';
    up.innerHTML = '<span></span><span class="nm">..</span><span class="meta"></span>';
    up.addEventListener('click', () => loadFolder(lst.parent));
    folders.appendChild(up);
  }
  (lst.folders || []).forEach((f) => {
    const row = document.createElement('div');
    row.className = 'frow folder';
    row.innerHTML = `<span></span><span class="nm">${f.name}</span>`
      + `<span class="meta">${f.files} file${f.files === 1 ? '' : 's'}</span>`;
    row.addEventListener('click', () => loadFolder(f.path));
    folders.appendChild(row);
  });

  if (!(lst.files || []).length) {
    files.innerHTML = '<div class="empty">no HDF5 files here</div>';
  }
  (lst.files || []).forEach((f) => {
    const row = document.createElement('div');
    row.className = 'frow';
    // DAQ files record which channels went over range (older files do not).
    const pico = f.picoscope || {};
    const over = (pico.channel_labels || []).filter((ch, i) => (pico.channel_overflow || [])[i]);
    row.innerHTML = `<input type="checkbox"><span class="nm">${f.name}</span>`
      + `<span class="meta">${f.n_samples.toLocaleString()} · `
      + `${fmtSI(f.fsamp, 'S/s')} · ${fmtSI(f.duration_s, 's')} · ${f.mb} MB`
      + `${over.length ? ` · <span class="over-text">⚠ ${over.join(' ')} over range</span>` : ''}</span>`;
    if (over.length) row.title = `${over.join(', ')} went past ${over.length === 1 ? 'its' : 'their'} range in this file: clipped`;
    const box = row.querySelector('input');
    box.checked = state.files.selected.includes(f.path);
    row.classList.toggle('on', box.checked);
    const toggle = (on) => {
      row.classList.toggle('on', on);
      const i = state.files.selected.indexOf(f.path);
      if (on && i < 0) state.files.selected.push(f.path);
      if (!on && i >= 0) state.files.selected.splice(i, 1);
      renderFileChannels();
    };
    box.addEventListener('change', () => toggle(box.checked));
    row.addEventListener('click', (ev) => {
      if (ev.target !== box) { box.checked = !box.checked; toggle(box.checked); }
    });
    files.appendChild(row);
  });
  (lst.unreadable || []).forEach((f) => {
    const row = document.createElement('div');
    row.className = 'frow';
    row.innerHTML = `<span></span><span class="nm sub">${f.name}</span>`
      + '<span class="meta">not a usphere file</span>';
    row.title = f.reason;
    files.appendChild(row);
  });
}

/** Channel checkboxes for whatever the selected files recorded. */
function renderFileChannels() {
  const host = $('f-channels');
  const lst = state.files.listing;
  const chosen = new Set();
  (lst ? lst.files : []).forEach((f) => {
    if (!state.files.selected.includes(f.path)) return;
    (f.channels || []).forEach((ai) => chosen.add((f.labels || {})[ai] || ai));
  });
  const available = [...chosen].sort();
  state.files.channels = state.files.channels.filter((c) => available.includes(c));
  if (!state.files.channels.length) state.files.channels = available.slice(0, 2);
  host.innerHTML = '';
  if (!available.length) {
    host.innerHTML = '<div class="sub">select a file to choose channels</div>';
    return;
  }
  available.forEach((ch) => {
    const row = document.createElement('div');
    row.className = 'chan';
    const box = document.createElement('input');
    box.type = 'checkbox';
    box.checked = state.files.channels.includes(ch);
    box.addEventListener('change', () => {
      const i = state.files.channels.indexOf(ch);
      if (box.checked && i < 0) state.files.channels.push(ch);
      if (!box.checked && i >= 0) state.files.channels.splice(i, 1);
    });
    const swatch = document.createElement('span');
    swatch.className = 'swatch';
    swatch.style.background = COLORS[CHANNELS.indexOf(ch)] || '#888';
    const name = document.createElement('span');
    name.className = 'name';
    name.textContent = ch;
    row.append(box, swatch, name, document.createElement('span'));
    host.appendChild(row);
  });
}

function fileBand() {
  if (!$('f-band').checked) return {};
  return { f_low: Number($('f-flow').value), f_high: Number($('f-fhigh').value),
           order: Number($('f-order').value) || 3 };
}

async function plotFiles() {
  const sel = state.files.selected;
  const average = $('f-average').checked;
  if (!sel.length && !average) { say('select a file first', 'err'); return; }
  state.files.busy = true;
  $('files-note').textContent = 'reading…';
  const channels = state.files.channels.join(',');
  const band = fileBand();
  const common = { channels, max_points: 1500, ...band };

  const wave = sel.length
    ? await api('file-waveform', { paths: sel.join(','), ...common })
    : { ok: true, series: [] };
  const spec = await api('file-spectrum', {
    ...(average ? { dir: state.files.dir } : { paths: sel.join(',') }),
    kind: $('f-kind').value,
    nperseg_bits: Number($('f-bits').value),
    average,
    ...common,
  });
  state.files.busy = false;
  if (!check(wave, 'waveform') || !check(spec, 'spectrum')) {
    $('files-note').textContent = '';
    return;
  }
  state.files.waveform = wave;
  state.files.spectrum = spec;
  const notes = [...(wave.notes || []), ...(spec.notes || [])];
  $('files-note').textContent = notes.join(' · ');
  $('f-plan').innerHTML =
    `${spec.series.length} curve${spec.series.length === 1 ? '' : 's'} · `
    + `Welch 2^${spec.nperseg_bits} = ${spec.nperseg.toLocaleString()} pts · `
    + `Δf = ${fmtSI(spec.resolution_hz, 'Hz')}`
    + (spec.averaged ? ` · averaged over ${spec.files} file${spec.files === 1 ? '' : 's'}` : '');
  $('f-plan').className = 'plan';
  say(`plotted ${spec.series.length} curve${spec.series.length === 1 ? '' : 's'}`);
  drawPlot();
  renderFileReadout();
}

function renderFileReadout() {
  const wave = state.files.waveform;
  $('plotnote').innerHTML = wave && wave.series.length
    ? wave.series.map((s) =>
        `<b>${s.label}</b> ${fmtSI(s.duration_s, 's')} at ${fmtSI(s.fsamp, 'S/s')} · `
        + `rms ${fmtVolts(s.stats.rms)} · pp ${fmtVolts(s.stats.vpp)}`).join(' &nbsp; ')
    : '';
}

function drawFiles() {
  const wave = state.files.waveform;
  const spec = state.files.spectrum;
  // Colour by channel when the channels are what differ, and by series when
  // the files are: three traces of channel A in one blue tell you nothing.
  const all = [...(wave ? wave.series : []), ...(spec ? spec.series : [])];
  const nFiles = new Set(all.map((s) => s.file).filter(Boolean)).size;
  const byIndex = nFiles > 1;
  const colorOf = (s, i) => (byIndex ? COLORS[i % COLORS.length]
                                     : seriesColor(s.label, i));
  const time = (wave ? wave.series : []).map((s, i) => ({
    label: s.label, color: colorOf(s, i), x0: 0,
    dx: s.max.length > 1 ? s.duration_s / (s.max.length - 1) : 0,
    min: s.min, max: s.max,
  }));
  const curves = (spec ? spec.series : []).map((s, i) => ({
    label: s.label, color: colorOf(s, i), x: s.f, min: s.min, max: s.max,
    width: s.averaged > 1 ? 1.8 : 1.2,
  }));
  drawXY($('plot'), {
    series: time, fmtX: (v) => fmtSI(v, 's'), fmtY: fmtVolts,
    xLabel: 'time', yLabel: 'V',
    empty: 'tick files and press Plot selected',
  });
  drawXY($('plot2'), {
    series: curves, logX: $('f-logx').checked, logY: $('f-logy').checked,
    fmtX: (v) => fmtSI(v, 'Hz'), fmtY: fmtSci,
    xLabel: 'frequency', yLabel: spec ? spec.units : 'V/√Hz',
    empty: 'the spectrum appears here',
  });
  const host = $('legend');
  host.innerHTML = '';
  (spec ? spec.series : []).forEach((s, i) => {
    const el = document.createElement('span');
    const dot = document.createElement('i');
    dot.style.background = colorOf(s, i);
    el.append(dot, document.createTextNode(s.label));
    host.appendChild(el);
  });
}

function wireFileControls() {
  $('btn-files-refresh').addEventListener('click', () => loadFolder(state.files.dir));
  $('btn-files-plot').addEventListener('click', plotFiles);
  $('f-band').addEventListener('change', () => {
    $('f-band-row').hidden = !$('f-band').checked;
  });
  ['f-logx', 'f-logy'].forEach((id) => $(id).addEventListener('change', drawPlot));
  $('f-bits').addEventListener('change', () => {
    const n = Math.pow(2, Number($('f-bits').value));
    $('f-seg').textContent = `${n.toLocaleString()} points`;
  });
  $('f-bits').dispatchEvent(new Event('change'));
}

/* ----------------------------------------------------------------- boot */

function wireScopeControls() {
  TIME_PER_DIV.forEach((t) => {
    $('tb-div').add(new Option(`${fmtSI(t, 's')}/div`, String(t)));
  });

  $('view-daq').addEventListener('click', () => setView('daq'));
  $('view-scope').addEventListener('click', () => setView('scope'));
  // Files toggles: a second press goes back to the mode the instrument is in
  // now, else to whichever was showing. Back to DAQ by habit would stop a
  // scope someone else started meanwhile; back to Scope would be refused
  // during a DAQ run and leave the operator stuck in Files.
  $('view-files').addEventListener('click', () => {
    if (state.view !== 'files') { setView('files'); return; }
    setView(sweepRunning() ? 'scope' : daqRunning() ? 'daq' : state.lastMode);
  });
  $('btn-run').addEventListener('click', () => runScope(selectedMode()));
  $('btn-single').addEventListener('click', () => runScope('single'));
  $('btn-halt').addEventListener('click', stopScope);
  $('btn-save-sweep').addEventListener('click', saveSweep);

  document.querySelectorAll('#t-mode .seg-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('#t-mode .seg-btn').forEach((b) => {
        b.setAttribute('aria-checked', String(b === btn));
      });
      sweepSet({ mode: btn.dataset.mode }, 'trigger mode');
    });
  });
  $('t-source').addEventListener('change', (ev) =>
    sweepSet({ source: ev.target.value }, 'trigger source'));
  $('t-dir').addEventListener('change', (ev) =>
    sweepSet({ direction: ev.target.value }, 'trigger edge'));
  $('t-auto').addEventListener('change', (ev) =>
    sweepSet({ auto_ms: Number(ev.target.value) }, 'auto timeout'));
  $('t-level').addEventListener('change', (ev) => {
    // valueAsNumber is NaN for an empty box and for half-typed input ('-'),
    // where Number('') is 0 and would move the trigger to 0 V. Put the
    // current level back instead.
    const v = ev.target.valueAsNumber;
    if (!Number.isFinite(v)) { syncSweepControls(true); return; }
    sweepSet({ level: v }, 'trigger level');
  });
  $('tb-div').addEventListener('change', (ev) =>
    sweepSet({ time_per_div: Number(ev.target.value) }, 'timebase'));
  $('tb-samples').addEventListener('change', (ev) =>
    sweepSet({ samples: Number(ev.target.value) }, 'samples'));
  $('tb-pos').addEventListener('input', (ev) => {
    // Preview while sliding; send once on release.
    state.drag = { kind: 'position', value: Number(ev.target.value) };
    $('tb-pos-val').textContent = `${ev.target.value} %`;
    drawPlot();
  });
  $('tb-pos').addEventListener('change', (ev) => {
    state.drag = null;
    sweepSet({ position: Number(ev.target.value) }, 'trigger position');
  });
  // A slide released where it began fires no change event, and the drag it
  // left behind would keep the page deaf to the server's settings. Compare
  // with the knob's own value when the slide began, not the server's: that
  // can be 33.3 % (from the CLI) where the knob can only show 33.
  let slideFrom = null;
  $('tb-pos').addEventListener('pointerdown', (ev) => { slideFrom = ev.target.value; });
  const slideEnded = () => {
    const d = state.drag;
    if (d && d.kind === 'position' && d.start === undefined
        && $('tb-pos').value === slideFrom) {
      state.drag = null;
      drawPlot();
    }
  };
  $('tb-pos').addEventListener('pointerup', slideEnded);
  $('tb-pos').addEventListener('blur', slideEnded);

  wirePlotDragging();
  wireDaqControls();
  wireFileControls();
}

function boot() {
  buildChannels();
  wireScopeControls();
  loadCommands();
  loadOverlays();
  renderOverlayList();

  $('btn-open').addEventListener('click', async () => {
    say('connecting…', 'busy');
    const result = await api('open', {}, true);
    if (check(result, 'connect')) say('connected');
    refresh(); refreshDaqPlan(); pollSweepSoon(); pollDaqSoon();
  });
  $('btn-close').addEventListener('click', async () => {
    // A close can be refused (a run still finishing a transfer): say why.
    const result = await api('close', {}, true);
    if (check(result, 'disconnect')) say('disconnected');
    refresh();
  });
  $('btn-stream-stop').addEventListener('click', stopStream);

  $('btn-siggen').addEventListener('click', async () => {
    const result = await api('siggen', {
      wave: $('g-wave').value, frequency: Number($('g-freq').value),
      amplitude: Number($('g-amp').value), offset: Number($('g-off').value),
    }, true);
    if (check(result, 'siggen')) say('generator on');
  });
  $('btn-siggen-off').addEventListener('click', async () => {
    const result = await api('siggen-off', {}, true);
    if (check(result, 'siggen')) say('generator off');
  });

  CHANNELS.forEach((ch) => {
    const opt = document.createElement('option');
    opt.value = ch; opt.textContent = ch;
    $('d-source').appendChild(opt);
  });

  window.addEventListener('resize', drawPlot);
  document.addEventListener('visibilitychange', () => {
    if (!document.hidden) pollSweepSoon();
  });

  // DAQ is what opens; refresh() brings up Scope instead if a sweep is running.
  applyView();
  refresh();
  pollSweep();
  pollDaq();
  // Poll rather than hold a stream open: a scope frame is a few thousand
  // floats, and polling degrades gracefully when the tab is hidden. Same
  // approach as every non-video pane in the DAQ panel. One status at a time:
  // against a hung server they would otherwise pile up to the timeout.
  let refreshing = false;
  setInterval(async () => {
    if (document.hidden || refreshing) return;
    refreshing = true;
    try { await refresh(); } finally { refreshing = false; }
  }, 700);
}

boot();
