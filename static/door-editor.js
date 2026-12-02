'use strict';
/* Eshik zonasi: video ustidagi qatlam va vizual muharrir.
   Kamera xona ichida, eshikka qarab turadi. Foydalanuvchi faqat eshikni ramka bilan belgilaydi:
     eshikdan kirib xonaga o'tgan odam  -> KIRDI
     xonadan eshikka borib chiqib ketgan -> CHIQDI   (mantiq: counting.py DoorZoneCounter)
   Koordinatalar kadrga nisbatan 0..1. */

const ZoneOverlay = (() => {
  const NS = 'http://www.w3.org/2000/svg';
  const el = (tag, attrs, parent) => {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  };

  /** object-fit:contain bo'lgan rasmning sahna ichidagi haqiqiy joyi. */
  function imageRect(stage) {
    const img = stage.querySelector('img');
    const W = stage.clientWidth, H = stage.clientHeight;
    const iw = img.naturalWidth || 16, ih = img.naturalHeight || 9;
    const s = Math.min(W / iw, H / ih), w = iw * s, h = ih * s;
    return { x: (W - w) / 2, y: (H - h) / 2, w, h, W, H };
  }

  function arrow(g, x1, y1, x2, y2, cls) {
    el('line', { x1, y1, x2, y2, class: cls, 'stroke-width': 4, 'stroke-linecap': 'round' }, g);
    const a = Math.atan2(y2 - y1, x2 - x1), s = 12;
    el('path', {
      d: `M${x2 + Math.cos(a) * 4},${y2 + Math.sin(a) * 4} L${x2 - s * Math.cos(a - 0.5)},${y2 - s * Math.sin(a - 0.5)} L${x2 - s * Math.cos(a + 0.5)},${y2 - s * Math.sin(a + 0.5)} Z`,
      class: cls,
    }, g);
  }

  function label(g, x, y, text, cls) {
    el('text', { x, y, class: 'ov-arrow-label ' + cls, 'text-anchor': 'middle', 'dominant-baseline': 'middle' }, g).textContent = text;
  }

  /** st = {door}. opts.editable — tutqichlar. */
  function render(stage, st, opts = {}) {
    const svg = stage.querySelector('svg');
    if (!svg) return null;
    const r = imageRect(stage);
    svg.setAttribute('viewBox', `0 0 ${r.W} ${r.H}`);
    svg.textContent = '';
    if (!st || !st.door || !r.W) return null;

    const d = st.door;
    const x1 = r.x + d.x1 * r.w, y1 = r.y + d.y1 * r.h, x2 = r.x + d.x2 * r.w, y2 = r.y + d.y2 * r.h;
    const cx = (x1 + x2) / 2, cy = (y1 + y2) / 2, hw = (x2 - x1) / 2, hh = (y2 - y1) / 2;
    const root = el('g', {}, svg);

    el('rect', { x: x1, y: y1, width: x2 - x1, height: y2 - y1, class: 'ov-door' + (opts.editable ? ' editable' : ''),
      'data-h': opts.editable ? 'm' : '' }, root);

    // ESHIK yorlig'i — ramkaning tepasida
    const tag = el('g', { class: 'ov-pill door' }, root);
    const tw = 64, ty = Math.max(r.y + 14, y1 - 16);
    el('rect', { x: cx - tw / 2, y: ty - 12, width: tw, height: 24, rx: 8 }, tag);
    el('text', { x: cx, y: ty + 1, 'text-anchor': 'middle', 'dominant-baseline': 'middle' }, tag).textContent = 'ESHIK';

    // Strelkalar ramka ichida: yashil — eshikdan xonaga (kamera tomon), ko'k — xonadan eshikka
    const L = Math.max(18, Math.min(hh * 0.55, 60)), sep = Math.max(14, Math.min(hw * 0.45, 34));
    const top = cy - L / 2, bot = cy + L / 2;
    arrow(root, cx - sep, top, cx - sep, bot, 'ov-arrow-in');
    arrow(root, cx + sep, bot, cx + sep, top, 'ov-arrow-out');
    label(root, cx - sep, bot + 18, 'KIRISH', 'ov-arrow-in');
    label(root, cx + sep, top - 16, 'CHIQISH', 'ov-arrow-out');

    if (opts.editable) {
      const handle = (x, y, h, aria) => el('circle', {
        cx: x, cy: y, r: 9, class: 'ov-handle', 'data-h': h, tabindex: 0, role: 'button', 'aria-label': aria,
      }, root);
      handle(x1, y1, 'tl', "Ramkaning chap-yuqori burchagi: torting");
      handle(x2, y1, 'tr', "Ramkaning o'ng-yuqori burchagi: torting");
      handle(x1, y2, 'bl', "Ramkaning chap-pastki burchagi: torting");
      handle(x2, y2, 'br', "Ramkaning o'ng-pastki burchagi: torting");
    }
    return r;
  }

  return { render, imageRect };
})();


/* ======================= Muharrir sahifasi ======================= */
const DoorEditorPage = (() => {
  const $ = id => document.getElementById(id);
  const DEFAULT_DOOR = { x1: 0.4, y1: 0.15, x2: 0.6, y2: 0.85 };
  const copy = o => JSON.parse(JSON.stringify(o));
  const clamp = v => Math.min(1, Math.max(0, v));
  const MIN_W = 0.03, MIN_H = 0.05;

  let stage, img, svg, saved = null, draft = null, drag = null, focusH = null;
  let testing = false, lastSeq = 0, pollTimer = null, pushTimer = null, active = false, dims = '';
  let results = [];
  let source = 'auto', auto = null, autoTimer = null, manualDoor = null;
  let showFrame = false;   // ramka standart holatda ko'rinmaydi; hisob baribir shu joyda
  const post = (url, body) => fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body || {}) });

  const store = {
    get(k) { try { return localStorage.getItem(k); } catch { return null; } },
    set(k, v) { try { localStorage.setItem(k, v); } catch { /* shaxsiy rejim */ } },
  };

  function init() {
    stage = $('edit-stage'); img = stage.querySelector('img'); svg = stage.querySelector('svg');
    svg.addEventListener('pointerdown', onDown);
    svg.addEventListener('pointermove', onMove);
    svg.addEventListener('pointerup', onUp);
    svg.addEventListener('pointercancel', onUp);
    svg.addEventListener('keydown', onKey);
    svg.addEventListener('focusin', e => { focusH = (e.target.dataset && e.target.dataset.h) || null; });
    $('door-reset').onclick = () => { if (draft) { draft.door = copy(DEFAULT_DOOR); changed(); } };
    const sf = $('show-frame');
    showFrame = store.get('showFrame') === '1';
    sf.checked = showFrame;
    sf.onchange = () => { setShowFrame(sf.checked); };
    $('door-source').addEventListener('click', e => {
      const b = e.target.closest('button[data-source]');
      if (b && b.dataset.source !== source) setSource(b.dataset.source);
    });
    $('auto-box').addEventListener('click', e => {
      if (e.target.id === 'relearn') relearn();
    });
    $('door-cancel').onclick = () => { draft = { door: saved.door ? copy(saved.door) : null }; changed(); };
    $('door-save').onclick = save;
    $('test-btn').onclick = () => (testing ? stopTest() : startTest());
    const dev = $('dev-mode');
    dev.checked = store.get('devMode') === '1';
    dev.onchange = () => { store.set('devMode', dev.checked ? '1' : '0'); renderResults(true); };
    new ResizeObserver(render).observe(stage);
    setInterval(() => {
      const d = `${img.naturalWidth}x${img.naturalHeight}`;
      if (active && d !== dims) { dims = d; render(); }
    }, 500);
    addEventListener('beforeunload', e => {
      if (testing) navigator.sendBeacon('/api/line/test/stop');
      if (isDirty()) { e.preventDefault(); e.returnValue = ''; }
    });
  }

  /** Hozir amalda ishlayotgan eshik: qo'lda — saqlangan, avtomatik — o'rganilgan (hali yo'q bo'lsa null). */
  const effectiveDoor = () => (source === 'manual' ? manualDoor : auto && auto.door);

  async function load() {
    const [s, a] = await Promise.all([(await fetch('/api/settings')).json(), (await fetch('/api/door/auto')).json()]);
    source = s.door_source || 'auto';
    manualDoor = s.door;
    auto = a;
    const dirty = isDirty();
    saved = { door: effectiveDoor() ? copy(effectiveDoor()) : null };
    if (!draft || !dirty) draft = { door: saved.door ? copy(saved.door) : null };
    changed(false);
  }

  async function refreshAuto() {
    try {
      const a = await (await fetch('/api/door/auto')).json();
      const found = source === 'auto' && !(auto && auto.door) && a.door;
      auto = a;
      if (source === 'auto') {
        const dirty = isDirty();
        saved = { door: a.door ? copy(a.door) : null };
        if (!dirty) draft = { door: saved.door ? copy(saved.door) : null };
      }
      if (found) App.toast('✓ Eshik avtomatik aniqlandi');
      changed(false);
    } catch { /* keyingi so'rovda */ }
  }

  function show() {
    active = true;
    img.src = '/video';
    load().catch(() => App.toast("Sozlamalarni yuklab bo'lmadi. Sahifani yangilang.", true));
    clearInterval(autoTimer);
    autoTimer = setInterval(refreshAuto, 3000);
  }

  function hide() {
    active = false;
    img.removeAttribute('src');
    clearInterval(autoTimer);
    if (testing) stopTest();
  }

  async function setSource(next) {
    if (isDirty() && !confirm("Saqlanmagan o'zgarishlar yo'qoladi. Davom etasizmi?")) return;
    try {
      const r = await post('/api/door/auto', { source: next });
      if (!r.ok) throw new Error((await r.json()).error);
      draft = null;
      if (testing) setTesting(false);
      await load();
      if (next === 'manual') setShowFrame(true);   // qo'lda belgilash uchun ramka kerak
      App.onZoneSaved();
      App.toast(next === 'auto' ? '✓ Eshik avtomatik aniqlanadi' : "✓ Eshik qo'lda belgilanadi");
    } catch (err) {
      App.toast(`O'zgartirib bo'lmadi: ${err.message || 'xato'}`, true);
    }
  }

  async function relearn() {
    if (!confirm("Eshik qaytadan o'rganilsinmi? Oldingi o'rganilgan joy o'chiriladi, eshik qayta aniqlanguncha kirish-chiqish keyinroq qo'shiladi.")) return;
    await post('/api/door/auto/reset');
    draft = null;
    await load();
    App.onZoneSaved();
    App.toast("Eshik qaytadan o'rganilmoqda");
  }

  function renderAuto() {
    document.querySelectorAll('#door-source button').forEach(b => b.setAttribute('aria-checked', b.dataset.source === source));
    const box = $('auto-box'), a = auto || {};
    if (source !== 'auto') {
      box.innerHTML = '<p>Eshikni o\'zingiz belgilaysiz. Kamera surilsa, ramkani qayta to\'g\'rilashingiz kerak bo\'ladi.</p>';
    } else if (a.door) {
      box.innerHTML = `<div class="state ok">✓ Eshik avtomatik aniqlandi</div>
        <p>Aniqlik: <b>${a.confidence >= 0.8 ? 'yuqori' : a.confidence >= 0.6 ? 'yaxshi' : "o'rtacha — odamlar o'tgan sari oshadi"}</b>.
        Kamera surilsa, eshik o'zi qayta aniqlanadi. Ramka noto'g'ri bo'lsa, sudrab to'g'rilang va saqlang.</p>
        <div class="row"><button type="button" class="secondary" id="relearn">Qaytadan o'rganish</button></div>`;
    } else {
      const pct = Math.round((a.progress || 0) * 100);
      box.innerHTML = `<div class="state">Eshik o'rganilmoqda… ${pct}%</div>
        <div class="progress" role="progressbar" aria-valuenow="${pct}" aria-valuemin="0" aria-valuemax="100"><i style="width:${pct}%"></i></div>
        <p>Odamlar eshikdan kirib-chiqqanini kuzatyapman: kirish ${Math.min(a.births || 0, a.needed || 6)}/${a.needed || 6}, chiqish ${Math.min(a.deaths || 0, a.needed || 6)}/${a.needed || 6}.
        Shu vaqtda o'tganlar yo'qolmaydi — eshik aniqlangach statistikaga asl vaqti bilan qo'shiladi${a.waiting ? ` (hozir ${a.waiting} ta yo'l kutilmoqda)` : ''}.</p>
        <p>Tezlashtirish uchun bir-ikki kishi eshikdan bir necha marta kirib-chiqsin.</p>`;
    }
    const learning = source === 'auto' && !draft.door;
    const msg = $('learning-msg');
    msg.hidden = !learning;
    if (learning) msg.innerHTML = `<b>Eshik o'rganilmoqda… ${Math.round((a.progress || 0) * 100)}%</b>Odamlar eshikdan kirib-chiqqanda o'zi aniqlanadi`;
    $('manual-step').hidden = learning;
  }

  function setShowFrame(on) {
    showFrame = on;
    $('show-frame').checked = on;
    store.set('showFrame', on ? '1' : '0');
    changed(false);
  }

  function render() {
    if (!draft) return;
    ZoneOverlay.render(stage, draft.door && showFrame ? draft : null, { editable: true });
    $('frame-hidden-note').hidden = showFrame || !draft.door;
    $('frame-tools').hidden = !showFrame;
    $('stage-note').hidden = !showFrame || !draft.door;
    if (focusH) {
      const h = svg.querySelector(`circle[data-h="${focusH}"]`);
      if (h) h.focus({ preventScroll: true });
    }
  }

  const isDirty = () => !!(saved && draft && JSON.stringify(saved.door) !== JSON.stringify(draft.door));

  function changed(push = true) {
    if (!draft) return;
    render();
    renderAuto();
    const dirty = isDirty();
    $('door-dirty').textContent = dirty
      ? (source === 'auto' ? "Saqlasangiz, eshik qo'lda belgilangan bo'ladi" : "Saqlanmagan o'zgarishlar bor") : '';
    $('door-save').disabled = !dirty || !draft.door;
    $('door-cancel').disabled = !dirty;
    $('test-btn').disabled = !draft.door && !testing;
    if (push && testing) { clearTimeout(pushTimer); pushTimer = setTimeout(sendTest, 250); }
  }

  // ------------------------------------------------------------ sudrash
  function point(e) {
    const r = ZoneOverlay.imageRect(stage), b = stage.getBoundingClientRect();
    return { x: (e.clientX - b.left - r.x) / r.w, y: (e.clientY - b.top - r.y) / r.h };
  }

  function moved(h, dx, dy, b) {
    const d = copy(b);
    if (h === 'm') {
      dx = Math.min(Math.max(dx, -b.x1), 1 - b.x2);
      dy = Math.min(Math.max(dy, -b.y1), 1 - b.y2);
      d.x1 += dx; d.x2 += dx; d.y1 += dy; d.y2 += dy;
    } else {
      if (h.includes('l')) d.x1 = clamp(Math.min(b.x1 + dx, b.x2 - MIN_W));
      if (h.includes('r')) d.x2 = clamp(Math.max(b.x2 + dx, b.x1 + MIN_W));
      if (h.includes('t')) d.y1 = clamp(Math.min(b.y1 + dy, b.y2 - MIN_H));
      if (h.includes('b')) d.y2 = clamp(Math.max(b.y2 + dy, b.y1 + MIN_H));
    }
    for (const k in d) d[k] = Math.round(d[k] * 10000) / 10000;
    return d;
  }

  function onDown(e) {
    const h = e.target.dataset && e.target.dataset.h;
    if (!h || !draft.door) return;
    e.preventDefault();
    svg.setPointerCapture(e.pointerId);
    drag = { h, start: point(e), door: copy(draft.door) };
    focusH = null;
  }

  function onMove(e) {
    if (!drag) return;
    const q = point(e);
    draft.door = moved(drag.h, q.x - drag.start.x, q.y - drag.start.y, drag.door);
    changed();
  }

  function onUp() { drag = null; }

  function onKey(e) {
    const h = e.target.dataset && e.target.dataset.h;
    const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
    if (!h || !d || !draft.door) return;
    e.preventDefault();
    const step = e.shiftKey ? 0.02 : 0.005;
    focusH = h;
    draft.door = moved(h, d[0] * step, d[1] * step, draft.door);
    changed();
  }

  // ------------------------------------------------------------ saqlash
  async function save() {
    $('door-save').disabled = true;
    try {
      const r = await fetch('/api/settings', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ mode: 'door', door: draft.door }),
      });
      const d = await r.json();
      if (!r.ok) throw new Error(d.error || 'Saqlanmadi');
      source = d.door_source;
      manualDoor = d.door;
      saved = { door: copy(d.door) };
      draft = { door: copy(d.door) };
      if (testing) setTesting(false);     // server testni to'xtatdi: endi saqlangan eshik ishlaydi
      changed(false);
      App.onZoneSaved();
      App.toast('✓ Kirish va chiqish sozlamalari saqlandi');
    } catch (err) {
      App.toast(`Saqlab bo'lmadi: ${err.message}. Qayta urinib ko'ring.`, true);
      changed(false);
    }
  }

  // ------------------------------------------------------------ test
  async function sendTest() {
    const r = await fetch('/api/line/test', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ mode: 'door', door: draft.door }),
    });
    if (!r.ok) throw new Error((await r.json()).error || 'Test boshlanmadi');
  }

  async function startTest() {
    try {
      await sendTest();
      results = [];
      lastSeq = 0;              // server yangi testda lentani tozalaydi
      $('test-results').textContent = '';
      setTesting(true);
    } catch (err) {
      App.toast(`Testni boshlab bo'lmadi: ${err.message}`, true);
    }
  }

  async function stopTest() {
    setTesting(false);
    try { await fetch('/api/line/test/stop', { method: 'POST' }); } catch { /* server o'zi 3 daqiqada to'xtatadi */ }
  }

  function setTesting(on) {
    testing = on;
    $('test-btn').textContent = on ? "■ Testni to'xtatish" : '▶ Test qilish';
    $('test-live').hidden = !on;
    $('test-results').hidden = !on && !results.length;
    clearInterval(pollTimer);
    if (on) { renderResults(); pollTimer = setInterval(poll, 700); }
  }

  async function poll() {
    try {
      const s = await (await fetch(`/api/line/test?since=${lastSeq}`)).json();
      for (const ev of s.events) { lastSeq = Math.max(lastSeq, ev.seq); results.unshift(ev); flash(ev); }
      if (s.events.length) renderResults();
      if (!s.active && testing) { setTesting(false); App.toast('Test tugadi'); }
    } catch { /* keyingi so'rovda qayta urinamiz */ }
  }

  const TEXT = {
    in: { cls: 'in', text: '✓ Kirdi' },
    out: { cls: 'out', text: '✓ Chiqdi' },
    cancel: { cls: 'cancel', text: '↺ Kirib, darhol chiqdi — hisoblanmadi' },
  };

  function renderResults(keep) {
    const ul = $('test-results'), dev = $('dev-mode').checked;
    if (!keep && !testing && !results.length) return;
    ul.hidden = false;
    if (!results.length) { ul.innerHTML = '<li class="empty">Eshikdan kirib yoki chiqib ko\'ring — natija shu yerda chiqadi.</li>'; return; }
    ul.innerHTML = results.slice(0, 30).map(ev => {
      const t = TEXT[ev.kind === 'cancel' ? 'cancel' : ev.direction];
      const info = dev ? `<span class="dev">Track #${ev.track} · Direction: ${ev.direction.toUpperCase()}${ev.kind === 'cancel' ? ' (bekor)' : ''} · Confidence: ${ev.confidence}%</span>` : '';
      return `<li><span><span class="badge ${t.cls}">${t.text}</span>${info}</span><span class="t">${ev.time}</span></li>`;
    }).join('');
  }

  let flashTimer = null;
  function flash(ev) {
    const t = TEXT[ev.kind === 'cancel' ? 'cancel' : ev.direction], f = $('flash');
    f.textContent = t.text;
    f.className = 'flash ' + t.cls;
    f.hidden = false;
    clearTimeout(flashTimer);
    flashTimer = setTimeout(() => { f.hidden = true; }, 1800);
  }

  return { init, show, hide };
})();
