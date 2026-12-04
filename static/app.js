'use strict';
/* Statistika, bo'limlar, xodimlar va kamera sozlamasi. Eshik muharriri: door-editor.js */
const App = (() => {
  const $ = id => document.getElementById(id);
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const post = (url, body) => fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  const G = { male: 'Erkak', female: 'Ayol' };
  let lineSettings = null, page = null, statsTimer = null;

  // ------------------------------------------------------------ bildirishnoma
  function toast(text, error = false) {
    const t = document.createElement('div');
    t.className = 'toast' + (error ? ' error' : '');
    t.textContent = text;
    $('toasts').appendChild(t);
    setTimeout(() => t.remove(), error ? 6000 : 3500);
  }

  // ------------------------------------------------------------ bo'limlar
  const PAGES = ['stats', 'line', 'staff', 'patients', 'camera'];
  function route() {
    const next = PAGES.includes(location.hash.slice(1)) ? location.hash.slice(1) : 'stats';
    if (next === page) return;
    if (page === 'line') DoorEditorPage.hide();
    if (page === 'patients') PatientsPage.hide();
    page = next;
    document.querySelectorAll('.page').forEach(p => { p.hidden = p.dataset.page !== page; });
    document.querySelectorAll('nav.tabs a').forEach(a => {
      if (a.dataset.tab === page) a.setAttribute('aria-current', 'page'); else a.removeAttribute('aria-current');
    });
    $('date-wrap').hidden = page !== 'stats';
    // bir vaqtda faqat ko'rinib turgan bo'limdagi video oqimi ochiq bo'ladi
    setVideo($('dash-stage'), page === 'stats');
    setVideo($('staff-stage'), page === 'staff');
    clearInterval(statsTimer);
    if (page === 'stats') { loadStats(); statsTimer = setInterval(loadStats, 2000); }
    if (page === 'line') DoorEditorPage.show();
    if (page === 'staff') loadStaff();
    if (page === 'patients') PatientsPage.show();
    if (page === 'camera') loadCamera();
  }

  function setVideo(stage, on) {
    const img = stage.querySelector('img');
    if (on) { if (!img.getAttribute('src')) img.src = '/video'; } else img.removeAttribute('src');
  }

  // ------------------------------------------------------------ statistika
  async function loadStats() {
    const date = $('date');
    const q = date.value ? `?date=${date.value}` : '';
    try {
      const d = await (await fetch('/api/stats' + q)).json();
      if (!date.value) date.value = d.today;
      $('k-in').textContent = d.in;
      $('k-out').textContent = d.out;
      const g = x => `Erkak ${x.male} · Ayol ${x.female} · Noma'lum ${x.unknown}`;
      $('g-in').textContent = g(d.genders.in);
      $('g-out').textContent = g(d.genders.out);
      $('k-frame').textContent = `Hozir kadrda: ${d.camera.in_frame}`;
      $('k-unique').textContent = d.unique;
      $('k-repeat').textContent = d.repeat > 0 ? `${d.repeat} ta qayta kirish` : "Qayta kirganlar yo'q";
      $('k-staff').textContent = d.staff.in;
      $('k-staff2').textContent = `Kirdi ${d.staff.in} · Chiqdi ${d.staff.out}`;
      $('cam').textContent = d.camera.status;
      $('cam').className = d.camera.ok ? '' : 'bad';
      $('fps').textContent = (d.camera.ok ? ` · ${d.camera.fps} kadr/s` : '') + doorStatus(d.door);
      autoDoor = d.door && d.door.source === 'auto' ? d.door.door : null;
      chart(d.hourly);
      recent(d.recent);
      drawDashLine();
    } catch {
      $('cam').textContent = "Server bilan aloqa yo'q";
      $('cam').className = 'bad';
    }
    loadOccupancy();
    loadDwell();
  }

  // ------------------------------------------------------------ ichkarida / kutish vaqti
  async function loadOccupancy() {
    try {
      const o = await (await fetch('/api/occupancy')).json();
      $('k-inside').textContent = o.count;
      if (o.confidence === 'low' && o.pending.length) {
        $('k-occ-warn').innerHTML = `<span class="bad">⚠ ${o.pending.length} ta kirish chiqishi ko'rinmagan</span> ` +
          `<button type="button" id="occ-reconcile-btn">Yopish</button>`;
        $('occ-reconcile-btn').onclick = reconcileOccupancy;
      } else {
        $('k-occ-warn').textContent = '';
      }
    } catch { /* keyingi davrda qayta urinamiz */ }
  }

  async function reconcileOccupancy() {
    const o = await (await fetch('/api/occupancy')).json();
    if (!o.pending.length) return;
    const ids = o.pending.map(p => p.event_id);
    const r = await post('/api/occupancy/reconcile',
      { event_ids: ids, reason: "Administrator qo'lda yopdi: kamera chiqishni ko'rmagan" });
    if (r.ok) { toast(`${ids.length} ta yozuv yopildi`); loadOccupancy(); }
    else toast('Xatolik yuz berdi', true);
  }

  const DWELL_LABELS = { '0-30s': '0–30 soniya', '30s-2min': '30 soniya – 2 daqiqa', '2-5min': '2–5 daqiqa',
    '5-10min': '5–10 daqiqa', '10min+': "10 daqiqadan ko'p" };

  async function loadDwell() {
    try {
      const date = $('date');
      const q = date.value ? `?date=${date.value}` : '';
      const d = await (await fetch('/api/dwell' + q)).json();
      if (!d.n) { $('dwell').innerHTML = '<div class="empty">Bu kunda hali yopilgan tashrif yo\'q.</div>'; return; }
      const fmt = s => s < 60 ? `${Math.round(s)}s` : `${Math.round(s / 60)} daq`;
      const max = Math.max(1, ...Object.values(d.buckets));
      $('dwell').innerHTML =
        `<p class="note">O'rtacha ${fmt(d.avg)} · Mediana ${fmt(d.median)} · Eng ko'pi ${fmt(d.max)} (${d.n} ta tashrif)</p>` +
        Object.entries(d.buckets).map(([k, v]) =>
          `<div class="dwell-row"><span>${DWELL_LABELS[k] || k}</span>` +
          `<div class="dwell-bar"><div style="width:${v ? Math.max(4, v / max * 100) : 0}%"></div></div><b>${v}</b></div>`
        ).join('');
    } catch { /* keyingi davrda qayta urinamiz */ }
  }

  function chart(h) {
    const svg = $('chart'), W = svg.clientWidth || 500, H = 220, pl = 26, pb = 20, pt = 8;
    const max = Math.max(1, ...h.map(x => Math.max(x.in, x.out)));
    const step = (W - pl) / 24, bw = Math.max(2, (step - 6) / 2);
    const y = v => pt + (H - pt - pb) * (1 - v / max);
    let s = '';
    const ticks = max <= 4 ? max : 4;
    for (let i = 0; i <= ticks; i++) {
      const v = Math.round(max * i / ticks), yy = y(v);
      s += `<line x1="${pl}" x2="${W}" y1="${yy}" y2="${yy}" stroke="var(--line)"/><text x="${pl - 4}" y="${yy + 3}" text-anchor="end">${v}</text>`;
    }
    const bar = (x, v, c) => {
      if (!v) return '';
      const top = y(v), hh = H - pb - top, r = Math.min(3, bw / 2, hh);
      return `<path d="M${x},${H - pb}V${top + r}q0,-${r} ${r},-${r}h${bw - 2 * r}q${r},0 ${r},${r}V${H - pb}Z" fill="${c}"/>`;
    };
    h.forEach((x, i) => {
      const x0 = pl + i * step + 3;
      s += bar(x0, x.in, 'var(--in)') + bar(x0 + bw + 2, x.out, 'var(--out)');
      s += `<rect x="${pl + i * step}" y="0" width="${step}" height="${H}" fill="transparent" data-i="${i}"/>`;
      if (i % 3 === 0) s += `<text x="${x0 + bw}" y="${H - 5}" text-anchor="middle">${String(i).padStart(2, '0')}</text>`;
    });
    svg.innerHTML = s;
    svg.querySelectorAll('rect[data-i]').forEach(r => {
      r.onmousemove = e => {
        const x = h[r.dataset.i], t = $('tip'), hh = String(x.hour).padStart(2, '0');
        t.innerHTML = `<b>${hh}:00–${hh}:59</b><br>Kirdi: ${x.in}<br>Chiqdi: ${x.out}`;
        t.style.display = 'block';
        t.style.left = Math.min(e.clientX + 12, innerWidth - 140) + 'px';
        t.style.top = (e.clientY + 12) + 'px';
      };
      r.onmouseleave = () => { $('tip').style.display = 'none'; };
    });
  }

  function recent(list) {
    if (!list.length) { $('recent').innerHTML = '<div class="empty">Bu kunda hali hech kim chiziqdan o\'tmagan.</div>'; return; }
    $('recent').innerHTML = '<table><tr><th>Vaqt</th><th>Hodisa</th><th>Kim</th><th>Jinsi</th></tr>' + list.map(e =>
      `<tr><td>${e.time}</td><td><i class="dot" style="background:var(--${e.direction})"></i> ${e.direction === 'in' ? 'Kirdi' : 'Chiqdi'}</td>` +
      `<td>${e.staff ? '<b>' + esc(e.who) + '</b>' : esc(e.who)}</td><td>${G[e.gender] || "Noma'lum"}</td></tr>`).join('') + '</table>';
  }

  // Dashboard videosidagi eshik zonasi (faqat ko'rish uchun): qo'lda — saqlangani, avtomatik — o'rganilgani
  let manual = null, autoDoor = null;
  async function loadLine() {
    try {
      const s = await (await fetch('/api/settings')).json();
      manual = s.mode === 'door' && s.door_source === 'manual' ? { door: s.door } : null;
      drawDashLine();
    } catch { /* keyingi yangilanishda */ }
  }
  function drawDashLine() {
    // Eshik ramkasi videoda ko'rsatilmaydi — kirish/chiqish baribir shu joyda hisoblanadi (serverda).
    lineSettings = manual || (autoDoor ? { door: autoDoor } : null);
    if (page === 'stats') ZoneOverlay.render($('dash-stage'), null);
  }
  function onZoneSaved() { loadLine(); }
  function doorStatus(d) {
    if (!d) return '';
    if (d.source === 'manual') return ' · Eshik: qo\'lda belgilangan';
    if (d.door) return ' · Eshik: avtomatik aniqlangan';
    return ` · Eshik o'rganilmoqda: ${Math.round(d.progress * 100)}%`;
  }

  // ------------------------------------------------------------ xodimlar
  async function loadStaff() {
    const list = await (await fetch('/api/staff')).json();
    $('staff-list').innerHTML = list.length
      ? list.map(s => `<li><span>${esc(s.name)}</span><button class="ghost" data-id="${s.id}" data-name="${esc(s.name)}">O'chirish</button></li>`).join('')
      : '<li class="empty">Hali xodim qo\'shilmagan.</li>';
    $('staff-list').querySelectorAll('button').forEach(b => {
      b.onclick = async () => {
        if (!confirm(`"${b.dataset.name}" xodimini o'chirasizmi? Uning yuz izi ham o'chiriladi.`)) return;
        await post('/api/staff/delete', { id: +b.dataset.id });
        toast(`${b.dataset.name} o'chirildi`);
        loadStaff();
      };
    });
  }

  function initStaff() {
    $('staff-form').onsubmit = async e => {
      e.preventDefault();
      const f = e.target, btn = f.querySelector('button'), msg = $('staff-msg');
      btn.disabled = true;
      msg.style.color = 'var(--muted)';
      msg.textContent = "Yuz o'qilmoqda, kameraga qarab turing...";
      try {
        const r = await post('/api/staff', { name: f.name.value });
        const d = await r.json();
        if (r.ok) { msg.textContent = ''; toast(`✓ ${d.name} qo'shildi`); f.reset(); loadStaff(); }
        else { msg.style.color = 'var(--bad)'; msg.textContent = d.error; }
      } catch {
        msg.style.color = 'var(--bad)';
        msg.textContent = "Server bilan aloqa yo'q, qayta urinib ko'ring";
      }
      btn.disabled = false;
    };
  }

  // ------------------------------------------------------------ kamera
  async function loadCamera() {
    const s = await (await fetch('/api/settings')).json();
    $('camera-form').source.value = s.source;
  }

  function initCamera() {
    $('camera-form').onsubmit = async e => {
      e.preventDefault();
      const r = await post('/api/settings', { source: e.target.source.value });
      const d = await r.json();
      if (r.ok) toast('✓ Kamera saqlandi. Ulanish bir necha soniya oladi.');
      else toast(`Saqlanmadi: ${d.error}`, true);
    };
  }

  // ------------------------------------------------------------ ishga tushirish
  function init() {
    DoorEditorPage.init();
    initStaff();
    PatientsPage.init();
    initCamera();
    $('date').onchange = loadStats;
    const dash = $('dash-stage');
    new ResizeObserver(drawDashLine).observe(dash);
    dash.querySelector('img').addEventListener('load', drawDashLine);
    addEventListener('resize', () => { if (page === 'stats') loadStats(); });
    addEventListener('hashchange', route);
    loadLine();
    route();
  }

  return { init, toast, onZoneSaved };
})();

App.init();
