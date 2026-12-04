'use strict';
/* Bemorlar: QR orqali ro'yxatdan o'tish, ro'yxat/qidirish, profil, yuzni ro'yxatga olish. */
const PatientsPage = (() => {
  const $ = id => document.getElementById(id);
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const post = (url, body) => fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  let recentTimer = null, searchQuery = '';

  function sinceTs(minutesAgo) {
    return new Date(Date.now() - minutesAgo * 60000).toISOString().slice(0, 19).replace('T', ' ');
  }

  async function loadBotInfo() {
    try {
      const b = await (await fetch('/api/registration/bot')).json();
      $('qr-link').textContent = b.ok ? b.link : "Bot ulanmoqda, biroz kuting...";
    } catch { $('qr-link').textContent = ''; }
  }

  function renderPatients(list, into) {
    if (!list.length) { into.innerHTML = '<div class="empty">Hech kim topilmadi.</div>'; return; }
    into.innerHTML = '<ul class="staff-list">' + list.map(p => `
      <li>
        <span>${esc(p.full_name)} <small style="color:var(--muted)">${p.code} · ${esc(p.phone)}</small>
          ${p.enrolled ? ' <span class="badge in">Yuz yozilgan</span>' : ' <span class="badge cancel">Yuz yo\'q</span>'}
        </span>
        <span>
          ${!p.enrolled ? `<button class="secondary" data-enroll="${p.id}" data-name="${esc(p.full_name)}">Yuzni ro'yxatga olish</button>` : ''}
          <button class="ghost" data-open="${p.id}">Profil</button>
        </span>
      </li>`).join('') + '</ul>';
    into.querySelectorAll('[data-enroll]').forEach(b => {
      b.onclick = async () => {
        b.disabled = true;
        b.textContent = "Yuz o'qilmoqda, kameraga qarab tursin...";
        try {
          const r = await post('/api/patients/enroll', { id: +b.dataset.enroll });
          const d = await r.json();
          if (r.ok) { App.toast(`✓ ${b.dataset.name} yuzi ro'yxatga olindi`); loadList(); }
          else { App.toast(d.error, true); b.disabled = false; b.textContent = "Yuzni ro'yxatga olish"; }
        } catch {
          App.toast("Server bilan aloqa yo'q", true);
          b.disabled = false; b.textContent = "Yuzni ro'yxatga olish";
        }
      };
    });
    into.querySelectorAll('[data-open]').forEach(b => { b.onclick = () => openProfile(+b.dataset.open); });
  }

  async function loadList() {
    const url = '/api/patients' + (searchQuery ? `?q=${encodeURIComponent(searchQuery)}` : '');
    try {
      renderPatients(await (await fetch(url)).json(), $('patients-list'));
    } catch { $('patients-list').innerHTML = "<div class=\"empty\">Server bilan aloqa yo'q</div>"; }
  }

  async function loadRecent() {
    try {
      const list = await (await fetch(`/api/patients?since=${encodeURIComponent(sinceTs(15))}`)).json();
      renderPatients(list.slice(0, 5), $('patients-recent'));
    } catch { /* keyingi yangilanishda qayta urinamiz */ }
  }

  async function openProfile(id) {
    const box = $('patient-profile');
    box.hidden = false;
    box.innerHTML = '<p class="note">Yuklanmoqda...</p>';
    try {
      const p = await (await fetch(`/api/patients/detail?id=${id}`)).json();
      if (p.error) { box.innerHTML = `<p class="note">${esc(p.error)}</p>`; return; }
      const visits = p.visits.length
        ? '<table><tr><th>Kirdi</th><th>Chiqdi</th><th>Holat</th></tr>' + p.visits.map(v =>
            `<tr><td>${v.entry_ts}</td><td>${v.exit_ts || '–'}</td><td>${v.status === 'open' ? 'Ichkarida' : 'Tugagan'}</td></tr>`
          ).join('') + '</table>'
        : '<div class="empty">Hali tashrif yo\'q.</div>';
      box.innerHTML = `<h2>${esc(p.full_name)} <small style="color:var(--muted);font-weight:400">${p.code}</small></h2>
        <p class="note">${esc(p.phone)} · ${p.enrolled ? "Yuz ro'yxatga olingan" : 'Yuz hali yozilmagan'}</p>
        <h3 style="margin-top:12px">Tashriflar tarixi</h3>${visits}
        <button class="secondary" id="profile-close" type="button" style="margin-top:12px">Yopish</button>`;
      $('profile-close').onclick = () => { box.hidden = true; };
    } catch { box.innerHTML = "<p class=\"note\">Server bilan aloqa yo'q</p>"; }
  }

  function initSearch() {
    const form = $('patients-search');
    form.onsubmit = e => e.preventDefault();
    form.q.oninput = e => { searchQuery = e.target.value.trim(); loadList(); };
  }

  function init() { initSearch(); }

  function show() {
    $('qr-img').src = '/api/registration/qr?' + Date.now();
    loadBotInfo();
    loadList();
    loadRecent();
    recentTimer = setInterval(loadRecent, 4000);
  }

  function hide() {
    clearInterval(recentTimer);
    $('patient-profile').hidden = true;
  }

  return { init, show, hide };
})();
