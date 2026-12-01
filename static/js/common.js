// Utilitas bersama
window.MA = {
  toast(msg, ms = 3000) {
    const t = document.getElementById('toast');
    t.textContent = msg; t.classList.add('show');
    clearTimeout(t._h); t._h = setTimeout(() => t.classList.remove('show'), ms);
  },
  pct(x, d = 1) {
    if (x === null || x === undefined) return '–';
    return (x * 100).toFixed(d).replace('.', ',') + '%';
  },
  esc(s) {
    return String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  },
  async postJSON(url, body) {
    const r = await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body || {}) });
    let data = {};
    try { data = await r.json(); } catch (e) { data = { ok: false, error: 'Respons server tidak valid.' }; }
    if (!r.ok && data.ok === undefined) data.ok = false;
    return data;
  },
  riskBadge(risk) {
    const t = { tinggi: 'Risiko tinggi', tinjau: 'Perlu ditinjau', rendah: 'Risiko rendah' }[risk] || risk;
    return `<span class="badge badge-${risk}">${t}</span>`;
  },
};
