(() => {
  const exams = window.EXAMS || [];
  const riskColor = { tinggi: '#b91c1c', tinjau: '#b45309', rendah: '#047857' };
  const riskName = { tinggi: 'Risiko tinggi', tinjau: 'Perlu ditinjau', rendah: 'Risiko rendah' };

  // ---------- grafik tren
  (function chart() {
    const box = document.getElementById('chart');
    if (!box || !exams.length) return;
    const W = Math.max(320, Math.round(box.clientWidth || 760)), H = 260, L = 52, R = 24, T = 18, B = 40;
    const t = exams.map(e => Date.parse(e.exam_date));
    const same = Math.max(...t) === Math.min(...t);
    const x = (i) => {
      if (exams.length === 1) return L + (W - L - R) / 2;
      if (same) return L + i * (W - L - R) / (exams.length - 1);
      return L + (t[i] - Math.min(...t)) / (Math.max(...t) - Math.min(...t)) * (W - L - R);
    };
    const y = v => T + (1 - v) * (H - T - B);
    let s = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="Tren peluang keganasan">`;
    [0, .25, .5, .75, 1].forEach(v => {
      s += `<line x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}" stroke="#e2e8f0"/>`;
      s += `<text x="${L - 8}" y="${y(v) + 4}" text-anchor="end" font-size="11" fill="#64748b">${v * 100}%</text>`;
    });
    const thr = exams[exams.length - 1].threshold;
    s += `<line x1="${L}" x2="${W - R}" y1="${y(thr)}" y2="${y(thr)}" stroke="#334155" stroke-dasharray="5 4" stroke-width="1.2"/>`;
    s += `<text x="${W - R}" y="${y(thr) - 6}" text-anchor="end" font-size="11" fill="#334155">ambang ${MA.pct(thr, 0)}</text>`;
    if (exams.length > 1) {
      s += `<polyline fill="none" stroke="#0e7490" stroke-width="2.2" stroke-linejoin="round" points="${exams.map((e, i) => `${x(i)},${y(e.p_malignant)}`).join(' ')}"/>`;
    }
    const every = Math.ceil(exams.length / 8);
    exams.forEach((e, i) => {
      s += `<g><title>${e.exam_date}: ${MA.pct(e.p_malignant)} · ${riskName[e.risk]}</title>
        <circle cx="${x(i)}" cy="${y(e.p_malignant)}" r="6" fill="${riskColor[e.risk]}" stroke="#fff" stroke-width="2"/></g>`;
      if (i % every === 0 || i === exams.length - 1)
        s += `<text x="${x(i)}" y="${H - 14}" text-anchor="${exams.length > 1 && i === 0 ? 'start' : exams.length > 1 && i === exams.length - 1 ? 'end' : 'middle'}" font-size="11" fill="#64748b">${e.exam_date}</text>`;
    });
    box.innerHTML = s + '</svg>';
  })();

  // ---------- perbandingan
  const a = document.getElementById('cmp-a'), b = document.getElementById('cmp-b');
  if (a && b) {
    const opt = exams.map(e => `<option value="${e.id}">${e.exam_date} (#${e.id})</option>`).join('');
    a.innerHTML = opt; b.innerHTML = opt;
    a.value = exams[0].id; b.value = exams[exams.length - 1].id;
    const panel = (e, title) => `
      <div class="card" style="box-shadow:none">
        <div class="card-head" style="padding:12px 14px"><div><h3>${title}</h3><p>${e.exam_date} · #${e.id}</p></div>${MA.riskBadge(e.risk)}</div>
        <div style="padding:14px" class="stack">
          <div class="viewer single"><img class="base" src="/exam/${e.id}/img/overlay.png" alt="Peta perhatian ${e.exam_date}"></div>
          <div class="row small"><span>Peluang ganas <strong>${MA.pct(e.p_malignant)}</strong></span><span class="spacer"></span>
            <span>Area perhatian <strong>${MA.pct(e.hotspot)}</strong></span></div>
        </div>
      </div>`;
    const delta = (v, unit = ' poin') => {
      const d = v * 100, cls = d > 2 ? 'delta-up' : d < -2 ? 'delta-down' : '';
      return `<span class="${cls}">${d > 0 ? '+' : ''}${d.toFixed(1).replace('.', ',')}${unit}</span>`;
    };
    const update = () => {
      const ea = exams.find(e => e.id == a.value), eb = exams.find(e => e.id == b.value);
      document.getElementById('compare').innerHTML = panel(ea, 'Pemeriksaan A') + panel(eb, 'Pemeriksaan B');
      const dp = eb.p_malignant - ea.p_malignant, dh = eb.hotspot - ea.hotspot;
      let msg;
      if (eb.risk === 'tinggi' && ea.risk !== 'tinggi') msg = 'Status naik menjadi risiko tinggi. Disarankan rujukan untuk evaluasi lanjutan.';
      else if (dp > 0.1) msg = 'Peluang keganasan meningkat bermakna. Disarankan peninjauan oleh dokter.';
      else if (dp < -0.1) msg = 'Peluang keganasan menurun dibandingkan pemeriksaan sebelumnya.';
      else msg = 'Tidak ada perubahan bermakna pada keluaran model.';
      const cls = (eb.risk === 'tinggi' || dp > 0.1) ? 'alert-warn' : 'alert-info';
      document.getElementById('compare-summary').innerHTML =
        `<div class="alert ${cls}"><div><strong>${msg}</strong><br>Perubahan peluang ganas ${delta(dp)}, perubahan area perhatian ${delta(dh)}.</div></div>`;
    };
    a.addEventListener('change', update); b.addEventListener('change', update); update();
  }

  // ---------- hapus pemeriksaan
  document.querySelectorAll('[data-del]').forEach(btn => btn.addEventListener('click', async () => {
    const id = btn.dataset.del;
    if (!confirm(`Hapus pemeriksaan #${id} beserta gambarnya? Tindakan ini tidak dapat dibatalkan.`)) return;
    const res = await MA.postJSON(`/api/exam/${id}/delete`);
    if (!res.ok) { MA.toast(res.error || 'Gagal menghapus.'); return; }
    location.href = res.remaining ? location.pathname : '/riwayat';
  }));
})();
