(() => {
  const $ = id => document.getElementById(id);
  let since = 0, timer = null, cleared = false;

  const setRunning = running => {
    $('start').disabled = running;
    $('start').textContent = running ? 'Pelatihan sedang berjalan…' : 'Mulai pelatihan';
    $('stop').hidden = !running;
  };
  $('stop').addEventListener('click', async () => {
    if (!confirm('Hentikan pelatihan? Model yang sedang dilatih tidak disimpan; model yang sudah selesai sebelumnya tetap ada.')) return;
    $('stop').disabled = true; $('stop').textContent = 'Menghentikan…';
    const res = await MA.postJSON('/api/train/stop');
    if (!res.ok) { MA.toast(res.error || 'Gagal menghentikan.'); $('stop').disabled = false; $('stop').textContent = 'Hentikan pelatihan'; }
  });

  async function poll() {
    const r = await fetch('/api/train/status?since=' + since);
    const s = await r.json();
    if (s.log && s.log.length) {
      const log = $('log');
      if (!cleared) { log.textContent = ''; cleared = true; }
      log.textContent += s.log.join('\n') + '\n';
      log.scrollTop = log.scrollHeight;
    }
    since = s.log_total;
    $('stage').textContent = s.stage || 'Belum dimulai';
    const p = Math.round((s.progress || 0) * 100);
    $('bar').style.width = p + '%'; $('pct').textContent = p + '%';
    if (s.elapsed) $('elapsed').textContent = `${Math.floor(s.elapsed / 60)} menit ${Math.round(s.elapsed % 60)} detik`;
    setRunning(s.running);
    if (s.running) { timer = setTimeout(poll, 1000); return; }
    if (s.finished_at) {
      const done = $('done');
      $('stop').disabled = false; $('stop').textContent = 'Hentikan pelatihan';
      if (s.cancelled) done.innerHTML = `<div class="alert alert-warn"><div><strong>Pelatihan dihentikan.</strong> Model lama (bila ada) tetap dipakai.
          <div class="row" style="margin-top:10px"><a class="btn btn-ghost btn-sm" href="/model">Lihat model</a></div></div></div>`;
      else if (s.error) done.innerHTML = `<div class="alert alert-error"><div><strong>Pelatihan gagal.</strong> ${MA.esc(s.error)}</div></div>`;
      else {
        const rows = Object.entries(s.results || {}).map(([k, v]) =>
          `<li>ML klasik: ${MA.esc(v.model_name)}, AUC ganas ${v.auc ?? '–'}, F1 makro ${v.f1}</li>`).join('');
        done.innerHTML = `<div class="alert alert-ok"><div><strong>Pelatihan selesai.</strong><ul>${rows}</ul>
          <div class="row" style="margin-top:10px"><a class="btn btn-primary btn-sm" href="/model">Lihat kinerja model</a>
          <a class="btn btn-ghost btn-sm" href="/">Mulai analisis</a></div></div></div>`;
      }
      done.hidden = false;
    }
  }

  $('start').addEventListener('click', async () => {
    const res = await MA.postJSON('/api/train', {});
    if (!res.ok) { MA.toast(res.error || 'Gagal memulai pelatihan.'); return; }
    since = 0; cleared = false; $('done').hidden = true; $('log').textContent = '';
    clearTimeout(timer); poll();
  });

  poll();
})();
