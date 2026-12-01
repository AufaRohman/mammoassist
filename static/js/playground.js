// Halaman interaktif "Cara Kerja": pemilih sumber gambar, slider sebelum/sesudah, dan playground parameter.
(() => {
  const $ = id => document.getElementById(id);
  const META = window.PG_META || {};
  const KEY = 'mammo-pg-src';
  const store = {
    get() { try { return localStorage.getItem(KEY); } catch (e) { return null; } },
    set(v) { try { localStorage.setItem(KEY, v); } catch (e) { /* abaikan */ } },
  };
  let src = store.get() || (META.hasLatest ? 'latest' : 'demo-malignant');
  if (src === 'latest' && !META.hasLatest) src = 'demo-malignant';
  const comma = (x, d = 1) => (x === null || x === undefined) ? '–' : Number(x).toFixed(d).replace('.', ',');

  // ---------------------------------------------------------------- slider sebelum/sesudah
  function initBA(el) {
    const range = el.querySelector('input[type=range]');
    const set = v => el.style.setProperty('--pos', v + '%');
    range.addEventListener('input', e => set(e.target.value));
    set(range.value);
  }
  document.querySelectorAll('.ba').forEach(initBA);
  const setBA = (id, before, after) => {
    const el = $(id); if (!el) return;
    if (before) el.querySelector('.ba-before').src = before;
    if (after) el.querySelector('.ba-after').src = after;
  };

  // ---------------------------------------------------------------- histogram SVG
  function histSVG(h, color, opts = {}) {
    const W = 320, H = 110, n = h.length, bw = W / n;
    let bars = h.map((v, i) => `<rect x="${(i * bw).toFixed(1)}" y="${(H - 14 - v * (H - 20)).toFixed(1)}" width="${(bw - 0.6).toFixed(1)}" height="${(v * (H - 20)).toFixed(1)}" fill="${color}"/>`).join('');
    let extra = '';
    const tx = t => (t / 256 * W).toFixed(1);
    if (opts.otsu !== undefined) extra += `<line x1="${tx(opts.otsu)}" x2="${tx(opts.otsu)}" y1="0" y2="${H - 14}" stroke="#7c3aed" stroke-dasharray="3 3" stroke-width="1.5"/><text x="${+tx(opts.otsu) + 3}" y="10" font-size="9" fill="#7c3aed">Otsu</text>`;
    if (opts.t !== undefined) extra += `<line x1="${tx(opts.t)}" x2="${tx(opts.t)}" y1="0" y2="${H - 14}" stroke="#dc2626" stroke-width="2"/>`;
    if (opts.t !== undefined) extra += `<rect x="${tx(opts.t)}" y="0" width="${(W - tx(opts.t)).toFixed(1)}" height="${H - 14}" fill="#22c55e" opacity=".08"/>`;
    return `<svg viewBox="0 0 ${W} ${H}" class="hist-svg" preserveAspectRatio="none">${bars}${extra}
      <defs><linearGradient id="gg"><stop offset="0" stop-color="#000"/><stop offset="1" stop-color="#fff"/></linearGradient></defs>
      <rect x="0" y="${H - 10}" width="${W}" height="8" fill="url(#gg)" stroke="#cbd5e1" stroke-width=".5"/></svg>`;
  }

  // ---------------------------------------------------------------- panggil server (dengan jeda agar slider ringan)
  let seq = 0;
  async function call(want, params) {
    const my = ++seq;
    document.body.classList.add('pg-busy');
    try {
      const r = await fetch('/api/playground', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ src, want, params }) });
      const d = await r.json();
      if (!d.ok) throw new Error(d.error || 'Gagal memproses gambar.');
      if (my !== seq && want.length) { /* respons lama tetap dipakai bila hanya satu panel */ }
      if ($('pg-src-label')) $('pg-src-label').textContent = d.source.label + (d.source.synthetic ? ' · bukan pasien asli' : '');
      return d;
    } catch (ex) { MA.toast(ex.message, 4000); return null; }
    finally { if (my === seq) document.body.classList.remove('pg-busy'); }
  }
  const debounce = (fn, ms = 140) => { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; };
  const val = id => { const el = $(id); if (!el) return undefined; return el.type === 'checkbox' ? el.checked : el.value; };
  const showVal = (id, f = v => v) => { const el = $(id), out = $(id + '-v'); if (el && out) out.textContent = f(el.value); };

  // ---------------------------------------------------------------- panel per tahap
  const panels = {};

  // Tahap 1: inspeksi piksel
  panels.pixel = async () => {
    const d = await call(['base'], {});
    if (!d) return;
    const img = new Image();
    img.onload = () => {
      const cv = $('pix-canvas'), ctx = cv.getContext('2d', { willReadFrequently: true });
      cv.width = img.width; cv.height = img.height; ctx.drawImage(img, 0, 0);
      const data = ctx.getImageData(0, 0, cv.width, cv.height).data;
      const at = (x, y) => data[(y * cv.width + x) * 4];
      const show = (x, y) => {
        const R = 3; let html = '';
        for (let j = -R; j <= R; j++) for (let i = -R; i <= R; i++) {
          const xx = Math.min(cv.width - 1, Math.max(0, x + i)), yy = Math.min(cv.height - 1, Math.max(0, y + j));
          const v = at(xx, yy);
          html += `<span class="${i === 0 && j === 0 ? 'c' : ''}" style="background:rgb(${v},${v},${v});color:${v > 128 ? '#000' : '#fff'}">${v}</span>`;
        }
        $('pix-grid').innerHTML = html;
        const v = at(x, y);
        $('pix-info').innerHTML = `Posisi (x ${x}, y ${y}) · nilai <b>${v}</b> · ${v < 60 ? 'gelap (lemak/latar)' : v < 150 ? 'abu-abu (jaringan)' : 'terang (jaringan padat/massa)'}`;
        $('pix-cross').style.left = (x / cv.width * 100) + '%'; $('pix-cross').style.top = (y / cv.height * 100) + '%';
      };
      const handler = e => {
        const r = cv.getBoundingClientRect(), p = e.touches ? e.touches[0] : e;
        const x = Math.round((p.clientX - r.left) / r.width * (cv.width - 1)), y = Math.round((p.clientY - r.top) / r.height * (cv.height - 1));
        if (x >= 0 && y >= 0 && x < cv.width && y < cv.height) show(x, y);
      };
      cv.onmousemove = handler; cv.ontouchmove = e => { e.preventDefault(); handler(e); }; cv.onclick = handler;
      show(Math.round(cv.width / 2), Math.round(cv.height / 2));
    };
    img.src = d.base;
  };

  // Tahap 2: noise + filter
  panels.denoise = async () => {
    showVal('pg-noise', v => comma(v * 100, 0) + '%'); showVal('pg-k', v => v + '×' + v);
    const d = await call(['denoise'], { noise: +val('pg-noise'), k: +val('pg-k'), filter: document.querySelector('[name=pg-filter]:checked').value });
    if (!d) return;
    setBA('ba-denoise', d.noisy, d.denoise);
  };

  // Tahap 3: CLAHE + tepi
  panels.clahe = async () => {
    showVal('pg-clip', v => +v === 0 ? 'mati' : comma(v, 1)); showVal('pg-tiles', v => v + '×' + v);
    const d = await call(['clahe'], { clip: +val('pg-clip'), tiles: +val('pg-tiles') });
    if (!d) return;
    setBA('ba-clahe', d.before, d.after);
    $('hist-before').innerHTML = histSVG(d.hist_before, '#94a3b8');
    $('hist-after').innerHTML = histSVG(d.hist_after, '#0e7490');
    $('std-before').textContent = comma(d.std_before); $('std-after').textContent = comma(d.std_after);
    const up = d.std_after - d.std_before;
    $('std-note').textContent = up > 0.5 ? `naik ${comma(up)} → kontras lebih lebar, struktur lebih jelas` : up < -0.5 ? 'turun → kontras berkurang' : 'hampir sama';
  };
  panels.edges = async () => {
    showVal('pg-lo'); showVal('pg-hi');
    const d = await call(['edges'], { clip: 2, tiles: 8, lo: +val('pg-lo'), hi: +val('pg-hi') });
    if (!d) return;
    $('edges-img').src = d.edges; $('edge-pct').textContent = comma(d.edge_pixels, 1) + '%';
  };

  // Tahap 4: segmentasi + ciri live
  function featTable(F) {
    if (!F || !F.rows) return '';
    const head = F.has_reference ? '<tr><th>Ciri</th><th class="num">Gambar ini</th><th class="num">Khas jinak</th><th class="num">Khas ganas</th><th>Mirip</th></tr>'
      : '<tr><th>Ciri</th><th class="num">Gambar ini</th></tr>';
    const rows = F.rows.map(r => {
      if (!F.has_reference) return `<tr><td title="${MA.esc(r.how)}">${MA.esc(r.label)}</td><td class="num"><b>${r.value_text}</b></td></tr>`;
      const weak = (r.auc || 0) < 0.55 || r.ambiguous;
      return `<tr class="${weak ? 'weak' : ''}"><td title="${MA.esc(r.how)}">${MA.esc(r.label)}</td><td class="num"><b>${r.value_text}</b></td><td class="num">${r.benign_text}</td><td class="num">${r.malignant_text}</td>
        <td>${weak ? '<span class="muted small">–</span>' : `<span class="badge badge-${r.lean === 'ganas' ? 'tinggi' : 'rendah'}">${r.lean}</span>`}</td></tr>`;
    }).join('');
    const sum = F.has_reference ? `<p class="small" style="margin-bottom:6px"><b>${F.n_toward_malignant}</b> dari ${F.n_useful} ciri pembeda lebih mirip <b>ganas</b>.</p>`
      : '<p class="small muted">Latih ulang ML klasik agar nilai khas jinak/ganas muncul.</p>';
    return sum + `<div class="table-scroll"><table class="feat-table compact"><thead>${head}</thead><tbody>${rows}</tbody></table></div>`;
  }
  panels.segment = async () => {
    const auto = val('pg-auto');
    $('pg-t').disabled = auto; $('pg-morph').disabled = auto;
    showVal('pg-t'); showVal('pg-morph', v => v + '×' + v);
    const d = await call(['segment'], { auto, t: +val('pg-t'), morph: +val('pg-morph') });
    if (!d) return;
    if (auto) { $('pg-t').value = Math.round(d.threshold); showVal('pg-t'); }
    $('seg-hist').innerHTML = histSVG(d.seg_hist, '#94a3b8', { otsu: d.otsu, t: d.threshold });
    setBA('ba-seg', d.enhanced, d.seg_overlay);
    $('seg-mask').src = d.mask;
    $('seg-info').innerHTML = `Ambang <b>${comma(d.threshold, 0)}</b> (Otsu ${comma(d.otsu, 0)}) · massa ${comma(d.seg.area_fraction * 100, 1)}% potongan · kualitas <b>${MA.esc(d.seg.quality)}</b>`;
    $('feat-live').innerHTML = featTable(d.features);
  };

  // Tahap 4c: ambang rujukan vs sensitivitas/spesifisitas
  let pCurrent = null;
  panels.threshold = async (fetchPred = true) => {
    const ops = META.ops || [];
    const t = +val('pg-thr') / 100;
    $('pg-thr-v').textContent = comma(t * 100, 0) + '%';
    if (fetchPred) {
      const d = await call(['predict'], {});
      if (d) pCurrent = d.p_malignant;
    }
    if (ops.length) {
      const op = ops.reduce((a, b) => Math.abs(b.t - t) < Math.abs(a.t - t) ? b : a);
      const caught = Math.round(op.sens * 100), spared = Math.round(op.spec * 100);
      $('sens-v').textContent = caught + '%'; $('spec-v').textContent = spared + '%';
      $('dots-mal').innerHTML = Array.from({ length: 100 }, (_, i) => `<i class="${i < caught ? 'hit' : 'miss'}"></i>`).join('');
      $('dots-ben').innerHTML = Array.from({ length: 100 }, (_, i) => `<i class="${i < spared ? 'ok' : 'ref'}"></i>`).join('');
      $('thr-cap-mal').textContent = `${caught} tertangkap, ${100 - caught} terlewat`;
      $('thr-cap-ben').textContent = `${spared} tidak perlu dirujuk, ${100 - spared} ikut dirujuk`;
    }
    if (pCurrent !== null && pCurrent !== undefined) {
      const hi = pCurrent >= t;
      $('thr-case').innerHTML = `Gambar ini: peluang ganas <b>${comma(pCurrent * 100, 1)}%</b> → ${hi ? '<span class="badge badge-tinggi">di atas ambang · rujuk</span>' : '<span class="badge badge-rendah">di bawah ambang</span>'}`;
    } else $('thr-case').textContent = 'Belum ada model terlatih untuk menghitung peluang gambar ini.';
  };

  // Tahap 5: simulator hasil
  panels.result = async (fetchPred = true) => {
    const thr = META.threshold ?? 0.5;
    if (fetchPred) {
      const d = await call(['predict'], {});
      if (d && d.p_malignant !== null && d.p_malignant !== undefined) { $('pg-p').value = Math.round(d.p_malignant * 100); $('sim-real').textContent = `Peluang sebenarnya dari gambar ini: ${comma(d.p_malignant * 100, 1)}%. Geser untuk mencoba nilai lain.`; }
    }
    const p = +val('pg-p') / 100;
    $('pg-p-v').textContent = comma(p * 100, 0) + '%';
    const risk = p >= thr ? 'tinggi' : (p >= 0.6 * thr || Math.max(p, 1 - p) < 0.5) ? 'tinjau' : 'rendah';
    const rec = { tinggi: 'Disarankan segera dirujuk ke dokter spesialis untuk evaluasi lanjutan dan pertimbangan biopsi.',
      tinjau: 'Hasil model tidak meyakinkan. Disarankan peninjauan oleh dokter spesialis radiologi.',
      rendah: 'Kemungkinan jinak menurut model. Disarankan pemantauan ulang sesuai jadwal dari dokter.' }[risk];
    const hero = $('sim-hero'); hero.className = 'result-hero sim ' + risk;
    $('sim-p').textContent = comma(p * 100, 1) + '%';
    $('sim-badge').innerHTML = MA.riskBadge(risk);
    $('sim-mark').style.left = (p * 100) + '%'; $('sim-thr').style.left = (thr * 100) + '%';
    $('sim-rec').textContent = rec;
    $('sim-rule').innerHTML = `Aturan: ≥ ambang (${comma(thr * 100, 1)}%) → tinggi · ≥ ${comma(0.6 * thr * 100, 1)}% → perlu ditinjau · di bawahnya → rendah`;
  };

  // ---------------------------------------------------------------- hubungkan kontrol
  const wire = (ids, panel) => ids.forEach(id => {
    const el = $(id); if (!el) return;
    const fn = debounce(() => panels[panel]());
    el.addEventListener('input', fn); el.addEventListener('change', fn);
  });
  wire(['pg-noise', 'pg-k'], 'denoise');
  document.querySelectorAll('[name=pg-filter]').forEach(r => r.addEventListener('change', () => panels.denoise()));
  wire(['pg-clip', 'pg-tiles'], 'clahe');
  wire(['pg-lo', 'pg-hi'], 'edges');
  wire(['pg-t', 'pg-morph', 'pg-auto'], 'segment');
  if ($('pg-thr')) $('pg-thr').addEventListener('input', () => panels.threshold(false));
  if ($('pg-p')) $('pg-p').addEventListener('input', () => panels.result(false));
  document.querySelectorAll('[data-reset]').forEach(b => b.addEventListener('click', () => {
    b.dataset.reset.split(',').forEach(pair => { const [id, v] = pair.split('='); const el = $(id); if (!el) return; if (el.type === 'checkbox') el.checked = v === 'true'; else el.value = v; });
    panels[b.dataset.panel](true);
  }));

  const active = [...document.querySelectorAll('[data-panel-init]')].map(e => e.dataset.panelInit);
  const runAll = () => active.forEach(p => panels[p] && panels[p](true));

  // ---------------------------------------------------------------- pemilih sumber gambar
  const picker = $('pg-src');
  if (picker) {
    const mark = () => picker.querySelectorAll('[data-src]').forEach(b => b.classList.toggle('on', b.dataset.src === src || (b.dataset.src === 'upload' && src.startsWith('up-'))));
    picker.querySelectorAll('[data-src]').forEach(b => b.addEventListener('click', () => {
      if (b.dataset.src === 'upload') { $('pg-file').click(); return; }
      src = b.dataset.src; store.set(src); mark(); runAll();
    }));
    $('pg-file').addEventListener('change', async e => {
      const f = e.target.files[0]; if (!f) return;
      const fd = new FormData(); fd.append('file', f);
      const r = await fetch('/api/playground/upload', { method: 'POST', body: fd });
      const d = await r.json().catch(() => ({ ok: false, error: 'Unggahan gagal.' }));
      if (!d.ok) { MA.toast(d.error || 'Unggahan gagal.', 4000); return; }
      src = d.src; store.set(src); mark(); runAll(); e.target.value = '';
    });
    mark();
  }
  runAll();
})();
