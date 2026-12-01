(() => {
  const $ = id => document.getElementById(id);
  const form = $('form'), fileInput = $('file'), drop = $('drop'), chip = $('chip');
  const submit = $('submit'), code = $('code'), err = $('form-error');
  let file = null, loadingTimer = null;
  const ROI = (window.MODEL_INFO || {}).input_type === 'roi';
  let box = null, natural = null, previewToken = 0;

  const validCode = v => /^[A-Za-z0-9][A-Za-z0-9_-]{1,23}$/.test(v.trim());
  const refresh = () => { submit.disabled = !(file && validCode(code.value)); };

  // ---- kode pasien
  try { const last = localStorage.getItem('ma_last_code'); if (last) code.value = last; } catch (e) {}
  $('gen-code').addEventListener('click', () => {
    const chars = 'ABCDEFGHJKLMNPQRSTUVWXYZ23456789';
    let s = 'P-'; for (let i = 0; i < 6; i++) s += chars[Math.floor(Math.random() * chars.length)];
    code.value = s; refresh(); code.focus();
  });
  code.addEventListener('input', () => { code.value = code.value.toUpperCase(); refresh(); });

  // ---- pilih file
  const setFile = f => {
    if (!f) return;
    const ok = /\.(png|jpe?g|bmp|tiff?|pgm|dcm)$/i.test(f.name);
    if (!ok) { showError('Format file tidak didukung. Gunakan PNG, JPG, BMP, TIFF, PGM, atau DICOM.'); return; }
    if (f.size > 40 * 1024 * 1024) { showError('Ukuran file melebihi 40 MB.'); return; }
    file = f; hideError();
    $('fname').textContent = f.name;
    $('fsize').textContent = (f.size / 1024 / 1024).toFixed(2).replace('.', ',') + ' MB';
    const thumb = $('thumb');
    thumb.style.visibility = 'visible';
    thumb.onerror = () => { thumb.style.visibility = 'hidden'; };
    thumb.src = URL.createObjectURL(f);
    drop.hidden = true; chip.hidden = false; refresh();
    if (ROI) startMarking(f);
  };
  drop.addEventListener('click', () => fileInput.click());
  drop.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); fileInput.click(); } });
  fileInput.addEventListener('change', () => setFile(fileInput.files[0]));
  ['dragenter', 'dragover'].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.add('drag'); }));
  ['dragleave', 'drop'].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.remove('drag'); }));
  drop.addEventListener('drop', e => setFile(e.dataTransfer.files[0]));
  $('clear').addEventListener('click', () => {
    file = null; fileInput.value = ''; chip.hidden = true; drop.hidden = false;
    if (ROI) { setBox(null); natural = null; previewToken++; $('mark-status').hidden = true; show('empty'); }
    refresh();
  });

  // ---- penanda area tumor (hanya untuk model potongan area tumor)
  async function startMarking(f) {
    const token = ++previewToken;
    setBox(null); natural = null; $('already-roi').checked = false;
    $('mark-img').removeAttribute('src'); $('mark-loading').hidden = false; show('marker');
    const fd = new FormData(); fd.append('file', f);
    try {
      const r = await fetch('/api/preview', { method: 'POST', body: fd });
      const d = await r.json();
      if (token !== previewToken) return;
      if (!d.ok) throw new Error(d.error || 'Pratinjau gagal.');
      natural = { w: d.width, h: d.height };
      $('mark-img').onload = () => { $('mark-loading').hidden = true; };
      $('mark-img').src = d.image;
    } catch (ex) { $('mark-loading').hidden = true; show('empty'); showError(ex.message); }
  }
  function setBox(b) {
    box = b;
    if (!ROI) return;
    const el = $('mark-box'), info = $('mark-info'), st = $('mark-status');
    $('mark-clear').disabled = !b;
    if (!b) { el.hidden = true; info.textContent = 'Belum ada area yang ditandai.'; }
    else {
      const img = $('mark-img'), sx = img.clientWidth / natural.w, sy = img.clientHeight / natural.h;
      Object.assign(el.style, { left: b.x * sx + 'px', top: b.y * sy + 'px', width: b.w * sx + 'px', height: b.h * sy + 'px' });
      el.hidden = false;
      info.textContent = `Area ditandai: ${Math.round(b.w)} × ${Math.round(b.h)} piksel.`;
      hideError();
    }
    if (file) {
      const ok = !!b || $('already-roi').checked;
      st.className = 'mark-status ' + (ok ? 'ok' : 'todo');
      st.textContent = b ? 'Area tumor sudah ditandai.' : $('already-roi').checked
        ? 'Seluruh gambar dianggap area tumor.' : 'Tandai area tumor pada citra di sebelah kanan.';
      st.hidden = false;
    }
  }
  if (ROI) {
    const stage = $('stage'), img = $('mark-img');
    let start = null;
    const pos = e => {
      const r = img.getBoundingClientRect();
      return { x: Math.min(Math.max(e.clientX - r.left, 0), r.width), y: Math.min(Math.max(e.clientY - r.top, 0), r.height), r };
    };
    stage.addEventListener('pointerdown', e => {
      if (!natural || !img.complete) return;
      e.preventDefault(); stage.setPointerCapture(e.pointerId); start = pos(e);
    });
    stage.addEventListener('pointermove', e => {
      if (!start) return;
      const p = pos(e), sx = natural.w / p.r.width, sy = natural.h / p.r.height;
      const x = Math.min(start.x, p.x), y = Math.min(start.y, p.y);
      setBox({ x: x * sx, y: y * sy, w: Math.abs(p.x - start.x) * sx, h: Math.abs(p.y - start.y) * sy, _px: Math.min(Math.abs(p.x - start.x), Math.abs(p.y - start.y)) });
    });
    const end = () => {
      if (!start) return; start = null;
      if (box && box._px < 12) setBox(null);  // klik tanpa menarik: abaikan
      else if (box) $('already-roi').checked = false, setBox(box);
    };
    stage.addEventListener('pointerup', end); stage.addEventListener('pointercancel', end);
    $('mark-clear').addEventListener('click', () => setBox(null));
    $('already-roi').addEventListener('change', e => { if (e.target.checked) { hideError(); setBox(null); } else setBox(box); });
    window.addEventListener('resize', () => { if (box) setBox(box); });
  }

  const showError = m => { err.textContent = m; err.hidden = false; };
  const hideError = () => { err.hidden = true; };

  // ---- tampilan status
  const show = which => {
    ['empty', 'loading', 'result', 'marker'].forEach(id => { if ($(id)) $(id).hidden = id !== which; });
  };
  const startLoading = () => {
    show('loading');
    const steps = ['Memproses citra…', 'Menjalankan model…', 'Menyusun peta perhatian…'];
    let i = 0; $('loading-text').textContent = steps[0];
    loadingTimer = setInterval(() => { i = Math.min(i + 1, steps.length - 1); $('loading-text').textContent = steps[i]; }, 900);
  };
  const stopLoading = () => clearInterval(loadingTimer);

  // ---- kirim
  form.addEventListener('submit', async e => {
    e.preventDefault();
    if (!validCode(code.value)) { showError('Kode pasien 2–24 karakter: huruf, angka, "-" atau "_".'); return; }
    if (!file) { showError('Pilih file mamografi terlebih dahulu.'); return; }
    if (ROI && !box && !$('already-roi').checked) {
      showError('Tandai area tumor pada citra terlebih dahulu, atau centang "Gambar ini sudah berupa potongan area tumor".');
      show('marker'); return;
    }
    hideError(); submit.disabled = true; startLoading();
    const fd = new FormData(form);
    fd.set('file', file);
    if (ROI && box) {
      fd.set('box_x', Math.round(box.x)); fd.set('box_y', Math.round(box.y));
      fd.set('box_w', Math.round(box.w)); fd.set('box_h', Math.round(box.h));
    }
    try {
      const r = await fetch('/api/analyze', { method: 'POST', body: fd });
      const data = await r.json();
      if (!data.ok) throw new Error(data.error || 'Analisis gagal.');
      try { localStorage.setItem('ma_last_code', code.value.trim().toUpperCase()); } catch (e2) {}
      render(data, code.value.trim().toUpperCase());
    } catch (ex) {
      show(ROI && natural ? 'marker' : 'empty'); showError(ex.message);
    } finally { stopLoading(); refresh(); }
  });

  const sampleBtn = $('sample');
  if (sampleBtn) sampleBtn.addEventListener('click', async () => {
    hideError(); startLoading(); sampleBtn.disabled = true;
    try {
      const r = await fetch('/api/analyze-sample', { method: 'POST' });
      const data = await r.json();
      if (!data.ok) throw new Error(data.error || 'Analisis gagal.');
      render(data, data.patient_code);
    } catch (ex) { show('empty'); showError(ex.message); }
    finally { stopLoading(); sampleBtn.disabled = false; }
  });

  // ---- tampilkan hasil
  function render(d, patientCode) {
    const hero = $('hero');
    hero.className = 'result-hero ' + d.risk;
    $('p-mal').textContent = MA.pct(d.p_malignant);
    $('risk-badge').innerHTML = MA.riskBadge(d.risk);
    $('pred-line').textContent = 'Kelas paling mungkin: ' + d.pred_label;
    $('g-mark').style.left = (d.p_malignant * 100) + '%';
    $('g-thr').style.left = (d.threshold * 100) + '%';
    $('thr-text').textContent = 'ambang rujukan ' + MA.pct(d.threshold, 0);
    $('rec').textContent = d.recommendation;
    const engineName = 'ML klasik';
    $('meta').innerHTML = [
      `Kode pasien <strong>${MA.esc(patientCode)}</strong>`,
      `Model: ${engineName} (${MA.esc(d.model_name)})`,
      `Dianalisis dalam ${String(d.seconds).replace('.', ',')} detik`,
      `ID #${d.exam_id}`].map(s => `<span>${s}</span>`).join('');

    const w = $('warnings');
    if (d.warnings && d.warnings.length) {
      w.innerHTML = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 9v4M12 17h.01M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/></svg>
        <div><strong>Catatan kualitas citra</strong><ul>${d.warnings.map(x => `<li>${MA.esc(x)}</li>`).join('')}</ul></div>`;
      w.hidden = false;
    } else w.hidden = true;

    const t = $('truth');
    if (d.true_class) {
      const match = d.true_class === d.pred_class;
      t.className = 'alert truth ' + (match ? 'alert-ok' : 'alert-warn');
      t.innerHTML = `<div>Contoh dari dataset: <strong>${MA.esc(d.filename)}</strong>. Label sebenarnya: <strong>${MA.esc(d.true_label)}</strong>
        ${match ? '· prediksi model sesuai.' : '· prediksi model berbeda.'}</div>`;
      t.hidden = false;
    } else t.hidden = true;

    const order = (d.classes || ['normal', 'benign', 'malignant']);
    const top = order.reduce((a, b) => (d.probs[a] >= d.probs[b] ? a : b));
    $('probs').innerHTML = order.map(c => `
      <div class="prob-row ${c === top ? 'top' : ''}">
        <span class="prob-label">${MA.esc(window.CLASS_LABELS[c])}</span>
        <div class="bar ${c === 'malignant' ? 'mal' : ''}"><span style="width:0"></span></div>
        <span class="prob-val">${MA.pct(d.probs[c])}</span>
      </div>`).join('');
    requestAnimationFrame(() => {
      document.querySelectorAll('#probs .bar > span').forEach((el, i) => { el.style.width = (d.probs[order[i]] * 100) + '%'; });
    });

    const bust = '?t=' + Date.now();
    $('img-proc').src = d.images.processed + bust;
    $('img-heat').src = d.images.heatmap + bust;
    $('img-orig').src = d.images.original + bust;
    $('img-heat').style.opacity = $('opacity').value / 100;
    $('hotspot-text').textContent = d.explained_class
      ? `Area yang paling memengaruhi penilaian "${window.CLASS_LABELS[d.explained_class]}" mencakup ${MA.pct(d.hotspot)} ${d.input_type === 'roi' ? 'area yang dianalisis' : 'jaringan payudara'}.`
      : 'Model menilai citra ini normal, sehingga tidak ada area yang ditandai.';
    setView('heat');

    renderFlow(d, bust);
    renderWhy(d);

    $('pdf').href = d.report_url;
    $('history-link').href = '/pasien/' + encodeURIComponent(patientCode);
    show('result');
    $('result-area').scrollIntoView({ behavior: 'smooth', block: 'start' });
  }

  // ---- alur 5 tahap (akuisisi -> preprocessing -> processing -> analisis -> visualisasi)
  const num = (x, dec = 1) => (x === null || x === undefined) ? '–' : Number(x).toFixed(dec).replace('.', ',');
  const fig = (src, cap, cls = '') => src ? `<figure class="flow-fig ${cls}"><img src="${src}" alt="${MA.esc(cap)}" loading="lazy"><figcaption>${cap}</figcaption></figure>` : '';

  function renderFlow(d, bust) {
    const P = d.pipeline || {}, A = d.analysis, im = d.images || {};
    const u = n => im[n] ? im[n] + bust : null;
    const roi = d.input_type === 'roi';
    const inp = P.input || {}, pre = P.preprocessing || {}, pro = P.processing || {};
    const seg = A && A.segmentation;
    const groups = Object.values(P.group_importance || {}).sort((a, b) => b.share - a.share);

    const steps = [
      { k: 'Akuisisi citra', t: 'Input', imgs: fig(u('original'), roi && inp.box ? 'Mamografi asli + kotak lokasi massa' : 'Mamografi asli'),
        body: `<p>Mamografi diunggah (${inp.size ? inp.size[0] + '×' + inp.size[1] + ' piksel' : '–'}, format ${MA.esc((inp.format || '').replace('.', '').toUpperCase() || '–')}, ${inp.bit_depth || 8}-bit).
          ${roi && inp.box ? `Lokasi massa ditandai dengan kotak ${inp.box[2]}×${inp.box[3]} piksel, misalnya sesuai temuan USG.` : ''}</p>
          <p class="muted">Bagi komputer, citra ini adalah matriks angka 0–255 (0 = hitam, 255 = putih) untuk tiap piksel.</p>` },
      { k: 'Preprocessing', t: 'Persiapan citra', imgs: fig(u('step_crop'), 'Area massa dipotong') + '<span class="flow-arrow">→</span>' + fig(u('step_denoise'), 'Median filter 3×3'),
        body: `<ul>
          ${roi ? `<li><b>Pemotongan (cropping):</b> area persegi ${pre.context ? num(pre.context, 0) + '× ' : ''}ukuran kotak, berpusat di massa, supaya tepi massa dan jaringan sekitarnya ikut terlihat (${pre.crop_size ? pre.crop_size[0] + '×' + pre.crop_size[1] : '–'} piksel).</li>`
                : '<li><b>Pemotongan:</b> latar hitam dan label dibuang, hanya area payudara yang diambil; arah diseragamkan.</li>'}
          <li><b>Skala abu-abu:</b> 1 kanal, nilai 0–255.</li>
          <li><b>Median filter 3×3:</b> tiap piksel diganti nilai tengah tetangganya, sehingga bintik noise hilang tanpa mengaburkan tepi.</li>
          <li><b>Normalisasi ukuran:</b> dijadikan persegi ${pre.output_size || ''}×${pre.output_size || ''} piksel, sama dengan data latih.</li></ul>` },
      { k: 'Processing', t: 'Peningkatan kualitas', imgs: fig(u('processed'), 'Sesudah CLAHE') + fig(u('step_edges'), 'Deteksi tepi (Canny)') + fig(u('step_hist'), 'Histogram sebelum & sesudah CLAHE', 'wide'),
        body: `<ul>
          <li><b>CLAHE</b> (clip limit ${pro.clahe ? pro.clahe.clip : 2}, petak ${pro.clahe ? pro.clahe.tiles + '×' + pro.clahe.tiles : '8×8'}): kontras diatur per petak, sehingga batas massa dengan jaringan sekitar lebih tegas.
            Sebaran kecerahan (simpangan baku) berubah dari <b>${num(pro.contrast_before)}</b> menjadi <b>${num(pro.contrast_after)}</b>; histogram jadi lebih menyebar.</li>
          <li><b>Deteksi tepi:</b> menyorot garis batas struktur. Tepi massa yang tegas atau berduri inilah yang nanti diukur.</li></ul>` },
      { k: 'Analisis', t: 'Segmentasi → ekstraksi fitur → klasifikasi',
        imgs: roi ? fig(u('step_seg'), 'Kontur massa (hijau), bungkus cembung (kuning), lekukan/duri (merah)') + fig(u('step_mask'), 'Mask hasil segmentasi') : '',
        body: `<ol class="sub">
          ${roi ? `<li><b>Segmentasi:</b> massa dipisahkan dari jaringan sekitarnya dengan ambang <b>${MA.esc(seg ? seg.method : 'Otsu')}</b>${seg && seg.threshold ? ' (nilai ambang ' + num(seg.threshold, 0) + ')' : ''}, lalu dirapikan dengan operasi morfologi (opening/closing) dan pengisian lubang.
              Massa menempati ${seg ? MA.pct(seg.area_fraction) : '–'} potongan. Kualitas segmentasi: <b>${MA.esc(seg ? seg.quality : '–')}</b>.</li>` : ''}
          <li><b>Ekstraksi fitur:</b> citra diubah menjadi ${P.n_features ? P.n_features.toLocaleString('id-ID') : 'ratusan'} angka:
            ${roi ? '11 ciri radiologis dari hasil segmentasi (bentuk, tepi, densitas, tekstur; lihat tabel di bawah), ditambah ' : ''}tekstur (GLCM, LBP), intensitas/histogram, dan arah tepi (HOG).
            ${groups.length ? `<div class="gi">${groups.map(g => `<div class="gi-row"><span>${MA.esc(g.label)} <span class="muted">(${g.n} fitur)</span></span><div class="bar"><span style="width:${Math.max(1, g.share * 100)}%"></span></div><span class="gi-val">${MA.pct(g.share, 0)}</span></div>`).join('')}
              <p class="muted small">Porsi pengaruh tiap kelompok fitur dalam model. Kelompok dengan jumlah fitur besar (HOG) wajar mendapat porsi besar.</p></div>` : ''}</li>
          <li><b>Klasifikasi:</b> model <b>${MA.esc(d.model_name || '-')}</b> (machine learning klasik, scikit-learn) menggabungkan semua fitur menjadi
            <b>peluang ganas ${MA.pct(d.p_malignant)}</b>.</li></ol>` },
      { k: 'Visualisasi & interpretasi', t: 'Hasil', imgs: fig(u('overlay'), 'Peta perhatian model'),
        body: `<p>Peluang ganas <b>${MA.pct(d.p_malignant)}</b> dibandingkan dengan <b>ambang rujukan ${MA.pct(d.threshold)}</b>
          (dipilih agar minimal 90% kasus ganas di data latih tertangkap): ${d.p_malignant >= d.threshold ? '<b class="t-hi">di atas ambang</b>' : '<b class="t-lo">di bawah ambang</b>'}
          → <b>${MA.esc(d.risk_title)}</b>. ${MA.esc(d.recommendation)}</p>
          <p class="muted">Peta perhatian menunjukkan bagian citra yang paling memengaruhi keputusan model (bukan batas tumor).</p>` },
    ];
    $('flow-strip').innerHTML = steps.map((st, i) => `<a href="#flow-${i + 1}" class="fs-item"><span class="fs-n">${i + 1}</span><span>${st.k}</span></a>`).join('<span class="fs-sep">›</span>');
    $('flow').innerHTML = steps.map((st, i) => `
      <li class="flow-step" id="flow-${i + 1}">
        <div class="flow-head"><span class="flow-n">${i + 1}</span><div><h3>${st.k}</h3><span class="muted small">${st.t} · <a href="/cara-kerja/${['akuisisi', 'preprocessing', 'processing', 'analisis', 'visualisasi'][i]}" target="_blank">pelajari tahap ini ↗</a></span></div></div>
        <div class="flow-body"><div class="flow-text">${st.body}</div>${st.imgs ? `<div class="flow-figs">${st.imgs}</div>` : ''}</div>
      </li>`).join('');
  }

  // ---- mengapa jinak / ganas: ciri pasien vs nilai khas di data latih
  function renderWhy(d) {
    const A = d.analysis, card = $('why-card');
    if (!A || !A.rows) { card.hidden = true; return; }
    card.hidden = false;
    const list = a => a.map(x => `<b>${MA.esc(x.toLowerCase())}</b>`).join(', ');
    let sum = '';
    if (A.has_reference) {
      const dir = d.p_malignant >= d.threshold;
      sum = `<div class="why-sum ${dir ? 'hi' : 'lo'}">
        <p>Dari ${A.n_useful} ciri yang cukup membedakan, <b>${A.n_toward_malignant}</b> ciri massa ini lebih mirip massa <b>ganas</b> dan <b>${A.n_useful - A.n_toward_malignant}</b> lebih mirip massa <b>jinak</b>.</p>
        ${A.toward_malignant.length ? `<p>Mengarah ke ganas: ${list(A.toward_malignant)}.</p>` : ''}
        ${A.toward_benign.length ? `<p>Mengarah ke jinak: ${list(A.toward_benign)}.</p>` : ''}
        <p class="muted small">Keputusan akhir (peluang ${MA.pct(d.p_malignant)}) dihitung model dari seluruh fitur sekaligus; tabel ini menampilkan ciri yang bisa dibaca manusia.</p></div>`;
    } else {
      sum = `<div class="alert alert-info"><div>Model yang aktif belum menyimpan nilai acuan jinak/ganas. Latih ulang ML klasik (versi ini) agar perbandingan muncul.</div></div>`;
    }
    $('why-summary').innerHTML = sum;
    const head = A.has_reference
      ? '<tr><th>Ciri massa</th><th class="num">Pasien</th><th class="num">Khas<br>jinak</th><th class="num">Khas<br>ganas</th><th style="min-width:120px">Posisi</th><th>Mirip</th><th class="num" title="Daya pembeda ciri ini sendirian (0,5 = tidak membedakan, 1 = sempurna)">AUC</th></tr>'
      : '<tr><th>Ciri massa</th><th class="num">Pasien</th><th>Cara membaca</th></tr>';
    const rows = A.rows.map(r => {
      if (!A.has_reference) return `<tr><td>${MA.esc(r.label)}</td><td class="num">${r.value_text}</td><td class="small muted">${MA.esc(r.how)}</td></tr>`;
      const weak = (r.auc || 0) < 0.55 || r.ambiguous;
      const pos = Math.min(100, Math.max(0, ((r.position + 0.5) / 2) * 100));
      return `<tr class="${weak ? 'weak' : ''}">
        <td><span title="${MA.esc(r.how)}">${MA.esc(r.label)}</span></td>
        <td class="num"><b>${r.value_text}</b></td><td class="num">${r.benign_text}</td><td class="num">${r.malignant_text}</td>
        <td><div class="pos"><span class="pos-b" style="left:25%"></span><span class="pos-m" style="left:75%"></span><span class="pos-x ${r.lean === 'ganas' ? 'hi' : 'lo'}" style="left:${pos}%"></span></div>
          <div class="pos-lbl"><span>jinak</span><span>ganas</span></div></td>
        <td>${weak ? '<span class="muted small">kurang membedakan</span>' : `<span class="badge badge-${r.lean === 'ganas' ? 'tinggi' : 'rendah'}">${r.lean}</span>`}</td>
        <td class="num">${num(r.auc, 2)}</td></tr>`;
    }).join('');
    $('feat-table').innerHTML = `<thead>${head}</thead><tbody>${rows}</tbody>`;
    $('why-note').innerHTML = (A.has_reference
      ? '"Khas jinak/ganas" = nilai tengah (median) ciri tersebut pada massa jinak/ganas di data latih. Titik di kolom Posisi menunjukkan letak nilai pasien di antara keduanya. AUC = daya pembeda ciri itu jika dipakai sendirian (0,5 = tidak membedakan, 1 = sempurna); baris pudar = kurang membedakan.'
      : '') + `<details class="how"><summary>Cara membaca tiap ciri</summary><dl>${A.rows.map(r => `<dt>${MA.esc(r.label)}</dt><dd>${MA.esc(r.how)}</dd>`).join('')}</dl></details>`;
  }

  const setView = v => {
    document.querySelectorAll('.tabs button').forEach(b => b.classList.toggle('on', b.dataset.view === v));
    $('viewer-heat').hidden = v !== 'heat'; $('heat-controls').hidden = v !== 'heat';
    $('viewer-orig').hidden = v !== 'orig';
  };
  document.querySelectorAll('.tabs button').forEach(b => b.addEventListener('click', () => setView(b.dataset.view)));
  $('opacity').addEventListener('input', e => { $('img-heat').style.opacity = e.target.value / 100; });
  $('again').addEventListener('click', () => { $('clear').click(); show('empty'); window.scrollTo({ top: 0, behavior: 'smooth' }); });

  refresh();
})();
