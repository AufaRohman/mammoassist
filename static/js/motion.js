// Slot motion: unggah file / tempel tautan / hapus
document.querySelectorAll('.motion').forEach(box => {
  const slot = box.dataset.slot, form = box.querySelector('.motion-form');
  const fileIn = form.querySelector('input[type=file]'), fname = form.querySelector('.motion-fname');
  box.querySelector('[data-act=edit]').addEventListener('click', () => { form.hidden = !form.hidden; });
  form.querySelector('[data-act=cancel]').addEventListener('click', () => { form.hidden = true; });
  fileIn.addEventListener('change', () => { fname.textContent = fileIn.files[0] ? fileIn.files[0].name : 'belum ada file'; });
  form.addEventListener('submit', async e => {
    e.preventDefault();
    const fd = new FormData();
    if (fileIn.files[0]) fd.append('file', fileIn.files[0]);
    else fd.append('url', form.querySelector('input[name=url]').value);
    const btn = form.querySelector('button[type=submit]'); btn.disabled = true; btn.textContent = 'Menyimpan…';
    try {
      const r = await fetch('/api/motion/' + slot, { method: 'POST', body: fd });
      const d = await r.json().catch(() => ({ ok: false, error: 'File terlalu besar atau respons tidak valid.' }));
      if (!d.ok) throw new Error(d.error || 'Gagal menyimpan.');
      location.reload();
    } catch (ex) { MA.toast(ex.message, 4000); btn.disabled = false; btn.textContent = 'Simpan'; }
  });
  const clr = box.querySelector('[data-act=clear]');
  if (clr) clr.addEventListener('click', async () => {
    const d = await MA.postJSON('/api/motion/' + slot + '/hapus');
    if (d.ok) location.reload(); else MA.toast(d.error || 'Gagal menghapus.');
  });
});
