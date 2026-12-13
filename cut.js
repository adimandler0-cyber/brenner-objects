// Background cutout + downloads for the object search site.
// Cutout = the same steps as the local tool (BiRefNet background-removal model, optional box around the object,
// detached scraps < 3% of the main piece removed, crop with margin), run in the visitor's browser.
// RULE: only the transparency is computed. The object's own pixels are copied unchanged from the archive scan:
// nothing is redrawn, sharpened, recoloured or invented.
// Saving: always a real file download. Where the browser allows it (Chrome, Edge) the visitor picks the folder;
// elsewhere single files go to Downloads and several files come as one ZIP.

// ---------- saving ----------
let DIR = null;
const canPickDir = !!window.showDirectoryPicker;
async function pickDir() {
  DIR = await showDirectoryPicker({ id: 'brenner', mode: 'readwrite', startIn: 'downloads' });
  $('dirname').textContent = DIR.name; return DIR;
}
async function ensureDir() {
  if (!DIR) await pickDir();
  if ((await DIR.queryPermission({ mode: 'readwrite' })) !== 'granted' && (await DIR.requestPermission({ mode: 'readwrite' })) !== 'granted') throw new Error('אין הרשאה לשמור בתיקייה');
  return DIR;
}
async function writeTo(dir, name, blob) { const h = await dir.getFileHandle(name, { create: true }); const w = await h.createWritable(); await w.write(blob); await w.close(); }
function plainDownload(name, blob) { const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = name; document.body.append(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(a.href), 60000); }
async function saveOne(name, blob) {                       // one file: "save as" dialog where supported
  if (window.showSaveFilePicker) {
    const ext = name.split('.').pop().toLowerCase(), type = ext === 'png' ? 'image/png' : 'image/jpeg';
    const h = await showSaveFilePicker({ suggestedName: name, id: 'brenner', startIn: DIR || 'downloads', types: [{ description: ext.toUpperCase(), accept: { [type]: ['.' + ext] } }] });
    const w = await h.createWritable(); await w.write(blob); await w.close(); return `נשמר: ${h.name}`;
  }
  plainDownload(name, blob); return `ירד לתיקיית ההורדות: ${name}`;
}
async function loadZip() { if (!window.JSZip) await new Promise((ok, no) => { const s = document.createElement('script'); s.src = 'https://cdnjs.cloudflare.com/ajax/libs/jszip/3.10.1/jszip.min.js'; s.onload = ok; s.onerror = () => no(new Error('ZIP לא נטען')); document.head.append(s); }); return new JSZip(); }

// ---------- archive files ----------
async function fetchOrig(id) {
  for (const u of [orig(id), large(id)]) { try { const r = await fetch(u, { referrerPolicy: 'no-referrer' }); if (r.ok) return await r.blob(); } catch (e) { } }
  throw new Error('שרת הארכיון לא זמין (אם יש VPN דלוק, כדאי לכבות אותו)');
}

// ---------- cutout engine ----------
// Order: 1) the cutout tool on this computer (http://127.0.0.1:8765, full BiRefNet, same as the hand-made cutouts);
// 2) BiRefNet in the browser on WebGPU; 3) RMBG-1.4 in the browser (works everywhere).
// Browser models run in a worker, so a model that crashes is thrown away without breaking the page.
const LOCAL = 'http://127.0.0.1:8765';
const CUT_WK = `
let E = null;
const CFG = {
  birefnet: { repo: 'onnx-community/BiRefNet-ONNX', opt: { device: 'webgpu', dtype: 'fp16' }, inp: 'input_image', out: 'output_image', sig: true },
  rmbg: { repo: 'briaai/RMBG-1.4', opt: { device: 'wasm', dtype: 'fp32' }, inp: 'input', out: 'output', sig: false } };
onmessage = async e => {
  const m = e.data;
  try {
    if (!E) {
      const T = await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.5.1'); const c = CFG[m.kind]; const files = {};
      const progress_callback = p => { if (p.status === 'progress' && p.total) { files[p.file] = [p.loaded, p.total]; let l = 0, t = 0; for (const k in files) { l += files[k][0]; t += files[k][1]; } postMessage({ progress: [l, t] }); } };
      E = { T, c, model: await T.AutoModel.from_pretrained(c.repo, { ...c.opt, progress_callback }), proc: await T.AutoProcessor.from_pretrained(c.repo) };
    }
    const img = new E.T.RawImage(new Uint8ClampedArray(m.data), m.w, m.h, 4);
    const { pixel_values } = await E.proc(img);
    const out = (await E.model({ [E.c.inp]: pixel_values }))[E.c.out][0];
    const t = (E.c.sig ? out.sigmoid() : out).mul(255).to('uint8');
    const r = await E.T.RawImage.fromTensor(t); const M = new Uint8Array(r.width * r.height);
    for (let i = 0; i < M.length; i++) M[i] = r.data[i * r.channels];
    postMessage({ mask: M, mw: r.width, mh: r.height }, [M.buffer]);
  } catch (err) { postMessage({ error: String(err && err.message || err) }); }
};`;
const ENG = { kind: null, worker: null };
let bad = {}; try { bad = JSON.parse(localStorage.getItem('cutbad') || '{}'); } catch (e) { }
async function localUp() { try { const c = new AbortController(); setTimeout(() => c.abort(), 900); return (await fetch(LOCAL + '/ping', { signal: c.signal })).ok; } catch (e) { return false; } }
async function gpuF16() { try { const a = await navigator.gpu?.requestAdapter(); return !!a && a.features.has('shader-f16'); } catch (e) { return false; } }
function workerRun(kind, cv, say) {
  if (ENG.kind !== kind) { ENG.worker?.terminate(); ENG.worker = new Worker(URL.createObjectURL(new Blob([CUT_WK], { type: 'text/javascript' })), { type: 'module' }); ENG.kind = kind; }
  const d = cv.getContext('2d').getImageData(0, 0, cv.width, cv.height).data;
  return new Promise((ok, no) => {
    ENG.worker.onmessage = e => { const m = e.data; if (m.progress) say(`טוען את מודל הגזירה (רק בפעם הראשונה) · ${Math.round(m.progress[0] / 1e6)} מתוך ${Math.round(m.progress[1] / 1e6)}MB`); else if (m.error) no(new Error(m.error)); else ok(m); };
    ENG.worker.onerror = e => no(new Error(e.message || 'worker'));
    ENG.worker.postMessage({ kind, w: cv.width, h: cv.height, data: d.buffer }, [d.buffer]);
  });
}
async function getMask(cv, say) {                          // -> {mask Uint8Array, mw, mh, label}
  if (await localUp()) {
    say('גוזר בכלי שבמחשב הזה…');
    const blob = await new Promise(ok => cv.toBlob(ok, 'image/png'));
    const r = await fetch(LOCAL + '/mask', { method: 'POST', body: blob });
    if (r.ok) {
      const bm = await createImageBitmap(await r.blob()); const c = document.createElement('canvas'); c.width = bm.width; c.height = bm.height;
      const x = c.getContext('2d'); x.drawImage(bm, 0, 0); const d = x.getImageData(0, 0, c.width, c.height).data, M = new Uint8Array(c.width * c.height);
      for (let i = 0; i < M.length; i++) M[i] = d[i * 4];
      return { mask: M, mw: c.width, mh: c.height, label: 'BiRefNet, בכלי שבמחשב' };
    }
  }
  if (!bad.birefnet && await gpuF16()) {
    try { say('גוזר את הרקע…'); return { ...(await workerRun('birefnet', cv, say)), label: 'BiRefNet' }; }
    catch (e) { bad.birefnet = 1; try { localStorage.setItem('cutbad', JSON.stringify(bad)); } catch (_) { } ENG.worker?.terminate(); ENG.kind = null; }
  }
  say('גוזר את הרקע…'); return { ...(await workerRun('rmbg', cv, say)), label: 'RMBG' };
}
function dropScraps(M, w, h) {                             // keep pieces >= 3% of the biggest one (+ their soft edge)
  const lab = new Int32Array(w * h), st = new Int32Array(w * h), sizes = [0]; let n = 0;
  for (let i = 0; i < w * h; i++) {
    if (M[i] <= 100 || lab[i]) continue;
    n++; let sp = 0, c = 0; st[sp++] = i; lab[i] = n;
    while (sp) {
      const p = st[--sp]; c++; const x = p % w;
      if (x > 0 && !lab[p - 1] && M[p - 1] > 100) { lab[p - 1] = n; st[sp++] = p - 1; }
      if (x < w - 1 && !lab[p + 1] && M[p + 1] > 100) { lab[p + 1] = n; st[sp++] = p + 1; }
      if (p >= w && !lab[p - w] && M[p - w] > 100) { lab[p - w] = n; st[sp++] = p - w; }
      if (p < w * (h - 1) && !lab[p + w] && M[p + w] > 100) { lab[p + w] = n; st[sp++] = p + w; }
    }
    sizes.push(c);
  }
  if (n < 2) return;
  const mx = Math.max(...sizes); let keep = new Uint8Array(w * h);
  for (let i = 0; i < w * h; i++) if (lab[i] && sizes[lab[i]] >= 0.03 * mx) keep[i] = 1;
  for (let r = 0; r < 2; r++) { const k2 = keep.slice(); for (let i = 0; i < w * h; i++) if (!keep[i]) { const x = i % w; if ((x > 0 && keep[i - 1]) || (x < w - 1 && keep[i + 1]) || (i >= w && keep[i - w]) || (i < w * (h - 1) && keep[i + w])) k2[i] = 1; } keep = k2; }
  for (let i = 0; i < w * h; i++) if (!keep[i]) M[i] = 0;
}
async function cutout(blob, box, say) {
  const bmp = await createImageBitmap(blob); const W = bmp.width, H = bmp.height;
  const [x0, y0, x1, y1] = box || [0, 0, 1, 1], m = 0.04;
  const cx0 = Math.floor(Math.max(0, x0 - m) * W), cy0 = Math.floor(Math.max(0, y0 - m) * H), cx1 = Math.ceil(Math.min(1, x1 + m) * W), cy1 = Math.ceil(Math.min(1, y1 + m) * H);
  const cw = cx1 - cx0, ch = cy1 - cy0;
  const s = Math.min(1, 1600 / Math.max(cw, ch)); const ic = document.createElement('canvas'); ic.width = Math.round(cw * s); ic.height = Math.round(ch * s);
  const icx = ic.getContext('2d'); icx.imageSmoothingQuality = 'high'; icx.drawImage(bmp, cx0, cy0, cw, ch, 0, 0, ic.width, ic.height);
  const R = await getMask(ic, say); const mw = R.mw, mh = R.mh, M = R.mask;
  if (box) {                                               // nothing outside the box
    const bx0 = (x0 * W - cx0) / cw * mw, bx1 = (x1 * W - cx0) / cw * mw, by0 = (y0 * H - cy0) / ch * mh, by1 = (y1 * H - cy0) / ch * mh;
    for (let y = 0; y < mh; y++) for (let x = 0; x < mw; x++) if (x < bx0 || x > bx1 || y < by0 || y > by1) M[y * mw + x] = 0;
  }
  dropScraps(M, mw, mh);
  say('מכין קובץ שקוף ברזולוציה מלאה…');
  const mk = document.createElement('canvas'); mk.width = mw; mk.height = mh; const md = new ImageData(mw, mh);
  for (let i = 0; i < M.length; i++) { md.data[i * 4] = md.data[i * 4 + 1] = md.data[i * 4 + 2] = M[i]; md.data[i * 4 + 3] = 255; }
  mk.getContext('2d').putImageData(md, 0, 0);
  const big = document.createElement('canvas'); big.width = cw; big.height = ch; const bc = big.getContext('2d'); bc.imageSmoothingQuality = 'high'; bc.drawImage(mk, 0, 0, cw, ch);
  const A = bc.getImageData(0, 0, cw, ch).data;
  bc.clearRect(0, 0, cw, ch); bc.drawImage(bmp, cx0, cy0, cw, ch, 0, 0, cw, ch);   // original pixels, 1:1
  const img = bc.getImageData(0, 0, cw, ch), D = img.data;
  let minx = cw, miny = ch, maxx = -1, maxy = -1;
  for (let y = 0; y < ch; y++) for (let x = 0; x < cw; x++) { const i = (y * cw + x) * 4, a = A[i]; D[i + 3] = a; if (a > 8) { if (x < minx) minx = x; if (x > maxx) maxx = x; if (y < miny) miny = y; if (y > maxy) maxy = y; } }
  if (maxx < 0) throw new Error('לא נמצא חפץ. נסו לסמן מסגרת סביבו.');
  bc.putImageData(img, 0, 0);
  const p = Math.round(0.02 * Math.max(W, H)); minx = Math.max(0, minx - p); miny = Math.max(0, miny - p); maxx = Math.min(cw - 1, maxx + p); maxy = Math.min(ch - 1, maxy + p);
  const o = document.createElement('canvas'); o.width = maxx - minx + 1; o.height = maxy - miny + 1; o.getContext('2d').drawImage(big, minx, miny, o.width, o.height, 0, 0, o.width, o.height);
  return await new Promise(ok => o.toBlob(b => ok({ blob: b, w: o.width, h: o.height, label: R.label }), 'image/png'));
}

// ---------- large view: cutout, box, downloads ----------
let cutRes = null, origBlob = null, boxMode = false, cutBox = null;
const cutBtns = ['cutbox', 'cutsave'];
const _openLB = openLB;
openLB = function (r) { cutRes = null; origBlob = null; cutBox = null; setBox(false); cutBtns.forEach(b => $(b).hidden = true); $('cut').disabled = false; $('cut').textContent = 'גזירת רקע'; $('lbstage').classList.remove('cut'); _openLB(r); };
async function origOf(r) { if (!origBlob) origBlob = await fetchOrig(P.ids[r]); return origBlob; }
async function runCut() {
  const r = lbr; if (r < 0) return; $('cut').disabled = true; setBox(false);
  try {
    const b = await origOf(r); const res = await cutout(b, cutBox, t => { if (lbr === r) note(t); });
    if (lbr !== r) return;
    cutRes = res; if (enhURL) { URL.revokeObjectURL(enhURL); enhURL = null; }
    li.src = URL.createObjectURL(res.blob); $('lbstage').classList.add('cut');
    $('cut').textContent = 'נגזר ✓'; $('cut').disabled = false; cutBtns.forEach(x => $(x).hidden = false);
    note(`${res.w}×${res.h} · רקע שקוף · ${res.label} · <span id="rule">רק הרקע הוסר: החפץ עצמו בדיוק כמו בסריקה</span>`);
  } catch (e) { if (lbr === r) { note('הגזירה נכשלה: ' + esc(e.message)); $('cut').disabled = false; } }
}
$('cut').onclick = async () => {                         // without the local tool, the browser model needs a box to be clean
  cutBox = null;
  if (await localUp()) return runCut();
  setBox(true); $('cutagain').textContent = 'גזירה'; $('cutnobox').hidden = false;
  note('סמנו מסגרת סביב החפץ (גוררים עם העכבר) ואז "גזירה". עם מסגרת התוצאה נקייה הרבה יותר.');
};
$('cutnobox').onclick = () => { cutBox = null; runCut(); };
function setBox(on) {
  boxMode = on; $('lbstage').classList.toggle('boxing', on); $('lbbox').hidden = true; $('cutagain').hidden = true; $('cutnobox').hidden = true; $('cutagain').textContent = 'גזירה שוב';
  if (on) { $('lbstage').classList.remove('cut', 'full'); li.src = srcBest; note('גררו מסגרת סביב החפץ ואז "גזירה שוב"'); }
}
$('cutbox').onclick = () => setBox(true);
(() => {
  const w = $('lbwrap'), bx = $('lbbox'); let st = null, b = null;
  const pt = e => { const r = li.getBoundingClientRect(); return [Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)), Math.min(1, Math.max(0, (e.clientY - r.top) / r.height))]; };
  w.addEventListener('pointerdown', e => { if (!boxMode) return; e.preventDefault(); w.setPointerCapture(e.pointerId); st = pt(e); b = null; });
  w.addEventListener('pointermove', e => { if (!boxMode || !st) return; const p = pt(e); b = [Math.min(st[0], p[0]), Math.min(st[1], p[1]), Math.max(st[0], p[0]), Math.max(st[1], p[1])]; bx.hidden = false; Object.assign(bx.style, { left: b[0] * 100 + '%', top: b[1] * 100 + '%', width: (b[2] - b[0]) * 100 + '%', height: (b[3] - b[1]) * 100 + '%' }); });
  w.addEventListener('pointerup', () => { if (!boxMode) return; st = null; if (b && b[2] - b[0] > 0.02 && b[3] - b[1] > 0.02) { cutBox = b; $('cutagain').hidden = false; } });
})();
$('cutagain').onclick = () => { $('cutnobox').hidden = true; runCut(); };
$('cutsave').onclick = async () => { if (!cutRes) return; try { note(await saveOne(P.ids[lbr] + '_cutout.png', cutRes.blob)); } catch (e) { if (e.name !== 'AbortError') note('השמירה נכשלה: ' + esc(e.message)); } };
$('dlo').onclick = async () => { const r = lbr; try { note('מוריד את הסריקה המקורית…'); const b = await origOf(r); note(await saveOne(P.ids[r] + '.jpg', b)); } catch (e) { if (e.name !== 'AbortError') note(esc(e.message)); } };
$('dle').onclick = async () => { if (!enhURL) return; try { const b = await (await fetch(enhURL)).blob(); note(await saveOne(P.ids[lbr] + '_enhanced.jpg', b)); } catch (e) { if (e.name !== 'AbortError') note('השמירה נכשלה: ' + esc(e.message)); } };

// ---------- selected photos: download originals / cutouts ----------
let stop = false;
function job(t) { $('job').hidden = !t; $('jobt').innerHTML = t || ''; }
$('jobstop').onclick = () => { stop = true; };
async function batch(kind) {
  const ids = [...sel]; if (!ids.length) { job('לא נבחרו תמונות. סמנו תמונות בתיבה שבפינה שלהן.'); setTimeout(() => job(''), 4000); return; }
  stop = false; let dir = null, zip = null, ok = 0, weak = false; const bad = [];
  try { if (canPickDir) dir = await ensureDir(); else zip = await loadZip(); } catch (e) { if (e.name !== 'AbortError') job(esc(e.message)); else job(''); return; }
  for (let k = 0; k < ids.length && !stop; k++) {
    const id = ids[k], head = `${kind === 'cut' ? 'גוזר' : 'מוריד'} ${k + 1} מתוך ${ids.length}`;
    try {
      job(`${head} · מוריד את הסריקה המקורית…`);
      let blob = await fetchOrig(id), name = id + '.jpg';
      if (kind === 'cut') { const c = await cutout(blob, null, t => job(`${head} · ${t}`)); blob = c.blob; name = id + '_cutout.png'; if (c.label !== 'BiRefNet, בכלי שבמחשב') weak = true; }
      if (dir) await writeTo(dir, name, blob); else zip.file(name, blob);
      ok++;
    } catch (e) { bad.push(id); }
  }
  let where = dir ? `בתיקייה "${esc(dir.name)}"` : '';
  if (zip && ok) { job('אורז קובץ ZIP…'); const z = await zip.generateAsync({ type: 'blob' }); plainDownload(kind === 'cut' ? 'brenner_cutouts.zip' : 'brenner_originals.zip', z); where = 'בקובץ ZIP בתיקיית ההורדות'; }
  job(`${stop ? 'נעצר. ' : ''}נשמרו ${ok} קבצים ${where}${bad.length ? ` · ${bad.length} לא הצליחו: ${bad.join(', ')}` : ''}${weak ? ' · בחלק מהגזירות אולי נשאר רקע: פתחו את התמונה וסמנו את החפץ' : ''} <button onclick="job('')">סגירה</button>`);
}
$('dlsel').onclick = () => batch('orig');
$('cutsel').onclick = () => batch('cut');
if (canPickDir) $('pickdir').onclick = async () => { try { await pickDir(); } catch (e) { } }; else $('pickdir').hidden = true;
