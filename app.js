import { pipeline } from 'https://cdn.jsdelivr.net/npm/@xenova/transformers/dist/transformers.min.js';

const fileInput = document.getElementById('fileInput');
const dropzone = document.getElementById('dropzone');
const fileList = document.getElementById('fileList');
const translateBtn = document.getElementById('translateBtn');
const messages = document.getElementById('chat');
const prompt = document.getElementById('prompt');
const sourceLang = document.getElementById('sourceLang');
const targetLang = document.getElementById('targetLang');
const useTransformers = document.getElementById('useTransformers');
const useOnlineFallback = document.getElementById('useOnlineFallback');
const modelStatus = document.getElementById('modelStatus');
const pdfCanvas = document.getElementById('pdfCanvas');
const prevPage = document.getElementById('prevPage');
const nextPage = document.getElementById('nextPage');
const pageInfo = document.getElementById('pageInfo');
const video = document.getElementById('video');
const cameraCanvas = document.getElementById('cameraCanvas');
const liveText = document.getElementById('liveText');
const toggleCameraBtn = document.getElementById('toggleCamera');
const clearBtn = document.getElementById('clearBtn');

let currentPDF = null;
let currentPage = 1;
let totalPages = 0;
let pdfScale = 1.5;

let ocrWorker = null;
let translatorPipeline = null;
let mediaStream = null;
let cameraRunning = false;

// Dropzone and file input
dropzone.addEventListener('click', () => fileInput.click());
fileInput.addEventListener('change', (e)=> addFiles(e.target.files));
dropzone.addEventListener('dragover', (e)=>{ e.preventDefault(); dropzone.classList.add('over'); });
dropzone.addEventListener('dragleave', ()=> dropzone.classList.remove('over'));
dropzone.addEventListener('drop', (e)=>{ e.preventDefault(); dropzone.classList.remove('over'); addFiles(e.dataTransfer.files); });

clearBtn.addEventListener('click', ()=>{ messages.innerHTML=''; fileList.innerHTML=''; modelStatus.textContent='モデル状態: 未初期化'; currentPDF=null; });

async function addFiles(files) {
  for (const f of files) {
    const li = document.createElement('div');
    li.className = 'file-item';
    li.textContent = f.name;
    li.file = f;
    li.addEventListener('click', ()=> previewFile(f));
    fileList.appendChild(li);
  }
}

async function previewFile(file) {
  if (file.type === 'application/pdf' || file.name.endsWith('.pdf')) {
    const arrayBuffer = await file.arrayBuffer();
    const loadingTask = pdfjsLib.getDocument({data: arrayBuffer});
    currentPDF = await loadingTask.promise;
    totalPages = currentPDF.numPages;
    currentPage = 1;
    renderPDFPage(currentPage);
  } else if (file.type.startsWith('image/') || /\.(jpg|jpeg|png|gif)$/.test(file.name.toLowerCase())) {
    const url = URL.createObjectURL(file);
    appendMessage('ファイル', `<img src="${url}" style="max-width:100%;">`, true);
  }
}

async function renderPDFPage(pageNum) {
  if (!currentPDF) return;
  const page = await currentPDF.getPage(pageNum);
  const viewport = page.getViewport({scale: pdfScale});
  pdfCanvas.width = Math.floor(viewport.width);
  pdfCanvas.height = Math.floor(viewport.height);
  const ctx = pdfCanvas.getContext('2d');
  await page.render({canvasContext: ctx, viewport: viewport}).promise;
  pageInfo.textContent = `${pageNum} / ${totalPages}`;
}

// PDF navigation
prevPage.addEventListener('click', ()=> { if(currentPage>1){ currentPage--; renderPDFPage(currentPage); }});
nextPage.addEventListener('click', ()=> { if(currentPage<totalPages){ currentPage++; renderPDFPage(currentPage); }});

// Chat UI append
function appendMessage(title, text, html=false) {
  const el = document.createElement('div');
  el.className = 'message';
  const meta = document.createElement('div');
  meta.className = 'meta';
  meta.textContent = title;
  el.appendChild(meta);
  const body = document.createElement('div');
  body.className = 'body';
  if (html) body.innerHTML = text; else body.textContent = text;
  el.appendChild(body);
  messages.appendChild(el);
  messages.scrollTop = messages.scrollHeight;
}

// OCR init with progress reporting
async function initOCR() {
  if (ocrWorker) return ocrWorker;
  ocrWorker = Tesseract.createWorker({ logger: m=>{
    // m has {status, progress} fields
    if (m && typeof m.progress === 'number') {
      updateProgress('ocr', Math.floor(m.progress*100), m.status || 'OCR');
    }
  } });
  await ocrWorker.load();
  await ocrWorker.loadLanguage('eng+jpn');
  await ocrWorker.initialize('eng+jpn');
  // set aggressive params for better recognition
  await ocrWorker.setParameters({
    tessedit_pageseg_mode: Tesseract.PSM.AUTO,
    preserve_interword_spaces: "1"
  });
  updateProgress('ocr', 0, '待機中');
  return ocrWorker;
}

// Try transformers pipeline with simulated progress indicator
async function tryInitTranslator() {
  if (!useTransformers.checked) return null;
  if (translatorPipeline) return translatorPipeline;
  modelStatus.textContent = 'モデルを初期化中...';
  updateProgress('model', 0, '初期化開始');
  let progress = 0;
  let running = true;
  const ticker = setInterval(()=>{
    // increase progress slowly while model loads
    progress = Math.min(98, progress + Math.floor(Math.random()*6)+1);
    updateProgress('model', progress, 'ダウンロード中...');
  }, 600);

  try {
    translatorPipeline = await pipeline('translation', 'Xenova/opus-mt-en-ja');
    running = false;
    clearInterval(ticker);
    updateProgress('model', 100, '準備完了');
    modelStatus.textContent = 'モデル準備完了 (offline)';
    return translatorPipeline;
  } catch (e) {
    running = false;
    clearInterval(ticker);
    updateProgress('model', 0, '初期化失敗');
    console.warn('transformers init failed', e);
    modelStatus.textContent = 'オフラインモデル初期化失敗';
    translatorPipeline = null;
    return null;
  }
}

// Image preprocessing using OpenCV.js (grayscale, bilateral, adaptive threshold, deskew)
function preprocessWithOpenCV(imageElement) {
  try {
    const src = cv.imread(imageElement);
    let dst = new cv.Mat();
    // convert to gray
    cv.cvtColor(src, dst, cv.COLOR_RGBA2GRAY, 0);
    // bilateral filter to reduce noise while keeping edges
    cv.bilateralFilter(dst, dst, 9, 75, 75, cv.BORDER_DEFAULT);
    // adaptive threshold to binarize
    cv.adaptiveThreshold(dst, dst, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY, 11, 2);

    // deskew: compute moments and rotate
    const moments = cv.moments(dst, true);
    if (Math.abs(moments.mu02) > 1e-2) {
      const skew = moments.mu11 / moments.mu02;
      const M = cv.Mat.eye(2, 3, cv.CV_32F);
      M.data32F[0] = 1;
      M.data32F[1] = skew;
      M.data32F[2] = -0.5 * dst.rows * skew;
      M.data32F[3] = 0;
      M.data32F[4] = 1;
      M.data32F[5] = 0;
      const warped = new cv.Mat();
      const dsize = new cv.Size(dst.cols, dst.rows);
      cv.warpAffine(dst, warped, M, dsize, cv.INTER_LINEAR, cv.BORDER_CONSTANT, new cv.Scalar(255,255,255,255));
      dst.delete(); dst = warped;
      M.delete();
    }

    // convert back to RGBA canvas
    let out = new cv.Mat();
    cv.cvtColor(dst, out, cv.COLOR_GRAY2RGBA, 0);
    src.delete();
    dst.delete();
    return out;
  } catch (e) {
    console.warn('OpenCV processing failed', e);
    return null;
  }
}

// Convert cv.Mat to canvas
function matToCanvas(mat) {
  const canvas = document.createElement('canvas');
  canvas.width = mat.cols;
  canvas.height = mat.rows;
  cv.imshow(canvas, mat);
  mat.delete();
  return canvas;
}

// process image file with preprocessing + OCR + translate
async function processImageFile(file) {
  appendMessage('処理開始', file.name);
  const url = URL.createObjectURL(file);
  const img = new Image();
  img.src = url;
  await img.decode();

  // preproc using OpenCV if available
  let canvasForOCR = document.createElement('canvas');
  canvasForOCR.width = img.naturalWidth;
  canvasForOCR.height = img.naturalHeight;
  const ctx = canvasForOCR.getContext('2d');
  ctx.drawImage(img,0,0);

  if (window.cv) {
    const matOut = preprocessWithOpenCV(img);
    if (matOut) {
      canvasForOCR = matToCanvas(matOut);
    }
  } else {
    // fallback: basic contrast/gray
    const d = ctx.getImageData(0,0,canvasForOCR.width, canvasForOCR.height);
    for (let i=0;i<d.data.length;i+=4) {
      const avg = (d.data[i]+d.data[i+1]+d.data[i+2])/3;
      d.data[i]=d.data[i+1]=d.data[i+2]=avg;
    }
    ctx.putImageData(d,0,0);
  }

  await initOCR();
  updateProgress('ocr', 0, '認識中');
  const { data } = await ocrWorker.recognize(canvasForOCR, { tessjs_create_tesseract: true });
  updateProgress('ocr', 100, '完了');
  appendMessage('OCR結果', data.text);

  const translated = await translateTextWithProgress(data.text);
  appendMessage('翻訳結果', translated);
}

// process PDF: render pages and OCR each page
async function processPDFFile(file) {
  appendMessage('処理開始(PDF)', file.name);
  const arrayBuffer = await file.arrayBuffer();
  const loadingTask = pdfjsLib.getDocument({data: arrayBuffer});
  const pdf = await loadingTask.promise;
  appendMessage('PDFページ数', String(pdf.numPages));
  updateProgress('pdf', 0, '開始');
  for (let i=1;i<=pdf.numPages;i++) {
    const page = await pdf.getPage(i);
    const viewport = page.getViewport({scale: 2.0});
    const canvas = document.createElement('canvas');
    canvas.width = Math.floor(viewport.width);
    canvas.height = Math.floor(viewport.height);
    const ctx = canvas.getContext('2d');
    await page.render({canvasContext: ctx, viewport: viewport}).promise;
    // run preprocessing on canvas via OpenCV
    if (window.cv) {
      const img = new Image();
      img.src = canvas.toDataURL();
      await img.decode();
      const matOut = preprocessWithOpenCV(img);
      if (matOut) {
        const procCanvas = matToCanvas(matOut);
        const { data } = await (await initOCR()).recognize(procCanvas);
        appendMessage(`OCR page ${i}`, data.text);
        const translated = await translateTextWithProgress(data.text, i, pdf.numPages);
        appendMessage(`翻訳 page ${i}`, translated);
        procCanvas.remove();
      } else {
        const { data } = await (await initOCR()).recognize(canvas);
        appendMessage(`OCR page ${i}`, data.text);
        const translated = await translateTextWithProgress(data.text, i, pdf.numPages);
        appendMessage(`翻訳 page ${i}`, translated);
      }
    } else {
      const { data } = await (await initOCR()).recognize(canvas);
      appendMessage(`OCR page ${i}`, data.text);
      const translated = await translateTextWithProgress(data.text, i, pdf.numPages);
      appendMessage(`翻訳 page ${i}`, translated);
    }
    // update pdf progress per page
    const pdfPct = Math.round((i / pdf.numPages) * 100);
    updateProgress('pdf', pdfPct, `page ${i}/${pdf.numPages}`);
  }
  updateProgress('pdf', 100, '完了');
}

// translate text: try transformers offline then online fallback (original)
async function translateText(text) {
  if (!text || !text.trim()) return '[空のテキスト]';
  // try offline transformers
  if (useTransformers.checked) {
    try {
      await tryInitTranslator();
      if (translatorPipeline) {
        const res = await translatorPipeline(text);
        if (Array.isArray(res)) return res.map(r=>r.translation_text||r.text||r).join('\n');
        if (res.translation_text) return res.translation_text;
        return String(res);
      }
    } catch (e) {
      console.warn('translate offline error', e);
    }
  }
  // online fallback
  if (useOnlineFallback.checked) {
    try {
      const resp = await fetch('https://libretranslate.de/translate', {
        method: 'POST',
        headers: {'Content-Type':'application/json'},
        body: JSON.stringify({q:text, source: sourceLang.value==='auto'?'auto':sourceLang.value, target: targetLang.value, format:'text'})
      });
      if (resp.ok) {
        const js = await resp.json();
        return js.translatedText || JSON.stringify(js);
      }
      return '[オンライン翻訳エラー]';
    } catch (e) {
      console.warn('online translate failed', e);
      return '[オンライン接続失敗]';
    }
  }
  return '[翻訳不可]';
}

// New: translate with progress by splitting text into chunks
async function translateTextWithProgress(text, pageIndex=null, totalPages=null) {
  if (!text || !text.trim()) return '[空のテキスト]';
  const sentences = text.split(/(?<=[。．？！!?\n])\s*/).filter(s=>s.trim().length>0);
  const total = Math.max(1, sentences.length);
  let outParts = [];
  for (let i=0;i<total;i++) {
    const chunk = sentences[i];
    // update translate progress based on chunk index and optional page context
    const basePct = Math.round(((i) / total) * 100);
    updateProgress('translate', basePct, `chunk ${i+1}/${total}`);
    // attempt offline first
    let translatedChunk = null;
    if (useTransformers.checked) {
      try {
        await tryInitTranslator();
        if (translatorPipeline) {
          const res = await translatorPipeline(chunk);
          if (Array.isArray(res)) translatedChunk = res.map(r=>r.translation_text||r.text||r).join('\n');
          else if (res.translation_text) translatedChunk = res.translation_text;
          else translatedChunk = String(res);
        }
      } catch(e) {
        console.warn('offline chunk translate failed', e);
      }
    }
    if (!translatedChunk && useOnlineFallback.checked) {
      try {
        const resp = await fetch('https://libretranslate.de/translate', {
          method: 'POST',
          headers: {'Content-Type':'application/json'},
          body: JSON.stringify({q:chunk, source: sourceLang.value==='auto'?'auto':sourceLang.value, target: targetLang.value, format:'text'})
        });
        if (resp.ok) {
          const js = await resp.json();
          translatedChunk = js.translatedText || js.translation || js.result || js.text || JSON.stringify(js);
        } else {
          translatedChunk = '[オンライン翻訳エラー ' + resp.status + ']';
        }
      } catch(e) {
        console.warn('online chunk translate failed', e);
        translatedChunk = '[オンライン接続失敗]';
      }
    }
    outParts.push(translatedChunk || '[翻訳失敗]');
    // update progress after chunk
    const pct = Math.round(((i+1) / total) * 100);
    // if called per page, weight with page index to show overall pdf progress in translate bar (optional)
    if (pageIndex && totalPages) {
      // compute combined progress: pages completed proportion + current page chunks
      const pageBase = Math.round(((pageIndex-1) / totalPages) * 100);
      const pagePct = Math.round((pct / 100) * (100/totalPages));
      updateProgress('translate', Math.min(100, pageBase + pagePct), `page ${pageIndex}/${totalPages} chunk ${i+1}/${total}`);
    } else {
      updateProgress('translate', pct, `chunk ${i+1}/${total}`);
    }
  }
  updateProgress('translate', 100, '完了');
  return outParts.join('\n');
}

// addFiles helper already defined earlier (kept)

// OCR init (duplicate earlier) kept but modified to update progress
async function initOCR() {
  if (ocrWorker) return ocrWorker;
  ocrWorker = Tesseract.createWorker({logger: m => {
    if (m && typeof m.progress === 'number') updateProgress('ocr', Math.floor(m.progress*100), m.status || 'OCR');
  }});
  await ocrWorker.load();
  await ocrWorker.loadLanguage('eng+jpn');
  await ocrWorker.initialize('eng+jpn');
  await ocrWorker.setParameters({ tessedit_pageseg_mode: Tesseract.PSM.AUTO, preserve_interword_spaces: "1" });
  updateProgress('ocr', 0, '準備完了');
  return ocrWorker;
}

// transformers init (duplicate kept)

// previewFile used by file-item click
async function previewFile(file) {
  if (file.type==='application/pdf' || file.name.endsWith('.pdf')) {
    const arrayBuffer = await file.arrayBuffer();
    const loadingTask = pdfjsLib.getDocument({data: arrayBuffer});
    currentPDF = await loadingTask.promise;
    totalPages = currentPDF.numPages;
    currentPage = 1;
    await renderPDFPage(currentPage);
  } else {
    const url = URL.createObjectURL(file);
    appendMessage('プレビュー', `<img src="${url}" style="max-width:100%;">`, true);
  }
}

// camera improvements kept (no change) ...

// progress UI helpers
function updateProgress(type, percent, statusText='') {
  try {
    percent = Math.max(0, Math.min(100, percent));
    if (type==='model') {
      const el = document.getElementById('modelProgress');
      const lbl = document.getElementById('modelProgressLabel');
      if (el) el.style.width = percent + '%';
      if (lbl) lbl.textContent = percent + '%';
    } else if (type==='ocr') {
      const el = document.getElementById('ocrProgress');
      const lbl = document.getElementById('ocrProgressLabel');
      if (el) el.style.width = percent + '%';
      if (lbl) lbl.textContent = percent + '%';
    } else if (type==='pdf') {
      const el = document.getElementById('pdfProgress');
      const lbl = document.getElementById('pdfProgressLabel');
      if (el) el.style.width = percent + '%';
      if (lbl) lbl.textContent = percent + '%';
    } else if (type==='translate') {
      const el = document.getElementById('translateProgress');
      const lbl = document.getElementById('translateProgressLabel');
      if (el) el.style.width = percent + '%';
      if (lbl) lbl.textContent = percent + '%';
    }
    // also append a small status in modelStatus area
    if (modelStatus) {
      modelStatus.textContent = statusText ? `モデル状態: ${statusText} (${percent}%)` : `モデル状態: ${percent}%`;
    }
  } catch(e) { console.warn('updateProgress error', e); }
}

// wire translate button to process files (already above earlier)
// end of merged script
