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

// OCR init
async function initOCR() {
  if (ocrWorker) return ocrWorker;
  ocrWorker = Tesseract.createWorker({ logger: m=>{} });
  await ocrWorker.load();
  await ocrWorker.loadLanguage('eng+jpn');
  await ocrWorker.initialize('eng+jpn');
  // set aggressive params for better recognition
  await ocrWorker.setParameters({
    tessedit_pageseg_mode: Tesseract.PSM.AUTO,
    preserve_interword_spaces: "1"
  });
  return ocrWorker;
}

// Try transformers pipeline
async function tryInitTranslator() {
  if (!useTransformers.checked) return null;
  if (translatorPipeline) return translatorPipeline;
  modelStatus.textContent = 'モデルを初期化中...';
  try {
    translatorPipeline = await pipeline('translation', 'Xenova/opus-mt-en-ja');
    modelStatus.textContent = 'モデル準備完了 (offline)';
    return translatorPipeline;
  } catch (e) {
    console.warn('transformers init', e);
    modelStatus.textContent = 'オフラインモデル初期化失敗。オンラインフォールバック可';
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
  const { data } = await ocrWorker.recognize(canvasForOCR);
  appendMessage('OCR結果', data.text);

  const translated = await translateText(data.text);
  appendMessage('翻訳結果', translated);
}

// process PDF: render pages and OCR each page
async function processPDFFile(file) {
  appendMessage('処理開始(PDF)', file.name);
  const arrayBuffer = await file.arrayBuffer();
  const loadingTask = pdfjsLib.getDocument({data: arrayBuffer});
  const pdf = await loadingTask.promise;
  appendMessage('PDFページ数', String(pdf.numPages));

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
        const translated = await translateText(data.text);
        appendMessage(`翻訳 page ${i}`, translated);
        procCanvas.remove();
      } else {
        const { data } = await (await initOCR()).recognize(canvas);
        appendMessage(`OCR page ${i}`, data.text);
        const translated = await translateText(data.text);
        appendMessage(`翻訳 page ${i}`, translated);
      }
    } else {
      const { data } = await (await initOCR()).recognize(canvas);
      appendMessage(`OCR page ${i}`, data.text);
      const translated = await translateText(data.text);
      appendMessage(`翻訳 page ${i}`, translated);
    }
  }
}

// translate text: try transformers offline then online fallback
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

// init event: translate button triggers processing of all files
translateBtn.addEventListener('click', async ()=>{
  const items = Array.from(fileList.querySelectorAll('.file-item')).map(n=>n.file);
  if (items.length===0) { appendMessage('注意','ファイルが選択されていません'); return; }
  await initOCR();
  await tryInitTranslator();
  for (const f of items) {
    if (f.type==='application/pdf' || f.name.endsWith('.pdf')) await processPDFFile(f);
    else if (f.type.startsWith('image/') || /\.(jpg|jpeg|png|gif)$/i.test(f.name)) await processImageFile(f);
    else appendMessage('Unsupported', f.name);
  }
});

// add file to list by clicking addFiles callers
function addFiles(files) { for (const f of files) { const el = document.createElement('div'); el.className='file-item'; el.textContent=f.name; el.file=f; el.addEventListener('click', ()=> previewFile(f)); fileList.appendChild(el);} }

// OCR init
async function initOCR() {
  if (ocrWorker) return ocrWorker;
  ocrWorker = Tesseract.createWorker({logger: m => {}});
  await ocrWorker.load();
  await ocrWorker.loadLanguage('eng+jpn');
  await ocrWorker.initialize('eng+jpn');
  await ocrWorker.setParameters({ tessedit_pageseg_mode: Tesseract.PSM.AUTO, preserve_interword_spaces: "1" });
  return ocrWorker;
}

// transformers init
async function tryInitTranslator() {
  if (!useTransformers.checked) return null;
  if (translatorPipeline) return translatorPipeline;
  modelStatus.textContent='モデルを初期化中...';
  try {
    translatorPipeline = await pipeline('translation','Xenova/opus-mt-en-ja');
    modelStatus.textContent='モデル準備完了 (offline)';
    return translatorPipeline;
  } catch (e) {
    console.warn('transformers init failed', e);
    modelStatus.textContent='オフラインモデル初期化失敗';
    translatorPipeline = null;
    return null;
  }
}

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

// camera improvements
toggleCameraBtn.addEventListener('click', async ()=>{
  if (!cameraRunning) {
    try {
      mediaStream = await navigator.mediaDevices.getUserMedia({video:{facingMode:'environment'}, audio:false});
      video.srcObject = mediaStream;
      cameraRunning = true;
      toggleCameraBtn.textContent='カメラ停止';
      runCameraLoop();
    } catch (e) {
      alert('カメラにアクセスできません: '+e.message);
    }
  } else {
    if (mediaStream) mediaStream.getTracks().forEach(t=>t.stop());
    video.srcObject = null;
    cameraRunning = false;
    toggleCameraBtn.textContent='カメラ翻訳';
  }
});

let cameraLoop=false;
async function runCameraLoop() {
  if (cameraLoop) return;
  cameraLoop = true;
  await initOCR();
  await tryInitTranslator();
  cameraCanvas.width = 640;
  cameraCanvas.height = 480;
  const ctx = cameraCanvas.getContext('2d');
  while (cameraRunning) {
    try {
      if (video.readyState>=2) {
        ctx.drawImage(video,0,0,cameraCanvas.width,cameraCanvas.height);
        const img = new Image();
        img.src = cameraCanvas.toDataURL('image/png');
        await img.decode();
        let procMat = null;
        if (window.cv) {
          procMat = preprocessWithOpenCV(img);
          if (procMat) {
            const tempCan = matToCanvas(procMat);
            const { data } = await ocrWorker.recognize(tempCan);
            tempCan.remove();
            if (data && data.text.trim()) {
              liveText.textContent = data.text.trim();
              const trans = await translateText(data.text);
              appendMessage('カメラOCR', data.text);
              appendMessage('カメラ翻訳', trans);
            }
          }
        } else {
          const { data } = await ocrWorker.recognize(cameraCanvas);
          if (data && data.text.trim()) {
            liveText.textContent = data.text.trim();
            const trans = await translateText(data.text);
            appendMessage('カメラOCR', data.text);
            appendMessage('カメラ翻訳', trans);
          }
        }
      }
    } catch (e) { console.warn('cameraLoop', e); }
    await new Promise(r=>setTimeout(r, 1200));
  }
  cameraLoop = false;
}

// PDF render helper already above: renderPDFPage uses currentPDF/currentPage
async function renderPDFPage(pageNum) {
  if (!currentPDF) return;
  const page = await currentPDF.getPage(pageNum);
  const viewport = page.getViewport({scale: pdfScale});
  const ctx = pdfCanvas.getContext('2d');
  pdfCanvas.width = Math.floor(viewport.width);
  pdfCanvas.height = Math.floor(viewport.height);
  await page.render({canvasContext: ctx, viewport: viewport}).promise;
  pageInfo.textContent = `${pageNum} / ${totalPages}`;
}
