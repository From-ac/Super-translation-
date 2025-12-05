Translator Super PoC
====================

This PWA includes:
- OpenCV.js preprocessing (grayscale, bilateral filter, adaptive threshold, deskew) for improved OCR accuracy
- Tesseract.js OCR (eng + jpn)
- pdf.js for PDF rendering and page extraction with preview and navigation
- transformers.js attempt for offline translation; falls back to online API (LibreTranslate) if not available
- Improved live camera OCR loop (captures frames, preprocesses, OCRs, translates)

How to run:
1. Serve this directory with a static server (python -m http.server 8000) and open on iPad Safari
2. Allow camera permission when using live OCR
3. For offline translation, transformers.js may download models which can be large

