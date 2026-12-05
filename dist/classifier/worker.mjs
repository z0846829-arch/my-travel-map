import { initializeRecognition } from './recognize.mjs';

let modelPromise;
let queue = Promise.resolve();
const asset = (name) => new URL(name, import.meta.url);

async function downloadModel(onProgress) {
  const response = await fetch(asset('model.onnx'));
  if (!response.ok) throw new Error(`Photo model download failed (${response.status})`);
  if (!response.body) return new Uint8Array(await response.arrayBuffer());
  const reader = response.body.getReader();
  const length = Number(response.headers.get('Content-Length'));
  const total = response.headers.has('Content-Encoding') ? 0 : length;
  const chunks = [];
  let loaded = 0;
  let lastUpdate = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.byteLength;
    const now = performance.now();
    if (now - lastUpdate < 250 && loaded !== total) continue;
    onProgress({ phase: 'download', loaded, total });
    lastUpdate = now;
  }
  return new Uint8Array(await new Blob(chunks).arrayBuffer());
}

async function downloadRuntime() {
  const response = await fetch(asset('ort-wasm-simd-threaded.wasm'));
  if (!response.ok) throw new Error(`Photo runtime download failed (${response.status})`);
  return new Uint8Array(await response.arrayBuffer());
}

function loadRecognition(onProgress) {
  if (!modelPromise) {
    onProgress({ phase: 'download', loaded: 0, total: 0 });
    const prompts = fetch(asset('prompts.json')).then(response => {
      if (!response.ok) throw new Error('Classification prompts unavailable');
      return response.json();
    });
    modelPromise = Promise.all([downloadModel(onProgress), prompts, downloadRuntime()])
      .then(([model, labels, wasm]) => {
        onProgress({ phase: 'initialize' });
        return initializeRecognition(model, labels, wasm);
      })
      .catch(error => {
        modelPromise = undefined;
        throw error;
      });
  }
  return modelPromise;
}

self.onmessage = ({ data: { id, blob, reportProgress } }) => {
  queue = queue.then(async () => {
    try {
      const onProgress = progress => {
        if (reportProgress) self.postMessage({ id, progress });
      };
      const recognize = await loadRecognition(onProgress);
      onProgress({ phase: 'recognize' });
      const bitmap = await createImageBitmap(blob);
      let rgba;
      try {
        const canvas = new OffscreenCanvas(224, 224);
        const context = canvas.getContext('2d', { willReadFrequently: true });
        const side = Math.min(bitmap.width, bitmap.height);
        context.imageSmoothingQuality = 'high';
        context.fillStyle = 'white';
        context.fillRect(0, 0, 224, 224);
        context.drawImage(bitmap, (bitmap.width - side) / 2, (bitmap.height - side) / 2,
          side, side, 0, 0, 224, 224);
        rgba = context.getImageData(0, 0, 224, 224).data;
      } finally {
        bitmap.close();
      }
      self.postMessage({ id, ...await recognize(rgba) });
    } catch (error) {
      self.postMessage({ id, error: error.message || 'Photo recognition failed' });
    }
  });
};
