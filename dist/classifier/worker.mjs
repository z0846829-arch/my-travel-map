import { initializeRecognition } from './recognize.mjs';

let modelPromise;
let queue = Promise.resolve();
const asset = (name) => new URL(name, import.meta.url);

function loadRecognition() {
  if (!modelPromise) {
    modelPromise = fetch(asset('prompts.json'))
      .then(response => {
        if (!response.ok) throw new Error('Classification prompts unavailable');
        return response.json();
      })
      .then(prompts => initializeRecognition(asset('model.onnx').href, prompts))
      .catch(error => {
        modelPromise = undefined;
        throw error;
      });
  }
  return modelPromise;
}

self.onmessage = ({ data: { id, blob } }) => {
  queue = queue.then(async () => {
    try {
      const recognize = await loadRecognition();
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
