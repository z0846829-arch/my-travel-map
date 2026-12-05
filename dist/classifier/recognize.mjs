import * as ort from './ort.wasm.min.mjs';

const size = 224;
const mean = [0.48145466, 0.4578275, 0.40821073];
const std = [0.26862954, 0.26130258, 0.27577711];

export function imageTensor(rgba) {
  const area = size * size;
  const pixels = new Float32Array(area * 3);
  for (let index = 0; index < area; index++) {
    for (let channel = 0; channel < 3; channel++) {
      pixels[index + channel * area] = (rgba[index * 4 + channel] / 255 - mean[channel]) / std[channel];
    }
  }
  return new ort.Tensor('float32', pixels, [1, 3, size, size]);
}

export async function initializeRecognition(weights, prompts, wasmBinary) {
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = new URL('./', import.meta.url).href;
  if (wasmBinary) ort.env.wasm.wasmBinary = wasmBinary;
  const session = await ort.InferenceSession.create(weights, { executionProviders: ['wasm'] });
  const dimensions = [prompts.tags.length, prompts.length];
  const textInputs = {
    input_ids: new ort.Tensor('int64', BigInt64Array.from(prompts.ids, value => BigInt(value)), dimensions),
    attention_mask: new ort.Tensor('int64', BigInt64Array.from(prompts.mask, value => BigInt(value)), dimensions)
  };
  return async (rgba) => {
    const result = await session.run({ ...textInputs, pixel_values: imageTensor(rgba) });
    const bestByKind = new Map();
    for (const [index, [category, scene]] of prompts.tags.entries()) {
      const score = result.logits_per_image.data[index];
      if (!bestByKind.has(category) || score > bestByKind.get(category).score) {
        bestByKind.set(category, { category, scene, score });
      }
    }
    const [first, second] = [...bestByKind.values()].sort((a, b) => b.score - a.score);
    if (!first || !Number.isFinite(first.score) || first.score - second.score < 0.45) {
      return { category: 'unclassified', scene: '' };
    }
    return { category: first.category, scene: first.scene };
  };
}
