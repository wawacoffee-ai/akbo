// 녹음 파일 받아쓰기: 패드 안에서 Whisper 모델을 돌린다 (인터넷으로는 모델만 처음 한 번 받음)
import { pipeline, env } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2';

env.allowLocalModels = false;
env.useBrowserCache = true;

let asr = null, loadedModel = null, device = null;

async function hasWebGPU() {
  try { return !!(navigator.gpu && await navigator.gpu.requestAdapter()); } catch (e) { return false; }
}

async function load(model) {
  if (asr && loadedModel === model) return device;
  asr = null;
  const files = {};
  const progress_callback = p => {
    if (p.status === 'progress' && p.file) {
      files[p.file] = { loaded: p.loaded || 0, total: p.total || 0 };
      let l = 0, t = 0; for (const k in files) { l += files[k].loaded; t += files[k].total; }
      postMessage({ type: 'download', loaded: l, total: t });
    }
  };
  const tries = [];
  if (await hasWebGPU()) tries.push({ device: 'webgpu', dtype: { encoder_model: 'fp32', decoder_model_merged: 'q4' } });
  tries.push({ device: 'wasm', dtype: 'q8' });
  let lastErr = null;
  for (const t of tries) {
    try {
      asr = await pipeline('automatic-speech-recognition', model, { ...t, progress_callback });
      loadedModel = model; device = t.device;
      return device;
    } catch (e) { lastErr = e; asr = null; }
  }
  throw lastErr || new Error('모델을 불러오지 못했습니다');
}

onmessage = async e => {
  const d = e.data;
  try {
    if (d.type === 'load') {
      const dev = await load(d.model);
      postMessage({ type: 'ready', device: dev });
    } else if (d.type === 'run') {
      const out = await asr(d.audio, { language: 'korean', task: 'transcribe' });
      postMessage({ type: 'text', id: d.id, text: (out && out.text || '').trim() });
    }
  } catch (err) {
    postMessage({ type: 'error', id: d.id, message: String(err && err.message || err) });
  }
};
