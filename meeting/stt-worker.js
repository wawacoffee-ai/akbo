// 녹음 파일 받아쓰기: 패드 안에서 Whisper 모델을 돌린다 (인터넷으로는 모델만 처음 한 번 받음)
import { pipeline, env } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2';

env.allowLocalModels = false;
env.useBrowserCache = true;

let asr = null, loadedModel = null, device = null;

async function gpuInfo() {
  try {
    const a = navigator.gpu && await navigator.gpu.requestAdapter();
    return a ? { ok: true, f16: a.features.has('shader-f16') } : { ok: false };
  } catch (e) { return { ok: false }; }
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
  const g = await gpuInfo();
  // 큰 모델(small)의 fp32 인코더는 350MB 한 파일이라 iPad에서 내려받다 멈춤 → small은 fp16일 때만 그래픽 가속
  const small = /small/.test(model);
  if (g.ok && (!small || g.f16)) tries.push({ device: 'webgpu', dtype: { encoder_model: small ? 'fp16' : 'fp32', decoder_model_merged: 'q4' } });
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
