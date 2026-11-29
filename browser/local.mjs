// Stems on this device: the pinned plan and seam from `SplitSession`, with
// HTDemucs (the `stemsplits-wasm` package) in a pool of workers.
//
// Segments go to the workers in plan order and come back in any order;
// `session.accept_samples` takes them in plan order, as `splitSegments`
// takes the cloud's responses.

/// True when this JS engine validates WebAssembly relaxed-SIMD (`f32x4.relaxed_madd`).
/// Supported by Chrome/Edge 114+, Firefox 128+, and Node 20+; returns false on
/// engines that only support baseline `simd128` (such as Safari/WebKit).
const RELAXED_SIMD_PROBE = new Uint8Array([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    0x01, 0x08, 0x01, 0x60, 0x03, 0x7b, 0x7b, 0x7b, 0x01, 0x7b,
    0x03, 0x02, 0x01, 0x00,
    0x0a, 0x0d, 0x01, 0x0b, 0x00,
    0x20, 0x00, 0x20, 0x01, 0x20, 0x02,
    0xfd, 0x85, 0x02,
    0x0b,
]);

export function supportsRelaxedSimd() {
    return typeof WebAssembly !== 'undefined' && WebAssembly.validate(RELAXED_SIMD_PROBE);
}

/// Workers for this device. Each worker holds about 240 MiB of WASM memory,
/// and more than four workers gave no more speed in a test on an 8-core Mac.
export function poolSize(nav = globalThis.navigator) {
    const touchMac = nav?.maxTouchPoints > 1 && /Macintosh/.test(nav?.userAgent || '');
    if (/Android|iPhone|iPad|Mobi/i.test(nav?.userAgent || '') || touchMac) return 1;
    const cores = nav?.hardwareConcurrency || 2;
    const byMemory = nav?.deviceMemory ? Math.max(1, Math.floor(nav.deviceMemory / 2)) : 4;
    return Math.max(1, Math.min(4, Math.floor(cores / 2), byMemory));
}

const hex = buffer => Array.from(new Uint8Array(buffer), byte => byte.toString(16).padStart(2, '0')).join('');

/// The bundle manifest and weight blob under `base`, with the blob's
/// digest checked against the manifest. Caching the blob is the host's work:
/// in BITNEEDLE the service worker keeps everything under `/wasm/`.
export async function loadModel(base, { signal, onProgress = () => {} } = {}) {
    const response = await fetch(`${base}/bundle.json`, { cache: 'no-cache', signal });
    if (!response.ok) throw new Error('Could not load the stem model.');
    const manifest = await response.text();
    const { file, sha256, byte_length: total } = JSON.parse(manifest).weights;
    const download = await fetch(`${base}/${file}`, { signal });
    if (!download.ok) throw new Error('Could not download the stem model.');
    const reader = download.body.getReader();
    const bytes = new Uint8Array(total);
    let received = 0;
    for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        if (received + value.length > total) throw new Error('The stem model did not download correctly. Try again.');
        bytes.set(value, received);
        received += value.length;
        onProgress({ bytes: received, total });
    }
    const digest = hex(await crypto.subtle.digest('SHA-256', bytes.subarray(0, received)));
    if (received !== total || digest !== sha256) throw new Error('The stem model did not download correctly. Try again.');
    return { manifest, weights: bytes.buffer, digest };
}

/// Separates the segments of `session` from segment `from` to the end with
/// `model` on `workers` workers. `onSamples` receives what
/// `session.accept_samples` returns, the segment index and the model's
/// samples of the segment, in plan order. A split that resumes gives the
/// segments before `from` to the session first (`SplitSession.resume_at`).
/// The workers take `model.weights` as transfers, so a model from
/// `loadModel` serves one split.
export async function splitSegmentsLocal(session, {
    model, workerUrl, moduleUrl, wasmUrl, relaxedWasmUrl = null, workers = poolSize(), signal, onProgress = () => {}, onSamples, from = 0,
}) {
    signal?.throwIfAborted();
    const chosenWasmUrl = relaxedWasmUrl && supportsRelaxedSimd() ? relaxedWasmUrl : wasmUrl;
    const count = session.count();
    const stage = Array.from({ length: count }, (_, index) => index < from ? 'assembled' : 'queued');
    const report = () => {
        let fraction = 0, received = 0, assembled = 0, processing = 0;
        for (const item of stage) {
            if (item === 'assembled') { fraction += 1; received++; assembled++; }
            else if (item === 'received') { fraction += 0.95; received++; }
            else if (item === 'processing') processing++;
        }
        onProgress({ fraction: fraction / count, received, assembled, count, processing, workers: pool.length, local: true });
    };
    const pool = [];
    const results = new Map();
    let failure = null, wake = () => {};
    const fail = error => { failure ??= error; wake(); };
    const abort = () => fail(signal.reason ?? new DOMException('Stem splitting cancelled', 'AbortError'));
    signal?.addEventListener('abort', abort, { once: true });
    let next = from;
    const dispatch = worker => {
        if (failure || next >= count) return;
        const index = next++;
        const samples = session.segment(index);
        stage[index] = 'processing'; report();
        worker.postMessage({ index, samples }, [samples.buffer]);
    };
    try {
        const size = Math.max(1, Math.min(count - from, workers));
        const { manifest, digest } = model;
        let weights = model.weights;
        model = null;
        await Promise.all(Array.from({ length: size }, (_, position) => new Promise((resolve, reject) => {
            const worker = new Worker(workerUrl, { type: 'module' });
            pool.push(worker);
            worker.onerror = event => { const error = new Error(event.message || 'The stem model stopped.'); reject(error); fail(error); };
            worker.onmessage = ({ data }) => {
                if (data.error) { const error = new Error(data.error); reject(error); fail(error); }
                else if (data.ready) resolve();
                else {
                    results.set(data.index, data.samples);
                    stage[data.index] = 'received'; report();
                    dispatch(worker); wake();
                }
            };
            // Each worker takes its own buffer as a transfer: WebKit keeps the
            // memory of workers that were sent structured clones of one
            // buffer, with their WASM memory, after the workers end. The last
            // worker takes the model's own buffer, so a phone makes no copy.
            const buffer = position === size - 1 ? weights : weights.slice(0);
            worker.postMessage({ init: { moduleUrl, wasmUrl: chosenWasmUrl, manifest, weights: buffer, digest } }, [buffer]);
        })));
        weights = null;
        report();
        for (const worker of pool) dispatch(worker);
        for (let index = from; index < count; index++) {
            while (!results.has(index)) {
                if (failure) throw failure;
                await new Promise(resolve => { wake = resolve; });
            }
            if (failure) throw failure;
            const samples = results.get(index);
            results.delete(index);
            await onSamples(session.accept_samples(index, samples), index, samples);
            stage[index] = 'assembled'; report();
        }
    } finally {
        signal?.removeEventListener('abort', abort);
        for (const worker of pool) worker.terminate();
    }
}
