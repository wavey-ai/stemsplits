import assert from 'node:assert/strict';
import test from 'node:test';
import { splitSegmentsLocal, supportsRelaxedSimd } from './local.mjs';

/// A model worker that answers at once. `postMessage` transfers what the
/// page transfers, so a transferred buffer is detached as in a browser.
class FakeWorker {
    static posts = [];
    postMessage(data, transfer = []) {
        const copy = structuredClone(data, { transfer });
        FakeWorker.posts.push({ data: copy, transfer: transfer.length });
        const reply = copy.init ? { ready: true } : { index: copy.index, samples: copy.samples };
        queueMicrotask(() => this.onmessage({ data: reply }));
    }
    terminate() {}
}

test('Each worker takes its own weights buffer as a transfer', async () => {
    globalThis.Worker = FakeWorker;
    FakeWorker.posts = [];
    const weights = new Uint8Array([1, 2, 3, 4]).buffer;
    const session = {
        count: () => 5,
        segment: index => new Float32Array([index, index]),
        accept_samples: (index, samples) => samples,
    };
    const received = [];
    await splitSegmentsLocal(session, {
        model: { manifest: '{}', weights, digest: 'digest' },
        workerUrl: 'model.worker.mjs', moduleUrl: 'module.js', wasmUrl: 'module.wasm',
        workers: 3,
        onSamples: samples => received.push(samples[0]),
    });
    const inits = FakeWorker.posts.filter(post => post.data.init);
    assert.equal(inits.length, 3);
    for (const { data, transfer } of inits) {
        assert.equal(transfer, 1);
        assert.deepEqual([...new Uint8Array(data.init.weights)], [1, 2, 3, 4]);
    }
    // The last worker took the model's own buffer.
    assert.equal(weights.byteLength, 0);
    assert.deepEqual(received, [0, 1, 2, 3, 4]);
});

test('A split from a later segment separates only the segments from there', async () => {
    globalThis.Worker = FakeWorker;
    FakeWorker.posts = [];
    const session = {
        count: () => 5,
        segment: index => new Float32Array([index, index]),
        accept_samples: (index, samples) => samples.map(sample => sample * 10),
    };
    const received = [];
    await splitSegmentsLocal(session, {
        model: { manifest: '{}', weights: new ArrayBuffer(4), digest: 'digest' },
        workerUrl: 'model.worker.mjs', moduleUrl: 'module.js', wasmUrl: 'module.wasm',
        workers: 2, from: 3,
        onSamples: (output, index, samples) => received.push([index, output[0], samples[0]]),
    });
    assert.deepEqual(FakeWorker.posts.filter(post => !post.data.init).map(post => post.data.index), [3, 4]);
    assert.deepEqual(received, [[3, 30, 3], [4, 40, 4]]);
});

test('Uses relaxedWasmUrl when relaxed-simd is supported', async () => {
    globalThis.Worker = FakeWorker;
    FakeWorker.posts = [];
    const session = {
        count: () => 1,
        segment: index => new Float32Array([index, index]),
        accept_samples: (index, samples) => samples,
    };
    await splitSegmentsLocal(session, {
        model: { manifest: '{}', weights: new ArrayBuffer(4), digest: 'digest' },
        workerUrl: 'model.worker.mjs', moduleUrl: 'module.js',
        wasmUrl: 'simd128.wasm', relaxedWasmUrl: 'relaxed.wasm',
        workers: 1,
        onSamples: () => {},
    });
    const init = FakeWorker.posts.find(post => post.data.init);
    assert.equal(init.data.init.wasmUrl, supportsRelaxedSimd() ? 'relaxed.wasm' : 'simd128.wasm');
});
