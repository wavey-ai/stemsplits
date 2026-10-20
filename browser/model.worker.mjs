// One HTDemucs model for `splitSegmentsLocal`. The first message builds the
// model; each later message is one segment, planar left then right.
let separator;

self.onmessage = async ({ data }) => {
    try {
        if (data.init) {
            const { moduleUrl, wasmUrl, manifest, digest } = data.init;
            const module = await import(moduleUrl);
            await module.default({ module_or_path: wasmUrl });
            const weights = data.init.weights;
            data.init.weights = null;
            separator = new module.Separator(manifest, new Uint8Array(weights), digest);
            // The model holds its own weights now. Detaching the buffer frees
            // it at once instead of at a later garbage collection.
            weights.transfer?.(0);
            self.postMessage({ ready: true });
            return;
        }
        const half = data.samples.length / 2;
        const samples = separator.separate(data.samples.subarray(0, half), data.samples.subarray(half));
        self.postMessage({ index: data.index, samples }, [samples.buffer]);
    } catch (error) {
        self.postMessage({ error: error?.message || String(error) });
    }
};
