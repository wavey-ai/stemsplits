//! The HTDemucs weight bundle: what `tools/reference/export.py` writes and
//! what the Rust runtime reads.
//!
//! A bundle is a JSON manifest plus one flat little-endian weight blob. There
//! is no ONNX and no PyTorch in the shipping path; PyTorch is only the oracle
//! that produced this bundle. The manifest names every tensor, so the runtime
//! can address weights by the same names the reference uses
//! (`encoder.0.conv.weight`), which keeps a layer port honest.

use std::borrow::Cow;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use serde::Deserialize;
use sha2::{Digest, Sha256};

/// One tensor's place in the weight blob.
#[derive(Clone, Debug, Deserialize)]
pub struct TensorMeta {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: String,
    pub offset: usize,
    pub count: usize,
}

#[derive(Clone, Debug, Deserialize)]
pub struct WeightsMeta {
    pub file: String,
    pub dtype: String,
    pub byte_length: usize,
    pub sha256: String,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Bundle {
    pub format: String,
    pub version: u32,
    pub model: String,
    pub checkpoint: String,
    pub config: serde_json::Value,
    pub weights: WeightsMeta,
    pub tensors: Vec<TensorMeta>,
}

impl Bundle {
    pub fn from_json(text: &str) -> Result<Self> {
        let bundle: Bundle = serde_json::from_str(text).context("bundle.json is not valid")?;
        if bundle.format != "stemsplits-bundle" {
            bail!("not a stemsplits bundle: {}", bundle.format);
        }
        if bundle.version != 1 {
            bail!("unsupported bundle version {}", bundle.version);
        }
        if !matches!(bundle.weights.dtype.as_str(), "f32" | "f16") {
            bail!("unsupported weight dtype {}", bundle.weights.dtype);
        }
        Ok(bundle)
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorMeta> {
        self.tensors.iter().find(|tensor| tensor.name == name)
    }
}

/// `read(offset, out)` copies a blob's bytes from `offset` into `out`.
type Read = dyn Fn(usize, &mut [u8]);

/// Where a bundle's weight blob is.
enum Blob {
    /// The blob in memory.
    Bytes(Vec<u8>),
    /// A reader of the blob.
    Reader(Box<Read>),
}

/// A bundle's manifest and its weight blob. `tensor` gives each tensor as
/// f32: an f16 blob widens one tensor at a time, so the f32 weights exist
/// only in the model that takes them.
pub struct Weights {
    bundle: Bundle,
    directory: PathBuf,
    blob: Blob,
    index: HashMap<String, usize>,
}

impl Weights {
    /// Reads and verifies a bundle directory. Verification is not optional:
    /// a bundle that does not match its own digest is a porting fault, not a
    /// runtime condition.
    pub fn open(directory: &Path) -> Result<Self> {
        let manifest = std::fs::read_to_string(directory.join("bundle.json"))
            .with_context(|| format!("read {}", directory.join("bundle.json").display()))?;
        let bundle = Bundle::from_json(&manifest)?;
        let path = directory.join(&bundle.weights.file);
        let bytes = std::fs::read(&path).with_context(|| format!("read {}", path.display()))?;
        let digest = sha256_hex(&bytes);
        let length = bytes.len();
        Self::from_parts(
            bundle,
            directory.to_path_buf(),
            length,
            Blob::Bytes(bytes),
            &digest,
        )
    }

    /// Verifies a manifest and its weight blob held in memory. `digest` is
    /// the blob's SHA-256 in hex: a browser computes it with WebCrypto, which
    /// is faster than hashing in WASM.
    pub fn from_bytes(manifest: &str, bytes: Vec<u8>, digest: &str) -> Result<Self> {
        let length = bytes.len();
        Self::from_parts(
            Bundle::from_json(manifest)?,
            PathBuf::new(),
            length,
            Blob::Bytes(bytes),
            digest,
        )
    }

    /// Verifies a manifest and a weight blob of `length` bytes that `read`
    /// copies from: `read(offset, out)` fills `out` with the blob's bytes from
    /// `offset`. `digest` is the blob's SHA-256 in hex. A browser keeps the
    /// blob in JavaScript memory, and each tensor is copied when the model
    /// asks for it.
    pub fn from_reader(
        manifest: &str,
        length: usize,
        digest: &str,
        read: impl Fn(usize, &mut [u8]) + 'static,
    ) -> Result<Self> {
        Self::from_parts(
            Bundle::from_json(manifest)?,
            PathBuf::new(),
            length,
            Blob::Reader(Box::new(read)),
            digest,
        )
    }

    fn from_parts(
        bundle: Bundle,
        directory: PathBuf,
        length: usize,
        blob: Blob,
        digest: &str,
    ) -> Result<Self> {
        if length != bundle.weights.byte_length {
            bail!(
                "weight blob is {length} bytes, manifest says {}",
                bundle.weights.byte_length
            );
        }
        if digest != bundle.weights.sha256 {
            bail!("weight blob sha256 {digest} does not match the manifest");
        }
        let size = element_size(&bundle);
        for tensor in &bundle.tensors {
            let end = tensor
                .count
                .checked_mul(size)
                .and_then(|bytes| bytes.checked_add(tensor.offset));
            if end.is_none_or(|end| end > length) || tensor.offset % size != 0 {
                bail!("tensor {} is outside the weight blob", tensor.name);
            }
        }
        let index = bundle
            .tensors
            .iter()
            .enumerate()
            .map(|(position, tensor)| (tensor.name.clone(), position))
            .collect();
        Ok(Self {
            bundle,
            directory,
            blob,
            index,
        })
    }

    /// The manifest, which describes the blob as it is stored.
    pub fn bundle(&self) -> &Bundle {
        &self.bundle
    }

    pub fn directory(&self) -> &Path {
        &self.directory
    }

    /// A tensor's weights by the reference's own name, as f32. An f16 value
    /// widens to the f32 of the same value.
    pub fn tensor(&self, name: &str) -> Option<Tensor<'_>> {
        let meta = &self.bundle.tensors[*self.index.get(name)?];
        let size = element_size(&self.bundle);
        let range = meta.offset..meta.offset + meta.count * size;
        let data = match &self.blob {
            Blob::Bytes(bytes) => decode(&bytes[range], size),
            Blob::Reader(read) => {
                let mut bytes = vec![0u8; range.len()];
                read(range.start, &mut bytes);
                Cow::Owned(decode(&bytes, size).into_owned())
            }
        };
        Some(Tensor {
            shape: meta.shape.clone(),
            data,
        })
    }

    /// A tensor's f16 values as the blob stores them, as bits, when the blob
    /// is f16.
    pub fn tensor_f16(&self, name: &str) -> Option<Vec<u16>> {
        if element_size(&self.bundle) != 2 {
            return None;
        }
        let meta = &self.bundle.tensors[*self.index.get(name)?];
        let range = meta.offset..meta.offset + meta.count * 2;
        let bits = |bytes: &[u8]| -> Vec<u16> {
            bytes
                .chunks_exact(2)
                .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
                .collect()
        };
        Some(match &self.blob {
            Blob::Bytes(bytes) => bits(&bytes[range]),
            Blob::Reader(read) => {
                let mut bytes = vec![0u8; range.len()];
                read(range.start, &mut bytes);
                bits(&bytes)
            }
        })
    }

    pub fn parameter_count(&self) -> usize {
        self.bundle.tensors.iter().map(|tensor| tensor.count).sum()
    }
}

/// Bytes of one stored value: `Bundle::from_json` admits f32 and f16.
fn element_size(bundle: &Bundle) -> usize {
    if bundle.weights.dtype == "f16" {
        2
    } else {
        4
    }
}

/// Little-endian f32 or f16 values as f32. f32 bytes at an aligned address
/// on a little-endian target are the values already, so they are borrowed.
fn decode(bytes: &[u8], size: usize) -> Cow<'_, [f32]> {
    if size == 2 {
        return Cow::Owned(
            bytes
                .chunks_exact(2)
                .map(|pair| half::f16::from_le_bytes([pair[0], pair[1]]).to_f32())
                .collect(),
        );
    }
    if cfg!(target_endian = "little") && bytes.as_ptr().align_offset(4) == 0 {
        // SAFETY: the address is aligned to 4, the length is a multiple of 4
        // (`from_parts` checks each tensor's range), and every bit pattern
        // is an f32.
        return Cow::Borrowed(unsafe {
            std::slice::from_raw_parts(bytes.as_ptr() as *const f32, bytes.len() / 4)
        });
    }
    Cow::Owned(
        bytes
            .chunks_exact(4)
            .map(|value| f32::from_le_bytes([value[0], value[1], value[2], value[3]]))
            .collect(),
    )
}

/// One tensor's f32 weights: borrowed from an f32 blob, or widened from f16.
pub struct Tensor<'a> {
    shape: Vec<usize>,
    data: Cow<'a, [f32]>,
}

impl Tensor<'_> {
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn data(&self) -> &[f32] {
        &self.data
    }

    /// The weights as an owned vector. Widened weights move out, and borrowed
    /// weights are copied.
    pub fn into_data(self) -> Vec<f32> {
        self.data.into_owned()
    }
}

/// SHA-256 of `bytes`, in lowercase hex.
pub fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_bundle(directory: &Path, name: &str, shape: Vec<usize>, values: &[f32]) -> String {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let digest = Sha256::digest(&bytes);
        let digest = digest
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>();
        std::fs::write(directory.join("weights.f32"), &bytes).unwrap();
        let manifest = serde_json::json!({
            "format": "stemsplits-bundle",
            "version": 1,
            "model": "htdemucs",
            "checkpoint": "test",
            "config": {},
            "weights": {
                "file": "weights.f32",
                "dtype": "f32",
                "byte_length": bytes.len(),
                "sha256": digest,
            },
            "tensors": [{
                "name": name,
                "shape": shape,
                "dtype": "f32",
                "offset": 0,
                "count": values.len(),
            }],
        });
        let text = serde_json::to_string(&manifest).unwrap();
        std::fs::write(directory.join("bundle.json"), &text).unwrap();
        text
    }

    #[test]
    fn loads_a_tensor_by_name() {
        let directory = tempfile::tempdir().unwrap();
        write_bundle(
            directory.path(),
            "encoder.0.conv.weight",
            vec![2, 3],
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        );
        let weights = Weights::open(directory.path()).unwrap();
        let tensor = weights.tensor("encoder.0.conv.weight").unwrap();
        assert_eq!(tensor.shape(), &[2, 3]);
        assert_eq!(tensor.data(), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert!(weights.tensor("missing").is_none());
        assert_eq!(weights.parameter_count(), 6);
    }

    /// Requires `tools/reference/export.py` to have run. Ignored by default
    /// because the blob is 168 MB and gitignored.
    #[test]
    #[ignore = "needs tools/reference/export.py output"]
    fn opens_the_exported_bundle() {
        let directory =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/reference/out/bundle");
        let weights = Weights::open(&directory).expect("run tools/reference/export.py");
        assert_eq!(weights.parameter_count(), 41_984_456);
        assert_eq!(weights.bundle().model, "htdemucs");
        let conv = weights
            .tensor("encoder.0.conv.weight")
            .expect("encoder.0.conv.weight");
        assert_eq!(conv.shape(), &[48, 4, 8, 1]);
    }

    /// An f16 manifest and blob of two tensors, `a` then `b`.
    fn f16_bundle(a: &[f32], b: &[f32]) -> (String, Vec<u8>, String) {
        let bytes: Vec<u8> = a
            .iter()
            .chain(b)
            .flat_map(|v| half::f16::from_f32(*v).to_le_bytes())
            .collect();
        let digest = sha256_hex(&bytes);
        let manifest = serde_json::json!({
            "format": "stemsplits-bundle",
            "version": 1,
            "model": "htdemucs",
            "checkpoint": "test",
            "config": {},
            "weights": {
                "file": "weights.f16",
                "dtype": "f16",
                "byte_length": bytes.len(),
                "sha256": digest,
            },
            "tensors": [
                { "name": "a", "shape": [a.len()], "dtype": "f16", "offset": 0, "count": a.len() },
                { "name": "b", "shape": [b.len()], "dtype": "f16", "offset": 2 * a.len(), "count": b.len() },
            ],
        });
        (serde_json::to_string(&manifest).unwrap(), bytes, digest)
    }

    #[test]
    fn widens_each_f16_tensor_from_bytes_and_from_a_reader() {
        let a: Vec<f32> = (0..37).map(|i| i as f32 * 0.37 - 5.0).collect();
        let b = [1e-7f32, -0.0, 65504.0, 3.140625];
        let (manifest, bytes, digest) = f16_bundle(&a, &b);
        let expected = |values: &[f32]| -> Vec<u32> {
            values
                .iter()
                .map(|v| half::f16::from_f32(*v).to_f32().to_bits())
                .collect()
        };
        let bits = |values: &[f32]| -> Vec<u32> { values.iter().map(|v| v.to_bits()).collect() };

        let held = Weights::from_bytes(&manifest, bytes.clone(), &digest).unwrap();
        let blob = bytes.clone();
        let read = Weights::from_reader(&manifest, bytes.len(), &digest, move |offset, out| {
            out.copy_from_slice(&blob[offset..offset + out.len()])
        })
        .unwrap();
        for weights in [&held, &read] {
            let stored: Vec<u16> = a
                .iter()
                .map(|v| half::f16::from_f32(*v).to_bits())
                .collect();
            assert_eq!(weights.tensor_f16("a").unwrap(), stored);
            assert_eq!(bits(weights.tensor("a").unwrap().data()), expected(&a));
            assert_eq!(
                bits(&weights.tensor("b").unwrap().into_data()),
                expected(&b)
            );
            assert_eq!(weights.tensor("b").unwrap().shape(), &[4]);
            assert_eq!(weights.parameter_count(), a.len() + b.len());
        }
    }

    #[test]
    fn a_reader_needs_the_manifest_length_and_digest() {
        let (manifest, bytes, digest) = f16_bundle(&[1.0, 2.0], &[3.0]);
        let reader = |_: usize, _: &mut [u8]| {};
        assert!(Weights::from_reader(&manifest, bytes.len() - 2, &digest, reader).is_err());
        assert!(Weights::from_reader(&manifest, bytes.len(), "00", reader).is_err());
        assert!(Weights::from_reader(&manifest, bytes.len(), &digest, reader).is_ok());
    }

    #[test]
    fn rejects_a_tensor_outside_the_blob() {
        let (manifest, bytes, digest) = f16_bundle(&[1.0, 2.0], &[3.0]);
        let manifest = manifest.replace("\"offset\":4", "\"offset\":6");
        assert!(Weights::from_bytes(&manifest, bytes, &digest).is_err());
    }

    #[test]
    fn rejects_a_corrupted_blob() {
        let directory = tempfile::tempdir().unwrap();
        write_bundle(directory.path(), "x", vec![1], &[1.0]);
        let mut bytes = std::fs::read(directory.path().join("weights.f32")).unwrap();
        bytes[0] ^= 0xff;
        std::fs::write(directory.path().join("weights.f32"), &bytes).unwrap();
        assert!(Weights::open(directory.path()).is_err());
    }
}
