//! Self-describing save/load for `PhotonModel` (config + weights in a single `.opht` file).

use std::collections::HashMap;
use std::io;
use std::path::Path;

use openphoton_core::{load_checkpoint, save_checkpoint, Rng, Tensor};

use crate::photon::{PhotonConfig, PhotonModel};

const META_TENSOR_NAME: &str = "__photon_meta__";

impl PhotonModel {
    /// Saves both `PhotonConfig` metadata and all trainable weights to a single `.opht` file.
    pub fn save_to_file<P: AsRef<Path>>(&self, path: P) -> io::Result<()> {
        let levels = self.cfg.levels();
        // Pack config header as f32 vector so it rides cleanly inside the OPHT format.
        let mut meta = vec![
            self.cfg.vocab_size as f32,
            self.cfg.hidden_dim as f32,
            self.cfg.intermediate_dim as f32,
            self.cfg.n_heads as f32,
            self.cfg.n_kv_heads as f32,
            levels as f32,
            self.cfg.rope_base,
            self.cfg.rms_eps,
        ];
        for &c in &self.cfg.chunk_sizes {
            meta.push(c as f32);
        }
        for &r in &self.cfg.prefix_lens {
            meta.push(r as f32);
        }
        for &el in &self.cfg.enc_layers {
            meta.push(el as f32);
        }
        for &dl in &self.cfg.dec_layers {
            meta.push(dl as f32);
        }
        for &sc in &self.cfg.encoder_rope_scales {
            meta.push(sc);
        }

        let meta_len = meta.len();
        let meta_tensor = Tensor::new(meta, vec![meta_len], false);

        let mut all = Vec::with_capacity(1 + self.named_parameters().len());
        all.push((META_TENSOR_NAME.to_string(), meta_tensor));
        all.extend(self.named_parameters());
        save_checkpoint(path, &all)
    }

    /// Loads a self-describing `PhotonModel` (config + weights) from an `.opht` checkpoint.
    pub fn load_from_file<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let named = load_checkpoint(path)?;
        let mut map: HashMap<String, (Vec<usize>, Vec<f32>)> = named
            .into_iter()
            .map(|t| (t.name, (t.shape, t.data)))
            .collect();

        let (_, meta) = map.remove(META_TENSOR_NAME).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "missing __photon_meta__ header in checkpoint",
            )
        })?;
        if meta.len() < 8 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "truncated __photon_meta__ header",
            ));
        }
        let vocab_size = meta[0] as usize;
        let hidden_dim = meta[1] as usize;
        let intermediate_dim = meta[2] as usize;
        let n_heads = meta[3] as usize;
        let n_kv_heads = meta[4] as usize;
        let levels = meta[5] as usize;
        let rope_base = meta[6];
        let rms_eps = meta[7];

        let expected_len = 8 + 5 * levels;
        if meta.len() != expected_len {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "__photon_meta__ len {} != expected {}",
                    meta.len(),
                    expected_len
                ),
            ));
        }
        let mut off = 8;
        let chunk_sizes: Vec<usize> = meta[off..off + levels]
            .iter()
            .map(|&v| v as usize)
            .collect();
        off += levels;
        let prefix_lens: Vec<usize> = meta[off..off + levels]
            .iter()
            .map(|&v| v as usize)
            .collect();
        off += levels;
        let enc_layers: Vec<usize> = meta[off..off + levels]
            .iter()
            .map(|&v| v as usize)
            .collect();
        off += levels;
        let dec_layers: Vec<usize> = meta[off..off + levels]
            .iter()
            .map(|&v| v as usize)
            .collect();
        off += levels;
        let encoder_rope_scales: Vec<f32> = meta[off..off + levels].to_vec();

        let cfg = PhotonConfig {
            vocab_size,
            hidden_dim,
            intermediate_dim,
            n_heads,
            n_kv_heads,
            chunk_sizes,
            prefix_lens,
            enc_layers,
            dec_layers,
            encoder_rope_scales,
            rope_base,
            rms_eps,
        };

        let mut rng = Rng::seed_from_u64(0);
        let model = PhotonModel::new(cfg, &mut rng);
        for (name, tensor) in model.named_parameters() {
            let (shape, data) = map.remove(&name).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("missing weight tensor '{name}' in checkpoint"),
                )
            })?;
            if shape != tensor.shape() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "shape mismatch for '{name}': checkpoint={shape:?}, model={:?}",
                        tensor.shape()
                    ),
                ));
            }
            tensor.set_data(data);
        }
        Ok(model)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn photon_checkpoint_exact_roundtrip() {
        let mut rng = Rng::seed_from_u64(314);
        let cfg = PhotonConfig {
            vocab_size: 32,
            hidden_dim: 16,
            intermediate_dim: 32,
            n_heads: 4,
            n_kv_heads: 2,
            chunk_sizes: vec![2, 2],
            prefix_lens: vec![2, 2],
            enc_layers: vec![1, 1],
            dec_layers: vec![1, 1],
            encoder_rope_scales: vec![1.0, 1.0],
            rope_base: 10000.0,
            rms_eps: 1e-5,
        };
        let orig = PhotonModel::new(cfg, &mut rng);
        let path = std::env::temp_dir().join("openphoton_roundtrip_test.opht");
        orig.save_to_file(&path).unwrap();
        let loaded = PhotonModel::load_from_file(&path).unwrap();
        let _ = std::fs::remove_file(&path);

        let seq = vec![1, 2, 3, 4, 5, 6, 7, 8];
        let l1 = orig.forward(&seq).logits.data();
        let l2 = loaded.forward(&seq).logits.data();
        assert_eq!(l1, l2, "loaded model must produce bit-identical logits");
    }
}
