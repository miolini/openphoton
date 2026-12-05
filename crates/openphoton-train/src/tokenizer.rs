//! Lossless UTF-8 byte-level tokenizer (vocab_size = 256) with PHOTON chunk alignment helpers.

#[derive(Debug, Clone, Default)]
pub struct ByteTokenizer;

impl ByteTokenizer {
    pub const VOCAB_SIZE: usize = 256;

    pub fn new() -> Self {
        Self
    }

    pub fn encode(&self, text: &str) -> Vec<usize> {
        text.as_bytes().iter().map(|&b| b as usize).collect()
    }

    pub fn decode(&self, tokens: &[usize]) -> String {
        let bytes: Vec<u8> = tokens.iter().map(|&t| (t % 256) as u8).collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Left-pads with ASCII space (`b' '`) so `tokens.len()` is a positive multiple of `multiple`.
    pub fn pad_to_multiple(&self, tokens: &[usize], multiple: usize) -> Vec<usize> {
        assert!(multiple > 0);
        if tokens.is_empty() {
            return vec![b' ' as usize; multiple];
        }
        let rem = tokens.len() % multiple;
        if rem == 0 {
            tokens.to_vec()
        } else {
            let pad = multiple - rem;
            let mut out = vec![b' ' as usize; pad];
            out.extend_from_slice(tokens);
            out
        }
    }
}
