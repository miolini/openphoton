//! Training loop, PHOTON objective (L_token + alpha * L_rec), AdamW optimizer, and tokenizer.

pub fn crate_name() -> &'static str {
    "openphoton-train"
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smoke() {
        assert_eq!(crate_name(), "openphoton-train");
        assert_eq!(openphoton_model::crate_name(), "openphoton-model");
    }
}
