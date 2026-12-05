//! Transformer-to-PHOTON conversion strategies (H1-H4) and distillation pipeline.

pub fn crate_name() -> &'static str {
    "openphoton-convert"
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smoke() {
        assert_eq!(crate_name(), "openphoton-convert");
        assert_eq!(openphoton_train::crate_name(), "openphoton-train");
    }
}
