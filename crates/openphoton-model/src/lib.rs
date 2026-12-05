//! Baseline Transformer and PHOTON hierarchical autoregressive model (`HierGen` & `RecGen`).

pub fn crate_name() -> &'static str {
    "openphoton-model"
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smoke() {
        assert_eq!(crate_name(), "openphoton-model");
        assert_eq!(openphoton_core::crate_name(), "openphoton-core");
    }
}
