//! Core pure-Rust tensor, reverse-mode autograd, Transformer primitives, and KV-cache engine.

/// Placeholder smoke test helper until Task 2 primitives land.
pub fn crate_name() -> &'static str {
    "openphoton-core"
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smoke() {
        assert_eq!(crate_name(), "openphoton-core");
    }
}
