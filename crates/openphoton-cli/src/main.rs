//! OpenPhoton CLI entrypoint.

fn main() {
    println!(
        "OpenPhoton CLI v{} ({}, {}, {}, {})",
        env!("CARGO_PKG_VERSION"),
        openphoton_core::crate_name(),
        openphoton_model::crate_name(),
        openphoton_train::crate_name(),
        openphoton_convert::crate_name(),
    );
}
