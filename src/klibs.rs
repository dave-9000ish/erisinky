//! Kernel library manifest: which MSL files make up each library. The engine uses it to build the
//! source it hands to the GPU backend, and `build.rs` uses it to compile the same libraries for
//! the CPU emulator (the emulator finds a library by the hash of its MSL source).

/// `prefix` + the parts joined by one newline
pub fn compose(prefix: &str, parts: &[&str]) -> String {
    let mut s = String::from(prefix);
    for (i, p) in parts.iter().enumerate() {
        if i > 0 { s.push('\n'); }
        s.push_str(p);
    }
    s
}

/// The engine's main library. `kv8`: K/V cache elements are int8 instead of fp16.
pub fn main_src(kv8: bool) -> String {
    compose(if kv8 { "#define KV8 1\n" } else { "" }, &[
        include_str!("kernels.metal"), include_str!("prefill.metal"), include_str!("batch.metal"), include_str!("batch_opt.metal"),
        include_str!("verify.metal"), include_str!("kv_share.metal"), include_str!("bench_kernels.metal"), include_str!("multistream.metal"),
        include_str!("persona.metal"),
    ])
}

/// The DSpark drafter library.
pub fn dspark_src() -> &'static str { include_str!("dspark.metal") }

/// Libraries that `build.rs` compiles for the emulator: (name, source).
pub fn emu_libs() -> Vec<(&'static str, String)> {
    vec![("main", main_src(false)), ("main_kv8", main_src(true)), ("dspark", dspark_src().to_string()),
         ("selftest", include_str!("selftest.metal").to_string())]
}
