# Phase group algebra / sparse moment experiment

The codepoint carrier is the cyclic group `C_N`, with
`N = 101 * 103 * 109 = 1,133,927`. The three familiar CRT phases are three
selected Fourier characters of the exact real group algebra `R[C_N]`.

`crates/semantic-cells/src/phase_measure.rs` implements the differentiable hot
representation: a bank of consecutive complex Fourier moments with exact
integer group addresses and real vector payloads. Translation, finite
difference, and channelwise binding are pointwise phase operations.

The independently compiled C++/finite-field oracle and PyTorch derivative audit
are in the accompanying `phase_group_algebra` bundle. Rust was not available in
the execution environment, so this source landing is not claimed to be
Cargo-certified yet.
