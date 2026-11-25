# Model pack format

**Status: draft, not yet specified.** It will be pinned down in issue #5 (M1).
Keep this file in sync with `crates/pack` and the Python exporter in the same
commit.

What is already decided:

- A pack is a directory (or archive, TBD) with two files:
  - `manifest.json`: metadata (format version, game, tier, input/output scale,
    the layer list with each layer's byte offset, length and shape, and a
    sha256 of `weights.bin`).
  - `weights.bin`: the raw weights, **fp16 little-endian**, concatenated at
    the offsets listed in the manifest.
- Packs are signed (scheme TBD, M4).
- The format must not depend on the runtime language (Rust or C++).
- A conformance test checks that a pack exported by Python loads in Rust.
