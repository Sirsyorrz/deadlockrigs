#!/bin/sh
# Builds dlr_demo for the add-on: build/linux-x64/dlr_demo (static musl: runs in Steam's runtime container and on
# older distros) and build/windows-x64/dlr_demo.exe (MSVC target through cargo-xwin, which fetches the Windows SDK).
# Toolchain: clang, rustup with the x86_64-unknown-linux-musl and x86_64-pc-windows-msvc targets, plus cargo-xwin. Set
# RUSTUP_HOME/CARGO_HOME first if rustup lives outside ~/.rustup (DLR_RUST=<dir> sets both to <dir>/rustup, cargo).
set -e
cd "$(dirname "$0")"
if [ -n "$DLR_RUST" ]; then
    export RUSTUP_HOME="$DLR_RUST/rustup" CARGO_HOME="$DLR_RUST/cargo" PATH="$DLR_RUST/cargo/bin:$PATH"
fi
export CARGO_TARGET_DIR="$PWD/build/target"
# ring (pulled in by Boon's reqwest) compiles C: clang cross-compiles it for musl without a musl gcc
export CC_x86_64_unknown_linux_musl=clang CFLAGS_x86_64_unknown_linux_musl=--target=x86_64-unknown-linux-musl
cargo build --release --locked --target x86_64-unknown-linux-musl
cargo xwin build --release --locked --target x86_64-pc-windows-msvc
mkdir -p build/linux-x64 build/windows-x64
cp build/target/x86_64-unknown-linux-musl/release/dlr_demo build/linux-x64/
cp build/target/x86_64-pc-windows-msvc/release/dlr_demo.exe build/windows-x64/
