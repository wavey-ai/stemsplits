#!/usr/bin/env -S node --no-warnings
// Runs a wasm32-wasip1 program, such as a test binary, with the WASI of
// Node. `.cargo/config.toml` names it as the runner for that target, so
// `cargo test --target wasm32-wasip1` runs the tests in WASM.
import { readFile } from 'node:fs/promises';
import { WASI } from 'node:wasi';

const [file, ...args] = process.argv.slice(2);
const wasi = new WASI({ version: 'preview1', args: [file, ...args], env: process.env, returnOnExit: true });
const module = await WebAssembly.compile(await readFile(file));
const instance = await WebAssembly.instantiate(module, wasi.getImportObject());
process.exitCode = wasi.start(instance);
