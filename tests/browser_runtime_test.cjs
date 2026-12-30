const assert = require("node:assert/strict");
const fs = require("node:fs");
const { webcrypto } = require("node:crypto");
globalThis.crypto = globalThis.crypto || webcrypto;

const { RIDGPTBrowserEngine } = require("../web/runtime.js");
const { RIDGPTWebGPUEngine } = require("../web/webgpu.js");
const { RIDGPTWasmEngine } = require("../web/wasm.js");

async function main() {
  const [artifactPath, expectedPath, wasmPath] = process.argv.slice(2);
  assert.ok(artifactPath && expectedPath && wasmPath, "artifact, expected fixture, and compiled WASM paths are required");
  const artifact = fs.readFileSync(artifactPath);
  const expected = JSON.parse(fs.readFileSync(expectedPath, "utf8"));
  const engine = await RIDGPTBrowserEngine.fromArrayBuffer(
    artifact.buffer.slice(artifact.byteOffset, artifact.byteOffset + artifact.byteLength)
  );

  let comparedLogits = 0;
  for (const fixture of expected.cases) {
    const actual = engine.forward(fixture.tokens).data;
    assert.equal(actual.length, fixture.logits.length);
    for (let index = 0; index < actual.length; index += 1) {
      const difference = Math.abs(actual[index] - fixture.logits[index]);
      assert.ok(
        difference <= 1e-8 * Math.max(1, Math.abs(fixture.logits[index])),
        "logit mismatch at index " + index + ": " + actual[index] + " vs " + fixture.logits[index]
      );
    }
    assert.deepEqual(engine.generate(fixture.tokens, 3), fixture.generated);
    comparedLogits += actual.length;
  }

  const wasmBytes = fs.readFileSync(wasmPath);
  const wasmBuffer = wasmBytes.buffer.slice(wasmBytes.byteOffset, wasmBytes.byteOffset + wasmBytes.byteLength);
  const wasm = await RIDGPTWasmEngine.fromArrayBuffer(
    artifact.buffer.slice(artifact.byteOffset, artifact.byteOffset + artifact.byteLength),
    wasmBuffer
  );
  let wasmComparedLogits = 0;
  for (const fixture of expected.cases) {
    const cpu = engine.forward(fixture.tokens).data;
    const actual = wasm.forward(fixture.tokens).data;
    assert.equal(actual.length, cpu.length);
    for (let index = 0; index < actual.length; index += 1) {
      const difference = Math.abs(actual[index] - cpu[index]);
      assert.ok(difference <= 1e-8 * Math.max(1, Math.abs(cpu[index])),
        "WASM logit mismatch at index " + index + ": " + actual[index] + " vs " + cpu[index]);
    }
    assert.deepEqual(wasm.generate(fixture.tokens, 3), engine.generate(fixture.tokens, 3));
    wasmComparedLogits += actual.length;
  }
  assert.equal(engine.decode(engine.encode("RID-GPT / മലയാളം / 日本語 / 😀")), "RID-GPT / മലയാളം / 日本語 / 😀");

  const corrupted = Buffer.from(artifact);
  corrupted[corrupted.length - 1] ^= 0x01;
  await assert.rejects(
    RIDGPTBrowserEngine.fromArrayBuffer(
      corrupted.buffer.slice(corrupted.byteOffset, corrupted.byteOffset + corrupted.byteLength)
    ),
    /payload checksum mismatch/
  );

  const invalidHeader = Buffer.from(artifact);
  invalidHeader.writeUInt32LE(0xffffffff, 8);
  await assert.rejects(
    RIDGPTBrowserEngine.fromArrayBuffer(
      invalidHeader.buffer.slice(invalidHeader.byteOffset, invalidHeader.byteOffset + invalidHeader.byteLength)
    ),
    /header length is outside supported bounds/
  );

  const view = new DataView(artifact.buffer, artifact.byteOffset, artifact.byteLength);
  const headerLength = view.getUint32(8, true);
  const header = JSON.parse(artifact.subarray(12, 12 + headerLength).toString("utf8"));
  header.tensors[0].offset = 8;
  const malformedHeader = Buffer.from(JSON.stringify(header), "utf8");
  const payload = artifact.subarray(12 + headerLength);
  const malformed = Buffer.alloc(12 + malformedHeader.length + payload.length);
  artifact.copy(malformed, 0, 0, 8);
  malformed.writeUInt32LE(malformedHeader.length, 8);
  malformedHeader.copy(malformed, 12);
  payload.copy(malformed, 12 + malformedHeader.length);
  await assert.rejects(
    RIDGPTBrowserEngine.fromArrayBuffer(
      malformed.buffer.slice(malformed.byteOffset, malformed.byteOffset + malformed.byteLength)
    ),
    /invalid tensor descriptor/
  );

  assert.throws(() => engine.forward([]), /tokenIds must be a non-empty sequence/);
  assert.throws(() => engine.forward([256]), /tokenIds must be a non-empty sequence/);
  if (!globalThis.navigator || !navigator.gpu) {
    await assert.rejects(
      RIDGPTWebGPUEngine.fromArrayBuffer(new ArrayBuffer(0)),
      /WebGPU is not available/
    );
  }
  console.log("CPU/WASM parity passed for " + comparedLogits + "/" + wasmComparedLogits + " logits across " + expected.cases.length + " fixtures; generation and corruption checks passed");
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
