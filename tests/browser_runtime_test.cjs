const assert = require("node:assert/strict");
const fs = require("node:fs");
const { webcrypto } = require("node:crypto");
globalThis.crypto = globalThis.crypto || webcrypto;

const { RIDGPTBrowserEngine } = require("../web/runtime.js");
const { RIDGPTWebGPUEngine } = require("../web/webgpu.js");

async function main() {
  const [artifactPath, expectedPath] = process.argv.slice(2);
  assert.ok(artifactPath && expectedPath, "artifact and expected fixture paths are required");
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

  assert.throws(() => engine.forward([]), /tokenIds must be a non-empty sequence/);
  assert.throws(() => engine.forward([256]), /tokenIds must be a non-empty sequence/);
  if (!globalThis.navigator || !navigator.gpu) {
    await assert.rejects(
      RIDGPTWebGPUEngine.fromArrayBuffer(new ArrayBuffer(0)),
      /WebGPU is not available/
    );
  }
  console.log("browser runtime parity passed for " + comparedLogits + " logits across " + expected.cases.length + " fixtures; corruption checks passed");
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
