const assert = require("node:assert/strict");
const fs = require("node:fs");
const { webcrypto } = require("node:crypto");
globalThis.crypto = globalThis.crypto || webcrypto;

const { RIDGPTBrowserEngine } = require("../web/runtime.js");

async function main() {
  const [artifactPath, expectedPath] = process.argv.slice(2);
  assert.ok(artifactPath && expectedPath, "artifact and expected fixture paths are required");
  const artifact = fs.readFileSync(artifactPath);
  const expected = JSON.parse(fs.readFileSync(expectedPath, "utf8"));
  const engine = await RIDGPTBrowserEngine.fromArrayBuffer(
    artifact.buffer.slice(artifact.byteOffset, artifact.byteOffset + artifact.byteLength)
  );
  const actual = engine.forward(expected.tokens).data;
  assert.equal(actual.length, expected.logits.length);
  for (let index = 0; index < actual.length; index += 1) {
    const difference = Math.abs(actual[index] - expected.logits[index]);
    assert.ok(
      difference <= 1e-8 * Math.max(1, Math.abs(expected.logits[index])),
      "logit mismatch at index " + index + ": " + actual[index] + " vs " + expected.logits[index]
    );
  }
  assert.deepEqual(engine.generate(expected.tokens, 3), expected.generated);
  assert.equal(engine.decode(engine.encode("RID-GPT / മലയാളം / 日本語")), "RID-GPT / മലയാളം / 日本語");
  console.log("browser runtime parity passed for " + actual.length + " logits");
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
