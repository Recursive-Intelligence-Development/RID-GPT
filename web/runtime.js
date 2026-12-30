/* RID-GPT browser inference reference runtime.
 * Runs model execution locally with JavaScript float64 arithmetic.
 * WebGPU acceleration is intentionally not claimed by this reference backend.
 */
(() => {
  "use strict";

  const MAGIC = "RIDGPT01";
  const FORMAT = "rid-gpt-browser-v1";

  function fail(message) {
    throw new Error("Invalid RID-GPT browser artifact: " + message);
  }

  async function sha256(bytes) {
    if (!globalThis.crypto || !globalThis.crypto.subtle) {
      throw new Error("SHA-256 verification requires Web Crypto in a secure browser context.");
    }
    const digest = await globalThis.crypto.subtle.digest("SHA-256", bytes);
    return Array.from(new Uint8Array(digest), (value) => value.toString(16).padStart(2, "0")).join("");
  }

  function product(shape) {
    return shape.reduce((total, dimension) => total * dimension, 1);
  }

  async function parseArtifact(input) {
    const bytes = input instanceof ArrayBuffer
      ? new Uint8Array(input)
      : new Uint8Array(input.buffer, input.byteOffset, input.byteLength);
    if (bytes.byteLength < 12) fail("file is too short");
    for (let i = 0; i < MAGIC.length; i += 1) {
      if (bytes[i] !== MAGIC.charCodeAt(i)) fail("magic header mismatch");
    }

    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const headerLength = view.getUint32(8, true);
    if (headerLength < 2 || headerLength > 4 * 1024 * 1024 || 12 + headerLength > bytes.byteLength) {
      fail("header length is outside supported bounds");
    }

    let header;
    try {
      header = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(bytes.subarray(12, 12 + headerLength)));
    } catch {
      fail("header is not valid UTF-8 JSON");
    }
    if (!header || header.format !== FORMAT || header.architecture !== "rid-gpt-causal-transformer-v1") {
      fail("unsupported format or architecture");
    }
    const config = header.config;
    if (!config || config.vocab_size !== 256 || !Number.isInteger(config.context_length)
      || config.context_length < 1 || config.context_length > 4096
      || !Number.isInteger(config.model_dim) || config.model_dim < 1 || config.model_dim > 4096
      || !Number.isInteger(config.heads) || config.heads < 1 || config.heads > 128
      || config.model_dim % config.heads !== 0
      || !Number.isInteger(config.layers) || config.layers < 1 || config.layers > 64
      || !Number.isInteger(config.feedforward_dim) || config.feedforward_dim < config.model_dim
      || config.feedforward_dim > 16384) {
      fail("invalid or excessive model configuration");
    }
    if (!header.tokenizer || header.tokenizer.format !== "utf8-byte-v1"
      || header.tokenizer.vocab_size !== config.vocab_size) {
      fail("tokenizer and model vocabulary do not match");
    }
    const expectedTokenizerFingerprint = await sha256(
      new TextEncoder().encode('{"format":"utf8-byte-v1","vocab_size":256}')
    );
    if (header.tokenizer.fingerprint !== expectedTokenizerFingerprint) {
      fail("tokenizer fingerprint mismatch");
    }
    if (header.weight_dtype !== "float64" || header.endianness !== "little"
      || !Array.isArray(header.tensors) || header.tensors.length !== header.tensor_count) {
      fail("unsupported weight representation");
    }

    const payloadStart = 12 + headerLength;
    const payload = bytes.subarray(payloadStart);
    if (!Number.isSafeInteger(header.payload_nbytes) || header.payload_nbytes < 0
      || header.payload_nbytes > 512 * 1024 * 1024) {
      fail("weight payload exceeds the supported allocation budget");
    }
    if (payload.byteLength !== header.payload_nbytes) fail("weight payload length mismatch");
    if (await sha256(payload) !== header.payload_sha256) fail("weight payload checksum mismatch");

    const expectedTensorCount = 3 + 16 * config.layers;
    if (!Number.isSafeInteger(header.tensor_count) || header.tensor_count !== expectedTensorCount) {
      fail("tensor count does not match the declared Transformer architecture");
    }
    const tensors = new Map();
    let expectedOffset = 0;
    for (const item of header.tensors) {
      if (!item || typeof item.name !== "string" || tensors.has(item.name)
        || item.dtype !== "float64" || !Array.isArray(item.shape)
        || item.shape.length < 1 || item.shape.length > 4
        || item.shape.some((n) => !Number.isInteger(n) || n < 1)
        || !Number.isSafeInteger(item.length) || item.length !== product(item.shape)
        || !Number.isSafeInteger(item.offset) || item.offset !== expectedOffset
        || !Number.isSafeInteger(item.nbytes) || item.nbytes !== item.length * 8
        || typeof item.sha256 !== "string") {
        fail("invalid tensor descriptor");
      }
      const end = item.offset + item.nbytes;
      if (end > payload.byteLength) fail("tensor extends beyond payload");
      const raw = payload.subarray(item.offset, end);
      if (await sha256(raw) !== item.sha256) fail("tensor checksum mismatch for " + item.name);
      const dataView = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
      const values = new Float64Array(item.length);
      for (let index = 0; index < values.length; index += 1) {
        const value = dataView.getFloat64(index * 8, true);
        if (!Number.isFinite(value)) fail("non-finite weight in " + item.name);
        values[index] = value;
      }
      tensors.set(item.name, { shape: item.shape, values });
      expectedOffset = end;
    }
    if (expectedOffset !== payload.byteLength) fail("unreferenced trailing weight data");

    const required = (name, shape) => {
      const tensor = tensors.get(name);
      if (!tensor || tensor.shape.length !== shape.length
        || tensor.shape.some((value, index) => value !== shape[index])) {
        fail("missing or incorrectly shaped tensor " + name);
      }
      return tensor.values;
    };
    const d = config.model_dim;
    const f = config.feedforward_dim;
    required("model.token_embedding.weight", [config.vocab_size, d]);
    required("model.language_head.weight", [config.vocab_size, d]);
    required("model.language_head.bias", [config.vocab_size]);
    for (let layer = 0; layer < config.layers; layer += 1) {
      const root = "model.transformer.layers." + layer + ".";
      for (const projection of ["query", "key", "value", "output"]) {
        required(root + "attention." + projection + ".weight", [d, d]);
        required(root + "attention." + projection + ".bias", [d]);
      }
      for (const norm of ["norm1", "norm2"]) {
        required(root + norm + ".weight", [d]);
        required(root + norm + ".bias", [d]);
      }
      required(root + "feedforward.0.weight", [f, d]);
      required(root + "feedforward.0.bias", [f]);
      required(root + "feedforward.2.weight", [d, f]);
      required(root + "feedforward.2.bias", [d]);
    }
    if (tensors.size !== header.tensor_count) fail("tensor count mismatch");

    return Object.freeze({ header, tensors });
  }

  class RIDGPTBrowserEngine {
    constructor(artifact) {
      this.config = artifact.header.config;
      this.header = artifact.header;
      this.tensors = artifact.tensors;
      this.runtime = "javascript-float64-reference";
    }

    static async fromArrayBuffer(buffer) {
      return new RIDGPTBrowserEngine(await parseArtifact(buffer));
    }

    static async fromURL(url, options = {}) {
      const response = await fetch(url, { signal: options.signal, cache: "force-cache" });
      if (!response.ok) throw new Error("Model download failed with HTTP " + response.status);
      return RIDGPTBrowserEngine.fromArrayBuffer(await response.arrayBuffer());
    }

    tensor(name) {
      const value = this.tensors.get(name);
      if (!value) throw new Error("Missing model tensor: " + name);
      return value.values;
    }

    linear(input, sequence, inFeatures, outFeatures, prefix) {
      const weight = this.tensor(prefix + ".weight");
      const bias = this.tensor(prefix + ".bias");
      const output = new Float64Array(sequence * outFeatures);
      for (let position = 0; position < sequence; position += 1) {
        const inputBase = position * inFeatures;
        const outputBase = position * outFeatures;
        for (let out = 0; out < outFeatures; out += 1) {
          let sum = bias[out];
          const weightBase = out * inFeatures;
          for (let feature = 0; feature < inFeatures; feature += 1) {
            sum += input[inputBase + feature] * weight[weightBase + feature];
          }
          output[outputBase + out] = sum;
        }
      }
      return output;
    }

    layerNorm(input, sequence, prefix) {
      const width = this.config.model_dim;
      const weight = this.tensor(prefix + ".weight");
      const bias = this.tensor(prefix + ".bias");
      const output = new Float64Array(input.length);
      for (let position = 0; position < sequence; position += 1) {
        const base = position * width;
        let mean = 0;
        for (let feature = 0; feature < width; feature += 1) mean += input[base + feature];
        mean /= width;
        let variance = 0;
        for (let feature = 0; feature < width; feature += 1) {
          const centered = input[base + feature] - mean;
          variance += centered * centered;
        }
        variance /= width;
        const scale = 1 / Math.sqrt(variance + 1e-5);
        for (let feature = 0; feature < width; feature += 1) {
          output[base + feature] = (input[base + feature] - mean) * scale * weight[feature] + bias[feature];
        }
      }
      return output;
    }

    forward(tokenIds) {
      if (!Array.isArray(tokenIds) || tokenIds.length < 1
        || tokenIds.length > this.config.context_length
        || tokenIds.some((id) => !Number.isInteger(id) || id < 0 || id >= this.config.vocab_size)) {
        throw new RangeError("tokenIds must be a non-empty sequence within the model context and vocabulary");
      }
      const sequence = tokenIds.length;
      const width = this.config.model_dim;
      const embedding = this.tensor("model.token_embedding.weight");
      let hidden = new Float64Array(sequence * width);
      for (let position = 0; position < sequence; position += 1) {
        const tokenBase = tokenIds[position] * width;
        for (let feature = 0; feature < width; feature += 1) {
          const exponent = 2 * Math.floor(feature / 2) / width;
          const angle = position / Math.pow(10000, exponent);
          const positional = feature % 2 === 0 ? Math.sin(angle) : Math.cos(angle);
          hidden[position * width + feature] = embedding[tokenBase + feature] + positional;
        }
      }

      const headCount = this.config.heads;
      const headWidth = width / headCount;
      for (let layer = 0; layer < this.config.layers; layer += 1) {
        const root = "model.transformer.layers." + layer + ".";
        const query = this.linear(hidden, sequence, width, width, root + "attention.query");
        const key = this.linear(hidden, sequence, width, width, root + "attention.key");
        const value = this.linear(hidden, sequence, width, width, root + "attention.value");
        const attended = new Float64Array(sequence * width);

        for (let head = 0; head < headCount; head += 1) {
          for (let queryPosition = 0; queryPosition < sequence; queryPosition += 1) {
            const scores = new Float64Array(queryPosition + 1);
            let maximum = -Infinity;
            for (let keyPosition = 0; keyPosition <= queryPosition; keyPosition += 1) {
              let score = 0;
              for (let feature = 0; feature < headWidth; feature += 1) {
                const column = head * headWidth + feature;
                score += query[queryPosition * width + column] * key[keyPosition * width + column];
              }
              score /= Math.sqrt(headWidth);
              scores[keyPosition] = score;
              if (score > maximum) maximum = score;
            }
            let denominator = 0;
            for (let keyPosition = 0; keyPosition < scores.length; keyPosition += 1) {
              scores[keyPosition] = Math.exp(scores[keyPosition] - maximum);
              denominator += scores[keyPosition];
            }
            for (let feature = 0; feature < headWidth; feature += 1) {
              let sum = 0;
              for (let keyPosition = 0; keyPosition < scores.length; keyPosition += 1) {
                sum += (scores[keyPosition] / denominator)
                  * value[keyPosition * width + head * headWidth + feature];
              }
              attended[queryPosition * width + head * headWidth + feature] = sum;
            }
          }
        }

        const projected = this.linear(attended, sequence, width, width, root + "attention.output");
        const residual1 = new Float64Array(hidden.length);
        for (let index = 0; index < hidden.length; index += 1) residual1[index] = hidden[index] + projected[index];
        const normalized1 = this.layerNorm(residual1, sequence, root + "norm1");

        const ff1 = this.linear(normalized1, sequence, width, this.config.feedforward_dim, root + "feedforward.0");
        for (let index = 0; index < ff1.length; index += 1) ff1[index] = Math.max(0, ff1[index]);
        const ff2 = this.linear(ff1, sequence, this.config.feedforward_dim, width, root + "feedforward.2");
        const residual2 = new Float64Array(hidden.length);
        for (let index = 0; index < hidden.length; index += 1) residual2[index] = normalized1[index] + ff2[index];
        hidden = this.layerNorm(residual2, sequence, root + "norm2");
      }

      const logits = this.linear(hidden, sequence, width, this.config.vocab_size, "model.language_head");
      return { shape: [sequence, this.config.vocab_size], data: logits };
    }

    generate(promptIds, maxNewTokens = 64) {
      if (!Number.isInteger(maxNewTokens) || maxNewTokens < 0 || maxNewTokens > 4096) {
        throw new RangeError("maxNewTokens must be an integer from 0 to 4096");
      }
      if (!Array.isArray(promptIds) || !promptIds.length
        || promptIds.some((id) => !Number.isInteger(id) || id < 0 || id >= this.config.vocab_size)) {
        throw new RangeError("promptIds must be a non-empty array of valid token IDs");
      }
      const tokens = Array.from(promptIds);
      for (let step = 0; step < maxNewTokens; step += 1) {
        const context = tokens.slice(-this.config.context_length);
        const logits = this.forward(context).data;
        const start = logits.length - this.config.vocab_size;
        let best = 0;
        for (let index = 1; index < this.config.vocab_size; index += 1) {
          if (logits[start + index] > logits[start + best]) best = index;
        }
        tokens.push(best);
      }
      return tokens;
    }

    encode(text) {
      if (typeof text !== "string") throw new TypeError("text must be a string");
      return Array.from(new TextEncoder().encode(text));
    }

    decode(tokenIds) {
      if (!Array.isArray(tokenIds) || tokenIds.some((id) => !Number.isInteger(id) || id < 0 || id > 255)) {
        throw new RangeError("byte tokenizer IDs must be integers from 0 to 255");
      }
      return new TextDecoder("utf-8", { fatal: false }).decode(new Uint8Array(tokenIds));
    }
  }

  const api = Object.freeze({ parseArtifact, RIDGPTBrowserEngine });
  globalThis.RIDGPTBrowserRuntime = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})();
