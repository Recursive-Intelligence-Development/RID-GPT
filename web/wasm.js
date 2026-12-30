/* RID-GPT full Transformer inference using WebAssembly numerical kernels. */
(() => {
  "use strict";

  class RIDGPTWasmEngine {
    constructor(reference, instance) {
      this.config = reference.config;
      this.header = reference.header;
      this.tensors = reference.tensors;
      this.exports = instance.exports;
      this.memory = instance.exports.memory;
      if (!this.memory || !this.exports.linear || !this.exports.layer_norm || !this.exports.causal_attention) {
        throw new Error("WASM module is missing required inference exports.");
      }
      this.runtime = "webassembly-f64";
      this.arena = 1024;
    }

    static async fromArrayBuffer(buffer, wasmSource) {
      const reference = await globalThis.RIDGPTBrowserRuntime.RIDGPTBrowserEngine.fromArrayBuffer(buffer);
      let bytes = wasmSource;
      if (typeof wasmSource === "string") {
        const response = await fetch(wasmSource);
        if (!response.ok) throw new Error("WASM module download failed with HTTP " + response.status);
        bytes = await response.arrayBuffer();
      }
      if (!(bytes instanceof ArrayBuffer)) throw new TypeError("A compiled WebAssembly module or URL is required.");
      const imports = { env: { sqrt: Math.sqrt, exp: Math.exp } };
      const result = await WebAssembly.instantiate(bytes, imports);
      return new RIDGPTWasmEngine(reference, result.instance || result);
    }

    tensor(name) {
      const item = this.tensors.get(name);
      if (!item) throw new Error("Missing model tensor: " + name);
      return item.values;
    }

    allocate(length) {
      const bytes = length * Float64Array.BYTES_PER_ELEMENT;
      const pointer = (this.arena + 7) & ~7;
      const end = pointer + bytes;
      const requiredPages = Math.ceil(end / 65536);
      const currentPages = this.memory.buffer.byteLength / 65536;
      if (requiredPages > currentPages) this.memory.grow(requiredPages - currentPages);
      this.arena = end;
      return pointer;
    }

    write(values) {
      const pointer = this.allocate(values.length);
      new Float64Array(this.memory.buffer, pointer, values.length).set(values);
      return pointer;
    }

    read(pointer, length) {
      return new Float64Array(this.memory.buffer, pointer, length).slice();
    }

    linear(input, sequence, inFeatures, outFeatures, prefix) {
      const x = this.write(input);
      const w = this.write(this.tensor(prefix + ".weight"));
      const b = this.write(this.tensor(prefix + ".bias"));
      const y = this.allocate(sequence * outFeatures);
      this.exports.linear(x, w, b, y, sequence, inFeatures, outFeatures);
      return this.read(y, sequence * outFeatures);
    }

    layerNorm(input, sequence, prefix) {
      const width = this.config.model_dim;
      const x = this.write(input);
      const w = this.write(this.tensor(prefix + ".weight"));
      const b = this.write(this.tensor(prefix + ".bias"));
      const y = this.allocate(sequence * width);
      this.exports.layer_norm(x, w, b, y, sequence, width);
      return this.read(y, sequence * width);
    }

    forward(tokenIds) {
      if (!Array.isArray(tokenIds) || tokenIds.length < 1
        || tokenIds.length > this.config.context_length
        || tokenIds.some((id) => !Number.isInteger(id) || id < 0 || id >= this.config.vocab_size)) {
        throw new RangeError("tokenIds must be a non-empty sequence within the model context and vocabulary");
      }
      this.arena = 1024;
      const sequence = tokenIds.length;
      const width = this.config.model_dim;
      const embedding = this.tensor("model.token_embedding.weight");
      let hidden = new Float64Array(sequence * width);
      for (let position = 0; position < sequence; position += 1) {
        const base = tokenIds[position] * width;
        for (let feature = 0; feature < width; feature += 1) {
          const exponent = 2 * Math.floor(feature / 2) / width;
          const angle = position / Math.pow(10000, exponent);
          hidden[position * width + feature] = embedding[base + feature]
            + (feature % 2 === 0 ? Math.sin(angle) : Math.cos(angle));
        }
      }

      const heads = this.config.heads;
      const headWidth = width / heads;
      for (let layer = 0; layer < this.config.layers; layer += 1) {
        const root = "model.transformer.layers." + layer + ".";
        const query = this.linear(hidden, sequence, width, width, root + "attention.query");
        const key = this.linear(hidden, sequence, width, width, root + "attention.key");
        const value = this.linear(hidden, sequence, width, width, root + "attention.value");
        const q = this.write(query), k = this.write(key), v = this.write(value);
        const attendedPointer = this.allocate(sequence * width);
        this.exports.causal_attention(q, k, v, attendedPointer, sequence, heads, headWidth);
        const attended = this.read(attendedPointer, sequence * width);
        const projected = this.linear(attended, sequence, width, width, root + "attention.output");
        const residual1 = Float64Array.from(hidden, (item, index) => item + projected[index]);
        const normalized1 = this.layerNorm(residual1, sequence, root + "norm1");
        const ff1 = this.linear(normalized1, sequence, width, this.config.feedforward_dim, root + "feedforward.0");
        for (let i = 0; i < ff1.length; i += 1) ff1[i] = Math.max(0, ff1[i]);
        const ff2 = this.linear(ff1, sequence, this.config.feedforward_dim, width, root + "feedforward.2");
        const residual2 = Float64Array.from(normalized1, (item, index) => item + ff2[index]);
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

    encode(text) { return Array.from(new TextEncoder().encode(text)); }
    decode(tokenIds) { return new TextDecoder("utf-8", { fatal: false }).decode(new Uint8Array(tokenIds)); }
  }

  const api = Object.freeze({ RIDGPTWasmEngine });
  globalThis.RIDGPTWasm = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})();
