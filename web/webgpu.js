/* RID-GPT WebGPU accelerator.
 * Linear projections execute on the GPU in f32; normalization and causal
 * attention remain on the CPU reference path. This is a hybrid backend.
 */
(() => {
  "use strict";

  const STORAGE = globalThis.GPUBufferUsage
    ? GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
    : 0;
  const OUTPUT = globalThis.GPUBufferUsage
    ? GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC
    : 0;

  class RIDGPTWebGPUEngine {
    constructor(reference, device) {
      this.config = reference.config;
      this.header = reference.header;
      this.tensors = reference.tensors;
      this.device = device;
      this.reference = reference;
      this.runtime = "webgpu-f32-hybrid";
      this.lost = false;
      this.failed = false;
      this.pipelines = new Map();
      this.device.lost.then(() => {
        this.lost = true;
        this.pipelines.clear();
      });
    }

    static async fromArrayBuffer(buffer) {
      if (!globalThis.navigator || !navigator.gpu) {
        throw new Error("WebGPU is not available in this browser.");
      }
      const adapter = await navigator.gpu.requestAdapter();
      if (!adapter) throw new Error("No compatible WebGPU adapter was found.");
      const reference = await globalThis.RIDGPTBrowserRuntime.RIDGPTBrowserEngine.fromArrayBuffer(buffer);
      const device = await adapter.requestDevice();
      return new RIDGPTWebGPUEngine(reference, device);
    }

    tensor(name) {
      const value = this.tensors.get(name);
      if (!value) throw new Error("Missing model tensor: " + name);
      return value.values;
    }

    async linear(input, sequence, inFeatures, outFeatures, prefix) {
      const buffers = [];
      try {
        if (this.lost) throw new Error("The WebGPU device was lost.");
        const count = sequence * outFeatures;
        const input32 = Float32Array.from(input);
        const weight32 = Float32Array.from(this.tensor(prefix + ".weight"));
        const bias32 = Float32Array.from(this.tensor(prefix + ".bias"));
        const outputBytes = count * Float32Array.BYTES_PER_ELEMENT;
        const limits = this.device.limits;
        const largest = Math.max(input32.byteLength, weight32.byteLength, bias32.byteLength, outputBytes);
        if (largest > limits.maxStorageBufferBindingSize || largest > limits.maxBufferSize) {
          throw new Error("This projection exceeds the WebGPU device's buffer allocation limits.");
        }
        const workgroups = Math.ceil(count / 64);
        if (workgroups > limits.maxComputeWorkgroupsPerDimension) {
          throw new Error("This projection exceeds the WebGPU dispatch limit.");
        }

        const key = sequence + ":" + inFeatures + ":" + outFeatures;
        let pipeline = this.pipelines.get(key);
        if (!pipeline) {
          const source = `
            @group(0) @binding(0) var<storage, read> x: array<f32>;
            @group(0) @binding(1) var<storage, read> w: array<f32>;
            @group(0) @binding(2) var<storage, read> b: array<f32>;
            @group(0) @binding(3) var<storage, read_write> y: array<f32>;
            @compute @workgroup_size(64)
            fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
              let index = gid.x;
              if (index >= ${count}u) { return; }
              let position = index / ${outFeatures}u;
              let output_feature = index % ${outFeatures}u;
              var sum = b[output_feature];
              for (var feature = 0u; feature < ${inFeatures}u; feature = feature + 1u) {
                sum = sum + x[position * ${inFeatures}u + feature]
                  * w[output_feature * ${inFeatures}u + feature];
              }
              y[index] = sum;
            }`;
          const module = this.device.createShaderModule({ code: source });
          pipeline = await this.device.createComputePipelineAsync({
            layout: "auto",
            compute: { module, entryPoint: "main" }
          });
          this.pipelines.set(key, pipeline);
        }

        const makeInput = (array) => {
          const buffer = this.device.createBuffer({
            size: Math.max(4, array.byteLength),
            usage: STORAGE,
            mappedAtCreation: true
          });
          buffers.push(buffer);
          new Float32Array(buffer.getMappedRange()).set(array);
          buffer.unmap();
          return buffer;
        };
        const xBuffer = makeInput(input32);
        const wBuffer = makeInput(weight32);
        const bBuffer = makeInput(bias32);
        const yBuffer = this.device.createBuffer({
          size: Math.max(4, outputBytes),
          usage: OUTPUT
        });
        buffers.push(yBuffer);
        const readBuffer = this.device.createBuffer({
          size: Math.max(4, outputBytes),
          usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST
        });
        buffers.push(readBuffer);

        const bindGroup = this.device.createBindGroup({
          layout: pipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: xBuffer } },
            { binding: 1, resource: { buffer: wBuffer } },
            { binding: 2, resource: { buffer: bBuffer } },
            { binding: 3, resource: { buffer: yBuffer } }
          ]
        });
        const encoder = this.device.createCommandEncoder();
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, bindGroup);
        pass.dispatchWorkgroups(workgroups);
        pass.end();
        encoder.copyBufferToBuffer(yBuffer, 0, readBuffer, 0, outputBytes);
        this.device.queue.submit([encoder.finish()]);
        await readBuffer.mapAsync(GPUMapMode.READ);
        const mapped = new Float32Array(readBuffer.getMappedRange()).slice(0, count);
        readBuffer.unmap();
        return Float64Array.from(mapped);
      } catch (error) {
        this.failed = true;
        throw error;
      } finally {
        for (const buffer of buffers) buffer.destroy();
      }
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

    async forward(tokenIds) {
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
          hidden[position * width + feature] = embedding[tokenBase + feature]
            + (feature % 2 === 0 ? Math.sin(angle) : Math.cos(angle));
        }
      }

      const heads = this.config.heads;
      const headWidth = width / heads;
      for (let layer = 0; layer < this.config.layers; layer += 1) {
        const root = "model.transformer.layers." + layer + ".";
        const [query, key, value] = await Promise.all([
          this.linear(hidden, sequence, width, width, root + "attention.query"),
          this.linear(hidden, sequence, width, width, root + "attention.key"),
          this.linear(hidden, sequence, width, width, root + "attention.value")
        ]);
        const attended = new Float64Array(sequence * width);
        for (let head = 0; head < heads; head += 1) {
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
              maximum = Math.max(maximum, score);
            }
            let denominator = 0;
            for (let i = 0; i < scores.length; i += 1) {
              scores[i] = Math.exp(scores[i] - maximum);
              denominator += scores[i];
            }
            for (let feature = 0; feature < headWidth; feature += 1) {
              let sum = 0;
              for (let keyPosition = 0; keyPosition < scores.length; keyPosition += 1) {
                sum += scores[keyPosition] / denominator
                  * value[keyPosition * width + head * headWidth + feature];
              }
              attended[queryPosition * width + head * headWidth + feature] = sum;
            }
          }
        }

        const projected = await this.linear(attended, sequence, width, width, root + "attention.output");
        const residual1 = new Float64Array(hidden.length);
        for (let i = 0; i < hidden.length; i += 1) residual1[i] = hidden[i] + projected[i];
        const normalized1 = this.layerNorm(residual1, sequence, root + "norm1");
        const ff1 = await this.linear(normalized1, sequence, width, this.config.feedforward_dim, root + "feedforward.0");
        for (let i = 0; i < ff1.length; i += 1) ff1[i] = Math.max(0, ff1[i]);
        const ff2 = await this.linear(ff1, sequence, this.config.feedforward_dim, width, root + "feedforward.2");
        const residual2 = new Float64Array(hidden.length);
        for (let i = 0; i < hidden.length; i += 1) residual2[i] = normalized1[i] + ff2[i];
        hidden = this.layerNorm(residual2, sequence, root + "norm2");
      }
      const logits = await this.linear(hidden, sequence, width, this.config.vocab_size, "model.language_head");
      return { shape: [sequence, this.config.vocab_size], data: logits };
    }

    async generate(promptIds, maxNewTokens = 64) {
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
        const logits = (await this.forward(context)).data;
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

    dispose() {
      this.pipelines.clear();
      this.device.destroy();
      this.lost = true;
    }
  }

  globalThis.RIDGPTWebGPU = Object.freeze({ RIDGPTWebGPUEngine });
  if (typeof module !== "undefined" && module.exports) module.exports = globalThis.RIDGPTWebGPU;
})();
