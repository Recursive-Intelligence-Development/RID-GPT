/* Opt-in browser benchmark harness for RID-GPT inference backends.
 * Call RIDGPTBenchmark.run({cpu, wasm, webgpu}, tokenIds, options) from devtools.
 */
(() => {
  "use strict";

  function percentile(sorted, fraction) {
    if (!sorted.length) return 0;
    return sorted[Math.min(sorted.length - 1, Math.ceil(fraction * sorted.length) - 1)];
  }

  async function timeOne(engine, tokens) {
    const start = performance.now();
    await Promise.resolve(engine.forward(tokens));
    return performance.now() - start;
  }

  async function measure(engine, prompts, warmup, iterations) {
    for (let i = 0; i < warmup; i += 1) {
      for (const prompt of prompts) await timeOne(engine, prompt);
    }
    const samples = [];
    for (let i = 0; i < iterations; i += 1) {
      for (const prompt of prompts) samples.push(await timeOne(engine, prompt));
    }
    samples.sort((a, b) => a - b);
    const total = samples.reduce((sum, value) => sum + value, 0);
    return {
      samples: samples.length,
      mean_ms: total / samples.length,
      median_ms: percentile(samples, 0.5),
      p95_ms: percentile(samples, 0.95),
      min_ms: samples[0],
      max_ms: samples[samples.length - 1],
      tokens_per_second: prompts.reduce((sum, prompt) => sum + prompt.length, 0)
        * iterations / (total / 1000)
    };
  }

  async function run(engines, prompts, options = {}) {
    if (!engines || !Array.isArray(prompts) || prompts.length === 0) {
      throw new TypeError("Provide an engine map and at least one token prompt.");
    }
    const warmup = options.warmup ?? 3;
    const iterations = options.iterations ?? 20;
    if (!Number.isInteger(warmup) || warmup < 0 || !Number.isInteger(iterations) || iterations < 1) {
      throw new RangeError("warmup must be non-negative and iterations must be positive integers.");
    }
    const results = {};
    for (const [name, engine] of Object.entries(engines)) {
      if (!engine || typeof engine.forward !== "function") continue;
      results[name] = await measure(engine, prompts, warmup, iterations);
    }
    return {
      schema: "rid-gpt-inference-benchmark-v1",
      timestamp: new Date().toISOString(),
      user_agent: navigator.userAgent,
      hardware_concurrency: navigator.hardwareConcurrency || null,
      device_memory_gib: navigator.deviceMemory || null,
      warmup_iterations: warmup,
      measured_iterations: iterations,
      prompt_lengths: prompts.map((prompt) => prompt.length),
      results
    };
  }

  globalThis.RIDGPTBenchmark = Object.freeze({ run });
  if (typeof module !== "undefined" && module.exports) module.exports = { run };
})();
