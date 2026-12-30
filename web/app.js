(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const settings = $("settings-panel");
  const settingsError = $("settings-error");
  const form = $("chat-form");
  const input = $("message");
  const send = $("send");
  const messages = $("messages");
  const welcome = $("welcome");
  const statusIndicator = $("status-indicator");
  const statusLabel = $("status-label");
  const statusDetail = $("status-detail");
  const availability = document.querySelector(".availability");
  const modeLabel = $("mode-label");
  const modelFile = $("model-file");
  const modelUrl = $("model-url");
  const modelProgress = $("model-progress");
  const modelStatus = $("model-status");
  const apiInput = $("api-url");
  const apiTokenInput = $("api-token");

  const MODEL_CACHE = "rid-gpt-public-models-v1";
  const MAX_ARTIFACT_BYTES = 516 * 1024 * 1024;
  const MAX_HISTORY_MESSAGES = 12;
  let engine = null;
  let mode = "local";
  let apiBase = readStoredEndpoint();
  let apiToken = "";
  let history = [];
  let requestInFlight = false;
  let chatController = null;
  let downloadController = null;
  let settingsOpener = null;

  apiInput.value = apiBase;
  setStatus("", "Local model not loaded", "Choose a trusted .ridgpt artifact");

  function readStoredEndpoint() {
    try { return localStorage.getItem("rid-gpt-personal-endpoint") || ""; }
    catch { return ""; }
  }

  function setStatus(state, label, detail) {
    statusIndicator.className = "status-indicator" + (state ? " " + state : "");
    statusLabel.textContent = label;
    statusDetail.textContent = detail;
  }

  function endpointIsAllowed(value) {
    try {
      const url = new URL(value);
      const local = ["localhost", "127.0.0.1", "[::1]"].includes(url.hostname);
      return (url.protocol === "https:" || (local && url.protocol === "http:"))
        && !url.username && !url.password && !url.search && !url.hash;
    } catch {
      return false;
    }
  }

  function modelUrlIsAllowed(value) {
    try {
      const url = new URL(value);
      const local = ["localhost", "127.0.0.1", "[::1]"].includes(url.hostname);
      return (url.protocol === "https:" || (local && url.protocol === "http:"))
        && !url.username && !url.password && !url.search && !url.hash;
    } catch {
      return false;
    }
  }

  function showSettings(message = "", opener = null) {
    if (opener) settingsOpener = opener;
    settings.classList.remove("hidden");
    $("settings-toggle").setAttribute("aria-expanded", "true");
    $("mobile-settings").setAttribute("aria-expanded", "true");
    settingsError.textContent = message;
    (message ? apiInput : modelFile).focus();
  }

  function closeSettings() {
    settings.classList.add("hidden");
    $("settings-toggle").setAttribute("aria-expanded", "false");
    $("mobile-settings").setAttribute("aria-expanded", "false");
    settingsError.textContent = "";
    if (settingsOpener) settingsOpener.focus();
    settingsOpener = null;
  }

  function addMessage(role, content, state = "") {
    welcome.classList.add("hidden");
    messages.classList.remove("hidden");
    const item = document.createElement("article");
    item.className = "message " + role + (state ? " " + state : "");
    item.setAttribute("aria-label", role === "user" ? "Your message" : "RID-GPT response");
    const avatar = document.createElement("div");
    avatar.className = "avatar";
    avatar.setAttribute("aria-hidden", "true");
    avatar.textContent = role === "user" ? "Y" : "R";
    const bubble = document.createElement("div");
    bubble.className = "bubble";
    bubble.textContent = content;
    item.append(avatar, bubble);
    messages.append(item);
    item.scrollIntoView({ behavior: "smooth", block: "nearest" });
    return item;
  }

  function setMode(nextMode) {
    mode = nextMode;
    if (mode === "local") {
      apiToken = "";
      apiTokenInput.value = "";
      availability.lastChild.textContent = engine ? " LOCAL MODEL READY" : " LOCAL MODEL NOT LOADED";
      modeLabel.textContent = "LOCAL / ON DEVICE";
      setStatus(engine ? "online" : "", engine ? "Local model ready" : "Local model not loaded",
        engine ? engine.runtime : "Choose a trusted .ridgpt artifact");
    } else {
      availability.lastChild.textContent = " REMOTE ENDPOINT CONNECTED";
      modeLabel.textContent = "REMOTE / PROMPTS SENT";
      setStatus("online", "Personal endpoint connected", apiBase);
    }
    closeSettings();
  }

  async function qualifyWebGPU(buffer, reference) {
    if (!globalThis.navigator || !navigator.gpu || !globalThis.RIDGPTWebGPU) {
      return { engine: reference, note: "WebGPU unavailable; using JavaScript reference." };
    }
    let accelerated = null;
    try {
      accelerated = await RIDGPTWebGPU.RIDGPTWebGPUEngine.fromArrayBuffer(buffer);
      const fixtures = [[0], [72, 101, 108, 108], [255, 0, 195, 169, 10]];
      for (const tokens of fixtures) {
        const [cpu, gpu] = await Promise.all([
          Promise.resolve(reference.forward(tokens)),
          accelerated.forward(tokens)
        ]);
        if (cpu.data.length !== gpu.data.length) throw new Error("logit shape mismatch");
        let cpuBest = 0;
        let gpuBest = 0;
        const offset = cpu.data.length - reference.config.vocab_size;
        for (let i = 0; i < cpu.data.length; i += 1) {
          const tolerance = 2e-4 * Math.max(1, Math.abs(cpu.data[i]));
          if (Math.abs(cpu.data[i] - gpu.data[i]) > tolerance) {
            throw new Error("GPU numerical parity exceeded tolerance");
          }
          if (i >= offset) {
            const tokenIndex = i - offset;
            if (cpu.data[i] > cpu.data[offset + cpuBest]) cpuBest = tokenIndex;
            if (gpu.data[i] > gpu.data[offset + gpuBest]) gpuBest = tokenIndex;
          }
        }
        if (cpuBest !== gpuBest) throw new Error("GPU greedy-token parity mismatch");
        const [cpuGenerated, gpuGenerated] = await Promise.all([
          Promise.resolve(reference.generate(tokens, 2)),
          accelerated.generate(tokens, 2)
        ]);
        if (cpuGenerated.length !== gpuGenerated.length
          || cpuGenerated.some((token, index) => token !== gpuGenerated[index])) {
          throw new Error("GPU multi-step generation parity mismatch");
        }
      }
      return { engine: accelerated, note: "WebGPU initialized and passed load-time parity checks." };
    } catch (error) {
      if (accelerated) accelerated.dispose();
      return { engine: reference, note: "WebGPU unavailable or failed parity; using CPU reference (" + error.message + ")." };
    }
  }

  async function qualifyWasm(buffer, reference) {
    if (!globalThis.RIDGPTWasm) {
      return { engine: reference, note: "WASM runtime script unavailable; using JavaScript reference." };
    }
    try {
      const accelerated = await RIDGPTWasm.RIDGPTWasmEngine.fromArrayBuffer(
        buffer, "./generated/rid_gpt_kernels.wasm"
      );
      const fixtures = [[0], [72, 101, 108, 108], [255, 0, 195, 169, 10]];
      for (const tokens of fixtures) {
        const cpu = reference.forward(tokens).data;
        const wasm = accelerated.forward(tokens).data;
        if (cpu.length !== wasm.length) throw new Error("WASM logit shape mismatch");
        for (let i = 0; i < cpu.length; i += 1) {
          const tolerance = 1e-8 * Math.max(1, Math.abs(cpu[i]));
          if (Math.abs(cpu[i] - wasm[i]) > tolerance) {
            throw new Error("WASM numerical parity exceeded tolerance");
          }
        }
        const cpuGenerated = reference.generate(tokens, 3);
        const wasmGenerated = accelerated.generate(tokens, 3);
        if (cpuGenerated.length !== wasmGenerated.length
          || cpuGenerated.some((token, index) => token !== wasmGenerated[index])) {
          throw new Error("WASM greedy-generation parity mismatch");
        }
      }
      return { engine: accelerated, note: "WebAssembly initialized and passed CPU numerical and generation parity." };
    } catch (error) {
      return { engine: reference, note: "WebAssembly unavailable or failed parity; using JavaScript reference (" + error.message + ")." };
    }
  }

  async function initializeModel(buffer, label) {
    if (buffer.byteLength > MAX_ARTIFACT_BYTES) throw new Error("Model artifact exceeds the 516 MiB download limit.");
    if (engine && engine.runtime === "webgpu-f32-hybrid") engine.dispose();
    modelStatus.textContent = "Verifying model artifact and loading local runtime…";
    setStatus("", "Loading local model", label);
    const reference = await RIDGPTBrowserRuntime.RIDGPTBrowserEngine.fromArrayBuffer(buffer);
    const wasm = await qualifyWasm(buffer, reference);
    const gpu = await qualifyWebGPU(buffer, reference);
    engine = gpu.engine.runtime === "webgpu-f32-hybrid" ? gpu.engine : wasm.engine;
    mode = "local";
    history = [];
    modelStatus.textContent = "Model verified. " + (engine.runtime === "webgpu-f32-hybrid"
      ? gpu.note : wasm.note);
    setMode("local");
    return engine;
  }

  async function loadSelectedFile(file) {
    if (!file) return;
    try {
      if (file.size > MAX_ARTIFACT_BYTES) throw new Error("Model artifact exceeds the 516 MiB file limit.");
      modelStatus.textContent = "Reading " + file.name + "…";
      const buffer = await file.arrayBuffer();
      await initializeModel(buffer, file.name);
    } catch (error) {
      engine = null;
      modelStatus.textContent = "Model could not be loaded: " + error.message;
      setStatus("offline", "Model unavailable", error.message);
    }
  }

  async function downloadModel() {
    const url = modelUrl.value.trim();
    if (!modelUrlIsAllowed(url)) {
      modelStatus.textContent = "Enter a valid HTTPS model URL (localhost is allowed for development).";
      return;
    }
    if (downloadController) downloadController.abort();
    const controller = new AbortController();
    downloadController = controller;
    $("cancel-model-download").disabled = false;
    $("load-model-url").disabled = true;
    modelProgress.hidden = false;
    modelProgress.value = 0;
    try {
      const cache = "caches" in globalThis ? await caches.open(MODEL_CACHE) : null;
      let cacheNote = "";
      let shouldCache = false;
      let buffer;
      const cached = cache ? await cache.match(url) : null;
      if (cached) {
        modelStatus.textContent = "Loading cached model artifact…";
        const cachedBlob = await cached.blob();
        if (cachedBlob.size > MAX_ARTIFACT_BYTES) throw new Error("Cached model artifact exceeds the 516 MiB limit.");
        buffer = await cachedBlob.arrayBuffer();
        modelProgress.value = 100;
      } else {
        modelStatus.textContent = "Downloading model artifact…";
        const response = await fetch(url, {
          signal: controller.signal,
          cache: "no-store",
          credentials: "omit",
          referrerPolicy: "no-referrer"
        });
        if (!response.ok) throw new Error("Model download returned HTTP " + response.status);
        const total = Number(response.headers.get("content-length")) || 0;
        if (total > MAX_ARTIFACT_BYTES) throw new Error("Model artifact exceeds the 516 MiB download limit.");
        if (!response.body || !response.body.getReader) {
          buffer = await response.arrayBuffer();
          if (buffer.byteLength > MAX_ARTIFACT_BYTES) throw new Error("Model artifact exceeds the 516 MiB download limit.");
          modelProgress.value = 100;
        } else {
          const reader = response.body.getReader();
          const chunks = [];
          let received = 0;
          while (true) {
            const part = await reader.read();
            if (part.done) break;
            chunks.push(part.value);
            received += part.value.byteLength;
            if (received > MAX_ARTIFACT_BYTES) {
              await reader.cancel();
              throw new Error("Model artifact exceeds the 516 MiB download limit.");
            }
            if (total > 0) modelProgress.value = Math.min(100, received / total * 100);
            modelStatus.textContent = total > 0
              ? "Downloading " + (received / 1048576).toFixed(1) + " / " + (total / 1048576).toFixed(1) + " MB"
              : "Downloaded " + (received / 1048576).toFixed(1) + " MB";
          }
          const joined = new Uint8Array(received);
          let offset = 0;
          for (const chunk of chunks) {
            joined.set(chunk, offset);
            offset += chunk.byteLength;
          }
          buffer = joined.buffer;
          modelProgress.value = 100;
        }
        shouldCache = true;
      }
      await initializeModel(buffer, new URL(url).pathname.split("/").pop() || "Downloaded model");
      if (shouldCache && cache) {
        try {
          await cache.put(url, new Response(buffer.slice(0), {
            headers: {
              "Content-Type": "application/octet-stream",
              "Content-Length": String(buffer.byteLength)
            }
          }));
        } catch {
          cacheNote = " The download succeeded, but browser storage could not cache this model.";
        }
      }
      if (cacheNote) modelStatus.textContent += cacheNote;
    } catch (error) {
      if (error.name === "AbortError") {
        modelStatus.textContent = "Model download cancelled.";
      } else {
        modelStatus.textContent = "Model download/load failed: " + error.message;
      }
    } finally {
      if (downloadController === controller) downloadController = null;
      $("cancel-model-download").disabled = true;
      $("load-model-url").disabled = false;
    }
  }

  async function clearCachedModel() {
    if ("caches" in globalThis) await caches.delete(MODEL_CACHE);
    if (engine && engine.runtime === "webgpu-f32-hybrid") engine.dispose();
    engine = null;
    modelFile.value = "";
    modelProgress.value = 0;
    modelStatus.textContent = "Cached model data cleared. Select or download a model to continue.";
    setMode("local");
  }

  async function useRemoteMode() {
    const value = apiInput.value.trim().replace(/\/+$/, "");
    const token = apiTokenInput.value;
    if (!value || !endpointIsAllowed(value)) {
      settingsError.textContent = "Enter a valid HTTPS personal endpoint URL (HTTP is allowed for localhost only).";
      return;
    }
    if (!token || token.length < 32) {
      settingsError.textContent = "Enter a strong endpoint bearer token (at least 32 characters).";
      return;
    }
    apiBase = value;
    apiToken = token;
    try {
      const response = await fetch(apiBase + "/health", {
        headers: { Authorization: "Bearer " + apiToken, Accept: "application/json" },
        credentials: "omit",
        referrerPolicy: "no-referrer"
      });
      if (!response.ok) throw new Error("Endpoint authentication/health check failed (HTTP " + response.status + ").");
      const data = await response.json();
      if (data.model_loaded !== true) throw new Error("Endpoint authenticated, but its model is not loaded.");
      try { localStorage.setItem("rid-gpt-personal-endpoint", apiBase); } catch {}
      apiTokenInput.value = "";
      setMode("remote");
    } catch (error) {
      apiToken = "";
      settingsError.textContent = error.message;
    }
  }

  function resetConversation() {
    if (chatController) {
      const active = chatController;
      chatController = null;
      active.abort();
    }
    requestInFlight = false;
    send.disabled = false;
    history = [];
    messages.replaceChildren();
    messages.classList.add("hidden");
    welcome.classList.remove("hidden");
    input.value = "";
    input.style.height = "auto";
    input.focus();
  }

  async function sendMessage(event) {
    event.preventDefault();
    const message = input.value.trim();
    if (!message || requestInFlight) return;
    if (mode === "local" && !engine) {
      showSettings("Load a local model artifact before sending a message.");
      return;
    }
    if (mode === "remote" && (!apiBase || !apiToken)) {
      showSettings("Reconnect your authenticated personal endpoint.");
      return;
    }

    requestInFlight = true;
    send.disabled = true;
    addMessage("user", message);
    input.value = "";
    input.style.height = "auto";
    const pending = addMessage("assistant", mode === "local" ? "Generating locally on this device…" : "Sending to your authenticated endpoint…", "pending");
    const controller = new AbortController();
    chatController = controller;
    let answer;
    let localPromptTokens = null;
    try {
      if (mode === "local") {
        const priorTurns = history.slice(-MAX_HISTORY_MESSAGES).map((turn) =>
          (turn.role === "user" ? "User: " : "RID-GPT: ") + turn.content
        );
        const localPrompt = priorTurns.concat(["User: " + message, "RID-GPT:"]).join("\n");
        localPromptTokens = engine.encode(localPrompt).slice(-engine.config.context_length);
        const generated = await engine.generate(localPromptTokens, 64);
        answer = engine.decode(generated.slice(localPromptTokens.length)).trim();
        if (!answer) answer = "The model produced no continuation. Try a different prompt.";
      } else {
        const response = await fetch(apiBase + "/api/chat", {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            Accept: "application/json",
            Authorization: "Bearer " + apiToken
          },
          body: JSON.stringify({ message, history }),
          credentials: "omit",
          referrerPolicy: "no-referrer",
          signal: controller.signal
        });
        let data;
        try { data = await response.json(); }
        catch { throw new Error("The endpoint returned an unreadable response."); }
        if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : "Endpoint returned HTTP " + response.status);
        if (typeof data.answer !== "string" || !data.answer.trim()) throw new Error("Endpoint returned an empty response.");
        answer = data.answer;
      }
      pending.classList.remove("pending");
      pending.querySelector(".bubble").textContent = answer;
      history.push({ role: "user", content: message }, { role: "assistant", content: answer });
      history = history.slice(-MAX_HISTORY_MESSAGES);
    } catch (error) {
      if (mode === "local" && engine && engine.runtime === "webgpu-f32-hybrid"
        && (engine.lost || engine.failed) && engine.reference) {
        engine = engine.reference;
        setStatus("online", "Local model ready", "WebGPU failed; continued with CPU reference");
        try {
          const generated = engine.generate(localPromptTokens, 64);
          answer = engine.decode(generated.slice(localPromptTokens.length)).trim();
          pending.classList.remove("pending");
          pending.querySelector(".bubble").textContent = answer || "The model produced no continuation. Try a different prompt.";
          history.push({ role: "user", content: message }, { role: "assistant", content: answer });
          history = history.slice(-MAX_HISTORY_MESSAGES);
          return;
        } catch (fallbackError) {
          error = fallbackError;
        }
      }
      pending.classList.remove("pending");
      pending.classList.add("error");
      pending.querySelector(".bubble").textContent = "RID-GPT could not respond: " + error.message;
    } finally {
      if (chatController === controller) {
        chatController = null;
        requestInFlight = false;
        send.disabled = false;
        input.focus();
      }
    }
  }

  $("settings-toggle").addEventListener("click", (event) => showSettings("", event.currentTarget));
  $("mobile-settings").addEventListener("click", (event) => showSettings("", event.currentTarget));
  $("settings-close").addEventListener("click", closeSettings);
  $("new-chat").addEventListener("click", resetConversation);
  $("mobile-new-chat").addEventListener("click", resetConversation);
  modelFile.addEventListener("change", () => loadSelectedFile(modelFile.files && modelFile.files[0]));
  $("load-model-url").addEventListener("click", downloadModel);
  $("cancel-model-download").addEventListener("click", () => {
    if (downloadController) downloadController.abort();
  });
  $("clear-model").addEventListener("click", clearCachedModel);
  $("clear-history").addEventListener("click", resetConversation);
  $("use-remote").addEventListener("click", useRemoteMode);
  $("use-local").addEventListener("click", () => {
    apiToken = "";
    apiTokenInput.value = "";
    setMode("local");
  });

  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && !settings.classList.contains("hidden")) closeSettings();
  });
  document.querySelectorAll("[data-prompt]").forEach((button) => {
    button.addEventListener("click", () => {
      input.value = button.dataset.prompt;
      input.focus();
      input.dispatchEvent(new Event("input"));
    });
  });
  input.addEventListener("input", () => {
    input.style.height = "auto";
    input.style.height = Math.min(input.scrollHeight, 180) + "px";
  });
  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      form.requestSubmit();
    }
  });
  form.addEventListener("submit", sendMessage);

  if ("serviceWorker" in navigator && location.protocol === "https:") {
    navigator.serviceWorker.register("./sw.js").catch(() => {});
  }
})();
