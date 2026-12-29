(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const apiInput = $("api-url");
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

  const STORAGE_KEY = "rid-gpt-api-url";
  const MAX_HISTORY_MESSAGES = 12;
  let apiBase = readStoredEndpoint();
  let history = [];
  let requestInFlight = false;
  let chatController = null;
  let healthController = null;
  let settingsOpener = null;

  apiInput.value = apiBase;

  function readStoredEndpoint() {
    try { return localStorage.getItem(STORAGE_KEY) || ""; }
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

  function showSettings(message = "", opener = null) {
    if (opener) settingsOpener = opener;
    settings.classList.remove("hidden");
    $("settings-toggle").setAttribute("aria-expanded", "true");
    $("mobile-settings").setAttribute("aria-expanded", "true");
    settingsError.textContent = message;
    apiInput.focus();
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

  async function checkHealth() {
    if (!apiBase) {
      setStatus("", "API not configured", "Connect a RID-GPT server");
      return;
    }
    if (healthController) healthController.abort();
    const controller = new AbortController();
    healthController = controller;
    let timedOut = false;
    const timeout = setTimeout(() => {
      timedOut = true;
      controller.abort();
    }, 7000);
    setStatus("", "Checking connection", apiBase);

    try {
      const response = await fetch(apiBase + "/health", {
        method: "GET",
        headers: { Accept: "application/json" },
        signal: controller.signal
      });
      if (!response.ok) throw new Error("Health check returned HTTP " + response.status);
      const data = await response.json();
      if (healthController !== controller) return;
      if (data.model_loaded === true) {
        setStatus("online", "Model online", "RID-GPT is ready");
      } else {
        setStatus("offline", "Model not loaded", "API reachable · checkpoint unavailable");
      }
    } catch (error) {
      // An older, superseded health check must never overwrite a newer result.
      if (healthController !== controller) return;
      if (timedOut) {
        setStatus("offline", "Connection timed out", "Check the API server");
      } else {
        setStatus("offline", "API unreachable", "Check the endpoint and server");
      }
    } finally {
      clearTimeout(timeout);
      if (healthController === controller) healthController = null;
    }
  }

  function saveEndpoint() {
    const value = apiInput.value.trim().replace(/\/+$/, "");
    if (!value || !endpointIsAllowed(value)) {
      settingsError.textContent = "Enter a valid HTTPS API URL (HTTP is allowed for localhost only).";
      return;
    }
    apiBase = value;
    try { localStorage.setItem(STORAGE_KEY, apiBase); }
    catch { settingsError.textContent = "The browser could not save this setting. Check storage permissions."; return; }
    closeSettings();
    checkHealth();
  }

  function resetConversation() {
    if (chatController) {
      const activeController = chatController;
      chatController = null;
      activeController.abort();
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

    if (!apiBase) {
      showSettings("Connect your RID-GPT API before sending a message.");
      return;
    }

    requestInFlight = true;
    send.disabled = true;
    addMessage("user", message);
    input.value = "";
    input.style.height = "auto";
    const pending = addMessage("assistant", "Generating a response…", "pending");

    const controller = new AbortController();
    chatController = controller;
    const timeout = setTimeout(() => controller.abort(), 90000);
    try {
      const response = await fetch(apiBase + "/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "application/json" },
        body: JSON.stringify({ message, history }),
        signal: controller.signal
      });
      let data;
      try { data = await response.json(); }
      catch { throw new Error("The API returned an unreadable response."); }
      if (!response.ok) {
        const detail = typeof data.detail === "string" ? data.detail : "The API returned HTTP " + response.status;
        throw new Error(detail);
      }
      if (typeof data.answer !== "string" || !data.answer.trim()) {
        throw new Error("RID-GPT returned an empty response.");
      }
      pending.classList.remove("pending");
      pending.querySelector(".bubble").textContent = data.answer;
      history.push({ role: "user", content: message }, { role: "assistant", content: data.answer });
      history = history.slice(-MAX_HISTORY_MESSAGES);
    } catch (error) {
      pending.classList.remove("pending");
      pending.classList.add("error");
      const detail = error.name === "AbortError"
        ? "The request timed out. The model may still be loading or generating."
        : error.message;
      pending.querySelector(".bubble").textContent = "RID-GPT could not respond: " + detail;
    } finally {
      clearTimeout(timeout);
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
  settings.addEventListener("submit", (event) => {
    event.preventDefault();
    saveEndpoint();
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && !settings.classList.contains("hidden")) closeSettings();
  });
  $("new-chat").addEventListener("click", resetConversation);
  $("mobile-new-chat").addEventListener("click", resetConversation);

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

  checkHealth();
})();