(() => {
  const $ = (id) => document.getElementById(id);
  const apiInput = $("api-url"), settings = $("settings-panel");
  const form = $("chat-form"), input = $("message"), send = $("send");
  const messages = $("messages"), welcome = $("welcome");
  let apiBase = localStorage.getItem("rid-gpt-api-url") || "";
  let history = [];
  apiInput.value = apiBase;

  function setStatus(state, label) {
    const el = $("status-label");
    el.textContent = label;
    el.parentElement.className = "status " + state;
  }
  function render(role, content, isError = false) {
    welcome.classList.add("hidden");
    const item = document.createElement("div");
    item.className = "message " + role + (isError ? " error" : "");
    const avatar = document.createElement("div");
    avatar.className = "avatar";
    avatar.textContent = role === "user" ? "Y" : "R";
    const bubble = document.createElement("div");
    bubble.className = "bubble";
    bubble.textContent = content;
    item.append(avatar, bubble);
    messages.append(item);
    window.scrollTo({top: document.body.scrollHeight, behavior: "smooth"});
    return item;
  }
  async function health() {
    if (!apiBase) { setStatus("", "API not configured"); return; }
    try {
      const response = await fetch(apiBase.replace(/\/$/, "") + "/health", {signal: AbortSignal.timeout(7000)});
      if (!response.ok) throw new Error("API unavailable");
      const data = await response.json();
      setStatus(data.model_loaded ? "online" : "offline", data.model_loaded ? "Model online" : "API online · model not loaded");
    } catch { setStatus("offline", "API unreachable"); }
  }
  $("settings-toggle").addEventListener("click", () => settings.classList.toggle("hidden"));
  $("save-api").addEventListener("click", () => {
    apiBase = apiInput.value.trim().replace(/\/$/, "");
    localStorage.setItem("rid-gpt-api-url", apiBase);
    settings.classList.add("hidden");
    health();
  });
  $("new-chat").addEventListener("click", () => {
    history = []; messages.replaceChildren(); welcome.classList.remove("hidden"); input.focus();
  });
  document.querySelectorAll(".suggestion").forEach(button => button.addEventListener("click", () => {
    input.value = button.textContent; input.focus();
  }));
  input.addEventListener("input", () => {
    input.style.height = "auto";
    input.style.height = Math.min(input.scrollHeight, 180) + "px";
  });
  form.addEventListener("submit", async event => {
    event.preventDefault();
    const message = input.value.trim();
    if (!message || send.disabled) return;
    if (!apiBase) { settings.classList.remove("hidden"); render("assistant", "Set your RID-GPT API endpoint in Settings before sending a message.", true); return; }
    render("user", message);
    input.value = ""; input.style.height = "auto"; send.disabled = true;
    const pending = render("assistant", "Thinking…");
    try {
      const response = await fetch(apiBase + "/api/chat", {
        method: "POST", headers: {"Content-Type":"application/json"},
        body: JSON.stringify({message, history})
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "The API returned an error.");
      pending.querySelector(".bubble").textContent = data.answer;
      history.push({role:"user",content:message},{role:"assistant",content:data.answer});
      history = history.slice(-12);
    } catch (error) {
      pending.classList.add("error");
      pending.querySelector(".bubble").textContent = "Couldn't reach RID-GPT: " + error.message;
    } finally { send.disabled = false; input.focus(); }
  });
  health();
})();