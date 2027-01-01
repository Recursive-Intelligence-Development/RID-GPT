(() => {
  "use strict";

  const copyText = async (value) => {
    if (navigator.clipboard?.writeText) {
      try {
        await navigator.clipboard.writeText(value);
        return true;
      } catch {
        // Fall through to the selection-based clipboard fallback.
      }
    }

    const temporary = document.createElement("textarea");
    temporary.value = value;
    temporary.setAttribute("readonly", "");
    temporary.style.position = "fixed";
    temporary.style.opacity = "0";
    document.body.appendChild(temporary);
    temporary.select();
    const copied = document.execCommand("copy");
    temporary.remove();
    return copied;
  };

  const setCopiedState = (button, originalLabel) => {
    button.textContent = "Copied";
    button.classList.add("is-copied");
    button.disabled = true;
    window.setTimeout(() => {
      button.textContent = originalLabel;
      button.classList.remove("is-copied");
      button.disabled = false;
    }, 1500);
  };

  document.querySelectorAll("[data-copy-install]").forEach((button) => {
    button.addEventListener("click", async () => {
      const code = button.closest(".install-card")?.querySelector("pre code");
      if (!code) return;
      const originalLabel = button.textContent.trim();
      const copied = await copyText(code.textContent.trim());
      if (copied) setCopiedState(button, originalLabel);
      else button.textContent = "Select commands";
    });
  });

  document.addEventListener("click", async (event) => {
    const button = event.target.closest("[data-copy-message]");
    if (!button) return;
    const originalLabel = button.textContent.trim();
    const copied = await copyText(button.dataset.copyMessage || "");
    if (copied) setCopiedState(button, originalLabel);
    else button.textContent = "Select text";
  });

  const transcript = document.querySelector("#demo-transcript");
  const form = document.querySelector("#demo-form");
  const input = document.querySelector("#demo-input");

  if (!transcript || !form || !input) return;

  const examples = [
    {
      match: /binary\s+search/i,
      answer: "Binary search finds an item in a sorted list by repeatedly checking the middle element. If the target is smaller, search the left half; if it is larger, search the right half. Each step cuts the remaining search space roughly in half, so the time complexity is O(log n). The list must be sorted first."
    },
    {
      match: /17\s*(?:×|x|\*)\s*24|17\s+multiplied\s+by\s+24/i,
      answer: "Break 24 into 20 + 4.\n\n17 × 20 = 340\n17 × 4 = 68\n340 + 68 = 408\n\nTherefore, 17 × 24 = 408. This uses the distributive property."
    },
    {
      match: /newton.*second\s+law|second\s+law.*newton/i,
      answer: "Newton's second law states that the net force on an object equals its mass multiplied by its acceleration: F = ma.\n\nFor example, applying a net force of 10 newtons to a 2 kg object produces an acceleration of 5 m/s², assuming the net force is constant."
    },
    {
      match: /modus\s+ponens/i,
      answer: "Modus ponens is a valid deductive rule:\n\n1. If P is true, then Q is true.\n2. P is true.\n3. Therefore, Q is true.\n\nExample: If a number is divisible by 4, it is even. 12 is divisible by 4. Therefore, 12 is even."
    }
  ];

  const addMessage = (role, content, copyable = false) => {
    const article = document.createElement("article");
    article.className = `demo-message ${role === "user" ? "demo-user" : "demo-assistant"}`;

    const meta = document.createElement("div");
    meta.className = "demo-message-meta";
    const author = document.createElement("span");
    author.textContent = role === "user" ? "YOU" : "RID-GPT";
    const kind = document.createElement("small");
    kind.textContent = role === "user" ? "PROMPT" : "SCRIPTED DEMO RESPONSE";
    meta.append(author, kind);

    const text = document.createElement("p");
    text.className = "demo-message-text";
    text.textContent = content;
    article.append(meta, text);

    if (copyable) {
      const actions = document.createElement("div");
      actions.className = "demo-message-actions";
      const button = document.createElement("button");
      button.type = "button";
      button.className = "copy-button";
      button.dataset.copyMessage = content;
      button.innerHTML = '<span aria-hidden="true">⧉</span> Copy answer';
      actions.append(button);
      article.append(actions);
    }

    transcript.append(article);
    transcript.scrollTop = transcript.scrollHeight;
  };

  const respond = (prompt) => {
    const example = examples.find((item) => item.match.test(prompt));
    if (example) {
      addMessage("assistant", example.answer, true);
      return;
    }
    addMessage(
      "assistant",
      "This demo is not connected to a live AI model, so it cannot answer arbitrary prompts. Try one of the sample prompts above to explore a scripted response."
    );
  };

  const sendPrompt = (prompt) => {
    const cleanPrompt = prompt.trim();
    if (!cleanPrompt) return;
    addMessage("user", cleanPrompt);
    input.value = "";
    window.setTimeout(() => respond(cleanPrompt), 220);
  };

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    sendPrompt(input.value);
  });

  document.querySelectorAll("[data-demo-prompt]").forEach((button) => {
    button.addEventListener("click", () => sendPrompt(button.dataset.demoPrompt || ""));
  });
})();
