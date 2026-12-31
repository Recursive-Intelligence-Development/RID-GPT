(() => {
  "use strict";

  document.querySelectorAll("[data-copy-install]").forEach((button) => {
    button.addEventListener("click", async () => {
      const code = button.closest(".install-card")?.querySelector("pre code");
      if (!code) return;

      const commands = code.textContent.trim();
      const originalLabel = button.textContent;
      try {
        if (!navigator.clipboard?.writeText) {
          throw new Error("Clipboard API unavailable");
        }
        await navigator.clipboard.writeText(commands);
      } catch {
        const temporary = document.createElement("textarea");
        temporary.value = commands;
        temporary.setAttribute("readonly", "");
        temporary.style.position = "fixed";
        temporary.style.opacity = "0";
        document.body.appendChild(temporary);
        temporary.select();
        const copied = document.execCommand("copy");
        temporary.remove();
        if (!copied) {
          button.textContent = "Select commands";
          window.setTimeout(() => { button.textContent = originalLabel; }, 1800);
          return;
        }
      }

      button.textContent = "Copied";
      button.disabled = true;
      window.setTimeout(() => {
        button.textContent = originalLabel;
        button.disabled = false;
      }, 1600);
    });
  });
})();
