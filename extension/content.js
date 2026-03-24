// Captcha Auto-Solver Content Script
// Registers with background script and waits for turn to solve

const SERVER_URL = "http://localhost:8765";
const CAPTCHA_SELECTOR = "#dle-captcha img";
const INPUT_SELECTOR = "#sec_code";
const FORM_SELECTOR = "#getlink";
const DOWNLOAD_SELECTORS = [
  "a.btn[href*='/video/']",
  "a[href*='/video/']",
  "a.btn[href*='/photos/']",
  "a[href*='/photos/']",
  "a.btn[href*='download']",
];

let registered = false;
let solving = false;
let statusDiv = null;

// Create status indicator
function createStatusIndicator() {
  if (statusDiv) return;

  statusDiv = document.createElement("div");
  statusDiv.id = "captcha-solver-status";
  statusDiv.style.cssText = `
    position: fixed;
    top: 10px;
    right: 10px;
    padding: 8px 12px;
    background: #333;
    color: #fff;
    font-family: monospace;
    font-size: 12px;
    border-radius: 4px;
    z-index: 99999;
    opacity: 0.9;
  `;
  document.body.appendChild(statusDiv);
}

// Update status display
function updateStatus(text, color = "#4CAF50") {
  createStatusIndicator();
  statusDiv.textContent = text;
  statusDiv.style.background = color;
}

// Convert image element to base64
async function imageToBase64(img) {
  const src = img.src;

  try {
    const response = await fetch(src);
    const blob = await response.blob();

    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onloadend = () => resolve(reader.result);
      reader.onerror = reject;
      reader.readAsDataURL(blob);
    });
  } catch (e) {
    const canvas = document.createElement("canvas");
    canvas.width = img.naturalWidth || img.width;
    canvas.height = img.naturalHeight || img.height;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(img, 0, 0);
    return canvas.toDataURL("image/png");
  }
}

// Send captcha to server and get solution
async function solveCaptcha(imageBase64) {
  try {
    const response = await fetch(`${SERVER_URL}/solve`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image: imageBase64 }),
    });

    if (!response.ok) {
      throw new Error(`Server error: ${response.status}`);
    }

    return await response.json();
  } catch (e) {
    console.error("[Captcha Solver] Server error:", e);
    return null;
  }
}

// Fill in the captcha input and submit
function fillAndSubmit(solution) {
  const input = document.querySelector(INPUT_SELECTOR);
  if (input) {
    input.value = solution;
    input.dispatchEvent(new Event("input", { bubbles: true }));
    console.log(`[Captcha Solver] Filled: ${solution}`);

    setTimeout(() => {
      const submitBtn = document.querySelector(`${FORM_SELECTOR} button[type="submit"]`);
      if (submitBtn) {
        console.log("[Captcha Solver] Auto-submitting...");
        submitBtn.click();
      }
    }, 100);

    return true;
  }
  return false;
}

// Refresh captcha image
function refreshCaptcha() {
  const captchaImg = document.querySelector(CAPTCHA_SELECTOR);
  if (captchaImg) {
    // Click to refresh, or append timestamp to force reload
    captchaImg.click();
  }
}

// Check if download button is visible
function findDownloadButton() {
  for (const selector of DOWNLOAD_SELECTORS) {
    const el = document.querySelector(selector);
    if (el && el.href) {
      return el;
    }
  }
  return null;
}

// Wait for download button to appear (returns true if found, false if timeout)
async function waitForDownloadButton(timeoutMs = 10000) {
  const startTime = Date.now();
  const checkInterval = 200;

  while (Date.now() - startTime < timeoutMs) {
    const btn = findDownloadButton();
    if (btn) {
      return true;
    }
    await new Promise((r) => setTimeout(r, checkInterval));
  }
  return false;
}

// Main solve function - called when it's our turn
async function doSolve() {
  if (solving) return;
  solving = true;

  const captchaImg = document.querySelector(CAPTCHA_SELECTOR);
  if (!captchaImg) {
    console.log("[Captcha Solver] No captcha found");
    notifyDone(false);
    solving = false;
    return;
  }

  updateStatus("Refreshing captcha...", "#2196F3");

  // Refresh captcha to get a fresh one (since old ones are invalidated)
  refreshCaptcha();

  // Wait for new captcha to load
  await new Promise((r) => setTimeout(r, 1000));

  updateStatus("Solving...", "#FF9800");

  try {
    const imageBase64 = await imageToBase64(captchaImg);
    const result = await solveCaptcha(imageBase64);

    if (result && result.success && result.solution) {
      updateStatus(`Trying: ${result.solution}`, "#FF9800");
      fillAndSubmit(result.solution);

      // Wait for download button to appear
      updateStatus(`Waiting for download...`, "#2196F3");
      const success = await waitForDownloadButton(10000);

      if (success) {
        updateStatus(`Done!`, "#4CAF50");
        notifyDone(true);
      } else {
        // Captcha was wrong, retry
        updateStatus("Wrong code, retrying...", "#f44336");
        solving = false;
        setTimeout(doSolve, 500);
        return;
      }
    } else {
      updateStatus("Model failed, retrying...", "#f44336");
      // Try again with a new captcha
      solving = false;
      setTimeout(doSolve, 500);
      return;
    }
  } catch (e) {
    console.error("[Captcha Solver] Error:", e);
    updateStatus("Error!", "#f44336");
    notifyDone(false);
  }

  solving = false;
}

// Notify background script we're done
function notifyDone(success) {
  chrome.runtime.sendMessage({ action: "done", success });
}

// Register with background script
function register() {
  const captchaImg = document.querySelector(CAPTCHA_SELECTOR);
  const form = document.querySelector(FORM_SELECTOR);

  if (!captchaImg || !form) {
    // No captcha on this page
    if (statusDiv) {
      statusDiv.remove();
      statusDiv = null;
    }
    return;
  }

  if (registered) return;
  registered = true;

  chrome.runtime.sendMessage({ action: "register" }, (response) => {
    if (response) {
      const pos = response.position;
      if (pos === 0) {
        updateStatus("Solving...", "#FF9800");
      } else {
        updateStatus(`Queue: #${pos}/${response.total}`, "#2196F3");
      }
    }
  });
}

// Listen for messages from background script
chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  if (message.action === "solve") {
    console.log("[Captcha Solver] It's our turn to solve!");
    doSolve();
    sendResponse({ success: true });
  }
  return true;
});

// Check server health
async function checkServer() {
  try {
    const response = await fetch(`${SERVER_URL}/health`);
    return response.ok;
  } catch (e) {
    return false;
  }
}

// Initialize
async function init() {
  console.log("[Captcha Solver] Content script loaded");

  const serverOk = await checkServer();
  if (!serverOk) {
    console.warn("[Captcha Solver] Server not running at", SERVER_URL);
    updateStatus("Server offline!", "#f44336");
    return;
  }

  // Register if there's a captcha
  register();

  // Watch for DOM changes
  const observer = new MutationObserver(() => {
    if (!registered) {
      register();
    }
  });

  observer.observe(document.body, {
    childList: true,
    subtree: true,
  });
}

// Unregister when leaving page
window.addEventListener("beforeunload", () => {
  if (registered) {
    chrome.runtime.sendMessage({ action: "unregister" });
  }
});

// Run when DOM is ready
if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", init);
} else {
  init();
}
