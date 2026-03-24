// Background service worker - coordinates captcha solving across tabs
// Only one tab solves at a time to prevent invalidation

const queue = []; // Tab IDs waiting to solve
let currentTabId = null; // Tab currently solving
let processing = false;

// Process the next tab in queue
async function processNext() {
  if (processing || queue.length === 0) {
    return;
  }

  processing = true;
  currentTabId = queue.shift();

  console.log(`[Captcha Queue] Processing tab ${currentTabId}, ${queue.length} remaining`);

  try {
    // Tell the tab it can solve now
    await chrome.tabs.sendMessage(currentTabId, { action: "solve" });
  } catch (e) {
    console.log(`[Captcha Queue] Tab ${currentTabId} no longer available`);
    processing = false;
    currentTabId = null;
    processNext();
  }
}

// Handle messages from content scripts
chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  const tabId = sender.tab?.id;

  if (!tabId) {
    sendResponse({ success: false });
    return;
  }

  switch (message.action) {
    case "register":
      // Tab has a captcha and wants to join the queue
      if (!queue.includes(tabId) && tabId !== currentTabId) {
        queue.push(tabId);
        console.log(`[Captcha Queue] Tab ${tabId} registered, queue length: ${queue.length}`);
      }
      // Tell tab its position
      sendResponse({
        position: tabId === currentTabId ? 0 : queue.indexOf(tabId) + 1,
        total: queue.length + (currentTabId ? 1 : 0),
      });
      // Start processing if not already
      if (!processing) {
        processNext();
      }
      break;

    case "done":
      // Tab finished solving (success or fail)
      console.log(`[Captcha Queue] Tab ${tabId} done, success: ${message.success}`);
      if (tabId === currentTabId) {
        currentTabId = null;
        processing = false;
        // Process next after a small delay
        setTimeout(processNext, 500);
      }
      sendResponse({ success: true });
      break;

    case "unregister":
      // Tab is closing or navigating away
      const idx = queue.indexOf(tabId);
      if (idx > -1) {
        queue.splice(idx, 1);
        console.log(`[Captcha Queue] Tab ${tabId} unregistered`);
      }
      if (tabId === currentTabId) {
        currentTabId = null;
        processing = false;
        processNext();
      }
      sendResponse({ success: true });
      break;

    case "getStatus":
      sendResponse({
        position: tabId === currentTabId ? 0 : queue.indexOf(tabId) + 1,
        total: queue.length + (currentTabId ? 1 : 0),
        isCurrentTab: tabId === currentTabId,
      });
      break;

    default:
      sendResponse({ success: false });
  }

  return true; // Keep channel open for async response
});

// Clean up when tabs are closed
chrome.tabs.onRemoved.addListener((tabId) => {
  const idx = queue.indexOf(tabId);
  if (idx > -1) {
    queue.splice(idx, 1);
    console.log(`[Captcha Queue] Tab ${tabId} closed, removed from queue`);
  }
  if (tabId === currentTabId) {
    currentTabId = null;
    processing = false;
    processNext();
  }
});

console.log("[Captcha Queue] Background service worker started");
