const API_URL = "https://phishing-url-checker-xqpe.onrender.com/predict";

// Read the currently active tab URL in the current browser window without fetching the page.
async function getActiveTabUrl() {
  const tabs = await chrome.tabs.query({ active: true, currentWindow: true });
  if (!tabs || tabs.length === 0) {
    return "";
  }
  return tabs[0].url || tabs[0].pendingUrl || "";
}

// Send the active tab URL string as JSON to the prediction API.
async function requestPrediction(urlStr) {
  const response = await fetch(API_URL, {
    method: "POST",
    headers: {
      "Content-Type": "application/json"
    },
    body: JSON.stringify({ url: urlStr })
  });

  const data = await response.json();
  if (!response.ok) {
    throw new Error(data.error || `HTTP error ${response.status}`);
  }
  return data;
}

document.addEventListener("DOMContentLoaded", async () => {
  const urlBox = document.getElementById("urlBox");
  const resultBox = document.getElementById("resultBox");
  const checkBtn = document.getElementById("checkBtn");

  const activeUrl = await getActiveTabUrl();
  urlBox.textContent = activeUrl || "(No readable tab URL found)";

  checkBtn.addEventListener("click", async () => {
    const currentUrl = urlBox.textContent.trim();
    if (!currentUrl || currentUrl === "(No readable tab URL found)") {
      resultBox.textContent = "Cannot check: no valid tab URL available.";
      return;
    }

    checkBtn.disabled = true;
    resultBox.textContent = "Checking via server...";

    try {
      const result = await requestPrediction(currentUrl);
      const isPhishing = result.label === "phishing";
      const labelClass = isPhishing ? "label-phishing" : "label-safe";
      const probPct = (Number(result.probability) * 100).toFixed(2);

      // Use textContent/DOM nodes safely so untrusted URLs never execute as HTML.
      resultBox.textContent = "";

      const verdictLine = document.createElement("div");
      const verdictPrefix = document.createElement("strong");
      verdictPrefix.textContent = "Prediction: ";
      const verdictSpan = document.createElement("span");
      verdictSpan.className = labelClass;
      verdictSpan.textContent = String(result.label).toUpperCase();
      verdictLine.appendChild(verdictPrefix);
      verdictLine.appendChild(verdictSpan);

      const probLine = document.createElement("div");
      probLine.textContent = `Phishing Probability: ${probPct}%`;

      const cleanedLine = document.createElement("div");
      cleanedLine.textContent = `Cleaned Text: ${result.cleaned_url}`;

      resultBox.appendChild(verdictLine);
      resultBox.appendChild(probLine);
      resultBox.appendChild(cleanedLine);
    } catch (err) {
      resultBox.textContent = `Error: ${err.message} (Check that the API server is online)`;
    } finally {
      checkBtn.disabled = false;
    }
  });
});
