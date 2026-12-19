(() => {
  "use strict";

  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  const runButton = document.getElementById("demo-run");
  const resetButton = document.getElementById("demo-reset");
  const status = document.getElementById("demo-status");
  const flow = document.querySelector(".demo-flow");
  const sourceMessages = Array.from(document.querySelectorAll(".demo-message"));
  const initialStatus = status ? status.textContent : "";
  let timers = [];
  let running = false;

  function clearTimers() {
    timers.forEach((timer) => window.clearTimeout(timer));
    timers = [];
  }

  function clearLane(lane) {
    if (!lane) return;
    const container = lane.querySelector(".conversation-messages");
    if (!container) return;
    container.replaceChildren();
    const placeholder = document.createElement("p");
    placeholder.className = "empty-lane";
    placeholder.textContent = lane.id === "conversation-a"
      ? "Planning messages appear here."
      : "Budget messages appear here.";
    container.appendChild(placeholder);
  }

  function resetDemo() {
    clearTimers();
    running = false;
    sourceMessages.forEach((message) => message.classList.remove("is-active", "is-complete"));
    clearLane(document.getElementById("conversation-a"));
    clearLane(document.getElementById("conversation-b"));
    if (status) status.textContent = initialStatus;
    if (runButton) {
      runButton.disabled = false;
      runButton.innerHTML = 'Run example <span aria-hidden="true">→</span>';
    }
    if (resetButton) resetButton.disabled = false;
    if (flow) flow.classList.remove("is-running");
  }

  function addOutput(message) {
    const conversation = message.dataset.conversation;
    const lane = document.getElementById(`conversation-${conversation}`);
    const container = lane ? lane.querySelector(".conversation-messages") : null;
    if (!container) return;
    const placeholder = container.querySelector(".empty-lane");
    if (placeholder) placeholder.remove();

    const output = document.createElement("div");
    output.className = "output-message";
    const metadata = document.createElement("span");
    metadata.textContent = `${message.dataset.index} · ${message.dataset.person}`;
    const text = document.createElement("p");
    text.textContent = message.dataset.text || "";
    output.append(metadata, text);
    container.appendChild(output);
  }

  function finishDemo() {
    running = false;
    sourceMessages.forEach((message) => {
      message.classList.remove("is-active");
      message.classList.add("is-complete");
    });
    if (status) {
      status.textContent = "Complete: every input index occurs exactly once. The two predicted conversations retain their source message order.";
    }
    if (runButton) {
      runButton.disabled = false;
      runButton.innerHTML = 'Run again <span aria-hidden="true">↻</span>';
    }
    if (flow) flow.classList.remove("is-running");
  }

  function showMessage(message, step) {
    sourceMessages.forEach((item, index) => {
      item.classList.toggle("is-active", index === step);
      if (index < step) item.classList.add("is-complete");
    });
    addOutput(message);
    if (status) {
      status.textContent = `Assigned message ${message.dataset.index} to ${message.dataset.conversation === "a" ? "conversation_0" : "conversation_1"}. Strict validation checks the complete partition after inference.`;
    }
  }

  function runDemo() {
    if (running || !runButton) return;
    resetDemo();
    running = true;
    runButton.disabled = true;
    runButton.textContent = "Running…";
    if (flow) flow.classList.add("is-running");

    if (reducedMotion) {
      sourceMessages.forEach((message, step) => showMessage(message, step));
      finishDemo();
      return;
    }

    sourceMessages.forEach((message, step) => {
      timers.push(window.setTimeout(() => showMessage(message, step), step * 420));
    });
    timers.push(window.setTimeout(finishDemo, sourceMessages.length * 420 + 150));
  }

  if (runButton) runButton.addEventListener("click", runDemo);
  if (resetButton) resetButton.addEventListener("click", resetDemo);

  const qualitySection = document.querySelector(".quality-section");
  const metricChart = document.getElementById("metric-chart");
  if (qualitySection && metricChart && !reducedMotion && "IntersectionObserver" in window) {
    metricChart.classList.add("animate");
    qualitySection.classList.add("animate-gauges");
    const qualityObserver = new IntersectionObserver((entries, observer) => {
      entries.forEach((entry) => {
        if (!entry.isIntersecting) return;
        metricChart.classList.add("is-visible");
        qualitySection.classList.add("is-visible");
        observer.disconnect();
      });
    }, { threshold: 0.18 });
    qualityObserver.observe(qualitySection);
  } else {
    if (metricChart) metricChart.classList.add("is-visible");
    if (qualitySection) qualitySection.classList.add("is-visible");
  }

  const numberFormatter = new Intl.NumberFormat("en-US");
  function setFinalValue(element) {
    const target = Number(element.dataset.count);
    element.textContent = numberFormatter.format(target);
  }

  function animateNumber(element) {
    const target = Number(element.dataset.count);
    if (!Number.isFinite(target)) return;
    if (reducedMotion) {
      setFinalValue(element);
      return;
    }
    const duration = 1100;
    const started = performance.now();
    function frame(now) {
      const progress = Math.min((now - started) / duration, 1);
      const eased = 1 - Math.pow(1 - progress, 3);
      element.textContent = numberFormatter.format(Math.round(target * eased));
      if (progress < 1) window.requestAnimationFrame(frame);
    }
    window.requestAnimationFrame(frame);
  }

  const counted = new WeakSet();
  function animateVisibleNumbers(entries, observer) {
    entries.forEach((entry) => {
      if (!entry.isIntersecting || counted.has(entry.target)) return;
      counted.add(entry.target);
      animateNumber(entry.target);
      observer.unobserve(entry.target);
    });
  }

  const counters = Array.from(document.querySelectorAll("[data-count]"));
  if (!reducedMotion && "IntersectionObserver" in window) {
    const counterObserver = new IntersectionObserver(animateVisibleNumbers, { threshold: 0.4 });
    counters.forEach((counter) => counterObserver.observe(counter));
  } else {
    counters.forEach(setFinalValue);
  }

  const progressBar = document.getElementById("scroll-progress");
  let scrollFrame = null;
  function updateScrollProgress() {
    scrollFrame = null;
    if (!progressBar) return;
    const available = document.documentElement.scrollHeight - window.innerHeight;
    const progress = available > 0 ? Math.min(window.scrollY / available, 1) : 0;
    progressBar.style.width = `${progress * 100}%`;
  }
  window.addEventListener("scroll", () => {
    if (scrollFrame !== null) return;
    scrollFrame = window.requestAnimationFrame(updateScrollProgress);
  }, { passive: true });
  window.addEventListener("resize", updateScrollProgress);
  updateScrollProgress();

  const copyButton = document.getElementById("copy-command");
  const command = document.getElementById("validation-command");
  function fallbackCopy(text) {
    const area = document.createElement("textarea");
    area.value = text;
    area.setAttribute("readonly", "");
    area.style.position = "fixed";
    area.style.opacity = "0";
    document.body.appendChild(area);
    area.select();
    const copied = document.execCommand("copy");
    area.remove();
    return copied;
  }

  if (copyButton && command) {
    copyButton.addEventListener("click", async () => {
      const text = command.textContent || "";
      let copied = false;
      try {
        if (navigator.clipboard) {
          await navigator.clipboard.writeText(text);
          copied = true;
        } else {
          copied = fallbackCopy(text);
        }
      } catch (_error) {
        copied = fallbackCopy(text);
      }
      copyButton.textContent = copied ? "Copied ✓" : "Select command";
      window.setTimeout(() => { copyButton.textContent = "Copy command"; }, 1600);
    });
  }
})();
