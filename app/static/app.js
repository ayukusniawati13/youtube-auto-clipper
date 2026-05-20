(() => {
  const form = document.getElementById("job-form");
  const urlInput = document.getElementById("url");
  const numInput = document.getElementById("num_clips");
  const minInput = document.getElementById("min_duration");
  const maxInput = document.getElementById("max_duration");
  const submitBtn = document.getElementById("submit-btn");
  const formError = document.getElementById("form-error");

  const statusCard = document.getElementById("status-card");
  const statusMeta = document.getElementById("status-meta");
  const statusMessage = document.getElementById("status-message");
  const progressBar = document.getElementById("progress-bar");

  const resultsCard = document.getElementById("results-card");
  const resultsTitle = document.getElementById("results-title");
  const resultsMeta = document.getElementById("results-meta");
  const clipsList = document.getElementById("clips-list");

  let pollHandle = null;

  function showError(msg) {
    formError.textContent = msg;
    formError.classList.remove("hidden");
  }
  function clearError() {
    formError.textContent = "";
    formError.classList.add("hidden");
  }

  function fmtTime(sec) {
    sec = Math.max(0, Math.round(sec));
    const m = Math.floor(sec / 60);
    const s = sec % 60;
    return `${m}:${s.toString().padStart(2, "0")}`;
  }

  function renderClips(job) {
    clipsList.innerHTML = "";
    if (!job.clips || job.clips.length === 0) {
      return;
    }
    for (const c of job.clips) {
      const li = document.createElement("li");
      li.className = "clip";
      const videoUrl = `/api/jobs/${job.job_id}/clips/${c.clip_id}`;
      li.innerHTML = `
        <p class="clip-title"></p>
        <p class="clip-meta"></p>
        <video controls preload="metadata" src="${videoUrl}"></video>
        <div class="clip-actions">
          <a href="${videoUrl}" download>Download</a>
          <span class="muted">score ${c.score.toFixed(2)}</span>
        </div>
      `;
      li.querySelector(".clip-title").textContent = c.title || `Clip @ ${fmtTime(c.start)}`;
      li.querySelector(".clip-meta").textContent =
        `${fmtTime(c.start)} \u2192 ${fmtTime(c.end)} \u00b7 ${c.duration.toFixed(1)}s`;
      clipsList.appendChild(li);
    }
  }

  function renderStatus(job) {
    statusCard.classList.remove("hidden");
    const meta = [];
    if (job.video_title) meta.push(job.video_title);
    if (job.video_duration) meta.push(`${fmtTime(job.video_duration)} long`);
    statusMeta.textContent = meta.join(" \u00b7 ");
    statusMessage.textContent = `${job.status} \u00b7 ${job.message}`;
    statusMessage.className = "";
    if (job.status === "failed") statusMessage.className = "status-failed";
    if (job.status === "done") statusMessage.className = "status-done";
    progressBar.style.width = `${Math.round(job.progress * 100)}%`;

    if (job.clips && job.clips.length > 0) {
      resultsCard.classList.remove("hidden");
      resultsTitle.textContent =
        job.status === "done" ? `Clips (${job.clips.length})` : `Clips so far (${job.clips.length})`;
      resultsMeta.textContent = job.video_title ? `from "${job.video_title}"` : "";
      renderClips(job);
    }

    if (job.status === "failed") {
      const msg = job.error || "unknown error";
      statusMessage.textContent = `failed: ${msg}`;
    }
  }

  async function pollJob(jobId) {
    try {
      const res = await fetch(`/api/jobs/${jobId}`);
      if (!res.ok) {
        const errBody = await res.json().catch(() => ({}));
        throw new Error(errBody.detail || `HTTP ${res.status}`);
      }
      const job = await res.json();
      renderStatus(job);
      if (job.status === "done" || job.status === "failed") {
        clearInterval(pollHandle);
        pollHandle = null;
        submitBtn.disabled = false;
      }
    } catch (e) {
      console.error("poll failed", e);
    }
  }

  form.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    clearError();
    const url = urlInput.value.trim();
    if (!url) {
      showError("Please paste a YouTube URL");
      return;
    }
    submitBtn.disabled = true;
    statusMessage.textContent = "Submitting…";
    progressBar.style.width = "0%";
    statusCard.classList.remove("hidden");
    resultsCard.classList.add("hidden");
    clipsList.innerHTML = "";

    try {
      const res = await fetch("/api/jobs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          url,
          num_clips: parseInt(numInput.value, 10) || undefined,
          min_duration: parseInt(minInput.value, 10) || undefined,
          max_duration: parseInt(maxInput.value, 10) || undefined,
        }),
      });
      if (!res.ok) {
        const errBody = await res.json().catch(() => ({}));
        throw new Error(errBody.detail || `HTTP ${res.status}`);
      }
      const data = await res.json();
      const jobId = data.job_id;
      statusMessage.textContent = "Job started, fetching status…";
      pollJob(jobId);
      pollHandle = setInterval(() => pollJob(jobId), 1500);
    } catch (e) {
      showError(e.message || String(e));
      submitBtn.disabled = false;
      statusCard.classList.add("hidden");
    }
  });
})();
