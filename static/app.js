/**
 * Deepfake Detection Assistant — Multi-Modal Forensic Platform
 * SPA Controller & Frontend Application Logic
 * Palette: Powder Blue (#A8C9C8), Pure White (#FFFFFF), Racing Orange (#F45B0B), Dark Charcoal (#1A242B)
 */

'use strict';

// ── Application State ────────────────────────────────────────────────────────
const AppState = {
  currentPage: 'dashboard',
  textAid: null,
  videoAid: null,
  imageAid: null,
  charts: {},
};

// ── Navigation & Routing ─────────────────────────────────────────────────────
function navigateTo(pageId) {
  const targetPage = document.getElementById(`page-${pageId}`);
  if (!targetPage) return;

  // Toggle active class on page sections
  document.querySelectorAll('.app-page').forEach(page => page.classList.remove('active'));
  targetPage.classList.add('active');

  // Toggle active state in sidebar nav items
  document.querySelectorAll('.nav-item').forEach(item => item.classList.remove('active'));
  const activeNav = document.querySelector(`.nav-item[data-page="${pageId}"]`);
  if (activeNav) activeNav.classList.add('active');

  // Update topbar breadcrumb
  const titles = {
    dashboard: 'Dashboard',
    text: 'Text Detection',
    video: 'Video Detection',
    image: 'Image Detection',
    history: 'Detection History',
    analytics: 'Analytics & Telemetry',
    settings: 'Settings & Models',
    about: 'About Project',
  };
  const titleEl = document.getElementById('topbarCurrent');
  if (titleEl) titleEl.textContent = titles[pageId] || pageId;

  AppState.currentPage = pageId;

  // Module-specific data loaders
  if (pageId === 'dashboard') loadDashboard();
  if (pageId === 'history') loadHistory();
  if (pageId === 'analytics') loadAnalytics();
  if (pageId === 'settings') loadSettings();

  // Scroll to top
  window.scrollTo({ top: 0, behavior: 'smooth' });
}

// Global click delegation for [data-page] elements
document.addEventListener('click', e => {
  const trigger = e.target.closest('[data-page]');
  if (!trigger) return;
  e.preventDefault();
  const page = trigger.dataset.page;
  navigateTo(page);

  // Close mobile sidebar if open
  const sidebar = document.getElementById('sidebar');
  if (sidebar && sidebar.classList.contains('mobile-open')) {
    sidebar.classList.remove('mobile-open');
  }
});

// Sidebar collapse & mobile menu toggles
const sidebar = document.getElementById('sidebar');
document.getElementById('sidebarCollapseBtn')?.addEventListener('click', () => {
  sidebar?.classList.toggle('collapsed');
});

document.getElementById('mobileMenuBtn')?.addEventListener('click', () => {
  sidebar?.classList.toggle('mobile-open');
});

// Close mobile sidebar on outer tap
document.addEventListener('click', e => {
  if (window.innerWidth <= 860 && sidebar?.classList.contains('mobile-open')) {
    if (!sidebar.contains(e.target) && !document.getElementById('mobileMenuBtn')?.contains(e.target)) {
      sidebar.classList.remove('mobile-open');
    }
  }
});

// ── Health Diagnostics on Startup ───────────────────────────────────────────
async function checkSystemHealth() {
  try {
    const res = await fetch('/api/health');
    const data = await res.json();

    // 1. Sidebar status dots
    updateDot('sbar-dot-video', data.video_model_ready);
    updateDot('sbar-dot-image', data.image_model_ready);

    // 2. Dashboard status cards
    updateRing('msc-video-ring', data.video_model_ready);
    updateRing('msc-image-ring', data.image_model_ready);

    const vDesc = document.getElementById('msc-video-desc');
    if (vDesc) {
      vDesc.textContent = data.video_model_ready
        ? 'Trained EfficientNet-B0 weights loaded. Temporal frame sampling active.'
        : 'Checkpoint model/deepfake_efficientnet_b0.pth missing. System is running in safe mode.';
    }

    const iDesc = document.getElementById('msc-image-desc');
    if (iDesc) {
      iDesc.textContent = data.image_model_ready
        ? 'Facial manipulation weights loaded. Ready for single-frame inference.'
        : 'Checkpoint missing. Image face-swap classification pending model training.';
    }

    // 3. Settings tab engine status
    const rlStatus = document.getElementById('settingsReportLabStatus');
    if (rlStatus) {
      rlStatus.innerHTML = data.reportlab_available
        ? '<b style="color: #10B981;">✓ ReportLab Engine Active</b> — PDF report generation fully operational.'
        : '<b style="color: #F45B0B;">✗ ReportLab Missing</b> — Install via <code>pip install reportlab</code> to enable PDF export.';
    }
  } catch (err) {
    console.warn('[HealthCheck] Could not reach backend:', err);
  }
}

function updateDot(id, isReady) {
  const el = document.getElementById(id);
  if (!el) return;
  el.classList.toggle('ready', Boolean(isReady));
}

function updateRing(id, isReady) {
  const el = document.getElementById(id);
  if (!el) return;
  el.classList.toggle('ready', Boolean(isReady));
}

// ── Dashboard Loader ────────────────────────────────────────────────────────
async function loadDashboard() {
  try {
    const res = await fetch('/api/stats');
    const data = await res.json();

    setElemText('stat-total', data.total ?? 0);
    setElemText('stat-text', data.text ?? 0);
    setElemText('stat-video', data.video ?? 0);
    setElemText('stat-image', data.image ?? 0);

    const tbody = document.getElementById('dash-recent-body');
    if (!tbody) return;

    if (!data.recent || data.recent.length === 0) {
      tbody.innerHTML = '<tr><td colspan="6" class="table-empty">No analyses performed yet. Use the launchpad above to begin.</td></tr>';
      return;
    }

    tbody.innerHTML = data.recent.map(r => {
      const isFake = (r.prediction || '').toLowerCase().includes('fake') || (r.prediction || '').toLowerCase().includes('manipulated') || (r.prediction || '').toLowerCase().includes('ai');
      const badgeClass = isFake ? 'badge fake' : 'badge real';
      const scoreStr = r.score !== null && r.score !== undefined ? `${Number(r.score).toFixed(1)}%` : '—';
      const typeStr = (r.type || 'text').toLowerCase();

      return `
        <tr>
          <td><span class="modality-pill ${typeStr}">${typeStr.toUpperCase()}</span></td>
          <td style="max-width: 240px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;" title="${escapeHtml(r.input_name)}">
            ${escapeHtml(r.input_name)}
          </td>
          <td><span class="${badgeClass}">${escapeHtml(r.prediction || '—')}</span></td>
          <td><strong style="font-family: var(--font-mono); color: var(--racing-orange);">${scoreStr}</strong></td>
          <td><small class="text-muted">${escapeHtml(r.created_at)}</small></td>
          <td>
            <button class="action-btn-sm" onclick="window.open('/api/report/${encodeURIComponent(r.id)}')">
              <span>⬇ PDF</span>
            </button>
          </td>
        </tr>
      `;
    }).join('');
  } catch (err) {
    console.warn('[Dashboard] Error fetching telemetry:', err);
  }
}

// ── TEXT DETECTION MODULE ───────────────────────────────────────────────────
const textInput = document.getElementById('textInput');
const charCountLabel = document.getElementById('charCountLabel');
const wordCountLabel = document.getElementById('wordCountLabel');

if (textInput) {
  textInput.addEventListener('input', () => {
    const raw = textInput.value;
    const chars = raw.length;
    const words = (raw.match(/\b[A-Za-z0-9'-]+\b/g) || []).length;
    if (charCountLabel) charCountLabel.textContent = `${chars.toLocaleString()} characters`;
    if (wordCountLabel) wordCountLabel.textContent = `${words.toLocaleString()} words`;
  });
}

// Load sample text
document.getElementById('textSampleBtn')?.addEventListener('click', () => {
  if (!textInput) return;
  textInput.value =
    "Artificial intelligence has fundamentally transformed the landscape of contemporary technological innovation. " +
    "Furthermore, large language models demonstrate remarkable capabilities in synthesizing coherent, contextually nuanced discourse. " +
    "It is important to note that such advancements have significant implications across multiple scientific and commercial industries. " +
    "Moreover, the continuous integration of neural architectures ensures that computational efficiencies are rigorously maintained. " +
    "This paradigm shift facilitates the automation of complex reasoning tasks with unprecedented consistency. " +
    "In conclusion, modern generative frameworks represent a pivotal milestone in algorithmic design, heralding new frontiers for human-machine synergy.";
  textInput.dispatchEvent(new Event('input'));
});

// Clear input
document.getElementById('textClearBtn')?.addEventListener('click', () => {
  if (textInput) {
    textInput.value = '';
    textInput.dispatchEvent(new Event('input'));
  }
  showTextState('empty');
});

// Analyze Text button
document.getElementById('analyzeTextBtn')?.addEventListener('click', async () => {
  const text = textInput?.value?.trim();
  if (!text) {
    alert('Please enter or paste some text to analyze.');
    return;
  }

  showTextState('loading');

  try {
    const res = await fetch('/api/text/analyze', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text }),
    });

    const data = await res.json();

    if (!res.ok || data.error) {
      alert(data.error || 'Failed to analyze text.');
      showTextState('empty');
      return;
    }

    AppState.textAid = data.analysis_id;
    renderTextResults(data);
    showTextState('result');
  } catch (err) {
    alert('Connection error. Please ensure the Flask backend is active.');
    showTextState('empty');
  }
});

function renderTextResults(d) {
  // Classification badge & verdict
  const badge = document.getElementById('textClassificationBadge');
  const banner = document.getElementById('textVerdictBanner');
  const title = document.getElementById('textVerdictTitle');
  const desc = document.getElementById('textVerdictDesc');

  const isAI = d.classification === 'Likely AI-generated';
  const isHuman = d.classification === 'Likely Human-written';

  if (badge) {
    badge.textContent = d.classification.toUpperCase();
    badge.className = `badge ${isAI ? 'fake' : isHuman ? 'real' : 'inconclusive'}`;
  }

  if (banner) {
    banner.className = `verdict-banner ${isAI ? 'fake' : isHuman ? 'real' : ''}`;
  }

  if (title) title.textContent = (d.classification || 'INCONCLUSIVE').toUpperCase();
  if (desc) {
    desc.textContent = isAI
      ? 'The text exhibits high structural uniformity, predictable token transitions, and typical LLM phrasing.'
      : isHuman
      ? 'The text exhibits natural burstiness in sentence length and varied lexical diversity characteristic of human authors.'
      : 'Stylometric indicators are balanced or the text is too short for definitive classification.';
  }

  // Probability meters
  const aiPct = d.ai_probability || 0;
  const humanPct = d.human_probability || 0;

  setElemText('aiPctVal', `${aiPct.toFixed(1)}%`);
  setElemText('humanPctVal', `${humanPct.toFixed(1)}%`);

  setMeterWidth('aiMeterFill', aiPct);
  setMeterWidth('humanMeterFill', humanPct);

  // Telemetry
  setElemText('t-words', d.word_count);
  setElemText('t-sents', d.sentence_count);
  setElemText('t-avglen', `${d.avg_sentence_length} w/s`);
  setElemText('t-burst', d.burstiness_score);
  setElemText('t-ttr', d.lexical_diversity);
  setElemText('t-conf', d.confidence_level);

  // Sentence-level breakdown
  const sList = document.getElementById('sentenceHighlightsList');
  if (sList && d.sentences) {
    sList.innerHTML = d.sentences.map(s => {
      const isSusp = s.is_suspicious || s.ai_score >= 0.55;
      const flagsHtml = (s.flags && s.flags.length)
        ? `<div class="sentence-flags-list">${s.flags.map(f => `<span class="flag-badge">${escapeHtml(f)}</span>`).join('')}</div>`
        : '';

      return `
        <div class="sentence-item ${isSusp ? 'flagged' : ''}">
          <span class="sentence-score-tag">AI Likelihood: ${(s.ai_score * 100).toFixed(0)}%</span>
          <div>${escapeHtml(s.text)}</div>
          ${flagsHtml}
        </div>
      `;
    }).join('');
  }

  // Warnings
  const wBox = document.getElementById('textWarningsContainer');
  if (wBox && d.warnings) {
    wBox.innerHTML = d.warnings.map(w => `<div class="warning-row">${escapeHtml(w)}</div>`).join('');
  }

  // Analysis ID tag
  const aidTag = document.getElementById('textAidTag');
  if (aidTag) aidTag.textContent = `Record ID: ${d.analysis_id}`;
}

function showTextState(state) {
  const empty = document.getElementById('textEmptyState');
  const loading = document.getElementById('textLoadingState');
  const results = document.getElementById('textResultsBody');

  empty?.classList.add('hidden');
  loading?.classList.add('hidden');
  results?.classList.add('hidden');

  if (state === 'empty') empty?.classList.remove('hidden');
  if (state === 'loading') loading?.classList.remove('hidden');
  if (state === 'result') results?.classList.remove('hidden');
}

// Download PDF button for Text
document.getElementById('textDownloadPdfBtn')?.addEventListener('click', () => {
  if (AppState.textAid) {
    window.open(`/api/report/${encodeURIComponent(AppState.textAid)}`, '_blank');
  } else {
    alert('Please complete an analysis first.');
  }
});

// ── VIDEO DETECTION MODULE ──────────────────────────────────────────────────
let selectedVideoFile = null;

setupDragDropUploader({
  inputElId: 'videoFileInput',
  dropTargetId: 'videoDropTarget',
  fileRowId: 'videoSelectedFileRow',
  badgeId: 'videoFileBadge',
  nameId: 'videoFileName',
  sizeId: 'videoFileSize',
  actionBtnId: 'analyzeVideoBtn',
  allowedExts: ['mp4', 'mov', 'avi', 'mkv', 'webm'],
  maxBytes: 100 * 1024 * 1024,
  onFileSelected: file => {
    selectedVideoFile = file;
    const previewWrap = document.getElementById('videoPreviewBox');
    const player = document.getElementById('videoPreviewElement');
    if (previewWrap && player) {
      player.src = URL.createObjectURL(file);
      previewWrap.classList.remove('hidden');
    }
  },
});

document.getElementById('videoClearFileBtn')?.addEventListener('click', () => {
  selectedVideoFile = null;
  resetUploadView('videoFileInput', 'videoDropTarget', 'videoSelectedFileRow', 'analyzeVideoBtn');
  const previewWrap = document.getElementById('videoPreviewBox');
  const player = document.getElementById('videoPreviewElement');
  if (previewWrap && player) {
    player.src = '';
    previewWrap.classList.add('hidden');
  }
  showVideoState('empty');
});

document.getElementById('analyzeVideoBtn')?.addEventListener('click', async () => {
  if (!selectedVideoFile) return;

  showVideoState('loading');
  setElemText('videoStateBadge', 'SCANNING');

  const formData = new FormData();
  formData.append('video', selectedVideoFile);

  try {
    const res = await fetch('/api/video/analyze', {
      method: 'POST',
      body: formData,
    });

    const data = await res.json();

    if (!res.ok) {
      showVideoError(data);
      return;
    }

    AppState.videoAid = data.analysis_id;
    renderVideoResults(data);
    showVideoState('result');
    setElemText('videoStateBadge', 'VERIFIED');
  } catch (err) {
    showVideoError({ error: 'Connection failure. Flask server may be restarting or offline.' });
  }
});

function renderVideoResults(d) {
  const isManipulated = d.label === 'Likely Manipulated' || d.label === 'Potential Deepfake';
  const isReal = d.label === 'Likely Authentic' || d.label === 'Likely Real';

  const banner = document.getElementById('videoVerdictBanner');
  const badge = document.getElementById('videoVerdictBadge');
  const title = document.getElementById('videoVerdictTitle');
  const desc = document.getElementById('videoVerdictDesc');
  const scoreEl = document.getElementById('videoHeadlineScore');

  if (banner) {
    banner.className = `verdict-banner ${isManipulated ? 'fake' : isReal ? 'real' : ''}`;
  }

  const primaryScore = d.primary_score !== undefined ? d.primary_score : (d.manipulated_likelihood || 0);
  if (scoreEl) scoreEl.textContent = `${primaryScore.toFixed(1)}%`;

  if (badge) {
    badge.className = `badge ${isManipulated ? 'badge-fake' : isReal ? 'badge-real' : ''}`;
    badge.textContent = (d.label || 'INCONCLUSIVE').toUpperCase();
  }

  if (title) title.textContent = (d.label || 'INCONCLUSIVE').toUpperCase();
  if (desc) {
    desc.textContent = isManipulated
      ? 'Temporal consensus analysis detected multi-frame facial synthesis and boundary blending artifacts.'
      : isReal
      ? 'Facial features and temporal boundaries exhibit natural biological consistency across sampled frames.'
      : 'Inconclusive verdict. Scores are near decision boundary; no definitive tampering detected.';
  }

  // Multi-Bar Percentage Telemetry
  const manipProb = d.manipulated_likelihood || 0;
  const authProb = d.authentic_likelihood !== undefined ? d.authentic_likelihood : Math.max(0, 100 - manipProb);
  const faceProb = d.face_swap_likelihood !== undefined ? d.face_swap_likelihood : manipProb;

  setElemText('videoManipulatedProbVal', `${manipProb.toFixed(1)}%`);
  setMeterWidth('videoManipulatedMeterFill', manipProb);

  setElemText('videoAuthenticProbVal', `${authProb.toFixed(1)}%`);
  setMeterWidth('videoAuthenticMeterFill', authProb);

  setElemText('videoFaceSwapProbVal', `${faceProb.toFixed(1)}%`);
  setMeterWidth('videoFaceSwapMeterFill', faceProb);

  // Telemetry Grid
  setElemText('v-metric-frames', d.frames_analysed || 0);
  setElemText('v-metric-faces', d.face_crops_analysed || 0);
  setElemText('v-metric-duration', `${d.duration_seconds || 0}s`);
  setElemText('v-metric-model', d.model_name || 'EfficientNet-B0 (Face-Swap Specialist)');

  // Suspicious timestamps
  const tsContainer = document.getElementById('videoTimestampsContainer');
  if (tsContainer) {
    if (d.suspicious_timestamps && d.suspicious_timestamps.length > 0) {
      tsContainer.innerHTML = d.suspicious_timestamps
        .map(t => `<span class="timestamp-chip">⏱ ${escapeHtml(t)}</span>`)
        .join('');
    } else {
      tsContainer.innerHTML = '<span class="text-muted">None detected. Facial features appear consistent across sampled frames.</span>';
    }
  }

  // Frame-by-Frame Timeline Table
  const timelineBody = document.getElementById('videoTimelineTableBody');
  if (timelineBody) {
    if (d.frame_timeline && d.frame_timeline.length > 0) {
      timelineBody.innerHTML = d.frame_timeline.map(f => `
        <tr>
          <td>#${f.frame_number !== undefined ? f.frame_number : 0}</td>
          <td><code>${escapeHtml(f.timestamp || '00:00')}</code></td>
          <td>${f.faces || 0}</td>
          <td><strong>${(f.fake_probability || 0).toFixed(1)}%</strong></td>
          <td><span class="${f.suspicious ? 'timeline-badge-suspicious' : 'timeline-badge-normal'}">${f.suspicious ? 'Suspicious' : 'Normal'}</span></td>
        </tr>
      `).join('');
    } else {
      timelineBody.innerHTML = '<tr><td colspan="5" class="text-muted">No frame samples available.</td></tr>';
    }
  }

  // Explanation
  const expEl = document.getElementById('videoExplanationText');
  if (expEl) expEl.textContent = d.explanation || 'Justified consensus aggregation applied across sampled frames.';

  // Notice
  const noticeEl = document.getElementById('videoForensicNotice');
  if (noticeEl) noticeEl.textContent = d.notice || '';

  // Analysis ID tag
  const aidTag = document.getElementById('videoAidTag');
  if (aidTag) aidTag.textContent = `Record ID: ${d.analysis_id}`;
}

function showVideoState(state) {
  const empty = document.getElementById('videoEmptyState');
  const loading = document.getElementById('videoLoadingState');
  const results = document.getElementById('videoResultsBody');
  const error = document.getElementById('videoErrorState');

  empty?.classList.add('hidden');
  loading?.classList.add('hidden');
  results?.classList.add('hidden');
  error?.classList.add('hidden');

  if (state === 'empty') empty?.classList.remove('hidden');
  if (state === 'loading') loading?.classList.remove('hidden');
  if (state === 'result') results?.classList.remove('hidden');
  if (state === 'error') error?.classList.remove('hidden');
}

function showVideoError(data) {
  showVideoState('error');
  setElemText('videoStateBadge', 'SETUP PENDING');

  const title = document.getElementById('videoErrorTitle');
  const msg = document.getElementById('videoErrorMessage');
  const hint = document.getElementById('videoTrainHintBox');

  const isNotReady = data.code === 'MODEL_NOT_READY';

  if (title) title.textContent = isNotReady ? 'AI Deepfake Model Not Trained' : 'Analysis Failed';
  if (msg) msg.textContent = data.error || 'Video analysis encountered an error.';
  if (hint) hint.classList.toggle('hidden', !isNotReady);
}

document.getElementById('videoDownloadPdfBtn')?.addEventListener('click', () => {
  if (AppState.videoAid) {
    window.open(`/api/report/${encodeURIComponent(AppState.videoAid)}`, '_blank');
  } else {
    alert('Please complete an analysis first.');
  }
});

// ── IMAGE DETECTION MODULE ──────────────────────────────────────────────────
let selectedImageFile = null;

setupDragDropUploader({
  inputElId: 'imageFileInput',
  dropTargetId: 'imageDropTarget',
  fileRowId: 'imageSelectedFileRow',
  badgeId: 'imageFileBadge',
  nameId: 'imageFileName',
  sizeId: 'imageFileSize',
  actionBtnId: 'analyzeImageBtn',
  allowedExts: ['jpg', 'jpeg', 'png', 'webp'],
  maxBytes: 20 * 1024 * 1024,
  onFileSelected: file => {
    selectedImageFile = file;
    const previewWrap = document.getElementById('imagePreviewBox');
    const imgEl = document.getElementById('imagePreviewElement');
    if (previewWrap && imgEl) {
      imgEl.src = URL.createObjectURL(file);
      previewWrap.classList.remove('hidden');
    }
  },
});

document.getElementById('imageClearFileBtn')?.addEventListener('click', () => {
  selectedImageFile = null;
  resetUploadView('imageFileInput', 'imageDropTarget', 'imageSelectedFileRow', 'analyzeImageBtn');
  const previewWrap = document.getElementById('imagePreviewBox');
  const imgEl = document.getElementById('imagePreviewElement');
  if (previewWrap && imgEl) {
    imgEl.src = '';
    previewWrap.classList.add('hidden');
  }
  showImageState('empty');
});

document.getElementById('analyzeImageBtn')?.addEventListener('click', async () => {
  if (!selectedImageFile) return;

  showImageState('loading');
  setElemText('imageStateBadge', 'SCANNING');

  const formData = new FormData();
  formData.append('image', selectedImageFile);

  try {
    const res = await fetch('/api/image/analyze', {
      method: 'POST',
      body: formData,
    });

    const data = await res.json();

    if (!res.ok) {
      showImageError(data);
      return;
    }

    AppState.imageAid = data.analysis_id;
    renderImageResults(data);
    showImageState('result');
    setElemText('imageStateBadge', 'VERIFIED');
  } catch (err) {
    showImageError({ error: 'Connection failure. Flask server may be offline.' });
  }
});

function renderImageResults(d) {
  const isManipulated = d.label === 'Likely Face Manipulated' || d.label === 'Likely Manipulated' || d.label === 'Likely AI-generated';
  const isReal = d.label === 'Likely Authentic' || d.label === 'Likely Real';

  const banner = document.getElementById('imageVerdictBanner');
  const badge = document.getElementById('imageVerdictBadge');
  const title = document.getElementById('imageVerdictTitle');
  const desc = document.getElementById('imageVerdictDesc');
  const scoreEl = document.getElementById('imageHeadlineScore');

  if (banner) {
    banner.className = `verdict-banner ${isManipulated ? 'fake' : isReal ? 'real' : ''}`;
  }

  const primaryScore = d.primary_score !== undefined ? d.primary_score : (d.ai_generated_likelihood || d.fake_probability || 0);
  if (scoreEl) scoreEl.textContent = `${primaryScore.toFixed(1)}%`;

  if (badge) {
    badge.className = `badge ${isManipulated ? 'badge-fake' : isReal ? 'badge-real' : ''}`;
    badge.textContent = (d.label || 'INCONCLUSIVE').toUpperCase();
  }

  if (title) title.textContent = (d.label || 'INCONCLUSIVE').toUpperCase();
  if (desc) {
    desc.textContent = isManipulated
      ? 'Dual-model neural analysis detected generative synthesis or facial manipulation cues.'
      : isReal
      ? 'Facial structures and full-frame textures exhibit consistent lighting and authentic camera sensor characteristics.'
      : 'Inconclusive verdict. Scores are near classification boundary; no conclusive manipulation detected.';
  }

  // Multi-Bar Percentage Telemetry
  const aiProb = d.ai_generated_likelihood !== undefined ? d.ai_generated_likelihood : 0;
  const authProb = d.authentic_likelihood !== undefined ? d.authentic_likelihood : Math.max(0, 100 - aiProb);

  setElemText('imageAiGenProbVal', `${aiProb.toFixed(1)}%`);
  setMeterWidth('imageAiGenMeterFill', aiProb);

  setElemText('imageAuthenticProbVal', `${authProb.toFixed(1)}%`);
  setMeterWidth('imageAuthenticMeterFill', authProb);

  if (d.face_swap_likelihood !== null && d.face_swap_likelihood !== undefined) {
    setElemText('imageFaceSwapProbVal', `${d.face_swap_likelihood.toFixed(1)}%`);
    setMeterWidth('imageFaceSwapMeterFill', d.face_swap_likelihood);
  } else {
    setElemText('imageFaceSwapProbVal', 'N/A (No face detected)');
    setMeterWidth('imageFaceSwapMeterFill', 0);
  }

  // Telemetry Grid
  setElemText('i-metric-faces', d.faces_found || 0);
  setElemText('i-metric-model', d.model_name || 'EfficientNet-B0 Dual Suite');

  // Explanation
  const expEl = document.getElementById('imageExplanationText');
  if (expEl) {
    expEl.textContent = d.explanation || 'Evaluated via dual-model suite separating full-frame generative AI synthesis from facial manipulation.';
  }

  // Notice
  const noticeEl = document.getElementById('imageForensicNotice');
  if (noticeEl) noticeEl.textContent = d.notice || '';

  // Analysis ID tag
  const aidTag = document.getElementById('imageAidTag');
  if (aidTag) aidTag.textContent = `Record ID: ${d.analysis_id}`;
}

function showImageState(state) {
  const empty = document.getElementById('imageEmptyState');
  const loading = document.getElementById('imageLoadingState');
  const results = document.getElementById('imageResultsBody');
  const error = document.getElementById('imageErrorState');

  empty?.classList.add('hidden');
  loading?.classList.add('hidden');
  results?.classList.add('hidden');
  error?.classList.add('hidden');

  if (state === 'empty') empty?.classList.remove('hidden');
  if (state === 'loading') loading?.classList.remove('hidden');
  if (state === 'result') results?.classList.remove('hidden');
  if (state === 'error') error?.classList.remove('hidden');
}

function showImageError(data) {
  showImageState('error');
  setElemText('imageStateBadge', 'SETUP PENDING');

  const title = document.getElementById('imageErrorTitle');
  const msg = document.getElementById('imageErrorMessage');

  if (title) title.textContent = data.code === 'MODEL_NOT_READY' ? 'Model Weights Missing' : 'Inspection Issue';
  if (msg) msg.textContent = data.error || 'Could not analyze image.';
}

document.getElementById('imageDownloadPdfBtn')?.addEventListener('click', () => {
  if (AppState.imageAid) {
    window.open(`/api/report/${encodeURIComponent(AppState.imageAid)}`, '_blank');
  } else {
    alert('Please complete an analysis first.');
  }
});

// ── DETECTION HISTORY MODULE ────────────────────────────────────────────────
async function loadHistory() {
  const tbody = document.getElementById('historyTableBody');
  if (!tbody) return;

  tbody.innerHTML = '<tr><td colspan="7" class="table-empty">Loading history records...</td></tr>';

  try {
    const filter = document.getElementById('historyTypeFilter')?.value || '';
    const url = filter ? `/api/history?type=${encodeURIComponent(filter)}` : '/api/history';

    const res = await fetch(url);
    const records = await res.json();

    if (!records || records.length === 0) {
      tbody.innerHTML = '<tr><td colspan="7" class="table-empty">No matching analysis records found in database.</td></tr>';
      return;
    }

    tbody.innerHTML = records.map(r => {
      const isFake = (r.prediction || '').toLowerCase().includes('fake') || (r.prediction || '').toLowerCase().includes('manipulated') || (r.prediction || '').toLowerCase().includes('ai');
      const badgeClass = isFake ? 'badge fake' : 'badge real';
      const scoreStr = r.score !== null && r.score !== undefined ? `${Number(r.score).toFixed(1)}%` : '—';
      const typeStr = (r.type || 'text').toLowerCase();

      return `
        <tr>
          <td><code style="font-weight: 700; color: var(--dark-charcoal);">${escapeHtml(r.id)}</code></td>
          <td><span class="modality-pill ${typeStr}">${typeStr.toUpperCase()}</span></td>
          <td style="max-width: 200px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;" title="${escapeHtml(r.input_name)}">
            ${escapeHtml(r.input_name)}
          </td>
          <td><span class="${badgeClass}">${escapeHtml(r.prediction || '—')}</span></td>
          <td><strong style="font-family: var(--font-mono); color: var(--racing-orange);">${scoreStr}</strong></td>
          <td><small class="text-muted">${escapeHtml(r.created_at)}</small></td>
          <td>
            <div class="table-actions-cell">
              <button class="action-btn-sm" onclick="window.open('/api/report/${encodeURIComponent(r.id)}')">
                <span>⬇ PDF</span>
              </button>
              <button class="action-btn-sm delete-btn" onclick="deleteHistoryRecord('${encodeURIComponent(r.id)}')">
                <span>🗑 Delete</span>
              </button>
            </div>
          </td>
        </tr>
      `;
    }).join('');
  } catch (err) {
    tbody.innerHTML = '<tr><td colspan="7" class="table-empty">Failed to load records from SQLite database.</td></tr>';
  }
}

async function deleteHistoryRecord(aid) {
  if (!confirm(`Are you sure you want to delete analysis record ${aid}?`)) return;

  try {
    const res = await fetch(`/api/history/${encodeURIComponent(aid)}`, { method: 'DELETE' });
    if (res.ok) {
      loadHistory();
      loadDashboard();
    } else {
      alert('Could not delete record.');
    }
  } catch (err) {
    alert('Connection failure.');
  }
}

document.getElementById('historyRefreshBtn')?.addEventListener('click', loadHistory);
document.getElementById('historyTypeFilter')?.addEventListener('change', loadHistory);

// ── ANALYTICS MODULE (Chart.js with reference palette) ──────────────────────
async function loadAnalytics() {
  try {
    const res = await fetch('/api/stats');
    const data = await res.json();

    // Chart 1: Modality Distribution
    renderChart('chartModalityCanvas', 'doughnut', {
      labels: ['Text AI', 'Video Deepfake', 'Image Forensics'],
      datasets: [{
        data: [data.text || 0, data.video || 0, data.image || 0],
        backgroundColor: ['#A8C9C8', '#F45B0B', '#1A242B'],
        borderWidth: 2,
        borderColor: '#FFFFFF',
      }],
    });

    // Chart 2: Video Classification Ratio
    renderChart('chartVideoRatioCanvas', 'doughnut', {
      labels: ['Likely Real', 'Likely Manipulated'],
      datasets: [{
        data: [data.video_real || 0, data.video_fake || 0],
        backgroundColor: ['#A8C9C8', '#F45B0B'],
        borderWidth: 2,
        borderColor: '#FFFFFF',
      }],
    });

    // Chart 3: Text AI vs Human
    renderChart('chartTextRatioCanvas', 'doughnut', {
      labels: ['Human Authored', 'AI Synthesized'],
      datasets: [{
        data: [data.text_human || 0, data.text_ai || 0],
        backgroundColor: ['#A8C9C8', '#F45B0B'],
        borderWidth: 2,
        borderColor: '#FFFFFF',
      }],
    });

    // Chart 4: Recent Score Activity Trend
    if (data.recent && data.recent.length > 0) {
      const labels = data.recent.slice().reverse().map(r => r.type.toUpperCase());
      const scores = data.recent.slice().reverse().map(r => (r.score !== null && r.score !== undefined ? Number(r.score) : 0));

      renderChart('chartRecentTrendCanvas', 'bar', {
        labels,
        datasets: [{
          label: 'Confidence / Likelihood Score (%)',
          data: scores,
          backgroundColor: '#F45B0B',
          borderRadius: 6,
        }],
      }, {
        scales: {
          y: {
            beginAtZero: true,
            max: 100,
            ticks: { color: '#6C7D88' },
            grid: { color: '#EBF4F4' },
          },
          x: {
            ticks: { color: '#6C7D88' },
            grid: { display: false },
          },
        },
      });
    }
  } catch (err) {
    console.warn('[Analytics] Failed to compile charts:', err);
  }
}

function renderChart(canvasId, type, chartData, extraOpts = {}) {
  const canvas = document.getElementById(canvasId);
  if (!canvas || typeof Chart === 'undefined') return;

  if (AppState.charts[canvasId]) {
    AppState.charts[canvasId].destroy();
  }

  const baseOptions = {
    responsive: true,
    maintainAspectRatio: false,
    plugins: {
      legend: {
        position: 'bottom',
        labels: {
          color: '#1A242B',
          font: { family: "'Plus Jakarta Sans', sans-serif", weight: '600', size: 11 },
          padding: 14,
        },
      },
    },
    ...extraOpts,
  };

  AppState.charts[canvasId] = new Chart(canvas, {
    type,
    data: chartData,
    options: baseOptions,
  });
}

// ── SETTINGS MODULE ─────────────────────────────────────────────────────────
function loadSettings() {
  checkSystemHealth();
}

// ── UTILITY HELPERS ─────────────────────────────────────────────────────────
function setElemText(id, val) {
  const el = document.getElementById(id);
  if (el) el.textContent = val ?? '—';
}

function setMeterWidth(id, pct) {
  const el = document.getElementById(id);
  if (el) el.style.width = `${Math.min(100, Math.max(0, pct || 0))}%`;
}

function escapeHtml(str) {
  const div = document.createElement('div');
  div.appendChild(document.createTextNode(String(str ?? '')));
  return div.innerHTML;
}

function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1048576) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / 1048576).toFixed(1)} MB`;
}

// Generic Drag & Drop File Intake Setup
function setupDragDropUploader(cfg) {
  const inputEl = document.getElementById(cfg.inputElId);
  const dropTarget = document.getElementById(cfg.dropTargetId);
  const actionBtn = document.getElementById(cfg.actionBtnId);

  function processFile(file) {
    if (!file) return;
    const ext = file.name.split('.').pop().toLowerCase();
    if (!cfg.allowedExts.includes(ext)) {
      alert(`Unsupported file format. Please upload one of: ${cfg.allowedExts.join(', ')}`);
      return;
    }
    if (file.size > cfg.maxBytes) {
      alert(`File exceeds maximum size of ${formatBytes(cfg.maxBytes)}.`);
      return;
    }

    // Toggle view elements
    dropTarget?.classList.add('hidden');
    document.getElementById(cfg.fileRowId)?.classList.remove('hidden');

    setElemText(cfg.badgeId, ext.toUpperCase());
    setElemText(cfg.nameId, file.name);
    setElemText(cfg.sizeId, formatBytes(file.size));

    if (actionBtn) actionBtn.disabled = false;
    cfg.onFileSelected(file);
  }

  inputEl?.addEventListener('change', () => {
    if (inputEl.files && inputEl.files[0]) processFile(inputEl.files[0]);
  });

  dropTarget?.addEventListener('dragenter', e => { e.preventDefault(); dropTarget.classList.add('dragover'); });
  dropTarget?.addEventListener('dragover', e => { e.preventDefault(); dropTarget.classList.add('dragover'); });
  dropTarget?.addEventListener('dragleave', () => dropTarget.classList.remove('dragover'));
  dropTarget?.addEventListener('drop', e => {
    e.preventDefault();
    dropTarget.classList.remove('dragover');
    if (e.dataTransfer?.files && e.dataTransfer.files[0]) {
      processFile(e.dataTransfer.files[0]);
    }
  });
}

function resetUploadView(inputId, dropId, rowId, btnId) {
  const inp = document.getElementById(inputId);
  if (inp) inp.value = '';
  document.getElementById(rowId)?.classList.add('hidden');
  document.getElementById(dropId)?.classList.remove('hidden');
  const btn = document.getElementById(btnId);
  if (btn) btn.disabled = true;
}

// ── INITIALIZATION ──────────────────────────────────────────────────────────
window.addEventListener('DOMContentLoaded', () => {
  checkSystemHealth();
  loadDashboard();
  navigateTo('dashboard');
});
