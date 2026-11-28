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

