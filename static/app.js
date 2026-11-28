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

