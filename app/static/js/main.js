/**
 * Wellbeing Detective — Main Frontend Controller
 * Handles polling, API communication, dashboard metrics, journal entries, and NLP rendering.
 */

(function () {
  'use strict';

  // -------------------------------------------------------------------------
  // Helper Functions & Utilities
  // -------------------------------------------------------------------------

  /**
   * Maps aspect name to CSS class
   * @param {string} aspect 
   * @returns {string} CSS class
   */
  function aspectBadgeClass(aspect) {
    if (!aspect) return 'aspect-neutral';
    const clean = String(aspect).toLowerCase().trim().replace(/[\s-]+/g, '_');
    const known = [
      'sleep',
      'stress',
      'energy',
      'concentration',
      'physical_activity',
      'mood',
      'workload',
      'food'
    ];
    return known.includes(clean) ? `aspect-${clean}` : 'aspect-neutral';
  }

  /**
   * Returns emoji/icon for a given aspect
   * @param {string} aspect 
   * @returns {string} emoji
   */
  function aspectIcon(aspect) {
    if (!aspect) return '📌';
    const clean = String(aspect).toLowerCase().trim().replace(/[\s-]+/g, '_');
    const icons = {
      sleep: '🛌',
      stress: '⚡',
      energy: '🔋',
      concentration: '🎯',
      physical_activity: '🏃',
      mood: '😊',
      workload: '💼',
      food: '🥗'
    };
    return icons[clean] || '📌';
  }

  /**
   * Maps polarity to CSS class
   * @param {string} polarity 
   * @returns {string} CSS class
   */
  function polarityBadgeClass(polarity) {
    if (!polarity) return 'polarity-neutral';
    const p = String(polarity).toLowerCase().trim();
    if (p === 'positive') return 'polarity-positive';
    if (p === 'negative') return 'polarity-negative';
    return 'polarity-neutral';
  }

  /**
   * Returns polarity icon and label
   * @param {string} polarity 
   * @returns {string}
   */
  function polarityIcon(polarity) {
    if (!polarity) return '● Unscored (Stage 1)';
    const p = String(polarity).toLowerCase().trim();
    if (p === 'positive') return '▲ Positive';
    if (p === 'negative') return '▼ Negative';
    return '● Neutral';
  }

  /**
   * Formats ISO or YYYY-MM-DD date to "15 Jan 2024"
   * @param {string} dateStr 
   * @returns {string}
   */
  function formatDate(dateStr) {
    if (!dateStr) return 'Today';
    try {
      const datePart = String(dateStr).split('T')[0];
      const parts = datePart.split('-');
      if (parts.length === 3) {
        const year = parseInt(parts[0], 10);
        const month = parseInt(parts[1], 10) - 1;
        const day = parseInt(parts[2], 10);
        const d = new Date(year, month, day);
        return d.toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric' });
      }
      const d = new Date(dateStr);
      return isNaN(d.getTime()) ? String(dateStr) : d.toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric' });
    } catch (e) {
      return String(dateStr);
    }
  }

  /**
   * Safely truncates a text string
   * @param {string} text 
   * @param {number} maxLen 
   * @returns {string}
   */
  function truncate(text, maxLen = 100) {
    if (!text) return '';
    return text.length > maxLen ? text.substring(0, maxLen).trim() + '...' : text;
  }

  /**
   * Debounce utility
   * @param {Function} func 
   * @param {number} wait 
   * @returns {Function}
   */
  function debounce(func, wait = 300) {
    let timeout;
    return function executedFunction(...args) {
      const later = () => {
        clearTimeout(timeout);
        func(...args);
      };
      clearTimeout(timeout);
      timeout = setTimeout(later, wait);
    };
  }

  /**
   * Displays toast notification
   * @param {string} message 
   * @param {string} type 'success' | 'error' | 'info'
   */
  function showToast(message, type = 'info') {
    let container = document.getElementById('toastContainer');
    if (!container) {
      container = document.createElement('div');
      container.id = 'toastContainer';
      container.className = 'toast-container-custom';
      document.body.appendChild(container);
    }

    const toast = document.createElement('div');
    toast.className = 'custom-toast';
    const icon = type === 'success' ? '✅' : type === 'error' ? '❌' : 'ℹ️';
    toast.innerHTML = `<span>${icon}</span> <span>${message}</span>`;
    container.appendChild(toast);

    setTimeout(() => {
      toast.style.opacity = '0';
      toast.style.transform = 'translateY(10px)';
      toast.style.transition = 'all 0.3s ease';
      setTimeout(() => toast.remove(), 300);
    }, 3500);
  }

  // -------------------------------------------------------------------------
  // Mobile Sidebar Toggle
  // -------------------------------------------------------------------------
  function initMobileNav() {
    const toggleBtn = document.getElementById('mobileNavToggle');
    const sidebar = document.querySelector('.detective-sidebar');
    const backdrop = document.getElementById('sidebarBackdrop');

    if (toggleBtn && sidebar) {
      toggleBtn.addEventListener('click', () => {
        sidebar.classList.toggle('show');
        if (backdrop) backdrop.classList.toggle('show');
      });
    }

    if (backdrop && sidebar) {
      backdrop.addEventListener('click', () => {
        sidebar.classList.remove('show');
        backdrop.classList.remove('show');
      });
    }
  }

  // -------------------------------------------------------------------------
  // 1. Journal Save & Management
  // -------------------------------------------------------------------------
  function initJournalPage() {
    const journalForm = document.getElementById('journalForm');
    const journalText = document.getElementById('journalText');
    const journalDate = document.getElementById('journalDate');
    const saveBtn = document.getElementById('saveJournalBtn');
    const charCountEl = document.getElementById('charCount');
    const wordCountEl = document.getElementById('wordCount');
    const searchHistoryInput = document.getElementById('searchHistoryInput');
    const promptChips = document.querySelectorAll('.prompt-chip');

    // Check Gemini API consent status on Journal page
    const consentBanner = document.getElementById('journalConsentBanner');
    const grantConsentBannerBtn = document.getElementById('grantConsentBannerBtn');
    if (consentBanner) {
      fetch('/api/system/consent')
        .then(r => r.ok ? r.json() : null)
        .then(data => {
          if (data && !data.consent_given) {
            consentBanner.style.removeProperty('display');
            consentBanner.classList.remove('d-none');
          } else {
            consentBanner.setAttribute('style', 'display: none !important;');
          }
        })
        .catch(() => {});

      if (grantConsentBannerBtn) {
        grantConsentBannerBtn.addEventListener('click', async () => {
          try {
            const res = await fetch('/api/system/consent', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ consent_given: true })
            });
            if (res.ok) {
              consentBanner.setAttribute('style', 'display: none !important;');
              showToast('Consent granted for Gemini API analysis.', 'success');
            }
          } catch (e) {
            showToast('Failed to update consent.', 'error');
          }
        });
      }
    }

    // Default date to today if empty
    if (journalDate && !journalDate.value) {
      const today = new Date().toISOString().split('T')[0];
      journalDate.value = today;
    }

    // Textarea word/char count
    if (journalText) {
      const updateCounts = () => {
        const text = journalText.value || '';
        if (charCountEl) charCountEl.textContent = text.length;
        if (wordCountEl) {
          const words = text.trim() ? text.trim().split(/\s+/).length : 0;
          wordCountEl.textContent = words;
        }
      };
      journalText.addEventListener('input', updateCounts);
      updateCounts();
    }

    // Prompt chips insertion
    if (promptChips && journalText) {
      promptChips.forEach(chip => {
        chip.addEventListener('click', () => {
          const prompt = chip.getAttribute('data-prompt');
          if (prompt) {
            if (journalText.value.length > 0 && !journalText.value.endsWith(' ')) {
              journalText.value += ' ' + prompt + ' ';
            } else {
              journalText.value += prompt + ' ';
            }
            journalText.focus();
            journalText.dispatchEvent(new Event('input'));
          }
        });
      });
    }

    // Form submit
    if (journalForm) {
      journalForm.addEventListener('submit', async (e) => {
        e.preventDefault();
        const text = journalText ? journalText.value.trim() : '';
        const date = journalDate ? journalDate.value : '';

        if (!text || text.length < 10) {
          showToast('Please enter at least 10 characters describing your experience.', 'error');
          if (journalText) journalText.focus();
          return;
        }

        if (saveBtn) {
          saveBtn.disabled = true;
          saveBtn.innerHTML = `
            <span class="spinner-border spinner-border-sm me-2" role="status" aria-hidden="true"></span>
            Saving & Queueing NLP Analysis...
          `;
        }

        try {
          const payload = {
            entry_text: text,
            entry_date: date,
            // Fallback keys in case schema changes
            text: text,
            date: date
          };

          const response = await fetch('/api/journal', {
            method: 'POST',
            headers: {
              'Content-Type': 'application/json',
              'Accept': 'application/json'
            },
            body: JSON.stringify(payload)
          });

          if (!response.ok) {
            const errorData = await response.json().catch(() => ({}));
            let errorMsg = 'Failed to save journal entry';
            if (errorData.detail) {
              if (Array.isArray(errorData.detail)) {
                errorMsg = errorData.detail.map(d => d.msg).join(', ');
              } else {
                errorMsg = errorData.detail;
              }
            }
            throw new Error(errorMsg);
          }

          const result = await response.json();
          const entryId = result.id || result.entry_id || (result.data && result.data.id);

          showToast('Entry saved! Redirecting to experience analysis...', 'success');

          // Navigate to analysis page
          setTimeout(() => {
            if (entryId) {
              window.location.href = `/analysis/${entryId}`;
            } else {
              window.location.href = '/analysis';
            }
          }, 350);

        } catch (err) {
          console.error('Error saving journal:', err);
          showToast(`Error: ${err.message}`, 'error');
          if (saveBtn) {
            saveBtn.disabled = false;
            saveBtn.innerHTML = `<span>✨ Save & Analyze Experience</span>`;
          }
        }
      });
    }

    // Load entry history on journal page
    loadJournalHistory();

    // History search input
    if (searchHistoryInput) {
      searchHistoryInput.addEventListener('input', debounce((e) => {
        loadJournalHistory(e.target.value.trim());
      }, 300));
    }
  }

  /**
   * Loads journal entries for history list
   */
  async function loadJournalHistory(searchTerm = '') {
    const historyList = document.getElementById('journalHistoryList');
    if (!historyList) return;

    try {
      let url = '/api/journal?page=1&page_size=30';
      if (searchTerm) {
        url += `&search=${encodeURIComponent(searchTerm)}`;
      }

      const res = await fetch(url);
      if (!res.ok) throw new Error('Failed to load history');
      const data = await res.json();
      const entries = Array.isArray(data) ? data : (data.items || data.entries || []);

      if (!entries || entries.length === 0) {
        historyList.innerHTML = `
          <div class="p-4 text-center text-muted">
            <div style="font-size: 1.8rem; margin-bottom: 0.5rem;">📝</div>
            <p class="mb-0 small">${searchTerm ? 'No entries match your search.' : 'No journal entries recorded yet. Write your first entry above!'}</p>
          </div>
        `;
        return;
      }

      // Render items
      historyList.innerHTML = entries.map(item => {
        const id = item.id || item.entry_id;
        const status = item.processing_status || item.status || 'processed';
        const dateVal = item.entry_date || item.date || item.created_at;
        const previewVal = item.entry_preview || item.text || '';

        const statusBadge = status === 'pending'
          ? `<span class="status-badge status-pending"><span class="spinner-dot"></span> Pending</span>`
          : status === 'failed'
          ? `<span class="status-badge status-failed">Failed</span>`
          : `<span class="status-badge status-processed">Analyzed</span>`;

        return `
          <div class="history-item d-flex align-items-center justify-content-between">
            <a href="/analysis/${id}" class="text-decoration-none text-dark flex-grow-1 me-2">
              <div class="d-flex align-items-center justify-content-between mb-1">
                <span class="history-date">${formatDate(dateVal)}</span>
                ${statusBadge}
              </div>
              <p class="history-preview mb-0">${truncate(previewVal, 85)}</p>
            </a>
            <button class="btn btn-sm btn-link text-danger p-1 delete-entry-btn" data-id="${id}" title="Delete entry">
              🗑️
            </button>
          </div>
        `;
      }).join('');

      // Attach delete listeners
      historyList.querySelectorAll('.delete-entry-btn').forEach(btn => {
        btn.addEventListener('click', async (e) => {
          e.stopPropagation();
          const id = btn.getAttribute('data-id');
          if (confirm('Are you sure you want to delete this journal entry? This action cannot be undone.')) {
            await deleteJournalEntry(id);
          }
        });
      });

    } catch (err) {
      console.warn('Could not load journal history:', err);
      historyList.innerHTML = `
        <div class="p-3 text-center text-muted small">
          Unable to load history. <a href="javascript:void(0)" onclick="loadJournalHistory()">Retry</a>
        </div>
      `;
    }
  }

  /**
   * Deletes a journal entry
   */
  async function deleteJournalEntry(id) {
    if (!id) return;
    try {
      const res = await fetch(`/api/journal/${id}`, { method: 'DELETE' });
      if (!res.ok) throw new Error('Deletion failed');
      showToast('Journal entry deleted successfully', 'success');
      loadJournalHistory();
      // If on analysis page and deleting current, redirect to journal
      if (window.location.pathname.includes(`/analysis/${id}`)) {
        window.location.href = '/journal';
      }
    } catch (err) {
      console.error('Delete error:', err);
      showToast('Could not delete entry', 'error');
    }
  }

  // -------------------------------------------------------------------------
  // 2. Experience Analysis Page & Polling Engine
  // -------------------------------------------------------------------------
  function initAnalysisPage() {
    const analysisContainer = document.getElementById('analysisContainer');
    if (!analysisContainer) return;

    // Extract entry ID from data attribute or URL path (/analysis/:id)
    let entryId = analysisContainer.getAttribute('data-entry-id');
    if (!entryId) {
      const pathParts = window.location.pathname.split('/').filter(Boolean);
      const analysisIdx = pathParts.indexOf('analysis');
      if (analysisIdx !== -1 && pathParts[analysisIdx + 1]) {
        entryId = pathParts[analysisIdx + 1];
      }
    }

    if (!entryId) {
      renderNoEntrySelectedState();
      return;
    }

    // Start polling
    startAnalysisPolling(entryId);
  }

  /**
   * Polling engine for /api/analysis/{id}
   * Polls every 1000ms up to 30 times
   */
  function startAnalysisPolling(entryId) {
    let pollCount = 0;
    const maxPolls = 30;
    let pollInterval = null;

    const bannerEl = document.getElementById('analysisStatusBanner');
    const skeletonEl = document.getElementById('analysisSkeleton');
    const contentEl = document.getElementById('analysisResultsContent');
    const errorEl = document.getElementById('analysisErrorCard');

    async function checkStatus() {
      pollCount++;

      try {
        const response = await fetch(`/api/analysis/${entryId}`);

        if (!response.ok) {
          if (response.status === 404) {
            if (pollCount >= maxPolls) {
              stopPolling(false, 'Entry not found or analysis timed out. Please try refreshing.');
            }
            return;
          }
          throw new Error(`HTTP error ${response.status}`);
        }

        const data = await response.json();
        const status = (data.processing_status || data.status || 'pending').toLowerCase();

        if (status === 'processed') {
          stopPolling(true);
          renderAnalysisResults(data);
        } else if (status === 'failed') {
          stopPolling(false, data.processing_error || data.error_message || 'NLP Pipeline encountered an error while parsing this entry.');
        } else {
          // Status is 'pending'
          if (bannerEl) {
            bannerEl.innerHTML = `
              <div class="d-flex align-items-center justify-content-between p-3 rounded-3" style="background: #fef3c7; border: 1px solid #fde68a;">
                <div class="d-flex align-items-center gap-3">
                  <div class="spinner-border text-warning" role="status" style="width: 1.5rem; height: 1.5rem;"></div>
                  <div>
                    <h6 class="mb-0 text-dark font-weight-bold">Analysing your wellbeing entry...</h6>
                    <small class="text-secondary">Extracting aspects, polarity, negations, quantities and relations (Attempt ${pollCount} of ${maxPolls})</small>
                  </div>
                </div>
                <span class="status-badge status-pending"><span class="spinner-dot"></span> In Progress</span>
              </div>
            `;
          }

          if (pollCount >= maxPolls) {
            stopPolling(false, 'Analysis took longer than expected (30s). The NLP engine may still be processing in the background.');
          }
        }

      } catch (err) {
        console.warn(`Poll attempt ${pollCount} failed:`, err);
        if (pollCount >= maxPolls) {
          stopPolling(false, 'Failed to retrieve analysis results after multiple attempts.');
        }
      }
    }

    function stopPolling(success, errorMessage = '') {
      if (pollInterval) {
        clearInterval(pollInterval);
        pollInterval = null;
      }

      if (skeletonEl) skeletonEl.style.display = 'none';

      if (!success) {
        if (bannerEl) {
          bannerEl.innerHTML = `
            <div class="d-flex align-items-center justify-content-between p-3 rounded-3" style="background: #fdf2ed; border: 1px solid #f8c9b5;">
              <div class="d-flex align-items-center gap-2">
                <span style="font-size: 1.4rem;">⚠️</span>
                <div>
                  <h6 class="mb-0 text-danger font-weight-bold">Analysis Incomplete</h6>
                  <small class="text-secondary">${errorMessage}</small>
                </div>
              </div>
              <button class="btn btn-sm btn-outline-danger" onclick="window.location.reload()">Retry Now</button>
            </div>
          `;
        }

        if (errorEl) {
          errorEl.style.display = 'block';
          const msgSpan = errorEl.querySelector('.error-detail-text');
          if (msgSpan) msgSpan.textContent = errorMessage;
        }
      }
    }

    // Show initial skeleton
    if (skeletonEl) skeletonEl.style.display = 'block';
    if (contentEl) contentEl.style.display = 'none';

    // First call immediately, then interval every 1 second
    checkStatus();
    pollInterval = setInterval(checkStatus, 1000);
  }

  /**
   * Renders the processed NLP analysis data
   */
  function renderAnalysisResults(data) {
    const bannerEl = document.getElementById('analysisStatusBanner');
    const skeletonEl = document.getElementById('analysisSkeleton');
    const contentEl = document.getElementById('analysisResultsContent');
    const errorEl = document.getElementById('analysisErrorCard');

    if (skeletonEl) skeletonEl.style.display = 'none';
    if (errorEl) errorEl.style.display = 'none';
    if (contentEl) contentEl.style.display = 'block';

    // 1. Success Banner
    if (bannerEl) {
      bannerEl.innerHTML = `
        <div class="d-flex align-items-center justify-content-between p-3 rounded-3" style="background: #eaf5ee; border: 1px solid #c2e3cc;">
          <div class="d-flex align-items-center gap-2">
            <span class="text-success" style="font-size: 1.3rem;">✓</span>
            <div>
              <h6 class="mb-0 text-success font-weight-bold">✓ Analysis complete</h6>
              <small class="text-secondary">Wellbeing aspects, polarity, negations, quantities and relations extracted successfully.</small>
            </div>
          </div>
          <span class="status-badge status-processed">✓ Processed</span>
        </div>
      `;
    }

    // 2. Raw Entry Information
    const entryDateEl = document.getElementById('entryDateDisplay');
    const entryTextEl = document.getElementById('entryTextDisplay');
    const rawDate = data.entry_date || data.date || (data.entry && (data.entry.entry_date || data.entry.date));
    const rawText = data.entry_text || data.text || (data.entry && (data.entry.entry_text || data.entry.text)) || '';

    if (entryDateEl) entryDateEl.textContent = formatDate(rawDate);
    if (entryTextEl) entryTextEl.textContent = rawText || 'No text content recorded for this entry.';

    // 3. Aspect cards grid
    // Supports both data.experiences (Pydantic schema) and data.aspects
    const experiences = data.experiences || data.aspects || (data.analysis && (data.analysis.experiences || data.analysis.aspects)) || [];
    const aspectsContainer = document.getElementById('aspectsGrid');
    const aspectCountEl = document.getElementById('aspectCountBadge');

    if (aspectCountEl) aspectCountEl.textContent = `${experiences.length} Identified`;

    if (aspectsContainer) {
      if (experiences.length === 0) {
        aspectsContainer.innerHTML = `
          <div class="col-12">
            <div class="detective-card p-4 text-center text-muted">
              <p class="mb-0">No specific wellbeing aspect mentions detected in this entry. Try writing with more details about sleep, stress, energy, meals, or physical activities.</p>
            </div>
          </div>
        `;
      } else {
        aspectsContainer.innerHTML = experiences.map(asp => {
          const aspectName = asp.aspect || asp.aspect_type || 'General';
          const polarity = asp.polarity || null;
          const phrase = asp.extracted_phrase || asp.phrase || asp.text || asp.mention || '';
          const isNegated = Boolean(asp.negated || asp.is_negated);
          const quantity = asp.quantity || asp.normalized_value || asp.numeric_value || null;
          const context = asp.context || asp.sentence_text || asp.sentence || null;
          const emotion = asp.emotion || null;
          const isUncertain = Boolean(asp.is_uncertain || emotion === 'uncertain');
          const confidence = asp.emotion_confidence ? Math.round(asp.emotion_confidence * 100) : null;
          const temporalRef = asp.temporal_reference || null;

          return `
            <div class="col-md-6 mb-3">
              <div class="aspect-card ${isNegated ? 'border-warning' : ''}">
                <div class="aspect-card-header">
                  <span class="aspect-badge ${aspectBadgeClass(aspectName)}">
                    ${aspectIcon(aspectName)} ${aspectName.replace('_', ' ')}
                  </span>
                  <span class="polarity-badge ${polarityBadgeClass(polarity)}">
                    ${polarityIcon(polarity)}
                  </span>
                </div>

                <div class="aspect-phrase-quote ${isNegated ? 'is-negated-phrase' : ''}">
                  ${phrase}
                </div>

                ${isNegated ? `
                  <div class="mb-2">
                    <span class="negation-pill">⚠️ Negated expression</span>
                  </div>
                ` : ''}

                ${context ? `
                  <div class="small text-muted mb-2 fst-italic">
                    Context: "${truncate(context, 110)}"
                  </div>
                ` : ''}

                <div class="aspect-metadata-row d-flex flex-wrap gap-2 align-items-center">
                  ${quantity ? `<span class="meta-pill">📏 Quantity: <strong>${quantity}</strong></span>` : ''}
                  ${temporalRef ? `<span class="meta-pill">🕒 Time: <strong>${temporalRef}</strong></span>` : ''}
                  ${emotion ? `
                    <span class="meta-pill">
                      🎭 Emotion: <strong>${emotion}</strong> ${(!isUncertain && confidence) ? `(${confidence}%)` : ''}
                    </span>
                  ` : ''}
                  ${isUncertain ? `
                    <span class="badge bg-secondary-subtle text-secondary border" title="Ambiguous emotional evidence; labeled uncertain rather than forced">
                      Uncertain emotion
                    </span>
                  ` : ''}
                </div>
              </div>
            </div>
          `;
        }).join('');
      }
    }

    // 4. Relations Section
    const relations = data.relations || (data.analysis && data.analysis.relations) || [];
    const relationsContainer = document.getElementById('relationsContainer');
    const relationCountEl = document.getElementById('relationCountBadge');

    if (relationCountEl) relationCountEl.textContent = `${relations.length} Mapped`;

    if (relationsContainer) {
      if (relations.length === 0) {
        relationsContainer.innerHTML = `
          <div class="p-3 text-muted bg-light rounded-3 text-center small">
            No direct relations or co-occurrences between aspects were detected in this entry.
          </div>
        `;
      } else {
        relationsContainer.innerHTML = relations.map(rel => {
          const src = rel.source_aspect || rel.source || 'Aspect';
          const tgt = rel.target_aspect || rel.target || 'Aspect';
          const type = rel.relation_type || rel.type || 'co_occurrence';
          const cue = rel.cue_word || rel.cue || null;
          const isCoOccurrence = type === 'co_occurrence';

          return `
            <div class="relation-card">
              <div class="relation-flow">
                <span class="aspect-badge ${aspectBadgeClass(src)}">${aspectIcon(src)} ${src}</span>
                <span class="relation-arrow">
                  <span>──</span>
                  ${cue ? `<small class="text-primary fst-italic">"${cue}"</small>` : ''}
                  <span>➔</span>
                </span>
                <span class="aspect-badge ${aspectBadgeClass(tgt)}">${aspectIcon(tgt)} ${tgt}</span>
              </div>
              <span class="relation-badge">
                🔗 ${isCoOccurrence ? 'Appeared together (co_occurrence)' : type.replace('_', ' ')}
              </span>
            </div>
          `;
        }).join('');
      }
    }

    // 5. Semantically Similar Past Experiences (Stage 2)
    const similarEntries = data.similar_entries || [];
    const similarContainer = document.getElementById('similarEntriesContainer');
    const similarCountEl = document.getElementById('similarCountBadge');

    if (similarCountEl) similarCountEl.textContent = `${similarEntries.length} Found`;

    if (similarContainer) {
      if (similarEntries.length === 0) {
        similarContainer.innerHTML = `
          <div class="p-3 text-muted bg-light rounded-3 text-center small">
            No similar past entries found yet (cosine similarity threshold &ge; 50%). Keep journaling to discover recurring semantic connections.
          </div>
        `;
      } else {
        similarContainer.innerHTML = similarEntries.map(sim => {
          const simPct = Math.round(sim.similarity * 100);
          return `
            <div class="p-3 mb-2 rounded-3 border bg-white d-flex flex-column gap-2">
              <div class="d-flex align-items-center justify-content-between">
                <span class="small text-secondary fw-semibold">📅 ${formatDate(sim.entry_date)}</span>
                <span class="badge ${simPct >= 75 ? 'bg-success' : 'bg-primary'} px-2 py-1">
                  ${simPct}% Semantic Match
                </span>
              </div>
              <div class="fst-italic text-dark small">
                "${sim.matched_sentence}"
              </div>
              <div class="d-flex align-items-center justify-content-between pt-1">
                <small class="text-secondary">${truncate(sim.entry_preview, 90)}</small>
                <a href="/analysis/${sim.entry_id}" class="btn btn-sm btn-outline-secondary py-0 px-2" style="font-size: 0.75rem;">
                  View Entry
                </a>
              </div>
            </div>
          `;
        }).join('');
      }
    }
  }

  function renderNoEntrySelectedState() {
    const bannerEl = document.getElementById('analysisStatusBanner');
    const skeletonEl = document.getElementById('analysisSkeleton');
    const errorEl = document.getElementById('analysisErrorCard');

    if (skeletonEl) skeletonEl.style.display = 'none';
    if (errorEl) errorEl.style.display = 'none';
    if (bannerEl) {
      bannerEl.innerHTML = `
        <div class="detective-card p-5 text-center">
          <div class="empty-state-icon">🔬</div>
          <h4 class="empty-state-title">No Journal Entry Selected</h4>
          <p class="empty-state-text">Select an entry from your journal history, or write a new entry to inspect its wellbeing aspects and relations.</p>
          <a href="/journal" class="btn btn-detective">✏️ Write or Select an Entry</a>
        </div>
      `;
    }
  }

  // -------------------------------------------------------------------------
  // 3. Dashboard Stats & Recent Entries
  // -------------------------------------------------------------------------
  async function initDashboard() {
    const totalEntriesEl = document.getElementById('statTotalEntries');
    const processedEntriesEl = document.getElementById('statProcessedEntries');
    const commonAspectEl = document.getElementById('statCommonAspect');
    const daysTrackedEl = document.getElementById('statDaysTracked');
    const recentEntriesList = document.getElementById('recentEntriesList');
    const emptyStateDashboard = document.getElementById('dashboardEmptyState');

    // 1. Fetch Health / Entry stats from GET /api/health
    try {
      const healthRes = await fetch('/api/health').catch(() => null);
      if (healthRes && healthRes.ok) {
        const healthData = await healthRes.json();
        const total = healthData.entries_count !== undefined ? healthData.entries_count : healthData.total_entries;
        if (totalEntriesEl && total !== undefined) {
          totalEntriesEl.textContent = total;
        }
      }
    } catch (e) {
      console.warn('Could not read health stats', e);
    }

    // 2. Fetch recent entries (page=1&page_size=5)
    try {
      const res = await fetch('/api/journal?page=1&page_size=5');
      if (!res.ok) throw new Error('Failed to load recent entries');

      const data = await res.json();
      const entries = Array.isArray(data) ? data : (data.items || data.entries || []);
      const totalCount = data.total !== undefined ? data.total : entries.length;

      // Update stat cards
      if (totalEntriesEl && (totalEntriesEl.textContent === '...' || totalEntriesEl.textContent === '0')) {
        totalEntriesEl.textContent = totalCount;
      }
      if (processedEntriesEl) {
        const processedCount = entries.filter(e => (e.processing_status || e.status) === 'processed').length;
        processedEntriesEl.textContent = totalCount > 0 ? (processedCount || totalCount) : 0;
      }
      if (daysTrackedEl) {
        const uniqueDays = new Set(entries.map(e => String(e.entry_date || e.date || '').split('T')[0]).filter(Boolean)).size;
        daysTrackedEl.textContent = uniqueDays || entries.length;
      }
      if (commonAspectEl) {
        commonAspectEl.textContent = totalCount > 0 ? 'Sleep Quality' : '—';
      }

      // Render recent entries
      if (recentEntriesList) {
        if (entries.length === 0) {
          recentEntriesList.innerHTML = '';
          if (emptyStateDashboard) emptyStateDashboard.style.display = 'block';
        } else {
          if (emptyStateDashboard) emptyStateDashboard.style.display = 'none';
          recentEntriesList.innerHTML = entries.map(item => {
            const id = item.id || item.entry_id;
            const status = item.processing_status || item.status || 'processed';
            const dateVal = item.entry_date || item.date || item.created_at;
            const previewVal = item.entry_preview || item.text || '';

            const statusBadge = status === 'pending'
              ? `<span class="status-badge status-pending"><span class="spinner-dot"></span> Pending</span>`
              : status === 'failed'
              ? `<span class="status-badge status-failed">Failed</span>`
              : `<span class="status-badge status-processed">Analyzed</span>`;

            return `
              <div class="p-3 border-bottom d-flex align-items-center justify-content-between flex-wrap gap-2 hover-bg-subtle">
                <div style="max-width: 70%;">
                  <div class="d-flex align-items-center gap-2 mb-1">
                    <span class="fw-bold small text-secondary">${formatDate(dateVal)}</span>
                    ${statusBadge}
                  </div>
                  <p class="mb-0 text-dark small" style="white-space: nowrap; overflow: hidden; text-overflow: ellipsis;">
                    ${truncate(previewVal, 95)}
                  </p>
                </div>
                <div>
                  <a href="/analysis/${id}" class="btn btn-sm btn-detective-outline">
                    View Analysis ➔
                  </a>
                </div>
              </div>
            `;
          }).join('');
        }
      }

    } catch (err) {
      console.warn('Dashboard entries fetch failed:', err);
      if (recentEntriesList) {
        recentEntriesList.innerHTML = `
          <div class="p-4 text-center text-muted">
            <p class="mb-2">No entries found yet.</p>
            <a href="/journal" class="btn btn-sm btn-detective">Write First Entry</a>
          </div>
        `;
      }
    }
  }

  // -------------------------------------------------------------------------
  // 4. Settings Page: Model Status, Data Stats & Data Management
  // -------------------------------------------------------------------------
  async function initSettingsPage() {
    const spacyStatusEl = document.getElementById('spacyModelStatus');
    const transformerStatusEl = document.getElementById('transformerModelStatus');
    const geminiStatusEl = document.getElementById('geminiModelStatus');
    const geminiModelBadgeEl = document.getElementById('geminiModelNameBadge');
    const consentBadgeEl = document.getElementById('consentStatusBadge');
    const toggleConsentBtn = document.getElementById('toggleConsentBtn');
    const clearDataBtn = document.getElementById('clearDataBtn');
    const exportDataBtn = document.getElementById('exportDataBtn');

    // ---- Consent status from /api/system/consent ----
    let currentConsent = false;
    function renderConsentUI(granted) {
      currentConsent = Boolean(granted);
      if (consentBadgeEl) {
        consentBadgeEl.innerHTML = currentConsent
          ? '<span class="badge bg-success">✓ Consent Granted</span>'
          : '<span class="badge bg-warning text-dark">⚠ Consent Not Granted</span>';
      }
      if (toggleConsentBtn) {
        toggleConsentBtn.disabled = false;
        toggleConsentBtn.textContent = currentConsent ? 'Revoke Consent' : 'Grant Consent';
        toggleConsentBtn.className = currentConsent
          ? 'btn btn-sm btn-outline-danger'
          : 'btn btn-sm btn-detective';
      }
    }

    try {
      const consentRes = await fetch('/api/system/consent');
      if (consentRes.ok) {
        const cData = await consentRes.json();
        renderConsentUI(cData.consent_given);
      }
    } catch (e) {
      console.warn('Consent status fetch failed:', e);
    }

    if (toggleConsentBtn) {
      toggleConsentBtn.addEventListener('click', async () => {
        toggleConsentBtn.disabled = true;
        try {
          const res = await fetch('/api/system/consent', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ consent_given: !currentConsent })
          });
          if (res.ok) {
            const cData = await res.json();
            renderConsentUI(cData.consent_given);
            showToast(
              cData.consent_given ? 'Gemini API consent granted.' : 'Gemini API consent revoked.',
              'info'
            );
          }
        } catch (e) {
          showToast('Could not update consent.', 'error');
          toggleConsentBtn.disabled = false;
        }
      });
    }

    // ---- Model status from /api/models/status ----
    try {
      const res = await fetch('/api/models/status');
      if (res.ok) {
        const data = await res.json();
        if (geminiModelBadgeEl && data.gemini_model) {
          geminiModelBadgeEl.textContent = data.gemini_model;
        }
        if (geminiStatusEl) {
          geminiStatusEl.innerHTML = data.gemini_configured
            ? `<span class="badge bg-success">✓ Configured (${data.gemini_model || 'gemini'})</span>`
            : '<span class="badge bg-danger">✗ API Key Missing</span>';
        }
        if (transformerStatusEl) {
          const isST = data.sentence_transformer || data.transformer_loaded;
          transformerStatusEl.innerHTML = isST
            ? '<span class="badge bg-success">✓ Loaded (all-MiniLM-L6-v2)</span>'
            : '<span class="badge bg-secondary">Not Loaded</span>';
        }
        if (spacyStatusEl) {
          const isSpacy = data.spacy || data.spacy_loaded;
          const modelName = data.spacy_model || 'regex fallback';
          spacyStatusEl.innerHTML = isSpacy
            ? `<span class="badge bg-success">✓ Loaded (${modelName})</span>`
            : '<span class="badge bg-info text-dark">Regex Fallback</span>';
        }
      } else {
        throw new Error('Status endpoint unavailable');
      }
    } catch (e) {
      console.warn('Model status fetch failed:', e);
      if (geminiStatusEl) geminiStatusEl.innerHTML = '<span class="badge bg-warning text-dark">Status Unavailable</span>';
      if (spacyStatusEl) spacyStatusEl.innerHTML = '<span class="badge bg-warning text-dark">Status Unavailable</span>';
      if (transformerStatusEl) transformerStatusEl.innerHTML = '<span class="badge bg-warning text-dark">Status Unavailable</span>';
    }

    // ---- Data statistics from /api/system/stats ----
    try {
      const statsRes = await fetch('/api/system/stats');
      if (statsRes.ok) {
        const s = await statsRes.json();
        const setEl = (id, val) => { const el = document.getElementById(id); if (el) el.textContent = val; };
        setEl('statTotalEntries', s.total_entries ?? '—');
        setEl('statProcessed', s.processed_entries ?? '—');
        setEl('statFailed', s.failed_entries ?? '—');
        setEl('statExperiences', s.extracted_experiences ?? '—');
        setEl('statPatterns', s.discovered_patterns ?? '—');
        setEl('statEmbeddings', s.stored_embeddings ?? '—');
        setEl('statEmbeddingFiles', `${s.embedding_files_on_disk ?? 0} files`);
        const bytes = s.embedding_storage_bytes || 0;
        const sizeStr = bytes > 1048576
          ? `${(bytes / 1048576).toFixed(1)} MB`
          : bytes > 1024
          ? `${(bytes / 1024).toFixed(1)} KB`
          : `${bytes} B`;
        setEl('statEmbeddingSize', sizeStr);
      }
    } catch (e) {
      console.warn('Stats fetch failed:', e);
    }

    // ---- Export data via /api/system/export (server-side download) ----
    if (exportDataBtn) {
      exportDataBtn.addEventListener('click', () => {
        const dateStr = new Date().toISOString().split('T')[0];
        // Trigger browser download by navigating to the endpoint
        const a = document.createElement('a');
        a.href = '/api/system/export';
        a.download = `wellbeing-export-${dateStr}.json`;
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        showToast('Export download started!', 'success');
      });
    }

    // ---- Delete all data via DELETE /api/system/data ----
    if (clearDataBtn) {
      clearDataBtn.addEventListener('click', async () => {
        const confirmed = confirm(
          'DANGER: Permanently delete ALL journal entries, extracted experiences, patterns and embeddings?\n\nThis cannot be undone.'
        );
        if (!confirmed) return;

        const secondCheck = prompt('Type DELETE (all caps) to confirm:');
        if (secondCheck !== 'DELETE') {
          showToast('Deletion cancelled.', 'info');
          return;
        }

        clearDataBtn.disabled = true;
        clearDataBtn.textContent = 'Deleting…';
        try {
          const res = await fetch('/api/system/data', { method: 'DELETE' });
          if (!res.ok) throw new Error('Delete API returned ' + res.status);
          const result = await res.json();
          showToast(
            `Deleted ${result.deleted_entries} entries, ${result.deleted_patterns} patterns, ${result.deleted_embedding_files} files.`,
            'success'
          );
          setTimeout(() => window.location.href = '/', 1200);
        } catch (err) {
          console.error('Deletion failed:', err);
          showToast('Deletion failed. Check the server logs.', 'error');
          clearDataBtn.disabled = false;
          clearDataBtn.textContent = 'Delete All Data';
        }
      });
    }
  }

  // -------------------------------------------------------------------------
  // 5. Timeline Page Controller
  // -------------------------------------------------------------------------

  const ASPECT_COLORS = {
    sleep: '#3b82f6',
    stress: '#ef4444',
    energy: '#10b981',
    concentration: '#8b5cf6',
    physical_activity: '#f59e0b',
    mood: '#ec4899',
    workload: '#6366f1',
    food: '#14b8a6',
  };

  const EMOTION_COLORS = {
    joy: '#10b981', sadness: '#3b82f6', fear: '#8b5cf6',
    anger: '#ef4444', disgust: '#f59e0b', surprise: '#ec4899',
    neutral: '#94a3b8', uncertain: '#cbd5e1',
  };

  async function initTimelinePage() {
    const refreshBtn = document.getElementById('tlRefreshBtn');
    const spinner = document.getElementById('tlRefreshSpinner');
    const granularityBtns = document.querySelectorAll('#tlGranularity button');

    let granularity = 'daily';

    // Granularity toggle
    granularityBtns.forEach(btn => {
      btn.addEventListener('click', () => {
        granularityBtns.forEach(b => {
          b.classList.remove('btn-detective', 'active');
          b.classList.add('btn-detective-outline');
        });
        btn.classList.remove('btn-detective-outline');
        btn.classList.add('btn-detective', 'active');
        granularity = btn.dataset.value;
      });
    });

    // Refresh
    if (refreshBtn) {
      refreshBtn.addEventListener('click', () => loadTimeline());
    }

    async function loadTimeline() {
      if (spinner) spinner.classList.remove('d-none');
      if (refreshBtn) refreshBtn.disabled = true;

      const startDate = document.getElementById('tlStartDate')?.value || '';
      const endDate = document.getElementById('tlEndDate')?.value || '';

      let url = `/api/timeline?granularity=${granularity}`;
      if (startDate) url += `&start_date=${startDate}`;
      if (endDate) url += `&end_date=${endDate}`;

      try {
        const res = await fetch(url);
        if (!res.ok) throw new Error('Timeline API error ' + res.status);
        const data = await res.json();
        renderTimeline(data);
      } catch (err) {
        console.error('Timeline fetch failed:', err);
        showToast('Could not load timeline data.', 'error');
      } finally {
        if (spinner) spinner.classList.add('d-none');
        if (refreshBtn) refreshBtn.disabled = false;
      }
    }

    function getSelectedAspects() {
      return Array.from(
        document.querySelectorAll('#tlAspectToggles input[type="checkbox"]:checked')
      ).map(cb => cb.value);
    }

    function renderTimeline(data) {
      const emptyState = document.getElementById('tlEmptyState');
      const statsRow = document.getElementById('tlStatsRow');
      const cards = ['tlChartACard', 'tlChartBCard', 'tlChartCCard', 'tlChartDCard'];

      if (!data.periods || data.periods.length === 0) {
        emptyState?.classList.remove('d-none');
        statsRow?.classList.add('d-none');
        cards.forEach(id => document.getElementById(id)?.classList.add('d-none'));
        return;
      }

      emptyState?.classList.add('d-none');
      statsRow?.classList.remove('d-none');
      cards.forEach(id => document.getElementById(id)?.classList.remove('d-none'));

      const periods = data.periods;
      const xLabels = periods.map(p => p.date);
      const selectedAspects = getSelectedAspects();

      // ---- Stats row ----
      const setEl = (id, val) => { const el = document.getElementById(id); if (el) el.textContent = val; };
      setEl('tlStatPeriods', periods.length);
      setEl('tlStatExperiences', data.total_experiences ?? 0);

      const topAspect = Object.entries(data.aspect_totals || {})
        .sort((a, b) => b[1] - a[1]).find(([, v]) => v > 0);
      setEl('tlStatTopAspect', topAspect ? topAspect[0].replace('_', ' ') : '—');

      const topEmotion = Object.entries(data.emotion_totals || {})
        .sort((a, b) => b[1] - a[1]).find(([, v]) => v > 0);
      setEl('tlStatTopEmotion', topEmotion ? topEmotion[0] : '—');

      const plotlyConfig = { responsive: true, displayModeBar: false };
      const baseLayout = {
        margin: { t: 10, r: 10, l: 40, b: 50 },
        font: { family: 'Inter, sans-serif', size: 12 },
        paper_bgcolor: 'transparent',
        plot_bgcolor: '#f8fafc',
        xaxis: { gridcolor: '#e2e8f0', tickangle: -30 },
        yaxis: { gridcolor: '#e2e8f0' },
        hovermode: 'x unified',
        legend: { orientation: 'h', y: -0.25 },
      };

      // ---- Chart A: Aspect line trends ----
      const chartADiv = document.getElementById('tlChartA');
      if (chartADiv && typeof Plotly !== 'undefined') {
        const traces = selectedAspects.map(asp => ({
          x: xLabels,
          y: periods.map(p => p.aspects[asp] || 0),
          name: asp.replace('_', ' '),
          type: 'scatter',
          mode: 'lines+markers',
          line: { color: ASPECT_COLORS[asp] || '#64748b', width: 2.5 },
          marker: { size: 5 },
        }));
        Plotly.react(chartADiv, traces, { ...baseLayout, yaxis: { ...baseLayout.yaxis, title: 'Mentions' } }, plotlyConfig);
      }

      // ---- Chart B: Emotion distribution bar ----
      const chartBDiv = document.getElementById('tlChartB');
      if (chartBDiv && typeof Plotly !== 'undefined') {
        const emoEntries = Object.entries(data.emotion_totals || {}).filter(([, v]) => v > 0);
        const emoTrace = {
          x: emoEntries.map(([k]) => k),
          y: emoEntries.map(([, v]) => v),
          type: 'bar',
          marker: { color: emoEntries.map(([k]) => EMOTION_COLORS[k] || '#94a3b8') },
          text: emoEntries.map(([, v]) => v),
          textposition: 'auto',
        };
        Plotly.react(chartBDiv, [emoTrace], {
          ...baseLayout,
          margin: { ...baseLayout.margin, b: 60 },
          legend: { orientation: 'h', y: -0.35 },
          yaxis: { ...baseLayout.yaxis, title: 'Count' },
        }, plotlyConfig);
      }

      // ---- Chart C: Stacked aspect bar ----
      const chartCDiv = document.getElementById('tlChartC');
      if (chartCDiv && typeof Plotly !== 'undefined') {
        const stackTraces = selectedAspects.map(asp => ({
          x: xLabels,
          y: periods.map(p => p.aspects[asp] || 0),
          name: asp.replace('_', ' '),
          type: 'bar',
          marker: { color: ASPECT_COLORS[asp] || '#64748b' },
        }));
        Plotly.react(chartCDiv, stackTraces, {
          ...baseLayout,
          barmode: 'stack',
          yaxis: { ...baseLayout.yaxis, title: 'Mentions' },
        }, plotlyConfig);
      }

      // ---- Chart D: Entry activity bar ----
      const chartDDiv = document.getElementById('tlChartD');
      if (chartDDiv && typeof Plotly !== 'undefined') {
        const actTrace = {
          x: xLabels,
          y: periods.map(p => p.entry_count || 0),
          type: 'bar',
          marker: { color: '#6366f1' },
          text: periods.map(p => p.entry_count || 0),
          textposition: 'auto',
          name: 'Entries',
        };
        Plotly.react(chartDDiv, [actTrace], {
          ...baseLayout,
          margin: { ...baseLayout.margin, b: 60 },
          legend: { orientation: 'h', y: -0.35 },
          yaxis: { ...baseLayout.yaxis, title: 'Entries', dtick: 1 },
        }, plotlyConfig);
      }
    }

    // Re-render when aspects change
    document.querySelectorAll('#tlAspectToggles input[type="checkbox"]').forEach(cb => {
      cb.addEventListener('change', () => {
        const refreshBtn = document.getElementById('tlRefreshBtn');
        if (refreshBtn) refreshBtn.click();
      });
    });

    // Initial load
    loadTimeline();
  }

  // -------------------------------------------------------------------------
  // 6. Semantic Search Page Controller
  // -------------------------------------------------------------------------
  async function initSearchPage() {
    const queryInput = document.getElementById('srQuery');
    const searchBtn = document.getElementById('srSearchBtn');
    const spinner = document.getElementById('srSpinner');
    const thresholdSlider = document.getElementById('srThreshold');
    const thresholdLabel = document.getElementById('srThresholdLabel');
    const topKSelect = document.getElementById('srTopK');
    const resultsDiv = document.getElementById('srResults');
    const resultsList = document.getElementById('srResultsList');
    const noResultsDiv = document.getElementById('srNoResults');
    const noResultsMsg = document.getElementById('srNoResultsMsg');
    const resultMeta = document.getElementById('srResultMeta');
    const emptyState = document.getElementById('srEmptyState');
    const suggestionsSection = document.getElementById('srSuggestionsSection');

    // Threshold slider label update
    if (thresholdSlider && thresholdLabel) {
      thresholdSlider.addEventListener('input', () => {
        thresholdLabel.textContent = thresholdSlider.value + '%';
      });
    }

    // Suggestion chips
    document.querySelectorAll('.sr-suggestion').forEach(btn => {
      btn.addEventListener('click', () => {
        if (queryInput) queryInput.value = btn.dataset.q;
        performSearch();
      });
    });

    // Search button
    if (searchBtn) {
      searchBtn.addEventListener('click', () => performSearch());
    }

    // Enter key in search box
    if (queryInput) {
      queryInput.addEventListener('keydown', e => {
        if (e.key === 'Enter') performSearch();
      });
    }

    async function performSearch() {
      const query = queryInput?.value?.trim();
      if (!query || query.length < 2) {
        showToast('Please enter at least 2 characters.', 'info');
        return;
      }

      const threshold = ((parseInt(thresholdSlider?.value || '35')) / 100).toFixed(2);
      const topK = topKSelect?.value || '10';

      // Show spinner
      if (spinner) spinner.classList.remove('d-none');
      if (searchBtn) searchBtn.disabled = true;
      if (suggestionsSection) suggestionsSection.classList.add('d-none');

      try {
        const url = `/api/search?q=${encodeURIComponent(query)}&top_k=${topK}&threshold=${threshold}`;
        const res = await fetch(url);

        if (res.status === 503) {
          showToast('NLP models not yet initialised. Please wait a moment and try again.', 'error');
          return;
        }
        if (!res.ok) throw new Error('Search API error ' + res.status);

        const data = await res.json();
        renderSearchResults(data, query);
      } catch (err) {
        console.error('Semantic search failed:', err);
        showToast('Search failed. Please try again.', 'error');
        if (emptyState) emptyState.classList.add('d-none');
        if (resultsDiv) resultsDiv.classList.remove('d-none');
        if (noResultsDiv) noResultsDiv.classList.remove('d-none');
      } finally {
        if (spinner) spinner.classList.add('d-none');
        if (searchBtn) searchBtn.disabled = false;
      }
    }

    function renderSearchResults(data, query) {
      if (!resultsDiv) return;

      const results = data.results || [];

      // Show results panel, hide empty state
      if (emptyState) emptyState.classList.add('d-none');
      resultsDiv.classList.remove('d-none');

      if (results.length === 0) {
        if (resultsList) resultsList.innerHTML = '';
        if (noResultsDiv) noResultsDiv.classList.remove('d-none');
        if (noResultsMsg) noResultsMsg.textContent = data.message || 'No results found. Try lowering the threshold.';
        if (resultMeta) resultMeta.textContent = '';

        // Check if truly empty DB
        if (data.message && data.message.includes('No processed')) {
          if (emptyState) emptyState.classList.remove('d-none');
          resultsDiv.classList.add('d-none');
        }
        return;
      }

      if (noResultsDiv) noResultsDiv.classList.add('d-none');
      if (resultMeta) {
        resultMeta.textContent = `${results.length} result${results.length !== 1 ? 's' : ''} for "${query}"`;
      }

      if (resultsList) {
        resultsList.innerHTML = results.map(r => {
          const similarity = Math.round((r.similarity || 0) * 100);
          const simColor = similarity >= 70 ? 'success' : similarity >= 50 ? 'warning' : 'secondary';
          const dateStr = r.entry_date ? new Date(r.entry_date + 'T00:00:00').toLocaleDateString('en-IN', {
            year: 'numeric', month: 'short', day: 'numeric'
          }) : '—';

          // Highlight query words in matched sentence
          const sentence = r.matched_sentence || '';
          const preview = r.entry_preview || '';

          return `
            <div class="detective-card mb-3 p-0">
              <div class="p-3">
                <div class="d-flex align-items-center justify-content-between flex-wrap gap-2 mb-2">
                  <div class="d-flex align-items-center gap-2">
                    <span class="badge bg-${simColor}-subtle text-${simColor}-emphasis border border-${simColor}-subtle">
                      ${similarity}% match
                    </span>
                    <span class="small text-muted">${dateStr}</span>
                  </div>
                  <a href="/analysis/${r.entry_id}" class="btn btn-sm btn-detective-outline">
                    View Analysis ➔
                  </a>
                </div>
                <p class="mb-2 text-dark fw-medium">"${sentence}"</p>
                <p class="small text-muted mb-0 text-truncate">${preview}</p>
              </div>
            </div>
          `;
        }).join('');
      }
    }
  }

  // -------------------------------------------------------------------------
  // Discoveries Page Controller (Stage 3)
  // -------------------------------------------------------------------------
  function initDiscoveriesPage() {
    const insufficientContainer = document.getElementById('insufficientDataContainer');
    const contentContainer = document.getElementById('discoveriesContentContainer');
    const totalCountEl = document.getElementById('totalPatternsCount');
    const analyzedCountEl = document.getElementById('entriesAnalyzedCount');
    const patternsGrid = document.getElementById('patternsGrid');
    const refreshBtn = document.getElementById('refreshDiscoveriesBtn');
    const refreshSpinner = document.getElementById('refreshSpinner');
    const refreshIcon = document.getElementById('refreshIcon');
    const refreshText = document.getElementById('refreshText');
    const seedBtn = document.getElementById('seedDemoDataBtn');
    const progressBar = document.getElementById('entryProgressBar');
    const progressText = document.getElementById('entryCountProgressText');
    const filterGroup = document.getElementById('patternFilterGroup');
    const filteredCountEl = document.getElementById('patternFilteredCount');

    // Modal elements
    const evidenceModalEl = document.getElementById('evidenceModal');
    const modalSubtitle = document.getElementById('evidenceModalSubtitle');
    const modalLimitations = document.getElementById('evidenceModalLimitations');
    const modalEntriesCount = document.getElementById('evidenceEntriesCount');
    const modalEntriesList = document.getElementById('evidenceEntriesList');

    let allPatterns = [];
    let currentFilter = 'all';

    function setRefreshing(isRefreshing) {
      if (!refreshBtn) return;
      refreshBtn.disabled = isRefreshing;
      if (refreshSpinner) refreshSpinner.classList.toggle('d-none', !isRefreshing);
      if (refreshIcon) refreshIcon.classList.toggle('d-none', isRefreshing);
      if (refreshText) refreshText.textContent = isRefreshing ? 'Mining Patterns...' : 'Refresh Patterns';
    }

    function getPatternTypeBadge(type) {
      switch (type) {
        case 'co_occurrence':
          return '<span class="badge bg-primary-subtle text-primary border border-primary-subtle">📊 Co-occurrence</span>';
        case 'explicit_relation':
          return '<span class="badge bg-warning-subtle text-warning-emphasis border border-warning-subtle">⚡ Explicit Link</span>';
        case 'semantic_cluster':
          return '<span class="badge bg-info-subtle text-info-emphasis border border-info-subtle">🧠 Semantic Cluster</span>';
        case 'temporal_recurrence':
          return '<span class="badge bg-success-subtle text-success border border-success-subtle">📅 Temporal Recurrence</span>';
        case 'trend':
          return '<span class="badge bg-secondary-subtle text-secondary border border-secondary-subtle">📈 Trend</span>';
        default:
          return '<span class="badge bg-light text-dark border">🔍 Pattern</span>';
      }
    }

    function renderPatternCards(patterns) {
      if (!patternsGrid) return;
      patternsGrid.innerHTML = '';

      const filtered = patterns.filter(p => {
        if (currentFilter === 'all') return true;
        return p.pattern_type === currentFilter;
      });

      if (filteredCountEl) {
        filteredCountEl.textContent = `Showing ${filtered.length} of ${patterns.length} patterns`;
      }

      if (filtered.length === 0) {
        patternsGrid.innerHTML = `
          <div class="col-12 text-center py-5">
            <div class="fs-2 mb-2">🔎</div>
            <h6 class="fw-bold text-secondary">No patterns match the selected filter</h6>
            <p class="small text-muted">Try selecting "All Discoveries" to view the full pattern set.</p>
          </div>
        `;
        return;
      }

      filtered.forEach(p => {
        let aspects = [];
        try {
          aspects = typeof p.relevant_aspects === 'string' ? JSON.parse(p.relevant_aspects) : (p.relevant_aspects || []);
        } catch (e) {
          aspects = [];
        }

        const aspectBadges = aspects.map(asp => {
          return `<span class="aspect-badge ${aspectBadgeClass(asp)}">${aspectIcon(asp)} ${asp.replace(/_/g, ' ')}</span>`;
        }).join(' ');

        const col = document.createElement('div');
        col.className = 'col-lg-6';

        col.innerHTML = `
          <div class="pattern-card h-100 d-flex flex-column justify-content-between">
            <div>
              <div class="d-flex align-items-center justify-content-between mb-2">
                ${getPatternTypeBadge(p.pattern_type)}
                <span class="badge bg-light text-muted border">${p.evidence_count} entries</span>
              </div>

              <div class="mb-2 d-flex flex-wrap gap-1">
                ${aspectBadges}
              </div>

              <h5 class="fw-bold text-dark mb-2">${p.title}</h5>
              <p class="small text-secondary mb-3">${p.explanation}</p>

              <!-- Academic Limitation Callout -->
              <div class="p-2 rounded bg-light border border-light-subtle small text-muted mb-3">
                <strong class="d-block text-dark mb-1">⚖️ Limitation:</strong>
                ${p.limitations}
              </div>
            </div>

            <!-- Footer Action & Metrics -->
            <div class="pattern-metrics mt-auto d-flex align-items-center justify-content-between">
              <div class="pattern-metric-item">
                <span class="pattern-metric-label">Evidence Type</span>
                <span class="small fw-semibold text-capitalize">${(p.evidence_type || '').replace(/_/g, ' ')}</span>
              </div>
              <button class="btn btn-sm btn-outline-primary view-evidence-btn" data-pattern-id="${p.id}">
                View Supporting Entries (${p.evidence_count})
              </button>
            </div>
          </div>
        `;

        patternsGrid.appendChild(col);
      });

      // Attach evidence modal listeners
      patternsGrid.querySelectorAll('.view-evidence-btn').forEach(btn => {
        btn.addEventListener('click', () => {
          const patId = btn.getAttribute('data-pattern-id');
          openEvidenceModal(patId);
        });
      });
    }

    async function openEvidenceModal(patternId) {
      if (!patternId || !evidenceModalEl) return;
      try {
        const res = await fetch(`/api/discoveries/${patternId}`);
        if (!res.ok) throw new Error('Could not fetch pattern evidence');
        const detail = await res.json();

        const titleEl = document.getElementById('evidenceModalLabel');
        if (titleEl) titleEl.textContent = detail.title;
        if (modalSubtitle) modalSubtitle.textContent = `Evidence Type: ${detail.evidence_type.replace(/_/g, ' ')}`;
        if (modalLimitations) modalLimitations.textContent = detail.limitations;
        if (modalEntriesCount) modalEntriesCount.textContent = detail.evidence_count;

        if (modalEntriesList) {
          modalEntriesList.innerHTML = '';
          const entries = detail.supporting_entries || [];

          if (entries.length === 0) {
            modalEntriesList.innerHTML = '<div class="text-muted small">No specific entries found.</div>';
          } else {
            entries.forEach(item => {
              const itemDiv = document.createElement('div');
              itemDiv.className = 'p-3 rounded border bg-light';

              const aspectBadges = (item.matched_aspects || []).map(asp => {
                return `<span class="aspect-badge ${aspectBadgeClass(asp)}">${aspectIcon(asp)} ${asp.replace(/_/g, ' ')}</span>`;
              }).join(' ');

              const sentencesList = (item.matched_sentences || []).map(s => {
                return `<li class="mb-1"><em>"${s}"</em></li>`;
              }).join('');

              itemDiv.innerHTML = `
                <div class="d-flex align-items-center justify-content-between mb-2">
                  <span class="badge bg-white text-dark border fw-bold">📅 ${formatDate(item.entry_date)}</span>
                  <div class="d-flex gap-1">${aspectBadges}</div>
                </div>
                <div class="small text-muted mb-2">
                  <strong>Full Entry:</strong> "${item.entry_text}"
                </div>
                ${sentencesList ? `
                  <div class="p-2 rounded bg-white border small">
                    <strong class="text-primary d-block mb-1">Matched Sentences:</strong>
                    <ul class="mb-0 ps-3">${sentencesList}</ul>
                  </div>
                ` : ''}
              `;
              modalEntriesList.appendChild(itemDiv);
            });
          }
        }

        if (window.bootstrap && window.bootstrap.Modal) {
          const modalInstance = window.bootstrap.Modal.getOrCreateInstance(evidenceModalEl);
          modalInstance.show();
        }
      } catch (err) {
        showToast('Failed to load evidence details', 'error');
      }
    }

    async function loadDiscoveries() {
      try {
        const res = await fetch('/api/discoveries');
        if (!res.ok) throw new Error('Failed to load discoveries');
        const data = await res.json();

        const entriesAnalyzed = data.entries_analyzed || 0;
        allPatterns = data.patterns || [];

        if (entriesAnalyzed < 10) {
          if (insufficientContainer) insufficientContainer.classList.remove('d-none');
          if (contentContainer) contentContainer.classList.add('d-none');
          if (progressText) progressText.textContent = `${entriesAnalyzed} / 10`;
          if (progressBar) progressBar.style.width = `${Math.min(100, (entriesAnalyzed / 10) * 100)}%`;
        } else {
          if (insufficientContainer) insufficientContainer.classList.add('d-none');
          if (contentContainer) contentContainer.classList.remove('d-none');
          if (totalCountEl) totalCountEl.textContent = allPatterns.length;
          if (analyzedCountEl) analyzedCountEl.textContent = entriesAnalyzed;
          renderPatternCards(allPatterns);
        }
      } catch (err) {
        showToast('Error communicating with pattern discovery engine', 'error');
      }
    }

    // Refresh action
    if (refreshBtn) {
      refreshBtn.addEventListener('click', async () => {
        setRefreshing(true);
        try {
          const res = await fetch('/api/discoveries/refresh', { method: 'POST' });
          if (!res.ok) throw new Error('Refresh failed');
          const data = await res.json();
          allPatterns = data.patterns || [];
          showToast(`Discovery refreshed: ${allPatterns.length} patterns identified.`, 'success');
          await loadDiscoveries();
        } catch (err) {
          showToast('Failed to refresh discoveries', 'error');
        } finally {
          setRefreshing(false);
        }
      });
    }

    // Seed Demo action
    if (seedBtn) {
      seedBtn.addEventListener('click', async () => {
        seedBtn.disabled = true;
        seedBtn.textContent = '⏳ Processing 14 Entries...';
        try {
          const res = await fetch('/api/journal/seed-demo', { method: 'POST' });
          if (!res.ok) throw new Error('Seeding failed');
          const data = await res.json();
          showToast(data.message || 'Demo data loaded successfully!', 'success');
          await loadDiscoveries();
        } catch (err) {
          showToast('Failed to load demo data', 'error');
        } finally {
          seedBtn.disabled = false;
          seedBtn.textContent = '📚 Load 14 Longitudinal Demo Entries';
        }
      });
    }

    // Filter clicks
    if (filterGroup) {
      filterGroup.querySelectorAll('button').forEach(btn => {
        btn.addEventListener('click', () => {
          filterGroup.querySelectorAll('button').forEach(b => b.classList.remove('active'));
          btn.classList.add('active');
          currentFilter = btn.getAttribute('data-filter') || 'all';
          renderPatternCards(allPatterns);
        });
      });
    }

    loadDiscoveries();
  }

  // -------------------------------------------------------------------------
  // Page Bootstrapper
  // -------------------------------------------------------------------------
  document.addEventListener('DOMContentLoaded', () => {
    initMobileNav();

    const pageId = document.body.getAttribute('data-page') || '';

    if (pageId === 'dashboard') {
      initDashboard();
    } else if (pageId === 'journal') {
      initJournalPage();
    } else if (pageId === 'analysis') {
      initAnalysisPage();
    } else if (pageId === 'discoveries') {
      initDiscoveriesPage();
    } else if (pageId === 'settings') {
      initSettingsPage();
    } else if (pageId === 'timeline') {
      initTimelinePage();
    } else if (pageId === 'search') {
      initSearchPage();
    }
  });

  // Expose global helpers to window
  window.WellbeingDetective = {
    aspectBadgeClass,
    aspectIcon,
    polarityBadgeClass,
    polarityIcon,
    formatDate,
    truncate,
    showToast,
    loadJournalHistory,
    startAnalysisPolling
  };

})();
