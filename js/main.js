// MoGe-4D Project Page Interactive Scripts

document.addEventListener('DOMContentLoaded', () => {
  initTopNav();
  initShowcaseGallery();
  initComparisonViewer();
  initEvaluationCharts();
  initCopyBibtex();
});

/* ==========================================================================
   0. Top Navigation Bar (Scroll Spy & Mobile Menu)
   ========================================================================== */
function initTopNav() {
  const links = Array.from(document.querySelectorAll('[data-toc-link]'));
  const toggleBtn = document.getElementById('mobile-nav-toggle');
  const mobileMenu = document.getElementById('mobile-nav-menu');

  // Toggle the mobile dropdown menu and close it automatically after selecting a section.
  if (toggleBtn && mobileMenu) {
    toggleBtn.addEventListener('click', () => {
      const isHidden = mobileMenu.classList.toggle('hidden');
      toggleBtn.setAttribute('aria-expanded', String(!isHidden));
    });
    mobileMenu.querySelectorAll('a').forEach(link => {
      link.addEventListener('click', () => {
        mobileMenu.classList.add('hidden');
        toggleBtn.setAttribute('aria-expanded', 'false');
      });
    });
  }

  if (!links.length) return;

  // Highlight the current section across desktop and mobile nav links while scrolling.
  const sectionIds = [...new Set(links.map(link => link.dataset.tocLink))];
  const sections = sectionIds.map(id => document.getElementById(id)).filter(Boolean);

  function updateActiveNav() {
    const triggerY = window.scrollY + window.innerHeight * 0.28;
    let activeId = sections[0]?.id;
    for (const section of sections) {
      if (section.offsetTop <= triggerY) activeId = section.id;
    }
    // Select the final section when scrolled to the page bottom even if it is shorter than the trigger offset.
    if (window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 24) activeId = sections[sections.length - 1]?.id || activeId;
    links.forEach(link => link.classList.toggle('is-active', link.dataset.tocLink === activeId));
  }

  window.addEventListener('scroll', updateActiveNav, { passive: true });
  window.addEventListener('resize', updateActiveNav);
  updateActiveNav();
}

/* ==========================================================================
   1. Showcase Gallery Logic
   ========================================================================== */
const showcaseCases = [
  'swing',
  'fight_video',
  'wash_hands',
  'snowboard',
  'spin',
  'running',
  'dog',
  'drift-straight',
  'handwavy',
  'soapbox',
  'bike-packing',
  'dogs-scale',
  'pigs',
  'dog-gooses',
  'bmx-rider',
  'longboard',
  'car-turn',
  'boxing',
  'mallard-fly',
  'Chen_background',
];

let currentCaseIndex = 0;

function initShowcaseGallery() {
  const videoPlayer = document.getElementById('gallery-video') || document.getElementById('showcase-video');
  const carouselContainer = document.getElementById('gallery-thumbnails') || document.getElementById('showcase-thumbnails');

  if (!videoPlayer || !carouselContainer) return;

  // Render Thumbnails (image-only, no text labels)
  carouselContainer.innerHTML = '';
  showcaseCases.forEach((caseId, index) => {
    const thumbWrapper = document.createElement('button');
    thumbWrapper.className = `gallery-thumb flex-shrink-0 w-28 md:w-32 rounded-lg overflow-hidden border border-slate-200 bg-slate-900 transition ${index === currentCaseIndex ? 'active ring-2 ring-orange-700' : 'opacity-75 hover:opacity-100'}`;
    thumbWrapper.setAttribute('aria-label', `Select case ${caseId}`);
    thumbWrapper.innerHTML = `
      <div class="aspect-[4/3] w-full bg-slate-900 overflow-hidden">
        <img src="assets/gallery/${caseId}.jpg" alt="${caseId}" class="w-full h-full object-cover" loading="lazy" />
      </div>
    `;
    thumbWrapper.addEventListener('click', () => {
      selectCase(index);
    });
    carouselContainer.appendChild(thumbWrapper);
  });

  function selectCase(index) {
    currentCaseIndex = index;
    const thumbs = carouselContainer.querySelectorAll('.gallery-thumb');
    thumbs.forEach((thumb, idx) => {
      if (idx === index) {
        thumb.classList.add('active', 'ring-2', 'ring-orange-700');
        thumb.classList.remove('opacity-75');
      } else {
        thumb.classList.remove('active', 'ring-2', 'ring-orange-700');
        thumb.classList.add('opacity-75');
      }
    });

    updateVideoSource();
  }

  function updateVideoSource() {
    const caseId = showcaseCases[currentCaseIndex];
    const src = `assets/gallery/${caseId}_warp.mp4`;
    videoPlayer.src = src;
    videoPlayer.load();
    videoPlayer.play().catch(() => {});
  }

  // Initial load
  selectCase(0);
}

/* ==========================================================================
   2. Qualitative Comparisons Logic
   ========================================================================== */
const comparisonCases = [
  { id: 'car-turn', name: 'Car Turn' },
  { id: 'drift-straight', name: 'Drift Straight' },
  { id: 'fight_video', name: 'Fight Video' },
  { id: 'horsejump-high', name: 'Horsejump High' },
  { id: 'parkour', name: 'Parkour' },
  { id: 'snowboard', name: 'Snowboard' },
  { id: 'soapbox', name: 'Soapbox' },
  { id: 'spin', name: 'Spin' },
  { id: 'wash_hands', name: 'Wash Hands' }
];

let currentCompCaseIndex = 0;
let currentCompBaseline = 'arc';

function initComparisonViewer() {
  const oursVideo = document.getElementById('comp-ours-video');
  const baselineVideo = document.getElementById('comp-baseline-video');
  const baselineSelect = document.getElementById('comp-baseline-select');
  const baselineNote = document.getElementById('comp-baseline-note');
  const thumbnailsContainer = document.getElementById('comp-thumbnails');

  if (!oursVideo || !baselineVideo || !baselineSelect || !thumbnailsContainer) return;

  function updateVideos() {
    const activeCase = comparisonCases[currentCompCaseIndex];
    const oursSrc = `assets/comparison/videos/${activeCase.id}_moge4d.mp4`;
    const baselineSrc = `assets/comparison/videos/${activeCase.id}_${currentCompBaseline}.mp4`;

    const syncTime = oursVideo.currentTime || 0;

    oursVideo.src = oursSrc;
    oursVideo.load();
    oursVideo.play().catch(() => {});

    baselineVideo.src = baselineSrc;
    baselineVideo.load();
    baselineVideo.play().catch(() => {});

    if (baselineNote) {
      if (currentCompBaseline === 'open_d4rt') {
        baselineNote.classList.remove('hidden');
      } else {
        baselineNote.classList.add('hidden');
      }
    }
  }

  baselineSelect.addEventListener('change', (e) => {
    currentCompBaseline = e.target.value;
    updateVideos();
  });

  function selectCompCase(index) {
    currentCompCaseIndex = index;
    const thumbs = thumbnailsContainer.querySelectorAll('.gallery-thumb');
    thumbs.forEach((thumb, idx) => {
      if (idx === index) {
        thumb.classList.add('active', 'ring-2', 'ring-orange-700');
        thumb.classList.remove('opacity-75');
      } else {
        thumb.classList.remove('active', 'ring-2', 'ring-orange-700');
        thumb.classList.add('opacity-75');
      }
    });
    updateVideos();
  }

  // Render Thumbnails (image-only, no text labels)
  thumbnailsContainer.innerHTML = '';
  comparisonCases.forEach((item, index) => {
    const thumbWrapper = document.createElement('button');
    thumbWrapper.className = `gallery-thumb shrink-0 w-28 md:w-32 rounded-lg overflow-hidden border border-slate-200 bg-slate-900 transition ${index === currentCompCaseIndex ? 'active ring-2 ring-orange-700' : 'opacity-75 hover:opacity-100'}`;
    thumbWrapper.setAttribute('aria-label', `Select comparison case ${item.name}`);
    thumbWrapper.innerHTML = `
      <div class="aspect-[4/3] w-full bg-slate-900 overflow-hidden">
        <img src="assets/comparison/thumbs/${item.id}.jpg" alt="${item.name}" class="w-full h-full object-cover" loading="lazy" />
      </div>
    `;
    thumbWrapper.addEventListener('click', () => {
      selectCompCase(index);
    });
    thumbnailsContainer.appendChild(thumbWrapper);
  });

  // Initial load
  selectCompCase(0);
}

/* ==========================================================================
   3. JSON-driven Quantitative Evaluation
   ========================================================================== */
function initEvaluationCharts() {
  const cards = [...document.querySelectorAll('[data-evaluation]')];
  cards.forEach(card => {
    const button = document.getElementById(`tab-eval-${card.dataset.evaluation}`);
    button.setAttribute('aria-controls', card.id);
    button.setAttribute('aria-pressed', String(!card.classList.contains('hidden')));
    button.addEventListener('click', () => {
      cards.forEach(view => {
        const selected = view === card;
        view.classList.toggle('hidden', !selected);
        const tab = document.getElementById(`tab-eval-${view.dataset.evaluation}`);
        tab.setAttribute('aria-pressed', String(selected));
        tab.className = `px-5 py-2 text-xs sm:text-sm font-semibold rounded-lg transition ${selected ? 'bg-orange-700 text-white shadow-sm' : 'text-slate-600 hover:text-slate-900'}`;
      });
      if (window.Chart) Chart.getChart(card.querySelector('canvas'))?.resize();
    });
    loadEvaluationCard(card);
  });
}

function evaluationMetricLabel(column) {
  const parts = column.metric.split('/');
  const key = parts.pop();
  const groups = {
    'camera_space/all': 'Camera Space (All)',
    'camera_space/visible': 'Camera Space (Visible)',
    'world_space/all': 'World Space (All)',
    'world_space/visible': 'World Space (Visible)',
    'depth/affine': 'Depth (Affine)',
    'depth/scale': 'Depth (Scale)',
    'depth/metric': 'Metric Depth',
    metric_scale: 'Scale Factor',
    camera: 'Camera Pose',
    matching: 'Matching',
    global_points: 'Global Points'
  };
  const names = { oa: 'OA', auc: 'AUC', err_mean: 'RelEPE', rel: 'Rel', ate: 'ATE', rpe_rot: 'RPE-R', rpe_trans: 'RPE-t', rd: 'RD', abs_log_error: '|log s|' };
  const threshold = key.match(/^(auc|delta)_(\d+)per$/);
  const name = names[key] || (threshold ? `${threshold[1] === 'auc' ? 'AUC' : '\u03b4'}${threshold[2]}` : key.replaceAll('_', ' '));
  const groupKey = parts.join('/');
  const group = groups[groupKey] || parts.map(part => part.replaceAll('_', ' ')).join(' / ');
  const label = `${name}${column.multiplier === 100 ? ' (%)' : ''} ${column.better === 'high' ? '\u2191' : '\u2193'}`;
  return { group, label, full: group ? `${group} / ${label}` : label };
}

function evaluationMethodName(method) {
  return method.replace(/\\textbf\{([^{}]*)\}/g, '$1').replace(/\\scriptsize\s*/g, '').replaceAll('$', '').replaceAll('\\Omega', 'Ω').replaceAll('Omega', 'Ω').replaceAll('\\pi^3', 'π³').replace(/^Ours\b/, 'MoGe-4D');
}

// Recompute paper-style precision from values, so editing values cannot leave stale formatted strings.
function evaluationNumber(value, width) {
  if (value === null) return '-';
  const integerDigits = Math.max(1, Math.trunc(Math.abs(value)).toString().length);
  for (let decimals = Math.max(0, width - integerDigits); decimals > 0; decimals--) {
    const text = value.toFixed(decimals);
    if (text.replace(/\D/g, '').length <= width) return text;
  }
  return value.toFixed(0);
}

function validateEvaluationData(data, key) {
  const table = data.tables?.[key];
  if (data.schema_version !== 1 || data.status !== 'ok' || !Array.isArray(table?.columns) || !table.columns.length || !Array.isArray(table.rows) || !table.rows.length) {
    throw new Error(`Invalid evaluation schema or empty table: ${key}`);
  }
  const metrics = new Set();
  table.columns.forEach(column => {
    if (!column || typeof column.metric !== 'string' || !column.metric || metrics.has(column.metric) || !['high', 'low'].includes(column.better) || !Number.isInteger(column.width) || column.width < 1 || column.width > 20 || !Number.isFinite(column.multiplier)) {
      throw new Error(`Invalid or duplicate metric in ${key}`);
    }
    metrics.add(column.metric);
  });
  table.rows.forEach(row => {
    if (!row || typeof row.method !== 'string' || !Array.isArray(row.values) || row.values.length !== table.columns.length || row.values.some(value => value !== null && !Number.isFinite(value))) {
      throw new Error(`Invalid method or values in ${key}`);
    }
  });
  if (!Array.isArray(table.benchmarks) || !table.benchmarks.every(name => typeof name === 'string')) throw new Error(`Invalid benchmarks in ${key}`);
  return table;
}

async function loadEvaluationCard(card) {
  const key = card.dataset.table;
  const status = card.querySelector('.evaluation-status');
  try {
    const response = await fetch(`assets/evaluation/${key}.json`, { cache: 'no-store' });
    if (!response.ok) throw new Error(`${key}.json: HTTP ${response.status}`);
    const data = validateEvaluationData(await response.json(), key);
    const defaultIndex = data.columns.findIndex(column => column.metric === card.dataset.defaultMetric);
    if (defaultIndex < 0) throw new Error(`Default metric not found: ${card.dataset.defaultMetric}`);
    renderEvaluationCard(card, data, defaultIndex);
    status.hidden = true;
  } catch (error) {
    console.error(`Failed to load ${key}`, error);
    status.hidden = false;
    status.classList.add('evaluation-error');
    status.setAttribute('role', 'alert');
    status.textContent = `Evaluation unavailable: ${error.message}. Serve this page over HTTP and check the JSON file and Chart.js connection.`;
  }
}

function renderEvaluationCard(card, data, defaultIndex) {
  const table = card.querySelector('table');
  const labels = data.columns.map(evaluationMetricLabel);
  const trackingBaselines = new Set(['St4RTrack', 'Open-D4RT', 'Any4D', 'TraceAnything', 'V-DPM', 'Track4World', '4RC']);
  const rows = data.rows.map(row => ({ ...row, name: evaluationMethodName(row.method), isOurs: /^\\textbf\{Ours\}|^Ours\b|^MoGe-4D\b/.test(row.method) }));
  const rankings = data.columns.map((column, index) => rows.filter(row => row.values[index] !== null).sort((a, b) => column.better === 'high' ? b.values[index] - a.values[index] : a.values[index] - b.values[index]));
  const head = table.createTHead();
  const groupRow = head.insertRow();
  const metricRow = head.insertRow();
  const methodHeader = document.createElement('th');
  methodHeader.textContent = 'Method';
  methodHeader.rowSpan = 2;
  methodHeader.scope = 'col';
  methodHeader.className = 'evaluation-method';
  groupRow.appendChild(methodHeader);

  // Derive contiguous header groups from metric paths, preserving every JSON column in order.
  let previousGroup = null;
  let groupHeader = null;
  const columnCells = data.columns.map((column, index) => {
    const label = labels[index];
    if (label.group && label.group === previousGroup) {
      groupHeader.colSpan++;
    } else {
      groupHeader = document.createElement('th');
      groupHeader.textContent = label.group;
      groupHeader.scope = 'colgroup';
      groupRow.appendChild(groupHeader);
    }
    previousGroup = label.group;
    const cell = label.group ? document.createElement('th') : groupHeader;
    if (label.group) metricRow.appendChild(cell);
    else cell.rowSpan = 2;
    cell.scope = 'col';
    cell.dataset.column = index;
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = label.label;
    button.setAttribute('aria-label', `Compare ${label.full}`);
    button.setAttribute('aria-pressed', 'false');
    button.title = label.full;
    cell.appendChild(button);
    return [cell];
  });

  const body = table.createTBody();
  rows.forEach(row => {
    const tr = body.insertRow();
    if (row.isOurs) tr.className = 'evaluation-ours';
    const method = document.createElement('th');
    method.scope = 'row';
    method.className = 'evaluation-method';
    method.textContent = row.name;
    tr.appendChild(method);
    data.columns.forEach((column, index) => {
      const cell = tr.insertCell();
      cell.dataset.column = index;
      const value = row.values[index];
      const text = evaluationNumber(value, column.width);
      if (value !== null && value === rankings[index][0]?.values[index]) {
        const strong = document.createElement('strong');
        strong.textContent = text;
        cell.appendChild(strong);
      } else cell.textContent = text;
      columnCells[index].push(cell);
    });
  });
  card.querySelector('.evaluation-benchmarks').textContent = `Benchmarks: ${data.benchmarks.join(', ')}. Scroll horizontally to see all metrics.`;

  if (!window.Chart) throw new Error('Chart.js failed to load; the complete table is still available below');
  const canvas = card.querySelector('canvas');
  const chart = new Chart(canvas, {
    type: 'bar',
    data: { labels: [], datasets: [{ data: [], displayValues: [], backgroundColor: [], borderRadius: 4, borderSkipped: false, barPercentage: 0.7 }] },
    plugins: [{
      id: 'evaluationValues',
      afterDatasetsDraw(chart) {
        const ctx = chart.ctx;
        ctx.save();
        ctx.font = '11px Inter, sans-serif';
        ctx.fillStyle = '#334155';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'bottom';
        chart.getDatasetMeta(0).data.forEach((bar, index) => ctx.fillText(chart.data.datasets[0].displayValues[index], bar.x, bar.y - 5));

        // Draw a compact direction badge in the top inset, clear of bars and value labels.
        const left = chart.chartArea.left + 8;
        const top = 4;
        const centerY = top + 12;
        ctx.fillStyle = '#fbf3ef';
        ctx.strokeStyle = '#ead8cf';
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.roundRect(left, top, 108, 24, 12);
        ctx.fill();
        ctx.stroke();
        ctx.strokeStyle = '#a56950';
        ctx.fillStyle = '#9a5c43';
        ctx.lineWidth = 1.25;
        ctx.lineCap = 'round';
        ctx.lineJoin = 'round';
        ctx.beginPath();
        ctx.moveTo(left + 42, centerY);
        ctx.lineTo(left + 14, centerY);
        ctx.moveTo(left + 18, centerY - 3.5);
        ctx.lineTo(left + 14, centerY);
        ctx.lineTo(left + 18, centerY + 3.5);
        ctx.stroke();
        ctx.font = '500 11px Inter, sans-serif';
        ctx.textAlign = 'left';
        ctx.textBaseline = 'middle';
        ctx.fillText('better', left + 54, centerY);
        ctx.restore();
      }
    }],
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: false,
      layout: { padding: { top: 36 } },
      plugins: {
        legend: { display: false },
        tooltip: { callbacks: { label: context => `${context.dataset.label}: ${context.dataset.displayValues[context.dataIndex]}` } }
      },
      scales: {
        y: { beginAtZero: false, grace: '15%', grid: { color: '#f1f5f9' }, ticks: { maxTicksLimit: 7 }, title: { display: true, text: '' } },
        x: { grid: { display: false }, ticks: { autoSkip: false, minRotation: 35, maxRotation: 35, font: { size: 11 } } }
      }
    }
  });

  let selectedIndex = -1;
  function selectColumn(index) {
    if (selectedIndex === index) return;
    if (selectedIndex >= 0) {
      columnCells[selectedIndex].forEach(cell => cell.classList.remove('is-selected'));
      columnCells[selectedIndex][0].querySelector('button').setAttribute('aria-pressed', 'false');
    }
    selectedIndex = index;
    columnCells[index].forEach(cell => cell.classList.add('is-selected'));
    columnCells[index][0].querySelector('button').setAttribute('aria-pressed', 'true');
    const column = data.columns[index];
    const ranked = rankings[index];
    const label = labels[index].full;
    const missing = rows.length - ranked.length;
    card.dataset.selectedMetric = column.metric;
    card.querySelector('.evaluation-metric').textContent = label;
    const description = card.querySelector('.evaluation-description');
    description.textContent = missing ? `${missing} unavailable result(s) excluded.` : '';
    description.hidden = !missing;
    canvas.setAttribute('aria-label', `${label}. Ranked best to worst. Exact values in the selected table column below.`);
    card.querySelector('.evaluation-chart').style.minWidth = `${Math.max(640, ranked.length * 48)}px`;
    chart.data.labels = ranked.map(row => row.name);
    const dataset = chart.data.datasets[0];
    dataset.label = label;
    dataset.data = ranked.map(row => row.values[index]);
    dataset.displayValues = ranked.map(row => evaluationNumber(row.values[index], column.width));
    dataset.backgroundColor = ranked.map(row => row.isOurs ? '#c2410c' : trackingBaselines.has(row.method) ? '#d6a18b' : '#94a3b8');
    chart.options.scales.y.title.text = label;
    chart.resize();
    chart.update('none');
  }
  ['pointerover', 'focusin', 'click'].forEach(eventName => {
    table.addEventListener(eventName, event => {
      const cell = event.target.closest('[data-column]');
      if (cell) selectColumn(Number(cell.dataset.column));
    });
  });
  selectColumn(defaultIndex);
}

/* ==========================================================================
   4. BibTeX Copy Functionality
   ========================================================================== */
function initCopyBibtex() {
  const btn = document.getElementById('btn-copy-bibtex');
  const code = document.getElementById('bibtex-code');
  if (!btn || !code) return;

  btn.addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText(code.textContent.trim());
      const originalText = btn.innerHTML;
      btn.innerHTML = `
        <svg class="w-3.5 h-3.5 mr-1 text-green-600 inline" fill="none" stroke="currentColor" viewBox="0 0 24 24">
          <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M5 13l4 4L19 7" />
        </svg> Copied!
      `;
      setTimeout(() => {
        btn.innerHTML = originalText;
      }, 2000);
    } catch (err) {
      console.error('Failed to copy', err);
    }
  });
}
