/**
 * PolicyMind AI — Lightweight Offline SVG Chart Module
 *
 * Zero external CDN dependencies so charts work reliably offline on Windows 11
 * laptops with 8 GB RAM. Uses safe SVG DOM creation exclusively.
 */

window.PolicyMindCharts = (() => {
  const SVG_NS = 'http://www.w3.org/2000/svg';

  function svgEl(tag, attrs = {}) {
    const el = document.createElementNS(SVG_NS, tag);
    Object.entries(attrs).forEach(([k, v]) => el.setAttribute(k, String(v)));
    return el;
  }

  function shortDate(isoDate) {
    if (!isoDate) return '';
    const parts = isoDate.split('-');
    if (parts.length !== 3) return isoDate;
    const months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
    const m = months[Number(parts[1]) - 1] || parts[1];
    return `${m} ${Number(parts[2])}`;
  }

  function renderEmpty(container, title, desc) {
    container.textContent = '';
    const box = document.createElement('div');
    box.className = 'empty-state';
    const t = document.createElement('div');
    t.className = 'empty-state-title';
    t.textContent = title;
    const d = document.createElement('div');
    d.className = 'empty-state-desc';
    d.textContent = desc;
    box.append(t, d);
    container.appendChild(box);
  }

  function attachTooltip(container) {
    const tip = document.createElement('div');
    tip.className = 'chart-tooltip';
    tip.hidden = true;
    container.appendChild(tip);
    return tip;
  }

  function showTooltip(tip, container, evt, text) {
    const rect = container.getBoundingClientRect();
    tip.textContent = text;
    tip.hidden = false;
    tip.style.left = `${evt.clientX - rect.left}px`;
    tip.style.top = `${evt.clientY - rect.top}px`;
  }

  function renderLineAreaChart(container, series, options = {}) {
    if (!container) return;
    const points = Array.isArray(series) ? series : [];
    const total = points.reduce((sum, p) => sum + Number(p.count || 0), 0);

    if (points.length === 0 || total === 0) {
      renderEmpty(
        container,
        options.emptyTitle || 'No questions recorded yet',
        options.emptyDesc ||
          'Once employees ask policy questions, daily volume will appear here automatically from SQLite.'
      );
      return;
    }

    container.textContent = '';
    const tip = attachTooltip(container);
    const width = 440;
    const height = 200;
    const pad = { top: 18, right: 16, bottom: 28, left: 32 };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;

    const maxVal = Math.max(4, ...points.map((p) => Number(p.count || 0)));
    const svg = svgEl('svg', { viewBox: `0 0 ${width} ${height}`, class: 'chart-svg', role: 'img' });

    // Gradient definition
    const defs = svgEl('defs');
    const gradId = `pmGrad-${Math.random().toString(36).slice(2, 8)}`;
    const grad = svgEl('linearGradient', { id: gradId, x1: '0', y1: '0', x2: '0', y2: '1' });
    grad.append(
      svgEl('stop', { offset: '0%', 'stop-color': '#0F5C45', 'stop-opacity': '0.28' }),
      svgEl('stop', { offset: '100%', 'stop-color': '#0F5C45', 'stop-opacity': '0.02' })
    );
    defs.appendChild(grad);
    svg.appendChild(defs);

    // Horizontal gridlines
    for (let i = 0; i <= 3; i += 1) {
      const y = pad.top + (plotH / 3) * i;
      const val = Math.round(maxVal - (maxVal / 3) * i);
      svg.appendChild(
        svgEl('line', {
          x1: pad.left,
          y1: y,
          x2: width - pad.right,
          y2: y,
          stroke: '#E5ECE9',
          'stroke-width': 1,
        })
      );
      const label = svgEl('text', {
        x: pad.left - 8,
        y: y + 4,
        'text-anchor': 'end',
        fill: '#7A8D86',
        'font-size': '10',
        'font-family': 'JetBrains Mono, monospace',
      });
      label.textContent = String(val);
      svg.appendChild(label);
    }

    const coords = points.map((p, idx) => {
      const x =
        points.length === 1
          ? pad.left + plotW / 2
          : pad.left + (idx / (points.length - 1)) * plotW;
      const y = pad.top + plotH - (Number(p.count || 0) / maxVal) * plotH;
      return { x, y, ...p };
    });

    const linePath = coords.map((c, i) => `${i === 0 ? 'M' : 'L'} ${c.x} ${c.y}`).join(' ');
    const areaPath = `${linePath} L ${coords[coords.length - 1].x} ${pad.top + plotH} L ${coords[0].x} ${pad.top + plotH} Z`;

    svg.appendChild(svgEl('path', { d: areaPath, fill: `url(#${gradId})` }));
    svg.appendChild(
      svgEl('path', {
        d: linePath,
        fill: 'none',
        stroke: '#0F5C45',
        'stroke-width': 2.4,
        'stroke-linecap': 'round',
        'stroke-linejoin': 'round',
      })
    );

    coords.forEach((c, idx) => {
      if (idx === 0 || idx === coords.length - 1 || idx === Math.floor(coords.length / 2)) {
        const xl = svgEl('text', {
          x: c.x,
          y: height - 8,
          'text-anchor': idx === 0 ? 'start' : idx === coords.length - 1 ? 'end' : 'middle',
          fill: '#7A8D86',
          'font-size': '10',
        });
        xl.textContent = shortDate(c.date);
        svg.appendChild(xl);
      }

      const dot = svgEl('circle', {
        cx: c.x,
        cy: c.y,
        r: 4,
        fill: '#FFFFFF',
        stroke: '#0F5C45',
        'stroke-width': 2,
        style: 'cursor:pointer;',
      });
      dot.addEventListener('mouseenter', (e) =>
        showTooltip(tip, container, e, `${shortDate(c.date)}: ${c.count} question(s)`)
      );
      dot.addEventListener('mouseleave', () => {
        tip.hidden = true;
      });
      svg.appendChild(dot);
    });

    container.appendChild(svg);
  }

  function renderHorizontalBarChart(container, categories, options = {}) {
    if (!container) return;
    const rows = Array.isArray(categories) ? categories : [];
    if (rows.length === 0) {
      renderEmpty(
        container,
        options.emptyTitle || 'No category searches yet',
        options.emptyDesc ||
          'Policy categories most frequently queried by employees will be ranked here.'
      );
      return;
    }

    container.textContent = '';
    const maxCount = Math.max(1, ...rows.map((r) => Number(r.count || 0)));
    const list = document.createElement('div');
    list.className = 'hbar-list';

    rows.forEach((item, index) => {
      const row = document.createElement('div');
      row.className = 'hbar-row';

      const meta = document.createElement('div');
      meta.className = 'hbar-meta';
      const name = document.createElement('span');
      name.style.fontWeight = '600';
      name.textContent = item.category;
      const val = document.createElement('span');
      val.className = 'cell-mono tabular-nums';
      val.textContent = `${item.count}`;
      meta.append(name, val);

      const track = document.createElement('div');
      track.className = 'hbar-track';
      const fill = document.createElement('div');
      fill.className = 'hbar-fill';
      fill.style.width = `${Math.max(6, Math.round((Number(item.count || 0) / maxCount) * 100))}%`;
      if (index === 0) {
        fill.style.background = 'linear-gradient(90deg, #F28C28, #F5A352)';
      }
      track.appendChild(fill);

      row.append(meta, track);
      list.appendChild(row);
    });

    container.appendChild(list);
  }

  function renderActivityBarChart(container, series, options = {}) {
    if (!container) return;
    const rows = Array.isArray(series) ? series : [];
    const total = rows.reduce((sum, r) => sum + Number(r.events || 0) + Number(r.questions || 0), 0);

    if (rows.length === 0 || total === 0) {
      renderEmpty(
        container,
        options.emptyTitle || 'No workspace activity yet',
        options.emptyDesc || 'Daily sign-ins and employee interactions will appear here.'
      );
      return;
    }

    container.textContent = '';
    const tip = attachTooltip(container);
    const width = 440;
    const height = 200;
    const pad = { top: 18, right: 14, bottom: 28, left: 32 };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;

    const maxVal = Math.max(
      4,
      ...rows.map((r) => Number(r.events || 0) + Number(r.questions || 0))
    );
    const svg = svgEl('svg', { viewBox: `0 0 ${width} ${height}`, class: 'chart-svg', role: 'img' });

    for (let i = 0; i <= 3; i += 1) {
      const y = pad.top + (plotH / 3) * i;
      const val = Math.round(maxVal - (maxVal / 3) * i);
      svg.appendChild(
        svgEl('line', {
          x1: pad.left,
          y1: y,
          x2: width - pad.right,
          y2: y,
          stroke: '#E5ECE9',
          'stroke-width': 1,
        })
      );
      const label = svgEl('text', {
        x: pad.left - 8,
        y: y + 4,
        'text-anchor': 'end',
        fill: '#7A8D86',
        'font-size': '10',
        'font-family': 'JetBrains Mono, monospace',
      });
      label.textContent = String(val);
      svg.appendChild(label);
    }

    const slotW = plotW / rows.length;
    const barW = Math.min(20, Math.max(7, slotW * 0.56));

    rows.forEach((r, idx) => {
      const events = Number(r.events || 0);
      const questions = Number(r.questions || 0);
      const combined = events + questions;
      const x = pad.left + idx * slotW + (slotW - barW) / 2;
      const barH = combined > 0 ? Math.max(4, (combined / maxVal) * plotH) : 0;
      const y = pad.top + plotH - barH;

      const rect = svgEl('rect', {
        x,
        y,
        width: barW,
        height: barH,
        rx: 4,
        fill: questions > 0 ? '#F28C28' : '#0F5C45',
        opacity: combined > 0 ? '0.9' : '0.15',
        style: 'cursor:pointer;',
      });

      rect.addEventListener('mouseenter', (e) =>
        showTooltip(
          tip,
          container,
          e,
          `${shortDate(r.date)}: ${events} portal event(s), ${questions} question(s)`
        )
      );
      rect.addEventListener('mouseleave', () => {
        tip.hidden = true;
      });
      svg.appendChild(rect);

      if (idx === 0 || idx === rows.length - 1 || idx === Math.floor(rows.length / 2)) {
        const xl = svgEl('text', {
          x: x + barW / 2,
          y: height - 8,
          'text-anchor': 'middle',
          fill: '#7A8D86',
          'font-size': '10',
        });
        xl.textContent = shortDate(r.date);
        svg.appendChild(xl);
      }
    });

    container.appendChild(svg);
  }

  return {
    renderLineAreaChart,
    renderHorizontalBarChart,
    renderActivityBarChart,
  };
})();
