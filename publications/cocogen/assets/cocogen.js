/* CoCoGen+ project page: interactions and charts. All plotted values are taken from the paper. */
(function () {
  'use strict';

  var NS = 'http://www.w3.org/2000/svg';
  var reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
  document.documentElement.classList.add('js');

  function svgEl(name, attrs, parent) {
    var node = document.createElementNS(NS, name);
    Object.keys(attrs || {}).forEach(function (k) { node.setAttribute(k, attrs[k]); });
    if (parent) { parent.appendChild(node); }
    return node;
  }
  function htmlEl(tag, cls, text) {
    var node = document.createElement(tag);
    if (cls) { node.className = cls; }
    if (text != null) { node.textContent = text; }
    return node;
  }
  function label(parent, x, y, str, cls, anchor) {
    var t = svgEl('text', { x: x, y: y, 'class': cls, 'text-anchor': anchor || 'start' }, parent);
    t.textContent = str;
    return t;
  }
  function toArray(list) { return Array.prototype.slice.call(list); }

  /* Hero: three-step explainer */
  function initPrimer() {
    var primer = document.getElementById('primer');
    if (!primer) { return; }
    var steps = primer.querySelector('.steps');
    var buttons = toArray(steps.querySelectorAll('button'));
    var scene = primer.querySelector('svg.scene');
    var autoAdvance = document.createElement('input');
    var control = htmlEl('label', 'auto-advance');
    var current = 1, timer = null, visible = true;

    function set(n) {
      current = n;
      primer.setAttribute('data-step', String(n));
      buttons.forEach(function (b) { b.setAttribute('aria-pressed', String(Number(b.getAttribute('data-step')) === n)); });
    }
    function halt() { if (timer) { clearInterval(timer); timer = null; } }
    function run() {
      if (!autoAdvance.checked || timer || !visible || document.hidden || steps.contains(document.activeElement)) { return; }
      timer = setInterval(function () { set(current % buttons.length + 1); }, 6000);
    }
    function updatePlayback() {
      halt();
      primer.classList.toggle('allow-motion', autoAdvance.checked);
      if (scene.pauseAnimations) {
        if (reduceMotion.matches && !autoAdvance.checked) { scene.pauseAnimations(); }
        else { scene.unpauseAnimations(); }
      }
      run();
    }
    function applyMotionPreference() {
      autoAdvance.checked = !reduceMotion.matches;
      updatePlayback();
    }
    autoAdvance.type = 'checkbox';
    autoAdvance.setAttribute('aria-controls', 'primer');
    control.appendChild(autoAdvance);
    control.appendChild(document.createTextNode(' Auto-advance steps'));
    primer.insertBefore(control, steps);
    autoAdvance.addEventListener('change', updatePlayback);
    buttons.forEach(function (b) {
      b.addEventListener('click', function () {
        autoAdvance.checked = false;
        updatePlayback();
        set(Number(b.getAttribute('data-step')));
      });
    });
    steps.addEventListener('focusin', halt);
    steps.addEventListener('focusout', function (e) {
      if (!steps.contains(e.relatedTarget)) { run(); }
    });
    document.addEventListener('visibilitychange', function () {
      if (document.hidden) { halt(); } else { run(); }
    });
    if ('IntersectionObserver' in window) {
      visible = false;
      new IntersectionObserver(function (entries) {
        visible = entries[0].isIntersecting;
        if (visible) { run(); } else { halt(); }
      }).observe(scene);
    }
    if (reduceMotion.addEventListener) { reduceMotion.addEventListener('change', applyMotionPreference); }
    else { reduceMotion.addListener(applyMotionPreference); }
    applyMotionPreference();
  }

  /* Tabs */
  function initTabs() {
    toArray(document.querySelectorAll('[data-tabs]')).forEach(function (group) {
      var tabs = toArray(group.querySelectorAll('[role="tab"]'));
      function select(tab, focus) {
        tabs.forEach(function (t) {
          var on = t === tab;
          t.setAttribute('aria-selected', String(on));
          t.tabIndex = on ? 0 : -1;
          var panel = document.getElementById(t.getAttribute('aria-controls'));
          if (panel) { panel.hidden = !on; }
        });
        if (focus) { tab.focus(); }
      }
      tabs.forEach(function (t, i) {
        t.addEventListener('click', function () { select(t); });
        t.addEventListener('keydown', function (e) {
          var j = null;
          if (e.key === 'ArrowRight') { j = (i + 1) % tabs.length; }
          else if (e.key === 'ArrowLeft') { j = (i - 1 + tabs.length) % tabs.length; }
          else if (e.key === 'Home') { j = 0; }
          else if (e.key === 'End') { j = tabs.length - 1; }
          if (j !== null) { e.preventDefault(); select(tabs[j], true); }
        });
      });
      select(tabs.filter(function (t) { return t.getAttribute('aria-selected') === 'true'; })[0] || tabs[0]);
    });
  }

  /* Method: Fig. 2 spotlight follows the step being read */
  function initWalkthrough() {
    var wt = document.querySelector('.walkthrough');
    if (!wt) { return; }
    var steps = toArray(wt.querySelectorAll('.method-step'));
    var holes = wt.querySelector('.spot .holes');
    var rings = wt.querySelector('.spot .rings');
    var now = wt.querySelector('.step-now');
    var active = -1;

    function show(i) {
      if (i === active || i < 0) { return; }
      active = i;
      steps.forEach(function (s, j) {
        s.classList.toggle('active', j === i);
        if (j === i) { s.setAttribute('aria-current', 'step'); } else { s.removeAttribute('aria-current'); }
      });
      holes.textContent = '';
      rings.textContent = '';
      steps[i].getAttribute('data-spot').split(';').forEach(function (box) {
        var v = box.split(',').map(Number);
        [holes, rings].forEach(function (g) { svgEl('rect', { x: v[0], y: v[1], width: v[2], height: v[3] }, g); });
      });
      now.textContent = 'Step ' + (i + 1) + ' of ' + steps.length + ': ' + steps[i].querySelector('h3').textContent + '.';
    }

    steps.forEach(function (s, i) {
      s.tabIndex = 0;
      s.addEventListener('click', function () { show(i); });
      s.addEventListener('keydown', function (e) {
        if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); show(i); }
      });
    });
    if ('IntersectionObserver' in window) {
      var io = new IntersectionObserver(function (entries) {
        entries.forEach(function (e) { if (e.isIntersecting) { show(steps.indexOf(e.target)); } });
      }, { rootMargin: '-40% 0px -55% 0px' });
      steps.forEach(function (s) { io.observe(s); });
    }
    show(0);
  }

  /* Chart data: Table IV (competition sweep, alpha_D = 0.5) and Section V-B (normalized welfare gain) */
  var GAMMAS = ['0.1', '0.5', '0.9'];
  var COMPETITION = [
    { name: 'Fashion-MNIST', max: 60, step: 20, wco: [55.06, 15.05],
      s1: [[50.79, 14.67], [33.42, 12.93], [17.99, 8.64]], s2: [[48.91, 14.54], [24.74, 11.53], [7.08, 5.29]] },
    { name: 'CIFAR-10', max: 100, step: 25, wco: [87.01, 19.18],
      s1: [[81.24, 18.93], [56.43, 17.25], [32.61, 12.97]], s2: [[78.66, 18.89], [43.11, 16.17], [14.09, 8.48]] },
    { name: 'CIFAR-100', max: 450, step: 150, wco: [413.43, 50.07],
      s1: [[403.78, 50.08], [359.27, 50.75], [305.67, 49.28]], s2: [[399.42, 50.21], [330.11, 52.49], [237.84, 48.81]] }
  ];
  var OMEGA = [
    { name: 'Fashion-MNIST', a: 45, b: 81 },
    { name: 'CIFAR-10', a: 50, b: 84 },
    { name: 'CIFAR-100', a: 80, b: 94 }
  ];

  function placeTip(tip, x, y, width) {
    tip.hidden = false;
    var left = x + 14;
    if (left + tip.offsetWidth > width) { left = x - 14 - tip.offsetWidth; }
    tip.style.left = Math.max(0, left) + 'px';
    tip.style.top = Math.max(0, y) + 'px';
  }
  function tipRow(tip, keyClass, value, name) {
    var row = htmlEl('div', 'row');
    row.appendChild(htmlEl('i', 'key ' + keyClass));
    row.appendChild(htmlEl('b', null, value));
    row.appendChild(htmlEl('span', null, name));
    tip.appendChild(row);
  }

  function drawCompetition(holder, p) {
    holder.textContent = '';
    var W = Math.max(200, holder.clientWidth), H = 196;
    var m = { t: 16, r: 46, b: 26, l: 36 }, inset = 14;
    var pw = W - m.l - m.r, ph = H - m.t - m.b;
    function x(i) { return m.l + inset + (pw - 2 * inset) * i / 2; }
    function y(v) { return m.t + ph * (1 - v / p.max); }
    var svg = svgEl('svg', {
      width: W, height: H, viewBox: '0 0 ' + W + ' ' + H, tabindex: 0, role: 'img',
      'aria-label': p.name + '. As competition rises from 0.1 to 0.9, the CoCoGen+ gain falls from ' + p.s1[0][0] +
        ' to ' + p.s1[2][0] + ' and the WPR gain from ' + p.s2[0][0] + ' to ' + p.s2[2][0] + '. WCO stays at ' + p.wco[0] + '.'
    }, holder);

    for (var t = 0; t <= p.max; t += p.step) {
      svgEl('line', { x1: m.l, x2: m.l + pw, y1: y(t), y2: y(t), 'class': t === 0 ? 'axis' : 'grid' }, svg);
      label(svg, m.l - 7, y(t) + 4, String(t), 'tick', 'end');
    }
    GAMMAS.forEach(function (g, i) { label(svg, x(i), H - 7, g, 'tick', 'middle'); });

    var ry = y(p.wco[0]);
    svgEl('line', { x1: m.l, x2: m.l + pw, y1: ry, y2: ry, 'class': 'ref' }, svg);
    label(svg, m.l + 4, ry - 6, 'WCO ' + p.wco[0].toFixed(2), 'ref-label', 'start');
    var cross = svgEl('line', { x1: 0, x2: 0, y1: m.t, y2: m.t + ph, 'class': 'cross', visibility: 'hidden' }, svg);

    var ends = [];
    ['s2', 's1'].forEach(function (k) {
      var pts = p[k].map(function (d, i) { return [x(i), y(d[0])]; });
      svgEl('polyline', { points: pts.map(function (q) { return q[0].toFixed(1) + ',' + q[1].toFixed(1); }).join(' '), 'class': k + ' line' }, svg);
      pts.forEach(function (q) { svgEl('circle', { cx: q[0], cy: q[1], r: 4.5, 'class': k + ' dot' }, svg); });
      ends.push({ y: pts[2][1], v: p[k][2][0] });
    });
    if (Math.abs(ends[0].y - ends[1].y) < 14) {
      var mid = (ends[0].y + ends[1].y) / 2, upper = ends[0].y < ends[1].y ? 0 : 1;
      ends[upper].y = mid - 7; ends[1 - upper].y = mid + 7;
    }
    ends.forEach(function (e) { label(svg, x(2) + 9, e.y + 4, e.v.toFixed(2), 'end-label', 'start'); });

    var tip = htmlEl('div', 'tip');
    tip.hidden = true;
    holder.appendChild(tip);
    function showAt(i) {
      cross.setAttribute('x1', x(i)); cross.setAttribute('x2', x(i)); cross.setAttribute('visibility', 'visible');
      tip.textContent = '';
      tip.appendChild(htmlEl('div', 'tip-title', 'Competition ' + GAMMAS[i]));
      tipRow(tip, 's1', p.s1[i][0].toFixed(2) + ' ± ' + p.s1[i][1].toFixed(2), 'CoCoGen+');
      tipRow(tip, 's2', p.s2[i][0].toFixed(2) + ' ± ' + p.s2[i][1].toFixed(2), 'WPR');
      tipRow(tip, 'ref', p.wco[0].toFixed(2) + ' ± ' + p.wco[1].toFixed(2), 'WCO');
      placeTip(tip, x(i), m.t + 2, W);
    }
    function hide() { cross.setAttribute('visibility', 'hidden'); tip.hidden = true; }
    function nearest(evt) {
      var px = evt.clientX - svg.getBoundingClientRect().left;
      return Math.max(0, Math.min(2, Math.round((px - x(0)) / (x(1) - x(0)))));
    }
    var keyIndex = 0;
    svg.addEventListener('pointermove', function (e) { showAt(nearest(e)); });
    svg.addEventListener('pointerleave', hide);
    svg.addEventListener('focus', function () { showAt(keyIndex); });
    svg.addEventListener('blur', hide);
    svg.addEventListener('keydown', function (e) {
      if (e.key !== 'ArrowRight' && e.key !== 'ArrowLeft') { return; }
      e.preventDefault();
      keyIndex = Math.max(0, Math.min(2, keyIndex + (e.key === 'ArrowRight' ? 1 : -1)));
      showAt(keyIndex);
    });
  }

  function drawOmega(holder) {
    holder.textContent = '';
    var W = Math.max(280, holder.clientWidth), rowH = 44;
    var m = { t: 6, r: 36, b: 42, l: 112 };
    var H = m.t + rowH * OMEGA.length + m.b, pw = W - m.l - m.r;
    function x(v) { return m.l + pw * v / 100; }
    var svg = svgEl('svg', {
      width: W, height: H, viewBox: '0 0 ' + W + ' ' + H, tabindex: 0, role: 'img',
      'aria-label': 'Normalized welfare gain rises from about 45% to 81% on Fashion-MNIST, 50% to 84% on CIFAR-10 and 80% to 94% on CIFAR-100 as the compensation rate rises from 10 to 200.'
    }, holder);
    var bands = OMEGA.map(function (d, i) {
      return svgEl('rect', { x: 0, y: m.t + rowH * i, width: W, height: rowH, rx: 6, 'class': 'row-band' }, svg);
    });
    [0, 25, 50, 75, 100].forEach(function (t) {
      svgEl('line', { x1: x(t), x2: x(t), y1: m.t, y2: H - m.b, 'class': t === 0 ? 'axis' : 'grid' }, svg);
      label(svg, x(t), H - m.b + 16, t + '%', 'tick', 'middle');
    });
    label(svg, x(0), H - m.b + 31, 'vanilla CFL', 'tick sub', 'middle');
    label(svg, x(100), H - m.b + 31, 'WCO', 'tick sub', 'middle');

    OMEGA.forEach(function (d, i) {
      var cy = m.t + rowH * i + rowH / 2;
      label(svg, m.l - 16, cy + 4, d.name, 'row-label', 'end');
      svgEl('line', { x1: x(d.a), x2: x(d.b), y1: cy, y2: cy, 'class': 's1 line' }, svg);
      svgEl('circle', { cx: x(d.a), cy: cy, r: 5, 'class': 'hollow' }, svg);
      svgEl('circle', { cx: x(d.b), cy: cy, r: 5, 'class': 's1 dot' }, svg);
      label(svg, x(d.a) - 11, cy + 4, d.a + '%', 'val', 'end');
      label(svg, x(d.b) + 11, cy + 4, d.b + '%', 'val', 'start');
    });

    var tip = htmlEl('div', 'tip');
    tip.hidden = true;
    holder.appendChild(tip);
    function showRow(i) {
      var d = OMEGA[i];
      bands.forEach(function (b, j) { b.classList.toggle('on', j === i); });
      tip.textContent = '';
      tip.appendChild(htmlEl('div', 'tip-title', d.name));
      tipRow(tip, 'hollow', '≈ ' + d.a + '%', 'ξ = 10');
      tipRow(tip, 'filled', '≈ ' + d.b + '%', 'ξ = 200');
      tipRow(tip, 's1', '+' + (d.b - d.a) + ' points', 'change');
      placeTip(tip, x(d.b) + 8, m.t + rowH * i - 4, W);
    }
    function hide() { bands.forEach(function (b) { b.classList.remove('on'); }); tip.hidden = true; }
    svg.addEventListener('pointermove', function (e) {
      var py = e.clientY - svg.getBoundingClientRect().top;
      var i = Math.floor((py - m.t) / rowH);
      if (i >= 0 && i < OMEGA.length) { showRow(i); } else { hide(); }
    });
    svg.addEventListener('pointerleave', hide);
    var keyIndex = 0;
    svg.addEventListener('focus', function () { showRow(keyIndex); });
    svg.addEventListener('blur', hide);
    svg.addEventListener('keydown', function (e) {
      if (e.key !== 'ArrowDown' && e.key !== 'ArrowUp') { return; }
      e.preventDefault();
      keyIndex = Math.max(0, Math.min(OMEGA.length - 1, keyIndex + (e.key === 'ArrowDown' ? 1 : -1)));
      showRow(keyIndex);
    });
  }

  function initCharts() {
    var jobs = [];
    var comp = document.getElementById('chart-competition');
    if (comp) {
      COMPETITION.forEach(function (p) {
        var panel = htmlEl('div', 'mini-panel');
        panel.appendChild(htmlEl('p', 'mini-title', p.name));
        var plot = htmlEl('div', 'plot');
        panel.appendChild(plot);
        comp.appendChild(panel);
        jobs.push({ el: plot, draw: function (h) { drawCompetition(h, p); }, w: -1 });
      });
    }
    var omega = document.getElementById('chart-omega');
    if (omega) { jobs.push({ el: omega, draw: drawOmega, w: -1 }); }
    function render() {
      jobs.forEach(function (j) {
        var w = j.el.clientWidth;
        if (w !== j.w) { j.w = w; j.draw(j.el); }
      });
    }
    render();
    var frame = 0;
    var schedule = function () { cancelAnimationFrame(frame); frame = requestAnimationFrame(render); };
    if ('ResizeObserver' in window) { new ResizeObserver(schedule).observe(document.body); }
    else { window.addEventListener('resize', schedule); }
  }

  /* Results: highlight the chapter being read */
  function initChapters() {
    var links = toArray(document.querySelectorAll('.chapters a'));
    if (!links.length || !('IntersectionObserver' in window)) { return; }
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) {
        if (!e.isIntersecting) { return; }
        links.forEach(function (l) { l.classList.toggle('current', l.getAttribute('href') === '#' + e.target.id); });
      });
    }, { rootMargin: '0px 0px -70% 0px' });
    links.forEach(function (l) {
      var target = document.getElementById(l.getAttribute('href').slice(1));
      if (target) { io.observe(target); }
    });
  }

  /* Citation: copy BibTeX */
  function initCopy() {
    var btn = document.getElementById('copy-bib');
    var pre = document.getElementById('bibtex');
    var status = document.getElementById('copy-status');
    if (!btn || !pre) { return; }
    var text = btn.querySelector('span');
    btn.addEventListener('click', function () {
      function done() {
        status.textContent = 'BibTeX copied to the clipboard.';
        text.textContent = 'Copied';
        setTimeout(function () { text.textContent = 'Copy'; }, 2000);
      }
      function fallback() {
        var range = document.createRange();
        range.selectNodeContents(pre);
        var sel = window.getSelection();
        sel.removeAllRanges();
        sel.addRange(range);
        status.textContent = 'Selected. Press Ctrl+C (or ⌘C) to copy.';
      }
      if (navigator.clipboard && navigator.clipboard.writeText) { navigator.clipboard.writeText(pre.textContent).then(done, fallback); }
      else { fallback(); }
    });
  }

  /* Figures: open in a viewer */
  function initViewer() {
    var dlg = document.querySelector('dialog.viewer');
    if (!dlg || typeof dlg.showModal !== 'function') { return; }
    var img = dlg.querySelector('img');
    var title = document.getElementById('viewer-title');
    document.addEventListener('click', function (e) {
      var a = e.target.closest ? e.target.closest('a.zoom') : null;
      if (!a || e.metaKey || e.ctrlKey || e.shiftKey || e.button !== 0) { return; }
      e.preventDefault();
      var inner = a.querySelector('img');
      img.src = a.getAttribute('href');
      img.alt = inner ? inner.alt : '';
      title.textContent = a.getAttribute('data-title') || '';
      dlg.showModal();
    });
    dlg.querySelector('.close').addEventListener('click', function () { dlg.close(); });
    dlg.addEventListener('click', function (e) { if (e.target === dlg) { dlg.close(); } });
  }

  initPrimer();
  initTabs();
  initWalkthrough();
  initCharts();
  initChapters();
  initCopy();
  initViewer();
})();
