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
  function onMotionChange(fn) {
    if (reduceMotion.addEventListener) { reduceMotion.addEventListener('change', fn); }
    else { reduceMotion.addListener(fn); }
  }
  /* Arrow-key navigation shared by every tab list */
  function arrowIndex(e, i, n, vertical) {
    var fwd = vertical ? ['ArrowDown', 'ArrowRight'] : ['ArrowRight'];
    var back = vertical ? ['ArrowUp', 'ArrowLeft'] : ['ArrowLeft'];
    if (fwd.indexOf(e.key) >= 0) { return (i + 1) % n; }
    if (back.indexOf(e.key) >= 0) { return (i - 1 + n) % n; }
    if (e.key === 'Home') { return 0; }
    if (e.key === 'End') { return n - 1; }
    return null;
  }

  /* Overview: three-part story. Each segment's bar fills over 6 s; the next part starts when it ends. */
  function initStory() {
    var primer = document.getElementById('primer');
    if (!primer) { return; }
    var story = primer.querySelector('.story');
    var play = story.querySelector('.play');
    var segs = toArray(story.querySelectorAll('.seg'));
    var caps = toArray(primer.querySelectorAll('.cap'));
    var scene = primer.querySelector('svg.scene');
    var current = 1, auto = !reduceMotion.matches, visible = true;

    function set(n) {
      current = n;
      primer.setAttribute('data-step', String(n));
      segs.forEach(function (s) {
        var k = Number(s.getAttribute('data-step'));
        s.setAttribute('aria-pressed', String(k === n));
        s.classList.toggle('done', k < n);
      });
      caps.forEach(function (c) { c.classList.toggle('on', Number(c.getAttribute('data-step')) === n); });
    }
    function sync() {
      story.classList.toggle('manual', !auto);
      story.classList.toggle('paused', auto && (!visible || document.hidden));
      primer.classList.toggle('allow-motion', auto);
      play.setAttribute('aria-pressed', String(auto));
      if (scene.pauseAnimations) {
        if (reduceMotion.matches && !auto) { scene.pauseAnimations(); }
        else { scene.unpauseAnimations(); }
      }
    }
    segs.forEach(function (s) {
      s.addEventListener('click', function () {
        auto = false;
        set(Number(s.getAttribute('data-step')));
        sync();
      });
      s.querySelector('.bar i').addEventListener('animationend', function () {
        if (auto && Number(s.getAttribute('data-step')) === current) { set(current % segs.length + 1); }
      });
    });
    play.addEventListener('click', function () { auto = !auto; sync(); });
    document.addEventListener('visibilitychange', sync);
    if ('IntersectionObserver' in window) {
      visible = false;
      new IntersectionObserver(function (entries) {
        visible = entries[0].isIntersecting;
        sync();
      }).observe(scene);
    }
    onMotionChange(function () { auto = !reduceMotion.matches; sync(); });
    set(1);
    sync();
  }

  /* Dataset and table tabs */
  function initTabs() {
    toArray(document.querySelectorAll('[data-tabs]')).forEach(function (group) {
      var tabs = toArray(group.querySelector('.options').querySelectorAll('[role="tab"]'));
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
          var j = arrowIndex(e, i, tabs.length, false);
          if (j !== null) { e.preventDefault(); select(tabs[j], true); }
        });
      });
      select(tabs.filter(function (t) { return t.getAttribute('aria-selected') === 'true'; })[0] || tabs[0]);
    });
  }

  /* Method: Fig. 2 with a step timeline. The selected step is spotlit on the figure. */
  function initExplorer() {
    var ex = document.getElementById('walkthrough');
    if (!ex) { return; }
    var track = ex.querySelector('.ex-track');
    var tabs = toArray(track.querySelectorAll('[role="tab"]'));
    var panels = tabs.map(function (t) { return document.getElementById(t.getAttribute('aria-controls')); });
    var holes = ex.querySelector('.spot .holes');
    var rings = ex.querySelector('.spot .rings');
    var count = ex.querySelector('.ex-nav .count');
    var prev = ex.querySelector('.ex-nav .prev');
    var next = ex.querySelector('.ex-nav .next');
    var active = 0;

    function show(i, focus) {
      active = i;
      tabs.forEach(function (t, j) {
        var on = j === i;
        t.setAttribute('aria-selected', String(on));
        t.tabIndex = on ? 0 : -1;
        panels[j].hidden = !on;
      });
      holes.textContent = '';
      rings.textContent = '';
      panels[i].getAttribute('data-spot').split(';').forEach(function (box) {
        var v = box.split(',').map(Number);
        [holes, rings].forEach(function (g) { svgEl('rect', { x: v[0], y: v[1], width: v[2], height: v[3] }, g); });
      });
      count.textContent = 'Step ' + (i + 1) + ' of ' + tabs.length;
      prev.disabled = i === 0;
      next.disabled = i === tabs.length - 1;
      if (track.scrollWidth > track.clientWidth) {
        track.scrollTo({ left: tabs[i].offsetLeft - (track.clientWidth - tabs[i].offsetWidth) / 2, behavior: reduceMotion.matches ? 'auto' : 'smooth' });
      }
      if (focus) { tabs[i].focus({ preventScroll: true }); }
    }
    tabs.forEach(function (t, i) {
      t.addEventListener('click', function () { show(i); });
      t.addEventListener('keydown', function (e) {
        var j = arrowIndex(e, i, tabs.length, false);
        if (j !== null) { e.preventDefault(); show(j, true); }
      });
    });
    prev.addEventListener('click', function () { if (active > 0) { show(active - 1); } });
    next.addEventListener('click', function () { if (active < tabs.length - 1) { show(active + 1); } });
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

  /* Charts draw at their container's width, and redraw when it changes or their panel opens. */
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
        if (w > 0 && w !== j.w) { j.w = w; j.draw(j.el); }
      });
    }
    render();
    var frame = 0;
    var schedule = function () { cancelAnimationFrame(frame); frame = requestAnimationFrame(render); };
    if ('ResizeObserver' in window) { new ResizeObserver(schedule).observe(document.body); }
    else { window.addEventListener('resize', schedule); }
    return render;
  }

  /* Results: one card per finding; the card opens that finding's evidence below. */
  function initFindings(afterShow) {
    var list = document.querySelector('.findings');
    if (!list) { return; }
    var tabs = toArray(list.querySelectorAll('[role="tab"]'));
    var panels = tabs.map(function (t) { return document.getElementById(t.getAttribute('aria-controls')); });
    var names = tabs.map(function (t) { return t.querySelector('.f-name').textContent; });

    function select(i, focus) {
      tabs.forEach(function (t, j) {
        var on = j === i;
        t.setAttribute('aria-selected', String(on));
        t.tabIndex = on ? 0 : -1;
        panels[j].hidden = !on;
      });
      if (afterShow) { afterShow(); }
      if (focus) { tabs[i].focus(); }
    }
    function bringIntoView(el) {
      var top = el.getBoundingClientRect().top;
      if (top < 0 || top > window.innerHeight * 0.7) { el.scrollIntoView({ block: 'start' }); }
    }
    tabs.forEach(function (t, i) {
      t.addEventListener('click', function () { select(i); bringIntoView(panels[i]); });
      t.addEventListener('keydown', function (e) {
        var j = arrowIndex(e, i, tabs.length, true);
        if (j !== null) { e.preventDefault(); select(j, true); }
      });
    });
    panels.forEach(function (p, i) {
      var j = (i + 1) % tabs.length;
      var foot = htmlEl('div', 'fp-foot');
      var b = htmlEl('button', 'button');
      b.type = 'button';
      b.appendChild(document.createTextNode(i + 1 < tabs.length ? 'Next finding: ' + names[j] : 'Back to finding 1: ' + names[j]));
      b.insertAdjacentHTML('beforeend', '<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 12h16m-6-6 6 6-6 6"/></svg>');
      b.addEventListener('click', function () {
        select(j);
        list.scrollIntoView({ block: 'start' });
        tabs[j].focus({ preventScroll: true });
      });
      foot.appendChild(b);
      p.appendChild(foot);
    });

    /* Links to an anchor inside a closed finding open that finding first. */
    function panelFor(id) {
      var el = id && document.getElementById(id);
      if (!el) { return null; }
      for (var i = 0; i < panels.length; i++) { if (panels[i].contains(el)) { return { i: i, el: el }; } }
      return null;
    }
    document.addEventListener('click', function (e) {
      var a = e.target.closest ? e.target.closest('a[href^="#"]') : null;
      if (!a) { return; }
      var hit = panelFor(a.getAttribute('href').slice(1));
      if (hit && panels[hit.i].hidden) { select(hit.i); }
    });
    window.addEventListener('hashchange', function () {
      var hit = panelFor(location.hash.slice(1));
      if (hit && panels[hit.i].hidden) { select(hit.i); hit.el.scrollIntoView(); }
    });
    var start = panelFor(location.hash.slice(1));
    select(start ? start.i : 0);
    if (start) { requestAnimationFrame(function () { start.el.scrollIntoView(); }); }
  }

  /* Dock: highlight the chapter being read and show how far down the page the reader is. */
  function initDock() {
    var dock = document.querySelector('.dock');
    if (!dock) { return; }
    var links = toArray(dock.querySelectorAll('a'));
    var meter = dock.querySelector('.meter');
    if ('IntersectionObserver' in window) {
      var io = new IntersectionObserver(function (entries) {
        entries.forEach(function (e) {
          if (!e.isIntersecting) { return; }
          links.forEach(function (l) {
            var on = l.getAttribute('href') === '#' + e.target.id;
            l.classList.toggle('on', on);
            if (on) { l.setAttribute('aria-current', 'location'); } else { l.removeAttribute('aria-current'); }
          });
        });
      }, { rootMargin: '-45% 0px -50% 0px' });
      ['overview'].concat(links.map(function (l) { return l.getAttribute('href').slice(1); })).forEach(function (id) {
        var el = document.getElementById(id);
        if (el) { io.observe(el); }
      });
    }
    var frame = 0;
    function progress() {
      var max = document.documentElement.scrollHeight - window.innerHeight;
      meter.style.setProperty('--p', max > 0 ? Math.min(1, window.scrollY / max).toFixed(4) : '0');
    }
    window.addEventListener('scroll', function () { cancelAnimationFrame(frame); frame = requestAnimationFrame(progress); }, { passive: true });
    progress();
  }

  /* View count and like button, as on the blog posts (_includes/view-counter.html, like-button.html):
     no login, one view and one like per browser, and previews never count. The numbers live at
     abacus.jasoncameron.dev; if it is unreachable, both stay hidden. */
  function initStats() {
    var views = document.querySelector('.views');
    var like = document.querySelector('.like');
    if (!views || !like || !window.fetch) { return; }
    var viewKey = 'linhnt31-github-io/publications-cocogen';
    var likeKey = 'linhnt31-github-io/likes-publications-cocogen';
    var isLocal = /^(|localhost|127\.0\.0\.1|0\.0\.0\.0)$/.test(location.hostname); /* empty for file:// */
    var likes = 0, liked = false;

    function stored(flag) {
      try { return !!localStorage.getItem(flag); } catch (e) { return false; } /* storage blocked */
    }
    function store(flag) {
      try { localStorage.setItem(flag, '1'); } catch (e) { /* storage blocked */ }
    }
    function call(action, key) {
      return fetch('https://abacus.jasoncameron.dev/' + action + '/' + key).then(function (response) {
        if (action === 'get' && response.status === 404) { return { value: 0 }; } /* nothing counted yet */
        if (!response.ok) { throw new Error('Counter returned ' + response.status); }
        return response.json();
      });
    }
    function showLikes(count, on) {
      likes = count;
      liked = on;
      like.querySelector('.like-count').textContent = count ? count.toLocaleString('en') : '';
      like.querySelector('.like-label').textContent = on ? 'Liked' : 'Like';
      like.classList.toggle('liked', on);
      like.setAttribute('aria-disabled', String(on));
    }

    var action = isLocal || stored('viewed:' + viewKey) ? 'get' : 'hit';
    call(action, viewKey).then(function (data) {
      views.querySelector('span').textContent =
        'Viewed by ' + data.value.toLocaleString('en') + (data.value === 1 ? ' person' : ' people');
      views.classList.add('loaded');
      if (action === 'hit') { store('viewed:' + viewKey); }
    }).catch(function () { /* leave the count hidden */ });

    call('get', likeKey).then(function (data) {
      showLikes(data.value, stored('liked:' + likeKey));
      like.classList.add('loaded');
    }).catch(function () { /* leave the button hidden */ });

    like.addEventListener('click', function () {
      if (liked) { return; }
      var before = likes;
      showLikes(before + 1, true);
      if (isLocal) { return; } /* previews show the effect but never count */
      call('hit', likeKey).then(function (data) {
        showLikes(data.value, true);
        store('liked:' + likeKey);
      }).catch(function () { showLikes(before, false); });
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
      var inner = a.querySelector('img') || a.closest('.spot-frame').querySelector('img');
      img.src = a.getAttribute('href');
      img.alt = inner ? inner.alt : '';
      title.textContent = a.getAttribute('data-title') || '';
      dlg.showModal();
    });
    dlg.querySelector('.close').addEventListener('click', function () { dlg.close(); });
    dlg.addEventListener('click', function (e) { if (e.target === dlg) { dlg.close(); } });
  }

  initStory();
  initTabs();
  initExplorer();
  var renderCharts = initCharts();
  initFindings(renderCharts);
  initDock();
  initStats();
  initCopy();
  initViewer();
})();
