'use strict';

const filmCases = {
  wushu: {
    title: 'Wushu clay motion guide and first H3 video on a shared timeline',
    caption: 'Look at the feet at 2.00 s. The guide has reached its landing pose. H3 is still showing the airborne kick.',
    stops: [[1.5, 'Kick · 1.50 s'], [2, 'Landing · 2.00 s']]
  },
  ballet: {
    title: 'The same ballet turn and split leap in the clay guide and H3 output',
    caption: 'At 1.75 s the two dancers face different ways. The split leap at 5.50 s and the landing near 5.83 s agree.',
    stops: [[1.75, 'Turn · 1.75 s'], [5.5, 'Split leap · 5.50 s'], [5 + 20 / 24, 'Landing · 5.83 s']]
  },
  boxing: {
    title: 'Two-person pad work in the clay guide and H3 with and without that guide',
    caption: 'The left panel shows two performers fitted to training footage. The H3 runs both use action text and three appearance stills. Only the center run also receives the clay video.',
    stops: [[1, 'Spacing · 1.00 s'], [5.8, 'Hand positions · 5.80 s']]
  },
  flower: {
    title: 'Staff routine with and without the clay motion reference',
    caption: 'The guided H3 performer follows more of the rotation. Without the guide, the white costume and red sash remain recognizable while the performer faces the camera for longer.',
    stops: [[2, 'Body direction · 2.00 s'], [5.8, 'Rotation · 5.80 s']]
  }
};

const motionPlayer = document.getElementById('motion-player');
const motionOptions = document.getElementById('motion-options');

function markSelection(group, selected) {
  for (const button of group.querySelectorAll('button')) {
    button.setAttribute('aria-pressed', String(button === selected));
  }
}

if (motionPlayer && motionOptions) {
function selectFilm(name, changeSource = true) {
  const film = filmCases[name];
  if (changeSource) {
    motionPlayer.poster = 'media/' + name + '.jpg';
    motionPlayer.src = 'media/' + name + '.mp4';
    motionPlayer.load();
    studyPlayback.resume(motionPlayer);
  }
  motionPlayer.setAttribute('aria-label', film.title);
  markSelection(motionOptions, motionOptions.querySelector('[data-film="' + name + '"]'));
  document.getElementById('motion-caption').textContent = film.caption;
  const stops = film.stops.map(([time, label]) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.dataset.player = motionPlayer.id;
    button.dataset.time = String(time);
    button.textContent = label;
    return button;
  });
  document.getElementById('motion-seeks').replaceChildren(...stops);
}

motionOptions.addEventListener('click', event => {
  const button = event.target.closest('[data-film]');
  if (button && button.getAttribute('aria-pressed') !== 'true') selectFilm(button.dataset.film);
});
selectFilm('wushu', false);
}

function setupFilmGallery() {
  const room = document.getElementById('projection-room');
  const feed = document.getElementById('reel-feed');
  const slides = Array.from(feed.children);
  const videos = slides.map(slide => slide.querySelector('video'));
  const light = document.getElementById('room-light');
  const lightContext = light.getContext('2d');
  const hand = document.getElementById('hand-poses');
  const remote = document.getElementById('room-remote');
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
  const handFrames = Array.from({length: 25}, (_, i) => ({
    transform: 'translate(' + (-20 * (i % 5)) + '%, ' + (-20 * Math.floor(i / 5)) + '%)',
    opacity: 1, easing: 'steps(1, end)', offset: i / 24
  }));
  const previewSeconds = 6;
  const cued = new Set();
  let current = -1;
  let onScreen = false;
  let visible = false;
  let resumeOnView = !reducedMotion.matches;
  let automatic = !reducedMotion.matches;
  let drag = null;
  let glide = 0;
  let wrapSlide = null;

  const posters = slides.map((slide, i) => {
    const surface = document.createElement('div');
    surface.className = 'reel-surface';
    surface.setAttribute('aria-hidden', 'true');
    slide.append(surface);
    const image = new Image();
    image.src = videos[i].poster;
    image.alt = '';
    return image;
  });

  function reflect(image) {
    if (lightContext && image) lightContext.drawImage(image, 0, 0, light.width, light.height);
  }

  function cue(index) {
    cued.add(index);
    const video = videos[index];
    if (video.readyState >= HTMLMediaElement.HAVE_METADATA) {
      const start = Number(slides[index].dataset.previewAt || 0);
      if (Math.abs(video.currentTime - start) > .08) video.currentTime = start;
    } else if (video.preload !== 'auto') {
      video.preload = 'auto';
    }
  }

  function fullFilm(index) {
    if (cued.delete(index) && videos[index].readyState >= HTMLMediaElement.HAVE_METADATA) {
      videos[index].currentTime = 0;
    }
  }

  function cuePair() {
    if (automatic && visible) {
      cue(current);
      cue((current + 1) % slides.length);
    }
  }

  function syncMode() {
    room.classList.toggle('auto-swipe', automatic);
    videos.forEach(video => {
      video.controls = !automatic;
      video.loop = !automatic;
    });
  }

  function playCurrent() {
    const video = videos[current];
    video.play().catch(error => {
      if (video === videos[current] && error.name === 'NotAllowedError') {
        setMode(false);
      }
    });
  }

  function select(index) {
    if (index === current) return;
    if (current >= 0) {
      const outgoing = videos[current];
      outgoing.pause();
      videos[index].muted = outgoing.muted;
      videos[index].volume = outgoing.volume;
      resumeOnView = true;
    }
    current = index;
    const {title, kind} = slides[index].dataset;
    slides.forEach((slide, i) => { slide.inert = i !== index; });
    feed.setAttribute('aria-label', title + ', ' + kind + ', film ' + (index + 1) + ' of ' + slides.length);
    const poster = posters[index];
    if (poster.complete && poster.naturalWidth) reflect(poster);
    else poster.addEventListener('load', () => { if (index === current) reflect(poster); }, {once: true});
    if (automatic) cuePair();
    else fullFilm(index);
    if (visible && resumeOnView) playCurrent();
  }

  function depth() {
    if (reducedMotion.matches) return;
    const height = feed.getBoundingClientRect().height;
    for (const slide of slides) {
      const distance = (slide.offsetTop - feed.scrollTop) / height;
      const moving = Math.abs(distance) > .01 && Math.abs(distance) < 1;
      slide.classList.toggle('in-transit', moving);
      if (moving) {
        slide.style.setProperty('--pitch', (-5 * distance) + 'deg');
        slide.style.setProperty('--scale', 1 - .035 * Math.abs(distance));
        slide.style.setProperty('--brightness', 1 - .14 * Math.abs(distance));
      }
    }
  }

  function finishGlide(index) {
    cancelAnimationFrame(glide);
    glide = 0;
    feed.scrollTop = slides[index].offsetTop;
    if (wrapSlide) wrapSlide.remove();
    wrapSlide = null;
    room.classList.remove('is-gliding');
    select(index);
    depth();
  }

  function restHand() {
    for (const animation of hand.getAnimations()) animation.cancel();
  }

  function pressRemote() {
    restHand();
    if (!visible || reducedMotion.matches || !hand.naturalWidth) return;
    hand.animate(handFrames, 560);
  }

  function goTo(index, wrap = false, anticipation = 0) {
    if (!slides[index]) return;
    if (glide) finishGlide(current);
    if (index !== current) pressRemote();
    const adjacent = Math.abs(index - current) === 1 || wrap;
    if (reducedMotion.matches || !adjacent || !visible) {
      finishGlide(index);
      return;
    }
    room.classList.add('is-gliding');
    if (wrap) {
      wrapSlide = document.createElement('div');
      wrapSlide.className = 'reel-wrap';
      wrapSlide.setAttribute('aria-hidden', 'true');
      wrapSlide.append(posters[0].cloneNode());
      feed.append(wrapSlide);
    }
    const from = feed.scrollTop;
    const to = (wrapSlide || slides[index]).offsetTop;
    const start = performance.now() + anticipation;
    function step(now) {
      const p = Math.max(0, Math.min(1, (now - start) / 530));
      feed.scrollTop = from + (to - from) * p * p * (3 - 2 * p);
      if (p < 1) glide = requestAnimationFrame(step);
      else finishGlide(index);
    }
    glide = requestAnimationFrame(step);
  }

  function advance() {
    const nextIndex = (current + 1) % slides.length;
    goTo(nextIndex, nextIndex === 0, 155);
  }

  videos.forEach((video, index) => {
    video.addEventListener('playing', () => { if (index === current) room.classList.add('is-projecting'); });
    video.addEventListener('pause', () => {
      if (videos[current].paused) room.classList.remove('is-projecting');
    });
    video.addEventListener('loadedmetadata', () => {
      if (automatic && visible && (index === current || index === (current + 1) % slides.length)) cue(index);
    });
    video.addEventListener('timeupdate', () => {
      if (index !== current || !visible || video.seeking) return;
      if (!reducedMotion.matches && video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA) reflect(video);
      const end = Number(slides[index].dataset.previewAt || 0) + previewSeconds;
      if (automatic && !glide && !drag && !video.paused && video.currentTime >= end) advance();
    });
    video.addEventListener('ended', () => {
      if (index === current && automatic && visible && !glide && !drag) advance();
    });
  });

  function setMode(enabled) {
    if (glide) finishGlide(current);
    automatic = enabled;
    syncMode();
    if (enabled) {
      resumeOnView = true;
      cuePair();
      if (visible) playCurrent();
    } else fullFilm(current);
  }

  remote.addEventListener('click', advance);
  reducedMotion.addEventListener('change', () => {
    if (reducedMotion.matches) {
      restHand();
      setMode(false);
      videos[current].pause();
      resumeOnView = false;
    }
  });
  feed.addEventListener('scroll', () => {
    depth();
    if (drag || glide) return;
    const index = Math.round(feed.scrollTop / feed.getBoundingClientRect().height);
    select(Math.max(0, Math.min(index, slides.length - 1)));
  }, {passive: true});
  room.addEventListener('pointerdown', event => {
    if (!event.isPrimary || event.button !== 0 || event.target.closest('button')) return;
    if (feed.contains(event.target) && !automatic && !event.target.classList.contains('reel-surface')) return;
    if (glide) finishGlide(current);
    drag = {id: event.pointerId, x: event.clientX, y: event.clientY, index: current,
      top: feed.scrollTop, pageY: window.scrollY};
    feed.classList.add('is-dragging');
    room.setPointerCapture(event.pointerId);
  });
  room.addEventListener('pointermove', event => {
    if (!drag || event.pointerId !== drag.id) return;
    const dy = drag.y - event.clientY;
    if (Math.abs(dy) < Math.abs(drag.x - event.clientX)) return;
    const neighbor = slides[drag.index + Math.sign(dy)];
    if (!neighbor && event.pointerType === 'touch') {
      window.scrollTo(0, drag.pageY + dy);
    } else {
      const height = feed.clientHeight;
      feed.scrollTop = drag.top + Math.min(height, Math.max(-height, dy));
    }
  });
  function releaseDrag(event) {
    if (!drag || event.pointerId !== drag.id) return;
    const start = drag;
    drag = null;
    const dx = event.clientX - start.x;
    const dy = start.y - event.clientY;
    const released = event.type === 'pointerup';
    const isSwipe = released && Math.abs(dy) >= 34 && Math.abs(dy) > Math.abs(dx);
    const target = Math.max(0, Math.min(start.index + (isSwipe ? Math.sign(dy) : 0), slides.length - 1));
    goTo(target);
    feed.classList.remove('is-dragging');
    if (Math.abs(feed.scrollTop - slides[target].offsetTop) < 2) select(target);
    if (released && Math.hypot(dx, dy) < 7) {
      if (videos[current].paused) playCurrent();
      else videos[current].pause();
    }
  }
  room.addEventListener('pointerup', releaseDrag);
  room.addEventListener('pointercancel', releaseDrag);
  room.addEventListener('lostpointercapture', releaseDrag);
  let lastWheel = -Infinity;
  let wheelDistance = 0;
  let wheelDirection = 0;
  let wheelStepped = false;
  room.addEventListener('wheel', event => {
    if (event.ctrlKey || !event.deltaY || Math.abs(event.deltaX) > Math.abs(event.deltaY)) return;
    const unit = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? feed.clientHeight : 1;
    const direction = Math.sign(event.deltaY);
    const now = performance.now();
    if (now - lastWheel > 180 || direction !== wheelDirection) {
      wheelDistance = 0;
      wheelStepped = false;
    }
    lastWheel = now;
    wheelDirection = direction;
    if (!wheelStepped && !slides[current + direction]) return;
    event.preventDefault();
    wheelDistance += Math.abs(event.deltaY * unit);
    if (!wheelStepped && wheelDistance >= 32) {
      wheelStepped = true;
      goTo(current + direction);
    }
  }, {passive: false});
  document.getElementById('showreel').addEventListener('keydown', event => {
    if (event.altKey || event.ctrlKey || event.metaKey) return;
    if (event.target === feed && event.key.toLowerCase() === 'a') {
      event.preventDefault();
      setMode(!automatic);
      return;
    }
    if (event.target === feed && (event.key === ' ' || event.key === 'Enter')) {
      event.preventDefault();
      if (videos[current].paused) playCurrent();
      else videos[current].pause();
      return;
    }
    const targets = {ArrowUp: current - 1, ArrowDown: current + 1, Home: 0, End: slides.length - 1};
    if (!(event.key in targets) || !slides[targets[event.key]]) return;
    event.preventDefault();
    goTo(targets[event.key]);
  });

  function updateVisibility() {
    const shouldShow = onScreen && !document.hidden;
    if (visible === shouldShow) return;
    visible = shouldShow;
    if (visible) {
      if (automatic && videos[current].readyState < HTMLMediaElement.HAVE_METADATA) cue(current);
      if (automatic) cue((current + 1) % slides.length);
      if (resumeOnView) playCurrent();
    } else {
      restHand();
      if (glide) finishGlide(current);
      resumeOnView = !videos[current].paused;
      videos[current].pause();
    }
  }
  syncMode();
  select(0);
  new IntersectionObserver(([entry]) => {
    onScreen = entry.intersectionRatio >= .3;
    updateVisibility();
  }, {threshold: [0, .3]}).observe(feed);
  document.addEventListener('visibilitychange', updateVisibility);
}
setupFilmGallery();

function setupWorkShowcase() {
  const grid = document.getElementById('work-grid');
  const previews = grid.querySelectorAll('.work-preview');
  const inView = new Set();
  const viewer = document.getElementById('work-film-dialog');
  const player = document.getElementById('task-player');
  const process = document.getElementById('work-film-process');

  function syncPreviews() {
    for (const video of previews) {
      const visible = inView.has(video) && !video.closest('.work-group').hidden && !document.hidden && !viewer.open;
      video.autoplay = visible;
      if (!visible) {
        if (!video.paused) video.pause();
        continue;
      }
      if (!video.hasAttribute('src')) {
        video.addEventListener('loadedmetadata', () => { video.currentTime = Number(video.dataset.start); }, {once: true});
        video.src = video.dataset.src;
      }
      if (video.paused) video.play().catch(() => {});
    }
  }
  const observer = new IntersectionObserver(entries => {
    for (const entry of entries) {
      if (entry.intersectionRatio >= .05) inView.add(entry.target);
      else inView.delete(entry.target);
    }
    syncPreviews();
  }, {threshold: [0, .05]});
  for (const video of previews) observer.observe(video);
  document.addEventListener('visibilitychange', syncPreviews);

  grid.addEventListener('click', event => {
    const card = event.target.closest('.work-card');
    if (!card || !viewer.showModal || event.button !== 0 || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    document.getElementById('work-film-title').textContent = card.querySelector('.work-name').textContent;
    document.getElementById('work-film-caption').textContent = card.dataset.caption;
    process.hidden = !card.dataset.process;
    if (card.dataset.process) process.setAttribute('href', card.dataset.process);
    else process.removeAttribute('href');
    player.poster = card.querySelector('.work-preview').poster;
    player.src = card.href;
    viewer.showModal();
    syncPreviews();
    player.play().catch(() => {});
  });
  document.getElementById('work-film-close').addEventListener('click', () => viewer.close());
  process.addEventListener('click', () => viewer.close());
  viewer.addEventListener('close', () => {
    if (viewer.open) return;
    player.pause();
    syncPreviews();
  });
  viewer.addEventListener('click', event => {
    if (event.target !== viewer) return;
    const box = viewer.getBoundingClientRect();
    if (event.clientX < box.left || event.clientX > box.right || event.clientY < box.top || event.clientY > box.bottom) viewer.close();
  });
}
setupWorkShowcase();

function setupStudyPlayback() {
  const videos = [...document.querySelectorAll('video[data-study-play]')];
  const coffee = document.getElementById('coffee-player');
  const button = document.getElementById('coffee-playback');
  const visible = new Set();
  const pausedByReader = new WeakSet();
  function sync(video) {
    const play = visible.has(video) && !document.hidden && !pausedByReader.has(video);
    video.autoplay = play;
    if (play && video.paused) video.play().catch(() => {});
    if (!play && !video.paused) video.pause();
  }
  function hold(video) {
    pausedByReader.add(video);
    video.autoplay = false;
    video.pause();
  }
  function resume(video) {
    pausedByReader.delete(video);
    sync(video);
  }

  function updateButton() {
    button.setAttribute('aria-label', coffee.paused ? 'Play coffee-cup video' : 'Pause coffee-cup video');
  }
  const observer = new IntersectionObserver(entries => {
    for (const entry of entries) {
      if (entry.isIntersecting && entry.intersectionRatio >= .25) visible.add(entry.target);
      else visible.delete(entry.target);
      sync(entry.target);
    }
  }, {threshold: [0, .25]});
  for (const video of videos) {
    video.autoplay = false;
    video.pause();
    video.addEventListener('play', () => {
      if (video.paused) return;
      pausedByReader.delete(video);
      video.autoplay = visible.has(video) && !document.hidden;
    });
    video.addEventListener('pause', () => {
      if (video.autoplay && video.paused && visible.has(video) && !document.hidden) hold(video);
    });
    observer.observe(video);
  }
  coffee.controls = false;
  button.hidden = false;
  button.addEventListener('click', () => {
    if (coffee.paused) coffee.play().catch(() => {});
    else coffee.pause();
  });
  coffee.addEventListener('play', updateButton);
  coffee.addEventListener('pause', updateButton);
  updateButton();
  document.addEventListener('visibilitychange', () => videos.forEach(sync));
  return {hold, resume};
}
const studyPlayback = setupStudyPlayback();

for (const [id, cues] of Object.entries(studyCaptions)) {
  const video = document.getElementById(id);
  const caption = video.nextElementSibling;
  const track = video.addTextTrack('metadata', 'English dialogue', 'en');
  track.mode = 'hidden';
  for (const [start, end, text] of cues) track.addCue(new VTTCue(start, end, text));
  const update = () => { caption.textContent = track.activeCues?.[0]?.text || ''; };
  track.addEventListener('cuechange', update);
  video.addEventListener('seeked', update);
  video.classList.add('has-dialogue');
  update();
}

const VOTE_API = String(window.FABLE_VOTE_API || document.documentElement.dataset.voteApi || '').replace(/\/+$/, '');
const VOTE_PENDING = 'fable52.vote.pending';
function voterId() {
  let id = readStored('fable52.voter');
  if (typeof id !== 'string' || !/^[A-Za-z0-9-]{8,64}$/.test(id)) {
    id = crypto.randomUUID ? crypto.randomUUID()
      : Array.from(crypto.getRandomValues(new Uint8Array(16)), b => b.toString(16).padStart(2, '0')).join('');
    writeStored('fable52.voter', id);
  }
  return id;
}
function voteRequest(query, body) {
  if (!VOTE_API) return Promise.reject(new Error('no vote store'));
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 8000);
  const init = body ? { method: 'POST', headers: { 'Content-Type': 'text/plain;charset=UTF-8' }, body: JSON.stringify(body) } : {};
  return fetch(VOTE_API + query, { ...init, cache: 'no-store', signal: controller.signal })
    .then(response => { if (!response.ok) throw new Error('vote store ' + response.status); return response.json(); })
    .then(data => { if (!data || data.error) throw new Error('vote store: ' + (data && data.error)); return data; })
    .finally(() => clearTimeout(timer));
}
function sendVote(poll, payload) {
  const pending = readStored(VOTE_PENDING) || {};
  pending[poll] = payload;
  writeStored(VOTE_PENDING, pending);
  return voteRequest('', { poll, voter: voterId(), ...payload }).then(result => {
    const left = readStored(VOTE_PENDING) || {};
    if (JSON.stringify(left[poll]) === JSON.stringify(payload)) { delete left[poll]; writeStored(VOTE_PENDING, left); }
    return result;
  });
}
function loadResults(poll) {
  const pending = (readStored(VOTE_PENDING) || {})[poll];
  return pending ? sendVote(poll, pending) : voteRequest('?poll=' + encodeURIComponent(poll));
}
const voteCount = n => n === 1 ? '1 vote' : n.toLocaleString('en-US') + ' votes';
function wholeShares(values) {
  const sum = values.reduce((a, b) => a + b, 0);
  if (!sum) return values.map(() => 0);
  const raw = values.map(v => 100 * v / sum), out = raw.map(Math.floor);
  let left = 100 - out.reduce((a, b) => a + b, 0);
  raw.map((v, i) => [v - out[i], i]).sort((x, y) => y[0] - x[0]).forEach(([, i]) => { if (left > 0) { out[i] += 1; left -= 1; } });
  return out;
}
function setupSharedPoll(poll, id, key, choices) {
  if (!poll) return;
  const radios = [...poll.querySelectorAll('input[type=radio]')];
  const total = poll.querySelector('.poll-total');
  let stored = null;
  try { stored = localStorage.getItem(key); } catch {   }
  if (!choices.includes(stored)) stored = null;
  let latest = 0;
  function show(result) {
    const counts = radios.map(r => Number(result && result.counts && result.counts[r.value]) || 0);
    const sum = counts.reduce((a, b) => a + b, 0), shares = wholeShares(counts);
    radios.forEach((r, i) => {
      const label = r.closest('label'), box = label.querySelector('.poll-result');
      label.style.setProperty('--share', (sum ? 100 * counts[i] / sum : 0).toFixed(2) + '%');
      box.querySelector('.poll-share').textContent = shares[i] + '%';
      box.querySelector('.poll-n').textContent = voteCount(counts[i]);
      box.hidden = false;
    });
    poll.toggleAttribute('data-results', true);
    total.textContent = voteCount(sum) + ' so far';
  }
  function unavailable() {
    poll.toggleAttribute('data-results', false);
    for (const r of radios) { r.closest('label').querySelector('.poll-result').hidden = true; r.closest('label').style.removeProperty('--share'); }
    total.textContent = 'Your vote is saved. Results are unavailable right now.';
  }
  function load(request) {
    const mine = ++latest;
    if (!poll.hasAttribute('data-results')) total.textContent = 'Loading results…';
    request.then(result => { if (mine === latest) show(result); }, () => { if (mine === latest) unavailable(); });
  }
  for (const r of radios) r.checked = r.value === stored;
  poll.toggleAttribute('data-voted', Boolean(stored));
  if (stored) load(loadResults(id));
  poll.addEventListener('change', event => {
    const choice = event.target.value;
    if (!choices.includes(choice)) return;
    try { localStorage.setItem(key, choice); } catch {   }
    poll.toggleAttribute('data-voted', true);
    load(sendVote(id, { choice }));
  });
}
function setupFuturePoll() {
  setupSharedPoll(document.getElementById('future-poll'), 'future', 'fable52.future-llm.vote', ['yes', 'partially', 'no']);
}
function setupCoffeePoll() {
  setupSharedPoll(document.getElementById('coffee-poll'), 'coffee', 'fable52.coffee-cup.vote', ['sora', 'fable']);
}
setupCoffeePoll();
setupFuturePoll();

function stopAt(video, time) {
  const source = video.getAttribute('src');
  studyPlayback.hold(video);
  const seek = () => {
    if (video.getAttribute('src') !== source) return;
    video.pause();
    video.currentTime = Math.max(0, Math.min(time, video.duration - .001));
  };
  if (video.readyState >= HTMLMediaElement.HAVE_METADATA) seek();
  else video.addEventListener('loadedmetadata', seek, { once: true });
}

document.addEventListener('click', event => {
  const button = event.target.closest('[data-player]');
  if (!button) return;
  const video = document.getElementById(button.dataset.player);
  if (button.dataset.frame !== undefined) {
    markSelection(button.parentElement, button);
    stopAt(video, (Number(button.dataset.frame) + .28) / 30);
  } else {
    stopAt(video, Number(button.dataset.time) + .003);
  }
});

const professorPlayer = document.getElementById('professor-player');
const roundPicker = document.querySelector('.round-picker');
if (professorPlayer && roundPicker) {
  const roundButtons = Array.from(roundPicker.querySelectorAll('button'));
  const showProfessorRound = () => {
    const current = roundButtons.findLast(button => Number(button.dataset.time) <= professorPlayer.currentTime);
    if (current && current.getAttribute('aria-pressed') !== 'true') markSelection(roundPicker, current);
  };
  professorPlayer.addEventListener('timeupdate', showProfessorRound);
  professorPlayer.addEventListener('seeked', showProfessorRound);
}

function readStored(key) {
  try { return JSON.parse(localStorage.getItem(key)); } catch { return null; }
}
function writeStored(key, value) {
  try { localStorage.setItem(key, JSON.stringify(value)); } catch {   }
}


function setupGenreOutlook() {
  const wheel = document.querySelector('.outlook-wheel');
  const genres = Array.from(wheel.querySelectorAll('.outlook-genre'));
  const name = document.getElementById('genre-name');
  const texts = Array.from(document.querySelectorAll('#outlook .genre-text'));
  const split = document.getElementById('genre-split');
  const aside = document.querySelector('.outlook-text');
  const wall = document.querySelector('.outlook-wall');
  const tiles = Array.from(wall.querySelectorAll('.wall-tile'));
  const link = document.getElementById('genre-link');
  const editButton = document.getElementById('outlook-edit');
  const submitButton = document.getElementById('outlook-submit');
  const cancelButton = document.getElementById('outlook-cancel');
  const viewGroup = document.querySelector('.outlook-view');
  const status = document.getElementById('outlook-status');
  const NS = 'http://www.w3.org/2000/svg';
  const CX = 472, CY = 340, R0 = 82, R1 = 262, GAP = 1.6, BAND_GAP = 1.6, CORNER = 3.5;
  const STEP = 2 * Math.PI / genres.length;
  const STORE = 'fable52.outlook.estimate';
  const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
  let active = 0;

  const pt = (r, a) => `${(CX + r * Math.sin(a)).toFixed(2)} ${(CY - r * Math.cos(a)).toFixed(2)}`;
  function sector(a0, a1, r0, r1, corner = CORNER) {
    const c = Math.max(Math.min(corner, .3), Math.min(corner, (r1 - r0) / 2 - .2));
    const inner = r0 + c, outer = Math.max(inner + .2, r1 - c), g = GAP + c;
    const o0 = a0 + Math.asin(g / outer), o1 = a1 - Math.asin(g / outer);
    const i0 = a0 + Math.asin(g / inner), i1 = a1 - Math.asin(g / inner);
    return { c, d: `M${pt(outer, o0)}A${outer} ${outer} 0 0 1 ${pt(outer, o1)}L${pt(inner, i1)}A${inner} ${inner} 0 0 0 ${pt(inner, i0)}Z` };
  }
  const shape = (path, s) => {
    path.setAttribute('d', s ? s.d : 'M0 0');
    path.setAttribute('stroke-width', s ? (s.c * 2).toFixed(2) : 0);
  };
  const make = (cls, attrs, tag = 'path') => {
    const el = document.createElementNS(NS, tag);
    el.setAttribute('class', cls);
    for (const [key, value] of Object.entries(attrs)) el.setAttribute(key, value);
    return el;
  };
  const copy = s => ({ code: s.code, diffusion: s.diffusion, filmed: s.filmed });

  const wedges = genres.map((genre, index) => {
    const a0 = index * STEP, a1 = a0 + STEP;
    const band = genre.querySelector('.outlook-band');
    const code = band.querySelector('.band-code');
    const rest = band.querySelector('.band-rest');
    const kind = genre.dataset.rest;
    const share = Number(genre.dataset.code);
    const ours = { code: share, diffusion: kind === 'diffusion' ? 100 - share : 0, filmed: kind === 'filmed' ? 100 - share : 0 };
    const layer = (own, fill) => {
      const path = own || make('band-rest', { fill });
      path.setAttribute('stroke', path.getAttribute('fill'));
      return path;
    };
    code.setAttribute('stroke', code.getAttribute('fill'));
    const sheen = make('band-sheen', { fill: 'url(#oc-sheen)', 'aria-hidden': 'true' });
    const diffusion = layer(kind === 'diffusion' ? rest : null, 'url(#oc-diffusion)');
    const film = layer(kind === 'filmed' ? rest : null, 'url(#oc-film)');
    code.after(sheen);
    sheen.after(diffusion);
    diffusion.after(film);
    const whole = sector(a0, a1, R0, R1);
    band.prepend(make('band-focus', { d: whole.d, 'stroke-width': (whole.c * 2 + 5).toFixed(2), 'stroke-linejoin': 'round' }));
    return { index, a0, a1, code, diffusion, film, sheen, ours, shown: copy(ours), grow: 1, anim: null, morph: null, handles: [] };
  });

  function draw(wedge) {
    const s = wedge.shown, span = R1 - R0;
    const codeEnd = R0 + span * s.code / 100;
    const diffEnd = R0 + span * (s.code + s.diffusion) / 100;
    const reach = R0 + (codeEnd - R0) * wedge.grow;
    let diffStart = codeEnd, filmStart = diffEnd;
    if (s.diffusion > .5) diffStart = reach; else if (s.filmed > .5) filmStart = reach;
    const segments = [[wedge.code, R0, reach], [wedge.diffusion, diffStart, diffEnd], [wedge.film, filmStart, R1]];
    const visible = segments.map(([, a, b]) => b - a > .8);
    segments.forEach(([path, a, b], i) => {
      if (!visible[i]) { shape(path, null); if (i === 0) wedge.sheen.setAttribute('d', 'M0 0'); return; }
      const inner = a + (visible.slice(0, i).some(Boolean) ? BAND_GAP : 0);
      const outer = b - (visible.slice(i + 1).some(Boolean) ? BAND_GAP : 0);
      shape(path, sector(wedge.a0, wedge.a1, inner, outer));
      if (i === 0) wedge.sheen.setAttribute('d', sector(wedge.a0, wedge.a1, inner, outer, 0).d);
    });
    placeHandles(wedge);
  }
  const easeInOut = t => t < .5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
  const easeOut = t => 1 - Math.pow(1 - t, 4);
  let ticking = false;
  function tick(now) {
    ticking = false;
    for (const wedge of wedges) {
      if (!wedge.anim && !wedge.morph) continue;
      if (wedge.anim) {
        const { from, start, duration, ease } = wedge.anim;
        const t = Math.min(1, Math.max(0, (now - start) / duration));
        wedge.grow = from + (1 - from) * ease(t);
        if (t >= 1) wedge.anim = null;
      }
      if (wedge.morph) {
        const { from, to, start, duration } = wedge.morph;
        const t = Math.min(1, Math.max(0, (now - start) / duration)), e = easeInOut(t);
        for (const k of ['code', 'diffusion', 'filmed']) wedge.shown[k] = from[k] + (to[k] - from[k]) * e;
        if (t >= 1) wedge.morph = null;
      }
      draw(wedge);
      if (wedge.anim || wedge.morph) ticking = true;
    }
    if (ticking) requestAnimationFrame(tick);
  }
  const kick = () => { if (!ticking) { ticking = true; requestAnimationFrame(tick); } };
  function grow(wedge, from, delay, duration, ease) {
    if (still) return;
    wedge.grow = from;
    wedge.anim = { from, start: performance.now() + delay, duration, ease };
    draw(wedge);
    kick();
  }
  function morphTo(wedge, target, delay = 0) {
    if (still) { wedge.shown = copy(target); draw(wedge); return; }
    wedge.morph = { from: copy(wedge.shown), to: copy(target), start: performance.now() + delay, duration: 520 };
    kick();
  }

  let saved = readStored(STORE);
  if (!saved || !Array.isArray(saved.genres) || saved.genres.length !== wedges.length) saved = null;
  let view = saved ? 'yours' : 'ours';
  let draft = null;
  let readers = null;
  const readersButton = viewGroup.querySelector('[data-view="readers"]');
  const readerCount = n => n === 1 ? '1 reader' : n.toLocaleString('en-US') + ' readers';
  function gotReaders(result) {
    if (!result || !Array.isArray(result.genres) || result.genres.length !== wedges.length || !(result.total > 0)) return false;
    readers = result;
    readersButton.hidden = false;
    if (view === 'readers') showView('readers'); else showSplit();
    return true;
  }
  const handleLayer = make('outlook-handles', {}, 'g');
  wheel.append(handleLayer);
  const label = wedge => genres[wedge.index].getAttribute('aria-label');
  for (const wedge of wedges) {
    for (const which of [0, 1]) {
      const handle = make('outlook-handle', { role: 'slider', tabindex: '0', 'aria-valuemin': '0', 'aria-valuemax': '100' }, 'g');
      handle.append(make('hit', { r: 26 }, 'circle'), make('knob', { r: 10.5 }, 'circle'));
      handle.setAttribute('aria-label', `${label(wedge)}: where ${which ? 'diffusion' : 'code'} ends`);
      handleLayer.append(handle);
      wedge.handles.push(handle);
      handle.addEventListener('pointerdown', event => startDrag(event, wedge, which, handle));
      handle.addEventListener('keydown', event => {
        const now = boundary(wedge, which);
        const next = { ArrowUp: now + 5, ArrowRight: now + 5, ArrowDown: now - 5, ArrowLeft: now - 5, PageUp: now + 20, PageDown: now - 20, Home: 0, End: 100 }[event.key];
        if (next === undefined) return;
        event.preventDefault();
        choose(wedge.index);
        setBoundary(wedge, which, next);
      });
      handle.addEventListener('focus', () => choose(wedge.index));
    }
  }
  const boundary = (wedge, which) => Math.round(which ? wedge.shown.code + wedge.shown.diffusion : wedge.shown.code);
  function placeHandles(wedge) {
    const mid = wedge.a0 + STEP / 2;
    wedge.handles.forEach((handle, which) => {
      const value = boundary(wedge, which);
      const r = R0 + (R1 - R0) * value / 100, a = mid + (which ? 1 : -1) * STEP * .2;
      handle.setAttribute('transform', `translate(${pt(r, a)})`);
      handle.setAttribute('aria-valuenow', String(value));
      handle.setAttribute('aria-valuetext', `${value}%`);
    });
  }
  function setBoundary(wedge, which, value) {
    const v = Math.max(0, Math.min(100, Math.round(value / 5) * 5));
    let inner = Math.round(wedge.shown.code), outer = Math.round(wedge.shown.code + wedge.shown.diffusion);
    if (which) { outer = v; inner = Math.min(inner, v); } else { inner = v; outer = Math.max(outer, v); }
    const next = { code: inner, diffusion: outer - inner, filmed: 100 - outer };
    draft[wedge.index] = next;
    wedge.morph = null;
    wedge.shown = copy(next);
    draw(wedge);
    showSplit();
  }
  function startDrag(event, wedge, which, handle) {
    if (!draft) return;
    event.preventDefault();
    choose(wedge.index);
    handle.setPointerCapture(event.pointerId);
    handle.classList.add('is-dragging');
    const toSvg = e => { const p = wheel.createSVGPoint(); p.x = e.clientX; p.y = e.clientY; return p.matrixTransform(wheel.getScreenCTM().inverse()); };
    const move = e => { const p = toSvg(e); setBoundary(wedge, which, (Math.hypot(p.x - CX, p.y - CY) - R0) / (R1 - R0) * 100); };
    const end = () => { handle.classList.remove('is-dragging'); handle.removeEventListener('pointermove', move); };
    handle.addEventListener('pointermove', move);
    handle.addEventListener('pointerup', end, { once: true });
    handle.addEventListener('pointercancel', end, { once: true });
  }
  const describe = s => {
    const v = wholeShares([s.code, s.diffusion, s.filmed]);
    return [['code', v[0]], ['diffusion', v[1]], ['filmed', v[2]]].filter(([, x]) => x > 0).map(([k, x]) => `${x}% ${k}`).join(' · ');
  };
  function showSplit() {
    const wedge = wedges[active];
    const line = (cls, text) => { const span = document.createElement('span'); span.className = cls; span.textContent = text; return span; };
    const yours = draft ? draft[active] : view === 'yours' && saved ? saved.genres[active] : null;
    const avg = readers && readers.genres[active];
    const average = cls => line(cls, `Readers’ average (${readerCount(readers.total)}): ${describe(avg)}`);
    if (!draft && view === 'readers' && avg) split.replaceChildren(average('split-main'), line('split-other', `Ours: ${describe(wedge.ours)}`));
    else if (yours) split.replaceChildren(line('split-main', `Your estimate: ${describe(yours)}`), line('split-other', `Ours: ${describe(wedge.ours)}`),
      ...(avg && !draft ? [average('split-readers')] : []));
    else split.replaceChildren(line('split-main', `Our estimate: ${describe(wedge.ours)}`), ...(avg ? [average('split-readers')] : []));
  }
  function showView(next) {
    view = next;
    for (const button of viewGroup.querySelectorAll('button')) button.setAttribute('aria-pressed', String(button.dataset.view === view));
    const target = i => view === 'yours' && saved ? saved.genres[i]
      : view === 'readers' && readers && readers.genres[i] ? readers.genres[i] : wedges[i].ours;
    wedges.forEach((wedge, i) => { wedge.grow = 1; wedge.anim = null; morphTo(wedge, target(i), i * 35); });
    showSplit();
  }
  function setEditing(on) {
    wheel.classList.toggle('is-editing', on);
    editButton.hidden = on;
    submitButton.hidden = cancelButton.hidden = !on;
    viewGroup.hidden = on || !saved;
    readersButton.hidden = !readers;
    editButton.textContent = saved ? 'Edit your estimate' : 'Draw your own estimate';
  }
  editButton.addEventListener('click', () => {
    draft = (saved ? saved.genres : wedges.map(w => w.ours)).map(copy);
    setEditing(true);
    wedges.forEach((wedge, i) => { wedge.grow = 1; wedge.anim = null; morphTo(wedge, draft[i], i * 35); });
    status.textContent = 'Drag the white handles. The inner one marks where code ends, the outer one where diffusion ends; the rest is filmed.';
    showSplit();
    wedges[active].handles[0].focus({ preventScroll: true });
  });
  cancelButton.addEventListener('click', () => {
    draft = null;
    setEditing(false);
    status.textContent = '';
    showView(saved ? view : 'ours');
  });
  submitButton.addEventListener('click', () => {
    saved = { genres: draft.map(copy) };
    writeStored(STORE, saved);
    draft = null;
    setEditing(false);
    showView('yours');
    status.textContent = 'Saving…';
    sendVote('outlook', { estimate: saved.genres.map(copy) }).then(result => {
      status.textContent = gotReaders(result) ? `Saved. ${readerCount(readers.total)} so far; choose Readers to see the average.` : 'Saved.';
    }, () => { status.textContent = 'Your estimate is saved in this browser. Readers’ results are unavailable right now.'; });
  });
  viewGroup.addEventListener('click', event => {
    const button = event.target.closest('button[data-view]');
    if (button && button.dataset.view !== view) showView(button.dataset.view);
  });

  function choose(index, focus = false) {
    const next = (index + genres.length) % genres.length;
    wheel.classList.add('has-choice');
    if (next !== active) {
      genres[active].setAttribute('aria-pressed', 'false');
      genres[active].setAttribute('tabindex', '-1');
      active = next;
      genres[active].setAttribute('aria-pressed', 'true');
      genres[active].setAttribute('tabindex', '0');
      const genre = genres[active];
      name.textContent = genre.getAttribute('aria-label');
      texts.forEach((t, i) => t.classList.toggle('is-active', i === active));
      link.hidden = !genre.dataset.link;
      if (genre.dataset.link) { link.href = genre.dataset.link; link.firstChild.textContent = genre.dataset.linkLabel + ' '; }
      showTile(active);
      for (const el of [aside]) {
        el.classList.remove('is-changing');
        void el.offsetWidth;
        el.classList.add('is-changing');
      }
      if (!draft) grow(wedges[active], .45, 0, 750, easeOut);
      showSplit();
    }
    if (focus) genres[active].focus({ preventScroll: true });
  }

  function showTile(index) {
    const before = tiles.map(t => t.getBoundingClientRect());
    tiles.forEach((t, i) => t.classList.toggle('is-active', i === index));
    if (!still) tiles.forEach((t, i) => {
      const a = before[i], b = t.getBoundingClientRect();
      if (!b.width || !a.width) return;
      const dx = a.left - b.left, dy = a.top - b.top, sx = a.width / b.width, sy = a.height / b.height;
      if (Math.abs(dx) < .5 && Math.abs(dy) < .5 && Math.abs(sx - 1) < .01) return;
      t.animate([{ transform: `translate(${dx}px, ${dy}px) scale(${sx}, ${sy})` }, { transform: 'none' }],
        { duration: 480, easing: 'cubic-bezier(.22,1,.36,1)' });
    });
    playTiles();
  }
  let wallSeen = false;
  function playTiles() {
    if (!wallSeen) return;
    tiles.forEach(t => {
      const v = t.querySelector('video');
      if (!v.src) v.src = v.dataset.src;
      if (!document.hidden && v.paused) v.play().catch(() => {});
      else if (document.hidden && !v.paused) v.pause();
    });
  }
  new IntersectionObserver(([entry]) => {
    wallSeen = entry.isIntersecting;
    if (wallSeen) playTiles();
    else tiles.forEach(t => { const v = t.querySelector('video'); if (!v.paused) v.pause(); });
  }, { rootMargin: '80px 0px' }).observe(wall);
  document.addEventListener('visibilitychange', () => { if (wallSeen) playTiles(); });
  let hot = -1, lastPointer = 'mouse';
  function heat(index) {
    if (index === hot) return;
    if (hot >= 0) {
      const t = tiles[hot];
      t.classList.remove('is-hot'); t.classList.add('is-leaving');
      setTimeout(() => t.classList.remove('is-leaving'), 420);
    }
    hot = index;
    if (hot >= 0) tiles[hot].classList.add('is-hot');
  }
  const fitPop = () => { const w = tiles[0].offsetWidth; if (w) wall.style.setProperty('--pop', (wall.clientWidth / w).toFixed(3)); };
  fitPop();
  new ResizeObserver(fitPop).observe(wall);
  tiles.forEach((tile, index) => {
    tile.addEventListener('pointerdown', event => { lastPointer = event.pointerType; });
    tile.addEventListener('pointerenter', event => { if (event.pointerType === 'mouse') { heat(index); if (!draft) choose(index); } });
    tile.addEventListener('pointerleave', event => { if (event.pointerType === 'mouse' && hot === index) heat(-1); });
    tile.addEventListener('click', () => { choose(index); if (lastPointer !== 'mouse') heat(hot === index ? -1 : index); lastPointer = 'mouse'; });
  });

  genres.forEach((genre, index) => {
    genre.addEventListener('pointerenter', event => { if (event.pointerType === 'mouse') { if (!draft) choose(index); heat(index); } });
    genre.addEventListener('pointerleave', event => { if (event.pointerType === 'mouse' && hot === index) heat(-1); });
    const angle = (index + .5) * STEP;
    genre.style.setProperty('--sector-x', (Math.sin(angle) * 10) + 'px');
    genre.style.setProperty('--sector-y', (-Math.cos(angle) * 10) + 'px');
    genre.addEventListener('click', () => choose(index));
    genre.addEventListener('keydown', event => {
      let next;
      switch (event.key) {
        case 'ArrowRight': case 'ArrowDown': next = index + 1; break;
        case 'ArrowLeft': case 'ArrowUp': next = index - 1; break;
        case 'Home': next = 0; break;
        case 'End': next = genres.length - 1; break;
        case 'Enter': case ' ': next = index; break;
        default: return;
      }
      event.preventDefault();
      choose(next, true);
    });
  });
  document.getElementById('genre-previous').addEventListener('click', () => choose(active - 1));
  document.getElementById('genre-next').addEventListener('click', () => choose(active + 1));

  const LABEL_CLEAR = R1 + 10 + 20;
  const labels = genres.map((genre, index) => {
    const mid = (index + .5) * STEP;
    return { mid, text: genre.querySelector('.outlook-label'), lines: Array.from(genre.querySelectorAll('.outlook-label tspan')) };
  });
  function placeLabel(label, radius) {
    const s = Math.sin(label.mid), c = -Math.cos(label.mid), n = label.lines.length;
    const vertical = Math.abs(c) > .7;
    const x = CX + s * radius, y = CY + c * radius;
    label.text.setAttribute('text-anchor', vertical ? 'middle' : s > 0 ? 'start' : 'end');
    const first = vertical ? (c < 0 ? -(n - 1) * 1.2 : .72) : .36 - (n - 1) * .6;
    label.lines.forEach((line, i) => {
      line.setAttribute('x', x.toFixed(1));
      if (i === 0) { line.setAttribute('y', y.toFixed(1)); line.setAttribute('dy', first.toFixed(2) + 'em'); }
      else line.setAttribute('dy', '1.2em');
    });
  }
  function clearance(box) {
    const dx = Math.max(box.x - CX, 0, CX - box.x - box.width);
    const dy = Math.max(box.y - CY, 0, CY - box.y - box.height);
    return Math.hypot(dx, dy);
  }
  let fittedWidth = 0;
  function layoutLabels() {
    let minX = CX - R1 - 12, maxX = CX + R1 + 12, minY = CY - R1 - 12, maxY = CY + R1 + 12;
    for (const label of labels) {
      let radius = LABEL_CLEAR;
      for (let i = 0; i < 4; i++) {
        placeLabel(label, radius);
        radius += LABEL_CLEAR - clearance(label.text.getBBox());
      }
      placeLabel(label, radius);
      const box = label.text.getBBox();
      minX = Math.min(minX, box.x); maxX = Math.max(maxX, box.x + box.width);
      minY = Math.min(minY, box.y); maxY = Math.max(maxY, box.y + box.height);
    }
    const half = Math.ceil((Math.max(CX - minX, maxX - CX) + 6) / 4) * 4;
    const top = Math.floor((minY - 6) / 4) * 4, height = Math.ceil((maxY + 6 - top) / 4) * 4;
    const box = `${CX - half} ${top} ${half * 2} ${height}`;
    if (wheel.getAttribute('viewBox') !== box) wheel.setAttribute('viewBox', box);
  }
  layoutLabels();
  document.fonts.ready.then(layoutLabels);
  new ResizeObserver(([entry]) => {
    const width = Math.round(entry.contentRect.width);
    if (width !== fittedWidth) { fittedWidth = width; layoutLabels(); }
  }).observe(wheel.parentElement);

  wedges.forEach((wedge, i) => { if (saved) wedge.shown = copy(saved.genres[i]); wedge.grow = still ? 1 : 0; draw(wedge); });
  setEditing(false);
  for (const button of viewGroup.querySelectorAll('button')) button.setAttribute('aria-pressed', String(button.dataset.view === view));
  showSplit();
  if (saved) loadResults('outlook').then(gotReaders, () => {});
  if (still) wheel.pauseAnimations();
  let seen = false;
  const observer = new IntersectionObserver(([entry]) => {
    if (!still) entry.isIntersecting ? wheel.unpauseAnimations() : wheel.pauseAnimations();
    if (!entry.isIntersecting || seen) return;
    seen = true;
    wheel.classList.add('in-view');
    wedges.forEach((wedge, index) => grow(wedge, 0, 150 + index * 95, 1500, easeInOut));
  }, { threshold: .25 });
  observer.observe(wheel);
}
setupGenreOutlook();

const gallery = document.getElementById('gallery');
const dialog = document.getElementById('view-dialog');
gallery.addEventListener('click', event => {
  const zoom = event.target.closest('.zoom-picture');
  if (!zoom) return;
  const image = zoom.querySelector('img');
  document.getElementById('view-dialog-title').textContent = zoom.dataset.title;
  const enlarged = document.getElementById('view-large');
  enlarged.src = image.src;
  enlarged.alt = image.alt;
  dialog.showModal();
});

document.getElementById('view-close').addEventListener('click', () => dialog.close());
dialog.addEventListener('click', event => {
  if (event.target !== dialog) return;
  const bounds = dialog.getBoundingClientRect();
  if (event.clientX < bounds.left || event.clientX > bounds.right || event.clientY < bounds.top || event.clientY > bounds.bottom) dialog.close();
});

const fullPlayers = document.querySelectorAll('video:not(.work-preview):not([data-study-play]):not(.wall-tile video):not(.orbit-sync):not(.set-thumb video)');
for (const video of fullPlayers) {
  video.addEventListener('play', () => {
    if (video.paused) return;
    for (const other of fullPlayers) {
      if (other !== video && !other.paused) other.pause();
    }
  });
}

const sectionLinks = Array.from(document.querySelectorAll('.rail a[href^="#"]'));
const motionDetails = document.getElementById('motion');
function openLinkedMotion() {
  const target = location.hash && document.getElementById(location.hash.slice(1));
  const details = target && target.closest('details');
  if (details && !details.open) {
    details.open = true;
    target.scrollIntoView();
  }
}
window.addEventListener('hashchange', openLinkedMotion);
const motionLink = document.querySelector('.rail a[href="#motion"]');
if (motionLink && motionDetails) motionLink.addEventListener('click', () => { motionDetails.open = true; });
openLinkedMotion();
function showCurrentSection() {
  const boundary = (parseFloat(getComputedStyle(document.documentElement).scrollPaddingTop) || 0) + 4;
  const current = sectionLinks.filter(link => document.querySelector(link.hash).getBoundingClientRect().top <= boundary).pop() || sectionLinks[0];
  for (const link of sectionLinks) {
    if (link === current) link.setAttribute('aria-current', 'location');
    else link.removeAttribute('aria-current');
  }
}
let framePending = false;
window.addEventListener('scroll', () => {
  if (framePending) return;
  framePending = true;
  requestAnimationFrame(() => {
    showCurrentSection();
    framePending = false;
  });
}, { passive: true });
showCurrentSection();

(function setupOrbitColumn() {
  const lead = document.getElementById('orbit-player');
  if (!lead || !lead.classList.contains('orbit-sync')) return;
  const followers = () => Array.from(document.querySelectorAll('.orbit-sync')).filter(v => v !== lead);
  const align = (force) => followers().forEach(v => {
    if (v.readyState < 1) return;
    if (force || Math.abs(v.currentTime - lead.currentTime) > .08) v.currentTime = lead.currentTime;
  });
  lead.addEventListener('play', () => followers().forEach(v => { align(true); v.play().catch(() => {}); }));
  lead.addEventListener('pause', () => followers().forEach(v => { v.pause(); align(true); }));
  lead.addEventListener('seeked', () => align(true));
  lead.addEventListener('timeupdate', () => align(false));
  document.querySelectorAll('#gallery .motion-cell[role="button"]').forEach(cell => {
    const toggle = () => { if (lead.paused) lead.play().catch(() => {}); else lead.pause(); };
    cell.addEventListener('click', toggle);
    cell.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); toggle(); } });
  });
})();

(function setupMediaSets() {
  const still = matchMedia('(prefers-reduced-motion: reduce)');
  const sets = [...document.querySelectorAll('.media-set')].map(set => {
    const thumbs = [...set.querySelectorAll('.set-thumb')];
    const panels = thumbs.map(t => document.getElementById(t.getAttribute('aria-controls')));
    let active = Math.max(0, thumbs.findIndex(t => t.classList.contains('is-active')));
    function show(index) {
      if (index === active) return;
      const from = thumbs[index].getBoundingClientRect();
      active = index;
      thumbs.forEach((t, i) => { t.classList.toggle('is-active', i === index); t.setAttribute('aria-pressed', String(i === index)); });
      panels.forEach((p, i) => { p.hidden = i !== index; p.classList.toggle('is-active', i === index); });
      const panel = panels[index], to = panel.getBoundingClientRect();
      if (still.matches || !to.width) return;
      const s = from.width / to.width;
      panel.animate([{ transform: `translate(${from.left - to.left}px, ${from.top - to.top}px) scale(${s})`, transformOrigin: '0 0', opacity: .35 },
                     { transform: 'none', transformOrigin: '0 0', opacity: 1 }], { duration: 420, easing: 'cubic-bezier(.22,1,.36,1)' });
    }
    thumbs.forEach((thumb, index) => {
      thumb.addEventListener('pointermove', event => { if (event.pointerType === 'mouse' && (event.movementX || event.movementY)) show(index); });
      thumb.addEventListener('click', () => show(index));
      thumb.addEventListener('focus', () => show(index));
    });
    return { set, panels, show };
  });
  function target() {
    const id = decodeURIComponent(location.hash.slice(1)), el = id && document.getElementById(id);
    for (const s of sets) { const index = s.panels.findIndex(p => p.id === id || (el && p.contains(el))); if (index >= 0) return { s, index }; }
    return null;
  }
  function openFromHash() {
    const t = target();
    if (!t) return;
    t.s.show(t.index);
    requestAnimationFrame(() => t.s.set.scrollIntoView({ block: 'start' }));
  }
  window.addEventListener('hashchange', openFromHash);
  openFromHash();
  window.addEventListener('load', () => { const t = target(); if (t) t.s.set.scrollIntoView({ block: 'start' }); }, { once: true });
})();

(function setupCiteCopy() {
  for (const button of document.querySelectorAll('.cite-copy')) {
    const label = button.textContent;
    button.addEventListener('click', async () => {
      const text = document.getElementById(button.dataset.copyTarget).textContent;
      try { await navigator.clipboard.writeText(text); button.textContent = 'Copied'; }
      catch { button.textContent = 'Select the text to copy'; }
      setTimeout(() => { button.textContent = label; }, 1800);
    });
  }
})();

(function setupFrameZoom() {
  const frames = [...document.querySelectorAll('.story figure.movie .frame')].filter(f => f.querySelector('video') && !f.querySelector(':scope > button'));
  if (!frames.length || !window.HTMLDialogElement) return;
  const dialog = document.createElement('dialog');
  dialog.className = 'frame-zoom';
  dialog.setAttribute('aria-label', 'Enlarged video');
  const close = document.createElement('button');
  close.type = 'button'; close.className = 'frame-zoom-close'; close.setAttribute('aria-label', 'Close'); close.textContent = '×';
  dialog.append(close);
  document.body.append(dialog);
  let current = null, holder = null;
  function open(frame) {
    const box = frame.getBoundingClientRect();
    const ratio = box.width / box.height;
    holder = document.createElement('div');
    holder.className = 'frame-zoom-holder';
    holder.style.height = box.height + 'px';
    frame.replaceWith(holder);
    frame.classList.add('is-zoomed');
    frame.style.width = `min(96vw, calc(90vh * ${ratio.toFixed(4)}))`;
    dialog.append(frame);
    current = frame;
    dialog.showModal();
  }
  dialog.addEventListener('close', () => {
    if (!current) return;
    current.classList.remove('is-zoomed');
    current.style.width = '';
    holder.replaceWith(current);
    current.querySelector('.zoom-hit')?.focus({preventScroll: true});
    current = holder = null;
  });
  close.addEventListener('click', () => dialog.close());
  dialog.addEventListener('click', event => { if (event.target === dialog) dialog.close(); });
  for (const frame of frames) {
    const hit = document.createElement('button');
    hit.type = 'button'; hit.className = 'zoom-hit'; hit.setAttribute('aria-label', 'Enlarge video');
    hit.innerHTML = '<span class="zoom-ico" aria-hidden="true"><svg width="15" height="15" viewBox="0 0 16 16" fill="none" ' +
      'stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M9.5 2.5h4v4M6.5 13.5h-4v-4' +
      'M13.5 2.5L9 7M2.5 13.5L7 9"/></svg></span>';
    hit.addEventListener('click', () => open(frame));
    frame.append(hit);
  }
})();
