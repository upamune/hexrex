const qs = (s, root = document) => root.querySelector(s);
const all = (s, root = document) => [...root.querySelectorAll(s)];
const reduced = matchMedia('(prefers-reduced-motion: reduce)');
const mobile = matchMedia('(max-width: 759px)');

const toggle = qs('.toggle');
const navLinks = all('.links a');
const main = qs('main');
function setMenu(open, refocus = false) {
  document.body.classList.toggle('menu', open);
  toggle.setAttribute('aria-expanded', String(open));
  toggle.setAttribute('aria-label', open ? 'Close navigation' : 'Open navigation');
  main.inert = open;
  qs('footer').inert = open;
  qs('.skip').inert = open;
  if (open) navLinks[0].focus({ preventScroll: true });
  else if (refocus) toggle.focus({ preventScroll: true });
}
toggle.addEventListener('click', () => setMenu(!document.body.classList.contains('menu')));
qs('nav').addEventListener('click', (event) => {
  if (event.target.closest('a') && document.body.classList.contains('menu')) {
    const target = event.target.closest('a').getAttribute('href');
    setMenu(false);
    if (target.startsWith('#')) {
      const section = qs(target);
      section.tabIndex = -1;
      section.focus({ preventScroll: true });
    } else toggle.focus({ preventScroll: true });
  }
});
document.addEventListener('keydown', (event) => {
  if (!document.body.classList.contains('menu')) return;
  if (event.key === 'Escape') setMenu(false, true);
  if (event.key === 'Tab') {
    const first = qs('nav .brand');
    if (event.shiftKey && document.activeElement === first) {
      event.preventDefault();
      toggle.focus();
    } else if (!event.shiftKey && document.activeElement === toggle) {
      event.preventDefault();
      first.focus();
    }
  }
});
mobile.addEventListener('change', () => setMenu(false));

// Keyboard and pointer controls use the same active step.
const tabs = all('[role=tab]');
const copyButton = qs('#copy');
const feedback = qs('#copy-feedback');
let copyReset;
function resetCopy() {
  clearTimeout(copyReset);
  qs('span', copyButton).textContent = 'Copy';
  qs('use', copyButton).setAttribute('href', './assets/icons.svg#copy');
  feedback.textContent = '';
}
function changeStep(tab) {
  resetCopy();
  tabs.forEach((el) => {
    const selected = el === tab;
    el.setAttribute('aria-selected', String(selected));
    el.tabIndex = selected ? 0 : -1;
    document.getElementById(el.getAttribute('aria-controls')).hidden = !selected;
  });
}
tabs.forEach((tab, i) => {
  tab.addEventListener('click', () => changeStep(tab));
  tab.addEventListener('keydown', (event) => {
    const next = {
      ArrowDown: (i + 1) % tabs.length,
      ArrowUp: (i + tabs.length - 1) % tabs.length,
      Home: 0,
      End: tabs.length - 1,
    }[event.key];
    if (next === undefined) return;
    event.preventDefault();
    changeStep(tabs[next]);
    tabs[next].focus();
  });
});
copyButton.addEventListener('click', async () => {
  const block = qs('[role=tabpanel]:not([hidden]) code');
  resetCopy();
  try {
    await navigator.clipboard.writeText(block.textContent);
    if (!block.getClientRects().length) return;
    qs('span', copyButton).textContent = 'Copied';
    qs('use', copyButton).setAttribute('href', './assets/icons.svg#check');
    copyReset = setTimeout(resetCopy, 2000);
  } catch {
    const range = document.createRange();
    range.selectNodeContents(block);
    const selection = window.getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    feedback.textContent = 'Clipboard access is unavailable. Copy the selected command manually.';
  }
});

// hexagon-sim v81na_2 cycle counts from the project's verification report.
const results = [
  ['Matrix vector multiplication', '512 × 256', 31314, 10026],
  ['Mixture of experts', '256 × 256', 57429, 21440],
  ['Grouped query attention', 'M = 4, H = 16, D = 64', 233736, 55710],
  ['Gated DeltaNet', 'VH = 6, D = 64, M = 2', 201171, 58101],
];
const selectors = all('[data-kernel]');
for (const selector of selectors) {
  selector.addEventListener('click', () => {
    const [name, size, one, six] = results[Number(selector.dataset.kernel)];
    selectors.forEach((button) => button.setAttribute('aria-pressed', String(button === selector)));
    qs('#kernel-name').textContent = name;
    qs('#shape').textContent = size;
    qs('#speed').textContent = (one / six).toFixed(2) + '×';
    qs('#one').textContent = one.toLocaleString('en-US') + ' cycles';
    qs('#six').textContent = six.toLocaleString('en-US') + ' cycles';
    qs('#measured').style.transform = 'scaleX(' + six / one + ')';
  });
}

if ('IntersectionObserver' in window) {
  const once = new IntersectionObserver(
    (entries, observer) => {
      for (const { target, isIntersecting } of entries)
        if (isIntersecting) {
          target.classList.add('visible');
          observer.unobserve(target);
        }
    },
    { rootMargin: '0px 0px 32px 0px' },
  );
  all('.reveal').forEach((section) => once.observe(section));
  document.addEventListener('focusin', (e) => e.target.closest('.reveal')?.classList.add('visible'));
}

// Cache the tagline words. Stagger each threshold so words on a shared line
// resolve in reading order. The browser does at most one update per frame.
const tag = qs('#tagline h2');
const words = [];
for (const line of all('#tagline h2>span')) {
  const copy = line.textContent.split(' ');
  line.replaceChildren();
  for (const text of copy) {
    const word = document.createElement('span');
    word.textContent = text;
    word.className = 'word';
    if (line.childElementCount) line.append(' ');
    line.append(word);
    words.push(word);
  }
}
const sections = navLinks.map((a) => qs(a.hash));
let queued = false;
function syncPosition() {
  queued = false;
  let index = 0;
  for (let i = 1; i < sections.length; i++)
    if (sections[i].getBoundingClientRect().top <= innerHeight * 0.36) index = i;
  if (!navLinks[index].hasAttribute('aria-current')) {
    navLinks.forEach((a) => a.removeAttribute('aria-current'));
    navLinks[index].setAttribute('aria-current', 'location');
  }
  if (!words.length) return;
  const top = tag.getBoundingClientRect().top;
  const progress = (innerHeight * 0.77 - top) / Math.min(innerHeight * 0.36, 320);
  const count = reduced.matches ? words.length : Math.floor(progress * words.length);
  words.forEach((word, i) => word.classList.toggle('lit', i < count));
}
function schedule() {
  if (queued) return;
  queued = true;
  requestAnimationFrame(syncPosition);
}
window.addEventListener('scroll', schedule, { passive: true });
window.addEventListener('resize', schedule);
window.addEventListener('pageshow', schedule);
reduced.addEventListener('change', schedule);
syncPosition();
