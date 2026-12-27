/* StudyMate service worker: app shell cache.
   Returning visitors see the cached shell (with its premium loading
   screen) almost instantly, even while the free-tier server is waking
   from sleep; the fresh page replaces the cache in the background.
   API and auth requests always go to the network, never cached. */
const CACHE = 'studymate-v3';
const SHELL = ['/', '/manifest.json', '/icons/icon-192.png',
               '/icons/icon-512.png'];

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches.open(CACHE).then((cache) => cache.addAll(SHELL))
      .then(() => self.skipWaiting()));
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches.keys()
      .then((keys) => Promise.all(
        keys.filter((k) => k !== CACHE).map((k) => caches.delete(k))))
      .then(() => self.clients.claim()));
});

self.addEventListener('fetch', (event) => {
  const url = new URL(event.request.url);
  if (event.request.method !== 'GET' ||
      url.pathname.startsWith('/api/') ||
      url.pathname.startsWith('/auth/')) {
    return; // network only
  }
  if (event.request.mode === 'navigate') {
    // Network first, but if the server is cold-starting (>2.5s), serve
    // the cached shell so the loading screen shows instead of a blank
    // browser wait. The network response still refreshes the cache.
    const network = fetch(event.request).then((response) => {
      const copy = response.clone();
      caches.open(CACHE).then((cache) => cache.put('/', copy));
      return response;
    });
    event.respondWith(Promise.race([
      network,
      new Promise((resolve) => setTimeout(
        () => caches.match('/').then((cached) => {
          if (cached) resolve(cached);
        }), 2500)),
    ]).catch(() => caches.match('/')));
    return;
  }
  event.respondWith(
    caches.match(event.request).then(
      (cached) => cached || fetch(event.request)));
});
