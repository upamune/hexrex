import http from 'node:http';
import { readFile, stat } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { extname, resolve } from 'node:path';
const root = fileURLToPath(new URL('./public/', import.meta.url));
const base = '/hexrex/';
const types = {
  '.html': 'text/html; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.woff2': 'font/woff2',
  '.png': 'image/png',
  '.svg': 'image/svg+xml',
  '.txt': 'text/plain; charset=utf-8',
  '.webp': 'image/webp',
};
const server = http.createServer(async (req, res) => {
  res.setHeader('X-Robots-Tag', 'noindex, nofollow, noarchive');
  res.setHeader('Referrer-Policy', 'no-referrer');
  res.setHeader('X-Content-Type-Options', 'nosniff');
  res.setHeader('Cache-Control', 'no-store');
  res.setHeader(
    'Content-Security-Policy',
    "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; object-src 'none'; base-uri 'self'; form-action 'none'",
  );
  if (!['GET', 'HEAD'].includes(req.method)) {
    res.writeHead(405);
    res.end();
    return;
  }
  let path;
  try {
    let url = decodeURIComponent(new URL(req.url, 'http://localhost').pathname);
    if (url === '/' || url === base.slice(0, -1)) {
      res.writeHead(302, { Location: base });
      res.end();
      return;
    }
    if (!url.startsWith(base)) throw Error();
    url = url.slice(base.length - 1);
    if (url === '/LICENSE.txt') {
      res.setHeader('Content-Type', types['.txt']);
      res.end(await readFile(new URL('../LICENSE', import.meta.url)));
      return;
    }
    if (url.endsWith('/')) url += 'index.html';
    path = resolve(root, '.' + url);
    if (!path.startsWith(root) || !types[extname(path)]) throw Error();
    if (!(await stat(path)).isFile()) throw Error();
    res.setHeader('Content-Type', types[extname(path)]);
    res.end(await readFile(path));
  } catch {
    res.writeHead(404, { 'Content-Type': 'text/html; charset=utf-8' });
    res.end(await readFile(root + '404.html').catch(() => '<a href="/hexrex/">HEXREX</a>'));
  }
});
server.listen(Number(process.env.PORT || 3000), process.env.HOST || '127.0.0.1');
