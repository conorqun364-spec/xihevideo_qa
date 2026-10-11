import { createServer } from 'node:http';
import { readFile, stat } from 'node:fs/promises';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { resolve, extname, sep } from 'node:path';

const root = fileURLToPath(new URL('../../src/xihevideo_causal_qa/app/static/', import.meta.url));
const types = { '.html': 'text/html; charset=utf-8', '.css': 'text/css; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.svg': 'image/svg+xml' };

export function previewServer({ upstream = '' } = {}) {
  return createServer(async (req, res) => {
    try {
      if (req.url.startsWith('/api/')) {
        if (!upstream) {
          res.writeHead(503, { 'Content-Type': 'application/json' });
          res.end(JSON.stringify({ detail: '预览服务未连接应用 API', code: 'api_unavailable' }));
          return;
        }
        const response = await fetch(`${upstream}${req.url}`, { method: req.method, headers: { ...req.headers, host: new URL(upstream).host }, body: ['GET', 'HEAD'].includes(req.method) ? undefined : req, duplex: 'half', redirect: 'manual', signal: AbortSignal.timeout(600000) });
        const headers = Object.fromEntries(response.headers);
        delete headers['content-encoding'];
        delete headers['content-length'];
        headers['set-cookie'] = response.headers.getSetCookie();
        res.writeHead(response.status, headers);
        for await (const chunk of response.body || []) res.write(chunk);
        res.end();
        return;
      }
      const pathname = decodeURIComponent(new URL(req.url, 'http://localhost').pathname);
      const relative = pathname === '/' ? 'index.html' : pathname.replace(/^\/(?:static\/)?/, '');
      const path = resolve(root, relative);
      if (!path.startsWith(resolve(root) + sep) || !(await stat(path)).isFile()) throw new Error('Not found');
      res.writeHead(200, { 'Content-Type': types[extname(path)] || 'application/octet-stream', 'Cache-Control': 'no-store' });
      res.end(await readFile(path));
    } catch {
      res.writeHead(404);
      res.end('Not found');
    }
  });
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  const port = Number(process.env.FRONTEND_PORT || 4173);
  previewServer({ upstream: process.env.FRONTEND_API_ORIGIN || '' }).listen(port, '127.0.0.1', () => console.log(`Frontend preview: http://127.0.0.1:${port}`));
}
