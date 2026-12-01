import 'dotenv/config';
import express, { type NextFunction, type Request, type Response } from 'express';
import path from 'path';
import fs from 'fs';
import { fileURLToPath } from 'url';
import { explainRouter } from './explainRoute.ts';
import { benchmarkRouter } from './benchmarkRoute.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT_DIR = path.resolve(__dirname, '..');

export async function startServer() {
  const app = express();
  app.set('trust proxy', 1);

  // Strict JSON body limit to prevent oversized payloads
  app.use(express.json({ limit: '256kb' }));

  // 1. Register ALL /api routes BEFORE Vite middleware, static files, or SPA catch-all
  app.get('/api/health', (_req: Request, res: Response) => {
    const apiKey = process.env.GEMINI_API_KEY?.trim();
    const geminiConfigured = Boolean(apiKey && apiKey !== 'MY_GEMINI_API_KEY');
    res.setHeader('Cache-Control', 'no-store');
    res.json({
      ok: true,
      geminiConfigured,
      model: process.env.GEMINI_MODEL?.trim() || 'gemini-4-hydrogen',
    });
  });

  // Mount server-side Gemini proxy routes (/api/explain and /api/benchmark)
  app.use('/api', explainRouter);
  app.use('/api', benchmarkRouter);

  // Return JSON 404 for unknown /api/* paths so they never fall through to index.html
  app.use('/api', (_req: Request, res: Response) => {
    res.status(404).json({ error: 'API endpoint not found' });
  });

  // Ensure /api/* errors (including malformed JSON bodies) always return JSON, never HTML.
  // Avoid 502/503/504 so upstream reverse proxies do not swap JSON responses for an HTML warmup page.
  app.use('/api', (err: unknown, _req: Request, res: Response, _next: NextFunction) => {
    const rawStatus =
      typeof err === 'object' && err !== null && 'status' in err && typeof (err as { status?: unknown }).status === 'number'
        ? (err as { status: number }).status
        : 500;
    const status =
      rawStatus >= 400 && rawStatus < 600 && rawStatus !== 502 && rawStatus !== 503 && rawStatus !== 504
        ? rawStatus
        : 500;
    const message = err instanceof Error ? err.message : 'Internal API error';
    res.status(status).json({ error: message });
  });

  // 2. Mount frontend serving (Vite middleware in dev, static dist + SPA fallback in production)
  const isProduction = process.env.NODE_ENV === 'production';

  if (!isProduction) {
    const publicDir = path.join(ROOT_DIR, 'public');
    if (fs.existsSync(publicDir)) {
      app.use(express.static(publicDir, { index: false }));
    }
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      root: ROOT_DIR,
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.join(ROOT_DIR, 'dist');
    if (fs.existsSync(distDir)) {
      app.use(express.static(distDir));
      app.get('*', (req: Request, res: Response) => {
        if (req.path.startsWith('/api')) {
          res.status(404).json({ error: 'API endpoint not found' });
          return;
        }
        res.sendFile(path.join(distDir, 'index.html'));
      });
    }
  }

  const port = Number(process.env.PORT) || 3000;
  const apiKey = process.env.GEMINI_API_KEY?.trim();
  const geminiConfigured = Boolean(apiKey && apiKey !== 'MY_GEMINI_API_KEY');
  return new Promise<void>((resolve) => {
    app.listen(port, '0.0.0.0', () => {
      console.log(`[PhishTriage server] listening on ${port}, gemini configured: ${geminiConfigured}`);
      resolve();
    });
  });
}

// Auto-start when invoked directly (e.g., tsx server/index.ts)
const isDirectEntry =
  typeof process.argv[1] === 'string' && path.resolve(process.argv[1]) === __filename;

if (isDirectEntry) {
  startServer().catch((err) => {
    console.error('Failed to start server:', err);
    process.exit(1);
  });
}
