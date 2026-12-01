import { startServer } from './server/index.ts';

startServer().catch((err) => {
  console.error('Failed to start PhishTriage server:', err);
  process.exit(1);
});
