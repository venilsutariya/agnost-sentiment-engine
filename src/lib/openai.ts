import OpenAI from "openai";
import { env } from "./env";
import { createLogger } from "./logger";

const log = createLogger("openai");

export const openai = new OpenAI({ apiKey: env.OPENAI_API_KEY });

export async function withRetry<T>(
  fn: () => Promise<T>,
  opts: { retries?: number; baseDelayMs?: number; label?: string } = {},
): Promise<T> {
  const retries = opts.retries ?? 4;
  const base = opts.baseDelayMs ?? 500;
  const label = opts.label ?? "openai-call";
  let lastErr: unknown;
  for (let attempt = 0; attempt <= retries; attempt++) {
    try {
      return await fn();
    } catch (err) {
      lastErr = err;
      const status = (err as { status?: number }).status;
      const retryable = !status || status === 429 || status >= 500;
      if (!retryable || attempt === retries) break;
      const delay = base * Math.pow(2, attempt) + Math.random() * 200;
      log.warn(`${label} failed (attempt ${attempt + 1}/${retries + 1}), retrying in ${Math.round(delay)}ms`, {
        status,
      });
      await new Promise((r) => setTimeout(r, delay));
    }
  }
  throw lastErr;
}

export async function pmap<T, R>(
  items: T[],
  concurrency: number,
  fn: (item: T, idx: number) => Promise<R>,
): Promise<R[]> {
  const results: R[] = new Array(items.length);
  let cursor = 0;
  const workers = Array.from({ length: Math.min(concurrency, items.length) }, async () => {
    while (true) {
      const idx = cursor++;
      if (idx >= items.length) return;
      results[idx] = await fn(items[idx]!, idx);
    }
  });
  await Promise.all(workers);
  return results;
}
