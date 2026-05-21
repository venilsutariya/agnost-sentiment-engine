import { openai, withRetry } from "../lib/openai";
import { env } from "../lib/env";
import { createLogger } from "../lib/logger";
import { getDb } from "../db/client";
import { floatsToBuffer, l2normalize } from "../lib/vector";

const log = createLogger("embed");

const BATCH_SIZE = 64;

/** Build the text we actually embed. Combining label + summary gives better
 *  semantic separation than label alone, while staying short enough to embed cheaply. */
function buildEmbedText(intent_label: string, summary: string): string {
  return `${intent_label}. ${summary}`;
}

async function embedBatch(texts: string[]): Promise<Float32Array[]> {
  const resp = await withRetry(
    () =>
      openai.embeddings.create({
        model: env.OPENAI_EMBED_MODEL,
        input: texts,
      }),
    { label: "embed-batch" },
  );
  return resp.data.map((d) => l2normalize(new Float32Array(d.embedding)));
}

/** Embeds intents that don't yet have an embedding column populated. */
export async function runEmbedding(): Promise<{ embedded: number }> {
  const db = getDb();
  const rows = db
    .query<{ conversation_id: string; intent_label: string; summary: string }, []>(
      `SELECT conversation_id, intent_label, summary FROM intents WHERE embedding IS NULL`,
    )
    .all();

  if (rows.length === 0) {
    log.info("no intents need embeddings");
    return { embedded: 0 };
  }
  log.info(`embedding ${rows.length} intents in batches of ${BATCH_SIZE}`);

  const update = db.prepare(`UPDATE intents SET embedding = ?, embedding_dim = ? WHERE conversation_id = ?`);
  let done = 0;

  for (let i = 0; i < rows.length; i += BATCH_SIZE) {
    const batch = rows.slice(i, i + BATCH_SIZE);
    const texts = batch.map((r) => buildEmbedText(r.intent_label, r.summary));
    const vectors = await embedBatch(texts);

    const tx = db.transaction(() => {
      for (let j = 0; j < batch.length; j++) {
        const v = vectors[j]!;
        update.run(floatsToBuffer(v), v.length, batch[j]!.conversation_id);
      }
    });
    tx();
    done += batch.length;
    log.info(`embedded ${done}/${rows.length}`);
  }

  return { embedded: done };
}
