import { getDb } from "../db/client";
import { ConversationInputSchema, type ConversationInput } from "./types";
import { createLogger } from "../lib/logger";

const log = createLogger("ingest");

export interface IngestResult {
  inserted: number;
  skipped: number;
}

/** Upserts conversations + their messages. Idempotent on conversation.id. */
export function ingestConversations(input: ConversationInput[]): IngestResult {
  const db = getDb();
  const conversations = input.map((c) => ConversationInputSchema.parse(c));

  const convInsert = db.prepare(`
    INSERT OR IGNORE INTO conversations (id, source, user_id, agent_id, started_at, metadata_json)
    VALUES (?, ?, ?, ?, ?, ?)
  `);
  const msgDelete = db.prepare(`DELETE FROM messages WHERE conversation_id = ?`);
  const msgInsert = db.prepare(`
    INSERT INTO messages (conversation_id, role, content, turn_index) VALUES (?, ?, ?, ?)
  `);
  const existsQ = db.prepare<{ id: string }, [string]>(`SELECT id FROM conversations WHERE id = ?`);

  let inserted = 0;
  let skipped = 0;

  const tx = db.transaction(() => {
    for (const c of conversations) {
      const exists = existsQ.get(c.id);
      if (exists) {
        skipped++;
        continue;
      }
      convInsert.run(
        c.id,
        c.source,
        c.user_id ?? null,
        c.agent_id ?? null,
        c.started_at ?? new Date().toISOString(),
        c.metadata ? JSON.stringify(c.metadata) : null,
      );
      msgDelete.run(c.id);
      c.messages.forEach((m, i) => msgInsert.run(c.id, m.role, m.content, i));
      inserted++;
    }
  });
  tx();

  log.info(`ingested ${inserted} new conversations, skipped ${skipped} duplicates`);
  return { inserted, skipped };
}
