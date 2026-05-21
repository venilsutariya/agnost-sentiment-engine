import { openai, withRetry, pmap } from "../lib/openai";
import { env } from "../lib/env";
import { createLogger } from "../lib/logger";
import { getDb } from "../db/client";
import { ExtractedIntentSchema, type ExtractedIntent, type Message } from "./types";

const log = createLogger("intent");

const SYSTEM_PROMPT = `You are an analyst that reads a single conversation between a user and an AI agent and extracts the user's underlying intent + sentiment.

You MUST return a JSON object with this exact shape:
{
  "summary": string,            // one sentence, third-person, what the USER wanted or expressed
  "intent_label": string,       // 2-5 word canonical phrase (verb-first when possible). Examples: "request refund", "report broken integration", "ask about pricing tiers", "praise onboarding flow"
  "sentiment": "positive" | "neutral" | "negative" | "mixed",
  "sentiment_score": number,    // -1 (very negative) to 1 (very positive)
  "is_feature_request": boolean,// user is asking for new capability the product doesn't have
  "is_complaint": boolean,      // user is unhappy with existing behavior
  "is_question": boolean,       // user is asking how something works
  "entities": string[]          // 0-5 short noun phrases naming products, features, integrations, error codes the user mentions
}

Rules:
- intent_label MUST be canonical and reusable across conversations. Two users complaining about slow exports must both yield "report slow export". DO NOT include user-specific details.
- summary captures specifics; intent_label is the category.
- If the conversation is small talk or off-topic, intent_label = "off topic" and sentiment = "neutral".
- Output JSON only. No markdown fences, no commentary.`;

function formatConversation(messages: Message[]): string {
  return messages
    .map((m, i) => `[${i}] ${m.role}: ${m.content.trim()}`)
    .join("\n");
}

export async function extractIntent(messages: Message[]): Promise<{
  intent: ExtractedIntent;
  raw: string;
}> {
  const userPrompt = `Conversation:\n${formatConversation(messages)}\n\nReturn the JSON object now.`;

  const resp = await withRetry(
    () =>
      openai.chat.completions.create({
        model: env.OPENAI_CHAT_MODEL,
        temperature: 0,
        response_format: { type: "json_object" },
        messages: [
          { role: "system", content: SYSTEM_PROMPT },
          { role: "user", content: userPrompt },
        ],
      }),
    { label: "extract-intent" },
  );

  const raw = resp.choices[0]?.message?.content ?? "";
  let parsed: unknown;
  try {
    parsed = JSON.parse(raw);
  } catch (err) {
    throw new Error(`intent extraction: invalid JSON from LLM: ${raw.slice(0, 200)}`);
  }
  const intent = ExtractedIntentSchema.parse(parsed);
  return { intent, raw };
}

export interface IntentRunOptions {
  concurrency?: number;
  onlyMissing?: boolean;
}

/**
 * Extracts intents for every conversation in the DB (or only those without one).
 * Persists results into the `intents` table.
 */
export async function runIntentExtraction(opts: IntentRunOptions = {}): Promise<{
  processed: number;
  skipped: number;
  failed: number;
}> {
  const db = getDb();
  const concurrency = opts.concurrency ?? 8;
  const onlyMissing = opts.onlyMissing ?? true;

  const rows = db
    .query<{ id: string }, []>(
      onlyMissing
        ? `SELECT c.id FROM conversations c
             LEFT JOIN intents i ON i.conversation_id = c.id
             WHERE i.conversation_id IS NULL`
        : `SELECT id FROM conversations`,
    )
    .all();

  if (rows.length === 0) {
    log.info("no conversations need intent extraction");
    return { processed: 0, skipped: 0, failed: 0 };
  }
  log.info(`extracting intents for ${rows.length} conversations (concurrency=${concurrency})`);

  const insert = db.prepare(`
    INSERT OR REPLACE INTO intents (
      conversation_id, summary, intent_label, sentiment, sentiment_score,
      is_feature_request, is_complaint, is_question, entities_json, raw_json, model
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
  `);

  let processed = 0;
  let failed = 0;

  await pmap(rows, concurrency, async (row) => {
    const msgs = db
      .query<{ role: Message["role"]; content: string }, [string]>(
        `SELECT role, content FROM messages WHERE conversation_id = ? ORDER BY turn_index ASC`,
      )
      .all(row.id);
    if (msgs.length === 0) {
      log.warn(`conversation ${row.id} has no messages, skipping`);
      return;
    }
    try {
      const { intent, raw } = await extractIntent(msgs);
      insert.run(
        row.id,
        intent.summary,
        intent.intent_label.toLowerCase().trim(),
        intent.sentiment,
        intent.sentiment_score,
        intent.is_feature_request ? 1 : 0,
        intent.is_complaint ? 1 : 0,
        intent.is_question ? 1 : 0,
        JSON.stringify(intent.entities),
        raw,
        env.OPENAI_CHAT_MODEL,
      );
      processed++;
      if (processed % 10 === 0) log.info(`progress: ${processed}/${rows.length}`);
    } catch (err) {
      failed++;
      log.error(`failed for ${row.id}`, err);
    }
  });

  log.info(`intent extraction done: processed=${processed}, failed=${failed}`);
  return { processed, skipped: 0, failed };
}
