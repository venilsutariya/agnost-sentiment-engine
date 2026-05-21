import { openai, withRetry, pmap } from "../lib/openai";
import { env } from "../lib/env";
import { createLogger } from "../lib/logger";
import { getDb } from "../db/client";
import { ClusterInsightSchema, type ClusterInsight } from "./types";

const log = createLogger("insights");

const SYSTEM_PROMPT = `You are a product analyst summarizing a CLUSTER of related user conversations into one actionable insight for a Product Manager.

You will receive:
  - cluster statistics (size, sentiment, complaint/feature-request shares)
  - 5-10 representative intents from the cluster

Return JSON with this exact shape:
{
  "label": string,               // 2-4 word topic name (Title Case). e.g. "Refund Requests", "Slow Export Performance"
  "description": string,         // 1 sentence describing what these conversations share
  "pm_insight": string,          // 1-2 sentences in the form: "<share>% of users <doing X> because <Y>. Consider <action>."
  "priority": "high" | "medium" | "low",  // high = many negative or many feature requests; low = informational
  "evidence": string[]           // 3-5 short verbatim-style quotes synthesized from the intents (one line each)
}

Rules:
- pm_insight MUST start with a quantitative claim using the cluster size or share provided.
- Avoid generic phrases like "users are unhappy". Be specific about what behavior, feature, or workflow is involved.
- Priority logic: high if negative_share > 0.5 OR cluster represents > 10% of all conversations OR feature_request_share > 0.5. Medium otherwise. Low only for off-topic or trivially-small clusters.
- Output JSON only.`;

interface ClusterRow {
  id: number;
  size: number;
  avg_sentiment_score: number;
  negative_share: number;
  feature_request_share: number;
  complaint_share: number;
}

interface ExemplarRow {
  intent_label: string;
  summary: string;
  sentiment: string;
}

async function labelOneCluster(
  cluster: ClusterRow,
  exemplars: ExemplarRow[],
  totalConversations: number,
): Promise<ClusterInsight> {
  const sharePct = ((cluster.size / totalConversations) * 100).toFixed(1);
  const userPrompt = `Cluster stats:
  - size: ${cluster.size} conversations (${sharePct}% of total ${totalConversations})
  - avg sentiment score: ${cluster.avg_sentiment_score.toFixed(2)} (-1 to 1)
  - negative_share: ${(cluster.negative_share * 100).toFixed(0)}%
  - complaint_share: ${(cluster.complaint_share * 100).toFixed(0)}%
  - feature_request_share: ${(cluster.feature_request_share * 100).toFixed(0)}%

Representative intents from this cluster (closest to centroid first):
${exemplars
  .map((e, i) => `[${i + 1}] (${e.sentiment}) ${e.intent_label} — ${e.summary}`)
  .join("\n")}

Return the JSON object now.`;

  const resp = await withRetry(
    () =>
      openai.chat.completions.create({
        model: env.OPENAI_CHAT_MODEL,
        temperature: 0.2,
        response_format: { type: "json_object" },
        messages: [
          { role: "system", content: SYSTEM_PROMPT },
          { role: "user", content: userPrompt },
        ],
      }),
    { label: "label-cluster" },
  );
  const raw = resp.choices[0]?.message?.content ?? "";
  let parsed: unknown;
  try {
    parsed = JSON.parse(raw);
  } catch {
    throw new Error(`label cluster: invalid JSON: ${raw.slice(0, 200)}`);
  }
  return ClusterInsightSchema.parse(parsed);
}

export async function runInsightGeneration(runId?: number): Promise<{ labeled: number }> {
  const db = getDb();
  const actualRunId =
    runId ?? (db.query<{ id: number }, []>(`SELECT MAX(id) as id FROM cluster_runs`).get()?.id ?? 0);
  if (!actualRunId) throw new Error("no cluster runs found");

  const total =
    db.query<{ c: number }, [number]>(
      `SELECT total_conversations as c FROM cluster_runs WHERE id = ?`,
    ).get(actualRunId)?.c ?? 0;

  const clusters = db
    .query<ClusterRow, [number]>(
      `SELECT id, size, avg_sentiment_score, negative_share, feature_request_share, complaint_share
         FROM clusters
        WHERE run_id = ? AND label IS NULL
        ORDER BY size DESC`,
    )
    .all(actualRunId);

  if (clusters.length === 0) {
    log.info("no clusters to label");
    return { labeled: 0 };
  }
  log.info(`labeling ${clusters.length} clusters from run ${actualRunId}`);

  const exemplarQuery = db.query<ExemplarRow, [number]>(`
    SELECT i.intent_label, i.summary, i.sentiment
      FROM cluster_members cm
      JOIN intents i ON i.conversation_id = cm.conversation_id
     WHERE cm.cluster_id = ?
     ORDER BY cm.distance_to_centroid ASC
     LIMIT 8
  `);

  const update = db.prepare(`
    UPDATE clusters
       SET label = ?, description = ?, pm_insight = ?, priority = ?, evidence_json = ?
     WHERE id = ?
  `);

  let labeled = 0;
  await pmap(clusters, 4, async (cluster) => {
    const exemplars = exemplarQuery.all(cluster.id);
    try {
      const insight = await labelOneCluster(cluster, exemplars, total);
      update.run(
        insight.label,
        insight.description,
        insight.pm_insight,
        insight.priority,
        JSON.stringify(insight.evidence),
        cluster.id,
      );
      labeled++;
      log.info(`labeled cluster ${cluster.id}: ${insight.label} (priority=${insight.priority})`);
    } catch (err) {
      log.error(`failed to label cluster ${cluster.id}`, err);
    }
  });

  return { labeled };
}
