import { Hono } from "hono";
import { z } from "zod";
import { getDb } from "../db/client";
import { ingestConversations } from "../pipeline/ingest";
import { runIntentExtraction } from "../pipeline/intent";
import { runEmbedding } from "../pipeline/embed";
import { runClustering } from "../pipeline/cluster";
import { runInsightGeneration } from "../pipeline/insights";
import { ConversationInputSchema } from "../pipeline/types";

export const api = new Hono();

api.get("/health", (c) => c.json({ ok: true, ts: new Date().toISOString() }));

api.get("/stats", (c) => {
  const db = getDb();
  const conv = db.query<{ n: number }, []>(`SELECT COUNT(*) as n FROM conversations`).get()?.n ?? 0;
  const msgs = db.query<{ n: number }, []>(`SELECT COUNT(*) as n FROM messages`).get()?.n ?? 0;
  const intents = db.query<{ n: number }, []>(`SELECT COUNT(*) as n FROM intents`).get()?.n ?? 0;
  const embedded = db.query<{ n: number }, []>(`SELECT COUNT(*) as n FROM intents WHERE embedding IS NOT NULL`).get()?.n ?? 0;
  const runs = db.query<{ n: number }, []>(`SELECT COUNT(*) as n FROM cluster_runs`).get()?.n ?? 0;
  const latestRun = db.query<{ id: number | null }, []>(`SELECT MAX(id) as id FROM cluster_runs`).get()?.id;
  return c.json({ conversations: conv, messages: msgs, intents, embedded, cluster_runs: runs, latest_run_id: latestRun });
});

api.post("/conversations", async (c) => {
  const body = await c.req.json();
  const arr = Array.isArray(body) ? body : [body];
  const parsed = z.array(ConversationInputSchema).parse(arr);
  const result = ingestConversations(parsed);
  return c.json(result);
});

api.post("/pipeline/run", async (c) => {
  const intentRes = await runIntentExtraction({ onlyMissing: true });
  const embedRes = await runEmbedding();
  const clusterRes = await runClustering();
  const insightRes = await runInsightGeneration(clusterRes.runId);
  return c.json({ intent: intentRes, embed: embedRes, cluster: clusterRes, insights: insightRes });
});

api.post("/pipeline/intent", async (c) => c.json(await runIntentExtraction({ onlyMissing: true })));
api.post("/pipeline/embed", async (c) => c.json(await runEmbedding()));
api.post("/pipeline/cluster", async (c) => c.json(await runClustering()));
api.post("/pipeline/label", async (c) => c.json(await runInsightGeneration()));

api.get("/insights", (c) => {
  const db = getDb();
  const runIdParam = c.req.query("run_id");
  const runId = runIdParam ? Number(runIdParam) : db.query<{ id: number | null }, []>(`SELECT MAX(id) as id FROM cluster_runs`).get()?.id;
  if (!runId) return c.json({ error: "no cluster runs yet — POST /pipeline/run first" }, 404);

  const run = db.query<{
    id: number; algorithm: string; min_similarity: number; min_size: number;
    total_conversations: number; total_clusters: number; noise_count: number; created_at: string;
  }, [number]>(`SELECT * FROM cluster_runs WHERE id = ?`).get(runId);
  if (!run) return c.json({ error: `run ${runId} not found` }, 404);

  const clusters = db.query<{
    id: number; size: number; avg_sentiment_score: number; negative_share: number;
    feature_request_share: number; complaint_share: number;
    label: string | null; description: string | null; pm_insight: string | null;
    priority: string | null; evidence_json: string | null;
  }, [number]>(
    `SELECT id, size, avg_sentiment_score, negative_share, feature_request_share, complaint_share,
            label, description, pm_insight, priority, evidence_json
       FROM clusters WHERE run_id = ? ORDER BY size DESC`,
  ).all(runId);

  const enriched = clusters.map((cl) => ({
    ...cl,
    evidence: cl.evidence_json ? JSON.parse(cl.evidence_json) : [],
    evidence_json: undefined,
    share_pct: Number(((cl.size / run.total_conversations) * 100).toFixed(1)),
  }));

  return c.json({ run, clusters: enriched });
});

api.get("/clusters/:id", (c) => {
  const db = getDb();
  const id = Number(c.req.param("id"));
  const cl = db.query<{
    id: number; run_id: number; size: number; avg_sentiment_score: number;
    label: string | null; description: string | null; pm_insight: string | null;
    priority: string | null; evidence_json: string | null;
  }, [number]>(`SELECT id, run_id, size, avg_sentiment_score, label, description, pm_insight, priority, evidence_json FROM clusters WHERE id = ?`).get(id);
  if (!cl) return c.json({ error: "cluster not found" }, 404);

  const members = db.query<{
    conversation_id: string; distance_to_centroid: number; is_exemplar: number;
    intent_label: string; summary: string; sentiment: string; sentiment_score: number;
  }, [number]>(
    `SELECT cm.conversation_id, cm.distance_to_centroid, cm.is_exemplar,
            i.intent_label, i.summary, i.sentiment, i.sentiment_score
       FROM cluster_members cm
       JOIN intents i ON i.conversation_id = cm.conversation_id
      WHERE cm.cluster_id = ?
      ORDER BY cm.distance_to_centroid ASC`,
  ).all(id);

  return c.json({
    cluster: { ...cl, evidence: cl.evidence_json ? JSON.parse(cl.evidence_json) : [], evidence_json: undefined },
    members,
  });
});

api.get("/conversations/:id", (c) => {
  const db = getDb();
  const id = c.req.param("id");
  const conv = db.query<{ id: string; source: string; started_at: string }, [string]>(
    `SELECT id, source, started_at FROM conversations WHERE id = ?`,
  ).get(id);
  if (!conv) return c.json({ error: "not found" }, 404);
  const messages = db.query<{ role: string; content: string; turn_index: number }, [string]>(
    `SELECT role, content, turn_index FROM messages WHERE conversation_id = ? ORDER BY turn_index ASC`,
  ).all(id);
  const intent = db.query<{
    intent_label: string; summary: string; sentiment: string; sentiment_score: number;
  }, [string]>(
    `SELECT intent_label, summary, sentiment, sentiment_score FROM intents WHERE conversation_id = ?`,
  ).get(id);
  return c.json({ conversation: conv, messages, intent });
});
