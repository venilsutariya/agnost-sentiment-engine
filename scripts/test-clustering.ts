/**
 * Offline sanity test for the clustering algorithm — no OpenAI needed.
 * Uses a temporary on-disk SQLite file (via DB_PATH env var) so cluster.ts'
 * `getDb()` picks it up naturally.
 */
import { unlinkSync, existsSync, mkdirSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

// MUST set env before importing any module that reads env.
const tmpDb = join(tmpdir(), `agnost-cluster-test-${Date.now()}.db`);
process.env.DB_PATH = tmpDb;
process.env.OPENAI_API_KEY = process.env.OPENAI_API_KEY ?? "sk-test";

const { getDb } = await import("../src/db/client");
const { l2normalize, floatsToBuffer, dot } = await import("../src/lib/vector");
const { runClustering } = await import("../src/pipeline/cluster");

const db = getDb();

const DIM = 32;
function makeVector(seed: number[], jitter = 0.12): Float32Array {
  const v = new Float32Array(DIM);
  for (let i = 0; i < DIM; i++) v[i] = seed[i % seed.length]! + (Math.random() * 2 - 1) * jitter;
  return l2normalize(v);
}

// Three orthogonal-ish topic centers.
const refundCenter   = Array.from({ length: DIM }, (_, i) => Math.sin(i * 0.4));
const featureCenter  = Array.from({ length: DIM }, (_, i) => Math.cos(i * 0.4));
const integrationCtr = Array.from({ length: DIM }, (_, i) => Math.sin(i * 0.9 + 1.5));

const insertConv = db.prepare(`INSERT INTO conversations (id, source, started_at) VALUES (?, 'test', datetime('now'))`);
const insertIntent = db.prepare(`
  INSERT INTO intents (conversation_id, summary, intent_label, sentiment, sentiment_score, is_feature_request, is_complaint, is_question, raw_json, embedding, embedding_dim, model)
  VALUES (?, ?, ?, ?, ?, ?, ?, ?, '{}', ?, ?, 'test')
`);

let inserted = 0;
function add(label: string, prefix: string, center: number[], count: number, sentiment: string, score: number, complaint: number) {
  for (let i = 0; i < count; i++) {
    const id = `${prefix}-${i}`;
    insertConv.run(id);
    const v = makeVector(center);
    insertIntent.run(id, `synthetic ${label} ${i}`, label, sentiment, score, 0, complaint, 0, floatsToBuffer(v), DIM);
    inserted++;
  }
}

add("request refund", "refund", refundCenter, 10, "negative", -0.6, 1);
add("request feature", "feature", featureCenter, 8, "neutral", 0.0, 0);
add("report broken integration", "integration", integrationCtr, 7, "negative", -0.5, 1);

for (let i = 0; i < 4; i++) {
  const id = `noise-${i}`;
  insertConv.run(id);
  const v = l2normalize(Float32Array.from({ length: DIM }, () => Math.random() * 2 - 1));
  insertIntent.run(id, "noise " + i, "off topic", "neutral", 0, 0, 0, 0, floatsToBuffer(v), DIM);
  inserted++;
}

console.log(`inserted ${inserted} synthetic intents`);

const sample = db.query<{ conversation_id: string; embedding: Buffer }, []>(
  `SELECT conversation_id, embedding FROM intents`,
).all();
const byId = new Map(
  sample.map((r) => {
    const ab = r.embedding.buffer.slice(r.embedding.byteOffset, r.embedding.byteOffset + r.embedding.byteLength);
    return [r.conversation_id, new Float32Array(ab)] as const;
  }),
);
const simRR = dot(byId.get("refund-0")!, byId.get("refund-5")!);
const simRF = dot(byId.get("refund-0")!, byId.get("feature-0")!);
console.log(`sim(refund, refund)=${simRR.toFixed(3)}  sim(refund, feature)=${simRF.toFixed(3)}`);

const result = await runClustering({ minSimilarity: 0.7, minSize: 3 });
console.log("cluster result:", result);

const clusters = db.query<{ id: number; size: number }, []>(`SELECT id, size FROM clusters ORDER BY size DESC`).all();
for (const c of clusters) {
  const members = db.query<{ conversation_id: string }, [number]>(
    `SELECT conversation_id FROM cluster_members WHERE cluster_id = ? ORDER BY distance_to_centroid ASC`,
  ).all(c.id);
  console.log(`  cluster ${c.id} (size ${c.size}):`, members.map((m) => m.conversation_id).join(", "));
}

const expect = (cond: boolean, msg: string) => {
  if (!cond) { console.error("FAIL:", msg); cleanup(); process.exit(1); }
  console.log("PASS:", msg);
};

function cleanup() {
  try {
    db.close();
    for (const ext of ["", "-wal", "-shm"]) {
      const p = tmpDb + ext;
      if (existsSync(p)) unlinkSync(p);
    }
  } catch {}
}

expect(clusters.length === 3, `should form exactly 3 clusters, got ${clusters.length}`);
expect(result.noise >= 3 && result.noise <= 6, `should mark random noise as noise (got ${result.noise})`);
for (const c of clusters) {
  const members = db.query<{ conversation_id: string }, [number]>(
    `SELECT conversation_id FROM cluster_members WHERE cluster_id = ?`,
  ).all(c.id);
  const prefixes = new Set(members.map((m) => m.conversation_id.split("-")[0]));
  expect(prefixes.size === 1, `cluster ${c.id} is homogeneous (prefixes: ${[...prefixes].join(",")})`);
}

cleanup();
console.log("\nALL TESTS PASSED");
