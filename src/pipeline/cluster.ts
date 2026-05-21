import { getDb } from "../db/client";
import { env } from "../lib/env";
import { createLogger } from "../lib/logger";
import { bufferToFloats, centroid, dot, floatsToBuffer } from "../lib/vector";

const log = createLogger("cluster");

/**
 * Density-based clustering on l2-normalized intent embeddings.
 *
 * Approach (a simplified, BERTopic-inspired variant):
 *   1. Build an ε-neighborhood graph using cosine similarity (= dot product on
 *      pre-normalized vectors). Two points are neighbors iff sim >= minSimilarity.
 *   2. Identify "core" points: those with >= minSize neighbors (including self).
 *   3. Run BFS over core points to form connected components; each component is
 *      a cluster. Non-core points within ε of a core point are absorbed into the
 *      cluster of that core (border points). Everything else is noise.
 *   4. Compute per-cluster centroid (l2-normalized mean) for downstream labeling.
 *
 * Why not pure DBSCAN / HDBSCAN?
 *   - HDBSCAN's hierarchical mutual-reachability tree is overkill for the
 *     scales we care about in a weekend demo (<= ~10k intents), and there's
 *     no battle-tested JS port. This algorithm captures HDBSCAN's "density-
 *     connected" intuition with O(N^2) similarity computation, which is fine
 *     up to ~50k points in-process. Beyond that, swap in pgvector + ANN.
 *   - It's deterministic given the inputs — important for explaining results
 *     to a PM ("why did this conversation land in cluster 7?").
 */
export interface ClusterOptions {
  minSimilarity?: number;
  minSize?: number;
  algorithmTag?: string;
}

interface IntentRow {
  conversation_id: string;
  embedding: Buffer;
  sentiment_score: number;
  is_feature_request: number;
  is_complaint: number;
}

interface ClusterResult {
  runId: number;
  clusters: number;
  noise: number;
}

export async function runClustering(opts: ClusterOptions = {}): Promise<ClusterResult> {
  const db = getDb();
  const minSimilarity = opts.minSimilarity ?? env.CLUSTER_MIN_SIMILARITY;
  const minSize = opts.minSize ?? env.CLUSTER_MIN_SIZE;
  const algorithmTag = opts.algorithmTag ?? "density-cosine-v1";

  const rows = db
    .query<IntentRow, []>(
      `SELECT conversation_id, embedding, sentiment_score, is_feature_request, is_complaint
         FROM intents
        WHERE embedding IS NOT NULL`,
    )
    .all();

  if (rows.length === 0) {
    throw new Error("clustering: no embedded intents found. Run embedding stage first.");
  }
  const n = rows.length;
  log.info(`clustering ${n} intents (minSim=${minSimilarity}, minSize=${minSize})`);

  const vectors: Float32Array[] = rows.map((r) => bufferToFloats(r.embedding));

  // Step 1: similarity matrix + neighbor lists (upper-triangular to save work).
  const neighbors: number[][] = Array.from({ length: n }, () => []);
  for (let i = 0; i < n; i++) {
    neighbors[i]!.push(i); // include self
    for (let j = i + 1; j < n; j++) {
      const sim = dot(vectors[i]!, vectors[j]!);
      if (sim >= minSimilarity) {
        neighbors[i]!.push(j);
        neighbors[j]!.push(i);
      }
    }
  }

  // Step 2: identify core points.
  const isCore = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    if (neighbors[i]!.length >= minSize) isCore[i] = 1;
  }

  // Step 3: BFS over core points to form clusters, absorbing border points.
  const labels = new Int32Array(n).fill(-1);
  let nextCluster = 0;
  for (let i = 0; i < n; i++) {
    if (labels[i] !== -1 || !isCore[i]) continue;
    const cid = nextCluster++;
    const queue: number[] = [i];
    labels[i] = cid;
    while (queue.length > 0) {
      const u = queue.shift()!;
      for (const v of neighbors[u]!) {
        if (labels[v] !== -1) continue;
        labels[v] = cid;
        if (isCore[v]) queue.push(v); // only expand through core points
      }
    }
  }

  // Group members per cluster.
  const groups = new Map<number, number[]>();
  let noise = 0;
  for (let i = 0; i < n; i++) {
    const lbl = labels[i]!;
    if (lbl === -1) {
      noise++;
      continue;
    }
    let arr = groups.get(lbl);
    if (!arr) {
      arr = [];
      groups.set(lbl, arr);
    }
    arr.push(i);
  }

  // Filter out tiny clusters (shouldn't happen given minSize, but defensive).
  for (const [cid, members] of groups) {
    if (members.length < minSize) {
      for (const idx of members) labels[idx] = -1;
      groups.delete(cid);
      noise += members.length;
    }
  }

  log.info(`formed ${groups.size} clusters, ${noise} noise points`);

  // Persist run + clusters + members.
  const runInsert = db.prepare(`
    INSERT INTO cluster_runs (algorithm, min_similarity, min_size, total_conversations, total_clusters, noise_count)
    VALUES (?, ?, ?, ?, ?, ?)
  `);
  const runResult = runInsert.run(algorithmTag, minSimilarity, minSize, n, groups.size, noise);
  const runId = Number(runResult.lastInsertRowid);

  const clusterInsert = db.prepare(`
    INSERT INTO clusters (run_id, size, avg_sentiment_score, negative_share, feature_request_share, complaint_share, centroid, centroid_dim)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
  `);
  const memberInsert = db.prepare(`
    INSERT INTO cluster_members (cluster_id, conversation_id, distance_to_centroid, is_exemplar)
    VALUES (?, ?, ?, ?)
  `);

  const tx = db.transaction(() => {
    for (const [_localId, members] of groups) {
      const memberVectors = members.map((m) => vectors[m]!);
      const c = centroid(memberVectors);

      let sumSent = 0;
      let negCount = 0;
      let frCount = 0;
      let cmplCount = 0;
      for (const m of members) {
        const r = rows[m]!;
        sumSent += r.sentiment_score;
        if (r.sentiment_score < -0.15) negCount++;
        if (r.is_feature_request) frCount++;
        if (r.is_complaint) cmplCount++;
      }
      const avgSent = sumSent / members.length;
      const negShare = negCount / members.length;
      const frShare = frCount / members.length;
      const cmplShare = cmplCount / members.length;

      const clusterRes = clusterInsert.run(
        runId,
        members.length,
        avgSent,
        negShare,
        frShare,
        cmplShare,
        floatsToBuffer(c),
        c.length,
      );
      const clusterId = Number(clusterRes.lastInsertRowid);

      // distances + exemplar selection (closest 3 to centroid)
      const ranked = members
        .map((m) => {
          const sim = dot(vectors[m]!, c);
          return { idx: m, distance: 1 - sim };
        })
        .sort((a, b) => a.distance - b.distance);

      const exemplars = new Set(ranked.slice(0, Math.min(3, ranked.length)).map((r) => r.idx));
      for (const r of ranked) {
        memberInsert.run(
          clusterId,
          rows[r.idx]!.conversation_id,
          r.distance,
          exemplars.has(r.idx) ? 1 : 0,
        );
      }
    }
  });
  tx();

  return { runId, clusters: groups.size, noise };
}
