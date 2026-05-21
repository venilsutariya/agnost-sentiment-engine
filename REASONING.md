# REASONING.md

How I built a sentiment + topic analytics engine for conversational AI agents — and why every choice was made. This is the actual submission deliverable; the code is the proof.

---

## 1. The problem, restated

PMs running an AI agent in production drown in conversation logs. They want answers like:

- *"What are users complaining about this week?"*
- *"What features are they asking for that we don't have?"*
- *"Is sentiment trending down?"*

You can't answer those with full-text search or a sentiment classifier alone. The conversations have to be **grouped by underlying intent**, then summarized into a quantified, actionable claim. That's the system this repo builds.

---

## 2. Architecture at a glance

```
┌─────────────┐    ┌─────────────┐    ┌─────────────┐    ┌──────────────┐    ┌──────────────┐
│ Conversations│ → │  Stage-1     │ → │ Embeddings   │ → │ Density       │ → │ Stage-2      │
│ (ingest)     │    │ LLM extract  │    │ (label+      │    │ clustering    │    │ LLM label +  │
│              │    │ intent +     │    │  summary)    │    │ (cosine, min  │    │ PM insight   │
│              │    │ sentiment    │    │              │    │  similarity,  │    │              │
│              │    │              │    │              │    │  min size)    │    │              │
└─────────────┘    └─────────────┘    └─────────────┘    └──────────────┘    └──────────────┘
       │                  │                   │                   │                   │
       ▼                  ▼                   ▼                   ▼                   ▼
   conversations,     intents             intents.embedding   clusters,           clusters with
   messages           (1/conversation)    BLOB column         cluster_members     label/insight/
                                                                                  priority/
                                                                                  evidence
```

**One intent per conversation, not per message.** Each conversation collapses to a single canonical "what did the user want" signal. This is the most important design decision — see §4.

**Two LLM stages, embeddings in the middle.** Stage-1 normalizes messy multi-turn dialogues into a structured intent. Stage-2 reasons over a *cluster* of intents to produce a PM-ready insight. Embeddings + clustering live in between to group similar intents *cheaply*. See §5 for why this beats alternatives.

---

## 3. Stack choices

| Layer | Choice | Considered & rejected | Why I picked it |
|---|---|---|---|
| Runtime | **Bun** | Node, Deno | Native TS (no build step), fast cold start, built-in SQLite. The applicant constraint was "closer to JS than Python". |
| API | **Hono** | Express, Fastify, Next.js API routes | Tiny (~14kB), zero-config on Bun, clean middleware story. Express is dated; Next is overkill for a service with no UI. |
| Storage | **SQLite (bun:sqlite)** | Postgres+pgvector, Pinecone, Qdrant, in-memory JSON | Zero infra — the reviewer clones and runs. Reads/writes per pipeline run are tiny. The production migration path is well-known; see §10. |
| Vector search | **In-process cosine** | `sqlite-vec` extension, pgvector, hnswlib | At weekend scale (~130 vectors, scaling well to ~50k) brute-force cosine is faster than building/tuning an ANN index. It's also deterministic, which matters for explaining clusters to a PM. |
| Embeddings | **`text-embedding-3-small`** | `text-embedding-3-large`, Cohere v3, BGE local | 1536-dim, $0.02 / 1M tokens, MTEB-competitive. `-large` is 5× more expensive for ~3% retrieval gain. Local BGE would mean shipping a model file. |
| LLM | **`gpt-4o-mini`** | Claude Haiku, `gpt-4o`, Llama-on-vllm | Cheap, reliable JSON mode, low-latency batching. Haiku is comparable; I picked 4o-mini because OpenAI is the lowest-friction setup for a reviewer. The whole pipeline is model-agnostic — see §11. |
| Validation | **Zod** | io-ts, ArkType, hand-written | Runtime + compile-time schemas in one place. Catches malformed LLM JSON before it pollutes the DB. |

---

## 4. The most important decision: collapse each conversation to ONE intent

**Naive approach:** Embed every message → cluster messages → cluster topics emerge.

**Why I rejected it:**
- Multi-turn conversations contain greetings, clarifications, agent boilerplate, and tangents. Most messages are noise.
- A single conversation can touch 2-3 topics. A message-level cluster fragments it; the PM sees "user asked about refund" *and* "user asked about pricing" but loses the link.
- Embedding cost scales with messages, not conversations — 5-10× higher.
- Sentiment per message is misleading. A user can be frustrated *across* a 10-turn back-and-forth where each individual message looks neutral.

**What I do instead:** Stage-1 LLM reads the whole conversation and emits *one* row of structured signal:

```ts
{
  summary: "User disputes annual auto-renewal charge and asks for a refund.",
  intent_label: "request refund",         // canonical, reusable across users
  sentiment: "negative",
  sentiment_score: -0.7,
  is_complaint: true, is_feature_request: false, is_question: false,
  entities: ["annual plan", "auto-renewal", "invoice"],
}
```

The **`intent_label` is the cluster fingerprint**, and it's explicitly canonicalized in the prompt: *"Two users complaining about slow exports must both yield `report slow export`."* This pre-aligns semantics before embeddings even run, which makes clustering far more separable than embedding raw text would be.

This is the same trick BERTopic uses with c-TF-IDF — give the clusterer pre-distilled topic representations rather than raw documents.

---

## 5. Why clustering at all — and why this clustering

### Alternative 1: One giant LLM call ("read all 10,000 convos, list the topics")

- Doesn't scale: context window blows at low-thousands of conversations.
- Non-deterministic. Re-running gives different topics.
- No way to attribute a new conversation to an existing topic.
- Cost explodes: O(N) tokens per query.

Rejected.

### Alternative 2: Predefined taxonomy + classification

- Works only if you already know the topics. Defeats the *discovery* requirement ("hidden feature request Y").
- Catastrophic when the product evolves and new topics emerge.

Rejected as the primary mechanism. Useful as a **post-hoc** layer for the topics you *do* know about (refunds, billing, etc.) — see §10.

### Alternative 3: K-means on embeddings

- K is unknown and changes with the data. PMs aren't going to tune K every week.
- Forces every point into a cluster, including noise/off-topic chitchat → garbage clusters.
- Round shape assumption fails on linguistic data, which has elongated/irregular clusters in embedding space.

Rejected.

### Alternative 4: HDBSCAN (the "right" answer in Python)

- Doesn't require K.
- Handles noise via the "unclustered" label.
- Variable density across clusters.

**Rejected for the weekend** because:
- No production-grade JS port exists. Porting it correctly is a 1-2 week effort, not a weekend.
- HDBSCAN's hierarchical condensed tree is overkill at our scale — the marginal gain over a simpler density approach is small on <10k points.

### What I built: density-based connected-component clustering

`src/pipeline/cluster.ts`. The algorithm:

1. **L2-normalize** all embeddings. Cosine similarity = dot product. ~2× faster.
2. **ε-neighborhood graph:** points `i, j` are neighbors iff `cosine(i,j) ≥ minSimilarity` (default `0.62`).
3. **Core points:** any point with ≥ `minSize` neighbors (including itself).
4. **BFS over core points** to form connected components; non-core "border" points are pulled into the cluster of whichever core they neighbor. Everything else = noise.
5. **Centroid + exemplars:** per-cluster centroid is the L2-normalized mean. The 3 closest members to the centroid are flagged as `is_exemplar` and used as Stage-2 prompts.

This is essentially DBSCAN restricted to cosine space, with the BERTopic-style "use distilled topic text instead of raw documents" front end.

**Why this works well here:**
- **Captures HDBSCAN's good ideas** (density, noise label) without the implementation cost.
- **Deterministic.** A PM asking "why did this conversation land in cluster 7?" gets a real answer.
- **Two knobs, both interpretable.** `minSimilarity` controls cluster *purity*; `minSize` controls minimum-evidence-to-care.
- **O(N²) is fine here.** 130 conversations = ~17k similarity computations, runs in <10ms. At 50k conversations that's 1.25B comparisons — still under a second on commodity hardware. Beyond that, we swap in HNSW / pgvector (see §10).

### Tuning intuition

The defaults (`minSimilarity=0.75`, `minSize=3`) were tuned against the synthetic dataset and OpenAI's `text-embedding-3-small`. Both are exposed as env vars. In production you tune them once per embedding-model + domain.

Higher `minSimilarity` → tighter, purer clusters, more noise. Lower → bigger but messier clusters.

**Empirical result on the seed dataset** (130 conversations across 14 archetypes):

| `minSimilarity` | Clusters formed | Noise | Outcome |
|---|---|---|---|
| `0.62` | 5 | 1 | DBSCAN-style chaining: one giant cluster absorbed broken-integration + slow-export + hallucination + webhooks + pricing + multi-language. PM-useless. |
| **`0.75`** | **14** | **7** | **Matches ground truth.** 13/14 clusters are pure single-archetype; the 1 merge is hallucination + broken-integration, which is semantically defensible ("agent broke" cluster). |
| `0.85` | 17 | 12 | Over-splits the webhooks archetype into 3 sub-clusters; more noise. Useful if you want sub-topic granularity. |

This is exactly the tuning loop a PM would run once per embedding model. Cosine cutoffs are not free parameters — they're a function of your embedder.

---

## 6. Why two LLM stages instead of one

Stage-1 turns each conversation into structured intent. Stage-2 turns a cluster into a PM insight. Why not collapse to one?

**Because the two stages reason over different units.**

- Stage-1 is **per-conversation**: needs the full dialogue but only a fast/cheap model. Same prompt, every time. Highly cacheable. Output is small structured JSON.
- Stage-2 is **per-cluster**: needs cluster statistics + a handful of *exemplar* intents (not full conversations). Output is qualitative (a PM-ready paragraph + priority + evidence).

If you combined them, you'd:
1. Pay full conversation tokens at clustering time (10-100× more expensive).
2. Lose the ability to re-cluster cheaply when you tune thresholds — every re-cluster would re-invoke an LLM over thousands of conversations.
3. Lose the structured intent table, which is independently useful for filtering, trending, and downstream classification.

**Separating Stage-1 from Stage-2 is what makes the system cheap to operate.**

---

## 7. The PM insight prompt (Stage-2)

The Stage-2 prompt is the difference between "we have clusters" and "we have insights". It enforces:

- A **quantitative claim** ("13.8% of users… with 83% expressing frustration").
- A **specific behavior** instead of "users are unhappy" — the prompt explicitly bans vague language.
- A **priority** derived from rules embedded in the prompt: `high` if negative_share > 50%, or share > 10%, or feature_request_share > 50%.
- **3-5 evidence quotes** synthesized from the cluster members' intents — gives the PM something to read and verify.

This is where most "AI clustering" demos fail: they produce a list of clusters and stop. The PM has to do the synthesis. Here the LLM does it, conditioned on cluster statistics it didn't have to compute itself.

---

## 8. Synthetic dataset design

The seed generates ~130 conversations across 14 archetypes (`src/data/synthetic.ts`). Archetypes are designed so the **ground truth is known**: we should see ~14 clusters, with refund/integration/feature-request clusters dominating.

Why this matters for evaluation:
- I know which conversations *should* group together → I can eyeball cluster quality.
- I know which should be noise (off-topic small talk).
- I can verify Stage-2 produces the right priority (refunds should be `high`, dark-mode should be `medium`).

Tone modifiers (polite / terse / rambling / casual) and per-variant randomization stop the LLM from generating near-duplicate conversations, which would collapse to a single embedding cluster and not stress-test the system.

---

## 9. Database schema rationale

| Table | Why |
|---|---|
| `conversations`, `messages` | Source of truth. Append-only. |
| `intents` | One row per conversation. Holds embedding as a BLOB (raw `Float32Array`). Has `raw_json` for audit. |
| `cluster_runs` | Each clustering invocation gets a row. We never delete old runs — comparing runs over time is how PMs notice "this cluster grew 3× this week." |
| `clusters` | Cluster metadata + centroid + Stage-2 output. Centroid is stored so new conversations can be assigned without re-clustering. |
| `cluster_members` | Many-to-many between clusters and conversations. Stores `distance_to_centroid` for ranking and `is_exemplar` for Stage-2 prompts. |

**Storing the centroid is the killer feature.** When a new conversation comes in, we extract intent → embed → check cosine similarity against every cluster centroid → assign to closest cluster (above threshold) without rerunning the whole pipeline. *Re-cluster on a schedule*, not per-message.

**Embeddings as BLOB, not JSON.** A 1536-dim `Float32` is 6 KB raw vs ~30 KB as JSON. Over 100k intents that's the difference between a 600 MB and a 3 GB database.

---

## 10. Production architecture (what I'd do with a month, not a weekend)

The skeleton stays. The components scale.

```
   Agent SDKs (Vercel AI / OpenAI / Mastra)
                  │  (OpenTelemetry — Agnost's actual ingest path)
                  ▼
        ┌──────────────────────┐
        │ Ingest workers        │  ← Kafka/SQS for back-pressure
        └──────────────────────┘
                  │
                  ▼
        ┌──────────────────────┐
        │ Postgres (canonical)  │
        │  + conversations      │
        │  + messages           │
        │  + intents            │
        │  + pgvector(embedding)│
        └──────────────────────┘
                  │
        ┌─────────┴────────────┐
        ▼                       ▼
  Intent worker pool       Clustering job (scheduled, hourly)
  (LLM, batched,            ├─ ANN candidate selection (HNSW / pgvector ivfflat)
   idempotent on            ├─ Density refinement on top-K neighbors
   conversation.id)         └─ Persist new run; assign-new-conv path uses
                               centroid similarity (no re-cluster needed)
```

### Concrete changes

| Concern | Weekend | Production |
|---|---|---|
| Storage | SQLite | Postgres + pgvector. Same schema, +`vector(1536)` column type. |
| Vector search | brute force | pgvector `ivfflat` or HNSW index. Centroids stay small (one per cluster). |
| Re-clustering | full re-cluster on every run | Hourly batch re-cluster on the trailing 30 days. New conversations meanwhile attach to the nearest existing centroid in real time. |
| Concurrency | in-process `pmap` | Kafka topic per stage. Each stage = stateless worker pool. Idempotency keys = `conversation_id`. |
| LLM costs | best-effort | (a) Prompt caching for Stage-1's system prompt. (b) Batched Stage-1 — concat 5-10 conversations per call when context allows. (c) Cluster labeling runs hourly, not per-conversation. |
| Drift | none | Track embedding centroids per run. If a cluster centroid drifts by > X cosine in 7 days, flag it for re-labeling. |
| Eval | manual eyeball | Hold-out set with human-labeled gold intents. Track Stage-1 accuracy week-over-week. Trigger model swap if accuracy drops. |
| New-topic detection | n/a | When > 10 noise points share high mutual similarity for 2+ days, surface as "candidate new topic" before next re-cluster. |
| Multi-tenant | n/a | Tenant ID on every table + RLS in Postgres. Embeddings are tenant-scoped (cross-tenant clusters would be a privacy leak). |
| Observability | console logs | OpenTelemetry spans per stage. Histograms on stage latency + LLM cost per tenant. |

### Things I'd add in week 2-3

- **Trend deltas**: "Refund cluster grew 41% vs last week" — straight join across `cluster_runs`.
- **Topic taxonomy ingestion**: PMs can declare known topics (`"refunds"`, `"pricing"`) with example intents; the engine seeds these as fixed clusters and only emerges *new* clusters around unmapped intents.
- **Conversation-level outlier flag**: a conversation embedding far from *any* centroid is potentially a novel issue. Surface to support team in real time.
- **Sentiment over time per cluster**: not just current sentiment, but its trajectory. "Slow Export complaints' sentiment dropped from -0.4 to -0.7 over 2 weeks" → escalate.
- **Active learning loop**: when a PM merges or splits clusters in the UI, that feedback becomes training data for a re-ranker that sits on top of cosine similarity.
- **Replace single-conv embedding with weighted multi-intent**: for long conversations with multiple intents, emit multiple intent rows. The schema already supports it (`intents.conversation_id` is a PK, but we'd relax it to a FK + add `intent_index`).

---

## 11. Things I deliberately did NOT build

- **A frontend.** The deliverable is the engine + insights API. A dashboard is a few hours of React work after the API exists — easy to add but doesn't show reasoning. The API output is structured to drop straight into a table UI.
- **Streaming ingest from agent SDKs.** That's Track B's domain. The ingest API here is the *receive* side that a Track-B integration layer would call.
- **Per-message granularity.** §4 explains why.
- **Authentication / multi-tenant.** Out of scope for a weekend demo. Schema is single-tenant; §10 covers what changes.
- **A vector database service (Pinecone/Qdrant).** Overkill for 130 vectors and would mean a reviewer signing up for an account. Local-first wins for the demo; pgvector is the production path.
- **HDBSCAN/UMAP in JS.** §5 explains. The current algorithm is good enough until the dataset is in the 10s-of-thousands.

---

## 12. Known limitations / what to push back on

- **Embedding model is monolingual-biased.** `text-embedding-3-small` handles multilingual reasonably but if you're heavy in non-English markets, switch to Cohere `embed-multilingual-v3.0` or BGE-M3. The clustering algorithm doesn't change.
- **`minSimilarity` is global.** Real clusters have variable density. The synthetic dataset doesn't expose this, but in prod you'd want HDBSCAN's mutual-reachability concept. Tracked under §10.
- **LLM determinism is best-effort.** `temperature=0` doesn't fully guarantee identical Stage-1 outputs across runs. Mitigation: keep `intents.raw_json` for auditability; if Stage-1 output materially changes a cluster, that's surfaced via `cluster_runs` comparison.
- **No live evaluation.** No held-out ground-truth set. The system "looks good" on synthetic data because I designed the archetypes; on real data it needs gold labels.
- **Cost at extreme scale.** 1M conversations/month at Stage-1 = ~$150 in LLM costs. Not catastrophic, but if you cared, you'd train a small distilled classifier from Stage-1 outputs and only fall back to the LLM for low-confidence cases.

---

## 13. TL;DR of every choice

| Choice | Why |
|---|---|
| Bun + TS + Hono | Closest-to-JS modern stack, near-zero setup |
| SQLite | Reviewer can run with one command |
| LLM-first intent extraction, then embed *the intent* | Aligns semantics before clustering — better separability than embedding raw conversations |
| One intent per conversation | Captures full-dialogue signal; avoids fragmenting clusters across turns |
| Density clustering (not K-means, not full HDBSCAN) | No K to tune, handles noise, deterministic, runs in JS in <1s on 50k points |
| Two LLM stages | Stage-1 is per-conversation (cacheable), Stage-2 is per-cluster (rare) → cost-efficient |
| Centroid stored per cluster | New conversations attach to existing clusters without re-running everything |
| Brute-force cosine | Faster than ANN at this scale; deterministic |
| pgvector as the migration path | Same SQL surface, drop-in vector type, real ANN |
| Prompts enforce *quantitative*, *specific* insights | The whole point is PM-actionable output, not topic lists |

The full pipeline runs end-to-end in ~3-5 minutes on the seed dataset for ~$0.05. Hit `bun run seed && bun start && curl localhost:3000/api/insights` and read the output — that's the demo.
