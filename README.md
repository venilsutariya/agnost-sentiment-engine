# Agnost Sentiment Engine

A topic-clustering & sentiment-insights engine for conversational AI agents. Given a pile of user↔agent conversations, it surfaces PM-grade insights like:

> *"18% of users requested a refund this month, most citing surprise annual auto-renewal. Consider an in-product renewal warning."*

Built for the Agnost AI take-home (Track A). The interesting part is in [`REASONING.md`](./REASONING.md) — that's the actual deliverable.

---

## Quickstart

```bash
# 1. Install
bun install
cp .env.example .env
#    then edit .env and set OPENAI_API_KEY

# 2. Seed: generate ~130 synthetic conversations, then run the full pipeline
bun run seed

# 3. Start the API
bun start

# 4. See the insights
curl http://localhost:3000/api/insights | jq
```

The seed step takes ~3-5 minutes (mostly OpenAI calls) and costs roughly $0.05 in API usage on `gpt-4o-mini` + `text-embedding-3-small`.

---

## What it does

```
Conversations ──► [LLM: intent + sentiment] ──► Embeddings ──► [Density clustering] ──► [LLM: cluster labeling] ──► PM Insights
```

1. **Ingest** conversations (user/assistant message arrays) into SQLite.
2. **Stage-1 LLM** extracts a canonical intent label, sentiment (-1..1), and tags (complaint / feature-request / question) per conversation.
3. **Embed** the intent (label + summary) with `text-embedding-3-small`.
4. **Cluster** embeddings with a density-based algorithm (cosine similarity + minimum cluster size). Small/orphan intents become noise.
5. **Stage-2 LLM** turns each cluster's stats + exemplars into a 1-2 sentence PM insight with priority and supporting evidence.

See [`REASONING.md`](./REASONING.md) for the *why* behind every choice.

---

## API

| Method | Path | What |
|---|---|---|
| `GET`  | `/api/health` | liveness |
| `GET`  | `/api/stats`  | row counts across all tables |
| `POST` | `/api/conversations` | ingest one or many `ConversationInput` |
| `POST` | `/api/pipeline/run`  | run the full pipeline over newly-ingested data |
| `POST` | `/api/pipeline/intent` \| `/embed` \| `/cluster` \| `/label` | run individual stages |
| `GET`  | `/api/insights?run_id=` | list clusters + insights for a run (defaults to latest) |
| `GET`  | `/api/clusters/:id` | one cluster with member conversations |
| `GET`  | `/api/conversations/:id` | a conversation + its extracted intent |

### Ingest schema

```jsonc
{
  "id": "conv-123",
  "source": "support-chat",
  "user_id": "u-42",          // optional
  "agent_id": "support-bot",  // optional
  "started_at": "2026-05-21T10:00:00Z",  // optional
  "metadata": { "channel": "web" },       // optional
  "messages": [
    { "role": "user",      "content": "Hey, I was charged for a renewal..." },
    { "role": "assistant", "content": "I'm sorry to hear that..." }
  ]
}
```

POST a single object or an array to `/api/conversations`. The endpoint is idempotent on `id`.

### Example response (actual output from the seed dataset)

`GET /api/insights` returns 14 clusters from 130 conversations (13 are 100% pure single-archetype, one defensible merge). Here's the top cluster:

```jsonc
{
  "run": {
    "id": 2,
    "algorithm": "density-cosine-v1",
    "min_similarity": 0.75,
    "min_size": 3,
    "total_conversations": 130,
    "total_clusters": 14,
    "noise_count": 7
  },
  "clusters": [
    {
      "id": 11,
      "size": 24,
      "share_pct": 18.5,
      "avg_sentiment_score": -0.49,
      "negative_share": 0.88,
      "label": "Broken Integration Issues",
      "description": "Users report that the Acme AI agent stopped posting to Slack after a recent workspace update.",
      "pm_insight": "88% of users are reporting broken integrations with the Acme AI agent after a Slack update, leading to confusion and frustration. Consider investigating the integration compatibility with recent Slack changes to resolve these issues.",
      "priority": "high",
      "evidence": [
        "The user is experiencing issues with their Acme AI agent not sending messages after a Slack update.",
        "The user is frustrated that the Acme AI agent stopped posting messages after a Slack update.",
        "The user reported an issue with the Acme AI agent generating a nonexistent order number.",
        "..."
      ]
    },
    { "label": "Refund Requests",          "size": 17, "priority": "high",   "pm_insight": "100% of users are requesting refunds due to unexpected auto-renewal charges..." },
    { "label": "Slow Export Issues",        "size": 12, "priority": "high",   "pm_insight": "100% of users are frustrated with slow export times for large datasets..." },
    { "label": "Bulk-Edit Feature Requests","size": 11, "priority": "high",   "pm_insight": "..." },
    { "label": "Pricing Tier Clarity",      "size":  9, "priority": "medium", "pm_insight": "..." },
    { "label": "Dark Mode Requests",        "size":  8, "priority": "high",   "pm_insight": "..." },
    { "label": "Multi-Agent Workflow Setup","size":  8, "priority": "medium", "pm_insight": "..." }
    // ... 7 more
  ]
}
```

---

## Layout

```
src/
├── api/routes.ts          REST endpoints (Hono)
├── data/synthetic.ts      LLM-generated conversation dataset
├── db/
│   ├── client.ts          SQLite (bun:sqlite) connection + migrations
│   └── schema.sql         tables
├── lib/
│   ├── env.ts             Zod-validated config
│   ├── logger.ts          structured logging
│   ├── openai.ts          OpenAI client + retry + bounded parallelism
│   └── vector.ts          cosine / l2-normalize / centroid
├── pipeline/
│   ├── ingest.ts          conversation upsert
│   ├── intent.ts          Stage-1: extract intent + sentiment
│   ├── embed.ts           batch embeddings
│   ├── cluster.ts         density-based clustering
│   ├── insights.ts        Stage-2: cluster → PM insight
│   └── types.ts           shared Zod schemas
└── index.ts               server entry

scripts/
├── seed.ts                end-to-end demo run on synthetic data
├── run-pipeline.ts        re-run the pipeline (no synth generation)
└── reset.ts               wipe the SQLite file
```

---

## Configuration (`.env`)

| Var | Default | What |
|---|---|---|
| `OPENAI_API_KEY` | — | **required** |
| `OPENAI_CHAT_MODEL` | `gpt-4o-mini` | model for intent extraction + cluster labeling |
| `OPENAI_EMBED_MODEL` | `text-embedding-3-small` | embedding model (1536-dim) |
| `DB_PATH` | `./data/agnost.db` | SQLite file location |
| `PORT` | `3000` | HTTP server port |
| `CLUSTER_MIN_SIMILARITY` | `0.62` | cosine threshold for the ε-neighborhood graph |
| `CLUSTER_MIN_SIZE` | `3` | minimum members for a cluster (smaller = noise) |

---

## Costs (rough, for the default seed dataset)

| Stage | Calls | Approx cost |
|---|---|---|
| Synthetic generation | ~130 chat completions | ~$0.03 |
| Intent extraction | ~130 chat completions | ~$0.015 |
| Embeddings | 1-3 batch calls | <$0.001 |
| Cluster labeling | ~10-15 chat completions | ~$0.005 |
| **Total** | | **~$0.05** |

Production cost analysis is in `REASONING.md`.
