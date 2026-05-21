-- Agnost sentiment engine schema
-- Conversations are the unit of analysis. Each has many messages.
-- After intent extraction, each conversation gets one intent row.
-- Embeddings are stored as raw float32 BLOBs for compactness.
-- Clusters are derived from intent embeddings.

PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS conversations (
  id TEXT PRIMARY KEY,
  source TEXT NOT NULL,                  -- e.g. 'synthetic', 'production', 'support-chat'
  user_id TEXT,
  agent_id TEXT,
  started_at TEXT NOT NULL,              -- ISO timestamp
  metadata_json TEXT,                    -- arbitrary JSON
  created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS messages (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
  role TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'system', 'tool')),
  content TEXT NOT NULL,
  turn_index INTEGER NOT NULL,
  created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_messages_conv ON messages(conversation_id, turn_index);

-- One row per conversation after Stage-1 LLM extraction.
CREATE TABLE IF NOT EXISTS intents (
  conversation_id TEXT PRIMARY KEY REFERENCES conversations(id) ON DELETE CASCADE,
  summary TEXT NOT NULL,                 -- short third-person summary of what user wanted
  intent_label TEXT NOT NULL,            -- short canonical phrase (e.g. "request refund")
  sentiment TEXT NOT NULL CHECK (sentiment IN ('positive', 'neutral', 'negative', 'mixed')),
  sentiment_score REAL NOT NULL,         -- -1..1
  is_feature_request INTEGER NOT NULL DEFAULT 0,
  is_complaint INTEGER NOT NULL DEFAULT 0,
  is_question INTEGER NOT NULL DEFAULT 0,
  entities_json TEXT,                    -- extracted entities (products, features, etc.)
  raw_json TEXT NOT NULL,                -- full LLM response for auditability
  embedding BLOB,                        -- Float32Array of intent_label + summary
  embedding_dim INTEGER,
  model TEXT NOT NULL,
  created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_intents_sentiment ON intents(sentiment);
CREATE INDEX IF NOT EXISTS idx_intents_label ON intents(intent_label);

-- A clustering run. Lets us re-cluster as new data arrives without losing history.
CREATE TABLE IF NOT EXISTS cluster_runs (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  algorithm TEXT NOT NULL,               -- e.g. 'density-cosine-v1'
  min_similarity REAL NOT NULL,
  min_size INTEGER NOT NULL,
  total_conversations INTEGER NOT NULL,
  total_clusters INTEGER NOT NULL,
  noise_count INTEGER NOT NULL,
  created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS clusters (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  run_id INTEGER NOT NULL REFERENCES cluster_runs(id) ON DELETE CASCADE,
  size INTEGER NOT NULL,
  avg_sentiment_score REAL NOT NULL,
  negative_share REAL NOT NULL,          -- 0..1, fraction of negative-sentiment members
  feature_request_share REAL NOT NULL,
  complaint_share REAL NOT NULL,
  centroid BLOB NOT NULL,                -- Float32Array centroid (l2-normalized)
  centroid_dim INTEGER NOT NULL,
  -- Filled in after Stage-2 LLM labeling:
  label TEXT,                            -- short topic name
  description TEXT,                      -- 1-2 sentence explanation
  pm_insight TEXT,                       -- the headline insight for product team
  evidence_json TEXT,                    -- representative quotes
  priority TEXT CHECK (priority IN ('high', 'medium', 'low')),
  created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_clusters_run ON clusters(run_id);
CREATE INDEX IF NOT EXISTS idx_clusters_size ON clusters(size DESC);

CREATE TABLE IF NOT EXISTS cluster_members (
  cluster_id INTEGER NOT NULL REFERENCES clusters(id) ON DELETE CASCADE,
  conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
  distance_to_centroid REAL NOT NULL,   -- 1 - cosine_sim (lower = closer)
  is_exemplar INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (cluster_id, conversation_id)
);
CREATE INDEX IF NOT EXISTS idx_members_conv ON cluster_members(conversation_id);
