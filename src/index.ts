import { Hono } from "hono";
import { api } from "./api/routes";
import { env } from "./lib/env";
import { createLogger } from "./lib/logger";
import { getDb } from "./db/client";

const log = createLogger("server");
const app = new Hono();

// Touch the DB at boot so migrations run before any request.
getDb();

app.use("*", async (c, next) => {
  const start = Date.now();
  await next();
  log.info(`${c.req.method} ${c.req.path} ${c.res.status} (${Date.now() - start}ms)`);
});

app.route("/api", api);

app.get("/", (c) =>
  c.json({
    name: "agnost-sentiment-engine",
    version: "0.1.0",
    docs: {
      health: "GET /api/health",
      stats: "GET /api/stats",
      ingest: "POST /api/conversations  (body: ConversationInput | ConversationInput[])",
      run_pipeline: "POST /api/pipeline/run",
      insights: "GET /api/insights?run_id=...",
      cluster: "GET /api/clusters/:id",
      conversation: "GET /api/conversations/:id",
    },
  }),
);

export default {
  port: env.PORT,
  fetch: app.fetch,
};

log.info(`agnost engine listening on http://localhost:${env.PORT}`);
