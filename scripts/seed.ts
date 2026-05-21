/**
 * End-to-end seed:
 *   1. Generate a synthetic conversation dataset (LLM)
 *   2. Ingest into SQLite
 *   3. Run intent extraction
 *   4. Embed intents
 *   5. Cluster
 *   6. Label clusters with PM insights
 *
 * After this finishes, hit `GET /api/insights` to see the result.
 */
import { generateSyntheticDataset } from "../src/data/synthetic";
import { ingestConversations } from "../src/pipeline/ingest";
import { runIntentExtraction } from "../src/pipeline/intent";
import { runEmbedding } from "../src/pipeline/embed";
import { runClustering } from "../src/pipeline/cluster";
import { runInsightGeneration } from "../src/pipeline/insights";
import { getDb } from "../src/db/client";
import { createLogger } from "../src/lib/logger";

const log = createLogger("seed");

async function main() {
  getDb(); // ensure schema

  log.info("STEP 1/6: generating synthetic dataset");
  const conversations = await generateSyntheticDataset();
  log.info(`generated ${conversations.length} conversations`);

  log.info("STEP 2/6: ingesting");
  const ingest = ingestConversations(conversations);
  log.info(`ingested: ${JSON.stringify(ingest)}`);

  log.info("STEP 3/6: extracting intents");
  const intent = await runIntentExtraction({ onlyMissing: true });
  log.info(`intent: ${JSON.stringify(intent)}`);

  log.info("STEP 4/6: embedding intents");
  const embed = await runEmbedding();
  log.info(`embed: ${JSON.stringify(embed)}`);

  log.info("STEP 5/6: clustering");
  const cluster = await runClustering();
  log.info(`cluster: ${JSON.stringify(cluster)}`);

  log.info("STEP 6/6: generating PM insights");
  const insights = await runInsightGeneration(cluster.runId);
  log.info(`insights: ${JSON.stringify(insights)}`);

  log.info("DONE. Start the server with `bun start` and GET /api/insights");
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
