/**
 * Re-runs the pipeline over already-ingested conversations.
 * Useful after ingesting via the API but before clustering.
 */
import { runIntentExtraction } from "../src/pipeline/intent";
import { runEmbedding } from "../src/pipeline/embed";
import { runClustering } from "../src/pipeline/cluster";
import { runInsightGeneration } from "../src/pipeline/insights";
import { createLogger } from "../src/lib/logger";

const log = createLogger("pipeline");

async function main() {
  log.info("intent extraction");
  log.info(JSON.stringify(await runIntentExtraction({ onlyMissing: true })));
  log.info("embeddings");
  log.info(JSON.stringify(await runEmbedding()));
  log.info("clustering");
  const cluster = await runClustering();
  log.info(JSON.stringify(cluster));
  log.info("insight generation");
  log.info(JSON.stringify(await runInsightGeneration(cluster.runId)));
  log.info("pipeline complete");
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
