import { existsSync, unlinkSync } from "node:fs";
import { resolve } from "node:path";
import { env } from "../src/lib/env";
import { createLogger } from "../src/lib/logger";

const log = createLogger("reset");
const path = resolve(env.DB_PATH);

for (const suffix of ["", "-wal", "-shm", "-journal"]) {
  const file = path + suffix;
  if (existsSync(file)) {
    unlinkSync(file);
    log.info(`deleted ${file}`);
  }
}
log.info("database reset complete");
