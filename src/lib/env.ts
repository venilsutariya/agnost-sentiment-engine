import { z } from "zod";

const EnvSchema = z.object({
  OPENAI_API_KEY: z.string().min(1, "OPENAI_API_KEY is required"),
  OPENAI_CHAT_MODEL: z.string().default("gpt-4o-mini"),
  OPENAI_EMBED_MODEL: z.string().default("text-embedding-3-small"),
  DB_PATH: z.string().default("./data/agnost.db"),
  PORT: z.coerce.number().int().positive().default(3000),
  CLUSTER_MIN_SIMILARITY: z.coerce.number().min(0).max(1).default(0.75),
  CLUSTER_MIN_SIZE: z.coerce.number().int().positive().default(3),
});

export type Env = z.infer<typeof EnvSchema>;

export const env: Env = EnvSchema.parse(process.env);
