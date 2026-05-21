import { z } from "zod";

export const MessageSchema = z.object({
  role: z.enum(["user", "assistant", "system", "tool"]),
  content: z.string(),
});
export type Message = z.infer<typeof MessageSchema>;

export const ConversationInputSchema = z.object({
  id: z.string().min(1),
  source: z.string().default("api"),
  user_id: z.string().optional(),
  agent_id: z.string().optional(),
  started_at: z.string().optional(),
  metadata: z.record(z.unknown()).optional(),
  messages: z.array(MessageSchema).min(1),
});
export type ConversationInput = z.infer<typeof ConversationInputSchema>;

export const ExtractedIntentSchema = z.object({
  summary: z.string().min(1),
  intent_label: z.string().min(1),
  sentiment: z.enum(["positive", "neutral", "negative", "mixed"]),
  sentiment_score: z.number().min(-1).max(1),
  is_feature_request: z.boolean(),
  is_complaint: z.boolean(),
  is_question: z.boolean(),
  entities: z.array(z.string()).default([]),
});
export type ExtractedIntent = z.infer<typeof ExtractedIntentSchema>;

export const ClusterInsightSchema = z.object({
  label: z.string().min(1),
  description: z.string().min(1),
  pm_insight: z.string().min(1),
  priority: z.enum(["high", "medium", "low"]),
  evidence: z.array(z.string()).min(1).max(5),
});
export type ClusterInsight = z.infer<typeof ClusterInsightSchema>;
