import { openai, withRetry, pmap } from "../lib/openai";
import { env } from "../lib/env";
import { createLogger } from "../lib/logger";
import { z } from "zod";
import type { ConversationInput, Message } from "../pipeline/types";

const log = createLogger("synthetic");

/**
 * Generates conversations grouped around archetypes. Multiple conversations per
 * archetype = ground truth clusters we expect the engine to recover. We seed
 * variety with random tone/persona modifiers so embeddings have natural spread.
 *
 * Archetypes are crafted to resemble what a real SaaS-with-AI-agent product
 * (think: a copilot, a customer-support agent, an internal RAG bot) would see:
 *   - billing/refunds, broken integrations, feature requests, performance, etc.
 */

interface Archetype {
  id: string;
  description: string;     // brief topic guidance
  intent: string;          // canonical intent label, mostly for our own sanity
  sentiment: "positive" | "neutral" | "negative" | "mixed";
  is_feature_request?: boolean;
  is_complaint?: boolean;
  is_question?: boolean;
  count: number;           // how many to generate
}

const ARCHETYPES: Archetype[] = [
  { id: "refund-billing",       description: "User wants a refund for an annual plan they think was auto-renewed unfairly. Frustrated, mentions billing email or invoice.", intent: "request refund", sentiment: "negative", is_complaint: true, count: 18 },
  { id: "slack-integration-broken", description: "User's Slack integration stopped posting messages from the agent after the latest Slack workspace update. Confused, wants help.", intent: "report broken slack integration", sentiment: "negative", is_complaint: true, count: 14 },
  { id: "slow-export",          description: "User reports CSV export takes >2 minutes or times out for large datasets. Frustrated, asks if it's a known issue.", intent: "report slow export", sentiment: "negative", is_complaint: true, count: 12 },
  { id: "feature-bulk-edit",    description: "User requests a bulk-edit feature so they can update many records at once. Polite, gives use case.", intent: "request bulk edit feature", sentiment: "neutral", is_feature_request: true, count: 11 },
  { id: "feature-dark-mode",    description: "User asks if the dashboard has a dark mode or when one is coming. Mild.", intent: "request dark mode", sentiment: "neutral", is_feature_request: true, count: 8 },
  { id: "feature-api-webhooks", description: "User wants outbound webhooks so they can pipe agent events into their own systems.", intent: "request webhook support", sentiment: "neutral", is_feature_request: true, count: 9 },
  { id: "pricing-tiers",        description: "User is asking how the pricing tiers differ, specifically whether team seats include the analytics module.", intent: "ask about pricing tiers", sentiment: "neutral", is_question: true, count: 9 },
  { id: "how-to-multi-agent",   description: "User asks how to set up a multi-agent workflow (router + specialist agents). Curious, building something.", intent: "ask how to set up multi-agent workflow", sentiment: "neutral", is_question: true, count: 8 },
  { id: "praise-onboarding",    description: "User says the onboarding was the smoothest they've seen for an AI tool. Happy, explicit praise.", intent: "praise onboarding flow", sentiment: "positive", count: 7 },
  { id: "praise-eval-feature",  description: "User compliments how easy it is to spin up evals and how it caught a regression.", intent: "praise eval feature", sentiment: "positive", count: 6 },
  { id: "hallucination-bug",    description: "User reports the agent hallucinated an order number that doesn't exist in their CRM data. Concerned, gives example.", intent: "report hallucination", sentiment: "negative", is_complaint: true, count: 10 },
  { id: "rate-limits",          description: "User hit rate limits during a demo and wants to know how to raise them.", intent: "ask about rate limits", sentiment: "mixed", is_question: true, count: 7 },
  { id: "off-topic-smalltalk",  description: "User chitchat: greetings, asking about the weather, jokes. Not a real product issue.", intent: "off topic", sentiment: "neutral", count: 5 },
  { id: "feature-multi-language", description: "User requests support for non-English (Spanish, Hindi, Portuguese). Has international users.", intent: "request multi-language support", sentiment: "neutral", is_feature_request: true, count: 6 },
];

const TONE_MODIFIERS = ["very polite", "slightly impatient", "terse", "rambling and apologetic", "professional and crisp", "casual with typos"];

const GenSchema = z.object({
  messages: z.array(
    z.object({
      role: z.enum(["user", "assistant"]),
      content: z.string(),
    }),
  ).min(2),
});

async function generateOneConversation(arch: Archetype, idx: number): Promise<Message[]> {
  const tone = TONE_MODIFIERS[Math.floor(Math.random() * TONE_MODIFIERS.length)];
  const turns = 3 + Math.floor(Math.random() * 3); // 3-5 turns total

  const prompt = `You are a synthetic-data generator producing one realistic chat conversation between a USER and an AI SUPPORT AGENT for a SaaS product called "Acme AI" (an AI agent platform).

Topic: ${arch.description}
User tone: ${tone}
Variant index: ${idx} (make this feel different from other variants in wording, specific details, names, error messages)
Expected turns: about ${turns} (alternating user/assistant). Conversation should feel natural and end without explicit resolution sometimes.

Output JSON with this exact shape:
{
  "messages": [
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "..."}
  ]
}

Rules:
- First message MUST be from the user.
- Last message can be from either side (it's OK for the conversation to be unresolved).
- Vary phrasings, names, error codes, specific numbers between variants — DO NOT use placeholders like [error code].
- Keep each message 1-4 sentences. No markdown formatting inside messages.
- JSON only.`;

  const resp = await withRetry(
    () =>
      openai.chat.completions.create({
        model: env.OPENAI_CHAT_MODEL,
        temperature: 0.9,
        response_format: { type: "json_object" },
        messages: [{ role: "user", content: prompt }],
      }),
    { label: `synth-${arch.id}-${idx}` },
  );
  const raw = resp.choices[0]?.message?.content ?? "";
  const parsed = GenSchema.parse(JSON.parse(raw));
  return parsed.messages.map((m) => ({ role: m.role, content: m.content }));
}

export async function generateSyntheticDataset(opts?: { concurrency?: number }): Promise<ConversationInput[]> {
  const concurrency = opts?.concurrency ?? 6;
  const tasks: { arch: Archetype; idx: number }[] = [];
  for (const arch of ARCHETYPES) {
    for (let i = 0; i < arch.count; i++) tasks.push({ arch, idx: i });
  }
  log.info(`generating ${tasks.length} conversations across ${ARCHETYPES.length} archetypes (concurrency=${concurrency})`);

  const conversations: ConversationInput[] = await pmap(tasks, concurrency, async ({ arch, idx }, taskIdx) => {
    const messages = await generateOneConversation(arch, idx);
    if (taskIdx % 10 === 0) log.info(`progress: ${taskIdx + 1}/${tasks.length}`);
    return {
      id: `synth-${arch.id}-${idx}`,
      source: "synthetic",
      user_id: `user-${arch.id}-${idx}`,
      agent_id: "acme-ai-support",
      started_at: new Date(Date.now() - Math.floor(Math.random() * 30 * 24 * 3600 * 1000)).toISOString(),
      metadata: { archetype_id: arch.id, expected_intent: arch.intent },
      messages,
    };
  });

  return conversations;
}
