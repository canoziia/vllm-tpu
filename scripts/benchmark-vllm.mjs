#!/usr/bin/env node
/**
 * Benchmark an OpenAI-compatible vLLM TPU server for Muse Glimmer 1.5.
 * Node.js 18+; no dependencies.
 *
 * Supports runtime speculative overrides via vllm_xargs without restarting vLLM:
 *   --spec-k 0                  Disable speculative decoding (pure decode baseline)
 *   --spec-k 15                 Linear DFlash2 with K=15
 *   --tree-dflash2 true|false   Toggle Tree-DFlash2 at runtime
 *   --tree-size 32              Tree node budget (including root anchor)
 */

import { mkdirSync, appendFileSync, readFileSync } from "node:fs";
import { dirname } from "node:path";
import { randomUUID } from "node:crypto";

const GLIMMER_FLOPS_PER_TOKEN = 2 * (25.16e9 + 1.345e9); // 53.01 GFLOPs/tok
const V6E_PEAK_INT8_TOPS = 1836e12;
const V6E_PEAK_BF16_TFLOPS = 918e12;

const defaults = {
  mode: "decode",
  promptFile: null,
  reasoningEffort: "none",
  chatTemplateKwargs: null,
  saveDir: null,
  baseUrl: process.env.VLLM_BASE_URL || "http://127.0.0.1:8000",
  model: process.env.VLLM_MODEL || "",
  concurrency: "1",
  inputTokens: null,
  maxTokens: null,
  specK: null,
  treeDflash2: null,
  treeSize: null,
  timeoutMs: 30 * 60 * 1000,
  seed: 20261223,
  output: "benchmark-results.jsonl",
};

function help() {
  console.log(`Usage: node scripts/benchmark-vllm.mjs [options]

  --mode decode|prefill|counting|prose|code
  --base-url URL
  --model MODEL                 Discover from /v1/models if omitted
  --concurrency LIST            e.g. 1,2,4,8,16,32
  --input-tokens N              Approx input tokens for prefill mode
  --max-tokens N                Override mode default (decode=500, prefill=1, counting=1000,
                                prose=600, code=1500)
  --spec-k N                    Per-request vllm_xargs.spec_k (0 disables spec decode)
  --tree-dflash2 true|false     Per-request vllm_xargs.tree_dflash2 toggle
  --tree-size N                 Per-request vllm_xargs.tree_size (2..64)
  --reasoning-effort LEVEL      none|low|medium|high (default none)
  --chat-template-kwargs JSON   Extra chat_template_kwargs JSON
  --save-dir DIR                Save streamed text per request
  --prompt-file PATH            Override prompt text
  --timeout-ms N                Request timeout in ms
  --seed N
  --output PATH                 JSONL output file
  --help

Environment: VLLM_API_KEY (required), VLLM_BASE_URL, VLLM_MODEL`);
}

function parseArgs(argv) {
  const c = { ...defaults };
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    const take = () => {
      if (++i >= argv.length) throw new Error(`Missing value after ${arg}`);
      return argv[i];
    };
    if (arg === "--mode") c.mode = take();
    else if (arg === "--base-url") c.baseUrl = take();
    else if (arg === "--model") c.model = take();
    else if (arg === "--concurrency") c.concurrency = take();
    else if (arg === "--input-tokens") c.inputTokens = Number(take());
    else if (arg === "--max-tokens") c.maxTokens = Number(take());
    else if (arg === "--spec-k") c.specK = Number(take());
    else if (arg === "--tree-dflash2") {
      const v = take().toLowerCase();
      if (v !== "true" && v !== "false") throw new Error("--tree-dflash2 must be true or false");
      c.treeDflash2 = v === "true";
    }
    else if (arg === "--tree-size") c.treeSize = Number(take());
    else if (arg === "--timeout-ms") c.timeoutMs = Number(take());
    else if (arg === "--seed") c.seed = Number(take());
    else if (arg === "--output") c.output = take();
    else if (arg === "--reasoning-effort") c.reasoningEffort = take();
    else if (arg === "--chat-template-kwargs") c.chatTemplateKwargs = JSON.parse(take());
    else if (arg === "--save-dir") c.saveDir = take();
    else if (arg === "--prompt-file") c.promptFile = take();
    else if (arg === "--help" || arg === "-h") { help(); process.exit(0); }
    else throw new Error(`Unknown option: ${arg}`);
  }
  if (!["decode", "prefill", "counting", "prose", "code"].includes(c.mode)) {
    throw new Error("--mode must be decode, prefill, counting, prose, or code");
  }
  c.concurrencies = String(c.concurrency).split(",").map(Number);
  if (c.concurrencies.some(n => !Number.isInteger(n) || n <= 0)) {
    throw new Error("--concurrency must contain positive integers");
  }
  const modeMax = { decode: 500, prefill: 1, counting: 1000, prose: 600, code: 1500 };
  c.maxTokens ??= modeMax[c.mode];
  if (c.inputTokens === null) c.inputTokens = c.mode === "prefill" ? 65536 : 16;
  c.baseUrl = c.baseUrl.replace(/\/+$/, "");
  c.apiKey = process.env.VLLM_API_KEY;
  if (!c.apiKey) throw new Error("VLLM_API_KEY is required");
  return c;
}

const nowMs = () => Number(process.hrtime.bigint()) / 1e6;
const mean = xs => xs.reduce((a, b) => a + b, 0) / xs.length;
const percentile = (xs, p) => {
  const s = [...xs].sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.max(0, Math.ceil(p * s.length) - 1))];
};
const round = (n, d = 3) => Number.isFinite(n) ? +n.toFixed(d) : null;

const WORDS = (
  "system kernel memory buffer thread process socket packet register cache " +
  "pointer allocate schedule interrupt virtual physical address translate " +
  "compile execute branch predict pipeline vector matrix tensor gradient " +
  "cluster network storage device driver module segment offset boundary " +
  "harbor lantern meadow copper violin orchard glacier saffron thimble walnut"
).split(" ");

function prefillPrompt(approxTokens, seed) {
  let state = seed >>> 0;
  const words = [];
  const count = Math.max(8, Math.floor(approxTokens / 1.3));
  for (let i = 0; i < count; i++) {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    words.push(WORDS[state % WORDS.length]);
  }
  return `[run ${seed}] Notes: ${words.join(" ")}\nWrite a short summary of the notes above.`;
}

const COUNTING_PROMPT =
  "Output the integers from 1 through 5000 in ascending order, separated by single spaces. " +
  "Output numbers only, without any explanation or punctuation. Begin exactly as follows:\n" +
  "1 2 3 4 5 6 7 8 9 10";
const DECODE_PROMPT = "Write a 500-word article.";
const PROSE_PROMPT =
  "写一篇约600字的散文，主题：秋日午后的旧书店。不要提前结束。";
const CODE_PROMPT =
  "用 Python 写一个完整可直接运行的程序：实现 LRU 缓存类 LRUCache(capacity)，" +
  "提供 get(key) 与 put(key, value)（容量满时淘汰最久未使用），" +
  "并在 if __name__ == '__main__': 中用 assert 写 3 个自测（get 命中/未命中、put 淘汰、更新值）。" +
  "只输出代码，不要解释。";

async function discoverModel(c) {
  if (c.model) return c.model;
  const r = await fetch(`${c.baseUrl}/v1/models`, {
    headers: { Authorization: `Bearer ${c.apiKey}` },
    signal: AbortSignal.timeout(c.timeoutMs),
  });
  if (!r.ok) throw new Error(`/v1/models returned ${r.status}: ${await r.text()}`);
  const model = (await r.json())?.data?.[0]?.id;
  if (!model) throw new Error("No model returned by /v1/models");
  return model;
}

async function oneRequest(c, model, concurrency, index) {
  const prompt = c.promptFile ? readFileSync(c.promptFile, "utf8").trim()
    : c.mode === "prefill"
    ? prefillPrompt(c.inputTokens, c.seed + concurrency * 1000 + index)
    : c.mode === "counting" ? COUNTING_PROMPT
    : c.mode === "prose" ? PROSE_PROMPT
    : c.mode === "code" ? CODE_PROMPT : DECODE_PROMPT;
  const chat = ["decode", "prose", "code"].includes(c.mode);
  const endpoint = chat ? "/v1/chat/completions" : "/v1/completions";
  const ignoreEos = c.mode !== "code";

  const vllmXargs = {};
  if (c.specK !== null) vllmXargs.spec_k = c.specK;
  if (c.treeDflash2 !== null) vllmXargs.tree_dflash2 = c.treeDflash2;
  if (c.treeSize !== null) vllmXargs.tree_size = c.treeSize;

  const body = {
    model,
    max_tokens: c.maxTokens,
    temperature: 0,
    top_p: 1,
    ignore_eos: ignoreEos,
    cache_salt: randomUUID(),
    return_token_ids: true,
    stream: true,
    stream_options: { include_usage: true },
    ...(Object.keys(vllmXargs).length ? { vllm_xargs: vllmXargs } : {}),
    ...(chat
      ? {
          messages: [{ role: "user", content: prompt }],
          ...(c.reasoningEffort && c.reasoningEffort !== "none"
            ? { reasoning_effort: c.reasoningEffort }
            : {}),
          ...(c.chatTemplateKwargs ? { chat_template_kwargs: c.chatTemplateKwargs } : {}),
        }
      : { prompt }),
  };

  const startMs = nowMs();
  const response = await fetch(`${c.baseUrl}${endpoint}`, {
    method: "POST",
    headers: { "Content-Type": "application/json", Authorization: `Bearer ${c.apiKey}` },
    body: JSON.stringify(body),
    signal: AbortSignal.timeout(c.timeoutMs),
  });
  if (!response.ok) throw new Error(`request ${index} returned ${response.status}: ${await response.text()}`);

  let buffer = "", firstMs = null, lastMs = null, usage = null, text = "", reasoning = "";
  const events = [];
  const decoder = new TextDecoder();
  const consume = raw => {
    for (const line of raw.split(/\r?\n/)) {
      if (!line.startsWith("data:")) continue;
      const data = line.slice(5).trim();
      if (!data || data === "[DONE]") continue;
      const chunk = JSON.parse(data);
      if (chunk.usage) usage = chunk.usage;
      for (const choice of chunk.choices || []) {
        const d = choice.delta || choice;
        const visible = [d.content, d.reasoning_content, d.reasoning, choice.text]
          .some(v => typeof v === "string" && v.length > 0);
        const ids = Array.isArray(choice.token_ids) ? choice.token_ids :
          Array.isArray(d.token_ids) ? d.token_ids : null;
        if (typeof d.content === "string") text += d.content;
        if (typeof d.text === "string") text += d.text;
        if (typeof d.reasoning === "string") reasoning += d.reasoning;
        if (typeof d.reasoning_content === "string") reasoning += d.reasoning_content;
        if (visible || (ids && ids.length)) {
          const t = nowMs(); firstMs ??= t; lastMs = t;
          events.push({ timestampMs: t, tokenCount: ids?.length ?? 1, exact: ids !== null });
        }
      }
    }
  };
  for await (const chunk of response.body) {
    buffer += decoder.decode(chunk, { stream: true });
    const records = buffer.split(/\r?\n\r?\n/); buffer = records.pop() || "";
    for (const record of records) consume(record);
  }
  buffer += decoder.decode(); if (buffer.trim()) consume(buffer);
  const endMs = nowMs();
  if (!usage) throw new Error(`request ${index}: missing usage`);
  if (ignoreEos && usage.completion_tokens !== c.maxTokens) {
    throw new Error(`request ${index}: completion_tokens=${usage.completion_tokens}, expected ${c.maxTokens}`);
  }
  const cached = usage.prompt_tokens_details?.cached_tokens ?? 0;
  if (cached !== 0) throw new Error(`request ${index}: cached_tokens=${cached}, expected 0`);
  if (c.saveDir) {
    mkdirSync(c.saveDir, { recursive: true });
    appendFileSync(`${c.saveDir}/${c.mode}-c${concurrency}-${index}.txt`,
      `--- visible text ---\n${text}\n--- reasoning ---\n${reasoning}\n`);
  }
  firstMs ??= endMs; lastMs ??= firstMs;
  const decodeSeconds = Math.max(0, (lastMs - firstMs) / 1000);
  return {
    id: index,
    prompt_tokens: usage.prompt_tokens,
    completion_tokens: usage.completion_tokens,
    cached_tokens: cached,
    start_ms: startMs,
    first_ms: firstMs,
    last_ms: lastMs,
    end_ms: endMs,
    ttft_s: (firstMs - startMs) / 1000,
    e2e_s: (endMs - startMs) / 1000,
    decode_s: decodeSeconds,
    decode_tok_s: decodeSeconds > 0 ? (usage.completion_tokens - 1) / decodeSeconds : null,
    step_s: decodeSeconds > 0 && events.length > 1 ? (events.length - 1) / decodeSeconds : null,
    accepted_tokens_per_step: events.length ? usage.completion_tokens / events.length : null,
    text_chars: text.length,
    reasoning_chars: reasoning.length,
    exact_token_ids: events.every(e => e.exact),
    events,
  };
}

function summarize(c, concurrency, results, wallSeconds) {
  const firstStart = Math.min(...results.map(r => r.start_ms));
  const lastEnd = Math.max(...results.map(r => r.end_ms));
  const activeStart = Math.max(...results.map(r => r.first_ms));
  const activeEnd = Math.min(...results.map(r => r.last_ms));
  const activeSeconds = Math.max(0, (activeEnd - activeStart) / 1000);
  let activeTokens = 0, activeEvents = 0;
  for (const r of results) for (const e of r.events) {
    if (e.timestampMs > activeStart && e.timestampMs <= activeEnd) {
      activeTokens += e.tokenCount; activeEvents++;
    }
  }
  const promptTotal = results.reduce((s, r) => s + r.prompt_tokens, 0);
  const completionTotal = results.reduce((s, r) => s + r.completion_tokens, 0);
  const ttfts = results.map(r => r.ttft_s);
  const rates = results.map(r => r.decode_tok_s).filter(Number.isFinite);
  const steps = results.map(r => r.step_s).filter(Number.isFinite);
  const accepted = results.map(r => r.accepted_tokens_per_step).filter(Number.isFinite);
  const aggPrefillTokS = promptTotal / ((Math.max(...results.map(r => r.first_ms)) - firstStart) / 1000);
  const prefillFlops = aggPrefillTokS * GLIMMER_FLOPS_PER_TOKEN;
  return {
    timestamp: new Date().toISOString(), mode: c.mode, concurrency,
    spec_k: c.specK, tree_dflash2: c.treeDflash2, tree_size: c.treeSize,
    input_tokens_setting: c.inputTokens, max_tokens_per_request: c.maxTokens,
    requests: results.length,
    prompt_tokens_each: results.map(r => r.prompt_tokens),
    cached_tokens_each: results.map(r => r.cached_tokens),
    completion_tokens_total: completionTotal,
    ttft_avg_s: mean(ttfts), ttft_p50_s: percentile(ttfts, .5), ttft_max_s: Math.max(...ttfts),
    per_request_tok_s: rates.length ? mean(rates) : null,
    per_request_step_s: steps.length ? mean(steps) : null,
    step_ms: steps.length ? 1000 / mean(steps) : null,
    accepted_tokens_per_step: accepted.length ? mean(accepted) : null,
    full_batch_tok_s: activeSeconds > 0 ? activeTokens / activeSeconds : null,
    full_batch_step_s: activeSeconds > 0 ? (activeEvents / concurrency) / activeSeconds : null,
    full_batch_seconds: activeSeconds,
    output_tok_s: completionTotal / ((lastEnd - firstStart) / 1000),
    aggregate_prefill_tok_s: aggPrefillTokS,
    prefill_int8_mfu_pct: 100 * prefillFlops / V6E_PEAK_INT8_TOPS,
    prefill_bf16_mfu_pct: 100 * prefillFlops / V6E_PEAK_BF16_TFLOPS,
    wall_s: wallSeconds,
    exact_token_ids: results.every(r => r.exact_token_ids),
    results,
  };
}

async function main() {
  const c = parseArgs(process.argv.slice(2));
  const model = await discoverModel(c);
  mkdirSync(dirname(c.output), { recursive: true });
  for (const concurrency of c.concurrencies) {
    const start = nowMs();
    const results = await Promise.all(Array.from({ length: concurrency }, (_, i) =>
      oneRequest(c, model, concurrency, i + 1)));
    const summary = summarize(c, concurrency, results, (nowMs() - start) / 1000);
    appendFileSync(c.output, JSON.stringify({ ...summary, api_key: undefined }) + "\n");
    const publicLine = {
      mode: c.mode, concurrency,
      spec_k: c.specK, tree_dflash2: c.treeDflash2,
      prompt_tokens: [...new Set(summary.prompt_tokens_each)],
      ttft_avg_s: round(summary.ttft_avg_s),
      prefill_tok_s: round(summary.aggregate_prefill_tok_s, 1),
      prefill_int8_mfu_pct: round(summary.prefill_int8_mfu_pct, 1),
      prefill_bf16_mfu_pct: round(summary.prefill_bf16_mfu_pct, 1),
      per_request_tok_s: round(summary.per_request_tok_s, 2),
      step_ms: round(summary.step_ms, 2),
      accepted_tokens_per_step: round(summary.accepted_tokens_per_step, 2),
      full_batch_tok_s: round(summary.full_batch_tok_s, 2),
      full_batch_step_s: round(summary.full_batch_step_s, 2),
      wall_s: round(summary.wall_s), exact_token_ids: summary.exact_token_ids,
    };
    console.log(JSON.stringify(publicLine));
  }
}

main().catch(error => { console.error(error.stack || error.message); process.exit(1); });
