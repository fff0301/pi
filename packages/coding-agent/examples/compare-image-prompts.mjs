#!/usr/bin/env node
/**
 * Compare image understanding: minimal direct image+question vs Pi-style payload.
 *
 * Usage:
 *   OPENCODE_API_KEY=... node compare-image-prompts.mjs \
 *     --image /path/to.png \
 *     --question "这个图片里面有什么批注内容"
 *
 * Optional:
 *   --system-file /path/to/system.txt   Full Pi system prompt (export from /debug or payload log)
 *   --model qwen3.7-plus
 *   --base-url https://opencode.ai/zen/go
 *   --thinking-budget 16384
 *   --no-thinking
 *   --out-dir ./image-prompt-compare
 */

import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { basename, resolve } from "node:path";

function parseArgs(argv) {
	const args = {
		image: "",
		question: "",
		systemFile: "",
		model: "qwen3.7-plus",
		baseUrl: "https://opencode.ai/zen/go",
		thinkingBudget: 16384,
		thinking: true,
		outDir: "./image-prompt-compare",
		dryRun: false,
		apiKeyFile: "",
	};
	for (let i = 2; i < argv.length; i++) {
		const a = argv[i];
		if (a === "--image") args.image = argv[++i] ?? "";
		else if (a === "--question") args.question = argv[++i] ?? "";
		else if (a === "--system-file") args.systemFile = argv[++i] ?? "";
		else if (a === "--model") args.model = argv[++i] ?? args.model;
		else if (a === "--base-url") args.baseUrl = argv[++i] ?? args.baseUrl;
		else if (a === "--thinking-budget") args.thinkingBudget = Number(argv[++i]);
		else if (a === "--no-thinking") args.thinking = false;
		else if (a === "--out-dir") args.outDir = argv[++i] ?? args.outDir;
		else if (a === "--dry-run") args.dryRun = true;
		else if (a === "--api-key-file") args.apiKeyFile = argv[++i] ?? "";
		else if (a === "--help" || a === "-h") {
			console.log(`Usage: node compare-image-prompts.mjs --image PATH --question TEXT [options]
Options:
  --system-file PATH     Pi system prompt text file (recommended for accurate Pi-mode test)
  --model ID             Default: qwen3.7-plus
  --base-url URL         Default: https://opencode.ai/zen/go
  --thinking-budget N    Default: 16384
  --no-thinking          Omit thinking block
  --out-dir PATH         Default: ./image-prompt-compare
  --api-key-file PATH    Read API key from file (or auth.json with {"key":"..."})
  --dry-run              Build request JSON only, skip API calls
Env:
  OPENCODE_API_KEY       API key (or ~/.pi/agent/auth.json opencode-go/opencode)`);
			process.exit(0);
		}
	}
	return args;
}

function loadApiKey(explicitFile) {
	if (explicitFile) {
		const raw = readFileSync(resolve(explicitFile), "utf8").trim();
		if (raw.startsWith("{")) {
			const parsed = JSON.parse(raw);
			if (parsed.key) return parsed.key;
			if (parsed.apiKey) return parsed.apiKey;
			for (const provider of ["opencode-go", "opencode"]) {
				const cred = parsed[provider];
				if (cred?.type === "api_key" && cred.key) return cred.key;
			}
		}
		return raw;
	}
	const fromEnv = process.env.OPENCODE_API_KEY ?? process.env.ANTHROPIC_API_KEY;
	if (fromEnv) return fromEnv;
	const authPath = process.env.PI_AUTH_FILE ?? `${process.env.HOME}/.pi/agent/auth.json`;
	try {
		const auth = JSON.parse(readFileSync(authPath, "utf8"));
		for (const provider of ["opencode-go", "opencode"]) {
			const cred = auth[provider];
			if (cred?.type === "api_key" && cred.key) return cred.key;
		}
	} catch {
		// ignore
	}
	return "";
}

function loadImageBase64(imagePath) {
	const abs = resolve(imagePath);
	const buf = readFileSync(abs);
	const ext = abs.toLowerCase();
	let mimeType = "image/png";
	if (ext.endsWith(".jpg") || ext.endsWith(".jpeg")) mimeType = "image/jpeg";
	else if (ext.endsWith(".gif")) mimeType = "image/gif";
	else if (ext.endsWith(".webp")) mimeType = "image/webp";
	return { abs, mimeType, data: buf.toString("base64") };
}

function defaultPiSystemPrompt() {
	return `You are an expert coding assistant operating inside pi, a coding agent harness. You help users by reading files, executing commands, editing code, and writing new files.

Available tools:
- read: Read file contents
- bash: Execute bash commands (ls, grep, find, etc.)
- edit: Make precise file edits with exact text replacement, including multiple disjoint edits in one call
- write: Create or overwrite files

Guidelines:
- Use read to examine files instead of cat or sed.
- Be concise in your responses
- Show file paths clearly when working with files

Current date: ${new Date().toISOString().slice(0, 10)}
Current working directory: ${process.cwd()}`;
}

function piTools() {
	return [
		{
			name: "read",
			description:
				"Read the contents of a file. Supports text files and images (jpg, png, gif, webp, bmp). Images are sent as attachments.",
			eager_input_streaming: true,
			input_schema: {
				type: "object",
				properties: {
					path: { type: "string", description: "Path to the file to read (relative or absolute)" },
				},
				required: ["path"],
			},
		},
		{
			name: "bash",
			description: "Execute a bash command in the current working directory.",
			eager_input_streaming: true,
			input_schema: {
				type: "object",
				properties: { command: { type: "string" } },
				required: ["command"],
			},
		},
		{
			name: "edit",
			description: "Edit a single file using exact text replacement.",
			eager_input_streaming: true,
			input_schema: {
				type: "object",
				properties: {
					path: { type: "string" },
					edits: { type: "array" },
				},
				required: ["path", "edits"],
			},
		},
		{
			name: "write",
			description: "Write content to a file.",
			eager_input_streaming: true,
			input_schema: {
				type: "object",
				properties: {
					path: { type: "string" },
					content: { type: "string" },
				},
				required: ["path", "content"],
			},
		},
	];
}

function buildThinking(thinking, budget) {
	if (!thinking) return {};
	return {
		thinking: {
			type: "enabled",
			budget_tokens: budget,
			display: "summarized",
		},
	};
}

function buildCleanPayload({ model, question, imageAbs, mimeType, data, thinking, thinkingBudget }) {
	return {
		model,
		max_tokens: 8192,
		stream: false,
		messages: [
			{
				role: "user",
				content: [
					{ type: "text", text: question },
					{
						type: "image",
						source: { type: "base64", media_type: mimeType, data },
					},
				],
			},
		],
		...buildThinking(thinking, thinkingBudget),
	};
}

function buildPiPayload({
	model,
	question,
	imageAbs,
	mimeType,
	data,
	systemPrompt,
	thinking,
	thinkingBudget,
}) {
	const toolUseId = "toolu_test_read_image";
	return {
		model,
		max_tokens: 65536,
		stream: false,
		system: [{ type: "text", text: systemPrompt }],
		messages: [
			{
				role: "user",
				content: [{ type: "text", text: `${imageAbs} ${question}` }],
			},
			{
				role: "assistant",
				content: [
					{
						type: "text",
						text: "The user is asking me to read an image file. Let me read the image first.",
					},
					{
						type: "tool_use",
						id: toolUseId,
						name: "read",
						input: { path: imageAbs },
					},
				],
			},
			{
				role: "user",
				content: [
					{
						type: "tool_result",
						tool_use_id: toolUseId,
						content: [
							{ type: "text", text: `Read image file [${mimeType}]` },
							{
								type: "image",
								source: { type: "base64", media_type: mimeType, data },
							},
						],
						is_error: false,
					},
				],
			},
		],
		tools: piTools(),
		...buildThinking(thinking, thinkingBudget),
	};
}

function extractTextFromResponse(json) {
	const parts = [];
	for (const block of json.content ?? []) {
		if (block.type === "text" && block.text) parts.push(block.text);
		if (block.type === "thinking" && block.thinking) parts.push(`[thinking]\n${block.thinking}`);
	}
	return parts.join("\n\n").trim();
}

function apiRequestHeaders(apiKey) {
	return {
		"content-type": "application/json",
		accept: "application/json",
		"x-api-key": apiKey,
		"anthropic-version": "2023-06-01",
		"anthropic-dangerous-direct-browser-access": "true",
		"user-agent": "pi-compare-image-prompts/1.0",
	};
}

async function callMessagesApi({ baseUrl, apiKey, payload }) {
	const url = `${baseUrl.replace(/\/$/, "")}/v1/messages`;
	const res = await fetch(url, {
		method: "POST",
		headers: apiRequestHeaders(apiKey),
		body: JSON.stringify(payload),
	});
	const text = await res.text();
	let json;
	try {
		json = JSON.parse(text);
	} catch {
		throw new Error(`Non-JSON response (${res.status}): ${text.slice(0, 500)}`);
	}
	if (!res.ok) {
		throw new Error(`HTTP ${res.status}: ${JSON.stringify(json).slice(0, 800)}`);
	}
	return json;
}

async function runCase(name, payload, ctx) {
	console.log(`\n=== ${name} ===`);
	console.log(`messages: ${payload.messages?.length ?? 0}, system: ${payload.system ? "yes" : "no"}, tools: ${payload.tools?.length ?? 0}`);
	const outBase = `${ctx.outDir}/${name}`;
	writeFileSync(`${outBase}.request.json`, JSON.stringify(payload, null, 2));
	if (ctx.dryRun) {
		console.log(`dry-run: wrote ${outBase}.request.json`);
		return { name, elapsedMs: 0, answer: "", usage: null };
	}
	const started = Date.now();
	const response = await callMessagesApi(ctx);
	const elapsedMs = Date.now() - started;
	const answer = extractTextFromResponse(response);
	writeFileSync(`${outBase}.response.json`, JSON.stringify(response, null, 2));
	writeFileSync(`${outBase}.answer.txt`, answer + "\n");
	console.log(`elapsed: ${elapsedMs}ms`);
	console.log(`usage: ${JSON.stringify(response.usage ?? {})}`);
	console.log(`answer preview:\n${answer.slice(0, 600)}${answer.length > 600 ? "..." : ""}`);
	return { name, elapsedMs, answer, usage: response.usage };
}

async function main() {
	const args = parseArgs(process.argv);
	if (!args.image || !args.question) {
		console.error("Missing --image or --question. Run with --help.");
		process.exit(1);
	}
	const apiKey = loadApiKey(args.apiKeyFile);
	if (!apiKey && !args.dryRun) {
		console.error("Set OPENCODE_API_KEY, ~/.pi/agent/auth.json, --api-key-file, or pass --dry-run.");
		process.exit(1);
	}

	const { abs, mimeType, data } = loadImageBase64(args.image);
	const systemPrompt = args.systemFile
		? readFileSync(resolve(args.systemFile), "utf8")
		: defaultPiSystemPrompt();

	mkdirSync(args.outDir, { recursive: true });

	const ctx = { baseUrl: args.baseUrl, apiKey: apiKey ?? "", outDir: args.outDir, dryRun: args.dryRun };
	const shared = {
		model: args.model,
		question: args.question,
		imageAbs: abs,
		mimeType,
		data,
		thinking: args.thinking,
		thinkingBudget: args.thinkingBudget,
	};

	const clean = buildCleanPayload(shared);
	const pi = buildPiPayload({ ...shared, systemPrompt });

	const results = [];
	results.push(await runCase("clean", clean, ctx));
	results.push(await runCase("pi-style", pi, ctx));

	writeFileSync(
		`${args.outDir}/summary.json`,
		JSON.stringify(
			{
				image: abs,
				question: args.question,
				model: args.model,
				thinking: args.thinking,
				thinkingBudget: args.thinkingBudget,
				systemFile: args.systemFile || null,
				results: results.map((r) => ({
					name: r.name,
					elapsedMs: r.elapsedMs,
					usage: r.usage,
					answer: r.answer,
				})),
			},
			null,
			2,
		),
	);

	console.log(`\nDone. Artifacts in ${resolve(args.outDir)}`);
}

main().catch((err) => {
	console.error(err);
	process.exit(1);
});
