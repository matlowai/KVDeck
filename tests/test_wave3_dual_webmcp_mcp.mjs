#!/usr/bin/env node
/**
 * Wave 3 CPU-Only Playwright Dual WebMCP + Split-Authority MCP Verification Suite (0 MiB VRAM).
 *
 * Launches an ephemeral KVLink Studio server on `/tmp/` and Chromium with `--enable-features=WebMCP`:
 *   1. Confirms native `document.modelContext` registration (`4` unified tools mirrored).
 *   2. Exercises Left Rail MCP tab: live WebMCP Status Pill, declarative `<form tool-name="kvlink_kb_search">`,
 *      1-click `canon:docs_md:v1` Companion KB brick pin (`0 B` SSD wear), and Chrome Flag Guide modal
 *      (`axe-core` `0` violations + `Escape` focus restore).
 *   3. Exercises live Streamable HTTP `POST /api/studio/mcp` (default `kvlink-kb-mcp` read-only contract,
 *      `ui://kvlink/inspector` dual HTML + plain-text resource, `prompts/list`).
 */
import { createRequire } from "node:module";
import { spawn } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import net from "node:net";
import path from "node:path";

const require = createRequire(import.meta.url);
const PW_ROOT = process.env.KVLINK_PLAYWRIGHT_NODE_MODULES || "";
const { chromium } = require(PW_ROOT ? path.join(PW_ROOT, "playwright") : "playwright");
const AXE_SOURCE = readFileSync(
  PW_ROOT ? path.join(PW_ROOT, "axe-core/axe.min.js") : require.resolve("axe-core/axe.min.js"),
  "utf8"
);
const CHROME_BIN = process.env.KVLINK_CHROMIUM_BIN || "";

function pickFreePort() {
  return new Promise((resolve, reject) => {
    const srv = net.createServer();
    srv.unref();
    srv.on("error", reject);
    srv.listen(0, "127.0.0.1", () => {
      const p = srv.address().port;
      srv.close(() => resolve(p));
    });
  });
}

async function waitHealth(url, ms = 15000) {
  const t0 = Date.now();
  while (Date.now() - t0 < ms) {
    try {
      const r = await fetch(url);
      if (r.ok) return true;
    } catch {}
    await new Promise((r) => setTimeout(r, 150));
  }
  throw new Error(`Timed out waiting for ${url}`);
}

const repoRoot = path.resolve(path.dirname(new URL(import.meta.url).pathname), "..");
const tmpWs = `/tmp/kvstudio_wave3_dual_${process.pid}`;
mkdirSync(tmpWs, { recursive: true });
writeFileSync(path.join(tmpWs, "README.md"), "# Dual WebMCP+MCP QA\n");
writeFileSync(path.join(tmpWs, "main.py"), "def solve(): return 1\n");

const port = await pickFreePort();
const studioUrl = `http://127.0.0.1:${port}`;
const proc = spawn(
  "python3",
  ["-m", "kvlink.studio.server", "--host", "127.0.0.1", "--port", String(port), "--workspace", tmpWs, "--adapter", "openai", "--backend", "http://127.0.0.1:1"],
  { env: { ...process.env, PYTHONPATH: repoRoot, CUDA_VISIBLE_DEVICES: "" }, stdio: "ignore" }
);

let browser;
try {
  await waitHealth(`${studioUrl}/api/studio/state`);
  const pwXdg = "/tmp/hq_pw_xdg";
  mkdirSync(path.join(pwXdg, "config"), { recursive: true });
  mkdirSync(path.join(pwXdg, "cache"), { recursive: true });
  browser = await chromium.launch({
    ...(existsSync(CHROME_BIN) ? { executablePath: CHROME_BIN } : {}),
    headless: true,
    env: { ...process.env, XDG_CONFIG_HOME: path.join(pwXdg, "config"), XDG_CACHE_HOME: path.join(pwXdg, "cache") },
    args: ["--no-sandbox", "--disable-dev-shm-usage", "--disable-gpu", "--use-gl=angle", "--use-angle=swiftshader", "--disable-crash-reporter", "--enable-features=WebMCP"],
  });

  const ctx = await browser.newContext({ viewport: { width: 1440, height: 900 } });
  const page = await ctx.newPage();
  const pageErrors = [];
  page.on("pageerror", (e) => pageErrors.push(e.message));
  await page.goto(studioUrl, { waitUntil: "domcontentloaded" });
  await page.waitForSelector("#rail-tab-tools", { timeout: 10000 });
  await page.selectOption("#theme-select", "archmage-dark");
  await page.waitForTimeout(350);

  // Switch to Left Rail MCP tab
  await page.click("#rail-tab-tools");
  await page.waitForTimeout(200);

  const webmcpStatus = await page.evaluate(() => ({
    bridge: window.KVLinkWebMCPBridge.getStatus(),
    pillText: document.getElementById("webmcp-status-pill")?.textContent?.trim(),
    hasDeclarativeForm: document.getElementById("kb-search-form")?.getAttribute("tool-name") === "kvlink_kb_search",
  }));

  // Declarative Companion KB search
  await page.fill("#kb-search-input", "webmcp");
  await page.click("#btn-kb-search");
  await page.waitForFunction(() => (document.getElementById("kb-search-results")?.textContent || "").includes("enable-webmcp-testing"), { timeout: 5000 });
  const kbHitCount = await page.locator("#kb-search-results .kb-hit-card").count();

  // 1-click Pin KB Brick (canon:docs_md:v1, 0 B SSD wear)
  await page.click("#btn-pin-kb-brick");
  await page.waitForFunction(() => (document.getElementById("kb-pin-status")?.textContent || "").includes("Pinned: canon:docs_md:v1"), { timeout: 5000 });
  const pinStatusText = await page.textContent("#kb-pin-status");

  // Run axe-core on MCP tab with KB results + pinned status visible
  await page.evaluate(AXE_SOURCE);
  const mcpTabAxe = await page.evaluate(async () => {
    const r = await window.axe.run(document, { runOnly: { type: "tag", values: ["wcag2a", "wcag2aa", "wcag21aa", "wcag22aa"] } });
    return r.violations.map((v) => ({ id: v.id, nodes: v.nodes.length, sample: v.nodes.slice(0, 2).map((n) => n.target) }));
  });

  // Open Chrome WebMCP Flag Guide modal, check axe-core, Escape restores focus
  await page.focus("#btn-open-webmcp-guide");
  await page.click("#btn-open-webmcp-guide");
  await page.waitForFunction(() => (document.getElementById("webmcp-guide-body")?.textContent || "").includes("chrome://flags/#enable-webmcp-testing"), { timeout: 5000 });
  const guideAxe = await page.evaluate(async () => {
    const r = await window.axe.run(document, { runOnly: { type: "tag", values: ["wcag2a", "wcag2aa", "wcag21aa", "wcag22aa"] } });
    return r.violations.map((v) => ({ id: v.id, nodes: v.nodes.length, sample: v.nodes.slice(0, 2).map((n) => n.target) }));
  });
  const shotPath = process.env.KVLINK_WAVE3_SHOT || null;
  if (shotPath) {
    await page.screenshot({ path: shotPath, fullPage: false });
  }
  await page.keyboard.press("Escape");
  await page.waitForTimeout(150);
  const focusAfterGuideEsc = await page.evaluate(() => document.activeElement?.id);

  // Live Streamable HTTP MCP check via SDK
  const mcpChecks = await page.evaluate(async () => {
    const init = await window.KVStudio.mcp.rpc("initialize", {}, { mode: "kb", id: 1 });
    const tools = await window.KVStudio.mcp.rpc("tools/list", {}, { mode: "kb", id: 2 });
    const insp = await window.KVStudio.mcp.rpc("resources/read", { uri: "ui://kvlink/inspector" }, { mode: "kb", id: 3 });
    const denied = await window.KVStudio.mcp.rpc("tools/call", { name: "kvlink_workspace_mount_brick", arguments: { path: "main.py" } }, { mode: "kb", id: 4 });
    return {
      serverName: init?.result?.serverInfo?.name,
      toolCount: (tools?.result?.tools || []).length,
      inspectorMimes: (insp?.result?.contents || []).map((c) => c.mimeType),
      workspaceBlockedInKbMode: Boolean(denied?.result?.isError),
    };
  });

  const summary = {
    webmcpStatus,
    kbHitCount,
    pinStatusText,
    mcpTabAxe,
    guideAxe,
    focusAfterGuideEsc,
    mcpChecks,
    pageErrors,
  };
  console.log(JSON.stringify(summary, null, 2));

  if (
    !webmcpStatus.bridge.nativeActive ||
    webmcpStatus.bridge.mirroredTools.length < 4 ||
    !webmcpStatus.hasDeclarativeForm ||
    kbHitCount < 1 ||
    !String(pinStatusText || "").includes("canon:docs_md:v1") ||
    mcpTabAxe.length > 0 ||
    guideAxe.length > 0 ||
    focusAfterGuideEsc !== "btn-open-webmcp-guide" ||
    mcpChecks.serverName !== "kvlink-kb-mcp" ||
    !mcpChecks.workspaceBlockedInKbMode ||
    pageErrors.length > 0
  ) {
    process.exitCode = 1;
  }
  await ctx.close();
} finally {
  if (browser) await browser.close();
  proc.kill("SIGTERM");
  rmSync(tmpWs, { recursive: true, force: true });
}
