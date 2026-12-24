/**
 * TypeScript contract for KVLink Studio Skins (`window.KVStudio`).
 * Zero build step required — skins are plain ES modules importing no external deps.
 */

export type KVTier = "T0" | "T1" | "T2" | "T3" | "T4";
export type GuardrailFileMode = "deny" | "ro" | "confirm_write" | "rw";
export type WebMCPPolicyTier = "auto" | "confirm" | "deny";

export type StudioTheme = "sage-light" | "evergreen-dark" | "midnight" | "manila";

export interface SkinTabSpec {
  id: string;
  label: string;
  icon?: string;
}

export interface SkinManifest {
  id: string;
  name: string;
  version: string;
  runtime?: "module" | "iframe";
  isolation?: "module" | "iframe";
  description?: string;
  entry?: string;
  styles?: string;
  webmcp_namespace?: string;
  webmcp_namespaces?: string[];
  recommended_lens?: string;
  iframe_entry?: string;
  entity_kinds?: string[];
  tabs?: SkinTabSpec[];
  slots?: {
    sidebar?: string;
    workbench_tabs: SkinTabSpec[];
  };
}

export interface SanitizedIframeState {
  activeBricks: ActiveBrick[];
  vaultBricks: ActiveBrick[];
  lenses: Array<Record<string, unknown>>;
  activeLens: Record<string, unknown> | null;
  busRevision: number;
  skinId: string;
  perfSummary: Record<string, unknown> | null;
  adapter: { live: boolean; adapter: string; model_id: string | null };
}

export type IframeRpcMethod =
  | "files.list"
  | "files.read"
  | "graph.get"
  | "catalog.query"
  | "kv.mountFile"
  | "kv.evict"
  | "ui.openFile"
  | "ui.toast"
  | "webmcp.registerTool";

export interface ActiveBrick {
  id: string;
  entity_id: string;
  title: string;
  file: string | null;
  tier: KVTier;
  kind: string;
  rev: number;
  pinned: boolean;
  tokens: number;
  pages?: number;
  page_start?: number;
  page_end?: number;
  chars: number;
  ttl_turns?: number | null;
  age_turns?: number;
  tool_name?: string | null;
}

export interface PageSpan {
  page_index: number;
  local_page: number;
  char_start: number;
  char_end: number;
  line_start: number;
  line_end: number;
  preview: string;
}

export interface BrickPageInfo {
  id: string;
  title: string;
  file: string | null;
  tier: KVTier;
  helios_brick_id: string;
  tokens: number;
  pages: number;
  page_start: number;
  page_end: number;
  cached: boolean;
  extract_ms: number;
  page_spans: PageSpan[];
}

export type LoopDetectorProfileName = "auto" | "pooled_multilang" | "python" | "js-ts" | "javascript" | "rust" | "v1";

export interface RuntimeParamsState {
  dpo_scale: number;
  supports_live_dpo_scale: boolean;
  dpo_scale_mode: string;
  dpo_scale_note: string;
  loop_detector_profile: {
    configured: LoopDetectorProfileName;
    active: Exclude<LoopDetectorProfileName, "auto">;
  };
  valid_loop_detector_profiles: LoopDetectorProfileName[];
}

export type SwarmPreset = "full_plus_trim" | "order_permutations" | "dpo_ab" | "custom";

export interface SwarmLanePlan {
  id: string;
  label: string;
  brick_ids: string[];
  titles: string[];
  total_tokens: number;
  trimmed_count: number;
  token_savings_pct: number;
  dpo_scale: number;
  est_compose_ms: number;
}

export interface SwarmPlanResponse {
  ok: boolean;
  preset: SwarmPreset;
  mounted_count: number;
  total_mounted_tokens: number;
  capped: boolean;
  lanes: SwarmLanePlan[];
}

export interface SwarmLaneResult {
  id: string;
  label: string;
  ok: boolean;
  assistant: string;
  thinking: string;
  compose_ms: number;
  ttft_ms: number;
  decode_tps: number;
  completion_tokens: number;
  prompt_tokens: number;
  max_tokens: number;
  cutoff: boolean;
  h20: number | null;
  p_loop: number | null;
  nudge_close_think: boolean;
  dpo_scale: number;
  loop_detector_profile?: string;
  brick_ids: string[];
  titles: string[];
  trimmed_count: number;
  token_savings_pct: number;
  wall_ms: number;
  error?: string;
}

export interface SwarmRunResult {
  ok: boolean;
  run_id: string;
  preset: string;
  prompt: string;
  max_tokens: number;
  wall_ms: number;
  created_at: number;
  promoted_lane_id: string | null;
  lanes: SwarmLaneResult[];
}

export interface ContextSnapshot {
  id: string;
  name: string;
  note: string;
  created_at: number;
  lens_id: string | null;
  active_thread_id: string | null;
  brick_ids: string[];
  brick_titles: string[];
  hot_id: string | null;
  total_tokens: number;
  bus_revision: number;
}

export interface SnapshotDiffBrick {
  id: string;
  title: string;
  file: string | null;
  tier?: KVTier | string;
  tokens: number;
}

export interface SnapshotDiffReorderedBrick {
  id: string;
  title: string;
  file: string | null;
  from_index: number;
  to_index: number;
  from_tier?: KVTier | string;
  to_tier?: KVTier | string;
  tokens: number;
}

export interface SnapshotDiffResult {
  ok: boolean;
  a: string;
  b: string;
  a_label: string;
  b_label: string;
  a_tokens: number;
  b_tokens: number;
  added: SnapshotDiffBrick[];
  removed: SnapshotDiffBrick[];
  unchanged: SnapshotDiffBrick[];
  reordered: SnapshotDiffReorderedBrick[];
  token_delta: number;
}

export interface StudioState {
  workspace: string;
  workspace_name: string;
  busRevision: number;
  adapter: { live: boolean; adapter: string; model_id: string | null; endpoint: string };
  runtimeParams?: RuntimeParamsState;
  skinId: string;
  skins: Array<SkinManifest & { base_url: string; source: string; trust_mode: "module" | "iframe" }>;
  activeLens: Record<string, unknown> | null;
  lenses: Array<Record<string, unknown>>;
  snapshots?: ContextSnapshot[];
  entities: Record<string, Record<string, unknown>>;
  edges: Array<{ from: string; to: string; rel: string; order?: number }>;
  activeBricks: ActiveBrick[];
  vaultBricks: ActiveBrick[];
  brickPageMap: Record<string, BrickPageInfo>;
  lastMount: {
    bus_revision: number;
    checkpoint_id: string | null;
    compose_ms: number;
    total_tokens: number;
    total_pages: number;
  };
  vramMap: Record<string, unknown>;
  threads: Array<Record<string, unknown>>;
  activeThreadId: string;
  guardrailsSummary: Record<string, unknown>;
  webmcpTools: Array<{ name: string; description: string; policy_tier: WebMCPPolicyTier }>;
  pendingApprovals: Array<{
    id: string;
    call_id: string;
    args_sha256: string;
    tool_name: string;
    arguments: Record<string, unknown>;
  }>;
  undoStack: Array<{ id: string; kind: string; label: string; reverted: boolean }>;
  lastSwarmRun?: SwarmRunResult | null;
}

export interface WebMCPToolRegistration {
  name: string;
  description: string;
  inputSchema: Record<string, unknown>;
  risk?: "read_ui" | "write_ui" | "kv" | "exec";
  handler: (args: Record<string, unknown>) => Promise<unknown> | unknown;
}

export interface KVStudioSDK {
  getState(): StudioState | null;
  refreshState(): Promise<StudioState>;
  subscribe(listener: (state: StudioState | null) => void): () => void;
  onEvent(eventName: string, listener: (payload: Record<string, unknown>) => void): () => void;
  ui: {
    openTab(tabId: string): void;
    emitLocal(name: string, detail?: Record<string, unknown>): void;
    onLocal(name: string, listener: (detail: Record<string, unknown>) => void): () => void;
  };
  files: {
    list(prefix?: string): Promise<{ root: string; files: Array<{ path: string; name: string; mode: GuardrailFileMode }> }>;
    read(path: string): Promise<{ path: string; content: string; revision: number; mode: GuardrailFileMode; brick_id: string | null; page_info: BrickPageInfo | null }>;
    write(path: string, content: string, opts?: { autoMountHot?: boolean; expectedRevision?: number | null; expectedHash?: string | null }): Promise<Record<string, unknown>>;
  };
  kv: {
    sync(): Promise<Record<string, unknown>>;
    mountFile(path: string, tier?: KVTier, insertIndex?: number | null): Promise<Record<string, unknown>>;
    mountEntity(entityId: string, tier?: KVTier | null): Promise<Record<string, unknown>>;
    promoteHot(pathOrId: string, isPath?: boolean): Promise<Record<string, unknown>>;
    evict(brickId: string): Promise<Record<string, unknown>>;
    exciseRange(brickId: string, startChar: number, endChar: number, expectedRevision?: number | null): Promise<Record<string, unknown>>;
    pin(brickId: string, pinned?: boolean): Promise<Record<string, unknown>>;
    vramMap(): Promise<Record<string, unknown>>;
  };
  lenses: {
    list(): Promise<Record<string, unknown>>;
    activate(lensId: string): Promise<Record<string, unknown>>;
    save(lensSpec: Record<string, unknown>): Promise<Record<string, unknown>>;
  };
  snapshots: {
    list(): Promise<{ ok: boolean; snapshots: ContextSnapshot[] }>;
    save(name?: string, note?: string): Promise<{ ok: boolean; snapshot: ContextSnapshot }>;
    restore(snapshotId: string): Promise<Record<string, unknown>>;
    remove(snapshotId: string): Promise<{ ok: boolean; deleted_id: string }>;
    diff(a: string, b?: string): Promise<SnapshotDiffResult>;
  };
  chat?: {
    fork(threadId?: string | null, title?: string | null): Promise<{ ok: boolean; thread: Record<string, unknown> }>;
    renameThread(threadId: string, title: string): Promise<{ ok: boolean; thread: Record<string, unknown> }>;
    selectThread(threadId: string): Promise<{ ok: boolean; activeThreadId: string }>;
    pageOut(turnId: string, saveEpisode?: boolean, threadId?: string | null): Promise<Record<string, unknown>>;
    send(message: string, handlers?: Record<string, (data: Record<string, unknown>) => void>, opts?: Record<string, unknown>): Promise<void>;
  };
  graph: {
    get(): Promise<Record<string, unknown>>;
    upsertEntity(entity: Record<string, unknown>): Promise<Record<string, unknown>>;
    addEdge(from: string, to: string, rel: string, order?: number | null): Promise<Record<string, unknown>>;
    reorder(parentId: string, orderedChildIds: string[], rel?: string): Promise<Record<string, unknown>>;
  };
  guardrails: {
    get(): Promise<Record<string, unknown>>;
    update(policy: Record<string, unknown>): Promise<Record<string, unknown>>;
  };
  runtime: {
    updateParams(params: {
      dpo_scale?: number;
      loop_detector_profile?: LoopDetectorProfileName;
    }): Promise<{ ok: boolean; runtime_params: RuntimeParamsState; bus_revision: number }>;
  };
  swarm: {
    plan(opts?: {
      preset?: SwarmPreset;
      customLanes?: Array<{ id?: string; label?: string; brick_ids: string[]; dpo_scale?: number }> | null;
    }): Promise<SwarmPlanResponse>;
    fanout(opts: {
      prompt: string;
      lanes: Array<Partial<SwarmLanePlan> & { id: string; brick_ids: string[] }>;
      maxTokens?: number;
      preset?: string;
    }): Promise<SwarmRunResult>;
    promote(opts: {
      runId: string;
      laneId: string;
      forkThread?: boolean;
    }): Promise<Record<string, unknown>>;
  };
  checks: {
    list(): Promise<{ checks: string[]; damage: string }>;
    run(): Promise<{ checks: string[]; damage: string; findings: ProjectFinding[] }>;
    answer(mark: string, answer: "real" | "wanted" | "false alarm", text?: string): Promise<Record<string, unknown>>;
  };
  webmcp: {
    registerTool(spec: WebMCPToolRegistration, skinId?: string | null): void;
    clearSkinTools(skinId: string): void;
    flushTools(skinId?: string | null): Promise<Record<string, unknown>>;
  };
  iframeHost: {
    sanitizeStateForIframe(state: StudioState | null): SanitizedIframeState | null;
    mountSandboxedSkin(
      hostEl: HTMLElement,
      entryUrl: string,
      skinManifest: SkinManifest,
      opts?: { activeTabId?: string }
    ): { unmount(): void };
  };
}

export interface SkinModule {
  mount(
    sdk: KVStudioSDK,
    container: HTMLElement,
    context: { manifest: SkinManifest; activeTabId: string }
  ): Promise<{ unmount(): void }> | { unmount(): void };
}

/** One place that a check of `.kvstudio/class.json` found. */
export interface ProjectFinding {
  check: string;
  form: "unknown" | "missing" | "alone" | "early";
  path: string;
  text: string;
  quote: string;
  mark: string;
}
