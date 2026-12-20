import * as THREE from './vendor/three.module.min.js';

/* ============================================================================
 * 1. EVENT-SOURCED KVWorkspaceStore (Live Helios + Spatial 3D + Focus 2D)
 * ========================================================================== */

const TABLE_META = {
  T0: { label: 'T0 Anchor', color: 0xf5a524, css: '#f5a524', soft: 'rgba(245,165,36,0.2)' },
  T1: { label: 'T1 Ref Brick', color: 0x5ca4ff, css: '#5ca4ff', soft: 'rgba(92,164,255,0.2)' },
  T2: { label: 'T2 Hot Dock', color: 0x2ee59d, css: '#2ee59d', soft: 'rgba(46,229,157,0.2)' },
  T4: { label: 'T4 Episode', color: 0xa97cff, css: '#a97cff', soft: 'rgba(169,124,255,0.2)' },
  BINDER: { label: 'AST Binder', color: 0xc084fc, css: '#c084fc', soft: 'rgba(192,132,252,0.22)' },
};

const B0_WARM_ANCHOR_TEXT = `### MOUNTED REPOSITORY INDEX (django/django · KVDeck Warm-Manifold Anchor >= 512 tokens)
Every file listed below is mounted verbatim in modular GPU KV bricks that follow this anchor.
This pinned T0 Brick 0 establishes the shared structural namespace and warm attention manifold
(clearing Qwen4's L35-L39 cold-start attention-sink cliff so all downstream KVB2-FP8 bricks
relocate cleanly via 4-launch SM120 RoPE shifts at ~1.2 ms).

## django/db/models/expressions.py
  class BaseExpression
    - def resolve_expression(self, query=None, allow_joins=True, reuse=None, summarize=False, for_save=False)
    - def get_source_expressions(self)
    - def contains_aggregate(self) -> bool
    - def contains_over_clause(self) -> bool
  class CombinedExpression(SQLiteNumericMixin, Expression)
  class F(Combinable)
    - def resolve_expression(self, query=None, allow_joins=True, reuse=None, summarize=False, for_save=False)
  class Func(SQLiteNumericMixin, Expression)
    - def as_sql(self, compiler, connection, function=None, template=None)
  class Window(BaseExpression)
    - contains_over_clause = True
    - window_compatible = False
  class Coalesce(BaseExpression)
    - function = "COALESCE"

## django/db/models/aggregates.py
  class Aggregate(BaseExpression)
    - contains_aggregate = True
    - window_compatible = True
    - def resolve_expression(self, query=None, allow_joins=True, reuse=None, summarize=False, for_save=False)
  class Sum(Aggregate)
  class Count(Aggregate)

## django/db/models/lookups.py
  class Lookup
    - def as_sql(self, compiler, connection)
  class Exact(Lookup)

## django/db/models/sql/query.py
  class Query(BaseExpression)
    - def get_aggregation(self, using, aggregate_exprs)
    - def add_annotation(self, annotation, alias, select=True)
    - def set_annotation_mask(self, names)
    - def resolve_ref(self, name, allow_joins=True, reuse=None, summarize=False)
  Constants:
    - QUERY_ENGINE_CODENAME = "BLACKFORGE_ORM_V3"
    - MAX_SUBQUERY_DEPTH = 16

## django/db/models/sql/compiler.py
  class SQLCompiler
    - def as_sql(self, with_limits=True, with_col_aliases=False)
    - def get_group_by(self, select, order_by)

## Operational Notes
  - Active bricks may be dynamically mounted, evicted to Vault RAM, or injected mid-bus.
  - Always check the Live Linkage Join-Table at the tail for exact current slot order and revisions.
### END MOUNTED REPOSITORY INDEX
`;

const INITIAL_BRICKS = {
  b0_map: {
    id: 'b0_map', name: 'Brick 0: AST Map', file: 'django/db/models/__repo_map__',
    table: 'T0', tokens: 640, rev: 4, pinned: true, state: 'mounted', slotOrder: 0,
    reason: 'Law #1 >=512t warm manifold anchor + balanced AST catalog',
    desc: 'Pinned at pos=0. Keeps every mounted brick on the steady-state attention manifold (clears L35-L39 cold-start cliff).',
    content: B0_WARM_ANCHOR_TEXT,
  },
  expressions: {
    id: 'expressions', name: 'expressions.py', file: 'django/db/models/expressions.py',
    table: 'T1', tokens: 320, rev: 1, pinned: false, state: 'mounted', slotOrder: 1, force_gpu: true,
    reason: 'AST 1-hop import (BaseExpression, Window, Coalesce)',
    desc: 'Compiled once as warm-canonical KVB2-FP8 brick. Relocated in VRAM via 4-launch SM120 RoPE cubin.',
    content: `EXPR_ANCHOR_TAG = "WINDOW_BASE_V1"

class BaseExpression:
    is_summary = False
    filterable = True
    window_compatible = False

    def get_source_expressions(self):
        return []

    @property
    def contains_aggregate(self):
        return any(
            expr and expr.contains_aggregate
            for expr in self.get_source_expressions()
        )

    @property
    def contains_over_clause(self):
        return any(
            expr and expr.contains_over_clause
            for expr in self.get_source_expressions()
        )

class Window(BaseExpression):
    contains_over_clause = True
    window_compatible = False

    def __init__(self, expression, partition_by=None, order_by=None, frame=None):
        self.source_expression = expression
        self.partition_by = partition_by
        self.order_by = order_by
        self.frame = frame

    def get_source_expressions(self):
        return [self.source_expression]

class Coalesce(BaseExpression):
    function = "COALESCE"
    def __init__(self, *expressions):
        self.source_expressions = list(expressions)
    def get_source_expressions(self):
        return self.source_expressions
`,
  },
  aggregates: {
    id: 'aggregates', name: 'aggregates.py', file: 'django/db/models/aggregates.py',
    table: 'T1', tokens: 256, rev: 1, pinned: false, state: 'mounted', slotOrder: 2, force_gpu: true,
    reason: 'Prompt symbol overlap (Aggregate, Sum, Count)',
    desc: 'Cohesive whole-file brick (Law #2 / H6). Zero stale duplicates; 64-tok BPE-valid page alignment.',
    content: `AGGREGATE_GUARD_TAG = "NO_NESTED_AGG_V1"

class Aggregate(BaseExpression):
    contains_aggregate = True
    window_compatible = True
    allow_distinct = False
    empty_result_set_value = None

    def resolve_expression(self, query=None, allow_joins=True, reuse=None, summarize=False, for_save=False):
        c = super().resolve_expression(query, allow_joins, reuse, summarize, for_save)
        for expr in c.get_source_expressions():
            if expr.contains_aggregate and not summarize:
                raise FieldError(f"Cannot compute {c.name}: aggregate cannot wrap aggregate")
        return c

class Sum(Aggregate):
    function = "SUM"
    name = "Sum"
    allow_distinct = True

class Count(Aggregate):
    function = "COUNT"
    name = "Count"
    allow_distinct = True
`,
  },
  lookups: {
    id: 'lookups', name: 'lookups.py', file: 'django/db/models/lookups.py',
    table: 'T1', tokens: 256, rev: 1, pinned: false, state: 'mounted', slotOrder: 3, force_gpu: true,
    reason: 'Red-herring suspect from earlier check (safe to evict!)',
    desc: 'Mounted during earlier exploration. Evict back into the Vault anytime to drop its GPU KV pages.',
    content: `LOOKUP_MODULE_TAG = "BUILTIN_LOOKUP_V1"

class Lookup:
    lookup_name = None
    prepare_rhs = True
    can_use_none_as_rhs = False

    def __init__(self, lhs, rhs):
        self.lhs = lhs
        self.rhs = rhs

    def as_sql(self, compiler, connection):
        lhs_sql, lhs_params = compiler.compile(self.lhs)
        rhs_sql, rhs_params = compiler.compile(self.rhs)
        return f"{lhs_sql} = {rhs_sql}", lhs_params + rhs_params

class Exact(Lookup):
    lookup_name = "exact"
`,
  },
  query: {
    id: 'query', name: 'query.py', file: 'django/db/models/sql/query.py',
    table: 'T2', tokens: 320, rev: 3, pinned: false, state: 'hot', slotOrder: 4, force_gpu: true,
    reason: 'Law #8 Open-Tab Last (Hot CoW Dock)',
    desc: 'Actively edited file. Mounted LAST before Back Binder so GDN recurrent state matches verbatim. Edit in-place & live-sync on GPU 0!',
    content: `QUERY_ENGINE_CODENAME = "BLACKFORGE_ORM_V3"
MAX_SUBQUERY_DEPTH = 16

class Query:
    def get_aggregation(self, using, aggregate_exprs):
        """
        Return the dictionary with the values of the existing aggregations.
        Bug #17084: when an annotation contains a Window (contains_over_clause=True),
        aggregating over it must materialize the inner query as a subquery!
        """
        existing_annotations = [
            annotation
            for alias, annotation in self.annotations.items()
            if alias not in aggregate_exprs
        ]
        has_existing_aggregation = any(
            getattr(annotation, "contains_aggregate", True)
            or getattr(annotation, "contains_over_clause", False)
            for annotation in existing_annotations
        )
        if has_existing_aggregation or self.distinct or self.combinator:
            return self._materialize_inner_subquery(using, aggregate_exprs)
        return self._run_flat_aggregation(using, aggregate_exprs)
`,
  },
  compiler: {
    id: 'compiler', name: 'compiler.py', file: 'django/db/models/sql/compiler.py',
    table: 'T1', tokens: 256, rev: 1, pinned: false, state: 'vault', slotOrder: 10, force_gpu: true,
    reason: 'Indexed KVB2-FP8 in RAM Vault (click to mount live on GPU 0)',
    desc: 'SQL codegen compiler. Sits unmounted in the Vault; click to extract & mount onto the live VRAM Bus.',
    content: `SQL_COMPILER_TAG = "POSTGRES_WINDOW_SAFE_V2"

class SQLCompiler:
    def as_sql(self, with_limits=True, with_col_aliases=False):
        extra_select, order_by, group_by = self.pre_sql_setup()
        if self.query.subquery and any(getattr(e, "contains_over_clause", False) for e, _, _ in self.select):
            return "SELECT * FROM (SELECT ... OVER (...)) subquery", ()
        return "SELECT ...", ()
`,
  },
  turn_03: {
    id: 'turn_03', name: 'Turn 3: SQL Spec', file: 'vault/episodes/turn_03_sql_constraint.kvb',
    table: 'T4', tokens: 256, rev: 1, pinned: false, state: 'vault', slotOrder: 12, force_gpu: true,
    reason: 'Paged out verbatim (No Summarization)',
    desc: 'Exact verbatim KVB2-FP8 episode from Turn 3 (PostgreSQL subquery constraint PG-WINDOW-003). Mounts directly onto GPU 0.',
    content: `### EPISODE BRICK: TURN 3 ARCHITECTURAL CONSTRAINT (VERBATIM — NOT SUMMARIZED)
Constraint ID: PG-WINDOW-003
Rule: PostgreSQL strictly rejects aggregate functions wrapping window functions
(e.g. SUM(COALESCE(SUM(x) OVER (...), 0.0))) with:
  ProgrammingError: aggregate function calls cannot contain window function calls.
Therefore Query.get_aggregation() MUST force inner subquery materialization whenever
any referenced annotation has contains_over_clause == True.
Approval Signature: DYLAN-SPEC-7742
`,
  },
};

// Isolated Tutorial Scenario Bricks — ONLY loaded when entering Lab 1 / Old-vs-New Proof,
// and cleanly evicted from GPU 0 + removed from workspace & 3D scene when leaving!
const WILDLIFE_SCENARIO_BRICKS = {
  mice: {
    id: 'mice', name: '🐭 Mice Chat', file: 'chat/topics/mice_garage_chat.kvb',
    table: 'T4', tokens: 288, rev: 1, pinned: false, state: 'vault', slotOrder: 13, force_gpu: true,
    reason: 'Wildlife Lab Brick 1 (BEFORE Squirrels — stays intact!)',
    desc: 'Chat notes about proofing the garage against field mice. Sits BEFORE Squirrels on the GPU Bus so you can prove earlier memory stays 100% intact when Squirrels is replaced!',
    content: `### CHAT TOPIC BRICK: GARAGE FIELD MICE NOTES (BEFORE SQUIRRELS ON GPU BUS)
User: Before we get to the yard, we spotted field mice sneaking under the south garage side door near the workbench. How tight a gap can a house mouse squeeze through?
Assistant: Adult mice can compress their skulls through gaps as small as 6 millimeters (GARAGE_GAP_MM = 6), roughly the diameter of a standard pencil. Standard foam weatherstripping fails within days because mice chew straight through polyurethane.

User: What seal material actually holds up long term, and what bait works best for snap traps inside the utility bay?
Assistant: Pack the threshold gap tightly with copper wool backed by 1/4-inch stainless steel hardware mesh (MOUSE_SEAL_MATERIAL = "copper wool + steel mesh") — copper will not rust on concrete and mice cannot gnaw through it. For indoor traps along the baseboards, use a pea-sized smear of creamy peanut butter (TRAP_BAIT = "peanut butter") rather than cheese, which dries out quickly.
`,
  },
  squirrels: {
    id: 'squirrels', name: '🐿️ Squirrels Tangent', file: 'chat/topics/squirrels_tangent.kvb',
    table: 'T4', tokens: 576, rev: 1, pinned: false, state: 'vault', slotOrder: 14, force_gpu: true,
    reason: 'Wildlife Lab Brick 2 (MIDDLE — excise & replace with Rabbits!)',
    desc: 'A 4-section backyard squirrel tangent stored as 9 real 64-tok GPU pages right BETWEEN Mice and Raccoons. Highlight it in Block Explorer, watch its middle GPU pages light up, and swap it out for Rabbits live on GPU 0!',
    content: `### CHAT TOPIC BRICK: BACKYARD SQUIRRELS TANGENT (REAL MULTI-PAGE GPU KV BRICK)
# Section 1 — Pole Baffle Engineering (Eastern Gray Squirrel Raid Analysis)
User: Before we jump back to Django, an eastern gray squirrel just defeated our cedar bird feeder again by leaping 8 feet off the maple branch. What pole baffle actually stops them?
Assistant: Use a smooth galvanized steel torpedo baffle with an exact pole baffle diameter of 18 inches (BAFFLE_DIAMETER_INCHES = 18), mounted at least 5 feet off the ground and 10 feet away from any jump-off branch. Smaller 12-inch plastic domes fail because adult gray squirrels hook their hind claws over the rim and pivot upside down.

# Section 2 — Cayenne Pepper Birdseed Additive Formula
User: Does hot pepper really deter squirrels without bothering cardinals or chickadees?
Assistant: Yes — birds lack mammalian TRPV1 capsaicin receptors, so hot pepper tastes completely neutral to finches and cardinals while stopping squirrels cold. Mix exactly 2 tablespoons of pure cayenne pepper powder (BIRDSEED_ADDITIVE = "cayenne pepper") into every 5-pound batch of black oil sunflower seed, coated lightly with 1 teaspoon of safflower oil so the spice binds to the shells instead of blowing away.

# Section 3 — East Rain Gutter Walnut Hoard Audit
User: We also heard rattling above the porch downspout during Tuesday's rainstorm.
Assistant: Eastern gray squirrels cache autumn mast in warm sheltered troughs. In your inspection log you pulled exactly 47 black walnuts (GUTTER_WALNUT_COUNT = 47) out of the east rain gutter elbow, along with two pinecone cores and a brass garden hose washer. Installing 1/4-inch stainless hardware-cloth gutter guards blocks future caching.

# Section 4 — Motion-Activated Sprinkler Deterrent Schedule
User: What schedule should we set on the patio sprinkler valve so it only chases squirrels and not us?
Assistant: Program the infrared motion-activated sprinkler for active window 06:30 to 19:00 local time with a 12-second burst duration and a 45-second cooldown reset (SPRINKLER_WINDOW = "06:30-19:00"). Remember to disable the solenoid before overnight frost drops below 34 degrees Fahrenheit.
`,
  },
  raccoons: {
    id: 'raccoons', name: '🦝 Raccoons Chat', file: 'chat/topics/raccoons_compost_chat.kvb',
    table: 'T4', tokens: 288, rev: 1, pinned: false, state: 'vault', slotOrder: 15, force_gpu: true,
    reason: 'Wildlife Lab Brick 3 (AFTER Squirrels — RoPE-shifted cleanly!)',
    desc: 'Chat notes about nocturnal raccoons raiding the compost bin. Sits AFTER Squirrels on the GPU Bus so you can prove downstream KV pages survive RoPE relocation when Squirrels is excised and replaced with Rabbits!',
    content: `### CHAT TOPIC BRICK: NOCTURNAL RACCOONS COMPOST LOG (AFTER SQUIRRELS ON GPU BUS)
User: Right after the squirrel chat, our trail camera caught two raccoons tipping the backyard compost tumbler and prying open the rolling trash bin. When are they showing up?
Assistant: The timestamp log shows the pair arrives like clockwork at 02:15 AM (RACCOON_VISIT_HOUR = "02:15 AM"), right after the neighborhood street lights dim. Because raccoons have dexterous forepaws, simple gravity flaps or single plastic clips pop open in under 20 seconds.

User: How do we lock the compost lid and trash bin without drilling permanent bolts through the plastic?
Assistant: Secure the compost hatch with dual stainless bungee carabiners (COMPOST_LATCH_TYPE = "dual bungee carabiners") clipped to opposing side handles, and weight the rolling trash lid with a 25-pound concrete patio paver (TRASH_LID_WEIGHT_LB = 25) until the locking strap arrives.
`,
  },
  rabbits: {
    id: 'rabbits', name: '🐇 Rabbits Garden', file: 'chat/topics/rabbits_garden_chat.kvb',
    table: 'T4', tokens: 288, rev: 1, pinned: false, state: 'vault', slotOrder: 16, force_gpu: true,
    reason: 'Replacement Brick — splice RIGHT INTO Squirrels\' middle slot!',
    desc: 'Raised-bed cottontail rabbit notes. Excising Squirrels and splicing Rabbits into that exact middle slot between Mice and Raccoons demonstrates editable mid-bus KV replacement on Blackwell GPU 0.',
    content: `### CHAT TOPIC BRICK: COTTONTAIL RABBITS GARDEN PROTECTION (SPLICED INTO MIDDLE SLOT)
User: Forget the squirrels — what we actually need to protect this week is the raised vegetable bed from eastern cottontail rabbits nibbling the seedlings at dusk. What crops are they targeting first?
Assistant: Cottontails go straight for tender butterhead lettuce (FAVORITE_CROP = "butterhead lettuce"), young snap peas, and clover shoots, clipping stems cleanly at a 45-degree angle near soil level.

User: How tall does the chicken-wire border need to be so rabbits cannot hop over or burrow underneath it?
Assistant: Install 1-inch poultry mesh standing 24 inches tall above grade (FENCE_HEIGHT_INCHES = 24), and bend the bottom outward into a buried 6-inch underground apron (BURIED_APRON_INCHES = 6) pinned with landscape staples so rabbits hit wire when they try to dig under the edge.
`,
  },
};

const INITIAL_TURNS = [
  {
    id: 'turn_01', num: 1, pagedOut: true,
    user: 'Open django-17084. Mount the ORM query & expression modules onto the KV Bus.',
    agent: 'Mounted Brick 0 + expressions.py + aggregates.py + lookups.py + query.py (v3) on live Blackwell GPU 0. Open 🧬 GPU VRAM Map or 🔍 Block Explorer to inspect real 64-token FP8 KV pages!',
    think: '',
    tools: [],
    badges: [
      { cls: 'mount', txt: '5 GPU bricks' },
      { cls: 'page', txt: 'Paged to T4 Vault' },
    ],
    snapshot: {
      activeIds: ['b0_map', 'expressions', 'aggregates', 'lookups', 'query'],
      hotId: 'query',
      composeMs: 1.19, ttftMs: 43.2, tokens: 2048,
    },
  },
  {
    id: 'turn_03', num: 3, pagedOut: true,
    user: 'Record the Postgres constraint PG-WINDOW-003 (approval DYLAN-SPEC-7742) into a verbatim Turn 3 episode brick and page it to Vault.',
    agent: 'Archived Turn 3 verbatim into vault/episodes/turn_03_sql_constraint.kvb. Ask real WARMIND about PG-WINDOW-003 right now (when unmounted) vs after mounting Turn 3 onto GPU 0!',
    think: '',
    tools: [],
    badges: [
      { cls: 'page', txt: 'Verbatim Vault Brick · Editable Paging' },
    ],
    snapshot: {
      activeIds: ['b0_map', 'expressions', 'aggregates', 'query'],
      hotId: 'query',
      composeMs: 1.16, ttftMs: 42.1, tokens: 1792,
    },
  },
];

const TUTORIAL_CLASSES = [
  {
    id: 'squirrels_real',
    icon: '🐿️',
    level: 'Lab 1 · Real GPU',
    lvlCls: 'beg',
    mins: '3 min',
    title: 'Mice → Squirrels → Raccoons: Excise & Splice Rabbits In-Place!',
    desc: 'Mount Mice, Squirrels, and Raccoons on GPU 0, light up Squirrels\' middle 64-tok KV pages, excise Squirrels, splice Rabbits right into that middle slot, and prove Mice + Rabbits + Raccoons all recall cleanly!',
    steps: [
      {
        step: 'LAB 1 · STEP 1 / 4',
        title: 'Mount Real 3-Topic Chain on GPU 0: 🐭 Mice → 🐿️ Squirrels → 🦝 Raccoons',
        text: 'Let\'s mount 3 real multi-page chat bricks onto your live Blackwell GPU 0 bus in order: [🐭 Mice] BEFORE, [🐿️ Squirrels] IN THE MIDDLE (9 × 64-tok pages), and [🦝 Raccoons] AFTER. Every brick extracts & mounts for real via Helios :8010!',
        concept: 'Putting Mice BEFORE and Raccoons AFTER Squirrels lets us prove that removing & replacing the middle brick does NOT corrupt earlier OR later memory!',
        spotlight: '#act-xray',
        cam: 'bus',
        tryLabel: '▶ Mount 🐭 Mice → 🐿️ Squirrels → 🦝 Raccoons on GPU 0',
        onEnter: (s) => { closeModals(); s.toggleContrast(false); s.setMode('bench'); },
        onTry: async (s) => {
          await s.mountWildlifeSandwich();
        },
      },
      {
        step: 'LAB 1 · STEP 2 / 4',
        title: 'Highlight Squirrels Text → Watch ONLY Its Middle GPU Pages Light Up!',
        text: 'Open 🔍 Block Explorer! At the top are the REAL 64-token GPU KV page tiles (P0..Pn) pinned in view. Drag your mouse over any Squirrels text (right between Mice and Raccoons!) — watch ONLY Squirrels\' middle GPU pages light up coral-gold while Mice pages before it and Raccoons pages after it stay untouched!',
        concept: 'You can click "✂ Excise Selected Text" to trim a paragraph, OR click "🐇 Swap Squirrels → Rabbits In-Place" right in the glowing surgical bar!',
        spotlight: '#btn-xray',
        cam: 'bus',
        tryLabel: '🔍 Open Block Explorer & Highlight Middle Squirrels Pages',
        onEnter: async (s) => {
          if (s.activeScenario?.id !== 'wildlife' || s.bricks.squirrels?.state === 'vault' || s.bricks.mice?.state === 'vault' || s.bricks.raccoons?.state === 'vault') {
            await s.mountWildlifeSandwich();
          }
          openXrayModal('full', 'squirrels');
        },
        onTry: async (s) => {
          if (s.activeScenario?.id !== 'wildlife' || s.bricks.squirrels?.state === 'vault' || s.bricks.mice?.state === 'vault' || s.bricks.raccoons?.state === 'vault') {
            await s.mountWildlifeSandwich();
          }
          openXrayModal('full', 'squirrels');
          setTimeout(() => selectSubstringInExplorer('squirrels', '# Section 1'), 140);
        },
      },
      {
        step: 'LAB 1 · STEP 3 / 4',
        title: 'Excise 🐿️ Squirrels & Splice 🐇 Rabbits Into Its Exact Middle Slot!',
        text: 'Now watch real mid-bus KV surgery on GPU 0: KVDeck calls POST /v1/kv/evict("squirrels") to drop all 9 squirrel pages, splices [🐇 Rabbits Garden] into that EXACT middle slot between Mice and Raccoons, shifts Raccoons downstream via SM120 RoPE, and asks REAL WARMIND about all 4 animals!',
        concept: 'Watch WARMIND recall Mice (BEFORE) + Rabbits (SPLICED MIDDLE) + Raccoons (AFTER) accurately while reporting Squirrels = NOT IN CONTEXT! (When you leave Lab 1, all wildlife bricks automatically evict & unload cleanly.)',
        spotlight: '.chat-pane',
        cam: 'bus',
        tryLabel: '🐇 Swap Squirrels → Rabbits on GPU 0 & Ask Real WARMIND!',
        onEnter: () => { closeModals(); },
        onTry: async (s) => {
          if (s.activeScenario?.id !== 'wildlife' || s.bricks.mice?.state === 'vault' || s.bricks.raccoons?.state === 'vault') {
            await s.mountWildlifeSandwich();
          }
          await s.swapBrickInPlace('squirrels', 'rabbits');
          await s.sendLiveMessage('Check ONLY your currently mounted GPU KV bricks and reply in 4 short bullets: (1) Mice (GARAGE_GAP_MM / MOUSE_SEAL_MATERIAL)? (2) Squirrels (BAFFLE_DIAMETER_INCHES / BIRDSEED_ADDITIVE)? (3) Rabbits (FENCE_HEIGHT_INCHES / FAVORITE_CROP)? (4) Raccoons (COMPOST_LATCH_TYPE / RACCOON_VISIT_HOUR)? If an animal is not in context, say NOT IN CONTEXT.');
        },
      },
      {
        step: 'LAB 1 · STEP 4 / 4',
        title: 'Run A/B Benchmark: Append-Only vs. KVDeck Mid-Bus Swap',
        text: 'Finally, run POST /api/compare_live on live Blackwell GPU 0! Arm A sends Mice + Squirrels + Raccoons + "forget squirrels, talk about rabbits" as one classic append-only tape, while Arm B runs real /v1/kv/evict + mid-bus Rabbits splice. When you click Finish Lab or Close, every wildlife brick unloads cleanly from GPU 0 & your workspace!',
        concept: 'Old Way keeps all 9 squirrel pages stuck forever (and leaks them!). New KVDeck drops all 9 squirrel pages cleanly with 0 ghosts.',
        spotlight: '#btn-run-compare',
        cam: 'overview',
        tryLabel: '⚡ Run Real GPU 0 Old-vs-New Swap Proof Now',
        onEnter: (s) => { closeModals(); s.toggleContrast(true); },
        onTry: async (s) => {
          if (s.activeScenario?.id !== 'wildlife' || s.bricks.mice?.state === 'vault' || s.bricks.raccoons?.state === 'vault') {
            await s.mountWildlifeSandwich();
          }
          s.toggleContrast(true);
          await s.runLiveCompare();
        },
      },
    ],
  },
  {
    id: 'gpu_vram_map',
    icon: '🧬',
    level: 'Lab 2 · Hardware',
    lvlCls: 'beg',
    mins: '2 min',
    title: 'Inside 96 GiB Blackwell VRAM (Weights vs New vs Old Blocks)',
    desc: 'Inspect the real physical block graph of GPU 0: resident weights, Host-RAM Engram PLE, 109,888 FP8 KV pages, New-Way vs Old-Way blocks, and STATE_ROWS.',
    steps: [
      {
        step: 'LAB 2 · STEP 1 / 3',
        title: 'Where All 95.6 GiB of RTX PRO 6000 VRAM Actually Go',
        text: 'Open 🧬 GPU VRAM Map! Unlike synthetic demos, this reads live nvidia-smi, exact safetensors file sizes on disk (~20.2 GiB resident weights, while 20.0 GiB Engram PLE lives in Host RAM), CUDA graphs (~3.4 GiB), and the 71.26 GiB FP8 KV arena (109,888 × 64-token pages = 7.03M tokens).',
        concept: 'Helios pre-allocates the 71.26 GiB KV page pool at boot (like vLLM). Every 64-token KV page consumes exactly 696,320 bytes (~0.664 MiB).',
        spotlight: '#btn-vram',
        cam: 'overview',
        tryLabel: '🧬 Open Live 96 GiB GPU VRAM Block Graph',
        onEnter: () => { closeModals(); store.toggleContrast(false); openVramModal(); },
        onTry: () => { openVramModal(); },
      },
      {
        step: 'LAB 2 · STEP 2 / 3',
        title: 'New-Way KVDeck Blocks vs. Old-Way Append-Only Blocks',
        text: 'Inside the VRAM Map, compare the two live block pools: Green/Blue tiles are KVDeck New-Way modular 64-tok pages (clickable to jump straight into Block Explorer!), while Rose/Amber tiles show Old-Way append-only pages including stuck squirrel pages that classic chat can never unpin without invalidating the whole cache.',
        concept: 'Also watch STATE_ROWS Snapshots (out of 972): each mounted brick checkpoint uses a recurrent GDN snapshot slot freed when evicted.',
        spotlight: '#btn-refresh-vram',
        cam: 'bus',
        tryLabel: '↻ Refresh Live GPU Telemetry & Sync Bus',
        onEnter: () => { openVramModal(); },
        onTry: async (s) => { await s.syncLiveGpuBus('vram lab refresh'); await s.fetchGpuVramMap(); renderVramModal(); },
      },
      {
        step: 'LAB 2 · STEP 3 / 3',
        title: 'Decode the 3 Spatial Zones: Active GPU Bus vs Vault vs Curator',
        text: 'Back in 3D: ONLY bricks snapped onto the foreground green rail are active in GPU attention right now. Bricks behind on the Vault shelf (or orbiting in Bus + Orrery 3D) sit unmounted at 0 active tokens until you or the Curator mount them via POST /v1/kv/mount.',
        concept: 'Click any brick in the Vault or right dock to watch it extract/mount onto real GPU 0 and immediately appear in the VRAM Map!',
        spotlight: '.right-dock',
        cam: 'vault',
        tryLabel: '◎ Toggle Bus + Orrery 3D View',
        onEnter: (s) => { closeModals(); s.setMode('orrery'); },
        onTry: (s) => { s.setMode(s.mode === 'orrery' ? 'bench' : 'orrery'); },
      },
    ],
  },
  {
    id: 'midbus_surgery',
    icon: '⚡',
    level: 'Lab 3 · Live GPU',
    lvlCls: '',
    mins: '2 min',
    title: 'Live Mid-Bus Surgery (Splice Real Workspace File Into Middle)',
    desc: 'Inject real scripts/slot_broker.py (~4,000t) right between Slot 1 & Slot 2 via SM120 RoPE and prove WARMIND reads BEFORE, MIDDLE, and AFTER!',
    steps: [
      {
        step: 'LAB 3 · STEP 1 / 2',
        title: 'Pick Any Real Workspace File & Choose a Middle Slot',
        text: 'In classic LLMs, inserting a multi-thousand-token file in the middle invalidates every downstream KV token. KVDeck extracts just the new file and shifts downstream keys in VRAM via SM120 RoPE in ~0.3–1.2 ms.',
        concept: 'Open the File Injector to browse real files in the active workspace or paste your own verification canary.',
        spotlight: '#btn-inject',
        cam: 'bus',
        tryLabel: '＋ Open Real Workspace File Injector',
        onEnter: (s) => { closeModals(); s.toggleContrast(false); s.setMode('bench'); },
        onTry: () => { openInjectModal(2); },
      },
      {
        step: 'LAB 3 · STEP 2 / 2',
        title: 'Splice kvlink/ecs.py Into Slot #2 & Ask Real WARMIND',
        text: 'Click below to inject real kvlink/ecs.py (~2,200t) into Slot #2 (between expressions.py and aggregates.py) on GPU 0 and immediately ask live WARMIND about both a class inside kvlink/ecs.py AND QUERY_ENGINE_CODENAME in query.py (shifted downstream via RoPE).',
        concept: 'Every token and latency badge in the chat card is measured live from the backend with max_tokens=65536.',
        spotlight: '.chat-pane',
        cam: 'bus',
        tryLabel: '▶ Splice kvlink/ecs.py & Ask Live WARMIND',
        onEnter: () => { closeModals(); },
        onTry: async (s) => {
          try {
            const r = await fetch('/api/file?path=kvlink/ecs.py');
            const d = await r.json();
            if (d.content) {
              await s.injectCustomBrick({
                name: 'ecs.py',
                file: d.path,
                content: d.content,
                insertIndex: 2,
                makeHot: false,
                reason: 'Lab 3 live mid-bus RoPE splice',
              });
              await s.sendLiveMessage('Reply in 2 concise bullets from mounted KV: (1) What primary classes are defined in kvlink/ecs.py (injected in the middle)? (2) What is QUERY_ENGINE_CODENAME in query.py (shifted after it)?');
            }
          } catch (e) { toast('Live splice error: ' + e.message); }
        },
      },
    ],
  },
  {
    id: 'cow_edits',
    icon: '🔥',
    level: 'Lab 4 · Live GPU',
    lvlCls: '',
    mins: '2 min',
    title: 'Ghost-Free Live In-Place Edits on Blackwell GPU 0',
    desc: 'Edit query.py directly in active GPU memory, re-extract only the changed brick, and ask live WARMIND to confirm 0 stale ghosts.',
    steps: [
      {
        step: 'LAB 4 · STEP 1 / 2',
        title: 'Edit query.py Verbatim & Live-Sync Onto GPU 0',
        text: 'Click below to open the Full Brick Editor for query.py. Change QUERY_ENGINE_CODENAME (for example to "BLACKFORGE_ORM_V99") and click "⚡ Save & Live-Sync Into GPU KV" — only query.py re-extracts while all earlier bricks stay untouched!',
        concept: 'Unlike classic chat logs where old file versions linger in history and cause ghost-edit bugs, KVDeck replaces the brick cleanly in VRAM.',
        spotlight: '#btn-xray',
        cam: 'bus',
        tryLabel: '✎ Open Live Editor for query.py',
        onEnter: (s) => { closeModals(); s.toggleContrast(false); s.setMode('bench'); },
        onTry: () => { openXrayModal('edit', 'query'); },
      },
      {
        step: 'LAB 4 · STEP 2 / 2',
        title: 'Verify Your Live Edit With Real WARMIND',
        text: 'Ask live WARMIND right now what QUERY_ENGINE_CODENAME and MAX_SUBQUERY_DEPTH are set to in query.py — and confirm it sees ONLY your updated revision with zero stale values.',
        concept: 'Watch the live GPU mount latency and H_top20 entropy sparkline update as WARMIND streams back.',
        spotlight: '.composer',
        cam: 'bus',
        tryLabel: '💬 Ask Live WARMIND for Updated Codename',
        onEnter: () => { closeModals(); },
        onTry: (s) => { s.sendLiveMessage('Check your mounted query.py brick right now: what is the exact value of QUERY_ENGINE_CODENAME and MAX_SUBQUERY_DEPTH? Reply in 1 line.'); },
      },
    ],
  },
  {
    id: 'parallel_lenses',
    icon: '◈',
    level: 'Lab 5 · Real C=4',
    lvlCls: 'adv',
    mins: '3 min',
    title: 'Real Shared-VRAM Parallel Fan-Out on GPU 0',
    desc: 'Fire real concurrent Helios requests sharing one T0 base prefix across multiple specialist bricks and watch real per-lane tok/s stream live!',
    steps: [
      {
        step: 'LAB 5 · STEP 1 / 2',
        title: 'Launch Real Concurrent Shared-Prefix Lanes on Helios :8010',
        text: 'Click below to fire POST /api/fanout — spawning real concurrent requests on your Blackwell GPU 0 sharing Brick 0 while each lane mounts a different specialist module (query.py, compiler.py, expressions.py, aggregates.py).',
        concept: 'Zero fake progress bars: every lane reports its real GPU compose_ms, real TTFT, real decode tok/s, and real WARMIND specialist finding!',
        spotlight: '#act-fanout',
        cam: 'fanout',
        tryLabel: '◈ Launch Real C=4 GPU 0 Fan-Out Now',
        onEnter: (s) => { closeModals(); s.toggleContrast(false); s.setMode('bench'); },
        onTry: (s) => { s.triggerFanout(); },
      },
      {
        step: 'LAB 5 · STEP 2 / 2',
        title: 'Inspect Live GPU Cue Sheet & Orrery KVReceipt',
        text: 'Every real mount, eviction, edit, and fan-out records timestamped receipts in the right dock (compatible with Orrery & future DAG post-training pipelines).',
        concept: 'Click "KVReceipt JSON" or "Live GPU Cues" in the bottom-right dock to inspect the exact structured trace.',
        spotlight: '.right-dock',
        cam: 'overview',
        tryLabel: '📋 Open Live KVReceipt JSON',
        onEnter: (s) => { s.dockTab = 'receipt'; renderDock(); },
        onTry: (s) => { s.dockTab = 'receipt'; renderDock(); toast('Showing live Orrery-compatible KVReceipt JSON'); },
      },
    ],
  },
  {
    id: 'master_ui',
    icon: '🛠️',
    level: 'Lab 6 · Workspace',
    lvlCls: 'beg',
    mins: '2 min',
    title: 'Focus 2D (0% WebGL), Time-Machine & Draggable Panels',
    desc: 'Switch to zero-GPU Focus 2D mode, snap back to historical per-turn KVReceipts, and arrange draggable panels.',
    steps: [
      {
        step: 'LAB 6 · STEP 1 / 3',
        title: 'Zero-Overhead Focus 2D (0% GPU) ↔ 3D Spatial',
        text: 'Click "Focus 2D (0% GPU)" in the top bar to completely dispose WebGL while keeping the live GPU VRAM summary, active bus, Vault, and real chat 100% functional.',
        concept: 'One event-sourced store feeds Focus 2D, Silicon Bench 3D, and Bus + Orrery 3D seamlessly.',
        spotlight: '.mode-switch',
        cam: 'overview',
        tryLabel: '◻ Toggle Focus 2D (0% GPU) ↔ 3D',
        onEnter: (s) => { closeModals(); s.toggleContrast(false); },
        onTry: (s) => { s.setMode(s.mode === '2d' ? 'bench' : '2d'); },
      },
      {
        step: 'LAB 6 · STEP 2 / 3',
        title: 'Per-Turn Time-Machine X-Ray',
        text: 'Every message in the left chat log carries a clickable "🔍 receipt" pill. Clicking it snaps the lens back to the exact bricks mounted on that turn.',
        concept: 'Click below to snap to Turn 1\'s exact KVReceipt snapshot (click again to return to live).',
        spotlight: '.chat-pane',
        cam: 'overview',
        tryLabel: '🔍 Snap to Turn 1 Historical Receipt',
        onEnter: (s) => { if (s.mode === '2d') s.setMode('bench'); },
        onTry: (s) => { if (s.snapshotTurnId) s.exitSnapshot(); else s.inspectTurnSnapshot('turn_01'); },
      },
      {
        step: 'LAB 6 · STEP 3 / 3',
        title: 'Drag Any Floating Window & Explore Freely!',
        text: 'Every panel (Tutorials, GPU VRAM Map, Block Explorer, Old vs New Proof, File Injector, and Fan-Out Results) can be dragged by its ⋮⋮ header or double-clicked to snap back. Press Esc anytime to close overlays.',
        concept: 'You\'re all set — jump into any lab or chat directly with live WARMIND on GPU 0!',
        spotlight: '#dir-drag-handle',
        cam: 'overview',
        tryLabel: '📚 Back to All 6 Real GPU Labs',
        onEnter: (s) => { s.exitSnapshot(); },
        onTry: () => { showTutorialCatalog(); },
      },
    ],
  },
];

class KVWorkspaceStore {
  constructor() {
    this.mode = 'bench';
    this.slowMo = false;
    this.bricks = structuredClone(INITIAL_BRICKS);
    this.turns = structuredClone(INITIAL_TURNS);
    this.nextTurnNum = 4;
    this.selectedBrickId = 'query';
    this.dockTab = 'vault';
    this.snapshotTurnId = null;
    this.savedLiveBricks = null;

    this.heliosLive = false;
    this.heliosModel = null;
    this.gpuMetrics = {};
    this.vramMap = null;
    this.brickPageMap = {};
    this.highlightedBrickId = null;
    this.highlightedPages = null;
    this.streaming = false;

    this.lastComposeMs = null;
    this.lastTtftMs = null;
    this.activeDecodeTps = null;
    this.concurrency = 1;
    this.h20History = [];
    this.cues = [
      { t: '00:00.00', ev: 'boot', detail: 'Connecting to Helios :8010 on GPU 0' },
    ];
    this.eventSeq = 1;
    this.startWall = performance.now();

    this.patchPulse = 0;
    this.mountFlash = 0;
    this.binderPulse = 0.6;
    this.fanout = {
      active: false,
      running: false,
      wallS: 0,
      lanes: [],
    };
    this.compareRunning = false;
    this.compareStartTs = 0;
    this.lastCompareResult = null;
    this.activeScenario = null; // { id, title, brickIds, savedBricks, savedSelectedBrickId }

    this.directorIdx = -1;
    this.listeners = new Set();
  }

  onChange(fn) { this.listeners.add(fn); }
  emit() { for (const fn of this.listeners) fn(this); }

  relTime() {
    const s = (performance.now() - this.startWall) / 1000;
    const m = Math.floor(s / 60);
    const rem = (s % 60).toFixed(2).padStart(5, '0');
    return `${String(m).padStart(2, '0')}:${rem}`;
  }

  logCue(ev, detail) {
    this.eventSeq += 1;
    this.cues.unshift({ t: this.relTime(), ev, detail });
    if (this.cues.length > 40) this.cues.pop();
  }

  getActiveBricks() {
    const list = Object.values(this.bricks).filter((b) => b.state === 'mounted' || b.state === 'hot');
    list.sort((a, b) => {
      const rank = (x) => (x.table === 'T0' ? 0 : x.state === 'hot' ? 2 : 1);
      if (rank(a) !== rank(b)) return rank(a) - rank(b);
      return a.slotOrder - b.slotOrder;
    });
    return list;
  }

  getVaultBricks() {
    return Object.values(this.bricks)
      .filter((b) => b.state === 'vault')
      .sort((a, b) => a.slotOrder - b.slotOrder);
  }

  getActiveTokens() {
    return this.getActiveBricks().reduce((acc, b) => acc + b.tokens, 0);
  }

  getActiveTokenSpans() {
    let pos = 0;
    return this.getActiveBricks().map((b, idx) => {
      const start = pos;
      const end = pos + b.tokens;
      pos = end;
      const pm = this.brickPageMap[b.id] || null;
      return { slot: idx, brick: b, start, end, pageMeta: pm };
    });
  }

  applyBrickMeta(brickMeta) {
    if (!Array.isArray(brickMeta)) return;
    const nextMap = {};
    for (const bm of brickMeta) {
      nextMap[bm.id] = bm;
      if (this.bricks[bm.id] && bm.tokens) {
        this.bricks[bm.id].tokens = bm.tokens;
      }
    }
    this.brickPageMap = nextMap;
  }

  getReceiptJSON() {
    const active = this.getActiveBricks();
    const vault = this.getVaultBricks();
    return {
      event_id: `evt_${String(this.eventSeq).padStart(4, '0')}`,
      turn_id: this.snapshotTurnId || `turn_${this.nextTurnNum - 1}_live`,
      engine: this.heliosLive ? `LIVE: ${this.heliosModel}` : 'OFFLINE',
      compose_ms: this.lastComposeMs !== null ? Number(this.lastComposeMs.toFixed(2)) : null,
      ttft_ms: this.lastTtftMs !== null ? Number(this.lastTtftMs.toFixed(1)) : null,
      total_gpu_tokens: this.getActiveTokens(),
      budget_tokens: 196608,
      compose_mode: 'naive_last',
      concurrency: this.concurrency,
      mounted: active.map((b, idx) => {
        const pm = this.brickPageMap[b.id];
        return {
          slot: idx,
          brick_id: b.id,
          file: b.file,
          table: b.state === 'hot' ? 'T2' : b.table,
          tokens: b.tokens,
          gpu_pages: pm ? `${pm.page_start}..${pm.page_end - 1} (${pm.pages} × 64t)` : 'pending_sync',
          rev: b.rev,
          pinned: b.pinned,
        };
      }),
      vault_archived_count: vault.length,
      compactions_performed: 0,
    };
  }

  async checkHeliosHealth() {
    try {
      const r = await fetch('/api/health');
      const d = await r.json();
      this.heliosLive = Boolean(d.live);
      this.heliosModel = d.model_id || null;
      this.gpuMetrics = d.gpu_metrics || {};
    } catch {
      this.heliosLive = false;
      this.heliosModel = null;
      this.gpuMetrics = {};
    }
    this.emit();
    return this.heliosLive;
  }

  async fetchGpuVramMap() {
    try {
      const r = await fetch('/api/gpu_vram_map');
      if (r.ok) {
        const d = await r.json();
        this.vramMap = d;
        if (d.session_alloc?.new_way_bricks?.length && !Object.keys(this.brickPageMap).length) {
          this.applyBrickMeta(d.session_alloc.new_way_bricks);
        }
        this.gpuMetrics = {
          ...this.gpuMetrics,
          flare_total_kv_pages: d.total_kv_pages,
          flare_free_kv_pages: d.free_kv_pages,
          flare_cached_kv_pages: d.cached_kv_pages,
          flare_cached_kv_tokens: (d.cached_kv_pages || 0) * (d.kv_page_tokens || 64),
          flare_snapshot_capacity: d.snapshot_capacity,
          flare_free_snapshots: d.free_snapshots,
          flare_active_requests: d.active_requests,
          flare_free_request_slots: d.free_request_slots,
        };
        this.emit();
        renderVramModalIfOpen();
        return d;
      }
    } catch (e) {
      console.warn('fetchGpuVramMap error:', e);
    }
    return null;
  }

  async syncLiveGpuBus(reason = 'sync') {
    if (!this.heliosLive) {
      await this.checkHeliosHealth();
      if (!this.heliosLive) return null;
    }
    try {
      const r = await fetch('/api/kv/sync', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ active_bricks: this.getActiveBricks() }),
      });
      const d = await r.json();
      if (r.ok && !d.error) {
        this.lastComposeMs = d.compose_ms;
        this.applyBrickMeta(d.brick_meta || []);
        if (d.gpu_metrics) this.gpuMetrics = d.gpu_metrics;
        if (d.gpu_vram_map) this.vramMap = d.gpu_vram_map;
        this.logCue('gpu.kv_mount', `${reason}: GPU compose=${d.compose_ms.toFixed(2)} ms (${d.total_tokens}t, ${d.total_pages} pages, extract=${d.extract_total_ms.toFixed(0)} ms)`);
        this.emit();
        renderVramModalIfOpen();
        renderXrayModalIfOpen();
        return d;
      } else {
        toast(`Helios GPU sync error: ${d.error || r.status}`);
      }
    } catch (e) {
      toast(`Helios GPU sync error: ${e.message}`);
    }
    return null;
  }

  setMode(mode) {
    if (this.mode === mode) return;
    this.mode = mode;
    this.logCue('lens.mode', `Switched renderer → ${mode === '2d' ? 'Focus 2D (0% WebGL)' : mode === 'bench' ? 'Silicon Bench 3D' : 'Bus + Orrery 3D'}`);
    this.emit();
  }

  selectBrick(id) {
    if (this.bricks[id]) {
      this.selectedBrickId = id;
      this.emit();
    }
  }

  setHighlight(brickId, pageRange = null) {
    this.highlightedBrickId = brickId;
    this.highlightedPages = pageRange;
    if (spatial.running) spatial.syncLayout();
  }

  rebalanceSlotOrders(orderedActiveIds) {
    orderedActiveIds.forEach((id, idx) => {
      if (this.bricks[id]) this.bricks[id].slotOrder = idx;
    });
  }

  async injectCustomBrick({ name, file, content, insertIndex, makeHot = false, reason = 'Manual Mid-Bus Injection' }) {
    this.exitSnapshot(true);
    const cleanId = 'inj_' + name.replace(/[^a-zA-Z0-9]+/g, '_').toLowerCase().slice(0, 18) + '_' + Math.floor(Math.random() * 900 + 100);
    const activeBefore = this.getActiveBricks();
    const t1List = activeBefore.filter((b) => b.table !== 'T0' && b.state !== 'hot').map((b) => b.id);
    const hotBrick = activeBefore.find((b) => b.state === 'hot');

    const newBrick = {
      id: cleanId,
      name,
      file: file || name,
      table: makeHot ? 'T2' : 'T1',
      tokens: Math.max(64, Math.round(content.length / 3.8)),
      rev: 1,
      pinned: false,
      state: makeHot ? 'hot' : 'mounted',
      slotOrder: 1,
      force_gpu: content.length >= 900,
      reason,
      desc: `Injected live into GPU KV Bus at slot #${insertIndex}.`,
      content,
    };

    if (makeHot && hotBrick) {
      hotBrick.state = 'mounted';
      t1List.push(hotBrick.id);
    }

    this.bricks[cleanId] = newBrick;
    if (!makeHot) {
      const t1Idx = Math.max(0, Math.min(t1List.length, insertIndex - 1));
      t1List.splice(t1Idx, 0, cleanId);
    }
    const fullOrder = ['b0_map', ...t1List, ...(makeHot ? [cleanId] : hotBrick ? [hotBrick.id] : [])];
    this.rebalanceSlotOrders(fullOrder);

    this.selectedBrickId = cleanId;
    this.mountFlash = 1.0;
    this.binderPulse = 1.0;
    this.logCue('bus.injected', `Splicing ${name} at slot #${insertIndex} (~${newBrick.tokens}t) on GPU 0`);
    this.emit();

    const syncRes = await this.syncLiveGpuBus(`inject ${name} @ slot #${insertIndex}`);
    if (syncRes) {
      toast(`✓ Live GPU Mounted ${name} at Slot #${insertIndex} (extract ${syncRes.extract_total_ms.toFixed(0)}ms · mount ${syncRes.compose_ms.toFixed(2)}ms · ${syncRes.total_pages} pages)`);
    }
    return newBrick;
  }

  async updateBrickContent(id, newContent) {
    const b = this.bricks[id];
    if (!b) return null;
    this.exitSnapshot(true);
    b.content = newContent;
    b.rev += 1;
    b.tokens = Math.max(64, Math.round(newContent.length / 3.8));
    this.patchPulse = 1.0;
    this.binderPulse = 1.0;
    this.logCue('cow.edit_text', `Re-extracting edited ${b.name} → v${b.rev} on GPU 0`);
    this.emit();

    const syncRes = await this.syncLiveGpuBus(`edit ${b.name} v${b.rev}`);
    if (syncRes) {
      const pm = this.brickPageMap[b.id];
      toast(`⚡ Live GPU Rebuilt ${b.name} v${b.rev} (${pm ? `${pm.pages} × 64t pages` : `${b.tokens}t`} · mount ${syncRes.compose_ms.toFixed(2)} ms)`);
    }
    return syncRes;
  }

  async mountBrick(id) {
    const b = this.bricks[id];
    if (!b || b.state !== 'vault') return null;
    this.exitSnapshot(true);
    b.state = 'mounted';
    const t1s = this.getActiveBricks().filter((x) => x.table !== 'T0' && x.state !== 'hot').map((x) => x.id);
    const hot = this.getActiveBricks().find((x) => x.state === 'hot');
    this.rebalanceSlotOrders(['b0_map', ...t1s, ...(hot ? [hot.id] : [])]);
    this.mountFlash = 1.0;
    this.binderPulse = 1.0;
    this.selectedBrickId = id;
    this.logCue('bus.mounted', `Mounting +${b.name} on real GPU 0`);
    this.emit();
    const res = await this.syncLiveGpuBus(`mount ${b.name}`);
    if (res) {
      const pm = this.brickPageMap[b.id];
      toast(`✓ Mounted ${b.name} on GPU 0 in ${res.compose_ms.toFixed(2)} ms (${pm ? `Pages P${pm.page_start}..P${pm.page_end - 1}` : `${b.tokens}t`})`);
    }
    return res;
  }

  async evictBrick(id) {
    const b = this.bricks[id];
    if (!b || b.table === 'T0' || b.pinned || b.state === 'vault') {
      toast('Pinned T0 Anchor stays locked at pos=0 (Law #1)');
      return null;
    }
    this.exitSnapshot(true);
    const wasHot = b.state === 'hot';
    b.state = 'vault';
    if (wasHot) {
      const cand = this.getActiveBricks().filter((x) => x.table !== 'T0').pop();
      if (cand) cand.state = 'hot';
    }
    if (this.highlightedBrickId === id) this.setHighlight(null, null);
    this.binderPulse = 0.85;
    this.logCue('bus.paged_out', `Evicting −${b.name} from GPU 0 via /v1/kv/evict`);
    this.emit();

    let evData = null;
    try {
      const er = await fetch('/api/kv/evict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ brick_id: id }),
      });
      evData = await er.json();
      if (evData.gpu_vram_map) this.vramMap = evData.gpu_vram_map;
      this.logCue('gpu.evict', `POST /v1/kv/evict(${id}): unpinned ${evData.evicted || 0} GPU brick(s), free_snapshots Δ=${evData.delta_free_snapshots >= 0 ? '+' : ''}${evData.delta_free_snapshots || 0}`);
    } catch (e) {
      toast(`GPU evict call failed: ${e.message}`);
    }

    // Immediately remount remaining bricks so GPU active sequence & VRAM map drop the evicted pages!
    const remount = await this.syncLiveGpuBus(`remount after evict ${b.name}`);
    toast(`🗑 Evicted ${b.name} on GPU 0 (unpinned ${evData?.evicted || 0} BrickRegistry entry · bus now ${remount ? `${remount.total_pages} pages / ${remount.total_tokens}t` : 'synced'})`);
    return { evData, remount };
  }

  async loadScenario(scenarioId = 'wildlife', autoMount = true) {
    if (this.activeScenario?.id === scenarioId) {
      if (autoMount && scenarioId === 'wildlife') {
        await this.mountWildlifeSandwich();
      }
      return this.activeScenario;
    }
    if (this.activeScenario) {
      await this.unloadScenario('switching scenario');
    }
    this.exitSnapshot(true);

    if (scenarioId === 'wildlife') {
      const savedBricks = structuredClone(this.bricks);
      const savedSelectedBrickId = this.selectedBrickId;
      const scenarioBricks = structuredClone(WILDLIFE_SCENARIO_BRICKS);
      const brickIds = Object.keys(scenarioBricks);
      for (const [k, v] of Object.entries(scenarioBricks)) {
        this.bricks[k] = v;
      }
      this.activeScenario = {
        id: 'wildlife',
        title: 'Mice → Squirrels → Raccoons / Rabbits Swap Lab',
        brickIds,
        savedBricks,
        savedSelectedBrickId,
      };
      this.logCue('scenario.load', `Loaded isolated tutorial scenario: ${this.activeScenario.title}`);
      this.emit();
      if (autoMount) {
        await this.mountWildlifeSandwich();
      }
      return this.activeScenario;
    }
    return null;
  }

  async unloadScenario(reason = 'left tutorial') {
    if (!this.activeScenario) return;
    const sc = this.activeScenario;
    this.activeScenario = null;
    this.exitSnapshot(true);
    this.setHighlight(null, null);

    // Physically evict every scenario brick from Helios BrickRegistry on GPU 0!
    const evictIds = [...sc.brickIds];
    for (const bid of evictIds) {
      try {
        await fetch('/api/kv/evict', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ brick_id: bid }),
        });
      } catch { /* best-effort cleanup */ }
    }

    // Restore exact pre-tutorial workspace bricks cleanly (zero pollution left behind!)
    this.bricks = structuredClone(sc.savedBricks);
    this.selectedBrickId = this.bricks[sc.savedSelectedBrickId] ? sc.savedSelectedBrickId : 'query';
    this.mountFlash = 0.8;
    this.logCue('scenario.unload', `Unloaded "${sc.title}" (${reason}) — evicted ${evictIds.length} scenario bricks from GPU 0 & restored clean workspace`);
    this.emit();
    renderXrayModalIfOpen();

    // Remount restored clean workspace onto GPU 0 so VRAM map & active pages reflect the clean state!
    const res = await this.syncLiveGpuBus('restore clean workspace after scenario unload');
    toast(`🧹 Unloaded tutorial scenario & restored clean GPU 0 workspace${res ? ` (${res.total_pages} pg · ${res.compose_ms.toFixed(2)} ms)` : ''}`);
  }

  async mountWildlifeSandwich() {
    this.exitSnapshot(true);
    if (!this.bricks.mice || !this.bricks.squirrels || !this.bricks.raccoons || !this.bricks.rabbits) {
      await this.loadScenario('wildlife', false);
    }
    // Mount Mice -> Squirrels -> Raccoons cleanly in exact positional order (Rabbits stays in Vault ready to swap in!)
    if (this.bricks.rabbits) this.bricks.rabbits.state = 'vault';
    for (const id of ['mice', 'squirrels', 'raccoons']) {
      if (this.bricks[id]) this.bricks[id].state = 'mounted';
    }
    const others = this.getActiveBricks()
      .filter((x) => x.table !== 'T0' && x.state !== 'hot' && !['mice', 'squirrels', 'raccoons', 'rabbits'].includes(x.id))
      .map((x) => x.id);
    const hot = this.getActiveBricks().find((x) => x.state === 'hot');
    this.rebalanceSlotOrders(['b0_map', ...others, 'mice', 'squirrels', 'raccoons', ...(hot ? [hot.id] : [])]);
    this.selectedBrickId = 'squirrels';
    this.mountFlash = 1.0;
    this.binderPulse = 1.0;
    this.logCue('wildlife.mount', 'Mounted real GPU sequence: 🐭 Mice → 🐿️ Squirrels (middle) → 🦝 Raccoons');
    this.emit();
    const res = await this.syncLiveGpuBus('mount mice -> squirrels -> raccoons');
    if (res) {
      const mPg = this.brickPageMap.mice;
      const sPg = this.brickPageMap.squirrels;
      const rPg = this.brickPageMap.raccoons;
      toast(`✓ Mounted on GPU 0 (${res.compose_ms.toFixed(2)} ms): 🐭 P${mPg?.page_start ?? '?'}..P${(mPg?.page_end ?? 1) - 1} → 🐿️ P${sPg?.page_start ?? '?'}..P${(sPg?.page_end ?? 1) - 1} → 🦝 P${rPg?.page_start ?? '?'}..P${(rPg?.page_end ?? 1) - 1}`);
    }
    return res;
  }

  async swapBrickInPlace(oldId, newId) {
    const oldB = this.bricks[oldId];
    const newB = this.bricks[newId];
    if (!oldB || !newB) return null;
    this.exitSnapshot(true);

    // Record exact positional order BEFORE evicting oldId so newId lands in that exact middle slot!
    const curOrder = this.getActiveBricks().map((x) => x.id);
    const oldIdx = curOrder.indexOf(oldId);
    let nextOrder = curOrder.filter((id) => id !== oldId && id !== newId);
    if (oldIdx >= 1) {
      nextOrder.splice(Math.min(oldIdx, nextOrder.length), 0, newId);
    } else {
      const raccIdx = nextOrder.indexOf('raccoons');
      const insAt = raccIdx >= 1 ? raccIdx : Math.max(1, nextOrder.length - 1);
      nextOrder.splice(insAt, 0, newId);
    }

    oldB.state = 'vault';
    newB.state = 'mounted';
    this.rebalanceSlotOrders(nextOrder);
    this.selectedBrickId = newId;
    if (this.highlightedBrickId === oldId) this.setHighlight(null, null);
    this.mountFlash = 1.0;
    this.patchPulse = 1.0;
    this.binderPulse = 1.0;
    this.logCue('bus.swap_mid', `Evicting ${oldB.name} & splicing ${newB.name} right into its middle GPU slot!`);
    this.emit();

    let evData = null;
    try {
      const er = await fetch('/api/kv/evict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ brick_id: oldId }),
      });
      evData = await er.json();
    } catch (e) {
      toast(`GPU evict error: ${e.message}`);
    }

    const res = await this.syncLiveGpuBus(`swap ${oldB.name} -> ${newB.name} in-place`);
    if (res) {
      const newPg = this.brickPageMap[newId];
      toast(`✓ Swapped ${oldB.name} → ${newB.name} IN-PLACE on GPU 0! (evicted=${evData?.evicted || 0}, mount=${res.compose_ms.toFixed(2)} ms, ${newB.name} @ P${newPg?.page_start ?? '?'}..P${(newPg?.page_end ?? 1) - 1})`);
    }
    return { evData, res };
  }

  async promoteToHot(id) {
    const b = this.bricks[id];
    if (!b || b.table === 'T0') return;
    this.exitSnapshot(true);
    for (const other of Object.values(this.bricks)) {
      if (other.state === 'hot') other.state = 'mounted';
    }
    b.state = 'hot';
    const t1s = this.getActiveBricks().filter((x) => x.table !== 'T0' && x.state !== 'hot').map((x) => x.id);
    this.rebalanceSlotOrders(['b0_map', ...t1s, b.id]);
    this.selectedBrickId = id;
    this.mountFlash = 1.0;
    this.binderPulse = 1.0;
    this.logCue('law8.promote_hot', `Promoted ${b.name} → T2 Hot Dock`);
    this.emit();
    const res = await this.syncLiveGpuBus(`promote ${b.name}`);
    toast(`Promoted ${b.name} to T2 Hot Dock${res ? ` (GPU mount ${res.compose_ms.toFixed(2)} ms)` : ''}`);
  }

  togglePin(id) {
    const b = this.bricks[id];
    if (!b || b.table === 'T0') return;
    b.pinned = !b.pinned;
    this.logCue('curator.feedback', `${b.pinned ? 'Pinned' : 'Unpinned'} ${b.name}`);
    toast(`${b.pinned ? 'Pinned' : 'Unpinned'} ${b.name}`);
    this.emit();
  }

  async triggerCowPatch() {
    this.exitSnapshot(true);
    let hot = Object.values(this.bricks).find((b) => b.state === 'hot');
    if (!hot) {
      this.bricks.query.state = 'hot';
      hot = this.bricks.query;
    }
    hot.rev += 1;
    const stamp = `# LIVE_COW_PATCH_REV = v${hot.rev} (patched at ${this.relTime()})\n`;
    if (hot.content.startsWith('# LIVE_COW_PATCH_REV')) {
      hot.content = hot.content.replace(/^# LIVE_COW_PATCH_REV.*\n/, stamp);
    } else {
      hot.content = stamp + hot.content;
    }
    this.patchPulse = 1.0;
    this.binderPulse = 1.0;
    this.selectedBrickId = hot.id;
    this.logCue('cow.patched', `Live GPU rebuild ${hot.name} → v${hot.rev}`);
    this.emit();
    const res = await this.syncLiveGpuBus(`CoW patch ${hot.name} v${hot.rev}`);
    if (res) {
      toast(`⚡ Live GPU Patched ${hot.name} → v${hot.rev} (extract ${res.extract_total_ms.toFixed(0)} ms · mount ${res.compose_ms.toFixed(2)} ms)`);
    }
  }

  async triggerFanout() {
    this.exitSnapshot(true);
    if (this.fanout.running) {
      toast('Real GPU 0 fan-out already running…');
      return;
    }
    const baseBricks = [this.bricks.b0_map];
    const specIds = ['query', 'compiler', 'expressions', 'aggregates'].filter((id) => this.bricks[id]);
    const specBricks = specIds.map((id) => this.bricks[id]);

    this.fanout = {
      active: true,
      running: true,
      wallS: 0,
      lanes: specBricks.map((b, i) => ({
        lane: i,
        brick: b.name,
        status: 'queued',
        prog: 0.12,
        compose_ms: null,
        ttft_ms: null,
        decode_tps: null,
        tokens: 0,
        answer: 'Mounting shared T0 + specialist brick on GPU 0…',
      })),
    };
    this.concurrency = specBricks.length;
    this.logCue('branch.fanout', `Launching ${specBricks.length} real concurrent shared-VRAM lanes on Helios GPU 0`);
    document.getElementById('fanout-panel')?.classList.add('visible');
    renderFanoutPanel();
    this.emit();

    try {
      const resp = await fetch('/api/fanout', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          base_bricks: baseBricks,
          specialist_bricks: specBricks,
          question: 'In 1 short sentence, what key class or constant is defined in your hot specialist brick and how does it relate to contains_over_clause?',
        }),
      });
      if (!resp.ok || !resp.body) throw new Error(`HTTP ${resp.status}`);
      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buf = '';

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        let idx;
        while ((idx = buf.indexOf('\n\n')) !== -1) {
          const block = buf.slice(0, idx);
          buf = buf.slice(idx + 2);
          let evName = 'message';
          let dataStr = '';
          for (const ln of block.split('\n')) {
            if (ln.startsWith('event:')) evName = ln.slice(6).trim();
            else if (ln.startsWith('data:')) dataStr += ln.slice(5).trim();
          }
          if (!dataStr) continue;
          const payload = JSON.parse(dataStr);

          if (evName === 'lane_mount') {
            const l = this.fanout.lanes[payload.lane];
            if (l) {
              l.status = 'decoding';
              l.prog = 0.48;
              l.compose_ms = payload.compose_ms;
              l.answer = `Mounted (${payload.compose_ms} ms, ${payload.total_tokens}t) — decoding on GPU 0…`;
            }
            renderFanoutPanel();
            this.emit();
          } else if (evName === 'lane_done') {
            const l = this.fanout.lanes[payload.lane];
            if (l) {
              l.status = 'done';
              l.prog = 1.0;
              l.compose_ms = payload.compose_ms;
              l.ttft_ms = payload.ttft_ms;
              l.decode_tps = payload.decode_tps;
              l.tokens = payload.tokens;
              l.wall_s = payload.wall_s;
              l.answer = payload.answer || '(empty)';
            }
            const doneTps = this.fanout.lanes.filter((x) => x.decode_tps).reduce((a, x) => a + x.decode_tps, 0);
            if (doneTps > 0) this.activeDecodeTps = Math.round(doneTps);
            this.logCue('branch.lane_done', `Lane ${payload.lane + 1} (${payload.brick}): ${payload.decode_tps} tok/s, TTFT ${payload.ttft_ms} ms`);
            renderFanoutPanel();
            this.emit();
          } else if (evName === 'lane_error') {
            const l = this.fanout.lanes[payload.lane];
            if (l) {
              l.status = 'error';
              l.prog = 1.0;
              l.answer = `Error: ${payload.error}`;
            }
            renderFanoutPanel();
            this.emit();
          } else if (evName === 'done') {
            this.fanout.running = false;
            this.fanout.wallS = payload.wall_s || 0;
            this.concurrency = 1;
            if (payload.gpu_vram_map) this.vramMap = payload.gpu_vram_map;
            this.logCue('branch.done', `Completed ${payload.lanes || 0} real concurrent GPU 0 lanes in ${this.fanout.wallS}s`);
            toast(`✓ Real C=${payload.lanes || 0} GPU Fan-Out finished in ${this.fanout.wallS}s!`);
            renderFanoutPanel();
            renderVramModalIfOpen();
            this.emit();
          }
        }
      }
    } catch (e) {
      this.fanout.running = false;
      this.concurrency = 1;
      toast(`Real GPU fan-out failed: ${e.message}`);
      renderFanoutPanel();
      this.emit();
    }
  }

  async runLiveCompare(customQuestion = null) {
    if (this.compareRunning) return null;
    this.exitSnapshot(true);
    this.compareRunning = true;
    this.compareStartTs = performance.now();
    const qInput = document.getElementById('compare-question');
    const question = customQuestion || qInput?.value?.trim() || 'Check ONLY what is in your context right now and reply in 4 short bullets: (1) Mice (GARAGE_GAP_MM / MOUSE_SEAL_MATERIAL)? (2) Squirrels (BAFFLE_DIAMETER_INCHES / BIRDSEED_ADDITIVE)? (3) Rabbits (FENCE_HEIGHT_INCHES / FAVORITE_CROP)? (4) Raccoons (COMPOST_LATCH_TYPE / RACCOON_VISIT_HOUR)? If an animal is not in context, say NOT IN CONTEXT.';
    renderContrastModal();

    const tick = setInterval(() => {
      if (!this.compareRunning) { clearInterval(tick); return; }
      const stEl = document.getElementById('compare-status');
      const elapsed = ((performance.now() - this.compareStartTs) / 1000).toFixed(1);
      const act = this.gpuMetrics?.flare_active_requests;
      const free = this.gpuMetrics?.flare_free_request_slots;
      const slotNote = act !== undefined && free !== undefined ? ` · GPU 0 load: ${act}/${act + free} slots` : '';
      if (stEl) {
        stEl.className = 'compare-status running';
        stEl.innerHTML = `⏳ Running live A/B comparison on GPU 0 (${elapsed}s${slotNote}): Arm A (Old Append-Only: Mice+Squirrels+Raccoons+Rabbits) → Arm B (KVDeck Evict Squirrels + Splice Rabbits In-Place)…`;
      }
    }, 300);

    try {
      // Load isolated wildlife scenario cleanly if not already loaded (auto-unloads when leaving!)
      if (!this.bricks.squirrels || !this.bricks.rabbits || !this.bricks.mice || !this.bricks.raccoons) {
        await this.loadScenario('wildlife', false);
      }
      // Ensure Mice & Raccoons are included in the comparison sandwich so Old vs New tests BEFORE + MIDDLE SWAP + AFTER!
      let activeForCompare = this.getActiveBricks();
      if (!activeForCompare.some((b) => b.id === 'mice') && this.bricks.mice) {
        activeForCompare = [...activeForCompare.slice(0, -1), this.bricks.mice, this.bricks.raccoons, activeForCompare[activeForCompare.length - 1]].filter(Boolean);
      }
      const resp = await fetch('/api/compare_live', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          active_bricks: activeForCompare,
          squirrel_brick: this.bricks.squirrels,
          replacement_brick: this.bricks.rabbits,
          question,
        }),
      });
      const data = await resp.json();
      if (!resp.ok || data.error) throw new Error(data.error || `HTTP ${resp.status}`);
      this.lastCompareResult = data;
      // Reflect real mid-bus swap state in UI bus too!
      if (this.bricks.squirrels) this.bricks.squirrels.state = 'vault';
      if (this.bricks.mice) this.bricks.mice.state = 'mounted';
      if (this.bricks.rabbits) this.bricks.rabbits.state = 'mounted';
      if (this.bricks.raccoons) this.bricks.raccoons.state = 'mounted';
      const others = this.getActiveBricks()
        .filter((x) => x.table !== 'T0' && x.state !== 'hot' && !['mice', 'rabbits', 'raccoons', 'squirrels'].includes(x.id))
        .map((x) => x.id);
      const hot = this.getActiveBricks().find((x) => x.state === 'hot');
      this.rebalanceSlotOrders(['b0_map', ...others, 'mice', 'rabbits', 'raccoons', ...(hot ? [hot.id] : [])]);
      if (data.gpu_vram_map) {
        this.vramMap = data.gpu_vram_map;
        if (data.gpu_vram_map.session_alloc?.new_way_bricks) {
          this.applyBrickMeta(data.gpu_vram_map.session_alloc.new_way_bricks);
        }
      }
      this.lastComposeMs = data.new_way.compose_ms;
      this.lastTtftMs = data.new_way.ttft_ms;
      this.activeDecodeTps = data.new_way.decode_tps;
      this.logCue(
        'compare.real_gpu',
        `Old=${data.old_way.prompt_tokens}t (${data.old_way.kv_pages}pg, ${data.old_way.squirrel_pages_stuck} squirrel pg stuck) vs New=${data.new_way.tokens_after_evict}t (${data.new_way.pages_dropped} pg dropped, zero_ghosts=${data.new_way.zero_squirrel_ghosts})`
      );
      toast(`✓ Real GPU 0 Proof Done! Old kept ${data.old_way.squirrel_pages_stuck} squirrel pages stuck; KVDeck dropped ${data.new_way.pages_dropped} pages!`);
      return data;
    } catch (e) {
      toast(`Real GPU 0 comparison failed: ${e.message}`);
      const stEl = document.getElementById('compare-status');
      if (stEl) {
        stEl.className = 'compare-status';
        stEl.textContent = `Error running real GPU 0 proof: ${e.message}`;
      }
      return null;
    } finally {
      clearInterval(tick);
      this.compareRunning = false;
      renderContrastModal();
      renderVramModalIfOpen();
      this.emit();
    }
  }

  toggleTurnPaged(turnId) {
    const t = this.turns.find((x) => x.id === turnId);
    if (!t) return;
    t.pagedOut = !t.pagedOut;
    this.logCue(t.pagedOut ? 'turn.paged_out' : 'turn.recalled', `Turn ${t.num} ${t.pagedOut ? 'paged out of active chat tail' : 'recalled into active chat tail'}`);
    toast(`Turn ${t.num} ${t.pagedOut ? 'paged out (excluded from chat tail)' : 'recalled into active chat tail'}`);
    this.emit();
  }

  inspectTurnSnapshot(turnId) {
    const turn = this.turns.find((t) => t.id === turnId);
    if (!turn || !turn.snapshot) {
      this.exitSnapshot();
      return;
    }
    if (!this.savedLiveBricks) {
      this.savedLiveBricks = structuredClone(this.bricks);
    }
    this.snapshotTurnId = turnId;
    for (const b of Object.values(this.bricks)) {
      if (b.id === turn.snapshot.hotId) b.state = 'hot';
      else if (turn.snapshot.activeIds.includes(b.id)) b.state = 'mounted';
      else b.state = 'vault';
    }
    this.lastComposeMs = turn.snapshot.composeMs;
    this.lastTtftMs = turn.snapshot.ttftMs;
    this.mountFlash = 0.7;
    this.logCue('timemachine.snap', `Loaded Turn ${turn.num} exact KVReceipt`);
    this.emit();
  }

  exitSnapshot(silent = false) {
    if (!this.snapshotTurnId) return;
    if (this.savedLiveBricks) {
      this.bricks = this.savedLiveBricks;
      this.savedLiveBricks = null;
    }
    this.snapshotTurnId = null;
    if (!silent) {
      this.logCue('timemachine.live', 'Returned to Live VRAM Bus');
      this.emit();
    }
  }

  pushH20(val) {
    this.h20History.push(val);
    if (this.h20History.length > 28) this.h20History.shift();
  }

  toggleContrast(force, keepScenario = false) {
    const el = document.getElementById('contrast-overlay');
    const wasVisible = el.classList.contains('visible');
    const next = typeof force === 'boolean' ? force : !wasVisible;
    el.classList.toggle('visible', next);
    document.getElementById('btn-contrast').classList.toggle('active-toggle', next);
    if (next) {
      el.style.transform = '';
      el.dataset.dx = '0';
      el.dataset.dy = '0';
      renderContrastModal();
    } else if (wasVisible && !keepScenario && this.activeScenario?.id === 'wildlife' && activeClassId !== 'squirrels_real') {
      this.unloadScenario('closed Old-vs-New comparison');
    }
    return next;
  }

  async sendLiveMessage(userMsg) {
    if (!userMsg.trim() || this.streaming) return;
    this.exitSnapshot(true);
    this.streaming = true;

    const activeBricks = this.getActiveBricks();
    const activeHistory = this.turns.filter((t) => !t.pagedOut && t.agent).map((t) => ({ user: t.user, agent: t.agent }));
    const enableTools = document.getElementById('chk-tools')?.checked ?? true;

    const turnObj = {
      id: `turn_${this.nextTurnNum}_${Date.now()}`,
      num: this.nextTurnNum++,
      pagedOut: false,
      user: userMsg,
      agent: '',
      think: '',
      thinkTokens: 0,
      tools: [],
      badges: [{ cls: 'mount', txt: 'Mounting real GPU KV…' }],
      snapshot: {
        activeIds: activeBricks.map((b) => b.id),
        hotId: activeBricks.find((b) => b.state === 'hot')?.id || null,
        composeMs: this.lastComposeMs || 0,
        ttftMs: this.lastTtftMs || 0,
        tokens: this.getActiveTokens(),
      },
    };
    this.turns.push(turnObj);
    this.emit();
    scrollChatBottom();

    try {
      const resp = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          message: userMsg,
          active_bricks: activeBricks,
          active_history: activeHistory,
          enable_tools: enableTools,
        }),
      });
      if (!resp.ok || !resp.body) {
        throw new Error(`HTTP ${resp.status}`);
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buf = '';

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        let idx;
        while ((idx = buf.indexOf('\n\n')) !== -1) {
          const block = buf.slice(0, idx);
          buf = buf.slice(idx + 2);
          let evName = 'message';
          let dataStr = '';
          for (const ln of block.split('\n')) {
            if (ln.startsWith('event:')) evName = ln.slice(6).trim();
            else if (ln.startsWith('data:')) dataStr += ln.slice(5).trim();
          }
          if (!dataStr) continue;
          const payload = JSON.parse(dataStr);

          if (evName === 'mount') {
            this.lastComposeMs = payload.compose_ms;
            this.mountFlash = 1.0;
            this.binderPulse = 1.0;
            this.applyBrickMeta(payload.brick_meta || []);
            if (payload.gpu_metrics) this.gpuMetrics = payload.gpu_metrics;
            if (payload.gpu_vram_map) this.vramMap = payload.gpu_vram_map;
            turnObj.snapshot.composeMs = payload.compose_ms;
            turnObj.snapshot.tokens = payload.total_tokens;
            turnObj.badges = [
              { cls: 'mount', txt: `GPU Mount ${payload.compose_ms.toFixed(2)} ms` },
              { cls: 'patch', txt: `${payload.total_tokens.toLocaleString()}t (${payload.total_pages || '?'} pg)` },
            ];
            this.logCue('gpu.mount', `Turn ${turnObj.num}: mounted ${payload.active_order.length} bricks in ${payload.compose_ms.toFixed(2)} ms`);
            renderVramModalIfOpen();
            this.emit();
          } else if (evName === 'ttft') {
            this.lastTtftMs = payload.ttft_ms;
            turnObj.snapshot.ttftMs = payload.ttft_ms;
            this.emit();
          } else if (evName === 'entropy') {
            this.pushH20(payload.h20);
            drawSparkline();
          } else if (evName === 'think') {
            turnObj.think += payload.delta;
            turnObj.thinkTokens = payload.tokens;
            updateStreamingTurnDOM(turnObj);
          } else if (evName === 'content') {
            turnObj.agent += payload.delta;
            updateStreamingTurnDOM(turnObj);
          } else if (evName === 'tool_call') {
            turnObj.tools.push({ name: payload.name, args: payload.arguments, result: 'Running on GPU 0…' });
            this.logCue('agent.tool_call', `${payload.name}(${JSON.stringify(payload.arguments)})`);
            this.emit();
          } else if (evName === 'tool_result') {
            const lastT = turnObj.tools[turnObj.tools.length - 1];
            if (lastT) lastT.result = typeof payload.summary === 'string' ? payload.summary : JSON.stringify(payload.summary);
            if (payload.mutated_brick) {
              const nb = payload.mutated_brick;
              this.bricks[nb.id] = nb;
              const curAct = this.getActiveBricks().filter((x) => x.table !== 'T0' && x.state !== 'hot' && x.id !== nb.id).map((x) => x.id);
              const hot = this.getActiveBricks().find((x) => x.state === 'hot');
              const insIdx = Math.max(0, Math.min(curAct.length, (payload.insert_index || 1) - 1));
              curAct.splice(insIdx, 0, nb.id);
              this.rebalanceSlotOrders(['b0_map', ...curAct, ...(hot ? [hot.id] : [])]);
              this.selectedBrickId = nb.id;
              this.mountFlash = 1.0;
              turnObj.snapshot.activeIds = this.getActiveBricks().map((b) => b.id);
              toast(`⚙ Agent tool mounted ${nb.name} into Slot #${payload.insert_index}!`);
            }
            if (payload.evicted_id && this.bricks[payload.evicted_id]) {
              this.bricks[payload.evicted_id].state = 'vault';
              turnObj.snapshot.activeIds = this.getActiveBricks().map((b) => b.id);
              toast(`⚙ Agent tool evicted ${payload.evicted_id} from GPU 0!`);
            }
            this.emit();
          } else if (evName === 'error') {
            turnObj.agent += `\n[Error: ${payload.error}]`;
            this.emit();
          } else if (evName === 'done') {
            if (payload.ok) {
              this.activeDecodeTps = payload.decode_tps || this.activeDecodeTps;
              if (payload.gpu_vram_map) this.vramMap = payload.gpu_vram_map;
              turnObj.badges = [
                { cls: 'mount', txt: `Mount ${payload.compose_ms} ms` },
                { cls: 'patch', txt: `TTFT ${payload.ttft_ms} ms` },
                { cls: 'fanout', txt: `${payload.completion_tokens}t @ ${payload.decode_tps} t/s` },
              ];
              this.logCue('turn.done', `Turn ${turnObj.num}: ${payload.completion_tokens}t in ${payload.wall_s}s (${payload.decode_tps} tok/s)`);
              renderVramModalIfOpen();
            }
            this.emit();
          }
        }
      }
    } catch (err) {
      turnObj.agent = `Could not reach live Helios backend (/api/chat): ${err.message}`;
      this.emit();
    } finally {
      this.streaming = false;
      this.emit();
      scrollChatBottom();
    }
  }
}

const store = new KVWorkspaceStore();

/* ============================================================================
 * 2. TOAST & SPARKLINE HELPERS
 * ========================================================================== */

let toastTimer = null;
function toast(msg) {
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove('show'), 3200);
}

function escapeHtml(s) {
  return String(s || '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;');
}

function renderMarkdown(raw) {
  let s = escapeHtml(raw || '');
  // Fenced code blocks
  s = s.replace(/```[a-zA-Z0-9_-]*\n([\s\S]*?)```/g, (_, code) => `<pre><code>${code}</code></pre>`);
  // Markdown tables
  const lines = s.split('\n');
  const out = [];
  let i = 0;
  while (i < lines.length) {
    if (lines[i].trim().startsWith('|') && i + 1 < lines.length && /^\|[\s:|-]+\|$/.test(lines[i + 1].trim())) {
      const hdr = lines[i].trim().slice(1, -1).split('|').map((c) => `<th>${c.trim()}</th>`).join('');
      i += 2;
      const rows = [];
      while (i < lines.length && lines[i].trim().startsWith('|')) {
        const cols = lines[i].trim().slice(1, -1).split('|').map((c) => `<td>${c.trim()}</td>`).join('');
        rows.push(`<tr>${cols}</tr>`);
        i++;
      }
      out.push(`<table><thead><tr>${hdr}</tr></thead><tbody>${rows.join('')}</tbody></table>`);
      continue;
    }
    out.push(lines[i]);
    i++;
  }
  s = out.join('\n');
  // Inline code, bold, italics, bullets
  s = s.replace(/`([^`\n]+)`/g, '<code>$1</code>');
  s = s.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  s = s.replace(/(^|\n)- (.+)/g, '$1• $2');
  s = s.replace(/\n/g, '<br/>');
  return s;
}

function drawSparkline() {
  const c = document.getElementById('h20-spark');
  if (!c) return;
  const ctx = c.getContext('2d');
  const w = c.width, h = c.height;
  ctx.clearRect(0, 0, w, h);
  const vals = store.h20History;
  if (vals.length < 2) return;
  ctx.strokeStyle = '#2ee59d';
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  vals.forEach((v, i) => {
    const x = (i / (vals.length - 1)) * (w - 4) + 2;
    const y = h - Math.min(1, Math.max(0, v / 1.0)) * (h - 4) - 2;
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();
  const last = vals[vals.length - 1];
  const el = document.getElementById('tel-h20');
  if (el) el.textContent = last.toFixed(2);
}

function scrollChatBottom() {
  const host = document.getElementById('chat-scroll');
  if (host) host.scrollTop = host.scrollHeight;
}

/* ============================================================================
 * 3. THREE.JS SPATIAL LENS ENGINE (Dynamic Mesh Spawning for Mid-Bus Injects!)
 * ========================================================================== */

const CAM_PRESETS = {
  overview: { theta: 0.28, phi: 1.06, radius: 17.5, target: [0.4, 0.8, 0] },
  bus:      { theta: 0.05, phi: 1.24, radius: 11.4, target: [0.5, 0.3, 0.4] },
  vault:    { theta: -0.35, phi: 0.92, radius: 16.5, target: [0.0, 2.7, -3.2] },
  fanout:   { theta: 0.72, phi: 1.05, radius: 14.5, target: [3.2, 0.6, 1.8] },
  top:      { theta: 0.01, phi: 0.22, radius: 18.0, target: [0.5, 0.0, -0.4] },
};

class SpatialRenderer {
  constructor(host) {
    this.host = host;
    this.running = false;
    this.rafId = null;
    this.renderer = null;
    this.scene = null;
    this.camera = null;

    this.camCur = { theta: 0.28, phi: 1.06, radius: 17.5, tx: 0.4, ty: 0.8, tz: 0 };
    this.camDst = { ...this.camCur };
    this.dragging = false;
    this.lastPtr = { x: 0, y: 0 };
    this.dragDist = 0;

    this.brickMeshes = new Map();
    this.binderGroup = null;
    this.filamentGroup = null;
    this.orreryRings = null;
    this.benchShelf = null;
    this.scanPlane = null;
    this.fanoutGroup = null;
    this.laneMeshes = [];
    this.raycaster = new THREE.Raycaster();
    this.clockT = 0;
    this.lastFrameTs = performance.now();

    this.onResizeBound = () => this.handleResize();
    this.onDownBound = (e) => this.handlePointerDown(e);
    this.onMoveBound = (e) => this.handlePointerMove(e);
    this.onUpBound = (e) => this.handlePointerUp(e);
    this.onWheelBound = (e) => this.handleWheel(e);
  }

  makeZonePlaque(title, sub, accentHex, width = 8.4) {
    const cv = document.createElement('canvas');
    cv.width = 1024;
    cv.height = 144;
    const g = cv.getContext('2d');
    g.fillStyle = 'rgba(10, 15, 25, 0.88)';
    g.fillRect(0, 0, 1024, 144);
    g.strokeStyle = accentHex;
    g.lineWidth = 5;
    g.strokeRect(3, 3, 1018, 138);
    g.fillStyle = accentHex;
    g.fillRect(0, 0, 14, 144);
    g.font = '800 38px "JetBrains Mono", monospace';
    g.fillStyle = '#f5f9ff';
    g.fillText(title, 34, 62);
    g.font = '600 28px "JetBrains Mono", monospace';
    g.fillStyle = accentHex;
    g.fillText(sub, 34, 114);
    const tex = new THREE.CanvasTexture(cv);
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.anisotropy = 4;
    const mat = new THREE.MeshBasicMaterial({ map: tex, transparent: true, side: THREE.DoubleSide });
    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(width, width * (144 / 1024)), mat);
    return mesh;
  }

  makeLabelTexture(title, sub, accentHex, statusTag = '') {
    const cv = document.createElement('canvas');
    cv.width = 512;
    cv.height = 208;
    const g = cv.getContext('2d');
    g.fillStyle = '#0c111b';
    g.fillRect(0, 0, 512, 208);
    g.fillStyle = accentHex;
    g.fillRect(0, 0, 512, 12);
    g.font = '700 36px "JetBrains Mono", monospace';
    g.fillStyle = '#f3f7ff';
    g.fillText(title.slice(0, 20), 20, 74);
    g.font = '600 27px "JetBrains Mono", monospace';
    g.fillStyle = accentHex;
    g.fillText(sub, 20, 128);
    if (statusTag) {
      g.fillStyle = 'rgba(255,255,255,0.08)';
      g.fillRect(20, 148, 472, 40);
      g.font = '700 23px "JetBrains Mono", monospace';
      g.fillStyle = '#d9e7ff';
      g.fillText(statusTag.slice(0, 30), 30, 176);
    }
    const tex = new THREE.CanvasTexture(cv);
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.anisotropy = 4;
    return tex;
  }

  formatBrickDisplay(b) {
    const srcIcon = b.table === 'T0' ? '🗺' : b.table === 'T4' ? '💬' : '📁';
    const tokStr = b.tokens >= 1000 ? `${(b.tokens / 1000).toFixed(1)}k` : `${b.tokens}t`;
    const status = b.state === 'hot'
      ? '⚡ ACTIVE IN GPU · HOT T2'
      : b.state === 'mounted'
        ? '⚡ ACTIVE IN GPU VIEW'
        : '☁ ARCHIVED IN VAULT (RAM)';
    return { title: `${srcIcon} ${b.name}`, sub: `${tokStr} · v${b.rev}`, status };
  }

  ensureBrickMesh(b) {
    if (!this.scene || this.brickMeshes.has(b.id)) return;
    const group = new THREE.Group();
    group.userData.brickId = b.id;
    const kind = b.state === 'hot' ? 'T2' : b.table;
    const tm = TABLE_META[kind] || TABLE_META.T1;
    const bodyMat = new THREE.MeshPhysicalMaterial({
      color: tm.color, emissive: tm.color, emissiveIntensity: 0.18,
      transparent: true, opacity: 0.85, roughness: 0.18, metalness: 0.22, transmission: 0.15,
    });
    const body = new THREE.Mesh(new THREE.BoxGeometry(1, 0.92, 1.38), bodyMat);
    body.userData.brickId = b.id;
    group.add(body);

    const rimMat = new THREE.MeshBasicMaterial({ color: tm.color, transparent: true, opacity: 0.9 });
    const topRim = new THREE.Mesh(new THREE.BoxGeometry(1.01, 0.06, 1.4), rimMat);
    topRim.position.y = 0.47;
    group.add(topRim);

    const disp = this.formatBrickDisplay(b);
    const labelMat = new THREE.MeshBasicMaterial({
      map: this.makeLabelTexture(disp.title, disp.sub, tm.css, disp.status),
    });
    const label = new THREE.Mesh(new THREE.PlaneGeometry(0.94, 0.44), labelMat);
    label.position.set(0, 0.04, 0.705);
    label.userData.brickId = b.id;
    group.add(label);

    const topLabel = new THREE.Mesh(new THREE.PlaneGeometry(0.92, 0.42), labelMat);
    topLabel.rotation.x = -Math.PI / 2;
    topLabel.position.set(0, 0.505, 0);
    group.add(topLabel);

      group.position.set(0, 4.2, -2.5);
    this.scene.add(group);
    this.brickMeshes.set(b.id, {
      group, body, bodyMat, rimMat, label, labelMat, topLabel,
      targetPos: new THREE.Vector3(),
      targetWidth: 1.8,
      lastRev: b.rev,
      lastTok: b.tokens,
      lastKind: kind,
      lastState: b.state,
    });
  }

  static probeWebGL() {
    try {
      const probe = document.createElement('canvas');
      const gl = probe.getContext('webgl2') || probe.getContext('webgl') || probe.getContext('experimental-webgl');
      if (!gl) return false;
      const ext = gl.getExtension('WEBGL_lose_context');
      if (ext) ext.loseContext();
      return true;
    } catch {
      return false;
    }
  }

  mount() {
    if (this.running) return true;
    const w = this.host.clientWidth || 900;
    const h = this.host.clientHeight || 600;

    if (!SpatialRenderer.probeWebGL()) {
      this.webglUnavailable = true;
      this.webglReason = 'WebGL context unavailable (GPU acceleration disabled or headless browser)';
      return false;
    }

    try {
      this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'high-performance' });
    } catch (err) {
      this.webglUnavailable = true;
      this.webglReason = (err && err.message) ? err.message : 'WebGL context creation failed';
      this.renderer = null;
      return false;
    }
    this.webglUnavailable = false;
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(w, h);
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.15;
    this.host.innerHTML = '';
    this.host.appendChild(this.renderer.domElement);

    this.scene = new THREE.Scene();
    this.scene.fog = new THREE.FogExp2(0x070a10, 0.024);
    this.camera = new THREE.PerspectiveCamera(42, w / h, 0.1, 120);

    this.scene.add(new THREE.AmbientLight(0x9fb8e8, 0.65));
    const key = new THREE.DirectionalLight(0xeaf4ff, 1.55);
    key.position.set(8, 15, 10);
    this.scene.add(key);
    const rim = new THREE.PointLight(0x2ee59d, 2.0, 26);
    rim.position.set(5, 4, 5);
    this.scene.add(rim);
    const back = new THREE.PointLight(0xa97cff, 1.8, 28);
    back.position.set(-6, 7, -7);
    this.scene.add(back);

    const grid = new THREE.GridHelper(32, 32, 0x24324d, 0x121928);
    grid.position.y = -0.62;
    this.scene.add(grid);

    const railBase = new THREE.Mesh(
      new THREE.BoxGeometry(16.4, 0.26, 2.2),
      new THREE.MeshStandardMaterial({ color: 0x101624, metalness: 0.72, roughness: 0.3 })
    );
    railBase.position.set(0, -0.45, 0);
    this.scene.add(railBase);

    const railGlow = new THREE.Mesh(
      new THREE.BoxGeometry(16.2, 0.04, 0.12),
      new THREE.MeshBasicMaterial({ color: 0x38e2ff, transparent: true, opacity: 0.65 })
    );
    railGlow.position.set(0, -0.31, 0.92);
    this.scene.add(railGlow);

    // Clear 3D Spatial Zone Plaques so ANY human understands what is loaded from where at a glance!
    const busPlaque = this.makeZonePlaque(
      '⚡ ACTIVE GPU MEMORY (WHAT THE AI SEES RIGHT NOW)',
      'Left-to-Right Positional VRAM Bus · Mounted Files & Active Topics Only',
      '#2ee59d',
      8.8
    );
    busPlaque.position.set(-0.4, -0.56, 1.95);
    busPlaque.rotation.x = -Math.PI / 3.4;
    this.scene.add(busPlaque);

    const vaultPlaque = this.makeZonePlaque(
      '☁ ARCHIVED VAULT (RAM · NOT IN AI VIEW)',
      'Unmounted Repo Files & Past Chat Topics · Click Any Brick to Pull In (1.2 ms)',
      '#a97cff',
      8.8
    );
    vaultPlaque.position.set(0, 4.75, -4.4);
    this.scene.add(vaultPlaque);

    // Always-visible Curator Hub connecting the Vault and the Active GPU Bus!
    const curatorGroup = new THREE.Group();
    const curatorOrb = new THREE.Mesh(
      new THREE.OctahedronGeometry(0.42, 1),
      new THREE.MeshStandardMaterial({ color: 0x38e2ff, emissive: 0x1a8fb8, emissiveIntensity: 0.9, roughness: 0.2, metalness: 0.5 })
    );
    curatorGroup.add(curatorOrb);
    const curatorPlaque = this.makeZonePlaque(
      '🧭 CURATOR MEMORY MANAGER',
      'Tracks What Still Matters · Mounts / Evicts on Command',
      '#38e2ff',
      5.6
    );
    curatorPlaque.position.set(0, 0.95, 0);
    curatorGroup.add(curatorPlaque);
    curatorGroup.position.set(0, 1.65, -2.15);
    this.curatorOrb = curatorOrb;
    this.scene.add(curatorGroup);

    this.benchShelf = new THREE.Group();
    const shelfPlate = new THREE.Mesh(
      new THREE.BoxGeometry(13.6, 0.14, 2.0),
      new THREE.MeshStandardMaterial({ color: 0x121826, metalness: 0.65, roughness: 0.35 })
    );
    shelfPlate.position.set(0, 2.1, -4.4);
    this.benchShelf.add(shelfPlate);
    const shelfGlow = new THREE.Mesh(
      new THREE.BoxGeometry(13.4, 0.03, 0.08),
      new THREE.MeshBasicMaterial({ color: 0x5ca4ff, transparent: true, opacity: 0.45 })
    );
    shelfGlow.position.set(0, 2.18, -3.45);
    this.benchShelf.add(shelfGlow);
    this.scene.add(this.benchShelf);

    this.orreryRings = new THREE.Group();
    for (const rc of [
      { r: 4.9, y: 3.1, z: -4.2, col: 0x5ca4ff, op: 0.34, tilt: 0.22 },
      { r: 6.4, y: 3.5, z: -4.2, col: 0xa97cff, op: 0.28, tilt: -0.15 },
    ]) {
      const torus = new THREE.Mesh(
        new THREE.TorusGeometry(rc.r, 0.022, 10, 96),
        new THREE.MeshBasicMaterial({ color: rc.col, transparent: true, opacity: rc.op })
      );
      torus.rotation.x = Math.PI / 2 + rc.tilt;
      torus.position.set(0, rc.y, rc.z);
      this.orreryRings.add(torus);
    }
    const core = new THREE.Mesh(
      new THREE.OctahedronGeometry(0.42, 0),
      new THREE.MeshStandardMaterial({ color: 0xa97cff, emissive: 0x6b3fd9, emissiveIntensity: 0.9, roughness: 0.2, metalness: 0.5 })
    );
    core.position.set(0, 3.25, -4.2);
    this.orreryRings.add(core);
    this.orreryCore = core;
    this.scene.add(this.orreryRings);

    this.binderGroup = new THREE.Group();
    const prism = new THREE.Mesh(
      new THREE.OctahedronGeometry(0.56, 0),
      new THREE.MeshStandardMaterial({
        color: 0xc084fc, emissive: 0x8b5cf6, emissiveIntensity: 0.75,
        transparent: true, opacity: 0.9, roughness: 0.15, metalness: 0.35,
      })
    );
    prism.scale.set(0.55, 1.35, 0.95);
    this.binderGroup.add(prism);
    this.binderPrism = prism;
    this.scene.add(this.binderGroup);

    this.filamentGroup = new THREE.Group();
    this.scene.add(this.filamentGroup);

    this.scanPlane = new THREE.Mesh(
      new THREE.PlaneGeometry(0.14, 1.6),
      new THREE.MeshBasicMaterial({ color: 0x2ee59d, transparent: true, opacity: 0.0, side: THREE.DoubleSide })
    );
    this.scene.add(this.scanPlane);

    this.fanoutGroup = new THREE.Group();
    this.laneMeshes = [];
    for (let i = 0; i < 4; i++) {
      const zOff = (i - 1.5) * 1.45;
      const lane = new THREE.Group();
      const ribbon = new THREE.Mesh(
        new THREE.BoxGeometry(4.2, 0.12, 0.58),
        new THREE.MeshStandardMaterial({
          color: i === 0 ? 0x2ee59d : 0x38e2ff, emissive: i === 0 ? 0x16a36e : 0x1a7fa3,
          emissiveIntensity: 0.75, transparent: true, opacity: 0.82, roughness: 0.2,
        })
      );
      ribbon.position.set(2.1, 0, 0);
      lane.add(ribbon);

      const tip = new THREE.Mesh(
        new THREE.BoxGeometry(0.95, 0.55, 0.65),
        new THREE.MeshStandardMaterial({
          color: i === 0 ? 0x2ee59d : 0x5ca4ff, emissive: i === 0 ? 0x10b981 : 0x2563eb,
          emissiveIntensity: 0.65, transparent: true, opacity: 0.92,
        })
      );
      tip.position.set(1.1, 0.34, 0);
      lane.add(tip);

      const curve = new THREE.QuadraticBezierCurve3(
        new THREE.Vector3(-1.3, 0, -zOff),
        new THREE.Vector3(-0.35, 0.18, -zOff * 0.3),
        new THREE.Vector3(0.0, 0, 0)
      );
      const tube = new THREE.Mesh(
        new THREE.TubeGeometry(curve, 16, 0.035, 8, false),
        new THREE.MeshBasicMaterial({ color: i === 0 ? 0x2ee59d : 0x38e2ff, transparent: true, opacity: 0.75 })
      );
      lane.add(tube);

      lane.position.set(5.4, 0.05, zOff);
      this.fanoutGroup.add(lane);
      this.laneMeshes.push({ lane, ribbon, tip, zOff });
    }
    this.fanoutGroup.visible = false;
    this.scene.add(this.fanoutGroup);

    this.brickMeshes.clear();
    for (const b of Object.values(store.bricks)) this.ensureBrickMesh(b);

    window.addEventListener('resize', this.onResizeBound);
    const dom = this.renderer.domElement;
    dom.addEventListener('pointerdown', this.onDownBound);
    window.addEventListener('pointermove', this.onMoveBound);
    window.addEventListener('pointerup', this.onUpBound);
    dom.addEventListener('wheel', this.onWheelBound, { passive: false });

    this.syncLayout();
    this.running = true;
    this.lastFrameTs = performance.now();
    this.loop();
  }

  destroy() {
    if (!this.running) return;
    this.running = false;
    cancelAnimationFrame(this.rafId);
    window.removeEventListener('resize', this.onResizeBound);
    window.removeEventListener('pointermove', this.onMoveBound);
    window.removeEventListener('pointerup', this.onUpBound);
    if (this.renderer) {
      this.renderer.domElement.removeEventListener('pointerdown', this.onDownBound);
      this.renderer.domElement.removeEventListener('wheel', this.onWheelBound);
      this.scene.traverse((obj) => {
        if (obj.geometry) obj.geometry.dispose();
        if (obj.material) {
          const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
          for (const m of mats) { m.map?.dispose(); m.dispose(); }
        }
      });
      this.renderer.dispose();
      this.renderer = null;
    }
    this.scene = null;
    this.camera = null;
    this.brickMeshes.clear();
    this.host.innerHTML = '';
  }

  setCameraPreset(name) {
    const p = CAM_PRESETS[name] || CAM_PRESETS.overview;
    this.camDst.theta = p.theta;
    this.camDst.phi = p.phi;
    this.camDst.radius = p.radius;
    this.camDst.tx = p.target[0];
    this.camDst.ty = p.target[1];
    this.camDst.tz = p.target[2];
  }

  handleResize() {
    if (!this.renderer || !this.camera) return;
    const w = this.host.clientWidth || 900;
    const h = this.host.clientHeight || 600;
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
  }

  handlePointerDown(e) {
    this.dragging = true;
    this.dragDist = 0;
    this.lastPtr = { x: e.clientX, y: e.clientY };
  }

  handlePointerMove(e) {
    if (!this.dragging) return;
    const dx = e.clientX - this.lastPtr.x;
    const dy = e.clientY - this.lastPtr.y;
    this.dragDist += Math.hypot(dx, dy);
    this.lastPtr = { x: e.clientX, y: e.clientY };
    this.camDst.theta -= dx * 0.0065;
    this.camDst.phi = Math.max(0.18, Math.min(1.48, this.camDst.phi - dy * 0.0065));
  }

  handlePointerUp(e) {
    if (!this.dragging) return;
    this.dragging = false;
    if (this.dragDist < 6 && this.renderer && this.camera) {
      const rect = this.renderer.domElement.getBoundingClientRect();
      const mouse = new THREE.Vector2(
        ((e.clientX - rect.left) / rect.width) * 2 - 1,
        -((e.clientY - rect.top) / rect.height) * 2 + 1
      );
      this.raycaster.setFromCamera(mouse, this.camera);
      const targets = [];
      for (const m of this.brickMeshes.values()) targets.push(m.body, m.label);
      const hits = this.raycaster.intersectObjects(targets, false);
      if (hits.length > 0) {
        const bid = hits[0].object.userData.brickId;
        if (bid) store.selectBrick(bid);
      }
    }
  }

  handleWheel(e) {
    e.preventDefault();
    this.camDst.radius = Math.max(7.5, Math.min(28, this.camDst.radius + e.deltaY * 0.01));
  }

  syncLayout() {
    if (!this.scene) return;
    // Remove & dispose meshes for unloaded scenario bricks so zero ghosts linger in 3D!
    for (const [id, entry] of [...this.brickMeshes.entries()]) {
      if (!store.bricks[id]) {
        this.scene.remove(entry.group);
        entry.group.traverse((obj) => {
          obj.geometry?.dispose();
          if (obj.material) {
            const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
            for (const m of mats) { m.map?.dispose(); m.dispose(); }
          }
        });
        this.brickMeshes.delete(id);
      }
    }
    for (const b of Object.values(store.bricks)) this.ensureBrickMesh(b);

    const active = store.getActiveBricks();
    const vault = store.getVaultBricks();
    const isOrrery = store.mode === 'orrery';

    if (this.benchShelf) this.benchShelf.visible = !isOrrery;
    if (this.orreryRings) this.orreryRings.visible = isOrrery;

    const maxSpan = 13.6;
    const rawWidths = active.map((b) => Math.max(1.2, Math.min(2.8, 1.05 + Math.log2(Math.max(128, b.tokens) / 128) * 0.35)));
    const gap = 0.22;
    const sumW = rawWidths.reduce((a, w) => a + w, 0) + Math.max(0, active.length - 1) * gap;
    const scaleFit = sumW > maxSpan ? maxSpan / sumW : 1.0;
    const widths = rawWidths.map((w) => w * scaleFit);
    const totalW = widths.reduce((a, w) => a + w, 0) + Math.max(0, active.length - 1) * gap * scaleFit;
    let cursorX = -totalW / 2 - 0.6;

    const mountedPositions = [];
    active.forEach((b, i) => {
      const w = widths[i];
      const cx = cursorX + w / 2;
      cursorX += w + gap * scaleFit;
      const entry = this.brickMeshes.get(b.id);
      if (!entry) return;
      entry.targetPos.set(cx, 0.16, 0);
      entry.targetWidth = w;
      this.refreshBrickStyle(entry, b);
      mountedPositions.push(new THREE.Vector3(cx, 0.56, 0));
    });

    const binderX = cursorX + 0.52;
    if (this.binderGroup) this.binderGroup.position.set(binderX, 0.28, 0);

    if (this.filamentGroup) {
      while (this.filamentGroup.children.length) {
        const c = this.filamentGroup.children.pop();
        c.geometry?.dispose();
        c.material?.dispose();
      }
      for (const mp of mountedPositions) {
        const midX = (binderX + mp.x) / 2;
        const arcH = 1.15 + Math.abs(binderX - mp.x) * 0.14;
        const curve = new THREE.QuadraticBezierCurve3(
          new THREE.Vector3(binderX, 0.55, 0),
          new THREE.Vector3(midX, arcH, -0.35),
          mp
        );
        const geo = new THREE.BufferGeometry().setFromPoints(curve.getPoints(24));
        const mat = new THREE.LineBasicMaterial({ color: 0xc084fc, transparent: true, opacity: 0.55 });
        this.filamentGroup.add(new THREE.Line(geo, mat));
      }
    }

    vault.forEach((b, i) => {
      const entry = this.brickMeshes.get(b.id);
      if (!entry) return;
      entry.targetWidth = 1.55;
      if (!isOrrery) {
        const span = Math.max(1, vault.length - 1);
        const vx = vault.length === 1 ? 0 : -4.8 + (i / span) * 9.6;
        entry.targetPos.set(vx, 2.72, -4.4);
      } else {
        const angle = (i / Math.max(1, vault.length)) * Math.PI * 2 + this.clockT * 0.18;
        const ringR = b.table === 'T4' ? 6.2 : 4.8;
        const vy = b.table === 'T4' ? 3.55 : 3.05;
        entry.targetPos.set(Math.cos(angle) * ringR, vy + Math.sin(angle * 2) * 0.2, -4.2 + Math.sin(angle) * ringR * 0.52);
      }
      this.refreshBrickStyle(entry, b);
    });

    if (this.fanoutGroup) this.fanoutGroup.position.x = binderX - 4.2;
  }

  refreshBrickStyle(entry, b) {
    const kind = b.state === 'hot' ? 'T2' : b.table;
    const tm = TABLE_META[kind] || TABLE_META.T1;
    const isSel = store.selectedBrickId === b.id;
    const isHi = store.highlightedBrickId === b.id;
    entry.bodyMat.color.setHex(isHi ? 0xff5c7c : tm.color);
    entry.bodyMat.emissive.setHex(isHi ? 0xff5c7c : tm.color);
    entry.bodyMat.emissiveIntensity = isHi ? 0.92 : (isSel ? 0.44 : (b.state === 'hot' ? 0.30 : (b.state === 'vault' ? 0.10 : 0.18)));
    entry.bodyMat.opacity = b.state === 'vault' ? 0.68 : 0.90;
    entry.rimMat.color.setHex(isHi ? 0xf5a524 : (isSel ? 0xffffff : tm.color));

    if (entry.lastRev !== b.rev || entry.lastKind !== kind || entry.lastTok !== b.tokens || entry.lastState !== b.state) {
      entry.lastRev = b.rev;
      entry.lastKind = kind;
      entry.lastTok = b.tokens;
      entry.lastState = b.state;
      entry.labelMat.map?.dispose();
      const disp = this.formatBrickDisplay(b);
      entry.labelMat.map = this.makeLabelTexture(disp.title, disp.sub, tm.css, disp.status);
      entry.labelMat.needsUpdate = true;
    }
  }

  loop() {
    if (!this.running) return;
    this.rafId = requestAnimationFrame(() => this.loop());

    const now = performance.now();
    const rawDt = Math.min(0.05, (now - this.lastFrameTs) / 1000);
    this.lastFrameTs = now;
    const dt = store.slowMo ? rawDt * 0.18 : rawDt;
    this.clockT += dt;

    if (store.mode === 'orrery') {
      const vault = store.getVaultBricks();
      vault.forEach((b, i) => {
        const entry = this.brickMeshes.get(b.id);
        if (!entry) return;
        const angle = (i / Math.max(1, vault.length)) * Math.PI * 2 + this.clockT * 0.22;
        const ringR = b.table === 'T4' ? 6.2 : 4.8;
        const vy = b.table === 'T4' ? 3.55 : 3.05;
        entry.targetPos.set(
          Math.cos(angle) * ringR,
          vy + Math.sin(angle * 2 + this.clockT) * 0.18,
          -4.2 + Math.sin(angle) * ringR * 0.48
        );
      });
      if (this.orreryCore) {
        this.orreryCore.rotation.y += dt * 0.9;
        this.orreryCore.rotation.x += dt * 0.4;
      }
    }

    const lerpRate = Math.min(1, dt * 6.5);
    for (const [id, entry] of this.brickMeshes) {
      const b = store.bricks[id];
      if (!b) continue;
      const goal = entry.targetPos.clone();
      if (store.highlightedBrickId === id) {
        goal.y += 0.34 + Math.sin(this.clockT * 6.0) * 0.07;
        entry.bodyMat.emissiveIntensity = 0.72 + Math.sin(this.clockT * 6.0) * 0.30;
      }
      entry.group.position.lerp(goal, lerpRate);
      const curSx = entry.group.scale.x;
      const nextSx = curSx + (entry.targetWidth - curSx) * lerpRate;
      entry.group.scale.set(nextSx, 1, 1);
      entry.label.scale.set(1 / Math.max(0.7, nextSx * 0.58), 1, 1);
      entry.topLabel.scale.set(1 / Math.max(0.7, nextSx * 0.58), 1, 1);
    }

    if (this.curatorOrb) {
      this.curatorOrb.rotation.y += dt * 0.85;
      this.curatorOrb.rotation.x += dt * 0.35;
    }

    if (this.binderPrism) {
      this.binderPrism.rotation.y += dt * 1.4;
      store.binderPulse = Math.max(0.38, store.binderPulse - dt * 0.6);
      this.binderPrism.material.emissiveIntensity = 0.55 + store.binderPulse * 0.7;
      for (const ln of this.filamentGroup.children) ln.material.opacity = 0.25 + store.binderPulse * 0.55;
    }

    if (store.patchPulse > 0) {
      store.patchPulse = Math.max(0, store.patchPulse - dt * 1.15);
      const hot = Object.values(store.bricks).find((b) => b.state === 'hot');
      const entry = hot && this.brickMeshes.get(hot.id);
      if (entry && this.scanPlane) {
        const w = entry.targetWidth;
        const sweepX = entry.group.position.x - w / 2 + (1 - store.patchPulse) * w;
        this.scanPlane.position.set(sweepX, entry.group.position.y + 0.08, 0.76);
        this.scanPlane.material.opacity = Math.sin(store.patchPulse * Math.PI) * 0.95;
        entry.bodyMat.emissiveIntensity = 0.3 + Math.sin(store.patchPulse * Math.PI) * 0.85;
      }
    } else if (this.scanPlane) {
      this.scanPlane.material.opacity = 0;
    }

    if (this.fanoutGroup) {
      this.fanoutGroup.visible = store.fanout.active;
      if (store.fanout.active) {
        this.laneMeshes.forEach((lm, idx) => {
          const laneData = store.fanout.lanes[idx];
          lm.lane.visible = Boolean(laneData);
          if (!laneData) return;
          if (laneData.status === 'decoding') {
            laneData.prog = Math.min(0.92, laneData.prog + rawDt * 0.08);
          }
          lm.tip.position.x = 0.5 + (laneData.prog || 0.1) * 3.5;
          lm.lane.position.z = lm.zOff;
          lm.ribbon.material.opacity = laneData.status === 'done' ? 0.92 : 0.65;
          lm.tip.material.opacity = 0.95;
        });
      }
    }

    const cl = Math.min(1, rawDt * 5.2);
    this.camCur.theta += (this.camDst.theta - this.camCur.theta) * cl;
    this.camCur.phi += (this.camDst.phi - this.camCur.phi) * cl;
    this.camCur.radius += (this.camDst.radius - this.camCur.radius) * cl;
    this.camCur.tx += (this.camDst.tx - this.camCur.tx) * cl;
    this.camCur.ty += (this.camDst.ty - this.camCur.ty) * cl;
    this.camCur.tz += (this.camDst.tz - this.camCur.tz) * cl;

    const r = this.camCur.radius;
    const sinP = Math.sin(this.camCur.phi);
    this.camera.position.set(
      this.camCur.tx + r * sinP * Math.sin(this.camCur.theta),
      this.camCur.ty + r * Math.cos(this.camCur.phi),
      this.camCur.tz + r * sinP * Math.cos(this.camCur.theta)
    );
    this.camera.lookAt(this.camCur.tx, this.camCur.ty, this.camCur.tz);

    this.renderer.render(this.scene, this.camera);
  }
}

const spatial = new SpatialRenderer(document.getElementById('canvas-host'));

/* ============================================================================
 * 4. DOM RENDERERS (Live Chat + Tool Cards + Inspector + X-Ray + File Injector)
 * ========================================================================== */

function renderHeliosPill() {
  const pill = document.getElementById('helios-pill');
  const composerStatus = document.getElementById('composer-engine-status');
  const act = store.gpuMetrics.flare_active_requests;
  const free = store.gpuMetrics.flare_free_request_slots;
  if (store.heliosLive) {
    if (pill) {
      pill.className = 'helios-pill live';
      const slotStr = act !== undefined && free !== undefined ? ` · ${act}/${act + free} slots` : '';
      pill.textContent = `● HELIOS :8010${slotStr}`;
      pill.title = `Connected to ${store.heliosModel}`;
    }
    if (composerStatus) {
      composerStatus.textContent = '● Live Helios :8010';
      composerStatus.style.color = 'var(--emerald)';
    }
  } else {
    if (pill) {
      pill.className = 'helios-pill off';
      pill.textContent = '○ Sample Workspace (Demo Data)';
      pill.title = 'Helios backend offline — displaying Sample Workspace (Demo Data)';
    }
    if (composerStatus) {
      composerStatus.textContent = '○ Sample Workspace (Demo Data)';
      composerStatus.style.color = 'var(--amber)';
    }
  }
  const btnSend = document.getElementById('btn-send');
  if (btnSend) {
    btnSend.disabled = store.streaming;
    btnSend.textContent = store.streaming ? 'Streaming…' : 'Send ↵';
  }
}

function renderAmbient() {
  const active = store.getActiveBricks();
  const hot = active.find((b) => b.state === 'hot');
  const refs = active.filter((b) => b.table !== 'T0' && b.state !== 'hot');
  const totalTok = store.getActiveTokens();
  const is2d = store.mode === '2d';
  const totalPages = Object.values(store.brickPageMap).reduce((a, m) => a + (m.pages || 0), 0);

  document.getElementById('ambient-chips').innerHTML = `
    <span class="chip t0">🗺️ T0 Anchor</span>
    <span class="chip t1">📦 ${refs.length} Bricks (${refs.reduce((a, b) => a + b.tokens, 0).toLocaleString()}t)</span>
    ${hot ? `<span class="chip t2">🔥 Hot: ${escapeHtml(hot.name)} v${hot.rev}</span>` : ''}
    ${!store.heliosLive
      ? `<span class="chip" style="border-color:rgba(245,165,36,0.55);background:rgba(245,165,36,0.14);color:#ffe4a8">🧪 Sample Workspace (Demo Data)</span>`
      : (totalPages ? `<span class="chip binder">🧬 ${totalPages} × 64t GPU Pages</span>` : `<span class="chip binder">🔗 Live GPU Bus</span>`)}
    ${store.activeScenario ? `<button id="btn-unload-scenario-chip" class="chip" style="cursor:pointer;border-color:rgba(245,165,36,0.65);background:rgba(245,165,36,0.18);color:#ffe4a8" title="Evict tutorial scenario bricks from GPU 0 and restore your clean workspace">🧪 Tutorial Scenario Loaded · ✕ Unload</button>` : ''}
    <span class="chip ${is2d ? 'gpu-off' : 'gpu-on'}">${is2d ? 'WebGL: OFF (0% GPU)' : 'WebGL: Three.js Spatial'}</span>
  `;
  document.getElementById('btn-unload-scenario-chip')?.addEventListener('click', () => store.unloadScenario('manual unload'));

  const composeTxt = store.lastComposeMs !== null ? `${store.lastComposeMs.toFixed(2)} ms` : (store.heliosLive ? 'syncing…' : 'Demo Mode');
  const decodeTxt = store.activeDecodeTps !== null ? `${store.activeDecodeTps} tok/s (C=${store.concurrency})` : 'idle';
  document.getElementById('ambient-metrics').innerHTML = `
    <span>${store.heliosLive ? 'GPU Mount' : 'Workspace'}: <b class="good">${composeTxt}</b></span>
    <span>Bus: <b>${totalTok.toLocaleString()} / 196,608</b></span>
    <span>Vault: <b>${store.getVaultBricks().length} archived</b></span>
    <span>Decode: <b class="good">${decodeTxt}</b></span>
  `;

  const elCompose = document.getElementById('tel-compose');
  if (elCompose) {
    if (store.lastComposeMs !== null) {
      const tpsEff = totalTok / Math.max(0.0001, store.lastComposeMs / 1000);
      elCompose.textContent = `${store.lastComposeMs.toFixed(2)} ms (${(tpsEff / 1e6).toFixed(1)}M t/s)`;
    } else {
      elCompose.textContent = store.heliosLive ? 'syncing GPU 0…' : 'Demo Mode (offline)';
    }
  }
  const elTtft = document.getElementById('tel-ttft');
  if (elTtft) elTtft.textContent = store.lastTtftMs !== null ? `${store.lastTtftMs.toFixed(1)} ms` : '— (send chat)';
  const elDec = document.getElementById('tel-decode');
  if (elDec) elDec.textContent = store.activeDecodeTps !== null ? `${store.activeDecodeTps} tok/s (C=${store.concurrency})` : '— (idle)';
  const elOcc = document.getElementById('tel-occ');
  if (elOcc) elOcc.textContent = `${totalTok.toLocaleString()} / 196,608 (${totalPages || '?'} pg)`;

  const vramEl = document.getElementById('tel-vram');
  if (vramEl) {
    const g = store.vramMap?.gpu;
    const hasValidVram = Boolean(
      store.heliosLive &&
      g &&
      typeof g.used_mib === 'number' &&
      Number.isFinite(g.used_mib) &&
      typeof g.total_mib === 'number' &&
      Number.isFinite(g.total_mib) &&
      g.total_mib > 0
    );
    if (hasValidVram) {
      const utilStr = typeof g.util_pct === 'number' && Number.isFinite(g.util_pct) ? `${g.util_pct}% GPU` : 'util n/a';
      vramEl.textContent = `${(g.used_mib / 1024).toFixed(1)} / ${(g.total_mib / 1024).toFixed(1)} GiB (${utilStr})`;
    } else {
      vramEl.textContent = store.heliosLive ? 'GPU telemetry unavailable' : 'GPU telemetry unavailable (Demo Mode)';
    }
  }

  const gm = store.gpuMetrics || {};
  const pgEl = document.getElementById('tel-gpu-pages');
  const snEl = document.getElementById('tel-gpu-snaps');
  if (pgEl && gm.flare_total_kv_pages) {
    pgEl.textContent = `${(gm.flare_cached_kv_pages || 0).toLocaleString()} / ${gm.flare_total_kv_pages.toLocaleString()} (${((gm.flare_cached_kv_tokens || 0) / 1e6).toFixed(2)}M t)`;
  }
  if (snEl && gm.flare_snapshot_capacity) {
    const usedSnaps = gm.flare_snapshot_capacity - (gm.flare_free_snapshots || 0);
    snEl.textContent = `${usedSnaps} / ${gm.flare_snapshot_capacity} (${gm.flare_free_snapshots} free)`;
  }
  drawSparkline();
}

function renderTranscript() {
  const host = document.getElementById('chat-scroll');
  host.innerHTML = store.turns.map((t) => {
    const sel = store.snapshotTurnId === t.id;
    const pill = t.snapshot
      ? `🔍 ${t.snapshot.activeIds.length} bricks · ${t.snapshot.tokens.toLocaleString()}t · ${t.snapshot.composeMs.toFixed(2)}ms`
      : `● LIVE`;
    const thinkHtml = t.think
      ? `<details class="think-box"><summary>🧠 Thinking (${t.thinkTokens || '...'} tok — click to expand)</summary><div class="think-body" id="think-${t.id}">${escapeHtml(t.think)}</div></details>`
      : '';
    const toolsHtml = (t.tools || []).map((tc) => `
      <div class="tool-card">
        <div class="tc-head">⚙ ${escapeHtml(tc.name)}(${escapeHtml(JSON.stringify(tc.args))})</div>
        <div>→ ${escapeHtml(tc.result)}</div>
      </div>
    `).join('');

    return `
      <article class="turn-card ${sel ? 'selected' : ''} ${t.pagedOut ? 'paged-out' : ''}" data-card="${t.id}">
        <div class="turn-meta">
          <div style="display:flex;align-items:center;gap:6px">
            <span class="turn-tag ${t.pagedOut ? 'paged' : ''}">TURN ${t.num}${t.pagedOut ? ' · PAGED' : ' · LIVE TAIL'}</span>
            <button class="turn-page-btn" data-page-turn="${t.id}" title="Toggle whether this turn stays in the active conversation tail or pages out">${t.pagedOut ? '↺ Recall' : '☁ Page Out'}</button>
          </div>
          <button class="receipt-pill" data-turn="${t.id}" title="Snap KVDeck Lens to this turn's exact KVReceipt">${pill}</button>
        </div>
        <div class="turn-user">${escapeHtml(t.user)}</div>
        ${thinkHtml}
        ${toolsHtml}
        <div class="turn-agent" id="ans-${t.id}">${t.agent ? renderMarkdown(t.agent) : (store.streaming ? 'Thinking on GPU 0…' : '')}</div>
        <div class="turn-events">
          ${(t.badges || []).map((b) => `<span class="ev-badge ${b.cls}">${escapeHtml(b.txt)}</span>`).join('')}
        </div>
      </article>
    `;
  }).join('');

  host.querySelectorAll('.receipt-pill').forEach((btn) => {
    btn.addEventListener('click', () => store.inspectTurnSnapshot(btn.dataset.turn));
  });
  host.querySelectorAll('.turn-page-btn').forEach((btn) => {
    btn.addEventListener('click', () => store.toggleTurnPaged(btn.dataset.pageTurn));
  });

  const banner = document.getElementById('snapshot-banner');
  if (store.snapshotTurnId) {
    const t = store.turns.find((x) => x.id === store.snapshotTurnId);
    document.getElementById('snapshot-text').textContent = `Time-Machine X-Ray: Viewing exact Turn ${t?.num} KVReceipt`;
    banner.classList.add('visible');
  } else {
    banner.classList.remove('visible');
  }
}

function updateStreamingTurnDOM(turnObj) {
  const ansEl = document.getElementById(`ans-${turnObj.id}`);
  if (ansEl) {
    ansEl.innerHTML = turnObj.agent ? renderMarkdown(turnObj.agent) : 'Thinking on GPU 0…';
  }
  const thinkEl = document.getElementById(`think-${turnObj.id}`);
  if (thinkEl) {
    thinkEl.textContent = turnObj.think;
    thinkEl.scrollTop = thinkEl.scrollHeight;
    const sum = thinkEl.parentElement?.querySelector('summary');
    if (sum) sum.textContent = `🧠 Thinking (${turnObj.thinkTokens} tok — live stream)`;
  } else if (turnObj.think) {
    renderTranscript();
  }
  scrollChatBottom();
}

function renderInspector() {
  const b = store.bricks[store.selectedBrickId] || store.bricks.query;
  const kind = b.state === 'hot' ? 'T2' : b.table;
  const tm = TABLE_META[kind] || TABLE_META.T1;
  const isVault = b.state === 'vault';
  const isHot = b.state === 'hot';
  const span = store.getActiveTokenSpans().find((s) => s.brick.id === b.id);

  const pm = span?.pageMeta;
  const pageText = pm ? `P${pm.page_start}..P${pm.page_end - 1} (${pm.pages}pg)` : (span ? `${span.start}..${span.end}` : 'Vault (0 pg)');

  document.getElementById('brick-inspector').innerHTML = `
    <div class="insp-head">
      <span class="insp-title">${escapeHtml(b.name)}</span>
      <span class="insp-table" style="background:${tm.soft};color:${tm.css};border:1px solid ${tm.css}66">${tm.label}</span>
    </div>
    <div class="insp-desc">${escapeHtml(b.file)} — ${escapeHtml(b.desc)}</div>
    <div class="insp-stats">
      <div class="stat-box"><span>TOKENS</span><b>${b.tokens.toLocaleString()}</b></div>
      <div class="stat-box"><span>GPU PAGES</span><b>${pageText}</b></div>
      <div class="stat-box"><span>REV</span><b>v${b.rev} ${b.pinned ? '📌' : ''}</b></div>
    </div>
    <div class="insp-actions">
      <button class="mini-btn" data-act="explore">🔍 Explore Blocks</button>
      <button class="mini-btn" data-act="view">✎ Edit</button>
      ${isVault
        ? `<button class="mini-btn em" data-act="mount">＋ Mount to GPU</button>`
        : `
          ${!isHot && b.table !== 'T0' ? `<button class="mini-btn em" data-act="hot">🔥 Hot Dock</button>` : ''}
          ${isHot ? `<button class="mini-btn em" data-act="patch">⚡ Rebuild GPU</button>` : ''}
          ${b.table !== 'T0' ? `<button class="mini-btn am" data-act="pin">${b.pinned ? 'Unpin' : '📌 Pin'}</button>` : ''}
          ${b.table !== 'T0' && !b.pinned ? `<button class="mini-btn rose" data-act="evict">🗑 Evict GPU</button>` : ''}
        `}
    </div>
  `;

  const root = document.getElementById('brick-inspector');
  root.querySelector('[data-act="explore"]')?.addEventListener('click', () => openXrayModal('full', b.id));
  root.querySelector('[data-act="view"]')?.addEventListener('click', () => openXrayModal('edit', b.id));
  root.querySelector('[data-act="mount"]')?.addEventListener('click', () => store.mountBrick(b.id));
  root.querySelector('[data-act="hot"]')?.addEventListener('click', () => store.promoteToHot(b.id));
  root.querySelector('[data-act="patch"]')?.addEventListener('click', () => store.triggerCowPatch());
  root.querySelector('[data-act="pin"]')?.addEventListener('click', () => store.togglePin(b.id));
  root.querySelector('[data-act="evict"]')?.addEventListener('click', () => store.evictBrick(b.id));
}

function renderDock() {
  const body = document.getElementById('dock-body');
  document.querySelectorAll('.dock-tab').forEach((t) => t.classList.toggle('active', t.dataset.tab === store.dockTab));

  if (store.dockTab === 'vault') {
    const vault = store.getVaultBricks();
    body.innerHTML = vault.length
      ? vault.map((b) => `
          <div class="vault-item" data-mount="${b.id}">
            <div>
              <div class="v-name">${escapeHtml(b.name)} <span style="opacity:.6;font-weight:400">(${b.tokens}t)</span></div>
              <div class="v-sub">${b.table} · ${escapeHtml(b.reason)}</div>
            </div>
            <span class="v-act">+ Mount</span>
          </div>
        `).join('')
      : `<div style="color:var(--muted);padding:10px 4px">All bricks are currently mounted on the VRAM Bus!</div>`;
    body.querySelectorAll('.vault-item').forEach((el) => {
      el.addEventListener('click', () => store.mountBrick(el.dataset.mount));
    });
  } else if (store.dockTab === 'receipt') {
    body.innerHTML = `<pre class="json-pre">${escapeHtml(JSON.stringify(store.getReceiptJSON(), null, 2))}</pre>`;
  } else {
    body.innerHTML = store.cues.map((c) => `
      <div class="cue-row"><span class="cue-t">[${c.t}]</span><b>${escapeHtml(c.ev)}</b> — ${escapeHtml(c.detail)}</div>
    `).join('');
  }
}

function renderFocus2D() {
  if (store.mode !== '2d') return;
  const spans = store.getActiveTokenSpans();
  const vault = store.getVaultBricks();
  const el = document.getElementById('view-2d');
  const composeStr = store.lastComposeMs !== null ? `${store.lastComposeMs.toFixed(2)} ms` : 'syncing…';

  const fallbackBanner = spatial.webglUnavailable
    ? `<div class="card-2d" style="border-color:rgba(56,226,255,0.4);background:rgba(56,226,255,0.08);margin-bottom:10px;padding:10px 14px;display:flex;align-items:center;justify-content:space-between;gap:12px;">
        <div style="font-size:12px;color:#dff8ff;">
          <b style="color:var(--cyan);">Focus 2D Fallback Active (0% GPU)</b> — ${escapeHtml(spatial.webglReason || 'WebGL is unavailable in this browser session.')} All live KV Bus inspection, eviction, and VRAM map controls remain fully interactive.
        </div>
        <span style="font-family:var(--mono);font-size:10.5px;color:var(--emerald);white-space:nowrap;">2D Mode</span>
      </div>`
    : '';

  el.innerHTML = `
    ${fallbackBanner}
    <div class="card-2d">
      <h3>
        <span>Active GPU VRAM Bus (Focus 2D — WebGL Unmounted · 0% GPU)</span>
        <span style="color:var(--emerald);font-family:var(--mono)">${store.getActiveTokens().toLocaleString()}t · GPU Mount ${composeStr}</span>
      </h3>
      <div class="bus-2d-bar">
        ${spans.map(({ slot, brick: b, pageMeta }) => {
          const cls = b.state === 'hot' ? 'T2' : b.table;
          const pgLabel = pageMeta ? `P${pageMeta.page_start}..P${pageMeta.page_end - 1} (${pageMeta.pages}pg)` : `~${b.tokens}t`;
          return `
            <div class="brick-2d ${cls}" data-sel="${b.id}" style="flex:${Math.max(1, b.tokens / 280)}">
              <div class="b-top">[#${slot}] ${b.state === 'hot' ? '🔥 ' : ''}${escapeHtml(b.name)}</div>
              <div class="b-bot"><span>${pgLabel}</span><span>v${b.rev}</span></div>
            </div>
          `;
        }).join('')}
        <div class="brick-2d BINDER">
          <div class="b-top">🔗 Live Tail</div>
          <div class="b-bot"><span>Join-Table</span><span>GPU 0</span></div>
        </div>
      </div>
      <div style="margin-top:10px;display:flex;gap:8px;flex-wrap:wrap;align-items:center">
        <span style="font-size:11.5px;color:var(--muted)">Selected: <b style="color:#fff;font-family:var(--mono)">${escapeHtml(store.bricks[store.selectedBrickId]?.name)}</b></span>
        <button class="mini-btn em" id="f2d-view">🔍 Block Explorer (Select→Evict)</button>
        <button class="mini-btn" id="f2d-vram">🧬 96 GiB GPU VRAM Map</button>
        <button class="mini-btn em" id="f2d-inject">＋ Inject File Mid-Bus</button>
        <button class="mini-btn em" id="f2d-hot">🔥 Promote Hot</button>
        <button class="mini-btn vi" id="f2d-evict">🗑 Evict From GPU</button>
      </div>
    </div>

    ${store.vramMap ? buildCompactVramCardHtml(store.vramMap) : ''}

    ${store.fanout.active ? `
      <div class="card-2d">
        <h3><span>◈ Real Shared-VRAM Parallel Fan-Out (Live Helios GPU 0)</span><span style="color:var(--cyan)">${store.fanout.running ? 'Running live…' : `Done in ${store.fanout.wallS}s`}</span></h3>
        <div class="fanout-2d-grid">
          ${store.fanout.lanes.map((l) => `
            <div class="lane-2d ${l.status === 'done' ? 'winner' : ''}">
              <div style="display:flex;justify-content:space-between"><b>${escapeHtml(l.brick)}</b><span>${l.decode_tps ? `${l.decode_tps} tok/s` : l.status}</span></div>
              <div style="color:var(--muted);margin-top:3px;font-size:10.5px">${escapeHtml(l.answer)}</div>
              <div class="prog-track"><div class="prog-fill" style="width:${Math.round((l.prog || 0) * 100)}%"></div></div>
            </div>
          `).join('')}
        </div>
      </div>
    ` : ''}

    <div style="display:grid;grid-template-columns:1fr 1fr;gap:14px">
      <div class="card-2d">
        <h3><span>Archived Vault (Click to Extract & Mount on GPU 0)</span><span>${vault.length} unmounted</span></h3>
        ${vault.map((b) => `
          <div class="vault-item" data-m2d="${b.id}">
            <div>
              <div class="v-name">${escapeHtml(b.name)} (${b.tokens}t)</div>
              <div class="v-sub">${b.table} · ${escapeHtml(b.reason)}</div>
            </div>
            <span class="v-act">+ Mount</span>
          </div>
        `).join('') || '<div style="color:var(--muted);font-size:12px">Vault empty — all bricks mounted.</div>'}
      </div>

      <div class="card-2d">
        <h3><span>Live Orrery-Compatible KVReceipt JSON</span><span>0 Compactions</span></h3>
        <pre class="json-pre">${escapeHtml(JSON.stringify(store.getReceiptJSON(), null, 2))}</pre>
      </div>
    </div>
  `;

  el.querySelectorAll('[data-sel]').forEach((n) => n.addEventListener('click', () => store.selectBrick(n.dataset.sel)));
  el.querySelectorAll('[data-m2d]').forEach((n) => n.addEventListener('click', () => store.mountBrick(n.dataset.m2d)));
  el.querySelector('#f2d-view')?.addEventListener('click', () => openXrayModal('full', store.selectedBrickId));
  el.querySelector('#f2d-vram')?.addEventListener('click', () => openVramModal());
  el.querySelector('#f2d-inject')?.addEventListener('click', () => openInjectModal(2));
  el.querySelector('#f2d-hot')?.addEventListener('click', () => store.promoteToHot(store.selectedBrickId));
  el.querySelector('#f2d-evict')?.addEventListener('click', () => store.evictBrick(store.selectedBrickId));
}

function renderAll() {
  const pane = document.getElementById('lens-pane');
  pane.classList.toggle('mode-2d', store.mode === '2d');
  pane.classList.toggle('mode-bench', store.mode === 'bench');
  pane.classList.toggle('mode-orrery', store.mode === 'orrery');

  document.querySelectorAll('.mode-btn').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.mode === store.mode);
  });

  if (store.mode === '2d') {
    spatial.destroy();
  } else {
    const mounted = spatial.running || spatial.mount() !== false;
    if (!mounted) {
      store.mode = '2d';
      pane.classList.add('mode-2d');
      pane.classList.remove('mode-bench', 'mode-orrery');
      document.querySelectorAll('.mode-btn').forEach((btn) => {
        btn.classList.toggle('active', btn.dataset.mode === '2d');
      });
    } else {
      spatial.syncLayout();
    }
  }

  renderHeliosPill();
  renderAmbient();
  renderTranscript();
  renderInspector();
  renderDock();
  renderFocus2D();
}

/* ============================================================================
 * 5. INTERACTIVE TEXT-TO-KV-BLOCK EXPLORER (REAL 64-TOKEN GPU KV PAGES)
 * ========================================================================== */

let xrayTab = 'full';
let explorerSelection = null; // { brickId, startChar, endChar, pageStart, pageEnd, text }

function openXrayModal(tab = 'full', brickId = null) {
  closeModals();
  store.toggleContrast(false, true);
  if (brickId) store.selectBrick(brickId);
  xrayTab = tab;
  explorerSelection = null;
  store.setHighlight(null, null);
  const sheet = document.getElementById('xray-sheet');
  if (sheet) { sheet.style.transform = ''; sheet.dataset.dx = '0'; sheet.dataset.dy = '0'; }
  document.getElementById('xray-modal').classList.add('visible');
  renderXrayModal();
  if (brickId && tab === 'full') {
    const seg = document.querySelector(`#xray-body .kv-segment[data-seg-brick="${brickId}"]`);
    seg?.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }
  if (!Object.keys(store.brickPageMap).length && store.heliosLive) {
    store.syncLiveGpuBus('block explorer open');
  }
}

function renderXrayModalIfOpen() {
  if (document.getElementById('xray-modal')?.classList.contains('visible')) {
    renderXrayModal();
  }
}

function updateExplorerSelectionHighlight(sel) {
  explorerSelection = sel;
  const bar = document.getElementById('surgical-bar');
  const tiles = document.querySelectorAll('#explorer-page-grid .kv-page-tile');
  const segs = document.querySelectorAll('#xray-body .kv-segment');

  tiles.forEach((t) => {
    const p = Number(t.dataset.page);
    const bid = t.dataset.brickId;
    const isLit = Boolean(sel && bid === sel.brickId && p >= sel.pageStart && p <= sel.pageEnd);
    t.classList.toggle('lit', isLit);
  });
  segs.forEach((s) => {
    s.classList.toggle('highlighted', Boolean(sel && s.dataset.segBrick === sel.brickId));
  });

  if (sel) {
    store.setHighlight(sel.brickId, [sel.pageStart, sel.pageEnd]);
    const b = store.bricks[sel.brickId];
    const pageCount = Math.max(1, sel.pageEnd - sel.pageStart + 1);
    const mib = (pageCount * 696320 / (1024 * 1024)).toFixed(2);
    const estTok = Math.max(1, Math.round((sel.endChar - sel.startChar) / 3.8));
    if (bar) {
      bar.className = 'surgical-bar active-sel';
      const pageRangeLabel = sel.isEstimate
        ? `<b>≈ Estimated Pages P${sel.pageStart}..P${sel.pageEnd}</b> (char-ratio estimate · ${pageCount} × 64-tok FP8 = ${mib} MiB)`
        : `<b>Exact Page${pageCount > 1 ? 's' : ''} P${sel.pageStart}${sel.pageEnd > sel.pageStart ? `..P${sel.pageEnd}` : ''}</b> (${pageCount} × 64-tok FP8 = ${mib} MiB)`;
      bar.innerHTML = `
        <div>
          <b>🔥 LIT UP ON GPU 0:</b> ${sel.endChar - sel.startChar} chars (~${estTok}t) inside <code>${escapeHtml(b?.name || sel.brickId)}</code>
          → ${pageRangeLabel}
        </div>
        <div style="display:flex;gap:6px;flex-wrap:wrap">
          ${b?.table !== 'T0' ? `<button class="mini-btn rose" id="btn-excise-sel">✂ Excise Selected Text & Rebuild on GPU 0</button>` : ''}
          ${b?.id === 'squirrels' && store.bricks.rabbits ? `<button class="mini-btn em" id="btn-swap-sq-rabbits">🐇 Swap Squirrels → Rabbits In-Place (Middle Slot!)</button>` : ''}
          ${b?.table !== 'T0' && !b?.pinned ? `<button class="mini-btn am" id="btn-evict-sel-brick">🗑 Evict Entire Brick (/v1/kv/evict)</button>` : ''}
          <button class="mini-btn em" id="btn-verify-warmind">🧪 Ask Real WARMIND Now</button>
        </div>
      `;
      document.getElementById('btn-excise-sel')?.addEventListener('click', () => exciseCurrentSelection());
      document.getElementById('btn-swap-sq-rabbits')?.addEventListener('click', async () => {
        explorerSelection = null;
        await store.swapBrickInPlace('squirrels', 'rabbits');
        renderXrayModal();
        const seg = document.querySelector('#xray-body .kv-segment[data-seg-brick="rabbits"]');
        seg?.scrollIntoView({ behavior: 'smooth', block: 'center' });
      });
      document.getElementById('btn-evict-sel-brick')?.addEventListener('click', async () => {
        const bid = sel.brickId;
        explorerSelection = null;
        await store.evictBrick(bid);
        renderXrayModal();
      });
      document.getElementById('btn-verify-warmind')?.addEventListener('click', () => {
        const bName = b?.name || sel.brickId;
        // Keep Block Explorer open right beside the live unblurred Chat Pane!
        store.sendLiveMessage(
          ['mice', 'squirrels', 'rabbits', 'raccoons'].includes(b?.id)
            ? 'Check ONLY your currently mounted GPU KV bricks and reply in 4 short bullets: (1) Mice (GARAGE_GAP_MM / MOUSE_SEAL_MATERIAL)? (2) Squirrels (BAFFLE_DIAMETER_INCHES / BIRDSEED_ADDITIVE)? (3) Rabbits (FENCE_HEIGHT_INCHES / FAVORITE_CROP)? (4) Raccoons (COMPOST_LATCH_TYPE / RACCOON_VISIT_HOUR)? If an animal is not in context, say NOT IN CONTEXT.'
            : `Check ONLY your currently mounted GPU KV bricks right now: what is currently inside ${bName}?`
        );
      });
    }
  } else {
    store.setHighlight(null, null);
    if (bar) {
      bar.className = 'surgical-bar';
      bar.innerHTML = `
        <div>👆 <b>Highlight any text inside a brick below with your mouse</b> (or click any 64-tok GPU Page tile <code>P#</code> above) to light up its exact GPU KV blocks & 3D cartridge!</div>
        <div style="font-size:10px;color:var(--muted)">1 page = 64 tok = 0.664 MiB FP8</div>
      `;
    }
  }
}

async function exciseCurrentSelection() {
  if (!explorerSelection) return;
  const { brickId, startChar, endChar } = explorerSelection;
  const b = store.bricks[brickId];
  if (!b || b.table === 'T0') return;
  const before = b.content.slice(0, startChar);
  const after = b.content.slice(endChar);
  const next = (before + after).replace(/\n{3,}/g, '\n\n').trim();
  explorerSelection = null;
  store.setHighlight(null, null);
  if (next.length < 40) {
    await store.evictBrick(brickId);
  } else {
    await store.updateBrickContent(brickId, next + '\n');
  }
  renderXrayModal();
}

function selectSubstringInExplorer(brickId, needle) {
  const pre = document.querySelector(`#xray-body .kv-seg-pre[data-brick-id="${brickId}"]`);
  const b = store.bricks[brickId];
  if (!pre || !b) return;
  const textNode = pre.firstChild;
  if (!textNode || textNode.nodeType !== Node.TEXT_NODE) return;
  const txt = textNode.textContent || '';
  const start = txt.indexOf(needle);
  if (start < 0) return;
  let end = txt.indexOf('\n\n', start);
  if (end < 0) end = txt.length;
  const range = document.createRange();
  range.setStart(textNode, start);
  range.setEnd(textNode, end);
  const sel = window.getSelection();
  sel.removeAllRanges();
  sel.addRange(range);
  pre.scrollIntoView({ behavior: 'smooth', block: 'center' });
  handlePreSelection(pre, b, start, end);
}

function resolveBrickPageSpan(brick) {
  if (!brick) return { page_start: 0, pages: 1 };
  const pm = store.brickPageMap?.[brick.id];
  if (pm && Number.isFinite(Number(pm.page_start)) && Number.isFinite(Number(pm.pages))) {
    return { page_start: Number(pm.page_start), pages: Math.max(1, Number(pm.pages)) };
  }
  const spans = store.getActiveTokenSpans ? store.getActiveTokenSpans() : [];
  let fallbackCursor = 0;
  for (const sp of spans) {
    const b = sp.brick;
    const spMeta = sp.pageMeta;
    const pages = spMeta ? Math.max(1, Number(spMeta.pages)) : Math.max(1, Math.ceil((b.tokens || 0) / 64));
    const pStart = spMeta ? Number(spMeta.page_start) : fallbackCursor;
    if (b.id === brick.id) {
      return { page_start: pStart, pages };
    }
    fallbackCursor = pStart + pages;
  }
  return { page_start: 0, pages: Math.max(1, Math.ceil((brick.tokens || 0) / 64)) };
}

function handlePreSelection(preEl, brick, startChar, endChar, opts = {}) {
  const len = Math.max(1, (brick.content || '').length);
  const span = resolveBrickPageSpan(brick);
  const p0 = span.page_start;
  const pages = span.pages;
  let pageStart;
  let pageEnd;
  if (Number.isInteger(opts.exactPage)) {
    pageStart = opts.exactPage;
    pageEnd = opts.exactPage;
  } else {
    const frac0 = Math.max(0, Math.min(0.9999, startChar / len));
    const frac1 = Math.max(frac0, Math.min(1.0, endChar / len));
    const relStart = Math.floor(frac0 * pages);
    const relEnd = Math.min(pages - 1, Math.max(relStart, Math.ceil(frac1 * pages) - 1));
    pageStart = p0 + relStart;
    pageEnd = p0 + relEnd;
  }
  const isEstimate = !Number.isInteger(opts.exactPage);
  updateExplorerSelectionHighlight({
    brickId: brick.id,
    startChar,
    endChar,
    pageStart,
    pageEnd,
    isEstimate,
    text: brick.content.slice(startChar, endChar),
  });
}

function renderXrayModal() {
  document.getElementById('xray-tab-full').classList.toggle('em', xrayTab === 'full');
  document.getElementById('xray-tab-edit').classList.toggle('em', xrayTab === 'edit');
  const helpers = document.getElementById('xray-quick-helpers');
  const sq = store.bricks.squirrels;
  const inWildlifeLab = activeClassId === 'squirrels_real' && store.activeScenario?.id === 'wildlife';
  if (helpers) {
    if (!inWildlifeLab) {
      // Outside Lab 1, keep Block Explorer 100% clean — zero tutorial wildlife buttons!
      helpers.innerHTML = store.activeScenario
        ? `<button class="mini-btn" id="btn-xray-unload-wildlife">✕ Unload Active Scenario</button>`
        : '';
      document.getElementById('btn-xray-unload-wildlife')?.addEventListener('click', async () => {
        await store.unloadScenario('unloaded from Block Explorer');
        renderXrayModal();
      });
    } else if (sq && sq.state !== 'vault') {
      helpers.innerHTML = `
        <button class="mini-btn am" id="btn-xray-hl-baffle">🎯 Highlight Squirrels</button>
        <button class="mini-btn em" id="btn-xray-swap-rabbits">🐇 Excise Squirrels & Splice Rabbits!</button>
        <button class="mini-btn rose" id="btn-xray-evict-sq">🗑 Evict Squirrels</button>
        <button class="mini-btn" id="btn-xray-unload-wildlife">✕ Unload Scenario</button>
      `;
      document.getElementById('btn-xray-hl-baffle')?.addEventListener('click', () => selectSubstringInExplorer('squirrels', '# Section 1'));
      document.getElementById('btn-xray-swap-rabbits')?.addEventListener('click', async () => {
        await store.swapBrickInPlace('squirrels', 'rabbits');
        renderXrayModal();
        const seg = document.querySelector('#xray-body .kv-segment[data-seg-brick="rabbits"]');
        seg?.scrollIntoView({ behavior: 'smooth', block: 'center' });
      });
      document.getElementById('btn-xray-evict-sq')?.addEventListener('click', async () => {
        await store.evictBrick('squirrels');
        renderXrayModal();
      });
      document.getElementById('btn-xray-unload-wildlife')?.addEventListener('click', async () => {
        await store.unloadScenario('unloaded from Block Explorer');
        renderXrayModal();
      });
    } else {
      helpers.innerHTML = `
        <button class="mini-btn em" id="btn-xray-ask-4">🧪 Ask Real WARMIND All 4 Animals Now</button>
        <button class="mini-btn" id="btn-xray-reset-wildlife">↺ Reset Sandwich</button>
        <button class="mini-btn" id="btn-xray-unload-wildlife">✕ Unload Scenario</button>
      `;
      document.getElementById('btn-xray-ask-4')?.addEventListener('click', () => {
        // Keep Block Explorer open right beside the live unblurred Chat Pane!
        store.sendLiveMessage('Check ONLY your currently mounted GPU KV bricks and reply in 4 short bullets: (1) Mice (GARAGE_GAP_MM / MOUSE_SEAL_MATERIAL)? (2) Squirrels (BAFFLE_DIAMETER_INCHES / BIRDSEED_ADDITIVE)? (3) Rabbits (FENCE_HEIGHT_INCHES / FAVORITE_CROP)? (4) Raccoons (COMPOST_LATCH_TYPE / RACCOON_VISIT_HOUR)? If an animal is not in context, say NOT IN CONTEXT.');
      });
      document.getElementById('btn-xray-reset-wildlife')?.addEventListener('click', async () => {
        await store.mountWildlifeSandwich();
        renderXrayModal();
      });
      document.getElementById('btn-xray-unload-wildlife')?.addEventListener('click', async () => {
        await store.unloadScenario('unloaded from Block Explorer');
        renderXrayModal();
      });
    }
  }

  const body = document.getElementById('xray-body');

  if (xrayTab === 'full') {
    const spans = store.getActiveTokenSpans();
    const activeHist = store.turns.filter((t) => !t.pagedOut && t.agent);

    // Build real 64-token GPU page tiles across all mounted bricks
    let fallbackCursor = 0;
    const pageTiles = [];
    spans.forEach(({ brick: b, pageMeta }) => {
      const pages = pageMeta ? pageMeta.pages : Math.max(1, Math.ceil(b.tokens / 64));
      const pStart = pageMeta ? pageMeta.page_start : fallbackCursor;
      fallbackCursor = pStart + pages;
      const tileCls = b.id === 'squirrels' ? 'SQUIRREL' : (b.state === 'hot' ? 'T2' : b.table);
      for (let i = 0; i < pages; i++) {
        const pIdx = pStart + i;
        pageTiles.push(`
          <div class="kv-page-tile ${tileCls}" data-page="${pIdx}" data-brick-id="${b.id}" data-rel-idx="${i}" data-rel-total="${pages}" title="GPU KV Page P${pIdx} (64 tok · 0.664 MiB FP8) → ${escapeHtml(b.name)}">
            P${pIdx}
          </div>
        `);
      }
    });

    const totalPages = pageTiles.length;
    const totalMib = (totalPages * 696320 / (1024 * 1024)).toFixed(2);
    const syncedBadge = Object.keys(store.brickPageMap).length
      ? `<span style="color:var(--emerald)">● LIVE GPU 0 SYNCED (${totalPages} × 64-tok pages · ${totalMib} MiB FP8)</span>`
      : `<span style="color:var(--amber)">⏳ Syncing exact GPU page offsets…</span>`;

    let html = `
      <div class="explorer-dock-top">
        <div class="vram-card" style="padding:10px 12px;gap:7px">
          <div class="vram-card-head">
            <span><b>REAL 64-TOKEN GPU KV PAGE BLOCKS</b> (Click a page tile OR highlight text below to light up exact pages!)</span>
            ${syncedBadge}
          </div>
          <div id="explorer-page-grid" class="kv-page-grid">${pageTiles.join('')}</div>
        </div>

        <div id="surgical-bar" class="surgical-bar" style="position:static">
          <div>👆 <b>Highlight any text inside a brick below with your mouse</b> (or click any 64-tok GPU Page tile <code>P#</code> above) to light up its exact GPU KV blocks & 3D cartridge!</div>
          <div style="font-size:10px;color:var(--muted)">1 page = 64 tok = 0.664 MiB FP8</div>
        </div>
      </div>

      <div class="explorer-scroll-list">
    `;

    spans.forEach(({ slot, brick: b, start, end, pageMeta }) => {
      const cls = b.state === 'hot' ? 'T2' : b.table;
      const pgInfo = pageMeta
        ? `GPU Pages P${pageMeta.page_start}..P${pageMeta.page_end - 1} (${pageMeta.pages} × 64t = ${(pageMeta.pages * 696320 / (1024 * 1024)).toFixed(2)} MiB)`
        : `~${b.tokens}t (syncing…)`;
      html += `
        <div class="kv-segment ${cls}" data-seg-brick="${b.id}">
          <div class="kv-seg-head">
            <span><b>[Slot ${slot} · ${cls}]</b> ${escapeHtml(b.file)} (v${b.rev})</span>
            <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">
              <span style="color:var(--cyan)">${pgInfo}</span>
              <span style="color:var(--muted)">pos ${start}..${end}</span>
              <button class="mini-btn" data-edit-seg="${b.id}">✎ Full Edit</button>
              ${b.table !== 'T0' && !b.pinned ? `<button class="mini-btn rose" data-evict-seg="${b.id}">🗑 Evict</button>` : ''}
            </div>
          </div>
          <pre class="kv-seg-pre selectable" data-brick-id="${b.id}">${escapeHtml(b.content)}</pre>
        </div>
      `;
      if (slot < spans.length - 1) {
        html += `
          <div class="insert-divider">
            <button class="insert-slot-btn" data-ins-slot="${slot + 1}">＋ Splice Real File Right Here (Slot #${slot + 1} — Mid-Bus RoPE!)</button>
          </div>
        `;
      }
    });

    html += `
      <div class="kv-segment BINDER">
        <div class="kv-seg-head">
          <span><b>[TAIL · Live Join-Table + ${activeHist.length} Active Chat Turns]</b></span>
          <span style="color:var(--cyan)">Paged turns excluded from GPU KV tail</span>
        </div>
        <pre class="kv-seg-pre">${escapeHtml(
          activeHist.length
            ? activeHist.map((h) => `[Turn ${h.num}] User: ${h.user}\nAssistant: ${h.agent}`).join('\n\n')
            : '(All earlier turns are paged verbatim into the Vault — active chat tail is 100% clean!)'
        )}</pre>
      </div>
      </div>
    `;
    body.innerHTML = html;

    // Bind clickable 64-tok GPU page tiles → highlights the exact text slice inside the brick!
    body.querySelectorAll('#explorer-page-grid .kv-page-tile').forEach((tile) => {
      tile.addEventListener('click', () => {
        const bid = tile.dataset.brickId;
        const relIdx = Number(tile.dataset.relIdx);
        const relTot = Math.max(1, Number(tile.dataset.relTotal));
        const b = store.bricks[bid];
        const pre = body.querySelector(`.kv-seg-pre[data-brick-id="${bid}"]`);
        if (!b || !pre || !pre.firstChild) return;
        const len = b.content.length;
        const sChar = Math.floor((relIdx / relTot) * len);
        const eChar = Math.min(len, Math.max(sChar + 1, Math.ceil(((relIdx + 1) / relTot) * len)));
        const range = document.createRange();
        range.setStart(pre.firstChild, sChar);
        range.setEnd(pre.firstChild, eChar);
        const sel = window.getSelection();
        sel.removeAllRanges();
        sel.addRange(range);
        const pageIdx = Number(tile.dataset.page);
        pre.scrollIntoView({ behavior: 'smooth', block: 'center' });
        handlePreSelection(pre, b, sChar, eChar, Number.isInteger(pageIdx) ? { exactPage: pageIdx } : {});
      });
    });

    // Bind real mouse text highlighting inside every brick's <pre>!
    body.querySelectorAll('.kv-seg-pre.selectable').forEach((pre) => {
      const checkSel = () => {
        const sel = window.getSelection();
        if (!sel || sel.isCollapsed || !sel.rangeCount) return;
        const range = sel.getRangeAt(0);
        if (!pre.contains(range.startContainer) || !pre.contains(range.endContainer)) return;
        const b = store.bricks[pre.dataset.brickId];
        if (!b) return;
        const rBefore = document.createRange();
        rBefore.selectNodeContents(pre);
        rBefore.setEnd(range.startContainer, range.startOffset);
        const startChar = rBefore.toString().length;
        const selLen = range.toString().length;
        if (selLen > 0) {
          handlePreSelection(pre, b, startChar, Math.min(b.content.length, startChar + selLen));
        }
      };
      pre.addEventListener('mouseup', checkSel);
      pre.addEventListener('keyup', checkSel);
    });

    body.querySelectorAll('[data-edit-seg]').forEach((btn) => {
      btn.addEventListener('click', () => {
        store.selectBrick(btn.dataset.editSeg);
        xrayTab = 'edit';
        renderXrayModal();
      });
    });
    body.querySelectorAll('[data-evict-seg]').forEach((btn) => {
      btn.addEventListener('click', async () => {
        await store.evictBrick(btn.dataset.evictSeg);
        renderXrayModal();
      });
    });
    body.querySelectorAll('[data-ins-slot]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const slot = Number(btn.dataset.insSlot);
        closeModals();
        openInjectModal(slot);
      });
    });
  } else {
    const b = store.bricks[store.selectedBrickId] || store.bricks.query;
    body.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;font-family:var(--mono);font-size:11.5px">
        <span>Editing: <b style="color:#fff">${escapeHtml(b.file)}</b> (v${b.rev} · ${b.tokens}t)</span>
        <span style="color:var(--emerald)">Saves directly to live Blackwell GPU 0 via /v1/kv/extract + /v1/kv/mount!</span>
      </div>
      <textarea id="xray-editor" class="kv-editor">${escapeHtml(b.content)}</textarea>
      <div style="display:flex;justify-content:flex-end;gap:8px">
        <button id="xray-save-gpu" class="pill-btn primary">⚡ Save & Rebuild Brick on Real GPU 0</button>
      </div>
    `;
    document.getElementById('xray-save-gpu').addEventListener('click', async () => {
      const txt = document.getElementById('xray-editor').value;
      await store.updateBrickContent(b.id, txt);
      xrayTab = 'full';
      renderXrayModal();
    });
  }
}

/* ============================================================================
 * 5B. PHYSICAL 96 GiB BLACKWELL GPU VRAM BLOCK GRAPH MODAL
 * ========================================================================== */

function buildCompactVramCardHtml(v) {
  if (!v) return '';
  const num = (val, fallback = 0) => (typeof val === 'number' && Number.isFinite(val) ? val : fallback);
  const hasNum = (val) => typeof val === 'number' && Number.isFinite(val);
  const gpu = v.gpu || {};
  const hasGpu = hasNum(gpu.total_mib) && gpu.total_mib > 0 && hasNum(gpu.used_mib);
  const totalMib = Math.max(1, num(gpu.total_mib, 97887));
  const usedMib = num(gpu.used_mib, 0);
  const weightsMib = num(v.weights_resident_mib, 0);
  const rtMib = num(v.runtime_graphs_mib, 0);
  const kvArenaMib = num(v.kv_arena_mib, 0);
  const hasPages = hasNum(v.total_kv_pages);
  const totalKvPages = num(v.total_kv_pages, 0);
  const freeKvPages = num(v.free_kv_pages, 0);
  const wPct = ((weightsMib / totalMib) * 100).toFixed(1);
  const rPct = ((rtMib / totalMib) * 100).toFixed(1);
  const kvPct = ((kvArenaMib / totalMib) * 100).toFixed(1);
  const alloc = v.session_alloc || {};
  const gpuHeadline = hasGpu
    ? `${(usedMib / 1024).toFixed(1)} / ${(totalMib / 1024).toFixed(1)} GiB${hasNum(gpu.util_pct) ? ` · ${gpu.util_pct}% util` : ''}`
    : 'Telemetry unavailable';
  const kvLabel = hasPages
    ? `FP8 KV Arena ${(kvArenaMib / 1024).toFixed(1)}G (${totalKvPages.toLocaleString()} × 64t pages · ${freeKvPages.toLocaleString()} free)`
    : `FP8 KV Arena ${(kvArenaMib / 1024).toFixed(1)}G (Page counts unavailable)`;
  return `
    <div class="card-2d">
      <h3>
        <span>🧬 Physical Blackwell GPU 0 VRAM (${gpuHeadline})</span>
        <span style="font-family:var(--mono);color:var(--cyan)">New-Way: ${num(alloc.new_way_pages, 0)} pg · Old-Way: ${num(alloc.old_way_pages, 0)} pg (${num(alloc.old_way_squirrel_pages, 0)} stuck)</span>
      </h3>
      <div class="vram-bar-96" style="height:34px">
        <div class="vram-seg weights" style="width:${wPct}%">Weights ${(weightsMib / 1024).toFixed(1)}G</div>
        <div class="vram-seg runtime" style="width:${rPct}%">RT ${(rtMib / 1024).toFixed(1)}G</div>
        <div class="vram-seg kv-cached" style="width:${kvPct}%">${kvLabel}</div>
      </div>
    </div>
  `;
}

function openVramModal() {
  closeModals();
  store.toggleContrast(false, true);
  const sheet = document.getElementById('vram-sheet');
  if (sheet) { sheet.style.transform = ''; sheet.dataset.dx = '0'; sheet.dataset.dy = '0'; }
  document.getElementById('vram-modal').classList.add('visible');
  renderVramModal();
  store.fetchGpuVramMap();
}

function renderVramModalIfOpen() {
  if (document.getElementById('vram-modal')?.classList.contains('visible')) {
    renderVramModal();
  }
}

function renderVramModal() {
  const body = document.getElementById('vram-body');
  if (!body) return;
  const v = store.vramMap;
  if (!v) {
    body.innerHTML = `<div style="padding:20px;font-family:var(--mono);color:var(--muted)">Fetching live nvidia-smi + Helios Prometheus gauges from GPU 0…</div>`;
    return;
  }

  const num = (val, fallback = 0) => (typeof val === 'number' && Number.isFinite(val) ? val : fallback);
  const hasNum = (val) => typeof val === 'number' && Number.isFinite(val);
  const gpu = v.gpu || {};
  const hasGpuTelemetry = hasNum(gpu.total_mib) && gpu.total_mib > 0 && hasNum(gpu.used_mib);
  const totalMib = Math.max(1, num(gpu.total_mib, 97887));
  const usedMib = num(gpu.used_mib, 0);
  const weightsMib = num(v.weights_resident_mib, 0);
  const engramMib = num(v.engram_ram_mib, 0);
  const rtMib = num(v.runtime_graphs_mib, 0);
  const kvArenaMib = num(v.kv_arena_mib, 0);
  const hasPageCounts = hasNum(v.total_kv_pages);
  const totalKvPages = num(v.total_kv_pages, 0);
  const cachedKvPages = num(v.cached_kv_pages, 0);
  const freeKvPages = num(v.free_kv_pages, 0);
  const snapCap = num(v.snapshot_capacity, 972);
  const freeSnaps = num(v.free_snapshots, 0);
  const activeReqs = num(v.active_requests, 0);
  const freeReqSlots = num(v.free_request_slots, 0);
  const hostCacheMib = num(v.host_cache_mib, 0);

  const wPct = (weightsMib / totalMib) * 100;
  const rtPct = (rtMib / totalMib) * 100;
  const kvTotalPct = (kvArenaMib / totalMib) * 100;

  // Breakdown INSIDE the 71.3 GiB KV arena
  const totalP = Math.max(1, totalKvPages);
  const alloc = v.session_alloc || {};
  const newPages = num(alloc.new_way_pages, 0);
  const oldPages = num(alloc.old_way_pages, 0);
  const oldSqPages = num(alloc.old_way_squirrel_pages, 0);
  const cachedOtherPages = Math.max(0, cachedKvPages - newPages);
  const inflightPages = num(v.active_inflight_pages, 0);
  const freePages = freeKvPages;

  const kvArenaCachedPct = (cachedOtherPages / totalP) * kvTotalPct;
  const kvArenaInflightPct = (inflightPages / totalP) * kvTotalPct;
  const kvArenaNewPct = Math.max(newPages > 0 ? 1.2 : 0, (newPages / totalP) * kvTotalPct);
  const kvArenaOldPct = Math.max(oldPages > 0 ? 1.2 : 0, (oldPages / totalP) * kvTotalPct);
  const kvArenaFreePct = Math.max(2, kvTotalPct - kvArenaCachedPct - kvArenaInflightPct - kvArenaNewPct - kvArenaOldPct);

  const usedSnaps = Math.max(0, snapCap - freeSnaps);
  const snapPct = Math.min(100, (usedSnaps / Math.max(1, snapCap)) * 100);

  // Build individual 64-tok page tiles for NEW WAY (real bricks from Helios!)
  const newBricks = alloc.new_way_bricks || [];
  const newTilesHtml = newBricks.length
    ? newBricks.map((bm) => {
        const cls = bm.id === 'squirrels' ? 'SQUIRREL' : bm.table;
        let out = '';
        for (let p = bm.page_start; p < bm.page_end; p++) {
          out += `<div class="kv-page-tile ${cls}" data-jump-brick="${bm.id}" title="KVDeck New-Way Page P${p} (64t · 0.664 MiB) — ${escapeHtml(bm.name)}">P${p}</div>`;
        }
        return out;
      }).join('')
    : `<div style="font-family:var(--mono);font-size:11px;color:var(--muted);padding:6px">Click "↻ Refresh Live GPU" or mount any brick to see exact New-Way 64-tok pages!</div>`;

  // Build individual 64-tok page tiles for OLD WAY (from real /api/compare_live run!)
  let oldTilesHtml = '';
  if (oldPages > 0) {
    const cleanOldPages = Math.max(0, oldPages - oldSqPages);
    const maxShow = Math.min(oldPages, 120);
    for (let i = 0; i < maxShow; i++) {
      const isSq = i >= Math.floor(cleanOldPages * 0.65) && i < Math.floor(cleanOldPages * 0.65) + oldSqPages;
      oldTilesHtml += `<div class="kv-page-tile ${isSq ? 'OLD-STUCK' : 'OLD-BASE'}" title="${isSq ? 'STUCK SQUIRREL PAGE (cannot evict in classic append-only chat!)' : 'Classic append-only prompt page'}">${isSq ? `🐿${i}` : `A${i}`}</div>`;
    }
    if (oldPages > maxShow) {
      oldTilesHtml += `<div class="kv-page-tile OLD-BASE">+${oldPages - maxShow} more</div>`;
    }
  } else {
    oldTilesHtml = `
      <div style="padding:8px;font-size:11.5px;color:var(--muted);line-height:1.45">
        No Old-Way append-only benchmark measured yet in this session.<br/>
        <button class="mini-btn am" id="vram-run-compare" style="margin-top:7px">⚡ Run Real Old-vs-New GPU 0 Proof Now</button>
      </div>
    `;
  }

  body.innerHTML = `
    <div class="vram-summary-grid">
      <div class="vram-kpi">
        <span>PHYSICAL GPU 0 (nvidia-smi)</span>
        <b style="color:var(--cyan)">${hasGpuTelemetry ? `${(usedMib / 1024).toFixed(2)} / ${(totalMib / 1024).toFixed(2)} GiB` : 'Telemetry unavailable'}</b>
        <small>${escapeHtml(gpu.name || 'No live GPU connected')}${hasNum(gpu.util_pct) ? ` · Util ${gpu.util_pct}%` : ''}</small>
      </div>
      <div class="vram-kpi">
        <span>RESIDENT MODEL WEIGHTS</span>
        <b style="color:var(--amber)">${(weightsMib / 1024).toFixed(2)} GiB VRAM</b>
        <small>+ ${(engramMib / 1024).toFixed(2)} GiB Engram PLE in Host RAM</small>
      </div>
      <div class="vram-kpi">
        <span>FP8 KV PAGE ARENA (64t / pg)</span>
        <b style="color:var(--emerald)">${hasPageCounts ? `${(kvArenaMib / 1024).toFixed(2)} GiB (${totalKvPages.toLocaleString()} pg)` : 'Page counts unavailable'}</b>
        <small>${hasPageCounts ? `${freeKvPages.toLocaleString()} free · ${cachedKvPages.toLocaleString()} cached (${((cachedKvPages * 64) / 1e6).toFixed(2)}M tok)` : 'Attach live Helios GPU backend for page arena gauges'}</small>
      </div>
      <div class="vram-kpi">
        <span>GDN STATE_ROWS SNAPSHOTS</span>
        <b style="color:var(--violet)">${usedSnaps} / ${snapCap} used</b>
        <small>${freeSnaps} free · ${activeReqs}/${activeReqs + freeReqSlots} active req slots</small>
      </div>
    </div>

    <div class="vram-card">
      <div class="vram-card-head">
        <span><b>FULL 95.6 GiB BLACKWELL GPU 0 MEMORY BLOCK MAP</b> (Exact Physical Proportions)</span>
        <span>0.664 MiB per 64-token FP8 KV page · Host KV cache: ${hostCacheMib} MiB</span>
      </div>
      <div class="vram-bar-96">
        <div class="vram-seg weights" style="width:${wPct.toFixed(2)}%" title="Resident model weights from disk safetensors (layer-000..039 + draft/head): ${(weightsMib/1024).toFixed(2)} GiB">
          Weights ${(weightsMib / 1024).toFixed(1)}G
        </div>
        <div class="vram-seg runtime" style="width:${rtPct.toFixed(2)}%" title="CUDA Runtime, Graphs & Scratchpads: ${(rtMib/1024).toFixed(2)} GiB">
          RT ${(rtMib / 1024).toFixed(1)}G
        </div>
        ${newPages > 0 ? `<div class="vram-seg kv-new" style="width:${kvArenaNewPct.toFixed(2)}%" title="KVDeck New-Way Active Bus: ${newPages} pages (${num(alloc.new_way_tokens, 0)} tok · ${(newPages * 0.664).toFixed(1)} MiB)">New</div>` : ''}
        ${oldPages > 0 ? `<div class="vram-seg kv-old" style="width:${kvArenaOldPct.toFixed(2)}%" title="Old-Way Append-Only Chat: ${oldPages} pages (${num(alloc.old_way_tokens, 0)} tok, ${oldSqPages} stuck squirrel pages)">Old</div>` : ''}
        ${kvArenaCachedPct > 0.5 ? `<div class="vram-seg kv-cached" style="width:${kvArenaCachedPct.toFixed(2)}%" title="Other Helios Cached Prefix Pages: ${cachedOtherPages.toLocaleString()} pages (${((cachedOtherPages * 696320)/(1024**3)).toFixed(2)} GiB)">Cached KV ${((cachedOtherPages * 696320) / (1024 ** 3)).toFixed(1)}G</div>` : ''}
        ${kvArenaInflightPct > 0.5 ? `<div class="vram-seg kv-inflight" style="width:${kvArenaInflightPct.toFixed(2)}%" title="Active In-Flight Request Pages: ${inflightPages.toLocaleString()} pages">Active</div>` : ''}
        <div class="vram-seg kv-free" style="width:${kvArenaFreePct.toFixed(2)}%" title="Free Pre-Allocated FP8 KV Arena Pages: ${freePages.toLocaleString()} pages (${((freePages * 696320)/(1024**3)).toFixed(2)} GiB)">
          Free KV Arena: ${freePages.toLocaleString()} pages (${((freePages * 696320) / (1024 ** 3)).toFixed(1)} GiB)
        </div>
      </div>
      <div class="vram-legend">
        <span><i class="vram-dot" style="background:#c97a16"></i>Resident Weights (${(weightsMib / 1024).toFixed(2)} GiB)</span>
        <span><i class="vram-dot" style="background:#3e4c66"></i>CUDA Runtime (${(rtMib / 1024).toFixed(2)} GiB)</span>
        <span><i class="vram-dot" style="background:#10b981"></i>KVDeck New-Way (${newPages} pg · ${(newPages * 0.664).toFixed(1)} MiB)</span>
        <span><i class="vram-dot" style="background:#e11d48"></i>Old-Way Append-Only (${oldPages} pg · ${oldSqPages} stuck)</span>
        <span><i class="vram-dot" style="background:#3b82f6"></i>Other Cached KV (${cachedOtherPages.toLocaleString()} pg)</span>
        <span><i class="vram-dot" style="background:#1e2636;border:1px solid #445"></i>Free KV Arena (${freePages.toLocaleString()} pg)</span>
      </div>
      <div style="display:flex;align-items:center;gap:10px;font-family:var(--mono);font-size:10.5px;color:var(--muted)">
        <span>STATE_ROWS Pool:</span>
        <div style="flex:1;height:8px;background:#070a10;border:1px solid var(--border);border-radius:99px;overflow:hidden">
          <div style="width:${snapPct.toFixed(1)}%;height:100%;background:linear-gradient(90deg,var(--violet),var(--cyan))"></div>
        </div>
        <span>${usedSnaps} / ${snapCap} (${freeSnaps} free)</span>
      </div>
    </div>

    <div class="vram-compare-blocks">
      <div class="vram-lane-box new-way">
        <div style="display:flex;justify-content:space-between;align-items:center;font-family:var(--mono);font-size:11px">
          <b style="color:var(--emerald)">⚡ NEW WAY: KVDeck Modular GPU KV Blocks</b>
          <span>${newPages} × 64t pages (${(alloc.new_way_tokens || 0).toLocaleString()} tok · ${(newPages * 0.664).toFixed(2)} MiB)</span>
        </div>
        <div style="font-size:11px;color:var(--muted)">
          Every brick is an independently evictable & editable set of 64-tok FP8 pages. Click any tile to jump straight into 🔍 Block Explorer & highlight its text!
        </div>
        <div class="kv-page-grid">${newTilesHtml}</div>
        <div style="display:flex;gap:6px;flex-wrap:wrap">
          ${newBricks.map((bm) => `
            <span class="chip ${bm.table === 'T0' ? 't0' : bm.table === 'T2' ? 't2' : 't1'}" style="font-size:10px;cursor:pointer" data-jump-brick="${bm.id}">
              ${escapeHtml(bm.name)}: P${bm.page_start}..P${bm.page_end - 1} (${bm.tokens}t)
            </span>
          `).join('')}
        </div>
      </div>

      <div class="vram-lane-box old-way">
        <div style="display:flex;justify-content:space-between;align-items:center;font-family:var(--mono);font-size:11px">
          <b style="color:#ff9ab0">📼 OLD WAY: Classic Append-Only KV Blocks</b>
          <span>${oldPages > 0 ? `${oldPages} × 64t pages (${(alloc.old_way_tokens || 0).toLocaleString()} tok · ${oldSqPages} 🐿️ stuck!)` : 'Not measured yet'}</span>
        </div>
        <div style="font-size:11px;color:var(--muted)">
          In classic linear chat, saying "forget squirrels" appends MORE tokens while keeping all ${oldSqPages || 'N'} squirrel pages glued inside the KV sequence!
        </div>
        <div class="kv-page-grid">${oldTilesHtml}</div>
      </div>
    </div>
  `;

  body.querySelectorAll('[data-jump-brick]').forEach((el) => {
    el.addEventListener('click', () => {
      const bid = el.dataset.jumpBrick;
      closeModals();
      openXrayModal('full', bid);
    });
  });
  body.querySelector('#vram-run-compare')?.addEventListener('click', () => {
    closeModals();
    store.toggleContrast(true);
    store.runLiveCompare();
  });
}

/* ============================================================================
 * 5C. REAL CONCURRENT FAN-OUT LIVE RESULTS CARD
 * ========================================================================== */

function renderFanoutPanel() {
  const panel = document.getElementById('fanout-panel');
  const st = document.getElementById('fanout-status');
  const grid = document.getElementById('fanout-lanes');
  if (!panel || !st || !grid) return;

  const f = store.fanout;
  if (!f.active) {
    panel.classList.remove('visible');
    return;
  }
  const doneCnt = f.lanes.filter((l) => l.status === 'done').length;
  const aggTps = Math.round(f.lanes.reduce((a, l) => a + (l.decode_tps || 0), 0));
  st.textContent = f.running
    ? `⏳ Running ${f.lanes.length} real concurrent requests on Helios GPU 0 (${doneCnt}/${f.lanes.length} finished)…`
    : `✓ ${doneCnt}/${f.lanes.length} real GPU 0 lanes completed in ${f.wallS}s · Aggregate decode: ${aggTps} tok/s`;

  grid.innerHTML = f.lanes.map((l) => `
    <div class="fanout-lane-card ${l.status === 'done' ? 'done' : l.status === 'error' ? 'err' : ''}">
      <div style="display:flex;justify-content:space-between;font-family:var(--mono);font-size:10.5px">
        <b style="color:#fff">Lane ${l.lane + 1}: ${escapeHtml(l.brick)}</b>
        <span style="color:${l.status === 'done' ? 'var(--emerald)' : 'var(--cyan)'}">
          ${l.decode_tps ? `${l.decode_tps} t/s` : l.status}
        </span>
      </div>
      <div style="font-family:var(--mono);font-size:9.5px;color:var(--muted)">
        ${l.compose_ms !== null ? `Mount ${l.compose_ms} ms` : 'Mounting…'}
        ${l.ttft_ms !== null ? ` · TTFT ${l.ttft_ms} ms` : ''}
        ${l.tokens ? ` · ${l.tokens}t` : ''}
      </div>
      <div class="fanout-lane-ans">${renderMarkdown(l.answer)}</div>
    </div>
  `).join('');
}

/* ============================================================================
 * 6. WORKSPACE FILE PICKER & MID-BUS INJECTOR MODAL
 * ========================================================================== */

let workspaceFilesCache = [];
let chosenInsertSlot = 2;

async function loadWorkspaceFiles(prefix = '') {
  try {
    const r = await fetch(`/api/files?prefix=${encodeURIComponent(prefix)}`);
    const d = await r.json();
    workspaceFilesCache = d.files || [];
    renderFileList();
  } catch {
    workspaceFilesCache = [];
    renderFileList();
  }
}

function renderFileList() {
  const host = document.getElementById('file-list');
  const q = (document.getElementById('file-search').value || '').toLowerCase();
  const filtered = workspaceFilesCache.filter((f) => !q || f.path.toLowerCase().includes(q)).slice(0, 80);
  host.innerHTML = filtered.length
    ? filtered.map((f) => `
        <div class="file-row" data-fpath="${escapeHtml(f.path)}">
          <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${escapeHtml(f.path)}</span>
          <span style="color:var(--muted);flex-shrink:0">~${f.est_tokens}t</span>
        </div>
      `).join('')
    : `<div style="padding:10px;color:var(--muted);font-size:11px">No matching files found in workspace.</div>`;

  host.querySelectorAll('.file-row').forEach((row) => {
    row.addEventListener('click', async () => {
      host.querySelectorAll('.file-row').forEach((r) => r.classList.remove('selected'));
      row.classList.add('selected');
      const fp = row.dataset.fpath;
      const resp = await fetch(`/api/file?path=${encodeURIComponent(fp)}`);
      const d = await resp.json();
      if (d.content !== undefined) {
        document.getElementById('inject-name').value = d.path;
        document.getElementById('inject-content').value = d.content;
        document.getElementById('inject-tok-est').textContent = `~${d.est_tokens.toLocaleString()} tok`;
      }
    });
  });
}

function renderSlotPicker() {
  const active = store.getActiveBricks();
  const picker = document.getElementById('inject-slot-picker');
  const opts = [];
  for (let i = 1; i < active.length; i++) {
    const left = active[i - 1]?.name || 'T0';
    const right = active[i]?.name || 'Hot';
    opts.push({ idx: i, hot: false, label: `Slot #${i} (between ${left} & ${right})` });
  }
  opts.push({ idx: active.length, hot: true, label: `Promote as T2 Hot Dock (Last)` });

  if (chosenInsertSlot < 1 || chosenInsertSlot > active.length) {
    chosenInsertSlot = Math.min(2, Math.max(1, active.length - 1));
  }

  picker.innerHTML = `<span style="font-family:var(--mono);font-size:11px;color:var(--muted)">Insert Position:</span>` +
    opts.map((o) => `
      <button class="slot-opt ${chosenInsertSlot === o.idx ? 'active' : ''}" data-slot-idx="${o.idx}" data-slot-hot="${o.hot}">
        ${escapeHtml(o.label)}
      </button>
    `).join('');

  picker.querySelectorAll('.slot-opt').forEach((btn) => {
    btn.addEventListener('click', () => {
      chosenInsertSlot = Number(btn.dataset.slotIdx);
      renderSlotPicker();
    });
  });
}

function openInjectModal(defaultSlot = 2) {
  closeModals();
  store.toggleContrast(false);
  chosenInsertSlot = defaultSlot;
  renderSlotPicker();
  const sheet = document.getElementById('inject-sheet');
  if (sheet) { sheet.style.transform = ''; sheet.dataset.dx = '0'; sheet.dataset.dy = '0'; }
  document.getElementById('inject-modal').classList.add('visible');
  if (!workspaceFilesCache.length) loadWorkspaceFiles();
}

function closeModals() {
  document.getElementById('xray-modal')?.classList.remove('visible');
  document.getElementById('vram-modal')?.classList.remove('visible');
  document.getElementById('inject-modal')?.classList.remove('visible');
  store.setHighlight(null, null);
}

/* ============================================================================
 * 7. DRAGGABLE FLOATING WINDOWS + SIDE-BY-SIDE BENCHMARK + TUTORIAL ENGINE
 * ========================================================================== */

function makeDraggable(panelEl, handleEl) {
  if (!panelEl || !handleEl) return;
  let dragging = false;
  let sx = 0, sy = 0, baseX = 0, baseY = 0;

  handleEl.addEventListener('pointerdown', (e) => {
    if (e.target.closest('button, input, textarea, select, a')) return;
    e.stopPropagation();
    dragging = true;
    sx = e.clientX;
    sy = e.clientY;
    baseX = parseFloat(panelEl.dataset.dx || '0');
    baseY = parseFloat(panelEl.dataset.dy || '0');
    handleEl.setPointerCapture?.(e.pointerId);
  });

  window.addEventListener('pointermove', (e) => {
    if (!dragging) return;
    const dx = baseX + (e.clientX - sx);
    const dy = baseY + (e.clientY - sy);
    panelEl.dataset.dx = String(dx);
    panelEl.dataset.dy = String(dy);
    panelEl.style.transform = `translate3d(${dx}px, ${dy}px, 0)`;
  });

  window.addEventListener('pointerup', () => { dragging = false; });
  handleEl.addEventListener('dblclick', (e) => {
    if (e.target.closest('button')) return;
    panelEl.dataset.dx = '0';
    panelEl.dataset.dy = '0';
    panelEl.style.transform = '';
  });
}

makeDraggable(document.getElementById('director-bar'), document.getElementById('dir-drag-handle'));
makeDraggable(document.getElementById('contrast-overlay'), document.getElementById('contrast-drag-handle'));
makeDraggable(document.getElementById('xray-sheet'), document.getElementById('xray-drag-handle'));
makeDraggable(document.getElementById('vram-sheet'), document.getElementById('vram-drag-handle'));
makeDraggable(document.getElementById('inject-sheet'), document.getElementById('inject-drag-handle'));
makeDraggable(document.getElementById('fanout-panel'), document.getElementById('fanout-drag-handle'));

let activeClassId = null;
let completedClasses = new Set();
let currentSpotlightEl = null;

function renderContrastModal() {
  const grid = document.getElementById('contrast-dynamic-grid');
  const stEl = document.getElementById('compare-status');
  const btnRun = document.getElementById('btn-run-compare');
  if (!grid) return;

  if (btnRun) {
    btnRun.disabled = store.compareRunning;
    btnRun.textContent = store.compareRunning ? '⏳ Running on GPU 0…' : '⚡ Run Real GPU 0 Proof';
  }

  const res = store.lastCompareResult;
  if (!res) {
    if (stEl && !store.compareRunning) {
      stEl.className = 'compare-status';
      stEl.innerHTML = 'Ready — click <b>⚡ Run Real GPU 0 Proof</b> to execute BOTH Arm A (Old Append-Only Chat) and Arm B (KVDeck Extract → /v1/kv/evict → /v1/kv/mount) live on Blackwell GPU 0.';
    }
    grid.innerHTML = `
      <div class="contrast-col bad">
        <strong style="color:#ff9ab0">ARM A · OLD WAY (Monolithic Append-Only Chat Tape)</strong>
        <div class="chat-sim-log">
          <div class="chat-sim-line">1. Sends 🐭 Mice → 🐿️ Squirrels → 🦝 Raccoons + <i>"Forget squirrels, replace with 🐇 Rabbits"</i> all glued together in one append-only transcript to real <code>WARMIND-Qwen4-35B-A3B</code>.</div>
          <div class="chat-sim-line warn"><b>What we will measure live:</b> exact GPU prompt tokens, total 64-tok KV pages, stuck squirrel KV pages, TTFT, and whether real WARMIND still leaks 18-inch baffle / cayenne details!</div>
        </div>
      </div>
      <div class="contrast-col good">
        <strong style="color:var(--emerald)">ARM B · NEW WAY (KVDeck Evict Squirrels + Splice 🐇 Rabbits In-Place!)</strong>
        <div class="chat-sim-log">
          <div class="chat-sim-line">1. Mounts 🐭 Mice → 🐿️ Squirrels → 🦝 Raccoons on GPU 0 → executes real <code>POST /v1/kv/evict("squirrels")</code> → splices 🐇 Rabbits right into Squirrels' middle slot via SM120 RoPE → asks the exact same 4-animal question!</div>
          <div class="chat-sim-line ok"><b>What we will measure live:</b> real squirrel pages dropped, Mice (BEFORE) + Rabbits (SPLICED MIDDLE) + Raccoons (AFTER) recall, real <code>compose_ms</code>, and 0 squirrel ghosts!</div>
        </div>
      </div>
    `;
    return;
  }

  const o = res.old_way;
  const n = res.new_way;
  if (stEl && !store.compareRunning) {
    stEl.className = 'compare-status ok';
    const swapTxt = res.replaced_with ? ` & spliced <b>${escapeHtml(res.replaced_with)}</b> into its middle slot` : '';
    stEl.innerHTML = `✓ <b>A/B Benchmark Completed</b> on <code>${escapeHtml(res.model_id)}</code> — Old Way kept <b>${o.squirrel_pages_stuck} squirrel 64-tok pages stuck</b> (${o.prompt_tokens}t total); KVDeck evicted <b>${n.evicted_gpu_bricks} GPU brick</b> (−${n.pages_dropped} squirrel pg)${swapTxt} in <b>${n.compose_ms} ms</b>!`;
  }

  const oldCleanPg = Math.max(0, o.kv_pages - o.squirrel_pages_stuck);
  const oldTiles = Array.from({ length: Math.min(o.kv_pages, 64) }, (_, i) => {
    const isSq = i >= Math.floor(oldCleanPg * 0.65) && i < Math.floor(oldCleanPg * 0.65) + o.squirrel_pages_stuck;
    return `<div class="kv-page-tile ${isSq ? 'OLD-STUCK' : 'OLD-BASE'}">${isSq ? `🐿${i}` : `A${i}`}</div>`;
  }).join('');

  const newTiles = Array.from({ length: Math.min(n.pages_after_evict, 64) }, (_, i) =>
    `<div class="kv-page-tile T2">P${i}</div>`
  ).join('') + Array.from({ length: Math.min(n.pages_dropped, 16) }, () =>
    `<div class="kv-page-tile FREE" title="Physically dropped from active GPU KV bus">✕</div>`
  ).join('');

  grid.innerHTML = `
    <div class="contrast-col bad">
      <div style="display:flex;justify-content:space-between;align-items:center">
        <strong style="color:#ff9ab0">ARM A · OLD WAY (Real Append-Only Chat)</strong>
        <span style="font-family:var(--mono);font-size:11px;color:var(--rose)">${o.leaked_squirrel ? '⚠ SQUIRRELS STILL IN KV!' : 'SQUIRREL PAGES STUCK'}</span>
      </div>
      <div class="kv-page-grid" style="max-height:92px">${oldTiles}</div>
      <div class="metric-compare">
        <div class="mc-box"><span>Real Prompt / Pages</span><b style="color:var(--rose)">${o.prompt_tokens.toLocaleString()}t · ${o.kv_pages} pg</b></div>
        <div class="mc-box"><span>Stuck Squirrel Pages</span><b style="color:var(--rose)">${o.squirrel_pages_stuck} pg (${o.squirrel_tokens_stuck}t)</b></div>
        <div class="mc-box"><span>TTFT / Decode</span><b>${o.ttft_ms} ms · ${o.decode_tps} t/s</b></div>
      </div>
      <div style="font-family:var(--mono);font-size:10px;color:var(--muted)">VERBATIM REAL WARMIND RESPONSE (OLD WAY · ${o.wall_s}s):</div>
      <div class="compare-answer-box">${renderMarkdown(o.answer || '(empty)')}</div>
    </div>

    <div class="contrast-col good">
      <div style="display:flex;justify-content:space-between;align-items:center">
        <strong style="color:var(--emerald)">ARM B · NEW WAY (Real KVDeck /v1/kv/evict + Mount)</strong>
        <span style="font-family:var(--mono);font-size:11px;color:var(--emerald)">${n.zero_squirrel_ghosts ? '✓ 0 SQUIRREL GHOSTS!' : 'EVICTED FROM GPU'}</span>
      </div>
      <div class="kv-page-grid" style="max-height:92px">${newTiles}</div>
      <div class="metric-compare">
        <div class="mc-box"><span>GPU Bus After Evict</span><b style="color:var(--emerald)">${n.tokens_after_evict.toLocaleString()}t · ${n.pages_after_evict} pg</b></div>
        <div class="mc-box"><span>Dropped / Mount</span><b style="color:var(--emerald)">−${n.pages_dropped} pg · ${n.compose_ms} ms</b></div>
        <div class="mc-box"><span>TTFT / Decode</span><b>${n.ttft_ms} ms · ${n.decode_tps} t/s</b></div>
      </div>
      <div style="font-family:var(--mono);font-size:10px;color:var(--muted)">VERBATIM REAL WARMIND RESPONSE (NEW KVLINK · ${n.wall_s}s):</div>
      <div class="compare-answer-box">${renderMarkdown(n.answer || '(empty)')}</div>
    </div>
  `;
}

function clearSpotlight() {
  if (currentSpotlightEl) {
    currentSpotlightEl.classList.remove('tutorial-spotlight');
    currentSpotlightEl = null;
  }
}

function applySpotlight(selector) {
  clearSpotlight();
  if (!selector) return;
  const el = document.querySelector(selector);
  if (el) {
    el.classList.add('tutorial-spotlight');
    currentSpotlightEl = el;
  }
}

function showTutorialCatalog() {
  if (store.activeScenario) {
    store.unloadScenario('returned to tutorial catalog');
  }
  activeClassId = null;
  store.directorIdx = -1;
  clearSpotlight();
  document.getElementById('director-bar').classList.add('visible');
  document.getElementById('director-bar').classList.remove('minimized');
  document.getElementById('dir-min').textContent = '▁';
  document.getElementById('dir-catalog-view').style.display = 'block';
  document.getElementById('dir-step-view').style.display = 'none';
  document.getElementById('btn-show-catalog').classList.add('active');
  document.getElementById('dir-active-class-label').textContent = 'Interactive Labs';

  const grid = document.getElementById('class-grid');
  grid.innerHTML = TUTORIAL_CLASSES.map((c) => `
    <button class="class-card" data-class-id="${c.id}">
      <div class="cc-top">
        <span class="cc-lvl ${c.lvlCls}">${c.level} · ${c.mins}</span>
        <span>${completedClasses.has(c.id) ? '✓ Done' : `${c.steps.length} steps →`}</span>
      </div>
      <div class="cc-title">${c.icon} ${c.title}</div>
      <div class="cc-desc">${c.desc}</div>
    </button>
  `).join('');

  grid.querySelectorAll('.class-card').forEach((card) => {
    card.addEventListener('click', () => openTutorialStep(0, card.dataset.classId));
  });
}

function closeTutorials() {
  activeClassId = null;
  store.directorIdx = -1;
  document.getElementById('director-bar').classList.remove('visible');
  clearSpotlight();
  store.toggleContrast(false);
  if (store.activeScenario) {
    store.unloadScenario('closed tutorials');
  }
  store.slowMo = false;
  document.getElementById('btn-slowmo')?.classList.remove('slow-active');
}

function openTutorialStep(idx, classId = activeClassId) {
  const cls = TUTORIAL_CLASSES.find((c) => c.id === classId);
  if (!cls) {
    showTutorialCatalog();
    return;
  }
  if (idx < 0) {
    closeTutorials();
    return;
  }
  if (idx >= cls.steps.length) {
    completedClasses.add(cls.id);
    toast(`✓ Completed Lab: ${cls.title}!`);
    showTutorialCatalog();
    return;
  }

  // If switching away from Lab 1 into another lab, cleanly unload Lab 1's isolated scenario!
  if (store.activeScenario?.id === 'wildlife' && cls.id !== 'squirrels_real') {
    store.unloadScenario(`switched to ${cls.title}`);
  }

  activeClassId = cls.id;
  store.directorIdx = idx;
  const beat = cls.steps[idx];

  document.getElementById('director-bar').classList.add('visible');
  document.getElementById('director-bar').classList.remove('minimized');
  document.getElementById('dir-min').textContent = '▁';
  document.getElementById('dir-catalog-view').style.display = 'none';
  document.getElementById('dir-step-view').style.display = 'block';
  document.getElementById('btn-show-catalog').classList.remove('active');
  document.getElementById('dir-active-class-label').textContent = `${cls.icon} ${cls.title}`;

  document.getElementById('dir-step').textContent = beat.step;
  document.getElementById('dir-title').textContent = beat.title;
  document.getElementById('dir-text').textContent = beat.text;
  document.getElementById('dir-concept').textContent = beat.concept;
  document.getElementById('dir-try').textContent = beat.tryLabel || '▶ Run Real GPU Step';
  document.getElementById('dir-prev').disabled = idx === 0;
  document.getElementById('dir-next').textContent = idx === cls.steps.length - 1 ? 'Finish Lab ✓' : 'Next Step →';

  const dotsEl = document.getElementById('dir-dots');
  dotsEl.innerHTML = cls.steps.map((_, i) => `
    <button class="dir-dot ${i === idx ? 'active' : i < idx ? 'done' : ''}" data-dot="${i}" title="Jump to step ${i + 1}"></button>
  `).join('');
  dotsEl.querySelectorAll('.dir-dot').forEach((d) => {
    d.addEventListener('click', () => openTutorialStep(Number(d.dataset.dot), activeClassId));
  });

  applySpotlight(beat.spotlight);
  if (beat.onEnter) beat.onEnter(store);
  if (beat.cam && spatial.running) {
    spatial.setCameraPreset(beat.cam);
    document.querySelectorAll('.cam-btn').forEach((b) => b.classList.toggle('active', b.dataset.cam === beat.cam));
  }
}

document.querySelectorAll('.mode-btn').forEach((btn) => {
  btn.addEventListener('click', () => store.setMode(btn.dataset.mode));
});
document.querySelectorAll('.cam-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.cam-btn').forEach((b) => b.classList.remove('active'));
    btn.classList.add('active');
    spatial.setCameraPreset(btn.dataset.cam);
  });
});
document.querySelectorAll('.dock-tab').forEach((btn) => {
  btn.addEventListener('click', () => { store.dockTab = btn.dataset.tab; renderDock(); });
});

// Chat composer
const chatInput = document.getElementById('chat-input');
function submitChat() {
  const txt = chatInput.value.trim();
  if (!txt || store.streaming) return;
  chatInput.value = '';
  store.sendLiveMessage(txt);
}
document.getElementById('btn-send').addEventListener('click', submitChat);
chatInput.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    submitChat();
  }
});

// Topbar & quick actions
document.getElementById('btn-vram').addEventListener('click', () => openVramModal());
document.getElementById('act-vram').addEventListener('click', () => openVramModal());
document.getElementById('btn-refresh-vram').addEventListener('click', async () => {
  await store.fetchGpuVramMap();
  renderVramModal();
  toast('↻ Refreshed live 96 GiB Blackwell GPU 0 telemetry');
});
document.getElementById('btn-xray').addEventListener('click', () => openXrayModal('full'));
document.getElementById('act-xray').addEventListener('click', () => openXrayModal('full'));
document.getElementById('btn-inject').addEventListener('click', () => openInjectModal(2));
document.getElementById('act-inject').addEventListener('click', () => openInjectModal(2));
document.getElementById('act-fanout').addEventListener('click', () => store.triggerFanout());
document.getElementById('btn-close-fanout').addEventListener('click', () => {
  store.fanout.active = false;
  document.getElementById('fanout-panel')?.classList.remove('visible');
  store.emit();
});
document.getElementById('btn-exit-snapshot').addEventListener('click', () => store.exitSnapshot());

document.getElementById('btn-slowmo').addEventListener('click', (e) => {
  store.slowMo = !store.slowMo;
  e.currentTarget.classList.toggle('slow-active', store.slowMo);
  toast(store.slowMo ? '⏱ Time Dilation ON (0.15×)' : '⏱ Real-Time Speed (1.0×)');
});
document.getElementById('btn-contrast').addEventListener('click', () => store.toggleContrast());
document.getElementById('btn-close-contrast').addEventListener('click', () => store.toggleContrast(false));
document.getElementById('btn-open-vram-from-compare').addEventListener('click', () => {
  store.toggleContrast(false, true);
  openVramModal();
});
document.getElementById('btn-run-compare').addEventListener('click', () => store.runLiveCompare());
document.getElementById('btn-tour').addEventListener('click', () => showTutorialCatalog());
document.getElementById('btn-show-catalog').addEventListener('click', () => showTutorialCatalog());
document.getElementById('dir-min').addEventListener('click', () => {
  const bar = document.getElementById('director-bar');
  const min = bar.classList.toggle('minimized');
  document.getElementById('dir-min').textContent = min ? '▢' : '▁';
});
document.getElementById('dir-close').addEventListener('click', () => closeTutorials());
document.getElementById('dir-prev').addEventListener('click', () => openTutorialStep(Math.max(0, store.directorIdx - 1), activeClassId));
document.getElementById('dir-next').addEventListener('click', () => openTutorialStep(store.directorIdx + 1, activeClassId));
document.getElementById('dir-try').addEventListener('click', async () => {
  const btn = document.getElementById('dir-try');
  const cls = TUTORIAL_CLASSES.find((c) => c.id === activeClassId);
  const beat = cls?.steps[store.directorIdx];
  if (!beat || !beat.onTry) return;
  const orig = btn.textContent;
  btn.disabled = true;
  try {
    await beat.onTry(store);
  } finally {
    btn.disabled = false;
    if (btn.textContent === orig && beat.tryLabel) btn.textContent = beat.tryLabel;
  }
});

// Click backdrop outside modal sheet to close cleanly
for (const mid of ['xray-modal', 'vram-modal', 'inject-modal']) {
  document.getElementById(mid).addEventListener('click', (e) => {
    if (e.target.id === mid) closeModals();
  });
}
document.getElementById('btn-quick-slotbroker').addEventListener('click', async () => {
  try {
    const r = await fetch('/api/file?path=kvlink/ecs.py');
    const d = await r.json();
    if (d.content) {
      document.getElementById('inject-name').value = d.path;
      document.getElementById('inject-content').value = d.content;
      document.getElementById('inject-tok-est').textContent = `~${d.est_tokens.toLocaleString()} tok`;
      toast('Loaded kvlink/ecs.py — pick a middle slot & click Inject!');
    }
  } catch (e) {
    toast('Failed to load kvlink/ecs.py: ' + e.message);
  }
});
window.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') {
    closeModals();
    store.toggleContrast(false);
    closeTutorials();
  }
});

// Modals
document.getElementById('xray-close').addEventListener('click', closeModals);
document.getElementById('vram-close').addEventListener('click', closeModals);
document.getElementById('inject-close').addEventListener('click', closeModals);
document.getElementById('xray-tab-full').addEventListener('click', () => { xrayTab = 'full'; renderXrayModal(); });
document.getElementById('xray-tab-edit').addEventListener('click', () => { xrayTab = 'edit'; renderXrayModal(); });
document.getElementById('file-search').addEventListener('input', renderFileList);
document.getElementById('btn-refresh-files').addEventListener('click', () => loadWorkspaceFiles());
document.getElementById('inject-content').addEventListener('input', (e) => {
  const est = Math.max(64, Math.round(e.target.value.length / 3.8));
  document.getElementById('inject-tok-est').textContent = `~${est.toLocaleString()} tok`;
});
document.getElementById('btn-custom-canary').addEventListener('click', () => {
  document.getElementById('inject-name').value = 'custom/mid_bus_canary.py';
  const canary = `# MID-BUS INJECTION VERIFICATION CANARY
ORBITAL_SECRET_CODE = "BLACKFORGE-9941-COBALT"
LAUNCH_WINDOW_PROTOCOL = "SPLIT-PLANE-ALPHA"

def verify_mid_bus_injection():
    """If WARMIND reads this constant accurately after mid-bus RoPE relocation,
    GPU KV surgical middle-insertion worked with zero corruption!"""
    return f"{ORBITAL_SECRET_CODE}::{LAUNCH_WINDOW_PROTOCOL}"
`;
  document.getElementById('inject-content').value = canary;
  document.getElementById('inject-tok-est').textContent = `~${Math.max(64, Math.round(canary.length / 3.8))} tok`;
});

document.getElementById('btn-confirm-inject').addEventListener('click', async () => {
  const filePath = document.getElementById('inject-name').value.trim() || 'custom/injected_brick.py';
  const content = document.getElementById('inject-content').value;
  if (!content.trim()) {
    toast('Pick a file or enter text before injecting!');
    return;
  }
  const active = store.getActiveBricks();
  const makeHot = chosenInsertSlot >= active.length;
  const shortName = filePath.split('/').pop();
  closeModals();
  await store.injectCustomBrick({
    name: shortName,
    file: filePath,
    content,
    insertIndex: chosenInsertSlot,
    makeHot,
    reason: `Injected mid-bus at slot #${chosenInsertSlot}`,
  });
});

store.onChange(renderAll);
renderAll();

// Live startup sequence: check Helios GPU 0 -> fetch physical VRAM map -> sync initial GPU KV bus!
(async () => {
  const live = await store.checkHeliosHealth();
  await store.fetchGpuVramMap();
  if (live) {
    await store.syncLiveGpuBus('initial boot');
  }
})();
setInterval(() => {
  store.fetchGpuVramMap();
}, 4000);
setInterval(() => store.checkHeliosHealth(), 15000);
