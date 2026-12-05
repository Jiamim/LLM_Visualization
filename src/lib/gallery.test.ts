import { describe, it, expect } from "vitest";
import { galleryModels, loadGalleryModel } from "../data/gallery";
import { buildGraph, type View } from "./graph";
import { parameterCounts, memoryEstimates, type Scenario } from "./model";
import { catalogLayerParams, catalogParameters, catalogState } from "./catalog";
import { cacheReport } from "./cache";
import { defaultMediaScenario, updateMediaScenario } from "./reference-multimodal";
const scenario: Scenario = {
  batch: 1,
  sequence: 128,
  past: 0,
  dtype: "bfloat16",
};
describe("Gallery catalog snapshot", () => {
  it("has every one of the 140 distinct source cards", () => {
    expect(galleryModels).toHaveLength(140);
    expect(new Set(galleryModels.map((m) => m.id)).size).toBe(140);
  });
  it.each(galleryModels)(
    "$id loads and builds all language-backbone views",
    async (entry) => {
      const m = await loadGalleryModel(entry);
      expect(m.hidden).toBeGreaterThan(0);
      expect(m.layers).toBeGreaterThan(0);
      const params = parameterCounts(m),
        memory = memoryEstimates(m, scenario);
      expect(Number.isFinite(params.total)).toBe(true);
      expect(Number.isFinite(memory.kvCache)).toBe(true);
      const views: View[] = m.catalog
        ? [
            "overview",
            "decoder",
            "layer",
            "attention",
            "mlp",
            "cache",
            "auxiliary",
          ]
        : ["overview", "layer", "attention", "mlp"];
      for (const view of views) {
        const graph = buildGraph(m, scenario, view, 0),
          order = new Map(graph.nodes.map((n, i) => [n.id, i]));
        expect(order.size).toBeGreaterThan(0);
        for (const edge of graph.edges) {
          expect(order.has(edge.source)).toBe(true);
          expect(order.has(edge.target)).toBe(true);
        }
        for (const node of graph.nodes)
          for (const tensor of [...node.data.inputs, ...node.data.outputs]) {
            expect(tensor.shape.length).toBe(tensor.symbols.length);
            expect(
              tensor.shape.every((n) => Number.isSafeInteger(n) && n >= 0),
            ).toBe(true);
          }
      }
    },
  );
});

it("uses actual hybrid schedules, recurrent caches and layer-specific widths", async () => {
  const load = (id: string) =>
    loadGalleryModel(galleryModels.find((e) => e.id === id)!);
  const nemotron = await load("nemotron-3-super-120b-a12b");
  expect(
    nemotron.catalog!.profiles.filter((p) => p.kind === "mamba"),
  ).toHaveLength(40);
  expect(
    nemotron.catalog!.profiles.filter((p) => p.kind === "attention"),
  ).toHaveLength(8);
  expect(
    nemotron.catalog!.profiles.filter((p) => p.kind === "ffn" && p.moe),
  ).toHaveLength(40);
  const next = await load("qwen3-next-80b-a3b");
  expect(next.catalog!.profiles.filter((p) => p.kind === "delta")).toHaveLength(
    36,
  );
  const kimi = await load("kimi-linear-48b-a3b");
  expect(kimi.catalog!.profiles.filter((p) => p.kind === "kda")).toHaveLength(
    20,
  );
  expect(kimi.catalog!.profiles[3].kind).toBe("mla");
  const mimo = await load("xiaomi-mimo-v2-5-310b");
  expect(mimo.catalog!.profiles[0]).toMatchObject({
    headDim: 192,
    valueDim: 128,
    kvHeads: 4,
  });
  expect(mimo.catalog!.profiles[1]).toMatchObject({ kvHeads: 8, window: 128 });
  const laguna = await load("laguna-xs-2");
  expect(laguna.catalog!.profiles[0].heads).toBe(48);
  expect(laguna.catalog!.profiles[1].heads).toBe(64);
  const motif = await load("motif-3-beta");
  expect(motif.catalog!.profiles[0].kind).toBe("gdla");
  const zaya = await load("zaya1-8b");
  expect(zaya.catalog!.profiles[0].kind).toBe("cca");
});

it.each(galleryModels)(
  "$id supports every distinct mixer/FFN variant during decode",
  async (entry) => {
    const m = await loadGalleryModel(entry);
    if (!m.catalog) return;
    const unique = new Map(
      m.catalog.profiles.map((p) => [
        `${p.kind}-${p.window}-${p.moe}-${p.heads}`,
        p.index,
      ]),
    );
    for (const index of unique.values())
      for (const view of ["layer", "attention", "mlp", "cache"] as View[]) {
        const graph = buildGraph(
            m,
            { ...scenario, sequence: 1, past: 1024 },
            view,
            index,
          ),
          positions = new Map(graph.nodes.map((n, i) => [n.id, i]));
        for (const e of graph.edges)
          expect(positions.get(e.source)!).toBeLessThan(
            positions.get(e.target)!,
          );
        for (const n of graph.nodes)
          for (const t of [...n.data.inputs, ...n.data.outputs])
            expect(
              t.shape.every((v) => Number.isSafeInteger(v) && v >= 0),
            ).toBe(true);
      }
  },
);

it('caps sparse block indices by both available blocks and configured Top-K blocks',async()=>{
 const model=await loadGalleryModel(galleryModels.find(e=>e.id==='minimax-m3-428b')!);
 const graph=buildGraph(model,{...scenario,sequence:1,past:8191},'attention',3);
 expect(graph.nodes.find(n=>n.id==='sparse-indexer')!.data.outputs[0].shape).toEqual([1,1,16]);
});

const loadCard = (id: string) =>
  loadGalleryModel(galleryModels.find((e) => e.id === id)!);

it.each([
  ["gigachat-4-708b-a41b", { delta: 48, dsa: 16 }, 61],
  ["aliceai-foundation-80b-a3b-base", { kda: 36, attention: 12 }, 48],
  ["kimi-k3-1-pro", { kda: 69, dsa: 24 }, 92],
  ["ling-3-1-flash", { kda: 63, mla: 9 }, 68],
  ["ernie-5-5-flash-base", { csa: 37, dsa: 6 }, 42],
  ["olala-v1-0-mini-7a1b", { mamba3: 29, difftpa: 7 }, 36],
  ["lfm3-1-7b", { conv: 13, attention: 11 }, 0],
  ["nous-research-arete-27b", { delta: 48, attention: 16 }, 0],
  ["minimax-m3-1-flash-428b", { dsa: 60 }, 57],
  ["tencent-hy4-flash-220b-a12b", { mla: 30, dsa: 12 }, 41],
] as const)(
  "%s uses the published mixer and expert schedule",
  async (id, expected, moe) => {
    const { catalog } = await loadCard(id);
    const mix: Record<string, number> = {};
    for (const layer of catalog!.profiles)
      mix[layer.kind] = (mix[layer.kind] ?? 0) + 1;
    expect(mix).toEqual(expected);
    expect(catalog!.profiles.filter((layer) => layer.moe)).toHaveLength(moe);
  },
);

it.each([
  ["dory1-0-4b", 36, 8, 20, 2],
  ["inkling-2-mini", 24, 6, 12, 3],
  ["glm-5-4", 78, 26, 28, 2],
] as const)(
  "%s executes just the shared middle stack again",
  async (id, distinct, start, size, passes) => {
    const m = await loadCard(id);
    const indices = Array.from({ length: distinct }, (_, i) => i);
    const expected = [
      ...indices.slice(0, start),
      ...Array.from({ length: passes }, () =>
        indices.slice(start, start + size),
      ).flat(),
      ...indices.slice(start + size),
    ];
    const profiles = m.catalog!.profiles;
    expect(profiles.map((p) => p.weightLayer)).toEqual(expected);
    expect(m.layers).toBe(expected.length);
    const weights = new Map(
      profiles.map((p) => [p.weightLayer, catalogLayerParams(m, p).total]),
    );
    expect(catalogParameters(m).backbone).toBe(
      [...weights.values()].reduce((a, b) => a + b),
    );
    if (id === "glm-5-4") {
      expect(m.gallery?.sourceNote).toContain("报告派生");
      const decode = { ...scenario, sequence: 1, past: 4095 };
      expect(catalogState(m, decode, profiles[26])[0].shape[1]).toBe(4096);
      expect(catalogState(m, decode, profiles[54])[0].shape[1]).toBe(128);
      expect(
        buildGraph(m, decode, "attention", 54).nodes.some(
          (n) => n.id === "first-pass-kv",
        ),
      ).toBe(true);
    }
  },
);

it("uses checkpoint-specific widths, shared caches and local MLA windows", async () => {
  const domyn = await loadCard("domyn-edge-3-93b");
  expect(domyn.catalog!.profiles[0]).toMatchObject({
    headDim: 256,
    valueDim: 256,
    nope: true,
    window: null,
  });
  expect(domyn.catalog!.profiles[2]).toMatchObject({
    headDim: 64,
    valueDim: 64,
    window: 1025,
  });
  const marin = await loadCard("marin-mochi-535b-a23b");
  expect(marin.catalog!.profiles[0]).toMatchObject({
    kvHeads: 12,
    window: 2048,
    expertHidden: 3072,
    sharedWidth: 6144,
  });
  expect(marin.catalog!.profiles[3]).toMatchObject({
    kvHeads: 6,
    window: null,
    nope: true,
  });
  const mistral = await loadCard("mistral-large-4");
  expect(new Set(mistral.catalog!.profiles.map((p) => p.source)).size).toBe(63);
  expect(
    buildGraph(mistral, scenario, "attention", 39).nodes.find(
      (n) => n.id === "kv-cache",
    )?.data.title,
  ).toContain("Layer 35");
  const hy = await loadCard("tencent-hy4-flash-220b-a12b");
  const decode = { ...scenario, sequence: 1, past: 2047 };
  expect(catalogState(hy, decode, hy.catalog!.profiles[0])[0].shape[1]).toBe(
    2048,
  );
  expect(catalogState(hy, decode, hy.catalog!.profiles[2])[0].shape[1]).toBe(
    512,
  );
  const olala = await loadCard("olala-v1-0-mini-7a1b");
  expect(
    catalogState(olala, decode, olala.catalog!.profiles[0])[0].shape,
  ).toEqual([1, 48, 64, 128]);
  expect(
    catalogState(olala, decode, olala.catalog!.profiles[4])[0].shape,
  ).toEqual([1, 12, 2048, 128]);
});

describe("December 2 gallery additions", () => {
  // Independently counted from the pinned safetensors headers. For Ergo, unpack
  // the MXFP4 pairs, excluding quantization scales and the router correction buffer.
  it.each([
    [
      "amazon-ergo-1-1t-a55b",
      1_105_550_917_632,
      0,
      687_915_264,
      1,
      17_469_333_760,
    ],
    ["olmicro-2-7b", 2_688_613_632, 0, 81_877_280, 4, 69_212_416],
    ["dr-tulu2-4b", 4_205_751_296, 0, 112_923_840, 3, 107_484_672],
  ] as const)(
    "%s agrees with the language-backbone weight shapes",
    async (id, total, i, first, j, second) => {
      const m = await loadCard(id),
        counts = catalogParameters(m);
      expect(counts.total).toBe(total);
      expect([counts.perLayer[i].total, counts.perLayer[j].total]).toEqual([
        first,
        second,
      ]);
    },
  );
  it("switches Ergo's windows, positions and experts at the declared layers", async () => {
    const m = await loadCard("amazon-ergo-1-1t-a55b"),
      a = m.catalog!,
      layers = a.profiles;
    expect(layers.filter((p) => p.window === 512 && !p.nope)).toHaveLength(48);
    expect(layers.filter((p) => p.window === null && p.nope)).toHaveLength(16);
    expect(layers[0]).toMatchObject({ moe: false, intermediate: 32768 });
    expect(layers[1]).toMatchObject({
      moe: true,
      experts: 256,
      topK: 8,
      sharedWidth: 8192,
      expertHidden: 8192,
    });
    const experts = buildGraph(m, scenario, "mlp", 1).nodes;
    expect(experts.find((n) => n.id === "experts")!.data.formula).toContain(
      "RMSNorm",
    );
    expect(experts.reduce((sum, n) => sum + n.data.params, 0)).toBe(
      catalogLayerParams(m, layers[1]).mlp,
    );
    const gate = buildGraph(m, scenario, "layer", 1).nodes.find(
      (n) => n.id === "attn-add",
    )!.data;
    expect(gate.residualMix).toBe(true);
    expect(gate.params).toBe(8192);
    for (const [past, expected] of [
      [0, 256],
      [511, 64],
      [8191, 64],
    ]) {
      expect(
        cacheReport(m, { ...scenario, sequence: 1, past }).nextKvBytes,
      ).toBe(expected * 1024);
    }
  });
  it("retains Olmicro's position-free peri-norm blocks and separate delta convolution history", async () => {
    const m = await loadCard("olmicro-2-7b"),
      a = m.catalog!;
    expect(a.profiles.every((p) => p.nope && p.gated)).toBe(true);
    expect(a.profiles.filter((p) => p.kind === "delta")).toHaveLength(24);
    expect(a.profiles[4].kind).toBe("attention");
    expect(a.norm).toBe("sandwich");
    expect(a.embeddingScale).toBe(Math.sqrt(1536));
    expect(
      buildGraph(m, scenario, "overview", 0).nodes.find(
        (n) => n.id === "embed-norm",
      )!.data.params,
    ).toBe(1536);
    expect(
      buildGraph(m, scenario, "attention", 0).nodes.find(
        (n) => n.id === "state-update",
      )!.data.formula,
    ).toContain("2 · sigmoid");
    expect(
      catalogState(m, scenario, a.profiles[0]).map((t) => t.shape),
    ).toEqual([
      [1, 16, 128, 256],
      [1, 8192, 3],
    ]);
    expect(cacheReport(m, scenario).nextKvBytes).toBe(24 * 1024);
  });
  it("keeps DR-Tulu2's RoPE fraction, recurrent states and optional visual encoder distinct", async () => {
    const m = await loadCard("dr-tulu2-4b"),
      a = m.catalog!;
    expect(a.profiles.map((p) => p.kind)).toEqual(
      Array(8).fill(["delta", "delta", "delta", "attention"]).flat(),
    );
    expect(
      buildGraph(m, scenario, "attention", 3).nodes.find(
        (n) => n.id === "q-proj",
      )!.data.details,
    ).toContainEqual(["每头旋转通道 / 全部通道", "64 / 256"]);
    expect(cacheReport(m, scenario)).toMatchObject({
      nextKvBytes: 32 * 1024,
      cacheDisabledByDefault: true,
    });
    const media = { ...defaultMediaScenario, input: "video" as const };
    const s = updateMediaScenario(m, scenario, { media });
    const vision = buildGraph(m, s, "vision", 0).nodes;
    expect(vision.reduce((sum, n) => sum + n.data.params, 0)).toBe(333_514_240);
    expect(vision.at(-1)!.data.outputs[0].shape).toEqual([1, 32, 2560]);
    const optional = (scene: Scenario) =>
      buildGraph(m, scene, "overview", 0).edges.find(
        (e) => e.source === "vision" && e.target === "media-fusion",
      )!.data;
    expect(optional(s)).toMatchObject({ optional: true, active: true });
    expect(optional({ ...s, sequence: 1, past: s.sequence })).toMatchObject({
      optional: true,
      active: false,
    });
  });
  it("resolves hybrid window patterns, non-MLA DSA, per-layer rotary factors and checkpoint norms", async () => {
    const gemma3 = await loadCard("gemma-3-27b");
    expect(
      gemma3.catalog!.profiles.filter((p) => p.window === 1024),
    ).toHaveLength(52);
    expect(
      gemma3.catalog!.profiles.filter((p) => p.window === null),
    ).toHaveLength(10);

    const motif = await loadCard("motif-3-beta");
    expect(
      motif.catalog!.profiles.filter((p) => p.window === 128),
    ).toHaveLength(39);
    expect(
      motif.catalog!.profiles.filter((p) => p.window === null),
    ).toHaveLength(14);
    expect(motif.catalog!.profiles[52].window).toBeNull();

    const naive = await loadCard("naive-n0-5-flash-309b");
    expect(naive.catalog!.profiles.filter((p) => p.kind === "dsa")).toHaveLength(
      9,
    );
    expect(
      naive.catalog!.profiles.filter(
        (p) => p.kind === "attention" && p.window === 128,
      ),
    ).toHaveLength(39);
    expect(
      buildGraph(naive, scenario, "attention", 1).nodes.find(
        (n) => n.id === "attention-core",
      )?.data.details,
    ).toContainEqual(["sink", "true"]);
    expect(
      buildGraph(naive, scenario, "attention", 0).nodes.find(
        (n) => n.id === "sparse-indexer",
      )?.data.subtitle,
    ).toBe("Configured budget 2048");
    expect(
      buildGraph(naive, scenario, "attention", 0).nodes.find(
        (n) => n.id === "attention-core",
      )?.data.details,
    ).toContainEqual(["sink", "false"]);

    const step5 = await loadCard("step-5-preview-600b");
    expect(
      buildGraph(step5, scenario, "attention", 0).nodes.find(
        (n) => n.id === "q-proj",
      )?.data.details,
    ).toContainEqual(["每头旋转通道 / 全部通道", "192 / 192"]);
    expect(
      buildGraph(step5, scenario, "attention", 3).nodes.find(
        (n) => n.id === "q-proj",
      )?.data.details,
    ).toContainEqual(["每头旋转通道 / 全部通道", "64 / 192"]);
    expect(
      buildGraph(step5, scenario, "attention", 3).nodes.find(
        (n) => n.id === "sparse-indexer",
      )?.data.subtitle,
    ).toBe("Configured budget 512");

    const grok = await loadCard("grok-2-5-270b");
    expect(grok.catalog!.embeddingScale).toBeCloseTo(90.509668, 5);
    expect(
      buildGraph(grok, scenario, "overview", 0).nodes.find(
        (n) => n.id === "lm-head",
      )?.data.details,
    ).toContainEqual(["输出缩放", "0.5"]);

    const olala = await loadCard("olala-v1-0-mini-7a1b");
    expect(olala.normEps).toBe(1e-6);
    expect(olala.catalog!.finalNorm).toBe(false);
    expect(
      buildGraph(olala, scenario, "overview", 0).nodes.some(
        (n) => n.id === "final-norm",
      ),
    ).toBe(false);

    const mimo = await loadCard("xiaomi-mimo-v2-6-flash-rl-309b");
    expect(mimo.normEps).toBe(1e-6);

    const m2 = await loadCard("minimax-m2-230b");
    expect(m2.catalog!.mtp).toBe(3);

    const m3 = await loadCard("minimax-m3-428b");
    expect(m3.catalog!.mtp).toBe(7);
  });
});

describe("December 4 gallery additions", () => {
  it("matches Prelude's published weight header, full GQA and long-context config", async () => {
    const m = await loadCard("openeurollm-prelude-9b");
    expect(m).toMatchObject({
      family: "qwen3",
      layers: 36,
      hidden: 4096,
      intermediate: 12288,
      heads: 32,
      kvHeads: 8,
      vocab: 262145,
      tiedEmbeddings: false,
      qkNorm: true,
      maxPosition: 262144,
    });
    expect(parameterCounts(m).total).toBe(9_093_567_488);
    expect(cacheReport(m, scenario).nextKvBytes).toBe(144 * 1024);
  });
  it("models MSA2 lookahead, single-copy KV, block budgets and undisclosed widths", async () => {
    const m = await loadCard("minimax-m4-2-74t-a66b"),
      a = m.catalog!;
    expect(a.profiles.filter((p) => p.kind === "msa2")).toHaveLength(68);
    expect(a.profiles.filter((p) => p.moe).map((p) => p.index)).toEqual(
      Array.from({ length: 64 }, (_, i) => i + 4),
    );
    expect(m.gallery?.sourceNote).toContain("技术报告派生");
    const ctx = { ...scenario, sequence: 1, past: 4095 };
    const attn = buildGraph(m, ctx, "attention", 2);
    const get = (id: string) => attn.nodes.find((n) => n.id === id)!.data;
    expect(get("sparse-indexer").inputs[0].name).toBe("lookahead_residual");
    expect(get("sparse-indexer").outputs.at(-1)?.shape).toEqual([1, 1, 128]);
    expect(
      buildGraph(m, ctx, "attention", 1).nodes.some(
        (n) => n.id === "lookahead-source",
      ),
    ).toBe(false);
    expect(get("kv-proj").outputs[0].shape).toEqual([1, 4096, 256]);
    expect(get("attention-core").outputs[0].shape).toEqual([1, 1, 128 * 192]);
    expect(catalogState(m, ctx, a.profiles[0]).map((t) => t.shape)).toEqual([
      [1, 4096, 256],
      [1, 1024, 128],
    ]);
    expect(cacheReport(m, ctx).kvBytes).toBe(4096 * 39_168);
    expect(cacheReport(m, { ...ctx, past: 4094 }).nextKvBytes).toBe(
      68 * (256 + 128) * 2,
    );
    expect(
      buildGraph(m, ctx, "mlp", 0).nodes.at(-1)!.data.parameterStatus,
    ).toBe("unknown");
    const head = buildGraph(m, ctx, "overview", 0).nodes.find(
      (n) => n.id === "lm-head",
    )!.data;
    expect(head.outputs).toEqual([]);
    expect(head.parameterStatus).toBe("unknown");
  });
  it("groups M4 video into frame pairs with a boundary pair per compressed frame", async () => {
    const m = await loadCard("minimax-m4-2-74t-a66b");
    const s = updateMediaScenario(m, scenario, {
      media: { ...defaultMediaScenario, input: "video", frames: 5 },
    });
    expect(s.sequence).toBe(128 + 48 + 6);
    const tower = buildGraph(m, s, "vision", 0);
    expect(tower.nodes.at(-1)?.data.outputs[0].shape).toEqual([1, 48, 7168]);
    expect(
      tower.nodes.find((n) => n.id === "temporal-patch")?.data.params,
    ).toBe(2 * 14 * 14 * 3 * 1280);
    const route = buildGraph(m, s, "overview", 0).edges.find(
      (e) => e.source === "vision" && e.target === "media-fusion",
    )!;
    expect(route.data).toMatchObject({ active: true, optional: true });
    const decode = buildGraph(
      m,
      { ...s, sequence: 1, past: s.sequence },
      "overview",
      0,
    );
    expect(
      decode.edges.find((e) => e.id === route.id)?.data?.tensor,
    ).toBeUndefined();
  });
});
