import { describe, it, expect } from "vitest";
import { galleryModels, loadGalleryModel } from "../data/gallery";
import { buildGraph, type View } from "./graph";
import { parameterCounts, memoryEstimates, type Scenario } from "./model";
import { catalogLayerParams, catalogParameters, catalogState } from "./catalog";
const scenario: Scenario = {
  batch: 1,
  sequence: 128,
  past: 0,
  dtype: "bfloat16",
};
describe("Gallery catalog snapshot", () => {
  it("has every one of the 135 distinct source cards", () => {
    expect(galleryModels).toHaveLength(135);
    expect(new Set(galleryModels.map((m) => m.id)).size).toBe(135);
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
