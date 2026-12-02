import { describe, expect, it } from "vitest";
import thinking from "../data/official/qwen3-omni-thinking.json";
import instruct from "../data/official/qwen3-omni-instruct.json";
import { buildGraph, type View } from "./graph";
import { cacheReport } from "./cache";
import { normalizeConfig, parseConfig, type Scenario } from "./model";
import { defaultOmniMedia, omniMediaLayout, updateOmniScenario } from "./omni";
import { loadLibraryModel, modelLibrary } from "../data/model-library";

const model = normalizeConfig(thinking);
const config = model.omni!;
const base: Scenario = { batch: 1, sequence: 128, past: 0, dtype: "bfloat16" };

describe("Qwen3-Omni", () => {
  it.each([thinking, instruct])("numbers every Omni card in graph order, including inactive branches", raw => {
    const m = normalizeConfig(raw);
    const views: View[] = ["overview", "vision", "audio"];
    if (m.omni!.speech) views.push("speech");
    for (const view of views) {
      const { nodes } = buildGraph(m, base, view, 0);
      expect(nodes.map(n => n.data.order)).toEqual(nodes.map((_, i) => i + 1));
      if (view !== "overview") expect(nodes.every(n => n.data.inactive && n.data.inactiveReason)).toBe(true);
    }
  });
  it.each(["Thinking", "Instruct"])(
    "loads the pinned %s card and the same raw config via custom import",
    async (kind) => {
      const entry = modelLibrary.find((e) => e.name === `Qwen3-Omni-30B-A3B-${kind}`)!;
      const { model: m } = await loadLibraryModel({ entryId: entry.id, variantId: "official" });
      expect(m.officialSource?.revision).toMatch(/^[0-9a-f]{40}$/);
      expect(m.raw).toEqual(kind === "Thinking" ? thinking : instruct);
      expect(parseConfig(JSON.stringify(m.raw)).omni).toEqual(m.omni);
      expect(m.layers).toBe(48);
      expect(m.catalog!.profiles[0]).toMatchObject({
        heads: 32,
        kvHeads: 4,
        headDim: 128,
        experts: 128,
        topK: 8,
      });
      expect(!!m.omni?.speech).toBe(kind === "Instruct");
    },
  );
  it.each([
    [1, 1],
    [8, 1],
    [9, 2],
    [99, 13],
    [100, 13],
    [101, 14],
    [200, 26],
    [201, 27],
  ])("maps %i valid Mel frames to %i positions", (audioFrames, expected) => {
    expect(
      omniMediaLayout(config, { ...defaultOmniMedia, input: "audio", audioFrames }).audioTokens,
    ).toBe(expected);
  });
  it("uses temporal grouping, spatial merging and the reference tie-break at equal timestamps", () => {
    const media = {
      ...defaultOmniMedia,
      input: "video" as const,
      videoFrames: 3,
      gridH: 2,
      gridW: 2,
      fps: 2,
    };
    const layout = omniMediaLayout(config, media);
    expect(layout).toMatchObject({ t: 2, patches: 8, visualTokens: 2, audioTokens: 26, markers: 4 });
    expect(layout.preview).toEqual([
      "V0",
      ...Array.from({ length: 13 }, (_, i) => `A${i}`),
      "V1",
      "A13",
      "A14",
      "A15",
      "A16",
      "A17",
    ]);
    expect(omniMediaLayout(config, { ...media, input: "image" })).toMatchObject({
      t: 1,
      visualTokens: 1,
      audioTokens: 0,
      markers: 2,
    });
  });
  it("preserves text length across the video soundtrack toggle and cached decoding", () => {
    const media = { ...defaultOmniMedia, input: "video" as const };
    const on = updateOmniScenario(model, base, { omniMedia: media });
    const off = updateOmniScenario(model, on, { omniMedia: { ...media, soundtrack: false } });
    expect([on.sequence, off.sequence]).toEqual([190, 162]);
    const graph = buildGraph(model, on, "architecture", 0);
    expect(graph.nodes.filter((n) => n.id.endsWith("/deepstack-add"))).toHaveLength(3);
    expect(
      graph.edges.filter((e) => e.source === "vision" && e.target.endsWith("/deepstack-source")),
    ).toHaveLength(3);
    expect(cacheReport(model, on).kvBytes - cacheReport(model, off).kvBytes).toBe(
      28 * 48 * 2 * 4 * 128 * 2,
    );
    const decode = updateOmniScenario(model, on, { past: on.sequence, sequence: 1 });
    const g = buildGraph(model, decode, "overview", 0);
    expect(g.nodes.find((n) => n.id === "vision")?.data.inactive).toBe(true);
    const visionRoutes = g.edges.filter(e => e.source === "vision");
    expect(visionRoutes.length).toBeGreaterThan(0);
    expect(visionRoutes.every(e=>e.data?.optional && e.data.active === false && !e.data.tensor)).toBe(true);
    expect(updateOmniScenario(model, decode, { past: 0 }).sequence).toBe(190);
    expect(() => updateOmniScenario(model, on, { sequence: 2 })).toThrow(/至少/);
    expect(() => updateOmniScenario(model, on, { omniMedia: { ...media, gridH: 3 } })).toThrow(/整除/);
  });
  it("builds a typed codec and waveform path only for the speech checkpoint", () => {
    const m = normalizeConfig(instruct),
      s = { ...base, omniMedia: { ...defaultOmniMedia, speechFrames: 5 } };
    const g = buildGraph(m, s, "speech", 0);
    expect(g.nodes.find((n) => n.id === "code-predictor")?.data.outputs[0]).toMatchObject({
      dtype: "int64",
      shape: [1, 16, 5],
    });
    expect(g.nodes.at(-1)?.data.outputs[0].shape).toEqual([1, 1, 9600]);
    expect(buildGraph(model, base, "overview", 0).nodes.some((n) => n.id === "speech")).toBe(false);
    expect(() => buildGraph(model, base, "speech", 0)).toThrow();
    expect(() =>
      normalizeConfig({ ...instruct, talker_config: { ...instruct.talker_config, num_code_groups: 8 } }),
    ).toThrow(/接口/);
  });
});
