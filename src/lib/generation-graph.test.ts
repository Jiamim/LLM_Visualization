import { describe, expect, it } from "vitest";
import { loadLibraryModel, modelLibrary } from "../data/model-library";
import { buildGraph, type View } from "./graph";
import { defaultMediaScenario } from "./reference-multimodal";
import type { Scenario } from "./model";

const scenario: Scenario = { batch: 1, sequence: 128, past: 0, dtype: "bfloat16" };
const cards = modelLibrary.filter((m) => m.media?.outputs.some((v) => v !== "text"));
const load = async (id: string) =>
  (await loadLibraryModel({ entryId: id, variantId: "official" })).model;
describe("all published generation interfaces", () => {
  it.each(cards)("$name opens real computation for every advertised output", async (entry) => {
    const m = await load(entry.id);
    const overview = buildGraph(m, scenario, "overview", 0);
    const outputs = entry.media!.outputs.filter((v) => v !== "text");
    const targets = new Set<View>();
    for (const output of outputs) {
      const node = overview.nodes.find((n) => n.id === (m.omni ? "speech" : "generate-" + output));
      const view = node?.data.drill;
      expect(view).toBe(output === "audio" ? "speech" : "image-generation");
      targets.add(view!);
      const graph = buildGraph(m, scenario, view!, 0);
      expect(graph.nodes.length).toBeGreaterThanOrEqual(3);
      expect(graph.nodes.every((n) => n.data.description && !n.id.startsWith("aux-"))).toBe(true);
      const ids = graph.nodes.map((n) => n.id);
      expect(new Set(ids).size).toBe(ids.length);
      for (const edge of graph.edges) {
        expect(ids).toContain(edge.source);
        expect(ids).toContain(edge.target);
        expect(ids.indexOf(edge.source)).toBeLessThan(ids.indexOf(edge.target));
      }
      for (const n of graph.nodes.slice(1))
        expect(graph.edges.some((e) => e.target === n.id)).toBe(true);
      expect(graph.nodes.at(-1)?.data.category).toBe("output");
    }
    expect(targets.size).toBe(outputs.length);
  });
  it.each(["liquidai-lfm3-omni-2b", "liquidai-lfm3-audio-2b"])(
    "%s keeps depth passes, valid frames and waveform samples distinct",
    async (id) => {
      const m = await load(id);
      const graph = buildGraph(
        m,
        { ...scenario, batch: 2, media: { ...defaultMediaScenario, outputAudioFrames: 7 } },
        "speech",
        0,
      );
      const get = (name: string) =>
        graph.nodes.flatMap((n) => n.data.outputs).find((t) => t.name === name);
      expect(get("frame_condition")?.shape).toEqual([2, 2048]);
      expect(get("depth_input")?.shape).toEqual([2, 12, 1024]);
      expect(get("codebook_logits")?.shape).toEqual([2, 12, 2017]);
      expect(get("audio_codes")).toMatchObject({ shape: [2, 12, 7], dtype: "int64" });
      expect(get("audio_values")).toMatchObject({ shape: [2, 13440], dtype: "float32" });
      // Logical weights in the published depth decoder and LiquidCodec decode modules.
      expect(graph.nodes.map(n=>n.data.params)).toEqual([0,25179136,58719424,0,49569792,12544,36357250,0]);
      expect(graph.nodes.find((n) => n.data.title.includes("MaskGIT"))?.data.details).toContainEqual([
        "每轮揭示数",
        "4 → 4 → 4",
      ]);
    },
  );
  it("uses Janus-Pro's generation vocabulary and the documented 384px decode example", async () => {
    const m = await load("deepseek-ai-janus-pro-7b");
    const g = buildGraph(m, { ...scenario, batch: 2 }, "image-generation", 0);
    expect(g.nodes[1].data.outputs[0].shape).toEqual([2, 16384]);
    expect(g.nodes[2].data.outputs[0]).toMatchObject({ shape: [2, 576], dtype: "int64" });
    expect(g.nodes.at(-1)?.data.outputs[0].shape).toEqual([2, 3, 384, 384]);
  });
});
