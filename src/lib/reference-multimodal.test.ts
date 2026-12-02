import { describe, expect, it } from "vitest";
import { modelLibrary, loadLibraryModel } from "../data/model-library";
import {
  defaultMediaScenario,
  referencePositions,
  updateMediaScenario,
} from "./reference-multimodal";
import { buildGraph } from "./graph";
import { cacheReport } from "./cache";
import { matchMultimodalSnapshot } from "../data/multimodal-models";
import type { Scenario } from "./model";

const base: Scenario = { batch: 1, sequence: 128, past: 0, dtype: "bfloat16" };
const load = async (repo: string) => {
  const entry = modelLibrary.find((m) => m.variants[0].repo === repo)!;
  return (await loadLibraryModel({ entryId: entry.id, variantId: "official" })).model;
};
describe("published multimodal checkpoints", () => {
  it("loads every published checkpoint with its documented capabilities", async () => {
    for (const e of modelLibrary.filter((e) => e.mediaProfile)) {
      const p = e.mediaProfile!;
      expect(p.inputs.length).toBeGreaterThan(0);
      expect(p.outputs).toContain("text");
      if (p.jointAV) expect(p.inputs).toEqual(expect.arrayContaining(["video", "audio"]));
      {
        const m = await load(e.variants[0].repo);
        expect(m.officialSource?.revision).toMatch(/^[a-f0-9]{40}$/);
        for (const [view, allowed] of [
          ["vision", p.inputs.some((i) => i === "image" || i === "video")],
          ["audio", p.inputs.includes("audio")],
        ] as const) {
          if (!allowed) continue;
          const g = buildGraph(m, base, view, 0);
          expect(g.nodes.length).toBeGreaterThan(1);
          expect(g.nodes.every((n, i) => n.data.order === i + 1)).toBe(true);
        }
      }
    }
  });
  it("computes actual Qwen VL visual positions and rejects an incompatible patch grid", async () => {
    const m = await load("Qwen/Qwen3-VL-8B-Instruct");
    const media = {
      ...defaultMediaScenario,
      input: "video" as const,
      gridH: 8,
      gridW: 8,
      frames: 5,
    };
    const r = referencePositions(m.mediaProfile!, media);
    expect(r).toMatchObject({ visual: 48, audio: 0, total: 50 });
    expect(() => referencePositions(m.mediaProfile!, { ...media, gridH: 7 })).toThrow(/整除/);
    expect(() => referencePositions(m.mediaProfile!, { ...media, input: "audio" })).toThrow(/输入/);
    expect(updateMediaScenario(m, base, { media }).sequence).toBe(178);
  });
  it("recovers an exact imported snapshot without guessing the identity of edited or ambiguous configs", async () => {
    const m = await load("Qwen/Qwen3-VL-8B-Instruct");
    const reordered = Object.fromEntries(Object.entries(m.raw).reverse());
    expect((await matchMultimodalSnapshot(reordered))?.mediaProfile?.family).toBe("qwen3VL");
    expect(await matchMultimodalSnapshot({ ...reordered, extra_test_field: true })).toBeUndefined();
    const caption = await load("Qwen/Qwen3-Omni-30B-A3B-Captioner");
    expect(await matchMultimodalSnapshot(caption.raw)).toBeUndefined();
    expect(
      (await matchMultimodalSnapshot(caption.raw, "Qwen/Qwen3-Omni-30B-A3B-Captioner"))
        ?.mediaProfile?.inputs,
    ).toEqual(["audio"]);
  });
  it("keeps audio and video interfaces independent across prefill and cached decode", async () => {
    const m = await load("openbmb/MiniCPM-o-4_5");
    const media = { ...defaultMediaScenario, input: "video" as const };
    const on = updateMediaScenario(m, base, { media });
    const off = updateMediaScenario(m, on, { media: { ...media, soundtrack: false } });
    expect(on.sequence - off.sequence).toBe(16);
    expect(cacheReport(m, on).totalBytes).toBeGreaterThan(cacheReport(m, off).totalBytes);
    const active = buildGraph(m, on, "overview", 0);
    expect(active.edges.some((e) => e.source === "audio" && e.target === "media-fusion")).toBe(
      true,
    );
    expect(active.nodes.some((n) => n.id === "generate-audio")).toBe(true);
    const audioRoute=buildGraph(m,off,"overview",0).edges.find(e=>e.source==="audio");
    expect(audioRoute?.data).toMatchObject({optional:true,active:false});
    expect(audioRoute?.data?.tensor).toBeUndefined();
    const decode = updateMediaScenario(m, on, { sequence: 1, past: on.sequence });
    expect(buildGraph(m, decode, "vision", 0).nodes.every((n) => n.data.inactive)).toBe(true);
    expect(updateMediaScenario(m, decode, { past: 0 }).sequence).toBe(on.sequence);
  });
  it("keeps cross-attention visual memory outside the text KV sequence", async () => {
    const m = await load("meta-llama/Llama-3.2-11B-Vision-Instruct");
    const layout = referencePositions(m.mediaProfile!, {
      ...defaultMediaScenario,
      input: "image",
      visualPositions: 45,
      boundaryPositions: 1,
    });
    expect(layout).toMatchObject({ visual: 45, total: 1 });
  });
  it("uses the Qwen2.5-Omni processor lengths and its Token2Wav speech backend", async () => {
    const m = await load("Qwen/Qwen2.5-Omni-7B");
    const media = { ...defaultMediaScenario, input: "video" as const, melFrames: 200 };
    expect(referencePositions(m.mediaProfile!, media)).toMatchObject({
      visual: 32,
      audio: 50,
      boundaries: 4,
      total: 86,
    });
    expect(referencePositions(m.mediaProfile!, { ...media, soundtrack: false })).toMatchObject({
      visual: 32,
      audio: 0,
      boundaries: 2,
    });
    expect(buildGraph(m, base, "speech", 0).nodes.map((n) => n.id)).toEqual([
      "condition",
      "talker",
      "dit",
      "vocoder",
    ]);
  });
});
