import { expect, it } from "vitest";
import { modelLibrary, loadLibraryModel } from "../data/model-library";
import { buildGraph } from "./graph";
import { visibleEdgeLabel } from "./optional-edges";
import type { Scenario } from "./model";
import { defaultMediaScenario } from "./reference-multimodal";

const text: Scenario = { batch: 1, sequence: 128, past: 0, dtype: "bfloat16" };
it.each(modelLibrary)(
  "$id connects every optional media or prediction node in both structural views",
  async (entry) => {
    const { model } = await loadLibraryModel({
      entryId: entry.id,
      variantId: entry.variants[0].id,
    });
    for (const view of ["overview", "architecture"] as const) {
      const { nodes, edges } = buildGraph(model, text, view, 0);
      const ids = new Set(nodes.map((n) => n.id));
      for (const id of [
        "vision",
        "audio",
        "external-vision",
        "external-audio",
        "scope",
        "speech",
        "generate-audio",
        "generate-image",
        "dspark",
      ]) {
        if (!ids.has(id)) continue;
        const fromEncoder = [
          "vision",
          "audio",
          "external-vision",
          "external-audio",
        ].includes(id);
        const routes = edges.filter(
          (e) => (fromEncoder ? e.source : e.target) === id,
        );
        expect(routes.length).toBeGreaterThan(0);
        for (const e of routes) {
          expect(e.data?.optional).toBe(true);
          expect(e.style?.strokeDasharray).toBeTruthy();
          expect(e.label).toContain("optional");
          expect(visibleEdgeLabel(e, false)).toBe("optional");
          expect(ids.has(e.source) && ids.has(e.target)).toBe(true);
          expect(e.data?.tensor).toBeUndefined();
        }
      }
    }
  },
);
it("attaches actual media tensors only during active prefill and leaves the text path intact", async () => {
  const m = (
    await loadLibraryModel({
      entryId: "openbmb-minicpm-o-4-5",
      variantId: "official",
    })
  ).model;
  const media = { ...defaultMediaScenario, input: "video" as const };
  const active = buildGraph(
    m,
    { ...text, sequence: 256, media },
    "overview",
    0,
  );
  const audio = active.edges.find(
    (e) => e.source === "audio" && e.target === "media-fusion",
  )!;
  const vision = active.edges.find(
    (e) => e.source === "vision" && e.target === "media-fusion",
  )!;
  expect(vision.sourceHandle).not.toBe(audio.sourceHandle);
  expect(audio.data).toMatchObject({
    optional: true,
    active: true,
    tensor: { name: "audio_interface", shape: [1, 16, m.hidden] },
  });
  expect(
    active.edges.find(
      (e) => e.source === "embedding" && e.target === "media-fusion",
    )?.data?.optional,
  ).toBeUndefined();
  const off = buildGraph(
    m,
    { ...text, sequence: 1, past: 256, media },
    "overview",
    0,
  );
  expect(off.edges.find((e) => e.id === audio.id)?.data).toMatchObject({
    optional: true,
    active: false,
  });
  expect(
    off.edges.find((e) => e.id === audio.id)?.data?.tensor,
  ).toBeUndefined();
  expect(
    off.nodes
      .find((n) => n.id === "media-fusion")
      ?.data.inputs.map((t) => t.name),
  ).toEqual(["hidden_states"]);
});

it("routes visual memory to the folded cross-attention blocks of Llama 3.2 Vision", async () => {
  const m = (
    await loadLibraryModel({
      entryId: "meta-llama-llama-3-2-11b-vision-instruct",
      variantId: "official",
    })
  ).model;
  for (const input of ["text", "image"] as const) {
    const { edges, nodes } = buildGraph(
      m,
      { ...text, media: { ...defaultMediaScenario, input } },
      "architecture",
      0,
    );
    const routes = edges.filter((e) => e.source === "vision");
    expect(routes.length).toBeGreaterThan(0);
    for (const edge of routes) {
      const target = nodes.find((n) => n.id === edge.target)!;
      expect(target.id).toMatch(/\/mixer$/);
      expect(m.catalog!.profiles[target.data.layerIndex!].kind).toBe("cross");
      expect(edge.data?.active).toBe(input === "image");
      expect(Boolean(edge.data?.tensor)).toBe(input === "image");
    }
  }
});
