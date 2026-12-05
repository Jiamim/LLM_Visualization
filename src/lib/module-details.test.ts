import { describe, expect, it } from "vitest";
import { loadLibraryModel, modelLibrary } from "../data/model-library";
import { buildGraph, type ModelGraph, type View } from "./graph";
import { layerSignature } from "./architecture";
import { parameterSummary } from "./module-details";
import { dimensionNames } from "./presentation";
import type { ModelConfig, Scenario, Tensor } from "./model";
import {
  defaultMediaScenario,
  updateMediaScenario,
} from "./reference-multimodal";
import { defaultOmniMedia, updateOmniScenario } from "./omni";

const prefill: Scenario = {
  batch: 1,
  sequence: 128,
  past: 0,
  dtype: "bfloat16",
};
const decode: Scenario = { ...prefill, batch: 2, sequence: 1, past: 128 };
function mediaScenarios(m: ModelConfig): Scenario[] {
  if (m.omni)
    return (m.omni.inputModes ?? (["image", "audio", "video"] as const)).map(
      (input) =>
        updateOmniScenario(m, prefill, {
          omniMedia: {
            ...defaultOmniMedia,
            input,
            speechFrames: m.omni!.speech ? 3 : 0,
          },
        }),
    );
  if (m.mediaProfile)
    return m.mediaProfile.inputs.map((input) =>
      updateMediaScenario(m, prefill, {
        media: {
          ...defaultMediaScenario,
          input,
          gridH: (m.mediaProfile!.layout.merge ?? 1) * 2,
          gridW: (m.mediaProfile!.layout.merge ?? 1) * 2,
        },
      }),
    );
  if (m.gemma || m.deepseek?.vision) {
    const grid = m.gemma?.vision?.pool ?? 4;
    return [
      {
        ...prefill,
        ...(m.gemma?.vision || m.deepseek?.vision
          ? { image: { count: 1, gridH: grid, gridW: grid } }
          : {}),
        ...(m.gemma?.audio ? { audio: { enabled: true, frames: 16 } } : {}),
      },
    ];
  }
  return [];
}
function inspect(g: ModelGraph) {
  for (const { id, data: d } of g.nodes) {
    if (d.frame) continue;
    if (
      !d.description.trim() ||
      !(d.details.length || d.formula.trim()) ||
      !d.parameterStatus ||
      !Number.isSafeInteger(d.params) ||
      d.params < 0 ||
      !parameterSummary(d).value
    )
      throw Error(`Incomplete module: ${id} (${d.title})`);
    if (
      !d.drill &&
      d.category !== "input" &&
      !(d.calculation && d.calculation.steps.length > 0)
    )
      throw Error(`Missing step calculation on leaf module: ${id} (${d.title})`);
    for (const tensor of [...d.inputs, ...d.outputs]) {
      for (const symbol of tensor.symbols) {
        if (!(symbol in dimensionNames))
          throw Error(`Missing dimension key explanation for "${symbol}" on ${id}`);
      }
    }
    for (const field of [
      d.subtitle,
      d.description,
      d.formula,
      ...d.details.flat(),
      ...(d.calculation?.steps.flat() ?? []),
    ]) {
      if (
        typeof field !== "string" ||
        /\b(undefined|NaN|Infinity)\b/.test(field)
      )
        throw Error(`Invalid detail on ${id}: ${String(field).slice(0, 180)}`);
    }
  }
}
describe("module inspector coverage", () => {
  it.each(modelLibrary)(
    "$id has calculation details and a parameter accounting status throughout",
    async (entry) => {
      for (const variant of entry.variants) {
        const { model: m } = await loadLibraryModel({
          entryId: entry.id,
          variantId: variant.id,
        });
        for (const s of [prefill, decode, ...mediaScenarios(m)]) {
          const todo = new Set<View>(["overview", "architecture"]);
          if (m.catalog) {
            todo.add("decoder");
            todo.add("auxiliary");
            todo.add("cache");
          }
          if (m.gemma || m.deepseek) {
            todo.add("decoder");
            todo.add("cache");
          }
          const signatures = new Set<string>();
          for (let index = 0; index < m.layers; index++) {
            const signature = layerSignature(m, index);
            if (signatures.has(signature)) continue;
            signatures.add(signature);
            for (const v of ["layer", "attention", "mlp"] as const)
              inspect(buildGraph(m, s, v, index));
          }
          for (const view of todo) {
            const g = buildGraph(m, s, view, 0);
            inspect(g);
            for (const { data } of g.nodes)
              if (
                data.drill &&
                !["layer", "attention", "mlp"].includes(data.drill)
              )
                todo.add(data.drill);
          }
        }
      }
    },
  );
});

it("partitions Qwen3-Omni media weights using the upstream layer shapes", async () => {
  const { model: m } = await loadLibraryModel({
    entryId: "qwen3-omni-30b-a3b-instruct",
    variantId: "official",
  });
  // Independent layer-by-layer reference numbers for the pinned Instruct configuration.
  const get = (v: View) => buildGraph(m, prefill, v, 0).nodes;
  const vision = get("vision"),
    audio = get("audio"),
    overview = get("overview");
  expect(vision.find((n) => n.id === "patch-embed")!.data.params).toBe(
    (3 * 2 * 16 ** 2 + 1 + 2304) * 1152,
  );
  expect(audio.find((n) => n.id === "conv")!.data.params).toBe(
    480 * 10 + 2 * (480 * 9 + 1) * 480 + 480 * 16 * 1280,
  );
  for (const [id, nodes] of [
    ["vision", vision],
    ["audio", audio],
  ] as const) {
    expect(overview.find((n) => n.id === id)!.data.params).toBe(
      nodes.reduce((sum, n) => sum + n.data.params, 0),
    );
    expect(nodes.every((n) => n.data.parameterStatus !== "unknown")).toBe(true);
  }
  // numel() of the corresponding Transformers modules constructed on the meta device.
  const speech = get("speech").map((n) => n.data.params);
  expect(speech).toEqual([
    2 * 6294528,
    3167291392 + 3145728,
    141570304,
    109085696 + 33554432,
    21006336 + 52370113,
  ]);
  expect(overview.find((n) => n.id === "speech")!.data.params).toBe(
    speech.reduce((a, b) => a + b, 0),
  );
  expect(
    get("speech").every((n) => (n.data.calculation?.steps.length ?? 0) > 0),
  ).toBe(true);

  const { model: ds } = await loadLibraryModel({
    entryId: "deepseek-v4-1-flash",
    variantId: "gallery",
  });
  for (const [view, ids] of [
    ["attention", ["local-kv", "global-kv", "indexer", "o-group"]],
    ["mlp", ["expert-up", "expert-down", "shared-expert"]],
    ["dspark", ["draft-project"]],
  ] as const) {
    const graph = buildGraph(ds, prefill, view, 20);
    for (const targetId of ids) {
      expect(
        graph.nodes.find((n) => n.id === targetId)?.data.calculation?.steps
          .length ?? 0,
        `${view}/${targetId}`,
      ).toBeGreaterThan(0);
    }
  }
});

describe("hyper-connection calculations", () => {
  it.each([
    "tencent-hy4-770b-a49b",
    "tencent-hy4-preview-770b-a49b",
    "tencent-hy4-flash-220b-a12b",
  ])(
    "%s has two independent iHC gate projections and identity bypasses",
    async (id) => {
      const { model: m } = await loadLibraryModel({
        entryId: id,
        variantId: "gallery",
      });
      const g = buildGraph(m, prefill, "layer", 0);
      for (const [read, write, residual] of [
        ["special-pre", "attn-add", "block-input"],
        ["ffn-pre", "output", "attn-add"],
      ]) {
        const gate = g.nodes.find((n) => n.id === read)!.data,
          merge = g.nodes.find((n) => n.id === write)!.data;
        expect(gate.params).toBe(8 * 4 * m.hidden + 8 + 2);
        expect(gate.outputs.map((t) => t.shape)).toEqual([
          [1, 128, m.hidden],
          [1, 128, 4],
        ]);
        expect(gate.calculation!.steps.flat().join(" ")).toContain("σ");
        expect(merge.calculation!.steps.flat().join(" ")).toContain(
          "X′ⱼ = Xⱼ + postⱼ · y",
        );
        expect(merge.params).toBe(0);
        expect(
          g.edges.some(
            (e) =>
              e.source === residual && e.target === write && e.data?.residual,
          ),
        ).toBe(true);
        expect(
          g.edges.some(
            (e) =>
              e.source === read &&
              e.target === write &&
              (e.data?.tensor as Tensor | undefined)?.name === "post_gate",
          ),
        ).toBe(true);
      }
      const folded = buildGraph(m, prefill, "architecture", 0);
      expect(
        folded.nodes.find((n) => n.id.endsWith("/special-pre"))!.data
          .calculation,
      ).toEqual(g.nodes.find((n) => n.id === "special-pre")!.data.calculation);
    },
  );
  it.each([
    "deepseek-v4-flash",
    "deepseek-v4-1-flash",
    "motif-3-beta",
    "qwen3-8-flash-next-125b-a6b",
  ])(
    "%s retains its own read, write and normalization conventions",
    async (id) => {
      const entry = modelLibrary.find((e) => e.id === id)!;
      const { model: m } = await loadLibraryModel({
        entryId: id,
        variantId: entry.variants[0].id,
      });
      const g = buildGraph(m, prefill, "layer", 0);
      const read = g.nodes.find(
        (n) => n.id === (m.deepseek ? "hc-pre" : "special-pre"),
      )!.data;
      const text = read.calculation!.steps.flat().join(" ");
      if (id.startsWith("qwen")) {
        expect(text).toContain("SiLU");
        expect(text).toContain("320");
        expect(g.nodes.some((n) => n.id === "input-norm")).toBe(false);
      } else {
        expect(text).toContain("Sinkhorn");
        expect(text).toContain("20");
        expect(text.includes("previous_pre")).toBe(!!m.deepseek);
        if (id === "motif-3-beta") {
          expect(text).toContain("clamp");
          expect(
            g.nodes
              .find((n) => n.id === "attn-add")!
              .data.calculation!.steps.flat()
              .join(" "),
          ).toContain("Mⱼᵢ");
        }
      }
    },
  );
});
