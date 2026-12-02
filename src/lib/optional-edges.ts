import { MarkerType, type Edge } from "@xyflow/react";
import type { Tensor } from "./model";
import type { ModuleNode } from "./graph";

// Capability and execution are independent: optional wiring stays visible in
// every scenario, while only an active route carries a scenario tensor.
export function optionalEdge(
  source: string,
  target: string,
  route: string,
  active?: boolean,
  tensor?: Tensor,
): Edge {
  const color = active ? "#477b84" : "#778999";
  return {
    id: `optional/${source}/${target}/${route}`,
    source,
    target,
    type: "smoothstep",
    sourceHandle: "right-out",
    targetHandle: "right-in",
    label: `optional · ${route}`,
    ariaLabel: `${source} → ${target} (optional · ${route})`,
    data: {
      optional: true,
      route,
      active,
      ...(active && tensor ? { tensor } : {}),
    },
    style: { stroke: color, strokeWidth: 1.7, strokeDasharray: "6 4" },
    markerEnd: { type: MarkerType.ArrowClosed, color },
    labelStyle: { fill: "#465c70", fontSize: 11 },
    labelBgPadding: [5, 3],
    labelBgBorderRadius: 4,
  };
}

export function visibleEdgeLabel(edge: Edge, showShapes: boolean) {
  return showShapes ? edge.label : edge.data?.optional ? "optional" : undefined;
}

/** Choose ports after the overview or folded layout has positioned both ends. */
export function placeOptionalEdges(nodes: ModuleNode[], edges: Edge[]) {
  const optional = edges.filter((edge) => edge.data?.optional);
  if (!optional.length) return;
  const positions = new Map(nodes.map((node) => [node.id, node.position]));
  for (const edge of optional) {
    const source = positions.get(edge.source),
      target = positions.get(edge.target);
    if (!source || !target) continue;
    const dx = target.x - source.x;
    // When parallel encoders feed the same port, turn the nearer line
    // between columns so the longer horizontal line clears its label.
    const fartherSibling = optional.some(other => {
      if (other.target !== edge.target || other === edge) return false;
      const otherSource = positions.get(other.source);
      if (!otherSource || otherSource.y !== source.y) return false;
      const offset = target.x - otherSource.x;
      return Math.sign(offset) === Math.sign(dx) && Math.abs(offset) > Math.abs(dx);
    });
    edge.sourceHandle =
      dx === 0 || (target.y - source.y > 180 && !fartherSibling)
        ? "out"
        : dx > 0
          ? "right-out"
          : "side-out";
    edge.targetHandle = dx === 0 ? "in" : dx > 0 ? "side-in" : "right-in";
  }
}
