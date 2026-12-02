import { useMemo, useState } from "react";
import { buildGraph, type ModuleData, type View } from "../lib/graph";
import { formatNumber, type ModelConfig, type Scenario } from "../lib/model";
import { parameterSummary } from "../lib/module-details";

interface Props {
  data: ModuleData;
  nodeId: string;
  model: ModelConfig;
  scenario: Scenario;
  view: View;
}

function Steps({ data, child = false }: { data: ModuleData; child?: boolean }) {
  const calculation = data.calculation;
  const formulas = calculation?.steps.map((step) => step[2]) ?? [];
  const hasFormula = !!data.formula && !formulas.includes(data.formula);
  return (
    <>
      {child &&
        !calculation?.steps.some((step) => step[1] === data.description) && (
          <p className="module-description">{data.description}</p>
        )}
      {calculation && (
        <ol className="calculation-steps">
          {calculation.steps.map(([title, explanation, formula], i) => (
            <li key={i}>
              <strong>{title}</strong>
              <p>{explanation}</p>
              {formula && (
                <code
                  className={
                    (!child && formula === data.formula ? "formula " : "") +
                    "calculation-equation"
                  }
                >
                  {formula}
                </code>
              )}
            </li>
          ))}
        </ol>
      )}
      {hasFormula && (
        <>
          {!child && <div className="inspector-section-title">计算表达式</div>}
          <div className={child ? "calculation-equation" : "formula"}>
            {data.formula}
          </div>
        </>
      )}
      {calculation?.scope && (
        <p className="calculation-scope">{calculation.scope}</p>
      )}
      {calculation?.reference && (
        <a
          className="calculation-reference"
          href={calculation.reference.url}
          target="_blank"
          rel="noreferrer"
        >
          {calculation.reference.label} ↗
        </a>
      )}
    </>
  );
}

function ChildOperators({ data, nodeId, model, scenario, view }: Props) {
  const [expanded, setExpanded] = useState<string | null>(null);
  const childView = data.drill;
  const graph = useMemo(() => {
    if (
      !childView ||
      childView === view ||
      childView === "architecture" ||
      childView === "auxiliary"
    )
      return null;
    return buildGraph(model, scenario, childView, data.layerIndex ?? 0);
  }, [model, scenario, childView, view, data.layerIndex]);
  if (!graph || !childView) return null;
  const parts = graph.nodes.filter((n) => !n.data.frame);
  const key = nodeId.split("/").at(-1);
  let ops = parts;
  if (
    childView === "layer" &&
    key === "auxiliary" &&
    model.catalog?.hc &&
    model.catalog.hc > 1
  ) {
    ops = parts.filter((n) =>
      ["special-pre", "attn-add", "ffn-pre", "output"].includes(n.id),
    );
  }
  if (!ops.length) return null;
  return (
    <div className="child-operators">
      <div className="inspector-section-title">
        {childView === "decoder" || childView === "encoder"
          ? "各层计算"
          : "内部算子"}{" "}
        <span>{ops.length}</span>
      </div>
      {ops.map((n) => (
        <details
          key={n.id}
          open={expanded === n.id}
          onToggle={(event) => {
            const open = event.currentTarget.open;
            setExpanded((last) => (open ? n.id : last === n.id ? null : last));
          }}
        >
          <summary>{n.data.title}</summary>
          {expanded === n.id && (
            <div className="child-operator-body">
              <Steps data={n.data} child />
              {n.data.inputs.length > 0 && (
                <p>
                  输入　
                  {n.data.inputs
                    .map((t) => `${t.name} [${t.shape.join(", ")}]`)
                    .join(" / ")}
                </p>
              )}
              {n.data.outputs.length > 0 && (
                <p>
                  输出　
                  {n.data.outputs
                    .map((t) => `${t.name} [${t.shape.join(", ")}]`)
                    .join(" / ")}
                </p>
              )}
              <p>
                {parameterSummary(n.data).label}　
                {n.data.parameterStatus === "unknown"
                  ? "未单独核算"
                  : formatNumber(n.data.params)}
              </p>
              {n.data.drill &&
                n.data.drill !== childView &&
                n.data.drill !== view && (
                  <ChildOperators
                    data={n.data}
                    nodeId={n.id}
                    model={model}
                    scenario={scenario}
                    view={childView}
                  />
                )}
            </div>
          )}
        </details>
      ))}
    </div>
  );
}

export default function ModuleCalculation(props: Props) {
  const { data } = props;
  return (
    <>
      {data.calculation && (
        <div className="inspector-section-title">基础计算步骤</div>
      )}
      <Steps data={data} />
      <ChildOperators {...props} />
    </>
  );
}
