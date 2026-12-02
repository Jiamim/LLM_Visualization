import { expect, test } from "@playwright/test";
import type { Page } from "@playwright/test";

async function chooseOmni(page: Page, kind: "Thinking" | "Instruct") {
  await page.getByRole("button", { name: /^模型库 \d+$/ }).click();
  await page.getByLabel("搜索模型库").fill("Qwen3 Omni");
  await expect(page.locator('[data-gallery-id="qwen3-omni-30b-a3b-thinking"]')).toHaveCount(1);
  const card = page
    .locator(".gallery-card")
    .filter({ has: page.getByRole("heading", { name: `Qwen3-Omni-30B-A3B-${kind}` }) });
  await expect(card.getByRole("link", { name: "官方模型卡" })).toHaveAttribute(
    "href",
    /huggingface\.co\/Qwen\/Qwen3-Omni/,
  );
  await card.getByRole("button", { name: /加载/ }).click();
  await expect(page.locator("h1")).toContainText(kind);
}
test("Omni video alignment changes Thinker positions and KV and survives a decode round trip", async ({
  page,
}) => {
  await page.goto("/");
  await chooseOmni(page, "Thinking");
  await expect(page.getByRole("navigation", {name:"计算阶段"})).toContainText("多模态输入");
  const labels = page.locator(".react-flow__node .node-order");
  await expect(labels).toHaveText(["01", "02", "03", "04", "05", "06", "07", "08"]);
  await expect(page.locator('[data-id="vision"] .node-inactive-reason')).toHaveText("未输入图像或视频");
  await expect(page.locator('[data-id="audio"] .node-inactive-reason')).toHaveText("未输入音频");
  await expect(page.getByRole("button", { name: "语音输出 · Talker" })).toHaveCount(0);
  await page.getByRole("combobox", { name: "Thinker 输入", exact: true }).selectOption("video");
  await expect(page.locator(".node-inactive-reason")).toHaveCount(0);
  await expect(page.getByTestId("omni-token-counts")).toHaveText(
    "文本 128 · 视觉 32 · 音频 26 · 边界 4 · 合计 190",
  );
  await page.getByLabel("使用视频音轨").uncheck();
  await expect(page.locator('[data-id="audio"] .node-inactive-reason')).toHaveText("视频音轨已关闭");
  await expect(page.getByTestId("omni-token-counts")).toHaveText(
    "文本 128 · 视觉 32 · 音频 0 · 边界 2 · 合计 162",
  );
  await page.getByLabel("查看 KV cache 计算").click();
  await expect(page.getByTestId("cache-total")).toHaveAttribute("title", "15925248 bytes");
  await page.getByLabel("关闭缓存计算").click();
  await page.getByRole("button", { name: "Decode", exact: true }).click();
  await expect(page.getByRole("combobox", { name: "Thinker 输入", exact: true })).toBeDisabled();
  await expect(page.locator('[data-id="vision"] .module-node')).toHaveClass(/is-inactive/);
  await expect(page.locator('[data-id="vision"] .node-inactive-reason')).toHaveText("Decode 复用缓存");
  await page.getByRole("button", { name: "Prefill", exact: true }).click();
  await expect(page.getByTestId("omni-token-counts")).toContainText("合计 162");
  await page.getByRole("combobox", { name: "Thinker 输入", exact: true }).selectOption("audio");
  await page.locator(".tree-item").filter({ hasText: "音频编码器" }).click();
  await expect(page.locator('[data-id="aut"]')).toContainText("AuT");
});
test("Instruct exposes the independent speech path and exports its source, codes and waveform", async ({
  page,
}) => {
  await page.goto("/");
  await chooseOmni(page, "Instruct");
  await expect(page.locator('[data-id="speech"] .node-inactive-reason')).toHaveText("语音输出未开启");
  await page.getByLabel("展示语音输出").check();
  await expect(page.locator('[data-id="speech"] .node-inactive-reason')).toHaveCount(0);
  const frames = page.getByLabel("输出编码帧数");
  await frames.fill("7");
  await frames.press("Enter");
  await page.getByRole("button", { name: "语音输出 · Talker", exact: true }).click();
  await expect(page.locator('[data-id="waveform"]')).toBeAttached();
  const download = page.waitForEvent("download");
  await page.getByRole("button", { name: "更多画布工具" }).click();
  await page.getByRole("menuitem", { name: "导出当前计算图", exact: true }).click();
  const stream = await (await download).createReadStream();
  const chunks = [];
  for await (const chunk of stream!) chunks.push(chunk);
  const data = JSON.parse(Buffer.concat(chunks).toString());
  expect(data.model.model_type).toBe("qwen3_omni_moe");
  expect(data.officialSource.revision).toBe("26291f793822fb6be9555850f06dfe95f2d7e695");
  expect(data.nodes.find((n: { id: string }) => n.id === "waveform").data.outputs[0].shape).toEqual([
    1, 1, 13440,
  ]);
  await chooseOmni(page, "Thinking");
  await expect(page.getByLabel("展示语音输出")).toHaveCount(0);
});

test("custom Omni JSON opens the visual branch and returns to the multimodal overview", async ({
  page,
}) => {
  const { readFileSync } = await import("node:fs");
  await page.goto("/");
  await page.getByRole("button", { name: /^模型库 \d+$/ }).click();
  await page.getByRole("button", { name: "导入自定义配置" }).click();
  await page.getByRole("button", { name: "粘贴 JSON" }).click();
  await page
    .getByLabel("JSON 配置内容")
    .fill(
      readFileSync(new URL("../src/data/official/qwen3-omni-thinking.json", import.meta.url), "utf8"),
    );
  await page.getByRole("button", { name: "生成模型视图", exact: true }).click();
  await expect(page.locator("h1")).toHaveText("Qwen3OmniMoeForConditionalGeneration");
  await page.getByRole("combobox", { name: "Thinker 输入", exact: true }).selectOption("image");
  await page.getByRole("button", { name: "视觉编码器", exact: true }).click();
  await expect(page.locator('[data-id="vision-merge"]')).toContainText("Spatial Patch Merger");
  await page.getByRole("button", { name: "返回上一级", exact: true }).click();
  await expect(page.locator('[data-id="merge"]')).toContainText("多模态序列与时间位置");
});
