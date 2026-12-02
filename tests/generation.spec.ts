import { expect, test, type Page } from "@playwright/test";
async function load(page: Page, name: string) {
  await page.getByRole("button", { name: /^模型库 \d+$/ }).click();
  await page.getByLabel("搜索模型库").fill(name);
  await page.locator(".gallery-card").getByRole("button", { name: /加载/ }).click();
}
test("LFM3 output drilldown exposes depth, codes and the final waveform and exports the chosen frame count", async ({
  page,
}) => {
  await page.goto("/");
  await load(page, "LFM3-Omni-2B");
  await page.getByRole("button", { name: "展开 音频生成接口", exact: true }).click();
  await expect(page.locator(".module-node")).toHaveCount(8);
  await expect(page.locator(".node-titles").filter({ hasText: "MaskGIT" })).toHaveCount(1);
  const frames = page.getByLabel("示例输出编码帧数");
  await frames.fill("7");
  await frames.press("Enter");
  const waveform = page.locator(".module-node").filter({ hasText: "iSTFT · 单声道波形" });
  await expect(waveform.locator(".node-footer code")).toHaveText("1 × 13440");
  const download = page.waitForEvent("download");
  await page.getByRole("button", { name: "更多画布工具" }).click();
  await page.getByRole("menuitem", { name: "导出当前计算图", exact: true }).click();
  const stream = await (await download).createReadStream();
  const chunks = [];
  for await (const b of stream!) chunks.push(b);
  const file = JSON.parse(Buffer.concat(chunks).toString());
  expect(file.view).toBe("speech");
  expect(file.nodes.at(-1).data.outputs[0].shape).toEqual([1, 13440]);
  await page.getByRole("button", { name: "返回上一级", exact: true }).click();
  await expect(page.getByRole("button", { name: "展开 音频生成接口", exact: true })).toBeVisible();
});
test("Ming opens distinct audio and image generation paths from both navigation entry points", async ({
  page,
}) => {
  await page.goto("/");
  await load(page, "inclusionai-ming-flash-omni-2-0");
  await page.getByRole("button", { name: "展开 图像生成接口", exact: true }).click();
  await expect(page.locator(".node-titles").filter({ hasText: "Z-Image Transformer" })).toHaveCount(1);
  await expect(page.getByRole("tab", { name: "计算与参数" })).toHaveAttribute("aria-selected", "true");
  await page.getByRole("button", { name: "音频生成", exact: true }).click();
  await expect(page.locator(".node-titles").filter({ hasText: "BailingTalker2" })).toHaveCount(1);
  await page.getByRole("button", { name: "2D 张量", exact: true }).click();
  await expect(page.locator(".tensor-operation-note").first()).toBeVisible();
});
