import { expect, test } from "@playwright/test";
test("finds joint inputs, visual-only checkpoints and paper-derived models", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("button", { name: /^模型库 \d+$/ }).click();
  const filter = page.getByLabel("筛选模态能力"),
    search = page.getByLabel("搜索模型库");
  await filter.selectOption("joint");
  await search.fill("MiniCPM-o-4_5");
  await expect(page.locator(".gallery-card")).toHaveCount(1);
  await expect(page.locator(".gallery-tags")).toContainText("音视频联合");
  await page.locator(".gallery-card").getByRole("button", { name: /加载/ }).click();
  await page.getByRole("combobox", { name: "多模态输入" }).selectOption("video");
  await expect(page.getByTestId("media-positions")).toContainText("音频 16");
  await page.getByLabel("使用视频音轨").uncheck();
  await expect(page.getByTestId("media-positions")).toContainText("音频 0");
  await page.getByRole("button", { name: /^模型库 \d+$/ }).click();
  await search.fill("Qwen3-VL-8B-Instruct");
  await filter.selectOption("joint");
  await expect(page.locator(".gallery-card")).toHaveCount(0);
  await filter.selectOption("vl");
  await expect(page.locator(".gallery-card")).toHaveCount(1);
  await page.locator(".gallery-card").getByRole("button", { name: /加载/ }).click();
  await page.getByRole("combobox", { name: "多模态输入" }).selectOption("video");
  await expect(page.getByLabel("使用视频音轨")).toHaveCount(0);
  await page.locator(".tree-item").filter({ hasText: "视觉编码器" }).click();
  await expect(page.locator('[data-id="media-interface"]')).toContainText("视觉到语言条件");
  await page.getByRole("button", { name: /^模型库 \d+$/ }).click();
  await search.fill("Perception-LM-8B");
  await expect(page.locator(".gallery-card")).toContainText("论文派生");
  await expect(
    page.locator(".gallery-card").getByRole("link", { name: "官方模型卡" }),
  ).toHaveAttribute("href", /facebook\/Perception-LM-8B/);
});

test("imports the published Qwen VL snapshot into the multimodal workspace", async ({ page }) => {
  const { readFileSync } = await import("node:fs");
  await page.goto("/");
  await page.getByRole("button", { name: /^模型库 \d+$/ }).click();
  await page.getByRole("button", { name: "导入自定义配置" }).click();
  await page.getByRole("button", { name: "粘贴 JSON" }).click();
  await page
    .getByLabel("JSON 配置内容")
    .fill(
      readFileSync(
        new URL("../src/data/multimodal/qwen-qwen3-vl-8b-instruct.json", import.meta.url),
        "utf8",
      ),
    );
  await page.getByRole("button", { name: "生成模型视图", exact: true }).click();
  await page.getByLabel("多模态输入", { exact: true }).selectOption("video");
  await expect(page.getByTestId("media-positions")).toContainText("视觉 32");
  await expect(page.getByLabel("使用视频音轨")).toHaveCount(0);
});
