import { expect, test, type Page } from "@playwright/test";

async function load(page: Page, id: string) {
  await page.getByRole("button", { name: /^模型库 \d+$/ }).click();
  await page.getByLabel("搜索模型库").fill(id);
  await page
    .locator(`[data-gallery-id="${id}"]`)
    .getByRole("button", { name: /加载/ })
    .click();
}
test("external encoders remain visibly connected in the overview, folded architecture and tensor canvas", async ({
  page,
}) => {
  await page.goto("/");
  await load(page, "gemma-4-12b");
  const paths = page.locator('.react-flow__edge[aria-label*="optional"]');
  await expect(paths.filter({ hasText: "视觉条件" }).first()).toBeAttached();
  await expect(paths.filter({ hasText: "音频条件" }).first()).toBeAttached();
  await expect(paths.first().locator(".react-flow__edge-path")).toHaveCSS(
    "stroke-dasharray",
    /6.*4/,
  );
  await page.getByRole("button", { name: "维度标注", exact: true }).click();
  await expect(paths.first()).toHaveText("optional");
  await page
    .getByRole("button", { name: "展开整体架构 · 含残差", exact: true })
    .click();
  await expect(
    page.locator(
      '.react-flow__edge[data-id^="outer/optional/external-vision/"]',
    ),
  ).toBeAttached();
  await page.getByRole("button", { name: "2D 张量", exact: true }).click();
  await expect(
    page.locator(
      '.react-flow__edge[data-id^="outer/optional/external-audio/"]',
    ),
  ).toHaveText("optional");
});
test("calculation panels distinguish input boundaries, known submodule counts and unfactored interfaces", async ({
  page,
}) => {
  await page.goto("/");
  await load(page, "qwen3-omni-30b-a3b-instruct");
  await page.getByRole("button", { name: "视觉编码器", exact: true }).click();
  await page.locator('[data-id="patches"]').click();
  await page.getByRole("tab", { name: "计算与参数", exact: true }).click();
  await expect(page.locator(".parameter-summary strong")).toHaveText("0");
  await page.locator('[data-id="patch-embed"]').click();
  await page.getByRole("tab", { name: "计算与参数", exact: true }).click();
  await expect(page.locator(".parameter-summary")).toContainText("4,424,832");
  await expect(page.locator(".config-details")).toContainText("位置嵌入表");
  await expect(page.locator(".formula")).toContainText("Conv3D");
  await load(page, "gemma-4-12b");
  await page
    .getByRole("button", { name: "展开 外挂音频模块", exact: true })
    .click();
  await expect(page.locator(".inspector h2")).toContainText("audio_config");
  await expect(page.locator(".parameter-summary")).toContainText("未单独核算");
  await expect(page.locator(".config-details")).toContainText("hidden_size");
});
