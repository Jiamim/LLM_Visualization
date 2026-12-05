import { libraryCount, selectModel } from "./model-selection";
import { expect, test, type Page } from "@playwright/test";
async function openLibrary(page: Page) {
  await page.getByRole("button", { name: `模型库 ${libraryCount}` }).click();
  await expect(page.getByRole("dialog", { name: /全部模型/ })).toBeVisible();
}
async function load(page: Page, name: string) {
  await openLibrary(page);
  await page.getByLabel("搜索模型库").fill(name);
  await page
    .locator(".gallery-card")
    .first()
    .getByRole("button", { name: /加载/ })
    .click();
  await expect(
    page.getByRole("dialog", { name: /全部模型/ }),
  ).not.toBeVisible();
}
test.beforeEach(async ({ page }) => {
  await page.goto("/");
});

test("orders every card by its release date and keeps its technical sources available after filtering", async ({
  page,
}) => {
  await openLibrary(page);
  const cards = page.locator(".gallery-card");
  const dates = () =>
    cards
      .locator("time")
      .evaluateAll((nodes) =>
        nodes.map((node) => node.getAttribute("datetime")),
      );
  await expect(cards).toHaveCount(libraryCount);
  const newest = await dates();
  expect(newest).toHaveLength(libraryCount);
  expect(newest).toEqual([...newest].sort().reverse());
  await expect(cards.first()).toHaveAttribute(
    "data-gallery-id",
    "minimax-m4-2-74t-a66b",
  );
  await expect(
    cards.first().getByRole("link", { name: "QK-Norm", exact: true }),
  ).toHaveAttribute("href", /qk-norm\/$/);
  await page.getByLabel("按发布日期排序").selectOption("oldest");
  expect(await dates()).toEqual([...newest].sort());
  await expect(cards.first()).toHaveAttribute(
    "data-gallery-id",
    "gpt-2-xl-1-5b",
  );
  await page.getByLabel("搜索模型库").fill("短卷积");
  const filtered = await dates();
  expect(filtered.length).toBeGreaterThan(1);
  expect(filtered).toEqual([...filtered].sort());
  const lfm = page.locator('[data-gallery-id="lfm3-1-7b"]');
  await expect(lfm.locator("time")).toHaveAttribute("datetime", "2026-10-27");
  await expect(lfm.locator(".gallery-tech-summary")).toContainText("短卷积");
  await expect(lfm.getByRole("link", { name: "图鉴详情" })).toHaveAttribute(
    "href",
    /\/models\/lfm3-1-7b\/$/,
  );
});

test("loads GigaChat 4 and distinguishes GLM-5.4's derived, looped architecture", async ({
  page,
}) => {
  await load(page, "GigaChat 4");
  await expect(page.locator("h1")).toContainText("GigaChat 4");
  await openLibrary(page);
  await page.getByLabel("搜索模型库").fill("GLM-5.4");
  const card = page.locator(".gallery-card");
  await expect(card).toHaveCount(1);
  await expect(card).toContainText("报告派生");
  await card.getByRole("button", { name: /加载/ }).click();
  await expect(page.locator("h1")).toContainText("GLM-5.4");
  await expect(
    page.locator(".stat").filter({ hasText: "独立层 / 调用" }),
  ).toContainText("78 / 106");
});

test("shows all deduplicated models, filters by organization and mechanism, then restores the list", async ({
  page,
}) => {
  await openLibrary(page);
  await expect(page.locator(".gallery-card")).toHaveCount(libraryCount);
  await page.getByLabel("搜索模型库").fill("Qwen3 Next");
  await expect(page.locator(".gallery-card")).toHaveCount(1);
  await expect(page.locator(".gallery-card")).toContainText("DeltaNet");
  await page.getByLabel("筛选机构").selectOption("Alibaba Cloud");
  await page.getByLabel("筛选结构").selectOption("moe");
  await expect(page.locator(".gallery-card")).toHaveCount(1);
  await page.getByLabel("筛选结构").selectOption("dense");
  await expect(page.locator(".gallery-empty")).toBeVisible();
  await page.getByLabel("筛选机构").selectOption("all");
  await page.getByLabel("筛选结构").selectOption("all");
  await page.getByLabel("搜索模型库").fill("no-such-model");
  await expect(page.locator(".gallery-empty")).toBeVisible();
  await page.getByLabel("搜索模型库").fill("");
  await page.getByLabel("筛选结构").selectOption("hybrid");
  await expect(page.locator(".gallery-card").first()).toBeVisible();
  expect(await page.locator(".gallery-card").count()).toBeLessThan(
    libraryCount,
  );
  await page.getByLabel("筛选结构").selectOption("all");
  await expect(page.locator(".gallery-card")).toHaveCount(libraryCount);
});

test("loads GPT-2 and MoE models, preserving source identity in exported graph", async ({
  page,
}) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await load(page, "GPT-2 XL");
  await expect(page.locator("h1")).toHaveText("GPT-2 XL (1.5B)");
  await expect(page.locator('[data-id="positions"]')).toContainText(
    "Learned Position",
  );
  await load(page, "GPT-OSS (20B)");
  await page.locator(".tree-item").filter({ hasText: "前馈 / 专家" }).click();
  await expect(page.locator('[data-id="router"]')).toContainText("32 experts");
  const event = page.waitForEvent("download");
  await page.getByRole("button", { name: "更多画布工具" }).click();
  await page
    .getByRole("menuitem", { name: "导出当前计算图", exact: true })
    .click();
  const download = await event;
  const stream = await download.createReadStream();
  let text = "";
  for await (const c of stream!) text += c.toString();
  const graph = JSON.parse(text);
  expect(graph.gallery.id).toBe("gpt-oss-20b");
  expect(graph.model.model_type).toBe("gpt_oss");
  expect(graph.gallery.url).toContain("sebastianraschka");
  expect(errors).toEqual([]);
});

test("hybrid models separate Mamba states and MoE entries", async ({
  page,
}) => {
  await load(page, "Nemotron 3 Super");
  await page.locator(".tree-item").filter({ hasText: "混合算子" }).click();
  await expect(page.locator('[data-id="state-update"]')).toContainText(
    "MAMBA State Update",
  );
  await page.getByRole("button", { name: "Decode", exact: true }).click();
  await page.getByLabel("Past KV length").fill("4096");
  await page.locator(".tree-item").filter({ hasText: "前馈 / 专家" }).click();
  await expect(page.locator('[data-id="no-ffn"]')).toBeVisible();
  await page.getByLabel("选择 Transformer 层").selectOption("1");
  await expect(page.locator('[data-id="router"]')).toContainText("512 experts");
  await page.locator(".tree-item").filter({ hasText: "状态与缓存" }).click();
  await expect(page.locator('[data-id="cache-0"]')).toContainText("MAMBA");
});

test("derived sources are explicit and Gemma/DeepSeek specialized adapters remain available", async ({
  page,
}) => {
  await load(page, "BTL-3");
  await expect(page.locator(".catalog-provenance")).toContainText("来源说明");
  await page.getByRole("button", { name: "范围说明", exact: true }).click();
  await expect(page.locator(".raw-dialog")).toContainText("LoRA");
  await page.getByRole("button", { name: "关闭原始配置" }).click();
  await load(page, "Gemma 4 (E2B)");
  await expect(page.locator(".gemma-summary")).toBeVisible();
  await expect(
    page.locator(".tree-item").filter({ hasText: "Per-Layer Embeddings" }),
  ).toBeVisible();
  await load(page, "DeepSeek V4.1");
  await expect(page.locator(".ced-summary")).toContainText("20 Encoder");
  await selectModel(page, "qwen3");
  await expect(page.locator(".catalog-scope")).toHaveCount(0);
  await expect(page.locator(".catalog-provenance")).toHaveCount(0);
});

test("library is usable on mobile and closes safely during model selection", async ({
  page,
}) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.getByRole("button", { name: /模型库/ }).click();
  await page.getByLabel("搜索模型库").fill("Qwen3 Next");
  await page
    .locator(".gallery-card")
    .first()
    .getByRole("button", { name: /加载/ })
    .click();
  await expect(page.locator("h1")).toContainText("Qwen3 Next");
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth > innerWidth,
    ),
  ).toBe(false);
});

test("loads the December models with their real mixer, expert and vision branches", async ({
  page,
}) => {
  await load(page, "Amazon Ergo");
  await page.getByLabel("选择 Transformer 层").selectOption("1");
  await page.locator(".tree-item").filter({ hasText: "前馈 / 专家" }).click();
  await expect(page.locator('[data-id="router"]')).toContainText("256 experts");
  await expect(page.locator('[data-id="shared-expert"]')).toBeAttached();

  await load(page, "Olmicro");
  await expect(page.locator('[data-id="embed-norm"]')).toContainText(
    "Embedding RMSNorm",
  );
  await page.locator(".tree-item").filter({ hasText: "混合算子" }).click();
  await expect(page.locator('[data-id="state-update"]')).toContainText("DELTA");
  await page.getByLabel("选择 Transformer 层").selectOption("4");
  await expect(page.locator('[data-id="attention-core"]')).toBeAttached();

  await load(page, "DR-Tulu2");
  await page
    .getByRole("combobox", { name: "多模态输入" })
    .selectOption("video");
  await expect(page.getByTestId("media-positions")).toContainText("32");
  await page.getByRole("button", { name: "视觉编码器", exact: true }).click();
  await expect(page.locator('[data-id="vision-merge"]')).toContainText(
    "32 × 2560",
  );
});

test("December additions expose the report-only MSA2 and the published Prelude checkpoint", async ({
  page,
}) => {
  await load(page, "MiniMax M4");
  await expect(page.locator(".stats-strip").first()).toContainText("2.74T");
  await page.getByLabel("选择 Transformer 层").selectOption("2");
  await page.locator(".tree-item").filter({ hasText: "混合算子" }).click();
  await expect(page.locator('[data-id="lookahead-source"]')).toBeAttached();
  await expect(page.locator('[data-id="sparse-indexer"]')).toContainText(
    "MSA2",
  );
  await page
    .getByRole("combobox", { name: "多模态输入" })
    .selectOption("video");
  await expect(page.getByTestId("media-positions")).toContainText("视觉 32");
  await page.getByRole("button", { name: "视觉编码器", exact: true }).click();
  await expect(page.locator('[data-id="spatial-merge"]')).toContainText(
    "32 × 7168",
  );
  await load(page, "OpenEuroLLM Prelude");
  await expect(page.locator("h1")).toContainText("OpenEuroLLM Prelude");
  await expect(page.locator(".stats-strip").first()).toContainText("9.09B");
  await expect(page.locator('[data-id="decoder"]')).toContainText("36");
});
