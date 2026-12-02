import { expect, test } from "@playwright/test";
import { openQwenModel } from "./model-selection";

test("Hy4 exposes its gate projection, per-stream write and source from the same tab", async ({
  page,
}) => {
  await page.goto("/");
  await page.getByRole("button", { name: /^模型库 \d+$/ }).click();
  await page.getByLabel("搜索模型库").fill("tencent-hy4-flash-220b-a12b");
  await page
    .locator('[data-gallery-id="tencent-hy4-flash-220b-a12b"]')
    .getByRole("button", { name: /加载/ })
    .click();
  await page
    .locator(".tree-item")
    .filter({ hasText: "Transformer Block" })
    .click();
  await page.getByRole("tab", { name: "计算与参数" }).click();
  await page.locator('[data-id="special-pre"]').click();
  await expect(page.locator(".inspector .calculation-steps")).toContainText(
    "划分读取门和写入门",
  );
  await expect(page.locator(".parameter-summary")).toContainText("98,314");
  await expect(page.locator(".calculation-reference")).toHaveAttribute(
    "href",
    /hy_v4_flash/,
  );
  await page
    .getByRole("navigation", { name: "计算阶段" })
    .getByRole("button", { name: /前馈 · 写回/ })
    .click();
  await page.locator('[data-id="output"]').click();
  await expect(page.getByRole("tab", { name: "计算与参数" })).toHaveAttribute(
    "aria-selected",
    "true",
  );
  await expect(page.locator(".inspector .calculation-steps")).toContainText(
    "X′ⱼ = Xⱼ + postⱼ · y",
  );
});

test("attention child operators expose the actual score and softmax calculations inline", async ({
  page,
}) => {
  await openQwenModel(page, "/");
  await page
    .locator(".tree-item")
    .filter({ hasText: "Transformer Block" })
    .click();
  await page.locator('[data-id="attention"]').click();
  await page.getByRole("tab", { name: "计算与参数" }).click();
  const child = page
    .locator(".child-operators details")
    .filter({ has: page.locator("summary", { hasText: "Mask + Softmax" }) });
  await child.locator("summary").click();
  await expect(child.locator(".calculation-equation").first()).toContainText(
    "mask",
  );
  await expect(child).toContainText("exp(sⱼ");
  await expect(page.locator(".inspector h2")).toHaveText("Self Attention");
});
