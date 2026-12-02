import { defaultPreset } from "./presets";

// Checked against gallery-manifest.json in model-library.test.ts. This small
// summary keeps the workspace from eagerly importing the complete catalog.
export const galleryModelCount = 138;
export const modelLibraryCount = galleryModelCount + 2 + 224;
export interface ModelSelection {
  entryId: string;
  variantId: string;
}
export const initialSelection: ModelSelection = {
  entryId: defaultPreset.galleryId,
  variantId: "gallery",
};
