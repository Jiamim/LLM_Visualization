import {
  defaultMediaScenario,
  modalityNames,
  referencePositions,
  type MediaScenario,
  type MediaProfile,
} from "../lib/reference-multimodal";
import type { Scenario } from "../lib/model";

export default function MediaInputs({
  profile,
  scenario,
  onChange,
}: {
  profile: MediaProfile;
  scenario: Scenario;
  onChange: (s: MediaScenario) => void;
}) {
  const media = scenario.media ?? defaultMediaScenario,
    positions = referencePositions(profile, media);
  const change = (edit: Partial<MediaScenario>) => onChange({ ...media, ...edit });
  const numeric = (
    key:
      | "frames"
      | "gridH"
      | "gridW"
      | "melFrames"
      | "visualPositions"
      | "audioPositions"
      | "outputAudioFrames"
      | "boundaryPositions",
    name: string,
  ) => (
    <label className="scenario-field">
      <span>{name}</span>
      <input
        aria-label={name}
        key={key + ":" + media[key]}
        type="number"
        min={key === "boundaryPositions" ? 0 : 1}
        max={key === "outputAudioFrames" ? 4096 : undefined}
        defaultValue={media[key] ?? defaultMediaScenario[key]}
        onBlur={(e) => {
          const n = e.currentTarget.valueAsNumber;
          e.currentTarget.value = String(media[key] ?? defaultMediaScenario[key]);
          if (Number.isSafeInteger(n)) change({ [key]: n });
        }}
        onKeyDown={(e) => {
          if (e.key === "Enter") e.currentTarget.blur();
        }}
      />
    </label>
  );
  return (
    <div className="ced-scenario">
      <label className="scenario-field">
        <span>多模态输入</span>
        <select
          aria-label="多模态输入"
          disabled={scenario.past > 0}
          value={media.input}
          onChange={(e) => change({ input: e.target.value as MediaScenario["input"] })}
        >
          <option value="text">仅文本</option>
          {profile.inputs.map((i) => (
            <option key={i} value={i}>
              {modalityNames[i]}
            </option>
          ))}
        </select>
      </label>
      {scenario.past === 0 && media.input !== "text" && (
        <>
          {(media.input === "video" || media.input === "image") &&
            (profile.gridMerger ? (
              <>
                {numeric("gridH", "Patch 网格高")}
                {numeric("gridW", "Patch 网格宽")}
                {media.input === "video" && numeric("frames", "采样帧数")}
              </>
            ) : (
              numeric("visualPositions", "视觉接口位置（示例）")
            ))}
          {profile.jointAV && media.input === "video" && (
            <label className="scenario-field">
              <span>使用视频音轨</span>
              <input
                type="checkbox"
                checked={media.soundtrack}
                onChange={(e) => change({ soundtrack: e.target.checked })}
              />
            </label>
          )}
          {(media.input === "audio" ||
            (media.input === "video" && profile.jointAV && media.soundtrack)) &&
            (profile.family === "q25omni"
              ? numeric("melFrames", "有效 Mel 帧数")
              : numeric("audioPositions", "音频接口位置（示例）"))}
          {profile.family !== "q25omni" && profile.family !== "minimaxM4" && numeric("boundaryPositions", "边界位置（示例）")}
          <p className="ced-small-note" data-testid="media-positions">
            文本 {scenario.sequence - positions.total} · 视觉 {positions.visual} · 音频{" "}
            {positions.audio} · 边界 {positions.boundaries} · S={scenario.sequence}
          </p>
          <p className="ced-small-note">
            {profile.family === "q25omni"
              ? "按 Thinker 处理器计算声学和视觉位置；图像、视频与音频各有起止标记。"
              : profile.family === "minimaxM4" ? "每张图像或每对视频帧有两个边界标记，每 2 × 2 个空间 patch 合并为一个视觉位置。"
              : profile.gridMerger
                ? "视觉位置按时间分组与空间合并计算；边界位置随提示模板调整。"
                : "媒体位置为手动指定的接口示例。"}{" "}
            {profile.crossAttention && "视觉特征单列为交叉注意力条件。"}
          </p>
        </>
      )}
      {profile.generation?.audio === "liquid-codec" && numeric("outputAudioFrames","示例输出编码帧数")}
    </div>
  );
}
