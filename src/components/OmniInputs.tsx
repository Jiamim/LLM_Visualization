import { defaultOmniMedia, omniMediaLayout, type OmniConfig, type OmniMedia } from "../lib/omni";
import type { Scenario } from "../lib/model";

export default function OmniInputs({
  config,
  scenario,
  onChange,
}: {
  config: OmniConfig;
  scenario: Scenario;
  onChange: (value: OmniMedia) => void;
}) {
  const media = scenario.omniMedia ?? defaultOmniMedia;
  const layout = omniMediaLayout(config, media);
  const update = (values: Partial<OmniMedia>) => onChange({ ...media, ...values });
  const video = media.input === "video",
    visual = media.input === "image" || video;
  const numeric = (
    key: "gridH" | "gridW" | "videoFrames" | "fps" | "audioFrames" | "speechFrames",
    label: string,
    min: number,
    step = 1,
  ) => (
    <label className="scenario-field">
      <span>{label}</span>
      <input
        key={key + ":" + media[key]}
        aria-label={label}
        type="number"
        min={min}
        step={step}
        defaultValue={media[key]}
        onBlur={(e) => {
          const n = e.currentTarget.valueAsNumber;
          e.currentTarget.value = String(media[key]);
          if (Number.isFinite(n)) update({ [key]: n });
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
        <span>Thinker 输入</span>
        <select
          aria-label="Thinker 输入"
          value={media.input}
          disabled={scenario.past > 0}
          onChange={(e) => update({ input: e.target.value as OmniMedia["input"] })}
        >
          {(config.inputModes ?? ["text","image","audio","video"] as const).map(mode=>
            <option key={mode} value={mode}>{config.inputModes ? "单段音频" : {text:"仅文本",image:"文本 + 图像",audio:"文本 + 音频",video:"文本 + 视频"}[mode]}</option>)}
        </select>
      </label>
      {scenario.past === 0 && (
        <>
          {visual && (
            <>
              {numeric("gridH", "Patch 网格高", config.vision.merge, config.vision.merge)}
              {numeric("gridW", "Patch 网格宽", config.vision.merge, config.vision.merge)}
            </>
          )}
          {video && (
            <>
              {numeric("videoFrames", "采样视频帧数", 1)}
              {numeric("fps", "采样 FPS", 0.01, 0.01)}
              <label className="scenario-field">
                <span>使用视频音轨</span>
                <input
                  type="checkbox"
                  checked={media.soundtrack}
                  onChange={(e) => update({ soundtrack: e.target.checked })}
                />
              </label>
            </>
          )}
          {(media.input === "audio" || (video && media.soundtrack)) &&
            numeric("audioFrames", "有效 Mel 帧数", 1)}
          {media.input !== "text" && (
            <p className="ced-small-note" data-testid="omni-token-counts">
              文本 {scenario.sequence - layout.tokens} · 视觉 {layout.visualTokens} · 音频{" "}
              {layout.audioTokens} · 边界 {layout.markers} · 合计 {scenario.sequence}
            </p>
          )}
        </>
      )}
      {visual && scenario.past === 0 && (
        <p className="ced-small-note">
          网格为每个时间组的预处理 patch 数，空间合并倍率为 {config.vision.merge}。
        </p>
      )}
      {scenario.past > 0 && (
        <p className="ced-small-note">Decode 复用历史 KV，当前步骤只处理新的文本位置。</p>
      )}
      {config.speech && (
        <>
          <label className="scenario-field">
            <span>展示语音输出</span>
            <input
              type="checkbox"
              checked={media.speechFrames > 0}
              onChange={(e) => update({ speechFrames: e.target.checked ? 5 : 0 })}
            />
          </label>
          {media.speechFrames > 0 && numeric("speechFrames", "输出编码帧数", 1)}
        </>
      )}
    </div>
  );
}
