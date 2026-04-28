# plan-build-eval (ADK demo)

Anthropic "Long-running agents: Lessons from the enterprise frontier" の設計パターンを
Google ADK (Agent Development Kit) で再現したコーディングエージェントのデモ。

## 構成

```
ユーザー要求
   |
   v
Planner (read-only, spec 作成)
   |
   v
[ Builder -> Evaluator ] x N (max 5)  -- LoopAgent
   |
   v
完成
```

- `planner`: spec.md を起こすだけ。コードは書かない (uncorrelated context window)
- `builder`: workspace/ にファイルを書く (artifact = 外部ストレージで lossy compaction 回避)
- `evaluator`: rubric で判定。合格時のみ `exit_loop` でループ脱出

## セットアップ

Vertex AI 経由で `gemini-3.1-pro-preview` を呼び出す。認証は ADC (Application Default Credentials)。

```bash
# 1. ADC ログイン (まだなら)
gcloud auth application-default login
gcloud config set project YOUR_GCP_PROJECT_ID

# 2. 依存と環境変数
uv sync
# evaluator が HTML を実機検証するための Chromium をプロジェクト配下にインストール
PLAYWRIGHT_BROWSERS_PATH=./.playwright-browsers uv run playwright install chromium
cp agents/plan_build_eval/.env.example agents/plan_build_eval/.env
# .env の GOOGLE_CLOUD_PROJECT を編集

# 3. Web UI 起動
uv run adk web agents/
# http://127.0.0.1:8000 -> 左上ドロップダウンで plan_build_eval を選択
```

> Gemini 3 系は Vertex AI の `location=global` でのみ提供されている。
> コード側で `_Gemini3Global` wrapper が location を強制するため、`.env` の
> `GOOGLE_CLOUD_LOCATION` は実質使われないが互換用に残してある。
>
> 検証済み: `gemini-3.1-pro-preview`, `gemini-3-flash-preview` が global endpoint で利用可。
> 他にモデルを変えたいときは `agent.py` の `MODEL_ID` を編集する。

## デモプロンプト例

```
単一HTMLファイルで動く三目並べを作って。
人 vs CPU で、CPU はランダム、勝敗判定とリセットボタン付き。
```

## ファイル

- `agents/plan_build_eval/agent.py`: エージェント定義 (planner / builder / evaluator)
- `workspace/`: 生成物の出力先

## Anthropic 設計パターンとの対応

| Anthropic | ADK 実装 |
| --- | --- |
| callable_agents | sub_agents |
| uncorrelated context window | 別 LlmAgent として定義 |
| 外部 artifact (features.json) | workspace/spec.md, workspace/<生成物> |
| Long-running execution | LoopAgent (max_iterations + escalate) |
