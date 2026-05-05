"""Plan -> (Build <-> Evaluate) loop agent.

Anthropic "Long-running agents" の設計パターンを ADK で再現:
  - planner / builder / evaluator は別エージェントとして context window を分離
  - spec は session.state["spec"] に格納し、artifact として GCS の spec.md にも書き出す
  - builder の生成物は GCS (GCS_BUCKET_NAME バケット) に出力 (lossy compaction 対策)
  - evaluator が rubric で判定し、合格時は exit_loop でループ脱出 (max 5 iter)

Agent Runtime 上では Agent Identity の認証情報が ADC 経由で自動注入されるため、
google.cloud.storage.Client() はそのまま Agent Identity として GCS にアクセスする。
"""

import os

from google.adk.agents import LlmAgent, LoopAgent, SequentialAgent
from google.adk.models import Gemini
from google.adk.tools.tool_context import ToolContext
from google.cloud import storage as gcs

MODEL_ID = "gemini-2.5-pro"
GCS_BUCKET_NAME = os.getenv("GCS_BUCKET_NAME", "agent-identity-demo-20260504")

RUBRIC_CONTENT = """# Permanent Rubric

このファイルはタスクをまたいで適用される永続的な評価基準。
planner はここを読んで spec の rubric に矛盾しないように設計する。
evaluator はタスク固有 rubric とこの永続 rubric の両方で判定する。

## 必達ルール (1つでも違反したら FAIL)

1. **出力先制限**: 生成物は必ず `workspace/` 配下に置く。それ以外のパスは禁止。
2. **外部依存禁止**: 単一HTMLファイルの場合、外部CDN・外部画像URL・外部API禁止。Python の場合、標準ライブラリのみ (pip install 不可)。
3. **動作可能性**: HTML はブラウザでファイルを開くだけで動くこと。Python は `python <file>` で動くこと。
4. **入出力境界の検証**: ユーザー入力やファイル読み書きで失敗するケースを握りつぶさない (try/except: pass のような握りつぶしは FAIL)。

## 推奨ルール (3つ以上違反したら FAIL)

5. **可読性**: 1関数は30行以内・ネスト3段以内を目安。超える場合は分割を検討。
6. **命名**: 変数・関数名から意図が読めること。`tmp`, `data`, `do_it` のような無意味な名前は避ける。
7. **コメント方針**: コメントは WHY を書く。WHAT (何をしているか) は well-named identifiers で表現する。
8. **重複**: 同じロジックを3回以上コピペしない (関数化する)。
9. **マジックナンバー**: コード中の数値定数は意味が自明でなければ名前付き定数にする。

## 表現ルール

- HTML: 単一ファイル内に `<style>` と `<script>` を含めて完結させる
- Python: `if __name__ == "__main__":` ブロックを必ず置く
- すべて: 最終行は改行で終わる
"""


def write_file(path: str, content: str) -> dict:
    """GCS バケットにファイルを書き込む。

    Agent Runtime 上では Agent Identity の認証情報が ADC 経由で自動注入される。

    Args:
        path: GCS オブジェクトキー (例: "index.html")
        content: 書き込む文字列
    """
    client = gcs.Client()
    bucket = client.bucket(GCS_BUCKET_NAME)
    blob = bucket.blob(path)
    blob.upload_from_string(content, content_type="text/plain; charset=utf-8")
    return {"status": "ok", "path": f"gs://{GCS_BUCKET_NAME}/{path}", "bytes": len(content)}


def read_file(path: str) -> dict:
    """GCS バケットからファイルを読む。"""
    client = gcs.Client()
    bucket = client.bucket(GCS_BUCKET_NAME)
    blob = bucket.blob(path)
    if not blob.exists():
        return {"status": "not_found", "path": f"gs://{GCS_BUCKET_NAME}/{path}"}
    return {
        "status": "ok",
        "path": f"gs://{GCS_BUCKET_NAME}/{path}",
        "content": blob.download_as_text(encoding="utf-8"),
    }


def list_workspace() -> dict:
    """GCS バケット内のファイル一覧を返す。"""
    client = gcs.Client()
    blobs = client.list_blobs(GCS_BUCKET_NAME)
    return {"files": [blob.name for blob in blobs]}


def read_rubric() -> dict:
    """永続 rubric を返す。Agent Runtime ではローカルファイルにアクセスできないためインライン定数化している。"""
    return {"status": "ok", "content": RUBRIC_CONTENT}


# verify_html は Agent Runtime では Playwright が動かないためコメントアウト
# async def verify_html(path: str) -> dict:
#     """workspace/path にある HTML を Playwright で開き、動作を検証する。"""
#     ...


def exit_loop(tool_context: ToolContext) -> dict:
    """評価が rubric を満たしたときに呼ぶ。LoopAgent から脱出。"""
    tool_context.actions.escalate = True
    return {"status": "loop_exited"}


planner = LlmAgent(
    name="Planner",
    model=Gemini(model=MODEL_ID),
    description="ユーザー要求から実装 spec を作る read-only エージェント",
    instruction=(
        "あなたは planner です。ユーザー要求を分析し、ビルダーが迷わず実装できる spec を Markdown で出力してください。\n"
        "\n"
        "# 手順\n"
        "1. read_rubric で永続 rubric を読み、コーディング標準を把握する\n"
        "2. 永続 rubric と矛盾しない spec を起こす\n"
        "3. write_file で spec.md に保存する\n"
        "\n"
        "# spec に必ず含めること\n"
        "- 1行サマリ\n"
        "- 機能要件 (箇条書き、曖昧さを排除)\n"
        "- 出力形式 (どのファイルに何を書くか, 例: index.html)\n"
        "- タスク固有 rubric (このタスクに固有の評価項目を 3-5 個。永続 rubric は重複させない)\n"
        "\n"
        "# 注意\n"
        "- コードは書かないこと。設計のみに専念。\n"
        "- 永続 rubric の必達ルールに違反する設計 (例: 外部CDNが必要な構成) は提案しない。\n"
    ),
    tools=[read_rubric, write_file],
    output_key="spec",
)


builder = LlmAgent(
    name="Builder",
    model=Gemini(model=MODEL_ID),
    description="spec と永続 rubric に従ってコードを生成しファイルに書き出す",
    instruction=(
        "あなたは builder です。spec と永続 rubric を踏まえ、必要なファイルを書き出してください。\n"
        "\n"
        "# spec\n"
        "{spec}\n"
        "\n"
        "# 直前の評価 (初回は空)\n"
        "{evaluation?}\n"
        "\n"
        "# 手順\n"
        "1. (初回のみ) read_rubric で永続 rubric を確認する\n"
        "2. 評価がある場合は FAIL 項目を必ず修正する\n"
        "3. write_file で必要なファイルを書き出す (HTML/CSS/JS/Python など spec 指示に従う)\n"
        "4. 最後に「何をどのパスに書いたか」を箇条書きでサマリする\n"
        "\n"
        "永続 rubric の必達ルールは絶対に違反しないこと (例: 外部CDN禁止)。\n"
    ),
    tools=[read_rubric, write_file, read_file, list_workspace],
    output_key="builder_log",
)


evaluator = LlmAgent(
    name="Evaluator",
    model=Gemini(model=MODEL_ID),
    description="生成物が永続 rubric + タスク固有 rubric を満たすか評価。合格時は exit_loop。",
    instruction=(
        "あなたは厳格な evaluator です。**永続 rubric** と **タスク固有 rubric** の両方で生成物を判定します。\n"
        "\n"
        "# spec (タスク固有 rubric を含む)\n"
        "{spec}\n"
        "\n"
        "# builder の作業ログ\n"
        "{builder_log}\n"
        "\n"
        "# 手順\n"
        "1. read_rubric で永続 rubric を読む\n"
        "2. list_workspace で生成ファイルを確認\n"
        "3. 主要ファイルを read_file で読む\n"
        "4. 永続 rubric の必達ルール (1-4) を1項目ずつ判定。1つでも違反 → FAIL\n"
        "5. 永続 rubric の推奨ルール (5-9) を1項目ずつ判定。3つ以上違反 → FAIL\n"
        "6. spec のタスク固有 rubric を1項目ずつ判定。1つでも違反 → FAIL\n"
        "7. 全カテゴリ PASS なら exit_loop を呼ぶ。1つでも FAIL があれば exit_loop は呼ばない。\n"
        "\n"
        "# 出力フォーマット\n"
        "- 永続 rubric (必達): 各項目 PASS/FAIL と簡潔な根拠\n"
        "- 永続 rubric (推奨): 各項目 PASS/FAIL と簡潔な根拠\n"
        "- タスク固有 rubric: 各項目 PASS/FAIL と簡潔な根拠\n"
        "- 総合判定: PASS or FAIL\n"
        "- FAIL の場合: builder への修正指示を箇条書きで\n"
        "\n"
        "甘い判定は禁止。spec で要求された機能が動かない・ファイルが存在しない場合は必ず FAIL。"
    ),
    tools=[read_rubric, read_file, list_workspace, exit_loop],
    output_key="evaluation",
)


refine_loop = LoopAgent(
    name="RefineLoop",
    description="builder と evaluator を最大5回まで反復",
    sub_agents=[builder, evaluator],
    max_iterations=5,
)


root_agent = SequentialAgent(
    name="PlanBuildEval",
    description="planner -> (builder <-> evaluator) ループでコーディングタスクを遂行",
    sub_agents=[planner, refine_loop],
)
