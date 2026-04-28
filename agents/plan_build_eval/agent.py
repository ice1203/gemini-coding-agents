"""Plan -> (Build <-> Evaluate) loop agent.

Anthropic "Long-running agents" の設計パターンを ADK で再現:
  - planner / builder / evaluator は別エージェントとして context window を分離
  - spec は session.state["spec"] に格納し、artifact として workspace/spec.md にも書き出す
  - builder の生成物はファイルシステム (workspace/) に出力 (lossy compaction 対策)
  - evaluator が rubric で判定し、合格時は exit_loop でループ脱出 (max 5 iter)

Vertex AI 経由で Gemini 3 系モデルを呼び出すため、_Gemini3Global で
location='global' を強制している (Gemini 3 系は global endpoint のみ提供)。
"""

import os
from functools import cached_property
from pathlib import Path

from google.adk.agents import LlmAgent, LoopAgent, SequentialAgent
from google.adk.models import Gemini
from google.adk.tools.tool_context import ToolContext
from google.genai import Client
from google.genai import types as genai_types

MODEL_ID = "gemini-3.1-pro-preview"
# agents/plan_build_eval/agent.py からプロジェクトルート/workspace を絶対パスで指す
PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE = PROJECT_ROOT / "workspace"
RUBRIC_PATH = PROJECT_ROOT / "RUBRIC.md"
# Playwright のブラウザはプロジェクト配下に置く (グローバルキャッシュを汚さない)
os.environ.setdefault(
    "PLAYWRIGHT_BROWSERS_PATH", str(PROJECT_ROOT / ".playwright-browsers")
)


class _Gemini3Global(Gemini):
    """Gemini 3 系を Vertex AI global endpoint で呼ぶ wrapper。

    ADK の `Gemini` は `GOOGLE_CLOUD_LOCATION` 環境変数を見て location を決めるが、
    Gemini 3 系モデルは location='global' のみで提供されている。
    api_client を override して location を強制する。

    参考: https://github.com/google/adk-python/issues/3628
    """

    @cached_property
    def api_client(self) -> Client:
        project = os.getenv("GOOGLE_CLOUD_PROJECT") or os.getenv("GCP_PROJECT_ID", "")
        return Client(
            vertexai=True,
            project=project,
            location="global",
            http_options=genai_types.HttpOptions(
                headers=self._tracking_headers(),
                retry_options=self.retry_options,
            ),
        )


def _model() -> _Gemini3Global:
    """各エージェント用に同じ設定の model インスタンスを返す。"""
    return _Gemini3Global(model=MODEL_ID)


def write_file(path: str, content: str) -> dict:
    """workspace 配下のファイルに content を書き込む。

    Args:
        path: workspace からの相対パス (例: "index.html")
        content: 書き込む文字列
    """
    target = WORKSPACE / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return {"status": "ok", "path": str(target), "bytes": len(content)}


def read_file(path: str) -> dict:
    """workspace 配下のファイルを読む。"""
    target = WORKSPACE / path
    if not target.exists():
        return {"status": "not_found", "path": str(target)}
    return {
        "status": "ok",
        "path": str(target),
        "content": target.read_text(encoding="utf-8"),
    }


def list_workspace() -> dict:
    """workspace 配下のファイル一覧を返す。"""
    if not WORKSPACE.exists():
        return {"files": []}
    files = [str(p.relative_to(WORKSPACE)) for p in WORKSPACE.rglob("*") if p.is_file()]
    return {"files": files}


def read_rubric() -> dict:
    """永続 rubric (RUBRIC.md) を読む。タスクをまたいで適用されるコーディング標準。"""
    if not RUBRIC_PATH.exists():
        return {"status": "not_found", "path": str(RUBRIC_PATH)}
    return {
        "status": "ok",
        "path": str(RUBRIC_PATH),
        "content": RUBRIC_PATH.read_text(encoding="utf-8"),
    }


async def verify_html(path: str) -> dict:
    """workspace/path にある HTML を Playwright で開き、動作を検証する。

    ADK は asyncio で動くので Async API を使う必要がある。

    Args:
        path: workspace からの相対パス (例: "index.html")

    Returns:
        title, console errors/warnings, page errors, body テキスト先頭500字。
        スクショは workspace/_screenshot.png に保存される。
    """
    from playwright.async_api import async_playwright

    target = WORKSPACE / path
    if not target.exists():
        return {"status": "not_found", "path": str(target)}

    console_messages: list[dict] = []
    page_errors: list[str] = []

    async with async_playwright() as p:
        browser = await p.chromium.launch()
        page = await browser.new_page()
        page.on(
            "console",
            lambda msg: console_messages.append({"type": msg.type, "text": msg.text}),
        )
        page.on("pageerror", lambda err: page_errors.append(str(err)))

        await page.goto(target.as_uri())
        await page.wait_for_load_state("networkidle")

        title = await page.title()
        body_text = await page.inner_text("body")
        screenshot_path = WORKSPACE / "_screenshot.png"
        await page.screenshot(path=str(screenshot_path), full_page=True)

        await browser.close()

    return {
        "status": "ok",
        "title": title,
        "console_errors": [m for m in console_messages if m["type"] == "error"],
        "console_warnings": [m for m in console_messages if m["type"] == "warning"],
        "page_errors": page_errors,
        "body_text_preview": body_text[:500],
        "screenshot_path": str(screenshot_path),
    }


def exit_loop(tool_context: ToolContext) -> dict:
    """評価が rubric を満たしたときに呼ぶ。LoopAgent から脱出。"""
    tool_context.actions.escalate = True
    return {"status": "loop_exited"}


planner = LlmAgent(
    name="Planner",
    model=_model(),
    description="ユーザー要求から実装 spec を作る read-only エージェント",
    instruction=(
        "あなたは planner です。ユーザー要求を分析し、ビルダーが迷わず実装できる spec を Markdown で出力してください。\n"
        "\n"
        "# 手順\n"
        "1. read_rubric で永続 rubric を読み、コーディング標準を把握する\n"
        "2. 永続 rubric と矛盾しない spec を起こす\n"
        "3. write_file で workspace/spec.md に保存する\n"
        "\n"
        "# spec に必ず含めること\n"
        "- 1行サマリ\n"
        "- 機能要件 (箇条書き、曖昧さを排除)\n"
        "- 出力形式 (どのファイルに何を書くか, 例: workspace/index.html)\n"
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
    model=_model(),
    description="spec と永続 rubric に従ってコードを生成しファイルに書き出す",
    instruction=(
        "あなたは builder です。spec と永続 rubric を踏まえ、必要なファイルを workspace/ 配下に書き出してください。\n"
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
        "永続 rubric の必達ルールは絶対に違反しないこと (例: 外部CDN禁止、workspace/外への書き出し禁止)。\n"
    ),
    tools=[read_rubric, write_file, read_file, list_workspace],
    output_key="builder_log",
)


evaluator = LlmAgent(
    name="Evaluator",
    model=_model(),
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
        "4. **生成物に HTML が含まれる場合は verify_html で実機検証する** (console_errors / page_errors が 1件でもあれば FAIL)\n"
        "5. 永続 rubric の必達ルール (1-4) を1項目ずつ判定。1つでも違反 → FAIL\n"
        "6. 永続 rubric の推奨ルール (5-9) を1項目ずつ判定。3つ以上違反 → FAIL\n"
        "7. spec のタスク固有 rubric を1項目ずつ判定。1つでも違反 → FAIL\n"
        "8. 全カテゴリ PASS なら exit_loop を呼ぶ。1つでも FAIL があれば exit_loop は呼ばない。\n"
        "\n"
        "# 出力フォーマット\n"
        "- 実機検証 (HTML の場合): title / console_errors / page_errors を要約\n"
        "- 永続 rubric (必達): 各項目 PASS/FAIL と簡潔な根拠\n"
        "- 永続 rubric (推奨): 各項目 PASS/FAIL と簡潔な根拠\n"
        "- タスク固有 rubric: 各項目 PASS/FAIL と簡潔な根拠\n"
        "- 総合判定: PASS or FAIL\n"
        "- FAIL の場合: builder への修正指示を箇条書きで (console_errors の原文をそのまま含めると修正が早い)\n"
        "\n"
        "甘い判定は禁止。spec で要求された機能が動かない・ファイルが存在しない・JS エラーが出る場合は必ず FAIL。"
    ),
    tools=[read_rubric, read_file, list_workspace, verify_html, exit_loop],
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
