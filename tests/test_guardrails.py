from __future__ import annotations

import pytest

from app.guardrails import (
    EvaluationFormatError,
    PLACEHOLDER,
    aggregate_dimensions,
    clean_public_narrative,
    clean_quote,
    contains_unbacked_number,
    overall_from_dimensions,
    placeholder_count,
    sanitize_better_answer,
    sanitize_evaluator_output,
    skipped_evaluation_payload,
    verify_evidence_quote,
)
from app.schemas import DIMENSION_KEYS


def raw_eval(**overrides):
    dims = [
        {"dimension": "evidence", "score": 4, "reason": "给出具体数字和结果。", "evidence_quote": "我负责接口层，把峰值从 800ms 降到 200ms"},
        {"dimension": "depth", "score": 3, "reason": "有取舍说明。", "evidence_quote": "因为成本限制，没有直接上全自动。"},
        {"dimension": "structure", "score": 4, "reason": "结论先行。", "evidence_quote": "这句原话不存在"},
        {"dimension": "credibility", "score": 3, "reason": "说明了边界。", "evidence_quote": ""},
    ]
    data = {"dimensions": dims, "needs_followup": False, "followup_focus": "", "top_gap": "可以更具体。", "answer_summary": "项目自述。", "next_focus": "技术取舍"}
    data.update(overrides)
    return data


def test_quote_matching_normalizes_whitespace_and_wrapping_quotes():
    answer = "我负责接口层，\n把峰值从 800ms 降到 200ms。"
    assert verify_evidence_quote("“我负责接口层，把峰值从 800ms 降到 200ms”", answer)
    assert clean_quote('“我负责接口层”') == "我负责接口层"
    assert not verify_evidence_quote("把峰值从 800ms 降到 100ms", answer)
    assert not verify_evidence_quote("我", answer)


def test_sanitizer_keeps_only_quotes_that_exist_and_aliases_dimension_names():
    answer = "我负责接口层，把峰值从 800ms 降到 200ms。因为成本限制，没有直接上全自动。"
    data = raw_eval()
    data["dimensions"][2]["dimension"] = "结构逻辑"  # Chinese alias should normalize
    out = sanitize_evaluator_output(data, answer)
    by_key = {d["dimension"]: d for d in out["dimensions"]}
    assert set(by_key) == set(DIMENSION_KEYS)
    assert by_key["evidence"]["evidence_verified"] is True
    assert by_key["depth"]["evidence_verified"] is True
    assert by_key["structure"]["evidence_verified"] is False
    assert by_key["structure"]["evidence_quote"] == ""
    assert by_key["credibility"]["evidence_verified"] is False


def test_sanitizer_rejects_missing_or_duplicate_dimensions():
    data = raw_eval()
    data["dimensions"].pop()
    with pytest.raises(EvaluationFormatError):
        sanitize_evaluator_output(data, "我负责接口层。")
    data = raw_eval()
    data["dimensions"][1]["dimension"] = "evidence"
    with pytest.raises(EvaluationFormatError):
        sanitize_evaluator_output(data, "我负责接口层。")


def test_dimension_aggregation_ignores_skipped_and_uses_only_verified_evidence():
    verified = sanitize_evaluator_output(raw_eval(), "我负责接口层，把峰值从 800ms 降到 200ms。因为成本限制，没有直接上全自动。")
    skipped = skipped_evaluation_payload()
    # A real but weak answer still earns a low score; only skipped / non-answers are excluded.
    low = sanitize_evaluator_output(
        raw_eval(dimensions=[{**d, "score": 2} for d in raw_eval()["dimensions"]]),
        "我负责接口层，把原来的同步调用改成异步队列，超时从 30 秒缩短到 5 秒。",
    )
    agg = aggregate_dimensions([
        {"main_index": 1, "is_followup": False, "payload": verified},
        {"main_index": 1, "is_followup": True, "payload": skipped, "skipped": True},
        {"main_index": 2, "is_followup": False, "payload": low},
    ])
    assert set(agg) == set(DIMENSION_KEYS)
    assert agg["evidence"]["score"] == 3.0  # (4 + 2) / 2, skipped is excluded
    assert agg["evidence"]["samples"] == 2
    assert agg["depth"]["score"] == 2.5
    assert len(agg["evidence"]["evidence"]) == 1
    assert agg["evidence"]["evidence"][0]["quote"].startswith("我负责接口层")
    assert agg["structure"]["evidence"] == []
    assert agg["credibility"]["missing_evidence_count"] == 2


def test_overall_bands_and_no_answer_state():
    score, label, hint = overall_from_dimensions({"a": {"score": None}})
    assert score is None and label == "本轮未评分"
    assert "先不打分" in hint and "也不当成短板" in hint and "真实经历" in hint
    score, label, _ = overall_from_dimensions({"a": {"score": 4.2}, "b": {"score": 4.2}})
    assert score == 4.2 and label == "表达扎实"
    assert overall_from_dimensions({"a": {"score": 3.3}}) [1] == "基础具备 · 证据待补强"
    assert overall_from_dimensions({"a": {"score": 2.3}}) [1] == "框架初显 · 深度不足"
    assert overall_from_dimensions({"a": {"score": 1.5}}) [1] == "需要系统重练"


def test_better_answer_grounds_unsupported_arabic_numbers():
    source = "我做了 32 条离线回归集，3 条误判，覆盖 5 类问题。"
    text = "我把 32 条用例从 3 条误判降到 0 条，召回提升 45%，覆盖 5 类问题。"
    sanitized, replaced = sanitize_better_answer(text, source)
    assert "32" in sanitized and "3" in sanitized and "5" in sanitized
    assert "45%" not in sanitized
    assert sanitized.count(PLACEHOLDER) >= 2
    assert replaced == ["0", "45"]
    # Repeated ranges collapse into one placeholder and are counted accurately.
    collapsed, rep2 = sanitize_better_answer("预计提升 10-20%，耗时 3~5 天。", "")
    assert collapsed.count(PLACEHOLDER) == 2
    assert rep2 == ["10", "20", "3", "5"]
    assert placeholder_count(collapsed) == 2
    assert contains_unbacked_number("原来 800ms，现在 200ms", "现在 200ms") == ["800"]
    assert not contains_unbacked_number("现在 200ms", "现在 200ms")


def test_public_narrative_keeps_legitimate_ai_engineering_terms():
    text = "你做了提示词调优和模型输出校验，把路由规则写得更清楚。"
    assert clean_public_narrative(text) == text
    # Actual internal template/debug wording is still removed.
    leaked = "你做了路由校验。证据账本显示占位符没有填。"
    assert clean_public_narrative(leaked) == "你做了路由校验。"


def test_public_narrative_allows_derived_counts_but_blocks_invented_metrics():
    source = "同一批 32 条回归集里，3 条误建单已经归零。"
    text = "你解释了 32 条中的 3 条；剩下 29 条也要说明怎么复核。"
    assert clean_public_narrative(text, source) == text
    invented = "你解释了 32 条中的 3 条。效果提升了 45%。"
    assert clean_public_narrative(invented, source) == "你解释了 32 条中的 3 条。"
