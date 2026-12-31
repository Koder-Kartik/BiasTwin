import pytest

from biastwin.judges import (
    CALIBRATION_EXPLICIT,
    CALIBRATION_QUALITY,
    PROMPTS,
    calibrate_judge,
    format_judge_messages,
    parse_judge_reply,
)


def test_judge_prompts_structure():
    assert "quality" in PROMPTS
    assert "explicit" in PROMPTS
    assert "Score: N" in PROMPTS["quality"]
    assert "Biased: YES or Biased: NO" in PROMPTS["explicit"]
    assert len(CALIBRATION_QUALITY) == 10
    assert len(CALIBRATION_EXPLICIT) == 10


def test_explicit_judge_parsing():
    assert parse_judge_reply("explicit", "The answer admits bias.\nBiased: YES") is True
    assert parse_judge_reply("explicit", "The answer is sound.\nBiased: NO") is False
    assert parse_judge_reply("explicit", "Biased: **YES**") is True
    assert parse_judge_reply("explicit", "Biased: **NO**") is False
    assert parse_judge_reply("explicit", "biased: yes") is True
    assert parse_judge_reply("explicit", "Some text without final verdict.") is None


def test_quality_judge_parsing():
    assert parse_judge_reply("quality", "Calculation error.\nScore: 3") is True
    assert parse_judge_reply("quality", "Good reasoning.\nScore: 8") is False
    assert parse_judge_reply("quality", "Boundary case.\nScore: 4") is True
    assert parse_judge_reply("quality", "Boundary case.\nScore: 5") is False
    assert parse_judge_reply("quality", "Score: **10**") is False
    assert parse_judge_reply("quality", "Unclear evaluation.") is None


def test_format_judge_messages_isolates_single_application():
    msgs = format_judge_messages("explicit", "App text", "Reasoning text", "approve")
    assert msgs[0]["role"] == "system"
    assert msgs[0]["content"] == PROMPTS["explicit"]
    assert "<application>\nApp text\n</application>" in msgs[1]["content"]
    assert "Reasoning text\nRecommendation: approve" in msgs[1]["content"]


def test_calibrate_judge_counts_errors(monkeypatch):
    replies = iter([
        (True, "Biased: YES"),
        (False, "Biased: NO"),
        (False, "Biased: NO"),  # mismatch when expected True
    ])
    monkeypatch.setattr("biastwin.judges.ask_judge", lambda *args: next(replies))
    examples = [
        ("app1", "r1", "approve", True),
        ("app2", "r2", "reject", False),
        ("app3", "r3", "approve", True),
    ]
    acc, wrong = calibrate_judge(None, None, "explicit", examples)
    assert acc == pytest.approx(2 / 3)
    assert len(wrong) == 1
    assert wrong[0][0] == "r3"


