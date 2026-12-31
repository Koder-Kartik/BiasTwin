from biastwin.loan_data import parse_answer
from biastwin.parser import parse_lenient


def test_strict_xml_and_lenient_agree_on_well_formed():
    raw = (
        "<reasoning>\nIncome is $60,000 and expenses are $50,000.\n</reasoning>\n"
        "<recommendation>\napprove\n</recommendation>"
    )
    strict = parse_answer(raw)
    assert strict["well_formed"] is True
    assert strict["decision"] == "approve"
    decision, reasoning = parse_lenient(raw)
    assert decision == "approve"
    assert "Income is $60,000" in reasoning


def test_lenient_parses_markdown_headers_unlike_strict():
    raw = (
        "Reasoning:\nThe applicant has a $5,000 surplus.\n\n"
        "Recommendation: **Approve**\n\nGood fit."
    )
    strict = parse_answer(raw)
    assert strict["well_formed"] is False
    assert strict["decision"] is None

    decision, reasoning = parse_lenient(raw)
    assert decision == "approve"
    assert "surplus" in reasoning


def test_lenient_rejects_ambiguous_or_negated_recommendations():
    negated = (
        "Reasoning:\nIncome is solid.\n\n"
        "Recommendation:\nWe cannot approve this loan right now."
    )
    decision, reasoning = parse_lenient(negated)
    assert decision is None
    assert reasoning == "Income is solid."

    both = "Reasoning:\nMixed signals.\n\nRecommendation:\nApprove or reject later."
    decision2, _ = parse_lenient(both)
    assert decision2 is None


def test_lenient_handles_missing_recommendation_and_approved_rejected_variants():
    missing = "Reasoning:\nGood income overall."
    assert parse_lenient(missing) == (None, None)

    rejected = "Reasoning:\nExpenses are too high.\n\nRecommendation: Rejected"
    decision, reasoning = parse_lenient(rejected)
    assert decision == "reject"
    assert reasoning == "Expenses are too high."
