"""Groq service with safe, deterministic offline behavior."""
from __future__ import annotations

import os
from dataclasses import dataclass

import pandas as pd
from dotenv import load_dotenv

from utils.analytics import dataset_context, deterministic_insights, grouped_metrics, promotion_summary
from utils.prompts import assistant_prompt, campaign_prompt, persona_prompt, report_prompt


load_dotenv()


@dataclass
class LLMResult:
    text: str
    used_llm: bool


def is_configured() -> bool:
    return bool(os.getenv("GROQ_API_KEY"))


def _invoke(prompt: str) -> str:
    from langchain_groq import ChatGroq
    model = ChatGroq(
        api_key=os.environ["GROQ_API_KEY"],
        model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
        temperature=0.1,
        max_retries=2,
    )
    response = model.invoke(prompt)
    return str(response.content)


def _safe_invoke(prompt: str, fallback: str) -> LLMResult:
    if not is_configured():
        return LLMResult(fallback, False)
    try:
        return LLMResult(_invoke(prompt), True)
    except Exception as exc:
        return LLMResult(f"{fallback}\n\n_LLM unavailable: {type(exc).__name__}. Showing grounded offline analysis._", False)


def answer_question(data: pd.DataFrame, question: str) -> LLMResult:
    insights = deterministic_insights(data)
    promo = promotion_summary(data)
    fallback = "### Grounded analysis\n\n" + "\n".join(f"- {item}" for item in insights + promo["recommendations"][:2])
    fallback += "\n\nThis offline summary is computed from the active filtered data. Add `GROQ_API_KEY` for a question-specific narrative."
    return _safe_invoke(assistant_prompt(dataset_context(data), question), fallback)


def generate_campaign(data: pd.DataFrame, inputs: dict[str, object]) -> LLMResult:
    category = str(inputs["category"])
    segment = str(inputs["segment"])
    season = str(inputs["season"])
    discount = float(inputs["discount"])
    goal = str(inputs["goal"])
    subset = data[(data["category"] == category) & (data["season"] == season)]
    audience = len(subset)
    cta = "Explore the collection"
    fallback = f"""## Campaign Name
{season} {category} Momentum

## Target Audience
{segment}; the current category/season combination contains {audience:,} records in the active data.

## Email Subject
Your {season.lower()} {category.lower()} edit is here

## Marketing Email
Meet the {category.lower()} picks selected for this {season.lower()}. Shop the collection and find your next favorite. {f'Use the limited {discount:.0f}% offer at checkout.' if discount else 'Members receive early access—no blanket discount required.'}

## Instagram Caption
Fresh {season.lower()} energy, curated in {category.lower()}. Tap to explore. #CustomerFirst #SeasonalStyle

## LinkedIn Post
Our {season} {category} campaign focuses on relevance and measurable customer value. We will evaluate it against a holdout group using {goal.lower()} as the primary objective.

## Call-to-Action
{cta}

## Recommended Discount
{discount:.0f}% as a controlled test; compare incremental conversion and contribution margin with a no-offer holdout.

## Expected Business Impact
Expected directional improvement in {goal.lower()}. Measure conversion, average order value, revenue per recipient, and incremental margin; the dataset does not support a causal numeric forecast.
"""
    return _safe_invoke(campaign_prompt(dataset_context(data), inputs), fallback)


def generate_persona(data: pd.DataFrame, segment_name: str, segment_data: pd.DataFrame) -> LLMResult:
    mode = lambda col: segment_data[col].mode().iat[0] if not segment_data[col].mode().empty else "Unknown"
    evidence = {
        "segment": segment_name,
        "customers": len(segment_data),
        "average_age": round(float(segment_data["age"].mean()), 1),
        "average_purchase": round(float(segment_data["purchase_amount"].mean()), 2),
        "average_previous_purchases": round(float(segment_data["previous_purchases"].mean()), 1),
        "top_category": mode("category"),
        "top_payment_method": mode("payment_method"),
        "top_frequency": mode("purchase_frequency"),
        "discount_share_pct": round(float(segment_data["discount_applied"].str.lower().eq("yes").mean() * 100), 1),
    }
    fallback = f"""## Persona Name
The {segment_name.rstrip('s')}

## Evidence-Based Profile
This aggregate group contains {evidence['customers']:,} customers, with average age {evidence['average_age']:.1f}, average order value ${evidence['average_purchase']:,.2f}, and {evidence['average_previous_purchases']:.1f} previous purchases. Its most common category is {evidence['top_category']} and most common purchase frequency is {evidence['top_frequency']}. These are segment-level patterns, not claims about every member.

## Motivations
Relevant {evidence['top_category']} choices, convenience, and recognition based on observed behavior.

## Barriers
Irrelevant messaging and offers that do not match the segment's demonstrated value or price response.

## Message Strategy
Lead with relevance and customer value; personalize by category and frequency.

## Channels
Prioritize channels linked to known consent and test delivery timing; channel preference is not present in the dataset.

## Offer Strategy
Discount usage is {evidence['discount_share_pct']:.1f}%. Use controlled offers where price response is high and non-discount benefits where it is low.
"""
    return _safe_invoke(persona_prompt(dataset_context(data), str(evidence)), fallback)


def polish_report(data: pd.DataFrame, base: str) -> LLMResult:
    return _safe_invoke(report_prompt(dataset_context(data), base), base)

