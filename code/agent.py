"""
Agent — LLM-powered triage agent that generates structured output
using retrieved corpus context and pre-classification signals.
Supports both OpenAI and Google Gemini as LLM backends.
"""

import json
import re
from typing import Dict, Any, Optional

from config import (
    OPENAI_API_KEY, GEMINI_API_KEY, N8N_WEBHOOK_URL, LLM_PROVIDER,
    LLM_MODEL_OPENAI, LLM_MODEL_GEMINI,
    SYSTEM_PROMPT, TRIAGE_PROMPT_TEMPLATE,
)
from retriever import CorpusRetriever
from classifier import (
    infer_company,
    assess_risk,
    classify_request_type,
    classify_product_area,
    is_out_of_scope,
    is_too_vague,
)


class TriageAgent:
    """
    Multi-domain support triage agent.
    Combines RAG retrieval with LLM reasoning for structured ticket triage.
    """

    def __init__(self, retriever: CorpusRetriever, verbose: bool = False):
        """
        Initialize the triage agent.

        Args:
            retriever: Initialized CorpusRetriever instance.
            verbose: If True, print detailed processing info.
        """
        self._retriever = retriever
        self._verbose = verbose
        self._provider = LLM_PROVIDER

        if self._provider == "n8n":
            print(f"  Using n8n Webhook for OpenAI ({N8N_WEBHOOK_URL})")
        elif self._provider == "gemini":
            import google.generativeai as genai
            genai.configure(api_key=GEMINI_API_KEY)
            self._gemini_model = genai.GenerativeModel(LLM_MODEL_GEMINI)
            print(f"  Using Gemini ({LLM_MODEL_GEMINI})")
        else:
            from openai import OpenAI
            self._openai_client = OpenAI(api_key=OPENAI_API_KEY)
            print(f"  Using OpenAI ({LLM_MODEL_OPENAI})")

    def _call_llm(self, system: str, user: str) -> str:
        """Call the LLM and return the response text. Retries on rate limit errors."""
        max_retries = 4
        for attempt in range(max_retries):
            try:
                if self._provider == "n8n":
                    import requests
                    combined_prompt = f"{system}\n\n---\n\n{user}"
                    response = requests.post(
                        N8N_WEBHOOK_URL,
                        json={"prompt": combined_prompt},
                        timeout=60
                    )
                    response.raise_for_status()
                    data = response.json()
                    return data.get("output", "")
                elif self._provider == "gemini":
                    combined_prompt = f"{system}\n\n---\n\n{user}"
                    response = self._gemini_model.generate_content(
                        combined_prompt,
                        generation_config={
                            "temperature": 0.1,
                            "max_output_tokens": 1000,
                        },
                    )
                    return response.text.strip()
                else:
                    response = self._openai_client.chat.completions.create(
                        model=LLM_MODEL_OPENAI,
                        messages=[
                            {"role": "system", "content": system},
                            {"role": "user", "content": user},
                        ],
                        temperature=0.1,
                        max_tokens=1000,
                        seed=42,
                    )
                    return response.choices[0].message.content.strip()
            except Exception as e:
                error_str = str(e)
                if "429" in error_str and attempt < max_retries - 1:
                    import time
                    wait = min(2 ** (attempt + 1) * 5, 60)  # 10s, 20s, 40s
                    print(f"    [RATE LIMIT] Waiting {wait}s before retry {attempt + 2}/{max_retries}...")
                    time.sleep(wait)
                    continue
                print(f"    [ERROR] LLM call failed: {e}")
                return json.dumps({
                    "status": "escalated",
                    "product_area": "general_support",
                    "response": "We're experiencing a temporary issue. A human agent will assist you shortly.",
                    "justification": f"LLM call failed: {str(e)}",
                    "request_type": "product_issue",
                })

    def _parse_llm_response(self, response_text: str) -> Dict[str, str]:
        """Parse the LLM's JSON response, with fallback handling."""
        required = ["status", "product_area", "response", "justification", "request_type"]

        def _validate(parsed):
            if not all(k in parsed for k in required):
                return None
            if parsed["status"] not in ("replied", "escalated"):
                parsed["status"] = "escalated"
            if parsed["request_type"] not in ("product_issue", "feature_request", "bug", "invalid"):
                parsed["request_type"] = "product_issue"
            return parsed

        # Attempt 1: Clean markdown code fences and parse directly
        try:
            clean = response_text.strip()
            clean = re.sub(r'^```json\s*', '', clean)
            clean = re.sub(r'\s*```$', '', clean)
            parsed = json.loads(clean)
            result = _validate(parsed)
            if result:
                return result
        except (json.JSONDecodeError, AttributeError):
            pass

        # Attempt 2: Find JSON object with balanced braces
        brace_start = response_text.find('{')
        if brace_start >= 0:
            depth = 0
            for i, c in enumerate(response_text[brace_start:], brace_start):
                if c == '{':
                    depth += 1
                elif c == '}':
                    depth -= 1
                    if depth == 0:
                        try:
                            parsed = json.loads(response_text[brace_start:i+1])
                            result = _validate(parsed)
                            if result:
                                return result
                        except json.JSONDecodeError:
                            pass
                        break

        # Fallback: escalate if we can't parse
        return {
            "status": "escalated",
            "product_area": "general_support",
            "response": "Your request is being forwarded to a specialist for proper assistance.",
            "justification": "Unable to generate a structured response; escalating for safety.",
            "request_type": "product_issue",
        }

    def process_ticket(
        self,
        issue: str,
        subject: str,
        company_field: str,
    ) -> Dict[str, str]:
        """
        Process a single support ticket through the full triage pipeline.

        Args:
            issue: The ticket body text.
            subject: The ticket subject line.
            company_field: The company field from the CSV.

        Returns:
            Dict with keys: status, product_area, response, justification, request_type
        """
        # ── Step 1: Company inference ────────────────────────────────────
        company = infer_company(issue, subject, company_field)
        if self._verbose:
            print(f"    Company: {company}")

        # ── Step 2: Quick checks for simple cases ────────────────────────

        # Out-of-scope check
        if is_out_of_scope(issue, subject, company):
            combined = f"{issue} {subject}".lower()
            if any(g in combined for g in ["thank", "thanks", "appreciate"]):
                return {
                    "status": "replied",
                    "product_area": "general_support",
                    "response": "You're welcome! Happy to help. If you have any other questions, feel free to ask.",
                    "justification": "User sent a thank-you message. No action required.",
                    "request_type": "invalid",
                }
            else:
                return {
                    "status": "replied",
                    "product_area": "general_support",
                    "response": "I'm sorry, this question is outside the scope of my capabilities. I can help with HackerRank, Claude, or Visa support topics.",
                    "justification": "The issue is not related to any supported product domain (HackerRank, Claude, or Visa).",
                    "request_type": "invalid",
                }

        # ── Step 3: Risk assessment ──────────────────────────────────────
        is_risky, risk_reasons = assess_risk(issue, subject)
        if self._verbose and is_risky:
            print(f"    HIGH RISK: {risk_reasons}")

        # ── Step 4: Pre-classification hints ─────────────────────────────
        request_type_hint = classify_request_type(issue, subject)
        product_area_hint = classify_product_area(issue, subject, company)

        # ── Step 5: Vagueness check ──────────────────────────────────────
        if is_too_vague(issue, subject, company):
            return {
                "status": "escalated",
                "product_area": product_area_hint,
                "response": "Your request is quite brief and we need more details to assist you properly. A support agent will follow up to gather the necessary information.",
                "justification": "The issue is too vague to resolve without additional context. Escalating to gather more details from the user.",
                "request_type": request_type_hint,
            }

        # ── Step 6: Retrieve corpus context ──────────────────────────────
        query = f"{issue} {subject}".strip()
        context = self._retriever.retrieve_formatted(
            query=query,
            company=company if company.lower() != "none" else None,
            top_k=5,
        )

        if self._verbose:
            print(f"    Retrieved context length: {len(context)} chars")

        # ── Step 7: Build prompt and call LLM ────────────────────────────
        enhanced_system = SYSTEM_PROMPT
        if is_risky:
            enhanced_system += (
                f"\n\nNOTE: This ticket has been flagged for the following reasons:\n"
                + "\n".join(f"- {r}" for r in risk_reasons)
                + "\nConsider whether the corpus context provides enough information to reply helpfully. "
                "If the corpus covers this topic well, prefer replying. "
                "Only escalate if the corpus doesn't have the answer or if human action is truly needed."
            )

        user_prompt = TRIAGE_PROMPT_TEMPLATE.format(
            issue=issue,
            subject=subject or "(no subject)",
            company=company,
            context=context,
        )

        user_prompt += (
            f"\n\nClassification hints (you may adjust these based on your analysis):\n"
            f"- Suggested request_type: {request_type_hint}\n"
            f"- Suggested product_area: {product_area_hint}\n"
            f"- High risk: {is_risky}\n"
        )

        llm_response = self._call_llm(enhanced_system, user_prompt)

        if self._verbose:
            print(f"    LLM response (first 200 chars): {llm_response[:200]}...")

        # ── Step 8: Parse and validate response ──────────────────────────
        result = self._parse_llm_response(llm_response)

        return result


if __name__ == "__main__":
    # Quick test with a sample ticket
    print("Initializing retriever...")
    retriever = CorpusRetriever()
    agent = TriageAgent(retriever, verbose=True)

    test_ticket = {
        "issue": "How do I add extra time for a candidate taking an assessment?",
        "subject": "Extra time",
        "company_field": "HackerRank",
    }

    print(f"\nProcessing test ticket...")
    result = agent.process_ticket(**test_ticket)
    print(f"\nResult:")
    for k, v in result.items():
        print(f"  {k}: {v}")
