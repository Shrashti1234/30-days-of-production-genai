from typing import Literal
from pydantic import BaseModel, Field, ValidationError


class BugTriageReport(BaseModel):
    severity: Literal["low", "medium", "high", "critical"]
    component: str = Field(..., min_length=2, description="Affected system module")
    summary: str = Field(..., max_length=120)
    confidence: float = Field(..., ge=0.0, le=1.0)


def parse_llm_response(raw_json: str):
    try:
        report = BugTriageReport.model_validate_json(raw_json)
        print("VALID OUTPUT ->", report.model_dump())
    except ValidationError as e:
        print("VALIDATION FAILED -> Catch & Trigger Retry:")
        for err in e.errors():
            print(f"  Field '{err['loc'][0]}': {err['msg']}")


if __name__ == "__main__":
    # 1. Clean JSON returned by an LLM
    good_llm_output = '''
    {
        "severity": "high",
        "component": "auth-service",
        "summary": "JWT refresh endpoint returns 500 on expired tokens.",
        "confidence": 0.94
    }
    '''

    # 2. Hallucinated / invalid JSON returned by an LLM
    bad_llm_output = '''
    {
        "severity": "super_urgent",
        "component": "a",
        "summary": "Database connection pool exhausted.",
        "confidence": 1.85
    }
    '''

    print("--- Test 1: Valid LLM JSON ---")
    parse_llm_response(good_llm_output)

    print("\n--- Test 2: Hallucinated LLM JSON ---")
    parse_llm_response(bad_llm_output)