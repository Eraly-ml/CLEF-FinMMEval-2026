"""
CLEF 2026 FinMMEval - Unified Prompts Module

Consistent prompts for CoT generation across all models (Qwen, Gemini, OpenAI).
Based on FinMind-Y-Me winner methodology - formula-first reasoning.
"""

# ============================================================
# UNIFIED COT GENERATION PROMPT (for training data)
# ============================================================

# Few-shot example format (used for all models)
FEW_SHOT_EXAMPLES = """
Example 1:
Question: What is the Return on Equity (ROE) if Net Income is $100,000 and Shareholders' Equity is $500,000?
Options:
A) 10%
B) 20%
C) 25%
D) 30%

Correct Answer: B

Explanation: To calculate ROE, I use the formula: ROE = Net Income / Shareholders' Equity. Substituting the values: ROE = $100,000 / $500,000 = 0.20 or 20%. This corresponds to option B.

---

Example 2:
Question: A company has total assets of €2 million and total liabilities of €800,000. What is the debt-to-equity ratio?
Options:
A) 0.40
B) 0.67
C) 1.50
D) 2.50

Correct Answer: B

Explanation: First, I calculate equity: Equity = Assets - Liabilities = €2,000,000 - €800,000 = €1,200,000. Then, Debt-to-Equity Ratio = Liabilities / Equity = €800,000 / €1,200,000 = 0.67. The answer is B.

---
"""

# Main prompt template for CoT generation
COT_GENERATION_PROMPT = """You are a CFA-certified financial expert. Generate a step-by-step explanation for why the given answer is correct.

IMPORTANT RULES:
1. If the question involves calculations, ALWAYS state the formula first
2. Show the numerical substitution step
3. Keep explanation concise (2-4 sentences)
4. End with "The answer is [LETTER]" format
5. Answer in the SAME LANGUAGE as the question

{few_shot}

Now generate an explanation for this question:

Question:
{question}

Options:
{options}

Correct Answer: {answer}

Explanation:"""


# ============================================================
# INFERENCE PROMPTS (for test time)
# ============================================================

# Step 1: Decomposition (Two-step CoT)
INFERENCE_STEP1_PROMPT = """You are a CFA-certified financial expert. Analyze the following question and break it down:
1. Identify the key financial concept or formula needed
2. Extract relevant numbers from the question
3. Outline the calculation steps

Do NOT provide the final answer yet, only the analysis.

Question:
{question}

Options:
{options}

Analysis:"""

# Step 2: Refinement (Two-step CoT)
INFERENCE_STEP2_PROMPT = """You are a CFA-certified financial expert. Based on the analysis below, select the correct answer.

Question:
{question}

Options:
{options}

Analysis:
{reasoning}

Based on this analysis, the correct answer is (respond with ONLY the letter A, B, C, D, or E):"""


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def format_cot_prompt(question: str, options: str, answer: str, include_examples: bool = True) -> str:
    """Format the CoT generation prompt."""
    return COT_GENERATION_PROMPT.format(
        few_shot=FEW_SHOT_EXAMPLES if include_examples else "",
        question=question,
        options=options,
        answer=answer,
    )


def format_inference_step1(question: str, options: str) -> str:
    """Format Step 1 of two-step inference."""
    return INFERENCE_STEP1_PROMPT.format(
        question=question,
        options=options,
    )


def format_inference_step2(question: str, options: str, reasoning: str) -> str:
    """Format Step 2 of two-step inference."""
    return INFERENCE_STEP2_PROMPT.format(
        question=question,
        options=options,
        reasoning=reasoning,
    )
