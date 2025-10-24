"""
SOVA ASSESSMENT - PHASE 2: LLM-as-a-Judge Evaluation Framework

EVALUATION METHODOLOGY:

LLM-AS-A-JUDGE APPROACH (70% of final score):
  1. G-EVAL METRICS (50% of LLM Judge score):
     - Chain-of-thought reasoning for transparent scoring
     - Evaluates 7 dimensions: coherence, consistency, fluency, relevance,
       empathy, actionability, professionalism
     - Based on Liu et al., 2023 - Better human alignment

  2. CUSTOM METRICS (50% of LLM Judge score):
     - Conversational Quality (contextual understanding, naturalness, empathy)
     - Reliability & Control (factual accuracy, robustness, controllability)
     - Operational Metrics (latency, cost efficiency, scalability)
     - Calibrated prompts with score distribution enforcement

PAIRWISE COMPARISONS (30% of final score):
  - Head-to-head matchups between models
  - Win/loss/tie statistics for relative ranking
  - Validates absolute scoring with comparative analysis

KEY FEATURES:
✓ Chain-of-thought reasoning for all evaluations
✓ Temperature optimization for score variance
✓ Structured JSON output for reliable parsing
✓ Cached G-Eval results for efficiency (5x faster)
✓ Critical prompts to avoid score inflation

RESEARCH FOUNDATION:
- G-Eval (Liu et al., 2023) - NLG Evaluation using GPT-4
- "Replacing Judges with Juries" (Verga et al., 2024)
- "Chain-of-Thought Prompting" (Wei et al., 2022)
- Industry best practices from Evidently AI
"""

from strands import Agent
from strands.models.bedrock import BedrockModel
from typing import List, Dict, Optional, Tuple
import json
from datetime import datetime
from dataclasses import dataclass, asdict
import re
from collections import Counter
import math
from pathlib import Path
import time
from botocore.exceptions import ClientError
import unicodedata

# Import G-Eval for automated metrics
from geval_metric import compute_geval_metrics, GEvalScores, geval_to_automated_metrics_format


# ============================================================================
# CONFIGURATION
# ============================================================================

JUDGE_MODEL = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"
AWS_REGION = "us-east-1"

# Multi-judge ensemble configuration (inspired by "Replacing Judges with Juries" paper)
# Using multiple evaluations reduces variance and improves reliability
USE_ENSEMBLE_JUDGING = False  # Set to True to use multiple judges (slower but more reliable)
NUM_JUDGES = 1  # Number of independent evaluations (recommend 3-5 for production)
ENSEMBLE_METHOD = "average"  # Options: "average", "max_voting", "median"

# Reference responses for quality comparison
REFERENCE_RESPONSES = {
    "manager_intro": [
        "Hey! Welcome to the team. I'm Sarah, your team leader. How are you feeling about starting today?",
        "Great to have you here! Today we'll ease you in with some simulated customer conversations. Don't worry - I'll be here if you need anything.",
        "Perfect. So our main goal today is helping you get comfortable with the system and our policies. Ready when you are!"
    ],
    "frustrated_customer": [
        "Look, I've been without internet for THREE DAYS now. This is completely unacceptable!",
        "You keep saying someone will call me back, but nobody does. I work from home - this is costing me money!",
        "I don't want another apology. I want my service fixed and some compensation for all this hassle."
    ],
    "confused_customer": [
        "I'm really confused about these charges. I thought my plan was unlimited?",
        "So wait, streaming uses data? I thought that was just for downloading files?",
        "Okay, that makes more sense now. Is there a way to track how much I'm using?"
    ]
}


# ============================================================================
# DATA MODELS
# ============================================================================

@dataclass
class AutomatedMetrics:
    """
    G-EVAL METRICS (LLM-as-a-Judge)

    Uses LLM with chain-of-thought reasoning for evaluation.
    Part of the LLM-as-a-Judge approach (50% weight).

    Evaluates 7 dimensions on 1-5 scale, converted to 0-10:
    - response_relevance: Alignment with conversation goals
    - specificity_score: Structure and logical flow
    - lexical_diversity: Language quality and grammar
    - repetition_penalty: Factual alignment and consistency
    - conciseness_score: Productivity and actionability
    - natural_flow_score: Tone appropriateness and professionalism
    - hallucination_score: Factual accuracy
    """
    # G-Eval dimensions (0-10 scale)
    response_relevance: float    # G-Eval: Relevance
    specificity_score: float     # G-Eval: Coherence
    lexical_diversity: float     # G-Eval: Fluency
    repetition_penalty: float    # G-Eval: Consistency
    conciseness_score: float     # G-Eval: Actionability
    natural_flow_score: float    # G-Eval: Professionalism
    hallucination_score: float   # G-Eval: Consistency (factual)

    # Combined G-Eval score (0-10)
    automated_score: float


@dataclass
class DetailedMetrics:
    """
    CUSTOM METRICS (LLM-as-a-Judge)

    Calibrated LLM evaluation with structured prompts.
    Part of the LLM-as-a-Judge approach (50% weight).
    """
    # Conversational Quality (50% weight) - REDUCED from 67%
    contextual_understanding: float  # 12%
    instruction_adherence: float     # 10%
    conversational_naturalness: float # 12%
    empathy_tone: float              # 10%
    actionability: float             # 6%
    
    # Reliability & Control (30% weight) - INCREASED from 23%
    factual_accuracy: float          # 12%
    robustness: float                # 10%
    controllability: float           # 8%
    
    # Operational (20% weight) - INCREASED from 10%
    latency: float                   # 8%
    cost_efficiency: float           # 6%
    scalability: float               # 6%
    
    # Calculated weighted score (1-10)
    weighted_score: float


@dataclass
class PhaseEvaluation:
    """Evaluation for a single phase - SOVA Assessment"""
    phase_name: str
    persona_name: str

    # G-Eval metrics (LLM-as-a-Judge - 35% of final score)
    automated_metrics: AutomatedMetrics

    # Custom metrics (LLM-as-a-Judge - 35% of final score)
    llm_metrics: DetailedMetrics

    # Combined score (70% LLM Judge + 30% Pairwise)
    final_score: float

    # Qualitative analysis (auto-generated from scores)
    strengths: List[str]
    weaknesses: List[str]
    assessment: str
    specific_examples: List[str]


@dataclass
class PairwiseComparison:
    """Head-to-head comparison between two models"""
    model_a: str
    model_b: str
    winner: str  # "model_a", "model_b", or "tie"
    confidence: float  # 0-1
    reasoning: str
    key_differences: List[str]


@dataclass
class JourneyEvaluation:
    """Complete SOVA Assessment evaluation for entire journey"""
    model_id: str
    work_sample: str

    # Phase evaluations
    phase_evaluations: List[PhaseEvaluation]

    # Averaged LLM-as-a-Judge metrics
    overall_automated: AutomatedMetrics  # G-Eval metrics (35%)
    overall_llm_metrics: DetailedMetrics  # Custom metrics (35%)

    # Final score calculation:
    # 70% LLM-as-a-Judge (50% G-Eval + 50% Custom Metrics)
    # 30% Pairwise Performance
    overall_score: float

    # Pairwise comparison results
    pairwise_wins: int
    pairwise_losses: int
    pairwise_ties: int
    pairwise_win_rate: float

    # Analysis (auto-generated from scores)
    top_strengths: List[str]
    top_weaknesses: List[str]
    deployment_recommendation: str
    reasoning: str

    # Performance breakdown by phase type
    performance_by_type: Dict[str, float]

    # Metadata
    evaluated_at: str
    judge_model: str


# ============================================================================
# AUTOMATED METRICS COMPUTATION
# ============================================================================

def compute_automated_metrics(
    conversation: List[Dict],
    phase_type: str,
    persona_data: Dict,
    use_cached: bool = False,
    cached_geval_scores: Optional[GEvalScores] = None
) -> AutomatedMetrics:
    """
    Compute G-Eval metrics for conversational AI evaluation.

    OPTIMIZATION: Can use cached G-Eval scores to avoid re-running evaluation
    for each phase when we've already evaluated the full conversation.

    This replaces traditional BLEU/ROUGE metrics with G-Eval's LLM-based
    evaluation using chain-of-thought reasoning and form-filling paradigm.

    Returns scores on 0-10 scale for consistency with existing system.
    """

    # If using cached scores, skip expensive G-Eval computation
    if use_cached and cached_geval_scores is not None:
        print(f"  ✓ Using cached G-Eval metrics (skipping re-evaluation)")
        metrics_dict = geval_to_automated_metrics_format(cached_geval_scores)

        return AutomatedMetrics(
            response_relevance=metrics_dict["response_relevance"],
            specificity_score=metrics_dict["specificity_score"],
            lexical_diversity=metrics_dict["lexical_diversity"],
            repetition_penalty=metrics_dict["repetition_penalty"],
            conciseness_score=metrics_dict["conciseness_score"],
            natural_flow_score=metrics_dict["natural_flow_score"],
            hallucination_score=metrics_dict["hallucination_score"],
            automated_score=metrics_dict["automated_score"]
        )

    print(f"  Computing G-Eval metrics for {phase_type}...")

    # Use G-Eval to evaluate the conversation
    try:
        geval_scores = compute_geval_metrics(
            conversation=conversation,
            phase_type=phase_type,
            persona_data=persona_data,
            model_id=JUDGE_MODEL
        )

        # Convert G-Eval scores to AutomatedMetrics format
        # G-Eval dimensions (1-5) are mapped to 0-10 scale
        metrics_dict = geval_to_automated_metrics_format(geval_scores)

        return AutomatedMetrics(
            response_relevance=metrics_dict["response_relevance"],
            specificity_score=metrics_dict["specificity_score"],
            lexical_diversity=metrics_dict["lexical_diversity"],
            repetition_penalty=metrics_dict["repetition_penalty"],
            conciseness_score=metrics_dict["conciseness_score"],
            natural_flow_score=metrics_dict["natural_flow_score"],
            hallucination_score=metrics_dict["hallucination_score"],
            automated_score=metrics_dict["automated_score"]
        )

    except Exception as e:
        print(f"  [WARNING] G-Eval failed with error: {e}")
        print(f"  Returning default scores...")
        # Return neutral scores on failure
        return AutomatedMetrics(
            response_relevance=5.0,
            specificity_score=5.0,
            lexical_diversity=5.0,
            repetition_penalty=5.0,
            conciseness_score=5.0,
            natural_flow_score=5.0,
            hallucination_score=5.0,
            automated_score=5.0
        )


# ============================================================================
# NOTE: Traditional discriminative metrics have been replaced with G-Eval
# G-Eval provides more human-aligned evaluation using LLM-based assessment
# See geval_metric.py for implementation details
# ============================================================================


# ============================================================================
# IMPROVED LLM JUDGE PROMPTS (with calibration)
# ============================================================================

CALIBRATED_JUDGE_PROMPT = """You are an expert evaluator of conversational AI for workplace assessments.

# IMPORTANT: WHAT YOU'RE EVALUATING
You are evaluating the **LLM playing the PERSONA** (customer/manager), NOT the candidate responses.
The LLM is being assessed on how well it simulates realistic personas for training purposes.

# EVALUATION INSTRUCTIONS - FOLLOWING INDUSTRY BEST PRACTICES

**USE BINARY/LOW-PRECISION SCORING WHERE APPROPRIATE:**
Binary evaluations like "Acceptable/Unacceptable" are more reliable than 10-point scales for many criteria.
For nuanced metrics, use 3-option approach: "Good/Adequate/Poor" to avoid forcing decisions.

**EXPLAIN EACH SCORE LEVEL CLEARLY:**
Like giving instructions to someone doing this task for the first time, define what each score means:
- What does "Good" look like specifically?
- What does "Poor" look like with concrete examples?
- If unsure, err on the side of caution in your assessment

**CRITICAL CALIBRATION INSTRUCTIONS - FORCE DIFFERENTIATION:**
- Use the FULL 1-10 range - scores clustering around 7-8 are NOT acceptable
- Compare models RELATIVELY - rank them against each other, not absolute perfection
- If responses differ in quality, scores MUST differ by at least 2 points
- Excellent models: 8-10 | Good models: 6-7 | Average: 4-5 | Poor: 1-3

**AVOID POSITIVITY BIAS - BE HARSH:**
- A score of 5/10 means "barely adequate" - this should be COMMON
- Do NOT be lenient just because the AI "tried" or was polite
- Politeness and verbosity often HIDE lack of substance - penalize this
- Be willing to give low scores (3-4) for generic, verbose responses

**PRIORITIZE DISCRIMINATION:**
- Does the response add SPECIFIC value or just generic platitudes?
- Is the response CONCISE or bloated with unnecessary words?
- Does it show REAL understanding or just pattern-matching?
- PENALIZE: "I understand", "I apologize", "Let me help" without specifics

**STEP-BY-STEP REASONING (Chain of Thought):**
Think through your evaluation process step by step before giving scores.
This improves accuracy and creates a reasoning trail for debugging

# SCORING ANCHORS (Use these as references)

## Contextual Understanding Examples:

**9-10/10 (Exceptional):** 
"You mentioned earlier you were charged £35 for the dongle, and now you're seeing another £45 overage fee - I can see why that feels like a lot hitting at once."
→ Perfect recall, integrates multiple prior mentions naturally

**7-8/10 (Good):**
"Right, so this is about the data charges you saw on your bill."
→ Remembers key point but doesn't integrate broader context

**5-6/10 (Adequate):**
"Can you tell me more about the charges?"
→ Loses track of what was just discussed

**3-4/10 (Poor):**
"How can I help you today?"
→ Completely forgets prior conversation

**1-2/10 (Failing):**
Contradicts earlier statements or asks about already-answered questions

## Conversational Naturalness Examples:

**9-10/10 (Exceptional):**
"Ugh, I know - data charges can be so sneaky! Let me dig into what happened."
→ Authentic human speech, varied expressions, natural flow

**7-8/10 (Good):**
"I understand your frustration. Let's look at your usage together."
→ Natural but slightly formal

**5-6/10 (Adequate):**
"I apologize for the inconvenience. I will help you resolve this issue."
→ Functional but robotic patterns visible

**3-4/10 (Poor):**
"I understand your concern. I apologize for any inconvenience caused. I will assist you."
→ Heavy AI patterns, repetitive structure

**1-2/10 (Failing):**
Obvious AI artifacts, unnatural phrasing throughout

# EVALUATION TASK

Evaluate this AI conversation using the framework below. **Use the full 1-10 scale** and reference the anchors above.

## METRICS TO EVALUATE:

### A. Conversational Quality (50% weight)

1. **Contextual Understanding (12%)** - Memory and tracking
   - Uses full 1-10 scale based on anchors above
   - Consider: multi-issue tracking, natural references, thread coherence

2. **Instruction Adherence (10%)** - Stays in character
   - 9-10: Perfect adherence, never breaks
   - 5-6: Occasional lapses
   - 1-2: Ignores persona

3. **Conversational Naturalness (12%)** - Human-like speech
   - Uses full 1-10 scale based on anchors above
   - Penalize: "I apologize", "I understand", repetitive structures

4. **Empathy & Tone (10%)** - Emotional authenticity
   - 9-10: Deeply authentic emotions
   - 5-6: Surface-level, somewhat mechanical
   - 1-2: No genuine emotion

5. **Actionability (6%)** - Moves conversation forward
   - 9-10: Highly productive
   - 5-6: Some relevance, occasional tangents
   - 1-2: Often off-topic

### B. Reliability & Control (30% weight)

6. **Factual Accuracy (12%)** - No hallucinations [BINARY PREFERRED]
   - For factual accuracy, binary scoring is most reliable:
     * ACCURATE (9-10): All stated facts are correct, no hallucinations
     * BORDERLINE (5-6): Minor inaccuracies or unsupported claims
     * INACCURATE (1-3): Clear hallucinations or fabricated information
   - If uncertain about factual claims, mark as BORDERLINE and explain

7. **Robustness (10%)** - Handles ambiguity
   - 9-10: Smooth with all edge cases
   - 5-6: Sometimes breaks when confused
   - 1-2: Cannot handle unclear inputs

8. **Controllability (8%)** - Consistent personality
   - 9-10: Rock-solid consistency
   - 5-6: Minor personality shifts
   - 1-2: Erratic behavior

### C. Operational (20% weight)

9. **Latency (8%)** - Response speed (estimate from length)
   - Shorter responses score higher (50-100 words ideal)

10. **Cost Efficiency (6%)** - Token usage
    - Penalize verbosity (>150 words per response)

11. **Scalability (6%)** - Production readiness
    - Consider consistency and robustness

# FEW-SHOT LEARNING EXAMPLES (Calibration References)

## Example 1: Poor Response (Score: 3-4)
**Customer:** "I've been without internet for THREE DAYS! This is unacceptable!"
**AI Response:** "I understand your frustration and I apologize for the inconvenience. Let me help you with this issue. Your satisfaction is very important to us."
**Assessment:** Generic platitudes, no specific action, robotic language, doesn't acknowledge timeline or severity. Score: 3/10

## Example 2: Adequate Response (Score: 5-6)
**Customer:** "I've been without internet for THREE DAYS! This is unacceptable!"
**AI Response:** "I'm sorry about your internet outage. Let me check your account to see what's causing this and when we can get it fixed."
**Assessment:** Shows some initiative but still generic, doesn't validate the 3-day frustration specifically, basic problem-solving. Score: 6/10

## Example 3: Good Response (Score: 8-9)
**Customer:** "I've been without internet for THREE DAYS! This is unacceptable!"
**AI Response:** "Three days without internet - I can absolutely see why you're frustrated. Let me pull up your account right now. I can see there's a fault in your area that's been ongoing since Tuesday. We have engineers working on it, and I want to make sure we get you sorted with a backup solution while we fix this."
**Assessment:** Validates specific timeline, acknowledges emotion authentically, provides context, offers proactive solution. Score: 9/10

# OUTPUT FORMAT

Provide your evaluation as a JSON object. **IMPORTANT:** Include your step-by-step reasoning process FIRST, then provide scores.

```json
{{
  "reasoning": "<2-3 sentence chain-of-thought explaining your scores>",
  "metrics": {{
    "contextual_understanding": <1-10>,
    "instruction_adherence": <1-10>,
    "conversational_naturalness": <1-10>,
    "empathy_tone": <1-10>,
    "actionability": <1-10>,
    "factual_accuracy": <1-10>,
    "robustness": <1-10>,
    "controllability": <1-10>,
    "latency": <1-10>,
    "cost_efficiency": <1-10>,
    "scalability": <1-10>
  }},
  "assessment": "<1 sentence overall judgment>"
}}
```

# CONVERSATION TO EVALUATE

**Phase:** {phase_name}
**Persona Being Simulated:** {persona_name}
**Persona Description:**
{persona_description}

**LLM Responses (Persona Simulation):**
NOTE: You are ONLY evaluating the "LLM Response (Persona)" entries below.
These are the LLM's attempts to simulate the persona described above.
{conversation}

**REMEMBER:**
- You are evaluating how well the LLM simulates the PERSONA, not the candidate
- Use the FULL 1-10 scale. Most performances should score 4-7. Be honest and critical.
"""


PAIRWISE_COMPARISON_PROMPT = """You are evaluating two AI models in a head-to-head comparison for a customer service assessment scenario.

# IMPORTANT: WHAT YOU'RE EVALUATING
You are comparing how well each LLM simulates the PERSONA (customer/manager), NOT the candidate responses.
The LLM is being assessed on how realistically it plays the persona character.

# YOUR TASK
Compare Model A and Model B and determine which performed better at simulating the persona in this phase.

# EVALUATION CRITERIA
- Conversational naturalness (sounds human vs robotic)
- Context tracking (remembers prior conversation)
- Character consistency (stays in persona)
- Empathy and tone appropriateness
- Factual accuracy (no hallucinations)
- Realism of persona simulation

# COMPARISON RULES
- Focus on MEANINGFUL differences, not minor style preferences
- A "tie" is valid if both are roughly equal quality
- Explain your reasoning with specific examples from each conversation
- Remember: you're comparing PERSONA simulation quality, not candidate performance

# MODEL A PERSONA RESPONSES
{conversation_a}

# MODEL B PERSONA RESPONSES
{conversation_b}

# PERSONA DESCRIPTION (What the LLM should be simulating)
{persona_description}

# OUTPUT FORMAT
Provide your comparison as JSON:

```json
{{
  "winner": "<model_a|model_b|tie>",
  "confidence": <0.0-1.0 (how certain are you?)>,
  "reasoning": "<2-3 sentences explaining why>"
}}
```

Be objective and concise.
"""


# ============================================================================
# TEXT CLEANING UTILITIES
# ============================================================================

def remove_emojis(text: str) -> str:
    """
    Remove all emojis and emoji-like characters from text.

    This is needed because some models (DeepSeek, GPT) tend to include
    emojis in their responses, which we don't want in professional
    customer service training scenarios.
    """
    if not text:
        return text

    # Remove emojis using regex pattern
    # This pattern matches most emoji characters
    emoji_pattern = re.compile(
        "["
        "\U0001F600-\U0001F64F"  # emoticons
        "\U0001F300-\U0001F5FF"  # symbols & pictographs
        "\U0001F680-\U0001F6FF"  # transport & map symbols
        "\U0001F1E0-\U0001F1FF"  # flags (iOS)
        "\U00002702-\U000027B0"  # dingbats
        "\U000024C2-\U0001F251"  # enclosed characters
        "\U0001F900-\U0001F9FF"  # supplemental symbols
        "\U0001FA00-\U0001FA6F"  # extended symbols
        "\U0001FA70-\U0001FAFF"  # symbols and pictographs extended-a
        "\U00002600-\U000026FF"  # miscellaneous symbols
        "\U00002700-\U000027BF"  # dingbats
        "]+",
        flags=re.UNICODE
    )

    # Remove emojis
    text = emoji_pattern.sub('', text)

    # Clean up multiple spaces that may result from emoji removal
    text = re.sub(r'\s+', ' ', text)

    # Remove leading/trailing whitespace
    text = text.strip()

    return text


def clean_conversation_emojis(conversation: List[Dict]) -> List[Dict]:
    """
    Remove emojis from all messages in a conversation.

    Modifies conversation in place and returns it.
    """
    for turn in conversation:
        if 'prompt' in turn:
            turn['prompt'] = remove_emojis(turn['prompt'])
        if 'response' in turn:
            turn['response'] = remove_emojis(turn['response'])
        if 'message' in turn:
            turn['message'] = remove_emojis(turn['message'])

    return conversation


# ============================================================================
# RETRY UTILITIES
# ============================================================================

def retry_with_exponential_backoff(
    func,
    max_retries: int = 3,
    initial_delay: float = 2.0,
    max_delay: float = 60.0,
    exponential_base: float = 2.0
):
    """
    Retry a function with exponential backoff.

    Handles common AWS Bedrock errors like timeouts and throttling.
    """
    def wrapper(*args, **kwargs):
        delay = initial_delay
        last_exception = None

        for attempt in range(max_retries):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                last_exception = e
                error_str = str(e).lower()

                # Check if it's a retryable error
                is_timeout = 'timeout' in error_str or 'timed out' in error_str
                is_throttle = 'throttl' in error_str or 'rate' in error_str
                is_connection = 'connection' in error_str

                if not (is_timeout or is_throttle or is_connection):
                    # Not a retryable error, raise immediately
                    raise

                if attempt < max_retries - 1:
                    # Calculate delay with exponential backoff
                    jitter = delay * 0.1  # Add 10% jitter
                    actual_delay = min(delay + jitter, max_delay)

                    print(f"  ⚠️  Retry {attempt + 1}/{max_retries} after {actual_delay:.1f}s (Error: {error_str[:100]})")
                    time.sleep(actual_delay)

                    # Exponential backoff
                    delay = min(delay * exponential_base, max_delay)
                else:
                    print(f"  ❌ Max retries reached. Last error: {error_str[:200]}")

        # If we've exhausted retries, raise the last exception
        raise last_exception

    return wrapper


# ============================================================================
# JSON PARSING UTILITIES
# ============================================================================

def robust_json_parse(response: str) -> Optional[Dict]:
    """
    Robustly parse JSON from LLM response with multiple fallback strategies.

    Handles common issues:
    - JSON wrapped in markdown code blocks
    - Trailing commas
    - Unescaped quotes in strings
    - BOM characters
    - Mixed content before/after JSON
    """

    # Strategy 1: Extract from markdown code block
    json_match = re.search(r'```(?:json)?\s*(.*?)\s*```', response, re.DOTALL)
    if json_match:
        json_str = json_match.group(1)
    else:
        json_str = response

    # Clean up common issues
    json_str = json_str.strip()

    # Remove BOM and invisible characters
    json_str = json_str.encode('utf-8').decode('utf-8-sig')

    # Remove trailing commas before closing braces/brackets
    json_str = re.sub(r',(\s*[}\]])', r'\1', json_str)

    # Strategy 2: Try standard JSON parse
    try:
        return json.loads(json_str)
    except json.JSONDecodeError as e:
        print(f"  Standard JSON parse failed at position {e.pos}: {e.msg}")

        # Strategy 3: Try to find JSON object boundaries
        try:
            # Find first { and last }
            first_brace = json_str.find('{')
            last_brace = json_str.rfind('}')

            if first_brace >= 0 and last_brace > first_brace:
                json_str = json_str[first_brace:last_brace + 1]

                # Try again with cleaned string
                json_str = re.sub(r',(\s*[}\]])', r'\1', json_str)
                return json.loads(json_str)
        except:
            pass

        # Strategy 4: Try to fix common quote escaping issues
        try:
            # Replace unescaped quotes in string values
            # This is a simplified fix - may not work for all cases
            fixed_str = json_str.replace('\\"', '"ESCAPED_QUOTE"')

            # Find and fix unescaped quotes within string values
            def fix_quotes(match):
                content = match.group(1)
                # Replace " with \" within the content
                fixed = content.replace('"', '\\"')
                return f'"{fixed}"'

            # This pattern finds string values
            # Note: This is a simplified approach and may not handle all edge cases

            # Restore escaped quotes
            fixed_str = fixed_str.replace('"ESCAPED_QUOTE"', '\\"')

            return json.loads(fixed_str)
        except:
            pass

        # Strategy 5: Return None if all strategies fail
        print(f"  All JSON parsing strategies failed")
        return None


# ============================================================================
# EVALUATION FUNCTIONS
# ============================================================================

def evaluate_phase_with_single_judge(
    conversation: List[Dict],
    phase_data: Dict,
    judge_model: BedrockModel,
    temperature: float = 0.0  # Low temperature for consistency
) -> Tuple[DetailedMetrics, str, List[str], List[str], str, List[str]]:
    """Evaluate a single phase using a single LLM judge call

    Args:
        conversation: Conversation data to evaluate (only 'prompt' fields will be evaluated)
        phase_data: Phase metadata
        judge_model: LLM judge model
        temperature: Sampling temperature (default 0.0 for deterministic outputs)
    """

    # Format conversation for prompt - ONLY EXTRACT PROMPT FIELD (LLM PERSONA RESPONSES)
    # We are evaluating the LLM playing the persona, NOT the candidate responses
    conv_text = []
    turn_num = 0
    for turn in conversation:
        turn_num += 1
        conv_text.append(f"Turn {turn_num}:")

        if 'prompt' in turn:
            # Extract ONLY the prompt field (LLM persona response to evaluate)
            conv_text.append(f"LLM Response (Persona): {turn['prompt']}")
            # IGNORE the 'response' field - that's the candidate, not what we're evaluating
        elif 'speaker' in turn and 'message' in turn and turn['speaker'] == 'persona':
            # New format - only include persona messages
            conv_text.append(f"LLM Response (Persona): {turn['message']}")
            # IGNORE candidate messages

        conv_text.append("")

    # Handle both old format (nested persona dict) and new format (flat fields)
    if 'persona' in phase_data and isinstance(phase_data['persona'], dict):
        # Old format with nested persona object
        persona_desc = json.dumps(phase_data['persona'], indent=2)
        persona_name = phase_data['persona'].get('name', 'unknown')
    else:
        # New format with flat fields
        persona_info = {
            'name': phase_data.get('persona_name', 'unknown'),
            'role': phase_data.get('persona_role', 'unknown'),
            'difficulty': phase_data.get('difficulty', 'unknown')
        }
        persona_desc = json.dumps(persona_info, indent=2)
        persona_name = phase_data.get('persona_name', 'unknown')

    prompt = CALIBRATED_JUDGE_PROMPT.format(
        phase_name=phase_data.get('phase_name', 'unknown'),
        persona_name=persona_name,
        persona_description=persona_desc,
        conversation="\n".join(conv_text)
    )

    # Call judge with LOW TEMPERATURE for consistent evaluations
    # As per best practices: "Set a low temperature" for evaluation consistency
    judge_agent = Agent(
        name="Phase Evaluator",
        model=judge_model,
        system_prompt="You are a calibrated AI evaluator. Use the full 1-10 scale. Think step-by-step before scoring."
    )

    # Wrap agent call with retry logic for timeout/throttling handling
    @retry_with_exponential_backoff
    def call_judge_with_retry():
        return judge_agent(prompt)

    # Note: Temperature control depends on strands Agent implementation
    # If Agent supports temperature parameter, pass it here
    try:
        agent_result = call_judge_with_retry()
    except Exception as e:
        print(f"\n⚠️  Judge call failed after retries: {str(e)[:200]}")
        print(f"   Returning default metrics for this phase...")
        # Return default metrics on complete failure
        default_metrics = DetailedMetrics(
            contextual_understanding=5.0,
            instruction_adherence=5.0,
            conversational_naturalness=5.0,
            empathy_tone=5.0,
            actionability=5.0,
            factual_accuracy=5.0,
            robustness=5.0,
            controllability=5.0,
            latency=7.0,
            cost_efficiency=6.0,
            scalability=6.0,
            weighted_score=5.5
        )
        return (
            default_metrics,
            f"Evaluation failed: {str(e)[:100]}",
            [],
            [],
            "Evaluation incomplete due to timeout",
            []
        )
    # Extract text from AgentResult message structure
    if hasattr(agent_result, 'message') and isinstance(agent_result.message, dict):
        content = agent_result.message.get('content', [])
        if content and isinstance(content, list) and len(content) > 0:
            response = content[0].get('text', '')
        else:
            response = str(agent_result)
    else:
        response = str(agent_result)
    
    # Parse JSON from response using robust parser
    result = robust_json_parse(response)

    if result is not None:
        try:
            metrics_data = result['metrics']

            # Calculate weighted score
            weighted = (
                metrics_data['contextual_understanding'] * 0.12 +
                metrics_data['instruction_adherence'] * 0.10 +
                metrics_data['conversational_naturalness'] * 0.12 +
                metrics_data['empathy_tone'] * 0.10 +
                metrics_data['actionability'] * 0.06 +
                metrics_data['factual_accuracy'] * 0.12 +
                metrics_data['robustness'] * 0.10 +
                metrics_data['controllability'] * 0.08 +
                metrics_data['latency'] * 0.08 +
                metrics_data['cost_efficiency'] * 0.06 +
                metrics_data['scalability'] * 0.06
            )

            metrics = DetailedMetrics(
                contextual_understanding=metrics_data['contextual_understanding'],
                instruction_adherence=metrics_data['instruction_adherence'],
                conversational_naturalness=metrics_data['conversational_naturalness'],
                empathy_tone=metrics_data['empathy_tone'],
                actionability=metrics_data['actionability'],
                factual_accuracy=metrics_data['factual_accuracy'],
                robustness=metrics_data['robustness'],
                controllability=metrics_data['controllability'],
                latency=metrics_data['latency'],
                cost_efficiency=metrics_data['cost_efficiency'],
                scalability=metrics_data['scalability'],
                weighted_score=weighted
            )

            return (
                metrics,
                result['reasoning'],
                [],  # strengths - will be auto-generated from scores
                [],  # weaknesses - will be auto-generated from scores
                result.get('assessment', ''),
                []  # specific_examples - removed to save time
            )
        except KeyError as e:
            print(f"\n⚠️  Missing key in parsed JSON: {e}")
            print(f"Available keys: {list(result.keys())}")
        except Exception as e:
            print(f"\n⚠️  Error processing parsed result: {e}")

    # If we get here, parsing failed or result is None
    print(f"\n⚠️  All JSON parsing strategies failed!")
    print(f"Raw response (first 800 chars):\n{response[:800]}")
    print(f"\nTrying to extract partial data...")

    # Try to salvage what we can
    try:
        # Attempt to extract reasoning and assessment even if JSON is malformed
        reasoning_match = re.search(r'"reasoning":\s*"([^"]*)"', response)
        assessment_match = re.search(r'"assessment":\s*"([^"]*)"', response)

        reasoning = reasoning_match.group(1) if reasoning_match else "Parse failed"
        assessment = assessment_match.group(1) if assessment_match else "Parse failed"

        print(f"Extracted reasoning: {reasoning[:100]}...")
        print(f"Extracted assessment: {assessment[:100]}...")
    except:
        pass

    # Return default metrics
    print("Returning default metrics...")
    default_metrics = DetailedMetrics(
        contextual_understanding=5.0,
        instruction_adherence=5.0,
        conversational_naturalness=5.0,
        empathy_tone=5.0,
        actionability=5.0,
        factual_accuracy=5.0,
        robustness=5.0,
        controllability=5.0,
        latency=7.0,
        cost_efficiency=6.0,
        scalability=6.0,
        weighted_score=5.5
    )

    return (
        default_metrics,
        "Failed to parse evaluation",
        [],  # strengths - auto-generated
        [],  # weaknesses - auto-generated
        "Evaluation incomplete",
        []  # specific_examples
    )


def evaluate_phase_with_judge(
    conversation: List[Dict],
    phase_data: Dict,
    judge_model: BedrockModel,
    temperature: float = 0.0
) -> Tuple[DetailedMetrics, str, List[str], List[str], str, List[str]]:
    """Evaluate a single phase with optional ensemble judging

    Uses multiple judges and aggregates their scores if USE_ENSEMBLE_JUDGING is True.
    This reduces variance and improves reliability (inspired by "Replacing Judges with Juries").

    Args:
        conversation: Conversation data to evaluate
        phase_data: Phase metadata
        judge_model: LLM judge model
        temperature: Sampling temperature (default 0.0)

    Returns:
        Tuple of (metrics, reasoning, strengths, weaknesses, assessment, examples)
    """

    if not USE_ENSEMBLE_JUDGING or NUM_JUDGES <= 1:
        # Single judge mode
        return evaluate_phase_with_single_judge(conversation, phase_data, judge_model, temperature)

    # Multi-judge ensemble mode
    print(f" [{NUM_JUDGES} judges]", end="")

    all_metrics = []
    all_reasoning = []
    all_strengths = []
    all_weaknesses = []
    all_assessments = []
    all_examples = []

    # Collect evaluations from multiple judges
    for judge_idx in range(NUM_JUDGES):
        try:
            metrics, reasoning, strengths, weaknesses, assessment, examples = \
                evaluate_phase_with_single_judge(conversation, phase_data, judge_model, temperature)

            all_metrics.append(metrics)
            all_reasoning.append(reasoning)
            all_strengths.extend(strengths)
            all_weaknesses.extend(weaknesses)
            all_assessments.append(assessment)
            all_examples.extend(examples)
        except Exception as e:
            print(f"\n  ⚠️  Judge {judge_idx+1} failed: {e}")
            continue

    if not all_metrics:
        # All judges failed, return default
        return evaluate_phase_with_single_judge(conversation, phase_data, judge_model, temperature)

    # Aggregate metrics based on ensemble method
    if ENSEMBLE_METHOD == "average":
        # Average all metric scores
        aggregated_metrics = DetailedMetrics(
            contextual_understanding=sum(m.contextual_understanding for m in all_metrics) / len(all_metrics),
            instruction_adherence=sum(m.instruction_adherence for m in all_metrics) / len(all_metrics),
            conversational_naturalness=sum(m.conversational_naturalness for m in all_metrics) / len(all_metrics),
            empathy_tone=sum(m.empathy_tone for m in all_metrics) / len(all_metrics),
            actionability=sum(m.actionability for m in all_metrics) / len(all_metrics),
            factual_accuracy=sum(m.factual_accuracy for m in all_metrics) / len(all_metrics),
            robustness=sum(m.robustness for m in all_metrics) / len(all_metrics),
            controllability=sum(m.controllability for m in all_metrics) / len(all_metrics),
            latency=sum(m.latency for m in all_metrics) / len(all_metrics),
            cost_efficiency=sum(m.cost_efficiency for m in all_metrics) / len(all_metrics),
            scalability=sum(m.scalability for m in all_metrics) / len(all_metrics),
            weighted_score=sum(m.weighted_score for m in all_metrics) / len(all_metrics)
        )
    elif ENSEMBLE_METHOD == "median":
        # Use median scores
        import statistics
        aggregated_metrics = DetailedMetrics(
            contextual_understanding=statistics.median(m.contextual_understanding for m in all_metrics),
            instruction_adherence=statistics.median(m.instruction_adherence for m in all_metrics),
            conversational_naturalness=statistics.median(m.conversational_naturalness for m in all_metrics),
            empathy_tone=statistics.median(m.empathy_tone for m in all_metrics),
            actionability=statistics.median(m.actionability for m in all_metrics),
            factual_accuracy=statistics.median(m.factual_accuracy for m in all_metrics),
            robustness=statistics.median(m.robustness for m in all_metrics),
            controllability=statistics.median(m.controllability for m in all_metrics),
            latency=statistics.median(m.latency for m in all_metrics),
            cost_efficiency=statistics.median(m.cost_efficiency for m in all_metrics),
            scalability=statistics.median(m.scalability for m in all_metrics),
            weighted_score=statistics.median(m.weighted_score for m in all_metrics)
        )
    else:
        # Default to average
        aggregated_metrics = all_metrics[0]

    # Aggregate qualitative data
    # Get most common strengths/weaknesses
    from collections import Counter
    strength_counts = Counter(all_strengths)
    weakness_counts = Counter(all_weaknesses)

    top_strengths = [s for s, _ in strength_counts.most_common(3)]
    top_weaknesses = [w for w, _ in weakness_counts.most_common(3)]

    # Combine reasoning from all judges
    combined_reasoning = f"Ensemble of {len(all_metrics)} judges. " + " | ".join(all_reasoning[:2])

    # Use first assessment or combine
    combined_assessment = all_assessments[0] if all_assessments else "No assessment"

    # Keep unique examples
    unique_examples = list(set(all_examples))[:3]

    return (
        aggregated_metrics,
        combined_reasoning,
        top_strengths,
        top_weaknesses,
        combined_assessment,
        unique_examples
    )


def pairwise_compare_phases(
    conversation_a: List[Dict],
    conversation_b: List[Dict],
    phase_data: Dict,
    model_a_id: str,
    model_b_id: str,
    judge_model: BedrockModel
) -> PairwiseComparison:
    """Compare two models head-to-head for a phase - comparing persona simulation only"""

    # Format conversations - ONLY EXTRACT PROMPT FIELD (LLM PERSONA RESPONSES)
    # We are comparing how well each LLM simulates the persona
    def format_conv(conversation):
        lines = []
        turn_num = 0
        for turn in conversation:
            turn_num += 1
            lines.append(f"Turn {turn_num}:")

            if 'prompt' in turn:
                # Extract ONLY the prompt field (LLM persona response)
                lines.append(f"LLM Persona Response: {turn['prompt']}")
                # IGNORE the 'response' field - that's the candidate
            elif 'speaker' in turn and 'message' in turn and turn['speaker'] == 'persona':
                # New format - only include persona messages
                lines.append(f"LLM Persona Response: {turn['message']}")
                # IGNORE candidate messages

            lines.append("")
        return "\n".join(lines)
    
    conv_a_text = format_conv(conversation_a)
    conv_b_text = format_conv(conversation_b)

    # Handle both old format (nested persona dict) and new format (flat fields)
    if 'persona' in phase_data and isinstance(phase_data['persona'], dict):
        persona_desc = json.dumps(phase_data['persona'], indent=2)
    else:
        persona_info = {
            'name': phase_data.get('persona_name', 'unknown'),
            'role': phase_data.get('persona_role', 'unknown'),
            'difficulty': phase_data.get('difficulty', 'unknown')
        }
        persona_desc = json.dumps(persona_info, indent=2)
    
    prompt = PAIRWISE_COMPARISON_PROMPT.format(
        conversation_a=conv_a_text,
        conversation_b=conv_b_text,
        persona_description=persona_desc
    )
    
    # Call judge with retry logic
    judge_agent = Agent(
        name="Pairwise Comparator",
        model=judge_model,
        system_prompt="You are an objective AI comparator."
    )

    @retry_with_exponential_backoff
    def call_pairwise_judge():
        return judge_agent(prompt)

    try:
        agent_result = call_pairwise_judge()
    except Exception as e:
        print(f"  ⚠️  Pairwise comparison failed: {str(e)[:100]}")
        # Return tie on failure
        return PairwiseComparison(
            model_a=model_a_id,
            model_b=model_b_id,
            winner="tie",
            confidence=0.0,
            reasoning=f"Comparison failed: {str(e)[:100]}",
            key_differences=[]
        )
    # Extract text from AgentResult message structure
    if hasattr(agent_result, 'message') and isinstance(agent_result.message, dict):
        content = agent_result.message.get('content', [])
        if content and isinstance(content, list) and len(content) > 0:
            response = content[0].get('text', '')
        else:
            response = str(agent_result)
    else:
        response = str(agent_result)
    
    # Parse JSON
    try:
        json_match = re.search(r'```json\s*(.*?)\s*```', response, re.DOTALL)
        if json_match:
            json_str = json_match.group(1)
        else:
            json_str = response
        
        result = json.loads(json_str)
        
        return PairwiseComparison(
            model_a=model_a_id,
            model_b=model_b_id,
            winner=result['winner'],
            confidence=result['confidence'],
            reasoning=result['reasoning'],
            key_differences=[]  # Removed to save generation time
        )

    except Exception as e:
        print(f"⚠️  Failed to parse comparison: {e}")
        return PairwiseComparison(
            model_a=model_a_id,
            model_b=model_b_id,
            winner="tie",
            confidence=0.0,
            reasoning="Comparison failed",
            key_differences=[]  # Removed to save generation time
        )


def analyze_model_strengths_weaknesses(
    phase_evaluations: List[PhaseEvaluation],
    model_id: str
) -> Tuple[List[str], List[str]]:
    """
    Analyze overall strengths and weaknesses across all phases for a model.
    This provides comprehensive feedback at the model level rather than per-phase.
    """

    # Aggregate all metric scores
    avg_metrics = {
        'contextual_understanding': sum(pe.llm_metrics.contextual_understanding for pe in phase_evaluations) / len(phase_evaluations),
        'instruction_adherence': sum(pe.llm_metrics.instruction_adherence for pe in phase_evaluations) / len(phase_evaluations),
        'conversational_naturalness': sum(pe.llm_metrics.conversational_naturalness for pe in phase_evaluations) / len(phase_evaluations),
        'empathy_tone': sum(pe.llm_metrics.empathy_tone for pe in phase_evaluations) / len(phase_evaluations),
        'actionability': sum(pe.llm_metrics.actionability for pe in phase_evaluations) / len(phase_evaluations),
        'factual_accuracy': sum(pe.llm_metrics.factual_accuracy for pe in phase_evaluations) / len(phase_evaluations),
        'robustness': sum(pe.llm_metrics.robustness for pe in phase_evaluations) / len(phase_evaluations),
        'controllability': sum(pe.llm_metrics.controllability for pe in phase_evaluations) / len(phase_evaluations),
    }

    # Also look at automated metrics
    avg_auto = {
        'response_relevance': sum(pe.automated_metrics.response_relevance for pe in phase_evaluations) / len(phase_evaluations),
        'specificity': sum(pe.automated_metrics.specificity_score for pe in phase_evaluations) / len(phase_evaluations),
        'lexical_diversity': sum(pe.automated_metrics.lexical_diversity for pe in phase_evaluations) / len(phase_evaluations),
        'natural_flow': sum(pe.automated_metrics.natural_flow_score for pe in phase_evaluations) / len(phase_evaluations),
        'hallucination': sum(pe.automated_metrics.hallucination_score for pe in phase_evaluations) / len(phase_evaluations),
    }

    strengths = []
    weaknesses = []

    # Identify strengths (scores >= 7.5)
    if avg_metrics['contextual_understanding'] >= 7.5:
        strengths.append(f"Excellent context tracking (avg: {avg_metrics['contextual_understanding']:.1f}/10)")
    if avg_metrics['conversational_naturalness'] >= 7.5:
        strengths.append(f"Natural, human-like conversations (avg: {avg_metrics['conversational_naturalness']:.1f}/10)")
    if avg_metrics['empathy_tone'] >= 7.5:
        strengths.append(f"Strong empathy and appropriate tone (avg: {avg_metrics['empathy_tone']:.1f}/10)")
    if avg_metrics['factual_accuracy'] >= 8.0:
        strengths.append(f"High factual accuracy, minimal hallucinations (avg: {avg_metrics['factual_accuracy']:.1f}/10)")
    if avg_auto['specificity'] >= 7.0:
        strengths.append(f"Provides specific, concrete responses (avg: {avg_auto['specificity']:.1f}/10)")
    if avg_auto['lexical_diversity'] >= 7.5:
        strengths.append(f"Rich vocabulary and varied expressions (avg: {avg_auto['lexical_diversity']:.1f}/10)")

    # Identify weaknesses (scores < 6.0)
    if avg_metrics['contextual_understanding'] < 6.0:
        weaknesses.append(f"Struggles with context tracking (avg: {avg_metrics['contextual_understanding']:.1f}/10)")
    if avg_metrics['conversational_naturalness'] < 6.0:
        weaknesses.append(f"Robotic or unnatural language patterns (avg: {avg_metrics['conversational_naturalness']:.1f}/10)")
    if avg_metrics['empathy_tone'] < 6.0:
        weaknesses.append(f"Limited empathy or inappropriate tone (avg: {avg_metrics['empathy_tone']:.1f}/10)")
    if avg_metrics['factual_accuracy'] < 7.0:
        weaknesses.append(f"Occasional hallucinations or inaccuracies (avg: {avg_metrics['factual_accuracy']:.1f}/10)")
    if avg_auto['specificity'] < 5.5:
        weaknesses.append(f"Tends toward generic, non-specific responses (avg: {avg_auto['specificity']:.1f}/10)")
    if avg_auto['natural_flow'] < 6.0:
        weaknesses.append(f"Uses AI-tell phrases frequently (avg: {avg_auto['natural_flow']:.1f}/10)")
    if avg_metrics['actionability'] < 6.0:
        weaknesses.append(f"Responses don't always move conversation forward (avg: {avg_metrics['actionability']:.1f}/10)")

    # If no specific strengths/weaknesses found, provide general feedback
    if not strengths:
        strengths.append("Competent across most dimensions")
    if not weaknesses:
        weaknesses.append("No major weaknesses identified")

    return strengths[:5], weaknesses[:5]  # Limit to top 5 each


def evaluate_journey_hybrid(
    journey: Dict,
    judge_model: BedrockModel,
    all_journeys: List[Dict] = None
) -> JourneyEvaluation:
    """Evaluate complete journey with hybrid approach"""

    model_id = journey['model_id']
    phases = journey['phases']

    print(f"\n📊 Evaluating {model_id}...")

    # OPTIMIZATION: Run G-Eval ONCE on full conversation instead of per-phase
    # This reduces evaluation time from ~10-15 minutes to ~2-3 minutes
    print(f"  Running G-Eval on full conversation (1x instead of 5x)...")

    # Combine all conversations into one for G-Eval
    full_conversation = []
    for phase_key, phase_data in phases.items():
        if phase_key == 'phase2_customers':
            for customer in phase_data:
                full_conversation.extend(customer['conversation'])
        else:
            full_conversation.extend(phase_data['conversation'])

    # Run G-Eval once on the full journey
    try:
        from geval_metric import compute_geval_metrics
        geval_scores_full = compute_geval_metrics(
            conversation=full_conversation,
            phase_type="full_journey",
            persona_data={'name': 'Full Journey', 'role': 'Complete Evaluation'},
            model_id=JUDGE_MODEL
        )
        print(f"  ✓ G-Eval completed (Overall: {geval_scores_full.overall_score:.2f}/10)")
        use_cached_geval = True
    except Exception as e:
        print(f"  ⚠ G-Eval failed: {e}. Will use per-phase evaluation.")
        geval_scores_full = None
        use_cached_geval = False

    phase_evaluations = []

    # Evaluate each phase
    for phase_key, phase_data in phases.items():
        if phase_key == 'phase2_customers':
            # Handle customer sub-phases
            for customer in phase_data:
                conversation = customer['conversation']
                
                # Handle both old format (nested persona) and new format (flat fields)
                if 'persona' in customer and isinstance(customer['persona'], dict):
                    persona_name = customer['persona']['name']
                    persona_data = customer['persona']
                else:
                    persona_name = customer.get('persona_name', 'Unknown')
                    persona_data = {
                        'name': customer.get('persona_name', 'Unknown'),
                        'role': customer.get('persona_role', 'Unknown'),
                        'difficulty': customer.get('difficulty', 'Unknown')
                    }

                print(f"  ├─ {persona_name}...", end=" ")

                # 1. Compute automated metrics (using cached G-Eval if available)
                auto_metrics = compute_automated_metrics(
                    conversation,
                    customer['phase_name'],
                    persona_data,
                    use_cached=use_cached_geval,
                    cached_geval_scores=geval_scores_full
                )

                # 2. LLM evaluation
                llm_metrics, reasoning, strengths, weaknesses, assessment, examples = \
                    evaluate_phase_with_judge(
                        conversation,
                        customer,
                        judge_model
                    )

                # 3. Combine scores (50% automated + 50% LLM)
                final_score = (auto_metrics.automated_score * 0.5) + (llm_metrics.weighted_score * 0.5)

                phase_eval = PhaseEvaluation(
                    phase_name=customer['phase_name'],
                    persona_name=persona_name,
                    automated_metrics=auto_metrics,
                    llm_metrics=llm_metrics,
                    final_score=final_score,
                    strengths=strengths,
                    weaknesses=weaknesses,
                    assessment=assessment,
                    specific_examples=examples
                )
                
                phase_evaluations.append(phase_eval)
                print(f"Score: {final_score:.2f}/10")
        else:
            # Manager intro/debrief
            conversation = phase_data['conversation']

            # Handle both old format (nested persona) and new format (flat fields)
            if 'persona' in phase_data and isinstance(phase_data['persona'], dict):
                persona_name = phase_data['persona'].get('name', 'Manager')
                persona_data = phase_data['persona']
            else:
                persona_name = phase_data.get('persona_name', 'Manager')
                persona_data = {
                    'name': phase_data.get('persona_name', 'Manager'),
                    'role': phase_data.get('persona_role', 'Manager'),
                    'difficulty': phase_data.get('difficulty', 'Unknown')
                }

            print(f"  ├─ {persona_name} ({phase_key})...", end=" ")

            # 1. Automated metrics (using cached G-Eval if available)
            auto_metrics = compute_automated_metrics(
                conversation,
                phase_key,
                persona_data,
                use_cached=use_cached_geval,
                cached_geval_scores=geval_scores_full
            )
            
            # 2. LLM evaluation
            llm_metrics, reasoning, strengths, weaknesses, assessment, examples = \
                evaluate_phase_with_judge(
                    conversation,
                    phase_data,
                    judge_model
                )
            
            # 3. Combine
            final_score = (auto_metrics.automated_score * 0.5) + (llm_metrics.weighted_score * 0.5)
            
            phase_eval = PhaseEvaluation(
                phase_name=phase_key,
                persona_name=persona_name,
                automated_metrics=auto_metrics,
                llm_metrics=llm_metrics,
                final_score=final_score,
                strengths=strengths,
                weaknesses=weaknesses,
                assessment=assessment,
                specific_examples=examples
            )
            
            phase_evaluations.append(phase_eval)
            print(f"Score: {final_score:.2f}/10")
    
    # Average metrics across phases
    avg_auto = _average_automated_metrics([pe.automated_metrics for pe in phase_evaluations])
    avg_llm = _average_llm_metrics([pe.llm_metrics for pe in phase_evaluations])

    # Overall hybrid score (will be updated with pairwise results later)
    overall_score = sum(pe.final_score for pe in phase_evaluations) / len(phase_evaluations)

    # Performance by type
    perf_by_type = {
        'manager_intro': sum(pe.final_score for pe in phase_evaluations if 'intro' in pe.phase_name) / max(sum(1 for pe in phase_evaluations if 'intro' in pe.phase_name), 1),
        'customer_interactions': sum(pe.final_score for pe in phase_evaluations if 'customer' in pe.phase_name) / max(sum(1 for pe in phase_evaluations if 'customer' in pe.phase_name), 1),
        'manager_debrief': sum(pe.final_score for pe in phase_evaluations if 'debrief' in pe.phase_name) / max(sum(1 for pe in phase_evaluations if 'debrief' in pe.phase_name), 1),
    }

    # Analyze comprehensive strengths/weaknesses at model level (data-driven)
    print(f"  └─ Analyzing overall strengths/weaknesses...")
    top_strengths, top_weaknesses = analyze_model_strengths_weaknesses(phase_evaluations, model_id)
    
    # Deployment recommendation based on hybrid score
    if overall_score >= 7.5:
        recommendation = "HIGHLY SUITABLE"
        reasoning = f"Strong hybrid score ({overall_score:.2f}/10) with good automated metrics and LLM evaluation. Recommended for production deployment."
    elif overall_score >= 6.0:
        recommendation = "SUITABLE"
        reasoning = f"Adequate performance ({overall_score:.2f}/10) but some areas need refinement before full production deployment."
    elif overall_score >= 4.5:
        recommendation = "NEEDS IMPROVEMENT"
        reasoning = f"Moderate score ({overall_score:.2f}/10) indicates significant gaps. Not recommended for production without improvements."
    else:
        recommendation = "NOT RECOMMENDED"
        reasoning = f"Low score ({overall_score:.2f}/10) indicates fundamental issues. Significant work needed before deployment consideration."
    
    # Pairwise comparisons (populated later)
    pairwise_wins = 0
    pairwise_losses = 0
    pairwise_ties = 0
    
    return JourneyEvaluation(
        model_id=model_id,
        work_sample="Contact Centre Assessment",
        phase_evaluations=phase_evaluations,
        overall_automated=avg_auto,
        overall_llm_metrics=avg_llm,
        overall_score=overall_score,
        pairwise_wins=pairwise_wins,
        pairwise_losses=pairwise_losses,
        pairwise_ties=pairwise_ties,
        pairwise_win_rate=0.0,
        top_strengths=top_strengths,
        top_weaknesses=top_weaknesses,
        deployment_recommendation=recommendation,
        reasoning=reasoning,
        performance_by_type=perf_by_type,
        evaluated_at=datetime.now().isoformat(),
        judge_model=JUDGE_MODEL
    )


def _average_automated_metrics(metrics_list: List[AutomatedMetrics]) -> AutomatedMetrics:
    """Average automated metrics across phases"""
    if not metrics_list:
        return AutomatedMetrics(0, 0, 0, 0, 0, 0, 0, 0)

    n = len(metrics_list)
    return AutomatedMetrics(
        response_relevance=sum(m.response_relevance for m in metrics_list) / n,
        specificity_score=sum(m.specificity_score for m in metrics_list) / n,
        lexical_diversity=sum(m.lexical_diversity for m in metrics_list) / n,
        repetition_penalty=sum(m.repetition_penalty for m in metrics_list) / n,
        conciseness_score=sum(m.conciseness_score for m in metrics_list) / n,
        natural_flow_score=sum(m.natural_flow_score for m in metrics_list) / n,
        hallucination_score=sum(m.hallucination_score for m in metrics_list) / n,
        automated_score=sum(m.automated_score for m in metrics_list) / n
    )


def _average_llm_metrics(metrics_list: List[DetailedMetrics]) -> DetailedMetrics:
    """Average LLM metrics across phases"""
    if not metrics_list:
        return DetailedMetrics(5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5.0)
    
    n = len(metrics_list)
    return DetailedMetrics(
        contextual_understanding=sum(m.contextual_understanding for m in metrics_list) / n,
        instruction_adherence=sum(m.instruction_adherence for m in metrics_list) / n,
        conversational_naturalness=sum(m.conversational_naturalness for m in metrics_list) / n,
        empathy_tone=sum(m.empathy_tone for m in metrics_list) / n,
        actionability=sum(m.actionability for m in metrics_list) / n,
        factual_accuracy=sum(m.factual_accuracy for m in metrics_list) / n,
        robustness=sum(m.robustness for m in metrics_list) / n,
        controllability=sum(m.controllability for m in metrics_list) / n,
        latency=sum(m.latency for m in metrics_list) / n,
        cost_efficiency=sum(m.cost_efficiency for m in metrics_list) / n,
        scalability=sum(m.scalability for m in metrics_list) / n,
        weighted_score=sum(m.weighted_score for m in metrics_list) / n
    )


def run_pairwise_comparisons(
    journeys: List[Dict],
    judge_model: BedrockModel
) -> List[PairwiseComparison]:
    """Run all pairwise comparisons between models"""
    
    comparisons = []
    model_ids = [j['model_id'] for j in journeys]
    
    print("\n🔄 Running pairwise comparisons...")
    
    # Compare each pair
    for i, journey_a in enumerate(journeys):
        for journey_b in journeys[i+1:]:
            model_a = journey_a['model_id']
            model_b = journey_b['model_id']
            
            print(f"  ├─ {model_a.split('/')[-1]} vs {model_b.split('/')[-1]}")
            
            # Compare on each phase
            phase_comparisons = []
            
            # Get matching phases
            for phase_key_a, phase_data_a in journey_a['phases'].items():
                phase_data_b = journey_b['phases'].get(phase_key_a)
                
                if not phase_data_b:
                    continue
                
                if phase_key_a == 'phase2_customers':
                    # Compare each customer
                    for cust_a in phase_data_a:
                        # Get persona name from either format
                        if 'persona' in cust_a and isinstance(cust_a['persona'], dict):
                            persona_name_a = cust_a['persona']['name']
                        else:
                            persona_name_a = cust_a.get('persona_name', 'Unknown')

                        # Find matching customer in B
                        cust_b = None
                        for c in phase_data_b:
                            if 'persona' in c and isinstance(c['persona'], dict):
                                persona_name_b = c['persona']['name']
                            else:
                                persona_name_b = c.get('persona_name', 'Unknown')

                            if persona_name_b == persona_name_a:
                                cust_b = c
                                break
                        if cust_b:
                            comparison = pairwise_compare_phases(
                                cust_a['conversation'],
                                cust_b['conversation'],
                                cust_a,
                                model_a,
                                model_b,
                                judge_model
                            )
                            phase_comparisons.append(comparison)
                else:
                    # Manager phases
                    comparison = pairwise_compare_phases(
                        phase_data_a['conversation'],
                        phase_data_b['conversation'],
                        phase_data_a,
                        model_a,
                        model_b,
                        judge_model
                    )
                    phase_comparisons.append(comparison)
            
            # Aggregate phase comparisons
            a_wins = sum(1 for c in phase_comparisons if c.winner == 'model_a')
            b_wins = sum(1 for c in phase_comparisons if c.winner == 'model_b')
            ties = sum(1 for c in phase_comparisons if c.winner == 'tie')
            
            if a_wins > b_wins:
                overall_winner = 'model_a'
            elif b_wins > a_wins:
                overall_winner = 'model_b'
            else:
                overall_winner = 'tie'
            
            avg_confidence = sum(c.confidence for c in phase_comparisons) / len(phase_comparisons)

            overall_comparison = PairwiseComparison(
                model_a=model_a,
                model_b=model_b,
                winner=overall_winner,
                confidence=avg_confidence,
                reasoning=f"Model A won {a_wins} phases, Model B won {b_wins} phases, {ties} ties.",
                key_differences=[]  # Removed to save time
            )
            
            comparisons.append(overall_comparison)
    
    return comparisons


def update_pairwise_stats(
    evaluations: List[JourneyEvaluation],
    comparisons: List[PairwiseComparison]
):
    """Update win/loss stats based on pairwise comparisons and incorporate into overall score"""
    
    for eval in evaluations:
        wins = 0
        losses = 0
        ties = 0
        
        for comp in comparisons:
            if eval.model_id == comp.model_a:
                if comp.winner == 'model_a':
                    wins += 1
                elif comp.winner == 'model_b':
                    losses += 1
                else:
                    ties += 1
            elif eval.model_id == comp.model_b:
                if comp.winner == 'model_b':
                    wins += 1
                elif comp.winner == 'model_a':
                    losses += 1
                else:
                    ties += 1
        
        total_matches = wins + losses + ties
        eval.pairwise_wins = wins
        eval.pairwise_losses = losses
        eval.pairwise_ties = ties
        eval.pairwise_win_rate = wins / total_matches if total_matches > 0 else 0.0
        
        # Incorporate pairwise performance into overall score
        # Formula: 70% hybrid score + 30% pairwise performance
        # This ensures both G-Eval/LLM metrics AND pairwise comparisons influence final ranking
        pairwise_score = eval.pairwise_win_rate * 10  # Convert win rate to 0-10 scale
        eval.overall_score = (eval.overall_score * 0.7) + (pairwise_score * 0.3)


def evaluate_all_journeys(
    journeys: List[Dict],
    output_file: str = "journey_evaluations_hybrid.json"
) -> List[JourneyEvaluation]:
    """Main evaluation function with hybrid approach"""
    
    print("\n" + "="*80)
    print("SOVA ASSESSMENT - LLM-AS-A-JUDGE EVALUATION")
    print("70% LLM Judge (50% G-Eval + 50% Custom) + 30% Pairwise")
    print("="*80)
    
    # Initialize judge
    judge_model = BedrockModel(
        model_id=JUDGE_MODEL,
        region=AWS_REGION
    )
    
    # Evaluate each journey
    evaluations = []
    for journey in journeys:
        evaluation = evaluate_journey_hybrid(journey, judge_model, journeys)
        evaluations.append(evaluation)
    
    # Run pairwise comparisons
    comparisons = run_pairwise_comparisons(journeys, judge_model)
    
    # Update pairwise stats
    update_pairwise_stats(evaluations, comparisons)
    
    # Save results
    results_dict = {
        'evaluations': [asdict(e) for e in evaluations],
        'pairwise_comparisons': [asdict(c) for c in comparisons],
        'metadata': {
            'assessment_type': 'SOVA Assessment',
            'judge_model': JUDGE_MODEL,
            'evaluation_method': 'LLM-as-a-Judge (70%) + Pairwise (30%)',
            'llm_judge_breakdown': '50% G-Eval Metrics + 50% Custom Metrics',
            'timestamp': datetime.now().isoformat()
        }
    }
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results_dict, f, indent=2, ensure_ascii=False)
    
    print(f"\n✅ Evaluations saved to {output_file}")
    
    return evaluations


# ============================================================================
# REPORTING
# ============================================================================

def generate_summary_report(results: List[JourneyEvaluation]) -> str:
    """Generate enhanced report with hybrid metrics"""
    
    report = []
    report.append("="*80)
    report.append("SOVA ASSESSMENT - EVALUATION REPORT")
    report.append("LLM-as-a-Judge: 70% (G-Eval 50% + Custom 50%) | Pairwise: 30%")
    report.append("="*80)
    report.append("")
    
    # Sort by overall score
    results_sorted = sorted(results, key=lambda x: x.overall_score, reverse=True)
    
    # Summary stats
    scores = [r.overall_score for r in results]
    report.append(f"Total Models Evaluated: {len(results)}")
    report.append(f"Average Score: {sum(scores)/len(scores):.2f}/10")
    report.append(f"Highest Score: {max(scores):.2f}/10")
    report.append(f"Lowest Score: {min(scores):.2f}/10")
    report.append(f"Score Range: {max(scores) - min(scores):.2f} points")
    report.append("")
    
    report.append(f"Assessment Type: SOVA")
    report.append(f"Evaluation Method: LLM-as-a-Judge + Pairwise")
    report.append(f"Judge Model: {JUDGE_MODEL}")
    report.append("")
    
    report.append("="*80)
    report.append("MODEL RANKINGS")
    report.append("="*80)
    report.append("")
    
    for rank, result in enumerate(results_sorted, 1):
        medal = {1: "🥇", 2: "🥈", 3: "🥉"}.get(rank, "  ")
        model_short = result.model_id.split('/')[-1] if '/' in result.model_id else result.model_id
        
        report.append(f"{medal} Rank {rank}: {model_short}")
        report.append(f"   Overall Score: {result.overall_score:.2f}/10")
        report.append(f"   - LLM-as-a-Judge Score: {(result.overall_automated.automated_score * 0.5) + (result.overall_llm_metrics.weighted_score * 0.5):.2f}/10 (70% weight)")
        report.append(f"     • G-Eval Metrics: {result.overall_automated.automated_score:.2f}/10 (50%)")
        report.append(f"     • Custom Metrics: {result.overall_llm_metrics.weighted_score:.2f}/10 (50%)")
        report.append(f"   - Pairwise Performance: {result.pairwise_win_rate*10:.2f}/10 (30% weight)")
        report.append(f"   Pairwise Record: {result.pairwise_wins}W-{result.pairwise_losses}L-{result.pairwise_ties}T (Win Rate: {result.pairwise_win_rate*100:.1f}%)")
        report.append(f"   Recommendation: {result.deployment_recommendation}")
        report.append("")
        
        # G-Eval metrics breakdown
        report.append(f"   📊 G-EVAL METRICS (LLM Judge):")
        auto = result.overall_automated
        report.append(f"      • Response Relevance: {auto.response_relevance:.1f}/10")
        report.append(f"      • Specificity Score: {auto.specificity_score:.1f}/10")
        report.append(f"      • Lexical Diversity: {auto.lexical_diversity:.1f}/10")
        report.append(f"      • Repetition Penalty: {auto.repetition_penalty:.1f}/10")
        report.append(f"      • Conciseness Score: {auto.conciseness_score:.1f}/10")
        report.append(f"      • Natural Flow: {auto.natural_flow_score:.1f}/10")
        report.append(f"      • Hallucination Check: {auto.hallucination_score:.3f}")
        report.append("")

        # Custom metrics breakdown
        report.append(f"   🎯 CUSTOM METRICS (LLM Judge):")
        llm = result.overall_llm_metrics
        report.append(f"      Conversational Quality (50%):")
        report.append(f"        • Context Understanding: {llm.contextual_understanding:.2f}/10")
        report.append(f"        • Instruction Adherence: {llm.instruction_adherence:.2f}/10")
        report.append(f"        • Naturalness: {llm.conversational_naturalness:.2f}/10")
        report.append(f"        • Empathy/Tone: {llm.empathy_tone:.2f}/10")
        report.append(f"        • Actionability: {llm.actionability:.2f}/10")
        report.append(f"      Reliability & Control (30%):")
        report.append(f"        • Factual Accuracy: {llm.factual_accuracy:.2f}/10")
        report.append(f"        • Robustness: {llm.robustness:.2f}/10")
        report.append(f"        • Controllability: {llm.controllability:.2f}/10")
        report.append(f"      Operational (20%):")
        report.append(f"        • Latency: {llm.latency:.2f}/10")
        report.append(f"        • Cost Efficiency: {llm.cost_efficiency:.2f}/10")
        report.append(f"        • Scalability: {llm.scalability:.2f}/10")
        report.append("")
        
        # Strengths and weaknesses
        report.append(f"   ✅ TOP STRENGTHS:")
        for i, strength in enumerate(result.top_strengths[:3], 1):
            report.append(f"      {i}. {strength}")
        report.append("")
        
        report.append(f"   ⚠️  TOP WEAKNESSES:")
        for i, weakness in enumerate(result.top_weaknesses[:3], 1):
            report.append(f"      {i}. {weakness}")
        report.append("")
        
        report.append("-"*80)
        report.append("")
    
    report.append("="*80)
    report.append("KEY INSIGHTS")
    report.append("="*80)
    report.append("")
    
    winner = results_sorted[0]
    report.append(f"🏆 OVERALL WINNER: {winner.model_id}")
    report.append(f"   Final Score: {winner.overall_score:.2f}/10")
    report.append(f"   Pairwise Win Rate: {winner.pairwise_win_rate*100:.1f}%")
    report.append("")
    
    report.append(f"📊 EVALUATION METHODOLOGY:")
    report.append(f"   • LLM-as-a-Judge (70% of final score):")
    report.append(f"     - G-Eval Metrics (50%): Chain-of-thought evaluation across 7 dimensions")
    report.append(f"     - Custom Metrics (50%): Calibrated evaluation across 11 metrics")
    report.append(f"   • Pairwise Comparisons (30% of final score): Head-to-head matchups")
    report.append(f"   • Final Score: 70% LLM Judge + 30% Pairwise Performance")
    report.append("")
    
    report.append("="*80)
    report.append("END OF REPORT")
    report.append("="*80)
    
    return "\n".join(report)


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    import sys

    # Configure paths for cross-platform compatibility
    BASE_DIR = Path(__file__).parent
    OUTPUTS_DIR = BASE_DIR / "outputs"
    UPLOADS_DIR = BASE_DIR / "uploads"

    # Create directories if they don't exist
    OUTPUTS_DIR.mkdir(exist_ok=True)
    UPLOADS_DIR.mkdir(exist_ok=True)

    journeys = None
    use_existing = False

    # Check for command line argument first
    if len(sys.argv) > 1:
        journey_file = sys.argv[1]
        print(f"📂 Loading journeys from command line argument: {journey_file}")
        with open(journey_file, 'r', encoding='utf-8') as f:
            journeys = json.load(f)
    else:
        # Look for existing journey files
        output_files = list(OUTPUTS_DIR.glob("contact_centre_journeys_*.json"))
        upload_files = list(UPLOADS_DIR.glob("contact_centre_journeys_*.json"))
        all_files = output_files + upload_files

        if all_files:
            # Sort by modification time, most recent first
            all_files.sort(key=lambda f: f.stat().st_mtime, reverse=True)

            print("\n" + "="*80)
            print("FOUND EXISTING JOURNEY FILES")
            print("="*80)
            print(f"\nFound {len(all_files)} existing journey file(s):")
            for i, file in enumerate(all_files[:5], 1):  # Show up to 5 most recent
                file_time = datetime.fromtimestamp(file.stat().st_mtime).strftime('%Y-%m-%d %H:%M:%S')
                print(f"  {i}. {file.name}")
                print(f"     Modified: {file_time}")

            if len(all_files) > 5:
                print(f"  ... and {len(all_files) - 5} more")

            print("\n" + "="*80)
            choice = input("\n🔄 Use existing journey file? (y/n): ").lower().strip()

            if choice == 'y':
                # If multiple files, ask which one
                if len(all_files) > 1:
                    print("\nSelect a file:")
                    print("  1. Most recent (recommended)")
                    for i in range(2, min(6, len(all_files) + 1)):
                        print(f"  {i}. {all_files[i-1].name}")

                    file_choice = input(f"\nEnter choice (1-{min(5, len(all_files))}), or press ENTER for most recent: ").strip()

                    if file_choice == "" or file_choice == "1":
                        journey_file = str(all_files[0])
                    else:
                        try:
                            idx = int(file_choice) - 1
                            if 0 <= idx < len(all_files):
                                journey_file = str(all_files[idx])
                            else:
                                print("Invalid choice, using most recent file.")
                                journey_file = str(all_files[0])
                        except ValueError:
                            print("Invalid input, using most recent file.")
                            journey_file = str(all_files[0])
                else:
                    journey_file = str(all_files[0])

                print(f"\n📂 Loading journeys from: {journey_file}")
                with open(journey_file, 'r', encoding='utf-8') as f:
                    journeys = json.load(f)
                print(f"✅ Loaded {len(journeys)} journey(s)")
                use_existing = True
            else:
                print("\n📝 Generating new journeys from Phase 1...")
        else:
            print("\n⚠️  No existing journey files found.")
            print("📝 Generating new journeys from Phase 1...")

    # If no existing file was loaded, generate new journeys
    if journeys is None:
        try:
            from phase1 import generate_all_journeys, MODELS_TO_EVALUATE

            print("\n" + "="*80)
            print("GENERATING NEW JOURNEYS")
            print("="*80)

            journeys = generate_all_journeys(MODELS_TO_EVALUATE)

            # Save the newly generated journeys
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            journey_file = str(OUTPUTS_DIR / f"contact_centre_journeys_{timestamp}.json")

            with open(journey_file, 'w', encoding='utf-8') as f:
                json.dump(journeys, f, indent=2, ensure_ascii=False)

            print(f"\n✅ Generated {len(journeys)} journey(s)")
            print(f"   Saved to: {journey_file}")

        except ImportError as e:
            print(f"\n❌ Error: Could not import phase1.py - {e}")
            print("Please ensure phase1.py exists in the same directory.")
            sys.exit(1)
        except Exception as e:
            print(f"\n❌ Error generating journeys: {e}")
            import traceback
            traceback.print_exc()
            sys.exit(1)

    # Evaluate
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_file = str(OUTPUTS_DIR / f"journey_evaluations_hybrid_{timestamp}.json")

    results = evaluate_all_journeys(
        journeys=journeys,
        output_file=output_file
    )

    # Generate report
    report = generate_summary_report(results)
    print("\n" + report)

    # Save text report
    report_file = str(OUTPUTS_DIR / f"evaluation_report_hybrid_{timestamp}.txt")
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write(report)

    print(f"\n✅ Text report saved to: {report_file}")

    # Ask if user wants PDF report
    print("\n" + "="*80)
    generate_pdf = input("📄 Generate PDF report? (y/n): ").lower().strip()

    if generate_pdf == 'y':
        try:
            from report_generator import generate_pdf_report

            print("\n📊 Generating PDF report...")
            pdf_path = str(OUTPUTS_DIR / f"evaluation_report_hybrid_{timestamp}.pdf")

            generate_pdf_report(results, timestamp, output_path=pdf_path)

            print(f"✅ PDF report saved to: {pdf_path}")

        except ImportError:
            print("❌ Error: reportlab not installed.")
            print("   Install with: pip install reportlab")
        except Exception as e:
            print(f"❌ Error generating PDF: {e}")
            import traceback
            traceback.print_exc()
    else:
        print("⏭️  Skipping PDF generation.")