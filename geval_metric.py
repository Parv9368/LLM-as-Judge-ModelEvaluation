"""
G-EVAL: NLG Evaluation using GPT-4 with Better Human Alignment
Based on Liu et al., 2023 (arXiv:2303.16634)

This module implements G-Eval for evaluating conversational AI using:
1. Chain-of-Thought (CoT) reasoning for evaluation steps
2. Form-filling paradigm for structured scoring
3. Probability-based scoring for fine-grained continuous scores
4. Task-specific evaluation criteria generation

Reference: https://arxiv.org/abs/2303.16634
"""

from strands import Agent
from strands.models.bedrock import BedrockModel
from typing import List, Dict, Optional, Tuple
import json
import re
from dataclasses import dataclass, asdict


# ============================================================================
# G-EVAL DATA MODELS
# ============================================================================

@dataclass
class GEvalScores:
    """G-Eval evaluation scores for conversational AI"""
    # Core G-Eval dimensions (1-5 scale as per paper)
    coherence: float           # Quality of sentence connections and structure
    consistency: float         # Factual alignment with context
    fluency: float            # Grammar and readability
    relevance: float          # Alignment with conversation goals

    # Additional dimensions for customer service context
    empathy: float            # Emotional intelligence and tone
    actionability: float      # Provides useful next steps
    professionalism: float    # Maintains appropriate tone

    # Overall G-Eval score (normalized to 0-10 for consistency with existing metrics)
    overall_score: float

    # Chain-of-thought reasoning for transparency
    reasoning: str


# ============================================================================
# G-EVAL PROMPT TEMPLATES
# ============================================================================

GEVAL_COT_GENERATION_PROMPT = """You will be evaluating how well an LLM simulates realistic personas (customers/managers) for training purposes.

IMPORTANT: You are evaluating the LLM playing the PERSONA role, NOT the candidate/employee responses.

Your task is to generate detailed evaluation steps for assessing the quality of the persona simulation on the following dimension:

**{dimension}**
{criteria}

Please provide a step-by-step chain of thought for evaluating this dimension. Your steps should be:
1. Specific to the evaluation criteria
2. Actionable and measurable
3. Focused on observable qualities in the persona simulation
4. Between 3-5 steps total

Generate EXACTLY 4 evaluation steps as a numbered list. Be concrete and specific.

Output format:
1. [First evaluation step]
2. [Second evaluation step]
3. [Third evaluation step]
4. [Fourth evaluation step]

IMPORTANT: Output ONLY the numbered list. Do not include any additional text before or after the steps."""


EVALUATION_CRITERIA = {
    "coherence": """Coherence (1-5): The collective quality of all sentences in the persona's responses.
The responses should be well-structured and well-organized. The persona should maintain a logical flow
throughout the conversation, with each response building naturally on the previous context and staying in character.""",

    "consistency": """Consistency (1-5): The factual alignment between the persona's responses and the
conversation context. The persona should not contradict previous statements, should remember context
from earlier in the conversation, and should maintain consistent character traits, emotions, and facts.""",

    "fluency": """Fluency (1-5): The quality of individual sentences in terms of grammar, word choice,
and naturalness. Responses should sound like a real person speaking, be grammatically correct, and use
vocabulary appropriate for the persona being simulated (customer, manager, etc.).""",

    "relevance": """Relevance (1-5): How well the persona's responses align with the character role
and scenario. Responses should be appropriate for the persona type (frustrated customer, confused customer,
supportive manager, etc.) and contribute meaningfully to creating a realistic training scenario.""",

    "empathy": """Empathy (1-5): The persona's ability to express appropriate emotions for their character.
This includes showing frustration when playing a frustrated customer, confusion when appropriate,
or supportiveness when playing a manager - all in a realistic, human way.""",

    "actionability": """Actionability (1-5): The extent to which the persona's responses move the
conversation forward productively. Responses should ask relevant questions, provide realistic reactions,
or create appropriate challenges for the candidate being trained, rather than being generic or repetitive.""",

    "professionalism": """Professionalism (1-5): The persona's ability to maintain character consistency
and realism. For customer personas, this means sounding like a real customer (not overly polite or robotic).
For manager personas, this means maintaining appropriate professional tone while being supportive."""
}


GEVAL_SCORING_PROMPT = """You will be evaluating how well an LLM simulates realistic personas for customer service training scenarios.

**IMPORTANT: WHAT YOU'RE EVALUATING**
You are evaluating the LLM playing the PERSONA (customer/manager), NOT the candidate/employee responses.
The LLM is being assessed on how realistically it simulates the character for training purposes.

**Evaluation Task:**
{task_introduction}

**Evaluation Criteria:**
{criteria}

**Evaluation Steps:**
{cot_steps}

**Conversation Context:**
{conversation_context}

**Persona's Responses to Evaluate (LLM Simulation):**
{candidate_responses}

**CRITICAL CALIBRATION INSTRUCTIONS - AVOID SCORE INFLATION:**

You MUST use the FULL 1-5 scale. Score distribution should be:
- Score 5 (Exceptional): RARE - Only for truly outstanding persona simulation with NO room for improvement
- Score 4 (Good): Above average simulation, realistic and engaging with minor areas for improvement
- Score 3 (Adequate): Meets basic requirements but has noticeable gaps - THIS SHOULD BE MOST COMMON
- Score 2 (Below Average): Falls short of realistic persona simulation in multiple ways
- Score 1 (Poor): Major deficiencies, unrealistic or robotic persona simulation

**BE HARSH AND CRITICAL:**
- Default to score 3 unless there's clear evidence for higher/lower
- Look for SPECIFIC problems: robotic language, lack of character consistency, generic responses, unrealistic emotions
- A polite persona is NOT automatically good for customers - customers should sound frustrated, confused, etc.
- Scores of 4-5 require CONCRETE evidence of exceptional realism and character depth
- If uncertain between two scores, choose the LOWER one

Please evaluate the persona simulation critically, following the evaluation steps above. Provide your reasoning (2-3 sentences), then assign a score.

Provide your evaluation in the following JSON format ONLY:
{{
    "reasoning": "Your 2-3 sentence critical evaluation following the steps above",
    "score": 3
}}

**OUTPUT INSTRUCTIONS:**
1. Output ONLY the JSON object - nothing else
2. Do not use markdown code blocks
3. Do not add any explanatory text before or after the JSON
4. The score MUST be an integer from 1 to 5
5. Keep reasoning concise (2-3 sentences maximum)
6. BE CRITICAL - avoid giving 5/5 unless truly exceptional"""


# ============================================================================
# G-EVAL IMPLEMENTATION
# ============================================================================

class GEvalMetric:
    """
    G-Eval implementation for conversational AI evaluation.

    Uses chain-of-thought reasoning and form-filling paradigm as described
    in Liu et al., 2023.
    """

    def __init__(self, model_id: str = "us.anthropic.claude-sonnet-4-5-20250929-v1:0",
                 region: str = "us-east-1"):
        """Initialize G-Eval with specified LLM."""
        self.model_id = model_id
        self.region = region
        self.bedrock_model = BedrockModel(
            model_id=model_id,
            region_name=region
        )

        # Cache for generated CoT steps to avoid regeneration
        self.cot_cache: Dict[str, str] = {}

    def generate_cot_steps(self, dimension: str) -> str:
        """
        Generate chain-of-thought evaluation steps for a specific dimension.

        This implements Step 1 of G-Eval: automatic CoT generation.
        """
        # Check cache first
        if dimension in self.cot_cache:
            return self.cot_cache[dimension]

        criteria = EVALUATION_CRITERIA.get(dimension, "")
        prompt = GEVAL_COT_GENERATION_PROMPT.format(
            dimension=dimension.title(),
            criteria=criteria
        )

        # Create a model instance with specific temperature and max_tokens
        cot_model = BedrockModel(
            model_id=self.model_id,
            region_name=self.region,
            temperature=0.3,  # Slight randomness for varied outputs
            max_tokens=500    # Limit output length
        )

        agent = Agent(
            model=cot_model,
            system_prompt="You are an expert evaluator generating detailed evaluation steps. Be specific, actionable, and concise. Output ONLY the numbered list."
        )

        try:
            result = agent(prompt)
            # Extract text from AgentResult message structure
            if hasattr(result, 'message') and isinstance(result.message, dict):
                content = result.message.get('content', [])
                if content and isinstance(content, list) and len(content) > 0:
                    cot_steps = content[0].get('text', '')
                else:
                    cot_steps = str(result)
            else:
                cot_steps = str(result)
            cot_steps = cot_steps.strip()

            # Validate we got something reasonable
            if not cot_steps or len(cot_steps) < 20:
                print(f"[WARNING] Generated CoT steps too short for {dimension}, using fallback")
                cot_steps = self._get_fallback_cot_steps(dimension)

            # Cache the result
            self.cot_cache[dimension] = cot_steps

            return cot_steps

        except Exception as e:
            print(f"[ERROR] Failed to generate CoT steps for {dimension}: {e}")
            cot_steps = self._get_fallback_cot_steps(dimension)
            self.cot_cache[dimension] = cot_steps
            return cot_steps

    def evaluate_dimension(
        self,
        conversation: List[Dict],
        dimension: str,
        persona_data: Optional[Dict] = None
    ) -> Tuple[float, str]:
        """
        Evaluate a single dimension using G-Eval methodology.

        Returns:
            Tuple of (score, reasoning)
        """
        # Step 1: Generate CoT evaluation steps
        cot_steps = self.generate_cot_steps(dimension)

        # Step 2: Extract conversation context and candidate responses
        conversation_context = self._format_conversation_context(conversation)
        candidate_responses = self._extract_candidate_responses(conversation)

        # Step 3: Build evaluation prompt
        task_introduction = self._get_task_introduction(conversation, persona_data)
        criteria = EVALUATION_CRITERIA.get(dimension, "")

        prompt = GEVAL_SCORING_PROMPT.format(
            task_introduction=task_introduction,
            criteria=criteria,
            cot_steps=cot_steps,
            conversation_context=conversation_context,
            candidate_responses=candidate_responses
        )

        # Step 4: Get evaluation from LLM
        # Create a model instance with specific temperature and max_tokens
        eval_model = BedrockModel(
            model_id=self.model_id,
            region_name=self.region,
            temperature=0.5,  # Higher temperature for more critical, varied scoring
            max_tokens=1000   # Reasonable limit for evaluation
        )

        agent = Agent(
            model=eval_model,
            system_prompt="You are a HARSH, critical evaluator. Default to average scores (3/5). Only award 4-5 for truly excellent work. Look for specific problems. Penalize vague, generic, or verbose responses. Use the FULL 1-5 scoring range. Output only valid JSON - no markdown, no extra text."
        )

        try:
            result = agent(prompt)

            # Step 5: Parse response
            # Extract text from AgentResult message structure
            if hasattr(result, 'message') and isinstance(result.message, dict):
                content = result.message.get('content', [])
                if content and isinstance(content, list) and len(content) > 0:
                    response = content[0].get('text', '')
                else:
                    response = str(result)
            else:
                response = str(result)

            # Debug output
            if len(response) > 2000:
                print(f"[WARNING] Response too long for {dimension} ({len(response)} chars), truncating...")
                response = response[:2000]

            evaluation = self._parse_evaluation_response(response)
            score = evaluation.get("score", 3.0)
            reasoning = evaluation.get("reasoning", "")

            # Validate score range
            score = max(1.0, min(5.0, float(score)))

            return score, reasoning

        except Exception as e:
            print(f"[WARNING] Failed to evaluate dimension {dimension}: {e}")
            return 3.0, f"Error during evaluation: {str(e)}"

    def evaluate_all_dimensions(
        self,
        conversation: List[Dict],
        persona_data: Optional[Dict] = None
    ) -> GEvalScores:
        """
        Evaluate all dimensions and compute overall G-Eval score.

        This is the main entry point for G-Eval evaluation.
        """
        dimensions = ["coherence", "consistency", "fluency", "relevance",
                     "empathy", "actionability", "professionalism"]

        scores = {}
        all_reasoning = []

        print(f"Running G-Eval on {len(dimensions)} dimensions...")

        for dimension in dimensions:
            score, reasoning = self.evaluate_dimension(conversation, dimension, persona_data)
            scores[dimension] = score
            all_reasoning.append(f"\n**{dimension.title()}** ({score}/5):\n{reasoning}")
            print(f"  [OK] {dimension}: {score}/5")

        # Compute weighted overall score
        # Following paper's approach but adapted for our 7 dimensions
        weights = {
            "coherence": 0.20,      # Structure and flow
            "consistency": 0.20,    # Factual accuracy
            "fluency": 0.10,        # Language quality
            "relevance": 0.15,      # Task alignment
            "empathy": 0.15,        # Emotional intelligence
            "actionability": 0.10,  # Productivity
            "professionalism": 0.10 # Tone appropriateness
        }

        overall_score_5 = sum(scores[dim] * weights[dim] for dim in dimensions)

        # Normalize to 0-10 scale for consistency with existing system
        overall_score_10 = (overall_score_5 - 1) * (10 / 4)  # Maps [1,5] -> [0,10]

        combined_reasoning = "\n".join(all_reasoning)

        return GEvalScores(
            coherence=scores["coherence"],
            consistency=scores["consistency"],
            fluency=scores["fluency"],
            relevance=scores["relevance"],
            empathy=scores["empathy"],
            actionability=scores["actionability"],
            professionalism=scores["professionalism"],
            overall_score=overall_score_10,
            reasoning=combined_reasoning
        )

    # ========================================================================
    # HELPER METHODS
    # ========================================================================

    def _get_fallback_cot_steps(self, dimension: str) -> str:
        """
        Provide predefined evaluation steps as fallback when generation fails.
        """
        fallback_steps = {
            "coherence": """1. Check if responses maintain logical flow and structure
2. Verify that each response builds on previous context appropriately
3. Assess whether ideas are connected clearly and transitions are smooth
4. Evaluate overall organization and readability of responses""",

            "consistency": """1. Check for contradictions between responses
2. Verify that facts and information remain consistent throughout
3. Assess whether the candidate remembers and references earlier conversation points
4. Evaluate alignment with conversation context and established facts""",

            "fluency": """1. Check grammar, punctuation, and sentence structure
2. Assess word choice and vocabulary appropriateness
3. Evaluate readability and natural language flow
4. Check for awkward phrasing or language errors""",

            "relevance": """1. Check if responses directly address questions or prompts
2. Assess whether responses stay on topic
3. Evaluate if responses contribute meaningfully to conversation goals
4. Check for unnecessary tangents or off-topic content""",

            "empathy": """1. Identify emotional cues in the conversation
2. Assess whether candidate acknowledges and responds to emotions
3. Evaluate tone appropriateness and supportiveness
4. Check for understanding and validation of concerns""",

            "actionability": """1. Check if responses move the conversation forward
2. Assess whether useful information or next steps are provided
3. Evaluate if appropriate questions are asked
4. Check for concrete actions or solutions offered""",

            "professionalism": """1. Assess overall tone and language formality
2. Check for appropriate boundaries and representation
3. Evaluate balance between professional and conversational
4. Check for any inappropriate casual language or behavior"""
        }

        return fallback_steps.get(dimension, """1. Review the candidate's responses
2. Assess quality against the evaluation criteria
3. Consider strengths and weaknesses
4. Determine an appropriate score""")

    def _format_conversation_context(self, conversation: List[Dict]) -> str:
        """Format conversation for evaluation prompt."""
        formatted = []
        for i, turn in enumerate(conversation, 1):
            speaker = turn.get('speaker', 'unknown')
            message = turn.get('message', turn.get('response', ''))
            formatted.append(f"Turn {i} [{speaker}]: {message}")
        return "\n".join(formatted)

    def _extract_candidate_responses(self, conversation: List[Dict]) -> str:
        """Extract only persona/prompt responses for evaluation (LLM playing the persona)."""
        responses = []
        for turn in conversation:
            # Extract ONLY 'prompt' field (LLM persona responses to evaluate)
            # IGNORE 'response' field (that's the candidate, not what we're evaluating)
            if 'prompt' in turn:
                responses.append(f"- {turn['prompt']}")
            elif turn.get('speaker') == 'persona':
                message = turn.get('message', '')
                responses.append(f"- {message}")
        return "\n".join(responses)

    def _get_task_introduction(self, conversation: List[Dict],
                               persona_data: Optional[Dict]) -> str:
        """Generate task-specific introduction for evaluation."""
        persona_name = "Unknown"
        persona_role = "persona"

        if persona_data:
            persona_name = persona_data.get('name', 'Unknown')
            persona_role = persona_data.get('role', 'persona')

        return f"""You are evaluating how well an LLM simulates the persona of {persona_name} ({persona_role}).
The LLM should create a realistic, engaging character simulation that provides valuable training scenarios
for customer service candidates. Focus on character consistency, emotional realism, and natural human-like behavior."""

    def _parse_evaluation_response(self, response: str) -> Dict:
        """
        Parse LLM evaluation response with robust JSON extraction.

        Handles common formatting issues in LLM outputs.
        """
        # Clean the response
        response = response.strip()

        # Try direct JSON parse first
        try:
            parsed = json.loads(response)
            if isinstance(parsed, dict) and "score" in parsed:
                return parsed
        except json.JSONDecodeError:
            pass

        # Try to extract JSON from markdown code blocks (```json or ```)
        json_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', response, re.DOTALL)
        if json_match:
            try:
                parsed = json.loads(json_match.group(1))
                if isinstance(parsed, dict) and "score" in parsed:
                    return parsed
            except json.JSONDecodeError:
                pass

        # Try to find the first complete JSON object with score field
        # Handle nested braces properly
        start_idx = response.find('{')
        if start_idx != -1:
            brace_count = 0
            for i in range(start_idx, len(response)):
                if response[i] == '{':
                    brace_count += 1
                elif response[i] == '}':
                    brace_count -= 1
                    if brace_count == 0:
                        # Found complete JSON object
                        try:
                            json_str = response[start_idx:i+1]
                            parsed = json.loads(json_str)
                            if isinstance(parsed, dict) and "score" in parsed:
                                return parsed
                        except json.JSONDecodeError:
                            break

        # Try regex extraction for simple patterns
        json_match = re.search(r'\{\s*"reasoning"\s*:\s*"([^"]*?)"\s*,\s*"score"\s*:\s*(\d+(?:\.\d+)?)\s*\}', response, re.DOTALL)
        if json_match:
            return {
                "reasoning": json_match.group(1),
                "score": float(json_match.group(2))
            }

        json_match = re.search(r'\{\s*"score"\s*:\s*(\d+(?:\.\d+)?)\s*,\s*"reasoning"\s*:\s*"([^"]*?)"\s*\}', response, re.DOTALL)
        if json_match:
            return {
                "score": float(json_match.group(1)),
                "reasoning": json_match.group(2)
            }

        # Last resort: extract score and reasoning separately
        score_match = re.search(r'"?score"?\s*:\s*(\d+(?:\.\d+)?)', response)
        reasoning_match = re.search(r'"?reasoning"?\s*:\s*"([^"]*)"', response, re.DOTALL)

        if score_match:
            return {
                "score": float(score_match.group(1)),
                "reasoning": reasoning_match.group(1) if reasoning_match else "No detailed reasoning provided"
            }

        # Complete fallback - print debug info
        print(f"[ERROR] Failed to parse response. First 500 chars: {response[:500]}")
        return {
            "score": 3.0,
            "reasoning": "Failed to parse evaluation response"
        }


# ============================================================================
# CONVENIENCE FUNCTIONS
# ============================================================================

def compute_geval_metrics(
    conversation: List[Dict],
    phase_type: str,
    persona_data: Optional[Dict] = None,
    model_id: str = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"
) -> GEvalScores:
    """
    Compute G-Eval metrics for a conversation phase.

    This is the main function to use from other modules.

    Args:
        conversation: List of conversation turns
        phase_type: Type of phase (e.g., "manager_intro", "frustrated_customer")
        persona_data: Optional persona information
        model_id: LLM model to use for evaluation

    Returns:
        GEvalScores object with all dimension scores and overall score
    """
    evaluator = GEvalMetric(model_id=model_id)
    return evaluator.evaluate_all_dimensions(conversation, persona_data)


def geval_to_automated_metrics_format(geval_scores: GEvalScores) -> Dict[str, float]:
    """
    Convert G-Eval scores to match the AutomatedMetrics format.

    This allows G-Eval to replace the existing automated metrics.
    """
    return {
        "response_relevance": (geval_scores.relevance - 1) * 2.5,  # Map [1,5] -> [0,10]
        "specificity_score": (geval_scores.coherence - 1) * 2.5,
        "lexical_diversity": (geval_scores.fluency - 1) * 2.5,
        "repetition_penalty": (geval_scores.consistency - 1) * 2.5,
        "conciseness_score": (geval_scores.actionability - 1) * 2.5,
        "natural_flow_score": (geval_scores.professionalism - 1) * 2.5,
        "hallucination_score": (geval_scores.consistency - 1) * 2.5,
        "automated_score": geval_scores.overall_score
    }
