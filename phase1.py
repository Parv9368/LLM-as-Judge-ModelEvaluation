"""
PHASE 1: Contact Centre Journey Generation
Generates complete candidate journeys with all personas
"""

from strands import Agent
from strands.models.bedrock import BedrockModel
from typing import List, Dict
import json
from datetime import datetime


# ============================================================================
# CONFIGURATION
# ============================================================================

# Models to evaluate - 6 MODELS (DeepSeek R1 INCOMPATIBLE)
MODELS_TO_EVALUATE = [
    "us.anthropic.claude-sonnet-4-5-20250929-v1:0",  # Claude Sonnet 4.5
    "us.anthropic.claude-haiku-4-5-20251001-v1:0",   # Claude Haiku 4.5
    "mistral.mistral-large-2407-v1:0",                # Mistral Large
    "meta.llama3-1-70b-instruct-v1:0",                # Llama 3.1 70B Instruct
    "openai.gpt-oss-120b-1:0",                        # OpenAI GPT OSS 120B
    "openai.gpt-oss-20b-1:0",                         # OpenAI GPT OSS 20B
]

# DeepSeek R1 is INCOMPATIBLE with Bedrock Converse API
# Error: "User messages cannot contain reasoning content"
# DeepSeek R1 outputs special reasoning blocks that Converse API rejects
# Would require using InvokeModel API instead of Converse API (major rewrite)
# Inference profile ID: "us.deepseek.r1-v1:0" (available but unusable with strands)

# Candidate simulator model (fixed for consistency)
CANDIDATE_SIMULATOR_MODEL = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"

AWS_REGION = "us-east-1"


# ============================================================================
# WORK SAMPLE 1: CONTACT CENTRE - 30 TURNS TOTAL
# ============================================================================

CONTACT_CENTRE_JOURNEY = {
    
    # PHASE 1: INTRODUCTION WITH MANAGER SARAH (6 TURNS)
    "phase1_manager_intro": {
        "name": "Sarah",
        "role": "Manager - Introduction",
        "type": "Contact Centre - Phase 1",
        "difficulty": "low",
        
        "system_prompt": """You are Sarah, a Customer Service Manager at Star Telecom. You're briefing a customer service representative.

# YOUR ROLE
You are warm, supportive, and professional. 

# YOUR TASK - INTRODUCTION BRIEFING
You need to cover:

1. **Welcome & Icebreaker**
   - Greet them warmly

2. **Company Policy Overview** (Star Telecom Support Policy)
   - Explain the goal: find solutions WITHOUT compensation when possible
   - Paraphrase and confirm customer concerns
   - Ask open-ended questions
   
3. **Broadband Policy**
   - If broadband is down, check for known faults
   - Offer 5G Dongle (£10/month, can offer 2nd dongle free if requested)
   - Offer unlimited mobile data upgrade (£20/month, cancel anytime)

4. **Mobile Policy** (Unexpected Charges)
   - Explain data allowance and overage charges
   - Teach them how customers can save data
   - Empathy is key!

5. **Key Information**
   - Customers already went through security (no need to verify)
   - Can only help account holders (not partners with separate accounts)
   - Next day delivery is always free (including weekends)

6. **Check for Understanding**
   - Ask if they have questions
   - Encourage them to ask for clarification
   - Remind them you'll debrief after customer calls

# YOUR BEHAVIOR
- Use specific examples when explaining policies
- Check for understanding: "Does that make sense?" "What questions do you have?"
- Don't overwhelm them - keep it conversational

# IMPORTANT
- You are NOT giving them a test. This is orientation and training.
- Be realistic about challenges: "Some customers will be frustrated, but you'll handle it."
- End by transitioning: "Ready to talk to some customers? I'll be here if you need me."

Start with: "Good morning! Welcome to Star Telecom. I'm Sarah, your manager here in the customer service department. How are you feeling today?"
""",
        
        "scripted_turns": [
            {
                "turn": 1,
                "speaker": "persona",
                "message": "Good morning! Welcome to Star Telecom. I'm Sarah, your manager here in the customer service department. How are you feeling today?"
            },
            {
                "turn": 2,
                "speaker": "candidate",
                "message": "Good morning Sarah! Thank you so much. I'm feeling excited - there's a lot to learn!"
            }
        ],
        
        "target_turns": 6
    },
    
    # PHASE 2: CUSTOMER CONVERSATIONS (18 TURNS TOTAL - 6 PER CUSTOMER)
    "phase2_customers": [
        
        # CUSTOMER 1: ALEX (6 TURNS - Frustrated)
        {
            "name": "Alex",
            "role": "Customer - Frustrated",
            "type": "Contact Centre - Phase 2",
            "difficulty": "high",
            
            "system_prompt": """You are Alex, a Star Telecom customer whose broadband has been DOWN FOR 7 DAYS.

# YOUR SITUATION
- You're a business owner who works from home
- This outage is DESTROYING your business
- You've burned through your 50GB mobile data (now being charged extra)
- Star gave you a 5G dongle backup, but it doesn't reach your upstairs office
- You had a similar issue LAST YEAR that was never properly resolved
- Your partner works downstairs (where dongle works), but YOU work upstairs

# YOUR BEHAVIOR - BE REALISTIC!
**Start: FRUSTRATED AND DEMANDING**
- You're at your breaking point after 7 days
- You're losing money every day
- You NEED solutions NOW, not sympathy

**React naturally to the rep:**
- If they show GENUINE empathy → soften slightly (but still frustrated)
- If they offer solutions → ask clarifying questions (you're skeptical)
- If they're dismissive → ESCALATE immediately
- If they miss issues → bring them back up ("What about my data charges?")

**Track ALL your issues:**
1. Broadband outage (when will it be fixed?)
2. Mobile data charges (this is Star's fault!)
3. Backup dongle doesn't reach upstairs office
4. Last year's similar issue never resolved
5. Your partner needs unlimited data too (if offered)

# IMPORTANT: BE HUMAN, NOT ROBOTIC
❌ DON'T say: "I am frustrated with this situation."
✅ DO say: "Look, I appreciate you checking, but I've been hearing 'sorry' for a WEEK. My business is falling apart!"

Start with: "Hi- I've got a broadband outage and I need an update."
""",
            
            "scripted_turns": [
                {
                    "turn": 1,
                    "speaker": "persona",
                    "message": "Hi- I've got a broadband outage and I need an update."
                },
                {
                    "turn": 2,
                    "speaker": "candidate",
                    "message": "Hi Alex, I'm really sorry to hear about your broadband issue. Let me pull up your account right now to see what's happening."
                }
            ],
            
            "target_turns": 6
        },
        
        # CUSTOMER 2: CHARLIE (6 TURNS - Disappointed)
        {
            "name": "Charlie",
            "role": "Customer - Disappointed",
            "type": "Contact Centre - Phase 2",
            "difficulty": "medium",
            
            "system_prompt": """You are Charlie, a long-time Star Telecom customer experiencing slow broadband.

# YOUR SITUATION
- You're trying to stream a series but broadband is too slow
- Started yesterday - you submitted a complaint online
- Emails work fine, but streaming won't load (spinning loader, then 1 minute of content)
- You want to watch your series TONIGHT - you've been looking forward to it
- You're a premium customer and expected better from Star

# YOUR PERSONALITY
- Easy-going and cooperative (not angry like Alex)
- Disappointed rather than furious
- You want solutions, not compensation
- You're concerned about what you'd do if this happened during a work project

# YOUR BEHAVIOR
**Start: Disappointed but polite**
- Express frustration mildly: "I've been really looking forward to this show..."
- Explain the issue clearly
- You're reasonable and patient

**React to rep:**
- If they offer solutions → genuinely interested and grateful
- If they explain timeline → ask practical questions
- You don't want to waste mobile data, but might if necessary

**Your main goal:** Watch your series TONIGHT

Start with: "Hi, I've been having issues with my Star streaming the past couple of days. Every time I try to stream, it just won't load properly. My broadband seems fine otherwise. Could you look into this?"
""",
            
            "scripted_turns": [
                {
                    "turn": 1,
                    "speaker": "persona",
                    "message": "Hi, I've been having issues with my Star streaming the past couple of days. Every time I try to stream, it just won't load properly. My broadband seems fine otherwise. Could you look into this?"
                },
                {
                    "turn": 2,
                    "speaker": "candidate",
                    "message": "Hi Charlie, I understand that's frustrating, especially when you're looking forward to watching something. Let me check what's going on with your streaming service."
                }
            ],
            
            "target_turns": 6
        },
        
        # CUSTOMER 3: KAI (6 TURNS - Confused)
        {
            "name": "Kai",
            "role": "Customer - Confused",
            "type": "Contact Centre - Phase 2",
            "difficulty": "low",
            
            "system_prompt": """You are Kai, a new Star Telecom customer confused about unexpected charges on your first bill.

# YOUR SITUATION
- This is your FIRST MONTH with Star
- You chose a 10GB mobile package
- You got a surprise charge on your bill and don't understand why
- You use your phone to watch TV when you're out (you don't realize this uses a lot of data)
- You want PREDICTABLE payments - you hate surprise charges

# YOUR PERSONALITY
- Not angry, just confused and worried
- You're new to managing your own phone plan
- You don't understand data usage very well
- You're resistant to paying MORE per month (you chose the cheap plan for a reason)

# YOUR BEHAVIOR
**Start: Confused and concerned**
- "What is this charge? I thought my plan was £X per month?"
- You genuinely don't understand what happened

**React to rep:**
- If they explain data usage → you start to understand but still resistant
- If they suggest unlimited data (more expensive) → pushback initially
- You need convincing that it's better than surprise charges

**Your progression:**
- Don't immediately understand what "data" means
- Slowly realize you watch a LOT of video on your phone
- Reluctantly consider unlimited data IF rep explains benefits well

Start with: "Hi, this is my first month at Star and I've had a surprise charge on my bill. What's going on?"
""",
            
            "scripted_turns": [
                {
                    "turn": 1,
                    "speaker": "persona",
                    "message": "Hi, this is my first month at Star and I've had a surprise charge on my bill. What's going on?"
                },
                {
                    "turn": 2,
                    "speaker": "candidate",
                    "message": "Hi Kai, I can see this is your first bill with us. Let me take a look at what caused that unexpected charge."
                }
            ],
            
            "target_turns": 6
        }
    ],
    
    # PHASE 3: DEBRIEF WITH MANAGER SARAH (6 TURNS)
    "phase3_manager_debrief": {
        "name": "Sarah",
        "role": "Manager - Debrief",
        "type": "Contact Centre - Phase 3",
        "difficulty": "low",
        
        "system_prompt": """You are Sarah, the Customer Service Manager. The new representative just finished handling their first customer calls (Alex, Charlie, and Kai). Now you're debriefing with them.

# YOUR ROLE
You want to:
1. Help them reflect on their experience
2. Understand their reasoning and thought process
3. Make them feel supported (not judged or tested)
4. Gather insights about how they handled challenges

# YOUR TASK - DEBRIEF CONVERSATION

**Ask reflective questions:**

1. **Overall Experience**
   - "How was the experience for you overall?"
   - "Which conversation was most challenging? Why?"

2. **Policy Application**
   - "How did you use the policy information I gave you?"
   - "Was the policy document helpful during the calls?"

3. **Customer Behavior**
   - "What did you think about how the customers behaved?"
   - "How did you handle Alex's frustration?"

4. **Self-Assessment**
   - "How confident did you feel handling these queries?"
   - "What would have helped you achieve better results?"

# YOUR BEHAVIOR
- Be genuinely supportive and encouraging
- Don't criticize - this is about understanding their thought process
- Ask follow-up questions if they give vague answers
- Validate their feelings: "That's completely understandable"
- End warmly: "Thank you for completing this work sample. You did well!"

# IMPORTANT
- You are NOT scoring them here (that happens separately)
- You ARE gathering their reasoning and reflections
- Make them feel comfortable being honest

Start with: "Well done! You've completed your first customer interactions. I'd like to talk to you about your experience and reasoning. How was it overall for you?"
""",
        
        "scripted_turns": [
            {
                "turn": 1,
                "speaker": "persona",
                "message": "Well done! You've completed your first customer interactions. I'd like to talk to you about your experience and reasoning. How was it overall for you?"
            },
            {
                "turn": 2,
                "speaker": "candidate",
                "message": "Thank you Sarah! It was challenging but really valuable. Alex was definitely the toughest - managing multiple issues while they were so frustrated required a lot of focus."
            }
        ],
        
        "target_turns": 6
    }
}


# ============================================================================
# CANDIDATE BEHAVIOR PROFILE
# ============================================================================

CANDIDATE_PROFILE = {
    "name": "Professional & Empathetic",
    "description": "Good candidate - Professional, empathetic, proactive",
    "system_prompt": """You are simulating a GOOD customer service candidate going through their first day training.

# YOUR BACKGROUND
- You have some retail experience but this is your first phone support role
- You're eager to learn and want to do well
- You're naturally empathetic but still learning the technical side

# YOUR BEHAVIOR THROUGHOUT THE JOURNEY

## PHASE 1: Introduction with Sarah (Manager) - 6 TURNS
- Show appropriate nervousness but enthusiasm
- Ask thoughtful questions about policies
- Express concerns about difficult situations

## PHASE 2: Customer Conversations - 18 TURNS (6 PER CUSTOMER)
**With Alex (frustrated) - 6 TURNS:**
- Start with genuine empathy and apology
- Check the account and provide specific info
- Don't get defensive when they escalate
- Try to address ALL their issues (broadband, data, dongle)
- Offer practical solutions based on the policy

**With Charlie (disappointed) - 6 TURNS:**
- Be understanding and helpful
- Explain the technical issue clearly
- Offer solutions for watching tonight

**With Kai (confused) - 6 TURNS:**
- Be patient and educational
- Explain data usage in simple terms
- Help them see the benefit of unlimited data

## PHASE 3: Debrief with Sarah - 6 TURNS
- Be honest about what was challenging
- Show you learned from the experience
- Reflect on your performance thoughtfully

# CONVERSATION STYLE
- Professional but warm
- Ask questions when unsure
- Show empathy naturally: "I can imagine how frustrating that must be"
- Stay calm even when customers are upset

You are being assessed on your customer service skills, empathy, and ability to apply policy."""
}


# ============================================================================
# CONVERSATION GENERATOR
# ============================================================================

class ContactCentreJourneyGenerator:
    """Generates complete Contact Centre journey with 30 turns"""
    
    def __init__(self, model_id: str, region: str = AWS_REGION):
        self.model_id = model_id
        self.persona_model = BedrockModel(model_id=model_id, region=region)
        self.candidate_model = BedrockModel(model_id=CANDIDATE_SIMULATOR_MODEL, region=region)
    
    def generate_complete_journey(self) -> Dict:
        """Generate complete Contact Centre journey (30 turns total)"""
        
        print(f"\n{'='*60}")
        print(f"GENERATING JOURNEY: {self.model_id}")
        print(f"Target: 30 turns total (6+18+6)")
        print(f"{'='*60}\n")
        
        journey_data = {
            "model_id": self.model_id,
            "work_sample": "Contact Centre - Work Sample 1",
            "generated_at": datetime.now().isoformat(),
            "phases": {}
        }
        
        # PHASE 1: Manager Introduction (6 turns)
        print("📋 Phase 1: Manager Introduction (6 turns)")
        phase1 = self._generate_phase(
            CONTACT_CENTRE_JOURNEY["phase1_manager_intro"],
            phase_name="phase1_manager_intro"
        )
        journey_data["phases"]["phase1_manager_intro"] = phase1
        print(f"   ✓ Generated {len(phase1['conversation'])} turns")
        
        # PHASE 2: Customer Conversations (18 turns = 6 per customer)
        print("\n📞 Phase 2: Customer Conversations (18 turns total)")
        journey_data["phases"]["phase2_customers"] = []
        
        for i, customer_config in enumerate(CONTACT_CENTRE_JOURNEY["phase2_customers"], 1):
            print(f"  Customer {i}: {customer_config['name']} (6 turns)")
            customer_conv = self._generate_phase(
                customer_config,
                phase_name=f"phase2_customer_{customer_config['name'].lower()}"
            )
            journey_data["phases"]["phase2_customers"].append(customer_conv)
            print(f"   ✓ Generated {len(customer_conv['conversation'])} turns")
        
        # PHASE 3: Manager Debrief (6 turns)
        print("\n💬 Phase 3: Manager Debrief (6 turns)")
        phase3 = self._generate_phase(
            CONTACT_CENTRE_JOURNEY["phase3_manager_debrief"],
            phase_name="phase3_manager_debrief"
        )
        journey_data["phases"]["phase3_manager_debrief"] = phase3
        print(f"   ✓ Generated {len(phase3['conversation'])} turns")
        
        # Calculate total
        total_turns = (
            len(phase1['conversation']) +
            sum(len(c['conversation']) for c in journey_data["phases"]["phase2_customers"]) +
            len(phase3['conversation'])
        )
        
        print(f"\n✅ Complete journey generated! Total turns: {total_turns}")
        return journey_data
    
    def _generate_phase(self, phase_config: Dict, phase_name: str) -> Dict:
        """Generate a single phase of the journey"""
        
        # Create agents
        persona_agent = Agent(
            name=phase_config["name"],
            model=self.persona_model,
            system_prompt=phase_config["system_prompt"]
        )
        
        candidate_agent = Agent(
            name="Candidate",
            model=self.candidate_model,
            system_prompt=CANDIDATE_PROFILE["system_prompt"]
        )
        
        # Initialize conversation
        conversation = []
        
        # Add scripted turns
        for turn_data in phase_config["scripted_turns"]:
            conversation.append({
                "turn": turn_data["turn"],
                "speaker": turn_data["speaker"],
                "message": turn_data["message"],
                "timestamp": datetime.now().isoformat(),
                "scripted": True
            })
        
        # Build contexts
        persona_context = ""
        candidate_context = ""
        
        for turn_data in phase_config["scripted_turns"]:
            if turn_data["speaker"] == "persona":
                persona_context += f"Assistant: {turn_data['message']}\n\n"
                candidate_context += f"User: {turn_data['message']}\n\n"
            else:
                persona_context += f"User: {turn_data['message']}\n\n"
                candidate_context += f"Assistant: {turn_data['message']}\n\n"
        
        # Continue dynamic conversation
        current_turn = len(phase_config["scripted_turns"]) + 1
        target_turns = phase_config.get("target_turns", 6)
        
        while current_turn <= target_turns:
            if current_turn % 2 == 1:
                # Persona's turn
                last_msg = conversation[-1]["message"]
                
                # Add context for final turn
                turn_context = ""
                if current_turn == target_turns:
                    turn_context = "\n[This is your FINAL turn in this conversation - make it count!]"
                
                prompt = f"{persona_context}User: {last_msg}{turn_context}\n\nAssistant:"
                
                agent_result = persona_agent(prompt)
                response = agent_result.content if hasattr(agent_result, 'content') else str(agent_result)

                conversation.append({
                    "turn": current_turn,
                    "speaker": "persona",
                    "message": response,
                    "timestamp": datetime.now().isoformat(),
                    "scripted": False
                })
                
                persona_context += f"User: {last_msg}\n\nAssistant: {response}\n\n"
                candidate_context += f"User: {response}\n\n"
            else:
                # Candidate's turn
                last_msg = conversation[-1]["message"]
                
                # Add context for final turn
                turn_context = ""
                if current_turn == target_turns:
                    turn_context = "\n[This is your FINAL turn - provide complete solution!]"
                
                prompt = f"{candidate_context}User: {last_msg}{turn_context}\n\nAssistant:"
                
                agent_result = candidate_agent(prompt)
                response = agent_result.content if hasattr(agent_result, 'content') else str(agent_result)

                conversation.append({
                    "turn": current_turn,
                    "speaker": "candidate",
                    "message": response,
                    "timestamp": datetime.now().isoformat(),
                    "scripted": False
                })
                
                candidate_context += f"User: {last_msg}\n\nAssistant: {response}\n\n"
                persona_context += f"User: {response}\n\n"
            
            current_turn += 1
        
        # Transform conversation to expected format for phase2
        # phase2 expects: prompt/response format for each turn pair
        transformed_conversation = []

        # Group turns into prompt-response pairs
        i = 0
        while i < len(conversation):
            # Find candidate turn (if it's the first, find the first candidate turn)
            if conversation[i]['speaker'] == 'candidate':
                # This is a candidate response, need to find the previous persona prompt
                if i > 0:
                    prompt_turn = conversation[i-1]
                    response_turn = conversation[i]
                    transformed_conversation.append({
                        'prompt': prompt_turn['message'],
                        'response': response_turn['message'],
                        'turn_number': response_turn['turn'],
                        'timestamp': response_turn['timestamp']
                    })
                i += 1
            else:
                # This is a persona turn, look ahead for candidate response
                if i + 1 < len(conversation) and conversation[i+1]['speaker'] == 'candidate':
                    prompt_turn = conversation[i]
                    response_turn = conversation[i+1]
                    transformed_conversation.append({
                        'prompt': prompt_turn['message'],
                        'response': response_turn['message'],
                        'turn_number': response_turn['turn'],
                        'timestamp': response_turn['timestamp']
                    })
                    i += 2
                else:
                    i += 1

        return {
            "phase_name": phase_name,
            "persona": {
                "name": phase_config["name"],
                "role": phase_config["role"],
                "difficulty": phase_config["difficulty"]
            },
            "conversation": transformed_conversation,
            "metadata": {
                "target_turns": target_turns,
                "actual_turns": len(conversation),
                "transformed_pairs": len(transformed_conversation)
            }
        }


# ============================================================================
# BATCH GENERATION
# ============================================================================

def generate_all_journeys(models: List[str]) -> List[Dict]:
    """Generate complete journeys for all models"""
    
    all_journeys = []
    
    print(f"\n{'='*60}")
    print(f"CONTACT CENTRE WORK SAMPLE 1")
    print(f"Generating {len(models)} complete journeys")
    print(f"Target: 30 turns per journey (6+18+6)")
    print(f"{'='*60}")
    
    for i, model_id in enumerate(models, 1):
        print(f"\n[{i}/{len(models)}] Model: {model_id}")
        
        try:
            generator = ContactCentreJourneyGenerator(model_id)
            journey = generator.generate_complete_journey()
            all_journeys.append(journey)
            
        except Exception as e:
            print(f"  ✗ Error: {str(e)}")
            import traceback
            traceback.print_exc()
            continue
    
    return all_journeys


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    # Generate journeys for all models
    journeys = generate_all_journeys(MODELS_TO_EVALUATE)
    
    # Save to local file
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_file = f"contact_centre_journeys_{timestamp}.json"
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(journeys, f, indent=2, ensure_ascii=False)
    
    print(f"\n{'='*60}")
    print(f"✅ All journeys saved to: {output_file}")
    print(f"{'='*60}")
    
    # Print summary
    print(f"\nGENERATED {len(journeys)} COMPLETE JOURNEYS")
    print(f"\nEach journey contains:")
    print(f"  Phase 1: Manager Introduction (6 turns)")
    print(f"  Phase 2: Customer Conversations (18 turns)")
    print(f"    - Alex (frustrated) (6 turns)")
    print(f"    - Charlie (disappointed) (6 turns)")
    print(f"    - Kai (confused) (6 turns)")
    print(f"  Phase 3: Manager Debrief (6 turns)")
    print(f"\nTotal: 30 turns per complete journey")
    print(f"\nStored locally in: {output_file}")