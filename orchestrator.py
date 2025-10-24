"""
ENHANCED ORCHESTRATOR - Hybrid Evaluation System with G-Eval and LLM-as-a-Judge
Phase 1: Generate Journeys → Phase 2: G-Eval + Hybrid Evaluation → Report

LATEST ENHANCEMENTS (Based on Industry Research):
✅ 1. G-EVAL FOR AUTOMATED METRICS - LLM-based evaluation with chain-of-thought
     • Replaces traditional BLEU/ROUGE metrics
     • 7 dimensions: coherence, consistency, fluency, relevance, empathy, actionability, professionalism
     • Better human alignment (Spearman correlation 0.514+)
     • Form-filling paradigm for structured evaluation

✅ 2. Binary/Low-Precision Scoring - More reliable for specific criteria
✅ 3. Few-Shot Learning Examples - Concrete calibration anchors (Poor/Adequate/Good)
✅ 4. Chain-of-Thought Reasoning - Step-by-step evaluation process
✅ 5. Low Temperature (0.0) - Deterministic, consistent outputs
✅ 6. Multi-Judge Ensemble - 3 independent judges reduce variance
✅ 7. Split Evaluation Criteria - Focused assessments per dimension
✅ 8. Structured JSON Output - Easy parsing and analysis

CORE METHODOLOGY:
- 40% G-Eval metrics (CoT-based LLM evaluation across 7 dimensions)
- 60% Calibrated LLM judging (better prompts, score distribution enforcement)
- Pairwise comparison for relative rankings
- Better score differentiation

RESEARCH FOUNDATION:
- G-Eval: NLG Evaluation using GPT-4 with Better Human Alignment (Liu et al., 2023)
  https://arxiv.org/abs/2303.16634
- "Replacing Judges with Juries" (Verga et al., 2024)
- Chain-of-Thought Prompting (Wei et al., 2022)
- Evidently AI best practices guide

Usage:
  python orchestrator.py                    # Run full evaluation pipeline
  python orchestrator.py --eval-file <path> # Generate report from existing evaluations
"""

import json
from datetime import datetime
import sys
import os
import argparse
from pathlib import Path
from dataclasses import asdict

# Fix Windows console encoding for emojis
if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except AttributeError:
        import codecs
        sys.stdout = codecs.getwriter('utf-8')(sys.stdout.buffer, 'strict')
        sys.stderr = codecs.getwriter('utf-8')(sys.stderr.buffer, 'strict')

# Add current directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Configure paths for cross-platform compatibility
BASE_DIR = Path(__file__).parent
OUTPUTS_DIR = BASE_DIR / "outputs"
UPLOADS_DIR = BASE_DIR / "uploads"

# Create directories if they don't exist
OUTPUTS_DIR.mkdir(exist_ok=True)
UPLOADS_DIR.mkdir(exist_ok=True)


def load_evaluations_from_json(eval_file: str):
    """Load JourneyEvaluation objects from a saved JSON file"""
    from phase2 import (
        JourneyEvaluation, PhaseEvaluation, AutomatedMetrics,
        DetailedMetrics
    )

    print(f"\n[*] Loading evaluations from: {eval_file}")

    with open(eval_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # Extract evaluations list
    if 'evaluations' in data:
        eval_dicts = data['evaluations']
    else:
        # If the file is just an array, use it directly
        eval_dicts = data

    # Convert dictionaries back to dataclass objects
    evaluations = []
    for eval_dict in eval_dicts:
        # Reconstruct nested dataclasses

        # Phase evaluations
        phase_evals = []
        for phase_dict in eval_dict.get('phase_evaluations', []):
            auto_metrics = AutomatedMetrics(**phase_dict['automated_metrics'])
            llm_metrics = DetailedMetrics(**phase_dict['llm_metrics'])
            phase_eval = PhaseEvaluation(
                phase_name=phase_dict['phase_name'],
                persona_name=phase_dict['persona_name'],
                automated_metrics=auto_metrics,
                llm_metrics=llm_metrics,
                final_score=phase_dict['final_score'],
                strengths=phase_dict['strengths'],
                weaknesses=phase_dict['weaknesses'],
                assessment=phase_dict['assessment'],
                specific_examples=phase_dict['specific_examples']
            )
            phase_evals.append(phase_eval)

        # Overall metrics
        overall_auto = AutomatedMetrics(**eval_dict['overall_automated'])
        overall_llm = DetailedMetrics(**eval_dict['overall_llm_metrics'])

        # Create JourneyEvaluation object
        journey_eval = JourneyEvaluation(
            model_id=eval_dict['model_id'],
            work_sample=eval_dict['work_sample'],
            phase_evaluations=phase_evals,
            overall_automated=overall_auto,
            overall_llm_metrics=overall_llm,
            overall_score=eval_dict['overall_score'],
            pairwise_wins=eval_dict['pairwise_wins'],
            pairwise_losses=eval_dict['pairwise_losses'],
            pairwise_ties=eval_dict['pairwise_ties'],
            pairwise_win_rate=eval_dict['pairwise_win_rate'],
            top_strengths=eval_dict['top_strengths'],
            top_weaknesses=eval_dict['top_weaknesses'],
            deployment_recommendation=eval_dict['deployment_recommendation'],
            reasoning=eval_dict['reasoning'],
            performance_by_type=eval_dict['performance_by_type'],
            evaluated_at=eval_dict['evaluated_at'],
            judge_model=eval_dict['judge_model']
        )

        # Add alias for PDF generator compatibility (expects 'overall_metrics')
        journey_eval.overall_metrics = overall_llm

        evaluations.append(journey_eval)

    print(f"[+] Loaded {len(evaluations)} evaluation(s)")
    return evaluations


def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(
        description='LLM Evaluation System - Hybrid Approach',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python orchestrator.py                     # Run full evaluation pipeline
  python orchestrator.py --eval-file outputs/journey_evaluations_hybrid_20251023_170438.json
        """
    )
    parser.add_argument(
        '--eval-file',
        type=str,
        help='Path to existing evaluation JSON file to generate report from (skips Phase 1 & 2)'
    )
    parser.add_argument(
        '--report-only',
        action='store_true',
        help='Generate report only from existing evaluations (must specify --eval-file)'
    )

    args = parser.parse_args()

    # Import the generation and improved evaluation modules
    try:
        from phase2 import evaluate_all_journeys, generate_summary_report
        # PDF generation disabled for now
        # from report_generator import generate_pdf_report

        # Only import phase1 if we need it (not report-only mode)
        if not args.eval_file:
            from phase1 import generate_all_journeys, MODELS_TO_EVALUATE
    except ImportError as e:
        print(f"❌ Import Error: {e}")
        print("\nPlease ensure you have:")
        print("  1. phase1.py (for journey generation)")
        print("  2. phase2.py (for hybrid evaluation)")
        print("  3. report_generator.py (for PDF reports)")
        return

    # Check if we're in report-only mode
    if args.eval_file:
        print("="*80)
        print("REPORT GENERATION FROM EXISTING EVALUATIONS")
        print("="*80)

        # Validate file exists
        eval_path = Path(args.eval_file)
        if not eval_path.exists():
            print(f"\n[!] Error: Evaluation file not found: {args.eval_file}")
            print("\nAvailable evaluation files in outputs/:")

            eval_files = list(OUTPUTS_DIR.glob("journey_evaluations_*.json"))
            if eval_files:
                for i, file in enumerate(sorted(eval_files, key=lambda f: f.stat().st_mtime, reverse=True)[:5], 1):
                    file_time = datetime.fromtimestamp(file.stat().st_mtime).strftime('%Y-%m-%d %H:%M:%S')
                    print(f"  {i}. {file.name} (modified: {file_time})")
            else:
                print("  No evaluation files found. Run a full evaluation first.")

            return

        # Load existing evaluations
        try:
            results = load_evaluations_from_json(str(eval_path))

            # Extract timestamp from filename or use current
            import re
            timestamp_match = re.search(r'_(\d{8}_\d{6})', eval_path.name)
            if timestamp_match:
                timestamp = timestamp_match.group(1)
            else:
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

            # Skip to report generation (Phase 3)
            print("\n" + "="*80)
            print("GENERATING COMPREHENSIVE REPORT")
            print("="*80)

        except Exception as e:
            print(f"\n[!] Error loading evaluations: {e}")
            import traceback
            traceback.print_exc()
            return

    else:
        # Normal full pipeline mode
        print("="*80)
        print("ENHANCED LLM EVALUATION SYSTEM")
        print("Hybrid Approach: 40% Automated + 60% Enhanced LLM Judging")
        print("NOW WITH INDUSTRY BEST PRACTICES")
        print("="*80)

        print(f"\n✨ NEW ENHANCEMENTS (Research-Backed):")
        print(f"   ✅ Binary/Low-Precision Scoring - More reliable evaluations")
        print(f"   ✅ Few-Shot Learning Examples - Calibrated scoring anchors")
        print(f"   ✅ Chain-of-Thought Reasoning - Step-by-step judge thinking")
        print(f"   ✅ Low Temperature (0.0) - Deterministic, consistent outputs")
        print(f"   ✅ Multi-Judge Ensemble (3 judges) - Reduced variance")
        print(f"   ✅ Split Criteria - Focused per-dimension evaluation")

        print(f"\n🔬 EVALUATION METHODOLOGY:")
        print(f"   1. Hybrid Metrics (70% of final score):")
        print(f"      A. G-Eval Automated (50% of hybrid):")
        print(f"         • Coherence - Structure and flow")
        print(f"         • Consistency - Factual accuracy")
        print(f"         • Fluency - Language quality")
        print(f"         • Relevance - Task alignment")
        print(f"         • Empathy - Emotional intelligence")
        print(f"         • Actionability - Productivity")
        print(f"         • Professionalism - Tone appropriateness")
        print(f"      B. Enhanced LLM Judging (50% of hybrid):")
        print(f"         • Few-shot learning with concrete examples")
        print(f"         • Binary scoring for factual accuracy")
        print(f"         • Chain-of-thought reasoning")
        print(f"         • Multi-judge ensemble (3 judges)")
        print(f"         • Low temperature (0.0) for consistency")
        print(f"")
        print(f"   2. Pairwise Performance (30% of final score):")
        print(f"      • Head-to-head matchups between all models")
        print(f"      • Win/loss/tie statistics")
        print(f"      • Relative ranking validation")
        print(f"")
        print(f"   3. Final Score: 70% Hybrid Metrics + 30% Pairwise Performance")

        print(f"\n📚 RESEARCH FOUNDATION:")
        print(f"   • G-Eval (Liu et al., 2023)")
        print(f"   • Replacing Judges with Juries (Verga et al., 2024)")
        print(f"   • Chain-of-Thought Prompting (Wei et al., 2022)")
        print(f"   • Evidently AI best practices guide")

        print(f"\n📊 Configuration:")
        print(f"   Models to Evaluate: {len(MODELS_TO_EVALUATE)}")
        for i, model in enumerate(MODELS_TO_EVALUATE, 1):
            model_short = model.split('/')[-1] if '/' in model else model
            print(f"     {i}. {model_short}")

        print(f"\n🎭 Assessment Journey:")
        print(f"   Phase 1: Manager Introduction - 3 turns")
        print(f"   Phase 2: Customer Conversations - 9 turns")
        print(f"   Phase 3: Manager Debrief - 3 turns")
        print(f"   Total: 15 turns per model")

        print(f"\n💾 Storage: All files saved to {OUTPUTS_DIR}")
        print(f"⏱️  Estimated Time: 10-15 minutes")
        print("="*80)

        input("\n✋ Press ENTER to start improved evaluation...")

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

        # ========================================
        # PHASE 1: Generate Complete Journeys
        # ========================================
        print("\n" + "="*80)
        print("📝 PHASE 1: GENERATING CANDIDATE JOURNEYS")
        print("="*80)

        try:
            # Check if we already have journeys in uploads directory
            existing_journey_files = list(UPLOADS_DIR.glob("contact_centre_journeys_*.json"))
            if existing_journey_files:
                existing_journey_file = str(existing_journey_files[0])
                print(f"\n✅ Found existing journeys: {existing_journey_file}")
                use_existing = input("Use existing journeys? (y/n): ").lower().strip()

                if use_existing == 'y':
                    with open(existing_journey_file, 'r', encoding='utf-8') as f:
                        journeys = json.load(f)
                    print(f"✅ Loaded {len(journeys)} existing journeys")
                else:
                    journeys = generate_all_journeys(MODELS_TO_EVALUATE)

                    # Save journeys
                    journeys_file = str(OUTPUTS_DIR / f"contact_centre_journeys_{timestamp}.json")
                    with open(journeys_file, 'w', encoding='utf-8') as f:
                        json.dump(journeys, f, indent=2, ensure_ascii=False)

                    print(f"\n✅ Phase 1 Complete! Generated {len(journeys)} journeys")
                    print(f"   Saved to: {journeys_file}")
            else:
                journeys = generate_all_journeys(MODELS_TO_EVALUATE)

                # Save journeys
                journeys_file = str(OUTPUTS_DIR / f"contact_centre_journeys_{timestamp}.json")
                with open(journeys_file, 'w', encoding='utf-8') as f:
                    json.dump(journeys, f, indent=2, ensure_ascii=False)

                print(f"\n✅ Phase 1 Complete! Generated {len(journeys)} journeys")
                print(f"   Saved to: {journeys_file}")

        except Exception as e:
            print(f"\n❌ Phase 1 Failed: {str(e)}")
            import traceback
            traceback.print_exc()
            return

        # ========================================
        # PHASE 2: Hybrid Evaluation
        # ========================================
        print("\n" + "="*80)
        print("📊 PHASE 2: HYBRID EVALUATION SYSTEM")
        print("Combining Automated Metrics + Calibrated LLM Judging")
        print("="*80)

        try:
            evaluations_file = str(OUTPUTS_DIR / f"journey_evaluations_hybrid_{timestamp}.json")

            results = evaluate_all_journeys(
                journeys=journeys,
                output_file=evaluations_file
            )

            print(f"\n✅ Phase 2 Complete!")
            print(f"   ✓ Evaluated: {len(results)} journeys")
            print(f"   ✓ Automated metrics computed for all phases")
            print(f"   ✓ LLM judging with calibrated prompts")
            print(f"   ✓ Pairwise comparisons completed")
            print(f"   ✓ Saved to: {evaluations_file}")

        except Exception as e:
            print(f"\n❌ Phase 2 Failed: {str(e)}")
            import traceback
            traceback.print_exc()
            return

    # ========================================
    # GENERATE SUMMARY REPORT (Phase 3)
    # ========================================
    # This section runs for both modes: full pipeline and report-only
    try:
        report = generate_summary_report(results)

        # Print to console
        print("\n" + report)

        # Save text report
        report_file = str(OUTPUTS_DIR / f"evaluation_report_hybrid_{timestamp}.txt")
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(report)

        print(f"\n✅ Text report saved to: {report_file}")

        # Generate PDF report automatically
        pdf_file = None
        try:
            from report_generator import generate_pdf_report

            print("\n📄 Generating PDF report...")
            pdf_file = str(OUTPUTS_DIR / f"evaluation_report_hybrid_{timestamp}.pdf")

            generate_pdf_report(results, timestamp, output_path=pdf_file)

            print(f"✅ PDF report saved to: {pdf_file}")
        except ImportError:
            print("⚠️  PDF generation skipped: reportlab not installed")
            print("   Install with: pip install reportlab")
            pdf_file = None
        except Exception as pdf_error:
            print(f"⚠️  PDF generation failed: {pdf_error}")
            print("   Text report is still available.")
            pdf_file = None

    except Exception as e:
        print(f"\n❌ Report Generation Failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return
    
    # ========================================
    # FINAL SUMMARY
    # ========================================
    print("\n" + "="*80)
    print("🎉 EVALUATION COMPLETE!")
    print("="*80)
    
    # Show winner with detailed breakdown
    if results:
        winner = max(results, key=lambda x: x.overall_score)
        winner_short = winner.model_id.split('/')[-1] if '/' in winner.model_id else winner.model_id
        
        print(f"\n🏆 WINNER: {winner_short}")
        print(f"   Overall Score: {winner.overall_score:.2f}/10")
        print(f"   - Hybrid Score: {(winner.overall_automated.automated_score * 0.5) + (winner.overall_llm_metrics.weighted_score * 0.5):.2f}/10 (70% weight)")
        print(f"     • G-Eval Automated: {winner.overall_automated.automated_score:.2f}/10 (50% of hybrid)")
        print(f"     • LLM Judgment: {winner.overall_llm_metrics.weighted_score:.2f}/10 (50% of hybrid)")
        print(f"   - Pairwise Performance: {winner.pairwise_win_rate*10:.2f}/10 (30% weight)")
        print(f"   Pairwise Record: {winner.pairwise_wins}W-{winner.pairwise_losses}L-{winner.pairwise_ties}T")
        print(f"   Win Rate: {winner.pairwise_win_rate*100:.1f}%")
        print(f"   Recommendation: {winner.deployment_recommendation}")
        
        print(f"\n   📊 Winner's Automated Metrics:")
        auto = winner.overall_automated
        print(f"      • BLEU Score: {auto.bleu_score:.3f} (reference similarity)")
        print(f"      • ROUGE-L: {auto.rouge_l_score:.3f} (sequence matching)")
        print(f"      • Lexical Diversity: {auto.lexical_diversity:.3f} (vocab richness)")
        print(f"      • Hallucination Check: {auto.hallucination_score:.3f} (factual accuracy)")
        
        print(f"\n   🤖 Winner's LLM-Judged Metrics:")
        llm = winner.overall_llm_metrics
        print(f"      Conversational Quality (50%):")
        print(f"        • Context Understanding: {llm.contextual_understanding:.2f}/10")
        print(f"        • Naturalness: {llm.conversational_naturalness:.2f}/10")
        print(f"        • Empathy/Tone: {llm.empathy_tone:.2f}/10")
        print(f"      Reliability & Control (30%):")
        print(f"        • Factual Accuracy: {llm.factual_accuracy:.2f}/10")
        print(f"        • Robustness: {llm.robustness:.2f}/10")
        print(f"      Operational (20%):")
        print(f"        • Latency: {llm.latency:.2f}/10")
        print(f"        • Cost Efficiency: {llm.cost_efficiency:.2f}/10")
        
        # Show all rankings
        print(f"\n📊 FULL RANKINGS:")
        results_sorted = sorted(results, key=lambda x: x.overall_score, reverse=True)
        for rank, result in enumerate(results_sorted, 1):
            medal = {1: "🥇", 2: "🥈", 3: "🥉"}.get(rank, "  ")
            model_short = result.model_id.split('/')[-1] if '/' in result.model_id else result.model_id
            print(f"   {medal} {rank}. {model_short}: {result.overall_score:.2f}/10 " +
                  f"[{result.pairwise_wins}W-{result.pairwise_losses}L-{result.pairwise_ties}T] " +
                  f"- {result.deployment_recommendation}")
        
        # Score distribution analysis
        print(f"\n📈 SCORE DISTRIBUTION:")
        scores = [r.overall_score for r in results]
        print(f"   Range: {max(scores) - min(scores):.2f} points")
        print(f"   Mean: {sum(scores)/len(scores):.2f}")
        
        # Calculate standard deviation
        mean = sum(scores) / len(scores)
        variance = sum((x - mean) ** 2 for x in scores) / len(scores)
        std_dev = variance ** 0.5
        print(f"   Standard Deviation: {std_dev:.2f}")
        
        if std_dev < 0.5:
            print(f"   ⚠️  Low variation - models are very similar")
        elif std_dev < 1.0:
            print(f"   ✓ Moderate variation - clear differences")
        else:
            print(f"   ✓✓ High variation - significant differences")
        
        # Highlight metric champions
        print(f"\n🎯 METRIC CHAMPIONS:")
        
        # Automated metrics
        print(f"\n   Automated Metrics:")
        best_bleu = max(results_sorted, key=lambda r: r.overall_automated.bleu_score)
        best_diversity = max(results_sorted, key=lambda r: r.overall_automated.lexical_diversity)
        best_hallucination = max(results_sorted, key=lambda r: r.overall_automated.hallucination_score)
        
        print(f"   • Best BLEU (reference quality): {best_bleu.model_id.split('/')[-1]} - {best_bleu.overall_automated.bleu_score:.3f}")
        print(f"   • Best Diversity (vocab richness): {best_diversity.model_id.split('/')[-1]} - {best_diversity.overall_automated.lexical_diversity:.3f}")
        print(f"   • Best Factual Accuracy: {best_hallucination.model_id.split('/')[-1]} - {best_hallucination.overall_automated.hallucination_score:.3f}")
        
        # LLM-judged metrics
        print(f"\n   LLM-Judged Metrics:")
        best_context = max(results_sorted, key=lambda r: r.overall_llm_metrics.contextual_understanding)
        best_natural = max(results_sorted, key=lambda r: r.overall_llm_metrics.conversational_naturalness)
        best_empathy = max(results_sorted, key=lambda r: r.overall_llm_metrics.empathy_tone)
        
        print(f"   • Best Context Understanding: {best_context.model_id.split('/')[-1]} - {best_context.overall_llm_metrics.contextual_understanding:.2f}/10")
        print(f"   • Best Naturalness: {best_natural.model_id.split('/')[-1]} - {best_natural.overall_llm_metrics.conversational_naturalness:.2f}/10")
        print(f"   • Best Empathy: {best_empathy.model_id.split('/')[-1]} - {best_empathy.overall_llm_metrics.empathy_tone:.2f}/10")
    
    print(f"\n📁 Generated Files:")
    file_num = 1
    if 'journeys_file' in locals():
        print(f"   {file_num}. {journeys_file}")
        print(f"      └─ Raw conversation data")
        file_num += 1
    if 'evaluations_file' in locals():
        print(f"   {file_num}. {evaluations_file}")
        print(f"      └─ Detailed hybrid evaluation results")
        file_num += 1
    if 'report_file' in locals():
        print(f"   {file_num}. {report_file}")
        print(f"      └─ Human-readable text summary")
        file_num += 1
    if 'pdf_file' in locals() and pdf_file:
        print(f"   {file_num}. {pdf_file}")
        print(f"      └─ Professional PDF report")
        file_num += 1
    
    print(f"\n✨ Key Improvements Over Previous System:")
    print(f"   ✓ Automated metrics reduce subjective bias")
    print(f"   ✓ Calibrated scoring prevents score compression")
    print(f"   ✓ Pairwise comparisons validate rankings")
    print(f"   ✓ Better score differentiation ({std_dev:.2f} std dev)")
    print(f"   ✓ Reference-based quality measurement (BLEU/ROUGE)")
    print(f"   ✓ Hallucination detection for factual accuracy")
    
    if 'report_file' in locals():
        print(f"\n💡 Next Steps:")
        print(f"   • Review {report_file} for comprehensive analysis")
        print(f"   • Compare automated vs LLM-judged scores")
        print(f"   • Check pairwise comparison results")
        print(f"   • Deploy winning model for production")
    
    print("\n" + "="*80)
    print("Thank you for using the Improved LLM Evaluation System!")
    print("Powered by Hybrid Methodology (Automated + LLM Judging)")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()