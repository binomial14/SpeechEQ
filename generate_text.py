"""Generate text content (scenarios, conversations, personas, tones) and save to JSON.

This script generates all text content using LLM (gpt-4o-mini) and saves it as JSON files.
The JSON files are organized by scale name and dataset ID, ready for audio generation.
"""
import argparse
import yaml
import traceback
from pathlib import Path
from typing import Set
from dotenv import load_dotenv
from src.data_generation.generator import TextGenerator
import threading

# Load environment variables
load_dotenv(override=True)


def load_config(config_path: str = "config.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(
        description="Generate text content (scenarios, conversations, personas, tones) and save to JSON"
    )
    parser.add_argument(
        "--examples-per-subscale",
        type=int,
        default=60,
        help="Number of examples to generate per subscale (default: 60)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./data",
        help="Base output directory for text content (default: ./data)"
    )
    parser.add_argument(
        "--llm-provider",
        type=str,
        default="openai",
        choices=["openai", "anthropic", "qwen"],
        help="LLM provider to use (default: openai)"
    )
    parser.add_argument(
        "--subscale",
        type=str,
        default=None,
        help="Generate for specific subscale only (optional)"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to configuration file (default: config.yaml)"
    )
    parser.add_argument(
        "--parallel-workers",
        type=int,
        default=8,
        help="Number of parallel workers for text generation (default: 8)"
    )
    
    args = parser.parse_args()
    
    # Validate that number of workers doesn't exceed examples per subscale
    if args.parallel_workers > args.examples_per_subscale:
        print(f"⚠️  Warning: Number of parallel workers ({args.parallel_workers}) exceeds examples per subscale ({args.examples_per_subscale})")
        print(f"   Reducing workers to {args.examples_per_subscale} to prevent over-generation")
        args.parallel_workers = args.examples_per_subscale
    
    # Load configuration
    config = load_config(args.config)
    
    # Load EQ subscales from config (same logic as batch_generator.py)
    eq_scales_config = config.get("eq_scales", [])
    eq_subscales = []
    
    for scale in eq_scales_config:
        scale_name = scale.get("name", "")
        subscale_list = scale.get("subscales", [])
        for subscale in subscale_list:
            eq_subscales.append({
                "main_scale": scale_name,
                "subscale": subscale.get("name", ""),
                "description": subscale.get("description", ""),
                "full_name": f"{scale_name} - {subscale.get('name', '')}"
            })
    
    if not eq_subscales:
        print("❌ Error: No EQ subscales found in config.yaml")
        return
    
    # Shared state for thread-safe operations
    shared_duplicate_hashes: Set[str] = set()
    duplicate_lock = threading.Lock()
    id_counter = {
        "lock": threading.Lock(),
        "value": 0
    }
    
    output_base_path = Path(args.output_dir)
    output_base_path.mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*70}")
    print(f"TEXT GENERATION STARTED")
    print(f"{'='*70}")
    print(f"LLM Provider: {args.llm_provider}")
    print(f"Output Directory: {output_base_path}")
    if args.subscale:
        print(f"Subscale: {args.subscale}")
    else:
        print(f"Total Subscales: {len(eq_subscales)}")
        print(f"Target Examples per Subscale: {args.examples_per_subscale}")
        print(f"Total Target Examples: {len(eq_subscales) * args.examples_per_subscale}")
    print(f"Parallel Workers: {args.parallel_workers}")
    print(f"{'='*70}\n")
    
    # Filter subscales if specific subscale requested
    if args.subscale:
        eq_subscales = [s for s in eq_subscales if s.get("subscale") == args.subscale]
        if not eq_subscales:
            print(f"❌ Error: Subscale '{args.subscale}' not found in config")
            return
    
    # Statistics tracking
    stats = {
        "total_generated": 0,
        "total_successful": 0,
        "total_failed": 0,
        "subscales": {}
    }
    
    # Process each subscale
    from tqdm import tqdm
    from concurrent.futures import ThreadPoolExecutor, as_completed
    
    for subscale_info in tqdm(eq_subscales, desc="Processing subscales"):
        main_scale = subscale_info["main_scale"]
        subscale_name = subscale_info["subscale"]
        full_name = subscale_info["full_name"]
        
        print(f"\n{'='*70}")
        print(f"Processing: {full_name}")
        print(f"{'='*70}")
        
        subscale_stats = {
            "subscale": subscale_name,
            "main_scale": main_scale,
            "target_count": args.examples_per_subscale,
            "generated": 0,
            "successful": 0,
            "failed": 0
        }
        
        successful_count = 0
        attempt_count = 0
        max_attempts = args.examples_per_subscale * 1  # max_retries = 1
        
        # Create progress bar for this subscale
        pbar = tqdm(
            total=args.examples_per_subscale,
            desc=f"  {subscale_name[:30]:<30}",
            unit="example",
            leave=True,
            bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]'
        )
        
        def generate_text_worker(subscale_info, attempt_num):
            """Worker function to generate text content for one example."""
            try:
                text_generator = TextGenerator(
                    llm_provider=args.llm_provider,
                    config=config,
                    shared_duplicate_hashes=shared_duplicate_hashes,
                    duplicate_lock=duplicate_lock,
                    id_counter=id_counter
                )
                
                full_name = subscale_info["full_name"]
                text_content = text_generator.generate_text_content(
                    eq_scale=full_name,
                    scenario_type=None,
                    output_dir=str(output_base_path),
                    max_retries=3
                )
                
                if text_content:
                    return True, text_content, None
                else:
                    return False, None, "Text generation failed after retries"
            except Exception as e:
                error_msg = f"{type(e).__name__}: {str(e)}\n{traceback.format_exc()}"
                print(f"❌ Error in generate_text_worker (attempt {attempt_num}): {error_msg}")
                return False, None, error_msg
        
        # Use ThreadPoolExecutor for parallel generation
        with ThreadPoolExecutor(max_workers=args.parallel_workers) as executor:
            future_to_attempt = {}
            
            while successful_count < args.examples_per_subscale and attempt_count < max_attempts:
                remaining_needed = args.examples_per_subscale - successful_count
                
                if remaining_needed <= args.parallel_workers:
                    max_tasks_to_submit = min(remaining_needed, args.parallel_workers)
                else:
                    max_tasks_to_submit = args.parallel_workers * 2
                
                while (len(future_to_attempt) < max_tasks_to_submit and 
                       attempt_count < max_attempts and 
                       successful_count < args.examples_per_subscale):
                    attempt_count += 1
                    future = executor.submit(generate_text_worker, subscale_info, attempt_count)
                    future_to_attempt[future] = attempt_count
                
                # Process completed tasks
                for future in as_completed(future_to_attempt):
                    attempt_num = future_to_attempt.pop(future)
                    try:
                        success, text_content, error = future.result()
                        if success and text_content:
                            successful_count += 1
                            subscale_stats["successful"] += 1
                            subscale_stats["generated"] += 1
                            pbar.update(1)
                            pbar.set_postfix({
                                'success': successful_count,
                                'failed': subscale_stats["failed"],
                                'attempts': attempt_count
                            })
                        else:
                            subscale_stats["failed"] += 1
                            subscale_stats["generated"] += 1
                            pbar.set_postfix({
                                'success': successful_count,
                                'failed': subscale_stats["failed"],
                                'attempts': attempt_count
                            })
                            if error:
                                print(f"❌ Generation failed (attempt {attempt_num}): {error}")
                    except Exception as e:
                        error_msg = f"{type(e).__name__}: {str(e)}\n{traceback.format_exc()}"
                        print(f"❌ Exception processing future (attempt {attempt_num}): {error_msg}")
                        subscale_stats["failed"] += 1
                        subscale_stats["generated"] += 1
                        pbar.set_postfix({
                            'success': successful_count,
                            'failed': subscale_stats["failed"],
                            'attempts': attempt_count
                        })
                
                if successful_count >= args.examples_per_subscale:
                    break
            
            # Wait for remaining futures
            for future in as_completed(future_to_attempt):
                attempt_num = future_to_attempt.pop(future)
                try:
                    success, text_content, error = future.result()
                    if success and text_content:
                        successful_count += 1
                        subscale_stats["successful"] += 1
                        subscale_stats["generated"] += 1
                        pbar.update(1)
                        pbar.set_postfix({
                            'success': successful_count,
                            'failed': subscale_stats["failed"],
                            'attempts': attempt_count
                        })
                    else:
                        subscale_stats["failed"] += 1
                        subscale_stats["generated"] += 1
                        pbar.set_postfix({
                            'success': successful_count,
                            'failed': subscale_stats["failed"],
                            'attempts': attempt_count
                        })
                        if error:
                            print(f"❌ Generation failed (attempt {attempt_num}): {error}")
                except Exception as e:
                    error_msg = f"{type(e).__name__}: {str(e)}\n{traceback.format_exc()}"
                    print(f"❌ Exception processing future (attempt {attempt_num}): {error_msg}")
                    subscale_stats["failed"] += 1
                    subscale_stats["generated"] += 1
                    pbar.set_postfix({
                        'success': successful_count,
                        'failed': subscale_stats["failed"],
                        'attempts': attempt_count
                    })
        
        # Close progress bar for this subscale
        pbar.close()
        
        stats["subscales"][full_name] = subscale_stats
        stats["total_generated"] += subscale_stats["generated"]
        stats["total_successful"] += subscale_stats["successful"]
        stats["total_failed"] += subscale_stats["failed"]
        
        print(f"\n  ✓ Completed: {successful_count}/{args.examples_per_subscale} examples")
        if subscale_stats["generated"] > 0:
            print(f"  ✓ Success Rate: {successful_count/subscale_stats['generated']*100:.1f}%")
    
    # Print final summary
    print("\n" + "="*70)
    print("TEXT GENERATION SUMMARY")
    print("="*70)
    print(f"Total Generated: {stats['total_generated']}")
    print(f"Total Successful: {stats['total_successful']}")
    print(f"Total Failed: {stats['total_failed']}")
    if stats['total_generated'] > 0:
        success_rate = stats['total_successful'] / stats['total_generated'] * 100
        print(f"Success Rate: {success_rate:.1f}%")
    
    total_subscales = len(eq_subscales)
    target_total = total_subscales * args.examples_per_subscale
    print(f"\nTarget: {target_total} text examples")
    print(f"Actual: {stats['total_successful']} text examples")
    if target_total > 0:
        print(f"Coverage: {stats['total_successful']/target_total*100:.1f}%")
    
    print(f"\n✓ Text content saved to: {output_base_path / 'text_content'}")
    print("  Next step: Run generate_audio.py to generate audio files")
    print("="*70)


if __name__ == "__main__":
    main()
