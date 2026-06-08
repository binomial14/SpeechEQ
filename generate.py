"""Main script for batch data generation across all EQ-i 2.0 subscales."""
import argparse
import yaml
from pathlib import Path
from dotenv import load_dotenv
from src.data_generation.batch_generator import BatchGenerator

# Load environment variables (override system env vars with .env file)
load_dotenv(override=True)


def load_config(config_path: str = "config.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(
        description="Batch generate SpeechEQ datasets for all EQ-i 2.0 subscales"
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
        help="Base output directory for batch generation"
    )
    parser.add_argument(
        "--llm-provider",
        type=str,
        default="openai",
        choices=["openai", "anthropic", "qwen"],
        help="LLM provider to use"
    )
    parser.add_argument(
        "--tts-provider",
        type=str,
        default="openai",
        choices=["openai", "qwen3"],
        help="TTS provider to use"
    )
    parser.add_argument(
        "--audio-model",
        type=str,
        default=None,
        choices=["audioflamingo", "llama"],
        help="Audio model provider for post-TTS filtering (optional)"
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
        help="Path to configuration file"
    )
    parser.add_argument(
        "--parallel-workers",
        type=int,
        default=8,
        help="Number of parallel workers for generation (default: 8)"
    )
    
    args = parser.parse_args()
    
    # Validate that number of workers doesn't exceed examples per subscale
    if args.parallel_workers > args.examples_per_subscale:
        print(f"⚠️  Warning: Number of parallel workers ({args.parallel_workers}) exceeds examples per subscale ({args.examples_per_subscale})")
        print(f"   Reducing workers to {args.examples_per_subscale} to prevent over-generation")
        args.parallel_workers = args.examples_per_subscale
    
    # Note: Local TTS providers (like Qwen3-TTS) now support parallel workers
    # through a shared model instance with thread-safe locking
    local_tts_providers = ["qwen3", "qwen3-tts", "local"]
    if args.tts_provider.lower() in local_tts_providers and args.parallel_workers > 1:
        print(f"ℹ️  Info: Using local TTS provider '{args.tts_provider}' with {args.parallel_workers} workers")
        print(f"   A shared model instance will be created for thread-safe parallel processing")
    
    # Load configuration
    config = load_config(args.config)
    
    # Initialize batch generator
    batch_generator = BatchGenerator(
        llm_provider=args.llm_provider,
        tts_provider=args.tts_provider,
        audio_model_provider=args.audio_model,
        config=config
    )
    
    # Generate batch
    if args.subscale:
        # Generate for specific subscale
        print(f"Generating {args.examples_per_subscale} examples for subscale: {args.subscale}")
        stats = batch_generator.generate_for_subscale(
            subscale_name=args.subscale,
            num_examples=args.examples_per_subscale,
            output_dir=args.output_dir,
            num_workers=args.parallel_workers
        )
    else:
        # Generate for all subscales
        print(f"Generating {args.examples_per_subscale} examples per subscale")
        print(f"Total subscales: {len(batch_generator.eq_subscales)}")
        print(f"Total target examples: {len(batch_generator.eq_subscales) * args.examples_per_subscale}")
        
        stats = batch_generator.generate_batch(
            examples_per_subscale=args.examples_per_subscale,
            output_base_dir=args.output_dir,
            num_workers=args.parallel_workers
        )
    
    # Print final summary
    print("\n" + "="*70)
    print("BATCH GENERATION SUMMARY")
    print("="*70)
    print(f"Total Generated: {stats['total_generated']}")
    print(f"Total Successful: {stats['total_successful']}")
    print(f"Total Failed: {stats['total_failed']}")
    print(f"Success Rate: {stats['success_rate']:.1f}%")
    
    # Calculate expected vs actual
    total_subscales = len(batch_generator.eq_subscales)
    target_total = total_subscales * args.examples_per_subscale
    print(f"\nTarget: {target_total} examples")
    print(f"Actual: {stats['total_successful']} examples")
    print(f"Coverage: {stats['total_successful']/target_total*100:.1f}%")
    
    if stats['total_successful'] >= 200:
        print("\n✓ SUCCESS: Generated at least 200 usable examples!")
    else:
        print(f"\n⚠ WARNING: Only {stats['total_successful']} examples generated (target: 200+)")
        print("  Consider increasing --examples-per-subscale or checking filter settings")
    
    print("="*70)


if __name__ == "__main__":
    main()

