#!/usr/bin/env python3
"""
Filter tone evaluation results to find examples where both sentence 4 and 6 are correct.

Usage:
    python tone_filter.py <results_json_file>
    python tone_filter.py <results_json_file> --output <output_file>
    python tone_filter.py <results_json_file> --json  # Output as JSON array
"""

import json
import argparse
from pathlib import Path
from typing import List, Dict, Any


def load_results(json_file: Path) -> Dict[str, Any]:
    """Load tone evaluation results from JSON file."""
    with open(json_file, 'r', encoding='utf-8') as f:
        return json.load(f)


def filter_both_correct(results_data: Dict[str, Any]) -> List[str]:
    """
    Filter dataset_ids where both sentence 4 and 6 are correct.
    
    Args:
        results_data: Dictionary containing tone evaluation results
        
    Returns:
        List of dataset_ids where both sentences are correct
    """
    results = results_data.get("results", [])
    
    # Group results by dataset_id
    by_dataset = {}
    for result in results:
        dataset_id = result.get("dataset_id")
        if not dataset_id:
            continue
        
        if dataset_id not in by_dataset:
            by_dataset[dataset_id] = {}
        
        sentence_num = result.get("sentence_number")
        is_correct = result.get("correct", False)
        
        if sentence_num == 4:
            by_dataset[dataset_id]["sentence_4"] = is_correct
        elif sentence_num == 6:
            by_dataset[dataset_id]["sentence_6"] = is_correct
    
    # Find dataset_ids where both are correct
    both_correct = []
    for dataset_id, sentences in by_dataset.items():
        s4_correct = sentences.get("sentence_4", False)
        s6_correct = sentences.get("sentence_6", False)
        
        if s4_correct and s6_correct:
            both_correct.append(dataset_id)
    
    return both_correct


def main():
    parser = argparse.ArgumentParser(
        description="Filter tone evaluation results to find examples where both sentence 4 and 6 are correct"
    )
    parser.add_argument(
        "results_file",
        type=str,
        help="Path to tone evaluation results JSON file"
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default=None,
        help="Output file path (default: print to stdout)"
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output as JSON array instead of newline-separated list"
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="Print statistics about the filtering"
    )
    
    args = parser.parse_args()
    
    # Load results
    results_file = Path(args.results_file)
    if not results_file.exists():
        print(f"Error: File not found: {results_file}")
        return 1
    
    try:
        results_data = load_results(results_file)
    except Exception as e:
        print(f"Error loading results file: {e}")
        return 1
    
    # Filter for both correct
    both_correct_ids = filter_both_correct(results_data)
    
    # Print statistics if requested
    if args.stats:
        total_examples = results_data.get("total_examples", 0)
        total_evaluated = results_data.get("total_evaluated", 0)
        total_correct = results_data.get("total_correct", 0)
        accuracy = results_data.get("accuracy", 0.0)
        
        print(f"Total examples: {total_examples}")
        print(f"Total evaluated: {total_evaluated}")
        print(f"Total correct: {total_correct}")
        print(f"Overall accuracy: {accuracy:.4f}")
        print(f"Examples with both S4 and S6 correct: {len(both_correct_ids)}")
        if total_examples > 0:
            both_correct_rate = len(both_correct_ids) / total_examples
            print(f"Both correct rate: {both_correct_rate:.4f}")
        print()
    
    # Output results
    if args.json:
        output_text = json.dumps(both_correct_ids, indent=2)
    else:
        output_text = "\n".join(both_correct_ids)
    
    if args.output:
        output_path = Path(args.output)
        output_path.write_text(output_text, encoding='utf-8')
        print(f"Results written to: {output_path}")
        print(f"Total dataset_ids with both correct: {len(both_correct_ids)}")
    else:
        print(output_text)
    
    return 0


if __name__ == "__main__":
    exit(main())

