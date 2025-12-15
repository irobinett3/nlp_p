#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# training_pipeline/pipeline.py

"""
Main orchestration for risk detection training pipeline

Coordinates:
1. Multi-source labeling (FinBERT + Phrasebank + LLM)
2. BIO tagging for span detection
3. Historical ground truth integration
4. LLM baseline evaluation

Each run saves to a unique timestamped directory.
"""

import sys
import os
import sqlite3
from typing import Optional, Dict, List
from tqdm import tqdm
from sklearn.model_selection import train_test_split

from .config import DB_PATH, HIGH_QUALITY_CONFIDENCE, MEDIUM_QUALITY_CONFIDENCE, get_run_directory
from .labelers import MultiSourceLabeler
from .bio_tagger import BIOTagger
from .ground_truth_loader import load_ground_truth_documents
from .llm_evaluator import LLMEvaluator
from .data_saver import save_all_datasets
from .report_generator import generate_report

import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

class RiskTrainingPipeline:
    """Main pipeline orchestrator"""
    
    def __init__(self, company: Optional[str] = None, ticker: Optional[str] = None):
        print("="*80)
        print("RISK DETECTION TRAINING DATA GENERATION PIPELINE")
        print("="*80)
        
        # Generate unique output directory for this run
        self.output_dir = get_run_directory(company, ticker)
        os.makedirs(self.output_dir, exist_ok=True)
        
        print(f"\n📁 Output directory: {self.output_dir}")
        print(f"   All datasets will be saved here")
        
        # Initialize components
        self.labeler = MultiSourceLabeler()
        self.bio_tagger = BIOTagger()
        self.llm_evaluator = LLMEvaluator()
    
    def run(
        self,
        company: Optional[str] = None,
        ticker: Optional[str] = None,
        limit: int = 500,
        skip_llm_eval: bool = False
    ) -> Dict:
        """
        Execute full pipeline
        
        Args:
            company: Filter by company name
            ticker: Filter by ticker symbol
            limit: Max documents to process
            skip_llm_eval: Skip LLM baseline evaluation
            
        Returns:
            Dictionary with all datasets and metrics
        """
        
        # Step 1: Load documents
        documents = self._load_documents(company, ticker, limit)
        
        # Step 2: Multi-source labeling
        labeled_data = self._label_documents(documents)
        
        # Step 3: BIO tagging
        bio_tagged_data = self._generate_bio_tags(documents)
        
        # Step 4: Load ground truth
        ground_truth_data = self._load_ground_truth()
        
        # Step 5: Create train/val/test splits
        datasets = self._create_splits(labeled_data, bio_tagged_data, ground_truth_data)
        
        # Step 6: LLM baseline evaluation
        if not skip_llm_eval:
            datasets['llm_baseline'] = self._evaluate_llm_baseline(datasets)
        else:
            datasets['llm_baseline'] = {}
        
        # Step 7: Save datasets (to unique run directory)
        save_all_datasets(datasets, output_dir=self.output_dir)
        
        # Step 8: Generate report
        report = generate_report(datasets, output_dir=self.output_dir)
        
        # Step 9: Save run metadata
        self._save_run_metadata(company, ticker, limit, datasets)
        
        # Summary
        self._print_summary(datasets)
        
        return datasets
    
    def _load_documents(
        self,
        company: Optional[str],
        ticker: Optional[str],
        limit: int
    ) -> List[Dict]:
        """Load documents from database"""
        
        print(f"\n[Step 1/9] Loading documents from database...")
        
        con = sqlite3.connect(DB_PATH)
        con.row_factory = sqlite3.Row
        cursor = con.cursor()
        
        query = "SELECT * FROM documents WHERE raw_text IS NOT NULL"
        params = []
        
        if company:
            query += " AND company LIKE ?"
            params.append(f"%{company}%")
        if ticker:
            query += " AND ticker = ?"
            params.append(ticker)
        
        query += f" LIMIT {limit}"
        
        cursor.execute(query, params)
        documents = [dict(row) for row in cursor.fetchall()]
        con.close()
        
        print(f"  ✓ Loaded {len(documents)} documents")
        
        return documents
    
    def _label_documents(self, documents: List[Dict]) -> List[Dict]:
        """Apply multi-source labeling"""
        
        print(f"\n[Step 2/9] Multi-source labeling...")
        
        labeled_data = []
        
        for doc in tqdm(documents, desc="Labeling"):
            try:
                labels = self.labeler.label_document(
                    doc['raw_text'],
                    metadata={
                        'source': doc.get('source'),
                        'company': doc.get('company'),
                        'published_at': doc.get('published_at')
                    }
                )
                
                labeled_data.append({
                    **doc,
                    'labels': labels
                })
            except Exception as e:
                print(f"  ⚠️ Error labeling doc {doc.get('id')}: {e}")
        
        # Quality filtering
        high_quality = [
            d for d in labeled_data 
            if d['labels']['confidence'] >= HIGH_QUALITY_CONFIDENCE
        ]
        medium_quality = [
            d for d in labeled_data 
            if MEDIUM_QUALITY_CONFIDENCE <= d['labels']['confidence'] < HIGH_QUALITY_CONFIDENCE
        ]
        
        print(f"  ✓ High quality (2-3 agreement): {len(high_quality)}")
        print(f"  ✓ Medium quality: {len(medium_quality)}")
        
        return labeled_data
    
    def _generate_bio_tags(self, documents: List[Dict]) -> List[Dict]:
        """Generate BIO tags for span detection"""
        
        print(f"\n[Step 3/9] BIO tagging for span detection...")
        
        bio_tagged_data = []
        
        # Limit for efficiency
        sample_docs = documents[:200]
        
        for doc in tqdm(sample_docs, desc="BIO tagging"):
            try:
                bio_result = self.bio_tagger.generate_bio_tags(
                    doc['raw_text'],
                    finbert_labeler=self.labeler.finbert
                )
                
                bio_tagged_data.append({
                    **doc,
                    'bio_tags': bio_result
                })
            except Exception as e:
                print(f"  ⚠️ Error BIO tagging doc {doc.get('id')}: {e}")
        
        total_sentences = sum(
            d['bio_tags']['total_sentences'] for d in bio_tagged_data
        )
        print(f"  ✓ Generated BIO tags for {total_sentences} sentences")
        
        return bio_tagged_data
    
    def _load_ground_truth(self) -> List[Dict]:
        """Load historical ground truth"""
        
        print(f"\n[Step 4/9] Loading historical ground truth...")
        return load_ground_truth_documents()
    
    def _create_splits(
        self,
        labeled_data: List[Dict],
        bio_tagged_data: List[Dict],
        ground_truth_data: List[Dict]
    ) -> Dict:
        """Create train/val/test splits"""
        
        print(f"\n[Step 5/9] Creating train/val/test splits...")
        
        # Classification dataset - combine ground truth with high quality labels
        high_quality = [
            d for d in labeled_data 
            if d['labels']['confidence'] >= HIGH_QUALITY_CONFIDENCE
        ]
        
        if ground_truth_data:
            all_classification = ground_truth_data + high_quality
            print(f"  ✓ Using {len(ground_truth_data)} ground truth examples")
        else:
            all_classification = high_quality
            print(f"  ✓ Using {len(high_quality)} labeled examples")
        
        # Check class distribution
        from collections import Counter
        class_counts = Counter(d['labels']['risk_category'] for d in all_classification)
        print(f"  Class distribution: {dict(class_counts)}")
        
        # Check if we can stratify (all classes need >= 2 examples)
        can_stratify = all(count >= 2 for count in class_counts.values())
        
        # Split classification data
        if len(all_classification) < 3:
            print(f"  ⚠️ Too few examples ({len(all_classification)}) for proper splits")
            train_clf = all_classification
            val_clf = []
            test_clf = []
        else:
            try:
                if can_stratify:
                    # Use stratified split (keeps class proportions)
                    train_clf, temp = train_test_split(
                        all_classification,
                        test_size=0.3,
                        random_state=42,
                        stratify=[d['labels']['risk_category'] for d in all_classification]
                    )
                    if len(temp) >= 2:
                        # Check if temp can be stratified
                        temp_counts = Counter(d['labels']['risk_category'] for d in temp)
                        temp_can_stratify = all(count >= 2 for count in temp_counts.values())
                        
                        if temp_can_stratify:
                            val_clf, test_clf = train_test_split(
                                temp,
                                test_size=0.5,
                                random_state=42,
                                stratify=[d['labels']['risk_category'] for d in temp]
                            )
                        else:
                            # Can't stratify temp, just split randomly
                            val_clf, test_clf = train_test_split(
                                temp,
                                test_size=0.5,
                                random_state=42
                            )
                    else:
                        val_clf = temp
                        test_clf = []
                else:
                    # Can't stratify - use random split
                    print(f"  ⚠️ Skipping stratification (some classes have only 1 example)")
                    train_clf, temp = train_test_split(
                        all_classification,
                        test_size=0.3,
                        random_state=42
                    )
                    if len(temp) >= 2:
                        val_clf, test_clf = train_test_split(
                            temp,
                            test_size=0.5,
                            random_state=42
                        )
                    else:
                        val_clf = temp
                        test_clf = []
            except ValueError as e:
                # Fallback: just do a simple split
                print(f"  ⚠️ Stratification failed, using random split: {e}")
                train_clf, temp = train_test_split(
                    all_classification,
                    test_size=0.3,
                    random_state=42
                )
                if len(temp) >= 2:
                    val_clf, test_clf = train_test_split(temp, test_size=0.5, random_state=42)
                else:
                    val_clf = temp
                    test_clf = []
        return {
            'classification': {
                'train': train_clf,
                'val': val_clf,
                'test': test_clf
            },
            'span_detection': {
                'train': bio_tagged_data,  # You'll need to split this too if desired
                'val': [],
                'test': []
            },
            'attributions': []  # Or however you want to handle attributions
        }
        
    
    def _evaluate_llm_baseline(self, datasets: Dict) -> Dict:
        """Evaluate LLM baseline"""
        
        print(f"\n[Step 6/9] LLM baseline evaluation...")
        
        # Create test set from recent high-quality + ground truth
        test_set = (
            datasets['classification']['test'][-30:]
        )
        
        return self.llm_evaluator.evaluate_baseline(test_set)
    
    def _save_run_metadata(self, company: Optional[str], ticker: Optional[str], 
                           limit: int, datasets: Dict):
        """Save metadata about this run"""
        
        import json
        from datetime import datetime
        
        metadata = {
            'timestamp': datetime.now().isoformat(),
            'company': company,
            'ticker': ticker,
            'limit': limit,
            'database': DB_PATH,
            'output_dir': self.output_dir,
            'statistics': {
                'total_documents': len(datasets['classification']['train']) + 
                                 len(datasets['classification']['val']) + 
                                 len(datasets['classification']['test']),
                'train_examples': len(datasets['classification']['train']),
                'val_examples': len(datasets['classification']['val']),
                'test_examples': len(datasets['classification']['test']),
                'bio_sentences': sum(
                    d.get('bio_tags', {}).get('total_sentences', 0) 
                    for d in datasets['span_detection']['train']
                )
            }
        }
        
        metadata_path = os.path.join(self.output_dir, 'run_metadata.json')
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"\n[Step 7/9] Saved run metadata to {metadata_path}")
    
    def _print_summary(self, datasets: Dict):
        """Print summary statistics"""
        
        print("\n" + "="*80)
        print("✓ PIPELINE COMPLETE!")
        print("="*80)
        
        clf = datasets['classification']
        bio = datasets['span_detection']
        llm = datasets.get('llm_baseline', {})
        attr = datasets.get('attributions', [])
        
        print(f"\n📁 All outputs saved to: {self.output_dir}")
        print(f"   - training_report.md")
        print(f"   - run_metadata.json")
        print(f"   - classification/*.jsonl")
        print(f"   - span_detection/*.conll")
        
        print(f"\n📊 Dataset Summary:")
        print(f"   Classification train: {len(clf['train'])} examples")
        print(f"   Classification val: {len(clf['val'])} examples")
        print(f"   Classification test: {len(clf['test'])} examples")
        print(f"   Span detection train: {len(bio['train'])} documents")
        print(f"   Attribution examples: {len(attr)}")
        
        if llm.get('best_configuration'):
            best = llm['best_configuration']
            print(f"   LLM baseline: F1={best.get('f1', 0):.3f}, cost=${best.get('cost_per_doc', 0):.4f}/doc")
        
        print(f"\n🚀 Next steps:")
        print(f"   1. Review {self.output_dir}/training_report.md")
        print(f"   2. Train models using the generated datasets")
        print(f"   3. Compare fine-tuned model vs LLM baseline")


def main():
    """CLI entry point"""
    
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Generate comprehensive training data for risk detection"
    )
    parser.add_argument(
        '--company',
        help='Filter by company name',
        default=None
    )
    parser.add_argument(
        '--ticker',
        help='Filter by ticker symbol',
        default=None
    )
    parser.add_argument(
        '--limit',
        type=int,
        default=500,
        help='Max documents to process (default: 500)'
    )
    parser.add_argument(
        '--skip-llm',
        action='store_true',
        help='Skip LLM baseline evaluation (saves cost)'
    )
    
    args = parser.parse_args()
    
    # Check API keys
    from .config import OPENAI_API_KEY
    if not OPENAI_API_KEY and not args.skip_llm:
        print("⚠️  Warning: OPENAI_API_KEY not set. LLM features will be limited.")
        print("   Set environment variable or use --skip-llm flag")
    
    # Run pipeline
    try:
        pipeline = RiskTrainingPipeline(company=args.company, ticker=args.ticker)
        datasets = pipeline.run(
            company=args.company,
            ticker=args.ticker,
            limit=args.limit,
            skip_llm_eval=args.skip_llm
        )
        
        print("\n✓ Success! Training data generated.")
        
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()