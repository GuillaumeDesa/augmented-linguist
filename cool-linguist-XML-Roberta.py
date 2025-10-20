"""
Enhanced XLM-RoBERTa Training Pipeline

Optimized for training transformer models with quality assessment.
Includes automatic device detection, memory optimization, and comprehensive testing.
"""

import gc
import os
import time
from collections import Counter
from typing import Tuple, List, Dict, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    precision_score,
)
from scipy.special import softmax
from tqdm import tqdm
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
)
from datasets import Dataset
import evaluate


class DeviceManager:
    """Manages device selection and memory optimization."""

    @staticmethod
    def setup() -> Tuple[str, torch.device]:
        """Set up the best available device with memory optimization."""
        if torch.cuda.is_available():
            device = torch.device("cuda")
            torch.cuda.empty_cache()
            device_name = torch.cuda.get_device_name()
            total_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
            print(f"✅ Using GPU: {device_name}")
            print(f"   GPU Memory: {total_memory:.1f} GB")
            return "gpu", device
        else:
            device = torch.device("cpu")
            print("⚠️ Using CPU (training will be slower)")
            return "cpu", device


class DataLoader:
    """Handles efficient data loading and preprocessing."""

    @staticmethod
    def load_data(
        annotated_path: str,
        unannotated_path: str,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, LabelEncoder, int]:
        """Load data with memory optimization."""
        print("📂 Loading data files...")

        annotated_cols = ["occurrences", "interpretation"]
        unannotated_cols = ["match_context"]

        try:
            annotated_df = pd.read_excel(annotated_path, usecols=annotated_cols)
            unannotated_df = pd.read_excel(unannotated_path, usecols=unannotated_cols)
        except FileNotFoundError:
            print("❌ Files not found. Please provide valid file paths.")
            raise

        print(f"📊 Annotated samples: {len(annotated_df)}")
        print(f"📊 Unannotated samples: {len(unannotated_df)}")

        # Preprocess
        annotated_df["interpretation"] = (
            annotated_df["interpretation"].str.strip().str.capitalize()
        )

        # Encode labels
        label_encoder = LabelEncoder()
        annotated_df["label"] = label_encoder.fit_transform(
            annotated_df["interpretation"]
        )

        label_mapping = dict(
            zip(
                label_encoder.classes_,
                label_encoder.transform(label_encoder.classes_),
            )
        )
        print(f"🏷️ Label Mapping: {label_mapping}")

        return annotated_df, unannotated_df, label_encoder, len(label_mapping)

    @staticmethod
    def create_train_test_split(
        annotated_df: pd.DataFrame, test_size: float = 0.15
    ) -> Tuple[Dataset, Dataset]:
        """Create train/test datasets."""
        train_df, test_df = train_test_split(
            annotated_df,
            test_size=test_size,
            random_state=42,
            stratify=annotated_df["label"],
        )

        print(f"📈 Training samples: {len(train_df)}")
        print(f"🧪 Test samples: {len(test_df)}")

        train_dataset = Dataset.from_pandas(
            train_df[["occurrences", "label"]].rename(columns={"occurrences": "text"})
        )
        test_dataset = Dataset.from_pandas(
            test_df[["occurrences", "label"]].rename(columns={"occurrences": "text"})
        )

        del train_df, test_df
        gc.collect()

        return train_dataset, test_dataset


class ModelManager:
    """Handles model loading and configuration."""

    @staticmethod
    def load_model_and_tokenizer(
        model_name: str, num_labels: int, device: torch.device
    ) -> Tuple:
        """Load model and tokenizer."""
        print(f"\n🤖 Loading {model_name}...")

        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=num_labels
        )

        if device.type == "cuda":
            model = model.to(device)

        return model, tokenizer

    @staticmethod
    def tokenize_datasets(
        train_dataset: Dataset,
        test_dataset: Dataset,
        tokenizer,
        max_length: int = 256,
    ) -> Tuple[Dataset, Dataset]:
        """Tokenize datasets."""
        print("🔤 Tokenizing datasets...")

        def tokenize_function(examples):
            return tokenizer(
                examples["text"],
                truncation=True,
                padding="max_length",
                max_length=max_length,
            )

        train_dataset = train_dataset.map(
            tokenize_function, batched=True, batch_size=100
        )
        test_dataset = test_dataset.map(
            tokenize_function, batched=True, batch_size=100
        )

        train_dataset.set_format(
            "torch", columns=["input_ids", "attention_mask", "label"]
        )
        test_dataset.set_format(
            "torch", columns=["input_ids", "attention_mask", "label"]
        )

        return train_dataset, test_dataset


class MetricsComputer:
    """Computes training metrics."""

    @staticmethod
    def compute_metrics(eval_pred) -> Dict[str, float]:
        """Compute essential metrics."""
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)

        accuracy = evaluate.load("accuracy").compute(
            predictions=predictions, references=labels
        )
        f1 = evaluate.load("f1").compute(
            predictions=predictions, references=labels, average="weighted"
        )

        return {"accuracy": accuracy["accuracy"], "f1": f1["f1"]}


class TrainerConfig:
    """Training configuration."""

    @staticmethod
    def get_training_args(device_type: str) -> TrainingArguments:
        """Get optimized training arguments."""
        if device_type == "gpu":
            train_batch_size = 8
            eval_batch_size = 16
            gradient_accumulation_steps = 2
        else:
            train_batch_size = 4
            eval_batch_size = 8
            gradient_accumulation_steps = 4

        return TrainingArguments(
            output_dir="./results",
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="eval_f1",
            greater_is_better=True,
            num_train_epochs=5,
            per_device_train_batch_size=train_batch_size,
            per_device_eval_batch_size=eval_batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            warmup_steps=50,
            weight_decay=0.01,
            learning_rate=3e-5,
            logging_steps=25,
            save_total_limit=1,
            seed=42,
            fp16=False,
            dataloader_num_workers=0,
            report_to=None,
            remove_unused_columns=True,
            push_to_hub=False,
            dataloader_pin_memory=False,
            skip_memory_metrics=True,
        )


class ModelTrainer:
    """Handles model training."""

    def __init__(self, model, train_dataset: Dataset, test_dataset: Dataset):
        self.model = model
        self.train_dataset = train_dataset
        self.test_dataset = test_dataset

    def train(
        self, device_type: str, target_f1: float = 0.80
    ) -> Tuple[Trainer, Dict]:
        """Train the model."""
        print(f"\n🎯 Target F1 Score: {target_f1}")
        print("🚀 Starting training...")

        training_args = TrainerConfig.get_training_args(device_type)

        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=self.train_dataset,
            eval_dataset=self.test_dataset,
            compute_metrics=MetricsComputer.compute_metrics,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
        )

        start_time = time.time()
        trainer.train()
        training_time = time.time() - start_time

        print(f"⏱️ Training completed in {training_time / 60:.1f} minutes")

        final_metrics = trainer.evaluate()
        final_f1 = final_metrics.get("eval_f1", 0)

        print(f"\n📈 Final Results:")
        print(f"   F1 Score: {final_f1:.4f}")
        print(f"   Accuracy: {final_metrics.get('eval_accuracy', 0):.4f}")

        if final_f1 >= target_f1:
            print("🎉 Target F1 score achieved!")
        else:
            print("⚠️ Target not reached, but model is trained")

        return trainer, final_metrics


class Predictor:
    """Handles predictions on new data."""

    @staticmethod
    def predict(
        trainer: Trainer,
        unannotated_df: pd.DataFrame,
        tokenizer,
        label_encoder: LabelEncoder,
        chunk_size: int = 1000,
    ) -> Tuple[List, List]:
        """Run predictions in batches."""
        print("\n📮 Making predictions on unannotated data...")

        all_predictions = []
        all_scores = []

        for i in tqdm(
            range(0, len(unannotated_df), chunk_size), desc="Processing chunks"
        ):
            chunk = unannotated_df.iloc[i : i + chunk_size]

            chunk_dataset = Dataset.from_pandas(
                chunk[["match_context"]].rename(columns={"match_context": "text"})
            )

            tokenized_chunk = chunk_dataset.map(
                lambda examples: tokenizer(
                    examples["text"],
                    truncation=True,
                    padding="max_length",
                    max_length=256,
                ),
                batched=True,
            )
            tokenized_chunk.set_format(
                "torch", columns=["input_ids", "attention_mask"]
            )

            predictions = trainer.predict(tokenized_chunk)

            predicted_class_ids = predictions.predictions.argmax(axis=1)
            predicted_labels = label_encoder.inverse_transform(predicted_class_ids)

            probabilities = softmax(predictions.predictions, axis=1)
            prediction_scores = np.max(probabilities, axis=1)

            all_predictions.extend(predicted_labels)
            all_scores.extend(prediction_scores)

            del chunk_dataset, tokenized_chunk, predictions
            gc.collect()

        return all_predictions, all_scores


class QualityAssessment:
    """Quality testing and visualization."""

    @staticmethod
    def plot_confusion_matrix(
        trainer: Trainer,
        test_dataset: Dataset,
        label_encoder: LabelEncoder,
        save_fig: bool = True,
    ) -> np.ndarray:
        """Plot confusion matrix."""
        print("\n📊 Generating confusion matrix...")

        predictions = trainer.predict(test_dataset)
        y_true = test_dataset["label"]
        y_pred = predictions.predictions.argmax(axis=1)

        assert len(y_true) == len(y_pred), "Mismatch between y_true and y_pred"

        conf_matrix = confusion_matrix(y_true, y_pred)
        target_names = label_encoder.classes_

        plt.figure(figsize=(8, 6))
        sns.heatmap(
            conf_matrix,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=target_names,
            yticklabels=target_names,
        )
        plt.title("Confusion Matrix", fontsize=14, fontweight="bold")
        plt.xlabel("Predictions")
        plt.ylabel("True Labels")

        if save_fig:
            plt.savefig("confusion_matrix.png", dpi=300, bbox_inches="tight")
            print("💾 Confusion matrix saved as 'confusion_matrix.png'")

        plt.show()
        return y_pred

    @staticmethod
    def plot_prediction_distribution(
        predictions: List,
        title: str = "Prediction Distribution",
        save_fig_name: str = "prediction_distribution.png",
        save_fig: bool = True,
    ) -> None:
        """Plot prediction distribution."""
        print(f"\n📊 Generating {title} plot...")

        pred_counts = Counter(predictions)
        assert len(pred_counts) > 0, "No predictions found!"

        labels, counts = zip(*sorted(pred_counts.items()))
        colors = plt.cm.Set3(np.linspace(0, 1, len(labels)))

        plt.figure(figsize=(10, 6))
        bars = plt.bar(labels, counts, color=colors, alpha=0.8)
        plt.title(title, fontsize=14, fontweight="bold")
        plt.xlabel("Predicted Classes")
        plt.ylabel("Number of Predictions")

        total = sum(counts)
        for bar, count in zip(bars, counts):
            plt.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 5,
                f"{(count / total) * 100:.1f}%",
                ha="center",
                va="bottom",
                fontweight="bold",
            )

        if save_fig:
            plt.savefig(save_fig_name, dpi=300, bbox_inches="tight")
            print(f"💾 {title} saved as '{save_fig_name}'")

        plt.show()

    @staticmethod
    def plot_precision_by_class(
        trainer: Trainer,
        test_dataset: Dataset,
        label_encoder: LabelEncoder,
        save_fig: bool = True,
    ) -> None:
        """Plot precision by class."""
        print("\n📈 Generating precision by class plot...")

        predictions = trainer.predict(test_dataset)
        y_true = test_dataset["label"]
        y_pred = predictions.predictions.argmax(axis=1)
        target_names = label_encoder.classes_

        precision = precision_score(
            y_true, y_pred, average=None, labels=np.arange(len(target_names))
        )

        plt.figure(figsize=(8, 5))
        colors = plt.cm.viridis(np.linspace(0, 1, len(target_names)))
        bars = plt.bar(target_names, precision, color=colors)

        plt.title("Precision by Class", fontsize=14, fontweight="bold")
        plt.xlabel("Class")
        plt.ylabel("Precision")
        plt.ylim(0, 1.05)

        for bar in bars:
            yval = bar.get_height()
            plt.text(
                bar.get_x() + bar.get_width() / 2,
                yval + 0.01,
                f"{yval:.2f}",
                ha="center",
                va="bottom",
                fontweight="bold",
            )

        if save_fig:
            plt.savefig("precision_by_class.png", dpi=300, bbox_inches="tight")
            print("💾 Precision by class plot saved as 'precision_by_class.png'")

        plt.show()

    @staticmethod
    def run_quality_tests(
        trainer: Trainer,
        test_dataset: Dataset,
        label_encoder: LabelEncoder,
        predictions: Optional[List] = None,
    ) -> np.ndarray:
        """Run comprehensive quality tests."""
        print("\n🔬 Running Model Quality Tests")
        print("=" * 50)

        print("1️⃣ Testing model performance with confusion matrix...")
        test_predictions_ids = QualityAssessment.plot_confusion_matrix(
            trainer, test_dataset, label_encoder
        )
        test_predictions_labels = label_encoder.inverse_transform(test_predictions_ids)

        print("\n2️⃣ Analyzing test set prediction distribution...")
        QualityAssessment.plot_prediction_distribution(
            test_predictions_labels,
            title="Prediction Distribution (Test Set)",
            save_fig_name="test_prediction_distribution.png",
        )

        print("\n3️⃣ Analyzing precision by class (Test Set)...")
        QualityAssessment.plot_precision_by_class(trainer, test_dataset, label_encoder)

        if predictions is not None:
            print("\n4️⃣ Analyzing unannotated data prediction distribution...")
            QualityAssessment.plot_prediction_distribution(
                predictions,
                title="Prediction Distribution (Unannotated Data)",
                save_fig_name="unannotated_prediction_distribution.png",
            )

        print("\n5️⃣ Detailed Classification Report:")
        print("-" * 40)
        y_true = test_dataset["label"]
        report = classification_report(
            y_true, test_predictions_ids, target_names=label_encoder.classes_, digits=4
        )
        print(report)

        print("\n✅ Quality tests completed!")
        return test_predictions_ids


def main(
    annotated_path: str,
    unannotated_path: str,
    model_name: str = "xlm-roberta-base",
) -> None:
    """Run the complete pipeline."""
    print("🚀 Starting XLM-RoBERTa Training Pipeline")

    # Setup
    device_type, device = DeviceManager.setup()

    # Load data
    annotated_df, unannotated_df, label_encoder, num_labels = DataLoader.load_data(
        annotated_path, unannotated_path
    )

    # Create datasets
    train_dataset, test_dataset = DataLoader.create_train_test_split(annotated_df)

    # Load model
    model, tokenizer = ModelManager.load_model_and_tokenizer(
        model_name, num_labels, device
    )

    # Tokenize
    train_dataset, test_dataset = ModelManager.tokenize_datasets(
        train_dataset, test_dataset, tokenizer
    )

    # Train
    trainer_obj = ModelTrainer(model, train_dataset, test_dataset)
    trainer, metrics = trainer_obj.train(device_type)

    # Quality tests on test set
    print("\n" + "=" * 60)
    print("🔬 QUALITY ASSESSMENT - TEST SET ANALYSIS")
    print("=" * 60)
    test_predictions = QualityAssessment.run_quality_tests(
        trainer, test_dataset, label_encoder
    )

    # Predict on unannotated data
    predictions, scores = Predictor.predict(
        trainer, unannotated_df, tokenizer, label_encoder
    )

    # Quality tests on predictions
    print("\n" + "=" * 60)
    print("🔬 QUALITY ASSESSMENT - UNANNOTATED DATA ANALYSIS")
    print("=" * 60)
    QualityAssessment.run_quality_tests(
        trainer, test_dataset, label_encoder, predictions
    )

    # Save results
    unannotated_df["predicted_interpretation"] = predictions
    unannotated_df["prediction_score"] = scores

    output_file = "cool.unannotated.with_predictions.xlsx"
    unannotated_df.to_excel(output_file, index=False)

    print(f"\n✅ Results saved to: {output_file}")
    print(f"📊 Prediction stats:")
    print(f"   Mean confidence: {np.mean(scores):.3f}")
    print(f"   Prediction distribution:")

    prediction_counts = pd.Series(predictions).value_counts()
    for label, count in prediction_counts.items():
        percentage = (count / len(predictions)) * 100
        print(f"   {label}: {count} ({percentage:.1f}%)")

    # Save model
    model_save_path = "./final_model"
    trainer.save_model(model_save_path)
    tokenizer.save_pretrained(model_save_path)
    print(f"\n💾 Model saved to: {model_save_path}")

    print("\n🎉 Pipeline completed successfully!")


if __name__ == "__main__":
    # Clear GPU memory
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    main(
        annotated_path="cool.annotated.filtered.cleaned.xlsx",
        unannotated_path="cool.unannotated.filtered.xlsx",
    )