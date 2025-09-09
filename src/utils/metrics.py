import json
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from rouge import Rouge
import numpy as np

def calculate_classification_metrics(predictions, labels):
    """
    Calculates standard classification metrics (Accuracy, Precision, Recall, F1-Score).
    Assumes predictions and labels are lists of binary values (0 or 1).
    """
    accuracy = accuracy_score(labels, predictions)
    precision = precision_score(labels, predictions, zero_division=0)
    recall = recall_score(labels, predictions, zero_division=0)
    f1 = f1_score(labels, predictions, zero_division=0)
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1
    }

def calculate_text_generation_metrics(generated_summary, expected_summary):
    """
    Calculates ROUGE scores for text summarization.
    ROUGE measures the overlap of n-grams between generated and reference summaries.
    """
    rouge = Rouge()
    try:
        scores = rouge.get_scores(generated_summary, expected_summary, avg=True)
        return {
            'rouge-1': scores['rouge-1']['f'],
            'rouge-2': scores['rouge-2']['f'],
            'rouge-l': scores['rouge-l']['f']
        }
    except ValueError:
        return {'rouge-1': 0, 'rouge-2': 0, 'rouge-l': 0}

def evaluate_model(model, data_loader, device):
    """
    Performs a full evaluation of the model on a test dataset.
    This is a simplified example for demonstration.
    """
    model.eval()
    all_predictions = []
    all_labels = []
    all_summaries = []
    all_expected_summaries = []

    # Simplified mock for demonstration purposes
    # A real model would output a prediction and a generated summary
    mock_predictions = [1, 0] # 1 for Pneumonia, 0 for Other
    mock_labels = [1, 0]
    
    for i, batch in enumerate(data_loader):
        # In a real scenario, you'd run inference here:
        # with torch.no_grad():
        #     output, summary = model(batch)
        
        # Mocking the output for this script
        all_predictions.append(mock_predictions[i % len(mock_predictions)])
        all_labels.append(1 if batch['expected_diagnosis'][0] == 'Pneumonia' else 0)
        
        all_summaries.append("Generated summary for this case.")
        all_expected_summaries.append(batch['expected_summary'][0])

    # Calculate metrics
    classification_metrics = calculate_classification_metrics(all_predictions, all_labels)
    
    # Average the ROUGE scores
    all_rouge_scores = [calculate_text_generation_metrics(g, e) for g, e in zip(all_summaries, all_expected_summaries)]
    avg_rouge = {
        'rouge-1': np.mean([s['rouge-1'] for s in all_rouge_scores]),
        'rouge-2': np.mean([s['rouge-2'] for s in all_rouge_scores]),
        'rouge-l': np.mean([s['rouge-l'] for s in all_rouge_scores])
    }

    return classification_metrics, avg_rouge

if __name__ == '__main__':
    # Example usage with mock data
    print("--- Evaluating with Mock Data ---")
    predictions = [1, 1, 0, 1, 0]
    labels = [1, 0, 0, 1, 1]
    
    cls_metrics = calculate_classification_metrics(predictions, labels)
    print("Classification Metrics:", json.dumps(cls_metrics, indent=2))
    
    gen_summary = "The patient has a fever and cough, and the X-ray shows signs of pneumonia."
    exp_summary = "The patient shows symptoms of fever and cough, with opacities on the X-ray indicating pneumonia."
    gen_metrics = calculate_text_generation_metrics(gen_summary, exp_summary)
    print("\nText Generation (ROUGE) Metrics:", json.dumps(gen_metrics, indent=2))