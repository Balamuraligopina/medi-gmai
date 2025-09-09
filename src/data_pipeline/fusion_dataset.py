import torch
from torch.utils.data import Dataset
from src.data_pipeline.preprocessing import preprocess_text, preprocess_image
from transformers import BertTokenizer
import json

class FusionDataset(Dataset):
    """
    A PyTorch Dataset for loading multimodal medical data (text and images).
    """
    def __init__(self, data_paths, text_model_name='emilyalsentzer/Bio_ClinicalBERT', max_length=512):
        self.data_paths = data_paths
        self.tokenizer = BertTokenizer.from_pretrained(text_model_name)
        self.max_length = max_length

    def __len__(self):
        return len(self.data_paths)

    def __getitem__(self, idx):
        data_point = self.data_paths[idx]
        
        # Load and preprocess image
        image_tensor = preprocess_image(data_point['image_path'])
        
        # Load and preprocess text
        with open(data_point['text_path'], 'r', encoding='utf-8') as f:
            raw_text = f.read()
        processed_text = preprocess_text(raw_text)
        
        # Tokenize text
        text_inputs = self.tokenizer(
            processed_text,
            return_tensors='pt',
            padding='max_length',
            truncation=True,
            max_length=self.max_length
        )

        # Load expected output
        with open(data_point['expected_output_path'], 'r', encoding='utf-8') as f:
            expected_output = json.load(f)

        return {
            'image': image_tensor.squeeze(0), # Remove batch dimension for dataloader
            'text_input_ids': text_inputs['input_ids'].squeeze(0),
            'text_attention_mask': text_inputs['attention_mask'].squeeze(0),
            'expected_diagnosis': expected_output['expected_diagnosis'],
            'expected_summary': expected_output['expected_summary']
        }

if __name__ == '__main__':
    # Example usage
    from src.data_pipeline.data_loader import get_data_paths
    
    base_dir = os.path.join(os.path.dirname(__file__), '..', '..')
    data_dir = os.path.join(base_dir, 'data')
    data_list = get_data_paths(data_dir)
    
    if data_list:
        dataset = FusionDataset(data_list)
        sample = dataset[0]
        print("Dataset loaded successfully!")
        print(f"Image tensor shape: {sample['image'].shape}")
        print(f"Text input IDs shape: {sample['text_input_ids'].shape}")
        print(f"Expected Diagnosis: {sample['expected_diagnosis']}")