import torch
from torchvision import transforms
from PIL import Image

# A simple, static medical abbreviation dictionary
ABBREVIATIONS = {
    'pt': 'patient',
    'hx': 'history',
    'rx': 'prescription',
    'sx': 'symptoms',
    'dx': 'diagnosis'
}

def preprocess_text(text):
    """
    Cleans and normalizes text from clinical notes.
    Handles common medical abbreviations.
    """
    text = text.lower()
    words = text.split()
    processed_words = [ABBREVIATIONS.get(word, word) for word in words]
    return ' '.join(processed_words)

def preprocess_image(image_path, size=(224, 224)):
    """
    Loads, resizes, and normalizes a medical image.
    Returns a PyTorch tensor.
    """
    try:
        image = Image.open(image_path).convert('RGB')
        transform = transforms.Compose([
            transforms.Resize(size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        return transform(image).unsqueeze(0)  # Add batch dimension
    except Exception as e:
        print(f"Error processing image {image_path}: {e}")
        return None

if __name__ == '__main__':
    # Example usage
    sample_text = "Pt has a hx of diabetes. Notes show sx of cough and fever."
    processed_text = preprocess_text(sample_text)
    print(f"Original Text: {sample_text}")
    print(f"Processed Text: {processed_text}")

    # For image, you would need a sample image file path
    # sample_image = preprocess_image('path/to/image.png')
    # print(f"Image tensor shape: {sample_image.shape}")