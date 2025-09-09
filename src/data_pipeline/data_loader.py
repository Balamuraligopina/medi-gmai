import os
import glob
import json

def get_data_paths(data_dir):
    """
    Returns a list of dictionaries, with each dictionary containing
    paths to an image, a text file, and an expected output file.
    """
    data_list = []
    patient_dirs = sorted(glob.glob(os.path.join(data_dir, 'sample_data', '*')))
    
    for patient_dir in patient_dirs:
        patient_id = os.path.basename(patient_dir)
        text_path = os.path.join(patient_dir, 'clinical_notes.txt')
        
        # Check for both .png and .jpg for flexibility
        image_path = (glob.glob(os.path.join(patient_dir, '*.png')) + 
                      glob.glob(os.path.join(patient_dir, '*.jpg')) + 
                      glob.glob(os.path.join(patient_dir, '*.jpeg')))[0]
        
        expected_output_path = os.path.join(data_dir, 'expected_outputs', f'{patient_id}.json')
        
        if os.path.exists(text_path) and os.path.exists(image_path) and os.path.exists(expected_output_path):
            data_list.append({
                'patient_id': patient_id,
                'text_path': text_path,
                'image_path': image_path,
                'expected_output_path': expected_output_path
            })
    return data_list

if __name__ == '__main__':
    # Example usage
    base_dir = os.path.join(os.path.dirname(__file__), '..', '..')
    data_directory = os.path.join(base_dir, 'data')
    
    sample_data_list = get_data_paths(data_directory)
    print("Found the following sample data:")
    for data_point in sample_data_list:
        print(f"- Patient ID: {data_point['patient_id']}")
        print(f"  Text Path: {data_point['text_path']}")
        print(f"  Image Path: {data_point['image_path']}")
        print(f"  Expected Output: {data_point['expected_output_path']}")
        print("-" * 20)