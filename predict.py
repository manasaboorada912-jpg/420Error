import torch
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
from pathlib import Path

# Important: We must import the exact same model architecture we used to train!
from main import SimpleModel

def main():
    # 1. Provide the absolute paths to the model and a test image
    model_path = r"C:\Users\Manasaboorada\Downloads\Offroad_Segmentation_Training_Dataset\Offroad_Segmentation_Training_Dataset\offroad_segmentation_model.pth"
    
    # Let's dynamically find one image from your training folder as a test sample
    img_dir = Path(r"C:\Users\Manasaboorada\Downloads\Offroad_Segmentation_Training_Dataset\Offroad_Segmentation_Training_Dataset\train\Color_Images")
    
    # Grab the very first image in the folder just to test it out
    test_image_files = list(img_dir.glob("*.png"))
    if not test_image_files:
        test_image_files = list(img_dir.glob("*.jpg"))
        
    test_image_path = test_image_files[0] 
    
    # 2. Re-create the Model (must match the SAME num_classes as training)
    # Your dataset had 7 classes!
    model = SimpleModel(num_classes=7)
    
    # 3. Load the saved weights
    # We use weights_only=True for safety.
    model.load_state_dict(torch.load(model_path, weights_only=True))
    model.eval()  # Put the model in evaluation mode! Very important!
    
    print("✅ Model successfully loaded!")
    
    # 4. Prepare the Test Image
    # We have to apply the EXACT same transformations we did in training!
    transform_img = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor()
    ])
    
    img_pil = Image.open(test_image_path).convert("RGB")
    input_tensor = transform_img(img_pil)  # Shape becomes [3, 256, 256]
    
    # PyTorch networks expect "batches". We must add a fake batch dimension 
    # to make the shape [1, 3, 256, 256]
    batch_tensor = input_tensor.unsqueeze(0) 

    # 5. Run Prediction (Inference)
    with torch.no_grad(): # We don't need gradients for testing
        output = model(batch_tensor)  # Shape will be [1, 7, 256, 256]
        
        # The output contains "logits" (raw scores) for all 7 classes.
        # We want the class index that has the highest score for each pixel.
        predicted_mask = torch.argmax(output, dim=1) # Shape becomes [1, 256, 256]
        
    # Remove the batch dimension to get a flat 2D image: [256, 256]
    predicted_mask_2d = predicted_mask.squeeze(0).numpy()
    
    # 6. Display the Results Side-by-Side!
    # Let's resize the original image to 256x256 visually just to match the mask
    img_display = img_pil.resize((256, 256))
    
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    
    # Plot Input Image
    axes[0].imshow(img_display)
    axes[0].set_title("Input Image")
    axes[0].axis("off")
    
    # Plot Predicted Mask
    # cmap="jet" is a great colormap for seeing distinct class categories
    axes[1].imshow(predicted_mask_2d, cmap="jet")
    axes[1].set_title("Segmented Output")
    axes[1].axis("off")
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
