import cv2
import os
import sys

def create_panorama(image_folder, output_filename="final_panorama.jpg"):
    """
    Reads images from a folder and stitches them into a panorama.
    """
    print(f"--- Starting Panorama Creation from folder: {image_folder} ---")

    # 1. Load Images
    print("Loading images...")
    images = []
    image_files = sorted(os.listdir(image_folder))
    
    loaded_count = 0
    for file_name in image_files:
        # Only accept common image formats
        if file_name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
            file_path = os.path.join(image_folder, file_name)
            # Read the image using OpenCV
            img = cv2.imread(file_path)
            
            if img is not None:
                # Optional: Resize very large images to speed up processing
                # Only resize if width is > 1500px to maintain decent quality
                if img.shape[1] > 1500:
                    scale_percent = 1500 / img.shape[1]
                    width = int(img.shape[1] * scale_percent)
                    height = int(img.shape[0] * scale_percent)
                    dim = (width, height)
                    img = cv2.resize(img, dim, interpolation=cv2.INTER_AREA)
                
                images.append(img)
                loaded_count += 1
                print(f"  [OK] Loaded: {file_name}")
            else:
                print(f"  [Failed] Could not read: {file_name}")

    # Basic checks before starting
    if loaded_count < 2:
        print("\nError: Need at least 2 successfuly loaded images to create a panorama.")
        return

    print(f"\nStarting stitching process with {loaded_count} images.")
    print("This may take a few seconds to a minute depending on image size...")

    # 2. Initialize the OpenCV Stitcher
    # We use PANORAMA mode, which is best for photos taken by rotating a camera.
    stitcher = cv2.Stitcher_create(cv2.Stitcher_PANORAMA)

    # 3. Perform Stitching
    # The .stitch() method does all the magic: feature detection, matching, warping, and blending.
    status, panorama = stitcher.stitch(images)

    # 4. Check Results
    # The status variable tells us if it worked. OpenCV returns 0 (Stitcher_OK) on success.
    if status == cv2.Stitcher_OK:
        print("\n--- SUCCESS ---")
        # Save the result
        cv2.imwrite(output_filename, panorama)
        print(f"Panorama saved successfully as '{output_filename}'")
        print("Note: You may see black wavy borders. This is normal geometry correction.")
    else:
        print("\n--- FAILED ---")
        print(f"Error code: {status}")
        explain_error(status)

def explain_error(status_code):
    """Helper function to explain common OpenCV stitching errors."""
    if status_code == 1:
        print("Reason: ERR_NEED_MORE_IMGS. Not enough matching features were found.")
        print("Tip: Ensure your photos overlap by at least 30% and have distinct texture.")
    elif status_code == 2:
        print("Reason: ERR_HOMOGRAPHY_EST_FAIL. Could not determine how images relate geometrically.")
    elif status_code == 3:
        print("Reason: ERR_CAMERA_PARAMS_ADJUST_FAIL. Failed to determine camera angles.")
    else:
        print("Reason: Unknown internal OpenCV error.")


# =========================================
# Main Execution Block
# =========================================
if __name__ == "__main__":
    # 1. Setup folder paths
    # We will look for a folder named "input_photos" next to this script.
    current_dir = os.path.dirname(os.path.abspath(__file__))
    input_folder = os.path.join(current_dir, "input_photos")
    
    # 2. Create the input folder if it doesn't exist, just to be helpful
    if not os.path.exists(input_folder):
        os.makedirs(input_folder)
        print(f"Created folder: {input_folder}")
        print("Please put your overlapping photos into this folder and run the script again.")
        sys.exit()
        
    # 3. Check if folder is empty
    if not os.listdir(input_folder):
         print(f"The folder '{input_folder}' is empty.")
         print("Please put your overlapping photos into this folder and run the script again.")
         sys.exit()

    # 4. Run the function
    create_panorama(input_folder)