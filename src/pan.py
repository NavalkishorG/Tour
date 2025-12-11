import cv2
import os
import logging
from pathlib import Path
import sys

# --- CONFIGURATION ---
# Define the root directory (2 levels up from src/pan.py)
BASE_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = BASE_DIR / "assets"
OUTPUT_DIR = BASE_DIR / "output"

def setup_logger(output_subfolder):
    """
    Sets up a logger that writes to BOTH console and a log file in the output folder.
    """
    log_file = output_subfolder / "process_log.txt"
    
    # Configure logging
    logger = logging.getLogger("Stitcher")
    logger.setLevel(logging.INFO)
    
    # Reset handlers if they already exist (prevents duplicate logs)
    if logger.hasHandlers():
        logger.handlers.clear()

    # 1. File Handler (Writes to output/roomX/process_log.txt)
    file_handler = logging.FileHandler(log_file, mode='w')
    file_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(file_formatter)
    logger.addHandler(file_handler)

    # 2. Console Handler (Writes to terminal)
    console_handler = logging.StreamHandler(sys.stdout)
    console_formatter = logging.Formatter('%(message)s') # Keep console clean
    console_handler.setFormatter(console_formatter)
    logger.addHandler(console_handler)
    
    return logger

def calculate_similarity_score(img1, img2):
    """
    Uses ORB feature matching to count how many visual features 
    are shared between two images.
    Returns: Number of good matches (higher = more similarity/overlap).
    """
    try:
        # Initialize ORB detector
        orb = cv2.ORB_create()
        
        # Find keypoints and descriptors
        kp1, des1 = orb.detectAndCompute(img1, None)
        kp2, des2 = orb.detectAndCompute(img2, None)
        
        if des1 is None or des2 is None:
            return 0

        # Match features using Brute-Force Matcher
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = bf.match(des1, des2)
        
        # Sort matches by distance (best matches first)
        matches = sorted(matches, key=lambda x: x.distance)
        
        # Return count of top matches (we consider top 50 as a solid baseline)
        return len(matches)
    except Exception as e:
        return 0

def process_room(room_folder_name):
    # 1. Setup Paths
    input_path = ASSETS_DIR / room_folder_name
    output_subfolder = OUTPUT_DIR / room_folder_name
    
    # Create specific output folder if it doesn't exist
    output_subfolder.mkdir(parents=True, exist_ok=True)
    
    # 2. Start Logging
    logger = setup_logger(output_subfolder)
    logger.info(f"=== STARTED PROCESSING: {room_folder_name} ===")
    logger.info(f"Input: {input_path}")
    logger.info(f"Output: {output_subfolder}")

    # 3. Load Images
    if not input_path.exists():
        logger.error(f"Error: Input folder does not exist: {input_path}")
        return

    image_files = sorted([f for f in os.listdir(input_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
    images = []
    
    if len(image_files) < 2:
        logger.error("Not enough images to stitch (need at least 2).")
        return

    logger.info(f"Found {len(image_files)} images. Loading...")

    # Load images into memory
    for f in image_files:
        img = cv2.imread(str(input_path / f))
        if img is not None:
            # Optional: Resize for speed if images are huge
            # img = cv2.resize(img, (0,0), fx=0.6, fy=0.6) 
            images.append(img)
        else:
            logger.warning(f"Warning: Could not load {f}")

    # 4. Analyze Sequence & Similarity
    logger.info("\n--- ANALYZING IMAGE SEQUENCE & SIMILARITY ---")
    
    for i in range(len(images) - 1):
        name_curr = image_files[i]
        name_next = image_files[i+1]
        
        score = calculate_similarity_score(images[i], images[i+1])
        
        # Interpret score
        status = "POOR OVERLAP"
        if score > 150: status = "EXCELLENT"
        elif score > 50: status = "GOOD"
        elif score > 10: status = "WEAK"
        
        logger.info(f"Sequence {i} -> {i+1}: '{name_curr}' vs '{name_next}' | Matches: {score} ({status})")

    # 5. Stitching
    logger.info("\n--- STARTING STITCH PROCESS ---")
    stitcher = cv2.Stitcher_create(cv2.Stitcher_PANORAMA)
    status, panorama = stitcher.stitch(images)

    if status == cv2.Stitcher_OK:
        save_path = output_subfolder / f"{room_folder_name}_panorama.jpg"
        cv2.imwrite(str(save_path), panorama)
        logger.info(f"SUCCESS: Panorama saved to {save_path}")
    else:
        logger.error(f"FAILED: Stitching error code {status}")
        if status == 1: logger.error("Hint: Need more overlap between photos.")

    logger.info("=== FINISHED ===\n")

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    # You can change this manually or use command line args later
    # For now, we process 'room1' as requested
    target_room = "room2" 
    
    print(f"Running script for: {target_room}")
    process_room(target_room)