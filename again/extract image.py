import cv2
import os

def extract_frames(video_path, output_folder, interval_seconds=2):
    # 1. Create output folder if it doesn't exist
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
        print(f"Created folder: {output_folder}")

    # 2. Open the video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Error: Could not open video.")
        return

    # 3. Get Video Properties
    fps = cap.get(cv2.CAP_PROP_FPS)  # Frames per second
    # Calculate how many frames to skip (e.g., 30 fps * 2s = skip 60 frames)
    frame_interval = int(fps * interval_seconds)
    
    frame_count = 0
    saved_count = 0

    print(f"Started extracting frames every {interval_seconds} seconds...")

    while True:
        success, frame = cap.read()
        
        if not success:
            break  # End of video

        # 4. Save frame only if it hits the interval
        if frame_count % frame_interval == 0:
            filename = f"frame_{saved_count:04d}.jpg"
            filepath = os.path.join(output_folder, filename)
            cv2.imwrite(filepath, frame)
            saved_count += 1
            print(f"Saved: {filename}")

        frame_count += 1

    cap.release()
    print(f"\nDone! Extracted {saved_count} images to '{output_folder}'.")

# --- RUN IT ---
extract_frames(
    video_path="TRAFFIC TEST.mp4", 
    output_folder="my_custom_dataset_images", 
    interval_seconds=2
)