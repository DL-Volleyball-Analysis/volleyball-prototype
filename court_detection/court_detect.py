import os
import io
import cv2
import base64
import argparse
import numpy as np
from tqdm import tqdm
from roboflow import Roboflow
import time


def process_image(input_path, output_path, max_retries=5):
    # robust request with retries
    attempt = 0
    while True:
        try:
            response = model.predict(input_path)
            output = response.json()['predictions'][0]
            break
        except Exception as e:
            attempt += 1
            if attempt >= max_retries:
                raise e
            time.sleep(min(2 ** attempt, 10))
    segmentation_mask = output['segmentation_mask']
    image_width = output['image']['width']
    image_height = output['image']['height']
    decoded_mask = base64.b64decode(segmentation_mask)
    mask_array = np.frombuffer(decoded_mask, dtype=np.uint8)
    mask_image = cv2.imdecode(mask_array, cv2.IMREAD_GRAYSCALE)
    mask_image = cv2.resize(mask_image, (image_width, image_height))

    # Find and Draw Contours
    contours, _ = cv2.findContours(
        mask_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    largest_contour = max(contours, key=cv2.contourArea)
    epsilon = 0.01 * cv2.arcLength(largest_contour, True)
    trapezoid = cv2.approxPolyDP(largest_contour, epsilon, True)
    img = cv2.imread(input_path)
    cv2.drawContours(img, [trapezoid], 0, (0, 0, 0), 5)
    cv2.imwrite(output_path, img)


def process_video(input_path, output_path, start_frame=0, max_retries=5):
    # Load the video file
    video_capture = cv2.VideoCapture(input_path)

    # Get the video properties
    frame_width = int(video_capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(video_capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = video_capture.get(cv2.CAP_PROP_FPS)
    total_frames = int(video_capture.get(cv2.CAP_PROP_FRAME_COUNT))

    # Define the codec for the output video
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    output_video = cv2.VideoWriter(
        output_path, fourcc, fps, (frame_width, frame_height))

    # Loop through each frame of the video
    # seek to start_frame if resuming
    if start_frame > 0:
        video_capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    for frame_idx in tqdm(range(start_frame, total_frames), desc="Processing video"):
        # Read a frame from the video
        ret, frame = video_capture.read()
        if not ret:
            break

        # Process with fallback on errors
        cv2.imwrite('temp.jpg', frame)
        try:
            process_image('temp.jpg', 'temp_processed.jpg', max_retries=max_retries)
            processed = cv2.imread('temp_processed.jpg')
            if processed is not None and processed.shape[:2] == (frame_height, frame_width):
                frame = processed
        except Exception as e:
            # keep original frame on error and continue
            pass

        # Write the modified frame to the output video
        output_video.write(frame)

    # Release the video capture and output video
    video_capture.release()
    output_video.release()

    # Destroy any remaining windows
    cv2.destroyAllWindows()

    # Delete temporary files
    if os.path.exists('temp.jpg'):
        os.remove('temp.jpg')
    if os.path.exists('temp_processed.jpg'):
        os.remove('temp_processed.jpg')


if __name__ == "__main__":
    # Initialize the Roboflow model
    # API Key from config file
    import sys
    sys.path.append('..')
    from config import ROBOFLOW_API_KEY
    rf = Roboflow(api_key=ROBOFLOW_API_KEY)
    project = rf.workspace().project("court-segmented")
    model = project.version(1).model

    # Define and parse command-line arguments
    parser = argparse.ArgumentParser(
        description='Process an image or a video.')
    parser.add_argument('input_path', type=str,
                        help='Path to the input video or image.')
    parser.add_argument('--output_path', type=str, default='./Output',
                        help='Path to save the processed file.')
    parser.add_argument('--start_frame', type=int, default=0, help='Resume processing from this frame index (video only)')
    parser.add_argument('--max_retries', type=int, default=5, help='Max retries on network errors')
    args = parser.parse_args()

    # Check if the output directory exists, if not, create it
    if not os.path.exists(args.output_path):
        os.makedirs(args.output_path)

    # Determine if input is an image or video based on file extension
    file_extension = os.path.splitext(args.input_path)[1]

    if file_extension in ['.jpg', '.png', '.jpeg']:
        # If it's an image, call process_image
        output_image_path = os.path.join(args.output_path, 'output_image.jpg')
        print(args.input_path)
        process_image(args.input_path, output_image_path, max_retries=args.max_retries)
    elif file_extension in ['.mp4', '.avi']:
        # If it's a video, call process_video
        output_video_path = os.path.join(args.output_path, 'output_video.mp4')
        process_video(args.input_path, output_video_path, start_frame=args.start_frame, max_retries=args.max_retries)
    else:
        print('Invalid file type. Please provide an image (jpg, png, jpeg) or a video (mp4, avi).')
