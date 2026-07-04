import os
import cv2
import shutil
import random
import urllib.request
import numpy as np
import pandas as pd
import mediapipe as mp

# ==========================================================
# INPUT RGB VIDEO FOLDER
# ==========================================================

video_folder = r"RGB"

# ==========================================================
# OUTPUT FOLDERS
# ==========================================================

processed_folder = "Processed_Frames"
annotated_video_folder = "Annotated_Videos"

for folder in [processed_folder, annotated_video_folder]:

    if os.path.exists(folder):
        shutil.rmtree(folder)

    os.makedirs(folder, exist_ok=True)

# ==========================================================
# GLOBAL FEATURE STORAGE
# IMPORTANT: ONLY ONCE
# ==========================================================

all_features = []

# ==========================================================
# DOWNLOAD MEDIAPIPE MODEL
# ==========================================================

model_url = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task"

model_path = "pose_landmarker_full.task"

if not os.path.exists(model_path):

    print("Downloading MediaPipe Model...")

    urllib.request.urlretrieve(model_url, model_path)

    print("Model Downloaded!")

# ==========================================================
# LOAD MEDIAPIPE MODEL
# ==========================================================

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

options = vision.PoseLandmarkerOptions(

    base_options=python.BaseOptions(
        model_asset_path=model_path
    ),

    running_mode=vision.RunningMode.IMAGE,

)

pose = vision.PoseLandmarker.create_from_options(options)

# ==========================================================
# HUMAN DETECTOR
# ==========================================================

human_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_fullbody.xml'
)

# ==========================================================
# ANGLE CALCULATION FUNCTION
# ==========================================================

def calculate_angle(a, b, c):

    a = np.array(a)
    b = np.array(b)
    c = np.array(c)

    radians = np.arctan2(
        c[1]-b[1],
        c[0]-b[0]
    ) - np.arctan2(
        a[1]-b[1],
        a[0]-b[0]
    )

    angle = np.abs(np.degrees(radians))

    if angle > 180:
        angle = 360 - angle

    return int(angle)

# ==========================================================
# LOAD VIDEO FILES
# ==========================================================

video_files = [

    f for f in os.listdir(video_folder)

    if f.endswith(('.avi', '.mp4', '.mov'))

]

print("Total Videos Found:", len(video_files))

# ==========================================================
# SELECT ONLY 50 VIDEOS
# ==========================================================

selected_videos = random.sample(video_files, 50)

# ==========================================================
# PROCESS VIDEOS
# ==========================================================

for video_idx, video_name in enumerate(selected_videos):

    print("\n================================================")
    print(f"Processing Video {video_idx+1}: {video_name}")
    print("================================================")

    video_path = os.path.join(video_folder, video_name)

    cap = cv2.VideoCapture(video_path)

    fps = int(cap.get(cv2.CAP_PROP_FPS))

    # ======================================================
    # OUTPUT VIDEO
    # ======================================================

    output_video_path = os.path.join(

        annotated_video_folder,

        f"{os.path.splitext(video_name)[0]}_annotated.mp4"

    )

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')

    out = cv2.VideoWriter(

        output_video_path,

        fourcc,

        fps,

        (224, 224)

    )

    frame_count = 0

    # ======================================================
    # PROCESS FRAMES
    # ======================================================

    while cap.isOpened():

        ret, frame = cap.read()

        if not ret:
            break

        frame_count += 1

        # ==================================================
        # STEP 1: FRAME EXTRACTION
        # ==================================================

        original_frame = frame.copy()

        # ==================================================
        # STEP 2: HUMAN DETECTION
        # ==================================================

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        humans = human_detector.detectMultiScale(

            gray,

            scaleFactor=1.1,

            minNeighbors=3

        )

        # ==================================================
        # STEP 3: BODY CROPPING
        # ==================================================

        if len(humans) > 0:

            (x, y, w, h) = humans[0]

            cropped_frame = frame[y:y+h, x:x+w]

        else:

            cropped_frame = frame

        # ==================================================
        # STEP 4: RESOLUTION NORMALIZATION
        # ==================================================

        resized_frame = cv2.resize(cropped_frame, (224, 224))

        # ==================================================
        # STEP 5: BACKGROUND NOISE REDUCTION
        # ==================================================

        denoised_frame = cv2.GaussianBlur(

            resized_frame,

            (5, 5),

            0

        )

        # ==================================================
        # STEP 6: RGB CONVERSION
        # ==================================================

        rgb_frame = cv2.cvtColor(

            denoised_frame,

            cv2.COLOR_BGR2RGB

        )

        # ==================================================
        # STEP 7: MEDIAPIPE INPUT
        # ==================================================

        mp_image = mp.Image(

            image_format=mp.ImageFormat.SRGB,

            data=rgb_frame

        )

        # ==================================================
        # STEP 8: POSE ESTIMATION
        # ==================================================

        result = pose.detect(mp_image)

        annotated_frame = denoised_frame.copy()

        # ==================================================
        # STEP 9: FEATURE EXTRACTION
        # ==================================================

        if result.pose_landmarks:

            landmarks = result.pose_landmarks[0]

            frame_height, frame_width, _ = annotated_frame.shape

            # ----------------------------------------------
            # LANDMARK FUNCTION
            # ----------------------------------------------

            def get_point(i):

                return (

                    int(landmarks[i].x * frame_width),

                    int(landmarks[i].y * frame_height)

                )

            # ----------------------------------------------
            # BODY JOINTS
            # ----------------------------------------------

            left_shoulder = get_point(11)
            right_shoulder = get_point(12)

            left_elbow = get_point(13)
            right_elbow = get_point(14)

            left_wrist = get_point(15)
            right_wrist = get_point(16)

            left_hip = get_point(23)
            right_hip = get_point(24)

            left_knee = get_point(25)
            right_knee = get_point(26)

            left_ankle = get_point(27)
            right_ankle = get_point(28)

            # ----------------------------------------------
            # JOINT ANGLES
            # ----------------------------------------------

            left_elbow_angle = calculate_angle(
                left_shoulder,
                left_elbow,
                left_wrist
            )

            right_elbow_angle = calculate_angle(
                right_shoulder,
                right_elbow,
                right_wrist
            )

            left_knee_angle = calculate_angle(
                left_hip,
                left_knee,
                left_ankle
            )

            right_knee_angle = calculate_angle(
                right_hip,
                right_knee,
                right_ankle
            )

            # ----------------------------------------------
            # SYMMETRY
            # ----------------------------------------------

            shoulder_distance = np.linalg.norm(
                np.array(left_shoulder) -
                np.array(right_shoulder)
            )

            hip_distance = np.linalg.norm(
                np.array(left_hip) -
                np.array(right_hip)
            )

            symmetry_score = abs(
                shoulder_distance - hip_distance
            )

            # ----------------------------------------------
            # LIMB LENGTHS
            # ----------------------------------------------

            left_arm_length = np.linalg.norm(
                np.array(left_shoulder) -
                np.array(left_wrist)
            )

            right_arm_length = np.linalg.norm(
                np.array(right_shoulder) -
                np.array(right_wrist)
            )

            left_leg_length = np.linalg.norm(
                np.array(left_hip) -
                np.array(left_ankle)
            )

            right_leg_length = np.linalg.norm(
                np.array(right_hip) -
                np.array(right_ankle)
            )

            # ----------------------------------------------
            # BODY CENTER
            # ----------------------------------------------

            body_center_x = (
                left_hip[0] + right_hip[0]
            ) / 2

            body_center_y = (
                left_hip[1] + right_hip[1]
            ) / 2

            # ----------------------------------------------
            # WRIST MOTION
            # ----------------------------------------------

            wrist_motion_x = (
                left_wrist[0] + right_wrist[0]
            ) / 2

            wrist_motion_y = (
                left_wrist[1] + right_wrist[1]
            ) / 2

            # ----------------------------------------------
            # FEATURE VECTOR
            # ----------------------------------------------

            feature_vector = [

                video_name,
                frame_count,

                left_elbow_angle,
                right_elbow_angle,

                left_knee_angle,
                right_knee_angle,

                symmetry_score,

                left_arm_length,
                right_arm_length,

                left_leg_length,
                right_leg_length,

                body_center_x,
                body_center_y,

                wrist_motion_x,
                wrist_motion_y

            ]

            # ==================================================
            # STORE FEATURES
            # ==================================================

            all_features.append(feature_vector)

            print(
                f"Video: {video_name} | "
                f"Frame: {frame_count} | "
                f"Total Features: {len(all_features)}"
            )

            # ==================================================
            # DRAW LANDMARKS
            # ==================================================

            for lm in landmarks:

                x = int(lm.x * frame_width)
                y = int(lm.y * frame_height)

                cv2.circle(

                    annotated_frame,

                    (x, y),

                    3,

                    (0, 255, 0),

                    -1

                )

        # ==================================================
        # SAVE FRAME
        # ==================================================

        frame_name = (

            f"{os.path.splitext(video_name)[0]}"

            f"_frame_{frame_count:05d}.jpg"

        )

        cv2.imwrite(

            os.path.join(processed_folder, frame_name),

            annotated_frame

        )

        # ==================================================
        # WRITE OUTPUT VIDEO
        # ==================================================

        out.write(annotated_frame)

    # ======================================================
    # RELEASE VIDEO
    # ======================================================

    cap.release()
    out.release()

    print(f"Finished Processing: {video_name}")

# ==========================================================
# CLOSE MEDIAPIPE
# ==========================================================

pose.close()

# ==========================================================
# SAVE FEATURES CSV
# ==========================================================

columns = [

    "Video_Name",
    "Frame_Number",

    "Left_Elbow_Angle",
    "Right_Elbow_Angle",

    "Left_Knee_Angle",
    "Right_Knee_Angle",

    "Symmetry_Score",

    "Left_Arm_Length",
    "Right_Arm_Length",

    "Left_Leg_Length",
    "Right_Leg_Length",

    "Body_Center_X",
    "Body_Center_Y",

    "Wrist_Motion_X",
    "Wrist_Motion_Y"

]

df = pd.DataFrame(
    all_features,
    columns=columns
)

df.to_csv(
    "Wushu_All_50_Video_Features.csv",
    index=False
)

# ==========================================================
# FINAL OUTPUT
# ==========================================================

print("\n================================================")
print("ALL 50 VIDEOS PROCESSED SUCCESSFULLY")
print("================================================")

print("\n========================================")
print("FEATURE EXTRACTION COMPLETED")
print("CSV FILE SAVED SUCCESSFULLY")
print("========================================")

print("Total Rows:", len(df))
print("Total Videos:", df['Video_Name'].nunique())

print("\nFirst 5 Rows:")
print(df.head())