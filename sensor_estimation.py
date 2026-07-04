import os
import numpy as np
import pandas as pd

from scipy.io import loadmat
from scipy.signal import butter, filtfilt
from scipy.ndimage import gaussian_filter1d
from scipy.fftpack import fft
from scipy.stats import entropy

from pykalman import KalmanFilter

# ==========================================================
# IMU DATA FOLDER
# ==========================================================

imu_folder = r"Inertial"

# ==========================================================
# GET ALL .MAT FILES
# ==========================================================

imu_files = [

    f for f in os.listdir(imu_folder)

    if f.endswith(".mat")

]

print("Total IMU Files Found:", len(imu_files))

# ==========================================================
# SELECT FIRST 50 FILES
# ==========================================================

selected_imu_files = imu_files[:50]

print("Selected Files:", len(selected_imu_files))

# ==========================================================
# GLOBAL FEATURE STORAGE
# IMPORTANT: ONLY ONCE
# ==========================================================

all_signal_features = []

# ==========================================================
# LOW PASS FILTER
# ==========================================================

def lowpass_filter(data, cutoff=3, fs=50, order=4):

    nyquist = 0.5 * fs

    normal_cutoff = cutoff / nyquist

    b, a = butter(

        order,
        normal_cutoff,
        btype='low'

    )

    filtered_signal = filtfilt(
        b,
        a,
        data
    )

    return filtered_signal

# ==========================================================
# KALMAN FILTER
# ==========================================================

def apply_kalman_filter(signal):

    kf = KalmanFilter(

        initial_state_mean=0,
        n_dim_obs=1

    )

    filtered_state_means, _ = kf.filter(signal)

    return filtered_state_means.flatten()

# ==========================================================
# PROCESS EACH IMU FILE
# ==========================================================

for idx, imu_file in enumerate(selected_imu_files):

    print("\n================================================")
    print(f"PROCESSING FILE {idx+1} / 50")
    print("FILE:", imu_file)
    print("================================================")

    imu_path = os.path.join(
        imu_folder,
        imu_file
    )

    # ======================================================
    # LOAD MATLAB FILE
    # ======================================================

    mat_data = loadmat(imu_path)

    # ======================================================
    # FIND MAIN VARIABLE
    # ======================================================

    variable_name = None

    for key in mat_data.keys():

        if not key.startswith("__"):

            variable_name = key
            break

    if variable_name is None:

        print("No Valid Variable Found")
        continue

    sensor_data = mat_data[variable_name]

    print("Variable Name:", variable_name)

    print("Original Shape:", sensor_data.shape)

    # ======================================================
    # VALIDATE DATA
    # ======================================================

    if len(sensor_data.shape) != 2:

        print("Invalid Data Shape")
        continue

    if sensor_data.shape[1] < 6:

        print("Less Than 6 IMU Channels")
        continue

    # ======================================================
    # CONVERT TO FLOAT
    # ======================================================

    sensor_data = sensor_data.astype(np.float32)

    # ======================================================
    # LOW PASS FILTERING
    # ======================================================

    lowpass_filtered = np.zeros_like(sensor_data)

    for col in range(sensor_data.shape[1]):

        lowpass_filtered[:, col] = lowpass_filter(
            sensor_data[:, col]
        )

    print("Low-pass Filtering Completed")

    # ======================================================
    # KALMAN FILTERING
    # ======================================================

    kalman_filtered = np.zeros_like(
        lowpass_filtered
    )

    for col in range(lowpass_filtered.shape[1]):

        kalman_filtered[:, col] = apply_kalman_filter(
            lowpass_filtered[:, col]
        )

    print("Kalman Filtering Completed")

    # ======================================================
    # SIGNAL SMOOTHING
    # ======================================================

    smoothed_signal = gaussian_filter1d(

        kalman_filtered,

        sigma=2,

        axis=0

    )

    print("Signal Smoothing Completed")

    # ======================================================
    # MOTION SEGMENTATION
    # ======================================================

    motion_magnitude = np.linalg.norm(

        smoothed_signal,

        axis=1

    )

    threshold = np.mean(
        motion_magnitude
    )

    motion_segments = (
        motion_magnitude > threshold
    )

    print("Motion Segmentation Completed")

    # ======================================================
    # SIGNAL MAGNITUDE
    # ======================================================

    signal_magnitude = np.sqrt(

        smoothed_signal[:, 0]**2 +
        smoothed_signal[:, 1]**2 +
        smoothed_signal[:, 2]**2

    )

    # ======================================================
    # SIGNAL FEATURES
    # ======================================================

    signal_energy = np.sum(
        signal_magnitude ** 2
    )

    rms_value = np.sqrt(
        np.mean(signal_magnitude ** 2)
    )

    signal_variance = np.var(
        signal_magnitude
    )

    signal_std = np.std(
        signal_magnitude
    )

    peak_acceleration = np.max(
        signal_magnitude
    )

    # ======================================================
    # ZERO CROSSING RATE
    # ======================================================

    centered_signal = (
        signal_magnitude -
        np.mean(signal_magnitude)
    )

    zero_crossings = np.where(

        np.diff(np.sign(centered_signal))

    )[0]

    zero_crossing_rate = len(
        zero_crossings
    )

    # ======================================================
    # MOTION INTENSITY
    # ======================================================

    motion_intensity = np.mean(
        np.abs(signal_magnitude)
    )

    # ======================================================
    # STABILITY INDEX
    # ======================================================

    stability_index = 1 / (
        1 + signal_variance
    )

    # ======================================================
    # FFT ANALYSIS
    # ======================================================

    fft_values = np.abs(
        fft(signal_magnitude)
    )

    dominant_frequency = np.argmax(
        fft_values
    )

    # ======================================================
    # SIGNAL ENTROPY
    # ======================================================

    normalized_signal = signal_magnitude / (

        np.sum(signal_magnitude) + 1e-10

    )

    signal_entropy = entropy(
        normalized_signal
    )

    # ======================================================
    # MOTION DURATION
    # ======================================================

    motion_duration = np.sum(
        motion_segments
    )

    active_motion_ratio = (

        motion_duration /
        len(motion_segments)

    )

    # ======================================================
    # GYROSCOPE FEATURES
    # ======================================================

    gyro_x_mean = np.mean(
        smoothed_signal[:, 3]
    )

    gyro_y_mean = np.mean(
        smoothed_signal[:, 4]
    )

    gyro_z_mean = np.mean(
        smoothed_signal[:, 5]
    )

    gyro_magnitude = np.sqrt(

        smoothed_signal[:, 3]**2 +
        smoothed_signal[:, 4]**2 +
        smoothed_signal[:, 5]**2

    )

    gyro_energy = np.sum(
        gyro_magnitude ** 2
    )

    # ======================================================
    # FEATURE VECTOR
    # ======================================================

    feature_vector = [

        imu_file,

        signal_energy,

        rms_value,

        signal_variance,

        signal_std,

        peak_acceleration,

        zero_crossing_rate,

        motion_intensity,

        stability_index,

        dominant_frequency,

        signal_entropy,

        motion_duration,

        active_motion_ratio,

        gyro_x_mean,
        gyro_y_mean,
        gyro_z_mean,

        gyro_energy

    ]

    # ======================================================
    # STORE FEATURES
    # IMPORTANT
    # ======================================================

    all_signal_features.append(
        feature_vector
    )

    print(
        "Current Total Feature Rows:",
        len(all_signal_features)
    )

# ==========================================================
# CREATE DATAFRAME
# ==========================================================

signal_columns = [

    "File_Name",

    "Signal_Energy",

    "RMS_Value",

    "Signal_Variance",

    "Signal_Std",

    "Peak_Acceleration",

    "Zero_Crossing_Rate",

    "Motion_Intensity",

    "Stability_Index",

    "Dominant_Frequency",

    "Signal_Entropy",

    "Motion_Duration",

    "Active_Motion_Ratio",

    "Gyro_X_Mean",
    "Gyro_Y_Mean",
    "Gyro_Z_Mean",

    "Gyro_Energy"

]

signal_df = pd.DataFrame(

    all_signal_features,

    columns=signal_columns

)

# ==========================================================
# SAVE CSV
# ==========================================================

signal_df.to_csv(

    "Advanced_IMU_Signal_Features_50_Files.csv",

    index=False

)

# ==========================================================
# FINAL OUTPUT
# ==========================================================

print("\n================================================")
print("ALL 50 IMU FILES PROCESSED SUCCESSFULLY")
print("================================================")

print("Total Rows:", len(signal_df))

print("Total Unique Files:", signal_df['File_Name'].nunique())

print("\nFirst 5 Rows:")
print(signal_df.head())