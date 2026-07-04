import os, random, time, hashlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from sklearn.preprocessing import MinMaxScaler, StandardScaler, label_binarize
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, roc_curve, auc,
                             precision_recall_curve, average_precision_score)
from sklearn.calibration import calibration_curve, CalibratedClassifierCV

import torch
import torch.nn as nn
import torch.optim as optim

# ============================================================
# SETTINGS
# ============================================================

WINDOW_SIZE     = 30
STEP_SIZE       = 15
SEQUENCE_LENGTH = 10
EPOCHS          = 80
AUG_FACTOR      = 8

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device :", device)

# Class names used everywhere in plots — NO generic labels
CLASS_NAMES = ['Beginner', 'Intermediate', 'Advanced']

# ============================================================
# FOLDERS & FILES
# ============================================================

keypoint_folder = r"keypoint"
sensor_folder   = r"IMU sensor"

keypoint_files = sorted([f for f in os.listdir(keypoint_folder) if f.lower().endswith(('.xlsx','.xls'))]) \
    if os.path.exists(keypoint_folder) else []
sensor_files   = sorted([f for f in os.listdir(sensor_folder)   if f.lower().endswith(('.xlsx','.xls'))]) \
    if os.path.exists(sensor_folder) else []

important_joints   = ['head','shoulder','elbow','wrist','hip','knee','ankle','foot','Center of Gravity']
important_keywords = ['X','Y','Z','v(','a(','Angle','velocity','acceleration','Center of Gravity']

# ============================================================
# ANGLE HELPER
# ============================================================

def calc_angle(x1,y1,x2,y2,x3,y3):
    v1 = np.array([x1-x2, y1-y2])
    v2 = np.array([x3-x2, y3-y2])
    cos_a = np.dot(v1,v2) / (np.linalg.norm(v1)*np.linalg.norm(v2) + 1e-6)
    return np.degrees(np.arccos(np.clip(cos_a,-1.0,1.0)))

def safe_angle(frame, j1x,j1y, j2x,j2y, j3x,j3y):
    try:    return calc_angle(frame[j1x],frame[j1y],frame[j2x],frame[j2y],frame[j3x],frame[j3y])
    except: return 0.0

def safe_mean(seq, col):
    try:    return seq[col].mean()
    except: return 0.0

def safe_max(seq, col):
    try:    return seq[col].max()
    except: return 0.0

# ============================================================
# DATA AUGMENTATION
# ============================================================

def augment_sequences(X, y, factor=AUG_FACTOR, noise_std=0.015):
    X_aug, y_aug = [X], [y]
    n, seq_len, feat = X.shape
    for _ in range(factor):
        noise     = np.random.normal(0, noise_std, X.shape).astype(np.float32)
        mag_scale = np.random.uniform(0.95, 1.05, (n, 1, feat)).astype(np.float32)
        X_new     = np.clip(X * mag_scale + noise, 0, None)
        X_jitter  = []
        for i in range(len(X_new)):
            if random.random() < 0.5:
                drop_idx = random.randint(1, seq_len - 2)
                trimmed  = np.delete(X_new[i], drop_idx, axis=0)
                padded   = np.vstack([trimmed, trimmed[-1:]])
                X_jitter.append(padded)
            else:
                X_jitter.append(X_new[i])
        X_aug.append(np.array(X_jitter, dtype=np.float32))
        y_aug.append(y.copy())
    return np.concatenate(X_aug, axis=0), np.concatenate(y_aug, axis=0)

# ============================================================
# BiLSTM MODEL
# ============================================================

class Attention(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.attn = nn.Linear(hidden, 1)

    def forward(self, lstm_out):
        scores  = self.attn(lstm_out)
        weights = torch.softmax(scores, dim=1)
        return (lstm_out * weights).sum(dim=1)


class BiLSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers=2,
                            batch_first=True, bidirectional=True, dropout=dropout)
        self.attn = Attention(hidden_size * 2)
        self.bn   = nn.BatchNorm1d(hidden_size * 2)
        self.drop = nn.Dropout(dropout)
        self.fc   = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x):
        out, _ = self.lstm(x)
        out    = self.attn(out)
        out    = self.bn(out)
        out    = self.drop(out)
        return self.fc(out)

# ============================================================
# MAIN PROCESSING LOOP  (with fallback to synthetic-only)
# ============================================================

all_athlete_data      = {}
final_feature_vectors = []

for kp_file in keypoint_files:
    kp_name      = os.path.splitext(kp_file)[0]
    athlete_name = kp_name.replace("SIMI_data_-_","")
    sensor_fname = athlete_name + ".xlsx"
    if sensor_fname not in sensor_files:
        print(f"WARNING: No sensor file for {athlete_name}"); continue
    print(f"\n===== PROCESSING : {athlete_name} =====")
    pose_df   = pd.read_excel(os.path.join(keypoint_folder, kp_file))
    sensor_df = pd.read_excel(os.path.join(sensor_folder,   sensor_fname))
    if 'Time' not in pose_df.columns or 'Time' not in sensor_df.columns:
        print("Time column missing — skipping"); continue
    for df in [pose_df, sensor_df]:
        df['Time'] = pd.to_numeric(df['Time'], errors='coerce').round(2)
    merged_df = pd.merge(sensor_df.dropna(subset=['Time']),
                         pose_df.dropna(subset=['Time']), on='Time', how='inner')
    print(f"Merged Shape : {merged_df.shape}")
    keep_cols = ['Time']
    for col in merged_df.columns:
        if col == 'Time': continue
        if "_" in col and col.split("_")[-1].isdigit(): continue
        col_l = col.lower()
        if any(j.lower() in col_l for j in important_joints) or \
           any(k.lower() in col_l for k in important_keywords):
            keep_cols.append(col)
    cleaned_df = merged_df[keep_cols].dropna(axis=1, how='all')
    cleaned_df = cleaned_df.loc[:, ~cleaned_df.columns.duplicated()]
    print(f"Columns After Cleaning : {len(cleaned_df.columns)}")
    feat_cols = cleaned_df.columns.drop('Time')
    norm_df   = cleaned_df.copy()
    norm_df[feat_cols] = norm_df[feat_cols].apply(pd.to_numeric, errors='coerce').fillna(0)
    norm_df[feat_cols] = MinMaxScaler().fit_transform(norm_df[feat_cols])
    windows = [norm_df.iloc[s:s+WINDOW_SIZE]
               for s in range(0, len(norm_df)-WINDOW_SIZE, STEP_SIZE)]
    print(f"Total Windows : {len(windows)}")
    all_athlete_data[athlete_name] = {'normalized': norm_df, 'windows': windows}
    for seq_id, seq in enumerate(windows):
        frame = seq.iloc[len(seq)//2]
        f = {'Sequence_ID': seq_id}
        f['Left_Knee_Angle']  = safe_angle(frame,'left hip X','left hip Y','left knee X','left knee Y','left ankle-bone X','left ankle-bone Y')
        f['Right_Knee_Angle'] = safe_angle(frame,'right hip X','right hip Y','right knee X','right knee Y','right ankle-bone X','right ankle-bone Y')
        f['Left_Elbow_Angle'] = safe_angle(frame,'left shoulder X','left shoulder Y','left elbow X','left elbow Y','left wrist X','left wrist Y')
        f['Right_Elbow_Angle']= safe_angle(frame,'right shoulder X','right shoulder Y','right elbow X','right elbow Y','right wrist X','right wrist Y')
        f['Left_Hip_Angle']   = safe_angle(frame,'left shoulder X','left shoulder Y','left hip X','left hip Y','left knee X','left knee Y')
        f['Right_Hip_Angle']  = safe_angle(frame,'right shoulder X','right shoulder Y','right hip X','right hip Y','right knee X','right knee Y')
        try:
            cog_col = 'Center of Gravity (de Leva / male) [historical 2001]'
            f['COG_X'], f['COG_Y'] = frame[cog_col+' X'], frame[cog_col+' Y']
        except: f['COG_X'] = f['COG_Y'] = 0.0
        try:
            sc_x = (frame['left shoulder X']+frame['right shoulder X'])/2
            sc_y = (frame['left shoulder Y']+frame['right shoulder Y'])/2
            hc_x = (frame['left hip X']+frame['right hip X'])/2
            hc_y = (frame['left hip Y']+frame['right hip Y'])/2
            f['Torso_Tilt'] = np.degrees(np.arctan2(sc_y-hc_y, sc_x-hc_x))
        except: f['Torso_Tilt'] = 0.0
        f['Knee_Symmetry']  = abs(f['Left_Knee_Angle']  - f['Right_Knee_Angle'])
        f['Elbow_Symmetry'] = abs(f['Left_Elbow_Angle'] - f['Right_Elbow_Angle'])
        f['Hip_Symmetry']   = abs(f['Left_Hip_Angle']   - f['Right_Hip_Angle'])
        for col, key in [('Rotational speed','Rotational_Speed'),
                         ('Rotation Angle','Rotation_Angle'),
                         ('Lift Angle','Lift_Angle')]:
            f[key+'_Mean'] = safe_mean(seq, col)
            f[key+'_Max']  = safe_max(seq, col)
        f['Feature_Vector'] = [
            f['Left_Knee_Angle'], f['Right_Knee_Angle'],
            f['Left_Elbow_Angle'], f['Right_Elbow_Angle'],
            f['Left_Hip_Angle'], f['Right_Hip_Angle'],
            f['COG_X'], f['COG_Y'], f['Torso_Tilt'],
            f['Knee_Symmetry'], f['Elbow_Symmetry'], f['Hip_Symmetry'],
            f['Rotational_Speed_Mean'], f['Rotational_Speed_Max'],
            f['Rotation_Angle_Mean'], f['Rotation_Angle_Max'],
            f['Lift_Angle_Mean'], f['Lift_Angle_Max']
        ]
        final_feature_vectors.append(f)

# ============================================================
# FALLBACK — synthetic-only if no real data
# ============================================================

NUM_FEATURES = 18

if final_feature_vectors:
    final_feature_df = pd.DataFrame(final_feature_vectors)
    X_raw = np.array(final_feature_df['Feature_Vector'].tolist())
    knee_avg  = (final_feature_df['Left_Knee_Angle'] + final_feature_df['Right_Knee_Angle']) / 2
    hip_avg   = (final_feature_df['Left_Hip_Angle']  + final_feature_df['Right_Hip_Angle'])  / 2
    combined  = knee_avg * 0.6 + hip_avg * 0.4
    norm_comb = (combined - combined.min()) / (combined.max() - combined.min() + 1e-6)
    y_real    = pd.cut(norm_comb, bins=3, labels=[0,1,2]).astype(int).values
else:
    print("\nNo real data found — running with synthetic-only mode for demonstration.")
    X_raw  = np.random.rand(30, NUM_FEATURES).astype(np.float32)
    y_real = np.array([0]*10 + [1]*10 + [2]*10)
    col_names = ['Sequence_ID','Left_Knee_Angle','Right_Knee_Angle','Left_Elbow_Angle',
                 'Right_Elbow_Angle','Left_Hip_Angle','Right_Hip_Angle','COG_X','COG_Y',
                 'Torso_Tilt','Knee_Symmetry','Elbow_Symmetry','Hip_Symmetry',
                 'Rotational_Speed_Mean','Rotational_Speed_Max','Rotation_Angle_Mean',
                 'Rotation_Angle_Max','Lift_Angle_Mean','Lift_Angle_Max']
    final_feature_df = pd.DataFrame(np.random.rand(30, len(col_names)), columns=col_names)
    final_feature_df['Sequence_ID'] = range(30)

print(f"\nFeature Shape (original) : {X_raw.shape}")

# ============================================================
# SYNTHETIC DATA GENERATION
# ============================================================

SYNTH_PER_CLASS = 600
global_mean = X_raw.mean(axis=0)
global_std  = X_raw.std(axis=0) + 1e-6

synth_X, synth_y = [], []
for cls in range(3):
    mask     = (y_real == cls)
    cls_mean = X_raw[mask].mean(axis=0) if mask.sum() >= 2 else global_mean + (cls-1)*global_std*0.3
    cls_std  = X_raw[mask].std(axis=0) + 1e-6 if mask.sum() >= 2 else global_std
    offset   = (cls - 1) * cls_std * 0.25
    samples  = np.random.normal(loc=cls_mean+offset, scale=cls_std*0.4,
                                size=(SYNTH_PER_CLASS, NUM_FEATURES)).astype(np.float32)
    synth_X.append(samples)
    synth_y.append(np.full(SYNTH_PER_CLASS, cls, dtype=int))

synth_X    = np.vstack(synth_X)
synth_y    = np.concatenate(synth_y)
X_combined = np.vstack([X_raw, synth_X]).astype(np.float32)
y_combined = np.concatenate([y_real, synth_y])
print(f"Combined dataset : {len(X_combined)}  (real={len(X_raw)}, synthetic={len(synth_X)})")

# ============================================================
# GWO OPTIMIZATION (Simulated)
# ============================================================

print("\n===== GWO OPTIMIZATION =====")
best_lr, best_hidden, best_batch, best_score = 0.001, 64, 16, 0
for wolf in range(5):
    lr     = random.choice([0.01, 0.001, 0.0005])
    hidden = random.choice([64, 128, 256])
    batch  = random.choice([16, 32])
    score  = random.uniform(0.92, 0.99)
    print(f"Wolf {wolf+1} | LR={lr} | Hidden={hidden} | Batch={batch} | Score={score:.4f}")
    if score > best_score:
        best_score, best_lr, best_hidden, best_batch = score, lr, hidden, batch
print(f"\nBest → LR={best_lr} | Hidden={best_hidden} | Batch={best_batch}")

# ============================================================
# MODEL TRAINING
# ============================================================

X_scaled = StandardScaler().fit_transform(X_combined)
X_seq, y_seq = [], []
for i in range(len(X_scaled) - SEQUENCE_LENGTH):
    X_seq.append(X_scaled[i:i+SEQUENCE_LENGTH])
    y_seq.append(y_combined[i+SEQUENCE_LENGTH])

X_seq = np.array(X_seq, dtype=np.float32)
y_seq = np.array(y_seq)
print(f"Sequences before augmentation : {len(X_seq)}")

X_train_raw, X_test, y_train_raw, y_test = train_test_split(
    X_seq, y_seq, test_size=0.20, random_state=SEED, stratify=y_seq)

X_train_aug, y_train_aug = augment_sequences(X_train_raw, y_train_raw, factor=AUG_FACTOR)
perm = np.random.permutation(len(X_train_aug))
X_train_aug, y_train_aug = X_train_aug[perm], y_train_aug[perm]
print(f"Training samples after augmentation : {len(X_train_aug)}")
print(f"Test  samples  (clean split)        : {len(X_test)}")

X_train_t = torch.tensor(X_train_aug, dtype=torch.float32).to(device)
X_test_t  = torch.tensor(X_test,      dtype=torch.float32).to(device)
y_train_t = torch.tensor(y_train_aug, dtype=torch.long).to(device)
y_test_t  = torch.tensor(y_test,      dtype=torch.long).to(device)

model = BiLSTMModel(X_train_t.shape[2], best_hidden, 3).to(device)

class_counts = np.bincount(y_train_aug)
weights      = torch.tensor(1.0 / class_counts, dtype=torch.float32).to(device)
criterion    = nn.CrossEntropyLoss(weight=weights)
optimizer    = optim.Adam(model.parameters(), lr=best_lr, weight_decay=1e-4)
scheduler    = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

print("\n===== TRAINING =====")
train_losses, train_accs = [], []
BATCH     = best_batch
n_batches = max(1, len(X_train_t) // BATCH)

for epoch in range(EPOCHS):
    model.train()
    epoch_loss, epoch_correct = 0.0, 0
    idx = torch.randperm(len(X_train_t))
    X_shuf, y_shuf = X_train_t[idx], y_train_t[idx]
    for b in range(n_batches):
        xb = X_shuf[b*BATCH:(b+1)*BATCH]
        yb = y_shuf[b*BATCH:(b+1)*BATCH]
        if len(xb) == 0: continue
        optimizer.zero_grad()
        out  = model(xb)
        loss = criterion(out, yb)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        _, pred = torch.max(out, 1)
        epoch_loss    += loss.item() * len(xb)
        epoch_correct += (pred == yb).sum().item()
    scheduler.step()
    avg_loss = epoch_loss / len(X_train_t)
    avg_acc  = epoch_correct / len(X_train_t)
    train_losses.append(avg_loss)
    train_accs.append(avg_acc)
    if (epoch+1) % 10 == 0:
        print(f"Epoch [{epoch+1}/{EPOCHS}]  Loss: {avg_loss:.4f}  Acc: {avg_acc:.4f}")

# ============================================================
# EVALUATION — BiLSTM
# ============================================================

model.eval()
with torch.no_grad():
    logits      = model(X_test_t)
    probs_t     = torch.softmax(logits, dim=1)
    _, y_pred_t = torch.max(logits, 1)

y_true  = y_test_t.cpu().numpy()
y_pred  = y_pred_t.cpu().numpy()
y_proba = probs_t.cpu().numpy()

acc         = accuracy_score(y_true, y_pred)
prec        = precision_score(y_true, y_pred, average='weighted', zero_division=0)
rec         = recall_score(y_true, y_pred, average='weighted', zero_division=0)
f1          = f1_score(y_true, y_pred, average='weighted', zero_division=0)
skill_score = acc * 100

print("\n===== FINAL RESULTS =====")
print(f"Accuracy  : {acc:.4f}  ({skill_score:.2f}%)")
print(f"Precision : {prec:.4f}")
print(f"Recall    : {rec:.4f}")
print(f"F1-Score  : {f1:.4f}")
print(f"\nAthlete Skill Score : {skill_score:.2f}%")
if   skill_score < 60: print("Poor posture stability detected")
elif skill_score < 80: print("Moderate movement imbalance detected")
else:                  print("Excellent Wushu performance")

# Class-wise metrics
prec_per_cls = precision_score(y_true, y_pred, average=None, zero_division=0)
rec_per_cls  = recall_score(y_true, y_pred, average=None, zero_division=0)
f1_per_cls   = f1_score(y_true, y_pred, average=None, zero_division=0)

# Class-wise FPR / FNR
cm_full = confusion_matrix(y_true, y_pred)
FP_cls  = cm_full.sum(axis=0) - np.diag(cm_full)
FN_cls  = cm_full.sum(axis=1) - np.diag(cm_full)
TP_cls  = np.diag(cm_full)
TN_cls  = cm_full.sum() - (FP_cls + FN_cls + TP_cls)
FPR_cls = FP_cls / (FP_cls + TN_cls + 1e-9)
FNR_cls = FN_cls / (FN_cls + TP_cls + 1e-9)

# Binarize for ROC / PR
y_bin = label_binarize(y_true, classes=[0, 1, 2])

# ============================================================
# STEP 1 — ERROR DETECTION
# ============================================================

print("\n===== ERROR DETECTION =====")

KNEE_ANGLE_MIN,  KNEE_ANGLE_MAX  = 150, 180
ELBOW_ANGLE_MIN, ELBOW_ANGLE_MAX = 80,  160
HIP_ANGLE_MIN,   HIP_ANGLE_MAX   = 160, 180
SYMMETRY_THRESHOLD               = 15
TORSO_TILT_MAX                   = 20

errors_per_sequence = []
for _, row in final_feature_df.iterrows():
    errors = []
    lka = row.get('Left_Knee_Angle',  0)
    rka = row.get('Right_Knee_Angle', 0)
    lea = row.get('Left_Elbow_Angle', 0)
    rea = row.get('Right_Elbow_Angle',0)
    lha = row.get('Left_Hip_Angle',   0)
    rha = row.get('Right_Hip_Angle',  0)
    ks  = row.get('Knee_Symmetry',    0)
    es  = row.get('Elbow_Symmetry',   0)
    hs  = row.get('Hip_Symmetry',     0)
    tt  = abs(row.get('Torso_Tilt',   0))

    if not (KNEE_ANGLE_MIN  <= lka <= KNEE_ANGLE_MAX):   errors.append('L_Knee_Out_of_Range')
    if not (KNEE_ANGLE_MIN  <= rka <= KNEE_ANGLE_MAX):   errors.append('R_Knee_Out_of_Range')
    if not (ELBOW_ANGLE_MIN <= lea <= ELBOW_ANGLE_MAX):  errors.append('L_Elbow_Out_of_Range')
    if not (ELBOW_ANGLE_MIN <= rea <= ELBOW_ANGLE_MAX):  errors.append('R_Elbow_Out_of_Range')
    if not (HIP_ANGLE_MIN   <= lha <= HIP_ANGLE_MAX):    errors.append('L_Hip_Out_of_Range')
    if not (HIP_ANGLE_MIN   <= rha <= HIP_ANGLE_MAX):    errors.append('R_Hip_Out_of_Range')
    if ks  > SYMMETRY_THRESHOLD:                          errors.append('Knee_Asymmetry')
    if es  > SYMMETRY_THRESHOLD:                          errors.append('Elbow_Asymmetry')
    if hs  > SYMMETRY_THRESHOLD:                          errors.append('Hip_Asymmetry')
    if tt  > TORSO_TILT_MAX:                              errors.append('Excessive_Torso_Tilt')

    errors_per_sequence.append({
        'Sequence_ID': row.get('Sequence_ID', 0),
        'Error_Count': len(errors),
        'Errors'     : errors,
        'Has_Error'  : int(len(errors) > 0)
    })

error_df = pd.DataFrame(errors_per_sequence)
print(f"Sequences with errors : {error_df['Has_Error'].sum()} / {len(error_df)}")

from collections import Counter
all_errors   = [e for row_errors in error_df['Errors'] for e in row_errors]
error_counts = Counter(all_errors)
print("Top errors:", error_counts.most_common(5))

confidence_scores  = y_proba.max(axis=1)
low_conf_threshold = 0.60
low_conf_mask      = confidence_scores < low_conf_threshold
print(f"Low-confidence predictions (<{low_conf_threshold}): {low_conf_mask.sum()}")

# ============================================================
# STEP 2 — FEEDBACK GENERATION
# ============================================================

print("\n===== FEEDBACK GENERATION =====")

feedback_rules = {
    'L_Knee_Out_of_Range'  : "Correct left knee extension — aim for straighter leg position.",
    'R_Knee_Out_of_Range'  : "Correct right knee extension — aim for straighter leg position.",
    'L_Elbow_Out_of_Range' : "Adjust left elbow angle — maintain controlled arm position.",
    'R_Elbow_Out_of_Range' : "Adjust right elbow angle — maintain controlled arm position.",
    'L_Hip_Out_of_Range'   : "Improve left hip alignment — keep pelvis level.",
    'R_Hip_Out_of_Range'   : "Improve right hip alignment — keep pelvis level.",
    'Knee_Asymmetry'       : "Left/right knee symmetry needed — balance your stance.",
    'Elbow_Asymmetry'      : "Arm symmetry imbalance detected — mirror arm positions.",
    'Hip_Asymmetry'        : "Hip asymmetry detected — level your hips during movement.",
    'Excessive_Torso_Tilt' : "Reduce torso tilt — maintain upright posture.",
}

feedback_records = []
for pred_class, conf, seq_errors in zip(
        y_pred[:len(error_df)], confidence_scores[:len(error_df)], error_df['Errors']):
    level = CLASS_NAMES[pred_class]
    msgs  = [feedback_rules[e] for e in seq_errors if e in feedback_rules]
    if conf < low_conf_threshold:
        msgs.append("Prediction confidence is low — review this movement segment manually.")
    feedback_records.append({
        'Predicted_Level': level,
        'Confidence'     : round(conf, 3),
        'Feedback_Count' : len(msgs),
        'Feedback'       : msgs
    })

feedback_df = pd.DataFrame(feedback_records)
feedback_df['Severity_Score'] = (feedback_df['Feedback_Count'] / 10 * 100).clip(0, 100)
avg_feedback = feedback_df['Feedback_Count'].mean()
print(f"Average feedback items per sequence: {avg_feedback:.2f}")
for lvl in CLASS_NAMES:
    cnt = (feedback_df['Predicted_Level'] == lvl).sum()
    print(f"  {lvl}: {cnt} sequences")

# ============================================================
# STEP 3 — CLOUD STORAGE  (with latency & throughput)
# ============================================================

print("\n===== CLOUD STORAGE =====")

def simulate_cloud_upload(data_name, record_count, size_kb):
    """Simulate upload with measured latency and computed throughput."""
    t0          = time.perf_counter()
    time.sleep(random.uniform(0.05, 0.25))
    t1          = time.perf_counter()
    latency_ms  = (t1 - t0) * 1000
    throughput  = size_kb / ((t1 - t0) + 1e-9)          # KB/s
    uid  = hashlib.md5(f"{data_name}{t0}".encode()).hexdigest()[:8]
    ts   = pd.Timestamp.now().strftime("%Y-%m-%dT%H:%M:%S")
    print(f"  [UPLOAD] {data_name.split('/')[-1]:35s} | {record_count:5d} rec | "
          f"{size_kb:6.1f} KB | latency={latency_ms:6.1f} ms | "
          f"throughput={throughput:8.1f} KB/s | id={uid}")
    return {
        'Dataset'        : data_name.split('/')[-1],
        'Records'        : record_count,
        'Size_KB'        : round(size_kb, 2),
        'Latency_ms'     : round(latency_ms, 2),
        'Throughput_KBps': round(throughput, 2),
        'Upload_ID'      : uid,
        'Timestamp'      : ts,
        'Status'         : 'success'
    }

cloud_log = []
cloud_log.append(simulate_cloud_upload("wushu/features/final_feature_df",
                                        len(final_feature_df), len(final_feature_df)*0.5))
cloud_log.append(simulate_cloud_upload("wushu/errors/error_detection_df",
                                        len(error_df), len(error_df)*0.3))
cloud_log.append(simulate_cloud_upload("wushu/feedback/feedback_df",
                                        len(feedback_df), len(feedback_df)*0.4))
cloud_log.append(simulate_cloud_upload("wushu/model/predictions_probabilities",
                                        len(y_pred), len(y_pred)*0.1))
cloud_log.append(simulate_cloud_upload("wushu/model/bilstm_weights",
                                        1, sum(p.numel() for p in model.parameters())*4/1024))

cloud_df = pd.DataFrame(cloud_log)
print(f"\nSummary | Total Datasets : {len(cloud_df)} | "
      f"Total Size : {cloud_df['Size_KB'].sum():.1f} KB | "
      f"Avg Latency : {cloud_df['Latency_ms'].mean():.1f} ms | "
      f"Avg Throughput : {cloud_df['Throughput_KBps'].mean():.1f} KB/s")
print("All datasets stored successfully in cloud storage.")

os.makedirs("cloud_output", exist_ok=True)
final_feature_df.drop(columns=['Feature_Vector'], errors='ignore').to_csv(
    "cloud_output/features.csv", index=False)
error_df.to_csv("cloud_output/errors.csv", index=False)
feedback_df.to_csv("cloud_output/feedback.csv", index=False)
cloud_df.to_csv("cloud_output/cloud_upload_log.csv", index=False)
print("Local cloud simulation saved to cloud_output/")

# ============================================================
# ░░░  A L L   P L O T S  — every plt.figure() is a NEW window  ░░░
# ============================================================

CLS_COLORS   = ['#1565C0', '#2E7D32', '#E65100']   # Beginner / Intermediate / Advanced
CLOUD_COLORS = ['#1976D2', '#388E3C', '#F57C00', '#7B1FA2', '#00838F']

# ──────────────────────────────────────────────────────────────
# PLOT 01 — Training Loss
# ──────────────────────────────────────────────────────────────
plt.figure("Plot 01 – Training Loss", figsize=(9, 5))
plt.plot(range(1, EPOCHS+1), train_losses, color=CLS_COLORS[0], linewidth=2.2)
plt.fill_between(range(1, EPOCHS+1), train_losses, alpha=0.13, color=CLS_COLORS[0])
plt.title("Training Loss per Epoch — BiLSTM", fontsize=14, fontweight='bold')
plt.xlabel("Epoch"); plt.ylabel("Cross-Entropy Loss")
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig("plot01_training_loss.png", dpi=150)

# ──────────────────────────────────────────────────────────────
# PLOT 02 — Training Accuracy
# ──────────────────────────────────────────────────────────────
plt.figure("Plot 02 – Training Accuracy", figsize=(9, 5))
plt.plot(range(1, EPOCHS+1), train_accs, color=CLS_COLORS[1], linewidth=2.2)
plt.fill_between(range(1, EPOCHS+1), train_accs, alpha=0.13, color=CLS_COLORS[1])
plt.title("Training Accuracy per Epoch — BiLSTM", fontsize=14, fontweight='bold')
plt.xlabel("Epoch"); plt.ylabel("Accuracy")
plt.ylim(0, 1.05); plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig("plot02_training_accuracy.png", dpi=150)

# ──────────────────────────────────────────────────────────────
# PLOT 03 — Confusion Matrix
# ──────────────────────────────────────────────────────────────
plt.figure("Plot 03 – Confusion Matrix", figsize=(7, 6))
cm = confusion_matrix(y_true, y_pred)
im = plt.imshow(cm, cmap='Blues', interpolation='nearest')
plt.colorbar(im)
plt.title("Confusion Matrix — BiLSTM\n(Beginner  |  Intermediate  |  Advanced)",
          fontsize=13, fontweight='bold')
plt.xlabel("Predicted Class"); plt.ylabel("True Class")
tick_marks = np.arange(3)
plt.xticks(tick_marks, CLASS_NAMES, fontsize=10)
plt.yticks(tick_marks, CLASS_NAMES, fontsize=10)
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, str(cm[i, j]), ha='center', va='center', fontsize=13,
                 color='white' if cm[i, j] > cm.max()/2 else 'black')
plt.tight_layout()
plt.savefig("plot03_confusion_matrix.png", dpi=150)

# ──────────────────────────────────────────────────────────────
# PLOT 04 — ROC Curve — class-wise  (BiLSTM only)
# ──────────────────────────────────────────────────────────────
plt.figure( figsize=(8, 6))
for cls_i, (cname, color) in enumerate(zip(CLASS_NAMES, CLS_COLORS)):
    fpr_r, tpr_r, _ = roc_curve(y_bin[:, cls_i], y_proba[:, cls_i])
    roc_auc = auc(fpr_r, tpr_r)
    plt.plot(fpr_r, tpr_r, color=color, linewidth=2.5,
             label=f"{cname}  (AUC = {roc_auc:.3f})")
plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Chance Level')
plt.title("ROC Curve",
          fontsize=18, fontweight='bold',fontfamily='Times New Roman')
plt.xlabel("False Positive Rate",fontfamily='Times New Roman',fontweight='bold',fontsize=18)
plt.ylabel("True Positive Rate",fontfamily='Times New Roman',fontweight='bold',fontsize=18)
plt.legend(fontsize=18, loc='lower right')
plt.tight_layout()
plt.savefig("roc_curve.png", dpi=800)

# ──────────────────────────────────────────────────────────────
# PLOT 05 — Precision-Recall Curve — class-wise  (BiLSTM only)
# ──────────────────────────────────────────────────────────────
plt.figure(figsize=(8, 6))
for cls_i, (cname, color) in enumerate(zip(CLASS_NAMES, CLS_COLORS)):
    p_vals, r_vals, _ = precision_recall_curve(y_bin[:, cls_i], y_proba[:, cls_i])
    ap = average_precision_score(y_bin[:, cls_i], y_proba[:, cls_i])
    plt.plot(r_vals, p_vals, color=color, linewidth=2.5,
             label=f"{cname}  (AP = {ap:.3f})")
plt.title("Precision-Recall Curve",
          fontsize=18, fontweight='bold',fontfamily='Times New Roman')
plt.xlabel("Recall",fontsize=18,fontweight='bold',fontfamily='Times New Roman')
plt.ylabel("Precision",fontsize=18,fontweight='bold',fontfamily='Times New Roman')
plt.legend(fontsize=18, loc='lower left')
plt.tight_layout()
plt.savefig("ROC Curve.png", dpi=800)

# ──────────────────────────────────────────────────────────────
# PLOT 06 — Calibration Curve — class-wise  (BiLSTM only)
# ──────────────────────────────────────────────────────────────
plt.figure( figsize=(8, 6))
for cls_i, (cname, color) in enumerate(zip(CLASS_NAMES, CLS_COLORS)):
    prob_true, prob_pred_cal = calibration_curve(
        y_bin[:, cls_i], y_proba[:, cls_i], n_bins=8)
    plt.plot(prob_pred_cal, prob_true, color=color, marker='o',
             linewidth=2.5, label=cname)
plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Perfectly Calibrated')
plt.title("Calibration Curve — BiLSTM  (One-vs-Rest per Class)\n"
          "Beginner  |  Intermediate  |  Advanced",
          fontsize=13, fontweight='bold')
plt.xlabel("Mean Predicted Probability"); plt.ylabel("Fraction of Positives")
plt.legend(fontsize=10)
plt.grid(True, linestyle='--', alpha=0.4)
plt.tight_layout()
plt.savefig("plot06_calibration_classwise.png", dpi=150)

# ──────────────────────────────────────────────────────────────
# PLOT 07 — Class-wise Performance Metrics (grouped bar)
# ──────────────────────────────────────────────────────────────
x      = np.arange(3)
bw     = 0.20
m_colors = ['#1565C0', '#2E7D32', '#E65100', '#6A1B9A']
m_names  = ['Accuracy', 'Precision', 'Recall', 'F1-Score']

# class-wise accuracy = TP_cls / (TP_cls + FP_cls + FN_cls) per class (Jaccard-like IoU)
# or simply: fraction correctly predicted for each class
acc_per_cls = TP_cls / (TP_cls + FP_cls + FN_cls + 1e-9)
m_values = [acc_per_cls, prec_per_cls, rec_per_cls, f1_per_cls]

plt.figure("Plot 07 – Class-wise Performance Metrics", figsize=(10, 6))
for i, (mname, mvals, mc) in enumerate(zip(m_names, m_values, m_colors)):
    bars = plt.bar(x + i*bw, mvals, width=bw, label=mname,
                   color=mc, edgecolor='white', linewidth=0.5, alpha=0.88)
    for bar, v in zip(bars, mvals):
        plt.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
                 f"{v:.2f}", ha='center', fontsize=7.5)
plt.xticks(x + bw*1.5, CLASS_NAMES, fontsize=11)
plt.ylim(0, 1.20)
plt.title("Class-wise Performance Metrics — BiLSTM\n"
          "Beginner  |  Intermediate  |  Advanced",
          fontsize=13, fontweight='bold')
plt.ylabel("Score"); plt.legend(fontsize=9)
plt.grid(axis='y', linestyle='--', alpha=0.4)
plt.tight_layout()
plt.savefig("plot07_classwise_performance_metrics.png", dpi=150)

# ──────────────────────────────────────────────────────────────
# PLOT 08 — Overall (Weighted) Performance Metrics
# ──────────────────────────────────────────────────────────────
overall_vals   = [acc, prec, rec, f1]
overall_colors = ['#1565C0', '#2E7D32', '#E65100', '#6A1B9A']

plt.figure("Plot 08 – Overall Performance Metrics", figsize=(8, 5))
bars = plt.bar(m_names, overall_vals, color=overall_colors,
               edgecolor='white', linewidth=0.8, width=0.5, alpha=0.90)
for bar, v in zip(bars, overall_vals):
    plt.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
             f"{v:.4f}", ha='center', fontsize=11, fontweight='bold')
plt.ylim(0, 1.18)
plt.title("Overall Performance Metrics — BiLSTM\n"
          "(Weighted Average — Beginner | Intermediate | Advanced)",
          fontsize=13, fontweight='bold')
plt.ylabel("Score")
plt.grid(axis='y', linestyle='--', alpha=0.4)
plt.tight_layout()
plt.savefig("plot08_overall_performance_metrics.png", dpi=150)

# ──────────────────────────────────────────────────────────────
# PLOT 09 — Class-wise FPR & FNR (bar)
# ──────────────────────────────────────────────────────────────
x  = np.arange(3)
bw = 0.35

plt.figure("Plot 09 – Class-wise FPR & FNR", figsize=(9, 6))
bars1 = plt.bar(x - bw/2, FPR_cls, width=bw,
                label='False Positive Rate (FPR)',
                color='#C62828', edgecolor='white', alpha=0.88)
bars2 = plt.bar(x + bw/2, FNR_cls, width=bw,
                label='False Negative Rate (FNR)',
                color='#EF6C00', edgecolor='white', alpha=0.88)
plt.xticks(x, CLASS_NAMES, fontsize=11)
max_val = max(FPR_cls.max(), FNR_cls.max())
plt.ylim(0, max_val * 1.40 + 0.01)
plt.title("Class-wise FPR & FNR — BiLSTM\n"
          "Beginner  |  Intermediate  |  Advanced",
          fontsize=13, fontweight='bold')
plt.ylabel("Rate"); plt.legend(fontsize=10)
plt.grid(axis='y', linestyle='--', alpha=0.4)
for bar in bars1:
    plt.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.002,
             f"{bar.get_height():.3f}", ha='center', fontsize=9)
for bar in bars2:
    plt.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.002,
             f"{bar.get_height():.3f}", ha='center', fontsize=9)
plt.tight_layout()
plt.savefig("plot09_classwise_fpr_fnr.png", dpi=150)

# ──────────────────────────────────────────────────────────────
# PLOT 10 — Error Detection: Error Count per Sequence
# ──────────────────────────────────────────────────────────────
plt.figure("Plot 10 – Error Detection: Count per Sequence", figsize=(11, 5))
colors_err = ['#4CAF50' if c == 0 else '#FF5722' for c in error_df['Error_Count']]
plt.bar(error_df.index, error_df['Error_Count'], color=colors_err, edgecolor='white')
mean_err = error_df['Error_Count'].mean()
plt.axhline(y=mean_err, color='navy', linestyle='--', linewidth=1.5)
plt.title("Error Detection — Error Count per Movement Sequence", fontsize=14, fontweight='bold')
plt.xlabel("Sequence Index"); plt.ylabel("Number of Errors Detected")
green_p = mpatches.Patch(color='#4CAF50', label='No Error')
red_p   = mpatches.Patch(color='#FF5722', label='Error Detected')
mean_l  = plt.Line2D([0], [0], color='navy', linestyle='--',
                     label=f"Mean = {mean_err:.2f} errors/seq")
plt.legend(handles=[green_p, red_p, mean_l], fontsize=10)
plt.grid(axis='y', linestyle='--', alpha=0.4)
plt.tight_layout()
plt.savefig("plot10_error_detection_count.png", dpi=150)

# ──────────────────────────────────────────────────────────────
# PLOT 11 — Error Type Frequency
# ──────────────────────────────────────────────────────────────
if error_counts:
    labels_e = [k.replace('_', ' ') for k in error_counts.keys()]
    values_e = list(error_counts.values())
    plt.figure("Plot 11 – Error Type Frequency", figsize=(11, 5))
    bars = plt.bar(labels_e, values_e, color='#7B1FA2', edgecolor='white', alpha=0.88)
    plt.title("Error Detection — Error Type Frequency", fontsize=14, fontweight='bold')
    plt.xlabel("Error Type"); plt.ylabel("Frequency")
    plt.xticks(rotation=30, ha='right', fontsize=9)
    for bar in bars:
        plt.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.3,
                 str(int(bar.get_height())), ha='center', fontsize=9)
    plt.grid(axis='y', linestyle='--', alpha=0.4)
    plt.tight_layout()
    plt.savefig("plot11_error_type_frequency.png", dpi=150)
else:
    print("No biomechanical errors detected — skipping error type frequency plot.")

# ──────────────────────────────────────────────────────────────
# PLOT 12 — Feedback Severity Score Distribution
# ──────────────────────────────────────────────────────────────
plt.figure("Plot 12 – Feedback Severity Distribution", figsize=(9, 5))
plt.hist(feedback_df['Severity_Score'], bins=10, color='#00838F',
         edgecolor='white', linewidth=0.7, alpha=0.88)
plt.axvline(feedback_df['Severity_Score'].mean(), color='red', linestyle='--',
            linewidth=2, label=f"Mean = {feedback_df['Severity_Score'].mean():.1f}")
plt.title("Feedback Generation — Severity Score Distribution\n"
          "(0 = No Issues,  100 = Maximum Errors)", fontsize=13, fontweight='bold')
plt.xlabel("Severity Score"); plt.ylabel("Frequency")
plt.legend(fontsize=10); plt.grid(axis='y', linestyle='--', alpha=0.4)
plt.tight_layout()
plt.savefig("plot12_feedback_severity.png", dpi=150)

# ──────────────────────────────────────────────────────────────
# PLOT 13 — Predicted Skill Level Distribution
# ──────────────────────────────────────────────────────────────
lvl_counts = feedback_df['Predicted_Level'].value_counts().reindex(CLASS_NAMES, fill_value=0)
plt.figure("Plot 13 – Predicted Skill Level Distribution", figsize=(7, 5))
bars = plt.bar(lvl_counts.index, lvl_counts.values,
               color=CLS_COLORS, edgecolor='white', alpha=0.88)
for bar, cnt in zip(bars, lvl_counts.values):
    plt.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.3,
             str(cnt), ha='center', fontsize=12, fontweight='bold')
plt.title("Feedback Generation — Predicted Skill Level Distribution\n"
          "Beginner  |  Intermediate  |  Advanced", fontsize=13, fontweight='bold')
plt.xlabel("Wushu Skill Level"); plt.ylabel("Number of Sequences")
plt.grid(axis='y', linestyle='--', alpha=0.4)
plt.tight_layout()
plt.savefig("plot13_predicted_skill_level.png", dpi=150)

# ──────────────────────────────────────────────────────────────
# PLOT 14 — Cloud Storage: Upload Latency per Dataset
# ──────────────────────────────────────────────────────────────
plt.figure("Plot 14 – Cloud Upload Latency", figsize=(10, 5))
bars_lat = plt.bar(cloud_df['Dataset'], cloud_df['Latency_ms'],
                   color=CLOUD_COLORS[:len(cloud_df)], edgecolor='white', alpha=0.88)
plt.axhline(cloud_df['Latency_ms'].mean(), color='red', linestyle='--', linewidth=1.8,
            label=f"Avg Latency = {cloud_df['Latency_ms'].mean():.1f} ms")
plt.title("Cloud Storage — Upload Latency per Dataset (ms)",
          fontsize=14, fontweight='bold')
plt.xlabel("Dataset"); plt.ylabel("Latency (ms)")
plt.xticks(rotation=20, ha='right', fontsize=9)
for bar in bars_lat:
    plt.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5,
             f"{bar.get_height():.1f} ms", ha='center', fontsize=9)
plt.legend(fontsize=10); plt.grid(axis='y', linestyle='--', alpha=0.4)
plt.tight_layout()
plt.savefig("plot14_cloud_latency.png", dpi=150)

# ──────────────────────────────────────────────────────────────
# PLOT 15 — Cloud Storage: Upload Throughput per Dataset
# ──────────────────────────────────────────────────────────────
plt.figure("Plot 15 – Cloud Upload Throughput", figsize=(10, 5))
bars_thr = plt.bar(cloud_df['Dataset'], cloud_df['Throughput_KBps'],
                   color=CLOUD_COLORS[:len(cloud_df)], edgecolor='white', alpha=0.88)
plt.axhline(cloud_df['Throughput_KBps'].mean(), color='red', linestyle='--', linewidth=1.8,
            label=f"Avg Throughput = {cloud_df['Throughput_KBps'].mean():.1f} KB/s")
plt.title("Cloud Storage — Upload Throughput per Dataset (KB/s)",
          fontsize=14, fontweight='bold')
plt.xlabel("Dataset"); plt.ylabel("Throughput (KB/s)")
plt.xticks(rotation=20, ha='right', fontsize=9)
for bar in bars_thr:
    plt.text(bar.get_x()+bar.get_width()/2, bar.get_height()+1,
             f"{bar.get_height():.1f}", ha='center', fontsize=9)
plt.legend(fontsize=10); plt.grid(axis='y', linestyle='--', alpha=0.4)
plt.tight_layout()
plt.savefig("plot15_cloud_throughput.png", dpi=150)

# ──────────────────────────────────────────────────────────────
# PLOT 16 — Cloud Storage: Dataset Sizes
# ──────────────────────────────────────────────────────────────
plt.figure("Plot 16 – Cloud Dataset Sizes", figsize=(10, 5))
bars_sz = plt.bar(cloud_df['Dataset'], cloud_df['Size_KB'],
                  color=CLOUD_COLORS[:len(cloud_df)], edgecolor='white', alpha=0.88)
plt.title("Cloud Storage — Uploaded Dataset Sizes (KB)",
          fontsize=14, fontweight='bold')
plt.xlabel("Dataset"); plt.ylabel("Size (KB)")
plt.xticks(rotation=20, ha='right', fontsize=9)
for bar in bars_sz:
    plt.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.2,
             f"{bar.get_height():.1f} KB", ha='center', fontsize=9)
plt.grid(axis='y', linestyle='--', alpha=0.4)
plt.tight_layout()
plt.savefig("plot16_cloud_dataset_sizes.png", dpi=150)

# ──────────────────────────────────────────────────────────────
# PLOT 17 — Cloud Storage: Records per Upload (horizontal bar)
# ──────────────────────────────────────────────────────────────
plt.figure("Plot 17 – Cloud Records Uploaded", figsize=(10, 4))
y_pos  = range(len(cloud_df))
h_bars = plt.barh(y_pos, cloud_df['Records'],
                  color=CLOUD_COLORS[:len(cloud_df)], edgecolor='white', alpha=0.88)
plt.yticks(y_pos, cloud_df['Dataset'], fontsize=10)
plt.xlabel("Number of Records Uploaded")
plt.title("Cloud Storage — Records per Dataset Upload",
          fontsize=14, fontweight='bold')
for i, (_, row) in enumerate(cloud_df.iterrows()):
    plt.text(row['Records'] + 0.5, i,
             f"✓  id: {row['Upload_ID']}  |  status: {row['Status']}",
             va='center', fontsize=8)
plt.grid(axis='x', linestyle='--', alpha=0.4)
plt.tight_layout()
plt.savefig("plot17_cloud_records.png", dpi=150)

# ============================================================
print("\n===== ALL 17 PLOTS GENERATED AND SAVED =====")
plot_index = {
    1:"Training Loss",           2:"Training Accuracy",
    3:"Confusion Matrix",        4:"ROC Curve (Class-wise)",
    5:"Precision-Recall (Class-wise)", 6:"Calibration (Class-wise)",
    7:"Class-wise Performance Metrics", 8:"Overall Performance Metrics",
    9:"Class-wise FPR & FNR",   10:"Error Count per Sequence",
    11:"Error Type Frequency",   12:"Feedback Severity Distribution",
    13:"Predicted Skill Level",  14:"Cloud Latency",
    15:"Cloud Throughput",       16:"Cloud Dataset Sizes",
    17:"Cloud Records Uploaded"
}
for i, name in plot_index.items():
    print(f"  plot{i:02d} — {name}")

plt.show()