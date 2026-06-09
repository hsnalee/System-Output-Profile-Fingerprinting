import os
import gc
import csv
import time
import copy
import ctypes
import warnings
from typing import Tuple, List
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import spectrogram
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms

import TEI00xyCodeModule


# ============================================================
# CONFIG
# ============================================================
REALTIME_FOLDER = r"C:\Users\hasan\Documents\Demo_DAQ3\Realtime\Realtime_Data"
CSV_FILE_PATH = os.path.join(REALTIME_FOLDER, "realtime.csv")

MODEL_PATH = r"C:\Users\hasan\Documents\Demo_DAQ3\Model\MultiLabel_DAQ3_100Epochs_12Class.pth"

DEFAULT_COM_PORT = "COM11"

IMG_SIZE = 128
NUM_CLASSES = 12
IMAGE_NUM = 7
DEVICE_NAME_PREFIX = "realtime_img"

SHOW_POPUP = True

DAQ_GAIN_VALUE = 1
DAQ_SAMPLES_ACTUAL = 128
DAQ_SAMPLING_RATE = 2_000_000

# Choose one:
# "majority"
# "threshold"
# "majority_threshold"
DECISION_MODE = "majority"

MODE_SELECTION_MAX_VOLTAGE_MV = 5500.0

ARD_ELG_EDGE_TH = 2500.0
ARD_ELG_CONF_TH = 0.8990

STM_ESP_EDGE_TH = 1650.0
STM_ESP_CONF_TH = 0.5100

DEVICE_LABELS = {
    0: "Arduino Board 1",
    1: "Arduino Board 2",
    2: "Arduino Board 3",
    3: "Elegoo Board 1",
    4: "Elegoo Board 2",
    5: "Elegoo Board 3",
    6: "ESP Board 1",
    7: "ESP Board 2",
    8: "ESP Board 3",
    9: "STM32 Board 1",
    10: "STM32 Board 2",
    11: "STM32 Board 3",
}

TORCH_DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
os.makedirs(REALTIME_FOLDER, exist_ok=True)

warnings.filterwarnings("ignore")


# ============================================================
# POPUP / CONSOLE
# ============================================================
def maximize_console():
    try:
        import pyautogui

        hwnd = ctypes.windll.kernel32.GetConsoleWindow()

        if hwnd != 0:
            ctypes.windll.user32.ShowWindow(hwnd, 3)
            ctypes.windll.user32.SetForegroundWindow(hwnd)
            time.sleep(0.5)
            pyautogui.hotkey("alt", "enter")

    except Exception as e:
        print(f"Console fullscreen failed: {e}")


def show_result_popup(identified_device, winning_avg_confidence, elapsed_time):
    import tkinter as tk
    import os

    root = tk.Tk()
    root.title("Real-time Identification Result")
    root.configure(bg="white")
    root.attributes("-topmost", True)
    root.resizable(False, False)

    width, height = 1200, 500
    root.update_idletasks()
    x = (root.winfo_screenwidth() // 2) - (width // 2)
    y = (root.winfo_screenheight() // 2) - (height // 2)
    root.geometry(f"{width}x{height}+{x}+{y}")

    tk.Label(
        root,
        text="Process Completed!",
        font=("Arial", 28, "bold"),
        fg="green",
        bg="white"
    ).pack(pady=(25, 15))

    tk.Label(
        root,
        text=f"{identified_device}",
        font=("Arial", 35, "bold"),
        fg="red" if identified_device == "UNAUTHORIZED DEVICE!" else "blue",
        bg="white"
    ).pack(pady=10)

    tk.Label(
        root,
        text=f"Winning Average Confidence: {winning_avg_confidence * 100:.2f} %",
        font=("Arial", 30),
        bg="white"
    ).pack(pady=10)

    tk.Label(
        root,
        text=f"Elapsed Time: {elapsed_time:.2f} seconds",
        font=("Arial", 30),
        bg="white"
    ).pack(pady=10)

    tk.Label(
        root,
        text="Press ESC to close",
        font=("Arial", 14),
        fg="gray",
        bg="white"
    ).pack(pady=(15, 10))

    def close_all(event=None):
        root.destroy()
        os._exit(0)

    root.bind("<Escape>", close_all)
    root.focus_force()
    root.mainloop()


# ============================================================
# DAQ3 MODULE CONFIG
# ============================================================
TEI0015 = {
    "ID": 1, "module": "TEI0015 - 2 MS", "AdcSamplingRate": 2000000,
    "voltageRef": 10, "AdcResolution": 18,
    "gain 1": 1, "gain 2": 2, "gain 4": 4, "gain 8": 8
}

TEI0016A = {
    "ID": 2, "module": "TEI0016A - 0.5 MS", "AdcSamplingRate": 500000,
    "voltageRef": 10, "AdcResolution": 16,
    "gain 1": 1, "gain 2": 2, "gain 4": 4, "gain 8": 8
}

TEI0016B = {
    "ID": 3, "module": "TEI0016B - 1 MS", "AdcSamplingRate": 1000000,
    "voltageRef": 10, "AdcResolution": 16,
    "gain 1": 1, "gain 2": 2, "gain 4": 4, "gain 8": 8
}

TEI0023A = {
    "ID": 4, "module": "TEI0023A - 2 MS", "AdcSamplingRate": 2000000,
    "voltageRef": 11, "AdcResolution": 18,
    "gain 0.25": 1, "gain 0.5": 2, "gain 1": 3,
    "gain 2": 4, "gain 4": 5, "gain 8": 6, "gain 16": 7
}

TEI0023B = {
    "ID": 5, "module": "TEI0023B - 1.8 MS", "AdcSamplingRate": 1800000,
    "voltageRef": 11, "AdcResolution": 20,
    "gain 0.25": 1, "gain 0.5": 2, "gain 1": 3,
    "gain 2": 4, "gain 4": 5, "gain 8": 6, "gain 16": 7
}

modules = ["connectedModule", TEI0015, TEI0016A, TEI0016B, TEI0023A, TEI0023B]


def module_parameters(key, optional_argument=None):
    global modules

    if key == "setup":
        module_id = TEI00xyCodeModule.getModuleId(optional_argument)

        if 0 < module_id < 6:
            module_cfg = copy.deepcopy(modules[module_id])
            module_cfg.update({
                "comport": optional_argument,
                "samplesActual": DAQ_SAMPLES_ACTUAL,
                "gainValue": 0,
                "gainCommand": 0,
            })
            modules[0] = module_cfg
            return "Connected to " + modules[0]["module"]

        raise RuntimeError(f"No supported TEI module detected on {optional_argument}")

    elif key == "updateGain":
        gain_key = "gain " + str(optional_argument)

        if gain_key not in modules[0]:
            raise ValueError(f"Gain {optional_argument} not supported by {modules[0]['module']}")

        gain_command = modules[0][gain_key]
        TEI00xyCodeModule.sendCommand(modules[0]["comport"], str(gain_command))

        modules[0]["gainValue"] = optional_argument
        modules[0]["gainCommand"] = gain_command

        input_range = modules[0]["voltageRef"] / float(optional_argument)
        if input_range >= 10:
            input_range = 10

        return f"Set ADC gain to {optional_argument}, measurement range is +/- {input_range} V"

    else:
        return modules[0][key]


def acquire_daq3_to_csv(output_csv, comport=DEFAULT_COM_PORT, gain_value=DAQ_GAIN_VALUE):
    try:
        print("\nConnecting to DAQ3...")
        print(module_parameters("setup", comport))

        module_name = module_parameters("module")
        module_id = int(module_parameters("ID"))
        adc_sampling_rate = float(module_parameters("AdcSamplingRate"))
        samples_actual = int(module_parameters("samplesActual"))

        print(f"Detected module : {module_name}")
        print(f"COM port        : {comport}")
        print(f"Sampling rate   : {adc_sampling_rate:.0f} S/s")
        print(module_parameters("updateGain", gain_value))

        print("\nCapturing data...")
        signal_volt, _, _ = TEI00xyCodeModule.dataCollect(
            comport,
            samples_actual,
            module_id
        )

        if len(signal_volt) == 0:
            print("No samples returned.")
            return False

        period_ns = 1e9 / adc_sampling_rate

        with open(output_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Time (ns)", "Voltage (mV)"])

            for i, v in enumerate(signal_volt):
                writer.writerow([i * period_ns, v * 1000.0])

        print(f"CSV saved: {output_csv}")
        print(f"Total samples captured: {len(signal_volt)}")
        return True

    except Exception as e:
        print(f"DAQ3 acquisition failed: {e}")
        return False


# ============================================================
# AUTO MODE SELECTION
# ============================================================
def auto_select_mode_from_csv(csv_file):
    data = pd.read_csv(csv_file)
    voltage = data["Voltage (mV)"].to_numpy(dtype=np.float64)

    min_voltage = float(np.min(voltage))
    max_voltage = float(np.max(voltage))

    if max_voltage >= MODE_SELECTION_MAX_VOLTAGE_MV:
        return (
            "5V MODE: Arduino / Elegoo",
            ARD_ELG_EDGE_TH,
            ARD_ELG_CONF_TH,
            min_voltage,
            max_voltage
        )
    else:
        return (
            "3.3V MODE: STM32 Nucleo / ESP32",
            STM_ESP_EDGE_TH,
            STM_ESP_CONF_TH,
            min_voltage,
            max_voltage
        )


# ============================================================
# SPECTROGRAM GENERATION
# ============================================================
def chunksize(data: pd.DataFrame, edge_th: float) -> Tuple[int, List[int]]:
    indices: List[int] = []
    found_negative = False

    voltage = data["Voltage (mV)"].to_numpy(dtype=np.float64)

    for i in range(len(voltage)):
        if found_negative and voltage[i] > edge_th:
            indices.append(i)
            found_negative = False

        if voltage[i] < 0:
            found_negative = True

    if len(indices) >= 2:
        return indices[1] - indices[0], indices

    raise ValueError("Not enough rising edges detected. Check signal, gain, and threshold.")


def save_spectrograms(
    csv_file: str,
    time_column: str,
    voltage_column: str,
    output_dir_png: str,
    global_counter: list,
    device: str,
    edge_th: float,
) -> int:
    images_saved = 0

    try:
        os.makedirs(output_dir_png, exist_ok=True)
        data = pd.read_csv(csv_file)

        chunk_size, cycle_indices = chunksize(data, edge_th=edge_th)
        num_cycles = len(cycle_indices) - 1

        print(f"Detected rising edges : {len(cycle_indices)}")
        print(f"Estimated chunk size  : {chunk_size}")
        print(f"Possible cycles       : {num_cycles}")

        for i in range(num_cycles):
            start = cycle_indices[i]
            end = start + chunk_size

            if end > len(data):
                break

            cycle_data = data.iloc[start:end]

            time_ns = cycle_data[time_column].to_numpy(dtype=np.float64)
            voltage_mv = cycle_data[voltage_column].to_numpy(dtype=np.float64)

            time_s = time_ns * 1e-9
            dt = np.mean(np.diff(time_s))

            if dt <= 0 or not np.isfinite(dt):
                continue

            fs = 1.0 / dt

            frequencies, times, Sxx = spectrogram(
                voltage_mv,
                fs=fs,
                window="tukey",
                nperseg=256,
                noverlap=128,
                mode="psd"
            )

            Sxx_db = 10 * np.log10(Sxx + 1e-12)

            plt.figure(figsize=(10, 6))
            plt.pcolormesh(
                times * 1e9,
                frequencies,
                Sxx_db,
                shading="gouraud",
                cmap="jet"
            )
            plt.axis("off")

            idx = global_counter[0]
            png_path = os.path.join(output_dir_png, f"{device}_{idx}.png")

            plt.savefig(
                png_path,
                bbox_inches="tight",
                pad_inches=0,
                format="png"
            )
            plt.close()

            global_counter[0] += 1
            images_saved += 1

        return images_saved

    except Exception as e:
        print(f"Spectrogram generation failed: {e}")
        return images_saved

    finally:
        plt.close("all")
        gc.collect()


# ============================================================
# CNN MODEL
# ============================================================
class HasanOptimizedCNN(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, img_size=IMG_SIZE):
        super().__init__()

        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)

        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)

        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)

        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)

        self.conv5 = nn.Conv2d(256, 512, kernel_size=3, padding=1)
        self.bn5 = nn.BatchNorm2d(512)

        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.3)

        self._calculate_fc_input_size(img_size)

        self.fc1 = nn.Linear(self.fc_input_size, 512)
        self.fc2 = nn.Linear(512, num_classes)

    def _calculate_fc_input_size(self, img_size):
        sample_input = torch.randn(1, 1, img_size, img_size)

        with torch.no_grad():
            x = self.pool(F.relu(self.bn1(self.conv1(sample_input))))
            x = self.pool(F.relu(self.bn2(self.conv2(x))))
            x = self.pool(F.relu(self.bn3(self.conv3(x))))
            x = self.pool(F.relu(self.bn4(self.conv4(x))))
            x = self.pool(F.relu(self.bn5(self.conv5(x))))
            self.fc_input_size = x.view(1, -1).shape[1]

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        x = self.pool(F.relu(self.bn4(self.conv4(x))))
        x = self.pool(F.relu(self.bn5(self.conv5(x))))

        x = x.view(x.size(0), -1)
        x = self.dropout(F.relu(self.fc1(x)))
        x = self.fc2(x)

        return x


def load_trained_model(model_path):
    model = HasanOptimizedCNN(num_classes=NUM_CLASSES, img_size=IMG_SIZE).to(TORCH_DEVICE)

    checkpoint = torch.load(model_path, map_location=TORCH_DEVICE)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        checkpoint = checkpoint["model_state_dict"]

    model.load_state_dict(checkpoint)
    model.eval()

    return model


def preprocess_image(image_path, img_size):
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    image = Image.open(image_path).convert("RGB")
    return transform(image).unsqueeze(0)


def predict_single_image(model, image_path, img_size):
    image_tensor = preprocess_image(image_path, img_size).to(TORCH_DEVICE)

    with torch.no_grad():
        output = model(image_tensor)
        probs = torch.softmax(output, dim=1)[0].detach().cpu().numpy()
        predicted_class = int(np.argmax(probs))
        confidence = float(probs[predicted_class])

    return predicted_class, confidence, probs


# ============================================================
# UTILS
# ============================================================
def select_evenly_spaced_images(all_images, image_num):
    if len(all_images) <= image_num:
        return all_images

    indices = np.linspace(0, len(all_images) - 1, image_num, dtype=int)
    return [all_images[i] for i in indices]


def cleanup_realtime_outputs(folder):
    if not os.path.isdir(folder):
        return

    for fname in os.listdir(folder):
        lower = fname.lower()

        if lower.endswith(".png") or lower.endswith(".jpg") or lower.endswith(".csv"):
            try:
                os.remove(os.path.join(folder, fname))
            except Exception:
                pass


# ============================================================
# MAIN REAL-TIME PIPELINE
# ============================================================
def run_realtime_pipeline():
    maximize_console()
    start_time = time.time()

    print("=" * 70)
    print("REAL-TIME DAQ3 DEVICE IDENTIFICATION")
    print("=" * 70)
    print(f"Torch device: {TORCH_DEVICE}")
    print(f"Decision mode: {DECISION_MODE}")

    if not os.path.exists(MODEL_PATH):
        print(f"Model file not found:\n{MODEL_PATH}")
        return

    cleanup_realtime_outputs(REALTIME_FOLDER)

    ok = acquire_daq3_to_csv(
        output_csv=CSV_FILE_PATH,
        comport=DEFAULT_COM_PORT,
        gain_value=DAQ_GAIN_VALUE
    )

    if not ok:
        print("DAQ3 acquisition failed.")
        return

    try:
        mode_name, edge_th, confidence_threshold, min_voltage, max_voltage = auto_select_mode_from_csv(CSV_FILE_PATH)
    except Exception as e:
        print(f"Mode selection failed: {e}")
        return

    print("\n" + "=" * 70)
    print("SIGNAL ANALYSIS / AUTO MODE SELECTION")
    print("=" * 70)
    print(f"Min Voltage          : {min_voltage:.2f} mV")
    print(f"Max Voltage          : {max_voltage:.2f} mV")
    print(f"Selected Mode        : {mode_name}")
    print(f"Edge Threshold       : {edge_th:.2f} mV")
    print(f"Confidence Threshold : {confidence_threshold:.4f}")

    print("\nGenerating spectrograms...")

    global_counter = [1]

    total_saved = save_spectrograms(
        csv_file=CSV_FILE_PATH,
        time_column="Time (ns)",
        voltage_column="Voltage (mV)",
        output_dir_png=REALTIME_FOLDER,
        global_counter=global_counter,
        device=DEVICE_NAME_PREFIX,
        edge_th=edge_th
    )

    if total_saved <= 0:
        print("No spectrograms were generated.")
        return

    all_images = sorted([
        os.path.join(REALTIME_FOLDER, f)
        for f in os.listdir(REALTIME_FOLDER)
        if f.lower().endswith(".png")
    ])

    if len(all_images) == 0:
        print("No PNG spectrograms found.")
        return

    selected_images = select_evenly_spaced_images(all_images, IMAGE_NUM)

    print(f"Total PNG images found     : {len(all_images)}")
    print(f"Images selected for voting : {len(selected_images)}")

    print("\nLoading trained model...")
    model = load_trained_model(MODEL_PATH)

    print("\nRunning inference...")

    predictions = []
    vote_counter = Counter()
    confidence_by_class = defaultdict(list)

    for idx, img_path in enumerate(selected_images, 1):
        predicted_class, confidence, probs = predict_single_image(model, img_path, IMG_SIZE)

        predictions.append(predicted_class)
        vote_counter[predicted_class] += 1
        confidence_by_class[predicted_class].append(confidence)

        label = DEVICE_LABELS.get(predicted_class, f"Class {predicted_class}")

        print(
            f"Image {idx}/{len(selected_images)} | "
            f"{os.path.basename(img_path)} | "
            f"Predicted: {label} | "
            f"Confidence: {confidence * 100:.2f}%"
        )

    # ============================================================
    # DECISION LOGIC
    # ============================================================
    if len(predictions) == 0:
        identified_device = "No Signal Detected!"
        winning_avg_confidence = 0.0

    else:
        print("\nClass-wise average confidence:")

        avg_conf_by_class = {}

        for class_idx in range(NUM_CLASSES):
            if len(confidence_by_class[class_idx]) > 0:
                avg_conf = sum(confidence_by_class[class_idx]) / len(confidence_by_class[class_idx])
                avg_conf_by_class[class_idx] = avg_conf

                label = DEVICE_LABELS.get(class_idx, f"Class {class_idx}")

                print(
                    f"{label:<20} | "
                    f"Votes: {len(confidence_by_class[class_idx])} | "
                    f"Avg Conf: {avg_conf * 100:.2f}%"
                )

        if DECISION_MODE == "majority":
            final_prediction, vote_count = vote_counter.most_common(1)[0]
            winning_avg_confidence = avg_conf_by_class[final_prediction]
            identified_device = DEVICE_LABELS.get(final_prediction, "Unknown Class")

            print("\nDecision Rule: Majority Voting Only")
            print(f"Majority Votes: {vote_count}/{IMAGE_NUM}")

        elif DECISION_MODE == "threshold":
            final_prediction = max(avg_conf_by_class, key=avg_conf_by_class.get)
            winning_avg_confidence = avg_conf_by_class[final_prediction]

            print("\nDecision Rule: Threshold Based Only")

            if winning_avg_confidence >= confidence_threshold:
                identified_device = DEVICE_LABELS.get(final_prediction, "Unknown Class")
            else:
                identified_device = "UNAUTHORIZED DEVICE!"

        elif DECISION_MODE == "majority_threshold":
            final_prediction, vote_count = vote_counter.most_common(1)[0]
            winning_avg_confidence = avg_conf_by_class[final_prediction]

            min_votes_required = 4

            print("\nDecision Rule: Majority + Threshold")
            print(f"Majority Votes: {vote_count}/{IMAGE_NUM}")

            if vote_count >= min_votes_required and winning_avg_confidence >= confidence_threshold:
                identified_device = DEVICE_LABELS.get(final_prediction, "Unknown Class")
            else:
                identified_device = "UNAUTHORIZED DEVICE!"

        else:
            raise ValueError(f"Unknown DECISION_MODE: {DECISION_MODE}")

    elapsed_time = time.time() - start_time

    print("\n" + "=" * 70)
    print("FINAL RESULT")
    print("=" * 70)
    print(f"Identified Device           : {identified_device}")
    print(f"Winning Average Confidence : {winning_avg_confidence * 100:.2f}%")
    print(f"Elapsed Time               : {elapsed_time:.2f} seconds")
    print("=" * 70)

    if SHOW_POPUP:
        show_result_popup(identified_device, winning_avg_confidence, elapsed_time)

    del model
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("\nScript finished.")


if __name__ == "__main__":
    try:
        run_realtime_pipeline()
    except Exception as e:
        import traceback
        print("\nERROR OCCURRED:")
        print(str(e))
        traceback.print_exc()
        input("\nPress Enter to close...")