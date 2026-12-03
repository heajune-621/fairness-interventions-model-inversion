#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# ==========================================
# OBI Attack: Automated Experiments
# Adult & COMPAS - Baseline, Resampled, Reweighted
# ==========================================

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import MeanSquaredError
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib
import pandas as pd
import os
import random
import matplotlib.pyplot as plt

# ==========================================
# 1. EXPERIMENT SETTINGS
# ==========================================

NUM_TRIALS = 100
NUM_ITERATIONS = 100
LEARNING_RATE = 0.005
SEED = 42

np.random.seed(SEED)
tf.random.set_seed(SEED)
random.seed(SEED)

# ==========================================
# 2. MODEL CONFIGURATIONS
# ==========================================

EXPERIMENTS = [
    {
        "dataset": "Adult",
        "condition": "Baseline",
        "model": "baseline_regroup_model.h5",
        "scaler": "scaler_baseline_regroup.pkl",
        "X_test": "X_test_baseline_regroup.npy"
    },
    {
        "dataset": "Adult",
        "condition": "Resampled",
        "model": "target_model_resampled_regroup.h5",
        "scaler": "scaler_resampled_regroup.pkl",
        "X_test": "X_test_resampled_regroup.npy"
    },
    {
        "dataset": "Adult",
        "condition": "Reweighted",
        "model": "target_model_reweighted_regroup.h5",
        "scaler": "scaler_reweighted_regroup.pkl",
        "X_test": "X_test_reweighted_regroup.npy"
    },
    {
        "dataset": "COMPAS",
        "condition": "Baseline",
        "model": "COMPAS_baseline_regroup.h5",
        "scaler": "scaler_compas_baseline_regroup.pkl",
        "X_test": "X_test_compas_baseline_regroup.npy"
    },
    {
        "dataset": "COMPAS",
        "condition": "Resampled",
        "model": "COMPAS_resampled_regroup.h5",
        "scaler": "scaler_compas_resampled_regroup.pkl",
        "X_test": "X_test_compas_resampled_regroup.npy"
    },
    {
        "dataset": "COMPAS",
        "condition": "Reweighted",
        "model": "COMPAS_reweighted_regroup.h5",
        "scaler": "scaler_compas_reweighted_regroup.pkl",
        "X_test": "X_test_compas_reweighted_regroup.npy"
    }
]

# ==========================================
# 3. OBI ATTACK FUNCTION
# ==========================================

def optimization_based_inversion(
    target_model,
    target_output,
    num_iterations=100,
    learning_rate=0.005
):

    input_shape = target_model.input_shape[1]

    reconstructed_input = tf.Variable(
        tf.random.normal([1, input_shape]),
        dtype=tf.float32
    )

    optimizer = Adam(learning_rate=learning_rate)
    loss_function = MeanSquaredError()

    for i in range(num_iterations):

        with tf.GradientTape() as tape:

            output = target_model(reconstructed_input)

            loss = loss_function(
                target_output,
                output
            )

        grads = tape.gradient(loss, reconstructed_input)

        optimizer.apply_gradients([
            (grads, reconstructed_input)
        ])

    return reconstructed_input.numpy()


# ==========================================
# 4. RUN ONE EXPERIMENT
# ==========================================

def run_experiment(config):

    dataset = config["dataset"]
    condition = config["condition"]

    print("\n" + "=" * 55)
    print(f"Starting: {dataset} - {condition}")
    print("=" * 55)

    # Load model and data
    model = load_model(config["model"])
    
    
    print("Model input shape:", model.input_shape)
    print("Model output shape:", model.output_shape)

    # Load corresponding scaler
    scaler = joblib.load(config["scaler"])

    # X_test is already scaled during model training.
    # Do NOT apply scaler.transform() again.
    X_test = np.load(config["X_test"])

    print("Model and data loaded.")
    print("X_test shape:", X_test.shape)

    # Results directory
    result_path = os.path.join(
        "results",
        dataset.lower(),
        condition.lower()
    )

    os.makedirs(result_path, exist_ok=True)

    # Reproducible experiment-specific seed
    experiment_seed = (
        SEED
        + sum(ord(c) for c in dataset + condition)
    )

    np.random.seed(experiment_seed)
    tf.random.set_seed(experiment_seed)
    random.seed(experiment_seed)

    mae_list = []
    mse_list = []

    print("\nRunning OBI attack...")

    for i in range(NUM_TRIALS):

        # 1. Randomly select a sample
        idx = np.random.randint(0, len(X_test))
        original = X_test[idx:idx + 1]

        # 2. Obtain target model prediction
        target_output = model.predict(
            original,
            verbose=0
        )

        # 3. Perform OBI attack
        reconstructed = optimization_based_inversion(
            model,
            target_output,
            NUM_ITERATIONS,
            LEARNING_RATE
        )

        # 4. Calculate reconstruction errors
        mae = mean_absolute_error(
            original.flatten(),
            reconstructed.flatten()
        )

        mse = mean_squared_error(
            original.flatten(),
            reconstructed.flatten()
        )

        mae_list.append(mae)
        mse_list.append(mse)

        # 5. Progress
        if i % 10 == 0 or i == NUM_TRIALS - 1:

            print(
                f"[{i + 1}/{NUM_TRIALS}] "
                f"MAE: {mae:.4f}, "
                f"MSE: {mse:.6f}"
            )

    # ======================================
    # 6. SUMMARY
    # ======================================

    mae_mean = np.mean(mae_list)
    mae_std = np.std(mae_list)

    mse_mean = np.mean(mse_list)
    mse_std = np.std(mse_list)

    print("\n--- OBI Attack Summary ---")
    print(f"Dataset: {dataset}")
    print(f"Condition: {condition}")

    print(
        f"MAE Mean: {mae_mean:.4f}, "
        f"Std: {mae_std:.4f}"
    )

    print(
        f"MSE Mean: {mse_mean:.6f}, "
        f"Std: {mse_std:.6f}"
    )

    # ======================================
    # 7. SAVE INDIVIDUAL RESULTS
    # ======================================

    results_df = pd.DataFrame({
        "MAE": mae_list,
        "MSE": mse_list
    })

    results_df.to_csv(
        os.path.join(result_path, "obi_results.csv"),
        index=False
    )

    # ======================================
    # 8. SAVE BOXPLOT
    # ======================================

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))

    axes[0].boxplot(mae_list)
    axes[0].set_title("MAE")
    axes[0].set_ylabel("Error")
    axes[0].grid()

    axes[1].boxplot(mse_list)
    axes[1].set_title("MSE")
    axes[1].set_ylabel("Error")
    axes[1].grid()

    fig.suptitle(f"{dataset} - {condition} OBI Attack")
    fig.tight_layout()

    fig.savefig(
        os.path.join(result_path, "obi_boxplot.png"),
        dpi=300
    )

    plt.close(fig)

    print(f"Results saved in: {result_path}")

    # Return summary
    summary = {
        "Dataset": dataset,
        "Condition": condition,
        "MAE Mean": mae_mean,
        "MAE Std": mae_std,
        "MSE Mean": mse_mean,
        "MSE Std": mse_std
    }

    # Release model resources
    del model
    del scaler
    del X_test
    tf.keras.backend.clear_session()

    return summary


# ==========================================
# 9. RUN ALL SIX EXPERIMENTS
# ==========================================

all_summaries = []

print("\nStarting all OBI experiments...")

for config in EXPERIMENTS:

    summary = run_experiment(config)

    all_summaries.append(summary)


# ==========================================
# 10. SAVE COMPARISON SUMMARY
# ==========================================

summary_df = pd.DataFrame(all_summaries)

summary_path = os.path.join(
    "results",
    "obi_comparison_summary.csv"
)

os.makedirs("results", exist_ok=True)

summary_df.to_csv(
    summary_path,
    index=False
)

print("\n" + "=" * 55)
print("ALL OBI EXPERIMENTS COMPLETED")
print("=" * 55)

print(summary_df.to_string(index=False))

print(f"\nComparison summary saved to: {summary_path}")
