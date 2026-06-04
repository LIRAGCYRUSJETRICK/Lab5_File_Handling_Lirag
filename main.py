def analyze_data(df: pd.DataFrame) -> dict:
    """
    Computes all required statistics using NumPy.
    Returns a dictionary of results for use in the paper.
    """

    # The four wearable sensors we want to study
    sensor_cols = [
        "sensor_1_temp_C", "sensor_2_temp_C",
        "sensor_3_temp_C", "sensor_4_temp_C"
    ]

    print("\n" + "="*60)
    print("  STATISTICAL ANALYSIS RESULTS")
    print("="*60)

    results = {}

    for col in sensor_cols:
        data = df[col].dropna().values   # convert column to a NumPy array

        mean   = np.mean(data)
        median = np.median(data)
        std    = np.std(data)
        var    = np.var(data)
        skew   = stats.skew(data)

        results[col] = {
            "mean": mean, "median": median,
            "std": std,   "var": var, "skew": skew
        }

        print(f"\n  [{col}]")
        print(f"    Mean     : {mean:.4f} °C")
        print(f"    Median   : {median:.4f} °C")
        print(f"    Std Dev  : {std:.4f} °C")
        print(f"    Variance : {var:.4f}")
        print(f"    Skewness : {skew:.4f}  {'(approx. normal)' if abs(skew) < 0.5 else '(skewed)'}")

    # ── Outlier detection (IQR method) ────────────────────────
    print("\n  [Outlier Detection — True Body Temp]")
    body = df["true_body_temp_C"].values
    Q1, Q3 = np.percentile(body, 25), np.percentile(body, 75)
    IQR    = Q3 - Q1
    lower  = Q1 - 1.5 * IQR
    upper  = Q3 + 1.5 * IQR
    outliers = body[(body < lower) | (body > upper)]
    print(f"    IQR range : [{lower:.2f}, {upper:.2f}] °C")
    print(f"    Outliers  : {len(outliers)} readings")

    # ── Correlation: each sensor vs true body temp ────────────
    print("\n  [Correlation — Each Sensor vs True Body Temp]")
    true_temp = df["true_body_temp_C"].values
    for col in sensor_cols:
        r, p = stats.pearsonr(df[col].values, true_temp)
        strength = "strong" if abs(r) > 0.7 else "moderate" if abs(r) > 0.4 else "weak"
        direction = "positive" if r > 0 else "negative"
        print(f"    {col}: r = {r:.4f}  ({strength} {direction} correlation, p = {p:.4e})")

    # ── Comparative Analysis: High vs Low Movement ────────────
    print("\n  [Comparative Analysis — Movement Level]")
    low_move  = df[df["movement_level"] <= 1]["true_body_temp_C"].values
    high_move = df[df["movement_level"] >= 2]["true_body_temp_C"].values
    print(f"    Low movement  mean body temp : {np.mean(low_move):.4f} °C  (n={len(low_move)})")
    print(f"    High movement mean body temp : {np.mean(high_move):.4f} °C  (n={len(high_move)})")

    print("="*60)
    return results


# ==============================================================
# STEP 5 ── STATIC VISUALIZATIONS  (minimum 3 required)
#   Graph 1: Histogram  — distribution of sensor_1 readings
#   Graph 2: Boxplot    — spread of all 4 sensors
#   Graph 3: Scatter    — sensor_1 vs true body temp
#   Graph 4: Heatmap    — correlation matrix
# ==============================================================

def plot_static(df: pd.DataFrame):
    """Creates and saves the 3+ required static graphs."""

    sensor_cols = [
        "sensor_1_temp_C", "sensor_2_temp_C",
        "sensor_3_temp_C", "sensor_4_temp_C"
    ]

    # ── Graph 1: Histogram ────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(df["sensor_1_temp_C"], bins=30, color="#2196F3", edgecolor="white")
    ax.set_title("Distribution of Sensor 1 Temperature Readings\n(July 1, 2025)", fontsize=13)
    ax.set_xlabel("Temperature (°C)")
    ax.set_ylabel("Frequency")
    ax.axvline(df["sensor_1_temp_C"].mean(), color="red",    linestyle="--", label="Mean")
    ax.axvline(df["sensor_1_temp_C"].median(), color="orange", linestyle="--", label="Median")
    ax.legend()
    plt.tight_layout()
    plt.savefig("outputs/static_histogram.png", dpi=150)
    plt.close()
    print("[✔] Saved  →  outputs/static_histogram.png")

    # ── Graph 2: Boxplot ──────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5))
    data_to_plot = [df[col].values for col in sensor_cols]
    bp = ax.boxplot(data_to_plot, patch_artist=True,
                    labels=["Sensor 1", "Sensor 2", "Sensor 3", "Sensor 4"])
    colors = ["#E91E63", "#9C27B0", "#FF9800", "#4CAF50"]
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax.set_title("Temperature Spread Across All 4 Wearable Sensors\n(July 1, 2025)", fontsize=13)
    ax.set_ylabel("Temperature (°C)")
    plt.tight_layout()
    plt.savefig("outputs/static_boxplot.png", dpi=150)
    plt.close()
    print("[✔] Saved  →  outputs/static_boxplot.png")

    # ── Graph 3: Scatter — Sensor 1 vs True Body Temp ────────
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(df["sensor_1_temp_C"], df["true_body_temp_C"],
               alpha=0.4, color="#00BCD4", edgecolors="none", s=15)
    # Trend line
    m, b = np.polyfit(df["sensor_1_temp_C"], df["true_body_temp_C"], 1)
    x_line = np.linspace(df["sensor_1_temp_C"].min(), df["sensor_1_temp_C"].max(), 100)
    ax.plot(x_line, m * x_line + b, color="red", linewidth=2, label=f"Trend: y={m:.2f}x+{b:.2f}")
    ax.set_title("Sensor 1 Reading vs True Body Temperature\n(July 1, 2025)", fontsize=13)
    ax.set_xlabel("Sensor 1 Temperature (°C)")
    ax.set_ylabel("True Body Temperature (°C)")
    ax.legend()
    plt.tight_layout()
    plt.savefig("outputs/static_scatter.png", dpi=150)
    plt.close()
    print("[✔] Saved  →  outputs/static_scatter.png")