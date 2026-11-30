import matplotlib.pyplot as plt
import os
from matplotlib.patches import Patch

# natural runs from Feb 2026 used wrong natural variants; corrected reruns: Collabs/Hoffie/corrected (Nov 2026)
WRONG_NATURAL_HATCH = "//"
WRONG_NATURAL_LEGEND = Patch(facecolor="white", edgecolor="black", hatch=WRONG_NATURAL_HATCH, label="Natural (wrong variants)")


def plot_ubi1_optimization_results():
    values = [0.999738872051239, 0.9341765642166138, 0.9075618982315063, 0.8823096752166748,
              0.8231782913208008, 0.8051742315292358, 0.04912063106894493]
    runs = ["max\n(0.9997)", "max_nat\nwrong\n(0.9342)", "max_nat\ncorrected\n(0.9076)", "reference\n(0.8823)",
            "min_nat\ncorrected\n(0.8232)", "min_nat\nwrong\n(0.8052)", "min\n(0.0491)"]
    colors = ["green", "lightgreen", "lightgreen", "blue", "salmon", "salmon", "red"]
    hatches = ["", WRONG_NATURAL_HATCH, "", "", "", WRONG_NATURAL_HATCH, ""]
    plt.figure(figsize=(11, 6))
    plt.bar(runs, values, color=colors, hatch=hatches, edgecolor="black")
    plt.ylabel("Predicted Expression Level", fontsize=14)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    legend_elements = [Patch(facecolor='green', label='Maximization'),
                       Patch(facecolor='lightgreen', label='Maximization (natural)'),
                       Patch(facecolor='blue', label='Reference'),
                       Patch(facecolor='salmon', label='Minimization (natural)'),
                       Patch(facecolor='red', label='Minimization'),
                       WRONG_NATURAL_LEGEND]
    plt.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(1.01, 1), fontsize=12)
    plt.savefig(os.path.join(os.path.dirname(__file__), "data", "ubi", "optimization_results.png"), bbox_inches='tight')


def plot_ZmEXPA6_optimization_results():
    values = [0.13099, 0.21059811115264893, 0.25229, 0.99391]
    runs = ["reference\n(0.1310)", "max_nat\ncorrected\n(0.2106)", "max_nat\nwrong\n(0.2523)", "max\n(0.9939)"]
    colors = ["blue", "lightgreen", "lightgreen", "green"]
    hatches = ["", "", WRONG_NATURAL_HATCH, ""]
    plt.figure(figsize=(8, 6))
    plt.bar(runs, values, color=colors, hatch=hatches, edgecolor="black")
    plt.ylabel("Predicted Expression Level", fontsize=14)
    plt.title("Optimized Expression Levels for Zm00001eb002590\n(ZmEXPA6 target as optimized)", fontsize=16)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    legend_elements = [Patch(facecolor='green', label='Maximization'),
                       Patch(facecolor='lightgreen', label='Maximization (natural)'),
                       Patch(facecolor='blue', label='Reference'),
                       WRONG_NATURAL_LEGEND]
    plt.legend(handles=legend_elements, loc='upper left', fontsize=12)
    plt.savefig(os.path.join(os.path.dirname(__file__), "data", "zea", "ZmEXPA6_optimization_results.png"), bbox_inches='tight')


def plot_Zm00001eb002580_optimization_results():
    values = [0.8710849285125732, 0.9256043434143066]
    runs = ["reference\n(0.8711)", "max_nat\n(0.9256)"]
    colors = ["blue", "lightgreen"]
    plt.figure(figsize=(5, 6))
    plt.bar(runs, values, color=colors, edgecolor="black")
    plt.ylabel("Predicted Expression Level", fontsize=14)
    plt.title("Optimized Expression Levels for\nZm00001eb002580 (ZmEXPA6)", fontsize=16)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    legend_elements = [Patch(facecolor='lightgreen', label='Maximization (natural)'),
                       Patch(facecolor='blue', label='Reference')]
    plt.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(1.01, 1), fontsize=12)
    plt.savefig(os.path.join(os.path.dirname(__file__), "data", "zea", "Zm00001eb002580_optimization_results.png"), bbox_inches='tight')


if __name__ == "__main__":
    plot_ubi1_optimization_results()
    plot_ZmEXPA6_optimization_results()
    plot_Zm00001eb002580_optimization_results()
