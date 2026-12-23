import matplotlib.pyplot as plt
import matplotlib.patches as patches

def draw_box(ax, x, y, w, h, text, fontsize=9, lw=1.2, linestyle="-", facecolor="white"):
    rect = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        linewidth=lw, edgecolor="black", facecolor=facecolor, linestyle=linestyle
    )
    ax.add_patch(rect)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, family="serif", color="black")

def draw_arrow(ax, x1, y1, x2, y2, label="", lx=None, ly=None, fontsize=8.5):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>", color="black", lw=1.1, mutation_scale=11)
    )
    if label:
        tx = (x1 + x2) / 2 if lx is None else lx
        ty = (y1 + y2) / 2 + 0.16 if ly is None else ly
        ax.text(tx, ty, label, ha="center", va="center", fontsize=fontsize, family="serif")

fig, ax = plt.subplots(figsize=(7.4, 3.0), dpi=300)
ax.set_xlim(0, 10.6)
ax.set_ylim(0, 4.3)
ax.axis("off")

# Dashed environment boundary
env_box = patches.Rectangle(
    (5.15, 0.35), 5.2, 3.65,
    linewidth=1.0, edgecolor="black", facecolor="#f7f7f7", linestyle="--"
)
ax.add_patch(env_box)
ax.text(7.75, 3.82, "IBVSEnv Simulator (50 Hz)", ha="center", va="center",
        fontsize=8.5, family="serif", style="italic")

# Top row: Controller (diperlebar) -> Saturation -> SE(3) Kinematics
ctrl_x, ctrl_w = 1.25, 2.85
ctrl_cx = ctrl_x + ctrl_w / 2
draw_box(ax, ctrl_x, 2.35, ctrl_w, 1.1, "IBVS Controller\n(Classical / EKF / Neural)\n" + r"$v_c = \pi(\tilde{s}, s^*, \hat{Z})$", fontsize=8.2)
draw_box(ax, 5.4, 2.5, 1.7, 0.8, "Velocity\nSaturation\n" + r"$(v_{\max}, \omega_{\max})$", fontsize=8.2)
draw_box(ax, 7.85, 2.4, 2.25, 1.0, r"$SE(3)$ Kinematics" + "\nRK4 + SO(3) Proj.\n" + r"$(R_{wc}, t_{wc})$", fontsize=8.5)

# Bottom row: Pinhole Projection & Perturbations
draw_box(ax, 7.85, 0.65, 2.25, 1.0, "Pinhole Projection\n4 Planar Corners\n" + r"$s_{\mathrm{px}}, Z_i$", fontsize=8.5)
draw_box(ax, 5.4, 0.65, 1.7, 1.0, "Perturbations\n" + r"$\tilde{s}_{\mathrm{px}} = s_{\mathrm{px}} + \eta$" + "\n" + r"$\hat{Z}_i = \alpha Z_i$", fontsize=8.2)

# Desired feature input
draw_arrow(ax, 0.2, 2.9, ctrl_x, 2.9, label=r"$s^*$", lx=0.72, ly=3.12)

# Controller -> Saturation -> Kinematics
draw_arrow(ax, ctrl_x + ctrl_w, 2.9, 5.4, 2.9, label=r"$v_c$", lx=4.75, ly=3.12)
draw_arrow(ax, 7.1, 2.9, 7.85, 2.9, label=r"$v_{\mathrm{app}}$", lx=7.48, ly=3.15)

# Kinematics -> Pinhole Projection
draw_arrow(ax, 8.975, 2.4, 8.975, 1.65, label=r"$(R_{wc}, t_{wc})$", lx=9.68, ly=2.02)

# Pinhole -> Perturbations
draw_arrow(ax, 7.85, 1.15, 7.1, 1.15, label=r"$s, Z$", lx=7.48, ly=1.35)

# Feedback loop: Perturbations -> Controller
ax.plot([5.4, ctrl_cx, ctrl_cx], [1.15, 1.15, 2.35], color="black", lw=1.1)
ax.annotate("", xy=(ctrl_cx, 2.35), xytext=(ctrl_cx, 2.15),
            arrowprops=dict(arrowstyle="-|>", color="black", lw=1.1, mutation_scale=11))
ax.text((5.4 + ctrl_cx) / 2, 1.35, r"$\tilde{s}, \hat{Z}$ (Feedback)", ha="center", va="center",
        fontsize=8.5, family="serif")

# Evaluation tap-off
ax.plot([8.975, 8.975], [0.65, 0.15], color="black", lw=1.0, linestyle=":")
ax.text(8.975, 0.03, r"Ground-Truth Evaluation ($s_{\mathrm{px}}, Z_i \rightarrow$ RMSE, FoV, Collision)",
        ha="center", va="center", fontsize=7.8, family="serif")

plt.tight_layout(pad=0.2)
plt.savefig("results/system_block_diagram.png", dpi=300, bbox_inches="tight")
print("Saved: results/system_block_diagram.png")