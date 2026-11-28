import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

# Cấu hình font chữ size 11 và kiểu Serif đồng bộ với LaTeX
plt.rcParams.update({
    'font.size': 11,
    'font.family': 'serif',
    'axes.linewidth': 0.8,
})

# Dữ liệu cho 3 đồ thị: (vector nét liền, vector nét đứt, điểm bắt đầu của nét đứt)
# Với 2 đồ thị đầu, nét đứt nối tiếp từ đầu mũi tên nét liền để không bị đè nét
plots_data = [
    ((1, 1), (5, 5), (1, 1)),    # Đồ thị 1
    ((2, 2), (10, 10), (2, 2)),  # Đồ thị 2
    ((2, 1), (9, 7), (0, 0)),    # Đồ thị 3
]

fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.5))

for ax, (v_solid, v_dashed, dashed_start) in zip(axes, plots_data):
    # Thiết lập giới hạn trục và tỉ lệ 1:1
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.set_aspect('equal', adjustable='box')

    # Ẩn khung trên và khung phải
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Chia vạch chính (2) và vạch phụ (0.5), hướng vào trong
    ax.xaxis.set_minor_locator(MultipleLocator(0.5))
    ax.yaxis.set_minor_locator(MultipleLocator(0.5))
    ax.set_xticks([2, 4, 6, 8, 10])
    ax.set_yticks([2, 4, 6, 8, 10])
    ax.text(-0.12, -0.12, '0', ha='right', va='top')
    ax.tick_params(which='major', direction='in', length=4)
    ax.tick_params(which='minor', direction='in', length=2)

    # Vẽ vector nét liền
    ax.annotate(
        '', xy=v_solid, xytext=(0, 0),
        arrowprops=dict(
            arrowstyle='-|>,head_length=0.6,head_width=0.25',
            color='black', lw=1.0, shrinkA=0, shrinkB=0
        )
    )

    # Vẽ vector nét đứt
    ax.annotate(
        '', xy=v_dashed, xytext=dashed_start,
        arrowprops=dict(
            arrowstyle='-|>,head_length=0.6,head_width=0.25',
            color='black', lw=1.0, linestyle=(0, (4, 3)), shrinkA=0, shrinkB=0
        )
    )

plt.tight_layout(w_pad=2.5)

# Xuất file PDF (vector, khuyên dùng cho LaTeX) và PNG (xem nhanh)
plt.savefig('fig_2.4.pdf', bbox_inches='tight')