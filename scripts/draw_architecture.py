"""Sơ đồ kiến trúc và luồng SlaTriage — PNG cho bài và README."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUTS = [
    ROOT / "reports" / "figures",
    ROOT.parent / "Report_Quản_trị_An_Ninh_Mạng" / "Hinhve",
]

INK = "#1e293b"
MUTED = "#475569"
LINE = "#334155"
PAPER = "#f8fafc"


def _font() -> str:
    from matplotlib import font_manager

    for name in ("Segoe UI", "Arial", "DejaVu Sans"):
        try:
            font_manager.findfont(name, fallback_to_default=False)
            return name
        except ValueError:
            continue
    return "DejaVu Sans"


def _setup(w: float, h: float):
    plt.rcParams.update(
        {
            "font.family": _font(),
            "font.size": 10,
            "figure.dpi": 160,
            "savefig.dpi": 160,
            "savefig.bbox": "tight",
            "savefig.facecolor": "white",
        }
    )
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    return fig, ax


def box(ax, x, y, w, h, text, fc, ec, tc=INK, fs=9.5, weight="regular", lw=1.15):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.25,rounding_size=0.8",
            facecolor=fc,
            edgecolor=ec,
            linewidth=lw,
            mutation_aspect=0.6,
        )
    )
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fs,
        color=tc,
        fontweight=weight,
        linespacing=1.28,
        zorder=3,
    )


def arrow(ax, x1, y1, x2, y2, color=LINE, ls="-"):
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>",
            mutation_scale=11,
            linewidth=1.15,
            color=color,
            linestyle=ls,
            shrinkA=0,
            shrinkB=0,
            zorder=2,
        )
    )


def tag(ax, x, y, text):
    ax.text(
        x,
        y,
        text,
        ha="center",
        va="center",
        fontsize=7.4,
        color=MUTED,
        bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "none"},
        zorder=4,
    )


def save(fig, name: str) -> None:
    for folder in OUTS:
        folder.mkdir(parents=True, exist_ok=True)
        fig.savefig(folder / name)
    plt.close(fig)


def architecture_overview() -> None:
    fig, ax = _setup(13.8, 9.6)

    ax.text(50, 98.2, "Kiến trúc SlaTriage", ha="center", va="center", fontsize=16, color=INK, fontweight="semibold")
    ax.text(
        50,
        95.2,
        "Qwen2.5-Coder-7B-Instruct  ·  4-bit NF4  ·  một process, đổi adapter  ·  nhiệt độ 0",
        ha="center",
        va="center",
        fontsize=9,
        color=MUTED,
    )

    # Nguồn mã → Slither
    box(ax, 2, 83.4, 22, 7.2, "Hợp đồng .sol\nSmartBugs Curated", "#eff6ff", "#2563eb", fs=9)
    box(ax, 2, 73.0, 22, 7.2, "SolidiFI\ntập học phụ, không vào F1", "#fff7ed", "#c2410c", fs=8.6)
    box(ax, 28, 73.0, 16, 17.6, "Slither\nphân tích\ntĩnh", "#ecfeff", "#0e7490", fs=9.5, weight="medium")
    arrow(ax, 24, 87.0, 28, 87.0, "#2563eb")
    arrow(ax, 24, 76.6, 28, 76.6, "#c2410c")

    box(ax, 48, 76.6, 18, 10.4, "JSON alert\ndetector · file\ndòng · mô tả", "#f8fafc", "#64748b", fs=8.8)
    box(
        ax,
        70,
        76.6,
        27,
        10.4,
        "assign_family()\ndetectors_map.yaml · 1 alert = 1 họ\nngoài R/A/C: O hoặc ABSENT",
        "#f5f3ff",
        "#6d28d9",
        fs=8.2,
        weight="medium",
    )
    arrow(ax, 44, 81.8, 48, 81.8)
    arrow(ax, 66, 81.8, 70, 81.8)

    # Họ — mỗi họ một mũi tên từ assign_family
    families = [
        (38, "R  ·  reentrancy\nGọi ngoài / ether\ntrước cập nhật state", "#dbeafe", "#1d4ed8"),
        (59, "A  ·  access control\ntx.origin, quyền gọi\ngửi ether kiểm sai", "#ccfbf1", "#0f766e"),
        (80, "C  ·  unchecked call\nBỏ qua giá trị trả về\ndelegatecall nguy hiểm", "#ffedd5", "#c2410c"),
    ]
    for x, text, fc, ec in families:
        box(ax, x, 58.6, 17, 10.2, text, fc, ec, fs=7.7)
    arrow(ax, 83.5, 76.6, 46.5, 68.8, "#1d4ed8")
    arrow(ax, 83.5, 76.6, 67.5, 68.8, "#0f766e")
    arrow(ax, 83.5, 76.6, 88.5, 68.8, "#c2410c")

    # Nhãn người → khớp → SFT
    box(ax, 2, 58.6, 22, 10.2, "Nhãn người\nvulnerabilities.json", "#f0fdf4", "#15803d", fs=8.8)
    box(ax, 2, 40.2, 22, 11.2, "Khớp nhãn\ncùng họ · cửa sổ 5 dòng\nkeep · drop · unknown", "#fffbeb", "#b45309", fs=8)
    arrow(ax, 13, 58.6, 13, 51.4, "#15803d")

    # Hội đồng
    ax.add_patch(
        FancyBboxPatch(
            (36, 18.5),
            61,
            36.2,
            boxstyle="round,pad=0.25,rounding_size=0.9",
            facecolor="#f8fafc",
            edgecolor="#1e3a5f",
            linewidth=1.3,
            mutation_aspect=0.35,
        )
    )
    ax.text(38.2, 52.2, "Hội đồng", fontsize=8, color="#1e3a5f", fontweight="semibold")

    loras = [
        (38, "LoRA-R\nchỉ alert họ R\nr = 16", "#dbeafe", "#1d4ed8"),
        (59, "LoRA-A\nchỉ alert họ A\nr = 16", "#ccfbf1", "#0f766e"),
        (80, "LoRA-C\nchỉ alert họ C\nr = 16", "#ffedd5", "#c2410c"),
    ]
    for x, text, fc, ec in loras:
        box(ax, x, 40.2, 17, 11.2, text, fc, ec, fs=8)
    arrow(ax, 46.5, 58.6, 46.5, 51.4, "#1d4ed8")
    arrow(ax, 67.5, 58.6, 67.5, 51.4, "#0f766e")
    arrow(ax, 88.5, 58.6, 88.5, 51.4, "#c2410c")

    box(ax, 48, 22.2, 36, 11.2, "Judge  ·  LoRA-J\nchỉ giữ alert chuyên gia đã keep\ncấm invent  ·  r = 16", "#fae8ff", "#7e22ce", fs=8.4, weight="medium")
    arrow(ax, 46.5, 40.2, 56, 33.4, "#7e22ce")
    arrow(ax, 67.5, 40.2, 66, 33.4, "#7e22ce")
    arrow(ax, 88.5, 40.2, 78, 33.4, "#7e22ce")

    arrow(ax, 24, 45.8, 36, 45.8, "#b45309", ls=(0, (3, 2)))
    tag(ax, 30, 47.6, "SFT")

    box(ax, 48, 5.2, 36, 8.2, "Quyết định cuối\nkeep  |  drop     ·     invented_count", "#f0fdf4", "#15803d", fs=9, weight="medium")
    arrow(ax, 66, 22.2, 66, 13.4, "#15803d")

    save(fig, "fig19_kien_truc.png")


def architecture_council() -> None:
    fig, ax = _setup(13.6, 7.6)
    ax.text(50, 96.4, "Kiến trúc suy luận hội đồng", ha="center", fontsize=16, color=INK, fontweight="semibold")
    ax.text(
        50,
        91.8,
        "Một HFModelPool tải backbone một lần, gắn rồi tháo từng adapter",
        ha="center",
        fontsize=9.5,
        color=MUTED,
    )

    # Left column: routed alerts
    ax.text(16, 85.5, "Alert đã xếp họ", ha="center", fontsize=8.5, color=MUTED, fontweight="semibold")
    box(ax, 3.5, 70, 25, 11, "Alert họ R\nreentrancy-* · eth-send", "#dbeafe", "#1d4ed8", fs=9.2)
    box(ax, 3.5, 54.5, 25, 11, "Alert họ A\ntx-origin · suicidal · send-eth", "#ccfbf1", "#0f766e", fs=9.2)
    box(ax, 3.5, 39, 25, 11, "Alert họ C\nunchecked-* · delegatecall", "#ffedd5", "#c2410c", fs=9.2)

    # Backbone
    ax.add_patch(
        FancyBboxPatch(
            (36, 28),
            28,
            58,
            boxstyle="round,pad=0.25,rounding_size=1.1",
            facecolor="#0f2744",
            edgecolor="#0f2744",
            linewidth=0,
            mutation_aspect=0.4,
        )
    )
    ax.text(50, 80.5, "Backbone đóng băng", ha="center", color="#93c5fd", fontsize=8.4, fontweight="semibold")
    ax.text(50, 75.6, "Qwen2.5-Coder-7B", ha="center", color="white", fontsize=12, fontweight="semibold")
    ax.text(50, 71.2, "Instruct  ·  4-bit NF4", ha="center", color="#cbd5e1", fontsize=8.6)
    box(ax, 39.2, 58.2, 21.6, 9.2, "gắn LoRA-R  →  JSON\nkeep | drop  →  tháo", "#1e3a5f", "#60a5fa", tc="#e2e8f0", fs=8.6)
    box(ax, 39.2, 46.2, 21.6, 9.2, "gắn LoRA-A  →  JSON\nkeep | drop  →  tháo", "#1e3a5f", "#5eead4", tc="#e2e8f0", fs=8.6)
    box(ax, 39.2, 34.2, 21.6, 9.2, "gắn LoRA-C  →  JSON\nkeep | drop  →  tháo", "#1e3a5f", "#fdba74", tc="#e2e8f0", fs=8.6)
    ax.text(50, 31.2, "nhiệt độ 0  ·  một GPU", ha="center", color="#94a3b8", fontsize=8)

    arrow(ax, 28.5, 75.5, 36, 75.5, "#1d4ed8")
    arrow(ax, 28.5, 60, 36, 60, "#0f766e")
    arrow(ax, 28.5, 44.5, 36, 44.5, "#c2410c")

    # Judge
    box(
        ax,
        70,
        48,
        26.5,
        28,
        "Judge  ·  LoRA-J\n\nĐầu vào: quyết định\nchuyên gia + tối đa\n4 dòng nguồn\n\nChỉ giữ alert đã keep\nCấm invent detector\nhoặc số dòng mới",
        "#fae8ff",
        "#7e22ce",
        fs=9,
    )
    arrow(ax, 64, 62, 70, 62, "#7e22ce")

    box(ax, 70, 28, 26.5, 14.5, "Đầu ra cuối\nfindings: keep\ninvented_count", "#f0fdf4", "#15803d", fs=10, weight="medium")
    arrow(ax, 83.2, 48, 83.2, 42.6, "#15803d")

    ax.text(
        50,
        16.5,
        "Chuyên gia chỉ thấy alert đúng họ.  Judge không được thêm finding ngoài tập keep của chuyên gia.",
        ha="center",
        fontsize=9,
        color=MUTED,
    )
    ax.text(
        50,
        11.2,
        "Prompt vượt cửa sổ thì cắt từ bên trái.  JSON hỏng đếm riêng parse_fail, không giấu thành drop.",
        ha="center",
        fontsize=9,
        color=MUTED,
    )
    ax.text(
        50,
        5.2,
        "Alert gold không có dự đoán bị tính là drop (n_missing).  F1 chính: 34 file hold-out, 108 alert keep/drop.",
        ha="center",
        fontsize=9,
        color=INK,
    )
    save(fig, "fig20_kien_truc_suy_luan.png")


def system_flow() -> None:
    fig, ax = _setup(13.6, 8.4)
    ax.text(50, 96.8, "Luồng hệ thống SlaTriage", ha="center", fontsize=16, color=INK, fontweight="semibold")
    ax.text(50, 92.6, "Nhánh học và nhánh suy luận tách file hold-out trước khi SFT", ha="center", fontsize=9.5, color=MUTED)

    steps = [
        (2.2, ".sol", "#eff6ff", "#2563eb"),
        (21.6, "Slither\nJSON", "#ecfeff", "#0e7490"),
        (41, "Chuẩn hóa\nalert", "#f8fafc", "#64748b"),
        (60.4, "Xếp họ\nR / A / C", "#f5f3ff", "#6d28d9"),
        (79.8, "Khớp nhãn\ncửa sổ 5 dòng", "#f0fdf4", "#15803d"),
    ]
    for i, (x, text, fc, ec) in enumerate(steps):
        box(ax, x, 78.5, 17.2, 10.2, text, fc, ec, fs=9.2, weight="medium")
        if i:
            arrow(ax, x - 2.2, 83.6, x, 83.6)

    box(ax, 28, 64.2, 44, 8.6, "keep   ·   drop   ·   unknown\nunknown không học, không tính F1", "#fffbeb", "#b45309", fs=10, weight="medium")
    arrow(ax, 88.4, 78.5, 50, 72.9)

    # Split
    ax.annotate(
        "",
        xy=(22, 58.6),
        xytext=(50, 64.2),
        arrowprops=dict(arrowstyle="-|>", color=LINE, lw=1.15),
    )
    ax.annotate(
        "",
        xy=(78, 58.6),
        xytext=(50, 64.2),
        arrowprops=dict(arrowstyle="-|>", color=LINE, lw=1.15),
    )

    # Train lane
    ax.add_patch(
        FancyBboxPatch(
            (3, 6.5),
            44,
            51.5,
            boxstyle="round,pad=0.2,rounding_size=0.9",
            facecolor="#f8fafc",
            edgecolor="#cbd5e1",
            linewidth=1,
            mutation_aspect=0.3,
        )
    )
    ax.text(25, 54.6, "Học  ·  loại 34 file hold-out", ha="center", fontsize=10, color="#1e3a5f", fontweight="semibold")
    train = [
        (46.2, "SFT chuyên gia R, A, C\nCurated còn lại + SolidiFI phụ"),
        (35.4, "SFT Judge\nchuyên gia giả lập, lật 10%\nđích: keep, invented_count = 0"),
        (22.6, "QLoRA tuần tự R → A → C → J\nr = 16, α = 32, AMP tắt, GPU T4"),
        (11.6, "adapter_config.json\n+ train_meta.json\n--resume bỏ vai đã xong"),
    ]
    for y, text in train:
        box(ax, 6.2, y, 37.6, 8.6, text, "white", "#94a3b8", fs=8.7)
    arrow(ax, 25, 46.2, 25, 44.1)
    arrow(ax, 25, 35.4, 25, 31.3)
    arrow(ax, 25, 22.6, 25, 20.3)

    # Infer lane
    ax.add_patch(
        FancyBboxPatch(
            (53, 6.5),
            44,
            51.5,
            boxstyle="round,pad=0.2,rounding_size=0.9",
            facecolor="#f8fafc",
            edgecolor="#cbd5e1",
            linewidth=1,
            mutation_aspect=0.3,
        )
    )
    ax.text(75, 54.6, "Suy luận  ·  cấu hình E", ha="center", fontsize=10, color="#1e3a5f", fontweight="semibold")
    infer = [
        (46.2, "112 file Curated\nalert trong thang R / A / C"),
        (35.4, "Chuyên gia đúng họ\nJSON keep hoặc drop"),
        (22.6, "Judge đã học\nchỉ giữ keep của chuyên gia"),
        (11.6, "score_aligned trên hold-out\nF1 · invent · parse_fail · CI 95%"),
    ]
    colors = [("#eff6ff", "#2563eb"), ("#dbeafe", "#1d4ed8"), ("#fae8ff", "#7e22ce"), ("#f0fdf4", "#15803d")]
    for (y, text), (fc, ec) in zip(infer, colors):
        box(ax, 56.2, y, 37.6, 8.6, text, fc, ec, fs=8.7)
    arrow(ax, 75, 46.2, 75, 44.1)
    arrow(ax, 75, 35.4, 75, 31.3)
    arrow(ax, 75, 22.6, 75, 20.3)

    save(fig, "fig21_luong_he_thong.png")


def architecture_extensible() -> None:
    """Cùng bố cục fig19, họ R/A/C viết thành x1, x2, x3, …, xn."""
    fig, ax = _setup(13.8, 9.6)

    ax.text(50, 98.2, "Kiến trúc SlaTriage", ha="center", va="center", fontsize=16, color=INK, fontweight="semibold")
    ax.text(
        50,
        95.2,
        "Mỗi họ xi một adapter LoRA-xi  ·  cùng một Qwen 7B  ·  mở thêm họ là thêm xn",
        ha="center",
        va="center",
        fontsize=9,
        color=MUTED,
    )

    box(ax, 2, 83.4, 22, 7.2, "Hợp đồng .sol\nSmartBugs Curated", "#eff6ff", "#2563eb", fs=9)
    box(ax, 2, 73.0, 22, 7.2, "SolidiFI\ntập học phụ, không vào F1", "#fff7ed", "#c2410c", fs=8.6)
    box(ax, 28, 73.0, 16, 17.6, "Slither\nphân tích\ntĩnh", "#ecfeff", "#0e7490", fs=9.5, weight="medium")
    arrow(ax, 24, 87.0, 28, 87.0, "#2563eb")
    arrow(ax, 24, 76.6, 28, 76.6, "#c2410c")

    box(ax, 48, 76.6, 18, 10.4, "JSON alert\ndetector · file\ndòng · mô tả", "#f8fafc", "#64748b", fs=8.8)
    box(
        ax,
        70,
        76.2,
        27,
        11.2,
        "assign_family()\n1 alert = 1 họ xi\nđủ mẫu thì mở thêm xn\nngoài danh sách: O hoặc ABSENT",
        "#f5f3ff",
        "#6d28d9",
        fs=7.7,
        weight="medium",
    )
    arrow(ax, 44, 81.8, 48, 81.8)
    arrow(ax, 66, 81.8, 70, 81.8)

    ax.add_patch(
        FancyBboxPatch(
            (34.6, 17.6),
            62.4,
            38.6,
            boxstyle="round,pad=0.25,rounding_size=0.9",
            facecolor="#f8fafc",
            edgecolor="#1e3a5f",
            linewidth=1.3,
            mutation_aspect=0.35,
            zorder=0,
        )
    )
    ax.text(36.6, 54.2, "Hội đồng", fontsize=8, color="#1e3a5f", fontweight="semibold")

    slots = [
        (36.2, "x1", "LoRA-x1\nchỉ alert họ x1\nr = 16", "#dbeafe", "#1d4ed8"),
        (49.6, "x2", "LoRA-x2\nchỉ alert họ x2\nr = 16", "#ccfbf1", "#0f766e"),
        (63.0, "x3", "LoRA-x3\nchỉ alert họ x3\nr = 16", "#ffedd5", "#c2410c"),
        (83.2, "xn", "LoRA-xn\nchỉ alert họ xn\nr = 16", "#f1f5f9", "#334155"),
    ]
    for x, name, lora, fc, ec in slots:
        box(ax, x, 59.4, 12.2, 9.4, f"{name}\nmột họ lỗ\nmột câu hỏi", fc, ec, fs=7.6)
        box(ax, x, 38.6, 12.2, 10.4, lora, fc, ec, fs=7.5)
        arrow(ax, x + 6.1, 59.4, x + 6.1, 49.0, ec)
        arrow(ax, 83.5, 76.2, x + 6.1, 68.8, ec)

    ax.text(78.2, 63.4, "…", ha="center", va="center", fontsize=18, color=MUTED, fontweight="semibold")
    ax.text(78.2, 43.2, "…", ha="center", va="center", fontsize=18, color=MUTED, fontweight="semibold")

    box(ax, 2, 59.4, 22, 9.4, "Nhãn người\nvulnerabilities.json", "#f0fdf4", "#15803d", fs=8.6)
    box(ax, 2, 40.6, 22, 11.0, "Khớp nhãn\ncùng họ · cửa sổ 5 dòng\nkeep · drop · unknown", "#fffbeb", "#b45309", fs=8)
    arrow(ax, 13, 59.4, 13, 51.6, "#15803d")

    box(
        ax,
        46,
        21.2,
        40,
        10.6,
        "Judge  ·  LoRA-J\nchỉ giữ alert các LoRA-xi đã keep\ncấm invent  ·  r = 16",
        "#fae8ff",
        "#7e22ce",
        fs=8.2,
        weight="medium",
    )
    for x, _, _, _, ec in slots:
        arrow(ax, x + 6.1, 38.6, 66, 31.8, "#7e22ce")

    arrow(ax, 24, 46.1, 34.6, 46.1, "#b45309", ls=(0, (3, 2)))
    tag(ax, 29.2, 47.8, "SFT")

    box(ax, 46, 5.0, 40, 8.0, "Quyết định cuối\nkeep  |  drop     ·     invented_count", "#f0fdf4", "#15803d", fs=9, weight="medium")
    arrow(ax, 66, 21.2, 66, 13.0, "#15803d")

    ax.text(
        24,
        32.2,
        "Bộ đang chạy\nx1 = R\nx2 = A\nx3 = C\nxn = họ mở thêm",
        ha="center",
        va="center",
        fontsize=7.6,
        color=MUTED,
        linespacing=1.35,
    )

    save(fig, "fig22_kien_truc_xn.png")


def main() -> None:
    architecture_overview()
    architecture_council()
    system_flow()
    architecture_extensible()
    print("ok", len(OUTS))


if __name__ == "__main__":
    main()
