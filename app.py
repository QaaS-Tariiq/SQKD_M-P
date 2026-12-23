import base64
import io
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import pennylane as qml
from fastapi import FastAPI
from pydantic import BaseModel
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error
from qiskit.visualization import plot_bloch_vector

matplotlib.use("Agg")
app = FastAPI(title="SQKD-QML Detection Service")

n_qubits = 2
dev = qml.device("default.qubit", wires=n_qubits)


def feature_map(x):
    qml.RY(x[0] * np.pi, wires=0)
    qml.RY(x[1] * np.pi, wires=1)
    qml.CNOT(wires=[0, 1])


def variational_ansatz(weights):
    for i in range(n_qubits):
        qml.Rot(*weights[i], wires=i)
    qml.CNOT(wires=[0, 1])


@qml.qnode(dev)
def qml_classifier(x, weights):
    feature_map(x)
    variational_ansatz(weights)
    return qml.expval(qml.PauliZ(0))


# REMPLACER PAR VOS POIDS APRÈS ENTRAÎNEMENT
QML_WEIGHTS = np.array([
    [0.45, 1.21, -0.32],
    [1.10, -0.85, 0.42],
])


class SimulationRequest(BaseModel):
    n_bits: int = 500
    noise_level: float = 0.03
    eve_active: bool = False
    eve_interception_rate: float = 1.0
    format_mode: str = "instagram"  # "instagram" ou "telegram"


def simulate_sqkd(n_bits, noise, eve, eve_rate):
    np.random.seed(None)
    alice_bits = np.random.randint(2, size=n_bits)
    alice_bases = np.random.randint(2, size=n_bits)
    bob_actions = np.random.randint(2, size=n_bits)

    noise_model = NoiseModel()
    if noise > 0:
        error = depolarizing_error(noise, 1)
        noise_model.add_all_qubit_quantum_error(error, ["id"])

    simulator = AerSimulator()
    circuits = []

    for i in range(n_bits):
        qc = QuantumCircuit(1, 2, name=f"qc_{i}")
        if alice_bits[i] == 1:
            qc.x(0)
        if alice_bases[i] == 1:
            qc.h(0)
        qc.id(0)

        if eve and np.random.rand() < eve_rate:
            eve_base = np.random.randint(2)
            if eve_base == 1:
                qc.h(0)
            qc.measure(0, 0)
            if eve_base == 1:
                qc.h(0)

        if bob_actions[i] == 1:
            qc.measure(0, 0)
        qc.id(0)

        if alice_bases[i] == 1:
            qc.h(0)
        qc.measure(0, 1)
        circuits.append(qc)

    job = simulator.run(circuits, shots=1, noise_model=noise_model)
    result = job.result()

    bob_results, alice_results = [], []
    for i in range(n_bits):
        counts = result.get_counts(f"qc_{i}")
        bitstring = list(counts.keys())[0].replace(" ", "")
        alice_results.append(int(bitstring[0]))
        bob_results.append(int(bitstring[1]))

    key_indices = (alice_bases == 0) & (bob_actions == 1)
    alice_key = alice_bits[key_indices]
    bob_key = np.array(bob_results)[key_indices]

    if len(alice_key) == 0:
        empty = np.array([], dtype=int)
        return None, 0.0, 0, empty, empty

    qber = float(np.sum(alice_key != bob_key) / len(alice_key))
    gain_shift = float(abs((len(alice_key) / n_bits) - 0.25))
    return qber, gain_shift, len(alice_key), alice_key, bob_key


def build_dose_map():
    dose = np.zeros((10, 10), dtype=int)
    for i in range(10):
        for j in range(10):
            if (i - 4.5) ** 2 + (j - 4.5) ** 2 < 12:
                dose[i, j] = 1
    return dose


def draw_bloch_sphere(ax, status: str, dark_mode: bool = False):
    is_secure = status == "SECURE"
    vec = [1.0, 0.0, 0.0] if is_secure else [0.0, 0.0, 1.0]
    title = (
        "Superposition Cohérente\n(Canal Intact)"
        if is_secure
        else "Effondrement de l'état\n(Postulat de la Mesure)"
    )

    if not dark_mode:
        try:
            plot_bloch_vector(vec, ax=ax, title=title)
            return
        except Exception:
            pass

    u = np.linspace(0, 2 * np.pi, 36)
    v = np.linspace(0, np.pi, 18)
    ax.plot_surface(
        np.outer(np.cos(u), np.sin(v)),
        np.outer(np.sin(u), np.sin(v)),
        np.outer(np.ones_like(u), np.cos(v)),
        color="#334155" if dark_mode else "#d9d9d9",
        alpha=0.22,
        edgecolor="#64748B" if dark_mode else "#888888",
        linewidth=0.45,
    )
    color = "#22C55E" if is_secure else "#EF4444"
    ax.quiver(0, 0, 0, vec[0], vec[1], vec[2], color=color, linewidth=3.2, arrow_length_ratio=0.18)
    ax.set_xlim([-0.75, 0.75])
    ax.set_ylim([-0.75, 0.75])
    ax.set_zlim([-0.75, 0.75])
    ax.set_box_aspect([1, 1, 1])
    ax.set_axis_off()
    ax.set_title(
        title,
        fontsize=10,
        color="#F8FAFC" if dark_mode else "#111827",
        pad=14,
    )


def build_instagram_dashboard_b64(
    status: str,
    qber: float,
    key_len: int,
    expval: float,
    n_bits: int,
    noise_level: float,
    dose_map: np.ndarray,
    encrypted_map: np.ndarray,
    decrypted_map: np.ndarray,
) -> str:
    is_secure = status == "SECURE"
    accent = "#22C55E" if is_secure else "#EF4444"
    bg = "#0B0F17"
    card_bg = "#121826"
    fg = "#F8FAFC"
    muted = "#94A3B8"

    fig = plt.figure(figsize=(10.8, 13.5), dpi=160, facecolor=bg)
    gs = GridSpec(
        3,
        3,
        figure=fig,
        height_ratios=[0.14, 0.44, 0.42],
        hspace=0.34,
        wspace=0.22,
    )

    ax_hdr = fig.add_subplot(gs[0, :])
    ax_hdr.set_facecolor(card_bg)
    ax_hdr.set_xticks([])
    ax_hdr.set_yticks([])
    for spine in ax_hdr.spines.values():
        spine.set_color(accent if not is_secure else "#1E293B")
        spine.set_linewidth(1.5)

    ax_hdr.text(
        0.03,
        0.66,
        "SQKD × QML  |  DOSIMÉTRIE",
        color=muted,
        fontsize=10.5,
        fontweight="bold",
        va="center",
    )
    ax_hdr.text(
        0.03,
        0.28,
        f"STATUT : {status}",
        color=accent,
        fontsize=18,
        fontweight="bold",
        va="center",
    )

    kpis = [
        ("QBER", f"{qber * 100:.1f}%", 0.56),
        ("SCORE QML", f"{expval:+.2f}", 0.73),
        ("CLÉ", f"{key_len}", 0.90),
    ]
    for label, val, x in kpis:
        ax_hdr.text(x, 0.68, label, color=muted, fontsize=9.5, ha="center", va="center")
        ax_hdr.text(x, 0.28, val, color=fg, fontsize=15, fontweight="bold", ha="center", va="center")

    ax_bar = fig.add_subplot(gs[1, :2])
    ax_bar.set_facecolor(card_bg)
    labels = ["QBER", "Seuil", "QML×10"]
    vals = [qber * 100, 11.0, expval * 10]
    bar_colors = ["#38BDF8", "#F59E0B", accent]
    bars = ax_bar.bar(labels, vals, color=bar_colors, width=0.55, edgecolor="none", zorder=3)
    ax_bar.axhline(11.0, color="#F59E0B", linestyle="--", linewidth=1.3, zorder=2)
    ax_bar.grid(axis="y", color="#1E293B", linestyle="-", linewidth=0.8, zorder=0)
    ax_bar.set_ylim(0, max(max(vals) * 1.22, 18))
    ax_bar.set_ylabel("Valeurs relatives", color=muted, fontsize=10)
    ax_bar.set_title("Diagnostic du canal", color=fg, fontsize=12.5, fontweight="bold", pad=12)
    ax_bar.tick_params(colors=fg, labelsize=10.5)
    for spine in ["top", "right"]:
        ax_bar.spines[spine].set_visible(False)
    for spine in ["bottom", "left"]:
        ax_bar.spines[spine].set_color("#334155")

    for bar, txt in zip(bars, [f"{qber * 100:.1f}%", "11%", f"{expval:.2f}"]):
        h = bar.get_height()
        ax_bar.text(
            bar.get_x() + bar.get_width() / 2,
            max(h, 0) + 0.8,
            txt,
            ha="center",
            va="bottom",
            color=fg,
            fontsize=10.5,
            fontweight="bold",
        )

    ax_bloch = fig.add_subplot(gs[1, 2], projection="3d")
    ax_bloch.set_facecolor(card_bg)
    draw_bloch_sphere(ax_bloch, status, dark_mode=True)

    panels = [
        (gs[2, 0], "1. Plan", dose_map, muted),
        (gs[2, 1], "2. Cryptage", encrypted_map, "#38BDF8"),
        (
            gs[2, 2],
            "3. Déchiffré" if is_secure else "3. Corrompu",
            decrypted_map,
            accent,
        ),
    ]
    for spec, title, img, t_color in panels:
        ax = fig.add_subplot(spec)
        ax.set_facecolor(card_bg)
        ax.imshow(img, cmap="magma", aspect="equal")
        ax.set_title(title, color=t_color, fontsize=11.5, fontweight="bold", pad=8)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color(t_color if "3." in title else "#334155")
            spine.set_linewidth(1.4)

    fig.text(
        0.5,
        0.018,
        f"N={n_bits}  ·  Bruit={noise_level * 100:.1f}%  ·  Simulation SQKD-QML (preuve de concept)",
        ha="center",
        va="bottom",
        color=muted,
        fontsize=9.5,
    )

    fig.subplots_adjust(left=0.07, right=0.96, top=0.95, bottom=0.055)
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=160, facecolor=bg)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def build_telegram_dashboard_b64(
    status: str,
    qber: float,
    key_len: int,
    expval: float,
    n_bits: int,
    noise_level: float,
    dose_map: np.ndarray,
    encrypted_map: np.ndarray,
    decrypted_map: np.ndarray,
) -> str:
    is_secure = status == "SECURE"
    fig = plt.figure(figsize=(12.6, 8.5), dpi=150)
    gs = GridSpec(
        2,
        3,
        figure=fig,
        width_ratios=[1.0, 1.0, 1.0],
        height_ratios=[1.05, 1.0],
        wspace=0.16,
        hspace=0.24,
    )

    ax1 = fig.add_subplot(gs[0, :2])
    labels = ["QBER Mesuré", "Seuil (11%)", "Score QML (×10)"]
    values = [qber * 100, 11.0, expval * 10]
    colors = ["#377eb8", "#ff7f00", "#4daf4a" if is_secure else "#e41a1c"]
    bars = ax1.bar(labels, values, color=colors, width=0.68)

    ax1.axhline(11.0, color="#ff7f00", linestyle="--", linewidth=1.2, alpha=0.85)
    for bar, raw_val, display_txt in zip(
        bars,
        values,
        [f"{qber * 100:.1f}%", "11.0%", f"{expval:.2f}"],
    ):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            max(raw_val, 0) + 0.6,
            display_txt,
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )

    ax1.set_ylim(0, max(max(values) * 1.18, 16))
    ax1.set_ylabel("Valeurs relatives (%)", fontsize=10)
    status_color = "#2ca02c" if is_secure else "#d62728"
    ax1.set_title(
        f"Diagnostic du Canal SQKD : {status}",
        fontsize=13,
        fontweight="bold",
        color=status_color,
        pad=10,
    )
    ax1.tick_params(axis="x", labelsize=9.5)

    ax_bloch = fig.add_subplot(gs[0, 2], projection="3d")
    draw_bloch_sphere(ax_bloch, status, dark_mode=False)

    panels = [
        (gs[1, 0], "1. Plan de Dosimétrie", dose_map, "black"),
        (gs[1, 1], "2. Cryptage Quantique", encrypted_map, "black"),
        (
            gs[1, 2],
            "3. Déchiffrement Intact" if is_secure else "3. Déchiffrement Impossible",
            decrypted_map,
            "#2ca02c" if is_secure else "#d62728",
        ),
    ]
    for spec, title, img, title_color in panels:
        ax = fig.add_subplot(spec)
        ax.imshow(img, cmap="inferno", aspect="equal")
        ax.set_title(title, fontsize=10, color=title_color, pad=6)
        ax.axis("off")

    fig.text(
        0.5,
        0.012,
        f"N={n_bits} bits  |  Bruit={noise_level * 100:.1f}%  |  "
        f"Clé tamisée={key_len}  |  QBER={qber * 100:.2f}%  |  E={expval:.3f}",
        ha="center",
        va="bottom",
        fontsize=9,
        color="#444444",
    )

    fig.subplots_adjust(left=0.06, right=0.98, top=0.93, bottom=0.06, wspace=0.16, hspace=0.24)
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=150)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


@app.post("/simulate_sqkd")
def run_simulation(req: SimulationRequest):
    qber, gain_shift, key_len, alice_key, bob_key = simulate_sqkd(
        req.n_bits, req.noise_level, req.eve_active, req.eve_interception_rate
    )

    if qber is None:
        return {
            "status": "INDETERMINATE",
            "protocol": "SQKD",
            "qber": None,
            "gain_shift": round(gain_shift, 4),
            "sifted_key_length": 0,
            "qml_expectation_value": None,
            "eve_interception_predicted": None,
            "plot_base64": None,
        }

    qml_features = np.array([qber, gain_shift])
    expval = float(qml_classifier(qml_features, QML_WEIGHTS))

    eve_detected = expval < 0.0 or qber > 0.11
    status = "COMPROMISED" if eve_detected else "SECURE"

    dose_map = build_dose_map()
    flat_dose = dose_map.flatten()
    k = min(len(alice_key), len(bob_key), 100)
    alice_pad = np.concatenate([alice_key[:k], np.zeros(100 - k, dtype=int)])
    bob_pad = np.concatenate([bob_key[:k], np.zeros(100 - k, dtype=int)])
    encrypted_map = np.bitwise_xor(flat_dose, alice_pad).reshape((10, 10))
    decrypted_map = np.bitwise_xor(encrypted_map.flatten(), bob_pad).reshape((10, 10))

    if req.format_mode.lower() == "telegram":
        img_b64 = build_telegram_dashboard_b64(
            status, qber, key_len, expval, req.n_bits, req.noise_level,
            dose_map, encrypted_map, decrypted_map,
        )
    else:
        img_b64 = build_instagram_dashboard_b64(
            status, qber, key_len, expval, req.n_bits, req.noise_level,
            dose_map, encrypted_map, decrypted_map,
        )

    return {
        "status": status,
        "protocol": "SQKD",
        "format_mode": req.format_mode,
        "qber": round(qber, 4),
        "gain_shift": round(gain_shift, 4),
        "sifted_key_length": key_len,
        "qml_expectation_value": round(expval, 4),
        "eve_interception_predicted": eve_detected,
        "plot_base64": img_b64,
    }