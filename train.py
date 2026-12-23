import numpy as np
import pandas as pd
import pennylane as qml
from sklearn.model_selection import train_test_split

print("Chargement du dataset sqkd_dataset.csv...")
df = pd.read_csv("sqkd_dataset.csv")

X = df[["QBER", "Gain_Shift"]].values.copy()
# Label 0 (SECURE) -> +1.0 | Label 1 (COMPROMISED) -> -1.0
y = np.where(df["Label"].values == 0, 1.0, -1.0)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

n_qubits = 2
dev = qml.device("default.qubit", wires=n_qubits)


def feature_map(x):
    qml.RY(x[0] * np.pi * 2.0, wires=0)
    qml.RY(x[1] * np.pi * 4.0, wires=1)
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


def cost(weights, X_batch, Y_batch):
    preds = np.array([qml_classifier(x, weights) for x in X_batch])
    return float(np.mean((preds - Y_batch) ** 2))


def evaluate_accuracy(weights, X_eval, y_eval):
    preds = np.array([qml_classifier(x, weights) for x in X_eval])
    pred_sign = np.where(preds >= 0.0, 1.0, -1.0)
    return float(np.mean(pred_sign == y_eval)), float(np.mean(preds[y_eval > 0])), float(np.mean(preds[y_eval < 0]))


rng = np.random.default_rng(42)
weights = rng.normal(0.0, 0.25, size=(2, 3))
opt = qml.AdamOptimizer(stepsize=0.08)

epochs = 40
batch_size = 32
print("Début de l'optimisation QML...")

for epoch in range(epochs):
    idx = rng.integers(0, len(X_train), size=batch_size)
    xb = X_train[idx]
    yb = y_train[idx]

    def batch_cost(w):
        return cost(w, xb, yb)

    weights = opt.step(batch_cost, weights)

    if (epoch + 1) % 10 == 0 or epoch == 0:
        acc, mean_sec, mean_comp = evaluate_accuracy(weights, X_test, y_test)
        test_loss = cost(weights, X_test, y_test)
        print(
            f"Époque {epoch + 1:2d}/{epochs} | Loss={test_loss:.4f} | "
            f"Acc={acc * 100:.1f}% | E(SECURE)={mean_sec:+.3f} | E(COMPROMISED)={mean_comp:+.3f}"
        )

acc_final, mean_sec, mean_comp = evaluate_accuracy(weights, X_test, y_test)
print(f"\nÉvaluation finale test : Acc={acc_final * 100:.1f}%, E(SECURE)={mean_sec:+.3f}, E(COMPROMISED)={mean_comp:+.3f}")
print("\nCopiez cette matrice dans app.py :")
print("QML_WEIGHTS = np.array(" + repr(np.round(weights, 6).tolist()) + ")")