import numpy as np
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, accuracy_score, f1_score
from xgboost_classifier import load_data, add_anomaly_feature, ATTACK_NAMES

X_train, X_test, y_train, y_test, ae, threshold, metadata = load_data()
X_test_ae = add_anomaly_feature(ae, X_test, metadata)
y_test = np.asarray(y_test)

model = joblib.load("models/xgboost_model.pkl")
pred = model.predict(X_test_ae)

print(f"Accuracy {accuracy_score(y_test, pred)*100:.2f}%  macro-F1 {f1_score(y_test, pred, average='macro'):.3f}")

cm = confusion_matrix(y_test, pred)
cm_norm = cm / cm.sum(axis=1, keepdims=True)

short = ["Normal", "DoS", "Exploits", "Fuzzers", "Generic",
         "Recon", "Shellcode", "Worms", "Backdoor", "Analysis"]
names = [ATTACK_NAMES[i] for i in range(10)]

# print the biggest mistakes (for the text in Section IV-B)
errs = [(cm[i, j], names[i], names[j]) for i in range(10) for j in range(10) if i != j]
print("\nLargest confusions (count, actual -> predicted):")
for c, a, p in sorted(errs, reverse=True)[:8]:
    print(f"  {c:5d}  {a} -> {p}")
i_an, i_bd, i_ex, i_dos = names.index("Analysis"), names.index("Backdoor"), names.index("Exploits"), names.index("DoS")
print(f"\nAnalysis->Backdoor {cm[i_an, i_bd]}, Backdoor->Analysis {cm[i_bd, i_an]}")
print(f"Exploits->DoS {cm[i_ex, i_dos]}, DoS->Exploits {cm[i_dos, i_ex]}")

plt.rcParams["font.family"] = "DejaVu Sans"
fig, ax = plt.subplots(figsize=(7.2, 6.0))
sns.heatmap(cm_norm, annot=cm, fmt=",d", cmap="Blues", vmin=0, vmax=1, ax=ax,
            annot_kws={"fontsize": 7.5}, linewidths=0.4, linecolor="white",
            xticklabels=short, yticklabels=short,
            cbar_kws={"label": "Share of actual class (recall)"})
ax.set_xlabel("Predicted class", fontsize=9)
ax.set_ylabel("Actual class", fontsize=9)
ax.tick_params(labelsize=8)
plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
plt.setp(ax.get_yticklabels(), rotation=0)
ax.figure.axes[-1].yaxis.label.set_size(8)
ax.figure.axes[-1].tick_params(labelsize=8)
fig.tight_layout()
fig.savefig("Fig3_XGB_confusion.pdf")
fig.savefig("Fig3_XGB_confusion.png", dpi=300)
print("\nSaved Fig3_XGB_confusion.pdf and .png")