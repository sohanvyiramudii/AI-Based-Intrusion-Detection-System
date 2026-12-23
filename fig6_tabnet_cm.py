import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, accuracy_score, f1_score, recall_score
from pytorch_tabnet.tab_model import TabNetClassifier
from tabnet_classifier import load_data, add_anomaly_feature, ATTACK_NAMES

X_train, X_test, y_train, y_test, vae, threshold, metadata = load_data()
X_test_v = add_anomaly_feature(vae, X_test, metadata)
y_test = np.asarray(y_test)

model = TabNetClassifier()
model.load_model("models/tabnet_model.zip")
pred = model.predict(X_test_v)

print(f"\nAccuracy {accuracy_score(y_test, pred)*100:.2f}%  macro-F1 {f1_score(y_test, pred, average='macro'):.3f}")
names = [ATTACK_NAMES[i] for i in range(10)]
rec = recall_score(y_test, pred, average=None)
print("Per-class recall: " + ", ".join(f"{n} {r:.2f}" for n, r in zip(names, rec)))

cm = confusion_matrix(y_test, pred)
cm_norm = cm / cm.sum(axis=1, keepdims=True)
short = ["Normal", "DoS", "Exploits", "Fuzzers", "Generic",
         "Recon", "Shellcode", "Worms", "Backdoor", "Analysis"]

plt.rcParams["font.family"] = "DejaVu Sans"
fig, ax = plt.subplots(figsize=(7.2, 6.0))
sns.heatmap(cm_norm, annot=cm, fmt=",d", cmap="Purples", vmin=0, vmax=1, ax=ax,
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
fig.savefig("Fig6_TabNet_confusion.pdf")
fig.savefig("Fig6_TabNet_confusion.png", dpi=300)
print("Saved Fig6_TabNet_confusion.pdf and .png")