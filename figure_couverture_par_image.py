# =============================================================================
# Figure "couverture réelle vs couverture prédite" (demande de Yiannis)
# A copier dans une cellule de notebook, ou a lancer avec : python figure_couverture_par_image.py
#
# Rien n'est recalculé ici : on relit seulement le fichier eval_*.json produit
# par l'application (bouton "Évaluer", split test, seuils calibrés).
# Pour chaque image de test, l'application y a enregistré :
#   - true_cov_per_image : % de pixels PO dans le masque de référence
#   - pred_cov_per_image : % de pixels PO dans la prédiction du modèle
# =============================================================================

import json
import numpy as np
import matplotlib.pyplot as plt

# 1) Chemin du fichier d'évaluation (à adapter)
CHEMIN_JSON = r"C:\M2_USPN\Projet_Stage_M2\Projet_OCTOPUS_git\results\eval_20261109_151858_calibrated_threshold.json"

with open(CHEMIN_JSON, encoding="utf-8") as f:
    resultats = json.load(f)["results_test"]

# 2) Les deux modèles comparés dans le résumé de l'article
MODELES = {
    "VGG16-FCN8": next(k for k in resultats if k.startswith("vgg16")),
    "SegFormer-B2": next(k for k in resultats if k.startswith("SegFormer-B2")),
}

# 3) Petit tableau de contrôle : quelques images, pour comprendre les points
for nom, cle in MODELES.items():
    cov = resultats[cle]["coverage"]
    reel = np.array(cov["true_cov_per_image"])
    pred = np.array(cov["pred_cov_per_image"])
    erreur = pred - reel  # en points de pourcentage (pt)
    print(f"\n{nom}")
    print(" image | réel (%) | prédit (%) | erreur (pt)")
    for i in np.argsort(-np.abs(erreur))[:5]:  # les 5 plus grandes erreurs
        print(f"  {i:4d} | {reel[i]:8.2f} | {pred[i]:10.2f} | {erreur[i]:+.2f}")
    print(f"  MAE = {np.abs(erreur).mean():.2f} pt, erreur max = {np.abs(erreur).max():.2f} pt, "
          f"images à ±2 pt : {(np.abs(erreur) <= 2).sum()}/{len(erreur)}")

# 4) La figure : en haut prédit vs réel, en bas l'erreur vs réel
plt.rcParams.update({"font.family": "serif", "font.size": 7, "axes.linewidth": 0.6})
fig, axes = plt.subplots(2, 2, figsize=(3.5, 3.6), sharex=True,
                         gridspec_kw={"height_ratios": [1.35, 1]})

for j, (nom, cle) in enumerate(MODELES.items()):
    cov = resultats[cle]["coverage"]
    reel = np.array(cov["true_cov_per_image"])
    pred = np.array(cov["pred_cov_per_image"])
    erreur = pred - reel

    # Haut : un point = une image. Sur la diagonale, la prédiction est parfaite.
    ax = axes[0, j]
    x = np.array([0, 100])
    ax.fill_between(x, x - 2, x + 2, color="#e3e3e3", lw=0, zorder=0)  # bande ±2 pt
    ax.plot(x, x, color="#555555", lw=0.7, zorder=1)                    # diagonale
    ax.scatter(reel, pred, s=8, color="#1f4e8c", edgecolor="white", linewidth=0.3, zorder=2)
    ax.set_title(nom, fontsize=7.5, pad=3)
    ax.text(97, 4, f"MAE = {cov['mae']:.2f} pt\nmax = {cov['max_abs_error']:.2f} pt",
            fontsize=6, ha="right", va="bottom")
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])

    # Bas : la même image, mais on affiche directement son erreur (prédit - réel)
    ax2 = axes[1, j]
    ax2.axhspan(-2, 2, color="#e3e3e3", lw=0, zorder=0)
    ax2.axhline(0, color="#555555", lw=0.7, zorder=1)
    ax2.scatter(reel, erreur, s=8, color="#1f4e8c", edgecolor="white", linewidth=0.3, zorder=2)
    ax2.set_ylim(-7, 7)
    ax2.set_yticks([-6, -4, -2, 0, 2, 4, 6])
    ax2.set_xlim(0, 100)
    ax2.set_xticks([0, 25, 50, 75, 100])
    ax2.set_xlabel("Reference coverage (%)", fontsize=6.5)

    for a in (ax, ax2):
        a.tick_params(width=0.5, length=2, labelsize=6)
        for s in ["top", "right"]:
            a.spines[s].set_visible(False)
    if j == 1:
        ax.tick_params(labelleft=False)
        ax2.tick_params(labelleft=False)

axes[0, 0].set_ylabel("Predicted coverage (%)", fontsize=6.5)
axes[1, 0].set_ylabel("Error (pt)", fontsize=6.5)
fig.tight_layout(pad=0.3, w_pad=0.6, h_pad=0.6)

# 5) Enregistrement (le PDF est celui inclus dans l'article)
fig.savefig("coverage_scatter_test.pdf")
fig.savefig("coverage_scatter_test.png", dpi=300)
plt.show()
