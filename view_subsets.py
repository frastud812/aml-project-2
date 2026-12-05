# Sottoinsiemi delle viste di training, per l'ablation sul numero di viste.
import os
import json
import numpy as np


def choose_train_views(n_total, n_views, seed=0):
    """Posizioni (da 0 a n_total-1) delle viste di training da usare.

    Le viste vengono mescolate sempre nello stesso modo (seed fisso) e si prendono le prime n_views:
    cosi' i sottoinsiemi sono annidati (le 42 viste sono contenute nelle 84, che sono contenute nelle 126).
    Con n_views=None, o >= n_total, si usano tutte le viste.
    """
    if n_views is None or n_views >= n_total:
        return np.arange(n_total)
    order = np.random.default_rng(seed).permutation(n_total)
    return np.sort(order[:n_views])


def make_3dgs_subset(class_dir, n_views, seed=0):
    """Crea accanto a class_dir (es. MAD-Sim_3dgs/02Unicorn) la cartella <class_dir>_v<n_views>,
    uguale all'originale ma con solo n_views viste in transforms_train.json.
    Le immagini non vengono copiate: train/, test/ e gli altri file sono link a quelli originali.
    Restituisce la cartella da passare al training del 3DGS."""
    with open(os.path.join(class_dir, "transforms_train.json")) as f:
        transforms = json.load(f)
    n_total = len(transforms["frames"])
    if n_views is None or n_views >= n_total:
        return class_dir   # tutte le viste: si usa la cartella originale

    idx = choose_train_views(n_total, n_views, seed)
    transforms["frames"] = [transforms["frames"][i] for i in idx]

    out_dir = os.path.normpath(class_dir) + f"_v{n_views}"
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "transforms_train.json"), "w") as f:
        json.dump(transforms, f, indent=2)

    # points3d.ply (la nuvola di punti iniziale) solo se esiste: altrimenti il 3DGS la genera con lo stesso seed
    for name in ["transforms_test.json", "train", "test", "points3d.ply"]:
        src = os.path.abspath(os.path.join(class_dir, name))
        dst = os.path.join(out_dir, name)
        if os.path.exists(src) and not os.path.lexists(dst):
            os.symlink(src, dst)

    print(f"Viste di training per il 3DGS: {len(idx)} su {n_total} -> {out_dir}")
    return out_dir