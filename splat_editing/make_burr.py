# Parte 2, passo 3: prototipo del difetto "burr" (sbavatura: un pezzetto di materiale in piu' che sporge).
#
# COSA FA
#   1. Sceglie un punto della superficie dell'oggetto e una direzione che va verso l'esterno.
#   2. Fa crescere la sbavatura in quel punto in due modi, per confrontarli:
#       - "few": aggiunge poche gaussiane allungate che escono dalla superficie (il metodo "standard" della traccia);
#       - "solid": aggiunge una punta irregolare, riempita di gaussiane piccole.
#   3. Per alcune viste escluse in cui la sbavatura si nota, la mette sulla foto vera e calcola la maschera.
#
# PERCHE' IL METODO "solid"
# Una gaussiana non ha un bordo: sfuma verso l'esterno. Con poche gaussiane grandi, quindi, tutta la sbavatura e'
# sfumata e semitrasparente. Se invece lo stesso volume si riempie di gaussiane piccole (larghe circa un voxel), la
# sfumatura resta solo sul contorno: la sbavatura appare piena e la sua forma la decidiamo noi.
#
# IL COLORE
# Una sbavatura e' fatta dello stesso materiale dell'oggetto, quindi prende il colore delle gaussiane visibili vicine.
# Un colore tutto uguale pero' la renderebbe piatta, e invisibile davanti a una superficie dello stesso colore. In
# "solid" ogni lato della punta prende il colore delle parti dell'oggetto, dello stesso materiale, orientate come lui:
# cosi' i lati in ombra sono piu' scuri di quelli in luce, come nel resto della foto.
#
# COME SI METTE LA SBAVATURA SULLA FOTO
# Dalla stessa posa della foto si fanno tre render:
#        A = splat sano
#        B = splat con la sbavatura
#        M = sbavatura bianca, tutto il resto nero: quanta parte di ogni pixel viene dalla sbavatura (1 = tutto)
# e la foto con la sbavatura e'
#        B + (1 - M) * (foto - A)
# cioe' il render con la sbavatura, piu' i dettagli della foto che lo splat non riproduce (foto - A). E' la formula
# dello stain, foto + (B - A), con in piu' il fattore (1 - M): la sbavatura e' materiale nuovo che copre quello che ha
# dietro, quindi dove c'e' lei i dettagli della foto devono sparire.
# Dove la sbavatura non arriva, o sta nascosta dietro all'oggetto, A = B e M = 0: la foto non cambia.
# Appoggiare la sola sbavatura sulla foto, con (1 - M) * foto + colore, non basta: i pixel sul bordo dell'oggetto
# contengono gia' un po' di sfondo bianco, e se la sbavatura passa dietro a quel bordo resterebbe una linea chiara.
#
# MASCHERA
# I pixel con M sopra 0.5, cioe' quelli in cui si vede la sbavatura.
#
# USO (dalla cartella del repo)
#   python splat_editing/make_burr.py -c <nome_classe> -splat_dir <cartella dello splat> -out <cartella di uscita>
#
# FILE PRODOTTI, per ogni metodo (cartelle few/ e solid/)
#   train_XXX_image.png   foto con la sbavatura
#   train_XXX_mask.png    maschera (bianco = difetto)
# e nella cartella principale
#   train_XXX_ref.png     reference del passo 1, lo stesso per i due metodi
#   prototype.png         figura di confronto
#   burr.json             punto, direzione, dimensioni, viste e pixel; scritto per ultimo
import os
import sys
import json
import argparse

import numpy as np
from scipy.spatial import cKDTree

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)   # per importare i moduli del repo anche lanciando lo script da questa cartella

from splat_editing.make_missing import weighted_median
from splat_editing.make_stain import blob_points, flatness, quaternions_from_normals, quaternions_to_matrices
from splat_editing.scene import add_scene_arguments, load_scene, save_image
from splat_editing.surface import splat_density, surface_points


def unit(v):
    # Vettori (uno per riga, o uno solo) portati a lunghezza 1
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


# Prova un punto a caso della superficie. Restituisce il punto, la normale e la direzione in cui cresce la sbavatura,
# oppure None se il punto non va bene. Controlla che:
#   - la zona non sia troppo irregolare. La soglia e' piu' bassa di quella dello stain: gli spigoli vanno bene, perche'
#     una sbavatura puo' nascere anche li';
#   - sotto il punto ci sia davvero materiale: nelle cavita' la superficie trovata sta sopra quella vera (surface.py);
#   - davanti ci sia spazio libero, altrimenti la sbavatura finirebbe dentro un'altra parte dell'oggetto.
def choose_point(scene, points, normals, rotations, rng, radius, height):
    g = scene.gaussians
    i = int(rng.integers(len(points)))
    center, normal = points[i], normals[i]
    if flatness(points, normals, i, radius) < 0.6:
        return None
    below = (center - 2 * scene.voxel * normal)[None]
    if splat_density(below, g["xyz"], g["scales"], rotations, g["opacity"])[0] < 0.3:
        return None
    direction = unit(normal + rng.normal(0, 0.3, 3))                     # non esattamente dritta, ma un po' inclinata
    path = center + np.linspace(0.3, 1.2, 10)[:, None] * height * direction
    cell = np.floor((path - scene.origin) / scene.voxel).astype(int)     # cubetti attraversati dalla sbavatura
    cell = cell[((cell >= 0) & (cell < scene.solid.shape)).all(axis=1)]  # fuori dalla griglia lo spazio e' libero
    if scene.solid[tuple(cell.T)].any():
        return None
    return center, normal, direction


# Metodo "few": poche gaussiane allungate, con la base vicino al punto e direzioni un po' diverse tra loro.
def few_gaussians(center, normal, direction, radius, height, color, rng, m=8):
    d = unit(direction + rng.normal(0, 0.25, (m, 3)))
    base = rng.normal(0, 0.35 * radius, (m, 3))
    base = center + base - (base @ normal)[:, None] * normal             # spostata solo lungo la superficie
    length = height * rng.uniform(0.5, 1, m)
    width = np.full(m, 0.2 * radius)
    return {"xyz": base + 0.5 * length[:, None] * d, "scales": np.stack([width, width, length / 3], axis=1),
            "rotation": quaternions_from_normals(d), "opacity": np.full(m, 0.9), "color": np.tile(color, (m, 1))}


# Metodo "solid": la forma della punta. Restituisce i centri delle gaussiane e verso dove e' rivolto il lato della punta
# piu' vicino a ognuna (serve per l'ombra), oppure None se la base e' troppo piccola.
#   1. La base e' una macchia dal contorno irregolare sulla superficie, come per lo stain (blob_points).
#   2. Da ogni punto della base sale una colonna di gaussiane, una per voxel, lungo la direzione scelta. La colonna e'
#      alta "height" al centro della base e si abbassa fino a zero sul contorno: ne esce una punta.
#   3. Le colonne partono 2 voxel sotto la superficie, cosi' tra la sbavatura e l'oggetto non resta un vuoto.
def spike(scene, points, normals, center, normal, direction, radius, height, rng):
    base = blob_points(points, normals, center, normal, radius, rng)
    if len(base) < 10:
        return None
    around = np.setdiff1d(np.where(np.linalg.norm(points - center, axis=1) < 3 * radius)[0], base)
    from_edge, _ = cKDTree(points[around]).query(points[base])           # distanza dal contorno della base
    top = height * from_edge / from_edge.max() * rng.uniform(0.85, 1.15, len(base))     # un po' irregolare
    n = np.floor(top / scene.voxel).astype(int) + 3                      # gaussiane di ogni colonna
    column = np.repeat(np.arange(len(base)), n)
    level = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n) - 2      # posto nella colonna: -2, -1, 0, 1, ...
    xyz = points[base][column] + level[:, None] * scene.voxel * direction
    side = xyz - center
    side = unit(side - (side @ direction)[:, None] * direction)          # dall'asse della punta verso l'esterno
    return xyz, unit(side + radius / height * direction)


# Colore della sbavatura. Restituisce il colore del materiale in quel punto (uno solo) e quello con l'ombra (uno per
# ogni direzione in facing).
#   visible     indici delle gaussiane dell'oggetto che si vedono
#   orientation verso dove e' rivolta la superficie nel punto in cui sta ognuna di esse
def burr_colors(scene, visible, orientation, center, facing):
    g = scene.gaussians
    order = np.argsort(np.linalg.norm(g["xyz"][visible] - center, axis=1))              # dalla piu' vicina
    color, contrib = g["color"][visible][order], scene.contrib[visible][order]
    # 1. Il materiale: mediana delle 500 piu' vicine, dove conta di piu' chi contribuisce di piu' alle immagini
    material = np.array([weighted_median(color[None, :500, c], contrib[None, :500])[0] for c in range(3)])
    # 2. L'ombra: tra le 5000 piu' vicine dello stesso materiale, media di quelle orientate come il lato della punta
    same = np.where(np.linalg.norm(color - material, axis=1) < 0.25)[0][:5000]
    weight = np.maximum(facing @ orientation[order][same].T, 0) ** 4 * contrib[same]
    total = weight.sum(axis=1, keepdims=True)
    shaded = np.where(total > 1e-6, weight @ color[same] / np.maximum(total, 1e-6), material)
    return material, shaded


# Mette la sbavatura su una foto. Restituisce la foto con la sbavatura e la maschera del difetto.
#   w2c      posa vera della foto
#   added    gaussiane dell'oggetto, seguite da quelle della sbavatura
#   n        quante sono le gaussiane dell'oggetto
def add_to_photo(scene, w2c, photo, added, n):
    is_burr = (np.arange(len(added["xyz"])) >= n)[:, None] * np.ones((1, 3))
    A = scene.render_at(scene.gaussians, w2c, scene.gaussians["color"], 1)
    B = scene.render_at(added, w2c, added["color"], 1)
    M = scene.render_at(added, w2c, is_burr, 0)[..., :1]
    image = np.where(M > 1 / 255, np.clip(B + (1 - M) * (photo - A), 0, 1), photo)    # altrove resta la foto
    return image, M[..., 0] > 0.5


def save_figure(rows, path):
    # Una riga per vista e metodo: foto, foto con la sbavatura, i due ingrandimenti, maschera, reference
    from matplotlib.figure import Figure
    titles = ["foto originale", "foto con la sbavatura", "ingrandimento: prima", "ingrandimento: dopo", "maschera",
              "reference (passo 1)"]
    fig = Figure(figsize=(18, 3.2 * len(rows)), layout="constrained")
    axs = fig.subplots(len(rows), 6, squeeze=False)
    for r, (label, photo, image, mask, ref) in enumerate(rows):
        ys, xs = np.nonzero(mask)
        size = max(np.ptp(ys), np.ptp(xs), 30) if len(ys) else mask.shape[0] // 2
        cy, cx = (int(ys.mean()), int(xs.mean())) if len(ys) else (mask.shape[0] // 2, mask.shape[1] // 2)
        zoom = np.s_[max(cy - size, 0):cy + size, max(cx - size, 0):cx + size]
        for c, im in enumerate([photo, image, photo[zoom], image[zoom], mask, ref]):
            axs[r, c].imshow(im, **({"cmap": "gray", "vmin": 0, "vmax": 1} if im.ndim == 2 else {}))
            axs[r, c].set_xticks([]), axs[r, c].set_yticks([])
            if r == 0:
                axs[r, c].set_title(titles[c])
        axs[r, 0].set_ylabel(label)
    fig.savefig(path, dpi=70)


def main():
    parser = argparse.ArgumentParser(description="Prototipo del difetto burr")
    add_scene_arguments(parser)
    parser.add_argument("-seed", type=int, default=0, help="decide punto, forma e direzione, e le viste")
    parser.add_argument("-radius", type=float, default=0.02, help="raggio della base / lato piu' lungo dell'oggetto")
    parser.add_argument("-height", type=float, default=0.05, help="lunghezza della sbavatura / lato dell'oggetto")
    parser.add_argument("-views", type=int, default=4, help="viste escluse su cui mettere la sbavatura")
    parser.add_argument("-min_mask_px", type=int, default=100, help="pixel minimi della sbavatura per usare una vista")
    parser.add_argument("-min_changed", type=float, default=0.5,
                        help="parte minima della maschera in cui la foto deve cambiare in modo visibile")
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out, exist_ok=True)

    scene = load_scene(args)
    g = scene.gaussians
    n = len(g["xyz"])
    radius, height = args.radius * scene.size, args.height * scene.size
    rotations = quaternions_to_matrices(g["rotation"])
    points, normals = surface_points(scene.solid, scene.origin, scene.voxel)
    # Orientamento delle gaussiane visibili: quello della superficie nel punto piu' vicino a ognuna
    visible = np.where(scene.n_views >= 10)[0]
    _, nearest = cKDTree(points).query(g["xyz"][visible])
    orientation = normals[nearest]

    for attempt in range(300):
        # ---------------------------------------------------------------------------------------------------------
        # 1. Il punto e la direzione.
        # ---------------------------------------------------------------------------------------------------------
        found = choose_point(scene, points, normals, rotations, rng, radius, height)
        if found is None:
            continue
        center, normal, direction = found
        shape = spike(scene, points, normals, center, normal, direction, radius, height, rng)
        if shape is None:
            continue

        # ---------------------------------------------------------------------------------------------------------
        # 2. La sbavatura nei due modi. In "solid" le gaussiane sono tonde e larghe 0.7 voxel: le vicine si
        #    sovrappongono e non restano buchi.
        # ---------------------------------------------------------------------------------------------------------
        xyz, facing = shape
        m = len(xyz)
        material, shaded = burr_colors(scene, visible, orientation, center, facing)
        burrs = {"few": few_gaussians(center, normal, direction, radius, height, material, rng),
                 "solid": {"xyz": xyz, "scales": np.full((m, 3), 0.7 * scene.voxel),
                           "rotation": np.tile([1.0, 0.0, 0.0, 0.0], (m, 1)), "opacity": np.full(m, 0.95),
                           "color": shaded}}
        methods = {k: {key: np.concatenate([g[key], b[key]]) for key in b} for k, b in burrs.items()}

        # ---------------------------------------------------------------------------------------------------------
        # 3. Selezione delle foto da usare, come per il missing. Si scorrono le viste escluse in ordine casuale e si
        #    tengono le prime args.views che passano due controlli:
        #      1. la sbavatura si vede, cioe' occupa almeno min_mask_px pixel;
        #      2. la sbavatura si nota: almeno min_changed dei pixel della maschera cambia in modo visibile. Contro lo
        #         sfondo si nota molto; davanti a una superficie dello stesso colore puo' non notarsi affatto.
        #    Se le foto adatte non bastano, si scarta il punto e se ne prova un altro.
        # ---------------------------------------------------------------------------------------------------------
        results = {}
        for name in rng.permutation(list(scene.heldout)):
            photo = scene.photo(name)
            image, mask = add_to_photo(scene, scene.heldout[name], photo, methods["solid"], n)
            if mask.sum() < args.min_mask_px:
                continue
            if (np.abs(image - photo).max(axis=2)[mask] > 10 / 255).mean() < args.min_changed:
                continue
            results[str(name)] = image, mask
            if len(results) == args.views:
                break
        if len(results) == args.views:
            break
    else:
        raise RuntimeError("Nessun punto adatto trovato: provare un altro seed o una sbavatura piu' grande")

    print(f"Sbavatura nel punto {center.round(3).tolist()} (tentativo {attempt + 1}), colore "
          f"{material.round(2).tolist()}")
    print(f"few: {len(burrs['few']['xyz'])} gaussiane aggiunte. solid: {m} gaussiane aggiunte")

    # -------------------------------------------------------------------------------------------------------------
    # 4. Salvataggio.
    # -------------------------------------------------------------------------------------------------------------
    rows, mask_px = [], {k: {} for k in methods}
    for name in results:
        photo, ref = scene.photo(name), scene.reference(name)
        save_image(ref, os.path.join(args.out, name + "_ref.png"))
        for method, added in methods.items():
            image, mask = results[name] if method == "solid" else add_to_photo(scene, scene.heldout[name], photo,
                                                                               added, n)
            folder = os.path.join(args.out, method)
            os.makedirs(folder, exist_ok=True)
            save_image(image, os.path.join(folder, name + "_image.png"))
            save_image(mask.astype(np.float32), os.path.join(folder, name + "_mask.png"))
            mask_px[method][name] = int(mask.sum())
            rows.append((f"{name}\n{method}", photo, image, mask, ref))
    save_figure(rows, os.path.join(args.out, "prototype.png"))

    with open(os.path.join(args.out, "burr.json"), "w") as f:
        json.dump({"classname": args.c, "defect": "burr", "seed": args.seed, "center": center.tolist(),
                   "normal": normal.tolist(), "direction": direction.tolist(), "radius": radius, "height": height,
                   "object_size": scene.size, "color": material.tolist(), "views": list(results),
                   "n_few": len(burrs["few"]["xyz"]), "n_solid": m, "mask_px": mask_px}, f, indent=2)
    print("Pixel della maschera:", json.dumps(mask_px))
    print("Risultati in", args.out)


if __name__ == "__main__":
    main()
